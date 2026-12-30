"""Batched VoxCPM2 sampling for one fixed voice.  voxcpm 2.0.3 has no batch call: every public path takes one sentence, although the layers accept B > 1.
Same arithmetic as VoxCPM2Model._inference in mode ref_continuation, with three additions: left padding + a mask (sentences of different length),
one random generator per row (a row gets the noise it would get alone with that seed), and a stop flag per row.
Two changes that also help batch 1: the key/value cache is `cache` long, not 8192, and the prompt is encoded once, not once per sentence."""
import torch, torch.nn.functional as F
from voxcpm.model.utils import get_dtype
from voxcpm.modules.minicpm4.model import apply_rotary_pos_emb

RATIO, TRIES = 1.0, 3        # longest clip = RATIO x text tokens + 10 patches of 0.16 s; one that reaches RATIO x tokens is made again, 3 tries at most.
# voxcpm uses 6, which for Thai (about 3 tokens per letter) allows minutes of babble.  420 clips so far: median 0.23, highest 0.62.


def attend(a, x, rope, mask, cache=None, pos=None):
    B, T, _ = x.shape; f = lambda l, n: l(x).view(B, T, n, a.head_dim).transpose(1, 2); q, k, v = f(a.q_proj, a.num_heads), f(a.k_proj, a.num_key_value_heads), f(a.v_proj, a.num_key_value_heads)
    if rope is not None: q, k = apply_rotary_pos_emb(q, k, *rope)
    new = (k, v)
    if cache is not None: cache[0][:, :, pos] = k; cache[1][:, :, pos] = v; k, v = cache
    o = F.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous(), attn_mask=mask, enable_gqa=True)
    return a.o_proj(o.transpose(1, 2).reshape(B, T, -1)), new


def run(lm, x, mask, pos, cache=None):
    """x [B, T, h]; mask [B, 1, T, keys] (True = look at it).  cache [2, layers, B, heads, L, d] is written at pos when given."""
    rope = lm.rope_emb(pos) if lm.rope_emb is not None else None; new = []
    for i, l in enumerate(lm.layers):
        h, kv = attend(l.self_attn, l.input_layernorm(x), rope, mask, None if cache is None else (cache[0, i], cache[1, i]), pos); x = x + h; x = x + l.mlp(l.post_attention_layernorm(x)); new.append(kv)
    return lm.norm(x), new


class Step(torch.nn.Module):
    """One new audio patch through both language models.  The caches are buffers, so torch.compile may keep them in its CUDA graphs."""
    def __init__(self, m, batch, length, dtype):
        super().__init__(); self.__dict__["m"] = m; self.L = length; c = m.config.lm_config
        for name, lm in (("a", m.base_lm), ("b", m.residual_lm)): self.register_buffer(name, torch.zeros(2, len(lm.layers), batch, c.num_key_value_heads, length, c.kv_channels, device=m.device, dtype=dtype), persistent=False)

    def forward(self, x, pos, valid):
        m = self.m; mask = (valid & (torch.arange(self.L, device=x.device) <= pos))[:, None, None]
        h = m.fsq_layer(run(m.base_lm, x[:, None], mask, pos, self.a)[0][:, 0]); return h, run(m.residual_lm, m.fusion_concat_proj(torch.cat((h, x), -1))[:, None], mask, pos, self.b)[0][:, 0]


class BatchTeacher:
    def __init__(self, vox, ref_wav, ref_text, batch, cfg=2.0, steps=10, cache=1024, compile=True):
        m = self.m = vox.tts_model; assert not m.config.lm_config.use_mup; self.B, self.cfg, self.steps, self.L, self.rt = batch, cfg, steps, cache, ref_text; self.dt = get_dtype(m.config.dtype); self.dev = m.device
        for lm in (m.base_lm, m.residual_lm): lm.kv_cache = None        # frees the 8192-long caches
        with torch.inference_mode():
            p = m.build_prompt_cache(prompt_text=ref_text, prompt_wav_path=ref_wav, reference_wav_path=ref_wav); self.prompt = p["audio_feat"]; self.ref = m._make_ref_prefix(p["ref_audio_feat"], torch.device("cpu"))
        self.caches = Step(m, batch, cache, self.dt); C = (lambda f: torch.compile(f, mode="reduce-overhead", fullgraph=True)) if compile else (lambda f: f)
        self.step = C(self.caches); self.enc_raw = m.feat_encoder; self.enc = C(m.feat_encoder); m.feat_decoder.estimator = C(m.feat_decoder.estimator)

    def n_tokens(self, text): return len(self.m.text_tokenizer(text))

    def _prefix(self, text):
        m = self.m; t = torch.tensor(list(m.text_tokenizer(self.rt + text)) + [m.audio_start_token], dtype=torch.int32); rt, rf, rtm, ram = self.ref; n, p = len(t), len(self.prompt); z = lambda k: torch.zeros((k, *self.prompt.shape[1:]))
        return torch.cat([rt, t, torch.zeros(p, dtype=torch.int32)]), torch.cat([rf, z(n), self.prompt]), torch.cat([rtm, torch.ones(n, dtype=torch.int32), torch.zeros(p, dtype=torch.int32)])

    @torch.inference_mode()
    def __call__(self, texts, gens):
        """texts: at most B sentences; gens: one cuda Generator each.  -> [(waveform, reached the length limit?)]"""
        m, B, dev = self.m, self.B, self.dev; n = len(texts); assert 0 < n <= B; rows = [self._prefix(t) for t in texts]; rows += [rows[0]] * (B - n); T = max(len(r[0]) for r in rows); pad = [T - len(r[0]) for r in rows]
        cap = [int(self.n_tokens(t) * RATIO + 10) for t in texts]; assert T + max(cap) < self.L, f"text too long for the cache: {T} + {max(cap)}"
        lp = lambda k: torch.stack([F.pad(r[k], (0, 0, 0, 0, d, 0) if r[k].dim() == 3 else (d, 0)) for r, d in zip(rows, pad)]).to(dev); tok, feat, tm = lp(0), lp(1).to(self.dt), lp(2); real = torch.stack([torch.arange(T) >= d for d in pad]).to(dev); am = real & (tm == 0)
        valid = torch.ones(B, self.L, dtype=torch.bool, device=dev); valid[:, :T] = real; mask = (torch.ones(T, T, dtype=torch.bool, device=dev).tril() & real[:, None, None]) | torch.eye(T, dtype=torch.bool, device=dev)
        am, tm = am[..., None], (tm > 0)[..., None]; fe = m.enc_to_lm_proj(self.enc_raw(feat)); pos = torch.arange(T, device=dev)
        h, kv = run(m.base_lm, tm * m.base_lm.embed_tokens(tok) + am * fe, mask, pos); self._fill(0, kv, T); h = m.fsq_layer(h) * am + h * tm
        r, kv = run(m.residual_lm, m.fusion_concat_proj(torch.cat((h, am * fe), -1)), mask, pos); self._fill(1, kv, T); h, r = h[:, -1], r[:, -1]
        cond = feat[:, -1]; out = [feat[:, -3:]]; end = [None] * n; P, D = m.patch_size, m.feat_dim; span = torch.linspace(1, 0, self.steps + 1, device=dev, dtype=self.dt); span = span + (torch.cos(torch.pi / 2 * span) - 1 + span)
        for i in range(max(cap)):
            z = torch.cat([torch.randn((1, D, P), device=dev, dtype=self.dt, generator=g) for g in gens] + [torch.zeros((B - n, D, P), device=dev, dtype=self.dt)] * (n < B))
            cond = m.feat_decoder.solve_euler(x=z, t_span=span, mu=torch.cat((m.lm_to_dit_proj(h), m.res_to_dit_proj(r)), -1), cond=cond.transpose(1, 2).contiguous(), cfg_value=self.cfg).transpose(1, 2).clone(); out.append(cond[:, None])
            stop = m.stop_head(m.stop_actn(m.stop_proj(h))).argmax(-1).tolist()
            for k in range(n):
                if end[k] is None and (i > 2 and stop[k] == 1 or i + 1 >= cap[k]): end[k] = i + 1
            if None not in end: break
            h, r = (x.clone() for x in self.step(m.enc_to_lm_proj(self.enc(cond[:, None]).clone())[:, 0], torch.tensor([T + i], device=dev), valid))
        out = torch.cat(out, 1); res = []
        for k in range(n):
            w = m.audio_vae.decode(out[k:k + 1, :3 + end[k]].flatten(1, 2).transpose(1, 2).float()); res.append((w[..., 3 * P * m._decode_chunk_size:].flatten().cpu().numpy(), end[k] >= RATIO * self.n_tokens(texts[k])))
        return res

    def _fill(self, j, kv, T):
        c = (self.caches.a, self.caches.b)[j]; c.zero_()
        for i, (k, v) in enumerate(kv): c[0, i, :, :, :T] = k; c[1, i, :, :, :T] = v
