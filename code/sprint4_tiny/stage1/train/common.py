"""Paths and imports. Upstream (tiny-voca-vi 5a9bbbc, tiny-voca 61b258f, both Apache-2.0) stays unmodified outside the repo; our Thai front end
takes the place of its Vietnamese g2p module in sys.modules, so upstream model.py builds its tables from our 54 symbols."""
import functools, glob, hashlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); KIT = os.path.abspath(HERE + "/../../../.."); TINY = os.environ.get("TINY_W", KIT + "/work"); W = TINY
UP = os.environ.get("TINY_UPSTREAM", KIT + "/upstream"); FRONT = os.environ.get("THAI_FRONTEND", os.path.abspath(HERE + "/../../stage0/frontend"))
ALIGNER = os.environ.get("ALIGNER_DIR", KIT + "/models/wav2vec2-lv60-espeak")
sys.path[:0] = [p for p in (HERE, FRONT, UP + "/tiny-voca-vi/src", UP + "/tiny-voca/src") if p not in sys.path]
import thai_frontend  # noqa: E402
from guard import Drop, append_log, outside_repo, read_log, refuse, replace, write_json  # noqa: E402,F401
sys.modules["tiny_voca_vi.g2p"] = thai_frontend
SR, HOP = 24000, 256
FRAME = HOP / SR            # 10.67 ms


def save(obj, path):
    import torch
    replace(path, lambda p: torch.save(obj, p))


# ---------------------------------------------------------------- which front end made the labels
NOT_READ = ("cer.py", "override_lexicon.prev.tsv")          # in the folder, but no label depends on them


def _sha(files, root):
    h = hashlib.sha256()
    for f in sorted(files): h.update(os.path.relpath(f, root).encode() + b"\0" + hashlib.sha256(open(f, "rb").read()).digest())
    return h.hexdigest()[:16]


@functools.lru_cache(1)
def frontend_parts():
    """Everything the labels depend on: our module, the FastThaiG2P package with its dictionary and rule tables, and the pythainlp version (word frequencies, word list).
    TLTK is left out: it only checks, it never gives a label."""
    from importlib import metadata, util
    ours = [f for f in glob.glob(FRONT + "/thai_frontend/*.py") + glob.glob(FRONT + "/thai_frontend/*.tsv") if os.path.basename(f) not in NOT_READ]
    g = os.path.dirname(util.find_spec("fastthaig2p").origin); files = [f for f in glob.glob(g + "/**", recursive=True) if os.path.isfile(f) and "__pycache__" not in f]
    try: commit = json.loads(metadata.distribution("fastthaig2p").read_text("direct_url.json") or "{}").get("vcs_info", {}).get("commit_id", "")[:12]
    except (OSError, ValueError): commit = ""
    return {"thai_frontend": _sha(ours, FRONT), "fastthaig2p dictionary": _sha([g + "/data/ipa.json", g + "/data/dict.txt"], g), "fastthaig2p files": _sha(files, g),
            "fastthaig2p": metadata.version("fastthaig2p") + ("@" + commit if commit else ""), "pythainlp": metadata.version("pythainlp")}


def hash_of(parts): return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]
def frontend_hash(): return hash_of(frontend_parts())


def same_frontend(h, parts, what, stop=True):
    """h, parts: what `what` was made with. Another front end can give the model tokens it did not learn: stop, or only warn (stop=False)."""
    if h == frontend_hash(): return True
    now = frontend_parts(); d = [f"{k}: {(parts or {}).get(k)} -> {now[k]}" for k in now if (parts or {}).get(k) != now[k]] if parts else ["its parts are not recorded"]
    msg = f"{what} was made with front end {h}, the present one is {frontend_hash()} ({'; '.join(d)})"
    if stop: refuse(msg + ". Make the labels again with prep.py and train, or give --any-frontend if you know that the readings are the same")
    print("WARNING: " + msg, flush=True); return False
