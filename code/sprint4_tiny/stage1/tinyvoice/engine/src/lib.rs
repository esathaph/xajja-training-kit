//! Phoneme, tone and place ids in, 24 kHz speech out, piece by piece.
//!     let mut v = Voice::open(&bytes).unwrap();
//!     v.start(&phoneme_ids, &tone_ids, &syl_pos, 1.0).unwrap();
//!     while let Some(samples) = v.next() { play(samples) }
//! All but the last acoustic layer of the network needs the whole sentence and runs in `start`. That layer and the vocoder keep the last frames of each layer, so the pieces are bit for
//! bit what one long run gives, and no frame is computed twice.
#![cfg_attr(target_arch = "wasm32", no_std)]
extern crate alloc;
use alloc::{vec, vec::Vec};
use core::f64::consts::TAU;
pub mod finish;
mod fx;
mod pack;
mod simd;
#[cfg(all(feature = "web", target_arch = "wasm32"))]
pub mod web;

pub const RATE: usize = 24000;
const HEAD: usize = 160; // plain bytes at the start of a voice file, see ../tools/pack_voice.py
const HOP: usize = 256;
const FFT: usize = 1024;
const BINS: usize = 513;
const SPEC: usize = 2 * BINS + 8; // a row of spectra: real, imaginary, and room for a wide read

/// sine and cosine for |x| up to about 2
pub(crate) fn sin_cos(x: f64) -> (f64, f64) {
    let (mut s, mut c, mut t) = (0.0, 0.0, 1.0);
    for i in 0..12 {
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        c += sign * t;
        t *= x / (2 * i + 1) as f64;
        s += sign * t;
        t *= x / (2 * i + 2) as f64;
    }
    (s, c)
}
fn exp(x: f64) -> f64 {
    let x = x / 1024.0;
    let mut y = 1.0 + x * (1.0 + x / 2.0 * (1.0 + x / 3.0 * (1.0 + x / 4.0 * (1.0 + x / 5.0))));
    for _ in 0..10 { y *= y }
    y
}
fn ln(x: f64) -> f64 {
    let mut y = 0.0;
    for _ in 0..12 { let e = exp(y); y += 2.0 * (x - e) / (x + e) }
    y
}

/// Linear layer, or a convolution over `k` frames: inputs of k frames in a row are one long row. Weights lie as `simd::matmul` reads them.
#[derive(Default, Clone)]
struct Lin { i: usize, o: usize, k: usize, w: Vec<f32>, b: Vec<f32> }
impl Lin {
    /// new weights: the weight of input m for output o given by `at(o, m)`
    fn pack(&mut self, o: usize, m: usize, at: impl Fn(usize, usize) -> f32) {
        let p = simd::panel();
        self.w.clear();
        self.w.resize(o.div_ceil(p) * p * m, 0.0);
        for (j, g) in self.w.chunks_exact_mut(p * m).enumerate() {
            for (m, r) in g.chunks_exact_mut(p).enumerate() {
                for e in 0..p.min(o - j * p) { r[e] = at(j * p + e, m) }
            }
        }
        self.b.resize(o.div_ceil(p) * p, 0.0);
    }
    fn read(r: &mut pack::Reader, i: usize, o: usize, k: usize) -> Lin {
        let mut l = Lin::bare(r, i, o, k);
        l.b[..o].copy_from_slice(&r.tensor(o, 1, 1));
        l
    }
    /// without offsets
    fn bare(r: &mut pack::Reader, i: usize, o: usize, k: usize) -> Lin {
        let t = r.tensor(o, i, k);
        let mut l = Lin { i, o, k, ..Default::default() };
        l.pack(o, i * k, |o, m| t[(o * i + m % i) * k + m / i]);
        l
    }
    /// 3 frames of each channel to one, then a linear layer: together one convolution
    fn joined(r: &mut pack::Reader, c: usize) -> Lin {
        let (d, e, p, q) = (r.tensor(c, 1, 3), r.tensor(c, 1, 1), r.tensor(c, c, 1), r.tensor(c, 1, 1));
        let mut l = Lin { i: c, o: c, k: 3, ..Default::default() };
        l.pack(c, 3 * c, |o, m| p[o * c + m % c] * d[m % c * 3 + m / c]);
        for o in 0..c { l.b[o] = q[o] + (0..c).map(|i| p[o * c + i] * e[i]).sum::<f32>() }
        l
    }
    /// x: n + k - 1 frames
    fn run(&self, x: &[f32]) -> Vec<f32> {
        let n = (x.len() / self.i + 1).saturating_sub(self.k);
        let mut y = vec![0.0; n * self.o];
        simd::matmul(x, self.i, self.i * self.k, &self.w, &self.b, self.o, &mut y);
        y
    }
    fn same(&self, x: &[f32]) -> Vec<f32> { self.run(&padded(x, self.i * (self.k / 2))) }
}
fn padded(x: &[f32], n: usize) -> Vec<f32> {
    let mut y = vec![0.0; x.len() + 2 * n];
    y[n..n + x.len()].copy_from_slice(x);
    y
}
#[derive(Clone)]
struct Depthwise { w: Vec<f32>, b: Vec<f32> }
impl Depthwise {
    fn read(r: &mut pack::Reader, c: usize) -> Self {
        let t = r.tensor(c, 1, 7);
        Depthwise { w: (0..7 * c).map(|e| t[e % c * 7 + e / c]).collect(), b: r.tensor(c, 1, 1) }
    }
    fn run(&self, x: &[f32]) -> Vec<f32> {
        let mut y = vec![0.0; x.len() - 6 * self.b.len()];
        simd::depthwise(x, &self.w, &self.b, &mut y);
        y
    }
    /// the 7 frames lie `r` apart
    fn spread(&self, x: &[f32], r: usize) -> Vec<f32> {
        if r == 1 { return self.run(x) }
        let c = self.b.len();
        let mut y = vec![0.0; x.len() - 6 * r * c];
        for p in 0..r {
            let one: Vec<f32> = x.chunks_exact(c).skip(p).step_by(r).flatten().copied().collect();
            if one.len() <= 6 * c { break }
            for (a, b) in y.chunks_exact_mut(c).skip(p).step_by(r).zip(self.run(&one).chunks_exact(c)) { a.copy_from_slice(b) }
        }
        y
    }
}
struct Norm { w: Vec<f32>, b: Vec<f32> }
impl Norm {
    fn read(r: &mut pack::Reader, c: usize) -> Self { Norm { w: r.tensor(c, 1, 1), b: r.tensor(c, 1, 1) } }
    fn plain(c: usize) -> Self { Norm { w: vec![1.0; c], b: vec![0.0; c] } }
    fn run(&self, mut x: Vec<f32>) -> Vec<f32> { simd::norm(&mut x, &self.w, &self.b); x }
}
fn gelu(mut x: Vec<f32>) -> Vec<f32> { simd::gelu(&mut x); x }

struct Block { n1: Norm, qkv: Lin, out: Lin, n2: Norm, dw: Depthwise, up: Lin, down: Lin }
struct Stack { blocks: Vec<Block>, norm: Norm, heads: usize }
impl Stack {
    fn read(r: &mut pack::Reader, layers: usize, heads: usize, c: usize, ff: usize) -> Self {
        let blocks = (0..layers).map(|_| Block { n1: Norm::read(r, c), qkv: Lin::read(r, c, 3 * c, 1), out: Lin::read(r, c, c, 1), n2: Norm::read(r, c),
            dw: Depthwise::read(r, c), up: Lin::read(r, c, ff, 1), down: Lin::read(r, ff, c, 1) }).collect();
        Stack { blocks, norm: Norm::read(r, c), heads }
    }
    fn run(&self, x: Vec<f32>) -> Vec<f32> { self.norm.run(self.layers(x, self.blocks.len())) }
    fn layers(&self, mut x: Vec<f32>, count: usize) -> Vec<f32> {
        let c = self.norm.w.len();
        for b in &self.blocks[..count] {
            let y = b.out.run(&Heads::new(b, &x, self.heads).run(0, usize::MAX));
            simd::add(&mut x, &y);
            let y = padded(&b.n2.run(x.clone()), 3 * c);
            simd::add(&mut x, &b.local(&y));
        }
        x
    }
}
impl Block {
    /// what the second half of the layer adds; x: 3 frames more on both sides
    fn local(&self, x: &[f32]) -> Vec<f32> { self.down.run(&gelu(self.up.run(&self.dw.run(x)))) }
}
/// Attention made ready for all frames, to be read out for some of them
#[derive(Default)]
struct Heads { n: usize, c: usize, w: usize, z: Vec<f32>, keys: Vec<Lin>, values: Vec<Lin> }
impl Heads {
    fn new(b: &Block, x: &[f32], heads: usize) -> Self {
        let mut z = b.qkv.run(&b.n1.run(x.to_vec()));
        let c = b.qkv.i;
        let (n, w) = (z.len() / (3 * c), c / heads);
        let scale = 1.0 / simd::sqrt(w as f32);
        for (r, t) in z.chunks_exact_mut(3 * c).zip(turns(n, w).chunks_exact(w / 2)) {
            for (e, p) in r[..2 * c].chunks_exact_mut(2).enumerate() {
                let ((a, b), (cos, sin)) = ((p[0], p[1]), t[e % (w / 2)]);
                let s = if e < c / 2 { scale } else { 1.0 };
                (p[0], p[1]) = ((a * cos - b * sin) * s, (a * sin + b * cos) * s);
            }
        }
        let lin = |o, m, at: &dyn Fn(usize, usize) -> usize| { let mut l = Lin::default(); l.pack(o, m, |o, m| z[at(o, m)]); l };
        let keys = (0..heads).map(|h| { let mut l = lin(n, w, &|o, m| (3 * o + 1) * c + h * w + m); l.b[n..].fill(-1e9); l }).collect(); // places after the last frame get no share
        let values = (0..heads).map(|h| lin(w, n, &|o, m| (3 * m + 2) * c + h * w + o)).collect();
        Heads { n, c, w, z, keys, values }
    }
    fn run(&self, from: usize, to: usize) -> Vec<f32> {
        const ROWS: usize = 4;
        let (n, c, w, to) = (self.n, self.c, self.w, to.min(self.n));
        let mut y = vec![0.0; (to - from) * c];
        for (h, (k, v)) in self.keys.iter().zip(&self.values).enumerate() {
            let wide = k.b.len();
            let (mut score, mut part) = (vec![0.0; ROWS * wide], vec![0.0; ROWS * w]);
            for t in (from..to).step_by(ROWS) {
                let r = ROWS.min(to - t);
                simd::matmul(&self.z[3 * t * c + h * w..], 3 * c, w, &k.w, &k.b, wide, &mut score[..r * wide]);
                simd::softmax(&mut score[..r * wide], wide);
                simd::matmul(&score, wide, n, &v.w, &v.b, w, &mut part[..r * w]);
                for (i, p) in part[..r * w].chunks_exact(w).enumerate() { y[(t - from + i) * c + h * w..][..w].copy_from_slice(p) }
            }
        }
        y
    }
}
/// rotary positions: cosine and sine for each place and pair of channels
fn turns(n: usize, w: usize) -> Vec<(f32, f32)> {
    let mut t = vec![(1.0, 0.0); n * w / 2];
    for j in 0..w / 2 {
        let (s, c) = sin_cos(exp(-9.210340371976184 * (2 * j) as f64 / w as f64));
        let (mut a, mut b) = (1.0, 0.0);
        for i in 0..n {
            t[i * w / 2 + j] = (a as f32, b as f32);
            (a, b) = (a * c - b * s, a * s + b * c);
        }
    }
    t
}

struct Layer { dw: Depthwise, norm: Norm, up: Lin, down: Lin, r: usize }
impl Layer {
    /// what the layer gives out; x: 3 r frames more on both sides
    fn run(&self, x: &[f32]) -> Vec<f32> {
        let side = 3 * self.r * self.dw.b.len();
        let mut y = x[side..x.len() - side].to_vec();
        simd::add(&mut y, &self.down.run(&gelu(self.up.run(&self.norm.run(self.dw.spread(x, self.r))))));
        y
    }
}
/// The small kind of voice (TV02, sprint5_expressive/anu/net_anu.py): one layer is used several times, each time with its own scale and shift, which the dials move.
struct Turned { table: Vec<f32>, dials: Lin }
impl Turned {
    fn read(r: &mut pack::Reader, times: usize, c: usize, dials: usize) -> Self { Turned { table: r.tensor(times, 2 * c, 1), dials: Lin::bare(r, dials, 2 * c, 1) } }
    fn norm(&self, k: usize, control: &[f32]) -> Norm {
        let mut a = self.dials.run(control);
        let c = a.len() / 2;
        simd::add(&mut a, &self.table[k * 2 * c..][..2 * c]);
        Norm { w: a[..c].iter().map(|x| 1.0 + x).collect(), b: a[c..].to_vec() }
    }
}
struct Small {
    turned: [Turned; 4],      // encoder, prosody, acoustic, vocoder
    acoustic: Vec<Layer>,
    dials: [(Lin, Vec<f32>); 2], // of lengths and pitch, with the offsets these have without dials
    pulse: Lin, head: Lin,    // first halves of the two wide layers
    bands: Vec<(usize, f32)>, // of the noise: for each bin the band below and the share of the one above
    space: u8,                // a symbol this voice does not know
}
struct Net {
    ids: [Vec<f32>; 3], count: [usize; 3], c: usize,
    encoder: Stack, d1: Lin, dn1: Norm, d2: Lin, dn2: Norm, d3: Lin, place: Lin,
    prosody: Stack, phead: Lin, pback: Lin, acoustic: Stack,
    input: Option<Lin>, pulse: Lin, layers: Vec<Layer>, last: Norm, head: Lin,
    dials: usize, on_symbols: Vec<f32>, on_frames: Vec<f32>, // what the numbers of `Voice::control` add; 0 dials in the files of v0.1
    hiss: Option<Lin>, // level of the noise, one number per bin (or band)
    small: Option<Small>,
    ahead: usize, // frames that go into the vocoder before the first hop of sound comes out: 3 r for each layer, and 2 for the overlapping windows
}
/// A real FFT of 1024 done as a complex one of 512
struct Fourier { window: Vec<f32>, steps: Vec<f32>, turn: Vec<(f32, f32)>, order: Vec<u16>, re: Vec<f32>, im: Vec<f32> }
impl Fourier {
    fn new() -> Self {
        let (s, c) = sin_cos(TAU / FFT as f64);
        let mut turn = vec![(1.0f64, 0.0f64); FFT];
        for i in 1..FFT { let (a, b) = turn[i - 1]; turn[i] = (a * c - b * s, a * s + b * c) }
        let mut steps = vec![];
        for h in (0..9).map(|k| 1 << k) {
            steps.extend((0..h).map(|i| turn[i * 512 / h].0 as f32));
            steps.extend((0..h).map(|i| -turn[i * 512 / h].1 as f32));
        }
        Fourier { window: turn.iter().map(|t| (0.5 - 0.5 * t.0) as f32).collect(), steps, turn: turn[..=256].iter().map(|t| (t.0 as f32, t.1 as f32)).collect(),
            order: (0..512u16).map(|i| i.reverse_bits() >> 7).collect(), re: vec![0.0; 512], im: vec![0.0; 512] }
    }
    /// windowed samples -> 513 real, 513 imaginary
    fn forward(&mut self, x: &[f32], out: &mut [f32]) {
        for (i, &o) in self.order.iter().enumerate() {
            let o = 2 * o as usize;
            (self.re[i], self.im[i]) = (x[o] * self.window[o], x[o + 1] * self.window[o + 1]);
        }
        simd::fft(&mut self.re, &mut self.im, &self.steps);
        let (r, i) = out.split_at_mut(BINS);
        for k in 0..=256 {
            let j = (512 - k) % 512;
            let k0 = k % 512;
            let (a, b) = (0.5 * (self.re[k0] + self.re[j]), 0.5 * (self.im[k0] - self.im[j])); // even samples
            let (c, d) = (0.5 * (self.im[k0] + self.im[j]), 0.5 * (self.re[j] - self.re[k0])); // odd samples
            let (cos, sin) = self.turn[k];
            let (e, f) = (c * cos + d * sin, d * cos - c * sin);
            (r[k], i[k]) = (a + e, b + f);
            (r[512 - k], i[512 - k]) = (a - e, f - b);
        }
    }
    /// 513 real, 513 imaginary -> added to y, windowed
    fn backward(&mut self, r: &[f32], i: &[f32], y: &mut [f32]) {
        for (n, &k) in self.order.iter().enumerate() {
            let k = k as usize;
            let j = 512 - k;
            let (a, b) = (r[k] + r[j], i[k] - i[j]);
            let (c, d) = (r[k] - r[j], i[k] + i[j]);
            let (cos, sin) = if k <= 256 { self.turn[k] } else { let t = self.turn[j]; (-t.0, t.1) };
            let (e, f) = (c * cos - d * sin, c * sin + d * cos);
            // conjugated on the way in and out, so that the forward transform goes backward
            (self.re[n], self.im[n]) = (a - f, -(b + e));
        }
        simd::fft(&mut self.re, &mut self.im, &self.steps);
        for k in 0..512 {
            y[2 * k] += self.re[k] * self.window[2 * k] / FFT as f32;
            y[2 * k + 1] -= self.im[k] * self.window[2 * k + 1] / FFT as f32;
        }
    }
}

/// What one sentence needs between two calls of `next`
#[derive(Default)]
struct Speech {
    n: usize,             // frames
    input: Vec<f32>,      // of the last acoustic layer, all frames
    heads: Heads,         // its attention
    attended: usize,      // frames that went through it
    near: Vec<f32>,       // its second half looks at these, from 3 frames before `ready`
    wait: Vec<f32>,       // the same frames, not normalised, from `ready`
    ready: usize,         // frames that left the acoustic layers
    acoustic: Vec<f32>,   // these, from 3 frames before `fed`
    pitch: Vec<f64>,      // log Hz, one more than frames
    voiced: Vec<f32>,     // 0 to 1, one more than frames
    fed: usize,           // frames that went into the vocoder
    drawn: usize,         // frames of which the pulses exist
    phase: f64,           // of the pulses, in turns
    pulses: Vec<f32>,     // from 512 samples before frame `fed`
    spectra: Vec<f32>,    // of the pulses, frames that wait for the last layer
    seen: Vec<Vec<f32>>,  // input of each layer that is still needed
    made: usize,          // frames that came out of the last layer
    sum: Vec<f32>,        // overlapping windows
    hiss: Vec<f32>,       // noise, from 512 samples before frame `made`
    hissed: usize,        // samples of noise drawn
    dice: u32,
    done: bool,
}
pub struct Voice {
    net: Net, fourier: Fourier, chain: fx::Chain, quiet: f32, lowest: f64, highest: f64, middle: f64,
    s: Speech,
    /// frames (10.7 ms) of sound in the first piece and in the others
    pub first: usize,
    pub piece: usize,
    /// the bare voice, without room, level and limiter
    pub dry: bool,
    /// feeling, mode and way of speaking, as many numbers as `dials()`; all 0 = neutral. Read by `start`.
    pub control: Vec<f32>,
    /// of the noise; the same seed gives the same samples
    pub seed: u32,
    less_hiss: f32, // in voiced frames, natural log
}
const WHISPER: usize = 7; // the dial that shuts the voicing


impl Voice {
    /// None if the file is damaged or of another kind
    pub fn open(b: &[u8]) -> Option<Voice> {
        if b.len() < HEAD || b[..3] != *b"TV0" || !matches!(b[3], b'1' | b'2') || pack::u32_at(b, 4) as usize != b.len() || pack::check_sum(&b[12..]) != pack::u32_at(b, 8) { return None }
        let u = |i: usize| b[12 + 2 * i] as usize | (b[13 + 2 * i] as usize) << 8;
        let f = |i: usize| f32::from_bits(pack::u32_at(b, 40 + 4 * i));
        let [heads, le, lp, la, lv, n0, n1, n2, c, ff, pred, vd, vh] = core::array::from_fn(u);
        if heads == 0 || la == 0 || c % (2 * heads) != 0 || [c, ff, pred, vd, vh].iter().any(|d| d % 8 != 0 || *d == 0) { return None }
        let r = &mut pack::Reader::new(&b[HEAD..]);
        let count = [n0, n1, n2];
        let (dials, noisy) = (b[146] as usize, b[147] & 1 == 1);
        if b[3] == b'2' && (b[152..157].contains(&0) || dials == 0 || !noisy || [pred, vd].iter().any(|d| *d != c) || vh != ff || b[155] < 2 || la > 4 || lv > 4) { return None }
        let net = if b[3] == b'2' { Net::small(r, [heads, le, lp, la, lv, c, ff, dials], count, &b[152..159]) } else { Net {
            ids: count.map(|n| r.tensor(n, c, 1)), count, c, dials,
            on_symbols: if dials > 0 { r.tensor(c, dials, 1) } else { vec![] }, on_frames: if dials > 0 { r.tensor(c, dials, 1) } else { vec![] },
            encoder: Stack::read(r, le, heads, c, ff),
            d1: Lin::read(r, c, pred, 3), dn1: Norm::read(r, pred), d2: Lin::read(r, pred, pred, 3), dn2: Norm::read(r, pred), d3: Lin::read(r, pred, 2, 1),
            place: Lin::read(r, 3, c, 1),
            prosody: Stack::read(r, lp, heads, c, ff), phead: Lin::read(r, c, 3, 1), pback: Lin::read(r, 3, c, 1),
            acoustic: Stack::read(r, la, heads, c, ff),
            input: Some(Lin::read(r, c, vd, 7)), pulse: Lin::read(r, 2 * BINS, vd, 1),
            layers: (0..lv).map(|_| Layer { dw: Depthwise::read(r, vd), norm: Norm::read(r, vd), up: Lin::read(r, vd, vh, 1), down: Lin::read(r, vh, vd, 1), r: 1 }).collect(),
            last: Norm::read(r, vd), head: Lin::read(r, vd, 4 * BINS, 1), hiss: noisy.then(|| Lin::read(r, vd, BINS, 1)), small: None, ahead: 3 * lv + 2,
        } };
        let mut chain = fx::Chain::default();
        (chain.gain, chain.limit.ceiling) = (f(4) as f64, f(5) as f64);
        for (i, v) in chain.filters.iter_mut().flatten().enumerate() { *v = f(6 + i) as f64 }
        chain.taps = (0..7).map(|i| (b[132 + 2 * i] as usize | (b[133 + 2 * i] as usize) << 8, f(16 + i) as f64)).collect();
        Some(Voice { net, fourier: Fourier::new(), chain, quiet: f(0), lowest: f(1) as f64, highest: f(2) as f64, middle: f(3) as f64, s: Speech { done: true, ..Default::default() }, first: 8, piece: 16, dry: false,
            control: vec![0.0; dials], seed: 1, less_hiss: f(27) })
    }
    pub fn dials(&self) -> usize { self.net.dials }

    /// The text half: from ids to frames. `speed` 1 is the voice as it was trained, 2 twice as fast.
    pub fn start(&mut self, phonemes: &[u8], tones: &[u8], places: &[u8], speed: f32) -> Result<(), &'static str> {
        self.s = Speech { done: true, ..Default::default() };
        let (net, ids) = (&self.net, [phonemes, tones, places]);
        let nt = phonemes.len();
        if ids.iter().any(|x| x.len() != nt) { return Err("the three lists differ in length") }
        if ids.iter().zip(net.count).any(|(x, n)| x.iter().any(|&i| i as usize >= n)) { return Err("unknown id") }
        if nt > 1024 { return Err("more than 1024 symbols: cut the text at sentences") }
        if !(0.25..=4.0).contains(&speed) { return Err("speed must be between 0.25 and 4") }
        if self.control.len() != net.dials || self.control.iter().any(|x| !x.is_finite()) { return Err("the control does not fit this voice") }
        self.net.turn(&self.control);
        let (net, c) = (&self.net, self.net.c);
        let keep: Vec<usize> = (0..nt).filter(|&t| net.small.as_ref().map_or(true, |s| phonemes[t] != s.space)).collect();
        let ids = ids.map(|x| keep.iter().map(|&t| x[t]).collect::<Vec<u8>>());
        let (nt, tones, places) = (keep.len(), &ids[1], &ids[2]);
        if nt == 0 { return Ok(()) }
        let add = |m: &[f32]| -> Vec<f32> { m.chunks_exact(net.dials.max(1)).map(|r| r.iter().zip(&self.control).map(|(a, b)| a * b).sum()).collect() };
        let (on_symbols, on_frames) = (add(&net.on_symbols), add(&net.on_frames));
        let mut x = vec![0.0; nt * c];
        for (t, r) in x.chunks_exact_mut(c).enumerate() {
            for (e, i) in net.ids.iter().zip(&ids) { simd::add(r, &e[i[t] as usize * c..][..c]) }
            if net.dials > 0 { simd::add(r, &on_symbols) }
        }
        let hidden = net.encoder.run(x);
        let d = net.d1.same(&hidden);
        let d = net.d2.same(&net.dn1.run(gelu(d)));
        let d = net.d3.run(&net.dn2.run(gelu(d)));
        let (mut sum, mut last, mut x, mut n, mut size) = (0f32, 0, vec![], 0, vec![0; nt]);
        for t in 0..nt {
            let silent = tones[t] == 0;
            if !silent || d[2 * t + 1] > 0.0 {
                sum += (exp(d[2 * t].clamp(0.0, 5.525453) as f64) as f32 - 1.0) / speed;
            }
            let now = simd::round(sum) as usize;
            size[t] = (now - last).max(!silent as usize);
            last = now;
        }
        let whole = size.iter().sum::<usize>() as f32;
        let (mut unit, mut from) = (1f32, 0); // frames of the syllable or pause, and the first of them
        for (t, &len) in size.iter().enumerate() {
            let new = |t: usize| t == 0 || tones[t] > 0 && places[t] == 0 || (tones[t] == 0) != (tones[t - 1] == 0);
            if new(t) {
                let end = (t + 1..nt).find(|&t| new(t)).unwrap_or(nt);
                (unit, from) = ((size[t..end].iter().sum::<usize>() as f32).max(1.0), n);
            }
            let log = if len > 0 { ln(if net.small.is_some() { len as f64 } else { len as f64 + 1.0 }) as f32 } else { 0.0 };
            for i in 0..len {
                let r = (i as f32 + 0.5) / len as f32;
                let s = ((n - from) as f32 + 0.5) / unit;
                x.extend_from_slice(&hidden[t * c..][..c]);
                let at = if net.small.is_some() { net.place.run(&[r, 1.0 - r, log / 3.0, s, s * s, (n as f32 + 0.5) / whole]) } else { net.place.run(&[r, 1.0 - r, log / 4.0]) };
                simd::add(&mut x[n * c..], &at);
                if net.dials > 0 { simd::add(&mut x[n * c..], &on_frames) }
                n += 1;
            }
        }
        if n == 0 { return Ok(()) }
        let mut h = net.prosody.run(x);
        let mut p = net.phead.run(&h);
        if net.dials > WHISPER && self.control[WHISPER] != 0.0 { p.chunks_exact_mut(3).for_each(|p| p[1] -= 30.0 * self.control[WHISPER]) }
        let back: Vec<f32> = p.chunks_exact(3).flat_map(|p| [p[0].clamp(-2.0, 1.5), (p[1] > 0.0) as u8 as f32, p[2].clamp(-4.5, 3.0)]).collect();
        simd::add(&mut h, &net.pback.run(&back));
        let frame = |t: usize| &p[3 * t.min(n - 1)..][..3];
        let (mut heads, mut input, mut acoustic) = (Heads::default(), vec![], vec![0.0; 3 * c]);
        if let Some(s) = &net.small {
            for l in &s.acoustic { h = l.run(&padded(&h, 3 * l.r * c)) }
            acoustic = net.last.run(h);
        } else {
            let (last, before) = net.acoustic.blocks.split_last().unwrap();
            input = net.acoustic.layers(h, before.len());
            heads = Heads::new(last, &input, net.acoustic.heads);
        }
        self.s = Speech {
            n,
            heads,
            input,
            near: vec![0.0; 3 * c],
            acoustic,
            pitch: (0..=n).map(|t| (frame(t)[0] as f64 + self.middle).clamp(self.lowest, self.highest)).collect(),
            voiced: (0..=n).map(|t| (1.0 / (1.0 + exp((-frame(t)[1] as f64).clamp(-80.0, 80.0)))) as f32).collect(),
            pulses: vec![0.0; FFT / 2],
            seen: net.layers.iter().map(|l| vec![0.0; 3 * l.r * l.dw.b.len()]).collect(),
            sum: vec![0.0; FFT],
            hiss: vec![0.0; FFT / 2],
            dice: self.seed.wrapping_mul(0x9e37_79b9) | 1,
            ..Default::default()
        };
        self.chain.reset();
        Ok(())
    }

    /// The next piece of sound; None at the end of the sentence.
    pub fn next(&mut self) -> Option<Vec<f32>> {
        while !self.s.done {
            let frames = if self.s.fed == 0 { self.first.max(1) + self.net.ahead + if self.dry { 0 } else { 2 } } else { self.piece.max(1) };
            let raw = self.vocode(frames);
            let out = if self.dry { raw } else { self.chain.run(&raw, self.s.done) };
            if !out.is_empty() { return Some(out) }
        }
        None
    }

    fn vocode(&mut self, m: usize) -> Vec<f32> {
        let (net, s, fourier) = (&self.net, &mut self.s, &mut self.fourier);
        let m = m.min(s.n - s.fed);
        let to = s.fed + m;
        while s.drawn < (to + 2).min(s.n) { draw(s) }
        s.pulses.resize(m * HOP + FFT, 0.0); // frame `to` begins at m * HOP
        let at = s.spectra.len() / SPEC;
        s.spectra.resize((at + m) * SPEC, 0.0);
        let mut quiet = vec![0.0; m * 2 * BINS];
        for t in 0..m {
            let row = &mut s.spectra[(at + t) * SPEC..][..SPEC];
            fourier.forward(&s.pulses[t * HOP..], row);
            for (q, r) in quiet[t * 2 * BINS..].iter_mut().zip(&row[..2 * BINS]) { *q = r * 0.05 }
        }
        s.pulses.drain(..m * HOP);
        if net.small.is_none() { net.acoustic(s, (to + 3).min(s.n)) }
        let mut x = net.input.as_ref().map_or_else(|| s.acoustic[..m * net.c].to_vec(), |l| l.run(&s.acoustic[..(m + 6) * net.c]));
        s.acoustic.drain(..m * net.c);
        if let Some(s) = &net.small { quiet = s.pulse.run(&quiet) }
        simd::add(&mut x, &net.pulse.run(&quiet));
        s.fed = to;
        for (l, seen) in net.layers.iter().zip(&mut s.seen) {
            let c = l.dw.b.len();
            seen.extend_from_slice(&x);
            if to == s.n { seen.resize(seen.len() + 3 * l.r * c, 0.0) }
            let n = (seen.len() / c).saturating_sub(6 * l.r);
            x = if n > 0 { l.run(seen) } else { vec![] };
            seen.drain(..n * c);
        }
        let x = net.last.run(x);
        let mut loud = net.hiss.as_ref().map(|l| l.run(&x));
        let mut o;
        if let (Some(s), Some(l)) = (&net.small, &mut loud) {
            o = net.head.run(&s.head.run(&x));
            *l = l.chunks_exact(net.hiss.as_ref().unwrap().o).flat_map(|l| s.bands.iter().map(|&(i, a)| l[i] * (1.0 - a) + l[i + 1] * a)).collect();
        } else { o = net.head.run(&x) }
        let n = o.len() / (4 * BINS);
        o.resize(o.len() + 8, 0.0);
        let (mut out, mut re, mut im, mut y) = (vec![], [0f32; BINS + 7], [0f32; BINS + 7], vec![0f32; FFT]);
        for t in 0..n {
            simd::spectrum(&o[t * 4 * BINS..], &s.spectra[t * SPEC..], self.quiet * s.voiced[s.made], &mut re, &mut im);
            if let Some(l) = &loud {
                while s.hiss.len() < FFT { let x = if s.hissed < s.n * HOP { noise(&mut s.dice) } else { 0.0 }; s.hiss.push(x); s.hissed += 1 }
                let mut z = [0f32; 2 * BINS];
                fourier.forward(&s.hiss, &mut z);
                s.hiss.drain(..HOP);
                let less = self.less_hiss * s.voiced[s.made];
                for k in 0..BINS {
                    let g = exp((l[t * BINS + k].clamp(-12.0, 4.0) - less) as f64) as f32;
                    re[k] += z[k] * g;
                    im[k] += z[BINS + k] * g;
                }
            }
            for k in [0, 1, BINS - 1] { (re[k], im[k]) = (0.0, 0.0) }
            y.fill(0.0);
            fourier.backward(&re, &im, &mut y);
            s.made += 1;
            give(s, &y, &fourier.window, &mut out);
            if s.made == s.n {
                // the last frame counts twice, as in training
                s.made += 1;
                give(s, &y, &fourier.window, &mut out);
                s.made += 1;
                give(s, &[0.0; FFT], &fourier.window, &mut out);
                s.done = true;
            }
        }
        s.spectra.drain(..n * SPEC);
        out
    }
}
impl Net {
    fn small(r: &mut pack::Reader, [heads, le, lp, la, lv, c, ff, dials]: [usize; 8], count: [usize; 3], b: &[u8]) -> Net {
        let [e, rh, rk, bands] = [0, 1, 2, 3].map(|i| b[i] as usize);
        let far = |code: u8, k: usize| 1usize << (code >> (2 * k) & 3); // how far the frames of a layer lie apart
        let mut ids = count.map(|n| r.tensor(n, e, 1));
        let mut join = Lin::read(r, e, c, 1);
        for t in &mut ids { *t = join.run(t); join.b.fill(0.0) }
        let (on_symbols, on_frames) = (r.tensor(c, dials, 1), r.tensor(c, dials, 1));
        let stack = |r: &mut pack::Reader, times: usize| {
            let t = Turned::read(r, times, c, dials);
            let (dw, up, down, qkv, out) = (Depthwise::read(r, c), Lin::read(r, c, ff, 1), Lin::read(r, ff, c, 1), Lin::read(r, c, 3 * c, 1), Lin::read(r, c, c, 1));
            let blocks = (0..times).map(|_| Block { n1: Norm::plain(c), qkv: qkv.clone(), out: out.clone(), n2: Norm::plain(c), dw: dw.clone(), up: up.clone(), down: down.clone() }).collect();
            (t, Stack { blocks, norm: Norm::plain(c), heads })
        };
        let layers = |r: &mut pack::Reader, times: usize, code: u8| {
            let t = Turned::read(r, times, c, dials);
            let (dw, up, down) = (Depthwise::read(r, c), Lin::read(r, c, ff, 1), Lin::read(r, ff, c, 1));
            (t, (0..times).map(|k| Layer { dw: dw.clone(), norm: Norm::plain(c), up: up.clone(), down: down.clone(), r: far(code, k) }).collect::<Vec<_>>())
        };
        let (t0, encoder) = stack(r, le);
        let (d1, d2, d3) = (Lin::joined(r, c), Lin::joined(r, c), Lin::read(r, c, 2, 1));
        let on_lengths = (Lin::bare(r, dials, 2, 1), d3.b.clone());
        let place = Lin::bare(r, 6, c, 1);
        let (t1, prosody) = stack(r, lp);
        let phead = Lin::read(r, c, 3, 1);
        let on_pitch = (Lin::bare(r, dials, 3, 1), phead.b.clone());
        let pback = Lin::read(r, 3, c, 1);
        let (t2, acoustic) = layers(r, la, b[5]);
        let (first, pulse) = (Lin::bare(r, 2 * BINS, rh, 1), Lin::read(r, rh, c, 1));
        let (t3, layers) = layers(r, lv, b[6]);
        let (narrow, head, hiss) = (Lin::bare(r, c, rk, 1), Lin::read(r, rk, 4 * BINS, 1), Lin::read(r, c, bands, 1));
        // bands evenly spaced in mel
        let mel = |f: f64| ln(1.0 + f / 700.0);
        let top = mel(RATE as f64 / 2.0);
        let bands = (0..BINS).map(|k| { let p = mel(k as f64 * RATE as f64 / FFT as f64) / top * (bands - 1) as f64; let i = (p as usize).min(bands - 2); (i, (p - i as f64) as f32) }).collect();
        Net { ids, count, c, dials, on_symbols, on_frames, encoder, d1, dn1: Norm::plain(c), d2, dn2: Norm::plain(c), d3, place, prosody, phead, pback,
            acoustic: Stack { blocks: vec![], norm: Norm::plain(c), heads }, input: None, pulse, ahead: 2 + layers.iter().map(|l| 3 * l.r).sum::<usize>(), layers, last: Norm::plain(c), head, hiss: Some(hiss),
            small: Some(Small { turned: [t0, t1, t2, t3], acoustic, dials: [on_lengths, on_pitch], pulse: first, head: narrow, bands, space: b[4] }) }
    }
    /// The small kind: sets every scale and shift for these dials.
    fn turn(&mut self, control: &[f32]) {
        let Some(s) = &mut self.small else { return };
        for (t, stack) in s.turned.iter().zip([&mut self.encoder, &mut self.prosody]) {
            for (k, b) in stack.blocks.iter_mut().enumerate() { (b.n1, b.n2) = (t.norm(k, control), t.norm(k, control)) }
        }
        for (t, layers) in s.turned[2..].iter().zip([&mut s.acoustic, &mut self.layers]) {
            for (k, l) in layers.iter_mut().enumerate() { l.norm = t.norm(k, control) }
        }
        for ((dials, plain), l) in s.dials.iter().zip([&mut self.d3, &mut self.phead]) {
            l.b.copy_from_slice(plain);
            simd::add(&mut l.b[..dials.o], &dials.run(control));
        }
    }
    /// The last acoustic layer, up to frame `to`: the first sound does not wait for all of it.
    fn acoustic(&self, s: &mut Speech, to: usize) {
        let (b, c, k) = (self.acoustic.blocks.last().unwrap(), self.c, to - s.ready);
        let seen = (to + 3).min(s.n);
        if seen > s.attended {
            let mut y = b.out.run(&s.heads.run(s.attended, seen));
            simd::add(&mut y, &s.input[s.attended * c..seen * c]);
            s.near.extend(b.n2.run(y.clone()));
            s.wait.extend(y);
            s.attended = seen;
            if seen == s.n { s.near.resize(s.near.len() + 3 * c, 0.0) }
        }
        if k > 0 {
            let mut y: Vec<f32> = s.wait.drain(..k * c).collect();
            simd::add(&mut y, &b.local(&s.near[..(k + 6) * c]));
            s.near.drain(..k * c);
            s.acoustic.extend(self.acoustic.norm.run(y));
            s.ready = to;
            if to == s.n { s.acoustic.resize(s.acoustic.len() + 3 * c, 0.0) }
        }
    }
}
/// white noise; its spectrum under the window has power 1 (384 = sum of the squared window), evenly spread instead of normal: a bin adds up 1024 of them
fn noise(d: &mut u32) -> f32 {
    *d ^= *d << 13;
    *d ^= *d >> 17;
    *d ^= *d << 5;
    (*d as i32) as f32 * (1.7320508 / 2147483648.0 / 19.595918)
}
/// adds frame `made` - 1 to the sum and gives out the hop that no later frame touches
fn give(s: &mut Speech, y: &[f32], window: &[f32], out: &mut Vec<f32>) {
    simd::add(&mut s.sum, y);
    if s.made > 2 {
        let parts = if s.made == 3 { 3 } else { 4 };
        out.extend((0..HOP).map(|i| s.sum[i] / (0..parts).map(|k| window[k * HOP + i] * window[k * HOP + i]).sum::<f32>()));
    }
    s.sum.drain(..HOP);
    s.sum.resize(FFT, 0.0);
}
/// the pulses of one more frame
fn draw(s: &mut Speech) {
    let t = s.drawn;
    let (mut a, mut c, mut p, mut w, mut h, mut g) = ([0f32; HOP], [0f32; HOP], [0f32; HOP], [0f32; HOP], [0f32; HOP], [0f32; HOP]);
    let mut hz = exp(s.pitch[t]);
    let rise = exp((s.pitch[t + 1] - s.pitch[t]) / HOP as f64);
    let around = |x: f64| { let x = x - x as i32 as f64; (if x > 0.5 { x - 1.0 } else { x }) as f32 };
    for i in 0..HOP {
        s.phase += hz / RATE as f64;
        s.phase -= s.phase as i32 as f64;
        let all = (0.47 * RATE as f64 / hz).max(1.0);
        let whole = all as i32 as f64;
        // near a whole turn both sines go to 0; their ratio stays right
        let mut q = if s.phase > 0.5 { s.phase - 1.0 } else { s.phase };
        if q.abs() < 1e-7 { q = 1e-7 }
        p[i] = q as f32;
        let r = q + if q < 0.0 { 1.0 } else { 0.0 };
        let turn = if q < 0.0 { 0.5 } else { 0.0 };
        a[i] = around((whole + 0.5) * r + turn);
        c[i] = around((whole + 1.0) * r);
        (w[i], h[i]) = (whole as f32, all as f32);
        let f = i as f32 / HOP as f32;
        g[i] = s.voiced[t] * (1.0 - f) + s.voiced[t + 1] * f;
        hz *= rise;
    }
    let at = s.pulses.len();
    s.pulses.resize(at + HOP, 0.0);
    simd::pulses(&a, &c, &p, &w, &h, &g, &mut s.pulses[at..]);
    s.drawn += 1;
}
