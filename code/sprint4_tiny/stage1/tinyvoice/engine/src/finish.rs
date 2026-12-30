//! The finish: tone, a gentle compressor and a small room in stereo, for the sound a voice gives. A choice of the listener, off unless asked for; the voice itself stays as it is.
//! One `Finish` goes over all the sentences of a text, so the room does not break off between them.
//! Trial and reasons: sprint5_expressive/polish/fx.py ("room"); this gives the same sums on a stream, with fixed levels instead of levels measured over a whole clip.
use crate::fx::{filter, Curve, Limiter};
use alloc::{vec, vec::Vec};

const UP: f64 = 0.9948052065178371; // the follower rises in 8 ms
const DOWN: f64 = 0.9997024252365363; // and falls in 140 ms
const ROOM: [Curve; 2] = [[0.960085758052, -1.920171516105, 0.960085758052, -1.918578196844, 0.921764835366], [0.16747402345, 0.3349480469, 0.16747402345, -0.556998481258, 0.226894575058]]; // the room hears 220 Hz to 4.2 kHz
const EARLY: [[(usize, f64); 5]; 2] = [
    [(170, 0.094120692), (285, -0.06865274), (415, 0.057579718), (568, -0.044292091), (751, 0.033219068)],
    [(208, 0.093114668), (319, 0.069836001), (477, -0.058196668), (650, 0.044229467), (880, -0.032590134)],
]; // the first echoes, left and right: delay in samples, size; together 17 dB under the voice
const LINES: [(usize, f64, f64); 8] = [(1009, 0.43615701, 1.0), (1171, 0.381755862, -1.0), (1327, 0.335792838, 1.0), (1493, 0.292944747, 1.0), (1657, 0.255984863, -1.0), (1811, 0.225535175, 1.0), (1979, 0.196432926, -1.0), (2137, 0.172498655, -1.0)]; // the tail: length, loss for 60 dB in 0.35 s, sign of what goes in
const LATE: usize = 432; // the tail begins 18 ms later
const DAMP: f64 = 0.32;
const REST: usize = 12000; // the room rings on for 0.5 s after the end
const MEMORY: usize = 1024; // a power of two over all delays of EARLY and LATE

/// natural logarithm for x > 0, to about 1e-8
fn ln(x: f64) -> f64 {
    let b = x.to_bits();
    let (mut e, mut m) = ((b >> 52) as i64 - 1023, f64::from_bits(b & 0xf_ffff_ffff_ffff | 1023 << 52)); // x = m * 2^e, 1 <= m < 2
    if m > core::f64::consts::SQRT_2 { (e, m) = (e + 1, m / 2.0) }
    let s = (m - 1.0) / (m + 1.0);
    let q = s * s;
    e as f64 * core::f64::consts::LN_2 + 2.0 * s * (1.0 + q * (1.0 / 3.0 + q * (0.2 + q * (1.0 / 7.0 + q * (1.0 / 9.0 + q / 11.0)))))
}

pub struct Finish {
    into: f64, // the voice to the level at which the compressor works
    out: f64,  // and back
    tail: f64,
    tone: Vec<(Curve, [f64; 2])>,
    level: f64,
    room: [[f64; 2]; 2],
    heard: Vec<f64>, // what the room heard last, a ring
    lines: [Vec<f64>; 8],
    damp: [f64; 8],
    at: usize,
    limit: Limiter<2>,
}
impl Finish {
    /// settings: level in, level out, size of the tail, then b0 b1 b2 a1 a2 for each filter of the tone. None if they make no sense.
    pub fn new(settings: &[f64]) -> Option<Finish> {
        if settings.len() < 3 || (settings.len() - 3) % 5 != 0 || settings.iter().any(|v| !v.is_finite()) { return None }
        let mut limit = Limiter::<2>::default();
        limit.ceiling = 0.8912;
        limit.reset();
        let tone = settings[3..].chunks_exact(5).map(|c| (core::array::from_fn(|i| c[i]), [0.0; 2])).collect();
        Some(Finish { into: settings[0], out: settings[1], tail: settings[2], tone, level: 0.0, room: [[0.0; 2]; 2], heard: vec![0.0; MEMORY], lines: LINES.map(|l| vec![0.0; l.0]), damp: [0.0; 8], at: 0, limit })
    }
    /// Sound in; left and right, one after the other, out, 20 ms late. `end`: also the rest and the room after it.
    pub fn run(&mut self, dry: &[f32], end: bool) -> Vec<f32> {
        let mut out = Vec::with_capacity(2 * dry.len());
        for x in dry.iter().map(|&v| v as f64).chain((0..if end { REST + 480 } else { 0 }).map(|_| 0.0)) {
            let x = self.one(x);
            if let Some(y) = self.limit.run(x) { out.extend(y) }
        }
        self.limit.trim();
        out
    }
    fn one(&mut self, x: f64) -> [f64; 2] {
        let mut x = self.tone.iter_mut().fold(x * self.into, |x, (f, z)| filter(f, z, x));
        let p = x * x;
        let k = if p > self.level { UP } else { DOWN };
        self.level = k * self.level + (1.0 - k) * p;
        if self.level > 1e-3 { // 4 dB under the threshold of -26 dB: from here the knee, over 4 dB above it the ratio of 1.8
            let over = 10.0 / core::f64::consts::LN_10 * ln(self.level) + 26.0;
            let down = if over > 4.0 { over } else { (over + 4.0) * (over + 4.0) / 16.0 } * (1.0 - 1.0 / 1.8);
            x *= crate::exp(-down * core::f64::consts::LN_10 / 20.0);
        }
        let s = ROOM.iter().zip(&mut self.room).fold(x, |s, (f, z)| filter(f, z, s));
        self.heard[self.at % MEMORY] = s;
        let ago = |d: usize| self.heard[self.at.wrapping_sub(d) % MEMORY];
        let mut y = EARLY.map(|c| x + c.iter().map(|&(d, g)| g * ago(d)).sum::<f64>());
        let late = ago(LATE);
        let mut f = [0.0; 8];
        for i in 0..8 {
            self.damp[i] = (1.0 - DAMP) * self.lines[i][self.at % LINES[i].0] + DAMP * self.damp[i];
            y[i % 2] += self.tail * self.damp[i];
            f[i] = LINES[i].1 * self.damp[i];
        }
        let mean = f.iter().sum::<f64>() / 4.0;
        for i in 0..8 { self.lines[i][self.at % LINES[i].0] = f[i] - mean + LINES[i].2 * late }
        self.at += 1;
        y.map(|v| v * self.out)
    }
}
