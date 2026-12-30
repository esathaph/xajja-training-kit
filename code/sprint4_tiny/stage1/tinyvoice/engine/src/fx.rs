//! What a listener gets: room, level, limiter, on a stream. Same sums as stage1/voicefx, but the level is one fixed gain per voice.
use alloc::{vec, vec::Vec};
const SPAN: usize = 480; // the limiter looks 20 ms ahead

#[derive(Clone, Default)]
pub struct Chain {
    pub filters: [[f64; 5]; 2], // low-pass, high-pass: b0 b1 b2 a1 a2
    pub taps: Vec<(usize, f64)>, // delay in samples, size
    pub gain: f64,
    pub ceiling: f64,
    z: [[f64; 2]; 2],
    wet: Vec<f64>, // the last samples of the filtered sound
    x: Vec<f64>,   // not yet given out
    need: Vec<f64>, // gain each sample needs, from 2 * SPAN before the first of x (as low looks SPAN back)
    low: Vec<f64>, // smallest need of the SPAN + 1 samples up to here, from the first of x
    least: (f64, usize), // smallest need in the window, how many samples ago
    hot: usize,    // samples since the last one that was too loud
    window: Vec<f64>,
}
impl Chain {
    pub fn reset(&mut self) {
        self.z = Default::default();
        self.wet = vec![0.0; self.taps.iter().map(|t| t.0).max().unwrap_or(0)];
        self.need = vec![1.0; SPAN];
        (self.x, self.low, self.least, self.hot) = (vec![], vec![], (1.0, 0), usize::MAX / 2);
        if self.window.is_empty() {
            let (s, c) = crate::sin_cos(core::f64::consts::TAU / (SPAN + 2) as f64);
            let (mut a, mut b) = (1.0, 0.0);
            for _ in 0..=SPAN {
                (a, b) = (a * c - b * s, a * s + b * c);
                self.window.push(0.5 - 0.5 * a);
            }
            let sum: f64 = self.window.iter().sum();
            self.window.iter_mut().for_each(|w| *w /= sum);
        }
    }
    fn take(&mut self, dry: f64) {
        let mut w = dry;
        for (f, z) in self.filters.iter().zip(&mut self.z) {
            let y = f[0] * w + z[0];
            *z = [f[1] * w - f[3] * y + z[1], f[2] * w - f[4] * y];
            w = y;
        }
        let n = self.wet.len();
        let echo: f64 = self.taps.iter().map(|&(d, g)| if d == 0 { w * g } else { self.wet[n - d] * g }).sum();
        self.wet.push(w);
        let x = (dry + echo) * self.gain;
        let need = if x.abs() > self.ceiling { self.ceiling / x.abs() } else { 1.0 };
        self.hot = if need < 1.0 { 0 } else { self.hot + 1 };
        self.x.push(x);
        self.need.push(need);
        self.least.1 += 1;
        if need <= self.least.0 {
            self.least = (need, 0);
        } else if self.least.1 > SPAN {
            let w = &self.need[self.need.len() - SPAN - 1..];
            self.least = w.iter().enumerate().fold((2.0, 0), |m, (i, &v)| if v <= m.0 { (v, SPAN - i) } else { m });
        }
        self.low.push(self.least.0);
    }
    /// Sound in, sound out; the output is 20 ms late. `end`: also the rest and the echo.
    pub fn run(&mut self, dry: &[f32], end: bool) -> Vec<f32> {
        let mut out = Vec::with_capacity(dry.len() + 2 * SPAN);
        let tail = if end { self.wet.len() + SPAN } else { 0 };
        for x in dry.iter().map(|&v| v as f64).chain((0..tail).map(|_| 0.0)) {
            self.take_and_give(x, &mut out);
        }
        // the queues are cut now and then, not at every sample
        let keep = |v: &mut Vec<f64>, n: usize| { let cut = v.len().saturating_sub(n); v.drain(..cut); };
        keep(&mut self.wet, self.taps.iter().map(|t| t.0).max().unwrap_or(0));
        keep(&mut self.need, SPAN);
        keep(&mut self.x, SPAN);
        keep(&mut self.low, SPAN);
        out
    }
    fn take_and_give(&mut self, dry: f64, out: &mut Vec<f32>) {
        self.take(dry);
        if let Some(i) = self.x.len().checked_sub(SPAN + 1) {
            let g = if self.hot > 2 * SPAN { 1.0 } else { self.low[i..].iter().zip(&self.window).map(|(a, b)| a * b).sum() };
            out.push((self.x[i] * g) as f32);
        }
    }
}
