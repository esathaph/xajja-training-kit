//! The number work, written once over a small vector type: AVX2 with FMA (found when the program runs), WebAssembly simd128, or plain arrays.
pub trait Vector: Copy {
    const L: usize;
    unsafe fn set(x: f32) -> Self;
    unsafe fn ld(p: *const f32) -> Self;
    unsafe fn st(self, p: *mut f32);
    unsafe fn add(self, b: Self) -> Self;
    unsafe fn sub(self, b: Self) -> Self;
    unsafe fn mul(self, b: Self) -> Self;
    unsafe fn div(self, b: Self) -> Self;
    unsafe fn max(self, b: Self) -> Self;
    unsafe fn min(self, b: Self) -> Self;
    unsafe fn sqrt(self) -> Self;
    /// self + a * b
    unsafe fn mla(self, a: Self, b: Self) -> Self;
    /// the bits moved up by 23 places
    unsafe fn shl23(self) -> Self;
}

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub struct Avx(__m256);
#[cfg(target_arch = "x86_64")]
#[rustfmt::skip]
impl Vector for Avx {
    const L: usize = 8;
    #[inline(always)] unsafe fn set(x: f32) -> Self { Avx(_mm256_set1_ps(x)) }
    #[inline(always)] unsafe fn ld(p: *const f32) -> Self { Avx(_mm256_loadu_ps(p)) }
    #[inline(always)] unsafe fn st(self, p: *mut f32) { _mm256_storeu_ps(p, self.0) }
    #[inline(always)] unsafe fn add(self, b: Self) -> Self { Avx(_mm256_add_ps(self.0, b.0)) }
    #[inline(always)] unsafe fn sub(self, b: Self) -> Self { Avx(_mm256_sub_ps(self.0, b.0)) }
    #[inline(always)] unsafe fn mul(self, b: Self) -> Self { Avx(_mm256_mul_ps(self.0, b.0)) }
    #[inline(always)] unsafe fn div(self, b: Self) -> Self { Avx(_mm256_div_ps(self.0, b.0)) }
    #[inline(always)] unsafe fn max(self, b: Self) -> Self { Avx(_mm256_max_ps(self.0, b.0)) }
    #[inline(always)] unsafe fn min(self, b: Self) -> Self { Avx(_mm256_min_ps(self.0, b.0)) }
    #[inline(always)] unsafe fn sqrt(self) -> Self { Avx(_mm256_sqrt_ps(self.0)) }
    #[inline(always)] unsafe fn mla(self, a: Self, b: Self) -> Self { Avx(_mm256_fmadd_ps(a.0, b.0, self.0)) }
    #[inline(always)] unsafe fn shl23(self) -> Self { Avx(_mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_castps_si256(self.0)))) }
}

#[cfg(target_arch = "wasm32")]
use core::arch::wasm32::*;
#[cfg(target_arch = "wasm32")]
pub type Base = v128;
#[cfg(target_arch = "wasm32")]
#[rustfmt::skip]
impl Vector for v128 {
    const L: usize = 4;
    #[inline(always)] unsafe fn set(x: f32) -> Self { f32x4_splat(x) }
    #[inline(always)] unsafe fn ld(p: *const f32) -> Self { v128_load(p as *const v128) }
    #[inline(always)] unsafe fn st(self, p: *mut f32) { v128_store(p as *mut v128, self) }
    #[inline(always)] unsafe fn add(self, b: Self) -> Self { f32x4_add(self, b) }
    #[inline(always)] unsafe fn sub(self, b: Self) -> Self { f32x4_sub(self, b) }
    #[inline(always)] unsafe fn mul(self, b: Self) -> Self { f32x4_mul(self, b) }
    #[inline(always)] unsafe fn div(self, b: Self) -> Self { f32x4_div(self, b) }
    #[inline(always)] unsafe fn max(self, b: Self) -> Self { f32x4_pmax(self, b) }
    #[inline(always)] unsafe fn min(self, b: Self) -> Self { f32x4_pmin(self, b) }
    #[inline(always)] unsafe fn sqrt(self) -> Self { f32x4_sqrt(self) }
    #[inline(always)] unsafe fn mla(self, a: Self, b: Self) -> Self { f32x4_add(self, f32x4_mul(a, b)) }
    #[inline(always)] unsafe fn shl23(self) -> Self { i32x4_shl(self, 23) }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
pub struct Base([f32; 4]);
#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn each(a: Base, b: Base, f: impl Fn(f32, f32) -> f32) -> Base {
    Base([f(a.0[0], b.0[0]), f(a.0[1], b.0[1]), f(a.0[2], b.0[2]), f(a.0[3], b.0[3])])
}
#[cfg(not(target_arch = "wasm32"))]
#[rustfmt::skip]
impl Vector for Base {
    const L: usize = 4;
    #[inline(always)] unsafe fn set(x: f32) -> Self { Base([x; 4]) }
    #[inline(always)] unsafe fn ld(p: *const f32) -> Self { Base((p as *const [f32; 4]).read_unaligned()) }
    #[inline(always)] unsafe fn st(self, p: *mut f32) { (p as *mut [f32; 4]).write_unaligned(self.0) }
    #[inline(always)] unsafe fn add(self, b: Self) -> Self { each(self, b, |a, b| a + b) }
    #[inline(always)] unsafe fn sub(self, b: Self) -> Self { each(self, b, |a, b| a - b) }
    #[inline(always)] unsafe fn mul(self, b: Self) -> Self { each(self, b, |a, b| a * b) }
    #[inline(always)] unsafe fn div(self, b: Self) -> Self { each(self, b, |a, b| a / b) }
    #[inline(always)] unsafe fn max(self, b: Self) -> Self { each(self, b, |a, b| if a > b { a } else { b }) }
    #[inline(always)] unsafe fn min(self, b: Self) -> Self { each(self, b, |a, b| if a < b { a } else { b }) }
    #[inline(always)] unsafe fn sqrt(self) -> Self { each(self, self, |a, _| a.sqrt()) }
    #[inline(always)] unsafe fn mla(self, a: Self, b: Self) -> Self { self.add(a.mul(b)) }
    #[inline(always)] unsafe fn shl23(self) -> Self { each(self, self, |a, _| f32::from_bits(a.to_bits() << 23)) }
}

/// one number at a time, for the first steps of the FFT
#[rustfmt::skip]
impl Vector for f32 {
    const L: usize = 1;
    #[inline(always)] unsafe fn set(x: f32) -> Self { x }
    #[inline(always)] unsafe fn ld(p: *const f32) -> Self { *p }
    #[inline(always)] unsafe fn st(self, p: *mut f32) { *p = self }
    #[inline(always)] unsafe fn add(self, b: Self) -> Self { self + b }
    #[inline(always)] unsafe fn sub(self, b: Self) -> Self { self - b }
    #[inline(always)] unsafe fn mul(self, b: Self) -> Self { self * b }
    #[inline(always)] unsafe fn div(self, b: Self) -> Self { self / b }
    #[inline(always)] unsafe fn max(self, b: Self) -> Self { if self > b { self } else { b } }
    #[inline(always)] unsafe fn min(self, b: Self) -> Self { if self < b { self } else { b } }
    #[inline(always)] unsafe fn sqrt(self) -> Self { unreachable!() }
    #[inline(always)] unsafe fn mla(self, a: Self, b: Self) -> Self { self + a * b }
    #[inline(always)] unsafe fn shl23(self) -> Self { f32::from_bits(self.to_bits() << 23) }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn avx() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}
/// Outputs are computed in groups of this many; the weights are stored in the same order.
pub fn panel() -> usize {
    #[cfg(target_arch = "x86_64")]
    if avx() {
        return 2 * Avx::L;
    }
    2 * Base::L
}
macro_rules! simd {
    ($($(#[$m:meta])* fn $n:ident<$v:ident>($($a:ident: $t:ty),*) $b:block)*) => {$(
        $(#[$m])*
        pub fn $n($($a: $t),*) {
            #[inline(always)]
            unsafe fn go<$v: Vector>($($a: $t),*) $b
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma")]
                unsafe fn wide($($a: $t),*) { go::<Avx>($($a),*) }
                if avx() { return unsafe { wide($($a),*) } }
            }
            unsafe { go::<Base>($($a),*) }
        }
    )*};
}

/// half to even
pub fn round(x: f32) -> f32 {
    x + BIG - BIG
}
pub fn sqrt(x: f32) -> f32 {
    let mut a = [0f32; 4];
    unsafe { Base::set(x).sqrt().st(a.as_mut_ptr()) }
    a[0]
}

const BIG: f32 = 12582912.0; // 1.5 * 2^23: adding and taking it away again rounds to a whole number
/// a + b x + c x^2 ...
macro_rules! poly {
    ($x:expr, $a:expr) => { V::set($a) };
    ($x:expr, $a:expr, $($c:expr),+) => { V::set($a).mla(poly!($x, $($c),+), $x) };
}
#[inline(always)]
unsafe fn exp<V: Vector>(x: V) -> V {
    let x = x.max(V::set(-87.0)).min(V::set(88.0));
    let n = V::set(BIG).mla(x, V::set(1.442_695)).sub(V::set(BIG));
    let r = x.mla(n, V::set(-0.693_359_4)).mla(n, V::set(2.121_944_4e-4));
    let p = poly!(r, 1.0, 1.0, 5e-1, 1.666_666_5e-1, 4.166_579_6e-2, 8.333_452e-3, 1.398_2e-3, 1.987_569_1e-4);
    p.mul(n.add(V::set(BIG + 127.0)).shl23())
}
/// sin(x) for h = 0, cos(x) for h = 0.5
#[inline(always)]
unsafe fn sin<V: Vector>(x: V, h: f32) -> V {
    let k = x.mul(V::set(core::f32::consts::FRAC_1_PI)).sub(V::set(h)).add(V::set(BIG)).sub(V::set(BIG));
    let half = k.mul(V::set(0.5));
    let odd = half.sub(half.add(V::set(BIG)).sub(V::set(BIG)));
    let q = k.add(V::set(h));
    let r = x.mla(q, V::set(-3.140625)).mla(q, V::set(-9.676_536e-4));
    let s = r.mul(poly!(r.mul(r), 1.0, -0.166_666_67, 8.333_331e-3, -1.984_087_4e-4, 2.752_556_2e-6, -2.388_986e-8));
    let sign = if h == 0.0 { V::set(1.0).mla(odd.mul(odd), V::set(-8.0)) } else { V::set(-1.0).mla(odd.mul(odd), V::set(8.0)) };
    s.mul(sign)
}
#[inline(always)]
unsafe fn sum<V: Vector>(v: V) -> f32 {
    let mut a = [0f32; 8];
    v.st(a.as_mut_ptr());
    let mut s = 0.0;
    for x in a {
        s += x
    }
    s
}

#[inline(always)]
unsafe fn rows<V: Vector, const R: usize>(x: *const f32, step: usize, m: usize, w: *const f32, b: *const f32) -> [[V; 2]; R] {
    let mut a = [[V::ld(b), V::ld(b.add(V::L))]; R];
    for c in 0..m {
        let (w0, w1) = (V::ld(w.add(2 * V::L * c)), V::ld(w.add(2 * V::L * c + V::L)));
        // written out, as the size setting of the web build does not unroll loops
        macro_rules! row { ($($r:expr),*) => { $(if $r < R {
            let e = V::set(*x.add($r * step + c));
            a[$r % R] = [a[$r % R][0].mla(e, w0), a[$r % R][1].mla(e, w1)];
        })* } }
        row!(0, 1, 2, 3);
    }
    a
}
#[inline(always)]
unsafe fn put<V: Vector, const R: usize>(a: [[V; 2]; R], y: *mut f32, o: usize, n: usize) {
    for r in 0..R {
        if n >= 2 * V::L {
            a[r][0].st(y.add(r * o));
            a[r][1].st(y.add(r * o + V::L));
        } else {
            let mut t = [0f32; 16];
            a[r][0].st(t.as_mut_ptr());
            a[r][1].st(t.as_mut_ptr().add(V::L));
            for i in 0..n {
                *y.add(r * o + i) = t[i];
            }
        }
    }
}

simd! {
    /// y (rows of `o`) = b + x * w; a row of x has `m` numbers, the next row starts `step` further
    fn matmul<V>(x: &[f32], step: usize, m: usize, w: &[f32], b: &[f32], o: usize, y: &mut [f32]) {
        let (n, p) = (y.len() / o, 2 * V::L);
        assert!(n == 0 || x.len() >= (n - 1) * step + m && w.len() >= o.div_ceil(p) * p * m && b.len() >= o.div_ceil(p) * p);
        let (x, y) = (x.as_ptr(), y.as_mut_ptr());
        for k in 0..o.div_ceil(p) {
            let (w, b, left) = (w.as_ptr().add(k * p * m), b.as_ptr().add(k * p), o - k * p);
            let mut t = 0;
            while t + 4 <= n {
                put(rows::<V, 4>(x.add(t * step), step, m, w, b), y.add(t * o + k * p), o, left);
                t += 4;
            }
            while t < n {
                put(rows::<V, 1>(x.add(t * step), step, m, w, b), y.add(t * o + k * p), o, left);
                t += 1;
            }
        }
    }
    /// each channel on its own: 7 (or `k`) neighbouring frames of x to one of y
    fn depthwise<V>(x: &[f32], w: &[f32], b: &[f32], y: &mut [f32]) {
        let c = b.len();
        let k = w.len() / c;
        assert!(c % V::L == 0 && x.len() >= y.len() + (k - 1) * c);
        for t in 0..y.len() / c {
            for e in (0..c).step_by(V::L) {
                let mut a = V::ld(b.as_ptr().add(e));
                for j in 0..k {
                    a = a.mla(V::ld(x.as_ptr().add((t + j) * c + e)), V::ld(w.as_ptr().add(j * c + e)));
                }
                a.st(y.as_mut_ptr().add(t * c + e));
            }
        }
    }
    fn norm<V>(x: &mut [f32], w: &[f32], b: &[f32]) {
        let c = w.len();
        assert!(c % V::L == 0 && b.len() == c);
        for r in x.chunks_exact_mut(c) {
            let p = r.as_mut_ptr();
            let mut m = V::set(0.0);
            for e in (0..c).step_by(V::L) { m = m.add(V::ld(p.add(e))) }
            let m = V::set(sum(m) / c as f32);
            let mut v = V::set(0.0);
            for e in (0..c).step_by(V::L) { let d = V::ld(p.add(e)).sub(m); v = v.mla(d, d) }
            let s = V::set(1.0).div(V::set(sum(v) / c as f32 + 1e-5).sqrt());
            for e in (0..c).step_by(V::L) {
                V::ld(b.as_ptr().add(e)).mla(V::ld(p.add(e)).sub(m).mul(s), V::ld(w.as_ptr().add(e))).st(p.add(e));
            }
        }
    }
    /// x * Phi(x); the complement of the error function as in Numerical Recipes (relative error below 1.2e-7)
    fn gelu<V>(x: &mut [f32]) {
        assert!(x.len() % V::L == 0);
        for i in (0..x.len()).step_by(V::L) {
            let p = x.as_mut_ptr().add(i);
            let v = V::ld(p);
            let z = v.max(V::set(0.0).sub(v)).mul(V::set(core::f32::consts::FRAC_1_SQRT_2));
            let t = V::set(1.0).div(V::set(1.0).mla(z, V::set(0.5)));
            let q = poly!(t, -1.265_512_2, 1.000_023_7, 0.374_091_96, 0.096_784_18, -0.186_288_06, 0.278_868_07, -1.135_204, 1.488_515_9, -0.822_152_23, 0.170_872_77);
            // v * (1 - e) above 0 and v * e below it, e = half of erfc(|v| / sqrt 2)
            let e = t.mul(exp(q.sub(z.mul(z)))).mul(V::set(0.5));
            v.max(V::set(0.0)).sub(v.max(V::set(0.0).sub(v)).mul(e)).st(p);
        }
    }
    /// rows of `o` numbers, of which the first `n` count: exp, and divided by their sum
    fn softmax<V>(x: &mut [f32], o: usize) {
        assert!(o % V::L == 0);
        for r in x.chunks_exact_mut(o) {
            let p = r.as_mut_ptr();
            let mut m = V::set(-1e30);
            for e in (0..o).step_by(V::L) { m = m.max(V::ld(p.add(e))) }
            let mut a = [-1e30f32; 8];
            m.st(a.as_mut_ptr());
            let m = V::set(a.iter().fold(-1e30, |p, &q| if q > p { q } else { p }));
            let mut s = V::set(0.0);
            for e in (0..o).step_by(V::L) { let v = exp(V::ld(p.add(e)).sub(m)); v.st(p.add(e)); s = s.add(v) }
            let s = V::set(1.0 / sum(s));
            for e in (0..o).step_by(V::L) { V::ld(p.add(e)).mul(s).st(p.add(e)) }
        }
    }
    /// x += y
    fn add<V>(x: &mut [f32], y: &[f32]) {
        assert!(x.len() == y.len());
        let l = x.len() / V::L * V::L;
        for i in (0..l).step_by(V::L) { V::ld(x.as_ptr().add(i)).add(V::ld(y.as_ptr().add(i))).st(x.as_mut_ptr().add(i)) }
        for i in l..x.len() { x[i] += y[i] }
    }
    /// One hop of band-limited pulses. `a`: (whole + 1/2) * phase, `c`: (whole + 1) * phase, `p`: phase, all in turns around 0; `w`: number of
    /// whole harmonics, `h`: harmonics with the fraction, `g`: loudness.
    fn pulses<V>(a: &[f32; 256], c: &[f32; 256], p: &[f32; 256], w: &[f32; 256], h: &[f32; 256], g: &[f32; 256], y: &mut [f32]) {
        assert!(y.len() == 256);
        let turn = V::set(core::f32::consts::TAU);
        for i in (0..256).step_by(V::L) {
            let l = |x: &[f32; 256]| V::ld(x.as_ptr().add(i));
            let den = sin(l(p).mul(V::set(core::f32::consts::PI)), 0.0).mul(V::set(2.0));
            let core = sin(l(a).mul(turn), 0.0).div(den).sub(V::set(0.5));
            core.mla(l(h).sub(l(w)), sin(l(c).mul(turn), 0.5)).mul(V::set(2.0).div(l(h)).sqrt()).mul(l(g)).st(y.as_mut_ptr().add(i));
        }
    }
    /// The last step of the vocoder for one frame. o: size and turn of the filter on the pulses, log size and phase of the noise, 513 each; s: spectrum of
    /// the pulses (513 real, 513 imaginary); cut: what is taken from the log size of the noise. re and im have 520 places, those from 513 on are waste.
    fn spectrum<V>(o: &[f32], s: &[f32], cut: f32, re: &mut [f32], im: &mut [f32]) {
        const B: usize = 513;
        assert!(o.len() >= 4 * B + 8 && s.len() >= 2 * B + 8 && re.len() >= B + 7 && im.len() >= B + 7);
        let (o, s, lo, hi) = (o.as_ptr(), s.as_ptr(), V::set(-12.0), V::set(4.0));
        for k in (0..B).step_by(V::L) {
            let m = exp(V::ld(o.add(k)).max(lo).min(hi));
            let ph = V::ld(o.add(B + k));
            let (c, d) = (m.mul(sin(ph, 0.5)), m.mul(sin(ph, 0.0)));
            let r = exp(V::ld(o.add(2 * B + k)).max(lo).min(hi).sub(V::set(cut)));
            let ph = V::ld(o.add(3 * B + k));
            let (a, b) = (V::ld(s.add(k)), V::ld(s.add(B + k)));
            a.mul(c).sub(b.mul(d)).mla(r, sin(ph, 0.5)).st(re.as_mut_ptr().add(k));
            a.mul(d).add(b.mul(c)).mla(r, sin(ph, 0.0)).st(im.as_mut_ptr().add(k));
        }
    }
    /// Radix-2 FFT in place, input already in bit-reversed order. tw: for half lengths 1, 2, 4 ... the cosines and then the sines (forward).
    fn fft<V>(re: &mut [f32], im: &mut [f32], tw: &[f32]) {
        let n = re.len();
        assert!(im.len() == n && tw.len() >= 2 * (n - 1));
        let (mut h, mut t) = (1, tw.as_ptr());
        while h < n {
            for s in (0..n).step_by(2 * h) {
                let (r, i) = (re.as_mut_ptr().add(s), im.as_mut_ptr().add(s));
                if h < V::L { turn::<f32>(r, i, h, t) } else { turn::<V>(r, i, h, t) }
            }
            t = t.add(2 * h);
            h *= 2;
        }
    }
}
#[inline(always)]
unsafe fn turn<V: Vector>(r: *mut f32, i: *mut f32, h: usize, t: *const f32) {
    for k in (0..h).step_by(V::L) {
        let (c, d) = (V::ld(t.add(k)), V::ld(t.add(h + k)));
        let (a, b) = (V::ld(r.add(h + k)), V::ld(i.add(h + k)));
        let (x, y) = (a.mul(c).sub(b.mul(d)), a.mul(d).add(b.mul(c)));
        let (a, b) = (V::ld(r.add(k)), V::ld(i.add(k)));
        a.sub(x).st(r.add(h + k));
        b.sub(y).st(i.add(h + k));
        a.add(x).st(r.add(k));
        b.add(y).st(i.add(k));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exp_and_sin_are_exact_to_a_few_units_in_the_last_place() {
        for i in -8000..8000 {
            let x = i as f32 * 0.01;
            unsafe {
                assert!((exp(x) as f64 / (x as f64).exp() - 1.0).abs() < 3e-7, "exp {x}");
                assert!((sin(x, 0.0) as f64 - (x as f64).sin()).abs() < 4e-7, "sin {x}: {}", sin(x, 0.0));
                assert!((sin(x, 0.5) as f64 - (x as f64).cos()).abs() < 4e-7, "cos {x}: {}", sin(x, 0.5));
            }
        }
    }
}
