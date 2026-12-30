//! The voice file (written by ../tools/pack_voice.py): 128 plain bytes, then all numbers through one adaptive binary range coder.
use alloc::{vec, vec::Vec};

pub fn u32_at(b: &[u8], p: usize) -> u32 {
    u32::from_le_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]])
}
pub fn check_sum(b: &[u8]) -> u32 {
    b.iter().fold(0x811c_9dc5, |h, &x| (h ^ x as u32).wrapping_mul(0x0100_0193))
}
fn half(h: u16) -> f32 {
    // sign and 15 bits moved to their places in an f32, then the exponent put right
    let x = f32::from_bits((h as u32 & 0x7fff) << 13) * f32::from_bits(0x7780_0000);
    if h >> 15 == 1 { -x } else { x }
}

/// Chance that a bit is 1: the mean of a fast and a slow average, both quick at the start.
#[derive(Clone, Copy)]
struct Bit(u16, u16, u32);
const FLAT: usize = 4;
const NEW: Bit = Bit(32768, 32768, 0);

pub struct Reader<'a> {
    b: &'a [u8],
    p: usize,
    range: u32,
    code: u32,
    plain: Vec<Bit>,  // 8-bit numbers, and the two halves of fp16
    small: Vec<Bit>,  // numbers of 2 to 7 bits, 10 tables for each
}
impl<'a> Reader<'a> {
    pub fn new(b: &'a [u8]) -> Self {
        let mut r = Reader { b, p: 0, range: !0, code: 0, plain: vec![NEW; 3 * 256], small: vec![NEW; 80 * 128] };
        for _ in 0..4 { r.byte() }
        r
    }
    fn byte(&mut self) {
        self.code = self.code << 8 | *self.b.get(self.p).unwrap_or(&0) as u32;
        self.p += 1;
    }
    #[inline(always)]
    fn refill(&mut self) {
        while self.range < 1 << 24 {
            self.range <<= 8;
            self.byte();
        }
    }
    /// an 8-bit number: the upper bits by chance, the lowest `flat` ones, which are close to even, all at once
    #[inline(always)]
    fn eight(&mut self, table: usize, flat: usize) -> usize {
        let high = self.tree(false, table, 8 - flat);
        self.range >>= flat;
        let low = (self.code / self.range).min((1 << flat) - 1);
        self.code -= low * self.range;
        self.refill();
        high << flat | low as usize
    }
    #[inline(always)]
    fn tree(&mut self, small: bool, table: usize, bits: usize) -> usize {
        let mut i = 1;
        for _ in 0..bits {
            let m = if small { &mut self.small[table * 128 + i] } else { &mut self.plain[table * 256 + i] };
            let bound = (self.range >> 12) * ((m.0 as u32 + m.1 as u32) >> 5).clamp(1, 4095);
            let one = (self.code < bound) as u32;
            // no branch on the bit: it cannot be predicted
            let zero = one.wrapping_sub(1);
            self.code -= bound & zero;
            self.range = (bound & !zero) | (self.range - bound & zero);
            let (to, n) = ((65535 * one) as i32, 32 - (m.2 + 1).leading_zeros());
            m.0 = (m.0 as i32 + (to - m.0 as i32 >> n.min(5))) as u16;
            m.1 = (m.1 as i32 + (to - m.1 as i32 >> n.min(8))) as u16;
            m.2 += (m.2 < 254) as u32;
            i = 2 * i + one as usize;
            self.refill();
        }
        i - (1 << bits)
    }
    fn half(&mut self) -> f32 {
        let high = self.eight(1, 0);
        half((high << 8 | self.eight(2, 8)) as u16)
    }
    /// a tensor o x i x k: one byte for how it is stored, 0 = fp16, 1 = fp32, else bits + 16 * the axis that has a scale for each slice
    pub fn tensor(&mut self, o: usize, i: usize, k: usize) -> Vec<f32> {
        let kind = self.eight(2, 8);
        let (d, bits) = ([o, i, k], kind & 15);
        if kind == 1 {
            return (0..o * i * k).map(|_| f32::from_bits((0..4).fold(0, |x, _| x << 8 | self.eight(2, 8) as u32))).collect();
        }
        if !(2..=8).contains(&bits) || kind >> 4 > 2 {
            return (0..o * i * k).map(|_| self.half()).collect();
        }
        let n = d[kind >> 4];
        let inner: usize = d[(kind >> 4) + 1..].iter().product();
        let outer = o * i * k / n / inner;
        let scale: Vec<f32> = (0..n).map(|_| self.half()).collect();
        let (mut v, mut col, mid) = (vec![0.0; o * i * k], vec![512; outer * inner], (1 << (bits - 1)) - 1);
        for (s, scale) in scale.into_iter().enumerate() {
            let mut row = 512;
            for (c, col) in col.iter_mut().enumerate() {
                // small numbers follow small ones: the table is chosen by the mean size so far in this row and in this column
                let q = if bits == 8 { self.eight(0, FLAT) as i32 } else {
                    let q = self.tree(true, 10 * bits + ((row + *col) >> 8).min(9) as usize, bits) as i32;
                    let a = (q - mid).abs() << (12 - bits);
                    row += (a - row) >> 4;
                    *col += (a - *col) >> 3;
                    q
                };
                v[(c / inner * n + s) * inner + c % inner] = (q - mid) as f32 * scale;
            }
        }
        v
    }
}
