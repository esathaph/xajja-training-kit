//! The WebAssembly module (feature "web"): calls for JavaScript, a small allocator, and a panic that just stops. ../web/voice.mjs does all this.
//!
//! p = mem(n), write the voice file there, v = voice_open(p, n), 0 = damaged. p = mem(3 * n), write phoneme, tone and place of each symbol there one after
//! another, ok = start(v, p, n, speed). Then k = next(v) samples lie at samples(v), as 32-bit floats, until the next call; 0 = end.
//! f = finish_new(p, n) with n 64-bit floats at p: the finish of ../src/finish.rs; k = finish_run(f, p, n, end) numbers, left and right in turn, lie at finish_samples(f).
//! `drop_mem(p, n)` frees a buffer made by `mem`. The allocator is that of tinyfront.
use crate::{finish::Finish, Voice};
use alloc::{boxed::Box, vec, vec::Vec};
use core::alloc::{GlobalAlloc, Layout};
use core::arch::wasm32::{memory_grow, memory_size, unreachable};
use core::ptr::null_mut;

#[panic_handler]
fn stop(_: &core::panic::PanicInfo) -> ! {
    unreachable()
}

/// Blocks of 2^k or 1.5 * 2^k bytes; a freed block waits in the list of its size. One thread only, as this module is.
struct Blocks;
static mut FREE: [*mut u8; 64] = [null_mut(); 64];
static mut TOP: usize = 0;
static mut END: usize = 0;

/// (list, size) of the smallest block for `n` bytes, all multiples of 8
fn block(n: usize) -> (usize, usize) {
    let n = n.max(16);
    let k = (n - 1).ilog2() as usize; // 2^k < n <= 2^(k+1)
    let mid = 3usize << (k - 1);
    if n <= mid { (2 * k, mid) } else { (2 * k + 1, 2 << k) }
}

unsafe impl GlobalAlloc for Blocks {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let (i, size) = block(l.size());
        let p = FREE[i];
        if !p.is_null() {
            FREE[i] = *(p as *mut *mut u8);
            return p;
        }
        if END - TOP < size {
            let pages = (size >> 16) + 1;
            let old = memory_grow(0, pages);
            if old == usize::MAX {
                return null_mut();
            }
            if old << 16 != END {
                TOP = old << 16
            }
            END = memory_size(0) << 16;
        }
        TOP += size;
        (TOP - size) as *mut u8
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        let i = block(l.size()).0;
        *(p as *mut *mut u8) = FREE[i];
        FREE[i] = p;
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        if block(l.size()).0 == block(n).0 {
            return p;
        }
        let q = self.alloc(Layout::from_size_align_unchecked(n, l.align()));
        if !q.is_null() {
            core::ptr::copy_nonoverlapping(p, q, n.min(l.size()));
            self.dealloc(p, l);
        }
        q
    }
}

#[global_allocator]
static BLOCKS: Blocks = Blocks;

pub struct Speaker(Voice, Vec<f32>);
#[no_mangle]
pub extern "C" fn mem(n: usize) -> *mut u8 {
    Box::into_raw(vec![0u8; n].into_boxed_slice()) as *mut u8
}
#[no_mangle]
pub unsafe extern "C" fn drop_mem(p: *mut u8, n: usize) {
    drop(Box::from_raw(core::ptr::slice_from_raw_parts_mut(p, n)));
}
#[no_mangle]
pub unsafe extern "C" fn voice_open(p: *const u8, n: usize) -> *mut Speaker {
    Voice::open(core::slice::from_raw_parts(p, n)).map_or(null_mut(), |v| Box::into_raw(Box::new(Speaker(v, vec![]))))
}
#[no_mangle]
pub unsafe extern "C" fn start(v: *mut Speaker, p: *const u8, n: usize, speed: f32) -> bool {
    let ids = core::slice::from_raw_parts(p, 3 * n);
    let take = |k: usize| ids.iter().skip(k).step_by(3).copied().collect::<Vec<u8>>();
    (*v).0.start(&take(0), &take(1), &take(2), speed).is_ok()
}
/// how many numbers `control` wants; 0 = a voice without feelings
#[no_mangle]
pub unsafe extern "C" fn dials(v: *const Speaker) -> usize {
    (*v).0.dials()
}
/// p: dials(v) 32-bit floats, used by every `start` from now on; seed: of the noise
#[no_mangle]
pub unsafe extern "C" fn control(v: *mut Speaker, p: *const f32, seed: u32) {
    let n = (*v).0.dials();
    (*v).0.seed = seed;
    (*v).0.control = core::slice::from_raw_parts(p, n).to_vec();
}
#[no_mangle]
pub unsafe extern "C" fn next(v: *mut Speaker) -> usize {
    (*v).1 = (*v).0.next().unwrap_or_default();
    (*v).1.len()
}
#[no_mangle]
pub unsafe extern "C" fn samples(v: *const Speaker) -> *const f32 {
    (*v).1.as_ptr()
}
/// null = the settings make no sense
#[no_mangle]
pub unsafe extern "C" fn finish_new(p: *const f64, n: usize) -> *mut (Finish, Vec<f32>) {
    Finish::new(core::slice::from_raw_parts(p, n)).map_or(null_mut(), |f| Box::into_raw(Box::new((f, vec![]))))
}
#[no_mangle]
pub unsafe extern "C" fn finish_run(f: *mut (Finish, Vec<f32>), p: *const f32, n: usize, end: bool) -> usize {
    (*f).1 = (*f).0.run(core::slice::from_raw_parts(p, n), end);
    (*f).1.len()
}
#[no_mangle]
pub unsafe extern "C" fn finish_samples(f: *const (Finish, Vec<f32>)) -> *const f32 {
    (*f).1.as_ptr()
}
#[no_mangle]
pub unsafe extern "C" fn finish_drop(f: *mut (Finish, Vec<f32>)) {
    drop(Box::from_raw(f));
}
