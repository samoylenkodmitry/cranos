use super::super::*;
use super::state::{bar1_vram_shift_bytes, bar1_writes_allowed};

pub(crate) struct Bar1ConsoleDiag {
    pub writes_allowed: bool,
    pub shift_bytes: u64,
    pub top_shadow: Option<u32>,
    pub top_pixel: Option<u32>,
    pub mid_shadow: Option<u32>,
    pub mid_pixel: Option<u32>,
}

pub(crate) fn bar1_console_diag() -> Bar1ConsoleDiag {
    let writes_allowed = bar1_writes_allowed();
    let shift_bytes = bar1_vram_shift_bytes();
    if !writes_allowed {
        return Bar1ConsoleDiag {
            writes_allowed: false,
            shift_bytes: 0,
            top_shadow: None,
            top_pixel: None,
            mid_shadow: None,
            mid_pixel: None,
        };
    }
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return Bar1ConsoleDiag {
            writes_allowed,
            shift_bytes,
            top_shadow: None,
            top_pixel: None,
            mid_shadow: None,
            mid_pixel: None,
        };
    }
    let fb = unsafe { &*ptr };
    let w = fb.width as usize;
    let h = fb.height as usize;
    if w == 0 || h == 0 || fb.shadow.len() != w * h {
        return Bar1ConsoleDiag {
            writes_allowed,
            shift_bytes,
            top_shadow: None,
            top_pixel: None,
            mid_shadow: None,
            mid_pixel: None,
        };
    }
    let tx = (w / 4).min(w - 1);
    let ty = 4usize.min(h - 1);
    let mx = (w / 4).min(w - 1);
    let my = (h / 2).min(h - 1);
    unsafe { sfence() };
    Bar1ConsoleDiag {
        writes_allowed,
        shift_bytes,
        top_shadow: Some(fb.shadow[ty * w + tx]),
        top_pixel: fb
            .bar1_pixel_ptr(tx, ty)
            .map(|p| unsafe { p.read_volatile() }),
        mid_shadow: Some(fb.shadow[my * w + mx]),
        mid_pixel: fb
            .bar1_pixel_ptr(mx, my)
            .map(|p| unsafe { p.read_volatile() }),
    }
}

pub(super) fn verify_post_redraw_bar1_pixel(tag: &str, generation: u64, x: usize, y: usize) {
    if !bar1_writes_allowed() {
        return;
    }
    let ptr = LIVE_FB_PTR.load(Ordering::Acquire);
    if ptr.is_null() {
        return;
    }
    let fb = unsafe { &*ptr };
    let w = fb.width as usize;
    let h = fb.height as usize;
    if w == 0 || h == 0 || fb.shadow.len() != w * h {
        return;
    }
    let x = x.min(w - 1);
    let y = y.min(h - 1);
    let expected = fb.shadow[y * w + x];
    if let Some(p) = fb.bar1_pixel_ptr(x, y) {
        unsafe { sfence() };
        let got = unsafe { p.read_volatile() };
        crate::kprintln!(
            "[fb] post-redraw BAR1 verify ({} gen={} ({},{}) shadow={:#010x} bar1={:#010x} match={})",
            tag,
            generation,
            x,
            y,
            expected,
            got,
            got == expected,
        );
    }
}
