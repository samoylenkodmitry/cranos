use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::nvgpu_host_hotpath::{VsyncStatusSnapshot, write_vsync_status_json_into};

use crate::cpu;
use crate::nvgpu;
use crate::nvgpu_exec;

use super::state::{
    LAST_PRESENT_NS, LAST_PRESENT_VLINE, PRESENT_COUNT, UI_GPU, UI_GPU_READY, VSYNC_DEFERRED_COUNT,
};

/// Non-blocking snapshot of the active Volta/Turing display head scanout raster position
/// (`nouveau` `gv100_head_rgpos` / `gv100_head_state` BAR0 offsets).
#[derive(Clone, Copy, Debug)]
pub struct RasterHeadPos {
    pub head: u32,
    pub vline: u16,
    pub hline: u16,
    pub vtotal: u16,
    pub vblanks: u16,
    pub vblanke: u16,
    pub pixel_clock_hz: u32,
    pub in_vblank: bool,
}

fn read_head_vblank_raw(bar0: u64, head: u32) -> Option<(u16, u16, bool)> {
    let rg_off = head.checked_mul(0x800)?;
    let arm_off = 0x8000u32.checked_add(head.checked_mul(0x400)?)?;
    // Reading vline latches hline atomically on GV100+/TU10x.
    let vreg = nvgpu::rd32_pub(bar0, 0x0061_6330 + rg_off);
    let _hreg = nvgpu::rd32_pub(bar0, 0x0061_6334 + rg_off);
    if vreg == u32::MAX {
        return None;
    }
    let total = nvgpu::rd32_pub(bar0, 0x0068_2064 + arm_off);
    let blanke = nvgpu::rd32_pub(bar0, 0x0068_206C + arm_off);
    let blanks = nvgpu::rd32_pub(bar0, 0x0068_2070 + arm_off);
    let vline = (vreg & 0xFFFF) as u16;
    let vtotal = (total >> 16) as u16;
    let vblanke = (blanke >> 16) as u16;
    let vblanks = (blanks >> 16) as u16;
    let in_vblank = vtotal > 0 && vblanks > vblanke && (vline >= vblanks || vline < vblanke);
    Some((vline, vtotal, in_vblank))
}

pub(super) fn read_head_pos(bar0: u64, head: u32) -> Option<RasterHeadPos> {
    let rg_off = head.checked_mul(0x800)?;
    let arm_off = 0x8000u32.checked_add(head.checked_mul(0x400)?)?;
    // Reading vline latches hline atomically on GV100+/TU10x.
    let vreg = nvgpu::rd32_pub(bar0, 0x0061_6330 + rg_off);
    let hreg = nvgpu::rd32_pub(bar0, 0x0061_6334 + rg_off);
    if vreg == u32::MAX {
        return None;
    }
    let total = nvgpu::rd32_pub(bar0, 0x0068_2064 + arm_off);
    let blanke = nvgpu::rd32_pub(bar0, 0x0068_206C + arm_off);
    let blanks = nvgpu::rd32_pub(bar0, 0x0068_2070 + arm_off);
    let pixel_clock_hz = nvgpu::rd32_pub(bar0, 0x0068_200C + arm_off);
    let vline = (vreg & 0xFFFF) as u16;
    let hline = (hreg & 0xFFFF) as u16;
    let vtotal = (total >> 16) as u16;
    let vblanke = (blanke >> 16) as u16;
    let vblanks = (blanks >> 16) as u16;
    let in_vblank = vtotal > 0 && vblanks > vblanke && (vline >= vblanks || vline < vblanke);
    Some(RasterHeadPos {
        head,
        vline,
        hline,
        vtotal,
        vblanks,
        vblanke,
        pixel_clock_hz,
        in_vblank,
    })
}

pub(super) fn probe_active_head(bar0: u64) -> Option<u32> {
    let mask = nvgpu::rd32_pub(bar0, 0x0061_0060);
    if mask == u32::MAX {
        return None;
    }
    for head in 0..4u32 {
        if (mask & (1u32 << head)) == 0 {
            continue;
        }
        if let Some(pos) = read_head_pos(bar0, head)
            && pos.vtotal > 0
            && pos.pixel_clock_hz > 0
        {
            return Some(head);
        }
    }
    (0..4u32).find(|&head| (mask & (1u32 << head)) != 0 && read_head_pos(bar0, head).is_some())
}

pub(crate) fn probe_turing_head_on_bar0(bar0: u64) -> Option<RasterHeadPos> {
    let head = probe_active_head(bar0)?;
    read_head_pos(bar0, head)
}

fn probe_pci_display_head() -> Option<RasterHeadPos> {
    if crate::iommu::is_quarantined() || crate::gpu_bridge::is_service_stopping() {
        return None;
    }
    let bar0 = nvgpu::find_tu106m_pci_bar0()?;
    probe_turing_head_on_bar0(bar0)
}

/// Reads the live Turing display raster position without blocking.
pub fn raster_head_pos() -> Option<RasterHeadPos> {
    if !UI_GPU_READY.load(Ordering::Acquire) {
        return None;
    }
    let head = unsafe { (*core::ptr::addr_of!(UI_GPU)).as_ref() }?.active_head?;
    nvgpu_exec::with_compute(|st| Ok(read_head_pos(st.bar0(), head)))
        .ok()
        .flatten()
}

pub(super) fn is_safe_to_flip_now() -> bool {
    if !UI_GPU_READY.load(Ordering::Acquire) {
        return true;
    }
    let Some(head) = unsafe { (*core::ptr::addr_of!(UI_GPU)).as_ref() }.and_then(|u| u.active_head)
    else {
        return true;
    };
    let Some((vline, vtotal, in_vblank)) =
        nvgpu_exec::with_compute(|st| Ok(read_head_vblank_raw(st.bar0(), head)))
            .ok()
            .flatten()
    else {
        return true;
    };
    if vtotal == 0 || in_vblank {
        return true;
    }
    let prev_line = LAST_PRESENT_VLINE.load(Ordering::Acquire);
    let prev_ns = LAST_PRESENT_NS.load(Ordering::Acquire);
    let now = cpu::now_nanos();
    prev_line == u64::MAX || (vline as u64) < prev_line || now.saturating_sub(prev_ns) >= 16_666_667
}

/// Reports active display head raster geometry and a one-shot 2 ms scanline progression check.
pub fn vsync_status_json() -> String {
    let presents = PRESENT_COUNT.load(Ordering::Acquire);
    let deferred = VSYNC_DEFERRED_COUNT.load(Ordering::Acquire);
    let (source, a, read_b): (&str, RasterHeadPos, fn() -> Option<RasterHeadPos>) =
        if let Some(pos) = raster_head_pos() {
            ("nvgpu", pos, raster_head_pos)
        } else if let Some(pos) = probe_pci_display_head() {
            ("pci_bar0", pos, probe_pci_display_head)
        } else {
            let mut out = String::with_capacity(96);
            write_vsync_status_json_into(&mut out, None, presents, deferred);
            return out;
        };
    cpu::busy_wait_us(2000);
    let b = read_b().unwrap_or(a);
    let moving = a.vline != b.vline || a.hline != b.hline;
    let snap = VsyncStatusSnapshot {
        source,
        head: a.head,
        vline_a: u32::from(a.vline),
        hline_a: u32::from(a.hline),
        vline_b: u32::from(b.vline),
        hline_b: u32::from(b.hline),
        moving,
        vtotal: u32::from(a.vtotal),
        vblanks: u32::from(a.vblanks),
        vblanke: u32::from(a.vblanke),
        pixel_clock_hz: u64::from(a.pixel_clock_hz),
        in_vblank: b.in_vblank,
    };
    let mut out = String::with_capacity(288);
    write_vsync_status_json_into(&mut out, Some(&snap), presents, deferred);
    out
}
