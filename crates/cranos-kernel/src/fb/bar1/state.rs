use super::super::*;

#[inline]
pub(in crate::fb) fn bar1_vram_shift_bytes() -> u64 {
    BAR1_VRAM_SHIFT_BYTES.load(Ordering::Acquire)
}

pub(super) struct Bar1ConsoleRuntime {
    pub(super) lifecycle: Bar1ConsoleLifecycle,
    pub(super) next_generation: u64,
    pub(super) active_generation: u64,
    pub(super) advertised_lfb_base: Option<u64>,
    pub(super) reserved_bytes: u64,
    pub(super) snapshot: Option<PanelSnapshot>,
}

// Leaf spinlock (never acquires another lock, never logs or performs I/O while held) so
// `gpu_bridge` can transition service `stopping` and `Bar1AccessState::TeardownSuspended`
// atomically under `GPU_SERVICE -> BAR1_CONSOLE` lock order without any out-of-order window.
pub(super) static BAR1_CONSOLE: crate::sync::SpinMutex<Bar1ConsoleRuntime> =
    crate::sync::SpinMutex::new(Bar1ConsoleRuntime {
        lifecycle: Bar1ConsoleLifecycle::new(),
        next_generation: 0,
        active_generation: 0,
        advertised_lfb_base: None,
        reserved_bytes: 0,
        snapshot: None,
    });

#[inline]
pub(crate) fn bar1_writes_allowed() -> bool {
    BAR1_WRITES_ALLOWED.load(Ordering::Acquire)
}

pub(crate) fn console_geometry() -> Option<ConsoleGeometry> {
    let info = live_fb_info()?;
    Some(ConsoleGeometry {
        phys_base: info.bar1_ptr,
        width: info.width,
        height: info.height,
        stride_pixels: info.stride,
        is_bgrx: info.is_bgrx,
    })
}

pub(super) fn sync_bar1_atomics(lifecycle: &Bar1ConsoleLifecycle) {
    if lifecycle.host_bar1_allowed() {
        BAR1_VRAM_SHIFT_BYTES.store(lifecycle.vram_shift_bytes(), Ordering::Release);
        BAR1_WRITES_ALLOWED.store(true, Ordering::Release);
    } else {
        BAR1_WRITES_ALLOWED.store(false, Ordering::Release);
        BAR1_VRAM_SHIFT_BYTES.store(0, Ordering::Release);
    }
    SERVICE_BAR1_GEN.store(
        lifecycle.active_generation().unwrap_or(0),
        Ordering::Release,
    );
    SERVICE_OWNS_DISPLAY.store(lifecycle.service_owns_physical_display(), Ordering::Release);
    BAR1_TEARDOWN_SUSPENDED.store(lifecycle.is_teardown_suspended(), Ordering::Release);
}

#[inline]
pub(crate) fn active_service_bar1_generation() -> Option<u64> {
    match SERVICE_BAR1_GEN.load(Ordering::Acquire) {
        0 => None,
        g => Some(g),
    }
}

#[inline]
pub(crate) fn service_owns_physical_display() -> bool {
    SERVICE_OWNS_DISPLAY.load(Ordering::Acquire)
}

#[inline]
pub(crate) fn is_bar1_teardown_suspended() -> bool {
    BAR1_TEARDOWN_SUSPENDED.load(Ordering::Acquire)
}
