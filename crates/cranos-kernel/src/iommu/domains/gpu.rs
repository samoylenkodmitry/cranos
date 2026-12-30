use alloc::boxed::Box;
use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::stbridge_vfs_iommu_hotpath::write_iommu_gpa_capacity_err_into;
use cranos_x86::iommu::{
    GUEST_GPU_DOMID, IommuInfo, IsolationSession, MAX_IOPT_PD_PAGES, QuarantineReason,
    RamDisposition, ReadWindow, TeardownOutcome, TeardownReset,
};

use crate::sync::SpinMutex;

use super::super::amd_vi::{BareMetalIommu, IoptMapping, get_or_alloc_rings};
use super::super::state::{IOMMU_OWNER, IOMMU_OWNER_FREE, IOMMU_OWNER_GPU, is_quarantined};

/// Active AMD-Vi isolation domain confining the NVIDIA GPU slot to one disposable guest RAM span.
pub struct GpuIsolationGuard {
    session: IsolationSession<BareMetalIommu>,
}

struct ActiveGpuIsolation {
    guard: GpuIsolationGuard,
    window: Option<ReadWindow>,
}

static ACTIVE_GPU_IOMMU: SpinMutex<Option<ActiveGpuIsolation>> = SpinMutex::new(None);

/// RAII handle owning the active GPU-service AMD-Vi domain so the shared-card compute backend can
/// open and close a weights-only [`ReadWindow`] while the GPU-service VM runs, with automatic
/// quarantine if IOMMU close or domain teardown ever fails.
pub struct GpuIsolationHandle {
    _private: (),
}

impl GpuIsolationHandle {
    fn teardown_active(reset: TeardownReset) -> Option<TeardownOutcome> {
        let mut active = ACTIVE_GPU_IOMMU.lock().take()?;
        let active_window = active.window.take().or_else(|| active.guard.read_window());
        let mut window_closed = true;
        if active_window.is_some() {
            window_closed = active.guard.close_read_window();
        }
        let outcome = active.guard.release_with_reset(reset);
        if let Some(w) = active_window
            && (!window_closed || outcome.summary.ram_disposition == RamDisposition::Quarantine)
        {
            crate::mem::quarantine_model_weights(w);
        }
        Some(outcome)
    }

    pub fn release_with_reset(self, reset: TeardownReset) -> TeardownOutcome {
        let outcome = Self::teardown_active(reset)
            .expect("active GPU IOMMU guard missing during release_with_reset");
        core::mem::forget(self);
        outcome
    }
}

impl Drop for GpuIsolationHandle {
    fn drop(&mut self) {
        let _ = Self::teardown_active(TeardownReset::FlrSupportedFuncs);
    }
}

/// Opens a weights-only read-only [`ReadWindow`] at [`cranos_x86::iommu::READ_WINDOW_GPA`] on the
/// active GPU-service AMD-Vi domain. If the IOMMU fails to confirm open AND fails rollback close,
/// quarantines `window`.
pub fn open_gpu_read_window(window: ReadWindow) -> Result<(), String> {
    let mut lock = ACTIVE_GPU_IOMMU.lock();
    let Some(active) = lock.as_mut() else {
        return Err(String::from(
            "no active GPU IOMMU domain for weights read window",
        ));
    };
    if let Err(err) = active.guard.open_read_window(window) {
        if active.guard.read_window().is_some() {
            active.window = None;
            drop(lock);
            crate::mem::quarantine_model_weights(window);
        }
        return Err(err);
    }
    active.window = Some(window);
    Ok(())
}

/// Returns the currently open GPU [`ReadWindow`], if any.
pub fn active_gpu_read_window() -> Option<ReadWindow> {
    let lock = ACTIVE_GPU_IOMMU.lock();
    let active = lock.as_ref()?;
    active.window.or_else(|| active.guard.read_window())
}

/// Closes the weights-only [`ReadWindow`] on the active GPU-service AMD-Vi domain.
/// Returns `true` ONLY when the IOMMU confirmed removal (or the domain already tore down cleanly).
/// After `false`, the caller MUST quarantine the window pages.
#[must_use]
pub fn close_gpu_read_window() -> bool {
    let mut lock = ACTIVE_GPU_IOMMU.lock();
    let Some(active) = lock.as_mut() else {
        return !is_quarantined();
    };
    let closed = active.guard.close_read_window();
    if closed {
        active.window = None;
    }
    closed
}

/// Tears down any active GPU IOMMU isolation domain before warm kernel handoff, restoring
/// passthrough DMA and firmware IOMMU register state.
pub fn shutdown_for_warm_handoff() {
    let _ = GpuIsolationHandle::teardown_active(TeardownReset::FlrSupportedFuncs);
}

impl GpuIsolationGuard {
    /// Isolates every active function of the host NVIDIA GPU slot into AMD-Vi domain `1`
    /// translating `[0, guest_bytes)` -> `[guest_hpa, guest_hpa + guest_bytes)` via 2 MiB leaves,
    /// registering an optional `on_quarantine` callback invoked if teardown or rollback must pin
    /// the guest RAM span permanently.
    pub fn attach_with_quarantine(
        info: &IommuInfo,
        guest_hpa: u64,
        guest_bytes: usize,
        on_quarantine: impl FnOnce(u64, usize, QuarantineReason) + Send + 'static,
    ) -> Result<Self, String> {
        if is_quarantined() {
            return Err(String::from(
                "AMD-Vi domain quarantined after previous DMA drain/detach failure; reboot required",
            ));
        }
        let layout = cranos_runtime::guest_memory::GuestRamLayout::new(guest_bytes);
        let max_gpa = layout
            .high_gpa_range()
            .map_or(layout.low_bytes(), |r| r.end);
        let max_iopt_bytes = (MAX_IOPT_PD_PAGES as u64) << 30;
        if max_gpa > max_iopt_bytes {
            let mut msg = String::new();
            write_iommu_gpa_capacity_err_into(max_gpa, max_iopt_bytes, &mut msg);
            return Err(msg);
        }
        if IOMMU_OWNER
            .compare_exchange(
                IOMMU_OWNER_FREE,
                IOMMU_OWNER_GPU,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            return Err(String::from("AMD-Vi isolation domain already in use"));
        }
        let rings = match get_or_alloc_rings() {
            Ok(r) => r,
            Err(e) => {
                IOMMU_OWNER.store(IOMMU_OWNER_FREE, Ordering::Release);
                return Err(String::from(e));
            }
        };
        let hw = BareMetalIommu::new(
            info.mmio_base,
            rings,
            GUEST_GPU_DOMID,
            IoptMapping::Guest2Mib,
            info.qemu_amdvi_devfn_quirk,
            Some(Box::new(on_quarantine)),
        );
        let session = IsolationSession::attach(hw, info.gpu_funcs.clone(), guest_hpa, guest_bytes)?;
        Ok(Self { session })
    }

    /// Isolates the host NVIDIA GPU slot into AMD-Vi domain `1` and registers it as the active
    /// GPU-service isolation domain for weights-only [`ReadWindow`] management.
    pub fn attach_active_with_quarantine(
        info: &IommuInfo,
        guest_hpa: u64,
        guest_bytes: usize,
        on_quarantine: impl FnOnce(u64, usize, QuarantineReason) + Send + 'static,
    ) -> Result<GpuIsolationHandle, String> {
        let guard = Self::attach_with_quarantine(info, guest_hpa, guest_bytes, on_quarantine)?;
        let mut slot = ACTIVE_GPU_IOMMU.lock();
        if slot.is_some() {
            drop(slot);
            let _ = guard.release_with_reset(TeardownReset::FlrSupportedFuncs);
            return Err(String::from("active GPU IOMMU handle already registered"));
        }
        *slot = Some(ActiveGpuIsolation {
            guard,
            window: None,
        });
        Ok(GpuIsolationHandle { _private: () })
    }

    pub fn open_read_window(&mut self, window: ReadWindow) -> Result<(), String> {
        self.session.open_read_window(window)
    }

    #[must_use]
    pub fn close_read_window(&mut self) -> bool {
        self.session.close_read_window()
    }

    pub const fn read_window(&self) -> Option<ReadWindow> {
        self.session.read_window()
    }

    /// Quiesces DMA across all slot functions, runs `reset` while AMD-Vi still isolates the slot,
    /// restores passthrough DTEs on success (or quarantines the domain and RAM on failure), and
    /// returns telemetry.
    pub fn release_with_reset(self, reset: TeardownReset) -> TeardownOutcome {
        self.session.release_with_reset(reset)
    }
}
