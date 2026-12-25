//! Capability-based asynchronous post-desktop GPU startup controller (`#5`, `#415`).
//!
//! Evaluates [`cranos_runtime::gpu_startup_policy`] once primary storage volumes are live
//! (0 ms blocking before `[DESKTOP_FRAME]`):
//! - On hosts with >= 16 GiB RAM, an installed `gpu-service` image + boot assets, AMD-Vi IVRS,
//!   and `GpuModePreference::Auto`, starts `gpu-service` asynchronously on dedicated APs so
//!   Venus apps and CranOS's offline LLM share the physical card immediately with zero handoff.
//! - On hosts with < 16 GiB RAM, missing `gpu-service` assets (Linux-free / recovery), explicit
//!   `GpuModePreference::NativeOnly`, or if shared-service bring-up fails, keeps bare-metal
//!   native GSP auto-start with durable ESP crash-mark protection (`/esp/EFI/cranos/GSP.TRY`).

use alloc::rc::Rc;
use alloc::sync::Arc;
use core::cell::RefCell;
use core::sync::atomic::{AtomicU8, Ordering};

use cranos_runtime::gpu_startup_policy::{
    GpuHostCapabilities, GpuStartupDecision, GpuStartupInputs, GpuStartupMode, SharedServiceState,
    evaluate_gpu_startup, select_gpu_startup_mode,
};

use crate::cpu;
use crate::ext4;
use crate::fat32;
use crate::gpu_bridge;
use crate::gpu_status::GpuStatus;
use crate::iommu;
use crate::kprintln;
use crate::mem;
use crate::nvgpu::{self, GspInitJob};
use crate::power;
use crate::read_later::{self, Look};
use crate::smp;
use crate::svm;
use crate::system_config;
use crate::ui::UiShared;
use crate::vr_host;
use crate::vram_arbiter;

/// ESP crash-mark path written before native GSP auto-start touches hardware and removed on success.
pub const CRASH_MARK_PATH: &str = "/esp/EFI/cranos/GSP.TRY";

/// Cached result of probing `gpu-service` boot assets (`0 = unknown, 1 = absent, 2 = available`).
static GPU_SERVICE_IMAGE_AVAIL: AtomicU8 = AtomicU8::new(0);
/// Cached result of `iommu::probe_ivrs().is_ok()` (`0 = unknown, 1 = absent, 2 = present`).
static IVRS_AVAIL: AtomicU8 = AtomicU8::new(0);

/// Returns the cached `gpu-service` image/asset probe result, or `None` if not yet probed.
pub fn gpu_service_image_available() -> Option<bool> {
    match GPU_SERVICE_IMAGE_AVAIL.load(Ordering::Acquire) {
        1 => Some(false),
        2 => Some(true),
        _ => None,
    }
}

/// Caches the probed availability of `gpu-service` boot assets for this boot.
pub fn set_gpu_service_image_available(avail: bool) {
    GPU_SERVICE_IMAGE_AVAIL.store(if avail { 2 } else { 1 }, Ordering::Release);
}

/// Non-blocking check for `gpu-service` disk image, graphics kernel, and initramfs assets.
pub async fn probe_gpu_service_assets_later() -> bool {
    let has_ext4 = read_later::read_later(|| {
        ext4::OpenFile::open(svm::GRAPHICS_IMAGE).is_ok()
            && ext4::OpenFile::open(svm::GRAPHICS_KERNEL_PATH).is_ok()
    })
    .await;
    if !has_ext4 {
        return false;
    }
    fat32::Snapshot::open("/EFI/cranos")
        .await
        .is_ok_and(|dir| dir.has_file("CRANOSBL.CPO"))
}

/// Synchronous probe used only on configured/preloaded boot paths after `startup.drain()`.
pub fn probe_gpu_service_assets_sync() -> bool {
    if let Some(cached) = gpu_service_image_available() {
        return cached;
    }
    let avail = ext4::OpenFile::open(svm::GRAPHICS_IMAGE).is_ok()
        && ext4::OpenFile::open(svm::GRAPHICS_KERNEL_PATH).is_ok()
        && fat32::read_file("/EFI/cranos/CRANOSBL.CPO", 16).is_ok_and(|bytes| !bytes.is_empty());
    set_gpu_service_image_available(avail);
    avail
}

fn ivrs_available_cached() -> bool {
    match IVRS_AVAIL.load(Ordering::Acquire) {
        1 => false,
        2 => true,
        _ => {
            let ok = iommu::probe_ivrs().is_ok();
            IVRS_AVAIL.store(if ok { 2 } else { 1 }, Ordering::Release);
            ok
        }
    }
}

/// Captures live hardware and system capabilities without consulting any persisted last-owner state.
pub fn host_capabilities(gpu_service_image_available: bool) -> GpuHostCapabilities {
    let has_supported_gpu = nvgpu::has_supported_gpu();
    let is_hypervisor = power::snapshot().is_hypervisor;
    let iommu_available = !is_hypervisor
        && has_supported_gpu
        && !iommu::is_quarantined()
        && ivrs_available_cached();
    GpuHostCapabilities {
        total_ram_bytes: mem::stats().total_bytes as u64,
        has_supported_gpu,
        is_hypervisor,
        gpu_service_image_available,
        iommu_available,
        lapic_timer_ready: smp::lapic_timer_ready(),
        preference: system_config::gpu_mode(),
    }
}

/// Resolves and publishes the boot-time capability mode synchronously after `startup.drain()`.
pub fn preferred_startup_mode_sync() -> GpuStartupMode {
    let avail = probe_gpu_service_assets_sync();
    let caps = host_capabilities(avail);
    let mode = select_gpu_startup_mode(&caps);
    vram_arbiter::set_startup_gpu_mode(mode);
    mode
}

/// Maps live `gpu_bridge` state into [`SharedServiceState`] for policy evaluation.
pub fn current_shared_service_state() -> SharedServiceState {
    if gpu_bridge::is_card_service_ready() {
        return SharedServiceState::Ready;
    }
    match gpu_bridge::desktop_status() {
        GpuStatus::Idle | GpuStatus::Native => SharedServiceState::Idle,
        GpuStatus::Starting => SharedServiceState::Starting,
        GpuStatus::Venus(_) => SharedServiceState::Ready,
        GpuStatus::Stopping => SharedServiceState::Stopping,
        GpuStatus::Failed | GpuStatus::Quarantined => SharedServiceState::Unavailable,
    }
}

enum AutoStartPhase {
    Waiting {
        desktop_ready_ns: u64,
        image_probe_started: bool,
        image_probe_look: Look<bool>,
        image_available: Option<bool>,
        crash_mark_checked: bool,
        crash_mark_present: bool,
        shared_service_failed: bool,
    },
    StartingSharedService {
        desktop_ready_ns: u64,
        crash_mark_checked: bool,
        crash_mark_present: bool,
    },
    WritingCrashMark {
        look: Look<Result<(), &'static str>>,
        cancelled_reason: Option<&'static str>,
    },
    StartingGsp(GspInitJob),
    ClearingCrashMark(Look<Result<(), &'static str>>),
    Done(&'static str),
}

/// Cooperative main-loop controller for capability-based asynchronous GPU startup.
pub struct GspAutoStart {
    phase: AutoStartPhase,
}

impl GspAutoStart {
    pub fn new(desktop_ready_ns: u64) -> Self {
        Self {
            phase: AutoStartPhase::Waiting {
                desktop_ready_ns,
                image_probe_started: false,
                image_probe_look: Look::new(),
                image_available: None,
                crash_mark_checked: false,
                crash_mark_present: false,
                shared_service_failed: false,
            },
        }
    }

    /// Cancels any pending auto-start before hardware bring-up begins (e.g. when a user explicitly
    /// unloads the GPU).
    pub fn cancel_pending(&mut self, reason: &'static str) {
        match &mut self.phase {
            AutoStartPhase::Waiting { .. } | AutoStartPhase::StartingSharedService { .. } => {
                self.phase = AutoStartPhase::Done(reason);
            }
            AutoStartPhase::WritingCrashMark {
                cancelled_reason, ..
            } => {
                // Keep polling the ESP write so we remove GSP.TRY once it lands instead of
                // leaving a false crash mark for the next boot.
                if cancelled_reason.is_none() {
                    *cancelled_reason = Some(reason);
                }
            }
            AutoStartPhase::StartingGsp(_)
            | AutoStartPhase::ClearingCrashMark(_)
            | AutoStartPhase::Done(_) => {}
        }
    }

    /// Advances asynchronous post-desktop GPU startup by one non-blocking desktop pass.
    /// Returns `true` if desktop UI GPU status changed and should redraw.
    #[allow(clippy::too_many_arguments)]
    pub fn poll(
        &mut self,
        core_volumes_ready: bool,
        startup_done: bool,
        user_unloaded: bool,
        model_loading: bool,
        boot_autostart_gpu_pending: bool,
        shared: &Rc<RefCell<UiShared>>,
    ) -> bool {
        let phase = core::mem::replace(&mut self.phase, AutoStartPhase::Done("stopped"));
        match phase {
            AutoStartPhase::Done(reason) => {
                if matches!(reason, "previous_crash_mark" | "init_failed") && nvgpu::is_ready() {
                    if let Ok(num) = fat32::remove_later(CRASH_MARK_PATH) {
                        let mut look = Look::new();
                        look.start(async move { fat32::wait_result(num).await });
                        self.phase = AutoStartPhase::ClearingCrashMark(look);
                        return false;
                    }
                }
                self.phase = AutoStartPhase::Done(reason);
                false
            }
            AutoStartPhase::Waiting {
                desktop_ready_ns,
                mut image_probe_started,
                mut image_probe_look,
                mut image_available,
                mut crash_mark_checked,
                mut crash_mark_present,
                mut shared_service_failed,
            } => {
                // Fast zero-I/O skip checks before probing storage.
                if !core_volumes_ready {
                    let early = build_inputs(
                        desktop_ready_ns,
                        false,
                        false,
                        startup_done,
                        user_unloaded,
                        model_loading,
                        boot_autostart_gpu_pending,
                        false,
                        shared_service_failed,
                    );
                    match evaluate_gpu_startup(&early) {
                        GpuStartupDecision::Skip(reason) => {
                            self.phase = AutoStartPhase::Done(reason);
                        }
                        _ => {
                            self.phase = AutoStartPhase::Waiting {
                                desktop_ready_ns,
                                image_probe_started,
                                image_probe_look,
                                image_available,
                                crash_mark_checked,
                                crash_mark_present,
                                shared_service_failed,
                            };
                        }
                    }
                    return false;
                }

                // Skip disk probing completely on hypervisors or hosts without a supported GPU.
                if power::snapshot().is_hypervisor || !nvgpu::has_supported_gpu() {
                    vram_arbiter::set_startup_gpu_mode(GpuStartupMode::None);
                    self.phase = AutoStartPhase::Done("no_supported_gpu");
                    return false;
                }

                if image_available.is_none() {
                    if let Some(cached) = gpu_service_image_available() {
                        image_available = Some(cached);
                    } else {
                        if !image_probe_started {
                            image_probe_started = true;
                            image_probe_look.start(probe_gpu_service_assets_later());
                        }
                        if let Some(avail) = image_probe_look.poll() {
                            set_gpu_service_image_available(avail);
                            image_available = Some(avail);
                        } else {
                            self.phase = AutoStartPhase::Waiting {
                                desktop_ready_ns,
                                image_probe_started,
                                image_probe_look,
                                image_available,
                                crash_mark_checked,
                                crash_mark_present,
                                shared_service_failed,
                            };
                            return false;
                        }
                    }
                }

                let avail = image_available.unwrap_or(false);
                let caps = host_capabilities(avail);
                let mode = select_gpu_startup_mode(&caps);
                vram_arbiter::set_startup_gpu_mode(mode);

                let need_native_path =
                    !matches!(mode, GpuStartupMode::SharedGpuService) || shared_service_failed;
                if need_native_path && !crash_mark_checked && startup_done {
                    crash_mark_checked = true;
                    crash_mark_present = fat32::read_file(CRASH_MARK_PATH, 16)
                        .is_ok_and(|bytes| !bytes.is_empty());
                    if crash_mark_present {
                        kprintln!(
                            "[nvgpu] auto-start skipped: previous attempt left crash mark {}",
                            CRASH_MARK_PATH
                        );
                    }
                }

                let inputs = build_inputs(
                    desktop_ready_ns,
                    avail,
                    true,
                    startup_done,
                    user_unloaded,
                    model_loading,
                    boot_autostart_gpu_pending,
                    crash_mark_present,
                    shared_service_failed,
                );
                match evaluate_gpu_startup(&inputs) {
                    GpuStartupDecision::Wait => {
                        self.phase = AutoStartPhase::Waiting {
                            desktop_ready_ns,
                            image_probe_started,
                            image_probe_look,
                            image_available,
                            crash_mark_checked,
                            crash_mark_present,
                            shared_service_failed,
                        };
                        false
                    }
                    GpuStartupDecision::Skip(reason) => {
                        self.phase = AutoStartPhase::Done(reason);
                        false
                    }
                    GpuStartupDecision::StartSharedGpuService => {
                        if gpu_bridge::prewarm_service_if_idle() {
                            kprintln!(
                                "[gpu-startup] policy=shared_gpu_service (ram_mib={}) starting gpu-service asynchronously",
                                caps.total_ram_bytes >> 20
                            );
                            {
                                let mut s = shared.borrow_mut();
                                s.gpu_status = crate::effective_gpu_status(
                                    crate::model_has_gpu(),
                                    gpu_bridge::desktop_status(),
                                );
                                s.notify();
                            }
                            self.phase = AutoStartPhase::StartingSharedService {
                                desktop_ready_ns,
                                crash_mark_checked,
                                crash_mark_present,
                            };
                            true
                        } else if matches!(
                            gpu_bridge::desktop_status(),
                            GpuStatus::Starting | GpuStatus::Venus(_)
                        ) {
                            self.phase = AutoStartPhase::Done("shared_gpu_active");
                            false
                        } else {
                            kprintln!(
                                "[gpu-startup] shared gpu-service prewarm unavailable; falling back to native GSP policy"
                            );
                            shared_service_failed = true;
                            self.phase = AutoStartPhase::Waiting {
                                desktop_ready_ns,
                                image_probe_started,
                                image_probe_look,
                                image_available,
                                crash_mark_checked,
                                crash_mark_present,
                                shared_service_failed,
                            };
                            false
                        }
                    }
                    GpuStartupDecision::StartNativeGsp => {
                        match fat32::replace_verified_later(
                            CRASH_MARK_PATH,
                            Arc::new(b"1\n".to_vec()),
                            64,
                        ) {
                            Ok(num) => {
                                let mut look = Look::new();
                                look.start(async move { fat32::wait_result(num).await });
                                self.phase = AutoStartPhase::WritingCrashMark {
                                    look,
                                    cancelled_reason: None,
                                };
                            }
                            Err(err) => {
                                kprintln!(
                                    "[nvgpu] auto-start skipped: could not arm crash mark {}: {}",
                                    CRASH_MARK_PATH,
                                    err
                                );
                                self.phase = AutoStartPhase::Done("crash_mark_write_failed");
                            }
                        }
                        false
                    }
                }
            }
            AutoStartPhase::StartingSharedService {
                desktop_ready_ns,
                crash_mark_checked,
                crash_mark_present,
            } => {
                let status = gpu_bridge::desktop_status();
                match status {
                    GpuStatus::Starting => {
                        self.phase = AutoStartPhase::StartingSharedService {
                            desktop_ready_ns,
                            crash_mark_checked,
                            crash_mark_present,
                        };
                        false
                    }
                    GpuStatus::Venus(_) => {
                        kprintln!(
                            "[gpu-startup] shared gpu-service ready for Venus apps and offline LLM"
                        );
                        {
                            let mut s = shared.borrow_mut();
                            s.gpu_status =
                                crate::effective_gpu_status(crate::model_has_gpu(), status);
                            s.notify();
                        }
                        self.phase = AutoStartPhase::Done("shared_gpu_ready");
                        true
                    }
                    GpuStatus::Native => {
                        self.phase = AutoStartPhase::Done("already_active");
                        false
                    }
                    GpuStatus::Stopping | GpuStatus::Quarantined => {
                        self.phase = AutoStartPhase::Done("gpu_in_use");
                        false
                    }
                    GpuStatus::Idle | GpuStatus::Failed => {
                        kprintln!(
                            "[gpu-startup] shared gpu-service exited before ready; falling back to native GSP policy"
                        );
                        self.phase = AutoStartPhase::Waiting {
                            desktop_ready_ns,
                            image_probe_started: true,
                            image_probe_look: Look::new(),
                            image_available: gpu_service_image_available(),
                            crash_mark_checked,
                            crash_mark_present,
                            shared_service_failed: true,
                        };
                        false
                    }
                }
            }
            AutoStartPhase::WritingCrashMark {
                mut look,
                cancelled_reason,
            } => {
                let Some(res) = look.poll() else {
                    self.phase = AutoStartPhase::WritingCrashMark {
                        look,
                        cancelled_reason,
                    };
                    return false;
                };
                if let Err(err) = res {
                    kprintln!(
                        "[nvgpu] auto-start skipped: crash mark write failed ({}): {}",
                        CRASH_MARK_PATH,
                        err
                    );
                    self.phase = AutoStartPhase::Done(
                        cancelled_reason.unwrap_or("crash_mark_write_failed"),
                    );
                    return false;
                }
                if let Some(reason) = cancelled_reason {
                    if let Ok(num) = fat32::remove_later(CRASH_MARK_PATH) {
                        let mut clear_look = Look::new();
                        clear_look.start(async move { fat32::wait_result(num).await });
                        self.phase = AutoStartPhase::ClearingCrashMark(clear_look);
                    } else {
                        self.phase = AutoStartPhase::Done(reason);
                    }
                    return false;
                }
                // Re-check live preconditions before touching GPU hardware in case a graphics
                // program or model load started during the ESP flush.
                let avail = gpu_service_image_available().unwrap_or(false);
                let inputs = build_inputs(
                    0,
                    avail,
                    true,
                    true,
                    user_unloaded,
                    model_loading,
                    boot_autostart_gpu_pending,
                    false,
                    true,
                );
                match evaluate_gpu_startup(&inputs) {
                    GpuStartupDecision::StartNativeGsp => {
                        kprintln!("[nvgpu] auto-starting native GSP at rest for idle P8");
                        let job = GspInitJob::start();
                        self.phase = AutoStartPhase::StartingGsp(job);
                    }
                    GpuStartupDecision::StartSharedGpuService
                    | GpuStartupDecision::Skip(_)
                    | GpuStartupDecision::Wait => {
                        // Never touched GPU hardware; remove the armed mark cleanly.
                        if let Ok(num) = fat32::remove_later(CRASH_MARK_PATH) {
                            let mut clear_look = Look::new();
                            clear_look.start(async move { fat32::wait_result(num).await });
                            self.phase = AutoStartPhase::ClearingCrashMark(clear_look);
                        } else {
                            self.phase = AutoStartPhase::Done("preempted");
                        }
                    }
                }
                false
            }
            AutoStartPhase::StartingGsp(mut job) => {
                let preempted = !matches!(
                    gpu_bridge::desktop_status(),
                    GpuStatus::Idle | GpuStatus::Failed
                ) || iommu::is_gpu_assigned()
                    || vr_host::is_busy();
                if preempted && job.cancel_if_not_touching_hw() {
                    kprintln!(
                        "[nvgpu] auto-start cancelled before hardware touch (graphics service starting)"
                    );
                    if let Ok(num) = fat32::remove_later(CRASH_MARK_PATH) {
                        let mut clear_look = Look::new();
                        clear_look.start(async move { fat32::wait_result(num).await });
                        self.phase = AutoStartPhase::ClearingCrashMark(clear_look);
                    } else {
                        self.phase = AutoStartPhase::Done("preempted");
                    }
                    return false;
                }
                let Some(res) = job.poll() else {
                    self.phase = AutoStartPhase::StartingGsp(job);
                    return false;
                };
                match res {
                    Ok(msg) => {
                        #[cfg(feature = "wgpu-custom")]
                        crate::wgpu_custom::reset_gr_fault();
                        kprintln!("[nvgpu] auto-start ready: {}", msg);
                        {
                            let mut s = shared.borrow_mut();
                            s.gpu_ready = true;
                            s.gpu_status =
                                crate::effective_gpu_status(true, gpu_bridge::desktop_status());
                            s.notify();
                        }
                        if let Ok(num) = fat32::remove_later(CRASH_MARK_PATH) {
                            let mut clear_look = Look::new();
                            clear_look.start(async move { fat32::wait_result(num).await });
                            self.phase = AutoStartPhase::ClearingCrashMark(clear_look);
                        } else {
                            self.phase = AutoStartPhase::Done("ready");
                        }
                        true
                    }
                    Err(err) => {
                        // Leave crash mark on disk so subsequent boots skip auto-start cleanly.
                        kprintln!("[nvgpu] auto-start failed (crash mark retained): {}", err);
                        self.phase = AutoStartPhase::Done("init_failed");
                        false
                    }
                }
            }
            AutoStartPhase::ClearingCrashMark(mut look) => {
                if let Some(res) = look.poll() {
                    if let Err(err) = res {
                        kprintln!(
                            "[nvgpu] warn: could not remove crash mark {}: {}",
                            CRASH_MARK_PATH,
                            err
                        );
                    }
                    self.phase = AutoStartPhase::Done("ready");
                } else {
                    self.phase = AutoStartPhase::ClearingCrashMark(look);
                }
                false
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_inputs(
    desktop_ready_ns: u64,
    gpu_service_image_available: bool,
    core_volumes_ready: bool,
    startup_done: bool,
    user_unloaded: bool,
    model_loading: bool,
    boot_autostart_gpu_pending: bool,
    native_crash_mark_present: bool,
    shared_service_failed: bool,
) -> GpuStartupInputs {
    let now = cpu::now_nanos();
    let gpu_status = gpu_bridge::desktop_status();
    let gpu_service_active = matches!(
        gpu_status,
        GpuStatus::Starting | GpuStatus::Venus(_) | GpuStatus::Stopping
    );
    GpuStartupInputs {
        capabilities: host_capabilities(gpu_service_image_available),
        elapsed_since_interactive_ns: now.saturating_sub(desktop_ready_ns),
        core_volumes_ready,
        startup_done,
        gsp_ready_or_initializing: nvgpu::is_ready() || nvgpu::is_initializing(),
        user_unloaded,
        iommu_assigned_or_quarantined: iommu::is_gpu_assigned() || iommu::is_quarantined(),
        gpu_service_active,
        direct_gpu_active: gpu_bridge::is_direct_gpu_active(),
        vr_active: vr_host::is_busy(),
        model_loading,
        boot_autostart_gpu_pending,
        native_crash_mark_present,
        shared_service_failed,
    }
}
