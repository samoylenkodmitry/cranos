use core::sync::atomic::{AtomicU8, Ordering};

use cranos_runtime::gpu_startup_policy::{
    GpuHostCapabilities, GpuStartupInputs, GpuStartupMode, SharedServiceState,
    select_gpu_startup_mode,
};
use cranos_runtime::kernel_wregs_gsp_nvbg_vrb_hotpath::{
    decode_tristate_flag, encode_tristate_flag,
};

use crate::cpu;
use crate::ext4;
use crate::fat32;
use crate::gpu_bridge;
use crate::gpu_status::GpuStatus;
use crate::iommu;
use crate::mem;
use crate::nvgpu;
use crate::power;
use crate::read_later;
use crate::smp;
use crate::svm;
use crate::system_config;
use crate::vr_host;
use crate::vram_arbiter;

// ESP crash-mark path written before native GSP auto-start touches hardware and removed on success.
pub(super) const CRASH_MARK_PATH: &str = "/esp/EFI/cranos/GSP.TRY";

static GPU_SERVICE_IMAGE_AVAIL: AtomicU8 = AtomicU8::new(0);
static IVRS_AVAIL: AtomicU8 = AtomicU8::new(0);

/// Returns the cached `gpu-service` image/asset probe result, or `None` if not yet probed.
pub fn gpu_service_image_available() -> Option<bool> {
    decode_tristate_flag(GPU_SERVICE_IMAGE_AVAIL.load(Ordering::Acquire))
}

/// Caches the probed availability of `gpu-service` boot assets for this boot.
pub fn set_gpu_service_image_available(avail: bool) {
    GPU_SERVICE_IMAGE_AVAIL.store(encode_tristate_flag(avail), Ordering::Release);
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
    if let Some(cached) = decode_tristate_flag(IVRS_AVAIL.load(Ordering::Acquire)) {
        return cached;
    }
    let ok = iommu::probe_ivrs().is_ok();
    IVRS_AVAIL.store(encode_tristate_flag(ok), Ordering::Release);
    ok
}

/// Captures live hardware and system capabilities without consulting any persisted last-owner state.
pub fn host_capabilities(gpu_service_image_available: bool) -> GpuHostCapabilities {
    let has_supported_gpu = nvgpu::has_supported_gpu();
    let is_hypervisor = power::snapshot().is_hypervisor;
    let iommu_available =
        !is_hypervisor && has_supported_gpu && !iommu::is_quarantined() && ivrs_available_cached();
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

pub(super) struct StartupPollContext {
    pub(super) core_volumes_ready: bool,
    pub(super) startup_done: bool,
    pub(super) user_unloaded: bool,
    pub(super) model_loading: bool,
    pub(super) boot_autostart_gpu_pending: bool,
}

pub(super) fn build_inputs(
    desktop_ready_ns: u64,
    gpu_service_image_available: bool,
    ctx: &StartupPollContext,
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
        core_volumes_ready: ctx.core_volumes_ready,
        startup_done: ctx.startup_done,
        gsp_ready_or_initializing: nvgpu::is_ready() || nvgpu::is_initializing(),
        user_unloaded: ctx.user_unloaded,
        iommu_assigned_or_quarantined: iommu::is_gpu_assigned() || iommu::is_quarantined(),
        gpu_service_active,
        direct_gpu_active: gpu_bridge::is_direct_gpu_active(),
        vr_active: vr_host::is_busy(),
        model_loading: ctx.model_loading,
        boot_autostart_gpu_pending: ctx.boot_autostart_gpu_pending,
        native_crash_mark_present,
        shared_service_failed,
    }
}
