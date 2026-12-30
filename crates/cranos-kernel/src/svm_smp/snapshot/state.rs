use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::kernel_tail_13mod_hotpath::append_smp_snapshot_name_into;
use cranos_runtime::vm_snapshot::{
    DeviceSnapshot, LapicSnapshot, PlatformSnapshot, SNAP_FLAG_BASE_TEMPLATE, SmpVcpuSnapshot,
    VcpuSnapshot,
};
use cranos_runtime::zygote::SavedGroup;

use super::super::shared::SmpShared;
use super::super::slots::app_slot_entry;
use super::types::SmpSnapshotCaptureCfg;

pub(super) struct PlatformBuildInput<'a> {
    pub(super) capture_tsc: u64,
    pub(super) cookie_gpa: u64,
    pub(super) cookie_gva: u64,
    pub(super) with_card: bool,
    pub(super) home_write_seq: u64,
    pub(super) smp_vcpus: Vec<SmpVcpuSnapshot>,
    pub(super) capture_cfg: Option<&'a SmpSnapshotCaptureCfg>,
    pub(super) group: Option<SavedGroup>,
}

pub(super) fn build_device_and_platform_snaps(
    shared: &SmpShared<'_>,
    input: PlatformBuildInput<'_>,
) -> (DeviceSnapshot, PlatformSnapshot) {
    let dev = shared.devices.lock();
    let (pit_access, pit_periodic, pit_period) = dev.pit.snapshot_state();
    let mut virtio_devs = dev.mmio_bus.snapshot_virtio();
    // The guest gave the card back, and the next start brings another one.
    virtio_devs.retain(|d| input.with_card || d.base_gpa != crate::svm_mmio::RENDER_BASE);
    let (uart_ier, uart_lcr, uart_mcr, uart_scr) = dev.uart.snapshot_state();
    let dev_snap = DeviceSnapshot {
        pic_master_imr: dev.pic_imr,
        pic_slave_imr: 0xFF,
        pic_master_vec: dev.pic_vec_base,
        pic_slave_vec: dev.pic_vec_base.wrapping_add(8),
        uart_ier,
        uart_lcr,
    };
    let app_key = input
        .capture_cfg
        .map_or_else(String::new, |c| c.app_key.clone());
    let image = input.capture_cfg.map(|c| c.image).unwrap_or_default();
    let lapic0 = input
        .smp_vcpus
        .first()
        .map_or_else(LapicSnapshot::default, |s| s.lapic);
    let plat = PlatformSnapshot {
        pic_icw_step: dev.pic_icw_step,
        pic_has_icw4: dev.pic_has_icw4,
        uart_mcr,
        uart_scr,
        pit_access,
        pit_periodic,
        pit_period,
        capture_tsc: input.capture_tsc,
        lapic: lapic0,
        cookie_gpa: input.cookie_gpa,
        cookie_gva: input.cookie_gva,
        virtio_devs,
        smp_vcpus: input.smp_vcpus,
        app_key,
        image,
        home_write_seq: input.home_write_seq,
        group: input.group,
    };
    (dev_snap, plat)
}

pub(super) struct NptCaptureCommit<'a> {
    pub(super) capture_cfg: Option<&'a SmpSnapshotCaptureCfg>,
    pub(super) flags: u64,
    pub(super) exit_after: bool,
    pub(super) guest_hz: u64,
    pub(super) home: Option<u64>,
    pub(super) home_write_seq: u64,
    pub(super) cookie_gpa: u64,
    pub(super) t0: u64,
    pub(super) vcpu_snaps: Vec<VcpuSnapshot>,
    pub(super) device_snap: DeviceSnapshot,
    pub(super) platform_snap: PlatformSnapshot,
}

pub(super) fn capture_and_store_npt(
    slot_idx: usize,
    shared: &SmpShared<'_>,
    commit: NptCaptureCommit<'_>,
) {
    let NptCaptureCommit {
        capture_cfg,
        flags,
        exit_after,
        guest_hz,
        home,
        home_write_seq,
        cookie_gpa,
        t0,
        vcpu_snaps,
        device_snap,
        platform_snap,
    } = commit;
    let raw_key = capture_cfg.map_or("smp_app", |c| c.app_key.as_str());
    let image_size = platform_snap.image.size;
    let is_base_template = (flags & SNAP_FLAG_BASE_TEMPLATE) != 0;
    let mut snap_name = String::with_capacity(5 + raw_key.len());
    append_smp_snapshot_name_into(Some(raw_key), is_base_template, &mut snap_name);
    let store_home_seq = if is_base_template { 0 } else { home_write_seq };

    // A passed-through device could still write into the memory. No processor of the guest runs again
    // after `stop`, and the freeze waited for the requests to the disks and to the storage service.
    let ended = shared
        .sparse_vm_id
        .filter(|_| exit_after && shared.devices.lock().pci_rt.is_none());
    let npt_guard = shared.npt.lock();
    if let Some(npt) = npt_guard.as_ref() {
        match crate::vm_snapshot_host::LiveVmSnapshot::capture_from_npt_v2(
            &snap_name,
            npt,
            guest_hz,
            vcpu_snaps,
            device_snap,
            Some(platform_snap),
            ended,
        ) {
            Ok(snap) => {
                drop(npt_guard);
                let cap_us = crate::cpu::now_nanos().saturating_sub(t0) / 1_000;
                {
                    let mut dev = shared.devices.lock();
                    dev.captured_snapshot_us = cap_us;
                    if exit_after {
                        dev.shutdown = Some(0);
                    }
                }
                crate::kprintln!(
                    "[vm-snapshot-smp] captured '{}' ({} vcpus, {} chunks = {} MiB, cookie_gpa={:#x}, home_seq={:#x}) in {} us",
                    snap_name,
                    snap.manifest.vcpus.len(),
                    snap.chunk_frames.len(),
                    snap.chunk_frames.len() * 2,
                    cookie_gpa,
                    home_write_seq,
                    cap_us,
                );
                // No later start could prove that such a copy fits the files.
                if home != Some(0) {
                    if let Some(client) = shared.venus_grant
                        && let Some(token) = snap.manifest.card(crate::svm_mmio::RENDER_BASE)
                    {
                        crate::gpu_bridge::parking::expect(client.grant, token);
                    }
                    let store_key = if is_base_template {
                        snap_name
                    } else {
                        String::from(raw_key)
                    };
                    crate::vm_snapshot_host::keep(crate::vm_snapshot_store::save::Copy {
                        snap,
                        key: store_key,
                        image_size,
                        home_write_seq: store_home_seq,
                        prepared: crate::live_window::is_hidden(
                            app_slot_entry(slot_idx).surface.load(Ordering::Acquire),
                        ),
                    });
                }
            }
            Err(err) => {
                crate::kprintln!("[vm-snapshot-smp] capture '{}' failed: {err}", snap_name);
            }
        }
    }
}
