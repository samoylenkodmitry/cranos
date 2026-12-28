use alloc::string::String;
use alloc::vec::Vec;
use core::cell::UnsafeCell;
use core::sync::atomic::Ordering;

use cranos_runtime::kernel_tail_13mod_hotpath::append_smp_snapshot_name_into;
use cranos_runtime::storage_rpc::FreezeVfsAction;
use cranos_runtime::vm_snapshot::{
    DeviceSnapshot, LapicSnapshot, PlatformSnapshot, SNAP_FLAG_CARD, SNAP_FLAG_EXIT_AFTER_CAPTURE,
    SNAPSHOT_CARD_BUSY, SmpVcpuSnapshot, VcpuSnapshot,
};

use super::channels::{BspPendingVfs, poll_pooled_vfs, wake_vcpu_mask};
use super::pool;
use super::shared::SmpShared;
use super::slots::{SMP_APP_BLK_CHANNELS, SMP_APP_VOL_CHANNELS, SMP_VFS_PENDING, app_slot_entry};
use super::vcpu::VcpuExecContext;
use crate::gpu_bridge::parking::may_copy;
use crate::svm::{SAVE_RAX, SAVE_RIP, Window, rd_u64, wr_u64};

pub(crate) struct SmpSnapshotCaptureCfg {
    pub app_key: String,
    pub image: cranos_runtime::vm_snapshot::SnapshotImage,
    /// Without copies the guest still writes its files before CranOS ends it.
    pub copies: bool,
}

pub(super) async fn freeze_and_drain_pooled_vfs(
    slot_idx: usize,
    shared: &SmpShared<'_>,
    copy: bool,
    bsp_blk_file: &mut Option<crate::svm_mmio::GuestDiskFile>,
    bsp_vol: &mut Option<crate::guest_volume::Volume>,
    bsp_vfs: &mut Option<BspPendingVfs>,
) -> (FreezeVfsAction, Option<u64>) {
    pool::freeze_pooled_vm(slot_idx, || {
        if let Some(file) = bsp_blk_file.as_mut() {
            let _ = SMP_APP_BLK_CHANNELS[slot_idx].service_once(file);
        }
        if let Some(vol) = bsp_vol.as_mut() {
            let _ = SMP_APP_VOL_CHANNELS[slot_idx].service_volume_once(vol);
        }
        crate::storage_bridge::serve_disks();
        let _ = shared.proxy.service_once();
        let _ = poll_pooled_vfs(slot_idx, shared, bsp_vfs);
    });

    let drain_deadline = crate::cpu::now_nanos().saturating_add(16_000_000_000);
    let ended = || crate::cpu::now_nanos() >= drain_deadline || shared.stop.load(Ordering::Acquire);
    // A snapshot cannot hold a request that the disk works on. The other requests stay in the
    // queue of the guest. vCPU 0 starts them after the snapshot. The guest is frozen, so it wakes then.
    shared.vcpu0_dev_irq_hint.store(true, Ordering::SeqCst);
    shared.wake_vcpu0_from_host();
    while !shared.pump_blk(&mut shared.devices.lock(), false) {
        if ended() {
            return (FreezeVfsAction::DeclineSnapshot, None);
        }
        if let Some(file) = bsp_blk_file.as_mut() {
            let _ = SMP_APP_BLK_CHANNELS[slot_idx].service_once(file);
        }
        if let Some(vol) = bsp_vol.as_mut() {
            let _ = SMP_APP_VOL_CHANNELS[slot_idx].service_volume_once(vol);
        }
        crate::storage_bridge::serve_disks();
        cranos_runtime::checkpoint().await;
    }
    let saved_home = match bsp_vol {
        Some(vol) if copy => {
            let Some(fingerprint) = vol.save_for_snapshot(ended).await else {
                return (FreezeVfsAction::DeclineSnapshot, None);
            };
            Some(fingerprint)
        }
        _ => None,
    };
    loop {
        let action = shared.pooled_vfs.lock().finish_for_freeze(ended());
        match action {
            FreezeVfsAction::NeedDrain => {
                crate::storage_bridge::serve_disks();
                let _ = poll_pooled_vfs(slot_idx, shared, bsp_vfs);
                cranos_runtime::checkpoint().await;
            }
            other => return (other, saved_home),
        }
    }
}

pub(super) struct PooledCaptureArgs<'a> {
    pub(super) copy: bool,
    pub(super) saved_home: Option<u64>,
    pub(super) vfs_action: FreezeVfsAction,
    pub(super) capture_cfg: Option<&'a SmpSnapshotCaptureCfg>,
    pub(super) t0: u64,
}

pub(super) unsafe fn perform_pooled_snapshot_capture(
    slot_idx: usize,
    shared: &SmpShared<'_>,
    vcpus: &[UnsafeCell<VcpuExecContext>],
    args: PooledCaptureArgs<'_>,
) -> bool {
    let PooledCaptureArgs {
        copy,
        saved_home,
        vfs_action,
        capture_cfg,
        t0,
    } = args;
    // vCPU 0 looks at the queues of the disks again.
    let mut resolved_vfs_wake_mask = 1u8;
    let vfs_ready = match vfs_action {
        FreezeVfsAction::ReadyToSnapshot => true,
        FreezeVfsAction::ApplyReply {
            vcpu_id,
            next_rip,
            ret,
            wake_waiters_mask,
        } => {
            if let Some(cell) = vcpus.get(vcpu_id as usize) {
                let vc = unsafe { &mut *cell.get() };
                unsafe {
                    wr_u64(vc.vmcb_pa, SAVE_RAX, ret);
                    wr_u64(vc.vmcb_pa, SAVE_RIP, next_rip);
                }
                vc.waiting_pooled_vfs = false;
            }
            if vcpu_id < 8 {
                resolved_vfs_wake_mask |= 1u8 << vcpu_id;
            }
            resolved_vfs_wake_mask |= wake_waiters_mask;
            SMP_VFS_PENDING[slot_idx].store(false, Ordering::Release);
            true
        }
        FreezeVfsAction::NeedDrain | FreezeVfsAction::DeclineSnapshot => false,
    };
    let group = match shared.window {
        Some(Window::Application(id, ..)) if vfs_ready && copy => crate::zygote_bridge::saved(id),
        _ => Ok(None),
    };
    let declined = if vfs_ready {
        group.as_ref().err().copied()
    } else {
        Some("a file or disk request did not end")
    };
    if let Some(reason) = declined {
        crate::kprintln!("[vm-snapshot-smp] declined capture on slot {slot_idx}: {reason}");
        app_slot_entry(slot_idx).save_order.clear();
        shared.snapshot_req_vcpu.store(u32::MAX, Ordering::Release);
        shared.snapshot_freeze.store(false, Ordering::Release);
        pool::unfreeze_pooled_vm(slot_idx);
        wake_vcpu_mask(slot_idx, resolved_vfs_wake_mask);
        return false;
    }

    let req_vcpu = shared.snapshot_req_vcpu.load(Ordering::Acquire) as usize;
    let cookie_gva = shared.snapshot_req_cookie_gva.load(Ordering::Relaxed);
    let flags = shared.snapshot_req_flags.load(Ordering::Relaxed);
    let cr3 = shared.snapshot_req_cr3.load(Ordering::Relaxed);
    let next_rip = shared.snapshot_req_next_rip.load(Ordering::Relaxed);
    let exit_after = (flags & SNAP_FLAG_EXIT_AFTER_CAPTURE) != 0;
    let with_card = flags & SNAP_FLAG_CARD != 0;

    // Another processor of the guest can use the card between the question and the freeze.
    if copy && !may_copy(flags, shared.venus_grant) {
        if let Some(cell) = vcpus.get(req_vcpu) {
            unsafe { wr_u64((*cell.get()).vmcb_pa, SAVE_RAX, SNAPSHOT_CARD_BUSY) };
        }
        shared.snapshot_req_vcpu.store(u32::MAX, Ordering::Release);
        shared.snapshot_freeze.store(false, Ordering::Release);
        pool::unfreeze_pooled_vm(slot_idx);
        wake_vcpu_mask(slot_idx, resolved_vfs_wake_mask);
        return false;
    }

    if !copy {
        // The guest has written its files, and its requests have ended. The end of the volume flushes
        // the disk.
        app_slot_entry(slot_idx).save_order.clear();
        shared.snapshot_req_vcpu.store(u32::MAX, Ordering::Release);
        shared.snapshot_freeze.store(false, Ordering::Release);
        if exit_after {
            let mut dev = shared.devices.lock();
            dev.captured_snapshot_us = 1;
            dev.shutdown = Some(0);
            drop(dev);
            shared.stop.store(true, Ordering::Release);
        } else {
            pool::unfreeze_pooled_vm(slot_idx);
            wake_vcpu_mask(slot_idx, resolved_vfs_wake_mask);
        }
        return exit_after;
    }

    // The file requests of the guest have ended, so the mark covers all of its own changes.
    let home = saved_home.or_else(|| {
        crate::home_mark::keep(app_slot_entry(slot_idx).surface.load(Ordering::Acquire))
    });
    let home_write_seq = home.unwrap_or(0);

    let host_tsc = unsafe { core::arch::x86_64::_rdtsc() };
    let (capture_tsc, guest_hz) = vcpus.first().map_or((host_tsc, shared.tsc_hz), |c| unsafe {
        let vmcb = (*c.get()).vmcb_pa;
        (
            crate::guest_clock::guest_tsc(vmcb, host_tsc),
            crate::guest_clock::guest_hz(vmcb),
        )
    });
    let cookie_gpa = if cookie_gva != 0 {
        unsafe { crate::svm_mmio::packet_page(&shared.mem, cr3, cookie_gva) }.unwrap_or(0)
    } else {
        0
    };

    let mut vcpu_snaps = Vec::with_capacity(vcpus.len());
    let mut smp_vcpus = Vec::with_capacity(vcpus.len());
    for (i, cell) in vcpus.iter().enumerate() {
        let vc = unsafe { &*cell.get() };
        let is_cap = i == req_vcpu;
        let vc_snap = if vc.initialized {
            let rip = if is_cap {
                next_rip
            } else {
                unsafe { rd_u64(vc.vmcb_pa, SAVE_RIP) }
            };
            let rax = if is_cap {
                1u64
            } else {
                unsafe { rd_u64(vc.vmcb_pa, SAVE_RAX) }
            };
            unsafe {
                crate::vm_snapshot_host::capture_vcpu_from_vmcb_id(
                    i as u8,
                    vc.vmcb_pa,
                    &vc.regs,
                    &vc.guest_fx,
                    vc.guest_xcr0,
                    rip,
                    rax,
                )
            }
        } else {
            VcpuSnapshot {
                vcpu_id: i as u8,
                ..VcpuSnapshot::default()
            }
        };
        vcpu_snaps.push(vc_snap);

        let vst = vc.vlapic.snapshot_state(host_tsc);
        let irr = shared.notify[i].snapshot_irr();
        smp_vcpus.push(SmpVcpuSnapshot {
            apic_base: vc.apic_base,
            x2apic: vst.x2apic,
            lapic: LapicSnapshot {
                apic_base: vc.apic_base,
                tpr: vst.tpr,
                ldr: vst.ldr,
                dfr: vst.dfr,
                svr: vst.svr,
                icr_lo: vst.icr_lo,
                icr_hi: vst.icr_hi,
                lvt: vst.lvt,
                timer_init: vst.timer_init,
                timer_dcr: vst.timer_dcr,
            },
            timer_remaining_tsc: vst.timer_remaining_tsc,
            timer_period_tsc: vst.timer_period_tsc,
            isr: vst.isr,
            irr,
            initialized: vc.initialized,
            halted: vc.halted,
            capturing: is_cap,
        });
    }

    let (device_snap, platform_snap) = {
        let dev = shared.devices.lock();
        let (pit_access, pit_periodic, pit_period) = dev.pit.snapshot_state();
        let mut virtio_devs = dev.mmio_bus.snapshot_virtio();
        // The guest gave the card back, and the next start brings another one.
        virtio_devs.retain(|d| with_card || d.base_gpa != crate::svm_mmio::RENDER_BASE);
        let (uart_ier, uart_lcr, uart_mcr, uart_scr) = dev.uart.snapshot_state();
        let dev_snap = DeviceSnapshot {
            pic_master_imr: dev.pic_imr,
            pic_slave_imr: 0xFF,
            pic_master_vec: dev.pic_vec_base,
            pic_slave_vec: dev.pic_vec_base.wrapping_add(8),
            uart_ier,
            uart_lcr,
        };
        let app_key = capture_cfg.map_or_else(String::new, |c| c.app_key.clone());
        let image = capture_cfg.map(|c| c.image).unwrap_or_default();
        let lapic0 = smp_vcpus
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
            capture_tsc,
            lapic: lapic0,
            cookie_gpa,
            cookie_gva,
            virtio_devs,
            smp_vcpus,
            app_key,
            image,
            home_write_seq,
            group: group.unwrap_or_default(),
        };
        (dev_snap, plat)
    };

    let raw_key = capture_cfg.map_or("smp_app", |c| c.app_key.as_str());
    let image_size = platform_snap.image.size;
    let is_base_template = (flags & cranos_runtime::vm_snapshot::SNAP_FLAG_BASE_TEMPLATE) != 0;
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

    app_slot_entry(slot_idx).save_order.clear();
    shared.snapshot_req_vcpu.store(u32::MAX, Ordering::Release);
    shared.snapshot_freeze.store(false, Ordering::Release);
    if exit_after {
        shared.stop.store(true, Ordering::Release);
    } else {
        pool::unfreeze_pooled_vm(slot_idx);
        wake_vcpu_mask(slot_idx, resolved_vfs_wake_mask);
    }
    exit_after
}
