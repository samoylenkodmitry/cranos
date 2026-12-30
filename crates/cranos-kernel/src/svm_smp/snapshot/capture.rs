use alloc::vec::Vec;
use core::cell::UnsafeCell;
use core::sync::atomic::Ordering;

use cranos_runtime::storage_rpc::FreezeVfsAction;
use cranos_runtime::vm_snapshot::{
    LapicSnapshot, SNAP_FLAG_CARD, SNAP_FLAG_EXIT_AFTER_CAPTURE, SNAPSHOT_CARD_BUSY,
    SmpVcpuSnapshot, VcpuSnapshot,
};

use super::super::channels::wake_vcpu_mask;
use super::super::pool;
use super::super::shared::SmpShared;
use super::super::slots::{SMP_VFS_PENDING, app_slot_entry};
use super::super::vcpu::VcpuExecContext;
use super::state::{
    NptCaptureCommit, PlatformBuildInput, build_device_and_platform_snaps, capture_and_store_npt,
};
use super::types::PooledCaptureArgs;
use crate::gpu_bridge::parking::may_copy;
use crate::svm::{SAVE_RAX, SAVE_RIP, Window, rd_u64, wr_u64};

pub(in crate::svm_smp) unsafe fn perform_pooled_snapshot_capture(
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

    let (device_snap, platform_snap) = build_device_and_platform_snaps(
        shared,
        PlatformBuildInput {
            capture_tsc,
            cookie_gpa,
            cookie_gva,
            with_card,
            home_write_seq,
            smp_vcpus,
            capture_cfg,
            group: group.unwrap_or_default(),
        },
    );

    capture_and_store_npt(
        slot_idx,
        shared,
        NptCaptureCommit {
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
        },
    );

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
