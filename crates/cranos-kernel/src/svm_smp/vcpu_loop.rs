use core::arch::asm;
use core::sync::atomic::Ordering;

use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::guest_user::CopyError;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::{InlineHpaBuf, SerialChunkBuf};
use cranos_runtime::start_record::{Part, Step, Stop};
use cranos_runtime::storage_rpc::{PooledVfsReq, PooledVfsResume, PooledVfsSubmit};
use cranos_runtime::vcpu_sched::DEFAULT_SLICE_US;
use cranos_runtime::vlapic::{
    APIC_BASE_EN, APIC_BASE_EXTD, IcrAction, X2APIC_MSR_BASE, X2APIC_MSR_END, pci_msi_ipi_dest,
};
use cranos_runtime::vm_snapshot::{HC_SNAPSHOT_POLL, HC_SNAPSHOT_READY, SNAPSHOT_CARD_BUSY};

use super::channels::{ProxyRequest, wake_vcpu_mask};
use super::direct_vfs;
use super::pool;
use super::shared::{SmpShared, VcpuRunner};
use super::slots::{
    ExitStat, LAPIC_BASE, LAPIC_END, SERVICE_WAIT_US, SMP_SVC_DONE, SmpSlot, VMEXIT_VINTR,
    has_disk_request, try_app_slot_entry,
};
use super::vcpu::{
    ApHostContext, ApHostTimer, ApTimerFlags, VcpuExecContext, VcpuSliceResult, arm_vintr,
    clear_vintr, sync_ap_host_timer,
};
use crate::gpu_bridge::parking::may_copy;
use crate::storage_bridge::{
    HC_STORAGE_SVC_HELLO, HC_STORAGE_SVC_RECV, HC_STORAGE_SVC_SEND, Service,
};
use crate::svm::{
    EFER_SVME, HC_AUDIO_RECV, HC_AUDIO_SEND, HC_CANCEL_ON_DISPLAY, HC_CANCEL_ON_UNMAP,
    HC_CLIPBOARD_GET, HC_CLIPBOARD_POLL, HC_CLIPBOARD_PUT, HC_CLOCK, HC_GPU_SVC_RECV,
    HC_GPU_SVC_SEND, HC_NET_RECV, HC_NET_SEND, HC_OPEN_INBOX_POLL, HC_OPEN_INBOX_READ, HC_SHUTDOWN,
    HC_SURFACE_META, HC_USB_NET_RECV, HC_USB_NET_SEND, HC_VENUS_PRESENT, HC_VFS_RO, HC_WINDOW_MARK,
    HC_WINDOW_META_V2, HC_WINDOW_POLL_EVENT, HC_WINDOW_POLL_V2, HC_WINDOW_PRESENT,
    HC_WINDOW_PRESENT_GVA, HC_WINDOW_PRESENT_V2, HC_WINDOW_XRGB_GVA, LAST_WINDOW_H,
    LAST_WINDOW_PRESENTS, LAST_WINDOW_W, MAX_VM_WINDOW_H, MAX_VM_WINDOW_W, MSR_EFER,
    MSR_VM_HSAVE_PA, SAVE_CR2, SAVE_CR3, SAVE_CR4, SAVE_CSTAR, SAVE_EFER, SAVE_FS_BASE, SAVE_G_PAT,
    SAVE_GS_BASE, SAVE_KERNEL_GS_BASE, SAVE_LSTAR, SAVE_RAX, SAVE_RFLAGS, SAVE_RIP, SAVE_SFMASK,
    SAVE_STAR, VMCB_CLEAN, VMCB_CLEAN_ALL, VMCB_CLEAN_CR2, VMCB_CLEAN_CRX, VMCB_CLEAN_NP,
    VMCB_EVENTINJ, VMCB_EXITCODE, VMCB_EXITINFO1, VMCB_EXITINFO2, VMCB_EXITINTINFO,
    VMCB_GUEST_ASID, VMCB_INT_SHADOW, VMCB_NEXT_RIP, VMCB_TLB_CONTROL, VMEXIT_CPUID, VMEXIT_HLT,
    VMEXIT_INTR, VMEXIT_IOIO, VMEXIT_MSR, VMEXIT_NMI, VMEXIT_NPF, VMEXIT_PAUSE, VMEXIT_VMMCALL,
    VMEXIT_XSETBV, Window, XsaveState, fill_alpha_opaque_swar, handle_clipboard_get,
    handle_clipboard_poll, handle_clipboard_put, handle_gpu_svc_recv, handle_gpu_svc_send,
    handle_guest_xsetbv, handle_open_inbox_poll, handle_open_inbox_read, handle_storage_svc_hello,
    handle_storage_svc_recv, handle_storage_svc_send, handle_window_meta_v2,
    handle_window_present_v2, handle_zygote_event, handle_zygote_hello, handle_zygote_recv,
    inject_user_page_fault, pending_device_irq, probe_host_xsave_avx, rd_u64, rdmsr,
    run_vmrun_with_state, wr_u8, wr_u32, wr_u64, wrmsr,
};
use crate::svm_mmio::MmioOp;
use crate::zygote_bridge::{HC_ZYGOTE_EVENT, HC_ZYGOTE_HELLO, HC_ZYGOTE_RECV};

pub(super) unsafe fn run_vcpu_slice(
    vc: &mut VcpuExecContext,
    shared: &SmpShared<'_>,
    ap: &mut ApHostContext,
    pool_ap_idx: Option<usize>,
) -> VcpuSliceResult {
    let vcpu_id = vc.vcpu_id;
    let notify = &shared.notify[vcpu_id as usize];
    let host_xsave = ap.host_xsave;
    if !unsafe { vc.ensure_initialized(shared, host_xsave.is_some()) } {
        shared.stop.store(true, Ordering::Release);
        shared.wake_all_aps();
        return VcpuSliceResult::Exited;
    }

    let v = vc.vmcb_pa;
    if vc.waiting_pooled_vfs {
        if let Some(slot_idx) = shared.pooled_slot {
            let resume = shared.pooled_vfs.lock().poll_vcpu_resume(vcpu_id);
            match resume {
                PooledVfsResume::Ready {
                    ret,
                    next_rip,
                    wake_waiters_mask,
                } => {
                    unsafe {
                        wr_u64(v, SAVE_RAX, ret);
                        wr_u64(v, SAVE_RIP, next_rip);
                    }
                    vc.waiting_pooled_vfs = false;
                    wake_vcpu_mask(slot_idx, wake_waiters_mask);
                }
                PooledVfsResume::StillWaiting => {
                    if shared.stop.load(Ordering::Acquire) {
                        vc.waiting_pooled_vfs = false;
                        return VcpuSliceResult::Exited;
                    }
                    return VcpuSliceResult::Halted { deadline_tsc: None };
                }
                PooledVfsResume::Aborted => {
                    vc.waiting_pooled_vfs = false;
                    return VcpuSliceResult::Exited;
                }
                PooledVfsResume::NotOwner => {
                    vc.waiting_pooled_vfs = false;
                }
            }
        } else {
            vc.waiting_pooled_vfs = false;
        }
    }
    let desired_asid = vc.asid.max(1);
    if vc.vmcb_asid != desired_asid {
        unsafe { wr_u32(v, VMCB_GUEST_ASID, desired_asid) };
        vc.vmcb_asid = desired_asid;
        vc.vmcb_clean = 0;
    }
    if vc.last_host_apic_id != ap.host_apic_id {
        // AMD APM Vol 2 §15.15.3 & §15.16: migrating a VMCB to a different physical core
        // invalidates cached VMCB state and requires flushing this vCPU's ASID TLB entries
        // on the destination core in case it ran here earlier before guest `invlpg`s.
        vc.vmcb_clean = 0;
        if vc.last_host_apic_id != u32::MAX {
            let cur_tlb = unsafe { *((v as *const u8).add(VMCB_TLB_CONTROL)) };
            if cur_tlb != 1 {
                unsafe { wr_u8(v, VMCB_TLB_CONTROL, if ap.flush_by_asid { 3 } else { 1 }) };
            }
        }
        vc.last_host_apic_id = ap.host_apic_id;
        notify
            .host_apic_id
            .store(ap.host_apic_id, Ordering::Release);
    }
    if ap.last_vmcb_pa != v {
        vc.vmcb_clean = 0;
        ap.last_vmcb_pa = v;
    }
    if vc.force_tlb_flush {
        unsafe { wr_u8(v, VMCB_TLB_CONTROL, 1) };
        vc.vmcb_clean &= !VMCB_CLEAN_NP;
        vc.force_tlb_flush = false;
    }

    let VcpuExecContext {
        regs,
        guest_fx,
        vlapic,
        local_exits,
        halt_poll,
        present_buf,
        ..
    } = vc;
    let mut guest_xcr0 = vc.guest_xcr0;
    let mut apic_base = vc.apic_base;
    let mut local_npt_gen = vc.local_npt_gen;
    let mut policy_epoch = ap.policy_epoch;
    let mut halted = vc.halted;
    let mut waiting_pooled_vfs = vc.waiting_pooled_vfs;
    let mut vintr_armed = vc.vintr_armed;
    let mut vmcb_clean = vc.vmcb_clean;
    let host_ticks_per_ms = ap.host_ticks_per_ms;
    let mut host_timer = ap.host_timer;
    let host_fx = &mut ap.host_fx;
    let vmcb_clean_supported = ap.vmcb_clean_supported;

    // Dekker SeqCst publication: makes this vCPU visible to concurrent `drain_deferred_frees`
    // before checking `npt_gen` at the top of the loop so no reclaimed frame is freed early.
    notify.seen_npt_gen.store(local_npt_gen, Ordering::SeqCst);

    let slice_cycles = (shared.tsc_hz / 250).max(1);
    let preempt_cycles = (shared.tsc_hz.saturating_mul(DEFAULT_SLICE_US) / 1_000_000).max(1);
    let mut slice_start = unsafe { core::arch::x86_64::_rdtsc() };
    let mut preempt_start = slice_start;
    let mut slice_result = VcpuSliceResult::Exited;
    // The last stop of this guest and its time, until CranOS has answered it.
    let mut stopped: Option<(Stop, u64)> = None;

    unsafe {
        while !shared.stop.load(Ordering::Acquire) {
            let cur_gen = shared.npt_gen.newest();
            if cur_gen != local_npt_gen {
                wr_u8(v, VMCB_TLB_CONTROL, 1);
                vmcb_clean &= !VMCB_CLEAN_NP;
                local_npt_gen = cur_gen;
                notify.seen_npt_gen.store(cur_gen, Ordering::SeqCst);
                if shared.has_deferred_frees.load(Ordering::SeqCst) {
                    shared.drain_deferred_frees();
                }
            }
            if vcpu_id == 0
                && ((shared.gpu_service_ctrl && crate::gpu_bridge::is_service_stopping())
                    || shared.storage_service.is_some_and(Service::is_stopping))
            {
                shared.stop.store(true, Ordering::Release);
                shared.wake_all_aps();
                break;
            }
            if shared.memory_wait.load(Ordering::Acquire) {
                if pool_ap_idx.is_some() {
                    shared.memory_wait_parked.mark(vcpu_id);
                    if !shared.memory_wait.load(Ordering::SeqCst) {
                        shared.memory_wait_parked.clear(vcpu_id);
                        continue;
                    }
                    slice_result = VcpuSliceResult::Halted { deadline_tsc: None };
                    break;
                }
                let idle_now = core::arch::x86_64::_rdtsc();
                sync_ap_host_timer(
                    vlapic,
                    idle_now,
                    shared.tsc_hz,
                    host_ticks_per_ms,
                    ApTimerFlags {
                        need_1ms_poll: false,
                        halted: true,
                        pooled_preempt_cap: false,
                    },
                    &mut host_timer,
                );
                crate::smp::enter_deep_idle_sti();
                crate::power::sync_current_core_policy(&mut policy_epoch);
                if let ApHostTimer::Oneshot {
                    expired_possible, ..
                } = &mut host_timer
                {
                    *expired_possible = true;
                }
                continue;
            }
            let now = core::arch::x86_64::_rdtsc();
            if let Some(ap_idx) = pool_ap_idx {
                let eventinj_pending = (rd_u64(v, VMCB_EVENTINJ) & (1 << 31)) != 0;
                if (!eventinj_pending && shared.snapshot_freeze.load(Ordering::Acquire))
                    || pool::is_worker_draining_fast(ap_idx)
                {
                    slice_result = VcpuSliceResult::Preempted;
                    break;
                }
                if now.wrapping_sub(preempt_start) >= preempt_cycles {
                    if pool::needs_worker(now) {
                        slice_result = VcpuSliceResult::Preempted;
                        break;
                    }
                    preempt_start = now;
                }
            }
            if now.wrapping_sub(slice_start) >= slice_cycles {
                crate::power::sync_current_core_policy(&mut policy_epoch);
                if !halted && (!shared.gpu_service_ctrl || crate::gpu_bridge::has_active_clients())
                {
                    crate::power::note_guest_activity(
                        shared.direct_gpu
                            || (shared.gpu_service_ctrl && crate::gpu_bridge::has_active_clients())
                            || shared.venus_grant.is_some(),
                    );
                }
                shared.exit_stats().flush_from(local_exits);
                slice_start = now;
            }

            // 1. Virtual LAPIC timer + cross-vCPU IPI IRR delivery.
            if let Some(tvec) = vlapic.poll_timer(now) {
                notify.raise_vector_local(tvec);
            }
            let can_accept_irq = (rd_u64(v, SAVE_RFLAGS) & (1 << 9)) != 0
                && (rd_u64(v, VMCB_INT_SHADOW) & 1) == 0
                && (rd_u64(v, VMCB_EVENTINJ) & (1 << 31)) == 0;
            if can_accept_irq {
                clear_vintr(v, &mut vintr_armed, &mut vmcb_clean);
            }
            if let Some(irr) = notify.snapshot_irr_if_nonempty()
                && let Some(vec) = vlapic.select_deliverable(&irr)
            {
                if can_accept_irq {
                    notify.clear_vector(vec);
                    vlapic.mark_in_service(vec);
                    wr_u64(v, VMCB_EVENTINJ, (1u64 << 31) | (vec as u64));
                    clear_vintr(v, &mut vintr_armed, &mut vmcb_clean);
                } else {
                    arm_vintr(v, vec, &mut vintr_armed, &mut vmcb_clean);
                }
            }

            // 2. vCPU 0 services Venus completions, direct-GPU MSIs, and legacy PIC/PIT IRQs.
            // Lock `shared.devices` only when a host GPU MSI fired, Venus/gpu_ctrl is active,
            // legacy PIT IRQ 0 is unmasked, or a device MMIO/IO exit raised `vcpu0_dev_irq_hint`.
            if vcpu_id == 0 {
                let msi_pending = (shared.direct_gpu || shared.gpu_service_ctrl)
                    && crate::idt::has_gpu_msi_pending();
                let eventinj_free = (rd_u64(v, VMCB_EVENTINJ) & (1 << 31)) == 0;
                let gpu_ctrl_needs_poll = shared.has_gpu_ctrl
                    && (!shared.gpu_service_ctrl
                        || !crate::gpu_bridge::is_service_hypercall_active()
                        || crate::gpu_bridge::has_service_hypercall_wake());
                let hinted = cranos_runtime::ap_service::look_at_devices(
                    &shared.vcpu0_dev_irq_hint,
                    eventinj_free,
                    || {
                        gpu_ctrl_needs_poll
                            || shared.storage_service.is_some_and(Service::must_ring)
                            || shared
                                .venus_grant
                                .is_some_and(crate::gpu_bridge::has_guest_work_for_grant)
                            || shared.vcpu0_pit_runs.load(Ordering::Acquire)
                    },
                );
                let need_dev_poll = hinted || msi_pending || shared.has_free_blk_reply();
                if need_dev_poll {
                    let mut dev = shared.devices.lock();
                    if !shared.blk_wait.is_taken() {
                        shared.pump_blk(&mut dev, true);
                    }
                    if msi_pending && let Some(pci) = dev.pci_rt.as_mut() {
                        let mut any_msi = false;
                        let x2apic_active = vlapic.is_x2apic();
                        pci.drain_pending_guest_irqs(|msi_vec, dest_id, logical| {
                            any_msi = true;
                            let dest = pci_msi_ipi_dest(dest_id, logical, x2apic_active);
                            shared.dispatch_icr(
                                0,
                                IcrAction::Fixed {
                                    dest,
                                    vector: msi_vec,
                                },
                                local_exits,
                            );
                        });
                        if any_msi
                            && let Some(irr2) = notify.snapshot_irr_if_nonempty()
                            && let Some(vec) = vlapic.select_deliverable(&irr2)
                        {
                            let eventinj_free = (rd_u64(v, VMCB_EVENTINJ) & (1 << 31)) == 0;
                            if eventinj_free && can_accept_irq {
                                notify.clear_vector(vec);
                                vlapic.mark_in_service(vec);
                                wr_u64(v, VMCB_EVENTINJ, (1u64 << 31) | (vec as u64));
                                clear_vintr(v, &mut vintr_armed, &mut vmcb_clean);
                            } else {
                                arm_vintr(v, vec, &mut vintr_armed, &mut vmcb_clean);
                            }
                        }
                    }
                    if (rd_u64(v, VMCB_EVENTINJ) & (1 << 31)) == 0 {
                        if dev.mmio_bus.has_gpu_ctrl() {
                            let mut ensure_ram = |gpa: u64, len: usize| {
                                shared.ensure_ram_mapped(gpa, len);
                            };
                            let _ = dev
                                .mmio_bus
                                .pump_gpu_ctrl_with_ram(&shared.mem, &mut ensure_ram);
                        }
                        if dev.mmio_bus.venus_grant().is_some() {
                            let mut npt_guard = shared.npt.lock();
                            if let Some(npt) = npt_guard.as_mut() {
                                let _ = dev.mmio_bus.pump_venus_completions(
                                    npt,
                                    || {
                                        shared.leave_old_pages_from(
                                            vcpu_id,
                                            v,
                                            1,
                                            &mut vmcb_clean,
                                            &mut local_npt_gen,
                                        );
                                    },
                                    || shared.alloc_sparse_frame(),
                                    &shared.mem,
                                );
                            }
                        }
                        // Deliver legacy PIT IRQ 0 and PIC device IRQs when EVENTINJ is still empty.
                        let d = &mut *dev;
                        let pic_ok = d.pic_icw_step == 0 && d.pic_vec_base >= 0x20;
                        if can_accept_irq {
                            let pit_fired = if pic_ok && (d.pic_imr & 1) == 0 {
                                let base = d.pic_vec_base;
                                let last_tick = &mut d.last_tick;
                                d.pit.deliver_if_due(now, || {
                                    wr_u64(v, VMCB_EVENTINJ, (1u64 << 31) | (base as u64));
                                    *last_tick = core::arch::x86_64::_rdtsc();
                                    true
                                })
                            } else {
                                false
                            };
                            if pit_fired {
                                shared.vcpu0_pit_runs.store(d.pit_runs(), Ordering::Release);
                            }
                            if !pit_fired
                                && pic_ok
                                && let Some(irq) = pending_device_irq(
                                    &d.mmio_bus,
                                    d.pic_imr,
                                    &mut d.next_device_irq,
                                )
                            {
                                wr_u64(
                                    v,
                                    VMCB_EVENTINJ,
                                    (1u64 << 31) | (d.pic_vec_base.wrapping_add(irq) as u64),
                                );
                                let mut peek_more = d.next_device_irq;
                                if pending_device_irq(&d.mmio_bus, d.pic_imr, &mut peek_more)
                                    .is_some()
                                {
                                    shared.vcpu0_dev_irq_hint.store(true, Ordering::Release);
                                }
                            }
                        } else if pic_ok {
                            let mut peek_next = d.next_device_irq;
                            let dev_pending =
                                pending_device_irq(&d.mmio_bus, d.pic_imr, &mut peek_next)
                                    .is_some();
                            if dev_pending {
                                shared.vcpu0_dev_irq_hint.store(true, Ordering::Release);
                            }
                            let pic_pending =
                                ((d.pic_imr & 1) == 0 && d.pit.due(now)) || dev_pending;
                            if pic_pending {
                                arm_vintr(v, d.pic_vec_base, &mut vintr_armed, &mut vmcb_clean);
                            }
                        }
                    } else {
                        // The guest gets another interrupt now. The disk interrupt follows it.
                        let pic_ok = dev.pic_icw_step == 0 && dev.pic_vec_base >= 0x20;
                        let mut peek = dev.next_device_irq;
                        if pic_ok
                            && pending_device_irq(&dev.mmio_bus, dev.pic_imr, &mut peek).is_some()
                        {
                            shared.vcpu0_dev_irq_hint.store(true, Ordering::Release);
                            arm_vintr(v, dev.pic_vec_base, &mut vintr_armed, &mut vmcb_clean);
                        }
                    }
                }
            }

            let gpu_ctrl_needs_1ms = shared.has_gpu_ctrl
                && (!shared.gpu_service_ctrl || !crate::gpu_bridge::is_service_hypercall_active());
            let need_1ms_poll = vcpu_id == 0
                && (gpu_ctrl_needs_1ms || shared.vcpu0_pit_runs.load(Ordering::Acquire));

            if halted {
                // The wait after a halt is no work.
                if let Some((stop, left)) = stopped.take() {
                    shared.start.answered(stop, shared.ns_between(left, now));
                }
                if (rd_u64(v, VMCB_EVENTINJ) & (1 << 31)) == 0 {
                    if shared.stop.load(Ordering::Acquire) {
                        break;
                    }
                    let check_wake = |ts: u64| -> bool {
                        notify.has_any_irr()
                            || vlapic.timer_due(ts)
                            || shared.npt_gen.newest() != local_npt_gen
                            || (vcpu_id == 0
                                && (((shared.direct_gpu || shared.gpu_service_ctrl)
                                    && crate::idt::has_gpu_msi_pending())
                                    || shared.vcpu0_dev_irq_hint.load(Ordering::Acquire)
                                    || shared.has_free_blk_reply()
                                    || (shared.gpu_service_ctrl
                                        && (crate::gpu_bridge::is_service_stopping()
                                            || crate::gpu_bridge::service_vcpu0_needs_wake()))
                                    || shared.storage_service.is_some_and(|service| {
                                        service.is_stopping() || service.keeps_awake()
                                    })
                                    || shared
                                        .venus_grant
                                        .is_some_and(crate::gpu_bridge::has_guest_work_for_grant)))
                    };
                    let check_now = core::arch::x86_64::_rdtsc();
                    if check_wake(check_now) {
                        local_exits.inc(ExitStat::HaltWake);
                        continue;
                    }
                    shared.start.sleeps(
                        vcpu_id,
                        || shared.pooled_slot.is_some_and(has_disk_request),
                        crate::cpu::now_nanos,
                    );
                    if let Some(ap_idx) = pool_ap_idx
                        && (pool::needs_worker(check_now) || pool::is_worker_draining_fast(ap_idx))
                    {
                        let cycles_1ms = (shared.tsc_hz / 1000).max(1);
                        let deadline_tsc = match (vlapic.next_timer_deadline(), need_1ms_poll) {
                            (Some(d), true) => Some(d.min(check_now.saturating_add(cycles_1ms))),
                            (None, true) => Some(check_now.saturating_add(cycles_1ms)),
                            (d, false) => d,
                        };
                        slice_result = VcpuSliceResult::Halted { deadline_tsc };
                        break;
                    }
                    let poll_budget = halt_poll.poll_cycles();
                    if poll_budget > 0 {
                        let venus_app_slot = match shared.slot {
                            SmpSlot::App(i) if vcpu_id == 0 && shared.venus_grant.is_some() => {
                                Some(i)
                            }
                            _ => None,
                        };
                        let is_service_vcpu0 = vcpu_id == 0 && shared.gpu_service_ctrl;
                        let polling_storage = shared.storage_service.filter(|_| vcpu_id == 0);
                        notify.polling.store(true, Ordering::Release);
                        if let Some(slot_i) = venus_app_slot {
                            crate::gpu_bridge::set_smp_client_polling(slot_i, true);
                        }
                        if is_service_vcpu0 {
                            crate::gpu_bridge::set_service_polling(true);
                        }
                        if let Some(service) = polling_storage {
                            service.set_polling(true);
                        }
                        let mut hit = false;
                        loop {
                            let poll_now = core::arch::x86_64::_rdtsc();
                            if shared.stop.load(Ordering::Relaxed) || check_wake(poll_now) {
                                hit = true;
                                break;
                            }
                            if poll_now.wrapping_sub(check_now) >= poll_budget
                                || pool_ap_idx.is_some_and(|ap| {
                                    pool::needs_worker(poll_now)
                                        || pool::is_worker_draining_fast(ap)
                                })
                            {
                                break;
                            }
                            if vcpu_id == 0 && (shared.direct_gpu || shared.gpu_service_ctrl) {
                                asm!("sti; pause; cli", options(nomem, nostack));
                                if let ApHostTimer::Oneshot {
                                    expired_possible, ..
                                } = &mut host_timer
                                {
                                    *expired_possible = true;
                                }
                            } else {
                                core::hint::spin_loop();
                            }
                        }
                        shared.start.part(Part::Wait, || shared.ns_since(check_now));
                        // SeqCst barrier ensures any concurrent sender seeing `polling == true`
                        // has already made its IRR bit or Venus/NVENC/service hint visible
                        // before the next `check_wake` or `hlt`.
                        notify.polling.store(false, Ordering::SeqCst);
                        if let Some(slot_i) = venus_app_slot {
                            crate::gpu_bridge::set_smp_client_polling(slot_i, false);
                        }
                        if is_service_vcpu0 {
                            crate::gpu_bridge::set_service_polling(false);
                        }
                        if let Some(service) = polling_storage {
                            service.set_polling(false);
                        }
                        if hit
                            || shared.stop.load(Ordering::Acquire)
                            || check_wake(core::arch::x86_64::_rdtsc())
                        {
                            halt_poll.record_hit();
                            local_exits.inc(ExitStat::HaltPollHit);
                            continue;
                        }
                        halt_poll.record_miss();
                    }
                    if pool_ap_idx.is_some() {
                        let after_now = core::arch::x86_64::_rdtsc();
                        let cycles_1ms = (shared.tsc_hz / 1000).max(1);
                        let deadline_tsc = match (vlapic.next_timer_deadline(), need_1ms_poll) {
                            (Some(d), true) => Some(d.min(after_now.saturating_add(cycles_1ms))),
                            (None, true) => Some(after_now.saturating_add(cycles_1ms)),
                            (d, false) => d,
                        };
                        slice_result = VcpuSliceResult::Halted { deadline_tsc };
                        break;
                    }
                    let block_start = core::arch::x86_64::_rdtsc();
                    sync_ap_host_timer(
                        vlapic,
                        block_start,
                        shared.tsc_hz,
                        host_ticks_per_ms,
                        ApTimerFlags {
                            need_1ms_poll,
                            halted: true,
                            pooled_preempt_cap: false,
                        },
                        &mut host_timer,
                    );
                    crate::smp::enter_deep_idle_sti();
                    crate::power::sync_current_core_policy(&mut policy_epoch);
                    if let ApHostTimer::Oneshot {
                        expired_possible, ..
                    } = &mut host_timer
                    {
                        *expired_possible = true;
                    }
                    let block_cycles = core::arch::x86_64::_rdtsc().wrapping_sub(block_start);
                    halt_poll.record_block(block_cycles);
                    continue;
                }
                halted = false;
            }

            sync_ap_host_timer(
                vlapic,
                now,
                shared.tsc_hz,
                host_ticks_per_ms,
                ApTimerFlags {
                    need_1ms_poll,
                    halted: false,
                    pooled_preempt_cap: pool_ap_idx.is_some(),
                },
                &mut host_timer,
            );
            // Another processor waits from here to `leave`, so nothing between them takes a lock.
            let pages_changed = notify.inside.enter(&shared.npt_gen, &mut local_npt_gen);
            if pages_changed {
                wr_u8(v, VMCB_TLB_CONTROL, 1);
                vmcb_clean &= !VMCB_CLEAN_NP;
                notify.seen_npt_gen.store(local_npt_gen, Ordering::SeqCst);
            }
            wr_u32(
                v,
                VMCB_CLEAN,
                if vmcb_clean_supported { vmcb_clean } else { 0 },
            );
            let entered = core::arch::x86_64::_rdtsc();
            if let Some((stop, left)) = stopped.take() {
                shared
                    .start
                    .answered(stop, shared.ns_between(left, entered));
            }
            let event = || {
                Some(rd_u64(v, VMCB_EVENTINJ))
                    .filter(|event| event & (1 << 31) != 0)
                    .map(|event| event as u8)
            };
            shared.start.works(vcpu_id, event, crate::cpu::now_nanos);
            run_vmrun_with_state(
                v,
                ap.host_vmcb_pa,
                regs,
                host_fx,
                guest_fx,
                host_xsave,
                guest_xcr0,
            );
            let left = core::arch::x86_64::_rdtsc();
            shared
                .start
                .part(Part::Inside, || shared.ns_between(entered, left));
            notify.inside.leave();
            if pages_changed && shared.has_deferred_frees.load(Ordering::SeqCst) {
                shared.drain_deferred_frees();
            }
            wr_u8(v, VMCB_TLB_CONTROL, 0);
            vmcb_clean = VMCB_CLEAN_ALL;

            let exit_code = rd_u64(v, VMCB_EXITCODE);
            let exit_info1 = rd_u64(v, VMCB_EXITINFO1);
            let exit_info2 = rd_u64(v, VMCB_EXITINFO2);
            let exit_int_info = rd_u64(v, VMCB_EXITINTINFO);
            if !shared.start.is_over() {
                let stop = match Stop::of(exit_code, exit_info2, regs.rcx as u32) {
                    Stop::Device if crate::svm_mmio::is_disk(exit_info2) => Stop::Disk,
                    stop => stop,
                };
                stopped = Some((stop, left));
            }
            if (exit_int_info & (1 << 31)) != 0 {
                // AMD APM §15.20: Event delivery (e.g. LAPIC timer/IPI vector) was intercepted
                // by a VMEXIT such as a CoW VMEXIT_NPF on kernel stack push. Re-inject it into
                // VMCB_EVENTINJ so the interrupt is never dropped and vlapic.isr never wedges.
                wr_u64(v, VMCB_EVENTINJ, exit_int_info);
            }

            match exit_code {
                VMEXIT_INTR | VMEXIT_NMI => {
                    local_exits.inc(ExitStat::Intr);
                    if let ApHostTimer::Oneshot {
                        expired_possible, ..
                    } = &mut host_timer
                    {
                        *expired_possible = true;
                    }
                    let host_if: u64;
                    asm!("pushfq; pop {}", out(reg) host_if, options(nomem));
                    if (host_if & 0x200) == 0 {
                        asm!("sti; nop; nop; cli", options(nomem, nostack));
                    } else {
                        asm!("nop; nop", options(nomem, nostack));
                    }
                }
                VMEXIT_VINTR => {
                    local_exits.inc(ExitStat::Vintr);
                    clear_vintr(v, &mut vintr_armed, &mut vmcb_clean);
                }
                VMEXIT_CPUID => {
                    local_exits.inc(ExitStat::Cpuid);
                    let leaf = rd_u64(v, SAVE_RAX) as u32;
                    let sub = regs.rcx as u32;
                    let (mut a, mut b, mut c, mut d) = match leaf {
                        0x4000_0000 => (0x4000_0000, 0x6E61_7243, 0x694D_534F, 0x566F_7263),
                        0xB => cranos_runtime::vlapic::cpuid_x2apic_topology_leaf(
                            sub,
                            vcpu_id,
                            shared.vcpu_count,
                        ),
                        0xD => cranos_runtime::svm_xstate::cpuid_xsave_leaf(
                            sub,
                            guest_xcr0,
                            host_xsave.map_or(0, |x| x.host_sub1_eax),
                            host_xsave.is_some(),
                        ),
                        0xA | 0xC | 0xF | 0x10 | 0x1F | 0x8000_001D | 0x8000_001E | 0x8000_001F => {
                            (0, 0, 0, 0)
                        }
                        _ => crate::ring0::cpuid_read(leaf, sub),
                    };
                    if leaf == 0 {
                        a = a.min(if host_xsave.is_some() { 0xD } else { 0xB });
                    } else if leaf == 1 {
                        c = cranos_runtime::svm_xstate::filter_cpuid_leaf1_ecx(
                            c,
                            rd_u64(v, SAVE_CR4),
                            host_xsave.is_some(),
                            true,
                        );
                        b = (b & 0x0000_FFFF)
                            | ((vcpu_id as u32) << 24)
                            | ((shared.vcpu_count as u32) << 16);
                        d |= (1 << 9) | (1 << 28);
                    } else if leaf == 7 && sub == 0 {
                        b = cranos_runtime::svm_xstate::filter_cpuid_leaf7_ebx(
                            b,
                            host_xsave.is_some(),
                            true,
                        );
                        c &= !(1 << 22); // Hide RDPID (host TSC_AUX is not virtualized per vCPU)
                        d = cranos_runtime::svm_xstate::filter_cpuid_leaf7_edx(d);
                    } else if leaf == 0x8000_0001 {
                        // Hide nested SVM, IBS, SKINIT, WDT, TopoExt, unemulated PMU/uncore, MONITORX.
                        c &= !((1 << 2)
                            | (1 << 10)
                            | (1 << 12)
                            | (1 << 13)
                            | (1 << 22)
                            | (1 << 23)
                            | (1 << 24)
                            | (1 << 28)
                            | (1 << 29));
                        d &= !(1 << 27); // Hide RDTSCP (host TSC_AUX is not virtualized per vCPU)
                    } else if leaf == 0x8000_0008 {
                        b = cranos_runtime::svm_xstate::filter_cpuid_ext8_ebx(b);
                        // NC = vcpu_count - 1; ApicIdSize = 3 bits (up to 8 vCPUs).
                        c = (c & !0xFFFF)
                            | (3 << 12)
                            | ((shared.vcpu_count.saturating_sub(1)) as u32);
                    }
                    wr_u64(v, SAVE_RAX, a as u64);
                    regs.rbx = b as u64;
                    regs.rcx = c as u64;
                    regs.rdx = d as u64;
                    let nrip = rd_u64(v, VMCB_NEXT_RIP);
                    wr_u64(
                        v,
                        SAVE_RIP,
                        if nrip != 0 {
                            nrip
                        } else {
                            rd_u64(v, SAVE_RIP) + 2
                        },
                    );
                }
                VMEXIT_XSETBV => {
                    local_exits.inc(ExitStat::Xsetbv);
                    handle_guest_xsetbv(v, regs, host_xsave, &mut guest_xcr0);
                }
                VMEXIT_MSR => {
                    let msr = regs.rcx as u32;
                    let is_write = (exit_info1 & 1) != 0;
                    if (X2APIC_MSR_BASE..=X2APIC_MSR_END).contains(&msr) && vlapic.is_x2apic() {
                        local_exits.inc(ExitStat::X2apicMsr);
                        if is_write {
                            let val = (rd_u64(v, SAVE_RAX) & 0xFFFF_FFFF) | (regs.rdx << 32);
                            let now_tsc = if msr == 0x838 {
                                core::arch::x86_64::_rdtsc()
                            } else {
                                0
                            };
                            if let Some(action) = vlapic.x2apic_write_msr(msr, val, now_tsc)
                                && !matches!(action, IcrAction::None)
                            {
                                shared.dispatch_icr(vcpu_id, action, local_exits);
                            }
                        } else {
                            let now_tsc = if msr == 0x839 {
                                core::arch::x86_64::_rdtsc()
                            } else {
                                0
                            };
                            let irr_snap = if (0x820..=0x827).contains(&msr) {
                                notify.snapshot_irr()
                            } else {
                                [0; 4]
                            };
                            let val = vlapic.x2apic_read_msr(msr, now_tsc, &irr_snap).unwrap_or(0);
                            wr_u64(v, SAVE_RAX, val & 0xFFFF_FFFF);
                            regs.rdx = val >> 32;
                        }
                    } else if is_write {
                        local_exits.inc(ExitStat::Msr);
                        let val = (rd_u64(v, SAVE_RAX) & 0xFFFF_FFFF) | (regs.rdx << 32);
                        match msr {
                            MSR_EFER => {
                                wr_u64(v, SAVE_EFER, val | EFER_SVME);
                                vmcb_clean &= !VMCB_CLEAN_CRX;
                            }
                            0x0000_001B => {
                                apic_base = val;
                                let x2 = (val & (APIC_BASE_EN | APIC_BASE_EXTD))
                                    == (APIC_BASE_EN | APIC_BASE_EXTD);
                                vlapic.set_x2apic(x2);
                            }
                            0x0000_0277 => {
                                wr_u64(v, SAVE_G_PAT, val);
                                vmcb_clean &= !VMCB_CLEAN_NP;
                            }
                            0xC000_0081 => wr_u64(v, SAVE_STAR, val),
                            0xC000_0082 => wr_u64(v, SAVE_LSTAR, val),
                            0xC000_0083 => wr_u64(v, SAVE_CSTAR, val),
                            0xC000_0084 => wr_u64(v, SAVE_SFMASK, val),
                            0xC000_0100 => wr_u64(v, SAVE_FS_BASE, val),
                            0xC000_0101 => wr_u64(v, SAVE_GS_BASE, val),
                            0xC000_0102 => wr_u64(v, SAVE_KERNEL_GS_BASE, val),
                            _ => {}
                        }
                    } else {
                        local_exits.inc(ExitStat::Msr);
                        let val = match msr {
                            MSR_EFER => rd_u64(v, SAVE_EFER) & !EFER_SVME,
                            0x0000_001B => apic_base,
                            0x0000_0277 => rd_u64(v, SAVE_G_PAT),
                            0xC000_0081 => rd_u64(v, SAVE_STAR),
                            0xC000_0082 => rd_u64(v, SAVE_LSTAR),
                            0xC000_0083 => rd_u64(v, SAVE_CSTAR),
                            0xC000_0084 => rd_u64(v, SAVE_SFMASK),
                            0xC000_0100 => rd_u64(v, SAVE_FS_BASE),
                            0xC000_0101 => rd_u64(v, SAVE_GS_BASE),
                            0xC000_0102 => rd_u64(v, SAVE_KERNEL_GS_BASE),
                            crate::pci_passthrough::MSR_FAM10H_MMIO_CONF_BASE
                                if shared.direct_gpu =>
                            {
                                crate::pci_passthrough::VIRTUAL_ECAM_MSR_VALUE
                            }
                            _ => 0,
                        };
                        wr_u64(v, SAVE_RAX, val & 0xFFFF_FFFF);
                        regs.rdx = val >> 32;
                    }
                    let nrip = rd_u64(v, VMCB_NEXT_RIP);
                    wr_u64(
                        v,
                        SAVE_RIP,
                        if nrip != 0 {
                            nrip
                        } else {
                            rd_u64(v, SAVE_RIP) + 2
                        },
                    );
                }
                VMEXIT_PAUSE => {
                    let nrip = rd_u64(v, VMCB_NEXT_RIP);
                    wr_u64(
                        v,
                        SAVE_RIP,
                        if nrip != 0 {
                            nrip
                        } else {
                            rd_u64(v, SAVE_RIP) + 2
                        },
                    );
                }
                VMEXIT_IOIO => {
                    local_exits.inc(ExitStat::Io);
                    let is_in = (exit_info1 & 1) != 0;
                    let is_str = (exit_info1 & (1 << 2)) != 0;
                    let port = ((exit_info1 >> 16) & 0xFFFF) as u16;
                    let width = if (exit_info1 & (1 << 6)) != 0 {
                        cranos_runtime::pci_passthrough::AccessWidth::Dword
                    } else if (exit_info1 & (1 << 5)) != 0 {
                        cranos_runtime::pci_passthrough::AccessWidth::Word
                    } else {
                        cranos_runtime::pci_passthrough::AccessWidth::Byte
                    };
                    if is_str {
                        if !is_in && port == 0x3F8 {
                            let is_rep = (exit_info1 & (1 << 3)) != 0;
                            let count = if is_rep { regs.rcx } else { 1 }.min(4096);
                            let mut remaining = count;
                            let mut pushed = SerialChunkBuf::new();
                            while remaining > 0 {
                                let chunk = remaining.min(256);
                                pushed.clear();
                                {
                                    let mut dev = shared.devices.lock();
                                    let d = &mut *dev;
                                    for _ in 0..chunk {
                                        if let Some(b) = shared.mem.read_u8(regs.rsi)
                                            && let Some(tx) =
                                                d.uart.write_port_tx(port, b, &mut d.serial_out)
                                            && shared.gpu_service_ctrl
                                        {
                                            let _ = pushed.push(tx);
                                        }
                                        regs.rsi = regs.rsi.wrapping_add(1);
                                    }
                                }
                                if !pushed.is_empty() {
                                    crate::gpu_bridge::push_service_serial(pushed.as_slice());
                                }
                                remaining -= chunk;
                            }
                            if is_rep {
                                regs.rcx = regs.rcx.saturating_sub(count);
                            }
                        }
                    } else {
                        let rax = rd_u64(v, SAVE_RAX);
                        let byte = (rax & 0xFF) as u8;
                        // Fast lock-free path for high-frequency 8259A PIC EOI / slave writes,
                        // status reads, and port 0x80 io_delay probes so vCPUs never contend on
                        // `shared.devices.lock()` for no-op port accesses.
                        if is_in && (port == 0x20 || port == 0xA0 || port == 0xA1 || port == 0x80) {
                            let mask = width.mask() as u64;
                            wr_u64(v, SAVE_RAX, rax & !mask);
                        } else if !is_in
                            && ((port == 0x20 && (byte & 0x10) == 0)
                                || port == 0xA0
                                || port == 0xA1
                                || port == 0x80)
                        {
                            // Non-ICW 8259A EOI / slave PIC / port 0x80 io_delay: no state change.
                        } else {
                            let mut pushed_byte: Option<u8> = None;
                            {
                                let mut dev = shared.devices.lock();
                                dev.io_exits = dev.io_exits.saturating_add(1);
                                if is_in {
                                    let val = if let Some(pci_val) =
                                        dev.pci_rt.as_ref().and_then(|pci| pci.io_read(port, width))
                                    {
                                        pci_val as u64
                                    } else if port == 0x40 {
                                        dev.pit.read(core::arch::x86_64::_rdtsc()) as u64
                                    } else if port == 0x21 {
                                        dev.pic_imr as u64
                                    } else {
                                        dev.uart.read_port(port)
                                    };
                                    let mask = width.mask() as u64;
                                    wr_u64(v, SAVE_RAX, (rax & !mask) | (val & mask));
                                } else {
                                    if (port == 0x064 && byte == 0xFE)
                                        || (port == 0x0CF9 && (byte & 0x04) != 0)
                                    {
                                        dev.shutdown = Some(0);
                                        shared.stop.store(true, Ordering::Release);
                                        shared.wake_all_aps();
                                        break;
                                    }
                                    let pci_handled = if let Some(pci) = dev.pci_rt.as_mut() {
                                        let prev_syncs = pci.npt_sync_count();
                                        let mut npt_guard = shared.npt.lock();
                                        let res = if let Some(npt) = npt_guard.as_mut() {
                                            pci.io_write(port, width, rax as u32, npt, || {
                                                shared.leave_old_pages_from(
                                                    vcpu_id,
                                                    v,
                                                    1,
                                                    &mut vmcb_clean,
                                                    &mut local_npt_gen,
                                                );
                                            })
                                        } else {
                                            Ok(false)
                                        };
                                        if pci.npt_sync_count() != prev_syncs {
                                            if shared.gpu_service_ctrl {
                                                crate::gpu_bridge::update_service_bar1(
                                                    pci.primary_bar1_mapping(),
                                                );
                                            } else if shared.direct_gpu {
                                                crate::gpu_bridge::update_direct_gpu_bar1(
                                                    pci.primary_bar1_mapping(),
                                                    false,
                                                );
                                            }
                                        }
                                        res.unwrap_or(false)
                                    } else {
                                        false
                                    };
                                    if pci_handled {
                                        // Handled by PCI Type-1 passthrough bus.
                                    } else if port == 0x43 {
                                        dev.pit.control(byte, core::arch::x86_64::_rdtsc());
                                        shared.note_pit(&dev, vcpu_id, local_exits);
                                    } else if port == 0x40 {
                                        dev.pit.write(byte, core::arch::x86_64::_rdtsc());
                                        shared.note_pit(&dev, vcpu_id, local_exits);
                                    } else if port == 0x20 {
                                        if (byte & 0x10) != 0 {
                                            dev.pic_icw_step = 1;
                                            dev.pic_has_icw4 = (byte & 1) != 0;
                                            shared.note_pit(&dev, vcpu_id, local_exits);
                                        }
                                    } else if port == 0x21 {
                                        match dev.pic_icw_step {
                                            1 => {
                                                dev.pic_vec_base = byte & 0xF8;
                                                dev.pic_icw_step = 2;
                                            }
                                            2 => {
                                                dev.pic_icw_step =
                                                    if dev.pic_has_icw4 { 3 } else { 0 }
                                            }
                                            3 => dev.pic_icw_step = 0,
                                            _ => dev.pic_imr = byte,
                                        }
                                        shared.note_pit(&dev, vcpu_id, local_exits);
                                        let mut peek = dev.next_device_irq;
                                        if pending_device_irq(&dev.mmio_bus, dev.pic_imr, &mut peek)
                                            .is_some()
                                        {
                                            shared.vcpu0_dev_irq_hint.store(true, Ordering::SeqCst);
                                            shared.wake_vcpu0(vcpu_id, local_exits);
                                        }
                                    } else {
                                        let d = &mut *dev;
                                        if let Some(tx) =
                                            d.uart.write_port_tx(port, byte, &mut d.serial_out)
                                            && shared.gpu_service_ctrl
                                        {
                                            pushed_byte = Some(tx);
                                        }
                                    }
                                }
                            }
                            if let Some(b) = pushed_byte {
                                crate::gpu_bridge::push_service_serial(&[b]);
                            }
                        }
                    }
                    wr_u64(v, SAVE_RIP, exit_info2);
                }
                VMEXIT_NPF => {
                    if let Some(ref demand_bm) = shared.demand_bitmap
                        && let Some(ram_off) = shared.mem.layout().gpa_to_offset(exit_info2, 1)
                    {
                        enum NpfRamOutcome {
                            Handled,
                            Oom,
                            Unhandled,
                        }
                        let flush_ctrl = if ap.flush_by_asid { 3u8 } else { 1u8 };
                        let began = core::arch::x86_64::_rdtsc();
                        let is_copy = (exit_info1 & 0x03) == 0x03;
                        let outcome = if is_copy {
                            let cow_src = shared
                                .npt
                                .lock()
                                .as_ref()
                                .and_then(|npt| npt.cow_source_hpa(exit_info2));
                            if let Some(src_hpa) = cow_src {
                                if let Some(dst_hpa) = shared.alloc_sparse_frame() {
                                    if !dst_hpa.is_multiple_of(cranos_runtime::npt_plan::PAGE_2M) {
                                        shared.free_sparse_frame(dst_hpa);
                                        NpfRamOutcome::Unhandled
                                    } else {
                                        core::ptr::copy_nonoverlapping(
                                            src_hpa as *const u8,
                                            dst_hpa as *mut u8,
                                            cranos_runtime::npt_plan::PAGE_2M as usize,
                                        );
                                        let commit = shared.npt.lock().as_mut().map(|npt| {
                                            npt.commit_cow_frame(exit_info2, dst_hpa, || {
                                                shared.leave_old_pages_from(
                                                    vcpu_id,
                                                    v,
                                                    flush_ctrl,
                                                    &mut vmcb_clean,
                                                    &mut local_npt_gen,
                                                );
                                            })
                                        });
                                        match commit {
                                            Some(Ok(true)) => NpfRamOutcome::Handled,
                                            Some(Ok(false)) => {
                                                shared.free_sparse_frame(dst_hpa);
                                                wr_u8(v, VMCB_TLB_CONTROL, flush_ctrl);
                                                vmcb_clean &= !VMCB_CLEAN_NP;
                                                NpfRamOutcome::Handled
                                            }
                                            _ => {
                                                shared.free_sparse_frame(dst_hpa);
                                                NpfRamOutcome::Unhandled
                                            }
                                        }
                                    }
                                } else {
                                    let already_done = shared
                                        .npt
                                        .lock()
                                        .as_ref()
                                        .is_some_and(|npt| !npt.is_cow_gpa(exit_info2));
                                    if already_done {
                                        wr_u8(v, VMCB_TLB_CONTROL, flush_ctrl);
                                        vmcb_clean &= !VMCB_CLEAN_NP;
                                        NpfRamOutcome::Handled
                                    } else {
                                        NpfRamOutcome::Oom
                                    }
                                }
                            } else {
                                // Another vCPU already upgraded this CoW leaf to RW; flush
                                // this vCPU's stale RO NPT TLB entry and retry instruction.
                                wr_u8(v, VMCB_TLB_CONTROL, flush_ctrl);
                                vmcb_clean &= !VMCB_CLEAN_NP;
                                NpfRamOutcome::Handled
                            }
                        } else if shared.sparse_vm_id.is_some() {
                            let chunk_idx = ram_off >> 21;
                            if demand_bm.is_chunk_mapped(chunk_idx) {
                                wr_u8(v, VMCB_TLB_CONTROL, flush_ctrl);
                                vmcb_clean &= !VMCB_CLEAN_NP;
                                NpfRamOutcome::Handled
                            } else if let Some(dst_hpa) = shared.alloc_sparse_frame() {
                                if !dst_hpa.is_multiple_of(cranos_runtime::npt_plan::PAGE_2M) {
                                    shared.free_sparse_frame(dst_hpa);
                                    NpfRamOutcome::Unhandled
                                } else {
                                    crate::npt::zero_page_2m(dst_hpa);
                                    let commit =
                                        shared.npt.lock().as_mut().map(|npt| {
                                            npt.commit_demand_frame(exit_info2, dst_hpa)
                                        });
                                    match commit {
                                        Some(Ok(true)) => NpfRamOutcome::Handled,
                                        Some(Ok(false)) => {
                                            shared.free_sparse_frame(dst_hpa);
                                            wr_u8(v, VMCB_TLB_CONTROL, flush_ctrl);
                                            vmcb_clean &= !VMCB_CLEAN_NP;
                                            NpfRamOutcome::Handled
                                        }
                                        _ => {
                                            shared.free_sparse_frame(dst_hpa);
                                            NpfRamOutcome::Unhandled
                                        }
                                    }
                                }
                            } else if demand_bm.is_chunk_mapped(chunk_idx) {
                                wr_u8(v, VMCB_TLB_CONTROL, flush_ctrl);
                                vmcb_clean &= !VMCB_CLEAN_NP;
                                NpfRamOutcome::Handled
                            } else {
                                NpfRamOutcome::Oom
                            }
                        } else {
                            let mut npt_guard = shared.npt.lock();
                            if let Some(npt) = npt_guard.as_mut() {
                                match npt.fault_demand_ram_with(exit_info2, || {
                                    shared.alloc_sparse_frame()
                                }) {
                                    Ok(true) => NpfRamOutcome::Handled,
                                    Ok(false) => {
                                        wr_u8(v, VMCB_TLB_CONTROL, flush_ctrl);
                                        vmcb_clean &= !VMCB_CLEAN_NP;
                                        NpfRamOutcome::Handled
                                    }
                                    Err(_) => NpfRamOutcome::Unhandled,
                                }
                            } else {
                                NpfRamOutcome::Unhandled
                            }
                        };
                        match outcome {
                            NpfRamOutcome::Handled => {
                                shared
                                    .start
                                    .part(if is_copy { Part::Copy } else { Part::Empty }, || {
                                        shared.ns_since(began)
                                    });
                                continue;
                            }
                            NpfRamOutcome::Oom if shared.can_pause_for_memory() => {
                                shared.request_memory_pause();
                                if pool_ap_idx.is_some() {
                                    shared.memory_wait_parked.mark(vcpu_id);
                                    if !shared.memory_wait.load(Ordering::SeqCst) {
                                        shared.memory_wait_parked.clear(vcpu_id);
                                        continue;
                                    }
                                    slice_result = VcpuSliceResult::Halted { deadline_tsc: None };
                                    break;
                                }
                                continue;
                            }
                            NpfRamOutcome::Oom | NpfRamOutcome::Unhandled => {}
                        }
                    }
                    let cr3 = rd_u64(v, SAVE_CR3);
                    let rip = rd_u64(v, SAVE_RIP);
                    let mut rax = rd_u64(v, SAVE_RAX);
                    if (LAPIC_BASE..LAPIC_END).contains(&exit_info2) {
                        local_exits.inc(ExitStat::NpfLapic);
                        // Lock-free per-vCPU virtual xAPIC register access.
                        let mut icr_action = IcrAction::None;
                        let now_tsc = core::arch::x86_64::_rdtsc();
                        let irr_snap = notify.snapshot_irr();
                        let ilen = crate::svm_mmio::emulate_npf_access(
                            &shared.mem,
                            cr3,
                            rip,
                            exit_info2,
                            &mut rax,
                            regs,
                            |op| match op {
                                MmioOp::Read(addr, _) => {
                                    (LAPIC_BASE..LAPIC_END).contains(&addr).then(|| {
                                        vlapic.read32(
                                            (addr - LAPIC_BASE) as u32,
                                            now_tsc,
                                            &irr_snap,
                                        )
                                    })
                                }
                                MmioOp::Write(addr, _, val) => {
                                    if !(LAPIC_BASE..LAPIC_END).contains(&addr) {
                                        return None;
                                    }
                                    let off = (addr - LAPIC_BASE) as u32;
                                    if off == 0x0D0 {
                                        notify.ldr.store(val & 0xFF00_0000, Ordering::Release);
                                    }
                                    icr_action = vlapic.write32(off, val, now_tsc);
                                    Some(0)
                                }
                            },
                        );
                        if let Some(ilen) = ilen {
                            wr_u64(v, SAVE_RAX, rax);
                            wr_u64(v, SAVE_RIP, rip.wrapping_add(ilen));
                            if !matches!(icr_action, IcrAction::None) {
                                shared.dispatch_icr(vcpu_id, icr_action, local_exits);
                            }
                        } else {
                            shared.stop.store(true, Ordering::Release);
                            shared.wake_all_aps();
                            break;
                        }
                    } else {
                        let mut dev = shared.devices.lock();
                        let mut pci_err = false;
                        let pci_handled = if let Some(pci) = dev.pci_rt.as_mut()
                            && pci.handles_mmio(exit_info2)
                        {
                            let prev_syncs = pci.npt_sync_count();
                            let mut npt_guard = shared.npt.lock();
                            let ilen = if let Some(npt) = npt_guard.as_mut() {
                                crate::svm_mmio::emulate_npf_access(
                                    &shared.mem,
                                    cr3,
                                    rip,
                                    exit_info2,
                                    &mut rax,
                                    regs,
                                    |op| match op {
                                        MmioOp::Read(addr, width) => pci
                                            .handles_mmio(addr)
                                            .then(|| pci.mmio_read(addr, width)),
                                        MmioOp::Write(addr, width, val) => {
                                            if !pci.handles_mmio(addr) {
                                                return None;
                                            }
                                            if pci
                                                .mmio_write(addr, width, val, npt, || {
                                                    shared.leave_old_pages_from(
                                                        vcpu_id,
                                                        v,
                                                        1,
                                                        &mut vmcb_clean,
                                                        &mut local_npt_gen,
                                                    );
                                                })
                                                .is_err()
                                            {
                                                pci_err = true;
                                                return None;
                                            }
                                            Some(0)
                                        }
                                    },
                                )
                            } else {
                                None
                            };
                            if pci.npt_sync_count() != prev_syncs {
                                if shared.gpu_service_ctrl {
                                    crate::gpu_bridge::update_service_bar1(
                                        pci.primary_bar1_mapping(),
                                    );
                                } else if shared.direct_gpu {
                                    crate::gpu_bridge::update_direct_gpu_bar1(
                                        pci.primary_bar1_mapping(),
                                        false,
                                    );
                                }
                            }
                            ilen
                        } else {
                            None
                        };
                        if pci_err {
                            shared.stop.store(true, Ordering::Release);
                            shared.wake_all_aps();
                            break;
                        }
                        let mut mmio_oom = false;
                        if let Some(ilen) = pci_handled {
                            local_exits.inc(ExitStat::NpfPci);
                            dev.mmio_exits = dev.mmio_exits.saturating_add(1);
                            wr_u64(v, SAVE_RAX, rax);
                            wr_u64(v, SAVE_RIP, rip.wrapping_add(ilen));
                        } else if let Some(ilen) = {
                            let mut ensure_ram = |gpa: u64, len: usize| {
                                let ok = shared.ensure_ram_mapped(gpa, len);
                                if !ok && shared.mem.layout().gpa_to_offset(gpa, len).is_some() {
                                    mmio_oom = true;
                                }
                                ok
                            };
                            crate::svm_mmio::emulate_npf_with_ram(
                                &mut dev.mmio_bus,
                                &shared.mem,
                                cr3,
                                rip,
                                exit_info2,
                                &mut rax,
                                regs,
                                &mut ensure_ram,
                            )
                        } {
                            local_exits.inc(ExitStat::NpfMmio);
                            dev.mmio_exits = dev.mmio_exits.saturating_add(1);
                            wr_u64(v, SAVE_RAX, rax);
                            wr_u64(v, SAVE_RIP, rip.wrapping_add(ilen));
                            if dev.mmio_bus.venus_grant().is_some() {
                                let mut npt_guard = shared.npt.lock();
                                if let Some(npt) = npt_guard.as_mut() {
                                    let _ = dev.mmio_bus.pump_venus_completions(
                                        npt,
                                        || {
                                            shared.leave_old_pages_from(
                                                vcpu_id,
                                                v,
                                                1,
                                                &mut vmcb_clean,
                                                &mut local_npt_gen,
                                            );
                                        },
                                        || shared.alloc_sparse_frame(),
                                        &shared.mem,
                                    );
                                }
                            }
                            let mut deferred_reclaim: Option<(u64, InlineHpaBuf)> = None;
                            if dev.mmio_bus.has_balloon_reclaims() {
                                let mut npt_guard = shared.npt.lock();
                                if let Some(npt) = npt_guard.as_mut() {
                                    let mut flushed = false;
                                    let mut reclaimed_hpas = InlineHpaBuf::new();
                                    for chunk_gpa in dev.mmio_bus.drain_balloon_reclaims() {
                                        if let Some(hpa) =
                                            npt.reclaim_demand_chunk(chunk_gpa, || flushed = true)
                                        {
                                            reclaimed_hpas.push(hpa);
                                        }
                                    }
                                    // One wait serves all pieces. Until then `npt` keeps each new use out.
                                    if flushed {
                                        shared.leave_old_pages_from(
                                            vcpu_id,
                                            v,
                                            1,
                                            &mut vmcb_clean,
                                            &mut local_npt_gen,
                                        );
                                        if !reclaimed_hpas.is_empty() {
                                            deferred_reclaim =
                                                Some((local_npt_gen, reclaimed_hpas));
                                        }
                                    }
                                }
                            }
                            if dev.mmio_bus.has_gpu_ctrl() {
                                let mut ensure_ram = |gpa: u64, len: usize| {
                                    shared.ensure_ram_mapped(gpa, len);
                                };
                                let _ = dev
                                    .mmio_bus
                                    .pump_gpu_ctrl_with_ram(&shared.mem, &mut ensure_ram);
                            }
                            if let Some(channel) = dev.mmio_bus.fast_reply(exit_info2) {
                                drop(dev);
                                shared.wait_for_disk(exit_info2, channel);
                                dev = shared.devices.lock();
                            }
                            let mut peek = dev.next_device_irq;
                            let dev_irq_pending =
                                pending_device_irq(&dev.mmio_bus, dev.pic_imr, &mut peek).is_some();
                            drop(dev);
                            if let Some((req_gen, hpas)) = deferred_reclaim {
                                shared.defer_sparse_frees(req_gen, hpas.as_slice());
                            }
                            if dev_irq_pending {
                                shared.vcpu0_dev_irq_hint.store(true, Ordering::SeqCst);
                                shared.wake_vcpu0(vcpu_id, local_exits);
                            }
                        } else if mmio_oom && shared.can_pause_for_memory() {
                            drop(dev);
                            shared.request_memory_pause();
                            if pool_ap_idx.is_some() {
                                shared.memory_wait_parked.mark(vcpu_id);
                                if !shared.memory_wait.load(Ordering::SeqCst) {
                                    shared.memory_wait_parked.clear(vcpu_id);
                                    continue;
                                }
                                slice_result = VcpuSliceResult::Halted { deadline_tsc: None };
                                break;
                            }
                            continue;
                        } else {
                            dev.exit_code = exit_code;
                            dev.exit_info1 = exit_info1;
                            dev.exit_info2 = exit_info2;
                            shared.stop.store(true, Ordering::Release);
                            shared.wake_all_aps();
                            break;
                        }
                    }
                }
                VMEXIT_VMMCALL => {
                    local_exits.inc(ExitStat::Vmmcall);
                    let hc = rd_u64(v, SAVE_RAX);
                    let nrip = rd_u64(v, VMCB_NEXT_RIP);
                    let next_pc = if nrip != 0 {
                        nrip
                    } else {
                        rd_u64(v, SAVE_RIP) + 3
                    };
                    match hc {
                        HC_SHUTDOWN => {
                            shared.devices.lock().shutdown = Some(regs.rbx);
                            wr_u64(v, SAVE_RIP, next_pc);
                            shared.stop.store(true, Ordering::Release);
                            shared.wake_all_aps();
                            break;
                        }
                        HC_CLOCK => {
                            wr_u64(v, SAVE_RAX, crate::local_time::guest_answer(regs.rcx));
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_NET_SEND | HC_NET_RECV | HC_AUDIO_SEND | HC_AUDIO_RECV => {
                            let result = (|| -> Option<u64> {
                                let Window::Application(id, ..) = shared.window? else {
                                    return None;
                                };
                                let len = regs.rcx as usize;
                                if !(1..=cranos_runtime::guest_net::MTU).contains(&len) {
                                    return None;
                                }
                                let cr3 = rd_u64(v, SAVE_CR3);
                                let gpa = crate::svm_mmio::packet_page(&shared.mem, cr3, regs.rbx)?;
                                if hc == HC_NET_RECV || hc == HC_AUDIO_RECV {
                                    shared.ensure_ram_mapped(gpa, len);
                                }
                                let (host, avail) = shared.mem.translate_chunk(gpa, len)?;
                                if avail < len {
                                    return None;
                                }
                                if hc == HC_AUDIO_SEND {
                                    return crate::hda::stream::packet(id, host, len);
                                }
                                if hc == HC_AUDIO_RECV {
                                    let dst = core::slice::from_raw_parts_mut(host as *mut u8, len);
                                    return Some(crate::audio::read_mic_pcm(id.surface, dst) as u64);
                                }
                                let page = core::slice::from_raw_parts_mut(host as *mut u8, len);
                                crate::net::guest::transfer(id, page, hc == HC_NET_SEND)
                                    .map(|n| n as u64)
                            })();
                            wr_u64(v, SAVE_RAX, result.unwrap_or(u64::MAX));
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_USB_NET_SEND | HC_USB_NET_RECV => {
                            let result = (|| -> Option<u64> {
                                let Window::Application(id, ..) = shared.window? else {
                                    return None;
                                };
                                let len = regs.rcx as usize;
                                if !(1..=cranos_runtime::usb_ncm::MAX_ETH_FRAME).contains(&len) {
                                    return None;
                                }
                                let cr3 = rd_u64(v, SAVE_CR3);
                                let gpa = crate::svm_mmio::packet_page(&shared.mem, cr3, regs.rbx)?;
                                if hc == HC_USB_NET_RECV {
                                    shared.ensure_ram_mapped(gpa, len);
                                }
                                let (host, avail) = shared.mem.translate_chunk(gpa, len)?;
                                if avail < len {
                                    return None;
                                }
                                let val = shared.proxy.call(
                                    ap.host_apic_id,
                                    ProxyRequest::UsbNetTransfer {
                                        id,
                                        buf: host as *mut u8,
                                        len,
                                        send: hc == HC_USB_NET_SEND,
                                    },
                                    &shared.stop,
                                )?;
                                (val != u64::MAX).then_some(val)
                            })();
                            wr_u64(v, SAVE_RAX, result.unwrap_or(u64::MAX));
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_WINDOW_POLL_EVENT => {
                            let ev = if let Some(id) = shared.surface {
                                let Some(ev) = crate::live_window::poll(id) else {
                                    shared.stop.store(true, Ordering::Release);
                                    shared.wake_all_aps();
                                    break;
                                };
                                ev
                            } else {
                                let mut dev = shared.devices.lock();
                                if dev.event_cursor < dev.input_events.len() {
                                    let e = dev.input_events[dev.event_cursor];
                                    dev.event_cursor += 1;
                                    e
                                } else {
                                    0
                                }
                            };
                            wr_u64(v, SAVE_RAX, ev);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_WINDOW_MARK => {
                            let val = if let Some(Window::Application(id, ..)) = shared.window {
                                if crate::live_window::mark(id, [regs.rbx, regs.rcx, regs.rdx]) {
                                    0
                                } else {
                                    u64::MAX
                                }
                            } else {
                                u64::MAX
                            };
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_CANCEL_ON_UNMAP | HC_CANCEL_ON_DISPLAY => {
                            let accepted = matches!(
                                shared.window,
                                Some(Window::Application(id, _, None))
                                    if shared.venus_grant.is_some()
                                        && crate::gpu_bridge::arm_cancel_probe(id, hc == HC_CANCEL_ON_DISPLAY)
                            );
                            wr_u64(v, SAVE_RAX, if accepted { 0 } else { u64::MAX });
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_GPU_SVC_SEND => {
                            let cr3 = rd_u64(v, SAVE_CR3);
                            let val = if shared.gpu_service_ctrl {
                                handle_gpu_svc_send(&shared.mem, cr3, regs.rbx, regs.rcx as usize)
                                    .unwrap_or(u64::MAX)
                            } else {
                                u64::MAX
                            };
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_GPU_SVC_RECV => {
                            let cr3 = rd_u64(v, SAVE_CR3);
                            let val = if shared.gpu_service_ctrl {
                                handle_gpu_svc_recv(
                                    &shared.mem,
                                    cr3,
                                    regs.rbx,
                                    regs.rcx as usize,
                                    regs.rdx,
                                )
                                .unwrap_or(u64::MAX)
                            } else {
                                u64::MAX
                            };
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_STORAGE_SVC_HELLO | HC_STORAGE_SVC_RECV | HC_STORAGE_SVC_SEND => {
                            let handler = match hc {
                                HC_STORAGE_SVC_HELLO => handle_storage_svc_hello,
                                HC_STORAGE_SVC_RECV => handle_storage_svc_recv,
                                _ => handle_storage_svc_send,
                            };
                            if let Some(service) = shared.storage_service
                                && hc == HC_STORAGE_SVC_RECV
                                && regs.rcx != 0
                                && service.waits_for_next()
                            {
                                // The next request often follows at once.
                                let limit = SERVICE_WAIT_US * (shared.tsc_hz / 1_000_000).max(1);
                                let began = core::arch::x86_64::_rdtsc();
                                service.set_polling(true);
                                loop {
                                    let at = core::arch::x86_64::_rdtsc();
                                    if service.has_news()
                                        || at.wrapping_sub(began) >= limit
                                        || shared.is_stopping_or_frozen()
                                        || notify.has_any_irr()
                                        || vlapic.timer_due(at)
                                        || shared.vcpu0_dev_irq_hint.load(Ordering::Acquire)
                                        || shared.has_free_blk_reply()
                                        || pool_ap_idx.is_some_and(|ap| {
                                            pool::needs_worker(at)
                                                || pool::is_worker_draining_fast(ap)
                                        })
                                    {
                                        break;
                                    }
                                    core::hint::spin_loop();
                                }
                                service.set_polling(false);
                            }
                            let result = if let Some(service) = shared.storage_service {
                                handler(
                                    service,
                                    &shared.mem,
                                    rd_u64(v, SAVE_CR3),
                                    regs.rbx,
                                    regs.rcx as usize,
                                )
                            } else {
                                Err(CopyError::Address)
                            };
                            match result {
                                Err(CopyError::Page(fault)) if inject_user_page_fault(v, fault) => {
                                    vmcb_clean &= !VMCB_CLEAN_CR2;
                                    crate::storage_bridge::note_page_fault(fault);
                                }
                                _ => {
                                    wr_u64(v, SAVE_RAX, result.unwrap_or(u64::MAX));
                                    wr_u64(v, SAVE_RIP, next_pc);
                                }
                            }
                        }
                        HC_SNAPSHOT_POLL => {
                            let id = match shared.window {
                                Some(Window::Application(id, ..)) => Some(id),
                                _ => None,
                            };
                            let order = shared
                                .pooled_slot
                                .and_then(try_app_slot_entry)
                                .map(|entry| &entry.save_order);
                            let val = crate::home_mark::guest_asks(id, order, regs.rbx, regs.rcx);
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_SNAPSHOT_READY => {
                            if !may_copy(regs.rcx, shared.venus_grant) {
                                wr_u64(v, SAVE_RAX, SNAPSHOT_CARD_BUSY);
                                wr_u64(v, SAVE_RIP, next_pc);
                            } else if let Some(slot_idx) = shared.pooled_slot
                                && shared
                                    .snapshot_req_vcpu
                                    .compare_exchange(
                                        u32::MAX,
                                        vcpu_id as u32,
                                        Ordering::AcqRel,
                                        Ordering::Acquire,
                                    )
                                    .is_ok()
                            {
                                let cr3 = rd_u64(v, SAVE_CR3);
                                shared
                                    .snapshot_req_cookie_gva
                                    .store(regs.rbx, Ordering::Relaxed);
                                shared.snapshot_req_flags.store(regs.rcx, Ordering::Relaxed);
                                shared.snapshot_req_cr3.store(cr3, Ordering::Relaxed);
                                shared
                                    .snapshot_req_next_rip
                                    .store(next_pc, Ordering::Relaxed);
                                // Original VM resumes cleanly with `rax = 0`; captured snapshot
                                // records `rax = 1` on this vCPU so restored clones know they
                                // woke up from a snapshot.
                                wr_u64(v, SAVE_RAX, 0);
                                wr_u64(v, SAVE_RIP, next_pc);
                                shared.snapshot_freeze.store(true, Ordering::Release);
                                pool::wake_running_vm_vcpus(slot_idx, Some(vcpu_id));
                                crate::smp::wake_bsp();
                                slice_result = VcpuSliceResult::Preempted;
                                break;
                            } else {
                                wr_u64(v, SAVE_RAX, u64::MAX);
                                wr_u64(v, SAVE_RIP, next_pc);
                            }
                        }
                        HC_ZYGOTE_HELLO => {
                            let val = if let Some(Window::Application(id, ..)) = shared.window
                                && crate::zygote_bridge::is_zygote_host(id)
                            {
                                handle_zygote_hello(id, regs.rbx as u32)
                            } else {
                                u64::MAX
                            };
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_ZYGOTE_RECV => {
                            let val = if let Some(Window::Application(id, ..)) = shared.window
                                && crate::zygote_bridge::is_zygote_host(id)
                            {
                                let cr3 = rd_u64(v, SAVE_CR3);
                                shared.ensure_gva_range_writable(cr3, regs.rbx, regs.rcx as usize);
                                handle_zygote_recv(
                                    id,
                                    &shared.mem,
                                    cr3,
                                    regs.rbx,
                                    regs.rcx as usize,
                                )
                                .unwrap_or(u64::MAX)
                            } else {
                                u64::MAX
                            };
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_ZYGOTE_EVENT => {
                            let val = if let Some(Window::Application(id, ..)) = shared.window
                                && crate::zygote_bridge::is_zygote_host(id)
                            {
                                let cr3 = rd_u64(v, SAVE_CR3);
                                handle_zygote_event(
                                    id,
                                    &shared.mem,
                                    cr3,
                                    regs.rbx,
                                    regs.rcx as usize,
                                )
                                .unwrap_or(u64::MAX)
                            } else {
                                u64::MAX
                            };
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_VFS_RO => {
                            let cr3 = rd_u64(v, SAVE_CR3);
                            if let Some(ap_idx) = pool_ap_idx
                                && let Some(slot_idx) = shared.pooled_slot
                            {
                                if let Some(Window::Application(id, ..)) = shared.window {
                                    shared.ensure_gva_range_writable(
                                        cr3,
                                        regs.rbx,
                                        regs.rcx as usize,
                                    );
                                    let req = PooledVfsReq {
                                        vcpu_id,
                                        binding: id,
                                        cr3,
                                        gva: regs.rbx,
                                        len: regs.rcx as usize,
                                        next_rip: next_pc,
                                    };
                                    let submit = shared.pooled_vfs.lock().submit_direct(req);
                                    match submit {
                                        PooledVfsSubmit::SubmittedYield => {
                                            match direct_vfs::run(slot_idx, ap_idx, shared, req) {
                                                direct_vfs::Direct::Done(ret) => {
                                                    wr_u64(v, SAVE_RAX, ret);
                                                    wr_u64(v, SAVE_RIP, next_pc);
                                                }
                                                direct_vfs::Direct::Desktop => {
                                                    waiting_pooled_vfs = true;
                                                    shared.start.sleeps(
                                                        vcpu_id,
                                                        || true,
                                                        crate::cpu::now_nanos,
                                                    );
                                                    crate::smp::wake_bsp();
                                                    slice_result = VcpuSliceResult::Halted {
                                                        deadline_tsc: None,
                                                    };
                                                    break;
                                                }
                                                direct_vfs::Direct::Ended => {
                                                    wr_u64(v, SAVE_RAX, u64::MAX);
                                                    wr_u64(v, SAVE_RIP, next_pc);
                                                }
                                            }
                                        }
                                        PooledVfsSubmit::BusyYield => {
                                            shared.start.sleeps(
                                                vcpu_id,
                                                || true,
                                                crate::cpu::now_nanos,
                                            );
                                            slice_result =
                                                VcpuSliceResult::Halted { deadline_tsc: None };
                                            break;
                                        }
                                        PooledVfsSubmit::Aborted => {
                                            wr_u64(v, SAVE_RAX, u64::MAX);
                                            wr_u64(v, SAVE_RIP, next_pc);
                                        }
                                    }
                                } else {
                                    wr_u64(v, SAVE_RAX, u64::MAX);
                                    wr_u64(v, SAVE_RIP, next_pc);
                                }
                            } else {
                                let val = if let Some(Window::Application(id, ..)) = shared.window {
                                    shared.ensure_gva_range_writable(
                                        cr3,
                                        regs.rbx,
                                        regs.rcx as usize,
                                    );
                                    shared
                                        .proxy
                                        .call(
                                            ap.host_apic_id,
                                            ProxyRequest::VfsRpc {
                                                id,
                                                mem: (&*shared.mem) as *const GuestMemTable,
                                                cr3,
                                                gva: regs.rbx,
                                                len: regs.rcx as usize,
                                            },
                                            &shared.stop,
                                        )
                                        .unwrap_or(u64::MAX)
                                } else {
                                    u64::MAX
                                };
                                wr_u64(v, SAVE_RAX, val);
                                wr_u64(v, SAVE_RIP, next_pc);
                            }
                        }
                        HC_OPEN_INBOX_POLL => {
                            let cr3 = rd_u64(v, SAVE_CR3);
                            let val = if let Some(Window::Application(id, ..)) = shared.window {
                                shared.ensure_gva_range_writable(cr3, regs.rbx, regs.rcx as usize);
                                handle_open_inbox_poll(
                                    id,
                                    &shared.mem,
                                    cr3,
                                    regs.rbx,
                                    regs.rcx as usize,
                                    regs.rdx,
                                )
                                .unwrap_or(u64::MAX)
                            } else {
                                u64::MAX
                            };
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_OPEN_INBOX_READ => {
                            let cr3 = rd_u64(v, SAVE_CR3);
                            let val = if let Some(Window::Application(id, ..)) = shared.window {
                                shared.ensure_gva_range_writable(cr3, regs.rbx, regs.rdx as usize);
                                handle_open_inbox_read(
                                    id,
                                    &shared.mem,
                                    cr3,
                                    regs.rbx,
                                    regs.rcx,
                                    regs.rdx,
                                )
                                .unwrap_or(u64::MAX)
                            } else {
                                u64::MAX
                            };
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_CLIPBOARD_PUT => {
                            let cr3 = rd_u64(v, SAVE_CR3);
                            let val = if let Some(Window::Application(id, ..)) = shared.window {
                                handle_clipboard_put(
                                    id,
                                    &shared.mem,
                                    cr3,
                                    regs.rbx,
                                    regs.rcx as usize,
                                )
                                .unwrap_or(u64::MAX)
                            } else {
                                u64::MAX
                            };
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_SURFACE_META => {
                            let val = if regs.rbx
                                == cranos_runtime::window_protocol_v2::WM_V2_PROBE_RBX
                                && regs.rcx == cranos_runtime::window_protocol_v2::WM_V2_PROBE_RCX
                            {
                                cranos_runtime::window_protocol_v2::WM_V2_MAGIC
                            } else if let Some(Window::Application(id, ..)) = shared.window {
                                crate::live_window::update_surface_meta(
                                    id,
                                    regs.rbx,
                                    regs.rcx as u32,
                                    regs.rdx as u32,
                                );
                                0
                            } else {
                                u64::MAX
                            };
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_WINDOW_META_V2 => {
                            let cr3 = rd_u64(v, SAVE_CR3);
                            let val = if let Some(Window::Application(id, ..)) = shared.window {
                                shared.start.mark(Step::Window, crate::cpu::now_nanos);
                                handle_window_meta_v2(
                                    id,
                                    &shared.mem,
                                    cr3,
                                    regs.rbx,
                                    regs.rcx as usize,
                                )
                            } else {
                                u64::MAX
                            };
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_WINDOW_POLL_V2 => {
                            let ev = if let Some(Window::Application(id, ..)) = shared.window {
                                let Some(ev) = crate::live_window::poll_event_v2(id) else {
                                    shared.stop.store(true, Ordering::Release);
                                    shared.wake_all_aps();
                                    break;
                                };
                                ev
                            } else {
                                cranos_runtime::window_protocol_v2::PollEventV2::EMPTY
                            };
                            regs.rdx = ev.rdx;
                            regs.r8 = ev.r8;
                            regs.r9 = ev.r9;
                            regs.r10 = ev.r10;
                            wr_u64(v, SAVE_RAX, ev.rax);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_WINDOW_PRESENT_V2 => {
                            let cr3 = rd_u64(v, SAVE_CR3);
                            let val = if let Some(Window::Application(id, ..)) = shared.window {
                                let res = handle_window_present_v2(
                                    id,
                                    &shared.mem,
                                    cr3,
                                    regs.rbx,
                                    regs.rcx as usize,
                                );
                                if res == 0 {
                                    shared.has_picture(id.surface);
                                }
                                res
                            } else {
                                u64::MAX
                            };
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_CLIPBOARD_POLL => {
                            let val = if let Some(Window::Application(id, ..)) = shared.window {
                                handle_clipboard_poll(id)
                            } else {
                                0
                            };
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_CLIPBOARD_GET => {
                            let cr3 = rd_u64(v, SAVE_CR3);
                            let val = if let Some(Window::Application(id, ..)) = shared.window {
                                shared.ensure_gva_range_writable(cr3, regs.rbx, regs.rdx as usize);
                                handle_clipboard_get(
                                    id,
                                    &shared.mem,
                                    cr3,
                                    regs.rbx,
                                    regs.rcx,
                                    regs.rdx,
                                )
                                .unwrap_or(u64::MAX)
                            } else {
                                u64::MAX
                            };
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_VENUS_PRESENT => {
                            let w = (regs.rcx >> 32) as u32;
                            let h = regs.rcx as u32;
                            let mut accepted = false;
                            if let (Some(Window::Application(id, ..)), Some(info)) =
                                (shared.window, shared.venus_grant)
                                && (1..=MAX_VM_WINDOW_W).contains(&w)
                                && (1..=MAX_VM_WINDOW_H).contains(&h)
                                && regs.rdx <= 1
                            {
                                let start = crate::cpu::now_nanos();
                                let cr3 = rd_u64(v, SAVE_CR3);
                                present_buf.resize((w * h * 4) as usize, 0);
                                let copied = {
                                    let npt_guard = shared.npt.lock();
                                    npt_guard.as_ref().is_some_and(|npt| {
                                        crate::gpu_bridge::copy_frame(
                                            info.grant,
                                            regs.rbx,
                                            present_buf,
                                            |va| {
                                                let gpa = crate::svm_mmio::user_read_gpa(
                                                    &shared.mem,
                                                    cr3,
                                                    va,
                                                )?;
                                                Some((gpa, npt.dynamic_hpa(gpa)?))
                                            },
                                        )
                                    })
                                };
                                if copied {
                                    if regs.rdx == 0 {
                                        cranos_runtime::surface::convert_xrgb(present_buf);
                                    } else {
                                        fill_alpha_opaque_swar(present_buf);
                                    }
                                    accepted = crate::live_window::publish_venus(
                                        id,
                                        w,
                                        h,
                                        present_buf,
                                        start,
                                    );
                                    if accepted {
                                        crate::smp::wake_bsp();
                                    }
                                }
                            }
                            if accepted {
                                if let Some(Window::Application(id, ..)) = shared.window {
                                    shared.has_picture(id.surface);
                                }
                                let mut dev = shared.devices.lock();
                                dev.window_w = w;
                                dev.window_h = h;
                                dev.window_presents = dev.window_presents.saturating_add(1);
                                LAST_WINDOW_W.store(w as u64, Ordering::Relaxed);
                                LAST_WINDOW_H.store(h as u64, Ordering::Relaxed);
                                LAST_WINDOW_PRESENTS.fetch_add(1, Ordering::Relaxed);
                            }
                            wr_u64(v, SAVE_RAX, if accepted { 0 } else { u64::MAX });
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        HC_WINDOW_PRESENT | HC_WINDOW_PRESENT_GVA | HC_WINDOW_XRGB_GVA => {
                            let w = (regs.rcx >> 32) as u32;
                            let h = regs.rcx as u32;
                            let stride = regs.rdx as usize;
                            let row_bytes = (w as usize).saturating_mul(4);
                            let dims_ok = (hc != HC_WINDOW_XRGB_GVA
                                || matches!(shared.window, Some(Window::Application(..))))
                                && (1..=MAX_VM_WINDOW_W).contains(&w)
                                && (1..=MAX_VM_WINDOW_H).contains(&h)
                                && stride >= row_bytes
                                && stride.checked_mul(h as usize).is_some();
                            let mut ok_copy = false;
                            if dims_ok {
                                present_buf.resize(row_bytes * h as usize, 0);
                                if hc == HC_WINDOW_PRESENT {
                                    if let Some(span) = stride.checked_mul(h as usize)
                                        && shared.mem.is_range_backed(regs.rbx, span)
                                    {
                                        let mut ok_rows = true;
                                        for y in 0..h as usize {
                                            if !shared.mem.read_bytes(
                                                regs.rbx + (y * stride) as u64,
                                                &mut present_buf
                                                    [y * row_bytes..(y + 1) * row_bytes],
                                            ) {
                                                ok_rows = false;
                                                break;
                                            }
                                        }
                                        ok_copy = ok_rows;
                                    }
                                } else {
                                    let cr3 = rd_u64(v, SAVE_CR3);
                                    let mut ok_rows = true;
                                    'rows: for y in 0..h as usize {
                                        let Some(row_gva) =
                                            regs.rbx.checked_add((y * stride) as u64)
                                        else {
                                            ok_rows = false;
                                            break;
                                        };
                                        let mut off = 0usize;
                                        while off < row_bytes {
                                            let Some(gva) = row_gva.checked_add(off as u64) else {
                                                ok_rows = false;
                                                break 'rows;
                                            };
                                            let page_rem = 0x1000usize - ((gva as usize) & 0xFFF);
                                            let chunk = (row_bytes - off).min(page_rem);
                                            let Some(gpa) = crate::svm_mmio::translate_gva(
                                                &shared.mem,
                                                cr3,
                                                gva,
                                            ) else {
                                                ok_rows = false;
                                                break 'rows;
                                            };
                                            if !shared.mem.read_bytes(
                                                gpa,
                                                &mut present_buf[y * row_bytes + off
                                                    ..y * row_bytes + off + chunk],
                                            ) {
                                                ok_rows = false;
                                                break 'rows;
                                            }
                                            off += chunk;
                                        }
                                    }
                                    ok_copy = ok_rows;
                                }
                            }
                            if ok_copy {
                                if let Some(id) = shared.surface {
                                    shared.has_picture(id.surface);
                                    if hc != HC_WINDOW_XRGB_GVA {
                                        if crate::live_window::publish(id, w, h, present_buf) {
                                            crate::smp::wake_bsp();
                                        }
                                    } else if crate::nvgpu_ui::is_ready()
                                        && crate::vram_arbiter::can_submit_ui_gpu()
                                    {
                                        let _ = shared.proxy.call(
                                            ap.host_apic_id,
                                            ProxyRequest::WindowGpuXrgbPresent {
                                                id,
                                                w,
                                                h,
                                                buf: present_buf as *mut Vec<u8>,
                                            },
                                            &shared.stop,
                                        );
                                    } else {
                                        let import_start = crate::cpu::now_nanos();
                                        cranos_runtime::surface::convert_xrgb(present_buf);
                                        if crate::live_window::publish_cpu_xrgb(
                                            id,
                                            w,
                                            h,
                                            present_buf,
                                            import_start,
                                        ) {
                                            crate::smp::wake_bsp();
                                        }
                                    }
                                }
                                let mut dev = shared.devices.lock();
                                dev.window_w = w;
                                dev.window_h = h;
                                dev.window_presents = dev.window_presents.saturating_add(1);
                                if shared.surface.is_none() {
                                    dev.window_rgba = core::mem::take(present_buf);
                                }
                                LAST_WINDOW_W.store(w as u64, Ordering::Relaxed);
                                LAST_WINDOW_H.store(h as u64, Ordering::Relaxed);
                                LAST_WINDOW_PRESENTS.fetch_add(1, Ordering::Relaxed);
                                wr_u64(v, SAVE_RAX, 0);
                            } else {
                                if let Some(id) = shared.surface {
                                    crate::live_window::rejected(id);
                                }
                                let mut dev = shared.devices.lock();
                                dev.window_rejected = dev.window_rejected.saturating_add(1);
                                wr_u64(v, SAVE_RAX, u64::MAX);
                            }
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        _ => {
                            shared.stop.store(true, Ordering::Release);
                            shared.wake_all_aps();
                            break;
                        }
                    }
                }
                VMEXIT_HLT => {
                    local_exits.inc(ExitStat::Hlt);
                    let nrip = rd_u64(v, VMCB_NEXT_RIP);
                    let next_pc = if nrip != 0 {
                        nrip
                    } else {
                        rd_u64(v, SAVE_RIP) + 1
                    };
                    wr_u64(v, VMCB_INT_SHADOW, rd_u64(v, VMCB_INT_SHADOW) & !1);
                    wr_u64(v, SAVE_RIP, next_pc);
                    if (rd_u64(v, SAVE_RFLAGS) & (1 << 9)) == 0 {
                        // CLI + HLT on vCPU 0 means guest halted permanently.
                        if vcpu_id == 0 {
                            shared.stop.store(true, Ordering::Release);
                            shared.wake_all_aps();
                            break;
                        }
                    }
                    halted = true;
                }
                _ => {
                    let mut dev = shared.devices.lock();
                    dev.exit_code = exit_code;
                    dev.exit_info1 = exit_info1;
                    dev.exit_info2 = exit_info2;
                    dev.guest_rax = rd_u64(v, SAVE_RAX);
                    dev.guest_rip = rd_u64(v, SAVE_RIP);
                    dev.guest_cr2 = rd_u64(v, SAVE_CR2);
                    dev.guest_cr3 = rd_u64(v, SAVE_CR3);
                    dev.guest_cr4 = rd_u64(v, SAVE_CR4);
                    shared.stop.store(true, Ordering::Release);
                    shared.wake_all_aps();
                    break;
                }
            }
        }

        shared.exit_stats().flush_from(local_exits);
        if let Some(service) = shared.storage_service
            && shared.stop.load(Ordering::Acquire)
        {
            service.stopped();
        }
        if slice_result == VcpuSliceResult::Exited && vcpu_id == 0 {
            let mut dev = shared.devices.lock();
            dev.guest_rax = rd_u64(v, SAVE_RAX);
            dev.guest_rip = rd_u64(v, SAVE_RIP);
            dev.guest_cr2 = rd_u64(v, SAVE_CR2);
            dev.guest_cr3 = rd_u64(v, SAVE_CR3);
            dev.guest_cr4 = rd_u64(v, SAVE_CR4);
        }
        notify.seen_npt_gen.store(u64::MAX, Ordering::SeqCst);
        if shared.has_deferred_frees.load(Ordering::SeqCst) {
            shared.drain_deferred_frees();
        }
    }

    shared.exit_stats().flush_from(local_exits);
    vc.guest_xcr0 = guest_xcr0;
    vc.apic_base = apic_base;
    vc.local_npt_gen = local_npt_gen;
    ap.policy_epoch = policy_epoch;
    vc.halted = halted;
    vc.waiting_pooled_vfs = waiting_pooled_vfs;
    vc.vintr_armed = vintr_armed;
    vc.vmcb_clean = vmcb_clean;
    ap.host_timer = host_timer;
    slice_result
}

pub(super) extern "C" fn smp_vcpu_entry(ctx: *mut ()) {
    let runner = unsafe { &*(ctx as *const VcpuRunner) };
    let shared = unsafe { &*runner.shared };

    // Reload host CR3 so this AP sees UC ECAM/MSI-X/DMA mappings added on BSP.
    unsafe {
        let cr3: u64;
        asm!("mov {}, cr3", out(reg) cr3, options(nomem, nostack));
        asm!("mov cr3, {}", in(reg) cr3, options(nomem, nostack));
    }

    let vcpu_id = runner.vcpu_id;
    let notify = &shared.notify[vcpu_id as usize];
    unsafe {
        core::ptr::write_bytes(runner.pages.hsave_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(runner.pages.host_vmcb_pa as *mut u8, 0, 4096);
    }

    if vcpu_id != 0 {
        // Wait in C1 HLT until guest vCPU 0 sends SIPI (or the VM stops).
        loop {
            if shared.stop.load(Ordering::Acquire) {
                if shared.live_vcpus.fetch_sub(1, Ordering::AcqRel) == 1
                    && shared.slot == SmpSlot::GpuService
                {
                    SMP_SVC_DONE.store(true, Ordering::Release);
                    crate::smp::wake_bsp();
                }
                return;
            }
            if notify.sipi_vector.load(Ordering::Acquire) != u32::MAX {
                break;
            }
            unsafe { asm!("sti; hlt; cli", options(nomem, nostack)) };
        }
    }

    let svm_caps = crate::svm::probe();
    let mut ap = ApHostContext {
        host_apic_id: runner.host_apic_id,
        hsave_pa: runner.pages.hsave_pa,
        host_vmcb_pa: runner.pages.host_vmcb_pa,
        host_fx: XsaveState::reset_default(),
        host_xsave: probe_host_xsave_avx(),
        host_ticks_per_ms: crate::smp::ap_lapic_ticks_per_ms(),
        host_timer: ApHostTimer::Periodic1ms,
        last_vmcb_pa: 0,
        vmcb_clean_supported: svm_caps.vmcb_clean,
        flush_by_asid: svm_caps.flush_by_asid,
        policy_epoch: 0,
    };
    crate::power::sync_current_core_policy(&mut ap.policy_epoch);
    let mut vc = VcpuExecContext::new(
        vcpu_id,
        runner.pages.vmcb_pa,
        1,
        runner.entry_gpa,
        runner.initial_rsi,
        runner.initial_rsp,
        shared.tsc_hz,
    );

    unsafe {
        let orig_efer = rdmsr(MSR_EFER);
        let orig_hsave = rdmsr(MSR_VM_HSAVE_PA);
        wrmsr(MSR_EFER, orig_efer | EFER_SVME);
        wrmsr(MSR_VM_HSAVE_PA, ap.hsave_pa);

        let _ = run_vcpu_slice(&mut vc, shared, &mut ap, None);

        wrmsr(MSR_VM_HSAVE_PA, orig_hsave);
        wrmsr(MSR_EFER, orig_efer);
        if shared.live_vcpus.fetch_sub(1, Ordering::AcqRel) == 1
            && shared.slot == SmpSlot::GpuService
        {
            SMP_SVC_DONE.store(true, Ordering::Release);
            crate::smp::wake_bsp();
        }
    }
}
