use core::sync::atomic::Ordering;

use cranos_runtime::vlapic::{IcrAction, pci_msi_ipi_dest};

use super::super::vcpu::{arm_vintr, clear_vintr};
use super::slice::SliceCtx;
use crate::storage_bridge::Service;
use crate::svm::{VMCB_EVENTINJ, pending_device_irq, rd_u64, wr_u64};

impl SliceCtx<'_, '_> {
    // Services vCPU 0 Venus completions, direct-GPU MSIs, and legacy PIC/PIT IRQs.
    // Locks `shared.devices` only when a host GPU MSI fired, Venus/gpu_ctrl is active,
    // legacy PIT IRQ 0 is unmasked, or a device MMIO/IO exit raised `vcpu0_dev_irq_hint`.
    #[inline(always)]
    pub(super) fn poll_vcpu0_devices(&mut self, now: u64, can_accept_irq: bool) {
        let shared = self.shared;
        let v = self.v;
        let vcpu_id = self.vcpu_id;
        let notify = self.notify;

        unsafe {
            let msi_pending =
                (shared.direct_gpu || shared.gpu_service_ctrl) && crate::idt::has_gpu_msi_pending();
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
            if !need_dev_poll {
                return;
            }
            let mut dev = shared.devices.lock();
            if !shared.blk_wait.is_taken() {
                shared.pump_blk(&mut dev, true);
            }
            if msi_pending && let Some(pci) = dev.pci_rt.as_mut() {
                let mut any_msi = false;
                let x2apic_active = self.vlapic.is_x2apic();
                pci.drain_pending_guest_irqs(|msi_vec, dest_id, logical| {
                    any_msi = true;
                    let dest = pci_msi_ipi_dest(dest_id, logical, x2apic_active);
                    shared.dispatch_icr(
                        0,
                        IcrAction::Fixed {
                            dest,
                            vector: msi_vec,
                        },
                        self.local_exits,
                    );
                });
                if any_msi
                    && let Some(irr2) = notify.snapshot_irr_if_nonempty()
                    && let Some(vec) = self.vlapic.select_deliverable(&irr2)
                {
                    let eventinj_free = (rd_u64(v, VMCB_EVENTINJ) & (1 << 31)) == 0;
                    if eventinj_free && can_accept_irq {
                        notify.clear_vector(vec);
                        self.vlapic.mark_in_service(vec);
                        wr_u64(v, VMCB_EVENTINJ, (1u64 << 31) | (vec as u64));
                        clear_vintr(v, &mut self.vintr_armed, &mut self.vmcb_clean);
                    } else {
                        arm_vintr(v, vec, &mut self.vintr_armed, &mut self.vmcb_clean);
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
                                    &mut self.vmcb_clean,
                                    &mut self.local_npt_gen,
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
                        && let Some(irq) =
                            pending_device_irq(&d.mmio_bus, d.pic_imr, &mut d.next_device_irq)
                    {
                        wr_u64(
                            v,
                            VMCB_EVENTINJ,
                            (1u64 << 31) | (d.pic_vec_base.wrapping_add(irq) as u64),
                        );
                        let mut peek_more = d.next_device_irq;
                        if pending_device_irq(&d.mmio_bus, d.pic_imr, &mut peek_more).is_some() {
                            shared.vcpu0_dev_irq_hint.store(true, Ordering::Release);
                        }
                    }
                } else if pic_ok {
                    let mut peek_next = d.next_device_irq;
                    let dev_pending =
                        pending_device_irq(&d.mmio_bus, d.pic_imr, &mut peek_next).is_some();
                    if dev_pending {
                        shared.vcpu0_dev_irq_hint.store(true, Ordering::Release);
                    }
                    let pic_pending = ((d.pic_imr & 1) == 0 && d.pit.due(now)) || dev_pending;
                    if pic_pending {
                        arm_vintr(
                            v,
                            d.pic_vec_base,
                            &mut self.vintr_armed,
                            &mut self.vmcb_clean,
                        );
                    }
                }
            } else {
                // The guest gets another interrupt now. The disk interrupt follows it.
                let pic_ok = dev.pic_icw_step == 0 && dev.pic_vec_base >= 0x20;
                let mut peek = dev.next_device_irq;
                if pic_ok && pending_device_irq(&dev.mmio_bus, dev.pic_imr, &mut peek).is_some() {
                    shared.vcpu0_dev_irq_hint.store(true, Ordering::Release);
                    arm_vintr(
                        v,
                        dev.pic_vec_base,
                        &mut self.vintr_armed,
                        &mut self.vmcb_clean,
                    );
                }
            }
        }
    }
}
