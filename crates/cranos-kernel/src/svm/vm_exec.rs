use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::arch::asm;
use core::sync::atomic::{AtomicBool, Ordering};

use crate::mem;
use crate::ring0;
use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest::{Budget, Exhausted};
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::SerialChunkBuf;

use super::hw::*;
use super::hypercalls::*;
use cranos_runtime::guest::Window;

pub(super) enum PciPassthroughMode<'a> {
    BareMetal(&'a [crate::iommu::PciFuncInfo]),
    BareMetalWithReset(&'a [crate::iommu::PciFuncInfo]),
    Synthetic(Vec<cranos_runtime::pci_passthrough::PassthroughFuncSpec>),
}

pub(super) type LocalVenusPump<'a> =
    dyn FnMut(&mut cranos_runtime::venus_bridge::VenusBridge) + Send + 'a;
pub(super) type LocalVenusConfig<'a> = (
    cranos_runtime::gpu_service::ClientGrant,
    cranos_runtime::gpu_service::ShmWindow,
    &'a mut cranos_runtime::venus_bridge::VenusBridge,
    &'a mut LocalVenusPump<'a>,
);

pub(super) struct GuestLaunch<'a> {
    pub(super) mem_mib: usize,
    pub(super) load_gpa: u64,
    pub(super) entry_gpa: u64,
    pub(super) initial_rdi: u64,
    pub(super) initial_rsi: u64,
    pub(super) initial_rsp: u64,
    pub(super) linux_gdt: bool,
    pub(super) image: &'a [u8],
    pub(super) input_events: &'a [u64],
    pub(super) blk_ro: crate::svm_mmio::BlkBacking<'a>,
    pub(super) blk_rw: crate::svm_mmio::BlkBacking<'a>,
    pub(super) console_rx: &'a [u8],
    pub(super) max_exits: u32,
    pub(super) deadline_ns: Option<u64>,
    pub(super) gpu_iommu: Option<&'a crate::iommu::IommuInfo>,
    pub(super) pci_passthrough: Option<PciPassthroughMode<'a>>,
    pub(super) gpu_service_ctrl: bool,
    pub(super) direct_gpu: bool,
    pub(super) dedicated_ap: Option<(u32, crate::svm_mmio::GuestDiskFile)>,
    pub(super) smp_vcpus: Option<(
        crate::svm_smp::SmpVcpuReservation,
        Option<crate::svm_mmio::GuestDiskFile>,
    )>,
    pub(super) venus_lease: Option<crate::gpu_bridge::VenusClientLease>,
    pub(super) local_venus: Option<LocalVenusConfig<'a>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum YieldReason {
    None,
    Idle,
    RpcHandoff,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum StepOutcome {
    Continue,
    Yield,
    Exit,
}

pub(super) struct DedicatedApGuard;

impl Drop for DedicatedApGuard {
    fn drop(&mut self) {
        AP_GPU_STOP.store(true, Ordering::Release);
        AP_GPU_BLK_CHANNEL.abort();
        crate::smp::wake_dedicated_ap();
        let mut spins = 0u32;
        while !crate::smp::is_dedicated_ap_done() {
            spins = spins.wrapping_add(1);
            if (spins & 0x3FFF) == 0 {
                crate::smp::wake_dedicated_ap();
            }
            core::hint::spin_loop();
        }
        crate::smp::release_dedicated_ap();
        crate::gpu_bridge::set_service_dedicated_ap(false);
    }
}

pub(super) struct VmExecState<'a> {
    pub(super) display_inner_guard: Option<DisplayBar1InnerGuard>,
    pub(super) pci_rt: Option<crate::pci_passthrough::GpuPassthroughRuntime>,
    pub(super) dynamic_npt: Option<crate::npt::NptTable>,
    pub(super) mmio_bus: crate::svm_mmio::MmioBus<'a>,
    pub(super) local_venus_pump: Option<&'a mut LocalVenusPump<'a>>,
    pub(super) pages: &'static SvmProbePages,
    pub(super) mem: Arc<GuestMemTable>,
    pub(super) sparse_vm_id: Option<SparseVmId>,
    pub(super) window: Option<Window>,
    pub(super) surface: Option<cranos_runtime::surface::Binding>,
    pub(super) gpu_service_ctrl: bool,
    pub(super) direct_gpu: bool,
    pub(super) venus_grant: Option<crate::gpu_bridge::VenusGuestInfo>,
    pub(super) cooperative: bool,
    pub(super) timed: bool,
    pub(super) input_events: &'a [u64],
    pub(super) regs: GuestRegs,
    pub(super) host_fx: XsaveState,
    pub(super) guest_fx: XsaveState,
    pub(super) host_xsave: Option<HostXsaveCaps>,
    pub(super) guest_xcr0: u64,
    pub(super) serial_out: Vec<u8>,
    pub(super) uart: Uart16550,
    pub(super) apic_base: u64,
    pub(super) pit: cranos_runtime::pit::Timer,
    pub(super) halted: bool,
    pub(super) last_tick: u64,
    pub(super) pic_icw_step: u8,
    pub(super) pic_has_icw4: bool,
    pub(super) pic_vec_base: u8,
    pub(super) pic_imr: u8,
    pub(super) next_device_irq: usize,
    pub(super) slice_cycles: u64,
    pub(super) tick_cycles: u64,
    pub(super) slice_start: u64,
    pub(super) yield_reason: YieldReason,
    pub(super) budget: Budget,
    pub(super) policy_epoch: u64,
    pub(super) vmcb_clean_supported: bool,
    pub(super) vmcb_clean: u32,
    pub(super) halt_poll: cranos_runtime::vlapic::HaltPollState,
    pub(super) service_exits: [u64; SERVICE_EXIT_STAT_COUNT],
    pub(super) service_exit_batch: u32,
    pub(super) total_exits: u32,
    pub(super) io_exits: u32,
    pub(super) msr_exits: u32,
    pub(super) cpuid_exits: u32,
    pub(super) pause_exits: u32,
    pub(super) intr_exits: u32,
    pub(super) mmio_exits: u32,
    pub(super) shutdown: Option<u64>,
    pub(super) exhausted: Option<Exhausted>,
    pub(super) window_presents: u32,
    pub(super) last_nvenc_frames: u64,
    pub(super) window_rejected: u32,
    pub(super) window_w: u32,
    pub(super) window_h: u32,
    pub(super) window_rgba: Vec<u8>,
    pub(super) window_staging: Vec<u8>,
    pub(super) event_cursor: usize,
    pub(super) exit_code: u64,
    pub(super) exit_info1: u64,
    pub(super) exit_info2: u64,
    pub(super) snapshot_capture_name: Option<String>,
    pub(super) snapshot_app_cfg: Option<crate::svm_smp::SmpSnapshotCaptureCfg>,
    pub(super) captured_snapshot_us: u64,
}

impl VmExecState<'_> {
    pub(super) fn ensure_gpa_writable(&mut self, gpa: u64, len: usize) {
        if let Some(npt) = self.dynamic_npt.as_mut() {
            let sparse_vm_id = self.sparse_vm_id;
            let v = self.pages.vmcb_pa;
            let vmcb_clean = &mut self.vmcb_clean;
            let _ = npt.ensure_ram_range_writable_with(
                gpa,
                len,
                || sparse_vm_id.and_then(mem::alloc_sparse_guest_frame),
                || {
                    unsafe { wr_u8(v, VMCB_TLB_CONTROL, 1) };
                    *vmcb_clean &= !VMCB_CLEAN_NP;
                },
            );
        }
    }

    pub(super) fn ensure_user_writable(&mut self, cr3: u64, gva: u64, len: usize) {
        if self.dynamic_npt.is_none() || len == 0 {
            return;
        }
        let mut off = 0usize;
        while off < len {
            let cur = gva.wrapping_add(off as u64);
            let page_rem = 4096 - ((cur & 4095) as usize);
            let chunk = (len - off).min(page_rem);
            if let Some(gpa) = unsafe { crate::svm_mmio::user_write_gpa(&self.mem, cr3, cur) } {
                self.ensure_gpa_writable(gpa, chunk);
            }
            off += chunk;
        }
    }
    #[inline]
    pub(super) fn record_service_exit(&mut self, dedicated_ap: bool, kind: ServiceExitStat) {
        if !dedicated_ap {
            return;
        }
        self.service_exits[kind as usize] += 1;
        self.service_exit_batch += 1;
        if self.service_exit_batch >= 64 {
            self.flush_service_exits();
        }
    }

    #[inline]
    pub(super) fn flush_service_exits(&mut self) {
        SERVICE_EXIT_STATS.flush_from(&mut self.service_exits);
        self.service_exit_batch = 0;
    }

    pub(super) unsafe fn inject_pic_irq(&mut self, irq: u8) -> bool {
        let vmcb = self.pages.vmcb_pa;
        let can_deliver = self.pic_icw_step == 0
            && self.pic_vec_base >= 0x20
            && (self.pic_imr & (1u8 << irq)) == 0
            && unsafe { rd_u64(vmcb, SAVE_RFLAGS) & (1 << 9) != 0 }
            && unsafe { rd_u64(vmcb, VMCB_EVENTINJ) & (1 << 31) == 0 };
        if can_deliver {
            unsafe {
                wr_u64(
                    vmcb,
                    VMCB_EVENTINJ,
                    (1u64 << 31) | (self.pic_vec_base.wrapping_add(irq) as u64),
                );
            }
            if irq == 0 {
                self.last_tick = unsafe { core::arch::x86_64::_rdtsc() };
            }
        }
        can_deliver
    }

    pub(super) unsafe fn inject_gpu_msi(&mut self) -> bool {
        let Some(pci) = self.pci_rt.as_mut() else {
            return false;
        };
        let vmcb = self.pages.vmcb_pa;
        if unsafe {
            (rd_u64(vmcb, VMCB_INT_SHADOW) & 1) != 0
                || (rd_u64(vmcb, SAVE_RFLAGS) & (1 << 9)) == 0
                || (rd_u64(vmcb, VMCB_EVENTINJ) & (1 << 31)) != 0
        } {
            return false;
        }
        if let Some(vec) = pci.peek_pending_guest_vector() {
            unsafe { wr_u64(vmcb, VMCB_EVENTINJ, (1u64 << 31) | (vec as u64)) };
            pci.ack_delivered_guest_vector(vec);
            true
        } else {
            false
        }
    }

    pub(super) unsafe fn deliver_due_pit(&mut self) -> bool {
        let vmcb = self.pages.vmcb_pa;
        if unsafe {
            (rd_u64(vmcb, VMCB_INT_SHADOW) & 1) != 0
                || (rd_u64(vmcb, VMCB_EVENTINJ) & (1 << 31)) != 0
        } {
            return false;
        }
        let now = unsafe { core::arch::x86_64::_rdtsc() };
        let icw = self.pic_icw_step;
        let base = self.pic_vec_base;
        let imr = self.pic_imr;
        let last_tick = &mut self.last_tick;
        self.pit.deliver_if_due(now, || {
            let can_deliver = icw == 0
                && base >= 0x20
                && (imr & 1) == 0
                && unsafe { rd_u64(vmcb, SAVE_RFLAGS) & (1 << 9) != 0 }
                && unsafe { rd_u64(vmcb, VMCB_EVENTINJ) & (1 << 31) == 0 };
            if can_deliver {
                unsafe { wr_u64(vmcb, VMCB_EVENTINJ, (1u64 << 31) | (base as u64)) };
                *last_tick = unsafe { core::arch::x86_64::_rdtsc() };
            }
            can_deliver
        })
    }

    pub(super) unsafe fn run_one_exit(
        &mut self,
        dedicated_ap: bool,
        ap_stop: Option<&AtomicBool>,
    ) -> StepOutcome {
        let v = self.pages.vmcb_pa;
        let sparse_vm_id = self.sparse_vm_id;
        if self.gpu_service_ctrl
            && (crate::gpu_bridge::is_service_stopping()
                || ap_stop.is_some_and(|s| s.load(Ordering::Acquire)))
        {
            return StepOutcome::Exit;
        }
        let now = unsafe { core::arch::x86_64::_rdtsc() };
        let elapsed = now.wrapping_sub(self.slice_start);
        if !self.budget.can_enter(elapsed) {
            self.exhausted = self.budget.exhausted(elapsed);
            return StepOutcome::Exit;
        }
        if dedicated_ap {
            if elapsed >= self.slice_cycles {
                if self.gpu_service_ctrl
                    && crate::gpu_bridge::is_service_ready()
                    && !crate::gpu_bridge::is_service_stopping()
                {
                    self.budget.renew_service(elapsed);
                } else {
                    self.budget.suspend(elapsed, false, false);
                }
                crate::power::sync_current_core_policy(&mut self.policy_epoch);
                self.slice_start = now;
            }
        } else if self.cooperative
            && (self.yield_reason != YieldReason::None || elapsed >= self.slice_cycles)
        {
            return StepOutcome::Yield;
        }

        if self.mmio_bus.has_gpu_ctrl() {
            let dyn_npt = &mut self.dynamic_npt;
            let mut ensure_ram = |gpa: u64, len: usize| {
                dyn_npt.as_mut().is_none_or(|npt| {
                    npt.ensure_ram_range_mapped_with(gpa, len, || {
                        sparse_vm_id.and_then(mem::alloc_sparse_guest_frame)
                    })
                    .is_ok()
                })
            };
            let _ = unsafe {
                self.mmio_bus
                    .pump_gpu_ctrl_with_ram(&self.mem, &mut ensure_ram)
            };
        }
        let venus_progressed = if let Some(npt) = self.dynamic_npt.as_mut()
            && self.mmio_bus.venus_grant().is_some()
        {
            let vmcb_clean = &mut self.vmcb_clean;
            unsafe {
                self.mmio_bus.pump_venus_completions(
                    npt,
                    || {
                        wr_u8(v, VMCB_TLB_CONTROL, 1);
                        *vmcb_clean &= !VMCB_CLEAN_NP;
                    },
                    || sparse_vm_id.and_then(mem::alloc_sparse_guest_frame),
                    &self.mem,
                )
            }
        } else {
            false
        };
        // Real 8259A PIC priority 0: an expired PIT deadline fires once per period
        // ahead of device IRQs and GPU MSIs; pending device IRQs stay latched for the next exit.
        let _ = unsafe { self.deliver_due_pit() };
        if self.mmio_bus.has_gpu_ctrl()
            && self.mmio_bus.gpu_ctrl_irq_pending()
            && unsafe { (rd_u64(v, VMCB_INT_SHADOW) & 1) == 0 }
        {
            let _ = unsafe { self.inject_pic_irq(3) };
        }
        if (venus_progressed || self.mmio_bus.render_irq_pending())
            && unsafe { (rd_u64(v, VMCB_INT_SHADOW) & 1) == 0 }
        {
            let _ = unsafe { self.inject_pic_irq(7) };
        }
        let _ = unsafe { self.inject_gpu_msi() };
        // The device pumps above may have supplied the wakeup. A masked
        // or shadowed IRQ must remain due until the guest can accept it.
        if self.pit.configured()
            && unsafe { rd_u64(v, VMCB_EVENTINJ) & (1 << 31) == 0 }
            && unsafe { rd_u64(v, VMCB_INT_SHADOW) & 1 == 0 }
            && self.halted
            && let Some(irq) =
                pending_device_irq(&self.mmio_bus, self.pic_imr, &mut self.next_device_irq)
        {
            let _ = unsafe { self.inject_pic_irq(irq) };
        }
        if self.halted {
            if unsafe { rd_u64(v, VMCB_EVENTINJ) & (1 << 31) == 0 } {
                if dedicated_ap {
                    if ap_stop.is_some_and(|s| s.load(Ordering::Acquire))
                        || crate::gpu_bridge::is_service_stopping()
                    {
                        return StepOutcome::Exit;
                    }
                    let check_wake = |ts: u64| -> bool {
                        ap_stop.is_some_and(|s| s.load(Ordering::Relaxed))
                            || crate::gpu_bridge::is_service_stopping()
                            || crate::gpu_bridge::has_service_tx()
                            || crate::idt::has_gpu_msi_pending()
                            || self.pit.due(ts)
                    };
                    let check_now = unsafe { core::arch::x86_64::_rdtsc() };
                    if check_wake(check_now) {
                        return StepOutcome::Continue;
                    }
                    let poll_budget = self.halt_poll.poll_cycles();
                    if poll_budget > 0 {
                        crate::gpu_bridge::set_service_polling(true);
                        let mut hit = false;
                        loop {
                            let poll_now = unsafe { core::arch::x86_64::_rdtsc() };
                            if check_wake(poll_now) {
                                hit = true;
                                break;
                            }
                            if poll_now.wrapping_sub(check_now) >= poll_budget {
                                break;
                            }
                            // Open an interrupt window during halt-poll so physical RTX MSIs
                            // (0x50..0x5F) latch into `has_gpu_msi_pending()` immediately.
                            unsafe { asm!("sti; pause; cli", options(nomem, nostack)) };
                        }
                        // Dekker SeqCst barrier paired with `notify_service_tx_ready`'s
                        // `SERVICE_POLLING.load(SeqCst)` and `SERVICE_TX_HINT.store(..., SeqCst)`.
                        crate::gpu_bridge::set_service_polling(false);
                        if hit || check_wake(unsafe { core::arch::x86_64::_rdtsc() }) {
                            self.halt_poll.record_hit();
                            self.record_service_exit(true, ServiceExitStat::HaltPollHit);
                            return StepOutcome::Continue;
                        }
                        self.halt_poll.record_miss();
                    }
                    self.flush_service_exits();
                    let block_start = unsafe { core::arch::x86_64::_rdtsc() };
                    // Race-free idle wait: STI interrupt shadow guarantees any IPI (0x42),
                    // physical GPU MSI (0x50..0x5F), or 1 kHz AP timer latched in IRR wakes HLT.
                    unsafe { asm!("sti; hlt; cli", options(nomem, nostack)) };
                    let block_cycles =
                        unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(block_start);
                    self.halt_poll.record_block(block_cycles);
                    return StepOutcome::Continue;
                }
                if !self.cooperative {
                    // This loop waits for the guest alone. Interrupts of a card arrive only in this window.
                    unsafe { asm!("sti; pause; cli", options(nomem, nostack)) };
                }
                self.yield_reason = YieldReason::Idle;
                return StepOutcome::Continue;
            }
            self.halted = false;
        }

        unsafe {
            // Only enable VMCB clean bits on a dedicated AP (1 pinned VMCB per physical CPU);
            // cooperative BSP VMs multiplex multiple VMCBs on one core and must keep clean=0.
            wr_u32(
                v,
                VMCB_CLEAN,
                if dedicated_ap && self.vmcb_clean_supported {
                    self.vmcb_clean
                } else {
                    0
                },
            );
            run_vmrun_with_state(
                v,
                self.pages.host_vmcb_pa,
                &mut self.regs,
                &mut self.host_fx,
                &mut self.guest_fx,
                self.host_xsave,
                self.guest_xcr0,
            );
            wr_u8(v, VMCB_TLB_CONTROL, 0);
            if dedicated_ap {
                self.vmcb_clean = VMCB_CLEAN_ALL;
            }
        }
        self.budget.exited();
        self.total_exits = self.total_exits.saturating_add(1);
        self.exit_code = unsafe { rd_u64(v, VMCB_EXITCODE) };
        self.exit_info1 = unsafe { rd_u64(v, VMCB_EXITINFO1) };
        self.exit_info2 = unsafe { rd_u64(v, VMCB_EXITINFO2) };
        let exit_int_info = unsafe { rd_u64(v, VMCB_EXITINTINFO) };
        if (exit_int_info & (1 << 31)) != 0 {
            // AMD APM §15.20: Re-inject interrupted event delivery (e.g. CoW VMEXIT_NPF on stack push).
            unsafe { wr_u64(v, VMCB_EVENTINJ, exit_int_info) };
        }

        match self.exit_code {
            VMEXIT_INTR | VMEXIT_NMI => {
                self.intr_exits = self.intr_exits.saturating_add(1);
                self.record_service_exit(dedicated_ap, ServiceExitStat::Intr);
                // Open a brief interrupt window on the host so physical LAPIC timer / IPI /
                // GPU MSI vectors are serviced and EOI'd instead of latching inside the guest.
                let host_if: u64;
                unsafe {
                    asm!("pushfq; pop {}", out(reg) host_if, options(nomem));
                    if (host_if & 0x200) == 0 {
                        asm!("sti; nop; nop; cli", options(nomem, nostack));
                    } else {
                        asm!("nop; nop", options(nomem, nostack));
                    }
                }
                // Deliver due PIT IRQ 0 first (8259A priority 0), then GPU MSI or device PIC IRQs.
                if !unsafe { self.deliver_due_pit() }
                    && !unsafe { self.inject_gpu_msi() }
                    && unsafe { (rd_u64(v, VMCB_INT_SHADOW) & 1) == 0 }
                    && let Some(irq) =
                        pending_device_irq(&self.mmio_bus, self.pic_imr, &mut self.next_device_irq)
                            .or_else(|| (!self.pit.configured()).then_some(0))
                {
                    let _ = unsafe { self.inject_pic_irq(irq) };
                }
            }
            VMEXIT_IOIO => {
                self.io_exits = self.io_exits.saturating_add(1);
                self.record_service_exit(dedicated_ap, ServiceExitStat::Io);
                let is_in = (self.exit_info1 & 1) != 0;
                let is_str = (self.exit_info1 & (1 << 2)) != 0;
                let port = ((self.exit_info1 >> 16) & 0xFFFF) as u16;
                if is_str {
                    if !is_in && port == 0x3F8 {
                        let is_rep = (self.exit_info1 & (1 << 3)) != 0;
                        let count = if is_rep { self.regs.rcx } else { 1 }.min(4096);
                        let mut pushed = SerialChunkBuf::new();
                        for _ in 0..count {
                            if let Some(b) = unsafe { self.mem.read_u8(self.regs.rsi) }
                                && let Some(tx) =
                                    self.uart.write_port_tx(port, b, &mut self.serial_out)
                                && self.gpu_service_ctrl
                            {
                                let _ = pushed.push(tx);
                                if pushed.is_full() {
                                    crate::gpu_bridge::push_service_serial(pushed.as_slice());
                                    pushed.clear();
                                }
                            }
                            self.regs.rsi = self.regs.rsi.wrapping_add(1);
                        }
                        if !pushed.is_empty() {
                            crate::gpu_bridge::push_service_serial(pushed.as_slice());
                        }
                        if is_rep {
                            self.regs.rcx = self.regs.rcx.saturating_sub(count);
                        }
                    }
                } else {
                    let rax = unsafe { rd_u64(v, SAVE_RAX) };
                    let access_width = if (self.exit_info1 & (1 << 6)) != 0 {
                        cranos_runtime::pci_passthrough::AccessWidth::Dword
                    } else if (self.exit_info1 & (1 << 5)) != 0 {
                        cranos_runtime::pci_passthrough::AccessWidth::Word
                    } else {
                        cranos_runtime::pci_passthrough::AccessWidth::Byte
                    };
                    if is_in {
                        let val = if let Some(pci_val) = self
                            .pci_rt
                            .as_ref()
                            .and_then(|pci| pci.io_read(port, access_width))
                        {
                            pci_val as u64
                        } else if self.timed && port == 0x40 {
                            self.pit.read(unsafe { core::arch::x86_64::_rdtsc() }) as u64
                        } else if port == 0x21 {
                            self.pic_imr as u64
                        } else if port == 0x20 {
                            0
                        } else {
                            self.uart.read_port(port)
                        };
                        let mask = access_width.mask() as u64;
                        unsafe { wr_u64(v, SAVE_RAX, (rax & !mask) | (val & mask)) };
                    } else {
                        let byte = (rax & 0xFF) as u8;
                        if (port == 0x064 && byte == 0xFE) || (port == 0x0CF9 && (byte & 0x04) != 0)
                        {
                            unsafe { wr_u64(v, SAVE_RIP, self.exit_info2) };
                            return StepOutcome::Exit;
                        }
                        let pci_handled = if let (Some(pci), Some(npt)) =
                            (self.pci_rt.as_mut(), self.dynamic_npt.as_mut())
                        {
                            let vmcb_clean = &mut self.vmcb_clean;
                            let prev_syncs = pci.npt_sync_count();
                            match pci.io_write(port, access_width, rax as u32, npt, || unsafe {
                                wr_u8(v, VMCB_TLB_CONTROL, 1);
                                *vmcb_clean &= !VMCB_CLEAN_NP;
                            }) {
                                Ok(handled) => {
                                    if self.gpu_service_ctrl && pci.npt_sync_count() != prev_syncs {
                                        crate::gpu_bridge::update_service_bar1(
                                            pci.primary_bar1_mapping(),
                                        );
                                    } else if self.direct_gpu && pci.npt_sync_count() != prev_syncs
                                    {
                                        crate::gpu_bridge::update_direct_gpu_bar1(
                                            pci.primary_bar1_mapping(),
                                            !dedicated_ap,
                                        );
                                    }
                                    handled
                                }
                                Err(_) => return StepOutcome::Exit,
                            }
                        } else {
                            false
                        };
                        if pci_handled {
                            // Handled by PCI Type-1 passthrough bus.
                        } else if self.timed && port == 0x43 {
                            self.pit
                                .control(byte, unsafe { core::arch::x86_64::_rdtsc() });
                        } else if self.timed && port == 0x40 {
                            self.pit
                                .write(byte, unsafe { core::arch::x86_64::_rdtsc() });
                        } else if port == 0x20 && (byte & 0x10) != 0 {
                            self.pic_icw_step = 1;
                            self.pic_has_icw4 = (byte & 1) != 0;
                        } else if port == 0x21 {
                            match self.pic_icw_step {
                                1 => {
                                    self.pic_vec_base = byte & 0xF8;
                                    self.pic_icw_step = 2;
                                }
                                2 => self.pic_icw_step = if self.pic_has_icw4 { 3 } else { 0 },
                                3 => self.pic_icw_step = 0,
                                _ => self.pic_imr = byte,
                            }
                        } else {
                            if let Some(tx) =
                                self.uart.write_port_tx(port, byte, &mut self.serial_out)
                                && self.gpu_service_ctrl
                            {
                                crate::gpu_bridge::push_service_serial(&[tx]);
                            }
                        }
                    }
                }
                unsafe { wr_u64(v, SAVE_RIP, self.exit_info2) };
            }
            VMEXIT_CPUID => {
                self.cpuid_exits = self.cpuid_exits.saturating_add(1);
                self.record_service_exit(dedicated_ap, ServiceExitStat::Cpuid);
                let leaf = unsafe { rd_u64(v, SAVE_RAX) } as u32;
                let sub = self.regs.rcx as u32;
                let (mut a, mut b, mut c, mut d) = match leaf {
                    0x4000_0000 => (0x4000_0000, 0x6E61_7243, 0x694D_534F, 0x566F_7263),
                    0xD => cranos_runtime::svm_xstate::cpuid_xsave_leaf(
                        sub,
                        self.guest_xcr0,
                        self.host_xsave.map_or(0, |x| x.host_sub1_eax),
                        self.host_xsave.is_some(),
                    ),
                    0x8000_001F => (0, 0, 0, 0), // Hide AMD SME/SEV encryption bits from micro-VM
                    _ => ring0::cpuid_read(leaf, sub),
                };
                if leaf == 0 {
                    a = a.min(if self.host_xsave.is_some() { 0xD } else { 0x9 });
                } else if leaf == 1 {
                    let cr4 = unsafe { rd_u64(v, SAVE_CR4) };
                    c = cranos_runtime::svm_xstate::filter_cpuid_leaf1_ecx(
                        c,
                        cr4,
                        self.host_xsave.is_some(),
                        false,
                    );
                } else if leaf == 7 && sub == 0 {
                    b = cranos_runtime::svm_xstate::filter_cpuid_leaf7_ebx(
                        b,
                        self.host_xsave.is_some(),
                        false,
                    );
                    c &= !((1 << 1) | (1 << 6) | (1 << 11) | (1 << 12) | (1 << 14) | (1 << 16));
                    d = cranos_runtime::svm_xstate::filter_cpuid_leaf7_edx(d);
                } else if leaf == 0x8000_0001 {
                    c &= !(1 << 2); // Hide nested SVM
                } else if leaf == 0x8000_0008 {
                    b = cranos_runtime::svm_xstate::filter_cpuid_ext8_ebx(b);
                }
                unsafe { wr_u64(v, SAVE_RAX, a as u64) };
                self.regs.rbx = b as u64;
                self.regs.rcx = c as u64;
                self.regs.rdx = d as u64;
                let nrip = unsafe { rd_u64(v, VMCB_NEXT_RIP) };
                let next_rip = if nrip != 0 {
                    nrip
                } else {
                    unsafe { rd_u64(v, SAVE_RIP) + 2 }
                };
                unsafe { wr_u64(v, SAVE_RIP, next_rip) };
            }
            VMEXIT_XSETBV => unsafe {
                handle_guest_xsetbv(v, &self.regs, self.host_xsave, &mut self.guest_xcr0);
            },
            VMEXIT_MSR => {
                self.msr_exits = self.msr_exits.saturating_add(1);
                self.record_service_exit(dedicated_ap, ServiceExitStat::Msr);
                let msr = self.regs.rcx as u32;
                let is_write = (self.exit_info1 & 1) != 0;
                if is_write {
                    let val =
                        (unsafe { rd_u64(v, SAVE_RAX) } & 0xFFFF_FFFF) | (self.regs.rdx << 32);
                    unsafe {
                        match msr {
                            MSR_EFER => {
                                wr_u64(v, SAVE_EFER, val | EFER_SVME);
                                self.vmcb_clean &= !VMCB_CLEAN_CRX;
                            }
                            0x0000_001B => self.apic_base = val,
                            0x0000_0277 => {
                                wr_u64(v, SAVE_G_PAT, val);
                                self.vmcb_clean &= !VMCB_CLEAN_NP;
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
                    }
                } else {
                    let val = unsafe {
                        match msr {
                            MSR_EFER => rd_u64(v, SAVE_EFER) & !EFER_SVME,
                            0x0000_001B => self.apic_base,
                            0x0000_0277 => rd_u64(v, SAVE_G_PAT),
                            0xC000_0081 => rd_u64(v, SAVE_STAR),
                            0xC000_0082 => rd_u64(v, SAVE_LSTAR),
                            0xC000_0083 => rd_u64(v, SAVE_CSTAR),
                            0xC000_0084 => rd_u64(v, SAVE_SFMASK),
                            0xC000_0100 => rd_u64(v, SAVE_FS_BASE),
                            0xC000_0101 => rd_u64(v, SAVE_GS_BASE),
                            0xC000_0102 => rd_u64(v, SAVE_KERNEL_GS_BASE),
                            crate::pci_passthrough::MSR_FAM10H_MMIO_CONF_BASE
                                if self.pci_rt.is_some() =>
                            {
                                crate::pci_passthrough::VIRTUAL_ECAM_MSR_VALUE
                            }
                            _ => 0,
                        }
                    };
                    unsafe { wr_u64(v, SAVE_RAX, val & 0xFFFF_FFFF) };
                    self.regs.rdx = val >> 32;
                }
                let nrip = unsafe { rd_u64(v, VMCB_NEXT_RIP) };
                let next_rip = if nrip != 0 {
                    nrip
                } else {
                    unsafe { rd_u64(v, SAVE_RIP) + 2 }
                };
                unsafe { wr_u64(v, SAVE_RIP, next_rip) };
            }
            VMEXIT_PAUSE => {
                self.pause_exits = self.pause_exits.saturating_add(1);
                let nrip = unsafe { rd_u64(v, VMCB_NEXT_RIP) };
                let next_rip = if nrip != 0 {
                    nrip
                } else {
                    unsafe { rd_u64(v, SAVE_RIP) + 2 }
                };
                unsafe { wr_u64(v, SAVE_RIP, next_rip) };
            }
            VMEXIT_VMMCALL => {
                let hc = unsafe { rd_u64(v, SAVE_RAX) };
                let nrip = unsafe { rd_u64(v, VMCB_NEXT_RIP) };
                let next_pc = if nrip != 0 {
                    nrip
                } else {
                    unsafe { rd_u64(v, SAVE_RIP) + 3 }
                };
                match hc {
                    HC_CLOCK => unsafe {
                        wr_u64(v, SAVE_RAX, crate::local_time::guest_answer(self.regs.rcx));
                        wr_u64(v, SAVE_RIP, next_pc);
                    },
                    HC_NET_SEND | HC_NET_RECV | HC_AUDIO_SEND | HC_AUDIO_RECV => {
                        let result = (|| -> Option<u64> {
                            let Window::Application(id, ..) = self.window? else {
                                return None;
                            };
                            let len = self.regs.rcx as usize;
                            if !(1..=cranos_runtime::guest_net::MTU).contains(&len) {
                                return None;
                            }
                            let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                            let gpa = unsafe {
                                crate::svm_mmio::packet_page(&self.mem, cr3, self.regs.rbx)
                            }?;
                            if hc == HC_NET_RECV || hc == HC_AUDIO_RECV {
                                self.ensure_gpa_writable(gpa, len);
                            }
                            let (host, avail) = self.mem.translate_chunk(gpa, len)?;
                            if avail < len {
                                return None;
                            }
                            if hc == HC_AUDIO_SEND {
                                return unsafe { crate::hda::stream::packet(id, host, len) };
                            }
                            if hc == HC_AUDIO_RECV {
                                let dst = unsafe {
                                    core::slice::from_raw_parts_mut(host as *mut u8, len)
                                };
                                return Some(crate::audio::read_mic_pcm(id.surface, dst) as u64);
                            }
                            let page =
                                unsafe { core::slice::from_raw_parts_mut(host as *mut u8, len) };
                            crate::net::guest::transfer(id, page, hc == HC_NET_SEND)
                                .map(|n| n as u64)
                        })();
                        unsafe {
                            wr_u64(v, SAVE_RAX, result.unwrap_or(u64::MAX));
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_VFS_RO => {
                        let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                        let len = (self.regs.rcx as usize)
                            .min(cranos_runtime::vfs_bridge::MAX_VFS_BULK_BUF_BYTES);
                        if matches!(self.window, Some(Window::Application(..))) {
                            self.ensure_user_writable(cr3, self.regs.rbx, len);
                        }
                        let result = (|| -> Option<u64> {
                            let Window::Application(id, ..) = self.window? else {
                                return None;
                            };
                            unsafe {
                                handle_vfs_ro_hypercall(
                                    id,
                                    &self.mem,
                                    cr3,
                                    self.regs.rbx,
                                    self.regs.rcx as usize,
                                )
                            }
                        })();
                        unsafe {
                            wr_u64(v, SAVE_RAX, result.unwrap_or(u64::MAX));
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_USB_NET_SEND | HC_USB_NET_RECV => {
                        let result = (|| -> Option<u64> {
                            let Window::Application(id, ..) = self.window? else {
                                return None;
                            };
                            let len = self.regs.rcx as usize;
                            if !(1..=cranos_runtime::usb_ncm::MAX_ETH_FRAME).contains(&len) {
                                return None;
                            }
                            let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                            let gpa = unsafe {
                                crate::svm_mmio::packet_page(&self.mem, cr3, self.regs.rbx)
                            }?;
                            if hc == HC_USB_NET_RECV {
                                self.ensure_gpa_writable(gpa, len);
                            }
                            let (host, avail) = self.mem.translate_chunk(gpa, len)?;
                            if avail < len {
                                return None;
                            }
                            let page =
                                unsafe { core::slice::from_raw_parts_mut(host as *mut u8, len) };
                            if hc == HC_USB_NET_RECV
                                && crate::net::usb::is_owner(id)
                                && !crate::net::usb::readable(id)
                            {
                                crate::xhci::poll_transfers_only();
                            }
                            let res = crate::net::usb::transfer(id, page, hc == HC_USB_NET_SEND)
                                .map(|n| n as u64);
                            if hc == HC_USB_NET_SEND && matches!(res, Some(n) if n > 0) {
                                crate::xhci::pump_usb_net();
                            }
                            res
                        })();
                        unsafe {
                            wr_u64(v, SAVE_RAX, result.unwrap_or(u64::MAX));
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_WINDOW_PRESENT => {
                        let gpa = self.regs.rbx;
                        let w = (self.regs.rcx >> 32) as u32;
                        let h = self.regs.rcx as u32;
                        let stride = self.regs.rdx as usize;
                        let row_bytes = (w as usize).saturating_mul(4);
                        let span = stride.checked_mul(h as usize);
                        let backed = span.is_some_and(|s| self.mem.is_range_backed(gpa, s));
                        let valid = (1..=MAX_VM_WINDOW_W).contains(&w)
                            && (1..=MAX_VM_WINDOW_H).contains(&h)
                            && stride >= row_bytes;
                        let mut copied = false;
                        if valid && backed {
                            self.window_rgba.resize(row_bytes * h as usize, 0);
                            let mut ok_rows = true;
                            for y in 0..h as usize {
                                if !unsafe {
                                    self.mem.read_bytes(
                                        gpa + (y * stride) as u64,
                                        &mut self.window_rgba[y * row_bytes..(y + 1) * row_bytes],
                                    )
                                } {
                                    ok_rows = false;
                                    break;
                                }
                            }
                            copied = ok_rows;
                        }
                        if copied {
                            if let Some(id) = self.surface {
                                crate::boot_trace::maybe_record_first_app_pixel(id.surface);
                                crate::live_window::publish(id, w, h, &mut self.window_rgba);
                            }
                            self.window_w = w;
                            self.window_h = h;
                            self.window_presents = self.window_presents.saturating_add(1);
                            LAST_WINDOW_W.store(w as u64, Ordering::Relaxed);
                            LAST_WINDOW_H.store(h as u64, Ordering::Relaxed);
                            LAST_WINDOW_PRESENTS.fetch_add(1, Ordering::Relaxed);
                            unsafe { wr_u64(v, SAVE_RAX, 0) };
                        } else {
                            if let Some(id) = self.surface {
                                crate::live_window::rejected(id);
                            }
                            self.window_rejected = self.window_rejected.saturating_add(1);
                            unsafe { wr_u64(v, SAVE_RAX, u64::MAX) };
                        }
                        unsafe { wr_u64(v, SAVE_RIP, next_pc) };
                    }
                    HC_CANCEL_ON_UNMAP | HC_CANCEL_ON_DISPLAY => {
                        let accepted = matches!(self.window, Some(Window::Application(id, _, None))
                            if self.venus_grant.is_some()
                                && crate::gpu_bridge::arm_cancel_probe(id, hc == HC_CANCEL_ON_DISPLAY));
                        unsafe {
                            wr_u64(v, SAVE_RAX, if accepted { 0 } else { u64::MAX });
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_WINDOW_MARK => {
                        let accepted = matches!(self.window, Some(Window::Application(id, ..))
                            if crate::live_window::mark(id, [self.regs.rbx, self.regs.rcx, self.regs.rdx]));
                        unsafe {
                            wr_u64(v, SAVE_RAX, if accepted { 0 } else { u64::MAX });
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_WINDOW_POLL_EVENT => {
                        let ev = if let Some(id) = self.surface {
                            let Some(ev) = crate::live_window::poll(id) else {
                                return StepOutcome::Exit;
                            };
                            if ev == 0 {
                                self.yield_reason = YieldReason::Idle;
                            }
                            ev
                        } else if self.event_cursor < self.input_events.len() {
                            let e = self.input_events[self.event_cursor];
                            self.event_cursor += 1;
                            e
                        } else {
                            0
                        };
                        unsafe {
                            wr_u64(v, SAVE_RAX, ev);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_GPU_SVC_SEND => {
                        let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                        let val = if self.gpu_service_ctrl {
                            unsafe {
                                handle_gpu_svc_send(
                                    &self.mem,
                                    cr3,
                                    self.regs.rbx,
                                    self.regs.rcx as usize,
                                )
                            }
                            .unwrap_or(u64::MAX)
                        } else {
                            u64::MAX
                        };
                        unsafe {
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_GPU_SVC_RECV => {
                        let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                        let val = if self.gpu_service_ctrl {
                            unsafe {
                                handle_gpu_svc_recv(
                                    &self.mem,
                                    cr3,
                                    self.regs.rbx,
                                    self.regs.rcx as usize,
                                    self.regs.rdx,
                                )
                            }
                            .unwrap_or(u64::MAX)
                        } else {
                            u64::MAX
                        };
                        unsafe {
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_OPEN_INBOX_POLL => {
                        let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                        let val = if let Some(Window::Application(id, ..)) = self.window {
                            self.ensure_user_writable(
                                cr3,
                                self.regs.rbx,
                                (self.regs.rcx as usize).min(256),
                            );
                            unsafe {
                                handle_open_inbox_poll(
                                    id,
                                    &self.mem,
                                    cr3,
                                    self.regs.rbx,
                                    self.regs.rcx as usize,
                                    self.regs.rdx,
                                )
                            }
                            .unwrap_or(u64::MAX)
                        } else {
                            u64::MAX
                        };
                        unsafe {
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_OPEN_INBOX_READ => {
                        let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                        let val = if let Some(Window::Application(id, ..)) = self.window {
                            if self.regs.rcx != u64::MAX {
                                self.ensure_user_writable(
                                    cr3,
                                    self.regs.rbx,
                                    (self.regs.rdx as usize).min(65_536),
                                );
                            }
                            unsafe {
                                handle_open_inbox_read(
                                    id,
                                    &self.mem,
                                    cr3,
                                    self.regs.rbx,
                                    self.regs.rcx,
                                    self.regs.rdx,
                                )
                            }
                            .unwrap_or(u64::MAX)
                        } else {
                            u64::MAX
                        };
                        unsafe {
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_CLIPBOARD_PUT => {
                        let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                        let val = if let Some(Window::Application(id, ..)) = self.window {
                            unsafe {
                                handle_clipboard_put(
                                    id,
                                    &self.mem,
                                    cr3,
                                    self.regs.rbx,
                                    self.regs.rcx as usize,
                                )
                            }
                            .unwrap_or(u64::MAX)
                        } else {
                            u64::MAX
                        };
                        unsafe {
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_SURFACE_META => {
                        let val = if self.regs.rbx
                            == cranos_runtime::window_protocol_v2::WM_V2_PROBE_RBX
                            && self.regs.rcx == cranos_runtime::window_protocol_v2::WM_V2_PROBE_RCX
                        {
                            cranos_runtime::window_protocol_v2::WM_V2_MAGIC
                        } else if let Some(Window::Application(id, ..)) = self.window {
                            crate::live_window::update_surface_meta(
                                id,
                                self.regs.rbx,
                                self.regs.rcx as u32,
                                self.regs.rdx as u32,
                            );
                            0
                        } else {
                            u64::MAX
                        };
                        unsafe {
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_WINDOW_META_V2 => {
                        let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                        let val = if let Some(Window::Application(id, ..)) = self.window {
                            handle_window_meta_v2(
                                id,
                                &self.mem,
                                cr3,
                                self.regs.rbx,
                                self.regs.rcx as usize,
                            )
                        } else {
                            u64::MAX
                        };
                        unsafe {
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_WINDOW_POLL_V2 => {
                        let ev = if let Some(Window::Application(id, ..)) = self.window {
                            let Some(ev) = crate::live_window::poll_event_v2(id) else {
                                return StepOutcome::Exit;
                            };
                            if ev.rax == 0 {
                                self.yield_reason = YieldReason::Idle;
                            }
                            ev
                        } else {
                            cranos_runtime::window_protocol_v2::PollEventV2::EMPTY
                        };
                        self.regs.rdx = ev.rdx;
                        self.regs.r8 = ev.r8;
                        self.regs.r9 = ev.r9;
                        self.regs.r10 = ev.r10;
                        unsafe {
                            wr_u64(v, SAVE_RAX, ev.rax);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_WINDOW_PRESENT_V2 => {
                        let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                        let val = if let Some(Window::Application(id, ..)) = self.window {
                            let res = handle_window_present_v2(
                                id,
                                &self.mem,
                                cr3,
                                self.regs.rbx,
                                self.regs.rcx as usize,
                            );
                            if res == 0 {
                                crate::boot_trace::maybe_record_first_app_pixel(id.surface);
                            }
                            res
                        } else {
                            u64::MAX
                        };
                        if val == 0 {
                            self.window_presents = self.window_presents.saturating_add(1);
                        }
                        unsafe {
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_CLIPBOARD_POLL => {
                        let val = if let Some(Window::Application(id, ..)) = self.window {
                            handle_clipboard_poll(id)
                        } else {
                            0
                        };
                        unsafe {
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_CLIPBOARD_GET => {
                        let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                        let val = if let Some(Window::Application(id, ..)) = self.window {
                            if self.regs.rcx != u64::MAX {
                                self.ensure_user_writable(
                                    cr3,
                                    self.regs.rbx,
                                    (self.regs.rdx as usize).min(65_536),
                                );
                            }
                            unsafe {
                                handle_clipboard_get(
                                    id,
                                    &self.mem,
                                    cr3,
                                    self.regs.rbx,
                                    self.regs.rcx,
                                    self.regs.rdx,
                                )
                            }
                            .unwrap_or(u64::MAX)
                        } else {
                            u64::MAX
                        };
                        unsafe {
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    cranos_runtime::vm_snapshot::HC_SNAPSHOT_POLL => {
                        let id = match self.window {
                            Some(Window::Application(id, ..)) => Some(id),
                            _ => None,
                        };
                        let order = id.and_then(|id| save_order(id.surface));
                        let val =
                            crate::home_mark::guest_asks(id, order, self.regs.rbx, self.regs.rcx);
                        unsafe {
                            wr_u64(v, SAVE_RAX, val);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    cranos_runtime::vm_snapshot::HC_SNAPSHOT_READY
                        if !crate::gpu_bridge::parking::may_copy(
                            self.regs.rcx,
                            self.venus_grant,
                        ) =>
                    unsafe {
                        wr_u64(v, SAVE_RAX, cranos_runtime::vm_snapshot::SNAPSHOT_CARD_BUSY);
                        wr_u64(v, SAVE_RIP, next_pc);
                    },
                    cranos_runtime::vm_snapshot::HC_SNAPSHOT_READY => {
                        let flags = self.regs.rcx;
                        let with_card = flags & cranos_runtime::vm_snapshot::SNAP_FLAG_CARD != 0;
                        let cookie_gva = self.regs.rbx;
                        let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                        let live = flags & cranos_runtime::vm_snapshot::SNAP_FLAG_LIVE_SESSION != 0;
                        let without_copy = live
                            && matches!(self.window, Some(Window::Application(id, ..))
                                if save_order(id.surface).is_some_and(|order| !order.wants_copy()));
                        let capture_res: Result<u64, String> = (|| {
                            if without_copy {
                                return Ok(1);
                            }
                            let snap_name = self
                                .snapshot_capture_name
                                .as_deref()
                                .ok_or_else(|| String::from("snapshot capture not armed"))?;
                            let npt = self.dynamic_npt.as_ref().ok_or_else(|| {
                                String::from("snapshot capture requires dynamic NPT")
                            })?;
                            let cookie_gpa = if cookie_gva != 0 {
                                let gpa = unsafe {
                                    crate::svm_mmio::packet_page(&self.mem, cr3, cookie_gva)
                                }
                                .ok_or_else(|| String::from("invalid snapshot cookie page"))?;
                                let mut magic = [0u8; 8];
                                if !unsafe { self.mem.read_bytes(gpa, &mut magic) }
                                    || &magic != cranos_runtime::vm_snapshot::SNAPSHOT_COOKIE_MAGIC
                                {
                                    return Err(String::from("bad snapshot cookie magic"));
                                }
                                gpa
                            } else {
                                0
                            };
                            let t0 = unsafe { core::arch::x86_64::_rdtsc() };
                            let tsc_hz = crate::cpu::tsc_hz().max(1);
                            let vcpu_snap = unsafe {
                                crate::vm_snapshot_host::capture_vcpu_from_vmcb(
                                    v,
                                    &self.regs,
                                    &self.guest_fx,
                                    self.guest_xcr0,
                                    next_pc,
                                    1,
                                )
                            };
                            let (uart_ier, uart_lcr, uart_mcr, uart_scr) =
                                self.uart.snapshot_state();
                            let dev_snap = cranos_runtime::vm_snapshot::DeviceSnapshot {
                                pic_master_imr: self.pic_imr,
                                pic_slave_imr: 0xFF,
                                pic_master_vec: self.pic_vec_base,
                                pic_slave_vec: self.pic_vec_base.wrapping_add(8),
                                uart_ier,
                                uart_lcr,
                            };
                            let (pit_access, pit_periodic, pit_period) = self.pit.snapshot_state();
                            let capture_tsc = unsafe {
                                crate::guest_clock::guest_tsc(v, core::arch::x86_64::_rdtsc())
                            };
                            let home = match self.window {
                                Some(Window::Application(_, _, Some(_))) => {
                                    Some(self.mmio_bus.home_fingerprint())
                                }
                                Some(Window::Application(id, _, None)) => {
                                    crate::home_mark::keep(id.surface)
                                }
                                _ => None,
                            };
                            let home_write_seq = home.unwrap_or(0);
                            let app_key = self
                                .snapshot_app_cfg
                                .as_ref()
                                .map_or_else(String::new, |c| c.app_key.clone());
                            let image = self
                                .snapshot_app_cfg
                                .as_ref()
                                .map(|c| c.image)
                                .unwrap_or_default();
                            let mut virtio_devs = self.mmio_bus.snapshot_virtio();
                            // The guest gave the card back, and the next start brings another one.
                            virtio_devs.retain(|d| {
                                with_card || d.base_gpa != crate::svm_mmio::RENDER_BASE
                            });
                            let platform_snap = cranos_runtime::vm_snapshot::PlatformSnapshot {
                                pic_icw_step: self.pic_icw_step,
                                pic_has_icw4: self.pic_has_icw4,
                                uart_mcr,
                                uart_scr,
                                pit_access,
                                pit_periodic,
                                pit_period,
                                capture_tsc,
                                lapic: self.mmio_bus.snapshot_lapic(self.apic_base),
                                cookie_gpa,
                                cookie_gva,
                                virtio_devs,
                                app_key: app_key.clone(),
                                image,
                                home_write_seq,
                                ..Default::default()
                            };
                            // See the capture in svm_smp.rs. This processor does not run the guest again.
                            let ended = self.sparse_vm_id.filter(|_| {
                                flags & cranos_runtime::vm_snapshot::SNAP_FLAG_EXIT_AFTER_CAPTURE
                                    != 0
                                    && self.pci_rt.is_none()
                            });
                            let snap =
                                crate::vm_snapshot_host::LiveVmSnapshot::capture_from_npt_v2(
                                    snap_name,
                                    npt,
                                    unsafe { crate::guest_clock::guest_hz(v) },
                                    alloc::vec![vcpu_snap],
                                    dev_snap,
                                    Some(platform_snap),
                                    ended,
                                )?;
                            let dt_us = ((unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t0)
                                as u128)
                                * 1_000_000u128
                                / (tsc_hz as u128)) as u64;
                            crate::kprintln!(
                                "[vm-snapshot] captured '{}' ({} chunks = {} MiB, cookie_gpa={:#x}, rip={:#x}) in {} us",
                                snap.name,
                                snap.chunk_frames.len(),
                                snap.chunk_frames.len() * 2,
                                cookie_gpa,
                                next_pc,
                                dt_us,
                            );
                            // No later start could prove that this copy fits the files.
                            if home == Some(0) {
                                return Ok(dt_us);
                            }
                            if let Some(client) = self.venus_grant
                                && let Some(token) =
                                    snap.manifest.card(crate::svm_mmio::RENDER_BASE)
                            {
                                crate::gpu_bridge::parking::expect(client.grant, token);
                            }
                            if let Some(ref cfg) = self.snapshot_app_cfg {
                                crate::vm_snapshot_host::keep(
                                    crate::vm_snapshot_store::save::Copy {
                                        snap,
                                        key: cfg.app_key.clone(),
                                        image_size: cfg.image.size,
                                        home_write_seq,
                                        prepared: false,
                                    },
                                );
                            } else {
                                crate::vm_snapshot_host::insert_snapshot(snap);
                            }
                            Ok(dt_us)
                        })();
                        SINGLE_VCPU_SAVE_ORDER.clear();
                        match capture_res {
                            Ok(dt_us) => {
                                self.captured_snapshot_us = dt_us;
                                unsafe {
                                    wr_u64(v, SAVE_RAX, 0);
                                    wr_u64(v, SAVE_RIP, next_pc);
                                }
                                if (flags
                                    & cranos_runtime::vm_snapshot::SNAP_FLAG_EXIT_AFTER_CAPTURE)
                                    != 0
                                {
                                    self.shutdown = Some(0);
                                    return StepOutcome::Exit;
                                }
                            }
                            Err(err) => {
                                crate::kprintln!("[vm-snapshot] HC_SNAPSHOT_READY rejected: {err}");
                                unsafe {
                                    wr_u64(v, SAVE_RAX, u64::MAX);
                                    wr_u64(v, SAVE_RIP, next_pc);
                                }
                            }
                        }
                    }
                    HC_VENUS_PRESENT => {
                        let w = (self.regs.rcx >> 32) as u32;
                        let h = self.regs.rcx as u32;
                        let mut accepted = false;
                        if let (Some(Window::Application(id, ..)), Some(info), Some(npt)) =
                            (self.window, self.venus_grant, self.dynamic_npt.as_ref())
                            && (1..=MAX_VM_WINDOW_W).contains(&w)
                            && (1..=MAX_VM_WINDOW_H).contains(&h)
                            && self.regs.rdx <= 1
                        {
                            let start = crate::cpu::now_nanos();
                            let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                            self.window_staging.resize((w * h * 4) as usize, 0);
                            if crate::gpu_bridge::copy_frame(
                                info.grant,
                                self.regs.rbx,
                                &mut self.window_staging,
                                |va| {
                                    let gpa = unsafe {
                                        crate::svm_mmio::user_read_gpa(&self.mem, cr3, va)
                                    }?;
                                    Some((gpa, npt.dynamic_hpa(gpa)?))
                                },
                            ) {
                                if self.regs.rdx == 0 {
                                    cranos_runtime::surface::convert_xrgb(&mut self.window_staging);
                                } else {
                                    fill_alpha_opaque_swar(&mut self.window_staging);
                                }
                                accepted = crate::live_window::publish_venus(
                                    id,
                                    w,
                                    h,
                                    &mut self.window_staging,
                                    start,
                                );
                            }
                        }
                        if accepted {
                            if let Some(Window::Application(id, ..)) = self.window {
                                crate::boot_trace::maybe_record_first_app_pixel(id.surface);
                            }
                            self.window_w = w;
                            self.window_h = h;
                            self.window_presents = self.window_presents.saturating_add(1);
                            LAST_WINDOW_W.store(w as u64, Ordering::Relaxed);
                            LAST_WINDOW_H.store(h as u64, Ordering::Relaxed);
                            LAST_WINDOW_PRESENTS.fetch_add(1, Ordering::Relaxed);
                        }
                        // A rejected optional import falls back to the regular canvas.
                        unsafe {
                            wr_u64(v, SAVE_RAX, if accepted { 0 } else { u64::MAX });
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                    HC_WINDOW_PRESENT_GVA | HC_WINDOW_XRGB_GVA => {
                        let base_gva = self.regs.rbx;
                        let w = (self.regs.rcx >> 32) as u32;
                        let h = self.regs.rcx as u32;
                        let stride = self.regs.rdx as usize;
                        let row_bytes = (w as usize).saturating_mul(4);
                        let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                        let dims_ok = (hc != HC_WINDOW_XRGB_GVA
                            || matches!(self.window, Some(Window::Application(..))))
                            && u32::try_from(stride)
                                .ok()
                                .and_then(|s| {
                                    crate::ring3_vmm::validate_window_present_ring3(
                                        hc == HC_WINDOW_XRGB_GVA,
                                        w,
                                        h,
                                        s,
                                        base_gva,
                                    )
                                })
                                .unwrap_or_else(|| {
                                    (1..=MAX_VM_WINDOW_W).contains(&w)
                                        && (1..=MAX_VM_WINDOW_H).contains(&h)
                                        && stride >= row_bytes
                                        && stride.checked_mul(h as usize).is_some()
                                });
                        let mut copied = false;
                        if dims_ok {
                            self.window_staging.resize(row_bytes * h as usize, 0);
                            let mut ok_rows = true;
                            'rows: for y in 0..h as usize {
                                let Some(row_gva) = base_gva.checked_add((y * stride) as u64)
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
                                    let Some(gpa) = (unsafe {
                                        crate::svm_mmio::translate_gva(&self.mem, cr3, gva)
                                    }) else {
                                        ok_rows = false;
                                        break 'rows;
                                    };
                                    if !unsafe {
                                        self.mem.read_bytes(
                                            gpa,
                                            &mut self.window_staging
                                                [y * row_bytes + off..y * row_bytes + off + chunk],
                                        )
                                    } {
                                        ok_rows = false;
                                        break 'rows;
                                    }
                                    off += chunk;
                                }
                            }
                            if ok_rows {
                                if hc == HC_WINDOW_XRGB_GVA
                                    && let Some(id) = self.surface
                                {
                                    crate::live_window::import_xrgb(
                                        id,
                                        w,
                                        h,
                                        &mut self.window_staging,
                                    );
                                }
                                core::mem::swap(&mut self.window_rgba, &mut self.window_staging);
                                if let Some(id) = self.surface {
                                    crate::boot_trace::maybe_record_first_app_pixel(id.surface);
                                    crate::live_window::publish(id, w, h, &mut self.window_rgba);
                                }
                                self.window_w = w;
                                self.window_h = h;
                                self.window_presents = self.window_presents.saturating_add(1);
                                LAST_WINDOW_W.store(w as u64, Ordering::Relaxed);
                                LAST_WINDOW_H.store(h as u64, Ordering::Relaxed);
                                LAST_WINDOW_PRESENTS.fetch_add(1, Ordering::Relaxed);
                                copied = true;
                            }
                        }
                        if !copied && let Some(id) = self.surface {
                            crate::live_window::rejected(id);
                        }
                        if copied {
                            unsafe { wr_u64(v, SAVE_RAX, 0) };
                        } else {
                            self.window_rejected = self.window_rejected.saturating_add(1);
                            unsafe { wr_u64(v, SAVE_RAX, u64::MAX) };
                        }
                        unsafe { wr_u64(v, SAVE_RIP, next_pc) };
                    }
                    HC_SHUTDOWN => {
                        self.shutdown = Some(self.regs.rbx);
                        unsafe { wr_u64(v, SAVE_RIP, next_pc) };
                        return StepOutcome::Exit;
                    }
                    _ => return StepOutcome::Exit,
                }
            }
            VMEXIT_NPF => {
                if let Some(npt) = self.dynamic_npt.as_mut()
                    && self
                        .mem
                        .layout()
                        .gpa_to_offset(self.exit_info2, 1)
                        .is_some()
                {
                    if (self.exit_info1 & 0x03) == 0x03
                        && npt.is_cow_gpa(self.exit_info2)
                        && matches!(
                            npt.fault_cow_write_with(
                                self.exit_info2,
                                || sparse_vm_id.and_then(mem::alloc_sparse_guest_frame),
                                || {
                                    unsafe { wr_u8(v, VMCB_TLB_CONTROL, 1) };
                                    self.vmcb_clean &= !VMCB_CLEAN_NP;
                                },
                            ),
                            Ok(true)
                        )
                    {
                        return StepOutcome::Continue;
                    }
                    if matches!(
                        npt.fault_demand_ram_with(self.exit_info2, || {
                            sparse_vm_id.and_then(mem::alloc_sparse_guest_frame)
                        }),
                        Ok(true)
                    ) {
                        return StepOutcome::Continue;
                    }
                }
                let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                let rip = unsafe { rd_u64(v, SAVE_RIP) };
                let mut rax = unsafe { rd_u64(v, SAVE_RAX) };
                let pci_handled = if let (Some(pci), Some(npt)) =
                    (self.pci_rt.as_mut(), self.dynamic_npt.as_mut())
                    && pci.handles_mmio(self.exit_info2)
                {
                    let vmcb_clean = &mut self.vmcb_clean;
                    let mut pci_err = false;
                    let prev_syncs = pci.npt_sync_count();
                    let ilen = unsafe {
                        crate::svm_mmio::emulate_npf_access(
                            &self.mem,
                            cr3,
                            rip,
                            self.exit_info2,
                            &mut rax,
                            &mut self.regs,
                            |op| match op {
                                crate::svm_mmio::MmioOp::Read(addr, width) => {
                                    pci.handles_mmio(addr).then(|| pci.mmio_read(addr, width))
                                }
                                crate::svm_mmio::MmioOp::Write(addr, width, val) => {
                                    if !pci.handles_mmio(addr) {
                                        return None;
                                    }
                                    if pci
                                        .mmio_write(addr, width, val, npt, || {
                                            wr_u8(v, VMCB_TLB_CONTROL, 1);
                                            *vmcb_clean &= !VMCB_CLEAN_NP;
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
                    };
                    if self.gpu_service_ctrl && pci.npt_sync_count() != prev_syncs {
                        crate::gpu_bridge::update_service_bar1(pci.primary_bar1_mapping());
                    } else if self.direct_gpu && pci.npt_sync_count() != prev_syncs {
                        crate::gpu_bridge::update_direct_gpu_bar1(
                            pci.primary_bar1_mapping(),
                            !dedicated_ap,
                        );
                    }
                    if pci_err {
                        return StepOutcome::Exit;
                    }
                    ilen
                } else {
                    None
                };
                if let Some(ilen) = pci_handled {
                    self.mmio_exits = self.mmio_exits.saturating_add(1);
                    self.record_service_exit(dedicated_ap, ServiceExitStat::NpfPci);
                    unsafe {
                        wr_u64(v, SAVE_RAX, rax);
                        wr_u64(v, SAVE_RIP, rip.wrapping_add(ilen));
                    }
                    if !unsafe { self.deliver_due_pit() } {
                        let _ = unsafe { self.inject_gpu_msi() };
                    }
                } else {
                    let track_gpu_rpc = !dedicated_ap
                        && self.cooperative
                        && !crate::gpu_bridge::is_service_dedicated_ap()
                        && (self.gpu_service_ctrl || self.venus_grant.is_some())
                        && crate::svm_mmio::MmioBus::is_gpu_ctrl_mmio(self.exit_info2);
                    let prev_service_tx_epoch = if track_gpu_rpc && !self.gpu_service_ctrl {
                        crate::gpu_bridge::service_tx_epoch()
                    } else {
                        0
                    };
                    let prev_guest_reply_epoch = if track_gpu_rpc && self.gpu_service_ctrl {
                        crate::gpu_bridge::guest_reply_epoch()
                    } else {
                        0
                    };
                    if let Some(ilen) = {
                        let dyn_npt = &mut self.dynamic_npt;
                        let vmcb_clean = &mut self.vmcb_clean;
                        let mut ensure_ram = |gpa: u64, len: usize| {
                            let _ = dyn_npt.as_mut().map(|npt| {
                                npt.ensure_ram_range_writable_with(
                                    gpa,
                                    len,
                                    || sparse_vm_id.and_then(mem::alloc_sparse_guest_frame),
                                    || {
                                        unsafe { wr_u8(v, VMCB_TLB_CONTROL, 1) };
                                        *vmcb_clean &= !VMCB_CLEAN_NP;
                                    },
                                )
                            });
                            // This guest cannot wait. Without memory its request fails.
                            true
                        };
                        unsafe {
                            crate::svm_mmio::emulate_npf_with_ram(
                                &mut self.mmio_bus,
                                &self.mem,
                                cr3,
                                rip,
                                self.exit_info2,
                                &mut rax,
                                &mut self.regs,
                                &mut ensure_ram,
                            )
                        }
                    } {
                        self.mmio_exits = self.mmio_exits.saturating_add(1);
                        self.record_service_exit(dedicated_ap, ServiceExitStat::NpfMmio);
                        unsafe {
                            wr_u64(v, SAVE_RAX, rax);
                            wr_u64(v, SAVE_RIP, rip.wrapping_add(ilen));
                        }
                        if let Some(pump) = self.local_venus_pump.as_deref_mut()
                            && let Some(bridge) = self.mmio_bus.local_venus_bridge_mut()
                        {
                            pump(bridge);
                        }
                        if let Some(npt) = self.dynamic_npt.as_mut()
                            && self.mmio_bus.venus_grant().is_some()
                        {
                            let vmcb_clean = &mut self.vmcb_clean;
                            let _ = unsafe {
                                self.mmio_bus.pump_venus_completions(
                                    npt,
                                    || {
                                        wr_u8(v, VMCB_TLB_CONTROL, 1);
                                        *vmcb_clean &= !VMCB_CLEAN_NP;
                                    },
                                    || sparse_vm_id.and_then(mem::alloc_sparse_guest_frame),
                                    &self.mem,
                                )
                            };
                        }
                        if let Some(npt) = self.dynamic_npt.as_mut()
                            && self.mmio_bus.has_balloon_reclaims()
                        {
                            let vmcb_clean = &mut self.vmcb_clean;
                            for chunk_gpa in self.mmio_bus.drain_balloon_reclaims() {
                                if let Some(hpa) = npt.reclaim_demand_chunk(chunk_gpa, || unsafe {
                                    wr_u8(v, VMCB_TLB_CONTROL, 1);
                                    *vmcb_clean &= !VMCB_CLEAN_NP;
                                }) && let Some(vm_id) = sparse_vm_id
                                {
                                    mem::free_sparse_guest_frame(vm_id, hpa);
                                }
                            }
                        }
                        if self.mmio_bus.has_gpu_ctrl() {
                            let dyn_npt = &mut self.dynamic_npt;
                            let mut ensure_ram = |gpa: u64, len: usize| {
                                dyn_npt.as_mut().is_none_or(|npt| {
                                    npt.ensure_ram_range_mapped_with(gpa, len, || {
                                        sparse_vm_id.and_then(mem::alloc_sparse_guest_frame)
                                    })
                                    .is_ok()
                                })
                            };
                            let _ = unsafe {
                                self.mmio_bus
                                    .pump_gpu_ctrl_with_ram(&self.mem, &mut ensure_ram)
                            };
                        }
                        if !unsafe { self.deliver_due_pit() }
                            && unsafe { (rd_u64(v, VMCB_INT_SHADOW) & 1) == 0 }
                            && let Some(irq) = pending_device_irq(
                                &self.mmio_bus,
                                self.pic_imr,
                                &mut self.next_device_irq,
                            )
                        {
                            let _ = unsafe { self.inject_pic_irq(irq) };
                        }
                        if track_gpu_rpc {
                            if !self.gpu_service_ctrl {
                                if crate::gpu_bridge::service_tx_epoch() != prev_service_tx_epoch {
                                    self.yield_reason = YieldReason::RpcHandoff;
                                }
                            } else if crate::gpu_bridge::guest_reply_epoch()
                                != prev_guest_reply_epoch
                                && !crate::gpu_bridge::has_service_tx()
                            {
                                self.yield_reason = YieldReason::RpcHandoff;
                            }
                        }
                    } else {
                        return StepOutcome::Exit;
                    }
                }
            }
            VMEXIT_HLT => {
                self.record_service_exit(dedicated_ap, ServiceExitStat::Hlt);
                let nrip = unsafe { rd_u64(v, VMCB_NEXT_RIP) };
                let next_pc = if nrip != 0 {
                    nrip
                } else {
                    unsafe { rd_u64(v, SAVE_RIP) + 1 }
                };
                if self.gpu_service_ctrl
                    && (crate::gpu_bridge::is_service_stopping()
                        || ap_stop.is_some_and(|s| s.load(Ordering::Acquire)))
                {
                    return StepOutcome::Exit;
                }
                if self.mmio_bus.has_gpu_ctrl() {
                    let dyn_npt = &mut self.dynamic_npt;
                    let mut ensure_ram = |gpa: u64, len: usize| {
                        dyn_npt.as_mut().is_none_or(|npt| {
                            npt.ensure_ram_range_mapped_with(gpa, len, || {
                                sparse_vm_id.and_then(mem::alloc_sparse_guest_frame)
                            })
                            .is_ok()
                        })
                    };
                    let _ = unsafe {
                        self.mmio_bus
                            .pump_gpu_ctrl_with_ram(&self.mem, &mut ensure_ram)
                    };
                }
                if unsafe {
                    (rd_u64(v, SAVE_RFLAGS) & (1 << 9)) != 0
                        && (rd_u64(v, VMCB_EVENTINJ) & (1 << 31)) == 0
                } {
                    // HLT retires any STI interrupt shadow before interrupt priority selection.
                    unsafe { wr_u64(v, VMCB_INT_SHADOW, rd_u64(v, VMCB_INT_SHADOW) & !1) };
                }
                if unsafe { self.deliver_due_pit() || self.inject_gpu_msi() } {
                    unsafe {
                        wr_u64(v, VMCB_INT_SHADOW, rd_u64(v, VMCB_INT_SHADOW) & !1);
                        wr_u64(v, SAVE_RIP, next_pc);
                    }
                    self.intr_exits = self.intr_exits.saturating_add(1);
                } else {
                    let dev_irq =
                        pending_device_irq(&self.mmio_bus, self.pic_imr, &mut self.next_device_irq);
                    if dev_irq.is_none() && self.pit.configured() {
                        if unsafe { rd_u64(v, SAVE_RFLAGS) & (1 << 9) == 0 } {
                            return StepOutcome::Exit;
                        }
                        // HLT retires now. Re-enter only after an actual
                        // device interrupt or the programmed PIT deadline.
                        unsafe {
                            wr_u64(v, VMCB_INT_SHADOW, rd_u64(v, VMCB_INT_SHADOW) & !1);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        self.halted = true;
                        if !dedicated_ap {
                            self.yield_reason = YieldReason::Idle;
                        }
                        return StepOutcome::Continue;
                    }
                    let irq = dev_irq.unwrap_or(0);
                    if !dedicated_ap
                        && (self.gpu_service_ctrl || self.venus_grant.is_some())
                        && self.cooperative
                        && dev_irq.is_none()
                    {
                        self.yield_reason = YieldReason::Idle;
                    }
                    if unsafe { self.inject_pic_irq(irq) } {
                        unsafe {
                            wr_u64(v, VMCB_INT_SHADOW, rd_u64(v, VMCB_INT_SHADOW) & !1);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                        self.intr_exits = self.intr_exits.saturating_add(1);
                    } else {
                        return StepOutcome::Exit;
                    }
                }
            }
            _ => return StepOutcome::Exit,
        }
        StepOutcome::Continue
    }

    pub(super) unsafe fn run_dedicated_ap(&mut self, ap_stop: &AtomicBool) {
        unsafe {
            crate::svm_smp::clear_smp_service_stats_flag();
            SERVICE_EXIT_STATS.reset();
            crate::gpu_bridge::reset_service_ipi_skipped();
            let orig_efer = rdmsr(MSR_EFER);
            let orig_hsave = rdmsr(MSR_VM_HSAVE_PA);
            wrmsr(MSR_EFER, orig_efer | EFER_SVME);
            wrmsr(MSR_VM_HSAVE_PA, self.pages.hsave_pa);
            crate::power::sync_current_core_policy(&mut self.policy_epoch);
            self.slice_start = core::arch::x86_64::_rdtsc();
            while matches!(
                self.run_one_exit(true, Some(ap_stop)),
                StepOutcome::Continue
            ) {}
            self.flush_service_exits();
            wrmsr(MSR_VM_HSAVE_PA, orig_hsave);
            wrmsr(MSR_EFER, orig_efer);
        }
    }
}

pub(super) extern "C" fn ap_svm_entry(ctx: *mut ()) {
    unsafe {
        // Reload CR3 so this AP's TLB sees all UC MMIO/ECAM page-table mappings
        // installed on BSP before spawning the dedicated GPU-service VM.
        let cr3: u64;
        asm!("mov {}, cr3", out(reg) cr3, options(nomem, nostack, preserves_flags));
        asm!("mov cr3, {}", in(reg) cr3, options(nomem, nostack, preserves_flags));
        let state = &mut *(ctx as *mut VmExecState<'static>);
        state.run_dedicated_ap(&AP_GPU_STOP);
    }
}
