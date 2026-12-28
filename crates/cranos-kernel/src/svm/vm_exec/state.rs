use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use crate::mem;
use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest::{Budget, Exhausted, Window};
use cranos_runtime::guest_mem::GuestMemTable;

use super::super::hw::*;
use super::super::hypercalls::*;

pub(in crate::svm) enum PciPassthroughMode<'a> {
    BareMetal(&'a [crate::iommu::PciFuncInfo]),
    BareMetalWithReset(&'a [crate::iommu::PciFuncInfo]),
    Synthetic(Vec<cranos_runtime::pci_passthrough::PassthroughFuncSpec>),
}

pub(in crate::svm) type LocalVenusPump<'a> =
    dyn FnMut(&mut cranos_runtime::venus_bridge::VenusBridge) + Send + 'a;
pub(in crate::svm) type LocalVenusConfig<'a> = (
    cranos_runtime::gpu_service::ClientGrant,
    cranos_runtime::gpu_service::ShmWindow,
    &'a mut cranos_runtime::venus_bridge::VenusBridge,
    &'a mut LocalVenusPump<'a>,
);

pub(in crate::svm) struct GuestLaunch<'a> {
    pub(in crate::svm) mem_mib: usize,
    pub(in crate::svm) load_gpa: u64,
    pub(in crate::svm) entry_gpa: u64,
    pub(in crate::svm) initial_rdi: u64,
    pub(in crate::svm) initial_rsi: u64,
    pub(in crate::svm) initial_rsp: u64,
    pub(in crate::svm) linux_gdt: bool,
    pub(in crate::svm) image: &'a [u8],
    pub(in crate::svm) input_events: &'a [u64],
    pub(in crate::svm) blk_ro: crate::svm_mmio::BlkBacking<'a>,
    pub(in crate::svm) blk_rw: crate::svm_mmio::BlkBacking<'a>,
    pub(in crate::svm) console_rx: &'a [u8],
    pub(in crate::svm) max_exits: u32,
    pub(in crate::svm) deadline_ns: Option<u64>,
    pub(in crate::svm) gpu_iommu: Option<&'a crate::iommu::IommuInfo>,
    pub(in crate::svm) pci_passthrough: Option<PciPassthroughMode<'a>>,
    pub(in crate::svm) gpu_service_ctrl: bool,
    pub(in crate::svm) direct_gpu: bool,
    pub(in crate::svm) dedicated_ap: Option<(u32, crate::svm_mmio::GuestDiskFile)>,
    pub(in crate::svm) smp_vcpus: Option<(
        crate::svm_smp::SmpVcpuReservation,
        Option<crate::svm_mmio::GuestDiskFile>,
    )>,
    pub(in crate::svm) venus_lease: Option<crate::gpu_bridge::VenusClientLease>,
    pub(in crate::svm) local_venus: Option<LocalVenusConfig<'a>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::svm) enum YieldReason {
    None,
    Idle,
    RpcHandoff,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::svm) enum StepOutcome {
    Continue,
    Yield,
    Exit,
}

pub(in crate::svm) struct DedicatedApGuard;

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

pub(in crate::svm) struct VmExecState<'a> {
    pub(in crate::svm) display_inner_guard: Option<DisplayBar1InnerGuard>,
    pub(in crate::svm) pci_rt: Option<crate::pci_passthrough::GpuPassthroughRuntime>,
    pub(in crate::svm) dynamic_npt: Option<crate::npt::NptTable>,
    pub(in crate::svm) mmio_bus: crate::svm_mmio::MmioBus<'a>,
    pub(in crate::svm) local_venus_pump: Option<&'a mut LocalVenusPump<'a>>,
    pub(in crate::svm) pages: &'static SvmProbePages,
    pub(in crate::svm) mem: Arc<GuestMemTable>,
    pub(in crate::svm) sparse_vm_id: Option<SparseVmId>,
    pub(in crate::svm) window: Option<Window>,
    pub(in crate::svm) surface: Option<cranos_runtime::surface::Binding>,
    pub(in crate::svm) gpu_service_ctrl: bool,
    pub(in crate::svm) direct_gpu: bool,
    pub(in crate::svm) venus_grant: Option<crate::gpu_bridge::VenusGuestInfo>,
    pub(in crate::svm) cooperative: bool,
    pub(in crate::svm) timed: bool,
    pub(in crate::svm) input_events: &'a [u64],
    pub(in crate::svm) regs: GuestRegs,
    pub(in crate::svm) host_fx: XsaveState,
    pub(in crate::svm) guest_fx: XsaveState,
    pub(in crate::svm) host_xsave: Option<HostXsaveCaps>,
    pub(in crate::svm) guest_xcr0: u64,
    pub(in crate::svm) serial_out: Vec<u8>,
    pub(in crate::svm) uart: Uart16550,
    pub(in crate::svm) apic_base: u64,
    pub(in crate::svm) pit: cranos_runtime::pit::Timer,
    pub(in crate::svm) halted: bool,
    pub(in crate::svm) last_tick: u64,
    pub(in crate::svm) pic_icw_step: u8,
    pub(in crate::svm) pic_has_icw4: bool,
    pub(in crate::svm) pic_vec_base: u8,
    pub(in crate::svm) pic_imr: u8,
    pub(in crate::svm) next_device_irq: usize,
    pub(in crate::svm) slice_cycles: u64,
    pub(in crate::svm) tick_cycles: u64,
    pub(in crate::svm) slice_start: u64,
    pub(in crate::svm) yield_reason: YieldReason,
    pub(in crate::svm) budget: Budget,
    pub(in crate::svm) policy_epoch: u64,
    pub(in crate::svm) vmcb_clean_supported: bool,
    pub(in crate::svm) vmcb_clean: u32,
    pub(in crate::svm) halt_poll: cranos_runtime::vlapic::HaltPollState,
    pub(in crate::svm) service_exits: [u64; SERVICE_EXIT_STAT_COUNT],
    pub(in crate::svm) service_exit_batch: u32,
    pub(in crate::svm) total_exits: u32,
    pub(in crate::svm) io_exits: u32,
    pub(in crate::svm) msr_exits: u32,
    pub(in crate::svm) cpuid_exits: u32,
    pub(in crate::svm) pause_exits: u32,
    pub(in crate::svm) intr_exits: u32,
    pub(in crate::svm) mmio_exits: u32,
    pub(in crate::svm) shutdown: Option<u64>,
    pub(in crate::svm) exhausted: Option<Exhausted>,
    pub(in crate::svm) window_presents: u32,
    pub(in crate::svm) last_nvenc_frames: u64,
    pub(in crate::svm) window_rejected: u32,
    pub(in crate::svm) window_w: u32,
    pub(in crate::svm) window_h: u32,
    pub(in crate::svm) window_rgba: Vec<u8>,
    pub(in crate::svm) window_staging: Vec<u8>,
    pub(in crate::svm) event_cursor: usize,
    pub(in crate::svm) exit_code: u64,
    pub(in crate::svm) exit_info1: u64,
    pub(in crate::svm) exit_info2: u64,
    pub(in crate::svm) snapshot_capture_name: Option<String>,
    pub(in crate::svm) snapshot_app_cfg: Option<crate::svm_smp::SmpSnapshotCaptureCfg>,
    pub(in crate::svm) captured_snapshot_us: u64,
}

impl VmExecState<'_> {
    pub(in crate::svm) fn ensure_gpa_writable(&mut self, gpa: u64, len: usize) {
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

    pub(in crate::svm) fn ensure_user_writable(&mut self, cr3: u64, gva: u64, len: usize) {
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
    pub(in crate::svm) fn record_service_exit(
        &mut self,
        dedicated_ap: bool,
        kind: ServiceExitStat,
    ) {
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
    pub(in crate::svm) fn flush_service_exits(&mut self) {
        SERVICE_EXIT_STATS.flush_from(&mut self.service_exits);
        self.service_exit_batch = 0;
    }

    pub(in crate::svm) unsafe fn inject_pic_irq(&mut self, irq: u8) -> bool {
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

    pub(in crate::svm) unsafe fn inject_gpu_msi(&mut self) -> bool {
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

    pub(in crate::svm) unsafe fn deliver_due_pit(&mut self) -> bool {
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
}
