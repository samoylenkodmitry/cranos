use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::vtx_ept::{EptDirtySummary, GuestMode, VmxCapabilities};
use cranos_runtime::vtx_mmio::VtxIrqInjector;

use crate::vtx::ept::{EptTable, GuestRamBacking};
use crate::vtx::vmx_ops::{
    AlignedPage4K, DescriptorTableReg, InvvpidKind, VmxRegion, VtxGuestRegs, invvpid, load_gdtr,
    load_idtr, release_vpid_after_invvpid, vmclear, vmxoff, write_cr0, write_cr4,
};

/// Owned Ring-0 Intel VT-x vCPU backed by dedicated `VMXON` (or borrowed `VmxRootGuard`),
/// `VMCS`, 4-level `EptTable`, distinct non-zero `VPID`, and guest RAM with guaranteed RAII
/// teardown (`invvpid` -> `vmclear` -> optional `vmxoff` -> restore `GDTR`/`IDTR`/`CR4.VMXE`/`CR0`).
pub struct VtxVcpu {
    pub(in crate::vtx) caps: VmxCapabilities,
    pub(in crate::vtx) vmxon_region: Option<VmxRegion>,
    pub(in crate::vtx) vmcs_region: VmxRegion,
    pub(in crate::vtx) ept: EptTable,
    pub(in crate::vtx) _guest_ram: GuestRamBacking,
    pub(in crate::vtx) cow_pages: Vec<Box<AlignedPage4K>>,
    pub(in crate::vtx) regs: VtxGuestRegs,
    pub(in crate::vtx) irq_injector: VtxIrqInjector,
    pub(in crate::vtx) base_proc_based: u32,
    pub(in crate::vtx) cur_proc_based: u32,
    pub(in crate::vtx) preempt_ticks: u64,
    pub(in crate::vtx) vpid: u16,
    pub(in crate::vtx) guest_mode: GuestMode,
    pub(in crate::vtx) launched: bool,
    pub(in crate::vtx) vmx_active: bool,
    pub(in crate::vtx) pooled_vmx: bool,
    pub(in crate::vtx) vmcs_loaded: bool,
    pub(in crate::vtx) cr_modified: bool,
    pub(in crate::vtx) saved_cr0: u64,
    pub(in crate::vtx) saved_cr4: u64,
    pub(in crate::vtx) saved_gdtr: DescriptorTableReg,
    pub(in crate::vtx) saved_idtr: DescriptorTableReg,
}

/// Summary produced by executing a 64-bit Linux `bzImage` guest inside [`VtxVcpu`].
#[derive(Clone, Debug)]
pub struct VtxLinuxBootReport {
    pub supported: bool,
    pub ok: bool,
    pub path: String,
    pub vpid: u16,
    pub ept_ad_enabled: bool,
    pub dirty_4k_pages: usize,
    pub dirty_2m_pages: usize,
    pub dirty_bytes: u64,
    pub exits: u32,
    pub intr_exits: u32,
    pub cpuid_exits: u32,
    pub io_exits: u32,
    pub msr_exits: u32,
    pub initrd_bytes: usize,
    pub virtio_requests_ok: u64,
    pub virtio_blk_detected: bool,
    pub userspace_reached: bool,
    pub halted: bool,
    pub serial: String,
    pub vm_error: Option<u32>,
    pub error: Option<String>,
    pub arena_bytes_after: usize,
}

impl VtxVcpu {
    /// Assigned non-zero `VPID` for this vCPU (`0` when VPID is unavailable).
    #[allow(dead_code)]
    pub fn vpid(&self) -> u16 {
        self.vpid
    }

    /// Mutable access to this vCPU's owned 4-level [`EptTable`].
    #[allow(dead_code)]
    pub fn ept_mut(&mut self) -> &mut EptTable {
        &mut self.ept
    }

    /// Harvests dirty EPT pages for this vCPU and flushes EPT translations when requested.
    pub fn harvest_dirty_pages(&mut self, flush_invept: bool) -> Result<EptDirtySummary, String> {
        self.ept
            .harvest_dirty_pages(flush_invept && self.vmx_active)
    }
}

impl Drop for VtxVcpu {
    fn drop(&mut self) {
        if (self.vmx_active || self.pooled_vmx) && self.vpid != 0 {
            if self.caps.invvpid_single_context {
                let _ = unsafe { invvpid(InvvpidKind::SingleContext, self.vpid, 0) };
            } else if self.caps.invvpid_all_context {
                let _ = unsafe { invvpid(InvvpidKind::AllContext, 0, 0) };
            }
        }
        if self.vpid != 0 {
            release_vpid_after_invvpid(self.vpid);
            self.vpid = 0;
        }
        if self.vmcs_loaded {
            let _ = unsafe { vmclear(self.vmcs_region.phys_addr()) };
            self.vmcs_loaded = false;
        }
        if self.vmx_active {
            let _ = unsafe { vmxoff() };
            self.vmx_active = false;
        }
        if self.cr_modified {
            unsafe {
                load_gdtr(&self.saved_gdtr);
                load_idtr(&self.saved_idtr);
                write_cr4(self.saved_cr4);
                write_cr0(self.saved_cr0);
            }
            self.cr_modified = false;
        }
    }
}
