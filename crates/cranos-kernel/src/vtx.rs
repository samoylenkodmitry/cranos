//! Ring-0 Intel VT-x (`VMX`) and Extended Page Table (`EPT`) hypervisor backend foundation.
//!
//! Provides:
//! - Fault-safe runtime CPU vendor and Intel VT-x/EPT capability probing (`GenuineIntel`
//!   CPUID VMX bit + `IA32_FEATURE_CONTROL` + `IA32_VMX_*` MSRs via `idt::safe_rdmsr_local`,
//!   never faulting with `#GP` on AMD or QEMU CPUs without VMX).
//! - Audited Ring-0 VMX instruction primitives (`vmxon`, `vmxoff`, `vmclear`, `vmptrld`,
//!   `vmread`, `vmwrite`, `invept`, `invvpid`) and RAII 4 KiB VMXON/VMCS region allocation.
//! - Owned 4-level physical Intel EPT page-table builder (`EptTable`) backed by CranOS's
//!   identity-mapped 4 KiB allocator with automatic RAII reclamation on [`Drop`].
//! - Unified hardware virtualization status JSON for `GET /vm/virt/status`.

use alloc::alloc::{Layout, alloc_zeroed};
use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use core::arch::asm;
use core::sync::atomic::{Ordering, fence};

use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::vtx_ept::{
    EPT_ADDR_MASK_2M, EPT_ADDR_MASK_4K, EptMemoryType, EptPageSize, EptPlan, EptSpan,
    MSR_IA32_FEATURE_CONTROL, MSR_IA32_VMX_BASIC, MSR_IA32_VMX_CR0_FIXED0,
    MSR_IA32_VMX_CR0_FIXED1, MSR_IA32_VMX_CR4_FIXED0, MSR_IA32_VMX_CR4_FIXED1,
    MSR_IA32_VMX_ENTRY_CTLS, MSR_IA32_VMX_EPT_VPID_CAP, MSR_IA32_VMX_EXIT_CTLS,
    MSR_IA32_VMX_PINBASED_CTLS, MSR_IA32_VMX_PROCBASED_CTLS, MSR_IA32_VMX_PROCBASED_CTLS2,
    MSR_IA32_VMX_TRUE_ENTRY_CTLS, MSR_IA32_VMX_TRUE_EXIT_CTLS, MSR_IA32_VMX_TRUE_PINBASED_CTLS,
    MSR_IA32_VMX_TRUE_PROCBASED_CTLS, PROC_ACTIVATE_SECONDARY_CONTROLS, PROC2_ENABLE_EPT,
    PROC2_ENABLE_VPID, VmcsField, VmxCapabilities, VmxControlMask, VmxMsrSnapshot,
    VtxSupportError, build_eptp, encode_ept_table_entry,
};

use crate::{idt, ring0, svm};

const MAX_EPT_TABLE_PAGES: usize = 4096;
const EPT_PS_2M: u64 = 1 << 7;
const EPT_PRESENT_MASK: u64 = 0x7;

/// Full runtime probe result for Intel VT-x / EPT on the active CPU.
#[derive(Clone, Debug)]
pub struct VtxProbe {
    pub vendor: [u8; 12],
    pub is_intel: bool,
    pub vmx_cpuid: bool,
    pub msr_read_faulted: bool,
    pub caps: Option<VmxCapabilities>,
    pub error: Option<VtxSupportError>,
}

impl VtxProbe {
    /// Returns `true` when this CPU satisfies every CranOS Intel VT-x/EPT requirement.
    pub fn is_ready(&self) -> bool {
        self.vmx_cpuid && !self.msr_read_faulted && self.caps.is_some() && self.error.is_none()
    }

    /// Returns a human-readable explanation when VT-x/EPT is unavailable.
    pub fn unavailable_reason(&self) -> Option<&'static str> {
        if self.is_ready() {
            return None;
        }
        if !self.is_intel {
            return Some("CPU vendor is not GenuineIntel");
        }
        if !self.vmx_cpuid {
            return Some("CPUID.01H:ECX.VMX[bit 5] is 0");
        }
        if self.msr_read_faulted {
            return Some("VMX capability MSR read trapped with #GP");
        }
        self.error.map(VtxSupportError::as_str)
    }

    /// Returns the 12-byte CPU vendor string.
    pub fn vendor_str(&self) -> &str {
        core::str::from_utf8(&self.vendor).unwrap_or("unknown")
    }
}

/// Probes CPUID and Intel VMX capability MSRs without risking `#GP` faults on non-Intel,
/// hypervisor, or VMX-disabled CPUs.
pub fn probe() -> VtxProbe {
    let (max_leaf, ebx, ecx, edx) = ring0::cpuid_read(0, 0);
    let mut vendor = [0u8; 12];
    vendor[0..4].copy_from_slice(&ebx.to_le_bytes());
    vendor[4..8].copy_from_slice(&edx.to_le_bytes());
    vendor[8..12].copy_from_slice(&ecx.to_le_bytes());
    let is_intel = &vendor == b"GenuineIntel";

    let vmx_cpuid = if is_intel && max_leaf >= 1 {
        let (_, _, leaf1_ecx, _) = ring0::cpuid_read(1, 0);
        (leaf1_ecx & (1 << 5)) != 0
    } else {
        false
    };

    if !vmx_cpuid {
        return VtxProbe {
            vendor,
            is_intel,
            vmx_cpuid: false,
            msr_read_faulted: false,
            caps: None,
            error: Some(VtxSupportError::NotSupported),
        };
    }

    let Some(msrs) = read_vmx_msrs_safe() else {
        return VtxProbe {
            vendor,
            is_intel,
            vmx_cpuid: true,
            msr_read_faulted: true,
            caps: None,
            error: Some(VtxSupportError::NotSupported),
        };
    };

    let caps = VmxCapabilities::decode(msrs);
    let error = caps.validate_for_cranos().err();
    VtxProbe {
        vendor,
        is_intel,
        vmx_cpuid: true,
        msr_read_faulted: false,
        caps: Some(caps),
        error,
    }
}

/// Returns `true` when the host CPU supports CranOS's Intel VT-x/EPT requirements.
#[allow(dead_code)]
pub fn is_supported() -> bool {
    probe().is_ready()
}

fn read_vmx_msrs_safe() -> Option<VmxMsrSnapshot> {
    let feature_control = idt::safe_rdmsr_local(MSR_IA32_FEATURE_CONTROL)?;
    let vmx_basic = idt::safe_rdmsr_local(MSR_IA32_VMX_BASIC)?;
    let use_true = ((vmx_basic >> 55) & 1) != 0;

    let pinbased_ctls = idt::safe_rdmsr_local(if use_true {
        MSR_IA32_VMX_TRUE_PINBASED_CTLS
    } else {
        MSR_IA32_VMX_PINBASED_CTLS
    })?;
    let procbased_ctls = idt::safe_rdmsr_local(if use_true {
        MSR_IA32_VMX_TRUE_PROCBASED_CTLS
    } else {
        MSR_IA32_VMX_PROCBASED_CTLS
    })?;
    let exit_ctls = idt::safe_rdmsr_local(if use_true {
        MSR_IA32_VMX_TRUE_EXIT_CTLS
    } else {
        MSR_IA32_VMX_EXIT_CTLS
    })?;
    let entry_ctls = idt::safe_rdmsr_local(if use_true {
        MSR_IA32_VMX_TRUE_ENTRY_CTLS
    } else {
        MSR_IA32_VMX_ENTRY_CTLS
    })?;

    // SDM Appendix A.3.3: IA32_VMX_PROCBASED_CTLS2 exists only when bit 63 of
    // IA32_VMX_PROCBASED_CTLS allows activating secondary controls.
    let has_secondary =
        VmxControlMask::from_msr(procbased_ctls).allows_one(PROC_ACTIVATE_SECONDARY_CONTROLS);
    let procbased_ctls2 = if has_secondary {
        idt::safe_rdmsr_local(MSR_IA32_VMX_PROCBASED_CTLS2)?
    } else {
        0
    };

    // SDM Appendix A.10: IA32_VMX_EPT_VPID_CAP exists only when EPT or VPID is supported.
    let proc2_mask = VmxControlMask::from_msr(procbased_ctls2);
    let ept_vpid_cap = if has_secondary
        && (proc2_mask.allows_one(PROC2_ENABLE_EPT) || proc2_mask.allows_one(PROC2_ENABLE_VPID))
    {
        idt::safe_rdmsr_local(MSR_IA32_VMX_EPT_VPID_CAP)?
    } else {
        0
    };

    let cr0_fixed0 = idt::safe_rdmsr_local(MSR_IA32_VMX_CR0_FIXED0)?;
    let cr0_fixed1 = idt::safe_rdmsr_local(MSR_IA32_VMX_CR0_FIXED1)?;
    let cr4_fixed0 = idt::safe_rdmsr_local(MSR_IA32_VMX_CR4_FIXED0)?;
    let cr4_fixed1 = idt::safe_rdmsr_local(MSR_IA32_VMX_CR4_FIXED1)?;

    Some(VmxMsrSnapshot {
        feature_control,
        vmx_basic,
        pinbased_ctls,
        procbased_ctls,
        procbased_ctls2,
        exit_ctls,
        entry_ctls,
        ept_vpid_cap,
        cr0_fixed0,
        cr0_fixed1,
        cr4_fixed0,
        cr4_fixed1,
    })
}

// ============================================================================
// Ring-0 VMX Instruction Primitives & RAII 4 KiB VMXON/VMCS Regions
// ============================================================================

/// Error returned by a Ring-0 VMX instruction (`CF=1` => `FailInvalid`, `ZF=1` => `FailValid`).
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VmxInstrError {
    /// `VMfailInvalid` (`CF=1`): no valid current VMCS or invalid VMXON/VMCS operand.
    FailInvalid,
    /// `VMfailValid` (`ZF=1`): current VMCS `VmInstructionError` code if readable.
    FailValid(Option<u32>),
    /// Caller supplied a misaligned or out-of-range physical address.
    InvalidPhysicalAddress,
}

/// `INVEPT` invalidation type (Intel SDM Vol. 3C Section 31.3).
#[allow(dead_code)]
#[repr(u64)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InveptKind {
    SingleContext = 1,
    AllContext = 2,
}

/// `INVVPID` invalidation type (Intel SDM Vol. 3C Section 31.3).
#[allow(dead_code)]
#[repr(u64)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InvvpidKind {
    IndividualAddress = 0,
    SingleContext = 1,
    AllContext = 2,
    SingleContextRetainGlobals = 3,
}

#[repr(C, align(4096))]
struct AlignedPage4K([u64; 512]);

fn alloc_zeroed_page_4k(kind: &str) -> Result<Box<AlignedPage4K>, String> {
    let layout = Layout::new::<AlignedPage4K>();
    let ptr = unsafe { alloc_zeroed(layout) as *mut AlignedPage4K };
    if ptr.is_null() {
        return Err(format!("out of memory allocating 4 KiB {kind} page"));
    }
    let pa = ptr as u64;
    if !pa.is_multiple_of(PAGE_4K) || (pa & !EPT_ADDR_MASK_4K) != 0 {
        let _ = unsafe { Box::from_raw(ptr) };
        return Err(format!(
            "{kind} allocation {pa:#x} is not a valid 4 KiB 52-bit physical frame"
        ));
    }
    Ok(unsafe { Box::from_raw(ptr) })
}

/// Owned 4 KiB-aligned page used for either a `VMXON` or `VMCS` hardware region.
///
/// The first 4 bytes are stamped with the CPU's 31-bit VMCS revision identifier from
/// `IA32_VMX_BASIC`. Callers must execute `vmxoff` / `vmclear` before dropping an active region.
#[allow(dead_code)]
pub struct VmxRegion {
    page: Box<AlignedPage4K>,
}

#[allow(dead_code)]
impl VmxRegion {
    /// Allocates and initializes a zeroed 4 KiB VMXON or VMCS region stamped with `revision_id`.
    pub fn new(revision_id: u32) -> Result<Self, String> {
        let mut page = alloc_zeroed_page_4k("VMX region")?;
        page.0[0] = (revision_id & 0x7FFF_FFFF) as u64;
        fence(Ordering::SeqCst);
        Ok(Self { page })
    }

    /// Identity-mapped 4 KiB-aligned physical address of this VMX region.
    pub fn phys_addr(&self) -> u64 {
        self.page.as_ref() as *const AlignedPage4K as u64
    }
}

#[allow(dead_code)]
#[inline]
fn validate_region_phys(phys: u64) -> Result<(), VmxInstrError> {
    if phys == 0 || !phys.is_multiple_of(PAGE_4K) || (phys & !EPT_ADDR_MASK_4K) != 0 {
        return Err(VmxInstrError::InvalidPhysicalAddress);
    }
    Ok(())
}

#[allow(dead_code)]
#[inline]
unsafe fn decode_vmx_flags(cf: u8, zf: u8, read_vm_err: bool) -> Result<(), VmxInstrError> {
    if cf != 0 {
        return Err(VmxInstrError::FailInvalid);
    }
    if zf != 0 {
        let code = if read_vm_err {
            unsafe { vmread_raw(VmcsField::VmInstructionError) }
                .ok()
                .map(|v| v as u32)
        } else {
            None
        };
        return Err(VmxInstrError::FailValid(code));
    }
    Ok(())
}

/// Enters VMX root operation on the calling logical CPU using the 4 KiB-aligned `region_phys`.
///
/// # Safety
/// Caller must have validated [`VmxCapabilities`], enabled `CR4.VMXE` with valid fixed CR0/CR4
/// bits, and stamped `region_phys` with `vmcs_revision_id`.
#[allow(dead_code)]
pub unsafe fn vmxon(region_phys: u64) -> Result<(), VmxInstrError> {
    validate_region_phys(region_phys)?;
    let pa = region_phys;
    let cf: u8;
    let zf: u8;
    unsafe {
        asm!(
            "vmxon qword ptr [{pa}]",
            "setc {cf}",
            "setz {zf}",
            pa = in(reg) &pa,
            cf = out(reg_byte) cf,
            zf = out(reg_byte) zf,
        );
        decode_vmx_flags(cf, zf, false)
    }
}

/// Leaves VMX root operation on the calling logical CPU.
///
/// # Safety
/// Caller must currently be in VMX root operation with no active un-cleared VMCS still needed.
#[allow(dead_code)]
pub unsafe fn vmxoff() -> Result<(), VmxInstrError> {
    let cf: u8;
    let zf: u8;
    unsafe {
        asm!(
            "vmxoff",
            "setc {cf}",
            "setz {zf}",
            cf = out(reg_byte) cf,
            zf = out(reg_byte) zf,
        );
        decode_vmx_flags(cf, zf, false)
    }
}

/// Flushes and marks the VMCS at `vmcs_phys` as clear and inactive.
///
/// # Safety
/// Calling logical CPU must be in VMX root operation and `vmcs_phys` must be a valid VMCS page.
#[allow(dead_code)]
pub unsafe fn vmclear(vmcs_phys: u64) -> Result<(), VmxInstrError> {
    validate_region_phys(vmcs_phys)?;
    let pa = vmcs_phys;
    let cf: u8;
    let zf: u8;
    unsafe {
        asm!(
            "vmclear qword ptr [{pa}]",
            "setc {cf}",
            "setz {zf}",
            pa = in(reg) &pa,
            cf = out(reg_byte) cf,
            zf = out(reg_byte) zf,
        );
        decode_vmx_flags(cf, zf, true)
    }
}

/// Loads the VMCS at `vmcs_phys` as the current active VMCS on this logical CPU.
///
/// # Safety
/// Calling logical CPU must be in VMX root operation and `vmcs_phys` must be a valid VMCS page.
#[allow(dead_code)]
pub unsafe fn vmptrld(vmcs_phys: u64) -> Result<(), VmxInstrError> {
    validate_region_phys(vmcs_phys)?;
    let pa = vmcs_phys;
    let cf: u8;
    let zf: u8;
    unsafe {
        asm!(
            "vmptrld qword ptr [{pa}]",
            "setc {cf}",
            "setz {zf}",
            pa = in(reg) &pa,
            cf = out(reg_byte) cf,
            zf = out(reg_byte) zf,
        );
        decode_vmx_flags(cf, zf, true)
    }
}

#[allow(dead_code)]
unsafe fn vmread_raw(field: VmcsField) -> Result<u64, VmxInstrError> {
    let mut val: u64 = 0;
    let cf: u8;
    let zf: u8;
    unsafe {
        asm!(
            "vmread {val}, {field}",
            "setc {cf}",
            "setz {zf}",
            val = inout(reg) val,
            field = in(reg) field.encoding(),
            cf = out(reg_byte) cf,
            zf = out(reg_byte) zf,
        );
        decode_vmx_flags(cf, zf, false)?;
    }
    Ok(val)
}

/// Reads `field` from the currently active VMCS.
///
/// # Safety
/// Calling logical CPU must be in VMX root operation with a valid current VMCS.
#[allow(dead_code)]
pub unsafe fn vmread(field: VmcsField) -> Result<u64, VmxInstrError> {
    let mut val: u64 = 0;
    let cf: u8;
    let zf: u8;
    let read_err = field != VmcsField::VmInstructionError;
    unsafe {
        asm!(
            "vmread {val}, {field}",
            "setc {cf}",
            "setz {zf}",
            val = inout(reg) val,
            field = in(reg) field.encoding(),
            cf = out(reg_byte) cf,
            zf = out(reg_byte) zf,
        );
        decode_vmx_flags(cf, zf, read_err)?;
    }
    Ok(val)
}

/// Writes `value` into `field` of the currently active VMCS.
///
/// # Safety
/// Calling logical CPU must be in VMX root operation with a valid current VMCS.
#[allow(dead_code)]
pub unsafe fn vmwrite(field: VmcsField, value: u64) -> Result<(), VmxInstrError> {
    let cf: u8;
    let zf: u8;
    unsafe {
        asm!(
            "vmwrite {field}, {val}",
            "setc {cf}",
            "setz {zf}",
            field = in(reg) field.encoding(),
            val = in(reg) value,
            cf = out(reg_byte) cf,
            zf = out(reg_byte) zf,
        );
        decode_vmx_flags(cf, zf, true)
    }
}

/// Invalidates EPT-derived guest-physical translations for `eptp` (or all contexts).
///
/// # Safety
/// Calling logical CPU must be in VMX root operation and support the requested [`InveptKind`].
#[allow(dead_code)]
pub unsafe fn invept(kind: InveptKind, eptp: u64) -> Result<(), VmxInstrError> {
    let desc = [eptp, 0u64];
    let cf: u8;
    let zf: u8;
    unsafe {
        asm!(
            "invept {kind}, [{desc}]",
            "setc {cf}",
            "setz {zf}",
            kind = in(reg) (kind as u64),
            desc = in(reg) desc.as_ptr(),
            cf = out(reg_byte) cf,
            zf = out(reg_byte) zf,
        );
        decode_vmx_flags(cf, zf, true)
    }
}

/// Invalidates VPID-tagged linear translations.
///
/// # Safety
/// Calling logical CPU must be in VMX root operation and support the requested [`InvvpidKind`].
#[allow(dead_code)]
pub unsafe fn invvpid(
    kind: InvvpidKind,
    vpid: u16,
    linear_addr: u64,
) -> Result<(), VmxInstrError> {
    let desc = [vpid as u64, linear_addr];
    let cf: u8;
    let zf: u8;
    unsafe {
        asm!(
            "invvpid {kind}, [{desc}]",
            "setc {cf}",
            "setz {zf}",
            kind = in(reg) (kind as u64),
            desc = in(reg) desc.as_ptr(),
            cf = out(reg_byte) cf,
            zf = out(reg_byte) zf,
        );
        decode_vmx_flags(cf, zf, true)
    }
}

// ============================================================================
// Owned 4-Level Intel EPT Page Table with RAII Teardown
// ============================================================================

/// Owned 4-level Intel EPT paging hierarchy supporting mixed 2 MiB and 4 KiB leaf mappings.
///
/// Every dynamically allocated PML4/PDPT/PD/PT 4 KiB page is owned by this struct and
/// automatically freed when dropped (after the caller exits VMX / invalidates EPT).
#[allow(dead_code)]
pub struct EptTable {
    pml4: Box<AlignedPage4K>,
    pages: BTreeMap<u64, Box<AlignedPage4K>>,
    eptp: u64,
    allow_2m: bool,
    allow_execute_only: bool,
}

#[allow(dead_code)]
impl EptTable {
    /// Allocates an empty 4-level Intel EPT root table configured from validated hardware `caps`.
    pub fn new(caps: &VmxCapabilities) -> Result<Self, String> {
        if !caps.ept_supported || !caps.ept_4level_walk || !caps.ept_wb {
            return Err(String::from(
                "CPU lacks mandatory 4-level Write-Back Intel EPT support",
            ));
        }
        let pml4 = alloc_zeroed_page_4k("EPT PML4")?;
        let root_pa = pml4.as_ref() as *const AlignedPage4K as u64;
        let eptp = build_eptp(root_pa, EptMemoryType::WriteBack, caps.ept_ad_flags)
            .map_err(|err| format!("failed to build EPTP for {root_pa:#x}: {err:?}"))?;
        Ok(Self {
            pml4,
            pages: BTreeMap::new(),
            eptp,
            allow_2m: caps.ept_2m_pages,
            allow_execute_only: caps.ept_execute_only,
        })
    }

    /// Allocates and populates a 4-level Intel EPT hierarchy from a validated [`EptPlan`].
    pub fn from_plan(caps: &VmxCapabilities, plan: &EptPlan) -> Result<Self, String> {
        let mut table = Self::new(caps)?;
        for &span in plan.spans() {
            table.map_span(span)?;
        }
        fence(Ordering::SeqCst);
        Ok(table)
    }

    /// Physical address of the 4 KiB-aligned EPT PML4 root page.
    pub fn root_pa(&self) -> u64 {
        self.pml4.as_ref() as *const AlignedPage4K as u64
    }

    /// Ready-to-program 64-bit `EPTP` value for `VmcsField::EptPointer`.
    pub fn eptp(&self) -> u64 {
        self.eptp
    }

    /// Total number of owned 4 KiB EPT paging-structure pages (including PML4).
    pub fn table_page_count(&self) -> usize {
        1 + self.pages.len()
    }

    /// Installs every leaf entry described by `span` into this 4-level EPT hierarchy.
    pub fn map_span(&mut self, span: EptSpan) -> Result<(), String> {
        if span.page_count == 0 {
            return Err(String::from("cannot map zero-length EPT span"));
        }
        span.permissions
            .validate(self.allow_execute_only)
            .map_err(|err| format!("invalid EPT permissions: {err:?}"))?;
        if matches!(span.page_size, EptPageSize::Page2M) && !self.allow_2m {
            return Err(String::from("2 MiB EPT huge pages are unsupported on this CPU"));
        }
        for idx in 0..span.page_count {
            let gpa = span.guest_gpa + idx * span.page_size.bytes();
            let entry = span
                .leaf_entry(idx)
                .ok_or_else(|| format!("invalid EPT leaf at GPA {gpa:#x}"))?;
            match span.page_size {
                EptPageSize::Page2M => self.install_2m_leaf(gpa, entry)?,
                EptPageSize::Page4K => self.install_4k_leaf(gpa, entry)?,
            }
        }
        fence(Ordering::SeqCst);
        Ok(())
    }

    /// Unmaps a single 4 KiB guest physical page, splitting an enclosing 2 MiB leaf if needed.
    /// Returns `true` if a present mapping was cleared.
    pub fn unmap_4k(&mut self, gpa: u64) -> Result<bool, String> {
        if !gpa.is_multiple_of(PAGE_4K) {
            return Err(format!("EPT unmap GPA {gpa:#x} is not 4 KiB aligned"));
        }
        let Some((pd_pa, pd_idx)) = self.find_pd_slot(gpa) else {
            return Ok(false);
        };
        let pde = self.read_entry(pd_pa, pd_idx);
        if (pde & EPT_PRESENT_MASK) == 0 {
            return Ok(false);
        }
        let pt_pa = if (pde & EPT_PS_2M) != 0 {
            self.split_2m_leaf(pd_pa, pd_idx, pde)?
        } else {
            pde & EPT_ADDR_MASK_4K
        };
        let pt_idx = ((gpa >> 12) & 0x1FF) as usize;
        let prev = self.read_entry(pt_pa, pt_idx);
        if (prev & EPT_PRESENT_MASK) == 0 {
            return Ok(false);
        }
        self.write_entry(pt_pa, pt_idx, 0);
        fence(Ordering::SeqCst);
        Ok(true)
    }

    /// Walks the 4-level EPT tables for `gpa`, returning the raw leaf entry and page size.
    pub fn lookup_leaf(&self, gpa: u64) -> Option<(u64, EptPageSize)> {
        let (pd_pa, pd_idx) = self.find_pd_slot(gpa)?;
        let pde = self.read_entry(pd_pa, pd_idx);
        if (pde & EPT_PRESENT_MASK) == 0 {
            return None;
        }
        if (pde & EPT_PS_2M) != 0 {
            return Some((pde, EptPageSize::Page2M));
        }
        let pt_pa = pde & EPT_ADDR_MASK_4K;
        let pt_idx = ((gpa >> 12) & 0x1FF) as usize;
        let pte = self.read_entry(pt_pa, pt_idx);
        if (pte & EPT_PRESENT_MASK) == 0 {
            return None;
        }
        Some((pte, EptPageSize::Page4K))
    }

    fn alloc_child_table(&mut self) -> Result<u64, String> {
        if self.table_page_count() >= MAX_EPT_TABLE_PAGES {
            return Err(format!(
                "EPT table page budget exhausted ({MAX_EPT_TABLE_PAGES} pages)"
            ));
        }
        let page = alloc_zeroed_page_4k("EPT child table")?;
        let pa = page.as_ref() as *const AlignedPage4K as u64;
        self.pages.insert(pa, page);
        Ok(pa)
    }

    fn read_entry(&self, table_pa: u64, idx: usize) -> u64 {
        if table_pa == self.root_pa() {
            self.pml4.0[idx]
        } else {
            self.pages.get(&table_pa).map_or(0, |p| p.0[idx])
        }
    }

    fn write_entry(&mut self, table_pa: u64, idx: usize, val: u64) {
        if table_pa == self.root_pa() {
            self.pml4.0[idx] = val;
        } else if let Some(page) = self.pages.get_mut(&table_pa) {
            page.0[idx] = val;
        }
    }

    fn find_pd_slot(&self, gpa: u64) -> Option<(u64, usize)> {
        let pml4_idx = ((gpa >> 39) & 0x1FF) as usize;
        let pml4e = self.pml4.0[pml4_idx];
        if (pml4e & EPT_PRESENT_MASK) == 0 {
            return None;
        }
        let pdpt_pa = pml4e & EPT_ADDR_MASK_4K;
        let pdpt_idx = ((gpa >> 30) & 0x1FF) as usize;
        let pdpte = self.read_entry(pdpt_pa, pdpt_idx);
        if (pdpte & EPT_PRESENT_MASK) == 0 {
            return None;
        }
        let pd_pa = pdpte & EPT_ADDR_MASK_4K;
        let pd_idx = ((gpa >> 21) & 0x1FF) as usize;
        Some((pd_pa, pd_idx))
    }

    fn ensure_pd_slot(&mut self, gpa: u64) -> Result<(u64, usize), String> {
        let pml4_idx = ((gpa >> 39) & 0x1FF) as usize;
        let pdpt_pa = {
            let pml4e = self.pml4.0[pml4_idx];
            if (pml4e & EPT_PRESENT_MASK) != 0 {
                pml4e & EPT_ADDR_MASK_4K
            } else {
                let pa = self.alloc_child_table()?;
                let entry = encode_ept_table_entry(pa)
                    .map_err(|err| format!("invalid EPT PDPT PA {pa:#x}: {err:?}"))?;
                self.pml4.0[pml4_idx] = entry;
                pa
            }
        };

        let pdpt_idx = ((gpa >> 30) & 0x1FF) as usize;
        let pd_pa = {
            let pdpte = self.read_entry(pdpt_pa, pdpt_idx);
            if (pdpte & EPT_PRESENT_MASK) != 0 {
                pdpte & EPT_ADDR_MASK_4K
            } else {
                let pa = self.alloc_child_table()?;
                let entry = encode_ept_table_entry(pa)
                    .map_err(|err| format!("invalid EPT PD PA {pa:#x}: {err:?}"))?;
                self.write_entry(pdpt_pa, pdpt_idx, entry);
                pa
            }
        };

        let pd_idx = ((gpa >> 21) & 0x1FF) as usize;
        Ok((pd_pa, pd_idx))
    }

    fn split_2m_leaf(&mut self, pd_pa: u64, pd_idx: usize, leaf_2m: u64) -> Result<u64, String> {
        let base_hpa = leaf_2m & EPT_ADDR_MASK_2M;
        // Preserve R/W/X (2:0), memory type (5:3), ignore-PAT (6), and A/D (9:8); clear PS (7).
        let low_attrs = leaf_2m & (EPT_PRESENT_MASK | (0x7 << 3) | (1 << 6) | (0x3 << 8));
        let pt_pa = self.alloc_child_table()?;
        if let Some(pt_page) = self.pages.get_mut(&pt_pa) {
            for i in 0..512usize {
                let hpa = base_hpa + (i as u64) * PAGE_4K;
                pt_page.0[i] = (hpa & EPT_ADDR_MASK_4K) | low_attrs;
            }
        }
        let pd_entry = encode_ept_table_entry(pt_pa)
            .map_err(|err| format!("invalid split EPT PT PA {pt_pa:#x}: {err:?}"))?;
        self.write_entry(pd_pa, pd_idx, pd_entry);
        Ok(pt_pa)
    }

    fn install_2m_leaf(&mut self, gpa: u64, entry: u64) -> Result<(), String> {
        if !gpa.is_multiple_of(PAGE_2M) {
            return Err(format!("2 MiB EPT GPA {gpa:#x} is not aligned"));
        }
        let (pd_pa, pd_idx) = self.ensure_pd_slot(gpa)?;
        let prev = self.read_entry(pd_pa, pd_idx);
        if (prev & EPT_PRESENT_MASK) != 0 && (prev & EPT_PS_2M) == 0 {
            let old_pt_pa = prev & EPT_ADDR_MASK_4K;
            self.write_entry(pd_pa, pd_idx, entry);
            self.pages.remove(&old_pt_pa);
        } else {
            self.write_entry(pd_pa, pd_idx, entry);
        }
        Ok(())
    }

    fn install_4k_leaf(&mut self, gpa: u64, entry: u64) -> Result<(), String> {
        if !gpa.is_multiple_of(PAGE_4K) {
            return Err(format!("4 KiB EPT GPA {gpa:#x} is not aligned"));
        }
        let (pd_pa, pd_idx) = self.ensure_pd_slot(gpa)?;
        let pde = self.read_entry(pd_pa, pd_idx);
        let pt_pa = if (pde & EPT_PRESENT_MASK) == 0 {
            let pa = self.alloc_child_table()?;
            let pd_entry = encode_ept_table_entry(pa)
                .map_err(|err| format!("invalid EPT PT PA {pa:#x}: {err:?}"))?;
            self.write_entry(pd_pa, pd_idx, pd_entry);
            pa
        } else if (pde & EPT_PS_2M) != 0 {
            self.split_2m_leaf(pd_pa, pd_idx, pde)?
        } else {
            pde & EPT_ADDR_MASK_4K
        };
        let pt_idx = ((gpa >> 12) & 0x1FF) as usize;
        self.write_entry(pt_pa, pt_idx, entry);
        Ok(())
    }
}

impl Drop for EptTable {
    fn drop(&mut self) {
        self.pml4.0.fill(0);
        self.pages.clear();
        fence(Ordering::SeqCst);
    }
}

// ============================================================================
// Unified Hardware Virtualization Status Endpoint (`GET /vm/virt/status`)
// ============================================================================

/// Builds the JSON payload for `GET /vm/virt/status` covering both AMD-V SVM and Intel VT-x/EPT.
pub fn virt_status_json() -> String {
    let svm_caps = svm::probe();
    let svm_ready =
        svm_caps.svm_supported && !svm_caps.svmdis && svm_caps.npt && svm_caps.nasid >= 2;

    let vtx_probe = probe();
    let vtx_ready = vtx_probe.is_ready();

    let active_backend = if svm_ready {
        "svm"
    } else if vtx_ready {
        "vtx"
    } else {
        "none"
    };

    let c = vtx_probe.caps;
    let payload = serde_json::json!({
        "cpu_vendor": vtx_probe.vendor_str(),
        "active_backend": active_backend,
        "hardware_virt_ready": svm_ready || vtx_ready,
        "svm": {
            "supported": svm_caps.svm_supported,
            "ready": svm_ready,
            "is_amd": svm_caps.is_amd,
            "svmdis": svm_caps.svmdis,
            "svm_lock": svm_caps.svm_lock,
            "rev": svm_caps.rev,
            "nasid": svm_caps.nasid,
            "npt": svm_caps.npt,
            "nrips": svm_caps.nrips,
            "vmcb_clean": svm_caps.vmcb_clean,
            "flush_by_asid": svm_caps.flush_by_asid,
            "decode_assists": svm_caps.decode_assists,
        },
        "vtx": {
            "supported": vtx_ready,
            "is_intel": vtx_probe.is_intel,
            "vmx_cpuid": vtx_probe.vmx_cpuid,
            "msr_read_faulted": vtx_probe.msr_read_faulted,
            "feature_control_locked": c.is_some_and(|x| x.feature_control_locked),
            "vmx_enabled_outside_smx": c.is_some_and(|x| x.vmx_enabled_outside_smx),
            "vmcs_revision_id": c.map_or(0, |x| x.vmcs_revision_id),
            "vmcs_region_bytes": c.map_or(0, |x| x.vmcs_region_bytes),
            "vmcs_wb": c.is_some_and(|x| x.vmcs_memory_type == EptMemoryType::WriteBack as u8),
            "true_controls": c.is_some_and(|x| x.true_controls),
            "ept": c.is_some_and(|x| x.ept_supported),
            "ept_4level": c.is_some_and(|x| x.ept_4level_walk),
            "ept_wb": c.is_some_and(|x| x.ept_wb),
            "ept_2m": c.is_some_and(|x| x.ept_2m_pages),
            "ept_1g": c.is_some_and(|x| x.ept_1g_pages),
            "ept_execute_only": c.is_some_and(|x| x.ept_execute_only),
            "ept_ad": c.is_some_and(|x| x.ept_ad_flags),
            "invept": c.is_some_and(|x| x.invept_supported),
            "unrestricted_guest": c.is_some_and(|x| x.unrestricted_guest),
            "vpid": c.is_some_and(|x| x.vpid_supported),
            "invvpid": c.is_some_and(|x| x.invvpid_supported),
            "reason": vtx_probe.unavailable_reason(),
        },
    });
    let mut out = payload.to_string();
    out.push('\n');
    out
}
