use crate::sync::SpinMutex;
use crate::{core_tls, idt, mem, ring0, svm};
use alloc::alloc::{Layout, alloc_zeroed};
use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::arch::{asm, naked_asm};
use core::mem::offset_of;
use core::sync::atomic::{Ordering, fence};
use cranos_runtime::npt_plan::PAGE_4K;
use cranos_runtime::vtx_ept::{
    CR4_VMXE, DEFAULT_GUEST_PAT, EFER_LMA, EFER_LME, EPT_ADDR_MASK_4K, EptMemoryType,
    MSR_IA32_CSTAR, MSR_IA32_EFER, MSR_IA32_FEATURE_CONTROL, MSR_IA32_FMASK, MSR_IA32_GS_BASE,
    MSR_IA32_KERNEL_GS_BASE, MSR_IA32_LSTAR, MSR_IA32_PAT, MSR_IA32_STAR, MSR_IA32_SYSENTER_CS,
    MSR_IA32_SYSENTER_EIP, MSR_IA32_SYSENTER_ESP, MSR_IA32_VMX_BASIC, MSR_IA32_VMX_CR0_FIXED0,
    MSR_IA32_VMX_CR0_FIXED1, MSR_IA32_VMX_CR4_FIXED0, MSR_IA32_VMX_CR4_FIXED1,
    MSR_IA32_VMX_ENTRY_CTLS, MSR_IA32_VMX_EPT_VPID_CAP, MSR_IA32_VMX_EXIT_CTLS,
    MSR_IA32_VMX_PINBASED_CTLS, MSR_IA32_VMX_PROCBASED_CTLS, MSR_IA32_VMX_PROCBASED_CTLS2,
    MSR_IA32_VMX_TRUE_ENTRY_CTLS, MSR_IA32_VMX_TRUE_EXIT_CTLS, MSR_IA32_VMX_TRUE_PINBASED_CTLS,
    MSR_IA32_VMX_TRUE_PROCBASED_CTLS, PROC_ACTIVATE_SECONDARY_CONTROLS, PROC2_ENABLE_EPT,
    PROC2_ENABLE_VPID, VmcsField, VmcsHostState, VmxCapabilities, VmxControlMask, VmxMsrSnapshot,
    VpidAllocator, VtxSupportError, adjust_vmx_fixed_cr, select_ondemand_virt_backend,
};
use cranos_runtime::vtx_mmio::{MmioReg, VtxArchRegs};
use cranos_runtime::vtx_vkinit_cmdline_id_multiprotocol_gate::{
    VTX_RCU_EXPEDITED_FLAG, compute_vtx_stored_base_identity_sha256,
};
use cranos_runtime::vtx_zygote::VtxSyscallMsrState;

pub(super) const MAX_EPT_TABLE_PAGES: usize = 4096;
pub(super) const VTX_PROBE_MAX_EXITS: u32 = 64;
pub(super) const VTX_PROBE_MAX_IO_BYTES: usize = 256;
pub(super) const VTX_LINUX_MAX_BZIMAGE_BYTES: usize = 64 * 1024 * 1024;
pub(super) const VTX_LINUX_MAX_INITRD_BYTES: usize = 64 * 1024 * 1024;
pub(super) const VTX_HLT_TIMER_WAIT_CAP_NS: u64 = 50_000_000;
pub(super) const VTX_LINUX_MAX_WALL_NS: u64 = 15_000_000_000;
pub(super) const VTX_LINUX_VIRTIO_MMIO_GPA: u64 = 0xD000_1000;
pub(super) const DEFAULT_VTX_LINUX_CMDLINE: &str = "earlyprintk=serial,ttyS0,115200 console=ttyS0,115200 nokaslr acpi=off noapic nolapic pci=off io_delay=none reboot=t lpj=2000000 tsc=reliable no_timer_check panic=-1";
pub(super) const PROGRAM_VTX_LINUX_CMDLINE: &str = "console=ttyS0,115200 quiet loglevel=1 noreplace-smp nokaslr acpi=off noapic pci=off io_delay=none reboot=t tsc=reliable no_timer_check rcupdate.rcu_expedited=1 panic=-1 printk.devkmsg=on";
pub(super) const PROGRAM_VTX_LINUX_CMDLINE_ONE_CPU: &str = "console=ttyS0,115200 quiet loglevel=1 noreplace-smp nokaslr acpi=off noapic nolapic pci=off io_delay=none reboot=t tsc=reliable no_timer_check rcupdate.rcu_expedited=1 panic=-1 printk.devkmsg=on";
pub(super) const EMBEDDED_LINUX_KERNEL: &[u8] = include_bytes!(env!("CRANOS_GUEST_KERNEL_FILE"));
pub(super) const VTX_GUEST_KERNEL_ID: &str = env!("CRANOS_GUEST_KERNEL_ID");

fn push_u64_decimal(out: &mut String, mut n: u64) {
    let mut tmp = [0u8; 20];
    let mut i = tmp.len();
    if n == 0 {
        i -= 1;
        tmp[i] = b'0';
    } else {
        while n > 0 {
            i -= 1;
            tmp[i] = b'0' + (n % 10) as u8;
            n /= 10;
        }
    }
    if let Ok(s) = core::str::from_utf8(&tmp[i..]) {
        out.push_str(s);
    }
}

pub(super) fn build_vtx_program_zygote_cmdline(tsc_khz: u64, rcu_expedited: bool) -> String {
    let mut out = String::with_capacity(256);
    out.push_str("earlyprintk=serial,ttyS0,115200 console=ttyS0,115200 nokaslr acpi=off noapic pci=off io_delay=none reboot=t lpj=2000000 tsc=reliable no_timer_check ");
    if rcu_expedited {
        out.push_str(VTX_RCU_EXPEDITED_FLAG);
        out.push(' ');
    }
    out.push_str("panic=-1 tsc_early_khz=");
    push_u64_decimal(&mut out, tsc_khz);
    out.push_str(" virtio_mmio.device=4K@0xd0001000:5");
    out
}

pub(super) fn vtx_program_stored_base_identity(
    initrd: &[u8],
    guest_tools: &[u8],
    cmdline: &str,
) -> [u8; 32] {
    compute_vtx_stored_base_identity_sha256(
        VTX_GUEST_KERNEL_ID.as_bytes(),
        initrd,
        guest_tools,
        cmdline.as_bytes(),
    )
}

pub(super) static VTX_PROBE_LOCK: SpinMutex<()> = SpinMutex::new(());
static VPID_ALLOCATOR: SpinMutex<Option<VpidAllocator>> = SpinMutex::new(None);

pub(super) fn allocate_vpid() -> Option<u16> {
    let mut guard = VPID_ALLOCATOR.lock();
    let alloc = guard.get_or_insert_with(VpidAllocator::new);
    alloc.allocate().ok()
}

pub(super) fn release_vpid_after_invvpid(vpid: u16) {
    if vpid == 0 {
        return;
    }
    let mut guard = VPID_ALLOCATOR.lock();
    if let Some(alloc) = guard.as_mut() {
        let _ = alloc.release_after_invvpid(vpid);
    }
}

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
pub(super) struct AlignedPage4K(pub(super) [u64; 512]);

pub(super) fn alloc_zeroed_page_4k(kind: &str) -> Result<Box<AlignedPage4K>, String> {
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
    pub(super) page: Box<AlignedPage4K>,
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
pub unsafe fn invvpid(kind: InvvpidKind, vpid: u16, linear_addr: u64) -> Result<(), VmxInstrError> {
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
// Ring-0 Intel VT-x vCPU (`VtxVcpu`), `vmlaunch`/`vmresume` & Exit Dispatch
// ============================================================================

/// Guest general-purpose register bank saved and restored across `VMLAUNCH` / `VMRESUME`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxGuestRegs {
    pub rax: u64,
    pub rbx: u64,
    pub rcx: u64,
    pub rdx: u64,
    pub rsi: u64,
    pub rdi: u64,
    pub rbp: u64,
    pub r8: u64,
    pub r9: u64,
    pub r10: u64,
    pub r11: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
}

const _: () = {
    assert!(offset_of!(VtxGuestRegs, rax) == 0x00);
    assert!(offset_of!(VtxGuestRegs, rbx) == 0x08);
    assert!(offset_of!(VtxGuestRegs, rcx) == 0x10);
    assert!(offset_of!(VtxGuestRegs, rdx) == 0x18);
    assert!(offset_of!(VtxGuestRegs, rsi) == 0x20);
    assert!(offset_of!(VtxGuestRegs, rdi) == 0x28);
    assert!(offset_of!(VtxGuestRegs, rbp) == 0x30);
    assert!(offset_of!(VtxGuestRegs, r8) == 0x38);
    assert!(offset_of!(VtxGuestRegs, r9) == 0x40);
    assert!(offset_of!(VtxGuestRegs, r10) == 0x48);
    assert!(offset_of!(VtxGuestRegs, r11) == 0x50);
    assert!(offset_of!(VtxGuestRegs, r12) == 0x58);
    assert!(offset_of!(VtxGuestRegs, r13) == 0x60);
    assert!(offset_of!(VtxGuestRegs, r14) == 0x68);
    assert!(offset_of!(VtxGuestRegs, r15) == 0x70);
};

impl VtxGuestRegs {
    pub(super) fn read_mmio_reg(&self, reg: MmioReg) -> u64 {
        match reg {
            MmioReg::Rax => self.rax,
            MmioReg::Rcx => self.rcx,
            MmioReg::Rdx => self.rdx,
            MmioReg::Rbx => self.rbx,
            MmioReg::Rsp => unsafe { vmread(VmcsField::GuestRsp) }.unwrap_or(0),
            MmioReg::Rbp => self.rbp,
            MmioReg::Rsi => self.rsi,
            MmioReg::Rdi => self.rdi,
            MmioReg::R8 => self.r8,
            MmioReg::R9 => self.r9,
            MmioReg::R10 => self.r10,
            MmioReg::R11 => self.r11,
            MmioReg::R12 => self.r12,
            MmioReg::R13 => self.r13,
            MmioReg::R14 => self.r14,
            MmioReg::R15 => self.r15,
        }
    }

    pub(super) fn write_mmio_reg(&mut self, reg: MmioReg, val: u64) {
        match reg {
            MmioReg::Rax => self.rax = val,
            MmioReg::Rcx => self.rcx = val,
            MmioReg::Rdx => self.rdx = val,
            MmioReg::Rbx => self.rbx = val,
            MmioReg::Rsp => {
                let _ = unsafe { vmwrite(VmcsField::GuestRsp, val) };
            }
            MmioReg::Rbp => self.rbp = val,
            MmioReg::Rsi => self.rsi = val,
            MmioReg::Rdi => self.rdi = val,
            MmioReg::R8 => self.r8 = val,
            MmioReg::R9 => self.r9 = val,
            MmioReg::R10 => self.r10 = val,
            MmioReg::R11 => self.r11 = val,
            MmioReg::R12 => self.r12 = val,
            MmioReg::R13 => self.r13 = val,
            MmioReg::R14 => self.r14 = val,
            MmioReg::R15 => self.r15 = val,
        }
    }

    pub(super) fn to_arch_regs(self) -> VtxArchRegs {
        VtxArchRegs {
            rax: self.rax,
            rbx: self.rbx,
            rcx: self.rcx,
            rdx: self.rdx,
            rsi: self.rsi,
            rdi: self.rdi,
            rbp: self.rbp,
            r8: self.r8,
            r9: self.r9,
            r10: self.r10,
            r11: self.r11,
            r12: self.r12,
            r13: self.r13,
            r14: self.r14,
            r15: self.r15,
        }
    }

    pub(super) fn from_arch_regs(r: VtxArchRegs) -> Self {
        Self {
            rax: r.rax,
            rbx: r.rbx,
            rcx: r.rcx,
            rdx: r.rdx,
            rsi: r.rsi,
            rdi: r.rdi,
            rbp: r.rbp,
            r8: r.r8,
            r9: r.r9,
            r10: r.r10,
            r11: r.r11,
            r12: r.r12,
            r13: r.r13,
            r14: r.r14,
            r15: r.r15,
        }
    }
}

#[derive(Clone, Default)]
pub(super) struct ShadowMsrMap {
    pub(super) entries: Vec<(u32, u64)>,
}

impl ShadowMsrMap {
    pub(super) fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    pub(super) fn from_slice(src: &[(u32, u64)]) -> Self {
        let mut entries = Vec::with_capacity(src.len());
        entries.extend_from_slice(src);
        entries.sort_unstable_by_key(|&(k, _)| k);
        entries.dedup_by_key(|&mut (k, _)| k);
        Self { entries }
    }

    pub(super) fn get(&self, msr: &u32) -> Option<&u64> {
        self.entries
            .binary_search_by_key(msr, |&(k, _)| k)
            .ok()
            .map(|idx| &self.entries[idx].1)
    }

    pub(super) fn insert(&mut self, msr: u32, val: u64) {
        match self.entries.binary_search_by_key(&msr, |&(k, _)| k) {
            Ok(idx) => self.entries[idx].1 = val,
            Err(idx) => self.entries.insert(idx, (msr, val)),
        }
    }

    pub(super) fn into_vec(self) -> Vec<(u32, u64)> {
        self.entries
    }
}

pub(super) fn merge_json_object(dst: &mut serde_json::Value, src: serde_json::Value) {
    if let (Some(dst_map), serde_json::Value::Object(src_map)) = (dst.as_object_mut(), src) {
        dst_map.extend(src_map);
    }
}

fn push_json_escaped_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = core::fmt::write(out, format_args!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

pub(super) fn format_vtx_probe_err_fields(
    supported: bool,
    false_fields: &[&str],
    error: &str,
) -> String {
    let arena = mem::vm_arena_used_bytes();
    let mut out = String::with_capacity(112 + false_fields.len() * 32 + error.len());
    let _ = core::fmt::write(
        &mut out,
        format_args!("{{\"supported\":{supported},\"ok\":false,"),
    );
    for field in false_fields {
        out.push('"');
        out.push_str(field);
        out.push_str("\":false,");
    }
    let _ = core::fmt::write(
        &mut out,
        format_args!("\"arena_bytes_after\":{arena},\"error\":"),
    );
    push_json_escaped_str(&mut out, error);
    out.push_str("}\n");
    out
}

#[derive(Clone, Copy)]
pub(super) struct ZygoteStageConfig {
    pub(super) stop_vmcall: u64,
    pub(super) allow_cow: bool,
    pub(super) max_exits: u32,
}

#[derive(Clone, Copy)]
pub(super) struct ContainerStageConfig {
    pub(super) stop_vmcall: u64,
    pub(super) allow_cow: bool,
    pub(super) inject_pre_fork_events_on_net_recv: bool,
    pub(super) max_exits: u32,
}

#[derive(Clone, Copy)]
pub(super) struct OvmfCowEptLayout {
    pub(super) ram_chunks: usize,
    pub(super) fb_start: usize,
    pub(super) fb_chunks: usize,
    pub(super) bochs_fb_gpa: u64,
    pub(super) fw_start: usize,
    pub(super) fw_chunks: usize,
    pub(super) flash_gpa: u64,
}

// System V x86-64 trampoline: enters VMX non-root mode (`VMLAUNCH` if `launched == 0`,
// `VMRESUME` otherwise), saves/restores all callee-saved & guest GPRs, and returns:
//   0 => clean VM-exit occurred
//   1 => VMfailInvalid (CF = 1)
//   2 => VMfailValid   (ZF = 1; inspect `VmcsField::VmInstructionError`)
//   3 => unexpected entry fallthrough
#[unsafe(naked)]
pub(super) unsafe extern "sysv64" fn vtx_enter_guest(
    _regs: *mut VtxGuestRegs,
    _launched: u64,
) -> u64 {
    naked_asm!(
        "push rbp",
        "push rbx",
        "push r12",
        "push r13",
        "push r14",
        "push r15",
        "pushfq",
        "push rdi",
        // Program VMCS HostRsp (0x6C14) = current RSP (pointing at saved `regs` pointer)
        // and HostRip (0x6C16) = VM-exit landing pad label `2f`.
        "mov rax, 0x6C14",
        "vmwrite rax, rsp",
        "jc 3f",
        "jz 3f",
        "lea rdx, [rip + 2f]",
        "mov rax, 0x6C16",
        "vmwrite rax, rdx",
        "jc 3f",
        "jz 3f",
        // Set ZF = (launched == 0); `mov` instructions never modify RFLAGS.
        "test rsi, rsi",
        "mov rax, [rdi + 0x00]",
        "mov rbx, [rdi + 0x08]",
        "mov rcx, [rdi + 0x10]",
        "mov rdx, [rdi + 0x18]",
        "mov rsi, [rdi + 0x20]",
        "mov rbp, [rdi + 0x30]",
        "mov r8,  [rdi + 0x38]",
        "mov r9,  [rdi + 0x40]",
        "mov r10, [rdi + 0x48]",
        "mov r11, [rdi + 0x50]",
        "mov r12, [rdi + 0x58]",
        "mov r13, [rdi + 0x60]",
        "mov r14, [rdi + 0x68]",
        "mov r15, [rdi + 0x70]",
        "mov rdi, [rdi + 0x28]",
        "jnz 1f",
        "vmlaunch",
        "jmp 3f",
        "1:",
        "vmresume",
        "3:",
        "setc al",
        "setz dl",
        "movzx eax, al",
        "test dl, dl",
        "jz 4f",
        "mov eax, 2",
        "4:",
        "test eax, eax",
        "jnz 5f",
        "mov eax, 3",
        "5:",
        "pop rdi",
        "popfq",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop rbx",
        "pop rbp",
        "ret",
        "2:",
        "push rdi",
        "mov rdi, [rsp + 8]",
        "mov [rdi + 0x00], rax",
        "mov [rdi + 0x08], rbx",
        "mov [rdi + 0x10], rcx",
        "mov [rdi + 0x18], rdx",
        "mov [rdi + 0x20], rsi",
        "mov [rdi + 0x30], rbp",
        "mov [rdi + 0x38], r8",
        "mov [rdi + 0x40], r9",
        "mov [rdi + 0x48], r10",
        "mov [rdi + 0x50], r11",
        "mov [rdi + 0x58], r12",
        "mov [rdi + 0x60], r13",
        "mov [rdi + 0x68], r14",
        "mov [rdi + 0x70], r15",
        "pop rax",
        "mov [rdi + 0x28], rax",
        "add rsp, 8",
        "xor eax, eax",
        "popfq",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop rbx",
        "pop rbp",
        "ret",
    );
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub(super) struct DescriptorTableReg {
    pub(super) limit: u16,
    pub(super) base: u64,
}

pub(super) struct IrqDisableGuard {
    pub(super) was_enabled: bool,
}

impl IrqDisableGuard {
    pub(super) fn acquire() -> Self {
        let rflags: u64;
        unsafe {
            asm!(
                "pushfq",
                "pop {flags}",
                "cli",
                flags = out(reg) rflags,
            );
        }
        Self {
            was_enabled: (rflags & (1 << 9)) != 0,
        }
    }

    pub(super) fn service_pending_interrupt(&self) {
        // Unconditionally open a two-NOP host interrupt window so any pending LAPIC vector
        // (e.g. 250 Hz timer vector 0x40 latched while Core 0 ran with IF = 0) is serviced
        // through CranOS's IDT and EOI'd instead of immediately re-triggering ExternalInterrupt.
        unsafe {
            asm!("sti", "nop", "nop", "cli", options(nomem, nostack));
        }
    }
}

impl Drop for IrqDisableGuard {
    fn drop(&mut self) {
        if self.was_enabled {
            unsafe {
                asm!("sti", options(nomem, nostack));
            }
        }
    }
}
#[inline]
pub(super) fn read_cr0() -> u64 {
    let val: u64;
    unsafe { asm!("mov {}, cr0", out(reg) val, options(nomem, nostack, preserves_flags)) };
    val
}

#[inline]
fn read_cr3() -> u64 {
    let val: u64;
    unsafe { asm!("mov {}, cr3", out(reg) val, options(nomem, nostack, preserves_flags)) };
    val
}

#[inline]
pub(super) fn read_cr4() -> u64 {
    let val: u64;
    unsafe { asm!("mov {}, cr4", out(reg) val, options(nomem, nostack, preserves_flags)) };
    val
}

#[inline]
pub(super) unsafe fn write_cr0(val: u64) {
    unsafe { asm!("mov cr0, {}", in(reg) val, options(nostack, preserves_flags)) };
}

#[inline]
pub(super) unsafe fn write_cr4(val: u64) {
    unsafe { asm!("mov cr4, {}", in(reg) val, options(nostack, preserves_flags)) };
}

#[inline]
pub(super) fn read_gdtr() -> DescriptorTableReg {
    let mut reg = DescriptorTableReg { limit: 0, base: 0 };
    unsafe { asm!("sgdt [{}]", in(reg) &mut reg, options(nostack, preserves_flags)) };
    reg
}

#[inline]
pub(super) fn read_idtr() -> DescriptorTableReg {
    let mut reg = DescriptorTableReg { limit: 0, base: 0 };
    unsafe { asm!("sidt [{}]", in(reg) &mut reg, options(nostack, preserves_flags)) };
    reg
}

#[inline]
pub(super) unsafe fn load_gdtr(reg: &DescriptorTableReg) {
    unsafe { asm!("lgdt [{}]", in(reg) reg, options(nostack, preserves_flags)) };
}

#[inline]
pub(super) unsafe fn load_idtr(reg: &DescriptorTableReg) {
    unsafe { asm!("lidt [{}]", in(reg) reg, options(nostack, preserves_flags)) };
}

fn decode_tss64_base(gdtr: &DescriptorTableReg, tr_selector: u16) -> Result<u64, String> {
    if tr_selector == 0 || (tr_selector & 0x7) != 0 {
        return Err(format!("invalid host TR selector {tr_selector:#x}"));
    }
    let offset = tr_selector as u32;
    let limit = { gdtr.limit } as u32;
    if offset + 15 > limit {
        return Err(format!(
            "host TR selector {tr_selector:#x} exceeds GDT limit {limit:#x}"
        ));
    }
    let gdt_base = { gdtr.base };
    let desc_ptr = (gdt_base + tr_selector as u64) as *const u64;
    let (low, high) = unsafe { (desc_ptr.read_unaligned(), desc_ptr.add(1).read_unaligned()) };
    let base =
        ((low >> 16) & 0x00FF_FFFF) | (((low >> 56) & 0xFF) << 24) | ((high & 0xFFFF_FFFF) << 32);
    Ok(base)
}

pub(super) fn capture_host_state(
    vmx_cr0: u64,
    vmx_cr4: u64,
    gdtr: &DescriptorTableReg,
    idtr: &DescriptorTableReg,
) -> Result<VmcsHostState, String> {
    let (cs, ss, ds, es, fs, gs, tr): (u16, u16, u16, u16, u16, u16, u16);
    let rsp: u64;
    unsafe {
        asm!("mov {:x}, cs", out(reg) cs, options(nomem, nostack, preserves_flags));
        asm!("mov {:x}, ss", out(reg) ss, options(nomem, nostack, preserves_flags));
        asm!("mov {:x}, ds", out(reg) ds, options(nomem, nostack, preserves_flags));
        asm!("mov {:x}, es", out(reg) es, options(nomem, nostack, preserves_flags));
        asm!("mov {:x}, fs", out(reg) fs, options(nomem, nostack, preserves_flags));
        asm!("mov {:x}, gs", out(reg) gs, options(nomem, nostack, preserves_flags));
        asm!("str {:x}", out(reg) tr, options(nomem, nostack, preserves_flags));
        asm!("mov {}, rsp", out(reg) rsp, options(nomem, nostack, preserves_flags));
    }
    let tr_base = decode_tss64_base(gdtr, tr)?;
    let fs_base = core_tls::current_fs_base();
    let gs_base = idt::safe_rdmsr_local(MSR_IA32_GS_BASE).unwrap_or(0);
    let ia32_pat = idt::safe_rdmsr_local(MSR_IA32_PAT).unwrap_or(DEFAULT_GUEST_PAT);
    let ia32_efer = idt::safe_rdmsr_local(MSR_IA32_EFER).unwrap_or(EFER_LME | EFER_LMA);
    let sysenter_cs = idt::safe_rdmsr_local(MSR_IA32_SYSENTER_CS).unwrap_or(0) as u32;
    let sysenter_esp = idt::safe_rdmsr_local(MSR_IA32_SYSENTER_ESP).unwrap_or(0);
    let sysenter_eip = idt::safe_rdmsr_local(MSR_IA32_SYSENTER_EIP).unwrap_or(0);
    let cr3 = read_cr3();
    let rip = vtx_enter_guest as *const () as u64;

    Ok(VmcsHostState {
        es_selector: es & !0x7,
        cs_selector: cs & !0x7,
        ss_selector: ss & !0x7,
        ds_selector: ds & !0x7,
        fs_selector: fs & !0x7,
        gs_selector: gs & !0x7,
        tr_selector: tr,
        cr0: vmx_cr0,
        cr3,
        cr4: vmx_cr4,
        fs_base,
        gs_base,
        tr_base,
        gdtr_base: { gdtr.base },
        idtr_base: { idtr.base },
        sysenter_cs,
        sysenter_esp,
        sysenter_eip,
        ia32_pat,
        ia32_efer,
        rsp,
        rip,
    })
}

/// Summary produced by executing one isolated 64-bit guest probe inside [`VtxVcpu`].
#[derive(Clone, Debug)]
pub struct VtxProbeReport {
    pub supported: bool,
    pub ok: bool,
    pub exits: u32,
    pub intr_exits: u32,
    pub cpuid_exits: u32,
    pub io_out: String,
    pub vmcall_arg: Option<u64>,
    pub halted: bool,
    pub vm_error: Option<u32>,
    pub error: Option<String>,
}

pub(super) struct VmxRootGuard {
    pub(super) _vmxon_region: VmxRegion,
    pub(super) vmx_cr0: u64,
    pub(super) vmx_cr4: u64,
    pub(super) saved_cr0: u64,
    pub(super) saved_cr4: u64,
    pub(super) saved_gdtr: DescriptorTableReg,
    pub(super) saved_idtr: DescriptorTableReg,
    pub(super) vmx_active: bool,
    pub(super) cr_modified: bool,
}

impl VmxRootGuard {
    pub(super) fn enter(caps: VmxCapabilities) -> Result<Self, String> {
        let vmxon_region = VmxRegion::new(caps.vmcs_revision_id)?;
        let saved_cr0 = read_cr0();
        let saved_cr4 = read_cr4();
        let saved_gdtr = read_gdtr();
        let saved_idtr = read_idtr();
        let vmx_cr0 = adjust_vmx_fixed_cr(saved_cr0, caps.cr0_fixed0, caps.cr0_fixed1);
        let vmx_cr4 = adjust_vmx_fixed_cr(saved_cr4 | CR4_VMXE, caps.cr4_fixed0, caps.cr4_fixed1);
        let mut guard = Self {
            _vmxon_region: vmxon_region,
            vmx_cr0,
            vmx_cr4,
            saved_cr0,
            saved_cr4,
            saved_gdtr,
            saved_idtr,
            vmx_active: false,
            cr_modified: false,
        };
        unsafe {
            write_cr0(vmx_cr0);
            write_cr4(vmx_cr4);
        }
        guard.cr_modified = true;
        unsafe { vmxon(guard._vmxon_region.phys_addr()) }
            .map_err(|err| format!("pooled VMXON failed: {err:?}"))?;
        guard.vmx_active = true;
        Ok(guard)
    }
}

impl Drop for VmxRootGuard {
    fn drop(&mut self) {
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
// ============================================================================
// RAII SYSCALL/SWAPGS MSR Context Switch Guard (for Ring-3 Linux Userspace)
// ============================================================================

#[inline]
pub(super) const fn is_canonical_addr(addr: u64) -> bool {
    let sign_ext = ((addr as i64) << 16) >> 16;
    (sign_ext as u64) == addr
}

#[inline]
unsafe fn rdmsr_raw(msr: u32) -> u64 {
    let lo: u32;
    let hi: u32;
    unsafe {
        asm!(
            "rdmsr",
            in("ecx") msr,
            out("eax") lo,
            out("edx") hi,
            options(nomem, nostack, preserves_flags),
        );
    }
    ((hi as u64) << 32) | (lo as u64)
}

#[inline]
unsafe fn wrmsr_raw(msr: u32, val: u64) {
    let lo = val as u32;
    let hi = (val >> 32) as u32;
    unsafe {
        asm!(
            "wrmsr",
            in("ecx") msr,
            in("eax") lo,
            in("edx") hi,
            options(nostack, preserves_flags),
        );
    }
}

pub(super) struct GuestSyscallMsrGuard {
    pub(super) host_star: u64,
    pub(super) host_lstar: u64,
    pub(super) host_cstar: u64,
    pub(super) host_fmask: u64,
    pub(super) host_kernel_gs_base: u64,
    pub(super) guest_star: u64,
    pub(super) guest_lstar: u64,
    pub(super) guest_cstar: u64,
    pub(super) guest_fmask: u64,
    pub(super) guest_kernel_gs_base: u64,
    pub(super) guest_loaded: bool,
}

impl GuestSyscallMsrGuard {
    pub(super) fn capture_host() -> Self {
        Self {
            host_star: idt::safe_rdmsr_local(MSR_IA32_STAR).unwrap_or(0),
            host_lstar: idt::safe_rdmsr_local(MSR_IA32_LSTAR).unwrap_or(0),
            host_cstar: idt::safe_rdmsr_local(MSR_IA32_CSTAR).unwrap_or(0),
            host_fmask: idt::safe_rdmsr_local(MSR_IA32_FMASK).unwrap_or(0),
            host_kernel_gs_base: idt::safe_rdmsr_local(MSR_IA32_KERNEL_GS_BASE).unwrap_or(0),
            guest_star: 0,
            guest_lstar: 0,
            guest_cstar: 0,
            guest_fmask: 0,
            guest_kernel_gs_base: 0,
            guest_loaded: false,
        }
    }

    pub(super) fn load_guest(&mut self) {
        unsafe {
            if self.guest_star != self.host_star {
                wrmsr_raw(MSR_IA32_STAR, self.guest_star);
            }
            if self.guest_lstar != self.host_lstar {
                wrmsr_raw(MSR_IA32_LSTAR, self.guest_lstar);
            }
            if self.guest_cstar != self.host_cstar {
                wrmsr_raw(MSR_IA32_CSTAR, self.guest_cstar);
            }
            if self.guest_fmask != self.host_fmask {
                wrmsr_raw(MSR_IA32_FMASK, self.guest_fmask);
            }
            if self.guest_kernel_gs_base != self.host_kernel_gs_base {
                wrmsr_raw(MSR_IA32_KERNEL_GS_BASE, self.guest_kernel_gs_base);
            }
        }
        self.guest_loaded = true;
    }

    pub(super) fn save_guest_and_restore_host(&mut self) {
        if !self.guest_loaded {
            return;
        }
        unsafe {
            // Guest `swapgs` mutates `MSR_IA32_KERNEL_GS_BASE` natively without a VM-exit.
            self.guest_kernel_gs_base = rdmsr_raw(MSR_IA32_KERNEL_GS_BASE);
            if self.guest_star != self.host_star {
                wrmsr_raw(MSR_IA32_STAR, self.host_star);
            }
            if self.guest_lstar != self.host_lstar {
                wrmsr_raw(MSR_IA32_LSTAR, self.host_lstar);
            }
            if self.guest_cstar != self.host_cstar {
                wrmsr_raw(MSR_IA32_CSTAR, self.host_cstar);
            }
            if self.guest_fmask != self.host_fmask {
                wrmsr_raw(MSR_IA32_FMASK, self.host_fmask);
            }
            if self.guest_kernel_gs_base != self.host_kernel_gs_base {
                wrmsr_raw(MSR_IA32_KERNEL_GS_BASE, self.host_kernel_gs_base);
            }
        }
        self.guest_loaded = false;
    }
    pub(super) fn export_guest(&self) -> VtxSyscallMsrState {
        VtxSyscallMsrState {
            star: self.guest_star,
            lstar: self.guest_lstar,
            cstar: self.guest_cstar,
            fmask: self.guest_fmask,
            kernel_gs_base: self.guest_kernel_gs_base,
        }
    }

    pub(super) fn import_guest(&mut self, state: VtxSyscallMsrState) {
        self.guest_star = state.star;
        if is_canonical_addr(state.lstar) {
            self.guest_lstar = state.lstar;
        }
        if is_canonical_addr(state.cstar) {
            self.guest_cstar = state.cstar;
        }
        self.guest_fmask = state.fmask & 0xFFFF_FFFF;
        if is_canonical_addr(state.kernel_gs_base) {
            self.guest_kernel_gs_base = state.kernel_gs_base;
        }
    }
}

impl Drop for GuestSyscallMsrGuard {
    fn drop(&mut self) {
        self.save_guest_and_restore_host();
    }
}
// ============================================================================
// Live Multi-Core AP Parallel Intel VT-x + VirtIO-Snd PCM Audio Proof
// (`POST /vm/vtx_mp_snd_probe`)
// ============================================================================

const MAX_AP_VMX_SLOTS: usize = 64;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct ApVmxGdtTss {
    gdt: [u64; 7],
    tss: [u8; 104],
}

impl ApVmxGdtTss {
    const ZERO: Self = Self {
        gdt: [0; 7],
        tss: [0; 104],
    };
}

static AP_VMX_GDT_LOCK: SpinMutex<()> = SpinMutex::new(());
static mut AP_VMX_GDT_POOL: [ApVmxGdtTss; MAX_AP_VMX_SLOTS] = [ApVmxGdtTss::ZERO; MAX_AP_VMX_SLOTS];

#[inline]
pub(super) fn current_lapic_id() -> u32 {
    let (_, ebx, _, _) = ring0::cpuid_read(1, 0);
    ebx >> 24
}

pub(super) fn ensure_current_core_tss_for_vmx() -> Result<(), String> {
    let tr: u16;
    unsafe {
        asm!("str {:x}", out(reg) tr, options(nomem, nostack, preserves_flags));
    }
    if tr != 0 {
        return Ok(());
    }
    let slot = crate::smp::current_physical_slot();
    if slot >= MAX_AP_VMX_SLOTS {
        return Err(format!("AP physical slot {slot} exceeds MAX_AP_VMX_SLOTS"));
    }
    let _guard = AP_VMX_GDT_LOCK.lock();
    unsafe {
        let entry = &mut *(&raw mut AP_VMX_GDT_POOL).cast::<ApVmxGdtTss>().add(slot);
        entry.tss.fill(0);
        // Set 64-bit TSS iomap_base = 104 (size of TSS -> no I/O permission bitmap).
        entry.tss[102..104].copy_from_slice(&104u16.to_le_bytes());

        let tss_addr = entry.tss.as_ptr() as u64;
        let tss_limit = 103u64;
        let tss_low = (tss_limit & 0xFFFF)
            | ((tss_addr & 0x00FF_FFFF) << 16)
            | (0x89u64 << 40)
            | (((tss_limit >> 16) & 0xF) << 48)
            | (((tss_addr >> 24) & 0xFF) << 56);
        let tss_high = tss_addr >> 32;

        entry.gdt = [
            0,
            0x00AF_9A00_0000_FFFF, // 0x08: 64-bit kernel code
            0x00CF_9200_0000_FFFF, // 0x10: 64-bit kernel data
            tss_low,               // 0x18: per-AP 64-bit available TSS low
            tss_high,              // 0x20: per-AP 64-bit available TSS high
            0x00CF_F200_0000_FFFF, // 0x28: 64-bit user data
            0x00AF_FA00_0000_FFFF, // 0x30: 64-bit user code
        ];

        let gdtr = DescriptorTableReg {
            limit: (7 * 8 - 1) as u16,
            base: entry.gdt.as_ptr() as u64,
        };
        load_gdtr(&gdtr);
        asm!(
            "ltr {tss:x}",
            tss = in(reg) 0x18u16,
            options(nostack, preserves_flags),
        );
    }
    Ok(())
}

pub(super) fn ensure_ap_vmx_feature_control() -> Result<(), String> {
    let val = idt::safe_rdmsr_local(MSR_IA32_FEATURE_CONTROL)
        .ok_or_else(|| String::from("AP IA32_FEATURE_CONTROL MSR unreadable"))?;
    if (val & 1) == 0 {
        let desired = val | 0x5;
        let lo = desired as u32;
        let hi = (desired >> 32) as u32;
        unsafe {
            asm!(
                "wrmsr",
                in("ecx") MSR_IA32_FEATURE_CONTROL,
                in("eax") lo,
                in("edx") hi,
                options(nostack, preserves_flags),
            );
        }
    } else if (val & 4) == 0 {
        return Err(String::from(
            "AP IA32_FEATURE_CONTROL locked with VMX outside SMX disabled",
        ));
    }
    Ok(())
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

    let active_backend = select_ondemand_virt_backend(svm_ready, vtx_ready).as_str();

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
