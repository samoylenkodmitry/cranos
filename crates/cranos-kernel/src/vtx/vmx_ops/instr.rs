use alloc::alloc::{Layout, alloc_zeroed};
use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use core::arch::asm;
use core::sync::atomic::{Ordering, fence};
use cranos_runtime::npt_plan::PAGE_4K;
use cranos_runtime::vtx_ept::{EPT_ADDR_MASK_4K, VmcsField};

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
pub(in crate::vtx) struct AlignedPage4K(pub(in crate::vtx) [u64; 512]);

pub(in crate::vtx) fn alloc_zeroed_page_4k(kind: &str) -> Result<Box<AlignedPage4K>, String> {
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
    pub(in crate::vtx) page: Box<AlignedPage4K>,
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
