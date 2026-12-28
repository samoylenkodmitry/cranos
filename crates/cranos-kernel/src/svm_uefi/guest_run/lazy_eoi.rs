use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest_apics::Apics;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::vlapic::VirtualLapic;

use crate::npt::NptTable;

use super::super::disks::write_guest;
use super::super::processors::Processor;

#[inline]
pub(in crate::svm_uefi) fn assist_msr_for(
    vp0_assist_msr: u64,
    me: usize,
    ap_assist_msr: u64,
) -> u64 {
    if me == 0 {
        vp0_assist_msr
    } else {
        ap_assist_msr
    }
}

pub(in crate::svm_uefi) fn sync_lazy_eoi_fields(
    npt: &mut NptTable,
    guest_mem: &GuestMemTable,
    vm_id: SparseVmId,
    assist_msr: u64,
    lapic: &mut VirtualLapic,
    lazy_eoi_active: &mut bool,
    disarm: bool,
) {
    if !*lazy_eoi_active {
        return;
    }
    if (assist_msr & 1) == 0 {
        *lazy_eoi_active = false;
        return;
    }
    let gpa = assist_msr & !0xFFF;
    let mut bytes = [0u8; 4];
    if !unsafe { guest_mem.read_bytes(gpa, &mut bytes) } {
        *lazy_eoi_active = false;
        return;
    }
    let val = u32::from_le_bytes(bytes);
    if (val & 1) == 0 {
        *lazy_eoi_active = false;
        lapic.eoi();
    } else if disarm {
        let _ = write_guest(npt, guest_mem, vm_id, gpa, &(val & !1).to_le_bytes());
        *lazy_eoi_active = false;
    }
}

#[inline]
pub(in crate::svm_uefi) fn sync_lazy_eoi(
    npt: &mut NptTable,
    guest_mem: &GuestMemTable,
    vm_id: SparseVmId,
    vp0_assist_msr: u64,
    apics: &mut Apics,
    p: &mut Processor,
    disarm: bool,
) {
    if !p.lazy_eoi_active {
        return;
    }
    let msr = assist_msr_for(vp0_assist_msr, p.id, p.assist_page);
    sync_lazy_eoi_fields(
        npt,
        guest_mem,
        vm_id,
        msr,
        &mut apics[p.id].lapic,
        &mut p.lazy_eoi_active,
        disarm,
    );
}

pub(super) fn arm_lazy_eoi(
    npt: &mut NptTable,
    guest_mem: &GuestMemTable,
    vm_id: SparseVmId,
    vp0_assist_msr: u64,
    p: &mut Processor,
) {
    let msr = assist_msr_for(vp0_assist_msr, p.id, p.assist_page);
    if (msr & 1) == 0 {
        return;
    }
    let gpa = msr & !0xFFF;
    let mut bytes = [0u8; 4];
    if !unsafe { guest_mem.read_bytes(gpa, &mut bytes) } {
        return;
    }
    let val = u32::from_le_bytes(bytes) | 1;
    if write_guest(npt, guest_mem, vm_id, gpa, &val.to_le_bytes()) {
        p.lazy_eoi_active = true;
    }
}
