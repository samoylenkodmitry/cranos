use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::guest_user::{self, PageFault};

use super::super::hw::{rd_u8, rd_u64, wr_u64};
use super::consts::{SAVE_CPL, SAVE_CR2, VMCB_EVENTINJ};

const VIRTIO_BLK_PIC_IRQ: u8 = 5;
const VIRTIO_BLK_RW_PIC_IRQ: u8 = 6;

pub(super) unsafe fn read_guest_user_bytes(
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    dst: &mut [u8],
) -> Option<()> {
    unsafe { guest_user::read(mem, cr3, gva, dst) }.ok()
}

pub(super) unsafe fn write_guest_user_bytes(
    mem: &GuestMemTable,
    cr3: u64,
    gva: u64,
    src: &[u8],
) -> Option<()> {
    unsafe { guest_user::write(mem, cr3, gva, src) }.ok()
}

pub(crate) unsafe fn inject_user_page_fault(vmcb_pa: u64, fault: PageFault) -> bool {
    const VALID: u64 = 1 << 31;
    let from_program = unsafe { rd_u8(vmcb_pa, SAVE_CPL) } == 3;
    if !from_program || unsafe { rd_u64(vmcb_pa, VMCB_EVENTINJ) } & VALID != 0 {
        return false;
    }
    // Valid | ErrorCodeValid | Exception (3) | Vector 14.
    let event = VALID | (1 << 11) | (3 << 8) | 14 | u64::from(fault.error_code) << 32;
    unsafe {
        wr_u64(vmcb_pa, SAVE_CR2, fault.address);
        wr_u64(vmcb_pa, VMCB_EVENTINJ, event);
    }
    true
}

pub(crate) fn pending_device_irq(
    bus: &crate::svm_mmio::MmioBus<'_>,
    pic_imr: u8,
    next: &mut usize,
) -> Option<u8> {
    let lines = [
        (VIRTIO_BLK_PIC_IRQ, bus.blk_irq_pending()),
        (VIRTIO_BLK_RW_PIC_IRQ, bus.blk_rw_irq_pending()),
        (7, bus.render_irq_pending()),
        (
            3,
            bus.volume_irq_pending() || bus.gpu_ctrl_irq_pending() || bus.balloon_irq_pending(),
        ),
    ];
    for _ in 0..lines.len() {
        let (line, pending) = lines[*next];
        *next = (*next + 1) % lines.len();
        if pending && pic_imr & (1 << line) == 0 {
            return Some(line);
        }
    }
    None
}
