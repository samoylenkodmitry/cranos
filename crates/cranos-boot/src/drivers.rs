//! A test for one power-on. It stops the drivers of the firmware before `ExitBootServices` and measures each kind.
//!
//! The firmware of a laptop can need more than 100 ms for its end. The times show which driver waits. A person asks
//! for the test with the file `EXITTEST` in the folder of CranOS. The loader deletes the file first, so a firmware
//! that hangs in the test starts CranOS as always at the next power-on.
use crate::uefi::{
    BY_PROTOCOL, BootServices, EFI_SUCCESS, FILE_MODE_READ, FILE_MODE_WRITE, FileProtocol, Guid,
    Handle, Status,
};
use core::ffi::c_void;
use core::ptr::{null, null_mut};
use cranos_boot_info::slots::{DRIVER_CLASSES, FirmwareExit};
use cranos_boot_info::timing::stamp;

const EXITTEST_REL_UTF16: [u16; 9] = crate::uefi::utf16_const("EXITTEST");

const PCI_IO: Guid = Guid {
    data1: 0x4cf5b200,
    data2: 0x68b8,
    data3: 0x4ca5,
    data4: [0x9e, 0xec, 0xb2, 0x3e, 0x3f, 0x50, 0x02, 0x9a],
};
const WIDTH_U32: u32 = 2;
const CLASS_REGISTER: u32 = 8;

// UEFI PCI I/O protocol until its read of the configuration space.
#[repr(C)]
struct PciIo {
    poll: [usize; 2],
    mem: [usize; 2],
    io: [usize; 2],
    read_config: extern "efiapi" fn(
        *mut Self,
        width: u32,
        offset: u32,
        count: usize,
        buffer: *mut c_void,
    ) -> Status,
}

fn open_rel(dir: *mut FileProtocol, mode: u64) -> Option<*mut FileProtocol> {
    let mut file = null_mut();
    // SAFETY: the caller holds the open `\EFI\cranos` directory handle and the UTF-16 name is NUL-terminated.
    let status = unsafe { ((*dir).open)(dir, &mut file, EXITTEST_REL_UTF16.as_ptr(), mode, 0) };
    (status == EFI_SUCCESS && !file.is_null()).then_some(file)
}

/// Takes the wish for the test from an already-opened `\EFI\cranos` directory handle.
/// A volume that keeps the file gives no test.
pub fn test_wanted_in(cranos_dir: *mut FileProtocol) -> bool {
    let Some(file) = open_rel(cranos_dir, FILE_MODE_READ | FILE_MODE_WRITE) else {
        return false;
    };
    // SAFETY: `open_rel` returned the file. The delete closes it in each case.
    if unsafe { ((*file).delete)(file) } != EFI_SUCCESS {
        return false;
    }
    match open_rel(cranos_dir, FILE_MODE_READ) {
        Some(file) => {
            // SAFETY: as above.
            unsafe { ((*file).close)(file) };
            false
        }
        None => true,
    }
}

fn class(bs: &BootServices, handle: Handle) -> Option<usize> {
    let mut ptr: *mut c_void = null_mut();
    if (bs.handle_protocol)(handle, &PCI_IO, &mut ptr) != EFI_SUCCESS || ptr.is_null() {
        return None;
    }
    let pci = ptr.cast::<PciIo>();
    let mut value = 0u32;
    // SAFETY: a successful HandleProtocol supplies this interface. The buffer has one value of 32 bits.
    let status =
        unsafe { ((*pci).read_config)(pci, WIDTH_U32, CLASS_REGISTER, 1, (&raw mut value).cast()) };
    if status != EFI_SUCCESS {
        return None;
    }
    let found = [(value >> 24) as u8, (value >> 16) as u8];
    DRIVER_CLASSES
        .iter()
        .position(|(_, class, sub)| found == [*class, *sub])
}

pub fn stop(bs: &BootServices, times: &mut FirmwareExit) {
    let (mut count, mut handles) = (0, null_mut());
    let status = (bs.locate_handle_buffer)(BY_PROTOCOL, &PCI_IO, null(), &mut count, &mut handles);
    if status != EFI_SUCCESS || handles.is_null() {
        return;
    }
    // SAFETY: LocateHandleBuffer returned `count` handles.
    for &handle in unsafe { core::slice::from_raw_parts(handles, count) } {
        if let Some(class) = class(bs, handle) {
            let before = stamp();
            (bs.disconnect_controller)(handle, null_mut(), null_mut());
            times.stop(class, stamp() - before);
        }
    }
    (bs.free_pool)(handles.cast());
}
