//! Ask each segment-zero root bridge for its assigned bus range. The handle
//! buffer belongs to us. The resource descriptors belong to the protocol.
use crate::uefi::{BY_PROTOCOL, BootServices, EFI_SUCCESS, Guid, Handle, Status};
use core::ffi::c_void;
use core::ptr::{null, null_mut};
use cranos_boot_info::pci::Roots;

const ROOT_BRIDGE_IO: Guid = Guid {
    data1: 0x2f707ebb,
    data2: 0x4a1a,
    data3: 0x11d4,
    data4: [0x9a, 0x38, 0, 0x90, 0x27, 0x3f, 0xc1, 0x4d],
};

// UEFI PCI Root Bridge I/O protocol. Mem, Io and Pci are read/write pairs.
#[repr(C)]
struct RootBridgeIo {
    parent: Handle,
    poll: [usize; 2],
    access: [[usize; 2]; 3],
    copy_map_unmap: [usize; 3],
    allocate_free_flush: [usize; 3],
    attributes: [usize; 2],
    configuration: extern "efiapi" fn(*mut Self, *mut *const u8) -> Status,
    segment: u32,
}

fn collect(bs: &BootServices, handles: &[Handle]) -> Option<(u64, u64)> {
    let mut roots = Roots::default();
    'handles: for &handle in handles {
        let mut ptr: *mut c_void = null_mut();
        if (bs.handle_protocol)(handle, &ROOT_BRIDGE_IO, &mut ptr) != EFI_SUCCESS {
            return None;
        }
        let bridge = ptr.cast::<RootBridgeIo>();
        // SAFETY: a successful HandleProtocol supplies this interface until exit.
        let io = unsafe { bridge.as_ref()? };
        if io.segment != 0 {
            continue;
        }
        let mut cursor = null();
        if (io.configuration)(bridge, &mut cursor) != EFI_SUCCESS || cursor.is_null() {
            return None;
        }
        let mut found = false;
        // UEFI returns a sequence of ACPI QWord descriptors and an end tag.
        // Bound the walk even if firmware never supplies a terminator.
        for _ in 0..64 {
            // SAFETY: Configuration supplies the descriptor stream. Read only
            // the tag first since the terminating descriptor is two bytes.
            match unsafe { cursor.read() } {
                0x79 if found => continue 'handles,
                0x8a => {
                    if unsafe { cursor.add(1).cast::<u16>().read_unaligned() } != 43 {
                        return None;
                    }
                    let descriptor = unsafe { &*cursor.cast::<[u8; 46]>() };
                    if descriptor[3] == 2 {
                        roots.add(descriptor)?;
                        found = true;
                    }
                    cursor = unsafe { cursor.add(46) };
                }
                _ => return None,
            }
        }
        return None;
    }
    roots.encode()
}

pub fn roots(bs: &BootServices) -> (u64, u64) {
    let mut count = 0;
    let mut handles = null_mut();
    if (bs.locate_handle_buffer)(
        BY_PROTOCOL,
        &ROOT_BRIDGE_IO,
        null(),
        &mut count,
        &mut handles,
    ) != EFI_SUCCESS
        || handles.is_null()
    {
        return (0, 0);
    }
    // SAFETY: LocateHandleBuffer returned count handles. Free the array even
    // when one bridge cannot report a usable range.
    let result = collect(bs, unsafe { core::slice::from_raw_parts(handles, count) });
    (bs.free_pool)(handles.cast());
    result.unwrap_or_default()
}
