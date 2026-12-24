//! The variable of the firmware for the key of [`cranos_boot_info::board_key`].

use core::ffi::c_void;

use cranos_boot_info::board_key::{self, ATTRIBUTES, BUFFER, BoardKey, Found, LEN, NAME, Retired, VENDOR, Variable};

use crate::uefi::{BootServices, EFI_NOT_FOUND, EFI_SUCCESS, Guid, RuntimeServices, SystemTable};
use crate::{ascii_to_utf16, firmware_random};

const GUID: Guid = Guid { data1: VENDOR.0, data2: VENDOR.1, data3: VENDOR.2, data4: VENDOR.3 };

struct Firmware<'a>(&'a RuntimeServices);

impl Variable for Firmware<'_> {
    fn read(&mut self, out: &mut [u8; BUFFER]) -> Found {
        let (mut name, mut attributes, mut len) = ([0; 64], 0, out.len());
        let data = out.as_mut_ptr() as *mut c_void;
        match (self.0.get_variable)(ascii_to_utf16(NAME, &mut name), &GUID, &mut attributes, &mut len, data) {
            EFI_SUCCESS => Found::Variable(len, attributes),
            EFI_NOT_FOUND => Found::Nothing,
            _ => Found::Unknown,
        }
    }

    fn write(&mut self, data: &[u8; LEN]) -> bool {
        let mut name = [0; 64];
        let data = data.as_ptr() as *const c_void;
        (self.0.set_variable)(ascii_to_utf16(NAME, &mut name), &GUID, ATTRIBUTES, LEN, data) == EFI_SUCCESS
    }
}

/// Reads the key of this computer. The first start makes it.
pub fn obtain(bs: &BootServices, st: &SystemTable, retired: &[Retired]) -> BoardKey {
    // SAFETY: the firmware gives this table until the end of the boot services.
    let Some(services) = (unsafe { st.runtime_services.as_ref() }) else { return BoardKey::NONE };
    board_key::obtain(&mut Firmware(services), retired, || {
        let firmware = firmware_random(bs);
        let times = core::array::from_fn(|_| {
            (bs.stall)(20);
            // SAFETY: each processor of this architecture has the counter.
            unsafe { core::arch::x86_64::_rdtsc() }
        });
        board_key::mix(processor_random(), firmware.bytes(), &times)
    })
}

fn processor_random() -> Option<[u64; 8]> {
    const RDRAND: u32 = 1 << 30;
    if core::arch::x86_64::__cpuid(1).ecx & RDRAND == 0 {
        return None;
    }
    let mut words = [0; 8];
    for word in &mut words {
        let mut good = 0u8;
        for _ in 0..16 {
            // SAFETY: the processor has the instruction.
            unsafe {
                core::arch::asm!("rdrand {word}", "setc {good}", word = out(reg) *word, good = out(reg_byte) good,
                    options(nomem, nostack));
            }
            if good != 0 {
                break;
            }
        }
        if good == 0 {
            return None;
        }
    }
    Some(words)
}
