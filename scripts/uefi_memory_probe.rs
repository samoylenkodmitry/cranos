//! UEFI guest for `scripts/test_guest_memory_boot.py`.
//!
//! The program takes all free memory of its computer. It writes a number into each piece of 2 MiB. Every
//! second piece gets its data from the disk, so a device and not the processor asks for the memory. At
//! the end the program compares each piece.
#![no_std]
#![no_main]

use core::arch::asm;
use core::panic::PanicInfo;
use core::ptr::{null, null_mut};

type Handle = *mut u8;
type Status = usize;

const PIECE: usize = 2 << 20;
const PIECE_PAGES: usize = PIECE / 4096;
const MAX_PIECES: usize = 4096;
/// Blocks before the first partition. The test fills them.
const FIRST_BLOCK: u64 = 1024;
const BLOCKS: u64 = 64;
const BLOCK_IO: [u8; 16] = [
    0x21, 0x5B, 0x4E, 0x96, 0x59, 0x64, 0xD2, 0x11, 0x8E, 0x39, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B,
];

#[repr(C)]
struct SystemTable {
    before: [u64; 11],
    runtime: usize,
    boot: *const BootServices,
}

#[repr(C)]
struct BootServices {
    header: [u64; 3],
    priority: [usize; 2],
    allocate_pages: unsafe extern "efiapi" fn(u32, u32, usize, *mut usize) -> Status,
    memory: [usize; 4],
    events: [usize; 9],
    handle_protocol: unsafe extern "efiapi" fn(Handle, *const [u8; 16], *mut *const BlockIo) -> Status,
    images: [usize; 12],
    set_watchdog: unsafe extern "efiapi" fn(usize, u64, usize, *const u16) -> Status,
    drivers: [usize; 6],
    locate_handles:
        unsafe extern "efiapi" fn(u32, *const [u8; 16], *const u8, *mut usize, *mut *const Handle) -> Status,
}

#[repr(C)]
struct BlockIo {
    revision: u64,
    media: *const Media,
    reset: usize,
    read: unsafe extern "efiapi" fn(*const BlockIo, u32, u64, usize, *mut u64) -> Status,
}

#[repr(C)]
struct Media {
    id: u32,
    removable: bool,
    present: bool,
    partition: bool,
    read_only: bool,
    write_cache: bool,
    block_size: u32,
}

fn put(text: &str) {
    for b in text.bytes() {
        unsafe {
            loop {
                let ready: u8;
                asm!("in al, dx", in("dx") 0x3FDu16, out("al") ready, options(nomem, nostack, preserves_flags));
                if ready & 0x20 != 0 {
                    break;
                }
            }
            asm!("out dx, al", in("dx") 0x3F8u16, in("al") b, options(nomem, nostack, preserves_flags));
        }
    }
}

fn put_number(name: &str, mut value: usize) {
    let mut digits = [0u8; 20];
    let mut at = digits.len();
    loop {
        at -= 1;
        digits[at] = b'0' + (value % 10) as u8;
        value /= 10;
        if value == 0 {
            break;
        }
    }
    put(name);
    put(core::str::from_utf8(&digits[at..]).unwrap_or("?"));
}

fn stop() -> ! {
    loop {
        unsafe { asm!("cli; hlt", options(nomem, nostack)) };
    }
}

fn check(what: &str, status: Status) {
    if status != 0 {
        put("MEMORY_PROBE failed: ");
        put(what);
        put_number(" status=", status & 0xFFFF);
        put("\r\n");
        stop();
    }
}

unsafe fn whole_disk(boot: &BootServices) -> &'static BlockIo {
    let (mut count, mut handles) = (0usize, null::<Handle>());
    check("disks", unsafe { (boot.locate_handles)(2, &BLOCK_IO, null(), &mut count, &mut handles) });
    for i in 0..count {
        let mut io = null::<BlockIo>();
        if unsafe { (boot.handle_protocol)(*handles.add(i), &BLOCK_IO, &mut io) } != 0 {
            continue;
        }
        let media = unsafe { &*(*io).media };
        if media.present && !media.partition && !media.read_only && media.block_size == 512 {
            return unsafe { &*io };
        }
    }
    check("no disk", 1);
    stop()
}

#[unsafe(no_mangle)]
extern "efiapi" fn efi_main(_handle: Handle, st: *const SystemTable) -> Status {
    static mut PIECES: [*mut u64; MAX_PIECES] = [null_mut(); MAX_PIECES];
    let boot = unsafe { &*(*st).boot };
    let pieces = &raw mut PIECES;
    unsafe {
        check("watchdog", (boot.set_watchdog)(0, 0, 0, null()));
        let disk = whole_disk(boot);
        let media = (*disk.media).id;
        let mut count = 0;
        while count < MAX_PIECES {
            let mut at = 0usize;
            if (boot.allocate_pages)(0, 2, PIECE_PAGES, &mut at) != 0 {
                break;
            }
            (*pieces)[count] = at as *mut u64;
            count += 1;
        }
        put_number("MEMORY_PROBE pieces=", count);
        put("\r\n");
        for i in 0..count {
            let piece = (*pieces)[i];
            if i % 2 == 0 {
                piece.write_volatile(i as u64);
            } else {
                check("read", (disk.read)(disk, media, FIRST_BLOCK + i as u64 % BLOCKS, 512, piece));
            }
            if i % 32 == 31 {
                put_number("MEMORY_PROBE filled=", i + 1);
                put("\r\n");
            }
        }
        let mut wrong = 0;
        for i in 0..count {
            let want = if i % 2 == 0 { i as u64 } else { 0xD15C_0000 + i as u64 % BLOCKS };
            wrong += usize::from((*pieces)[i].read_volatile() != want);
        }
        put_number("MEMORY_PROBE done=", count);
        put_number(" wrong=", wrong);
        put("\r\n");
    }
    stop()
}

#[panic_handler]
fn panic(_: &PanicInfo) -> ! {
    put("MEMORY_PROBE panic\r\n");
    stop()
}
