//! UEFI guest for `scripts/test_windows_settings_boot.py`.
//!
//! The program reads each whole disk of its computer and counts some texts on it. The settings of a
//! container of Windows lie there when a program of the guest looks for them.
#![no_std]
#![no_main]

use core::arch::asm;
use core::panic::PanicInfo;
use core::ptr::null;

type Handle = *mut u8;
type Status = usize;

const BLOCK_IO: [u8; 16] = [
    0x21, 0x5B, 0x4E, 0x96, 0x59, 0x64, 0xD2, 0x11, 0x8E, 0x39, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B,
];
const PIECE: usize = 1 << 20;
/// The longest text. It can cross the border of two pieces.
const KEEP: usize = 64;
/// The program lies on a disk too. So it holds each text with every byte changed by [`HIDE`].
const HIDE: u8 = 0x80;

const fn hidden<const N: usize>(text: &[u8; N]) -> [u8; N] {
    let mut out = *text;
    let mut at = 0;
    while at < N {
        out[at] ^= HIDE;
        at += 1;
    }
    out
}

static SHELL: [u8; 26] = hidden(b":\0\\\0C\0R\0A\0N\0O\0S\0.\0E\0X\0E\0\0\0");
static EXPLORER: [u8; 26] = hidden(b"e\0x\0p\0l\0o\0r\0e\0r\0.\0e\0x\0e\0\0\0");
static LETTER: [u8; 14] = hidden(b"\\DosDevices\\Z:");
static PLACE: [u8; 24] = hidden(b"DMIO:ID:CranOS WinAgent1");
static UPDATE: [u8; 12] = hidden(b"NoAutoUpdate");
static MAINTENANCE: [u8; 19] = hidden(b"MaintenanceDisabled");
static SERVICE: [u8; 18] = hidden(b"-\0s\0e\0r\0v\0i\0c\0e\0\0\0");
static AGENT: [u8; 11] = hidden(b"CRANOS  EXE");

#[repr(C)]
struct SystemTable {
    before: [u64; 11],
    runtime: usize,
    boot: *const BootServices,
}

#[repr(C)]
struct BootServices {
    header: [u64; 3],
    memory: [usize; 7],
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
    read: unsafe extern "efiapi" fn(*const BlockIo, u32, u64, usize, *mut u8) -> Status,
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
    align: u32,
    last_block: u64,
}

#[repr(C, align(4096))]
struct Buffer([u8; KEEP + PIECE]);
static mut BUFFER: Buffer = Buffer([0; KEEP + PIECE]);

fn put(text: &str) {
    for b in text.bytes() {
        unsafe {
            loop {
                let ready: u8;
                asm!("in al, dx", in("dx") 0x3FDu16, out("al") ready, options(nomem, nostack));
                if ready & 0x20 != 0 {
                    break;
                }
            }
            asm!("out dx, al", in("dx") 0x3F8u16, in("al") b, options(nomem, nostack));
        }
    }
}

fn put_number(name: &str, mut value: u64) {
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

/// How many times the text begins in the first `end` bytes.
fn count(bytes: &[u8], end: usize, text: &[u8]) -> u64 {
    let first = text[0] ^ HIDE;
    let mut found = 0;
    for at in 0..end {
        if bytes[at] == first && text.iter().enumerate().all(|(i, &one)| bytes[at + i] == one ^ HIDE) {
            found += 1;
        }
    }
    found
}

unsafe fn look(disk: &BlockIo, index: u64) {
    let texts: [(&str, &[u8]); 8] = [
        (" shell=", &SHELL),
        (" explorer=", &EXPLORER),
        (" letter=", &LETTER),
        (" place=", &PLACE),
        (" update=", &UPDATE),
        (" maintenance=", &MAINTENANCE),
        (" service=", &SERVICE),
        (" agent=", &AGENT),
    ];
    let media = unsafe { &*disk.media };
    let sectors = media.last_block + 1;
    let bytes = unsafe { &mut (*(&raw mut BUFFER)).0 };
    bytes.fill(0);
    let mut found = [0; 8];
    let mut at = 0;
    while at < sectors {
        let now = (sectors - at).min((PIECE / 512) as u64) as usize * 512;
        let status = unsafe { (disk.read)(disk, media.id, at, now, bytes[KEEP..].as_mut_ptr()) };
        if status != 0 {
            put_number("SETTINGS_PROBE failed at sector ", at);
            put("\r\n");
            stop();
        }
        for (sum, (_, text)) in found.iter_mut().zip(&texts) {
            *sum += count(bytes, now, text);
        }
        bytes.copy_within(now..now + KEEP, 0);
        at += (now / 512) as u64;
    }
    put_number("SETTINGS_PROBE disk=", index);
    put_number(" mib=", sectors / 2048);
    for (sum, (name, _)) in found.iter().zip(&texts) {
        put_number(name, *sum);
    }
    put("\r\n");
}

fn stop() -> ! {
    loop {
        unsafe { asm!("cli; hlt", options(nomem, nostack)) };
    }
}

#[unsafe(no_mangle)]
extern "efiapi" fn efi_main(_handle: Handle, st: *const SystemTable) -> Status {
    unsafe {
        let boot = &*(*st).boot;
        (boot.set_watchdog)(0, 0, 0, null());
        let (mut count, mut handles) = (0usize, null::<Handle>());
        (boot.locate_handles)(2, &BLOCK_IO, null(), &mut count, &mut handles);
        let mut index = 0;
        for i in 0..count {
            let mut io = null::<BlockIo>();
            if (boot.handle_protocol)(*handles.add(i), &BLOCK_IO, &mut io) != 0 {
                continue;
            }
            let media = &*(*io).media;
            if media.present && !media.partition && media.block_size == 512 {
                look(&*io, index);
                index += 1;
            }
        }
        put_number("SETTINGS_PROBE disks=", index);
        put("\r\n");
    }
    stop()
}

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    put("SETTINGS_PROBE panic\r\n");
    stop()
}
