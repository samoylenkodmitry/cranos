//! UEFI guest for `scripts/test_stored_uefi_boot.py`.
//!
//! The program counts with a timer of the firmware. At each step it reads one block of its disk,
//! writes the new count there and prints one line to COM1. Between two steps the processor halts.
//! A guest that goes on from a stored copy prints the next count, not the first one.
#![no_std]
#![no_main]

use core::arch::asm;
use core::panic::PanicInfo;
use core::ptr::{null, null_mut};

type Handle = *mut u8;
type Status = usize;

const STEP_100NS: u64 = 2_000_000;
/// A reset inside a container starts the firmware, not the stored copy.
const RESET_AT: u64 = 80;
/// A block before the first partition. No file system uses it.
const BLOCK: u64 = 1000;
const HPET: *mut u64 = 0xFED0_0000 as *mut u64;
const TIME_REF_COUNT: u32 = 0x4000_0020;
const REFERENCE_TSC: u32 = 0x4000_0021;
const BLOCK_IO: [u8; 16] = [
    0x21, 0x5B, 0x4E, 0x96, 0x59, 0x64, 0xD2, 0x11, 0x8E, 0x39, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B,
];

#[repr(C)]
struct SystemTable {
    before: [u64; 11],
    runtime: *const RuntimeServices,
    boot: *const BootServices,
}

#[repr(C)]
struct RuntimeServices {
    header: [u64; 3],
    get_time: unsafe extern "efiapi" fn(*mut Time, *mut u8) -> Status,
    other: [usize; 9],
    reset_system: unsafe extern "efiapi" fn(u32, Status, usize, *const u8) -> !,
}

#[repr(C)]
struct BootServices {
    header: [u64; 3],
    memory: [usize; 7],
    create_event: unsafe extern "efiapi" fn(u32, usize, usize, *const u8, *mut Handle) -> Status,
    set_timer: unsafe extern "efiapi" fn(Handle, u32, u64) -> Status,
    wait_for_event: unsafe extern "efiapi" fn(usize, *const Handle, *mut usize) -> Status,
    events: [usize; 6],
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
    write: unsafe extern "efiapi" fn(*const BlockIo, u32, u64, usize, *const u8) -> Status,
    flush: unsafe extern "efiapi" fn(*const BlockIo) -> Status,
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

#[repr(C)]
#[derive(Default)]
struct Time {
    year: u16,
    month: u8,
    day: u8,
    hour: u8,
    minute: u8,
    second: u8,
    rest: [u8; 9],
}

#[repr(C, align(4096))]
struct Sector([u64; 64]);

unsafe fn outb(port: u16, val: u8) {
    unsafe { asm!("out dx, al", in("dx") port, in("al") val, options(nomem, nostack, preserves_flags)) };
}

unsafe fn inb(port: u16) -> u8 {
    let val: u8;
    unsafe { asm!("in al, dx", in("dx") port, out("al") val, options(nomem, nostack, preserves_flags)) };
    val
}

unsafe fn ind(port: u16) -> u32 {
    let val: u32;
    unsafe { asm!("in eax, dx", in("dx") port, out("eax") val, options(nomem, nostack, preserves_flags)) };
    val
}

unsafe fn outd(port: u16, val: u32) {
    unsafe { asm!("out dx, eax", in("dx") port, in("eax") val, options(nomem, nostack, preserves_flags)) };
}

unsafe fn wrmsr(msr: u32, val: u64) {
    unsafe { asm!("wrmsr", in("ecx") msr, in("eax") val as u32, in("edx") (val >> 32) as u32, options(nostack, preserves_flags)) };
}

/// The time that a guest computes itself from the page of the host.
unsafe fn page_time(page: *const u64) -> u64 {
    let (scale, offset) = unsafe { (page.add(1).read_volatile(), page.add(2).read_volatile()) };
    let counter = u128::from(unsafe { core::arch::x86_64::_rdtsc() });
    (((counter * u128::from(scale)) >> 64) as u64).wrapping_add(offset)
}

unsafe fn rdmsr(msr: u32) -> u64 {
    let (lo, hi): (u32, u32);
    unsafe { asm!("rdmsr", in("ecx") msr, out("eax") lo, out("edx") hi, options(nomem, nostack, preserves_flags)) };
    (u64::from(hi) << 32) | u64::from(lo)
}

fn put(text: &str) {
    for b in text.bytes() {
        unsafe {
            while inb(0x3FD) & 0x20 == 0 {}
            outb(0x3F8, b);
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

/// The port of the ACPI timer. The firmware has set it in the LPC bridge.
fn pm_timer_port() -> u16 {
    unsafe {
        outd(0xCF8, 0x8000_F840);
        (ind(0xCFC) as u16 & 0xFF80) + 8
    }
}

fn check(what: &str, status: Status) {
    if status != 0 {
        put("STORED_PROBE failed: ");
        put(what);
        put_number(" status=", status as u64 & 0xFFFF);
        put("\r\n");
        stop();
    }
}

fn stop() -> ! {
    loop {
        unsafe { asm!("cli; hlt", options(nomem, nostack)) };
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
    let (boot, runtime) = unsafe { (&*(*st).boot, &*(*st).runtime) };
    let born = unsafe { core::arch::x86_64::_rdtsc() };
    put_number("STORED_PROBE start born=", born);
    put("\r\n");
    unsafe {
        check("watchdog", (boot.set_watchdog)(0, 0, 0, null()));
        let disk = whole_disk(boot);
        let media = (*disk.media).id;
        let pm_port = pm_timer_port();
        let (mut timer, mut index) = (null_mut(), 0usize);
        check("event", (boot.create_event)(0x8000_0000, 0, 0, null(), &mut timer));
        check("timer", (boot.set_timer)(timer, 1, STEP_100NS));
        // The firmware leaves the counter of the HPET stopped.
        HPET.add(0x10 / 8).write_volatile(1);

        let page = Sector([0; 64]);
        wrmsr(REFERENCE_TSC, page.0.as_ptr() as u64 | 1);

        // Each step writes another place of this memory and checks all the places before it.
        let mut notes = [0u64; 1024];
        let mut sector = Sector([0; 64]);
        let mut n = 0u64;
        loop {
            check("wait", (boot.wait_for_event)(1, &timer, &mut index));
            n += 1;
            check("read", (disk.read)(disk, media, BLOCK, 512, sector.0.as_mut_ptr().cast()));
            let on_disk = sector.0[0];
            sector.0 = [n; 64];
            check("write", (disk.write)(disk, media, BLOCK, 512, sector.0.as_ptr().cast()));
            check("flush", (disk.flush)(disk));
            let wrong = (1..n).any(|i| notes[(i % 1024) as usize] != i ^ born);
            notes[(n % 1024) as usize] = n ^ born;
            let mut time = Time::default();
            check("clock", (runtime.get_time)(&mut time, null_mut()));

            put_number("STORED_PROBE n=", n);
            put_number(" born=", born);
            put_number(" disk=", on_disk);
            put_number(" memory_wrong=", u64::from(wrong));
            put_number(" tsc=", core::arch::x86_64::_rdtsc());
            put_number(" hpet=", HPET.add(0xF0 / 8).read_volatile());
            put_number(" pm=", u64::from(ind(pm_port)));
            put_number(" ref=", rdmsr(TIME_REF_COUNT));
            put_number(" page=", page_time(page.0.as_ptr()));
            put_number(" clock=", u64::from(time.hour) * 3600 + u64::from(time.minute) * 60 + u64::from(time.second));
            put("\r\n");
            if n == RESET_AT {
                (runtime.reset_system)(1, 0, 0, null());
            }
        }
    }
}

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    put("STORED_PROBE panic\r\n");
    stop()
}
