//! UEFI guest for `scripts/test_stored_uefi_boot.py`.
//!
//! The program counts with a timer of the firmware. At each step it reads one block of its disk,
//! writes the new count there and prints one line to COM1. Between two steps the processor halts.
//! A guest that goes on from a stored copy prints the next count, not the first one.
//!
//! With the text `WORK` in the block after the count the processor never halts. It works with values in
//! all its registers between two steps and stops the program when one of them changes.
//!
//! With the text `TWO` after it a second processor takes part, see `uefi_second_processor.rs`. With `DEAD` or
//! `SPIN` the second processor starts and then never answers again. With `WAIT` it reads the clock without a rest
//! while the first processor reads a new block of the disk at each step. With `REST` the two processors wake each
//! other after long rests without a timer.
#![no_std]
#![no_main]
#![feature(abi_x86_interrupt)]

use core::arch::asm;
use core::panic::PanicInfo;
use core::ptr::{null, null_mut};

#[path = "uefi_second_processor.rs"]
mod second_processor;

type Handle = *mut u8;
type Status = usize;

const STEP_100NS: u64 = 2_000_000;
/// A reset inside a container starts the firmware, not the stored copy. A guest with the text `WORK` or `LONG` has none.
const RESET_AT: u64 = 80;
/// A block before the first partition. No file system uses it.
const BLOCK: u64 = 1000;
/// Blocks that nobody else reads.
const FAR: u64 = 400_000;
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
    levels: [usize; 2],
    allocate_pages: unsafe extern "efiapi" fn(u32, u32, usize, *mut u64) -> Status,
    memory: [usize; 4],
    create_event: unsafe extern "efiapi" fn(u32, usize, usize, *const u8, *mut Handle) -> Status,
    set_timer: unsafe extern "efiapi" fn(Handle, u32, u64) -> Status,
    wait_for_event: unsafe extern "efiapi" fn(usize, *const Handle, *mut usize) -> Status,
    events: [usize; 2],
    check_event: unsafe extern "efiapi" fn(Handle) -> Status,
    protocols: [usize; 3],
    handle_protocol: unsafe extern "efiapi" fn(Handle, *const [u8; 16], *mut *const BlockIo) -> Status,
    images: [usize; 12],
    set_watchdog: unsafe extern "efiapi" fn(usize, u64, usize, *const u16) -> Status,
    drivers: [usize; 6],
    locate_handles:
        unsafe extern "efiapi" fn(u32, *const [u8; 16], *const u8, *mut usize, *mut *const Handle) -> Status,
    locate_protocol: unsafe extern "efiapi" fn(*const [u8; 16], *const u8, *mut *const u8) -> Status,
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

/// Works for a while with a value in each free register. The processor leaves the guest at each `cpuid`.
/// Returns the number of the registers that lost their value.
unsafe fn work(seed: u64) -> u64 {
    let values: [u64; 32] = core::array::from_fn(|i| seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(i as u32 * 2) ^ i as u64);
    let mut after = [0u64; 32];
    let mut numbers = [0u64; 7];
    unsafe {
        asm!(
            "push rbx",
            "push rbp",
            "movdqu xmm0, [rsi]", "movdqu xmm1, [rsi+16]", "movdqu xmm2, [rsi+32]", "movdqu xmm3, [rsi+48]",
            "movdqu xmm4, [rsi+64]", "movdqu xmm5, [rsi+80]", "movdqu xmm6, [rsi+96]", "movdqu xmm7, [rsi+112]",
            "movdqu xmm8, [rsi+128]", "movdqu xmm9, [rsi+144]", "movdqu xmm10, [rsi+160]", "movdqu xmm11, [rsi+176]",
            "movdqu xmm12, [rsi+192]", "movdqu xmm13, [rsi+208]", "movdqu xmm14, [rsi+224]", "movdqu xmm15, [rsi+240]",
            "mov r9, [rsi]", "mov r10, [rsi+8]", "mov r11, [rsi+16]", "mov r12, [rsi+24]",
            "mov r13, [rsi+32]", "mov r14, [rsi+40]", "mov rbp, [rsi+48]",
            "mov r15d, 300",
            "2:",
            "xor eax, eax",
            "xor ecx, ecx",
            "cpuid",
            "mov ecx, 2000",
            "3:",
            "dec ecx",
            "jnz 3b",
            "dec r15d",
            "jnz 2b",
            "movdqu [rdi], xmm0", "movdqu [rdi+16], xmm1", "movdqu [rdi+32], xmm2", "movdqu [rdi+48], xmm3",
            "movdqu [rdi+64], xmm4", "movdqu [rdi+80], xmm5", "movdqu [rdi+96], xmm6", "movdqu [rdi+112], xmm7",
            "movdqu [rdi+128], xmm8", "movdqu [rdi+144], xmm9", "movdqu [rdi+160], xmm10", "movdqu [rdi+176], xmm11",
            "movdqu [rdi+192], xmm12", "movdqu [rdi+208], xmm13", "movdqu [rdi+224], xmm14", "movdqu [rdi+240], xmm15",
            "mov [r8], r9", "mov [r8+8], r10", "mov [r8+16], r11", "mov [r8+24], r12",
            "mov [r8+32], r13", "mov [r8+40], r14", "mov [r8+48], rbp",
            "pop rbp",
            "pop rbx",
            in("rsi") values.as_ptr(), in("rdi") after.as_mut_ptr(), in("r8") numbers.as_mut_ptr(),
            out("rax") _, out("rcx") _, out("rdx") _, out("r9") _, out("r10") _, out("r11") _, out("r12") _,
            out("r13") _, out("r14") _, out("r15") _,
            out("xmm0") _, out("xmm1") _, out("xmm2") _, out("xmm3") _, out("xmm4") _, out("xmm5") _, out("xmm6") _,
            out("xmm7") _, out("xmm8") _, out("xmm9") _, out("xmm10") _, out("xmm11") _, out("xmm12") _,
            out("xmm13") _, out("xmm14") _, out("xmm15") _,
        );
    }
    let wrong = |one: &[u64], two: &[u64]| one.iter().zip(two).filter(|(a, b)| a != b).count() as u64;
    wrong(&values, &after) + wrong(&values[..7], &numbers)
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
        check("read", (disk.read)(disk, media, BLOCK + 1, 512, sector.0.as_mut_ptr().cast()));
        let works = sector.0[0] == u64::from_le_bytes(*b"WORK\0\0\0\0");
        let resets = !works && sector.0[0] != u64::from_le_bytes(*b"LONG\0\0\0\0");
        let two = sector.0[1] == second_processor::WANTED;
        let waits = sector.0[1] == u64::from_le_bytes(*b"WAIT\0\0\0\0");
        let rests = sector.0[1] == u64::from_le_bytes(*b"REST\0\0\0\0");
        second_processor::lose(boot, &sector.0[1].to_le_bytes());
        let mut both = if two { second_processor::Both::new(boot, works) } else { None };
        loop {
            if works {
                while (boot.check_event)(timer) != 0 {
                    check("work", work(n + 1) as Status);
                }
            } else {
                check("wait", (boot.wait_for_event)(1, &timer, &mut index));
            }
            n += 1;
            if let Some(both) = &mut both {
                both.step(n);
            }
            if rests {
                second_processor::rest_in_turns(n);
            }
            if waits {
                second_processor::beside(n, || {
                    check("far read", (disk.read)(disk, media, FAR + n * 1000, 512, sector.0.as_mut_ptr().cast()));
                });
            }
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
            if n == RESET_AT && resets {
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
