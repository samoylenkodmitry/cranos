//! Minimal UEFI guest probe for `scripts/test_windows_clock_boot.py`.
//!
//! Runs inside OVMF under CranOS's AMD SVM UEFI hypervisor (`svm_uefi.rs`), reads the wall-clock
//! time via UEFI `RuntimeServices::GetTime()`, directly reads CMOS ports `0x70`/`0x71` in both
//! BCD and binary modes, confirms guest clock-set writes are ignored, prints one line to COM1,
//! and halts.
#![no_std]
#![no_main]

use core::arch::asm;
use core::panic::PanicInfo;

#[repr(C)]
struct EfiTime {
    year: u16,
    month: u8,
    day: u8,
    hour: u8,
    minute: u8,
    second: u8,
    pad1: u8,
    nanosecond: u32,
    timezone: i16,
    daylight: u8,
    pad2: u8,
}

#[repr(C)]
struct EfiTableHeader {
    signature: u64,
    revision: u32,
    header_size: u32,
    crc32: u32,
    reserved: u32,
}

#[repr(C)]
struct EfiRuntimeServices {
    hdr: EfiTableHeader,
    get_time: unsafe extern "efiapi" fn(*mut EfiTime, *mut u8) -> usize,
}

#[repr(C)]
struct EfiSystemTable {
    hdr: EfiTableHeader,
    firmware_vendor: *const u16,
    firmware_revision: u32,
    console_in_handle: *mut u8,
    con_in: *mut u8,
    console_out_handle: *mut u8,
    con_out: *mut u8,
    std_err_handle: *mut u8,
    std_err: *mut u8,
    runtime_services: *const EfiRuntimeServices,
}

unsafe fn outb(port: u16, val: u8) {
    unsafe {
        asm!("out dx, al", in("dx") port, in("al") val, options(nomem, nostack, preserves_flags));
    }
}

unsafe fn inb(port: u16) -> u8 {
    let val: u8;
    unsafe {
        asm!("in al, dx", in("dx") port, out("al") val, options(nomem, nostack, preserves_flags));
    }
    val
}

fn com1_byte(b: u8) {
    unsafe {
        for _ in 0..10_000 {
            if (inb(0x3FD) & 0x20) != 0 {
                break;
            }
        }
        outb(0x3F8, b);
    }
}

fn com1_str(s: &str) {
    for &b in s.as_bytes() {
        com1_byte(b);
    }
}

fn com1_dec(mut n: u32, digits: usize) {
    let mut buf = [b'0'; 10];
    let mut i = digits;
    while i > 0 {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    for &b in &buf[..digits] {
        com1_byte(b);
    }
}

fn com1_hex2(v: u8) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    com1_byte(HEX[(v >> 4) as usize]);
    com1_byte(HEX[(v & 0x0F) as usize]);
}

fn com1_datetime(year: u32, month: u32, day: u32, hour: u32, minute: u32, second: u32) {
    com1_dec(year, 4);
    com1_byte(b'-');
    com1_dec(month, 2);
    com1_byte(b'-');
    com1_dec(day, 2);
    com1_byte(b' ');
    com1_dec(hour, 2);
    com1_byte(b':');
    com1_dec(minute, 2);
    com1_byte(b':');
    com1_dec(second, 2);
}

fn cmos_read(reg: u8) -> u8 {
    unsafe {
        outb(0x70, reg);
        inb(0x71)
    }
}

fn cmos_write(reg: u8, val: u8) {
    unsafe {
        outb(0x70, reg);
        outb(0x71, val);
    }
}

fn bcd(v: u8) -> u32 {
    u32::from(v >> 4) * 10 + u32::from(v & 0x0F)
}

fn read_cmos_fields(binary: bool) -> (u32, u32, u32, u32, u32, u32) {
    let dec = |v: u8| if binary { u32::from(v) } else { bcd(v) };
    let sec = dec(cmos_read(0x00));
    let min = dec(cmos_read(0x02));
    let hour = dec(cmos_read(0x04));
    let day = dec(cmos_read(0x07));
    let month = dec(cmos_read(0x08));
    let year = dec(cmos_read(0x09));
    let cent = dec(cmos_read(0x32));
    (cent * 100 + year, month, day, hour, min, sec)
}

#[unsafe(no_mangle)]
extern "efiapi" fn efi_main(_handle: *mut u8, st: *const EfiSystemTable) -> usize {
    let mut t = EfiTime {
        year: 0,
        month: 0,
        day: 0,
        hour: 0,
        minute: 0,
        second: 0,
        pad1: 0,
        nanosecond: 0,
        timezone: 0,
        daylight: 0,
        pad2: 0,
    };
    let status = unsafe { ((*(*st).runtime_services).get_time)(&mut t, core::ptr::null_mut()) };

    // Read CMOS in default BCD mode.
    cmos_write(0x0B, 0x02);
    let bcd_dt = read_cmos_fields(false);

    // Switch CMOS to binary mode via port 0x71 and read back.
    cmos_write(0x0B, 0x06);
    let regb_bin = cmos_read(0x0B);
    let bin_dt = read_cmos_fields(true);

    // Attempt to overwrite year; CranOS must ignore guest clock-set writes.
    cmos_write(0x09, 99);
    let after_write = read_cmos_fields(true);
    let ro_ok = after_write.0 == bin_dt.0;

    // Restore standard 24-hour BCD mode.
    cmos_write(0x0B, 0x02);

    com1_str("CLOCK_PROBE status=");
    com1_dec(status as u32, 1);
    com1_str(" uefi=");
    com1_datetime(
        u32::from(t.year),
        u32::from(t.month),
        u32::from(t.day),
        u32::from(t.hour),
        u32::from(t.minute),
        u32::from(t.second),
    );
    com1_str(" cmos_bcd=");
    com1_datetime(bcd_dt.0, bcd_dt.1, bcd_dt.2, bcd_dt.3, bcd_dt.4, bcd_dt.5);
    com1_str(" cmos_bin=");
    com1_datetime(bin_dt.0, bin_dt.1, bin_dt.2, bin_dt.3, bin_dt.4, bin_dt.5);
    com1_str(" regb_bin=");
    com1_hex2(regb_bin);
    com1_str(if ro_ok { " ro=ok\r\n" } else { " ro=fail\r\n" });

    loop {
        unsafe {
            asm!("cli; hlt", options(nomem, nostack));
        }
    }
}

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    com1_str("CLOCK_PROBE panic\r\n");
    loop {
        unsafe {
            asm!("cli; hlt", options(nomem, nostack));
        }
    }
}
