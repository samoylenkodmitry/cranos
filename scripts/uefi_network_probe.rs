//! UEFI guest for `scripts/test_uefi_network_boot.py`.
//!
//! The program drives the network card without the firmware. Again and again it asks CranOS for the
//! address of the gateway and sends one packet of each kind to addresses outside the computer.
//! It prints to COM1 how many packets it sent and how many it got. Without a card it says so.
//! After [`COUNTED`] packets it sleeps without a timer and sends each packet of `scripts/test_guest_packet_boot.py`
//! back.
#![no_std]
#![no_main]

use core::arch::{asm, global_asm};
use core::panic::PanicInfo;
use core::sync::atomic::{Ordering, fence};

const CARD: u32 = 0x8000_0000 | (5 << 11);
const RINGS: usize = 8;
const COUNTED: u64 = 640;
/// The beginning of each packet that the guest sends back. A number of four bytes follows.
const MARK: [u8; 6] = *b"packet";
const VECTOR: usize = 0x51;
/// The line of the card, see the ACPI tables of CranOS.
const CARD_LINE: u32 = 16;
const IOAPIC: *mut u32 = 0xFEC0_0000 as *mut u32;
const LAPIC: *mut u32 = 0xFEE0_0000 as *mut u32;
const GUEST: [u8; 4] = [10, 77, 0, 2];
const GATEWAY: [u8; 4] = [10, 77, 0, 1];
const GUEST_MAC: [u8; 6] = [0x52, 0x54, 0x00, 0x12, 0x34, 0x56];
const GATEWAY_MAC: [u8; 6] = [0x52, 0x54, 0x00, 0x00, 0x77, 0x01];
const EVERYBODY: [u8; 6] = [0xFF; 6];
/// A question for the address of example.com.
const DNS: [u8; 29] = *b"\x12\x34\x01\x00\x00\x01\x00\x00\x00\x00\x00\x00\x07example\x03com\x00\x00\x01\x00\x01";

#[repr(C, align(4096))]
struct Card {
    send: [[u64; 2]; RINGS],
    receive: [[u64; 2]; RINGS],
    frame: [u8; 2048],
    buffers: [[u8; 2048]; RINGS],
}

static mut MEMORY: Card = Card {
    send: [[0; 2]; RINGS],
    receive: [[0; 2]; RINGS],
    frame: [0; 2048],
    buffers: [[0; 2048]; RINGS],
};

static mut INTERRUPTS: [[u64; 2]; 256] = [[0; 2]; 256];

// Takes the reason from the card, so the line falls, and ends the interrupt.
global_asm!(
    ".globl card_interrupt",
    "card_interrupt:",
    "push rax",
    "mov rax, qword ptr [rip + CARD_REASON]",
    "mov eax, dword ptr [rax]",
    "mov eax, 0xFEE000B0",
    "mov dword ptr [rax], 0",
    "pop rax",
    "iretq",
);

unsafe extern "C" {
    fn card_interrupt();
}

#[unsafe(no_mangle)]
static mut CARD_REASON: u64 = 0;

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

fn config(register: u32) -> u32 {
    unsafe {
        outd(0xCF8, CARD | register);
        ind(0xCFC)
    }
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

fn sum(parts: &[&[u8]]) -> u16 {
    let mut total = 0u32;
    for part in parts {
        for pair in part.chunks(2) {
            total += u32::from(u16::from_be_bytes([pair[0], *pair.get(1).unwrap_or(&0)]));
        }
    }
    while total > 0xFFFF {
        total = (total & 0xFFFF) + (total >> 16);
    }
    !(total as u16)
}

fn arp(frame: &mut [u8]) -> usize {
    frame[..6].copy_from_slice(&EVERYBODY);
    frame[6..12].copy_from_slice(&GUEST_MAC);
    frame[12..22].copy_from_slice(&[8, 6, 0, 1, 8, 0, 6, 4, 0, 1]);
    frame[22..28].copy_from_slice(&GUEST_MAC);
    frame[28..32].copy_from_slice(&GUEST);
    frame[38..42].copy_from_slice(&GATEWAY);
    60
}

/// One IPv4 packet. The protocol 17 is UDP and 6 is the first packet of a TCP connection.
fn ipv4(frame: &mut [u8], to: [u8; 4], protocol: u8, port: u16, body: &[u8]) -> usize {
    let head = if protocol == 17 { 8 } else { 20 };
    let size = head + body.len();
    frame[..6].copy_from_slice(if to[3] == 255 { &EVERYBODY } else { &GATEWAY_MAC });
    frame[6..12].copy_from_slice(&GUEST_MAC);
    frame[12..14].copy_from_slice(&[8, 0]);
    let (ip, rest) = frame[14..].split_at_mut(20);
    ip.copy_from_slice(&[0x45, 0, 0, 0, 0, 1, 0, 0, 64, protocol, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    ip[2..4].copy_from_slice(&((20 + size) as u16).to_be_bytes());
    ip[12..16].copy_from_slice(&GUEST);
    ip[16..20].copy_from_slice(&to);
    let check = sum(&[ip]);
    ip[10..12].copy_from_slice(&check.to_be_bytes());
    let packet = &mut rest[..size];
    packet[..2].copy_from_slice(&50_000u16.to_be_bytes());
    packet[2..4].copy_from_slice(&port.to_be_bytes());
    packet[head..].copy_from_slice(body);
    let check_at = if protocol == 17 {
        packet[4..6].copy_from_slice(&(size as u16).to_be_bytes());
        6
    } else {
        packet[7] = 1;
        packet[12..16].copy_from_slice(&[0x50, 0x02, 0x20, 0x00]);
        16
    };
    let check = sum(&[&GUEST, &to, &[0, protocol], &(size as u16).to_be_bytes(), packet]);
    packet[check_at..check_at + 2].copy_from_slice(&check.to_be_bytes());
    (34 + size).max(60)
}

/// A question to all routers of the network. A system with IPv6 sends it at its start.
fn ipv6(frame: &mut [u8]) -> usize {
    frame[..6].copy_from_slice(&[0x33, 0x33, 0, 0, 0, 2]);
    frame[6..12].copy_from_slice(&GUEST_MAC);
    frame[12..22].copy_from_slice(&[0x86, 0xDD, 0x60, 0, 0, 0, 0, 8, 58, 255]);
    let from = [0xFE, 0x80, 0, 0, 0, 0, 0, 0, 0x50, 0x54, 0, 0xFF, 0xFE, 0x12, 0x34, 0x56];
    let to = [0xFF, 0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2];
    frame[22..38].copy_from_slice(&from);
    frame[38..54].copy_from_slice(&to);
    let check = sum(&[&from, &to, &[0, 8, 0, 58], &[133, 0, 0, 0, 0, 0, 0, 0]]);
    frame[54] = 133;
    frame[56..58].copy_from_slice(&check.to_be_bytes());
    62
}

fn build(kind: u64, frame: &mut [u8]) -> usize {
    frame.fill(0);
    match kind {
        0 => arp(frame),
        1 => ipv4(frame, GATEWAY, 17, 53, &DNS),
        2 => ipv4(frame, [192, 0, 2, 53], 17, 53, &DNS),
        3 => ipv4(frame, [1, 1, 1, 1], 6, 443, &[]),
        4 => ipv4(frame, [255; 4], 17, 137, b"broadcast"),
        5 => ipv4(frame, [10, 77, 0, 255], 17, 137, b"broadcast"),
        6 => ipv4(frame, [224, 0, 0, 251], 17, 5353, b"multicast"),
        _ => ipv6(frame),
    }
}

fn stop() -> ! {
    loop {
        unsafe { asm!("cli; hlt", options(nomem, nostack)) };
    }
}

/// Only the card wakes the processor from here on.
unsafe fn listen(card: *mut u32) {
    #[repr(C, packed)]
    struct Table {
        limit: u16,
        base: u64,
    }
    let mut table = Table { limit: 0, base: 0 };
    let (code, base_low, _base_high): (u16, u32, u32);
    unsafe {
        asm!("cli", "sidt [{}]", in(reg) &mut table, options(nostack));
        asm!("mov {:x}, cs", out(reg) code, options(nomem, nostack));
        asm!("rdmsr", in("ecx") 0x1B, out("eax") base_low, out("edx") _base_high, options(nomem, nostack));
        if base_low & (1 << 10) != 0 {
            put("NETWORK_PROBE failed: the interrupt controller has another mode\r\n");
            stop();
        }
        let own = &raw mut INTERRUPTS;
        let known = (usize::from(table.limit) + 1) / 16;
        core::ptr::copy_nonoverlapping(table.base as *const [u64; 2], own.cast(), known.min(256));
        let entry = card_interrupt as *const () as u64;
        (*own)[VECTOR] = [
            (entry & 0xFFFF) | (u64::from(code) << 16) | (0x8E << 40) | ((entry >> 16 & 0xFFFF) << 48),
            entry >> 32,
        ];
        table = Table { limit: 4095, base: own as u64 };
        asm!("lidt [{}]", in(reg) &table, options(nostack));
        CARD_REASON = card.add(0xC0 / 4) as u64;
        // No timer. The line of the card is level triggered.
        let timer = LAPIC.add(0x320 / 4);
        timer.write_volatile(timer.read_volatile() | (1 << 16));
        for (register, value) in [(0x11, LAPIC.add(0x20 / 4).read_volatile()), (0x10, VECTOR as u32 | (1 << 15))] {
            IOAPIC.write_volatile(register + 2 * CARD_LINE);
            IOAPIC.add(4).write_volatile(value);
        }
        card.add(0xD0 / 4).write_volatile(1 << 7);
    }
}

#[unsafe(no_mangle)]
extern "efiapi" fn efi_main(_handle: *mut u8, _table: *const u8) -> usize {
    let name = config(0);
    if name == 0xFFFF_FFFF {
        put("NETWORK_PROBE no card\r\n");
        stop();
    }
    unsafe {
        outd(0xCF8, CARD | 4);
        outd(0xCFC, 7);
        let card = (config(0x10) & !0xF) as usize as *mut u32;
        let set = |register: usize, value: u32| card.add(register / 4).write_volatile(value);
        let get = |register: usize| card.add(register / 4).read_volatile();
        let memory = &mut *(&raw mut MEMORY);
        for (slot, buffer) in memory.receive.iter_mut().zip(&memory.buffers) {
            *slot = [buffer.as_ptr() as u64, 0];
        }
        let size = core::mem::size_of_val(&memory.send) as u32;
        // No interrupt. The address of the card has the mark that it is valid.
        set(0xD8, u32::MAX);
        set(0x5400, u32::from_le_bytes([0x52, 0x54, 0x00, 0x12]));
        set(0x5404, 0x8000_0000 | 0x5634);
        for (base, ring) in [(0x2800, memory.receive.as_ptr() as u64), (0x3800, memory.send.as_ptr() as u64)] {
            set(base, ring as u32);
            set(base + 4, (ring >> 32) as u32);
            set(base + 8, size);
            set(base + 0x10, 0);
            set(base + 0x18, 0);
        }
        set(0x2818, RINGS as u32 - 1);
        set(0x100, (1 << 1) | (1 << 3) | (1 << 15));
        set(0x400, (1 << 1) | (1 << 3));

        let (mut sent, mut got, mut gateway) = (0u64, 0u64, 0u64);
        // The packet that goes back. The first one opens the way through CranOS.
        let mut back = [0u8; MARK.len() + 4];
        back[..MARK.len()].copy_from_slice(&MARK);
        loop {
            let length = if sent < COUNTED {
                build(sent % 8, &mut memory.frame)
            } else {
                memory.frame.fill(0);
                ipv4(&mut memory.frame, GATEWAY, 17, 53, &back)
            };
            let at = (sent as usize) % RINGS;
            // The whole packet, with the check of the frame and a report after the sending.
            memory.send[at] = [memory.frame.as_ptr() as u64, length as u64 | (0x0B << 24)];
            fence(Ordering::SeqCst);
            set(0x3818, ((at + 1) % RINGS) as u32);
            while (&raw const memory.send[at][1]).read_volatile() & (1 << 32) == 0 {}
            sent += 1;
            if sent == COUNTED {
                put("NETWORK_PROBE sleeps\r\n");
                listen(card);
            }
            while sent > COUNTED {
                let at = (got as usize) % RINGS;
                asm!("cli", options(nostack));
                if (&raw const memory.receive[at][1]).read_volatile() & (1 << 32) == 0 {
                    asm!("sti", "hlt", options(nostack));
                    continue;
                }
                fence(Ordering::SeqCst);
                let body = &memory.buffers[at][42..][..back.len()];
                let is_for_us = body.starts_with(&MARK);
                if is_for_us {
                    back.copy_from_slice(body);
                }
                memory.receive[at][1] = 0;
                fence(Ordering::SeqCst);
                set(0x2818, at as u32);
                got += 1;
                if is_for_us {
                    break;
                }
            }
            if sent >= COUNTED {
                continue;
            }
            let end = core::arch::x86_64::_rdtsc() + 200_000_000;
            while core::arch::x86_64::_rdtsc() < end {
                let at = (got as usize) % RINGS;
                if (&raw const memory.receive[at][1]).read_volatile() & (1 << 32) == 0 {
                    continue;
                }
                fence(Ordering::SeqCst);
                let frame = &memory.buffers[at];
                gateway += u64::from(frame[12..14] == [8, 6] && frame[28..32] == GATEWAY);
                memory.receive[at][1] = 0;
                fence(Ordering::SeqCst);
                set(0x2818, at as u32);
                got += 1;
            }
            if sent % 8 == 0 {
                put_number("NETWORK_PROBE sent=", sent);
                put_number(" got=", got);
                put_number(" from_gateway=", gateway);
                put_number(" link=", u64::from((get(8) >> 1) & 1));
                put("\r\n");
            }
        }
    }
}

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    put("NETWORK_PROBE panic\r\n");
    stop()
}
