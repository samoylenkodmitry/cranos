//! The second processor of `uefi_stored_probe.rs`.
//!
//! The firmware starts it with INIT and SIPI, again after each eighth step. Between two steps it sleeps, or it
//! works like the first processor. In each step the two processors
//!
//! 1. send interrupts to each other,
//! 2. pass messages through memory: one writes to a page that the other one has just read and then sets a
//!    flag. The other one sees the flag and must see the write,
//! 3. write to the same pages at the same time,
//! 4. write while a whole piece of memory gets a new place: one counts in its pages, the other one writes to
//!    one more page after another. No count can be lost.
//!
//! Each step takes a piece of 2 MiB that it did not use before. A container of a stored guest shares it with
//! the copy, so each part meets pages that get their private copy at this moment. A copy takes 4 pages, and
//! more when private pages lie before it, so a step goes from the last page to the first one. CranOS copies
//! the whole piece when 384 pages are private. That is in the middle of part 4.
use core::arch::asm;
use core::arch::x86_64::__cpuid;
use core::hint::spin_loop;
use core::ptr::{null, null_mut};
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::SeqCst};

use super::{BootServices, Handle, Status, TIME_REF_COUNT, check, put, put_number, rdmsr, stop, work, wrmsr};

pub const WANTED: u64 = u64::from_le_bytes(*b"TWO\0\0\0\0\0");
const FIRST: usize = 0;
const SECOND: usize = 1;
/// Each processor writes only its own word of a page. The counter of part 4 has the third word.
const COUNTER: usize = 2;
const PIECES: usize = 64;
const PIECE: usize = 2 << 20;
/// The groups of 4 pages for the parts of a step.
const MESSAGES: core::ops::Range<usize> = 96..128;
const TOGETHER: core::ops::Range<usize> = 64..96;
const COUNTERS: core::ops::Range<usize> = 60..64;
const WALK: core::ops::Range<usize> = 0..60;
const STEPS_OF_ONE_START: u64 = 8;
/// About ten seconds.
const LONGEST_WAIT: u64 = 1 << 35;
const VECTOR: usize = 0xE0;
const MSR_APIC_BASE: u32 = 0x1B;
const HV_VP_INDEX: u32 = 0x4000_0002;
const HV_EOI: u32 = 0x4000_0070;
const HV_ICR: u32 = 0x4000_0071;

pub const MP_SERVICES: [u8; 16] = [
    0x05, 0xA6, 0xDD, 0x3F, 0x6E, 0xA7, 0x46, 0x4F, 0xAD, 0x29, 0x12, 0xF4, 0x53, 0x1B, 0x3D, 0x08,
];

#[repr(C)]
pub struct MpServices {
    count: unsafe extern "efiapi" fn(*const MpServices, *mut usize, *mut usize) -> Status,
    other: [usize; 2],
    run: unsafe extern "efiapi" fn(
        *const MpServices, extern "efiapi" fn(*mut u8), usize, Handle, usize, *mut u8, *mut bool,
    ) -> Status,
}

type Pair = [AtomicU64; 2];
const ZERO: Pair = [const { AtomicU64::new(0) }; 2];
/// The interrupts that reached each processor, and those that it waited for.
static SEEN: Pair = ZERO;
static TAKEN: Pair = ZERO;
/// How often each processor came to a meeting.
static MET: Pair = ZERO;
static FLAG: Pair = ZERO;
static APIC_ID: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];
static VP_INDEX: Pair = ZERO;
static STEP: AtomicU64 = AtomicU64::new(0);
static WALKED: AtomicU64 = AtomicU64::new(0);
static COUNTED: AtomicU64 = AtomicU64::new(0);
static SENT_AT: AtomicU64 = AtomicU64::new(0);
static MEMORY: AtomicU64 = AtomicU64::new(0);
static WORKS: AtomicBool = AtomicBool::new(false);
static HYPERV: AtomicBool = AtomicBool::new(false);
/// What went wrong on both processors.
static OLD_PAGES: AtomicU64 = AtomicU64::new(0);
static WRONG_WORDS: AtomicU64 = AtomicU64::new(0);
static WRONG_REGISTERS: AtomicU64 = AtomicU64::new(0);
/// The most ticks by which the clock of a reader was behind the clock of the writer.
static CLOCK_BACK: AtomicU64 = AtomicU64::new(0);
static mut GATES: [[u128; 256]; 2] = [[0; 256]; 2];

#[repr(C, packed)]
struct GateTable {
    limit: u16,
    base: u64,
}

#[repr(C)]
struct Frame([u64; 5]);

/// The time of now. Without the fence the processor can take it before the reads that come first.
fn clock() -> u64 {
    let (low, high): (u32, u32);
    unsafe { asm!("lfence", "rdtsc", out("eax") low, out("edx") high, options(nostack, preserves_flags)) };
    u64::from(high) << 32 | u64::from(low)
}

/// Waits without a sleep. The first processor names what did not come.
fn until(me: usize, what: &str, done: impl Fn() -> bool) {
    let begin = clock();
    while !done() {
        if clock().wrapping_sub(begin) > LONGEST_WAIT {
            if me == FIRST {
                check(what, 1);
            }
            stop();
        }
        spin_loop();
    }
}

fn meet(me: usize, what: &str) {
    let mine = MET[me].fetch_add(1, SeqCst) + 1;
    until(me, what, || MET[1 - me].load(SeqCst) >= mine);
}

unsafe fn is_x2apic() -> bool {
    unsafe { rdmsr(MSR_APIC_BASE) & (1 << 10) != 0 }
}

unsafe fn apic(register: u64) -> *mut u32 {
    (unsafe { rdmsr(MSR_APIC_BASE) } & 0xF_FFFF_F000 | register) as *mut u32
}

unsafe fn write_apic(register: u64, value: u32) {
    unsafe { asm!("mov dword ptr [{}], {:e}", in(reg) apic(register), in(reg) value, options(nostack, preserves_flags)) };
}

unsafe fn read_apic(register: u64) -> u32 {
    let value;
    unsafe { asm!("mov {:e}, dword ptr [{}]", out(reg) value, in(reg) apic(register), options(nostack, preserves_flags)) };
    value
}

/// Windows writes to the registers of Hyper-V, and the firmware to the controller itself. Both ways take turns.
unsafe fn send(to: usize, by_hyperv: bool) {
    let (low, number) = (0x4000 | (VECTOR + to) as u32, APIC_ID[to].load(SeqCst));
    unsafe {
        if is_x2apic() {
            wrmsr(0x830, u64::from(number) << 32 | u64::from(low));
        } else if by_hyperv && HYPERV.load(SeqCst) {
            wrmsr(HV_ICR, u64::from(number) << 56 | u64::from(low));
        } else {
            write_apic(0x310, number << 24);
            write_apic(0x300, low);
        }
    }
}

fn came(to: usize) {
    let count = SEEN[to].fetch_add(1, SeqCst);
    unsafe {
        if is_x2apic() {
            wrmsr(0x80B, 0);
        } else if count % 2 == 0 && HYPERV.load(SeqCst) {
            wrmsr(HV_EOI, 0);
        } else {
            write_apic(0xB0, 0);
        }
    }
}

extern "x86-interrupt" fn came_to_first(_: Frame) {
    came(FIRST);
}

extern "x86-interrupt" fn came_to_second(_: Frame) {
    came(SECOND);
}

/// Sleeps until an interrupt of the other processor comes. A processor that works never sleeps.
fn wait_interrupt(me: usize) {
    let wanted = TAKEN[me].fetch_add(1, SeqCst) + 1;
    let begin = clock();
    loop {
        unsafe { asm!("cli", options(nostack)) };
        if SEEN[me].load(SeqCst) >= wanted {
            unsafe { asm!("sti", options(nostack)) };
            return;
        }
        if WORKS.load(SeqCst) {
            unsafe { asm!("sti", "pause", options(nostack)) };
        } else {
            unsafe { asm!("sti", "hlt", options(nostack)) };
        }
        // The timer of the firmware wakes the first processor. Nothing else wakes the second one.
        if me == FIRST && clock().wrapping_sub(begin) > LONGEST_WAIT {
            check("interrupt of the second processor", 1);
        }
    }
}

/// Gives this processor a copy of the gates of the firmware with one more gate. Returns the table of before.
unsafe fn take_interrupts(me: usize) -> GateTable {
    let mut old = GateTable { limit: 0, base: 0 };
    let code: u16;
    unsafe {
        asm!("sidt [{}]", in(reg) &raw mut old, options(nostack, preserves_flags));
        asm!("mov {:x}, cs", out(reg) code, options(nomem, nostack, preserves_flags));
        let gates = (&raw mut GATES[me]).cast::<u128>();
        core::ptr::copy_nonoverlapping(old.base as *const u8, gates.cast(), usize::from(old.limit) + 1);
        let handler = if me == FIRST { came_to_first } else { came_to_second } as extern "x86-interrupt" fn(Frame);
        let to = handler as usize as u128;
        let gate = (to & 0xFFFF) | u128::from(code) << 16 | 0x8E00 << 32 | (to >> 16) << 48;
        gates.add(VECTOR + me).write_volatile(gate);
        load_gates(&GateTable { limit: 4095, base: gates as u64 });
        // An INIT switches the controller off.
        if is_x2apic() {
            wrmsr(0x80F, rdmsr(0x80F) | 0x100);
        } else {
            write_apic(0xF0, read_apic(0xF0) | 0x100);
        }
        APIC_ID[me].store(__cpuid(1).ebx >> 24, SeqCst);
        VP_INDEX[me].store(if HYPERV.load(SeqCst) { rdmsr(HV_VP_INDEX) } else { me as u64 }, SeqCst);
    }
    old
}

unsafe fn load_gates(table: &GateTable) {
    unsafe { asm!("lidt [{}]", in(reg) table, options(nostack, preserves_flags)) };
}

fn place(piece: usize, page: usize, word: usize) -> *mut u64 {
    (MEMORY.load(SeqCst) as usize + piece * PIECE + page * 4096 + word * 8) as *mut u64
}

fn read(piece: usize, page: usize, word: usize) -> u64 {
    unsafe { place(piece, page, word).read_volatile() }
}

fn write(piece: usize, page: usize, word: usize, value: u64) {
    unsafe { place(piece, page, word).write_volatile(value) };
}

fn pattern(piece: usize, page: usize, word: usize) -> u64 {
    ((piece << 20 | page << 9 | word) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

fn mark(who: usize, n: u64) -> u64 {
    1 << 40 | n << 1 | who as u64
}

/// The words of the piece of step `n` that do not hold what the two processors wrote.
fn wrong_words(n: u64, counted: u64) -> u64 {
    let piece = n as usize % PIECES;
    let mut wrong = 0;
    for page in 0..512 {
        let (group, head) = (page / 4, page % 4 == 0);
        let both = MESSAGES.contains(&group) && head || TOGETHER.contains(&group);
        for word in 0..512 {
            let right = match word {
                FIRST if both || WALK.contains(&group) && head => mark(FIRST, n),
                SECOND if both => mark(SECOND, n),
                COUNTER if COUNTERS.contains(&group) => counted,
                _ => pattern(piece, page, word),
            };
            wrong += u64::from(read(piece, page, word) != right);
        }
    }
    wrong
}

/// One step of one processor. Returns the ticks of an interrupt to the other processor and back.
fn step(me: usize, n: u64) -> u64 {
    let (other, piece) = (1 - me, n as usize % PIECES);

    // The interrupt that opened this step has arrived. Two of them at the same time count as one.
    meet(me, "begin of a step");
    let begin = clock();
    const TRIPS: u64 = 32;
    for i in 0..TRIPS {
        if me == FIRST {
            unsafe { send(other, i % 2 == 0) };
            wait_interrupt(me);
        } else {
            wait_interrupt(me);
            unsafe { send(other, i % 2 == 0) };
        }
    }
    let trip = clock().wrapping_sub(begin) / TRIPS;

    for group in MESSAGES.rev() {
        let (page, writer, now) = (group * 4, group % 2, n << 8 | group as u64);
        let old = read(piece, page, writer);
        meet(me, "meeting before a message");
        if me == writer {
            write(piece, page, me, mark(me, n));
            SENT_AT.store(clock(), SeqCst);
            FLAG[me].store(now, SeqCst);
            until(me, "answer in memory", || FLAG[other].load(SeqCst) == now);
        } else {
            // These reads keep the place of the page in the processor.
            until(me, "message in memory", || {
                let _ = read(piece, page, COUNTER);
                FLAG[other].load(SeqCst) == now
            });
            OLD_PAGES.fetch_add(u64::from(read(piece, page, writer) == old), SeqCst);
            let now_here = clock();
            CLOCK_BACK.fetch_max(SENT_AT.load(SeqCst).saturating_sub(now_here), SeqCst);
            write(piece, page, me, mark(me, n));
            FLAG[me].store(now, SeqCst);
        }
        OLD_PAGES.fetch_add(u64::from(read(piece, page, other) != mark(other, n)), SeqCst);
    }

    for group in TOGETHER.rev() {
        meet(me, "meeting before a common write");
        for i in 0..4 {
            write(piece, group * 4 + if me == FIRST { i } else { 3 - i }, me, mark(me, n));
        }
    }

    if me == FIRST {
        meet(me, "meeting before the walk");
        for group in WALK.rev() {
            write(piece, group * 4, me, mark(me, n));
            let count = COUNTED.load(SeqCst);
            until(me, "count of the second processor", || COUNTED.load(SeqCst) != count);
        }
        WALKED.store(n, SeqCst);
    } else {
        let pages = COUNTERS.start * 4..COUNTERS.end * 4;
        pages.clone().for_each(|page| write(piece, page, COUNTER, 0));
        COUNTED.store(0, SeqCst);
        meet(me, "meeting before the walk");
        while WALKED.load(SeqCst) != n {
            pages.clone().for_each(|page| write(piece, page, COUNTER, read(piece, page, COUNTER) + 1));
            COUNTED.fetch_add(1, SeqCst);
        }
    }
    meet(me, "meeting after the walk");
    WRONG_WORDS.fetch_add(wrong_words(n, COUNTED.load(SeqCst)), SeqCst);
    meet(me, "end of a step");
    trip
}

/// The work of the second processor from one start to the next one.
extern "efiapi" fn second(_: *mut u8) {
    let gates = unsafe { take_interrupts(SECOND) };
    unsafe { asm!("sti", options(nostack)) };
    let mut last = STEP.load(SeqCst);
    meet(SECOND, "");
    loop {
        if WORKS.load(SeqCst) {
            while STEP.load(SeqCst) == last {
                WRONG_REGISTERS.fetch_add(unsafe { work(last ^ 0x5EC0) }, SeqCst);
            }
        } else {
            wait_interrupt(SECOND);
        }
        last = STEP.load(SeqCst);
        step(SECOND, last);
        if last % STEPS_OF_ONE_START == 0 {
            break;
        }
    }
    unsafe {
        asm!("cli", options(nostack));
        load_gates(&gates);
    }
}

extern "efiapi" fn dead(lost: *mut u8) {
    unsafe {
        (*lost.cast::<AtomicBool>()).store(true, SeqCst);
        loop {
            asm!("cli", "hlt", options(nostack));
        }
    }
}

extern "efiapi" fn spin(lost: *mut u8) {
    unsafe {
        asm!("cli", options(nostack));
        (*lost.cast::<AtomicBool>()).store(true, SeqCst);
        asm!("2:", "jmp 2b", options(nostack));
    }
}

/// The longest time between two reads of the clock by the second processor, in 100 ns, and their number.
static LONGEST_GAP: AtomicU64 = AtomicU64::new(0);
static CLOCK_READS: AtomicU64 = AtomicU64::new(0);

extern "efiapi" fn read_clock(lost: *mut u8) {
    unsafe {
        (*lost.cast::<AtomicBool>()).store(true, SeqCst);
        let mut last = rdmsr(TIME_REF_COUNT);
        loop {
            // CranOS answers each read of this clock, so the processor leaves the guest each time.
            let now = rdmsr(TIME_REF_COUNT);
            LONGEST_GAP.fetch_max(now - last, SeqCst);
            CLOCK_READS.fetch_add(1, SeqCst);
            last = now;
        }
    }
}

/// The processors wake each other after a rest of this time, in 100 ns. CranOS ends a rest after 100 ms, so an
/// interrupt that wakes nobody comes late.
const LONG_REST: u64 = 1_500_000;
/// The ticks from the last interrupt to the first instruction after the rest of each processor.
static WOKE: Pair = ZERO;

extern "efiapi" fn rest(lost: *mut u8) {
    unsafe {
        take_interrupts(SECOND);
        asm!("sti", options(nostack));
        (*lost.cast::<AtomicBool>()).store(true, SeqCst);
        loop {
            wait_interrupt(SECOND);
            WOKE[SECOND].store(clock().saturating_sub(SENT_AT.load(SeqCst)), SeqCst);
            let begin = rdmsr(TIME_REF_COUNT);
            while rdmsr(TIME_REF_COUNT) - begin < LONG_REST {
                (0..10_000).for_each(|_| spin_loop());
            }
            SENT_AT.store(clock(), SeqCst);
            send(FIRST, true);
        }
    }
}

unsafe fn change_timer(value: Option<u32>) -> u32 {
    unsafe {
        let old = if is_x2apic() { rdmsr(0x832) as u32 } else { read_apic(0x320) };
        let new = value.unwrap_or(old | 1 << 16);
        if is_x2apic() { wrmsr(0x832, u64::from(new)) } else { write_apic(0x320, new) }
        old
    }
}

/// Wakes the second processor and sleeps without a timer until it answers.
pub fn rest_in_turns(n: u64) {
    unsafe {
        let timer = change_timer(None);
        SENT_AT.store(clock(), SeqCst);
        send(SECOND, n % 2 == 0);
        wait_interrupt(FIRST);
        WOKE[FIRST].store(clock().saturating_sub(SENT_AT.load(SeqCst)), SeqCst);
        change_timer(Some(timer));
    }
    put_number("SECOND rested=", n);
    put_number(" first=", WOKE[FIRST].load(SeqCst));
    put_number(" second=", WOKE[SECOND].load(SeqCst));
    put("\r\n");
}

/// Reads a block of the disk while the second processor reads the clock.
pub fn beside(n: u64, read: impl FnOnce()) {
    let (begin, count) = (unsafe { rdmsr(TIME_REF_COUNT) }, CLOCK_READS.load(SeqCst));
    LONGEST_GAP.store(0, SeqCst);
    read();
    put_number("SECOND beside=", n);
    put_number(" read=", unsafe { rdmsr(TIME_REF_COUNT) } - begin);
    put_number(" gap=", LONGEST_GAP.load(SeqCst));
    put_number(" clocks=", CLOCK_READS.load(SeqCst) - count);
    put("\r\n");
}

/// Starts the second processor. It never comes back: it sleeps without interrupts, it works without an exit, it
/// reads the clock, or it answers [`rest_in_turns`].
pub unsafe fn lose(boot: &BootServices, how: &[u8; 8]) {
    let work = match &how[..4] {
        b"DEAD" => dead,
        b"SPIN" => spin,
        b"WAIT" => read_clock,
        b"REST" => {
            unsafe { take_interrupts(FIRST) };
            rest
        }
        _ => return,
    };
    static LOST: AtomicBool = AtomicBool::new(false);
    let (mut services, mut count, mut usable, mut ended) = (null::<MpServices>(), 0usize, 0usize, null_mut());
    unsafe {
        check("processor services", (boot.locate_protocol)(&MP_SERVICES, null(), (&raw mut services).cast()));
        check("processors", ((*services).count)(services, &mut count, &mut usable));
        check("event for the end", (boot.create_event)(0, 0, 0, null(), &mut ended));
        let lost = (&raw const LOST).cast_mut().cast();
        check("second processor", ((*services).run)(services, work, 1, ended, 0, lost, null_mut()));
    }
    until(FIRST, "loss of the second processor", || LOST.load(SeqCst));
    put_number("SECOND lost=", usable as u64);
    put("\r\n");
}

pub struct Both<'a> {
    boot: &'a BootServices,
    services: &'a MpServices,
    /// The firmware signals it when the second processor has left [`second`].
    ended: Handle,
    /// The counter of the step before.
    counted: u64,
}

impl<'a> Both<'a> {
    /// Fills the memory of all steps. `None`: the computer has one processor.
    pub unsafe fn new(boot: &'a BootServices, works: bool) -> Option<Self> {
        let (mut services, mut count, mut usable) = (null::<MpServices>(), 0usize, 0usize);
        unsafe {
            check("processor services", (boot.locate_protocol)(&MP_SERVICES, null(), (&raw mut services).cast()));
            check("processors", ((*services).count)(services, &mut count, &mut usable));
            put_number("SECOND processors=", usable as u64);
            put("\r\n");
            if usable < 2 {
                return None;
            }
            let (mut memory, mut ended) = (0u64, null_mut());
            check("memory", (boot.allocate_pages)(0, 2, (PIECES + 1) * 512, &mut memory));
            MEMORY.store(memory.next_multiple_of(PIECE as u64), SeqCst);
            for (piece, page) in (0..PIECES).flat_map(|piece| (0..512).map(move |page| (piece, page))) {
                (0..512).for_each(|word| write(piece, page, word, pattern(piece, page, word)));
            }
            WORKS.store(works, SeqCst);
            let hyperv = __cpuid(1).ecx >> 31 != 0
                && __cpuid(0x4000_0000).ebx == u32::from_le_bytes(*b"Micr")
                && __cpuid(0x4000_0003).eax & 0x50 == 0x50;
            HYPERV.store(hyperv, SeqCst);
            take_interrupts(FIRST);
            check("event for the end", (boot.create_event)(0, 0, 0, null(), &mut ended));
            Some(Self { boot, services: &*services, ended, counted: 0 })
        }
    }

    pub unsafe fn step(&mut self, n: u64) {
        if n % STEPS_OF_ONE_START == 1 {
            if n > 1 {
                until(FIRST, "end of the second processor", || unsafe { (self.boot.check_event)(self.ended) } == 0);
            }
            let started =
                unsafe { (self.services.run)(self.services, second, 1, self.ended, 0, null_mut(), null_mut()) };
            check("second processor", started);
            meet(FIRST, "first word of the second processor");
            check("number of the second processor", usize::from(
                APIC_ID[0].load(SeqCst) == APIC_ID[1].load(SeqCst) || VP_INDEX[0].load(SeqCst) == VP_INDEX[1].load(SeqCst),
            ));
        }
        STEP.store(n, SeqCst);
        if !WORKS.load(SeqCst) {
            unsafe { send(SECOND, false) };
        }
        let trip = step(FIRST, n);
        // A write to an old place can hit a page that got this place later.
        let before = if n > 1 { wrong_words(n - 1, self.counted) } else { 0 };
        self.counted = COUNTED.load(SeqCst);
        let found = [&OLD_PAGES, &WRONG_WORDS, &WRONG_REGISTERS, &CLOCK_BACK].map(|number| number.load(SeqCst));
        put_number("SECOND n=", n);
        put_number(" trip=", trip);
        put_number(" counted=", self.counted);
        put_number(" old_pages=", found[0]);
        put_number(" wrong_words=", found[1]);
        put_number(" wrong_before=", before);
        put_number(" wrong_registers=", found[2]);
        put_number(" clock_back=", found[3]);
        put("\r\n");
        check("work of both processors", usize::from(found != [0; 4] || before != 0));
    }
}
