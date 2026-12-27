use core::arch::asm;
use core::arch::x86_64::{__cpuid, __cpuid_count, _rdtsc};
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;

use cranos_runtime::clock_rate::{self, Check, Clock, First, Moment, Rate, Reading};
use cranos_runtime::session_end::Goal;

use crate::kprintln;
use crate::serial::{inb, outb};
use crate::sync::SpinMutex;

static REBOOTING: AtomicBool = AtomicBool::new(false);

const IA32_PAT_MSR: u32 = 0x277;
const IA32_EFER_MSR: u32 = 0xC000_0080;
const EFER_NXE_BIT: u64 = 1 << 11;

/// The core counts its cycles while it works (APERF). This number is the real clock, also after a change by the
/// heat of the processor. A virtual machine usually has no such count.
pub fn cycles() -> Option<u64> {
    const MSR_APERF: u32 = 0xE8;
    static HAS_COUNT: OnceLock<bool> = OnceLock::new();
    HAS_COUNT
        .get_or_init(|| __cpuid(0).eax >= 6 && __cpuid(6).ecx & 1 != 0)
        .then(|| crate::idt::safe_rdmsr_local(MSR_APERF))
        .flatten()
}

/// The cycles since `before` on the same core.
pub fn cycles_since(before: Option<u64>) -> Option<u64> {
    let before = before?;
    Some(cycles()?.wrapping_sub(before))
}

#[derive(Clone, Copy, Debug)]
pub struct CpuFeatures {
    pub brand: [u8; 48],
    pub brand_len: usize,
    pub avx2: bool,
    pub fma: bool,
    pub f16c: bool,
    pub avx_vnni: bool,
    pub pat: bool,
}

impl CpuFeatures {
    pub fn brand_str(&self) -> &str {
        core::str::from_utf8(&self.brand[..self.brand_len])
            .unwrap_or("x86_64")
            .trim()
    }
}

pub fn detect_features() -> CpuFeatures {
    let max_leaf = __cpuid(0).eax;
    let leaf1 = __cpuid(1);
    let leaf7_0 = if max_leaf >= 7 {
        __cpuid_count(7, 0)
    } else {
        core::arch::x86_64::CpuidResult {
            eax: 0,
            ebx: 0,
            ecx: 0,
            edx: 0,
        }
    };
    let leaf7_1 = if max_leaf >= 7 && leaf7_0.eax >= 1 {
        __cpuid_count(7, 1)
    } else {
        core::arch::x86_64::CpuidResult {
            eax: 0,
            ebx: 0,
            ecx: 0,
            edx: 0,
        }
    };
    let max_ext = __cpuid(0x8000_0000).eax;

    let mut brand = [0u8; 48];
    let mut brand_len = 0usize;
    if max_ext >= 0x8000_0004 {
        for (i, leaf) in [0x8000_0002u32, 0x8000_0003, 0x8000_0004]
            .iter()
            .enumerate()
        {
            let r = __cpuid(*leaf);
            brand[i * 16..i * 16 + 4].copy_from_slice(&r.eax.to_le_bytes());
            brand[i * 16 + 4..i * 16 + 8].copy_from_slice(&r.ebx.to_le_bytes());
            brand[i * 16 + 8..i * 16 + 12].copy_from_slice(&r.ecx.to_le_bytes());
            brand[i * 16 + 12..i * 16 + 16].copy_from_slice(&r.edx.to_le_bytes());
        }
        brand_len = brand.iter().position(|&b| b == 0).unwrap_or(48);
    }

    let has_osxsave = (leaf1.ecx & (1 << 27)) != 0;
    let xcr0_avx = if has_osxsave {
        let eax: u32;
        unsafe {
            asm!("xgetbv", in("ecx") 0u32, out("eax") eax, out("edx") _, options(nomem, nostack));
        }
        (eax & 0x6) == 0x6
    } else {
        false
    };

    CpuFeatures {
        brand,
        brand_len,
        avx2: xcr0_avx && ((leaf7_0.ebx & (1 << 5)) != 0),
        fma: xcr0_avx && ((leaf1.ecx & (1 << 12)) != 0),
        f16c: xcr0_avx && ((leaf1.ecx & (1 << 29)) != 0),
        avx_vnni: xcr0_avx && ((leaf7_1.eax & (1 << 4)) != 0),
        pat: (leaf1.edx & (1 << 16)) != 0,
    }
}

/// Enables SSE/AVX/OSXSAVE on the calling CPU core (used by both BSP and APs).
pub fn enable_simd_on_current_core() {
    unsafe {
        let mut cr0: u64;
        asm!("mov {}, cr0", out(reg) cr0, options(nomem, nostack));
        cr0 &= !((1 << 2) | (1 << 3)); // Clear EM and TS
        cr0 |= 1 << 1; // Set MP
        asm!("mov cr0, {}", in(reg) cr0, options(nomem, nostack));

        let mut cr4: u64;
        asm!("mov {}, cr4", out(reg) cr4, options(nomem, nostack));
        cr4 |= (1 << 9) | (1 << 10); // OSFXSR | OSXMMEXCPT
        let leaf1 = __cpuid(1);
        let has_xsave = (leaf1.ecx & (1 << 26)) != 0;
        let has_avx = (leaf1.ecx & (1 << 28)) != 0;
        if has_xsave {
            cr4 |= 1 << 18; // OSXSAVE
        }
        asm!("mov cr4, {}", in(reg) cr4, options(nomem, nostack));

        if has_xsave && has_avx {
            let mut eax: u32;
            let mut edx: u32;
            asm!(
                "xgetbv",
                in("ecx") 0u32,
                out("eax") eax,
                out("edx") edx,
                options(nomem, nostack)
            );
            eax |= 0x7;
            asm!(
                "xsetbv",
                in("ecx") 0u32,
                in("eax") eax,
                in("edx") edx,
                options(nomem, nostack)
            );
        }
    }
}

#[inline]
pub unsafe fn rdmsr(msr: u32) -> u64 {
    let lo: u32;
    let hi: u32;
    unsafe {
        asm!("rdmsr", in("ecx") msr, out("eax") lo, out("edx") hi, options(nomem, nostack));
    }
    ((hi as u64) << 32) | (lo as u64)
}

#[inline]
pub unsafe fn wrmsr(msr: u32, val: u64) {
    let lo = val as u32;
    let hi = (val >> 32) as u32;
    unsafe {
        asm!("wrmsr", in("ecx") msr, in("eax") lo, in("edx") hi, options(nomem, nostack));
    }
}

/// Enables hardware NX (No-Execute, IA32_EFER.NXE) on the calling core when supported.
pub fn enable_nxe_on_current_core() -> bool {
    let max_ext = __cpuid(0x8000_0000).eax;
    if max_ext < 0x8000_0001 {
        return false;
    }
    let ext1 = __cpuid(0x8000_0001);
    if (ext1.edx & (1 << 20)) == 0 {
        return false;
    }
    unsafe {
        let efer = rdmsr(IA32_EFER_MSR);
        if (efer & EFER_NXE_BIT) == 0 {
            wrmsr(IA32_EFER_MSR, efer | EFER_NXE_BIT);
        }
    }
    true
}

/// Configures IA32_PAT on the current core so:
///   PAT0 = WB (0x06), PAT1 = WC (0x01), PAT2 = UC- (0x07), PAT3 = UC (0x00)
///   PAT4 = WB (0x06), PAT5 = WC (0x01), PAT6 = UC- (0x07), PAT7 = UC (0x00)
/// This makes PWT=1, PCD=0 select Write-Combining for our linear framebuffer.
pub fn configure_pat_wc() {
    let leaf1 = __cpuid(1);
    if (leaf1.edx & (1 << 16)) == 0 {
        return;
    }
    let pat_val: u64 = 0x0007_0106_0007_0106;
    unsafe {
        wrmsr(IA32_PAT_MSR, pat_val);
    }
}

/// Splits any 1 GiB page containing `phys..phys+size` into 2 MiB pages inside
/// the identity map and applies `cache_bits` (e.g. `1 << 3` = PWT for PAT1=WC,
/// or `(1 << 3) | (1 << 4)` = PWT|PCD for PAT3=UC). Return false without memory for a table.
pub fn set_identity_range_cache_attr(
    pml4_phys: u64,
    phys: u64,
    size: u64,
    cache_bits: u64,
) -> bool {
    if pml4_phys == 0 || size == 0 {
        return false;
    }
    const PRESENT: u64 = 1 << 0;
    const WRITABLE: u64 = 1 << 1;
    const HUGE: u64 = 1 << 7;
    const CACHE_MASK: u64 = (1 << 3) | (1 << 4) | (1 << 12);
    const ADDR_MASK: u64 = 0x000F_FFFF_FFFF_F000;

    let start = phys & !((2 << 20) - 1);
    let end = (phys.saturating_add(size) + (2 << 20) - 1) & !((2 << 20) - 1);

    unsafe {
        let pml4 = &mut *(pml4_phys as *mut [u64; 512]);
        let mut addr = start;
        while addr < end {
            let i4 = ((addr >> 39) & 0x1FF) as usize;
            let i3 = ((addr >> 30) & 0x1FF) as usize;
            let i2 = ((addr >> 21) & 0x1FF) as usize;

            if (pml4[i4] & PRESENT) == 0 {
                let Some(pdpt_phys) = crate::mem::alloc_zeroed_page_phys() else {
                    return false;
                };
                pml4[i4] = pdpt_phys | PRESENT | WRITABLE;
            }
            let pdpt = &mut *((pml4[i4] & ADDR_MASK) as *mut [u64; 512]);

            if (pdpt[i3] & PRESENT) == 0 {
                let Some(pd_phys) = crate::mem::alloc_zeroed_page_phys() else {
                    return false;
                };
                pdpt[i3] = pd_phys | PRESENT | WRITABLE;
            } else if (pdpt[i3] & HUGE) != 0 {
                let Some(pd_phys) = crate::mem::alloc_zeroed_page_phys() else {
                    return false;
                };
                let pd = &mut *(pd_phys as *mut [u64; 512]);
                let gib_base = ((i4 as u64) << 39) | ((i3 as u64) << 30);
                for (m, slot) in pd.iter_mut().enumerate() {
                    *slot = (gib_base | ((m as u64) << 21)) | PRESENT | WRITABLE | HUGE;
                }
                pdpt[i3] = pd_phys | PRESENT | WRITABLE;
            }

            let pd = &mut *((pdpt[i3] & ADDR_MASK) as *mut [u64; 512]);
            let phys_2m = addr;
            if (pd[i2] & PRESENT) == 0 {
                pd[i2] = phys_2m | PRESENT | WRITABLE | HUGE | (cache_bits & CACHE_MASK);
            } else if (pd[i2] & HUGE) != 0 {
                pd[i2] = (pd[i2] & !CACHE_MASK) | (cache_bits & CACHE_MASK);
            }
            addr += 2 << 20;
        }
    }
    reload_page_tables();
    true
}

/// This core uses the page tables of now. Another core can have changed them.
pub fn reload_page_tables() {
    unsafe {
        let cr3: u64;
        asm!("mov {}, cr3", out(reg) cr3, options(nomem, nostack));
        asm!("mov cr3, {}", in(reg) cr3, options(nostack));
    }
}

pub const PAT_WC_BITS: u64 = 1 << 3; // PWT=1, PCD=0, PAT=0 -> PAT1 = WC
pub const PAT_UC_BITS: u64 = (1 << 3) | (1 << 4); // PWT=1, PCD=1, PAT=0 -> PAT3 = UC

static CLOCK: [ClockLine; 2] = [ClockLine::new(), ClockLine::new()];
static CORRECTED: AtomicBool = AtomicBool::new(false);
static RATE_ACTIVE: AtomicBool = AtomicBool::new(false);
static RATE: SpinMutex<Measurement> = SpinMutex::new(Measurement {
    source: "",
    agree: true,
    port: 0,
    check: None,
    next_ns: 0,
    timer_hz: 0,
    result: "waits",
});
const RATE_STEP_NS: u64 = 50_000_000;

struct ClockLine {
    tsc: AtomicU64,
    ns: AtomicU64,
    hz: AtomicU64,
}

impl ClockLine {
    const fn new() -> Self {
        Self {
            tsc: AtomicU64::new(0),
            ns: AtomicU64::new(0),
            hz: AtomicU64::new(2_500_000_000),
        }
    }

    #[inline]
    fn get(&self) -> Clock {
        Clock {
            tsc: self.tsc.load(Ordering::Relaxed),
            ns: self.ns.load(Ordering::Relaxed),
            hz: self.hz.load(Ordering::Relaxed),
        }
    }

    fn set(&self, clock: Clock) {
        self.tsc.store(clock.tsc, Ordering::Relaxed);
        self.ns.store(clock.ns, Ordering::Relaxed);
        self.hz.store(clock.hz, Ordering::Relaxed);
    }
}

struct Measurement {
    source: &'static str,
    agree: bool,
    port: u16,
    check: Option<Check>,
    next_ns: u64,
    timer_hz: u64,
    result: &'static str,
}
static HYPERVISOR_LAPIC_DIV16_HZ: AtomicU64 = AtomicU64::new(0);

const MSR_AMD_PSTATE_DEF_0: u32 = 0xC001_0064;

/// Returns the hypervisor-advertised LAPIC timer rate (after divide-by-16 DCR) if leaf
/// `0x4000_0010` provided a valid bus clock during [`calibrate_tsc`].
pub fn hypervisor_lapic_div16_hz() -> Option<u64> {
    let hz = HYPERVISOR_LAPIC_DIV16_HZ.load(Ordering::Relaxed);
    (hz > 0).then_some(hz)
}

fn calibrate_tsc_pit() -> Option<u64> {
    // Use PIT channel 2 one-shot for ~2 ms (2386 ticks at 1_193_182 Hz = 0.04% resolution).
    const PIT_HZ: u64 = 1_193_182;
    const TICKS: u16 = 2_386; // ~2.000 ms
    unsafe {
        let gate = inb(0x61);
        // Disable speaker + lower channel 2 gate before programming counter.
        outb(0x61, gate & !0x03);
        outb(0x43, 0xB0); // Channel 2, lobyte/hibyte, mode 0 (interrupt on terminal count)
        outb(0x42, (TICKS & 0xFF) as u8);
        outb(0x42, (TICKS >> 8) as u8);
        // Raise channel 2 gate to start countdown.
        let before = _rdtsc();
        outb(0x61, (gate & !0x02) | 0x01);
        let start = _rdtsc();
        let mut spins = 0u32;
        while (inb(0x61) & 0x20) == 0 {
            spins = spins.wrapping_add(1);
            if spins > 20_000_000 {
                return None;
            }
            core::hint::spin_loop();
        }
        let end = _rdtsc();
        outb(0x61, gate & !0x03);
        let delta = end.saturating_sub(start);
        // The timer ran during a pause here, so the result would be too low.
        if start.saturating_sub(before) > delta / 20 {
            return Some(0);
        }
        Some(((delta as u128) * (PIT_HZ as u128) / (TICKS as u128)) as u64)
    }
}

pub fn calibrate_tsc() -> (u64, &'static str) {
    let mut source = "crystal";
    let leaf0 = __cpuid(0);
    let max_leaf = leaf0.eax;
    let leaf1 = __cpuid(1);
    let is_hypervisor = (leaf1.ecx & (1 << 31)) != 0;
    let mut hz = 0u64;
    HYPERVISOR_LAPIC_DIV16_HZ.store(0, Ordering::Relaxed);

    // Leaf 0x15: exact TSC / core crystal clock ratio (Alder Lake i5-12400 provides this).
    if max_leaf >= 0x15 {
        let r = __cpuid(0x15);
        if r.eax != 0 && r.ebx != 0 && r.ecx != 0 {
            hz = (r.ecx as u64) * (r.ebx as u64) / (r.eax as u64);
        }
    }
    // Leaf 0x16: processor base frequency in MHz.
    if hz == 0 && max_leaf >= 0x16 {
        let r = __cpuid(0x16);
        let base_mhz = (r.eax & 0xFFFF) as u64;
        if (400..=10_000).contains(&base_mhz) {
            source = "base_mhz";
            hz = base_mhz * 1_000_000;
        }
    }
    // Hypervisor timing leaf 0x4000_0010 (KVM / VMware): instant TSC and APIC bus rates.
    if is_hypervisor {
        let hv0 = __cpuid(0x4000_0000);
        if cranos_boot_info::timing::supports_hypervisor_timing_leaf(
            hv0.eax, hv0.ebx, hv0.ecx, hv0.edx,
        ) {
            let hv = __cpuid(0x4000_0010);
            if let Some(lapic_hz) =
                cranos_boot_info::timing::decode_hypervisor_lapic_div16_hz(hv.ebx)
            {
                HYPERVISOR_LAPIC_DIV16_HZ.store(lapic_hz, Ordering::Relaxed);
            }
            if hz == 0
                && let Some(hv_hz) = cranos_boot_info::timing::decode_hypervisor_tsc_hz(hv.eax)
            {
                source = "hypervisor";
                hz = hv_hz;
            }
        }
    }
    // Bare-metal AMD Zen 2/3/4 with invariant TSC: exact P0 nominal rate from MSRC001_0064.
    if hz == 0 && !is_hypervisor {
        let mut vendor = [0u8; 12];
        vendor[0..4].copy_from_slice(&leaf0.ebx.to_le_bytes());
        vendor[4..8].copy_from_slice(&leaf0.edx.to_le_bytes());
        vendor[8..12].copy_from_slice(&leaf0.ecx.to_le_bytes());
        let max_ext = __cpuid(0x8000_0000).eax;
        let invariant_tsc = max_ext >= 0x8000_0007 && (__cpuid(0x8000_0007).edx & (1 << 8)) != 0;
        if &vendor == b"AuthenticAMD" && invariant_tsc {
            let base_fam = (leaf1.eax >> 8) & 0xF;
            let ext_fam = (leaf1.eax >> 20) & 0xFF;
            let family = if base_fam == 0xF {
                base_fam + ext_fam
            } else {
                base_fam
            };
            if let Some(p0_def) = crate::idt::safe_rdmsr_local(MSR_AMD_PSTATE_DEF_0)
                && let Some(p0_hz) = cranos_boot_info::timing::decode_amd_zen_p0_hz(family, p0_def)
            {
                source = "amd_p0";
                hz = p0_hz;
            }
        }
    }
    // Fallback: calibrate directly against PIT channel 2 (2 ms one-shot).
    let mut agree = true;
    if !(400_000_000..=10_000_000_000).contains(&hz) {
        let mut tries = 0;
        let first = First::find(|| {
            tries += 1;
            calibrate_tsc_pit()
        });
        source = if first.is_some() { "pit" } else { "fallback" };
        First { hz, agree } = first.unwrap_or(First {
            hz: 3_500_000_000,
            agree: false,
        });
        kprintln!(
            "[clock] TSC {:.3} MHz from {source}, tries={tries} agree={agree}",
            hz as f64 / 1e6
        );
    }

    CLOCK[0].set(Clock {
        tsc: unsafe { _rdtsc() },
        ns: 0,
        hz,
    });
    let mut rate = RATE.lock();
    (rate.source, rate.agree) = (source, agree);
    (hz, source)
}

/// Restarts after a fault, or for a caller that does not wait for programs. It ejects the volumes,
/// stops all devices and resets the computer.
pub fn reboot() -> ! {
    // Guard against re-entrancy if a fault triggers reboot mid-teardown.
    if !REBOOTING.swap(true, Ordering::AcqRel) {
        crate::storage_bridge::unmount_before_restart();
        save_settings();
        stop_devices();
    }
    reset()
}

/// Restarts the computer or turns it off after [`crate::session_end`] has ended the session.
pub fn finish(goal: Goal) -> ! {
    let plan = match goal {
        Goal::Restart { entry: Some(id) } => {
            match crate::forensics::set_uefi_boot_next(id) {
                Ok(()) => kprintln!("[reboot] UEFI BootNext={id:04X} programmed"),
                Err(why) => kprintln!("[reboot] UEFI BootNext={id:04X} skipped ({why})"),
            }
            None
        }
        Goal::Restart { entry: None } | Goal::Quit => None,
        Goal::PowerOff => crate::acpi::power_off_plan(),
    };
    save_settings();
    let by_hand = goal == Goal::PowerOff && plan.is_none();
    if by_hand {
        crate::fb::diag_panic_banner(OFF_BY_HAND);
    }
    if !REBOOTING.swap(true, Ordering::AcqRel) {
        stop_devices();
    }
    if goal != Goal::PowerOff {
        reset()
    }
    if let Some(plan) = plan {
        kprintln!("[reboot] power off");
        crate::acpi::power_off(plan);
        crate::fb::diag_panic_banner(OFF_BY_HAND);
    }
    kprintln!("[reboot] {OFF_BY_HAND}");
    loop {
        unsafe { asm!("cli; hlt", options(nomem, nostack)) };
    }
}

const OFF_BY_HAND: &str = "Everything is saved.\nHold the power button to turn the computer off.";

fn save_settings() {
    if !crate::vr_captures::finish(30_000_000_000) {
        kprintln!("[reboot] some pictures or recordings are not on the disk");
    }
    if !crate::fat32::finish(10_000_000_000) {
        kprintln!("[reboot] some settings are not on the boot disk");
    }
}

fn stop_devices() {
    crate::wifi::shutdown_for_reboot();
    crate::net::shutdown_for_reboot();
    crate::hda::shutdown();
    crate::nvgpu::shutdown_if_active();
    crate::xhci::shutdown();
    crate::ahci::shutdown();
    crate::nvme::shutdown();
    crate::power::restore_auto_fans();
}

fn reset() -> ! {
    match crate::acpi::fadt_reset_info() {
        Some((space, addr, val)) => {
            kprintln!(
                "[reboot] DMA quiesced; reset via ACPI FADT space={space} addr={addr:#x} val={val:#x}"
            );
        }
        None => kprintln!("[reboot] DMA quiesced; reset via PCI 0xCF9"),
    }
    busy_wait_us(5_000);
    reset_now()
}

/// The reset alone. It takes no lock, so each core can do it while another one hangs.
pub fn reset_now() -> ! {
    unsafe {
        asm!("cli", options(nomem, nostack));
        // 1. Official ACPI FADT RESET_REG (matches Linux acpi_reboot(); fires vendor SMM/EC reset when present).
        for _ in 0..2 {
            if crate::acpi::try_fadt_reset() {
                busy_wait_us(50_000);
            } else {
                break;
            }
        }
        // 2. PCI Reset Control Register (0xCF9): warm reset, then full platform reset fallback.
        outb(0xCF9, 0x02);
        busy_wait_us(50);
        outb(0xCF9, 0x06);
        busy_wait_us(50_000);
        outb(0xCF9, 0x0E);
        busy_wait_us(50_000);
        // 3. Fallback: i8042 keyboard controller reset pulse.
        for _ in 0..10_000 {
            if (inb(0x64) & 0x02) == 0 {
                break;
            }
            core::hint::spin_loop();
        }
        outb(0x64, 0xFE);
        busy_wait_us(20_000);
        // 4. Final fallback: zero IDT + int3 triple fault.
        let null_idtr: [u8; 10] = [0; 10];
        asm!(
            "lidt [{}]",
            "int3",
            in(reg) null_idtr.as_ptr(),
            options(noreturn)
        );
    }
}

#[inline]
fn clock() -> Clock {
    CLOCK[CORRECTED.load(Ordering::Acquire) as usize].get()
}

#[inline]
pub fn tsc_hz() -> u64 {
    clock().hz
}

fn read_timer(port: u16) -> Reading {
    Reading::best(|| {
        let before = unsafe { _rdtsc() };
        let timer = unsafe { crate::pci::inl(port) };
        Reading {
            before,
            timer,
            after: unsafe { _rdtsc() },
        }
    })
}

/// Starts the measurement of the rate. `port` belongs to the timer of ACPI.
pub fn begin_rate(port: Option<u16>) {
    let mut rate = RATE.lock();
    rate.check = port.map(|port| Check::new(tsc_hz(), read_timer(port)));
    rate.port = port.unwrap_or(0);
    rate.next_ns = now_nanos() + RATE_STEP_NS;
    rate.result = if port.is_some() {
        "runs"
    } else {
        "no ACPI timer"
    };
    RATE_ACTIVE.store(rate.check.is_some(), Ordering::Release);
}

/// Corrects the rate as soon as the measurement is good enough. The main loop calls it in each pass.
pub fn poll_rate() {
    if !RATE_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let now = now_nanos();
    let mut rate = RATE.lock();
    let (port, next_ns) = (rate.port, rate.next_ns);
    let Some(check) = rate.check.as_mut().filter(|_| now >= next_ns) else {
        return;
    };
    let result = check.add(read_timer(port));
    rate.next_ns = now + RATE_STEP_NS;
    let first = tsc_hz();
    match result {
        Rate::Early => return,
        Rate::Far(hz) => {
            rate.timer_hz = hz;
            kprintln!(
                "[clock] the ACPI timer gives {:.3} MHz for the TSC, {} gave {:.3} MHz. CranOS measures again",
                hz as f64 / 1e6,
                rate.source,
                first as f64 / 1e6
            );
            return;
        }
        Rate::Found(hz) => {
            rate.timer_hz = hz;
            CLOCK[1].set(clock().with_rate(unsafe { _rdtsc() }, hz));
            CORRECTED.store(true, Ordering::Release);
            crate::smp::correct_timers(first, hz);
            rate.result = "corrected";
            kprintln!(
                "[clock] TSC {:.3} MHz by the ACPI timer after {} ms, {} gave {:.3} MHz, {:+} ppm",
                hz as f64 / 1e6,
                now / 1_000_000,
                rate.source,
                first as f64 / 1e6,
                clock_rate::difference_ppm(first, hz)
            );
        }
        Rate::Unusable(hz) => {
            rate.timer_hz = hz;
            rate.result = "unusable";
            kprintln!(
                "[clock] the ACPI timer gives {hz} Hz for the TSC. CranOS keeps {first} Hz from {}",
                rate.source
            );
        }
    }
    rate.check = None;
    RATE_ACTIVE.store(false, Ordering::Release);
}

/// Waits until the rate is final. A guest keeps the rate of its start.
pub async fn final_rate() {
    while RATE_ACTIVE.load(Ordering::Acquire) {
        poll_rate();
        cranos_runtime::checkpoint().await;
    }
}

/// The rates for Diagnostics. Returns false when the ACPI timer gave no result that counts.
pub fn clock_text() -> (bool, alloc::string::String) {
    let rate = RATE.lock();
    let first = First {
        hz: CLOCK[0].get().hz,
        agree: rate.agree,
    };
    let runs = rate.check.is_some();
    let good = runs || CORRECTED.load(Ordering::Acquire) || rate.timer_hz == 0 && rate.agree;
    (
        good,
        clock_rate::text(rate.source, first, rate.timer_hz, tsc_hz(), runs),
    )
}

/// Name of the active initial TSC clock calibration source.
pub fn clock_source_name() -> &'static str {
    let source = RATE.lock().source;
    if source.is_empty() { "TSC" } else { source }
}

/// The rates for `GET /health`.
pub fn clock_json() -> alloc::string::String {
    let rate = RATE.lock();
    let first = CLOCK[0].get().hz;
    let hz = tsc_hz();
    cranos_runtime::kernel_core_npt_fat32_hotpath::format_clock_json(
        &cranos_runtime::kernel_core_npt_fat32_hotpath::ClockJsonInput {
            now_ns: now_nanos(),
            source: rate.source,
            first_hz: first,
            first_agrees: rate.agree,
            timer_hz: rate.timer_hz,
            hz,
            first_error_ppm: clock_rate::difference_ppm(first, hz),
            state: rate.result,
        },
    )
}

#[inline]
pub fn now_nanos() -> u64 {
    clock().now(unsafe { _rdtsc() })
}

/// The TSC and its time from one reading.
pub fn moment() -> Moment {
    clock().moment(|| unsafe { _rdtsc() })
}

/// Re-anchors the monotonic TSC clock after ACPI S3 resume so `now_nanos()` stays monotonic
/// even when firmware/hardware resets the CPU TSC to 0 across deep sleep.
pub fn reanchor_clock_after_resume(pre_sleep_ns: u64) {
    let cur_hz = clock().hz.max(1);
    let now_tsc = unsafe { _rdtsc() };
    let anchored = Clock {
        tsc: now_tsc,
        ns: pre_sleep_ns,
        hz: cur_hz,
    };
    CLOCK[0].set(anchored);
    CLOCK[1].set(anchored);
    let mut rate = RATE.lock();
    rate.check = None;
    RATE_ACTIVE.store(false, Ordering::Release);
}

pub fn busy_wait_us(us: u64) {
    let target = now_nanos().saturating_add(us * 1_000);
    while now_nanos() < target {
        core::hint::spin_loop();
    }
}
