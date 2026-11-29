//! Bare-metal power, thermal, fan, and CMOS RTC management for CranOS.
//!
//! - AMD Zen (Family 0x17/0x19/0x1A): dynamic hardware P-states (`MSR 0xC001_0062`),
//!   Core Performance Boost gating (`MSR 0xC001_0015` bit 25), and live SMN `Tctl`
//!   temperature polling via PCI `00:00.0` (`0x0005_9800`).
//! - Clevo NH5xAx laptops (PCI subsystem vendor `0x1558`): direct ACPI EC (`0x62`/`0x66`)
//!   quiet fan curve via EC command `0xC1` (`FCMD=0xF8`, `FDAT=0xF9`, `FBUF=0xFA`),
//!   with guaranteed rollback to EC auto duty (`FDAT=0xFF`, `FBUF=1..=4`, `FCMD=0xC1`)
//!   on reboot, panic, or CPU exception.
//! - Hypervisor / non-Clevo / Intel hosts skip unsupported hardware registers cleanly.

use alloc::format;
use alloc::string::String;
use core::arch::asm;
use core::arch::x86_64::__cpuid;
use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};

use crate::cpu;
use crate::kprintln;
use crate::serial::{inb, outb};
use crate::smp;

const PCI_CONFIG_ADDR: u16 = 0xCF8;
const PCI_CONFIG_DATA: u16 = 0xCFC;

// AMD Zen hardware P-state & boost MSRs
const MSR_AMD_HWCR: u32 = 0xC001_0015;
const HWCR_CPB_DIS_BIT: u64 = 1 << 25;
const MSR_AMD_PSTATE_CUR_LIM: u32 = 0xC001_0061;
const MSR_AMD_PSTATE_CTL: u32 = 0xC001_0062;
const MSR_AMD_PSTATE_DEF_BASE: u32 = 0xC001_0064;

// AMD Zen 2/3 SMN thermal sensor (k10temp F17H_M01H_THM_TCON_CUR_TMP)
const AMD_SMN_THM_TCON_CUR_TMP: u32 = 0x0005_9800;

// Standard ACPI Embedded Controller I/O ports (Clevo NH5xAx DSDT/SSDT4 _CRS)
const EC_DATA_PORT: u16 = 0x62;
const EC_CMD_PORT: u16 = 0x66;
const EC_CMD_READ: u8 = 0x80;
const EC_CMD_WRITE: u8 = 0x81;
const EC_STAT_OBF: u8 = 0x01;
const EC_STAT_IBF: u8 = 0x02;

// Clevo NH5xAx EC81 RAM mailbox offsets (ssdt4.dsl OperationRegion EC81)
const CLEVO_EC_FCMD: u8 = 0xF8;
const CLEVO_EC_FDAT: u8 = 0xF9;
const CLEVO_EC_FBUF: u8 = 0xFA;
const CLEVO_EC_CMD_FAN: u8 = 0xC1;

// Exact samarch (Ryzen 9 3950X / Clevo NH5xAx) fan curve tables
const AUTO_FAN_T: [u8; 7] = [55, 85, 90, 93, 96, 98, 99];
const AUTO_FAN_D: [u8; 7] = [42, 48, 55, 75, 190, 235, 255];

const QUIET_FAN_T: [u8; 7] = [55, 84, 89, 92, 95, 97, 99];
const QUIET_FAN_D: [u8; 7] = [38, 42, 48, 64, 150, 220, 255];

const TURBO_FAN_T: [u8; 7] = [50, 72, 82, 88, 93, 96, 98];
const TURBO_FAN_D: [u8; 7] = [55, 95, 145, 185, 215, 240, 255];

const GPU_IDLE_DUTY: u8 = 38;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PowerProfile {
    Auto = 0,
    Quiet = 1,
    Turbo = 2,
}

impl PowerProfile {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Quiet,
            2 => Self::Turbo,
            _ => Self::Auto,
        }
    }

    pub fn from_str_name(s: &str) -> Option<Self> {
        let lower = s.trim();
        if lower.eq_ignore_ascii_case("auto") || lower.eq_ignore_ascii_case("balanced") {
            Some(Self::Auto)
        } else if lower.eq_ignore_ascii_case("quiet") || lower.eq_ignore_ascii_case("silent") {
            Some(Self::Quiet)
        } else if lower.eq_ignore_ascii_case("turbo") || lower.eq_ignore_ascii_case("performance") {
            Some(Self::Turbo)
        } else {
            None
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Quiet => "Quiet",
            Self::Turbo => "Turbo",
        }
    }

    pub const fn next(self) -> Self {
        match self {
            Self::Auto => Self::Quiet,
            Self::Quiet => Self::Turbo,
            Self::Turbo => Self::Auto,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PowerSnapshot {
    pub profile: PowerProfile,
    pub temp_c: Option<u8>,
    pub pstate: u8,
    pub pstate_mhz: u32,
    pub boost_enabled: bool,
    pub fan_duty: Option<u8>,
    pub has_pstate: bool,
    pub has_clevo_ec: bool,
    pub is_hypervisor: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct RtcDateTime {
    pub year: u16,
    pub month: u8,
    pub day: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
}

static IS_HYPERVISOR: AtomicBool = AtomicBool::new(false);
static HAS_AMD_PSTATES: AtomicBool = AtomicBool::new(false);
static HAS_AMD_SMN_TEMP: AtomicBool = AtomicBool::new(false);
static HAS_CLEVO_EC: AtomicBool = AtomicBool::new(false);
static CLEVO_MANUAL_ACTIVE: AtomicBool = AtomicBool::new(false);

static MAX_PSTATE: AtomicU8 = AtomicU8::new(0);
static PSTATE_MHZ: [AtomicU32; 8] = [const { AtomicU32::new(0) }; 8];

static PROFILE: AtomicU8 = AtomicU8::new(PowerProfile::Auto as u8);
static TARGET_PSTATE: AtomicU8 = AtomicU8::new(0);
static TARGET_BOOST: AtomicBool = AtomicBool::new(false);
static LAST_TEMP_C: AtomicU8 = AtomicU8::new(0);
static LAST_FAN_DUTY: AtomicU8 = AtomicU8::new(0);
static LAST_WRITTEN_DUTY: AtomicU8 = AtomicU8::new(0);
static LAST_TICK_NS: AtomicU64 = AtomicU64::new(0);
static LAST_BUSY_NS: AtomicU64 = AtomicU64::new(0);
static THERMAL_TIER: AtomicU8 = AtomicU8::new(0); // 0=normal, 1=warm(P1), 2=hot(P2)

#[inline]
unsafe fn outl(port: u16, val: u32) {
    unsafe { asm!("out dx, eax", in("dx") port, in("eax") val, options(nomem, nostack, preserves_flags)) };
}

#[inline]
unsafe fn inl(port: u16) -> u32 {
    let val: u32;
    unsafe { asm!("in eax, dx", in("dx") port, out("eax") val, options(nomem, nostack, preserves_flags)) };
    val
}

fn pci_read32(bus: u8, dev: u8, func: u8, offset: u8) -> u32 {
    let addr = 0x8000_0000u32
        | ((bus as u32) << 16)
        | ((dev as u32) << 11)
        | ((func as u32) << 8)
        | ((offset as u32) & 0xFC);
    unsafe {
        outl(PCI_CONFIG_ADDR, addr);
        inl(PCI_CONFIG_DATA)
    }
}

fn pci_write32(bus: u8, dev: u8, func: u8, offset: u8, val: u32) {
    let addr = 0x8000_0000u32
        | ((bus as u32) << 16)
        | ((dev as u32) << 11)
        | ((func as u32) << 8)
        | ((offset as u32) & 0xFC);
    unsafe {
        outl(PCI_CONFIG_ADDR, addr);
        outl(PCI_CONFIG_DATA, val);
    }
}

fn ec_wait_ibf_clear() -> bool {
    for _ in 0..40_000 {
        if (unsafe { inb(EC_CMD_PORT) } & EC_STAT_IBF) == 0 {
            return true;
        }
        core::hint::spin_loop();
    }
    false
}

fn ec_wait_obf_set() -> bool {
    for _ in 0..40_000 {
        if (unsafe { inb(EC_CMD_PORT) } & EC_STAT_OBF) != 0 {
            return true;
        }
        core::hint::spin_loop();
    }
    false
}

fn ec_write_ram(offset: u8, val: u8) -> bool {
    if !ec_wait_ibf_clear() {
        return false;
    }
    unsafe { outb(EC_CMD_PORT, EC_CMD_WRITE) };
    if !ec_wait_ibf_clear() {
        return false;
    }
    unsafe { outb(EC_DATA_PORT, offset) };
    if !ec_wait_ibf_clear() {
        return false;
    }
    unsafe { outb(EC_DATA_PORT, val) };
    ec_wait_ibf_clear()
}

#[allow(dead_code)]
fn ec_read_ram(offset: u8) -> Option<u8> {
    if !ec_wait_ibf_clear() {
        return None;
    }
    unsafe { outb(EC_CMD_PORT, EC_CMD_READ) };
    if !ec_wait_ibf_clear() {
        return None;
    }
    unsafe { outb(EC_DATA_PORT, offset) };
    if !ec_wait_obf_set() {
        return None;
    }
    Some(unsafe { inb(EC_DATA_PORT) })
}

fn clevo_write_fan_duties(cpu_duty: u8, gpu_duty: u8) -> bool {
    if !HAS_CLEVO_EC.load(Ordering::Acquire) {
        return false;
    }
    // Exact Clevo NH5xAx ACPI WMBB 0x68 (SetFanDuty) EC sequence from ssdt4.dsl:
    // Channel 1 = CPU fan, Channels 2..4 = GPU/chassis fans.
    let duties = [
        (1u8, cpu_duty),
        (2u8, gpu_duty),
        (3u8, gpu_duty),
        (4u8, gpu_duty),
    ];
    for (ch, duty) in duties {
        if !ec_write_ram(CLEVO_EC_FDAT, ch)
            || !ec_write_ram(CLEVO_EC_FBUF, duty)
            || !ec_write_ram(CLEVO_EC_FCMD, CLEVO_EC_CMD_FAN)
        {
            return false;
        }
        cpu::busy_wait_us(250);
    }
    CLEVO_MANUAL_ACTIVE.store(true, Ordering::Release);
    LAST_WRITTEN_DUTY.store(cpu_duty, Ordering::Release);
    true
}

/// Immediately restores all 4 Clevo EC fan channels back to firmware automatic control
/// (exact ACPI WMBB 0x69 / payload 0x0f rollback). Safe to call from reboot/panic/exception.
pub fn restore_auto_fans() {
    if !HAS_CLEVO_EC.load(Ordering::Acquire) || !CLEVO_MANUAL_ACTIVE.swap(false, Ordering::AcqRel) {
        return;
    }
    for ch in 1..=4u8 {
        let _ = ec_write_ram(CLEVO_EC_FDAT, 0xFF);
        let _ = ec_write_ram(CLEVO_EC_FBUF, ch);
        let _ = ec_write_ram(CLEVO_EC_FCMD, CLEVO_EC_CMD_FAN);
        cpu::busy_wait_us(250);
    }
}

fn read_amd_smn_tctl_c() -> Option<u8> {
    if !HAS_AMD_SMN_TEMP.load(Ordering::Acquire) {
        return None;
    }
    pci_write32(0, 0, 0, 0x60, AMD_SMN_THM_TCON_CUR_TMP);
    let raw = pci_read32(0, 0, 0, 0x64);
    if raw == 0 || raw == 0xFFFF_FFFF {
        return None;
    }
    let mut tctl_mc = (((raw >> 21) & 0x7FF) as i32) * 125;
    if (raw & (1 << 19)) != 0 {
        tctl_mc -= 49_000;
    }
    let c = tctl_mc / 1000;
    if (1..=120).contains(&c) {
        Some(c as u8)
    } else {
        None
    }
}

/// Applies the active P-state and Core Performance Boost setting on the calling CPU core.
pub fn apply_current_core_policy() {
    if !HAS_AMD_PSTATES.load(Ordering::Acquire) {
        return;
    }
    let pstate = TARGET_PSTATE.load(Ordering::Acquire).min(MAX_PSTATE.load(Ordering::Relaxed));
    let boost = TARGET_BOOST.load(Ordering::Acquire);
    unsafe {
        let hwcr = cpu::rdmsr(MSR_AMD_HWCR);
        let next_hwcr = if boost {
            hwcr & !HWCR_CPB_DIS_BIT
        } else {
            hwcr | HWCR_CPB_DIS_BIT
        };
        if next_hwcr != hwcr {
            cpu::wrmsr(MSR_AMD_HWCR, next_hwcr);
        }
        cpu::wrmsr(MSR_AMD_PSTATE_CTL, pstate as u64);
    }
}

fn apply_policy_all_cores(pstate: u8, boost: bool) {
    if !HAS_AMD_PSTATES.load(Ordering::Acquire) {
        return;
    }
    let max_p = MAX_PSTATE.load(Ordering::Relaxed);
    let clamped = pstate.min(max_p);
    let prev_p = TARGET_PSTATE.swap(clamped, Ordering::AcqRel);
    let prev_b = TARGET_BOOST.swap(boost, Ordering::AcqRel);
    if prev_p == clamped && prev_b == boost {
        return;
    }
    let cores = smp::physical_cores();
    smp::parallel_run(cores, &|_wid, _total| {
        apply_current_core_policy();
    });
}

fn interpolate_curve(temp_c: u8, ts: &[u8; 7], ds: &[u8; 7]) -> u8 {
    if temp_c <= ts[0] {
        return ds[0];
    }
    for i in 1..ts.len() {
        if temp_c <= ts[i] {
            let t0 = ts[i - 1] as i32;
            let t1 = ts[i] as i32;
            let d0 = ds[i - 1] as i32;
            let d1 = ds[i] as i32;
            let num = (temp_c as i32 - t0) * (d1 - d0);
            let den = (t1 - t0).max(1);
            return (d0 + num / den).clamp(0, 255) as u8;
        }
    }
    ds[ts.len() - 1]
}

pub fn init() {
    let leaf0 = __cpuid(0);
    let leaf1 = __cpuid(1);
    let hypervisor = (leaf1.ecx & (1 << 31)) != 0;
    IS_HYPERVISOR.store(hypervisor, Ordering::Release);

    let mut vendor = [0u8; 12];
    vendor[0..4].copy_from_slice(&leaf0.ebx.to_le_bytes());
    vendor[4..8].copy_from_slice(&leaf0.edx.to_le_bytes());
    vendor[8..12].copy_from_slice(&leaf0.ecx.to_le_bytes());
    let is_amd = &vendor == b"AuthenticAMD";

    let base_fam = (leaf1.eax >> 8) & 0xF;
    let ext_fam = (leaf1.eax >> 20) & 0xFF;
    let family = if base_fam == 0xF {
        base_fam + ext_fam
    } else {
        base_fam
    };

    if hypervisor {
        kprintln!("[power] Running inside hypervisor: skipping bare-metal P-state/SMN/EC control");
        return;
    }

    if is_amd && matches!(family, 0x17 | 0x19 | 0x1A) {
        // Probe AMD hardware P-states (MSR 0xC001_0061 / 0xC001_0064..0xC001_006B)
        let cur_lim = unsafe { cpu::rdmsr(MSR_AMD_PSTATE_CUR_LIM) };
        let max_p = ((cur_lim >> 4) & 0x7) as u8;
        let mut valid_max = 0u8;
        for p in 0..=max_p.min(7) {
            let def = unsafe { cpu::rdmsr(MSR_AMD_PSTATE_DEF_BASE + p as u32) };
            if (def & (1u64 << 63)) != 0 {
                let fid = (def & 0xFF) as u32;
                let did = ((def >> 8) & 0x3F) as u32;
                let mhz = if did > 0 { (fid * 200) / did } else { 0 };
                PSTATE_MHZ[p as usize].store(mhz, Ordering::Relaxed);
                valid_max = p;
            }
        }
        if PSTATE_MHZ[0].load(Ordering::Relaxed) > 0 {
            MAX_PSTATE.store(valid_max, Ordering::Release);
            HAS_AMD_PSTATES.store(true, Ordering::Release);
            // Start cool & quiet at lowest P-state + boost OFF until inference begins!
            TARGET_PSTATE.store(valid_max, Ordering::Release);
            TARGET_BOOST.store(false, Ordering::Release);
            let cores = smp::physical_cores();
            smp::parallel_run(cores, &|_wid, _total| {
                apply_current_core_policy();
            });
            kprintln!(
                "[power] AMD Zen (fam={:#x}) P-states P0={}MHz..P{}={}MHz (idle -> P{}, boost OFF)",
                family,
                PSTATE_MHZ[0].load(Ordering::Relaxed),
                valid_max,
                PSTATE_MHZ[valid_max as usize].load(Ordering::Relaxed),
                valid_max
            );
        }

        // Probe AMD Root Complex SMN thermal sensor (PCI 00:00.0 vendor 0x1022)
        let host_id = pci_read32(0, 0, 0, 0x00);
        if (host_id & 0xFFFF) == 0x1022 {
            HAS_AMD_SMN_TEMP.store(true, Ordering::Release);
            if let Some(t) = read_amd_smn_tctl_c() {
                LAST_TEMP_C.store(t, Ordering::Release);
                kprintln!("[power] AMD SMN Tctl live sensor online ({} C)", t);
            } else {
                HAS_AMD_SMN_TEMP.store(false, Ordering::Release);
            }
        }
    }

    // Probe Clevo NH5xAx laptop via PCI Subsystem Vendor ID 0x1558 on host/LPC bridge
    let sub0 = pci_read32(0, 0, 0, 0x2C);
    let sub_lpc = pci_read32(0, 0x14, 3, 0x2C);
    let is_clevo = (sub0 & 0xFFFF) == 0x1558 || (sub_lpc & 0xFFFF) == 0x1558;
    if is_clevo && unsafe { inb(EC_CMD_PORT) } != 0xFF {
        HAS_CLEVO_EC.store(true, Ordering::Release);
        let init_temp = LAST_TEMP_C.load(Ordering::Acquire).max(45);
        let init_duty = interpolate_curve(init_temp, &AUTO_FAN_T, &AUTO_FAN_D);
        LAST_FAN_DUTY.store(init_duty, Ordering::Release);
        let ok = clevo_write_fan_duties(init_duty, GPU_IDLE_DUTY);
        kprintln!(
            "[power] Clevo EC fan control enabled (subsys={:#010x} cpu_duty={} gpu_duty={} ok={})",
            sub0,
            init_duty,
            GPU_IDLE_DUTY,
            ok
        );
    }

    let now = cpu::now_nanos();
    LAST_TICK_NS.store(now, Ordering::Relaxed);
    LAST_BUSY_NS.store(0, Ordering::Relaxed);
}

pub fn set_profile(profile: PowerProfile) {
    PROFILE.store(profile as u8, Ordering::Release);
    // Force an immediate re-evaluation on next tick.
    LAST_TICK_NS.store(0, Ordering::Relaxed);
}

pub fn cycle_profile() -> PowerProfile {
    let next = PowerProfile::from_u8(PROFILE.load(Ordering::Acquire)).next();
    set_profile(next);
    next
}

pub fn profile() -> PowerProfile {
    PowerProfile::from_u8(PROFILE.load(Ordering::Acquire))
}

/// Periodic bare-metal thermal, P-state, and Clevo EC fan tick.
/// Returns `true` when telemetry changed enough to refresh the UI pill.
pub fn tick(busy: bool) -> bool {
    let now = cpu::now_nanos();
    if busy {
        LAST_BUSY_NS.store(now, Ordering::Relaxed);
    }

    // Immediate boost-up when starting inference so TTFT never waits for the 500ms tick!
    let prof = profile();
    let max_p = MAX_PSTATE.load(Ordering::Relaxed);
    if busy && HAS_AMD_PSTATES.load(Ordering::Acquire) {
        let tier = THERMAL_TIER.load(Ordering::Relaxed);
        let (want_p, want_boost) = match prof {
            PowerProfile::Quiet => (max_p, false),
            PowerProfile::Auto => match tier {
                2 => (max_p, false),
                1 => (1u8.min(max_p), false),
                _ => (0, true),
            },
            PowerProfile::Turbo => match tier {
                2 => (1u8.min(max_p), false),
                _ => (0, true),
            },
        };
        if TARGET_PSTATE.load(Ordering::Acquire) != want_p
            || TARGET_BOOST.load(Ordering::Acquire) != want_boost
        {
            apply_policy_all_cores(want_p, want_boost);
        }
    }

    let last = LAST_TICK_NS.load(Ordering::Relaxed);
    if last != 0 && now.saturating_sub(last) < 500_000_000 {
        return false;
    }
    let dt_ms = if last == 0 {
        500
    } else {
        (now.saturating_sub(last) / 1_000_000).clamp(100, 2000)
    };
    LAST_TICK_NS.store(now, Ordering::Relaxed);

    let prev_temp = LAST_TEMP_C.load(Ordering::Relaxed);
    let temp_opt = read_amd_smn_tctl_c();
    if let Some(t) = temp_opt {
        LAST_TEMP_C.store(t, Ordering::Release);
    }
    let temp = temp_opt.unwrap_or(prev_temp);

    // Update thermal throttle tier with hysteresis (matches samarch thermal-throttle)
    let mut tier = THERMAL_TIER.load(Ordering::Relaxed);
    if temp >= 90 {
        tier = 2;
    } else if temp >= 86 {
        tier = tier.max(1);
    } else if temp <= 80 {
        tier = 0;
    } else if temp <= 84 && tier == 2 {
        tier = 1;
    }
    THERMAL_TIER.store(tier, Ordering::Relaxed);

    // Dynamic P-state + CPB boost policy across all online physical cores
    if HAS_AMD_PSTATES.load(Ordering::Acquire) {
        let idle_for_ns = now.saturating_sub(LAST_BUSY_NS.load(Ordering::Relaxed));
        let is_active = busy || idle_for_ns < 1_500_000_000;
        let (want_p, want_boost) = if !is_active {
            // Silent idle: lowest P-state + boost OFF
            (max_p, false)
        } else {
            match prof {
                PowerProfile::Quiet => (max_p, false),
                PowerProfile::Auto => match tier {
                    2 => (max_p, false),
                    1 => (1u8.min(max_p), false),
                    _ => (0, true),
                },
                PowerProfile::Turbo => match tier {
                    2 => (1u8.min(max_p), false),
                    _ => (0, true),
                },
            }
        };
        apply_policy_all_cores(want_p, want_boost);
    }

    // Slew-limited Clevo NH5xAx EC fan control
    if HAS_CLEVO_EC.load(Ordering::Acquire) {
        let (ts, ds) = match prof {
            PowerProfile::Auto => (&AUTO_FAN_T, &AUTO_FAN_D),
            PowerProfile::Quiet => (&QUIET_FAN_T, &QUIET_FAN_D),
            PowerProfile::Turbo => (&TURBO_FAN_T, &TURBO_FAN_D),
        };
        let target_duty = interpolate_curve(temp.max(40), ts, ds);
        let cur_duty = LAST_FAN_DUTY.load(Ordering::Relaxed);
        let next_duty = if temp >= 96 {
            // Emergency fast clamp (matches samarch FAST_HIGH_TEMP=96)
            target_duty.max(190)
        } else if target_duty > cur_duty {
            let max_up = ((20u64 * dt_ms) / 1000).max(2) as u8;
            cur_duty.saturating_add(max_up).min(target_duty)
        } else if target_duty < cur_duty {
            let max_dn = ((7u64 * dt_ms) / 1000).max(1) as u8;
            cur_duty.saturating_sub(max_dn).max(target_duty)
        } else {
            cur_duty
        };
        LAST_FAN_DUTY.store(next_duty, Ordering::Release);

        let last_written = LAST_WRITTEN_DUTY.load(Ordering::Relaxed);
        let diff = next_duty.abs_diff(last_written);
        if diff >= 8 || (temp >= 96 && next_duty != last_written) || last_written == 0 {
            let _ = clevo_write_fan_duties(next_duty, GPU_IDLE_DUTY);
        }
    }

    prev_temp != temp || last == 0
}

pub fn snapshot() -> PowerSnapshot {
    let p = TARGET_PSTATE.load(Ordering::Acquire);
    let mhz = PSTATE_MHZ[(p as usize).min(7)].load(Ordering::Relaxed);
    let temp = LAST_TEMP_C.load(Ordering::Acquire);
    let fan = LAST_FAN_DUTY.load(Ordering::Acquire);
    PowerSnapshot {
        profile: profile(),
        temp_c: if HAS_AMD_SMN_TEMP.load(Ordering::Acquire) && temp > 0 {
            Some(temp)
        } else {
            None
        },
        pstate: p,
        pstate_mhz: mhz,
        boost_enabled: TARGET_BOOST.load(Ordering::Acquire),
        fan_duty: if HAS_CLEVO_EC.load(Ordering::Acquire) && fan > 0 {
            Some(fan)
        } else {
            None
        },
        has_pstate: HAS_AMD_PSTATES.load(Ordering::Acquire),
        has_clevo_ec: HAS_CLEVO_EC.load(Ordering::Acquire),
        is_hypervisor: IS_HYPERVISOR.load(Ordering::Acquire),
    }
}

pub fn format_header_pill() -> String {
    let s = snapshot();
    if let Some(t) = s.temp_c {
        let fan_part = if let Some(d) = s.fan_duty {
            let pct = ((d as u32) * 100) / 255;
            format!(" | Fan {}%", pct)
        } else {
            String::new()
        };
        if s.has_pstate {
            let b = if s.boost_enabled { "+" } else { "" };
            format!("{}C | P{}{} ({}MHz){}", t, s.pstate, b, s.pstate_mhz, fan_part)
        } else {
            format!("{}C{}", t, fan_part)
        }
    } else if s.is_hypervisor {
        String::from("VM Idle HLT")
    } else {
        String::from("Bare-Metal HLT")
    }
}

fn cmos_read(reg: u8) -> u8 {
    unsafe {
        outb(0x70, reg | 0x80);
        inb(0x71)
    }
}

fn bcd_to_bin(v: u8) -> u8 {
    (v & 0x0F) + ((v >> 4) * 10)
}

/// Reads the hardware CMOS Real-Time Clock (UTC) directly via I/O ports `0x70`/`0x71`.
pub fn rtc_utc() -> RtcDateTime {
    // Wait briefly if Update-In-Progress (bit 7 of status reg A) is set.
    for _ in 0..10_000 {
        if (cmos_read(0x0A) & 0x80) == 0 {
            break;
        }
        core::hint::spin_loop();
    }
    let mut sec = cmos_read(0x00);
    let mut min = cmos_read(0x02);
    let mut hour = cmos_read(0x04);
    let mut day = cmos_read(0x07);
    let mut month = cmos_read(0x08);
    let mut year = cmos_read(0x09);
    let reg_b = cmos_read(0x0B);

    let is_bcd = (reg_b & 0x04) == 0;
    let is_24h = (reg_b & 0x02) != 0;
    let pm = (hour & 0x80) != 0;
    hour &= 0x7F;

    if is_bcd {
        sec = bcd_to_bin(sec);
        min = bcd_to_bin(min);
        hour = bcd_to_bin(hour);
        day = bcd_to_bin(day);
        month = bcd_to_bin(month);
        year = bcd_to_bin(year);
    }
    if !is_24h {
        if pm && hour < 12 {
            hour += 12;
        } else if !pm && hour == 12 {
            hour = 0;
        }
    }
    RtcDateTime {
        year: 2000u16 + year as u16,
        month,
        day,
        hour,
        minute: min,
        second: sec,
    }
}
