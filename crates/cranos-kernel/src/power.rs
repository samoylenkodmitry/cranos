//! Bare-metal power, thermal, dual-sensor Clevo EC fan, and CMOS RTC management for CranOS.
//!
//! - AMD Zen (Family 0x17/0x19/0x1A): dynamic hardware P-states (`MSR 0xC001_0062`),
//!   Core Performance Boost gating (`MSR 0xC001_0015` bit 25), and live SMN `Tctl`
//!   temperature polling via PCI `00:00.0` (`0x0005_9800`).
//! - Clevo NH5xAx laptops (PCI subsystem vendor `0x1558`): ports `clevo-thermald` /
//!   `QUIET-90-84` policy directly to bare metal via ACPI EC (`0x62`/`0x66`):
//!   - Quiet CPU curve up to configurable target (default 95 C) with 96 C firm clamp
//!     and 98 C emergency 100% override.
//!   - Live EC GPU temperature readback (`FDAT=0x00, FCMD=0xC0`) driving the exact
//!     GPU fan curve (60..90 C, 89 C firm clamp, 90 C immediate 100% override) so the
//!     display-driving RTX 2070 stays quiet at idle and never reaches its 98 C shutoff.
//!   - Guaranteed rollback to EC auto duty (`0x69`) on reboot, panic, or CPU exception.

use alloc::string::String;
use core::arch::x86_64::__cpuid;
use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use cranos_runtime::kernel_tail_13mod_hotpath::format_power_header_pill;

use crate::cpu;
use crate::kprintln;
use crate::pci::{pci_read32, pci_write32};
use crate::serial::{inb, outb};
use crate::smp;
use crate::sync::SpinMutex;
use cranos_runtime::energy::EnergyMeter;
pub use cranos_runtime::power_policy::PowerProfile;
use cranos_runtime::power_policy::{
    ACTIVE_HOLD_NS, ACTIVITY_WINDOW_NS, CLEVO_ALL_CHANNELS_MASK, CLEVO_EC_FBUF, CLEVO_EC_FCMD,
    CLEVO_EC_FDAT, ClevoEcIo, CpuTempStep, FanCurve, START_HOLD_NS, SUSTAINED_CPU_HITS,
    SUSTAINED_GPU_HITS, advance_thermal_tier_for_workload, card_temperature,
    clevo_restore_auto_fans_with, clevo_write_fan_duties_with, evaluate_cpu_temp_sample,
    evaluate_workload, gpu_cooling, gpu_poll_interval_ns, is_light_work,
    is_too_warm_for_extra_work, is_within_hold, select_fan_curves, select_fan_duty_step,
    select_pstate, should_poll_gpu_temp, should_reconcile_pstate, speed_tier,
};

// AMD Zen hardware P-state & boost MSRs
const MSR_AMD_HWCR: u32 = 0xC001_0015;
const HWCR_CPB_DIS_BIT: u64 = 1 << 25;
const MSR_AMD_PSTATE_CUR_LIM: u32 = 0xC001_0061;
const MSR_AMD_PSTATE_CTL: u32 = 0xC001_0062;
const MSR_AMD_PSTATE_DEF_BASE: u32 = 0xC001_0064;

// The energy of the whole processor and its units, for AMD and for Intel
const AMD_ENERGY: [u32; 2] = [0xC001_0299, 0xC001_029B];
const INTEL_ENERGY: [u32; 2] = [0x606, 0x611];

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
const CLEVO_EC_FBF1: u8 = 0xFB;
const CLEVO_EC_CMD_READ_INFO: u8 = 0xC0;

// Exact samarch (`clevo-thermald` / `QUIET-90-84`) silent idle fan curves (base target = 95 C)
const QUIET95_CPU_T: [u8; 7] = [55, 85, 90, 93, 96, 98, 99];
const QUIET95_CPU_D: [u8; 7] = [42, 48, 55, 75, 190, 235, 255];

const QUIET95_GPU_T: [u8; 7] = [60, 78, 84, 85, 87, 89, 90];
const QUIET95_GPU_D: [u8; 7] = [38, 45, 50, 55, 85, 130, 255];

// Active LLM cooling curve for Auto mode while busy: proactively cools the Ryzen 9 3950X
// between 68..88 C so sustained prefill/decode stays locked in P0 (3500 MHz) without hitting 95 C.
const LLM_ACTIVE_CPU_T: [u8; 7] = [55, 68, 76, 82, 87, 91, 95];
const LLM_ACTIVE_CPU_D: [u8; 7] = [85, 130, 175, 210, 235, 250, 255];

const TURBO_CPU_T: [u8; 7] = [50, 65, 74, 80, 85, 90, 94];
const TURBO_CPU_D: [u8; 7] = [55, 120, 165, 205, 235, 255, 255];

const TURBO_GPU_T: [u8; 7] = [55, 70, 78, 82, 85, 88, 90];
const TURBO_GPU_D: [u8; 7] = [50, 95, 140, 175, 210, 240, 255];

// Safe GPU fan fallback if EC GPU temperature ever fails to read
const GPU_FAIL_DUTY_IDLE: u8 = 64;
const GPU_FAIL_DUTY_ACTIVE: u8 = 165;

#[derive(Clone, Copy, Debug)]
pub struct PowerSnapshot {
    pub profile: PowerProfile,
    pub temp_c: Option<u8>,
    pub gpu_temp_c: Option<u8>,
    pub target_temp_c: u8,
    pub pstate: u8,
    pub pstate_mhz: u32,
    pub boost_enabled: bool,
    /// The mean power of the processor in the last second. Some processors have no counter for it.
    pub cpu_w: Option<u32>,
    pub fan_duty: Option<u8>,
    pub gpu_fan_duty: Option<u8>,
    pub has_pstate: bool,
    pub is_hypervisor: bool,
}

static IS_HYPERVISOR: AtomicBool = AtomicBool::new(false);
static HAS_AMD_PSTATES: AtomicBool = AtomicBool::new(false);
static HAS_AMD_SMN_TEMP: AtomicBool = AtomicBool::new(false);
static HAS_INTEL_DTS_TEMP: AtomicBool = AtomicBool::new(false);
static INTEL_USE_PKG_DTS: AtomicBool = AtomicBool::new(false);
static INTEL_TJMAX_C: AtomicU8 = AtomicU8::new(100);
static INTEL_CUR_MHZ: AtomicU32 = AtomicU32::new(0);
static ENERGY: SpinMutex<Option<(EnergyMeter, u32)>> = SpinMutex::new(None);
static CPU_W: AtomicU32 = AtomicU32::new(u32::MAX);
static LIGHT_WORK: AtomicBool = AtomicBool::new(false);
static HAS_CLEVO_EC: AtomicBool = AtomicBool::new(false);
static CLEVO_SUBSYS: AtomicU32 = AtomicU32::new(0);
static CLEVO_MANUAL_MASK: AtomicU8 = AtomicU8::new(0);
static CLEVO_LOGGED_ENABLED: AtomicBool = AtomicBool::new(false);
static PSTATE_RECONCILED: AtomicBool = AtomicBool::new(false);

static MAX_PSTATE: AtomicU8 = AtomicU8::new(0);
static PSTATE_MHZ: [AtomicU32; 8] = [const { AtomicU32::new(0) }; 8];

static PROFILE: AtomicU8 = AtomicU8::new(PowerProfile::Auto as u8);
// Default 95 C quiet ceiling matching samarch clevo-thermald / QUIET-90-84 policy
static TARGET_TEMP_C: AtomicU8 = AtomicU8::new(95);
static TARGET_PSTATE: AtomicU8 = AtomicU8::new(0);
static TARGET_BOOST: AtomicBool = AtomicBool::new(false);
static POLICY_EPOCH: AtomicU64 = AtomicU64::new(0);
static LAST_TEMP_C: AtomicU8 = AtomicU8::new(0);
static LAST_GPU_TEMP_C: AtomicU8 = AtomicU8::new(0);
static MODEL_PACE: (AtomicU8, AtomicU64) = (AtomicU8::new(100), AtomicU64::new(0));
static GPU_COOLING: AtomicBool = AtomicBool::new(false);
static LAST_CPU_DUTY: AtomicU8 = AtomicU8::new(0);
static LAST_GPU_DUTY: AtomicU8 = AtomicU8::new(0);
static LAST_WRITTEN_CPU: AtomicU8 = AtomicU8::new(0);
static LAST_WRITTEN_GPU: AtomicU8 = AtomicU8::new(0);
static MANUAL_CPU_FAN: AtomicU8 = AtomicU8::new(0); // 0 = curve control, 35..=255 = os_tune manual duty
static MANUAL_GPU_FAN: AtomicU8 = AtomicU8::new(0);
static CPU_EMERG_STREAK: AtomicU8 = AtomicU8::new(0);
static LAST_TICK_NS: AtomicU64 = AtomicU64::new(0);
static LAST_BUSY_NS: AtomicU64 = AtomicU64::new(0);
static START_NS: AtomicU64 = AtomicU64::new(0);
static LAST_GPU_BUSY_NS: AtomicU64 = AtomicU64::new(0);
static LAST_GPU_POLL_NS: AtomicU64 = AtomicU64::new(0);
static LAST_PILL_UPDATE_NS: AtomicU64 = AtomicU64::new(0);
static LAST_PILL_CPU_C: AtomicU8 = AtomicU8::new(0);
static LAST_PILL_GPU_C: AtomicU8 = AtomicU8::new(0);
static LAST_PILL_DUTY: AtomicU8 = AtomicU8::new(0);
static ACTIVITY_WIN_START_NS: AtomicU64 = AtomicU64::new(0);
static ACTIVITY_CPU_HITS: AtomicU32 = AtomicU32::new(0);
static ACTIVITY_GPU_HITS: AtomicU32 = AtomicU32::new(0);
static FORCE_TICK: AtomicBool = AtomicBool::new(false);
// 0 = P0+boost, 1 = P0 no-boost, 2 = P1 no-boost, 3 = P2 no-boost
static THERMAL_TIER: AtomicU8 = AtomicU8::new(0);
static TOO_WARM: AtomicBool = AtomicBool::new(false);

// 10-sample moving average ring buffers (`SMOOTH_SAMPLES=10`)
// so single-sample Tctl spikes never rev fans or jitter the header pill.
const SMOOTH_SAMPLES: usize = 10;
static CPU_HIST: [AtomicU8; SMOOTH_SAMPLES] = [const { AtomicU8::new(0) }; SMOOTH_SAMPLES];
static CPU_HIST_IDX: AtomicU8 = AtomicU8::new(0);
static CPU_HIST_LEN: AtomicU8 = AtomicU8::new(0);
static SMOOTH_CPU_C: AtomicU8 = AtomicU8::new(0);

static GPU_HIST: [AtomicU8; SMOOTH_SAMPLES] = [const { AtomicU8::new(0) }; SMOOTH_SAMPLES];
static GPU_HIST_IDX: AtomicU8 = AtomicU8::new(0);
static GPU_HIST_LEN: AtomicU8 = AtomicU8::new(0);
static SMOOTH_GPU_C: AtomicU8 = AtomicU8::new(0);

fn record_smoothed(
    hist: &[AtomicU8; SMOOTH_SAMPLES],
    idx_atom: &AtomicU8,
    len_atom: &AtomicU8,
    out_atom: &AtomicU8,
    sample: u8,
) -> u8 {
    let idx = (idx_atom.load(Ordering::Relaxed) as usize) % SMOOTH_SAMPLES;
    hist[idx].store(sample, Ordering::Relaxed);
    idx_atom.store(((idx + 1) % SMOOTH_SAMPLES) as u8, Ordering::Relaxed);
    let len = len_atom
        .load(Ordering::Relaxed)
        .saturating_add(1)
        .min(SMOOTH_SAMPLES as u8);
    len_atom.store(len, Ordering::Relaxed);
    let mut sum = 0u32;
    for slot in &hist[..len as usize] {
        sum += slot.load(Ordering::Relaxed) as u32;
    }
    let avg = (sum / (len as u32).max(1)) as u8;
    out_atom.store(avg, Ordering::Release);
    avg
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

/// Asks the controller for its next event. The ACPI standard defines both the bit and the command.
/// Zero means no event.
pub fn controller_event() -> Option<u8> {
    const EVENT_WAITS: u8 = 1 << 5;
    const QUERY: u8 = 0x84;
    let status = unsafe { inb(EC_CMD_PORT) };
    // A port without a device reads as ones.
    if status == 0xFF || status & EVENT_WAITS == 0 || !ec_wait_ibf_clear() {
        return None;
    }
    unsafe { outb(EC_CMD_PORT, QUERY) };
    if !ec_wait_ibf_clear() || !ec_wait_obf_set() {
        return None;
    }
    Some(unsafe { inb(EC_DATA_PORT) }).filter(|event| *event != 0)
}

fn read_clevo_ec_gpu_temp_c() -> Option<u8> {
    if !HAS_CLEVO_EC.load(Ordering::Acquire) {
        return None;
    }
    if !ec_write_ram(CLEVO_EC_FDAT, 0x00) || !ec_write_ram(CLEVO_EC_FCMD, CLEVO_EC_CMD_READ_INFO) {
        return None;
    }
    cpu::busy_wait_us(150);
    let b0 = ec_read_ram(CLEVO_EC_FDAT);
    let b1 = ec_read_ram(CLEVO_EC_FBUF);
    let b2 = ec_read_ram(CLEVO_EC_FBF1);
    let _ = ec_write_ram(CLEVO_EC_FCMD, 0x00);

    // In Clevo NH5xAx `0x64` (`Fan2Info`), (FDAT, FBUF) carry GPU remote/local temperatures
    // and FBF1 carries the duty byte. Taking the max plausible temperature across (b0, b1)
    // is order-independent and fail-safe if remote/local positions vary across EC revisions.
    let mut best = 0u8;
    for opt in [b0, b1] {
        if let Some(v) = opt
            && (25..=110).contains(&v)
            && v > best
        {
            best = v;
        }
    }
    if best == 0
        && let Some(v) = b2
        && (35..=105).contains(&v)
        && v.abs_diff(LAST_WRITTEN_GPU.load(Ordering::Relaxed)) > 3
    {
        best = v;
    }
    if best >= 25 { Some(best) } else { None }
}

struct KernelClevoEcIo;

impl ClevoEcIo for KernelClevoEcIo {
    fn write_ram(&mut self, offset: u8, val: u8) -> bool {
        ec_write_ram(offset, val)
    }

    fn delay_us(&mut self, us: u64) {
        cpu::busy_wait_us(us);
    }
}

fn clevo_write_fan_duties(cpu_duty: u8, gpu_duty: u8) -> bool {
    if !HAS_CLEVO_EC.load(Ordering::Acquire) {
        return false;
    }
    let mut io = KernelClevoEcIo;
    if !clevo_write_fan_duties_with(&CLEVO_MANUAL_MASK, cpu_duty, gpu_duty, &mut io) {
        LAST_WRITTEN_CPU.store(0, Ordering::Release);
        LAST_WRITTEN_GPU.store(0, Ordering::Release);
        return false;
    }
    LAST_WRITTEN_CPU.store(cpu_duty, Ordering::Release);
    LAST_WRITTEN_GPU.store(gpu_duty, Ordering::Release);
    true
}

/// Immediately restores all manual Clevo EC fan channels back to firmware automatic control
/// (exact ACPI WMBB 0x69 / payload 0x0f rollback). Keeps un-restored channel bits armed on
/// partial EC failures so subsequent calls retry until all channels return to automatic control.
/// Safe to call from reboot/panic/exception.
pub fn restore_auto_fans() {
    if !HAS_CLEVO_EC.load(Ordering::Acquire) {
        return;
    }
    if (CLEVO_MANUAL_MASK.load(Ordering::Acquire) & CLEVO_ALL_CHANNELS_MASK) == 0 {
        return;
    }
    LAST_WRITTEN_CPU.store(0, Ordering::Release);
    LAST_WRITTEN_GPU.store(0, Ordering::Release);
    let mut io = KernelClevoEcIo;
    let _ = clevo_restore_auto_fans_with(&CLEVO_MANUAL_MASK, &mut io);
}

fn read_intel_dts_temp_c() -> Option<u8> {
    if !HAS_INTEL_DTS_TEMP.load(Ordering::Acquire) {
        return None;
    }
    let msr = if INTEL_USE_PKG_DTS.load(Ordering::Acquire) {
        0x1B1u32 // IA32_PACKAGE_THERM_STATUS
    } else {
        0x19Cu32 // IA32_THERM_STATUS
    };
    let raw = crate::ring0::safe_rdmsr(msr).ok()?;
    if (raw & (1u64 << 31)) == 0 {
        return None;
    }
    let delta = ((raw >> 16) & 0x7F) as u8;
    let tj = INTEL_TJMAX_C.load(Ordering::Acquire);
    let c = tj.saturating_sub(delta);
    if (1..=120).contains(&c) {
        Some(c)
    } else {
        None
    }
}

fn read_intel_cur_mhz() -> u32 {
    if let Ok(raw) = crate::ring0::safe_rdmsr(0x198) {
        let ratio = ((raw >> 8) & 0xFF) as u32;
        if (4..=75).contains(&ratio) {
            return ratio * 100;
        }
    }
    0
}

fn read_cpu_temp_c() -> Option<u8> {
    if HAS_AMD_SMN_TEMP.load(Ordering::Acquire) {
        read_amd_smn_tctl_c()
    } else if HAS_INTEL_DTS_TEMP.load(Ordering::Acquire) {
        read_intel_dts_temp_c()
    } else {
        None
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

/// Returns whether AMD Zen hardware P-state MSRs (`0xC001_0062`/`0xC001_0063`/`0xC001_0015`)
/// were detected and enabled on this CPU.
#[inline]
pub fn has_amd_pstates() -> bool {
    HAS_AMD_PSTATES.load(Ordering::Relaxed)
}

/// Applies the active P-state and Core Performance Boost setting on the calling CPU core.
pub fn apply_current_core_policy() {
    if !HAS_AMD_PSTATES.load(Ordering::Acquire) {
        return;
    }
    let pstate = TARGET_PSTATE
        .load(Ordering::Acquire)
        .min(MAX_PSTATE.load(Ordering::Relaxed));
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
    smp::record_local_hw_clock_state();
}

/// Applies the active P-state and boost setting on the calling core if BSP updated the policy.
#[inline]
pub fn sync_current_core_policy(last_epoch: &mut u64) {
    let cur = POLICY_EPOCH.load(Ordering::Acquire);
    if cur != *last_epoch {
        apply_current_core_policy();
        *last_epoch = cur;
    }
}

fn cpu_w() -> Option<u32> {
    Some(CPU_W.load(Ordering::Relaxed)).filter(|&watts| watts != u32::MAX)
}

fn apply_policy_all_cores(pstate: u8, boost: bool, force: bool) {
    if !HAS_AMD_PSTATES.load(Ordering::Acquire) {
        return;
    }
    let _ = crate::svm_smp::reap_drained_workers_if_any();
    let max_p = MAX_PSTATE.load(Ordering::Relaxed);
    let clamped = pstate.min(max_p);
    let prev_p = TARGET_PSTATE.swap(clamped, Ordering::AcqRel);
    let prev_b = TARGET_BOOST.swap(boost, Ordering::AcqRel);
    if !should_reconcile_pstate(prev_p, prev_b, clamped, boost, force) {
        return;
    }
    POLICY_EPOCH.fetch_add(1, Ordering::Release);
    // Wake reserved dedicated APs BEFORE parallel_run so both dedicated and pooled cores
    // transition P-state domains together instead of leaving pooled cores observing a stale
    // higher-voltage domain PStateStat while dedicated APs are still at P0/P1.
    smp::wake_reserved_dedicated_aps();
    let cores = smp::physical_cores();
    smp::parallel_run(cores, &|_wid, _total| {
        apply_current_core_policy();
    });
}

fn interpolate_curve_shifted(temp_c: u8, ts: &[u8; 7], ds: &[u8; 7], shift_down: u8) -> u8 {
    let eff = temp_c.saturating_add(shift_down);
    if eff <= ts[0] {
        return ds[0];
    }
    for i in 1..ts.len() {
        if eff <= ts[i] {
            let t0 = ts[i - 1] as i32;
            let t1 = ts[i] as i32;
            let d0 = ds[i - 1] as i32;
            let d1 = ds[i] as i32;
            let num = (eff as i32 - t0) * (d1 - d0);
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
    let is_intel = &vendor == b"GenuineIntel";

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

    let has_amd_energy = is_amd
        && __cpuid(0x8000_0000).eax >= 0x8000_0007
        && __cpuid(0x8000_0007).edx & (1 << 14) != 0;
    if has_amd_energy || is_intel {
        let [units, energy] = if is_amd { AMD_ENERGY } else { INTEL_ENERGY };
        let read = |register| crate::ring0::safe_rdmsr(register).ok();
        *ENERGY.lock() = read(energy)
            .and_then(|_| read(units))
            .and_then(EnergyMeter::new)
            .map(|meter| (meter, energy));
    }

    if is_amd && matches!(family, 0x17 | 0x19 | 0x1A) {
        let cur_lim = unsafe { cpu::rdmsr(MSR_AMD_PSTATE_CUR_LIM) };
        let max_p = ((cur_lim >> 4) & 0x7) as u8;
        let mut valid_max = 0u8;
        for p in 0..=max_p.min(7) {
            let def = unsafe { cpu::rdmsr(MSR_AMD_PSTATE_DEF_BASE + p as u32) };
            if (def & (1u64 << 63)) != 0 {
                let fid = (def & 0xFF) as u32;
                let did = ((def >> 8) & 0x3F) as u32;
                let mhz = (fid * 200).checked_div(did).unwrap_or(0);
                PSTATE_MHZ[p as usize].store(mhz, Ordering::Relaxed);
                valid_max = p;
            }
        }
        if PSTATE_MHZ[0].load(Ordering::Relaxed) > 0 {
            MAX_PSTATE.store(valid_max, Ordering::Release);
            HAS_AMD_PSTATES.store(true, Ordering::Release);
            // Keep full P0 boot speed through the first frame; the first `power::tick()`
            // immediately reconciles online primary cores to idle P-state + boost OFF.
            TARGET_PSTATE.store(0, Ordering::Release);
            TARGET_BOOST.store(true, Ordering::Release);
            PSTATE_RECONCILED.store(false, Ordering::Release);
            kprintln!(
                "[power] AMD Zen (fam={:#x}) P-states P0={}MHz..P{}={}MHz (boot P0; idle -> P{}, boost OFF after first frame)",
                family,
                PSTATE_MHZ[0].load(Ordering::Relaxed),
                valid_max,
                PSTATE_MHZ[valid_max as usize].load(Ordering::Relaxed),
                valid_max
            );
        }

        let host_id = pci_read32(0, 0, 0, 0x00);
        if (host_id & 0xFFFF) == 0x1022 {
            HAS_AMD_SMN_TEMP.store(true, Ordering::Release);
            if let Some(t) = read_amd_smn_tctl_c() {
                LAST_TEMP_C.store(t, Ordering::Release);
                kprintln!("[power] AMD SMN Tctl live sensor online ({} C)", t);
            } else {
                // Keep HAS_AMD_SMN_TEMP true so subsequent ticks retry SMN and fail closed
                // to firmware automatic fan control while no valid CPU temperature is present.
                kprintln!(
                    "[power] AMD SMN Tctl pending initial sample; keeping firmware fan fallback"
                );
            }
        }
    } else if is_intel && leaf0.eax >= 6 {
        let leaf6 = __cpuid(6);
        let has_core_dts = (leaf6.eax & 1) != 0;
        let has_pkg_dts = (leaf6.eax & (1 << 6)) != 0;
        if has_core_dts || has_pkg_dts {
            let tj = crate::ring0::safe_rdmsr(0x1A2)
                .ok()
                .map(|v| ((v >> 16) & 0xFF) as u8)
                .filter(|&t| (60..=115).contains(&t))
                .unwrap_or(100);
            INTEL_TJMAX_C.store(tj, Ordering::Release);
            INTEL_USE_PKG_DTS.store(has_pkg_dts, Ordering::Release);
            HAS_INTEL_DTS_TEMP.store(true, Ordering::Release);
            let mhz = read_intel_cur_mhz();
            INTEL_CUR_MHZ.store(mhz, Ordering::Release);
            if let Some(t) = read_intel_dts_temp_c() {
                LAST_TEMP_C.store(t, Ordering::Release);
                kprintln!(
                    "[power] Intel {} DTS live sensor online ({} C, TjMax={} C, {} MHz)",
                    if has_pkg_dts { "Package" } else { "Core" },
                    t,
                    tj,
                    mhz
                );
            } else {
                kprintln!(
                    "[power] Intel {} DTS pending initial sample; keeping firmware fan fallback",
                    if has_pkg_dts { "Package" } else { "Core" }
                );
            }
        }
    }

    // Probe Clevo NH5xAx laptop via PCI Subsystem Vendor ID 0x1558 on host/LPC bridge.
    // Leave firmware automatic fan control active during boot and defer synchronous EC
    // GPU temperature polling + initial QUIET-95 fan writes to the first `power::tick()`.
    let sub0 = pci_read32(0, 0, 0, 0x2C);
    let sub_lpc = pci_read32(0, 0x14, 3, 0x2C);
    let is_clevo = (sub0 & 0xFFFF) == 0x1558 || (sub_lpc & 0xFFFF) == 0x1558;
    if is_clevo && unsafe { inb(EC_CMD_PORT) } != 0xFF {
        CLEVO_SUBSYS.store(sub0, Ordering::Release);
        HAS_CLEVO_EC.store(true, Ordering::Release);
    }

    LAST_TICK_NS.store(0, Ordering::Relaxed);
    LAST_BUSY_NS.store(0, Ordering::Relaxed);
    LAST_GPU_POLL_NS.store(0, Ordering::Relaxed);
    FORCE_TICK.store(true, Ordering::Release);
}

pub fn set_profile(profile: PowerProfile) {
    PROFILE.store(profile as u8, Ordering::Release);
    LAST_TICK_NS.store(0, Ordering::Relaxed);
}

pub fn set_temp_target(target_c: u8) -> u8 {
    let clamped = target_c.clamp(80, 96);
    TARGET_TEMP_C.store(clamped, Ordering::Release);
    LAST_TICK_NS.store(0, Ordering::Relaxed);
    clamped
}

/// Optional live fan override for `os_tune`: pass `Some(0)` or `None` to return to automatic curves.
/// Safety emergency overrides (>= 96 C CPU or >= 89 C GPU) always remain enforced.
pub fn set_manual_fan_override(cpu_duty: Option<u8>, gpu_duty: Option<u8>) {
    if let Some(d) = cpu_duty {
        let v = if d == 0 { 0 } else { d.clamp(35, 255) };
        MANUAL_CPU_FAN.store(v, Ordering::Release);
    }
    if let Some(d) = gpu_duty {
        let v = if d == 0 { 0 } else { d.clamp(35, 255) };
        MANUAL_GPU_FAN.store(v, Ordering::Release);
    }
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

pub fn thermal_tier() -> u8 {
    THERMAL_TIER.load(Ordering::Acquire)
}

/// See [`is_too_warm_for_extra_work`].
pub fn is_too_warm() -> bool {
    TOO_WARM.load(Ordering::Relaxed)
}

pub(crate) fn set_model_pace(share: f32, rests_ns: u64) {
    MODEL_PACE
        .0
        .store((share * 100.0 + 0.5) as u8, Ordering::Relaxed);
    MODEL_PACE.1.store(rests_ns / 1_000_000, Ordering::Relaxed);
}

pub(crate) fn model_pace() -> (u8, u64) {
    (
        MODEL_PACE.0.load(Ordering::Relaxed),
        MODEL_PACE.1.load(Ordering::Relaxed),
    )
}

pub(crate) fn card_c() -> Option<f32> {
    let controller = Some(LAST_GPU_TEMP_C.load(Ordering::Acquire)).filter(|&c| c > 0);
    card_temperature(controller, crate::nvgpu::sensor_c())
}

pub fn is_gpu_cooling() -> bool {
    GPU_COOLING.load(Ordering::Acquire)
}

/// Emergency yield for active work at CPU >= 97 C or GPU >= 91 C.
pub fn thermal_cooldown_ms() -> u64 {
    let cpu_t =
        if HAS_AMD_SMN_TEMP.load(Ordering::Acquire) || HAS_INTEL_DTS_TEMP.load(Ordering::Acquire) {
            LAST_TEMP_C.load(Ordering::Acquire)
        } else {
            0
        };
    let gpu_t = if HAS_CLEVO_EC.load(Ordering::Acquire) {
        LAST_GPU_TEMP_C.load(Ordering::Acquire)
    } else {
        0
    };
    if cpu_t >= 98 || gpu_t >= 93 {
        120
    } else if cpu_t >= 97 || gpu_t >= 91 {
        40
    } else {
        0
    }
}

fn pre_spin_fans(include_gpu: bool) {
    let now = cpu::now_nanos().max(1);
    let prof = profile();
    if prof == PowerProfile::Turbo {
        LAST_BUSY_NS.store(now, Ordering::Relaxed);
        if include_gpu {
            LAST_GPU_BUSY_NS.store(now, Ordering::Relaxed);
        }
        if HAS_CLEVO_EC.load(Ordering::Acquire) {
            let m_cpu = MANUAL_CPU_FAN.load(Ordering::Acquire);
            let m_gpu = MANUAL_GPU_FAN.load(Ordering::Acquire);
            let cpu_floor: u8 = 215;
            let gpu_floor: u8 = if include_gpu { 210 } else { 45 };
            let cur_cpu = LAST_CPU_DUTY.load(Ordering::Relaxed);
            let cur_gpu = LAST_GPU_DUTY.load(Ordering::Relaxed);
            let next_cpu = if m_cpu > 0 {
                m_cpu
            } else {
                cur_cpu.max(cpu_floor)
            };
            let next_gpu = if m_gpu > 0 {
                m_gpu
            } else {
                cur_gpu.max(gpu_floor)
            };
            if next_cpu != cur_cpu || next_gpu != cur_gpu {
                LAST_CPU_DUTY.store(next_cpu, Ordering::Release);
                LAST_GPU_DUTY.store(next_gpu, Ordering::Release);
                let _ = clevo_write_fan_duties(next_cpu, next_gpu);
            }
        }
        LAST_TICK_NS.store(0, Ordering::Relaxed);
        tick(!include_gpu);
    } else if !include_gpu {
        // Bare-metal LLM inference starts: promote CPU P-state immediately while letting the
        // smooth curve ramp fans organically without an abrupt jet-engine pre-spin blast.
        LAST_BUSY_NS.store(now, Ordering::Relaxed);
        LAST_TICK_NS.store(0, Ordering::Relaxed);
        tick(true);
    }
}

/// Promotes clocks when a bare-metal LLM prefill/generation starts (and pre-spins fans in Turbo).
pub fn pre_spin_for_workload() {
    pre_spin_fans(false);
}

/// Pre-spins CPU and GPU fans in explicit `Turbo` mode before launching a GPU guest; in `Auto`
/// and `Quiet` modes, leaves the silent laptop fan curve undisturbed.
pub fn pre_spin_for_gpu_workload() {
    pre_spin_fans(true);
}

/// Keeps the speed of the cores while a person waits for the first picture of a program. Without this hold the
/// cores slow down after the click, until the guest has worked for a while. The fans do not change.
pub fn note_start(waits: bool) {
    if !waits {
        START_NS.store(0, Ordering::Relaxed);
        return;
    }
    let now = cpu::now_nanos().max(1);
    let since = match START_NS.load(Ordering::Relaxed) {
        0 => now,
        since => since,
    };
    START_NS.store(since, Ordering::Relaxed);
    if is_within_hold(now, since, START_HOLD_NS)
        && !is_within_hold(
            now,
            LAST_BUSY_NS.swap(now, Ordering::Relaxed),
            ACTIVE_HOLD_NS,
        )
    {
        FORCE_TICK.store(true, Ordering::Release);
    }
}

/// Records one non-idle CPU (and optionally GPU/Venus/NVENC) activity sample from a guest VM.
/// Sparse background wakeups (idle browser timers or 2-3 FPS VR desktop refreshes) stay below the
/// sliding-window threshold so idle desktops remain locked in silent `P2` + quiet fan curves.
pub fn note_guest_activity(gpu_active: bool) {
    let now = cpu::now_nanos().max(1);
    let win_start = ACTIVITY_WIN_START_NS.load(Ordering::Relaxed);
    if win_start == 0 || now.saturating_sub(win_start) >= ACTIVITY_WINDOW_NS {
        ACTIVITY_WIN_START_NS.store(now, Ordering::Relaxed);
        ACTIVITY_CPU_HITS.store(1, Ordering::Relaxed);
        ACTIVITY_GPU_HITS.store(u32::from(gpu_active), Ordering::Relaxed);
        return;
    }
    let cpu_hits = ACTIVITY_CPU_HITS
        .fetch_add(1, Ordering::Relaxed)
        .saturating_add(1);
    let gpu_hits = if gpu_active {
        ACTIVITY_GPU_HITS
            .fetch_add(1, Ordering::Relaxed)
            .saturating_add(1)
    } else {
        0
    };
    let mut woke = false;
    if cpu_hits >= SUSTAINED_CPU_HITS {
        let prev_cpu = LAST_BUSY_NS.swap(now, Ordering::Relaxed);
        if !is_within_hold(now, prev_cpu, ACTIVE_HOLD_NS) {
            woke = true;
        }
    }
    if gpu_active && gpu_hits >= SUSTAINED_GPU_HITS {
        let prev_gpu = LAST_GPU_BUSY_NS.swap(now, Ordering::Relaxed);
        if !is_within_hold(now, prev_gpu, ACTIVE_HOLD_NS) {
            woke = true;
        }
    }
    if woke {
        FORCE_TICK.store(true, Ordering::Release);
    }
}

/// Periodic bare-metal thermal, P-state, and dual-sensor Clevo EC fan tick.
/// Rate-limited internally to 200 ms while busy and 500 ms while idle.
pub fn tick(busy: bool) -> bool {
    let now = cpu::now_nanos().max(1);
    if busy {
        LAST_BUSY_NS.store(now, Ordering::Relaxed);
    }
    let vr_active = crate::vr_runtime::is_game_running() || crate::svm::has_active_vr_guest();
    let workload = evaluate_workload(
        now,
        busy,
        vr_active,
        LAST_BUSY_NS.load(Ordering::Relaxed),
        LAST_GPU_BUSY_NS.load(Ordering::Relaxed),
    );
    let is_active = workload.is_active();
    let forced = FORCE_TICK.swap(false, Ordering::AcqRel);

    let interval_ns: u64 = if is_active { 200_000_000 } else { 500_000_000 };
    let last = LAST_TICK_NS.load(Ordering::Relaxed);
    if !forced && last != 0 && now.saturating_sub(last) < interval_ns {
        return false;
    }
    let dt_ms = if last == 0 {
        300
    } else {
        (now.saturating_sub(last) / 1_000_000).clamp(100, 2000)
    };
    LAST_TICK_NS.store(now, Ordering::Relaxed);
    if let Some((meter, register)) = ENERGY
        .lock()
        .as_mut()
        .filter(|(meter, _)| meter.is_due(now))
    {
        let power = meter.read(unsafe { cpu::rdmsr(*register) } as u32, now);
        CPU_W.store(
            power.map_or(u32::MAX, |milliwatts| (milliwatts + 500) / 1000),
            Ordering::Relaxed,
        );
    }

    let prev_pstate = TARGET_PSTATE.load(Ordering::Relaxed);
    let prev_boost = TARGET_BOOST.load(Ordering::Relaxed);
    let has_cpu_sensor =
        HAS_AMD_SMN_TEMP.load(Ordering::Acquire) || HAS_INTEL_DTS_TEMP.load(Ordering::Acquire);
    let has_ec = HAS_CLEVO_EC.load(Ordering::Acquire);
    let cpu_t = match evaluate_cpu_temp_sample(
        has_cpu_sensor,
        has_ec,
        read_cpu_temp_c(),
        LAST_TEMP_C.load(Ordering::Relaxed),
    ) {
        CpuTempStep::Valid(t) => {
            LAST_TEMP_C.store(t, Ordering::Release);
            t
        }
        CpuTempStep::FailClosedToFirmware => {
            TOO_WARM.store(true, Ordering::Relaxed);
            restore_auto_fans();
            if HAS_AMD_PSTATES.load(Ordering::Acquire) {
                let max_p = MAX_PSTATE.load(Ordering::Relaxed);
                let force = !PSTATE_RECONCILED.swap(true, Ordering::AcqRel);
                apply_policy_all_cores(max_p, false, force);
            }
            return false;
        }
        CpuTempStep::UseCached(t) => t,
    };
    if HAS_INTEL_DTS_TEMP.load(Ordering::Acquire) {
        let mhz = read_intel_cur_mhz();
        if mhz > 0 {
            INTEL_CUR_MHZ.store(mhz, Ordering::Release);
        }
    }
    let smooth_cpu_t = if cpu_t > 0 {
        record_smoothed(
            &CPU_HIST,
            &CPU_HIST_IDX,
            &CPU_HIST_LEN,
            &SMOOTH_CPU_C,
            cpu_t,
        )
    } else {
        0
    };

    // A cold card can reach the pause threshold within the normal idle poll interval.
    let prev_gpu_t = LAST_GPU_TEMP_C.load(Ordering::Relaxed);
    let sensor = crate::nvgpu::sensor_c();
    if has_ec || sensor.is_some() {
        let gpu_iv = gpu_poll_interval_ns(prev_gpu_t, busy && crate::nvgpu_llm::is_active());
        let last_gpu = LAST_GPU_POLL_NS.load(Ordering::Relaxed);
        if should_poll_gpu_temp(now, last_gpu, gpu_iv) {
            LAST_GPU_POLL_NS.store(now, Ordering::Relaxed);
            let sample = read_clevo_ec_gpu_temp_c();
            // A controller that misses one read keeps the state.
            let card = card_temperature(sample, sensor.filter(|_| !has_ec));
            let cooling = gpu_cooling(is_gpu_cooling(), card);
            if let Some(gt) = sample {
                LAST_GPU_TEMP_C.store(gt, Ordering::Release);
                let _ = record_smoothed(&GPU_HIST, &GPU_HIST_IDX, &GPU_HIST_LEN, &SMOOTH_GPU_C, gt);
            }
            if GPU_COOLING.swap(cooling, Ordering::AcqRel) != cooling {
                let gpu_t = card.unwrap_or(0.0);
                kprintln!(
                    "[power] graphics card {gpu_t:.0} C, work of the model {}",
                    if cooling { "waits" } else { "goes on" }
                );
            }
        }
    }
    let gpu_t = LAST_GPU_TEMP_C.load(Ordering::Acquire);
    let smooth_gpu_t = {
        let s = SMOOTH_GPU_C.load(Ordering::Acquire);
        if s >= 25 { s } else { gpu_t }
    };

    let target_c = TARGET_TEMP_C.load(Ordering::Acquire);
    let shift_down = 95u8.saturating_sub(target_c);

    // Load-aware P-state thresholds use smoothed CPU temp (raw safety clamps stay instant below).
    let eff_cpu = smooth_cpu_t
        .max(cpu_t.saturating_sub(4))
        .saturating_add(shift_down);
    let tier =
        advance_thermal_tier_for_workload(THERMAL_TIER.load(Ordering::Relaxed), eff_cpu, vr_active);
    THERMAL_TIER.store(tier, Ordering::Relaxed);
    let too_warm = is_too_warm_for_extra_work(is_too_warm(), eff_cpu);
    if TOO_WARM.swap(too_warm, Ordering::Relaxed) != too_warm {
        kprintln!(
            "[power] {cpu_t} C, extra work {}",
            if too_warm { "waits" } else { "goes on" }
        );
    }

    let prof = profile();
    let max_p = MAX_PSTATE.load(Ordering::Relaxed);

    if HAS_AMD_PSTATES.load(Ordering::Acquire) {
        let light = is_light_work(LIGHT_WORK.load(Ordering::Relaxed), cpu_w());
        LIGHT_WORK.store(light, Ordering::Relaxed);
        let (want_p, want_boost) =
            select_pstate(prof, workload, speed_tier(tier, eff_cpu, light), max_p);
        let force = !PSTATE_RECONCILED.swap(true, Ordering::AcqRel);
        apply_policy_all_cores(want_p, want_boost, force);
    }

    // Dual-sensor Clevo EC fan control:
    // - Auto / Quiet: quiet laptop fan curve using 10-sample smoothed temperatures.
    // - Raw instantaneous temperatures still drive immediate 96/98 C CPU and 89/90 C GPU clamps.
    if has_ec {
        let (cpu_curve, gpu_curve) = select_fan_curves(prof, workload);
        let (cpu_ts, cpu_ds) = match cpu_curve {
            FanCurve::Turbo => (&TURBO_CPU_T, &TURBO_CPU_D),
            FanCurve::ActiveCpu => (&LLM_ACTIVE_CPU_T, &LLM_ACTIVE_CPU_D),
            FanCurve::Quiet => (&QUIET95_CPU_T, &QUIET95_CPU_D),
        };
        let (gpu_ts, gpu_ds) = match gpu_curve {
            FanCurve::Turbo => (&TURBO_GPU_T, &TURBO_GPU_D),
            FanCurve::ActiveCpu | FanCurve::Quiet => (&QUIET95_GPU_T, &QUIET95_GPU_D),
        };

        let m_cpu = MANUAL_CPU_FAN.load(Ordering::Acquire);
        let m_gpu = MANUAL_GPU_FAN.load(Ordering::Acquire);
        let target_cpu = if m_cpu > 0 {
            m_cpu
        } else {
            interpolate_curve_shifted(smooth_cpu_t.max(40), cpu_ts, cpu_ds, shift_down)
        };
        let target_gpu = if m_gpu > 0 {
            m_gpu
        } else if smooth_gpu_t >= 25 {
            interpolate_curve_shifted(smooth_gpu_t, gpu_ts, gpu_ds, 0)
        } else if is_active || cpu_t >= 90 {
            GPU_FAIL_DUTY_ACTIVE
        } else {
            GPU_FAIL_DUTY_IDLE
        };

        let cur_cpu = LAST_CPU_DUTY.load(Ordering::Relaxed);
        let cur_gpu = LAST_GPU_DUTY.load(Ordering::Relaxed);
        let w_cpu = LAST_WRITTEN_CPU.load(Ordering::Relaxed);
        let w_gpu = LAST_WRITTEN_GPU.load(Ordering::Relaxed);

        // Gentle silent ramp (+20/s up, -7/s down) at idle; brisk cooling during LLM/VR/Turbo.
        let up_rate: u64 = if ((workload.llm_busy || workload.vr_active)
            && prof != PowerProfile::Quiet)
            || prof == PowerProfile::Turbo
        {
            80
        } else {
            20
        };
        let slew = |cur: u8, target: u8, cooled_c: u8| -> u8 {
            if target > cur {
                let step = ((up_rate * dt_ms) / 1000).max(2) as u8;
                cur.saturating_add(step).min(target)
            } else if target < cur {
                // Step down briskly (-25/s) when far above target and already cool,
                // then glide smoothly (-7/s) once near steady-state silence.
                let down_rate: u64 = if cur.saturating_sub(target) > 30 && cooled_c < 93 {
                    25
                } else {
                    7
                };
                let step = ((down_rate * dt_ms) / 1000).max(1) as u8;
                cur.saturating_sub(step).max(target)
            } else {
                cur
            }
        };

        // On the first post-boot EC write (or first recovery after firmware fallback), cap
        // initial curve lookup at 93 C against transient POST spikes while bypassing slew-from-0.
        let init_cpu = interpolate_curve_shifted(cpu_t.clamp(45, 93), cpu_ts, cpu_ds, shift_down);
        let mut next_cpu =
            select_fan_duty_step(w_cpu, init_cpu, slew(cur_cpu, target_cpu, cpu_t), m_cpu);
        let mut next_gpu =
            select_fan_duty_step(w_gpu, target_gpu, slew(cur_gpu, target_gpu, gpu_t), m_gpu);

        // Fast firm clamps (bypass gentle up-slew): CPU >= 96 C -> 190, GPU >= 89 C -> 185
        let cpu_high_t = 96u8.saturating_sub(shift_down);
        let cpu_emerg_t = 98u8.saturating_sub(shift_down);
        if cpu_t >= cpu_high_t && next_cpu < 190 {
            next_cpu = 190;
        }
        if gpu_t >= 89 && next_gpu < 185 {
            next_gpu = 185;
        }

        // Two-sample CPU emergency (>= 98 C) and immediate GPU emergency (>= 90 C)
        if cpu_t >= cpu_emerg_t {
            let streak = CPU_EMERG_STREAK
                .fetch_add(1, Ordering::Relaxed)
                .saturating_add(1);
            if streak >= 2 || cpu_t >= 99 {
                next_cpu = 255;
            }
        } else {
            CPU_EMERG_STREAK.store(0, Ordering::Relaxed);
        }
        if gpu_t >= 90 {
            next_gpu = 255;
        }

        LAST_CPU_DUTY.store(next_cpu, Ordering::Release);
        LAST_GPU_DUTY.store(next_gpu, Ordering::Release);

        let emerg = next_cpu == 255 || next_gpu == 255 || cpu_t >= cpu_high_t || gpu_t >= 89;
        if (emerg && (next_cpu != w_cpu || next_gpu != w_gpu))
            || next_cpu.abs_diff(w_cpu) >= 8
            || next_gpu.abs_diff(w_gpu) >= 8
            || w_cpu == 0
        {
            let ok = clevo_write_fan_duties(next_cpu, next_gpu);
            if ok && !CLEVO_LOGGED_ENABLED.swap(true, Ordering::AcqRel) {
                kprintln!(
                    "[power] Clevo EC QUIET-95 control enabled (subsys={:#010x} cpu_t={}C gpu_t={:?}C cpu_d={} gpu_d={})",
                    CLEVO_SUBSYS.load(Ordering::Relaxed),
                    cpu_t,
                    (gpu_t >= 25).then_some(gpu_t),
                    next_cpu,
                    next_gpu
                );
            }
        }
    }

    let cur_pstate = TARGET_PSTATE.load(Ordering::Relaxed);
    let cur_boost = TARGET_BOOST.load(Ordering::Relaxed);
    let cur_cpu_duty = LAST_CPU_DUTY.load(Ordering::Relaxed);
    let pill_cpu = LAST_PILL_CPU_C.load(Ordering::Relaxed);
    let pill_gpu = LAST_PILL_GPU_C.load(Ordering::Relaxed);
    let pill_duty = LAST_PILL_DUTY.load(Ordering::Relaxed);
    let pill_age_ns = now.saturating_sub(LAST_PILL_UPDATE_NS.load(Ordering::Relaxed));
    // Avoid idle top-bar repaint loops that bump `fb::content_seq()` and wake VR NVENC.
    let pill_changed = prev_pstate != cur_pstate
        || prev_boost != cur_boost
        || last == 0
        || pill_cpu.abs_diff(smooth_cpu_t) >= 4
        || pill_gpu.abs_diff(smooth_gpu_t) >= 4
        || (pill_age_ns >= 30_000_000_000
            && (pill_cpu.abs_diff(smooth_cpu_t) >= 2
                || pill_gpu.abs_diff(smooth_gpu_t) >= 2
                || pill_duty.abs_diff(cur_cpu_duty) >= 12));
    if pill_changed {
        LAST_PILL_UPDATE_NS.store(now, Ordering::Relaxed);
        LAST_PILL_CPU_C.store(smooth_cpu_t, Ordering::Relaxed);
        LAST_PILL_GPU_C.store(smooth_gpu_t, Ordering::Relaxed);
        LAST_PILL_DUTY.store(cur_cpu_duty, Ordering::Relaxed);
    }
    pill_changed
}

pub fn snapshot() -> PowerSnapshot {
    let p = TARGET_PSTATE.load(Ordering::Acquire);
    let mhz = if HAS_AMD_PSTATES.load(Ordering::Acquire) {
        PSTATE_MHZ[(p as usize).min(7)].load(Ordering::Relaxed)
    } else {
        INTEL_CUR_MHZ.load(Ordering::Acquire)
    };
    let temp = LAST_TEMP_C.load(Ordering::Acquire);
    let gpu_t = LAST_GPU_TEMP_C.load(Ordering::Acquire);
    let fan = LAST_CPU_DUTY.load(Ordering::Acquire);
    let gfan = LAST_GPU_DUTY.load(Ordering::Acquire);
    let has_cpu_temp =
        HAS_AMD_SMN_TEMP.load(Ordering::Acquire) || HAS_INTEL_DTS_TEMP.load(Ordering::Acquire);
    PowerSnapshot {
        profile: profile(),
        temp_c: if has_cpu_temp && temp > 0 {
            Some(temp)
        } else {
            None
        },
        gpu_temp_c: if HAS_CLEVO_EC.load(Ordering::Acquire) && gpu_t >= 25 {
            Some(gpu_t)
        } else {
            None
        },
        target_temp_c: TARGET_TEMP_C.load(Ordering::Acquire),
        pstate: p,
        pstate_mhz: mhz,
        boost_enabled: TARGET_BOOST.load(Ordering::Acquire),
        cpu_w: cpu_w(),
        fan_duty: if HAS_CLEVO_EC.load(Ordering::Acquire) && fan > 0 {
            Some(fan)
        } else {
            None
        },
        gpu_fan_duty: if HAS_CLEVO_EC.load(Ordering::Acquire) && gfan > 0 {
            Some(gfan)
        } else {
            None
        },
        has_pstate: HAS_AMD_PSTATES.load(Ordering::Acquire),
        is_hypervisor: IS_HYPERVISOR.load(Ordering::Acquire),
    }
}

/// Heat and speed for the control center. It is empty when the computer has no sensor.
pub fn format_header_pill() -> String {
    let s = snapshot();
    let smooth_cpu = SMOOTH_CPU_C.load(Ordering::Acquire);
    let smooth_gpu = SMOOTH_GPU_C.load(Ordering::Acquire);
    let display_cpu = if smooth_cpu > 0 {
        Some(smooth_cpu)
    } else {
        s.temp_c
    };
    let display_gpu = if smooth_gpu >= 25 {
        Some(smooth_gpu)
    } else {
        s.gpu_temp_c
    };
    format_power_header_pill(display_cpu, display_gpu, s.pstate_mhz, s.fan_duty)
}
