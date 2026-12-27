#![forbid(unsafe_code)]

use alloc::string::String;

// Packed hardware clock state bit indicating `pstate_ctl`, `pstate_sts`, and `cpb_dis` are valid.
const HW_CLOCK_VALID_BIT: u32 = 1 << 9;
// Packed hardware clock state bit storing `MSR 0xC001_0015` bit 25 (`CpbDis`: `1` = boost off).
const HW_CLOCK_CPB_DIS_BIT: u32 = 1 << 8;
// Bit shift for `MSR 0xC001_0062` (`PStateCtl` bits `[2:0]`) inside the packed state word.
const HW_CLOCK_CTL_SHIFT: u32 = 3;

/// Locally read AMD Zen hardware clock and boost registers for one logical thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HwClockState {
    /// Requested software P-state (`MSR 0xC001_0062` bits `[2:0]`).
    pub pstate_ctl: u8,
    /// Active hardware P-state status (`MSR 0xC001_0063` bits `[2:0]`).
    pub pstate_sts: u8,
    /// `true` when Core Performance Boost is disabled (`MSR 0xC001_0015` bit 25).
    pub cpb_dis: bool,
}

/// Per-logical-thread idle sleep and hardware clock snapshot exposed in `/vm/status`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoreIdleSample {
    /// Logical thread index (`0` = BSP, `1..N` = APs including parked SMT siblings).
    pub id: u8,
    /// Hardware LAPIC ID of this logical thread.
    pub apic_id: u32,
    /// `true` for online primary cores, `false` for parked SMT siblings / late APs.
    pub primary: bool,
    /// `true` when this thread is currently halted inside `enter_deep_idle_sti` or
    /// `park_forever_deep` at the moment `/vm/status` is sampled.
    pub asleep_now: bool,
    /// Elapsed microseconds since the start of the active sleep when `asleep_now` is `true`,
    /// or `0` when awake.
    pub current_sleep_us: u64,
    /// Number of returns from `enter_deep_idle_sti` or `park_forever_deep`.
    pub sleep_returns: u64,
    /// Cumulative microseconds spent inside completed sleep intervals.
    pub sleep_us: u64,
    /// Hardware clock/boost registers read locally on this thread, or `None` when AMD P-state
    /// MSRs are unavailable.
    pub hw_clock: Option<HwClockState>,
}

/// Packs hardware `(pstate_ctl, pstate_sts, cpb_dis)` into a single atomic `u32` word.
#[inline]
pub const fn pack_hw_clock_state(pstate_ctl: u8, pstate_sts: u8, cpb_dis: bool) -> u32 {
    HW_CLOCK_VALID_BIT
        | ((pstate_sts & 0x07) as u32)
        | (((pstate_ctl & 0x07) as u32) << HW_CLOCK_CTL_SHIFT)
        | if cpb_dis { HW_CLOCK_CPB_DIS_BIT } else { 0 }
}

/// Unpacks a word produced by [`pack_hw_clock_state`] back into [`HwClockState`].
#[inline]
pub const fn unpack_hw_clock_state(packed: u32) -> Option<HwClockState> {
    if (packed & HW_CLOCK_VALID_BIT) == 0 {
        return None;
    }
    Some(HwClockState {
        pstate_ctl: ((packed >> HW_CLOCK_CTL_SHIFT) & 0x07) as u8,
        pstate_sts: (packed & 0x07) as u8,
        cpb_dis: (packed & HW_CLOCK_CPB_DIS_BIT) != 0,
    })
}

/// Converts cumulative TSC ticks to microseconds without `u64` overflow.
#[inline]
pub const fn tsc_ticks_to_us(ticks: u64, tsc_hz: u64) -> u64 {
    if tsc_hz == 0 {
        return 0;
    }
    let us = ((ticks as u128) * 1_000_000u128) / (tsc_hz as u128);
    if us > u64::MAX as u128 {
        u64::MAX
    } else {
        us as u64
    }
}

#[inline]
fn push_u64(out: &mut String, mut n: u64) {
    let mut buf = [0u8; 20];
    let mut idx = buf.len();
    loop {
        idx -= 1;
        buf[idx] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[idx..]) {
        out.push_str(s);
    }
}

/// Appends the JSON array of [`CoreIdleSample`] entries to `out` without clearing existing content.
pub fn append_core_idle_array_into(out: &mut String, samples: &[CoreIdleSample]) {
    out.push('[');
    for (i, s) in samples.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"id\":");
        push_u64(out, u64::from(s.id));
        out.push_str(",\"apic\":");
        push_u64(out, u64::from(s.apic_id));
        out.push_str(",\"primary\":");
        out.push_str(if s.primary { "true" } else { "false" });
        out.push_str(",\"asleep_now\":");
        out.push_str(if s.asleep_now { "true" } else { "false" });
        out.push_str(",\"current_sleep_us\":");
        push_u64(out, s.current_sleep_us);
        out.push_str(",\"sleep_returns\":");
        push_u64(out, s.sleep_returns);
        out.push_str(",\"sleep_us\":");
        push_u64(out, s.sleep_us);
        match s.hw_clock {
            Some(hw) => {
                out.push_str(",\"pstate_ctl\":");
                push_u64(out, u64::from(hw.pstate_ctl));
                out.push_str(",\"pstate_sts\":");
                push_u64(out, u64::from(hw.pstate_sts));
                out.push_str(",\"cpb_dis\":");
                out.push(if hw.cpb_dis { '1' } else { '0' });
            }
            None => {
                out.push_str(",\"pstate_ctl\":null,\"pstate_sts\":null,\"cpb_dis\":null");
            }
        }
        out.push('}');
    }
    out.push(']');
}

/// Injects `"core_idle":[...]` into a serialized JSON object string `out` before its closing `}`.
///
/// Preserves any existing prefix fields and trailing newline; leaves `out` unchanged if it does
/// not end with a JSON object closing brace.
pub fn append_core_idle_field_to_json_object(out: &mut String, samples: &[CoreIdleSample]) {
    let trimmed_len = out.trim_end().len();
    if trimmed_len == 0 || !out.as_bytes()[..trimmed_len].ends_with(b"}") {
        return;
    }
    let had_newline = out.ends_with('\n');
    let obj_prefix = &out.as_bytes()[..trimmed_len - 1];
    let has_fields = obj_prefix
        .iter()
        .rev()
        .find(|b| !b.is_ascii_whitespace())
        .is_some_and(|&b| b != b'{');

    out.truncate(trimmed_len - 1);
    if has_fields {
        out.push(',');
    }
    out.push_str("\"core_idle\":");
    append_core_idle_array_into(out, samples);
    out.push('}');
    if had_newline {
        out.push('\n');
    }
}
