#![forbid(unsafe_code)]

use alloc::string::String;

// Packed hardware clock state bit indicating `pstate_sts` and `cpb_dis` are valid.
const HW_CLOCK_VALID_BIT: u32 = 1 << 9;
// Packed hardware clock state bit storing `MSR 0xC001_0015` bit 25 (`CpbDis`: `1` = boost off).
const HW_CLOCK_CPB_DIS_BIT: u32 = 1 << 8;

/// Per-logical-thread idle sleep and hardware clock snapshot exposed in `/vm/status`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoreIdleSample {
    /// Logical thread index (`0` = BSP, `1..N` = APs including parked SMT siblings).
    pub id: u8,
    /// Hardware LAPIC ID of this logical thread.
    pub apic_id: u32,
    /// `true` for online primary cores, `false` for parked SMT siblings / late APs.
    pub primary: bool,
    /// Number of returns from `enter_deep_idle_sti` or `park_forever_deep`.
    pub sleep_returns: u64,
    /// Cumulative microseconds spent inside the sleep instruction.
    pub sleep_us: u64,
    /// Hardware `(pstate_sts, cpb_dis)` read locally on this thread (`0xC001_0063` bits `[2:0]`
    /// and `0xC001_0015` bit 25), or `None` when AMD P-state MSRs are unavailable.
    pub hw_clock: Option<(u8, bool)>,
}

/// Packs hardware `(pstate_sts, cpb_dis)` into a single atomic `u32` word.
#[inline]
pub const fn pack_hw_clock_state(pstate_sts: u8, cpb_dis: bool) -> u32 {
    HW_CLOCK_VALID_BIT
        | ((pstate_sts & 0x07) as u32)
        | if cpb_dis { HW_CLOCK_CPB_DIS_BIT } else { 0 }
}

/// Unpacks a word produced by [`pack_hw_clock_state`] back into `(pstate_sts, cpb_dis)`.
#[inline]
pub const fn unpack_hw_clock_state(packed: u32) -> Option<(u8, bool)> {
    if (packed & HW_CLOCK_VALID_BIT) == 0 {
        return None;
    }
    Some(((packed & 0x07) as u8, (packed & HW_CLOCK_CPB_DIS_BIT) != 0))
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
        out.push_str(",\"sleep_returns\":");
        push_u64(out, s.sleep_returns);
        out.push_str(",\"sleep_us\":");
        push_u64(out, s.sleep_us);
        out.push_str(",\"pstate_sts\":");
        match s.hw_clock {
            Some((pstate, cpb_dis)) => {
                push_u64(out, u64::from(pstate));
                out.push_str(",\"cpb_dis\":");
                out.push(if cpb_dis { '1' } else { '0' });
            }
            None => {
                out.push_str("null,\"cpb_dis\":null");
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
