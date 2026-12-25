use alloc::{format, string::String};
use core::fmt::Write;

/// The policy can hold its highest limit while the processor cools.
/// The temperature alone cannot tell us when the limit ends.
pub(super) fn cpu_line(temp_c: u8, tier: u8, mhz: u32, watts: Option<u32>, fan_duty: Option<u8>) -> String {
    let mark = if tier >= 3 || temp_c >= 95 {
        "WARN"
    } else {
        "OK"
    };
    let mut line = format!("[{mark}] CPU thermal: {temp_c} C");
    if mhz != 0 {
        let _ = write!(line, " @ {mhz} MHz");
    }
    if let Some(watts) = watts {
        let _ = write!(line, ", {watts} W");
    }
    let _ = write!(line, ", thermal tier {tier}/3");
    if let Some(duty) = fan_duty {
        // /health reports the requested duty as a percentage.
        let _ = write!(line, ", fan setting {}%", u32::from(duty) * 100 / 255);
    }
    line
}
