use alloc::string::String;

use cranos_runtime::openai_sse::push_u64_dec;

// The policy can hold its highest limit while the processor cools.
// The temperature alone cannot tell us when the limit ends.
pub(super) fn cpu_line(
    temp_c: u8,
    tier: u8,
    mhz: u32,
    watts: Option<u32>,
    fan_duty: Option<u8>,
) -> String {
    let mark = if tier >= 3 || temp_c >= 95 {
        "WARN"
    } else {
        "OK"
    };
    let mut line = String::with_capacity(96);
    line.push('[');
    line.push_str(mark);
    line.push_str("] CPU thermal: ");
    push_u64_dec(&mut line, u64::from(temp_c));
    line.push_str(" C");
    if mhz != 0 {
        line.push_str(" @ ");
        push_u64_dec(&mut line, u64::from(mhz));
        line.push_str(" MHz");
    }
    if let Some(watts) = watts {
        line.push_str(", ");
        push_u64_dec(&mut line, u64::from(watts));
        line.push_str(" W");
    }
    line.push_str(", thermal tier ");
    push_u64_dec(&mut line, u64::from(tier));
    line.push_str("/3");
    if let Some(duty) = fan_duty {
        // /health reports the requested duty as a percentage.
        line.push_str(", fan setting ");
        push_u64_dec(&mut line, u64::from(duty) * 100 / 255);
        line.push('%');
    }
    line
}
