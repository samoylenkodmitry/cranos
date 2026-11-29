//! Native bare-metal tool calling for Inkling-2 inside CranOS.
//!
//! Executes hardware telemetry, power/fan control, LoopCD control, CMOS RTC clock,
//! and exact math evaluation directly in kernel space without Linux or external libraries.

use alloc::format;
use alloc::string::String;
use cranos_llm::LoopCdMode;

use crate::cpu;
use crate::power::{self, PowerProfile};
use crate::smp;
use crate::xhci;

/// Inkling-2 canonical JSON tool declaration (`sort_keys=true`, compact separators)
/// matching `tokenizer.chat_template` in `Inkling-2-Mini`.
pub const TOOLS_DECLARE_JSON: &str = r#"[{"description":"Evaluate an arithmetic expression supporting +, -, *, /, ^, parentheses, and decimals.","name":"calc","parameters":{"properties":{"expr":{"description":"Arithmetic expression, for example (1234 * 56) / 7","type":"string"}},"required":["expr"],"type":"object"},"type":"function"},{"description":"Read the bare-metal CMOS hardware real-time clock (UTC date and time) and OS uptime.","name":"get_time","parameters":{"properties":{},"type":"object"},"type":"function"},{"description":"Set Apple LoopCD extrapolation mode for looped inference: off, hidden, or adaptive.","name":"set_loopcd","parameters":{"properties":{"mode":{"description":"LoopCD mode: off, hidden, or adaptive","enum":["off","hidden","adaptive"],"type":"string"}},"required":["mode"],"type":"object"},"type":"function"},{"description":"Switch CranOS CPU frequency and fan cooling profile: auto, quiet, or turbo.","name":"set_power_mode","parameters":{"properties":{"mode":{"description":"Power profile: auto, quiet, or turbo","enum":["auto","quiet","turbo"],"type":"string"}},"required":["mode"],"type":"object"},"type":"function"},{"description":"Read live bare-metal CranOS hardware telemetry: CPU cores, temperature, P-state frequency, fan duty, USB HID count, context usage, and model info.","name":"sys_info","parameters":{"properties":{},"type":"object"},"type":"function"}]"#;

pub struct ToolContext<'a> {
    pub model_name: &'a str,
    pub model_size_mib: u64,
    pub kv_pos: usize,
    pub max_seq_len: usize,
    pub is_looped: bool,
    pub loopcd_label: &'static str,
}

pub struct ToolOutcome {
    pub resolved_name: String,
    pub display_line: String,
    pub result_text: String,
    pub power_changed: bool,
    pub loopcd_changed: Option<LoopCdMode>,
}

/// Extracts a string value for `"key"` from a JSON object (handles nested `"args":{...}` and escapes).
fn extract_json_str(json: &str, key: &str) -> Option<String> {
    let pattern = format!("\"{}\"", key);
    let mut search_from = 0usize;
    while let Some(rel) = json[search_from..].find(&pattern) {
        let mut i = search_from + rel + pattern.len();
        let bytes = json.as_bytes();
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b':' {
            search_from = i;
            continue;
        }
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            return None;
        }
        if bytes[i] == b'"' {
            i += 1;
            let mut out = String::new();
            let mut escaped = false;
            while i < bytes.len() {
                let b = bytes[i];
                if escaped {
                    match b {
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        _ => out.push(b as char),
                    }
                    escaped = false;
                    i += 1;
                    continue;
                }
                if b == b'\\' {
                    escaped = true;
                    i += 1;
                    continue;
                }
                if b == b'"' {
                    return Some(out);
                }
                // Advance UTF-8 char safely
                if let Some(ch) = json[i..].chars().next() {
                    out.push(ch);
                    i += ch.len_utf8();
                } else {
                    break;
                }
            }
            return Some(out);
        } else {
            // Unquoted primitive (number/bool)
            let start = i;
            while i < bytes.len()
                && !matches!(bytes[i], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t')
            {
                i += 1;
            }
            if i > start {
                return Some(String::from(&json[start..i]));
            }
            return None;
        }
    }
    None
}

struct ExprParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ExprParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_expr(&mut self) -> Result<f64, &'static str> {
        let mut lhs = self.parse_term()?;
        while let Some(op) = self.peek() {
            match op {
                b'+' => {
                    self.pos += 1;
                    lhs += self.parse_term()?;
                }
                b'-' => {
                    self.pos += 1;
                    lhs -= self.parse_term()?;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_term(&mut self) -> Result<f64, &'static str> {
        let mut lhs = self.parse_power()?;
        while let Some(op) = self.peek() {
            match op {
                b'*' => {
                    self.pos += 1;
                    lhs *= self.parse_power()?;
                }
                b'/' => {
                    self.pos += 1;
                    let rhs = self.parse_power()?;
                    if rhs == 0.0 {
                        return Err("division by zero");
                    }
                    lhs /= rhs;
                }
                b'%' => {
                    self.pos += 1;
                    let rhs = self.parse_power()?;
                    if rhs == 0.0 {
                        return Err("modulo by zero");
                    }
                    lhs %= rhs;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_power(&mut self) -> Result<f64, &'static str> {
        let base = self.parse_unary()?;
        if self.peek() == Some(b'^') {
            self.pos += 1;
            let exp = self.parse_power()?;
            Ok(libm::pow(base, exp))
        } else {
            Ok(base)
        }
    }

    fn parse_unary(&mut self) -> Result<f64, &'static str> {
        match self.peek() {
            Some(b'+') => {
                self.pos += 1;
                self.parse_unary()
            }
            Some(b'-') => {
                self.pos += 1;
                Ok(-self.parse_unary()?)
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<f64, &'static str> {
        match self.peek() {
            Some(b'(') => {
                self.pos += 1;
                let v = self.parse_expr()?;
                if self.peek() != Some(b')') {
                    return Err("unclosed parenthesis");
                }
                self.pos += 1;
                Ok(v)
            }
            Some(b) if b.is_ascii_digit() || b == b'.' => {
                let start = self.pos;
                let mut seen_dot = false;
                while self.pos < self.bytes.len() {
                    let c = self.bytes[self.pos];
                    if c.is_ascii_digit() {
                        self.pos += 1;
                    } else if c == b'.' && !seen_dot {
                        seen_dot = true;
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                let slice = core::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| "invalid number")?;
                slice.parse::<f64>().map_err(|_| "bad float")
            }
            _ => Err("unexpected token"),
        }
    }
}

fn eval_arithmetic(expr: &str) -> Result<f64, &'static str> {
    let mut p = ExprParser::new(expr);
    let val = p.parse_expr()?;
    if p.peek().is_some() {
        return Err("trailing characters");
    }
    if !val.is_finite() {
        return Err("non-finite result");
    }
    Ok(val)
}

fn format_calc_result(v: f64) -> String {
    let rounded = libm::round(v);
    if libm::fabs(v - rounded) < 1e-9 && libm::fabs(rounded) < 1e15 {
        format!("{}", rounded as i64)
    } else {
        format!("{:.6}", v)
            .trim_end_matches('0')
            .trim_end_matches('.')
            .into()
    }
}

pub fn execute_tool(header_name: &str, json_payload: &str, ctx: &ToolContext<'_>) -> ToolOutcome {
    let resolved = if !header_name.trim().is_empty() {
        String::from(header_name.trim())
    } else {
        extract_json_str(json_payload, "name").unwrap_or_else(|| String::from("unknown"))
    };

    match resolved.as_str() {
        "sys_info" => {
            let pwr = power::snapshot();
            let temp_str = match pwr.temp_c {
                Some(t) => format!("{}C", t),
                None => String::from("N/A"),
            };
            let fan_str = match pwr.fan_duty {
                Some(d) => format!("{}% (duty {}/255)", ((d as u32) * 100) / 255, d),
                None => String::from("EC auto/N/A"),
            };
            let pstate_str = if pwr.has_pstate {
                format!(
                    "P{} ({} MHz, boost {})",
                    pwr.pstate,
                    pwr.pstate_mhz,
                    if pwr.boost_enabled { "ON" } else { "OFF" }
                )
            } else {
                String::from("N/A")
            };
            let uptime_s = cpu::now_nanos() / 1_000_000_000;
            let result = format!(
                "os=CranOS bare-metal Rust; physical_cores={}; logical_cores={}; power_profile={}; temp_tctl={}; pstate={}; fan={}; clevo_ec={}; usb_controllers={}; usb_hid_devices={}; model={} ({} MiB); loopcd={}; kv_context={}/{}; uptime_sec={}",
                smp::physical_cores(),
                smp::online_cores(),
                pwr.profile.label(),
                temp_str,
                pstate_str,
                fan_str,
                pwr.has_clevo_ec,
                xhci::controller_count(),
                xhci::hid_device_count(),
                ctx.model_name,
                ctx.model_size_mib,
                ctx.loopcd_label,
                ctx.kv_pos,
                ctx.max_seq_len,
                uptime_s
            );
            let display = format!(
                "[tool sys_info -> {} | {} | fan {} | USB HID {}]",
                temp_str, pstate_str, fan_str, xhci::hid_device_count()
            );
            ToolOutcome {
                resolved_name: resolved,
                display_line: display,
                result_text: result,
                power_changed: false,
                loopcd_changed: None,
            }
        }
        "get_time" => {
            let rtc = power::rtc_utc();
            let uptime_s = cpu::now_nanos() / 1_000_000_000;
            let ts = format!(
                "{:04}-{:02}-{:02} {:02}:{:02}:{:02} UTC",
                rtc.year, rtc.month, rtc.day, rtc.hour, rtc.minute, rtc.second
            );
            let result = format!("utc={}; uptime_seconds={}", ts, uptime_s);
            let display = format!("[tool get_time -> {} (uptime {}s)]", ts, uptime_s);
            ToolOutcome {
                resolved_name: resolved,
                display_line: display,
                result_text: result,
                power_changed: false,
                loopcd_changed: None,
            }
        }
        "calc" => {
            let expr = extract_json_str(json_payload, "expr")
                .or_else(|| extract_json_str(json_payload, "expression"))
                .unwrap_or_default();
            let (result, display) = match eval_arithmetic(&expr) {
                Ok(v) => {
                    let s = format_calc_result(v);
                    (
                        format!("{} = {}", expr, s),
                        format!("[tool calc({}) -> {}]", expr, s),
                    )
                }
                Err(e) => (
                    format!("error: {}", e),
                    format!("[tool calc({}) -> error: {}]", expr, e),
                ),
            };
            ToolOutcome {
                resolved_name: resolved,
                display_line: display,
                result_text: result,
                power_changed: false,
                loopcd_changed: None,
            }
        }
        "set_power_mode" => {
            let mode_str = extract_json_str(json_payload, "mode").unwrap_or_default();
            if let Some(prof) = PowerProfile::from_str_name(&mode_str) {
                power::set_profile(prof);
                power::tick(true);
                ToolOutcome {
                    resolved_name: resolved,
                    display_line: format!("[tool set_power_mode -> {}]", prof.label()),
                    result_text: format!("power_profile set to {}", prof.label()),
                    power_changed: true,
                    loopcd_changed: None,
                }
            } else {
                ToolOutcome {
                    resolved_name: resolved,
                    display_line: format!("[tool set_power_mode -> invalid '{}']", mode_str),
                    result_text: String::from("error: mode must be auto, quiet, or turbo"),
                    power_changed: false,
                    loopcd_changed: None,
                }
            }
        }
        "set_loopcd" => {
            let mode_str = extract_json_str(json_payload, "mode").unwrap_or_default();
            if !ctx.is_looped {
                return ToolOutcome {
                    resolved_name: resolved,
                    display_line: String::from("[tool set_loopcd -> unsupported on dense model]"),
                    result_text: String::from("error: current model is not looped"),
                    power_changed: false,
                    loopcd_changed: None,
                };
            }
            let parsed = if mode_str.eq_ignore_ascii_case("off") {
                Some(LoopCdMode::Off)
            } else if mode_str.eq_ignore_ascii_case("hidden") {
                Some(LoopCdMode::hidden_default())
            } else if mode_str.eq_ignore_ascii_case("adaptive")
                || mode_str.eq_ignore_ascii_case("logits")
            {
                Some(LoopCdMode::logits_adaptive_default())
            } else {
                None
            };
            if let Some(m) = parsed {
                ToolOutcome {
                    resolved_name: resolved,
                    display_line: format!("[tool set_loopcd -> {}]", m.label()),
                    result_text: format!("loopcd set to {}", m.label()),
                    power_changed: false,
                    loopcd_changed: Some(m),
                }
            } else {
                ToolOutcome {
                    resolved_name: resolved,
                    display_line: format!("[tool set_loopcd -> invalid '{}']", mode_str),
                    result_text: String::from("error: mode must be off, hidden, or adaptive"),
                    power_changed: false,
                    loopcd_changed: None,
                }
            }
        }
        _ => ToolOutcome {
            resolved_name: resolved.clone(),
            display_line: format!("[tool {} -> unknown tool]", resolved),
            result_text: format!("error: unknown tool '{}'", resolved),
            power_changed: false,
            loopcd_changed: None,
        },
    }
}
