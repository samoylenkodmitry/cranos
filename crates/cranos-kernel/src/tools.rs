//! Native bare-metal tool calling for Inkling-2 inside CranOS.
//!
//! Executes live hardware telemetry, PCIe device listing, physical RAM inspection,
//! read-only ext4 NVMe file exploration, discovered model inventory, in-RAM session
//! notes, power/thermal/fan control, LoopCD control, CMOS RTC clock, and scientific
//! math directly in kernel space without Linux or external libraries.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_llm::LoopCdMode;

use crate::cpu;
use crate::ext4;
use crate::mem;
use crate::nvme;
use crate::power::{self, PowerProfile};
use crate::smp;
use crate::xhci;

/// Inkling-2 canonical compact JSON tool declaration (`sort_keys=true`, minimal separators)
/// matching `tokenizer.chat_template` in `Inkling-2-Mini`.
pub const TOOLS_DECLARE_JSON: &str = r#"[{"description":"Evaluate math (+,-,*,/,%,^,**,sqrt,abs,sin,cos,tan,ln,log10,exp,floor,ceil,pi,e,0x,0b).","name":"calc","parameters":{"properties":{"expr":{"type":"string"}},"required":["expr"],"type":"object"},"type":"function"},{"description":"Read CMOS RTC UTC time and uptime.","name":"get_time","parameters":{"properties":{},"type":"object"},"type":"function"},{"description":"List directory entries on mounted read-only ext4 NVMe SSDs.","name":"list_files","parameters":{"properties":{"path":{"type":"string"}},"required":["path"],"type":"object"},"type":"function"},{"description":"List discovered .gguf AI models on SSD with size and architecture.","name":"list_models","parameters":{"properties":{},"type":"object"},"type":"function"},{"description":"Read physical RAM, kernel heap, and reclaimable model arena usage.","name":"mem_info","parameters":{"properties":{},"type":"object"},"type":"function"},{"description":"Read saved session notes (pass title, or empty to list all notes).","name":"note_read","parameters":{"properties":{"title":{"type":"string"}},"type":"object"},"type":"function"},{"description":"Save a short text note in RAM scratchpad for this session.","name":"note_save","parameters":{"properties":{"content":{"type":"string"},"title":{"type":"string"}},"required":["title","content"],"type":"object"},"type":"function"},{"description":"List enumerated PCIe hardware devices (GPUs, NVMe SSDs, USB, NICs).","name":"pci_list","parameters":{"properties":{},"type":"object"},"type":"function"},{"description":"Read UTF-8 text lines from a file on ext4 NVMe SSD (read-only).","name":"read_file","parameters":{"properties":{"max_lines":{"type":"integer"},"path":{"type":"string"},"start_line":{"type":"integer"}},"required":["path"],"type":"object"},"type":"function"},{"description":"Find files/dirs on ext4 NVMe SSD whose name contains query.","name":"search_files","parameters":{"properties":{"dir":{"type":"string"},"query":{"type":"string"}},"required":["dir","query"],"type":"object"},"type":"function"},{"description":"Set LoopCD mode: off, hidden, adaptive.","name":"set_loopcd","parameters":{"properties":{"mode":{"enum":["off","hidden","adaptive"],"type":"string"}},"required":["mode"],"type":"object"},"type":"function"},{"description":"Set cooling profile: auto, quiet, turbo.","name":"set_power_mode","parameters":{"properties":{"mode":{"enum":["auto","quiet","turbo"],"type":"string"}},"required":["mode"],"type":"object"},"type":"function"},{"description":"Set quiet CPU temp target in Celsius (80..96, default 95).","name":"set_temp_target","parameters":{"properties":{"temp_c":{"type":"integer"}},"required":["temp_c"],"type":"object"},"type":"function"},{"description":"Read live CPU/GPU temps, fan speeds, P-state, USB HID, NVMe, model.","name":"sys_info","parameters":{"properties":{},"type":"object"},"type":"function"}]"#;

const MAX_NOTES: usize = 32;
const MAX_NOTE_BYTES: usize = 4096;

// Accessed only on Core 0 inside `execute_tool`.
static mut SESSION_NOTES: Vec<(String, String)> = Vec::new();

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

/// Extracts a string or primitive value for `"key"` from a JSON object (handles escapes).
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
                if let Some(ch) = json[i..].chars().next() {
                    out.push(ch);
                    i += ch.len_utf8();
                } else {
                    break;
                }
            }
            return Some(out);
        } else {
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

fn extract_json_usize(json: &str, key: &str) -> Option<usize> {
    extract_json_str(json, key)?.trim().parse::<usize>().ok()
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
                    if self.bytes.get(self.pos + 1) == Some(&b'*') {
                        break;
                    }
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
        match self.peek() {
            Some(b'^') => {
                self.pos += 1;
                let exp = self.parse_power()?;
                Ok(libm::pow(base, exp))
            }
            Some(b'*') if self.bytes.get(self.pos + 1) == Some(&b'*') => {
                self.pos += 2;
                let exp = self.parse_power()?;
                Ok(libm::pow(base, exp))
            }
            _ => Ok(base),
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
            Some(b) if b.is_ascii_alphabetic() => {
                let start = self.pos;
                while self.pos < self.bytes.len()
                    && (self.bytes[self.pos].is_ascii_alphanumeric()
                        || self.bytes[self.pos] == b'_')
                {
                    self.pos += 1;
                }
                let ident = core::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| "invalid identifier")?;
                if self.peek() == Some(b'(') {
                    self.pos += 1;
                    let arg = self.parse_expr()?;
                    if self.peek() != Some(b')') {
                        return Err("unclosed function call");
                    }
                    self.pos += 1;
                    if ident.eq_ignore_ascii_case("sqrt") {
                        if arg < 0.0 {
                            return Err("sqrt of negative");
                        }
                        Ok(libm::sqrt(arg))
                    } else if ident.eq_ignore_ascii_case("abs") {
                        Ok(libm::fabs(arg))
                    } else if ident.eq_ignore_ascii_case("sin") {
                        Ok(libm::sin(arg))
                    } else if ident.eq_ignore_ascii_case("cos") {
                        Ok(libm::cos(arg))
                    } else if ident.eq_ignore_ascii_case("tan") {
                        Ok(libm::tan(arg))
                    } else if ident.eq_ignore_ascii_case("ln") || ident.eq_ignore_ascii_case("log")
                    {
                        if arg <= 0.0 {
                            return Err("log of non-positive");
                        }
                        Ok(libm::log(arg))
                    } else if ident.eq_ignore_ascii_case("log10") {
                        if arg <= 0.0 {
                            return Err("log10 of non-positive");
                        }
                        Ok(libm::log10(arg))
                    } else if ident.eq_ignore_ascii_case("log2") {
                        if arg <= 0.0 {
                            return Err("log2 of non-positive");
                        }
                        Ok(libm::log2(arg))
                    } else if ident.eq_ignore_ascii_case("exp") {
                        Ok(libm::exp(arg))
                    } else if ident.eq_ignore_ascii_case("floor") {
                        Ok(libm::floor(arg))
                    } else if ident.eq_ignore_ascii_case("ceil") {
                        Ok(libm::ceil(arg))
                    } else if ident.eq_ignore_ascii_case("round") {
                        Ok(libm::round(arg))
                    } else {
                        Err("unknown function")
                    }
                } else if ident.eq_ignore_ascii_case("pi") {
                    Ok(core::f64::consts::PI)
                } else if ident.eq_ignore_ascii_case("e") {
                    Ok(core::f64::consts::E)
                } else {
                    Err("unknown constant")
                }
            }
            Some(b'0')
                if matches!(
                    self.bytes.get(self.pos + 1),
                    Some(b'x' | b'X' | b'b' | b'B')
                ) =>
            {
                let prefix = self.bytes[self.pos + 1];
                let radix = if matches!(prefix, b'x' | b'X') { 16 } else { 2 };
                self.pos += 2;
                let start = self.pos;
                while self.pos < self.bytes.len() {
                    let c = self.bytes[self.pos];
                    let ok = if radix == 16 {
                        c.is_ascii_hexdigit() || c == b'_'
                    } else {
                        c == b'0' || c == b'1' || c == b'_'
                    };
                    if ok {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                let raw = core::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| "invalid base literal")?;
                let clean: String = raw.chars().filter(|&c| c != '_').collect();
                if clean.is_empty() {
                    return Err("empty base literal");
                }
                let val = u64::from_str_radix(&clean, radix).map_err(|_| "base literal overflow")?;
                Ok(val as f64)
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
        let iv = rounded as i64;
        if (0..=0xFFFF_FFFF).contains(&iv) && iv >= 16 {
            format!("{} (0x{:X})", iv, iv as u64)
        } else {
            format!("{}", iv)
        }
    } else {
        format!("{:.6}", v)
            .trim_end_matches('0')
            .trim_end_matches('.')
            .into()
    }
}

fn plain_outcome(resolved: String, display_line: String, result_text: String) -> ToolOutcome {
    ToolOutcome {
        resolved_name: resolved,
        display_line,
        result_text,
        power_changed: false,
        loopcd_changed: None,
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
            let cpu_t = match pwr.temp_c {
                Some(t) => format!("{}C", t),
                None => String::from("N/A"),
            };
            let gpu_t = match pwr.gpu_temp_c {
                Some(t) => format!("{}C", t),
                None => String::from("N/A"),
            };
            let cpu_fan = match pwr.fan_duty {
                Some(d) => format!("{}% ({}/255)", ((d as u32) * 100) / 255, d),
                None => String::from("EC auto/N/A"),
            };
            let gpu_fan = match pwr.gpu_fan_duty {
                Some(d) => format!("{}% ({}/255)", ((d as u32) * 100) / 255, d),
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
                "os=CranOS bare-metal Rust; physical_cores={}; logical_cores={}; power_profile={}; target_temp={}C; cpu_temp={}; gpu_temp={}; pstate={}; cpu_fan={}; gpu_fan={}; clevo_ec={}; nvme_disks={}; ext4_vols={}; usb_controllers={}; usb_hid_devices={}; model={} ({} MiB); loopcd={}; kv_context={}/{}; uptime_sec={}",
                smp::physical_cores(),
                smp::online_cores(),
                pwr.profile.label(),
                pwr.target_temp_c,
                cpu_t,
                gpu_t,
                pstate_str,
                cpu_fan,
                gpu_fan,
                pwr.has_clevo_ec,
                nvme::disk_count(),
                ext4::volume_count(),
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
                "[tool sys_info -> CPU {} GPU {} | {} | fan {} / {}]",
                cpu_t, gpu_t, pstate_str, cpu_fan, gpu_fan
            );
            plain_outcome(resolved, display, result)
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
            plain_outcome(resolved, display, result)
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
            plain_outcome(resolved, display, result)
        }
        "list_files" => {
            let path = extract_json_str(json_payload, "path").unwrap_or_else(|| String::from("/"));
            match ext4::list_dir(&path) {
                Ok(entries) => {
                    let total = entries.len();
                    let mut out = format!("dir {} ({} entries):\n", path, total);
                    for e in entries.iter().take(60) {
                        if e.is_dir {
                            out.push_str(&format!("  [DIR]  {}/\n", e.name));
                        } else if e.size >= 1024 * 1024 {
                            out.push_str(&format!(
                                "  [FILE] {} ({} MiB)\n",
                                e.name,
                                e.size / (1024 * 1024)
                            ));
                        } else {
                            out.push_str(&format!("  [FILE] {} ({} B)\n", e.name, e.size));
                        }
                    }
                    if total > 60 {
                        out.push_str(&format!("  ... ({} more entries omitted)\n", total - 60));
                    }
                    let display = format!("[tool list_files({}) -> {} entries]", path, total);
                    plain_outcome(resolved, display, out)
                }
                Err(e) => plain_outcome(
                    resolved,
                    format!("[tool list_files({}) -> error: {}]", path, e),
                    format!("error: {}", e),
                ),
            }
        }
        "read_file" => {
            let path = extract_json_str(json_payload, "path").unwrap_or_default();
            let start_line = extract_json_usize(json_payload, "start_line").unwrap_or(1);
            let max_lines = extract_json_usize(json_payload, "max_lines").unwrap_or(80);
            match ext4::read_text_file(&path, start_line, max_lines, 3200) {
                Ok(text) => {
                    let lines = text.lines().count();
                    let display = format!(
                        "[tool read_file({}, L{}) -> {} lines, {} bytes]",
                        path,
                        start_line,
                        lines,
                        text.len()
                    );
                    plain_outcome(resolved, display, text)
                }
                Err(e) => plain_outcome(
                    resolved,
                    format!("[tool read_file({}) -> error: {}]", path, e),
                    format!("error: {}", e),
                ),
            }
        }
        "search_files" => {
            let dir = extract_json_str(json_payload, "dir").unwrap_or_else(|| String::from("/"));
            let query = extract_json_str(json_payload, "query").unwrap_or_default();
            match ext4::search_files(&dir, &query, 25) {
                Ok(matches) => {
                    let count = matches.len();
                    let body = if matches.is_empty() {
                        format!("no matches for '{}' under {}", query, dir)
                    } else {
                        matches.join("\n")
                    };
                    let display = format!(
                        "[tool search_files({}, '{}') -> {} match(es)]",
                        dir, query, count
                    );
                    plain_outcome(resolved, display, body)
                }
                Err(e) => plain_outcome(
                    resolved,
                    format!("[tool search_files({}, '{}') -> error: {}]", dir, query, e),
                    format!("error: {}", e),
                ),
            }
        }
        "pci_list" => {
            let devs = nvme::pci_devices();
            let total = devs.len();
            let mut out = format!("PCIe devices ({} total):\n", total);
            for d in devs.iter().take(40) {
                out.push_str(&format!(
                    "  {:02x}:{:02x}.{} {:04x}:{:04x} class={:02x}:{:02x}:{:02x} ({})\n",
                    d.bus,
                    d.dev,
                    d.func,
                    d.vendor,
                    d.device,
                    d.class,
                    d.subclass,
                    d.prog_if,
                    d.class_name()
                ));
            }
            if total > 40 {
                out.push_str(&format!("  ... ({} more omitted)\n", total - 40));
            }
            let display = format!("[tool pci_list -> {} PCIe devices]", total);
            plain_outcome(resolved, display, out)
        }
        "mem_info" => {
            let st = mem::stats();
            let total_mib = st.total_bytes / (1024 * 1024);
            let heap_mib = st.allocated_bytes / (1024 * 1024);
            let arena_cap_mib = st.model_arena_cap / (1024 * 1024);
            let arena_used_mib = st.model_arena_used / (1024 * 1024);
            let result = format!(
                "total_ram_mib={}; regions={}; kernel_heap_used_mib={}; model_arena_used_mib={}; model_arena_cap_mib={}; model_arena_free_mib={}",
                total_mib,
                st.region_count,
                heap_mib,
                arena_used_mib,
                arena_cap_mib,
                arena_cap_mib.saturating_sub(arena_used_mib)
            );
            let display = format!(
                "[tool mem_info -> {} MiB RAM | heap {} MiB | arena {}/{} MiB]",
                total_mib, heap_mib, arena_used_mib, arena_cap_mib
            );
            plain_outcome(resolved, display, result)
        }
        "list_models" => {
            let models = ext4::discover_models();
            let count = models.len();
            let mut out = format!("discovered_gguf_models ({}):\n", count);
            for (i, m) in models.iter().enumerate() {
                let title = if m.title.is_empty() {
                    m.filename.as_str()
                } else {
                    m.title.as_str()
                };
                out.push_str(&format!(
                    "  [{}] vol{}:{} | {} MiB | arch={} | title={}\n",
                    i + 1,
                    m.vol_idx,
                    m.path,
                    m.size_bytes / (1024 * 1024),
                    if m.arch.is_empty() { "gguf" } else { m.arch.as_str() },
                    title
                ));
            }
            if count == 0 {
                out.push_str("  (none found on mounted ext4 NVMe volumes)\n");
            }
            let display = format!("[tool list_models -> {} model(s) on SSD]", count);
            plain_outcome(resolved, display, out)
        }
        "note_save" => {
            let title = extract_json_str(json_payload, "title")
                .unwrap_or_default()
                .trim()
                .into();
            let mut content = extract_json_str(json_payload, "content").unwrap_or_default();
            if content.len() > MAX_NOTE_BYTES {
                let mut end = MAX_NOTE_BYTES;
                while end > 0 && !content.is_char_boundary(end) {
                    end -= 1;
                }
                content.truncate(end);
            }
            let title_s: String = title;
            if title_s.is_empty() {
                return plain_outcome(
                    resolved,
                    String::from("[tool note_save -> error: empty title]"),
                    String::from("error: title must not be empty"),
                );
            }
            let (stored_len, total_notes) = unsafe {
                let notes = &mut *(&raw mut SESSION_NOTES);
                if let Some((_, existing)) = notes
                    .iter_mut()
                    .find(|(t, _)| t.eq_ignore_ascii_case(&title_s))
                {
                    *existing = content;
                    (existing.len(), notes.len())
                } else {
                    if notes.len() >= MAX_NOTES {
                        notes.remove(0);
                    }
                    let len = content.len();
                    notes.push((title_s.clone(), content));
                    (len, notes.len())
                }
            };
            plain_outcome(
                resolved,
                format!("[tool note_save('{}') -> {} B saved]", title_s, stored_len),
                format!(
                    "saved note '{}' ({} bytes; {} notes in RAM scratchpad)",
                    title_s, stored_len, total_notes
                ),
            )
        }
        "note_read" => {
            let title = extract_json_str(json_payload, "title").unwrap_or_default();
            let trimmed = title.trim();
            let (display, result) = unsafe {
                let notes = &*(&raw const SESSION_NOTES);
                if trimmed.is_empty() {
                    if notes.is_empty() {
                        (
                            String::from("[tool note_read -> 0 notes]"),
                            String::from("no session notes saved yet"),
                        )
                    } else {
                        let mut out = format!("session_notes ({}):\n", notes.len());
                        for (t, c) in notes {
                            out.push_str(&format!("- {} ({} B): {}\n", t, c.len(), c));
                        }
                        (
                            format!("[tool note_read -> listed {} note(s)]", notes.len()),
                            out,
                        )
                    }
                } else if let Some((t, c)) = notes
                    .iter()
                    .find(|(t, _)| t.eq_ignore_ascii_case(trimmed))
                {
                    (
                        format!("[tool note_read('{}') -> {} B]", t, c.len()),
                        format!("note '{}':\n{}", t, c),
                    )
                } else {
                    (
                        format!("[tool note_read('{}') -> not found]", trimmed),
                        format!("error: note '{}' not found", trimmed),
                    )
                }
            };
            plain_outcome(resolved, display, result)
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
                plain_outcome(
                    resolved,
                    format!("[tool set_power_mode -> invalid '{}']", mode_str),
                    String::from("error: mode must be auto, quiet, or turbo"),
                )
            }
        }
        "set_temp_target" => {
            if let Some(t) = extract_json_usize(json_payload, "temp_c") {
                let applied = power::set_temp_target(t.min(255) as u8);
                power::tick(true);
                ToolOutcome {
                    resolved_name: resolved,
                    display_line: format!("[tool set_temp_target -> {}C]", applied),
                    result_text: format!("quiet CPU temperature target set to {}C", applied),
                    power_changed: true,
                    loopcd_changed: None,
                }
            } else {
                plain_outcome(
                    resolved,
                    String::from("[tool set_temp_target -> invalid temp_c]"),
                    String::from("error: temp_c must be an integer 80..96"),
                )
            }
        }
        "set_loopcd" => {
            let mode_str = extract_json_str(json_payload, "mode").unwrap_or_default();
            if !ctx.is_looped {
                return plain_outcome(
                    resolved,
                    String::from("[tool set_loopcd -> unsupported on dense model]"),
                    String::from("error: current model is not looped"),
                );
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
                plain_outcome(
                    resolved,
                    format!("[tool set_loopcd -> invalid '{}']", mode_str),
                    String::from("error: mode must be off, hidden, or adaptive"),
                )
            }
        }
        _ => plain_outcome(
            resolved.clone(),
            format!("[tool {} -> unknown tool]", resolved),
            format!("error: unknown tool '{}'", resolved),
        ),
    }
}
