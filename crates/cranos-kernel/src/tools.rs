//! Native bare-metal tool calling for Inkling-2 inside CranOS.
//!
//! Combines fast hardware/GPU inspection, read-only ext4 SSD browsing, `/ram` workspace,
//! the in-kernel `CranScript` systems VM (with live GOP framebuffer canvas + hardware
//! bindings), fault-trapped Ring-0 native x86_64 JIT execution, live OS self-tuning
//! (`os_tune`), and self-registered dynamic tools (`register_tool`).

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_llm::LoopCdMode;

use crate::acpi;
use crate::cpu;
use crate::cranscript;
use crate::ext4;
use crate::fat32;
use crate::forensics;
use crate::hda;
use crate::mem;
use crate::net;
use crate::ntfs;
use crate::nvme;
use crate::power::{self, PowerProfile};
use crate::ring0;
use crate::sandbox;
use crate::smp;
use crate::xhci;

/// Compact canonical JSON entries for built-in bare-metal specialist tools (`sort_keys=true`).
const BUILTIN_TOOLS_ENTRIES: &[&str] = &[
    r#"{"description":"Play polyphonic chords, drums (K/S/H/P/T), and melodies on Intel HDA speakers or freq+ms+wave.","name":"audio_play","parameters":{"properties":{"freq":{"type":"number"},"melody":{"type":"string"},"ms":{"type":"integer"},"wave":{"type":"string"}},"type":"object"},"type":"function"}"#,
    r#"{"description":"Evaluate math (+,-,*,/,%,^,**,sqrt,abs,sin,cos,tan,ln,log10,exp,floor,ceil,pi,e,0x,0b).","name":"calc","parameters":{"properties":{"expr":{"type":"string"}},"required":["expr"],"type":"object"},"type":"function"}"#,
    r#"{"description":"Inspect or safely repair files on the FAT32 EFI System Partition (auto .BAK backup on write; writes need F8 unlock) and list UEFI boot entries. action: list(path), read(path), write(path,content), boot_entries.","name":"esp_rescue","parameters":{"properties":{"action":{"type":"string"},"content":{"type":"string"},"path":{"type":"string"}},"required":["action"],"type":"object"},"type":"function"}"#,
    r#"{"description":"Assemble and run x86_64 asm or hex in hardware Ring-3 W^X+NX sandbox (r8=64KiB scratch, r9=65536, 4 guard pages, preemptive timeout; always usable without F8 unlock).","name":"exec_sandbox","parameters":{"properties":{"a0":{"type":"integer"},"a1":{"type":"integer"},"a2":{"type":"integer"},"a3":{"type":"integer"},"code":{"type":"string"},"timeout_ms":{"type":"integer"}},"required":["code"],"type":"object"},"type":"function"}"#,
    r#"{"description":"Assemble and run Ring-0 x86_64 asm or hex/byte list in JIT_CODE_ARENA with fault trapping (needs F8 unlock).","name":"exec_x86","parameters":{"properties":{"a0":{"type":"integer"},"a1":{"type":"integer"},"a2":{"type":"integer"},"a3":{"type":"integer"},"code":{"type":"string"}},"required":["code"],"type":"object"},"type":"function"}"#,
    r#"{"description":"Read CMOS RTC UTC time and uptime.","name":"get_time","parameters":{"properties":{},"type":"object"},"type":"function"}"#,
    r#"{"description":"Inspect PCIe GPUs (BAR0/1/3, live NVIDIA PMC/THERM/VRAM/Falcon status, and SSD firmware blobs).","name":"gpu_info","parameters":{"properties":{},"type":"object"},"type":"function"}"#,
    r#"{"description":"Search filenames or full-text grep UTF-8 configs/logs under an ext4 directory (e.g. /etc, /var/log, /boot).","name":"grep_files","parameters":{"properties":{"mode":{"type":"string"},"path":{"type":"string"},"pattern":{"type":"string"}},"required":["path","pattern"],"type":"object"},"type":"function"}"#,
    r#"{"description":"Audit CPU MCA crash banks, PCIe link/AER health, SMBIOS DIMM inventory, ACPI checksums, and optional multi-core DDR torture (memtest_mb=8..4096).","name":"hw_diag","parameters":{"properties":{"memtest_mb":{"type":"integer"}},"type":"object"},"type":"function"}"#,
    r#"{"description":"Build or refresh the RAM-resident trigram and Okapi BM25 search index over an ext4 or Windows NTFS directory (e.g. /home, /etc, /ntfs0/Users).","name":"index_files","parameters":{"properties":{"max_files":{"type":"integer"},"max_mb":{"type":"integer"},"path":{"type":"string"}},"required":["path"],"type":"object"},"type":"function"}"#,
    r#"{"description":"List directory entries on mounted ext4 SSDs, Windows NTFS partitions (/ntfs, /ntfs0/...), or /ram workspace.","name":"list_files","parameters":{"properties":{"path":{"type":"string"}},"required":["path"],"type":"object"},"type":"function"}"#,
    r#"{"description":"Raw bare-metal Ethernet tool (RTL8168/e1000). action: info, dhcp, dhcp_audit, ping(target), arp_scan, port_scan(target,ports), sniff(ms), pcap(ms), wol(target), http_get(target).","name":"net_diag","parameters":{"properties":{"action":{"type":"string"},"ms":{"type":"integer"},"ports":{"type":"string"},"target":{"type":"string"}},"required":["action"],"type":"object"},"type":"function"}"#,
    r#"{"description":"NVMe forensics across all SSDs. action: smart (default), error_log (Admin Page 0x01 failing LBAs), self_test_short, self_test_ext, self_test_log (Admin Page 0x06); optional ctrl index.","name":"nvme_smart","parameters":{"properties":{"action":{"type":"string"},"ctrl":{"type":"integer"}},"type":"object"},"type":"function"}"#,
    r#"{"description":"Open fullscreen Cranpose desktop-demo (tabs: counter, guide, controls-ui, shaders, shader-rect, liquid-ui, glass-tiles, glass-feed, music, room, xr, backrooms, explainer; Esc exits). Uses RTX 2070 GPU when no LLM fills VRAM.","name":"open_demo","parameters":{"properties":{"gpu":{"type":"boolean"},"tab":{"type":"string"}},"type":"object"},"type":"function"}"#,
    r#"{"description":"Live-modify OS settings: power_mode, temp_target(80..96), fan_cpu/fan_gpu(0=auto,35..255), prefill_cores, decode_cores, loopcd, accent_color, max_tokens.","name":"os_tune","parameters":{"properties":{"accent_color":{"type":"string"},"decode_cores":{"type":"integer"},"fan_cpu":{"type":"integer"},"fan_gpu":{"type":"integer"},"loopcd":{"type":"string"},"max_tokens":{"type":"integer"},"power_mode":{"type":"string"},"prefill_cores":{"type":"integer"},"temp_target":{"type":"integer"}},"type":"object"},"type":"function"}"#,
    r#"{"description":"List PCIe hardware devices (compact by default; set all=true for bridges).","name":"pci_list","parameters":{"properties":{"all":{"type":"boolean"}},"type":"object"},"type":"function"}"#,
    r#"{"description":"Read UTF-8 text lines from ext4 SSD, Windows NTFS (/ntfs0/...), or /ram file.","name":"read_file","parameters":{"properties":{"max_lines":{"type":"integer"},"path":{"type":"string"},"start_line":{"type":"integer"}},"required":["path"],"type":"object"},"type":"function"}"#,
    r#"{"description":"Register a CranScript program as a new callable tool in this OS session.","name":"register_tool","parameters":{"properties":{"description":{"type":"string"},"name":{"type":"string"},"script":{"type":"string"}},"required":["name","script"],"type":"object"},"type":"function"}"#,
    r#"{"description":"Boot an on-demand disposable bare-metal AMD SVM Linux micro-VM (zero Linux runs at rest; 100% guest RAM reclaimed on exit). preset: wayland (CRANOSWL.CPO bridge demo), builder (CRANOSBL.CPO + slotb_builder.img offline rustc/Slot-B staging), or custom (kernel, initrd, blk, cmdline, mem_mib, max_exits).","name":"run_linux_vm","parameters":{"properties":{"blk":{"type":"string"},"cmdline":{"type":"string"},"gpu_passthrough":{"type":"boolean"},"initrd":{"type":"string"},"kernel":{"type":"string"},"max_exits":{"type":"integer"},"mem_mib":{"type":"integer"},"preset":{"type":"string"}},"type":"object"},"type":"function"}"#,
    r#"{"description":"Run CranScript (let/fn/if/while/for/+=, PI, push/zeros). Canvas: fb_begin,fb_present,clear,rect,grad_v,line,circle,fill_circle,tri,fill_tri,raycast,text,rgb. Audio: audio_beep/sfx/chord/drum/play. Net/HW: net_ip,net_ping,net_arp_scan,net_sniff,net_http_get,nvme_smart,acpi_audit,temp_cpu/gpu,gpu_bar0,mmio_read32,pci_read32,rdmsr,exec_x86.","name":"run_script","parameters":{"properties":{"arg":{"type":"string"},"code":{"type":"string"},"path":{"type":"string"}},"type":"object"},"type":"function"}"#,
    r#"{"description":"Query the RAM-resident NVMe search index built by index_files. mode: bm25 (default ranked words) or substr (trigram exact substring).","name":"search_index","parameters":{"properties":{"limit":{"type":"integer"},"mode":{"type":"string"},"query":{"type":"string"}},"required":["query"],"type":"object"},"type":"function"}"#,
    r#"{"description":"Read live CPU/GPU temps, fans, P-state, RAM/arena, NVMe, ESP, USB, HDA audio, Ethernet IP/API, Ring-0 lock, model info.","name":"sys_info","parameters":{"properties":{},"type":"object"},"type":"function"}"#,
    r#"{"description":"Run a full non-destructive bare-metal triage sweep (NVMe SMART + Error Logs, CPU MCA, PCIe links/AER, SMBIOS DIMMs, ACPI, GPU, Network, UEFI Boot Entries).","name":"triage","parameters":{"properties":{},"type":"object"},"type":"function"}"#,
    r#"{"description":"Fetch an http:// or https:// URL over bare-metal TLS 1.3 (Mozilla root CA verified) and extract clean Markdown text.","name":"web_fetch","parameters":{"properties":{"max_chars":{"type":"integer"},"url":{"type":"string"}},"required":["url"],"type":"object"},"type":"function"}"#,
    r#"{"description":"Search the live web over bare-metal TLS 1.3. engine: auto (default), ddg, wikipedia, github, or searxng.","name":"web_search","parameters":{"properties":{"engine":{"type":"string"},"limit":{"type":"integer"},"query":{"type":"string"}},"required":["query"],"type":"object"},"type":"function"}"#,
    r#"{"description":"Create or overwrite a text/script file in /ram workspace (e.g. /ram/probe.cs).","name":"write_file","parameters":{"properties":{"content":{"type":"string"},"path":{"type":"string"}},"required":["path","content"],"type":"object"},"type":"function"}"#,
    r#"{"description":"List all offline Kiwix .zim archives discovered on mounted NVMe/SATA ext4 and NTFS disks.","name":"zim_list","parameters":{"properties":{"rescan":{"type":"boolean"}},"type":"object"},"type":"function"}"#,
    r#"{"description":"Read an article from an offline Kiwix .zim archive as clean Markdown (supports offset pagination, Zstd and XZ/LZMA2 decompression).","name":"zim_read","parameters":{"properties":{"archive":{"type":"string"},"max_chars":{"type":"integer"},"offset":{"type":"integer"},"path":{"type":"string"}},"required":["archive","path"],"type":"object"},"type":"function"}"#,
    r#"{"description":"Search offline Kiwix .zim archives (Wikipedia, StackOverflow, ArchWiki, medicine, math, etc.) via embedded Xapian Glass B-tree or title binary search. archive: name/substring like 'wikipedia', 'stackoverflow', 'archlinux', or 'all'. mode: auto (default), fulltext, or prefix.","name":"zim_search","parameters":{"properties":{"archive":{"type":"string"},"limit":{"type":"integer"},"mode":{"type":"string"},"query":{"type":"string"}},"required":["query"],"type":"object"},"type":"function"}"#,
];

pub(crate) fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

/// Builds the active Inkling-2 compact tool JSON array, merging built-ins and
/// any LLM-created custom tools registered via `register_tool`.
pub fn build_tools_declare_json() -> String {
    let mut entries: Vec<(String, String)> = Vec::new();
    for &raw in BUILTIN_TOOLS_ENTRIES {
        let name = extract_json_str(raw, "name").unwrap_or_default();
        entries.push((name, String::from(raw)));
    }
    for ct in cranscript::custom_tools() {
        let desc = json_escape(&ct.description);
        let name = json_escape(&ct.name);
        let json = format!(
            r#"{{"description":"{}","name":"{}","parameters":{{"properties":{{"arg":{{"type":"string"}}}},"type":"object"}},"type":"function"}}"#,
            desc, name
        );
        entries.push((ct.name, json));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut out = String::from("[");
    for (i, (_, js)) in entries.into_iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&js);
    }
    out.push(']');
    out
}

pub struct ToolContext<'a> {
    pub model_name: &'a str,
    pub model_size_mib: u64,
    pub kv_pos: usize,
    pub max_seq_len: usize,
    pub is_looped: bool,
    pub loopcd_label: &'static str,
    pub prefill_cores: usize,
    pub decode_cores: usize,
}

pub struct ToolOutcome {
    pub resolved_name: String,
    pub display_line: String,
    pub result_text: String,
    pub power_changed: bool,
    pub loopcd_changed: Option<LoopCdMode>,
    pub prefill_cores_changed: Option<usize>,
    pub decode_cores_changed: Option<usize>,
    pub accent_rgb_changed: Option<(u8, u8, u8)>,
    pub max_tokens_changed: Option<usize>,
    pub canvas_dirty: bool,
    pub interactive_canvas: bool,
    pub open_demo: Option<(Option<String>, bool)>,
}

impl ToolOutcome {
    fn plain(resolved: String, display_line: String, result_text: String) -> Self {
        Self {
            resolved_name: resolved,
            display_line,
            result_text,
            power_changed: false,
            loopcd_changed: None,
            prefill_cores_changed: None,
            decode_cores_changed: None,
            accent_rgb_changed: None,
            max_tokens_changed: None,
            canvas_dirty: false,
            interactive_canvas: false,
            open_demo: None,
        }
    }
}

fn known_pci_name(vendor: u16, device: u16) -> &'static str {
    match (vendor, device) {
        (0x10DE, 0x1F14) => " (NVIDIA GeForce RTX 2070 Mobile Refresh TU106M)",
        (0x10DE, 0x1F10) | (0x10DE, 0x1F11) | (0x10DE, 0x1F15) => " (NVIDIA GeForce RTX 2070 Mobile TU106M)",
        (0x10DE, 0x10F9) => " (NVIDIA TU106 HD Audio)",
        (0x10DE, 0x1ADA) => " (NVIDIA TU106 USB 3.1 Host)",
        (0x10DE, 0x1ADB) => " (NVIDIA TU106 USB Type-C UCSI)",
        (0x8086, 0x2723) => " (Intel Wi-Fi 6 AX200)",
        (0x8086, 0x2725) => " (Intel Wi-Fi 6E AX210)",
        (0x8086, 0x100E) | (0x8086, 0x100F) | (0x8086, 0x10D3) => " (Intel Gigabit Ethernet)",
        (0x10EC, 0x8168) => " (Realtek RTL8168 Gigabit Ethernet)",
        (0x10EC, 0x8125) => " (Realtek RTL8125 2.5GbE)",
        (0x10EC, 0x5287) => " (Realtek RTL8411B Card Reader)",
        (0x1AF4, 0x1050) => " (VirtIO GPU)",
        _ => "",
    }
}

/// Extracts a string or primitive value for `"key"` from a JSON object (handles escapes).
pub(crate) fn extract_json_str(json: &str, key: &str) -> Option<String> {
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
        } else if bytes[i] == b'[' {
            // Capture complete JSON array literal (e.g. byte arrays `[0x0f, 0x31, 0xc3]` or `[15, 49, 195]`).
            let start = i;
            let mut depth = 0usize;
            while i < bytes.len() {
                match bytes[i] {
                    b'[' => depth += 1,
                    b']' => {
                        depth = depth.saturating_sub(1);
                        i += 1;
                        if depth == 0 {
                            break;
                        }
                        continue;
                    }
                    _ => {}
                }
                i += 1;
            }
            if i > start {
                return Some(String::from(&json[start..i]));
            }
            return None;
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

pub(crate) fn extract_json_u64(json: &str, key: &str) -> Option<u64> {
    let raw = extract_json_str(json, key)?;
    let t = raw.trim();
    if let Some(h) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u64::from_str_radix(h, 16).ok()
    } else if let Some(b) = t.strip_prefix("0b").or_else(|| t.strip_prefix("0B")) {
        u64::from_str_radix(b, 2).ok()
    } else {
        t.parse::<u64>().ok()
    }
}

fn extract_json_usize(json: &str, key: &str) -> Option<usize> {
    extract_json_u64(json, key).map(|v| v as usize)
}

pub(crate) fn extract_json_bool(json: &str, key: &str) -> Option<bool> {
    let s = extract_json_str(json, key)?;
    if s.eq_ignore_ascii_case("true") || s == "1" {
        Some(true)
    } else if s.eq_ignore_ascii_case("false") || s == "0" {
        Some(false)
    } else {
        None
    }
}

fn parse_accent_color(s: &str) -> Option<(u8, u8, u8)> {
    let t = s.trim();
    if let Some(hex) = t.strip_prefix('#').or_else(|| t.strip_prefix("0x")) {
        if hex.len() == 6 {
            let v = u32::from_str_radix(hex, 16).ok()?;
            return Some((((v >> 16) & 0xFF) as u8, ((v >> 8) & 0xFF) as u8, (v & 0xFF) as u8));
        }
    }
    match t.to_ascii_lowercase().as_str() {
        "cyan" | "blue" => Some((56, 189, 248)),
        "green" | "emerald" => Some((34, 197, 94)),
        "amber" | "gold" | "orange" => Some((251, 191, 36)),
        "rose" | "red" | "pink" => Some((244, 63, 94)),
        "violet" | "purple" => Some((167, 139, 250)),
        _ => None,
    }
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

fn format_script_result(
    label: &str,
    res: Result<cranscript::ScriptRunResult, cranscript::ScriptRunError>,
) -> ToolOutcome {
    match res {
        Ok(r) => {
            let mut body = String::new();
            if !r.output.is_empty() {
                body.push_str(&r.output);
            }
            if !body.is_empty() && !body.ends_with('\n') {
                body.push('\n');
            }
            if r.drew_canvas {
                body.push_str(&format!(
                    "return={} | steps={} | time={}us | drew_framebuffer=true",
                    r.return_val, r.steps, r.elapsed_us
                ));
            } else {
                body.push_str(&format!(
                    "return={} | steps={} | time={}us",
                    r.return_val, r.steps, r.elapsed_us
                ));
            }
            let display = format!(
                "[tool {} -> ret={} ({} steps, {}us{})]",
                label,
                r.return_val,
                r.steps,
                r.elapsed_us,
                if r.drew_canvas { ", drew canvas" } else { "" }
            );
            let mut out = ToolOutcome::plain(String::from(label), display, body);
            out.canvas_dirty = r.drew_canvas;
            out.interactive_canvas = r.interactive_canvas;
            out
        }
        Err(e) => {
            let mut out = ToolOutcome::plain(
                String::from(label),
                format!("[tool {} -> error: {}]", label, e.message),
                format!("error: {}", e.message),
            );
            out.canvas_dirty = e.drew_canvas;
            out.interactive_canvas = e.interactive_canvas || e.drew_canvas;
            out
        }
    }
}

pub fn execute_tool(header_name: &str, json_payload: &str, ctx: &ToolContext<'_>) -> ToolOutcome {
    let resolved = if !header_name.trim().is_empty() {
        String::from(header_name.trim())
    } else {
        extract_json_str(json_payload, "name").unwrap_or_else(|| String::from("unknown"))
    };

    match resolved.as_str() {
        "triage" => {
            let report = forensics::triage_report();
            let display = format!("[tool triage -> full bare-metal sweep ({}B)]", report.len());
            ToolOutcome::plain(resolved, display, report)
        }
        "esp_rescue" => {
            let action = extract_json_str(json_payload, "action").unwrap_or_else(|| String::from("list"));
            let path = extract_json_str(json_payload, "path").unwrap_or_else(|| String::from("/"));
            let res: Result<String, &'static str> = match action.trim().to_ascii_lowercase().as_str() {
                "boot_entries" | "boot" | "uefi" => Ok(forensics::uefi_boot_entries_report()),
                "list" | "ls" => fat32::list_dir(&path).map(|items| {
                    let mut out = format!("ESP {} ({} entries):\n", path, items.len());
                    for (name, is_dir, sz) in items {
                        if is_dir {
                            out.push_str(&format!("  [DIR]  {}/\n", name));
                        } else {
                            out.push_str(&format!("  [FILE] {} ({} B)\n", name, sz));
                        }
                    }
                    out
                }),
                "read" | "cat" => fat32::read_file(&path, 65536)
                    .map(|b| String::from_utf8_lossy(&b).into_owned()),
                "write" | "repair" => {
                    if !ring0::is_write_unlocked() {
                        Err("ESP write locked (press F8 to unlock Ring-0 writes, or use POST /esp/write with confirm:true)")
                    } else {
                        let content = extract_json_str(json_payload, "content").unwrap_or_default();
                        fat32::write_file_safe(&path, content.as_bytes())
                    }
                }
                _ => Err("unknown esp_rescue action (use list|read|write|boot_entries)"),
            };
            match res {
                Ok(out) => ToolOutcome::plain(
                    resolved,
                    format!("[tool esp_rescue({}) -> ok ({}B)]", action, out.len()),
                    out,
                ),
                Err(e) => ToolOutcome::plain(
                    resolved,
                    format!("[tool esp_rescue({}) -> error: {}]", action, e),
                    format!("error: {}", e),
                ),
            }
        }
        "nvme_smart" => {
            let action = extract_json_str(json_payload, "action").unwrap_or_else(|| String::from("smart"));
            let ctrl = extract_json_usize(json_payload, "ctrl");
            match action.trim().to_ascii_lowercase().as_str() {
                "error_log" | "errors" | "errlog" => {
                    let report = nvme::error_log_report(ctrl);
                    ToolOutcome::plain(
                        resolved,
                        format!("[tool nvme_smart(error_log) -> {}B]", report.len()),
                        report,
                    )
                }
                "self_test_short" | "short_test" => {
                    let c = ctrl.unwrap_or(0);
                    match nvme::run_device_self_test(c, false) {
                        Ok(msg) => ToolOutcome::plain(resolved, format!("[tool nvme_smart -> short test nvme{}]", c), msg),
                        Err(e) => ToolOutcome::plain(resolved, format!("[tool nvme_smart -> error: {}]", e), format!("error: {}", e)),
                    }
                }
                "self_test_ext" | "extended_test" => {
                    let c = ctrl.unwrap_or(0);
                    match nvme::run_device_self_test(c, true) {
                        Ok(msg) => ToolOutcome::plain(resolved, format!("[tool nvme_smart -> extended test nvme{}]", c), msg),
                        Err(e) => ToolOutcome::plain(resolved, format!("[tool nvme_smart -> error: {}]", e), format!("error: {}", e)),
                    }
                }
                "self_test_log" | "test_log" => {
                    let report = nvme::self_test_log_report(ctrl);
                    ToolOutcome::plain(
                        resolved,
                        format!("[tool nvme_smart(self_test_log) -> {}B]", report.len()),
                        report,
                    )
                }
                _ => {
                    let report = nvme::smart_and_gpt_report();
                    let display = format!("[tool nvme_smart -> {} NVMe disk(s) audited]", nvme::disk_count());
                    ToolOutcome::plain(resolved, display, report)
                }
            }
        }
        "hw_diag" => {
            let (mca_txt, _, _) = forensics::mca_report();
            let (pcie_txt, _) = forensics::pcie_audit_report();
            let smbios_txt = forensics::smbios_report();
            let acpi_txt = acpi::audit_tables_report();
            let mut out = format!("{}\n{}\n{}\n{}", mca_txt, pcie_txt, smbios_txt, acpi_txt);
            let mem_mb = extract_json_usize(json_payload, "memtest_mb").unwrap_or(0);
            if mem_mb > 0 {
                out.push('\n');
                out.push_str(&forensics::ram_torture_report(mem_mb));
            }
            let display = if mem_mb > 0 {
                format!("[tool hw_diag -> MCA+PCIe+SMBIOS+ACPI + {} MiB DDR torture]", mem_mb)
            } else {
                String::from("[tool hw_diag -> MCA + PCIe/AER + SMBIOS + ACPI audited]")
            };
            ToolOutcome::plain(resolved, display, out)
        }
        "grep_files" => {
            let raw_path = extract_json_str(json_payload, "path").unwrap_or_else(|| String::from("/"));
            let pattern = extract_json_str(json_payload, "pattern")
                .or_else(|| extract_json_str(json_payload, "query"))
                .unwrap_or_default();
            let mode = extract_json_str(json_payload, "mode").unwrap_or_else(|| String::from("grep"));
            let norm = if raw_path.trim().is_empty() {
                String::from("/")
            } else if raw_path.trim().starts_with('/') || raw_path.trim().starts_with("vol") {
                String::from(raw_path.trim())
            } else {
                format!("/{}", raw_path.trim())
            };
            if mode.eq_ignore_ascii_case("files") || mode.eq_ignore_ascii_case("name") {
                match ext4::search_files(&norm, &pattern, 40) {
                    Ok(hits) => {
                        let out = if hits.is_empty() {
                            format!("0 filename matches for '{}' under {}", pattern, norm)
                        } else {
                            hits.join("\n")
                        };
                        ToolOutcome::plain(
                            resolved,
                            format!("[tool grep_files(name '{}' in {}) -> {} hits]", pattern, norm, hits.len()),
                            out,
                        )
                    }
                    Err(e) => ToolOutcome::plain(
                        resolved,
                        format!("[tool grep_files -> error: {}]", e),
                        format!("error: {}", e),
                    ),
                }
            } else {
                match ext4::grep_dir(&norm, &pattern, 32) {
                    Ok(out) => {
                        let lines = out.lines().count().saturating_sub(1);
                        ToolOutcome::plain(
                            resolved,
                            format!("[tool grep_files('{}' in {}) -> {} lines]", pattern, norm, lines),
                            out,
                        )
                    }
                    Err(e) => ToolOutcome::plain(
                        resolved,
                        format!("[tool grep_files -> error: {}]", e),
                        format!("error: {}", e),
                    ),
                }
            }
        }
        "net_diag" => {
            let action = extract_json_str(json_payload, "action").unwrap_or_else(|| String::from("info"));
            let target = extract_json_str(json_payload, "target")
                .or_else(|| extract_json_str(json_payload, "host"))
                .or_else(|| extract_json_str(json_payload, "url"))
                .unwrap_or_default();
            let res: Result<String, &'static str> = match action.trim().to_ascii_lowercase().as_str() {
                "info" | "status" => Ok(net::info_report()),
                "dhcp" | "renew" => net::run_dhcp_refresh(),
                "ping" => {
                    let t = if target.is_empty() { "1.1.1.1" } else { target.as_str() };
                    net::ping(t, 4)
                }
                "arp" | "arp_scan" | "scan" | "lan" => net::arp_scan_lan(),
                "port_scan" | "ports" => {
                    let ports_s = extract_json_str(json_payload, "ports").unwrap_or_default();
                    let ports: Vec<u16> = ports_s
                        .split(|c: char| c == ',' || c.is_ascii_whitespace())
                        .filter_map(|s| s.trim().parse::<u16>().ok())
                        .collect();
                    if target.is_empty() {
                        Err("port_scan requires 'target' IP or host")
                    } else {
                        net::tcp_port_scan(&target, &ports)
                    }
                }
                "sniff" | "capture" => {
                    let ms = extract_json_u64(json_payload, "ms").unwrap_or(1000);
                    net::sniff_wire(ms)
                }
                "pcap" => {
                    let ms = extract_json_u64(json_payload, "ms").unwrap_or(1500);
                    net::capture_pcap(ms).map(|(bytes, count)| {
                        format!(
                            "captured {} Ethernet frame(s) ({} B valid libpcap) in {}ms; download binary via GET /capture.pcap?ms={}",
                            count,
                            bytes.len(),
                            ms,
                            ms
                        )
                    })
                }
                "wol" | "wake" => {
                    if target.is_empty() {
                        Err("wol requires 'target' MAC address (aa:bb:cc:dd:ee:ff)")
                    } else {
                        net::send_wol(&target)
                    }
                }
                "dhcp_audit" | "rogue_dhcp" => {
                    let ms = extract_json_u64(json_payload, "ms").unwrap_or(1500);
                    net::detect_dhcp_servers(ms)
                }
                "http" | "http_get" | "get" => {
                    if target.is_empty() {
                        Err("http_get requires 'target' (e.g. 'http://192.168.50.1/')")
                    } else {
                        net::http_get(&target)
                    }
                }
                _ => Err("unknown net_diag action (use info|dhcp|dhcp_audit|ping|arp_scan|port_scan|sniff|pcap|wol|http_get)"),
            };
            match res {
                Ok(out) => ToolOutcome::plain(
                    resolved,
                    format!("[tool net_diag({}) -> ok ({}B)]", action, out.len()),
                    out,
                ),
                Err(e) => ToolOutcome::plain(
                    resolved,
                    format!("[tool net_diag({}) -> error: {}]", action, e),
                    format!("error: {}", e),
                ),
            }
        }
        "web_search" => {
            let query = extract_json_str(json_payload, "query")
                .or_else(|| extract_json_str(json_payload, "q"))
                .unwrap_or_default();
            let limit = extract_json_u64(json_payload, "limit").unwrap_or(5) as usize;
            let engine = extract_json_str(json_payload, "engine");
            match crate::web::web_search(&query, limit, engine.as_deref()) {
                Ok((results, note)) => {
                    let txt = crate::web::format_results_text(&query, &note, &results);
                    ToolOutcome::plain(
                        resolved,
                        format!("[tool web_search('{}') -> {} hits ({})]", query, results.len(), note),
                        txt,
                    )
                }
                Err(e) => ToolOutcome::plain(
                    resolved,
                    format!("[tool web_search('{}') -> error: {}]", query, e),
                    format!("error: {}", e),
                ),
            }
        }
        "web_fetch" => {
            let url = extract_json_str(json_payload, "url").unwrap_or_default();
            let max_chars = extract_json_u64(json_payload, "max_chars").unwrap_or(6000) as usize;
            match crate::web::web_fetch_markdown(&url, max_chars) {
                Ok((status, final_url, body)) => ToolOutcome::plain(
                    resolved,
                    format!("[tool web_fetch({}) -> HTTP {} ({} chars)]", final_url, status, body.len()),
                    format!("HTTP {} ({})\n\n{}", status, final_url, body),
                ),
                Err(e) => ToolOutcome::plain(
                    resolved,
                    format!("[tool web_fetch({}) -> error: {}]", url, e),
                    format!("error: {}", e),
                ),
            }
        }
        "index_files" => {
            let path = extract_json_str(json_payload, "path").unwrap_or_else(|| String::from("/"));
            let max_files = extract_json_u64(json_payload, "max_files").unwrap_or(8000) as usize;
            let max_mb = extract_json_u64(json_payload, "max_mb").unwrap_or(128) as usize;
            match crate::search_index::build_index(&path, max_files, max_mb) {
                Ok(st) => {
                    let summary = format!(
                        "indexed {} files ({} KiB, {} trigrams, {} terms, {} skipped) under {} in {}ms",
                        st.docs,
                        st.bytes / 1024,
                        st.trigrams,
                        st.terms,
                        st.skipped,
                        st.root,
                        st.elapsed_ms,
                    );
                    ToolOutcome::plain(
                        resolved,
                        format!("[tool index_files({}) -> {} docs in {}ms]", st.root, st.docs, st.elapsed_ms),
                        summary,
                    )
                }
                Err(e) => ToolOutcome::plain(
                    resolved,
                    format!("[tool index_files -> error: {}]", e),
                    format!("error: {}", e),
                ),
            }
        }
        "search_index" => {
            let query = extract_json_str(json_payload, "query")
                .or_else(|| extract_json_str(json_payload, "q"))
                .unwrap_or_default();
            let mode = extract_json_str(json_payload, "mode").unwrap_or_else(|| String::from("bm25"));
            let limit = extract_json_u64(json_payload, "limit").unwrap_or(10) as usize;
            match crate::search_index::query(&query, &mode, limit) {
                Ok((hits, us)) => {
                    let txt = crate::search_index::format_hits_text(&query, &mode, us, &hits);
                    ToolOutcome::plain(
                        resolved,
                        format!("[tool search_index('{}', {}) -> {} hits in {}us]", query, mode, hits.len(), us),
                        txt,
                    )
                }
                Err(e) => ToolOutcome::plain(
                    resolved,
                    format!("[tool search_index -> error: {}]", e),
                    format!("error: {}", e),
                ),
            }
        }
        "zim_list" => {
            let rescan = extract_json_bool(json_payload, "rescan").unwrap_or(false);
            let list = crate::zim::discover(rescan);
            let txt = crate::zim::format_catalog_text(&list);
            ToolOutcome::plain(
                resolved,
                format!("[tool zim_list -> {} archive(s)]", list.len()),
                txt,
            )
        }
        "zim_search" => {
            let query = extract_json_str(json_payload, "query")
                .or_else(|| extract_json_str(json_payload, "q"))
                .unwrap_or_default();
            let archive = extract_json_str(json_payload, "archive");
            let mode = extract_json_str(json_payload, "mode");
            let limit = extract_json_u64(json_payload, "limit").unwrap_or(8) as usize;
            match crate::zim::search(&query, archive.as_deref(), mode.as_deref(), limit) {
                Ok((hits, arch_used, us)) => {
                    let txt = crate::zim::format_hits_text(&query, &arch_used, us, &hits);
                    ToolOutcome::plain(
                        resolved,
                        format!(
                            "[tool zim_search('{}', {}) -> {} hits in {}us]",
                            query,
                            arch_used,
                            hits.len(),
                            us
                        ),
                        txt,
                    )
                }
                Err(e) => ToolOutcome::plain(
                    resolved,
                    format!("[tool zim_search -> error: {}]", e),
                    format!("error: {}", e),
                ),
            }
        }
        "zim_read" => {
            let archive = extract_json_str(json_payload, "archive").unwrap_or_default();
            let path = extract_json_str(json_payload, "path").unwrap_or_default();
            let max_chars = extract_json_u64(json_payload, "max_chars").unwrap_or(4500) as usize;
            let offset = extract_json_u64(json_payload, "offset").unwrap_or(0) as usize;
            match crate::zim::read_article(&archive, &path, max_chars, offset, false) {
                Ok((art, us)) => {
                    let txt = format!(
                        "# {} ({} | {}, chars {}..{}/{})\n\n{}",
                        art.title,
                        art.archive,
                        art.path,
                        art.offset,
                        art.offset + art.content.chars().count(),
                        art.total_chars,
                        art.content
                    );
                    ToolOutcome::plain(
                        resolved,
                        format!(
                            "[tool zim_read({}, {}) -> {} chars in {}us]",
                            art.archive,
                            art.path,
                            art.content.chars().count(),
                            us
                        ),
                        txt,
                    )
                }
                Err(e) => ToolOutcome::plain(
                    resolved,
                    format!("[tool zim_read -> error: {}]", e),
                    format!("error: {}", e),
                ),
            }
        }
        "audio_play" => {
            let wave_s = extract_json_str(json_payload, "wave").unwrap_or_else(|| String::from("sine"));
            let wave = hda::WaveKind::parse(&wave_s);
            if let Some(melody) = extract_json_str(json_payload, "melody")
                && !melody.trim().is_empty()
            {
                match hda::play_melody(&melody, wave) {
                    Ok((n, ms)) => ToolOutcome::plain(
                        resolved,
                        format!("[tool audio_play -> {} notes ({}ms)]", n, ms),
                        format!("played {} notes ({} ms) over bare-metal Intel HDA ({})", n, ms, hda::summary_line()),
                    ),
                    Err(e) => ToolOutcome::plain(
                        resolved,
                        format!("[tool audio_play -> error: {}]", e),
                        format!("error: {}", e),
                    ),
                }
            } else {
                let freq = extract_json_str(json_payload, "freq")
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(440.0);
                let ms = extract_json_usize(json_payload, "ms").unwrap_or(280) as u32;
                match hda::play_tone_blocking(freq, ms, wave) {
                    Ok(dur) => ToolOutcome::plain(
                        resolved,
                        format!("[tool audio_play -> {}Hz {}ms ({:?})]", freq as u32, dur, wave),
                        format!("played {} Hz tone for {} ms over bare-metal Intel HDA", freq as u32, dur),
                    ),
                    Err(e) => ToolOutcome::plain(
                        resolved,
                        format!("[tool audio_play -> error: {}]", e),
                        format!("error: {}", e),
                    ),
                }
            }
        }
        "sys_info" => {
            let pwr = power::snapshot();
            let mst = mem::stats();
            let cpu_t = pwr
                .temp_c
                .map(|t| format!("{}C", t))
                .unwrap_or_else(|| String::from("N/A"));
            let gpu_t = pwr
                .gpu_temp_c
                .map(|t| format!("{}C", t))
                .unwrap_or_else(|| String::from("N/A"));
            let cpu_fan = pwr
                .fan_duty
                .map(|d| format!("{}%", ((d as u32) * 100) / 255))
                .unwrap_or_else(|| String::from("auto"));
            let gpu_fan = pwr
                .gpu_fan_duty
                .map(|d| format!("{}%", ((d as u32) * 100) / 255))
                .unwrap_or_else(|| String::from("auto"));
            let pstate = if pwr.has_pstate {
                format!(
                    "P{}({}MHz,boost={})",
                    pwr.pstate,
                    pwr.pstate_mhz,
                    if pwr.boost_enabled { "ON" } else { "OFF" }
                )
            } else {
                String::from("N/A")
            };
            let uptime_s = cpu::now_nanos() / 1_000_000_000;
            let result = format!(
                "os=CranOS v0.22 Ring-0+Ring-3 Rescue+Forensics+Net+KVM Rust; cores={}/{} (prefill={},decode={}); profile={}; target={}C; cpu={}; gpu={}; pstate={}; fan_cpu={}; fan_gpu={}; ram={}MiB (heap={}MiB,arena={}/{}MiB); nvme={}disks/{}ext4/{}ntfs; sata={}; zims={}; esp={}; ntfs={}; usb_hid={}; hda={}; net={}; sandbox={}; ring0_write={}; jit_arena={:#x}; model={}({}MiB); loopcd={}; kv={}/{}; uptime={}s",
                smp::physical_cores(),
                smp::online_cores(),
                ctx.prefill_cores,
                ctx.decode_cores,
                pwr.profile.label(),
                pwr.target_temp_c,
                cpu_t,
                gpu_t,
                pstate,
                cpu_fan,
                gpu_fan,
                mst.total_bytes / (1024 * 1024),
                mst.allocated_bytes / (1024 * 1024),
                mst.model_arena_used / (1024 * 1024),
                mst.model_arena_cap / (1024 * 1024),
                nvme::disk_count(),
                ext4::volume_count(),
                ntfs::volume_count(),
                crate::ahci::summary_line(),
                crate::zim::archive_count(),
                fat32::summary_line(),
                ntfs::summary_line(),
                xhci::hid_device_count(),
                hda::summary_line(),
                net::summary_line(),
                sandbox::summary_line(),
                if ring0::is_write_unlocked() { "UNLOCKED" } else { "LOCKED" },
                ring0::jit_arena_phys(),
                ctx.model_name,
                ctx.model_size_mib,
                ctx.loopcd_label,
                ctx.kv_pos,
                ctx.max_seq_len,
                uptime_s
            );
            let display = format!(
                "[tool sys_info -> CPU {} GPU {} | {} | fan {}/{} | Ring-0 {}]",
                cpu_t,
                gpu_t,
                pstate,
                cpu_fan,
                gpu_fan,
                if ring0::is_write_unlocked() { "UNLOCKED" } else { "LOCKED" }
            );
            ToolOutcome::plain(resolved, display, result)
        }
        "gpu_info" => {
            let report = ring0::gpu_report();
            let count = ring0::gpu_devices().len();
            let display = format!("[tool gpu_info -> {} GPU(s) probed]", count);
            ToolOutcome::plain(resolved, display, report)
        }
        "pci_list" => {
            let show_all = extract_json_bool(json_payload, "all").unwrap_or(false);
            let devs = nvme::pci_devices();
            let filtered: Vec<_> = devs
                .iter()
                .filter(|d| {
                    show_all
                        || matches!(
                            d.class,
                            0x01 | 0x02 | 0x03 | 0x04 | 0x0C
                        )
                })
                .collect();
            let mut out = format!("PCIe ({}/{} shown):\n", filtered.len(), devs.len());
            for d in filtered.iter().take(24) {
                out.push_str(&format!(
                    "  {:02x}:{:02x}.{} {:04x}:{:04x}{} {} BAR0={:#x}\n",
                    d.bus,
                    d.dev,
                    d.func,
                    d.vendor,
                    d.device,
                    known_pci_name(d.vendor, d.device),
                    d.class_name(),
                    d.bar0
                ));
            }
            let display = format!(
                "[tool pci_list -> {}/{} PCIe devices]",
                filtered.len().min(24),
                devs.len()
            );
            ToolOutcome::plain(resolved, display, out)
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
            ToolOutcome::plain(resolved, display, result)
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
            ToolOutcome::plain(resolved, display, result)
        }
        "list_files" => {
            let raw_path = extract_json_str(json_payload, "path")
                .or_else(|| extract_json_str(json_payload, "dir"))
                .or_else(|| extract_json_str(json_payload, "directory"))
                .unwrap_or_else(|| String::from("/"));
            let trimmed = raw_path.trim();
            if trimmed == "/ram" || trimmed == "/ram/" || trimmed == "ram" {
                let files = cranscript::ram_list();
                let mut out = format!("dir /ram ({} files):\n", files.len());
                for (p, sz) in &files {
                    out.push_str(&format!("  [RAM]  {} ({} B)\n", p, sz));
                }
                return ToolOutcome::plain(
                    resolved,
                    format!("[tool list_files(/ram) -> {} files]", files.len()),
                    out,
                );
            }
            if trimmed.starts_with("/ntfs") || trimmed.starts_with("ntfs") {
                return match ntfs::list_dir(trimmed) {
                    Ok(entries) => {
                        let total = entries.len();
                        let mut out = format!("NTFS dir {} ({} entries):\n", trimmed, total);
                        for e in entries.iter().take(50) {
                            if e.is_dir {
                                out.push_str(&format!("  [DIR]  {}/\n", e.name));
                            } else if e.size >= 1024 * 1024 {
                                out.push_str(&format!("  [FILE] {} ({} MiB)\n", e.name, e.size / (1024 * 1024)));
                            } else {
                                out.push_str(&format!("  [FILE] {} ({} B)\n", e.name, e.size));
                            }
                        }
                        if total > 50 {
                            out.push_str(&format!("  ... ({} more omitted)\n", total - 50));
                        }
                        ToolOutcome::plain(
                            resolved,
                            format!("[tool list_files({}) -> {} NTFS entries]", trimmed, total),
                            out,
                        )
                    }
                    Err(e) => ToolOutcome::plain(
                        resolved,
                        format!("[tool list_files({}) -> error: {}]", trimmed, e),
                        format!("error: {}", e),
                    ),
                };
            }
            let norm = if trimmed.is_empty() {
                String::from("/")
            } else if trimmed.starts_with('/') || trimmed.starts_with("vol") {
                String::from(trimmed)
            } else {
                format!("/{}", trimmed)
            };
            match ext4::list_dir(&norm) {
                Ok(entries) => {
                    let total = entries.len();
                    let mut out = format!("dir {} ({} entries):\n", norm, total);
                    for e in entries.iter().take(40) {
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
                    if total > 40 {
                        out.push_str(&format!("  ... ({} more omitted)\n", total - 40));
                    }
                    ToolOutcome::plain(
                        resolved,
                        format!("[tool list_files({}) -> {} entries]", norm, total),
                        out,
                    )
                }
                Err(e) => ToolOutcome::plain(
                    resolved,
                    format!("[tool list_files({}) -> error: {}]", norm, e),
                    format!("error: {} (path='{}', raw={})", e, norm, json_payload),
                ),
            }
        }
        "read_file" => {
            let raw_path = extract_json_str(json_payload, "path")
                .or_else(|| extract_json_str(json_payload, "file"))
                .unwrap_or_default();
            let trimmed = raw_path.trim();
            if trimmed.starts_with("/ram/") || trimmed.starts_with("ram/") {
                return match cranscript::ram_read(trimmed) {
                    Some(body) => ToolOutcome::plain(
                        resolved,
                        format!("[tool read_file({}) -> {} B]", trimmed, body.len()),
                        body,
                    ),
                    None => ToolOutcome::plain(
                        resolved,
                        format!("[tool read_file({}) -> not found]", trimmed),
                        format!("error: '{}' not found in /ram", trimmed),
                    ),
                };
            }
            if trimmed.starts_with("/ntfs") || trimmed.starts_with("ntfs") {
                let start_line = extract_json_usize(json_payload, "start_line").unwrap_or(1);
                let max_lines = extract_json_usize(json_payload, "max_lines").unwrap_or(60);
                return match ntfs::read_text_file(trimmed, start_line, max_lines, 2400) {
                    Ok(text) => {
                        let lines = text.lines().count();
                        ToolOutcome::plain(
                            resolved,
                            format!("[tool read_file({}, L{}) -> {} NTFS lines]", trimmed, start_line, lines),
                            text,
                        )
                    }
                    Err(e) => ToolOutcome::plain(
                        resolved,
                        format!("[tool read_file({}) -> error: {}]", trimmed, e),
                        format!("error: {}", e),
                    ),
                };
            }
            let norm = if trimmed.starts_with('/') || trimmed.starts_with("vol") {
                String::from(trimmed)
            } else {
                format!("/{}", trimmed)
            };
            let start_line = extract_json_usize(json_payload, "start_line").unwrap_or(1);
            let max_lines = extract_json_usize(json_payload, "max_lines").unwrap_or(60);
            match ext4::read_text_file(&norm, start_line, max_lines, 2400) {
                Ok(text) => {
                    let lines = text.lines().count();
                    ToolOutcome::plain(
                        resolved,
                        format!("[tool read_file({}, L{}) -> {} lines]", norm, start_line, lines),
                        text,
                    )
                }
                Err(e) => ToolOutcome::plain(
                    resolved,
                    format!("[tool read_file({}) -> error: {}]", norm, e),
                    format!("error: {}", e),
                ),
            }
        }
        "write_file" => {
            let path = extract_json_str(json_payload, "path")
                .or_else(|| extract_json_str(json_payload, "file"))
                .unwrap_or_default();
            let content = extract_json_str(json_payload, "content").unwrap_or_default();
            match cranscript::ram_write(&path, &content) {
                Ok(n) => ToolOutcome::plain(
                    resolved,
                    format!("[tool write_file({}) -> {} B written]", path, n),
                    format!("wrote {} bytes to /ram workspace ('{}')", n, path),
                ),
                Err(e) => ToolOutcome::plain(
                    resolved,
                    format!("[tool write_file({}) -> error: {}]", path, e),
                    format!("error: {}", e),
                ),
            }
        }
        "run_script" => {
            let arg = extract_json_str(json_payload, "arg");
            let code = if let Some(c) = extract_json_str(json_payload, "code")
                && !c.trim().is_empty()
            {
                c
            } else if let Some(p) = extract_json_str(json_payload, "path") {
                match cranscript::ram_read(&p) {
                    Some(c) => c,
                    None => {
                        return ToolOutcome::plain(
                            resolved,
                            format!("[tool run_script({}) -> not found]", p),
                            format!("error: script '{}' not found in /ram", p),
                        );
                    }
                }
            } else {
                return ToolOutcome::plain(
                    resolved,
                    String::from("[tool run_script -> missing code or path]"),
                    String::from("error: pass 'code' or '/ram/...' 'path'"),
                );
            };
            format_script_result("run_script", cranscript::run_script(&code, arg.as_deref()))
        }
        "exec_sandbox" => {
            let code = extract_json_str(json_payload, "code")
                .or_else(|| extract_json_str(json_payload, "asm"))
                .unwrap_or_default();
            let a0 = extract_json_u64(json_payload, "a0").unwrap_or(0);
            let a1 = extract_json_u64(json_payload, "a1").unwrap_or(0);
            let a2 = extract_json_u64(json_payload, "a2").unwrap_or(0);
            let a3 = extract_json_u64(json_payload, "a3").unwrap_or(0);
            let timeout_ms =
                extract_json_u64(json_payload, "timeout_ms").unwrap_or(sandbox::DEFAULT_TIMEOUT_MS);
            let res = sandbox::exec_x86_ring3(&code, a0, a1, a2, a3, timeout_ms);
            let json = sandbox::format_result_json(&res);
            match res {
                Ok(r) => ToolOutcome::plain(
                    resolved,
                    format!(
                        "[tool exec_sandbox(Ring-3) -> RAX={} ({:#x}) in {}ns ({}B)]",
                        r.rax, r.rax, r.elapsed_ns, r.code_bytes
                    ),
                    json,
                ),
                Err(sandbox::SandboxError::Fault(f)) => ToolOutcome::plain(
                    resolved,
                    format!(
                        "[tool exec_sandbox(Ring-3) -> TRAPPED {} offset={:?} CR2={:#x}]",
                        f.fault.vector_name(),
                        f.code_offset,
                        f.fault.cr2
                    ),
                    json,
                ),
                Err(sandbox::SandboxError::Assemble(e)) => ToolOutcome::plain(
                    resolved,
                    format!("[tool exec_sandbox -> asm error: {}]", e),
                    json,
                ),
                Err(sandbox::SandboxError::NotReady(e)) => ToolOutcome::plain(
                    resolved,
                    format!("[tool exec_sandbox -> {}]", e),
                    json,
                ),
            }
        }
        "exec_x86" => {
            let code = extract_json_str(json_payload, "code")
                .or_else(|| extract_json_str(json_payload, "asm"))
                .unwrap_or_default();
            let a0 = extract_json_u64(json_payload, "a0").unwrap_or(0);
            let a1 = extract_json_u64(json_payload, "a1").unwrap_or(0);
            let a2 = extract_json_u64(json_payload, "a2").unwrap_or(0);
            let a3 = extract_json_u64(json_payload, "a3").unwrap_or(0);
            match ring0::exec_x86(&code, a0, a1, a2, a3) {
                Ok((rax, ns, len)) => ToolOutcome::plain(
                    resolved,
                    format!(
                        "[tool exec_x86 -> RAX={} ({:#x}) in {}ns ({}B)]",
                        rax, rax, ns, len
                    ),
                    format!(
                        "ok: rax={} ({:#018x}); elapsed_ns={}; code_bytes={}",
                        rax, rax, ns, len
                    ),
                ),
                Err(e) => ToolOutcome::plain(
                    resolved,
                    format!("[tool exec_x86 -> {}]", e),
                    format!("error: {}", e),
                ),
            }
        }
        "register_tool" => {
            let name = extract_json_str(json_payload, "name").unwrap_or_default();
            let desc = extract_json_str(json_payload, "description").unwrap_or_default();
            let script = extract_json_str(json_payload, "script")
                .or_else(|| extract_json_str(json_payload, "code"))
                .unwrap_or_default();
            match cranscript::register_custom_tool(&name, &desc, &script) {
                Ok(()) => ToolOutcome::plain(
                    resolved,
                    format!("[tool register_tool('{}') -> active]", name),
                    format!(
                        "registered custom CranScript tool '{}' (active immediately; total custom tools={})",
                        name,
                        cranscript::custom_tools().len()
                    ),
                ),
                Err(e) => ToolOutcome::plain(
                    resolved,
                    format!("[tool register_tool -> error: {}]", e),
                    format!("error: {}", e),
                ),
            }
        }
        "os_tune" => {
            let mut changes: Vec<String> = Vec::new();
            let mut out = ToolOutcome::plain(resolved, String::new(), String::new());
            if let Some(m) = extract_json_str(json_payload, "power_mode") {
                if let Some(prof) = PowerProfile::from_str_name(&m) {
                    power::set_profile(prof);
                    out.power_changed = true;
                    changes.push(format!("power_mode={}", prof.label()));
                }
            }
            if let Some(t) = extract_json_usize(json_payload, "temp_target") {
                let applied = power::set_temp_target(t.min(255) as u8);
                out.power_changed = true;
                changes.push(format!("temp_target={}C", applied));
            }
            let fan_cpu = extract_json_usize(json_payload, "fan_cpu").map(|v| v.min(255) as u8);
            let fan_gpu = extract_json_usize(json_payload, "fan_gpu").map(|v| v.min(255) as u8);
            if fan_cpu.is_some() || fan_gpu.is_some() {
                power::set_manual_fan_override(fan_cpu, fan_gpu);
                out.power_changed = true;
                changes.push(format!("fan_override=cpu:{:?}/gpu:{:?}", fan_cpu, fan_gpu));
            }
            if let Some(c) = extract_json_usize(json_payload, "prefill_cores") {
                let clamped = c.clamp(1, smp::physical_cores().max(1));
                out.prefill_cores_changed = Some(clamped);
                changes.push(format!("prefill_cores={}", clamped));
            }
            if let Some(c) = extract_json_usize(json_payload, "decode_cores") {
                let clamped = c.clamp(1, smp::physical_cores().max(1));
                out.decode_cores_changed = Some(clamped);
                changes.push(format!("decode_cores={}", clamped));
            }
            if let Some(l) = extract_json_str(json_payload, "loopcd")
                && ctx.is_looped
            {
                let parsed = if l.eq_ignore_ascii_case("off") {
                    Some(LoopCdMode::Off)
                } else if l.eq_ignore_ascii_case("hidden") {
                    Some(LoopCdMode::hidden_default())
                } else if l.eq_ignore_ascii_case("adaptive") || l.eq_ignore_ascii_case("logits") {
                    Some(LoopCdMode::logits_adaptive_default())
                } else {
                    None
                };
                if let Some(m) = parsed {
                    out.loopcd_changed = Some(m);
                    changes.push(format!("loopcd={}", m.label()));
                }
            }
            if let Some(col) = extract_json_str(json_payload, "accent_color")
                && let Some(rgb) = parse_accent_color(&col)
            {
                out.accent_rgb_changed = Some(rgb);
                changes.push(format!("accent=#{:02X}{:02X}{:02X}", rgb.0, rgb.1, rgb.2));
            }
            if let Some(mt) = extract_json_usize(json_payload, "max_tokens") {
                let clamped = mt.clamp(64, 2048);
                out.max_tokens_changed = Some(clamped);
                changes.push(format!("max_tokens={}", clamped));
            }
            if out.power_changed {
                power::tick(true);
            }
            if changes.is_empty() {
                out.display_line = String::from("[tool os_tune -> no recognized parameters]");
                out.result_text = String::from("error: no valid os_tune parameters supplied");
            } else {
                let joined = changes.join(", ");
                out.display_line = format!("[tool os_tune -> {}]", joined);
                out.result_text = format!("applied live OS changes: {}", joined);
            }
            out
        }
        "open_demo" => {
            let tab = extract_json_str(json_payload, "tab").filter(|s| !s.is_empty());
            let want_gpu = extract_json_bool(json_payload, "gpu").unwrap_or(true);
            #[cfg(feature = "desktop-demo")]
            {
                let label = tab.as_deref().unwrap_or("counter");
                let gpu_free = crate::nvgpu_exec::is_compute_ready()
                    && crate::vram_arbiter::mode() == crate::vram_arbiter::VramPoolMode::DesktopOnly;
                let use_gpu = want_gpu && gpu_free;
                let note = if want_gpu && !gpu_free && crate::nvgpu_exec::is_compute_ready() {
                    " (CPU renderer because active LLM holds VRAM; unload model for RTX GPU shaders)"
                } else if use_gpu {
                    " (RTX 2070 wgpu::custom 0xC597)"
                } else {
                    " (CPU PixelsRenderer)"
                };
                let mut out = ToolOutcome::plain(
                    resolved,
                    format!("[tool open_demo({}) -> queued{}]", label, note),
                    format!(
                        "Queued fullscreen Cranpose desktop-demo tab '{}'{} (press Esc or Shift+F10 to return).",
                        label, note
                    ),
                );
                out.open_demo = Some((tab, use_gpu));
                out
            }
            #[cfg(not(feature = "desktop-demo"))]
            {
                let _ = (tab, want_gpu);
                ToolOutcome::plain(
                    resolved,
                    String::from("[tool open_demo -> unavailable]"),
                    String::from("This EFI was built without desktop-demo,wgpu-custom features."),
                )
            }
        }
        "run_linux_vm" => {
            let preset = extract_json_str(json_payload, "preset")
                .unwrap_or_else(|| String::from("wayland"));
            let gpu_pt = extract_json_bool(json_payload, "gpu_passthrough").unwrap_or(false);
            if gpu_pt && crate::nvgpu_llm::is_active() {
                return ToolOutcome::plain(
                    resolved,
                    String::from("[tool run_linux_vm -> blocked (LLM active on GPU)]"),
                    String::from(
                        "Cannot pass the RTX GPU through while a model is loaded in VRAM. Call with gpu_passthrough=false or unload the model first.",
                    ),
                );
            }
            let (def_initrd, def_blk, def_mem, def_exits, def_cmd) = match preset.as_str() {
                "builder" => (
                    Some("/EFI/cranos/CRANOSBL.CPO"),
                    Some("vol0:/cranos/slotb_builder.img"),
                    768usize,
                    4_000_000u32,
                    Some("console=ttyS0 earlycon=uart,io,0x3f8 quiet panic=-1 printk.devkmsg=on"),
                ),
                "custom" => (None, None, 256usize, 200_000u32, None),
                _ => (
                    Some("/EFI/cranos/CRANOSWL.CPO"),
                    None,
                    256usize,
                    200_000u32,
                    Some("console=ttyS0 quiet panic=-1"),
                ),
            };
            let kernel = extract_json_str(json_payload, "kernel")
                .unwrap_or_else(|| String::from("vol0:/boot/vmlinuz-linux-lts"));
            let initrd = extract_json_str(json_payload, "initrd")
                .or_else(|| def_initrd.map(String::from));
            let blk = extract_json_str(json_payload, "blk").or_else(|| def_blk.map(String::from));
            let cmdline = extract_json_str(json_payload, "cmdline")
                .or_else(|| def_cmd.map(String::from));
            let mem_mib = extract_json_usize(json_payload, "mem_mib")
                .unwrap_or(def_mem)
                .clamp(64, 2048);
            let max_exits = (extract_json_usize(json_payload, "max_exits").unwrap_or(def_exits as usize) as u32)
                .clamp(1_000, 4_000_000);
            match crate::svm::boot_linux_bzimage_from_ext4(
                &kernel,
                initrd.as_deref(),
                blk.as_deref(),
                mem_mib,
                max_exits,
                cmdline.as_deref(),
                gpu_pt,
            ) {
                Ok(json_res) => {
                    let trimmed: String = json_res.chars().take(1800).collect();
                    ToolOutcome::plain(
                        resolved,
                        format!("[tool run_linux_vm({}) -> ok]", preset),
                        trimmed,
                    )
                }
                Err(err) => ToolOutcome::plain(
                    resolved,
                    format!("[tool run_linux_vm({}) -> error]", preset),
                    format!("error: {}", err),
                ),
            }
        }
        other => {
            if let Some(ct) = cranscript::find_custom_tool(other) {
                let arg = extract_json_str(json_payload, "arg")
                    .unwrap_or_else(|| String::from(json_payload));
                return format_script_result(&ct.name, cranscript::run_script(&ct.script, Some(&arg)));
            }
            ToolOutcome::plain(
                resolved.clone(),
                format!("[tool {} -> unknown tool]", resolved),
                format!("error: unknown tool '{}'", resolved),
            )
        }
    }
}
