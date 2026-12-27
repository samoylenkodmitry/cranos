#![allow(clippy::too_many_arguments)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::app_model::sanitize_id;
use cranos_runtime::kernel_lib_spine_hotpath::{
    AppInstallCancelParseError, JsonText, format_app_install_cancel_ok_json,
    format_apply_display_toast, format_audio_toast, format_bare_json_error, format_clipboard_sent,
    format_demo_mode_err_json, format_demo_mode_ok_json, format_dims_x,
    format_display_set_mode_ok_json, format_editor_ai_prompt, format_json_debug_error,
    format_pcap_headers, format_prefix_u64, format_ram_target, format_saved_ram_toast,
    format_triage_llm_prompt, format_u64_wrapped, join_parts, join2, join3,
    parse_app_install_cancel_json, parse_display_set_mode_json, parse_vm_snapshot_capture_json,
    parse_vm_snapshot_restore_json, parse_vm_uefi_boot_json, parse_vr_launch_game_json,
    sanitize_hk_app_id, take_chars_byte_end, write_app_install_cancel_ok_json_into,
    write_apply_display_toast_into, write_asm_output_into, write_audio_toast_into,
    write_bare_json_error_into, write_clipboard_sent_into, write_demo_mode_err_json_into,
    write_demo_mode_ok_json_into, write_dims_x_into, write_display_set_mode_ok_json_into,
    write_join2_into, write_json_debug_error_into, write_parts_into, write_pcap_headers_into,
    write_prefix_u64_into, write_ram_target_into, write_saved_default_status_into,
    write_saved_ram_toast_into, write_script_output_into, write_u64_wrapped_into,
};
use cranos_runtime::openai_sse::push_json_escape_loose;
use cranos_runtime::system_config::DisplayLayout;

struct CountingAllocator;

std::thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static REALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.try_with(Cell::get).unwrap_or(false) {
            let _ = ALLOC_CALLS.try_with(|c| c.set(c.get() + 1));
            let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING.try_with(Cell::get).unwrap_or(false) {
            let _ = REALLOC_CALLS.try_with(|c| c.set(c.get() + 1));
            let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + new_size));
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOC: CountingAllocator = CountingAllocator;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (usize, usize, usize, R) {
    // Pre-initialize TLS cells before enabling measurement so lazy TLS init never skews counts.
    ALLOC_CALLS.with(|c| c.set(0));
    REALLOC_CALLS.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    COUNTING.with(|c| c.set(true));
    let out = f();
    COUNTING.with(|c| c.set(false));
    let allocs = ALLOC_CALLS.with(Cell::get);
    let reallocs = REALLOC_CALLS.with(Cell::get);
    let bytes = ALLOC_BYTES.with(Cell::get);
    (allocs, reallocs, bytes, out)
}

#[derive(Clone, Debug, PartialEq)]
enum RefJson {
    Null,
    Bool(bool),
    PosInt(u64),
    NegInt(i64),
    Float(f64),
    Str(String),
    Array(Vec<RefJson>),
    Object(BTreeMap<String, RefJson>),
}

impl RefJson {
    fn get(&self, key: &str) -> Option<&RefJson> {
        match self {
            Self::Object(map) => map.get(key),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match self {
            Self::PosInt(v) => Some(*v),
            _ => None,
        }
    }
}

fn parse_ref_json(src: &str) -> Result<RefJson, ()> {
    struct P<'a> {
        b: &'a [u8],
        pos: usize,
    }
    impl<'a> P<'a> {
        fn ws(&mut self) {
            while let Some(&c) = self.b.get(self.pos) {
                if matches!(c, b' ' | b'\n' | b'\r' | b'\t') {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }
        fn hex4(&mut self) -> Result<u16, ()> {
            let s = core::str::from_utf8(self.b.get(self.pos..self.pos + 4).ok_or(())?)
                .map_err(|_| ())?;
            self.pos += 4;
            u16::from_str_radix(s, 16).map_err(|_| ())
        }
        fn str(&mut self) -> Result<String, ()> {
            if self.b.get(self.pos) != Some(&b'"') {
                return Err(());
            }
            self.pos += 1;
            let mut out = String::new();
            while let Some(&c) = self.b.get(self.pos) {
                if c == b'"' {
                    self.pos += 1;
                    return Ok(out);
                }
                if c < 0x20 {
                    return Err(());
                }
                if c == b'\\' {
                    self.pos += 1;
                    let esc = *self.b.get(self.pos).ok_or(())?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hi = self.hex4()?;
                            if (0xD800..=0xDBFF).contains(&hi) {
                                if self.b.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                    return Err(());
                                }
                                self.pos += 2;
                                let lo = self.hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&lo) {
                                    return Err(());
                                }
                                let cp = 0x10000
                                    + ((u32::from(hi) - 0xD800) << 10)
                                    + (u32::from(lo) - 0xDC00);
                                out.push(char::from_u32(cp).ok_or(())?);
                            } else if (0xDC00..=0xDFFF).contains(&hi) {
                                return Err(());
                            } else {
                                out.push(char::from_u32(u32::from(hi)).ok_or(())?);
                            }
                        }
                        _ => return Err(()),
                    }
                } else {
                    let s = core::str::from_utf8(&self.b[self.pos..]).map_err(|_| ())?;
                    let ch = s.chars().next().ok_or(())?;
                    out.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
            Err(())
        }
        fn lit(&mut self, s: &[u8]) -> Result<(), ()> {
            if self.b.get(self.pos..self.pos + s.len()) == Some(s) {
                self.pos += s.len();
                Ok(())
            } else {
                Err(())
            }
        }
        fn num(&mut self) -> Result<RefJson, ()> {
            let start = self.pos;
            if self.b.get(self.pos) == Some(&b'-') {
                self.pos += 1;
            }
            match self.b.get(self.pos) {
                Some(&b'0') => self.pos += 1,
                Some(&(b'1'..=b'9')) => {
                    self.pos += 1;
                    while matches!(self.b.get(self.pos), Some(&(b'0'..=b'9'))) {
                        self.pos += 1;
                    }
                }
                _ => return Err(()),
            }
            let mut float = false;
            if self.b.get(self.pos) == Some(&b'.') {
                float = true;
                self.pos += 1;
                if !matches!(self.b.get(self.pos), Some(&(b'0'..=b'9'))) {
                    return Err(());
                }
                while matches!(self.b.get(self.pos), Some(&(b'0'..=b'9'))) {
                    self.pos += 1;
                }
            }
            if matches!(self.b.get(self.pos), Some(&(b'e' | b'E'))) {
                float = true;
                self.pos += 1;
                if matches!(self.b.get(self.pos), Some(&(b'+' | b'-'))) {
                    self.pos += 1;
                }
                if !matches!(self.b.get(self.pos), Some(&(b'0'..=b'9'))) {
                    return Err(());
                }
                while matches!(self.b.get(self.pos), Some(&(b'0'..=b'9'))) {
                    self.pos += 1;
                }
            }
            let raw = core::str::from_utf8(&self.b[start..self.pos]).map_err(|_| ())?;
            if float {
                Ok(RefJson::Float(raw.parse::<f64>().unwrap_or(0.0)))
            } else if raw.starts_with('-') {
                if raw == "-0" {
                    Ok(RefJson::Float(-0.0))
                } else if let Ok(v) = raw.parse::<i64>() {
                    Ok(RefJson::NegInt(v))
                } else {
                    Ok(RefJson::Float(raw.parse::<f64>().unwrap_or(0.0)))
                }
            } else if let Ok(v) = raw.parse::<u64>() {
                Ok(RefJson::PosInt(v))
            } else {
                Ok(RefJson::Float(raw.parse::<f64>().unwrap_or(0.0)))
            }
        }
        fn val(&mut self, depth: usize) -> Result<RefJson, ()> {
            if depth > 32 {
                return Err(());
            }
            self.ws();
            match self.b.get(self.pos) {
                Some(&b'"') => self.str().map(RefJson::Str),
                Some(&b't') => self.lit(b"true").map(|()| RefJson::Bool(true)),
                Some(&b'f') => self.lit(b"false").map(|()| RefJson::Bool(false)),
                Some(&b'n') => self.lit(b"null").map(|()| RefJson::Null),
                Some(&(b'-' | b'0'..=b'9')) => self.num(),
                Some(&b'[') => {
                    self.pos += 1;
                    self.ws();
                    let mut items = Vec::new();
                    if self.b.get(self.pos) == Some(&b']') {
                        self.pos += 1;
                        return Ok(RefJson::Array(items));
                    }
                    loop {
                        items.push(self.val(depth + 1)?);
                        self.ws();
                        if self.b.get(self.pos) == Some(&b']') {
                            self.pos += 1;
                            return Ok(RefJson::Array(items));
                        }
                        if self.b.get(self.pos) != Some(&b',') {
                            return Err(());
                        }
                        self.pos += 1;
                    }
                }
                Some(&b'{') => {
                    self.pos += 1;
                    self.ws();
                    let mut map = BTreeMap::new();
                    if self.b.get(self.pos) == Some(&b'}') {
                        self.pos += 1;
                        return Ok(RefJson::Object(map));
                    }
                    loop {
                        self.ws();
                        let k = self.str()?;
                        self.ws();
                        if self.b.get(self.pos) != Some(&b':') {
                            return Err(());
                        }
                        self.pos += 1;
                        let v = self.val(depth + 1)?;
                        map.insert(k, v);
                        self.ws();
                        if self.b.get(self.pos) == Some(&b'}') {
                            self.pos += 1;
                            return Ok(RefJson::Object(map));
                        }
                        if self.b.get(self.pos) != Some(&b',') {
                            return Err(());
                        }
                        self.pos += 1;
                    }
                }
                _ => Err(()),
            }
        }
    }
    let mut p = P {
        b: src.as_bytes(),
        pos: 0,
    };
    let out = p.val(0)?;
    p.ws();
    if p.pos != p.b.len() {
        return Err(());
    }
    Ok(out)
}

fn ref_json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    push_json_escape_loose(&mut out, s);
    out
}

#[derive(Debug, PartialEq, Eq)]
struct OwnedCapture {
    name: String,
    kernel: Option<String>,
    initrd: Option<String>,
    blk_ro: Option<String>,
    mem_mib: usize,
    timeout_ms: u64,
}

fn ref_vm_snapshot_capture(payload: &str) -> OwnedCapture {
    let asked = parse_ref_json(payload).unwrap_or(RefJson::Null);
    OwnedCapture {
        name: String::from(
            asked
                .get("name")
                .and_then(RefJson::as_str)
                .filter(|n| !n.is_empty())
                .unwrap_or("linux-snap"),
        ),
        kernel: asked
            .get("kernel")
            .and_then(RefJson::as_str)
            .map(String::from),
        initrd: asked
            .get("initrd")
            .and_then(RefJson::as_str)
            .map(String::from),
        blk_ro: asked
            .get("blk_ro")
            .and_then(RefJson::as_str)
            .map(String::from),
        mem_mib: asked
            .get("mem_mib")
            .and_then(RefJson::as_u64)
            .unwrap_or(256) as usize,
        timeout_ms: asked
            .get("timeout_ms")
            .and_then(RefJson::as_u64)
            .unwrap_or(60_000),
    }
}

#[derive(Debug, PartialEq, Eq)]
struct OwnedRestore {
    name: String,
    open_url: String,
    open_file: String,
    blk_ro: Option<String>,
    disk_roundtrip: bool,
    timeout_ms: u64,
}

fn ref_vm_snapshot_restore(payload: &str) -> OwnedRestore {
    let asked = parse_ref_json(payload).unwrap_or(RefJson::Null);
    OwnedRestore {
        name: String::from(
            asked
                .get("name")
                .and_then(RefJson::as_str)
                .filter(|n| !n.is_empty())
                .unwrap_or("linux-snap"),
        ),
        open_url: String::from(
            asked
                .get("open_url")
                .and_then(RefJson::as_str)
                .unwrap_or(""),
        ),
        open_file: String::from(
            asked
                .get("open_file")
                .and_then(RefJson::as_str)
                .unwrap_or(""),
        ),
        blk_ro: asked
            .get("blk_ro")
            .and_then(RefJson::as_str)
            .map(String::from),
        disk_roundtrip: asked
            .get("disk_roundtrip")
            .and_then(RefJson::as_bool)
            .unwrap_or(false),
        timeout_ms: asked
            .get("timeout_ms")
            .and_then(RefJson::as_u64)
            .unwrap_or(30_000),
    }
}

#[derive(Debug, PartialEq, Eq)]
struct OwnedUefiBoot {
    firmware: Option<String>,
    disk: Option<String>,
    mem_mib: usize,
    max_ms: u64,
    open_window: bool,
    title: Option<String>,
    agent_mode: bool,
    container: bool,
    network: Option<String>,
    processors: Option<usize>,
}

fn ref_vm_uefi_boot(payload: &str) -> OwnedUefiBoot {
    let parsed = parse_ref_json(payload).ok();
    OwnedUefiBoot {
        firmware: parsed
            .as_ref()
            .and_then(|v| v.get("firmware").and_then(RefJson::as_str))
            .map(String::from),
        disk: parsed
            .as_ref()
            .and_then(|v| v.get("disk").and_then(RefJson::as_str))
            .map(String::from),
        mem_mib: parsed
            .as_ref()
            .and_then(|v| v.get("mem_mib").and_then(RefJson::as_u64))
            .unwrap_or(1024) as usize,
        max_ms: parsed
            .as_ref()
            .and_then(|v| v.get("max_ms").and_then(RefJson::as_u64))
            .unwrap_or(15_000),
        open_window: parsed
            .as_ref()
            .and_then(|v| v.get("window").and_then(RefJson::as_bool))
            .unwrap_or(true),
        title: parsed
            .as_ref()
            .and_then(|v| v.get("title").and_then(RefJson::as_str))
            .map(String::from),
        agent_mode: parsed
            .as_ref()
            .and_then(|v| v.get("agent").and_then(RefJson::as_bool))
            .unwrap_or(false),
        container: parsed
            .as_ref()
            .and_then(|v| v.get("container").and_then(RefJson::as_bool))
            .unwrap_or(false),
        network: parsed
            .as_ref()
            .and_then(|v| v.get("network").and_then(RefJson::as_str))
            .map(String::from),
        processors: parsed
            .as_ref()
            .and_then(|v| v.get("processors").and_then(RefJson::as_u64))
            .map(|c| c as usize),
    }
}

fn ref_app_install_cancel(payload: &str) -> Result<u64, String> {
    let val = parse_ref_json(payload).map_err(|()| String::from("invalid JSON"))?;
    match val.get("job_id") {
        Some(n @ (RefJson::PosInt(_) | RefJson::NegInt(_) | RefJson::Float(_))) => n
            .as_u64()
            .filter(|&id| id != 0)
            .ok_or_else(|| String::from("invalid job_id: expected non-zero u64")),
        Some(RefJson::Str(s)) => cranos_runtime::installer::parse_job_id_str(s),
        _ => Err(String::from("missing or invalid required job_id")),
    }
}

#[derive(Debug, PartialEq, Eq)]
struct OwnedDisplaySetMode {
    name: String,
    enabled: bool,
    width: u32,
    height: u32,
    millihz: u32,
    layout: DisplayLayout,
}

fn ref_display_set_mode(payload: &str) -> Result<OwnedDisplaySetMode, &'static str> {
    let val = parse_ref_json(payload).map_err(|()| "invalid JSON")?;
    let name = val
        .get("name")
        .and_then(RefJson::as_str)
        .ok_or("missing display name")?;
    let enabled = val
        .get("enabled")
        .and_then(RefJson::as_bool)
        .unwrap_or(true);
    let width = val.get("width").and_then(RefJson::as_u64).unwrap_or(0) as u32;
    let height = val.get("height").and_then(RefJson::as_u64).unwrap_or(0) as u32;
    let millihz = val
        .get("millihz")
        .and_then(RefJson::as_u64)
        .unwrap_or(60000) as u32;
    let layout = val
        .get("layout")
        .and_then(RefJson::as_str)
        .and_then(DisplayLayout::parse)
        .unwrap_or(if enabled {
            DisplayLayout::Mirror
        } else {
            DisplayLayout::Off
        });
    Ok(OwnedDisplaySetMode {
        name: String::from(name),
        enabled,
        width,
        height,
        millihz,
        layout,
    })
}

fn ref_vr_launch(payload: &str) -> Result<(String, bool), &'static str> {
    let val = parse_ref_json(payload).map_err(|()| "invalid JSON")?;
    let app_id = val
        .get("app_id")
        .and_then(RefJson::as_str)
        .ok_or("missing app_id")?;
    let eye_per_pass = val
        .get("eye_per_pass")
        .and_then(RefJson::as_bool)
        .unwrap_or(false);
    Ok((String::from(app_id), eye_per_pass))
}

#[test]
fn alloc_counter_canary() {
    let (allocs, _reallocs, bytes, v) = measure_allocs(|| vec![0u8; 2048]);
    assert!(allocs >= 1);
    assert!(bytes >= 2048);
    assert_eq!(v.len(), 2048);
}

#[test]
fn bit_exact_json_parsers_match_reference_dom() {
    let capture_cases = [
        "{}",
        "{\"name\":\"desktop-a\",\"kernel\":\"/esp/bzImage\",\"initrd\":\"/esp/initrd\",\"blk_ro\":\"/esp/disk.img\",\"mem_mib\":512,\"timeout_ms\":45000}",
        "{\"name\":\"\",\"kernel\":123,\"mem_mib\":0,\"timeout_ms\":18446744073709551615}",
        "{\"name\":\"snap\\\"q\\nline\",\"blk_ro\":\"\\u002fesp\\u002fa\\uD83D\\uDE00\",\"mem_mib\":1.5,\"timeout_ms\":-0}",
        "{\"name\":\"first\",\"name\":\"second\",\"mem_mib\":128,\"mem_mib\":\"bad\"}",
        "{\"unknown\":[1,true,null,{\"nested\":\"ok\"}],\"\\u006eame\":\"escaped-key\",\"mem_mib\":1024}",
        "{\"name\":\"oversized-escaped-name-0123456789abcdefghijklmnopqrstuvwxyz\\n0123456789abcdefghijklmnopqrstuvwxyz\"}",
        "[1,2,3]",
        "null",
        "123",
        "{\"bad",
        "{\"name\":\"a\"} trailing",
        "",
    ];
    for &raw in &capture_cases {
        let got = parse_vm_snapshot_capture_json(raw);
        let got_owned = OwnedCapture {
            name: got.name.into_string(),
            kernel: got.kernel.map(JsonText::into_string),
            initrd: got.initrd.map(JsonText::into_string),
            blk_ro: got.blk_ro.map(JsonText::into_string),
            mem_mib: got.mem_mib,
            timeout_ms: got.timeout_ms,
        };
        assert_eq!(
            got_owned,
            ref_vm_snapshot_capture(raw),
            "capture raw={raw:?}"
        );
    }

    let restore_cases = [
        "{}",
        "{\"name\":\"win11\",\"open_url\":\"https://example.com\",\"open_file\":\"/home/a.txt\",\"blk_ro\":\"/disk.ro\",\"disk_roundtrip\":true,\"timeout_ms\":9000}",
        "{\"name\":\"\",\"open_url\":null,\"open_file\":false,\"disk_roundtrip\":1,\"timeout_ms\":1e3}",
        "{\"name\":\"\\u0061\",\"disk_roundtrip\":false,\"disk_roundtrip\":true,\"unknown\":{\"x\":1}}",
        "[]",
        "{bad}",
    ];
    for &raw in &restore_cases {
        let got = parse_vm_snapshot_restore_json(raw);
        let got_owned = OwnedRestore {
            name: got.name.into_string(),
            open_url: got.open_url.into_string(),
            open_file: got.open_file.into_string(),
            blk_ro: got.blk_ro.map(JsonText::into_string),
            disk_roundtrip: got.disk_roundtrip,
            timeout_ms: got.timeout_ms,
        };
        assert_eq!(
            got_owned,
            ref_vm_snapshot_restore(raw),
            "restore raw={raw:?}"
        );
    }

    let uefi_cases = [
        "{}",
        "{\"firmware\":\"/esp/OVMF.fd\",\"disk\":\"/esp/win.qcow2\",\"mem_mib\":4096,\"max_ms\":25000,\"window\":false,\"title\":\"Win11\",\"agent\":true,\"container\":true,\"network\":\"agent\",\"processors\":4}",
        "{\"window\":\"yes\",\"agent\":null,\"network\":42,\"processors\":0}",
        "{\"network\":\"full\",\"network\":\"none\",\"network\":\"bogus\"}",
        "{\"processors\":18446744073709551616,\"mem_mib\":-1}",
        "true",
        "{\"firmware\":\"bad\\x\"}",
    ];
    for &raw in &uefi_cases {
        let got = parse_vm_uefi_boot_json(raw);
        let got_owned = OwnedUefiBoot {
            firmware: got.firmware.map(JsonText::into_string),
            disk: got.disk.map(JsonText::into_string),
            mem_mib: got.mem_mib,
            max_ms: got.max_ms,
            open_window: got.open_window,
            title: got.title.map(JsonText::into_string),
            agent_mode: got.agent_mode,
            container: got.container,
            network: got.network.map(JsonText::into_string),
            processors: got.processors,
        };
        assert_eq!(got_owned, ref_vm_uefi_boot(raw), "uefi raw={raw:?}");
    }

    let cancel_cases = [
        "{\"job_id\":1}",
        "{\"job_id\":18446744073709551615}",
        "{\"job_id\":\"42\"}",
        "{\"job_id\":\"18446744073709551615\"}",
        "{\"job_id\":0}",
        "{\"job_id\":-1}",
        "{\"job_id\":-0}",
        "{\"job_id\":1.0}",
        "{\"job_id\":1e2}",
        "{\"job_id\":18446744073709551616}",
        "{\"job_id\":\"0\"}",
        "{\"job_id\":\"\"}",
        "{\"job_id\":\"18446744073709551616\"}",
        "{\"job_id\":\"abc\"}",
        "{\"job_id\":null}",
        "{\"job_id\":true}",
        "{\"job_id\":[]}",
        "{\"job_id\":{}}",
        "{\"job_id\":0,\"job_id\":\"9\"}",
        "{\"job_id\":9,\"job_id\":null}",
        "{\"other\":7}",
        "[]",
        "null",
        "",
        "{bad}",
        "{\"job_id\":1} extra",
    ];
    for &raw in &cancel_cases {
        let got = parse_app_install_cancel_json(raw).map_err(|e| String::from(e.message()));
        assert_eq!(got, ref_app_install_cancel(raw), "cancel raw={raw:?}");
    }

    let display_cases = [
        "{\"name\":\"eDP-1\"}",
        "{\"name\":\"HDMI-A-1\",\"enabled\":false}",
        "{\"name\":\"DP-2\",\"enabled\":true,\"width\":2560,\"height\":1440,\"millihz\":144000,\"layout\":\"extend_right\"}",
        "{\"name\":\"DP-3\",\"enabled\":false,\"layout\":\"extend_left\",\"width\":4294967298}",
        "{\"name\":\"\\u0044P\\u002d1\",\"layout\":123}",
        "{}",
        "{\"name\":42}",
        "[]",
        "{bad}",
    ];
    for &raw in &display_cases {
        let got = parse_display_set_mode_json(raw).map(|r| OwnedDisplaySetMode {
            name: r.name.into_string(),
            enabled: r.enabled,
            width: r.width,
            height: r.height,
            millihz: r.millihz,
            layout: r.layout,
        });
        assert_eq!(got, ref_display_set_mode(raw), "display raw={raw:?}");
    }

    let vr_cases = [
        "{\"app_id\":\"beat-saber\"}",
        "{\"app_id\":\"hl-alyx\",\"eye_per_pass\":true}",
        "{\"app_id\":\"a\\\"b\\n\",\"eye_per_pass\":\"yes\"}",
        "{\"app_id\":null}",
        "{}",
        "null",
        "{bad",
    ];
    for &raw in &vr_cases {
        let got = parse_vr_launch_game_json(raw).map(|r| (r.app_id.into_string(), r.eye_per_pass));
        assert_eq!(got, ref_vr_launch(raw), "vr raw={raw:?}");
    }
}

#[test]
fn bit_exact_formatters_and_helpers_match_baseline() {
    let mut reuse = String::new();

    for &count in &[0usize, 1, 42, 123_456] {
        let expected = format!(
            "Content-Disposition: attachment; filename=\"cranos.pcap\"\r\nX-Pcap-Packets: {}\r\n",
            count
        );
        assert_eq!(format_pcap_headers(count), expected);
        write_pcap_headers_into(&mut reuse, count);
        assert_eq!(reuse, expected);
    }

    for &e in &["", "no device", "dma\nfail"] {
        let expected = format!("{{\"error\":\"{}\"}}\n", e);
        assert_eq!(format_bare_json_error(e), expected);
        write_bare_json_error_into(&mut reuse, e);
        assert_eq!(reuse, expected);
    }

    for &err in &[
        "",
        "missing firmware",
        "quote \" and ' and \\ and \n and \u{0000} and é 🚀",
    ] {
        let expected = format!("{{\"ok\":false,\"error\":{:?}}}\n", err);
        assert_eq!(format_json_debug_error(err), expected);
        write_json_debug_error_into(&mut reuse, err);
        assert_eq!(reuse, expected);
    }

    for &(gpu, tab) in &[(true, "general"), (false, "default"), (true, "vr")] {
        let expected = format!(
            "{{\"ok\":true,\"active\":true,\"gpu\":{},\"tab\":\"{}\"}}\n",
            gpu, tab
        );
        assert_eq!(format_demo_mode_ok_json(gpu, tab), expected);
        write_demo_mode_ok_json_into(&mut reuse, gpu, tab);
        assert_eq!(reuse, expected);
    }

    for &err in &["plain error", "has \"quotes\" inside \"here\"", "\""] {
        let expected = format!("{{\"ok\":false,\"error\":\"{}\"}}\n", err.replace('"', "'"));
        assert_eq!(format_demo_mode_err_json(err), expected);
        write_demo_mode_err_json_into(&mut reuse, err);
        assert_eq!(reuse, expected);
    }

    for &(job_id, msg) in &[(1u64, "cancelled"), (99999, "line1\n\"line2\"\t\x07ok")] {
        let expected = format!(
            "{{\"ok\":true,\"job_id\":{job_id},\"job_id_str\":\"{job_id}\",\"message\":\"{}\"}}\n",
            ref_json_escape(msg)
        );
        assert_eq!(format_app_install_cancel_ok_json(job_id, msg), expected);
        write_app_install_cancel_ok_json_into(&mut reuse, job_id, msg);
        assert_eq!(reuse, expected);
    }

    for &(name, w, h, mhz, layout) in &[
        ("eDP-1", 1920u32, 1080u32, 60000u32, DisplayLayout::Mirror),
        ("HDMI-\"1\"", 3840, 2160, 144000, DisplayLayout::ExtendRight),
        ("DP-2", 0, 0, 0, DisplayLayout::Off),
    ] {
        let expected = format!(
            "{{\"ok\":true,\"queued\":true,\"name\":\"{}\",\"width\":{w},\"height\":{h},\"millihz\":{mhz},\"layout\":\"{}\"}}\n",
            ref_json_escape(name),
            layout.as_str()
        );
        assert_eq!(
            format_display_set_mode_ok_json(name, w, h, mhz, layout),
            expected
        );
        write_display_set_mode_ok_json_into(&mut reuse, name, w, h, mhz, layout);
        assert_eq!(reuse, expected);
    }

    assert_eq!(format_dims_x(3840, 2160), format!("{}x{}", 3840, 2160));
    write_dims_x_into(&mut reuse, 0, 768);
    assert_eq!(reuse, "0x768");

    assert_eq!(
        format_clipboard_sent(7, "Firefox"),
        format!("Clipboard #{} sent to {}", 7, "Firefox")
    );
    write_clipboard_sent_into(&mut reuse, 42, "Term");
    assert_eq!(reuse, "Clipboard #42 sent to Term");

    assert_eq!(
        format_audio_toast(75, "Headphones"),
        format!("Audio: {}% ({})", 75, "Headphones")
    );
    write_audio_toast_into(&mut reuse, 100, "Speakers");
    assert_eq!(reuse, "Audio: 100% (Speakers)");

    for &(name, enabled, w, h, mhz, layout, save_err) in &[
        ("eDP-1", true, 1920u32, 1080u32, 60000u32, "Mirror", None),
        (
            "HDMI-1",
            true,
            2560,
            1440,
            143999,
            "Extend Right",
            Some("disk full"),
        ),
        ("DP-1", false, 0, 0, 0, "Off", None),
        ("DP-1", false, 0, 0, 0, "Off", Some("read-only")),
    ] {
        let base = if enabled {
            format!(
                "Applying {name}: {w}x{h} @ {} Hz ({layout})",
                (mhz + 500) / 1000
            )
        } else {
            format!("Disabling {name}...")
        };
        let expected = if let Some(e) = save_err {
            format!("{base}. This choice was not saved: {e}")
        } else {
            base
        };
        assert_eq!(
            format_apply_display_toast(name, enabled, w, h, mhz, layout, save_err),
            expected
        );
        write_apply_display_toast_into(&mut reuse, name, enabled, w, h, mhz, layout, save_err);
        assert_eq!(reuse, expected);
    }

    write_saved_default_status_into(&mut reuse, "text/plain", "open");
    assert_eq!(reuse, "Saved default for text/plain (open)");

    assert_eq!(format_ram_target(""), "/ram/scratch.cs");
    assert_eq!(format_ram_target("demo.cs"), "/ram/demo.cs");
    write_ram_target_into(&mut reuse, "a.asm");
    assert_eq!(reuse, "/ram/a.asm");
    assert_eq!(
        format_saved_ram_toast("/ram/demo.cs"),
        "Saved demo.cs until the restart"
    );
    write_saved_ram_toast_into(&mut reuse, "/ram/scratch.cs");
    assert_eq!(reuse, "Saved scratch.cs until the restart");

    for &(rax, first_scratch, code_bytes, elapsed_ns) in &[
        (0u64, None, 12usize, 345u64),
        (42, Some((0usize, 99u64)), 64, 1024),
        (u64::MAX, Some((7, u64::MAX)), 256, u64::MAX),
    ] {
        let sc0 = first_scratch
            .map(|(i, v)| format!("scratch[{}]={}", i, v))
            .unwrap_or_else(|| format!("{} bytes code", code_bytes));
        let expected = format!("RAX = {} ({:#x})  |  {}\n{} ns", rax, rax, sc0, elapsed_ns);
        write_asm_output_into(&mut reuse, rax, first_scratch, code_bytes, elapsed_ns);
        assert_eq!(reuse, expected);
    }

    for &(output, ret, us) in &[
        ("", "42", 12u64),
        ("hello", "true", 33),
        ("hi\n", "ok", 999),
    ] {
        let mut expected = String::new();
        if !output.is_empty() {
            expected.push_str(output);
            if !expected.ends_with('\n') {
                expected.push('\n');
            }
        }
        expected.push_str(&format!("=> {} ({} us)", ret, us));
        write_script_output_into(&mut reuse, output, ret, us);
        assert_eq!(reuse, expected);
    }

    for &(fix_mode, err) in &[(true, "syntax error"), (true, ""), (false, "ignored")] {
        let expected = if fix_mode && !err.is_empty() {
            format!("Fix this error in `a.cs`:\n{err}\n\n```cranscript\nreturn 1;\n```")
        } else {
            String::from(
                "Briefly review and suggest one improvement for `a.cs`:\n\n```cranscript\nreturn 1;\n```",
            )
        };
        assert_eq!(
            format_editor_ai_prompt(fix_mode, "a.cs", "cranscript", "return 1;", err),
            expected
        );
    }

    let utf8_report = "αβγ🚀".repeat(900);
    let expected_excerpt: String = utf8_report.chars().take(2400).collect();
    let expected_triage = format!(
        "Diagnose this live bare-metal hardware triage report. Highlight any critical hardware faults, explain the likely root causes, and list concrete rescue steps:\n\n{}",
        expected_excerpt
    );
    assert_eq!(format_triage_llm_prompt(&utf8_report), expected_triage);
    assert_eq!(
        &utf8_report[..take_chars_byte_end(&utf8_report, 2400)],
        expected_excerpt
    );

    for app_id in [
        "",
        "firefox",
        "My App / 2.0",
        "app-with-utf8-é🚀-and-a-very-long-identifier-exceeding-sixty-four-bytes-total-length-xyz",
        "___A.B-C___",
    ] {
        assert_eq!(
            sanitize_hk_app_id(app_id),
            sanitize_id(&format!("hk_{app_id}")),
            "app_id={app_id:?}"
        );
    }

    assert_eq!(
        format_prefix_u64("chatcmpl-cranos-", 42),
        "chatcmpl-cranos-42"
    );
    write_prefix_u64_into(&mut reuse, "id-", 0);
    assert_eq!(reuse, "id-0");
    assert_eq!(
        format_u64_wrapped("Brightness ", 85, " %"),
        "Brightness 85 %"
    );
    write_u64_wrapped_into(&mut reuse, "Searched in ", 19, " us");
    assert_eq!(reuse, "Searched in 19 us");
    assert_eq!(join2("a", "b"), "ab");
    assert_eq!(join3("a", "b", "c"), "abc");
    assert_eq!(join_parts(&["x", "y", "z", "!"]), "xyz!");
    write_join2_into(&mut reuse, "Open error: ", "io");
    assert_eq!(reuse, "Open error: io");
    write_parts_into(&mut reuse, &["one", "-", "two"]);
    assert_eq!(reuse, "one-two");
}

#[test]
fn adversarial_probes_fail_closed_zero_panics() {
    let mut probes: Vec<String> = vec![
        String::new(),
        String::from(" "),
        String::from("null"),
        String::from("true"),
        String::from("false"),
        String::from("[]"),
        String::from("0"),
        String::from("-0"),
        String::from("-999999999999999999999999"),
        String::from("18446744073709551616"),
        String::from("{"),
        String::from("}"),
        String::from("{\"name\":\"a\",}"),
        String::from("{\"a\":[1,]}"),
        String::from("{1:2}"),
        String::from("{\"a\" 1}"),
        String::from("{\"name\":\"\\uD800\"}"),
        String::from("{\"name\":\"\\uDC00\"}"),
        String::from("{\"name\":\"\\uD800\\u0041\"}"),
        String::from("{\"name\":\"\\uD800\\uDBFF\"}"),
        String::from("{\"name\":\"\\x41\"}"),
        String::from("{\"name\":\"raw\x01ctrl\"}"),
        String::from("{\"name\":\"a\"} trailing"),
        String::from("{\"mem_mib\":01}"),
        String::from("{\"mem_mib\":1.}"),
        String::from("{\"mem_mib\":1e}"),
        String::from("{\"mem_mib\":1e+}"),
        String::from("{\"mem_mib\":.5}"),
        format!("{}\"a\":1{}", "[".repeat(70), "]".repeat(70)),
        format!("{}1{}", "[".repeat(70), "]".repeat(70)),
    ];

    let sample = "{\"name\":\"vm\",\"app_id\":\"vr\",\"job_id\":\"42\",\"width\":1920,\"mem_mib\":512,\"agent\":false,\"network\":\"agent\"}";
    for i in 0..sample.len() {
        probes.push(String::from(&sample[..i]));
        probes.push(String::from(&sample[i..]));
        let mut mutated = sample.as_bytes().to_vec();
        mutated[i] ^= 0x5A;
        probes.push(String::from_utf8_lossy(&mutated).into_owned());
    }
    for n in 0..240usize {
        probes.push(format!(
            "{{\"job_id\":{},\"name\":\"x{}\",\"app_id\":\"a{}\",\"width\":{}}}",
            if n % 3 == 0 {
                String::from("0")
            } else if n % 3 == 1 {
                format!("\"bad_{n}\"")
            } else {
                format!("-{n}")
            },
            "\\uD800".repeat(n % 2),
            n,
            n.saturating_mul(1_000_000_003),
        ));
    }
    while probes.len() < 750 {
        let i = probes.len();
        probes.push(format!("{{\"unknown_{i}\":\"val\\\\\\u0020\"}}"));
    }
    assert!(probes.len() >= 600);

    for p in &probes {
        let cap = parse_vm_snapshot_capture_json(p);
        assert!(!cap.name.is_empty());
        let rst = parse_vm_snapshot_restore_json(p);
        assert!(!rst.name.is_empty());
        let uefi = parse_vm_uefi_boot_json(p);
        assert!(uefi.mem_mib > 0 || p.contains("\"mem_mib\":0"));

        let cancel_got = parse_app_install_cancel_json(p).map_err(|e| String::from(e.message()));
        assert_eq!(cancel_got, ref_app_install_cancel(p), "probe={p:?}");

        let disp_got = parse_display_set_mode_json(p).map(|r| OwnedDisplaySetMode {
            name: r.name.into_string(),
            enabled: r.enabled,
            width: r.width,
            height: r.height,
            millihz: r.millihz,
            layout: r.layout,
        });
        assert_eq!(disp_got, ref_display_set_mode(p), "probe={p:?}");

        let vr_got = parse_vr_launch_game_json(p).map(|r| (r.app_id.into_string(), r.eye_per_pass));
        assert_eq!(vr_got, ref_vr_launch(p), "probe={p:?}");
    }
}

#[test]
fn zero_alloc_steady_state_10000_ops() {
    let cap_payload = "{\"name\":\"desktop-a\",\"kernel\":\"/esp/bzImage\",\"initrd\":\"/esp/initrd\",\"blk_ro\":\"/esp/disk.img\",\"mem_mib\":512,\"timeout_ms\":45000}";
    let rst_payload = "{\"name\":\"win11\",\"open_url\":\"https://example.com\",\"open_file\":\"/home/a.txt\",\"blk_ro\":\"/disk.ro\",\"disk_roundtrip\":true,\"timeout_ms\":9000}";
    let uefi_payload = "{\"firmware\":\"/esp/OVMF.fd\",\"disk\":\"/esp/win.qcow2\",\"mem_mib\":4096,\"max_ms\":25000,\"window\":false,\"title\":\"Win\\u0020VM\",\"agent\":true,\"container\":true,\"network\":\"agent\",\"processors\":4}";
    let cancel_payload = "{\"job_id\":\"424242\",\"reason\":\"user\"}";
    let cancel_err_payload = "{\"job_id\":0}";
    let display_payload = "{\"name\":\"DP-1\",\"enabled\":true,\"width\":2560,\"height\":1440,\"millihz\":144000,\"layout\":\"extend_right\"}";
    let vr_payload = "{\"app_id\":\"beat\\u002dsaber\",\"eye_per_pass\":true}";

    let mut out = String::with_capacity(512);
    // Warm one call outside the counter so capacity is guaranteed.
    write_display_set_mode_ok_json_into(
        &mut out,
        "DP-1",
        2560,
        1440,
        144000,
        DisplayLayout::ExtendRight,
    );

    let (allocs, reallocs, bytes, checksum) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..10_000usize {
            let cap = parse_vm_snapshot_capture_json(black_box(cap_payload));
            let rst = parse_vm_snapshot_restore_json(black_box(rst_payload));
            let uefi = parse_vm_uefi_boot_json(black_box(uefi_payload));
            let jid = parse_app_install_cancel_json(black_box(cancel_payload)).unwrap_or(0);
            let jerr = parse_app_install_cancel_json(black_box(cancel_err_payload));
            let disp = parse_display_set_mode_json(black_box(display_payload)).unwrap();
            let vr = parse_vr_launch_game_json(black_box(vr_payload)).unwrap();

            write_pcap_headers_into(&mut out, i);
            acc = acc.wrapping_add(out.len());
            write_bare_json_error_into(&mut out, "timeout");
            acc = acc.wrapping_add(out.len());
            write_json_debug_error_into(&mut out, "bad 'cfg' error");
            acc = acc.wrapping_add(out.len());
            write_demo_mode_ok_json_into(&mut out, (i & 1) == 0, "general");
            acc = acc.wrapping_add(out.len());
            write_demo_mode_err_json_into(&mut out, "gpu \"busy\" retry");
            acc = acc.wrapping_add(out.len());
            write_app_install_cancel_ok_json_into(&mut out, jid, "cancelled\n");
            acc = acc.wrapping_add(out.len());
            write_display_set_mode_ok_json_into(
                &mut out,
                disp.name.as_str(),
                disp.width,
                disp.height,
                disp.millihz,
                disp.layout,
            );
            acc = acc.wrapping_add(out.len());
            write_dims_x_into(&mut out, 3840, 2160);
            acc = acc.wrapping_add(out.len());
            write_clipboard_sent_into(&mut out, i as u64, "Term");
            acc = acc.wrapping_add(out.len());
            write_audio_toast_into(&mut out, 80, "Speakers");
            acc = acc.wrapping_add(out.len());
            write_apply_display_toast_into(
                &mut out,
                disp.name.as_str(),
                true,
                disp.width,
                disp.height,
                disp.millihz,
                "Extend Right",
                Some("nvme ro"),
            );
            acc = acc.wrapping_add(out.len());
            write_saved_default_status_into(&mut out, "text/plain", "open");
            acc = acc.wrapping_add(out.len());
            write_ram_target_into(&mut out, "app.cs");
            acc = acc.wrapping_add(out.len());
            write_saved_ram_toast_into(&mut out, "/ram/app.cs");
            acc = acc.wrapping_add(out.len());
            write_asm_output_into(&mut out, 42, Some((0, i as u64)), 64, 300);
            acc = acc.wrapping_add(out.len());
            write_script_output_into(&mut out, "out", "ok", 17);
            acc = acc.wrapping_add(out.len());
            write_u64_wrapped_into(&mut out, "Brightness ", 90, " %");
            acc = acc.wrapping_add(out.len());
            write_prefix_u64_into(&mut out, "chatcmpl-cranos-", i as u64);
            acc = acc.wrapping_add(out.len());
            write_join2_into(&mut out, "Open error: ", "missing");
            acc = acc.wrapping_add(out.len());
            write_parts_into(&mut out, &["a", ":", "b"]);
            acc = acc.wrapping_add(out.len());

            acc = acc
                .wrapping_add(cap.mem_mib)
                .wrapping_add(rst.timeout_ms as usize)
                .wrapping_add(uefi.mem_mib)
                .wrapping_add(usize::from(
                    jerr == Err(AppInstallCancelParseError::InvalidJobIdNumber),
                ))
                .wrapping_add(vr.app_id.as_str().len());
        }
        acc
    });
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "unexpected steady-state heap alloc"
    );
    assert_ne!(checksum, 0);
}

fn bench_abab<A, B>(name: &str, iters: usize, mut a_fn: A, mut b_fn: B)
where
    A: FnMut(usize) -> u64,
    B: FnMut(usize) -> u64,
{
    for i in 0..200 {
        black_box(a_fn(i));
        black_box(b_fn(i));
    }

    let mut run_pair = || {
        let t0 = Instant::now();
        let mut ca = 0u64;
        for i in 0..iters {
            ca = ca.wrapping_add(black_box(a_fn(i)).rotate_left((i & 31) as u32));
        }
        let da = t0.elapsed();

        let t1 = Instant::now();
        let mut cb = 0u64;
        for i in 0..iters {
            cb = cb.wrapping_add(black_box(b_fn(i)).rotate_left((i & 31) as u32));
        }
        let db = t1.elapsed();
        (da, ca, db, cb)
    };

    let (da1, ca1, db1, cb1) = run_pair();
    let (da2, ca2, db2, cb2) = run_pair();
    assert_eq!(ca1, cb1, "{name}: checksum mismatch leg 1");
    assert_eq!(ca2, cb2, "{name}: checksum mismatch leg 2");
    assert_ne!(ca1, 0, "{name}: zero checksum");

    let a_ns = ((da1 + da2).as_nanos() as f64) / ((2 * iters) as f64);
    let b_ns = ((db1 + db2).as_nanos() as f64) / ((2 * iters) as f64);
    let speedup = a_ns / b_ns.max(0.001);
    println!(
        "[ABAB] {name}: A={a_ns:.1} ns/op ({:.1} / {:.1}) vs B={b_ns:.1} ns/op ({:.1} / {:.1}) => {speedup:.2}x (chk={ca1:#x})",
        da1.as_nanos() as f64 / iters as f64,
        da2.as_nanos() as f64 / iters as f64,
        db1.as_nanos() as f64 / iters as f64,
        db2.as_nanos() as f64 / iters as f64,
    );
}

#[test]
fn bench_kernel_lib_spine_hotpaths_abab() {
    let iters = 2_000usize;

    let cap_payload = "{\"name\":\"desktop-a\",\"kernel\":\"/esp/bzImage\",\"initrd\":\"/esp/initrd\",\"blk_ro\":\"/esp/disk.img\",\"mem_mib\":512,\"timeout_ms\":45000}";
    let rst_payload = "{\"name\":\"win11\",\"open_url\":\"https://example.com\",\"open_file\":\"/home/a.txt\",\"blk_ro\":\"/disk.ro\",\"disk_roundtrip\":true,\"timeout_ms\":9000}";
    let uefi_payload = "{\"firmware\":\"/esp/OVMF.fd\",\"disk\":\"/esp/win.qcow2\",\"mem_mib\":4096,\"max_ms\":25000,\"window\":false,\"title\":\"Win11\",\"agent\":true,\"container\":true,\"network\":\"agent\",\"processors\":4}";
    bench_abab(
        "vm_snapshot_capture_restore_uefi_json_parse",
        iters,
        |_| {
            let c = ref_vm_snapshot_capture(black_box(cap_payload));
            let r = ref_vm_snapshot_restore(black_box(rst_payload));
            let u = ref_vm_uefi_boot(black_box(uefi_payload));
            (c.name.len()
                + c.mem_mib
                + r.name.len()
                + usize::from(r.disk_roundtrip)
                + u.mem_mib
                + u.processors.unwrap_or(0)) as u64
        },
        |_| {
            let c = parse_vm_snapshot_capture_json(black_box(cap_payload));
            let r = parse_vm_snapshot_restore_json(black_box(rst_payload));
            let u = parse_vm_uefi_boot_json(black_box(uefi_payload));
            (c.name.as_str().len()
                + c.mem_mib
                + r.name.as_str().len()
                + usize::from(r.disk_roundtrip)
                + u.mem_mib
                + u.processors.unwrap_or(0)) as u64
        },
    );

    let cancel_payload = "{\"job_id\":\"424242\"}";
    let disp_payload = "{\"name\":\"DP-1\",\"enabled\":true,\"width\":2560,\"height\":1440,\"millihz\":144000,\"layout\":\"extend_right\"}";
    let vr_payload = "{\"app_id\":\"beat-saber\",\"eye_per_pass\":true}";
    let mut b_reply = String::with_capacity(256);
    bench_abab(
        "app_cancel_display_vr_json_parse_reply",
        iters,
        |i| {
            let jid = ref_app_install_cancel(black_box(cancel_payload)).unwrap_or(i as u64);
            let s1 = format!(
                "{{\"ok\":true,\"job_id\":{jid},\"job_id_str\":\"{jid}\",\"message\":\"{}\"}}\n",
                ref_json_escape("cancelled")
            );
            let d = ref_display_set_mode(black_box(disp_payload)).unwrap();
            let s2 = format!(
                "{{\"ok\":true,\"queued\":true,\"name\":\"{}\",\"width\":{},\"height\":{},\"millihz\":{},\"layout\":\"{}\"}}\n",
                ref_json_escape(&d.name),
                d.width,
                d.height,
                d.millihz,
                d.layout.as_str()
            );
            let (app_id, eye) = ref_vr_launch(black_box(vr_payload)).unwrap();
            (s1.len() + s2.len() + app_id.len() + usize::from(eye)) as u64
        },
        |i| {
            let jid = parse_app_install_cancel_json(black_box(cancel_payload)).unwrap_or(i as u64);
            write_app_install_cancel_ok_json_into(&mut b_reply, jid, "cancelled");
            let l1 = b_reply.len();
            let d = parse_display_set_mode_json(black_box(disp_payload)).unwrap();
            write_display_set_mode_ok_json_into(
                &mut b_reply,
                d.name.as_str(),
                d.width,
                d.height,
                d.millihz,
                d.layout,
            );
            let l2 = b_reply.len();
            let vr = parse_vr_launch_game_json(black_box(vr_payload)).unwrap();
            (l1 + l2 + vr.app_id.as_str().len() + usize::from(vr.eye_per_pass)) as u64
        },
    );

    bench_abab(
        "demo_pcap_debug_err_json_stream",
        iters,
        |i| {
            let hdr = format!(
                "Content-Disposition: attachment; filename=\"cranos.pcap\"\r\nX-Pcap-Packets: {}\r\n",
                i
            );
            let err = format!(
                "{{\"ok\":false,\"error\":\"{}\"}}\n",
                "bad \"quote\" error".replace('"', "'")
            );
            let dbg = format!("{{\"ok\":false,\"error\":{:?}}}\n", "failed 'x'");
            (hdr.len() + err.len() + dbg.len()) as u64
        },
        |i| {
            write_pcap_headers_into(&mut b_reply, i);
            let l1 = b_reply.len();
            write_demo_mode_err_json_into(&mut b_reply, "bad \"quote\" error");
            let l2 = b_reply.len();
            write_json_debug_error_into(&mut b_reply, "failed 'x'");
            (l1 + l2 + b_reply.len()) as u64
        },
    );

    bench_abab(
        "editor_asm_script_hk_dims_builders",
        iters,
        |i| {
            let sc0 = format!("scratch[{}]={}", 0usize, i as u64);
            let asm_out = format!("RAX = {} ({:#x})  |  {}\n{} ns", 42u64, 42u64, sc0, 512u64);
            let mut scr = String::from("ok\n");
            scr.push_str(&format!("=> {} ({} us)", "42", 19u64));
            let res = format!("{}x{}", 3840u32, 2160u32);
            let hk = sanitize_id(&format!("hk_{}", "org.example.App-Alpha"));
            (asm_out.len() + scr.len() + res.len() + hk.len()) as u64
        },
        |i| {
            write_asm_output_into(&mut b_reply, 42, Some((0, i as u64)), 64, 512);
            let l1 = b_reply.len();
            write_script_output_into(&mut b_reply, "ok", "42", 19);
            let l2 = b_reply.len();
            write_dims_x_into(&mut b_reply, 3840, 2160);
            let l3 = b_reply.len();
            let hk = sanitize_hk_app_id("org.example.App-Alpha");
            (l1 + l2 + l3 + hk.len()) as u64
        },
    );
}
