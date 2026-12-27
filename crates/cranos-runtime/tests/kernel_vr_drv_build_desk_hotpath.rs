use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::crandesk_wire::{
    CodecMode, InputAction, MouseButton, WireKey, encode_client_hello_into,
    encode_input_datagram_into, encode_pong_into, encode_viewport_size_into,
};
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::{
    VrRecommendPresetView, VrRecommendStateView, append_capped_compiler_log_into,
    apply_vr_stream_config_json, assign_str_reusing_capacity, build_probe_elf64_rel_into,
    format_driver_iommu_quarantine_detail, format_driver_service_fault_detail,
    format_driver_service_stop_detail, format_fault_recovery_pass_detail,
    format_sanitized_log_line, format_service_instance_detail, format_vr_floor_offset_notice,
    hex_encode_lower, parse_driver_fault_request, parse_driver_install_request,
    parse_driver_service_call_request, parse_driver_service_cancel_request,
    parse_named_driver_request, write_linux_vm_metrics_into, write_native_build_metrics_into,
    write_vr_ready_log_into, write_vr_recommend_state_json_into, write_vr_stream_notice_into,
    write_vr_virtual_display_label_into, write_vr_window_title_into,
};
use cranos_runtime::vr_host_hotpath::ByteBufPool;
use cranos_runtime::vr_presentation::StreamPreferences;

// ============================================================================
// Thread-Isolated Global Allocator Canary (--test-threads=8 safe)
// ============================================================================

struct CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
    static THREAD_REALLOCS: Cell<usize> = const { Cell::new(0) };
    static THREAD_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
                let _ = THREAD_BYTES.try_with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = THREAD_REALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
                let _ = THREAD_BYTES.try_with(|b| {
                    b.set(
                        b.get()
                            .saturating_add(new_size.saturating_sub(layout.size())),
                    )
                });
            }
        });
        out
    }
}

fn measure_allocs<F: FnOnce()>(f: F) -> (usize, usize, usize) {
    // Touch all thread-locals before arming tracking so lazy TLS init never counts.
    TRACKING.with(|t| t.set(false));
    THREAD_ALLOCS.with(|c| c.set(0));
    THREAD_REALLOCS.with(|c| c.set(0));
    THREAD_BYTES.with(|b| b.set(0));
    TRACKING.with(|t| t.set(true));
    f();
    TRACKING.with(|t| t.set(false));
    let a = THREAD_ALLOCS.with(|c| c.get());
    let r = THREAD_REALLOCS.with(|c| c.get());
    let b = THREAD_BYTES.with(|bytes| bytes.get());
    (a, r, b)
}

// ============================================================================
// Pure-std Reference DOM & Baseline Legacy Implementations
// ============================================================================

#[derive(Clone, Debug)]
enum RefVal {
    Null,
    Bool(bool),
    NumU64(Option<u64>),
    Str(String),
    Array,
    Object(BTreeMap<String, RefVal>),
}

impl RefVal {
    fn as_object(&self) -> Option<&BTreeMap<String, RefVal>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match self {
            Self::NumU64(v) => *v,
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }
}

struct RefJsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> RefJsonParser<'a> {
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, ()> {
        let slice = self.bytes.get(self.pos..self.pos + 4).ok_or(())?;
        let mut v = 0u16;
        for &b in slice {
            let d = match b {
                b'0'..=b'9' => b - b'0',
                b'a'..=b'f' => b - b'a' + 10,
                b'A'..=b'F' => b - b'A' + 10,
                _ => return Err(()),
            };
            v = (v << 4) | u16::from(d);
        }
        self.pos += 4;
        Ok(v)
    }

    fn parse_string(&mut self) -> Result<String, ()> {
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err(());
        }
        self.pos += 1;
        let mut out = String::new();
        while let Some(&b) = self.bytes.get(self.pos) {
            if b < 0x20 {
                return Err(());
            }
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self.bytes.get(self.pos).ok_or(())?;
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
                        let hi = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&hi) {
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err(());
                            }
                            self.pos += 2;
                            let lo = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&lo) {
                                return Err(());
                            }
                            let cp = 0x1_0000
                                + (((u32::from(hi) - 0xD800) << 10) | (u32::from(lo) - 0xDC00));
                            out.push(char::from_u32(cp).ok_or(())?);
                        } else if (0xDC00..=0xDFFF).contains(&hi) {
                            return Err(());
                        } else {
                            out.push(char::from_u32(u32::from(hi)).ok_or(())?);
                        }
                    }
                    _ => return Err(()),
                }
                continue;
            }
            let raw = std::str::from_utf8(&self.bytes[self.pos..]).map_err(|_| ())?;
            let ch = raw.chars().next().ok_or(())?;
            out.push(ch);
            self.pos += ch.len_utf8();
        }
        Err(())
    }

    fn parse_value(&mut self, depth: usize) -> Result<RefVal, ()> {
        if depth > 32 {
            return Err(());
        }
        self.skip_ws();
        match *self.bytes.get(self.pos).ok_or(())? {
            b'"' => self.parse_string().map(RefVal::Str),
            b'n' => {
                if self.bytes.get(self.pos..self.pos + 4) == Some(b"null") {
                    self.pos += 4;
                    Ok(RefVal::Null)
                } else {
                    Err(())
                }
            }
            b't' => {
                if self.bytes.get(self.pos..self.pos + 4) == Some(b"true") {
                    self.pos += 4;
                    Ok(RefVal::Bool(true))
                } else {
                    Err(())
                }
            }
            b'f' => {
                if self.bytes.get(self.pos..self.pos + 5) == Some(b"false") {
                    self.pos += 5;
                    Ok(RefVal::Bool(false))
                } else {
                    Err(())
                }
            }
            b'-' | b'0'..=b'9' => {
                let start = self.pos;
                let neg = self.bytes.get(self.pos) == Some(&b'-');
                if neg {
                    self.pos += 1;
                }
                let int_start = self.pos;
                match self.bytes.get(self.pos) {
                    Some(&b'0') => {
                        self.pos += 1;
                        if matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                            return Err(());
                        }
                    }
                    Some(b'1'..=b'9') => {
                        while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                            self.pos += 1;
                        }
                    }
                    _ => return Err(()),
                }
                let int_end = self.pos;
                let mut frac_or_exp = false;
                if self.bytes.get(self.pos) == Some(&b'.') {
                    frac_or_exp = true;
                    self.pos += 1;
                    if !matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                        return Err(());
                    }
                    while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                        self.pos += 1;
                    }
                }
                if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
                    frac_or_exp = true;
                    self.pos += 1;
                    if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                        self.pos += 1;
                    }
                    if !matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                        return Err(());
                    }
                    while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                        self.pos += 1;
                    }
                }
                if self.pos == start || neg || frac_or_exp {
                    Ok(RefVal::NumU64(None))
                } else {
                    let s = std::str::from_utf8(&self.bytes[int_start..int_end]).map_err(|_| ())?;
                    Ok(RefVal::NumU64(s.parse::<u64>().ok()))
                }
            }
            b'[' => {
                self.pos += 1;
                self.skip_ws();
                if self.bytes.get(self.pos) == Some(&b']') {
                    self.pos += 1;
                    return Ok(RefVal::Array);
                }
                loop {
                    let _ = self.parse_value(depth + 1)?;
                    self.skip_ws();
                    match self.bytes.get(self.pos) {
                        Some(&b']') => {
                            self.pos += 1;
                            return Ok(RefVal::Array);
                        }
                        Some(&b',') => self.pos += 1,
                        _ => return Err(()),
                    }
                }
            }
            b'{' => {
                self.pos += 1;
                self.skip_ws();
                let mut map = BTreeMap::new();
                if self.bytes.get(self.pos) == Some(&b'}') {
                    self.pos += 1;
                    return Ok(RefVal::Object(map));
                }
                loop {
                    self.skip_ws();
                    let k = self.parse_string()?;
                    self.skip_ws();
                    if self.bytes.get(self.pos) != Some(&b':') {
                        return Err(());
                    }
                    self.pos += 1;
                    let v = self.parse_value(depth + 1)?;
                    map.insert(k, v);
                    self.skip_ws();
                    match self.bytes.get(self.pos) {
                        Some(&b'}') => {
                            self.pos += 1;
                            return Ok(RefVal::Object(map));
                        }
                        Some(&b',') => self.pos += 1,
                        _ => return Err(()),
                    }
                }
            }
            _ => Err(()),
        }
    }
}

fn ref_parse_json(input: &str) -> Result<RefVal, ()> {
    let mut p = RefJsonParser {
        bytes: input.as_bytes(),
        pos: 0,
    };
    let val = p.parse_value(0)?;
    p.skip_ws();
    if p.pos == p.bytes.len() {
        Ok(val)
    } else {
        Err(())
    }
}

fn ref_req_str<'a>(obj: &'a BTreeMap<String, RefVal>, key: &str) -> Result<&'a str, String> {
    obj.get(key)
        .and_then(RefVal::as_str)
        .ok_or_else(|| format!("'{key}' string required"))
}

fn ref_opt_str<'a>(
    obj: &'a BTreeMap<String, RefVal>,
    key: &str,
) -> Result<Option<&'a str>, String> {
    match obj.get(key) {
        None | Some(RefVal::Null) => Ok(None),
        Some(v) => v
            .as_str()
            .map(Some)
            .ok_or_else(|| format!("'{key}' must be a string")),
    }
}

fn ref_opt_u64_absent_only(
    obj: &BTreeMap<String, RefVal>,
    key: &str,
) -> Result<Option<u64>, String> {
    match obj.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("'{key}' must be an unsigned integer")),
    }
}

fn ref_opt_u64_nullable(obj: &BTreeMap<String, RefVal>, key: &str) -> Result<Option<u64>, String> {
    match obj.get(key) {
        None | Some(RefVal::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("'{key}' must be an unsigned integer")),
    }
}

fn ref_opt_u32_none(obj: &BTreeMap<String, RefVal>, key: &str) -> Result<Option<u32>, String> {
    match ref_opt_u64_nullable(obj, key)? {
        None => Ok(None),
        Some(n) => u32::try_from(n)
            .map(Some)
            .map_err(|_| format!("'{key}' out of u32 range ({n})")),
    }
}

fn ref_opt_u32(obj: &BTreeMap<String, RefVal>, key: &str, default: u32) -> Result<u32, String> {
    match ref_opt_u64_absent_only(obj, key)? {
        None => Ok(default),
        Some(n) => u32::try_from(n).map_err(|_| format!("'{key}' out of u32 range ({n})")),
    }
}

#[derive(Debug, PartialEq, Eq)]
struct OwnedServiceCallReq {
    name: String,
    payload: Option<String>,
    payload_hex: Option<String>,
}

fn ref_parse_service_call(body: &str) -> Result<OwnedServiceCallReq, String> {
    let val = ref_parse_json(body).map_err(|_| String::from("invalid service_call JSON"))?;
    let obj = val
        .as_object()
        .ok_or_else(|| String::from("service_call payload must be a JSON object"))?;
    Ok(OwnedServiceCallReq {
        name: String::from(ref_req_str(obj, "name")?),
        payload: ref_opt_str(obj, "payload")?.map(String::from),
        payload_hex: ref_opt_str(obj, "payload_hex")?.map(String::from),
    })
}

fn ref_parse_service_cancel(body: &str) -> Result<(String, u64), String> {
    let val = ref_parse_json(body).map_err(|_| String::from("invalid service_cancel_call JSON"))?;
    let obj = val
        .as_object()
        .ok_or_else(|| String::from("service_cancel_call payload must be a JSON object"))?;
    let name = String::from(ref_req_str(obj, "name")?);
    let id = ref_opt_u64_absent_only(obj, "id")?
        .or(ref_opt_u64_absent_only(obj, "req_id")?)
        .ok_or_else(|| String::from("'id' or 'req_id' required"))?;
    Ok((name, id))
}

#[derive(Debug, PartialEq, Eq)]
struct OwnedInstallReq {
    name: String,
    expected_rev: Option<u32>,
    expected_elf_sha256: Option<String>,
    expected_source_sha256: Option<String>,
}

fn ref_parse_install(body: &str) -> Result<OwnedInstallReq, String> {
    let val = ref_parse_json(body).map_err(|_| String::from("invalid install JSON"))?;
    let obj = val
        .as_object()
        .ok_or_else(|| String::from("install payload must be a JSON object"))?;
    Ok(OwnedInstallReq {
        name: String::from(ref_req_str(obj, "name")?),
        expected_rev: ref_opt_u32_none(obj, "revision")?,
        expected_elf_sha256: ref_opt_str(obj, "elf_sha256")?.map(String::from),
        expected_source_sha256: ref_opt_str(obj, "source_sha256")?.map(String::from),
    })
}

#[derive(Debug, PartialEq, Eq)]
struct OwnedFaultReq {
    device_id: u32,
    fault_action: Option<String>,
    action: Option<String>,
    mode: Option<String>,
}

fn ref_parse_fault(body: &str) -> Result<OwnedFaultReq, String> {
    let val = ref_parse_json(body).map_err(|_| String::from("invalid fault JSON"))?;
    let obj = val
        .as_object()
        .ok_or_else(|| String::from("fault payload must be a JSON object"))?;
    Ok(OwnedFaultReq {
        device_id: ref_opt_u32(obj, "device_id", 1)?,
        fault_action: ref_opt_str(obj, "fault_action")?.map(String::from),
        action: ref_opt_str(obj, "action")?.map(String::from),
        mode: ref_opt_str(obj, "mode")?.map(String::from),
    })
}

fn ref_apply_vr_stream_config(payload: &str, prefs: &mut StreamPreferences) -> Result<(), String> {
    let val = ref_parse_json(payload).map_err(|_| String::from("Expected JSON object body."))?;
    let obj = val
        .as_object()
        .ok_or_else(|| String::from("Expected JSON object body."))?;
    if obj.is_empty() {
        return Err(String::from(
            "Expected at least one stream setting (scale_pct, fps, bitrate_mbps, codec, predict_poses).",
        ));
    }
    for key in obj.keys() {
        if !matches!(
            key.as_str(),
            "scale_pct" | "fps" | "bitrate_mbps" | "codec" | "predict_poses"
        ) {
            return Err(format!("Unknown stream setting: {key}"));
        }
    }
    if let Some(v) = obj.get("scale_pct") {
        let s = v
            .as_u64()
            .map(|n| format!("{n}"))
            .or_else(|| v.as_str().map(String::from))
            .ok_or_else(|| String::from("invalid scale_pct"))?;
        prefs
            .apply_setting("stream.scale", &s)
            .map_err(String::from)?;
    }
    if let Some(v) = obj.get("fps") {
        let s = v
            .as_u64()
            .map(|n| format!("{n}"))
            .or_else(|| v.as_str().map(String::from))
            .ok_or_else(|| String::from("invalid fps"))?;
        prefs
            .apply_setting("stream.fps", &s)
            .map_err(String::from)?;
    }
    if let Some(v) = obj.get("bitrate_mbps") {
        let s = if v.is_null() {
            String::from("auto")
        } else if let Some(n) = v.as_u64() {
            format!("{n}")
        } else if let Some(raw) = v.as_str() {
            String::from(raw)
        } else {
            return Err(String::from("invalid bitrate_mbps"));
        };
        prefs
            .apply_setting("stream.mbps", &s)
            .map_err(String::from)?;
    }
    if let Some(v) = obj.get("codec") {
        let s = v.as_str().ok_or_else(|| String::from("invalid codec"))?;
        prefs
            .apply_setting("stream.codec", s)
            .map_err(String::from)?;
    }
    if let Some(v) = obj.get("predict_poses") {
        let s = if let Some(b) = v.as_bool() {
            if b { "on" } else { "off" }
        } else if let Some(raw) = v.as_str() {
            raw
        } else {
            return Err(String::from("invalid predict_poses"));
        };
        prefs
            .apply_setting("stream.predict", s)
            .map_err(String::from)?;
    }
    Ok(())
}

// Reference BTreeMap DOM serializer matching `serde_json::json!` alphabetical key order.
#[derive(Clone, Debug)]
enum RefJsonDom {
    Bool(bool),
    U32(u32),
    F32(f32),
    Str(String),
    Object(BTreeMap<String, RefJsonDom>),
}

impl RefJsonDom {
    fn obj(items: Vec<(&str, RefJsonDom)>) -> Self {
        let mut map = BTreeMap::new();
        for (k, v) in items {
            map.insert(String::from(k), v);
        }
        Self::Object(map)
    }

    fn encode(&self) -> String {
        let mut out = String::new();
        self.encode_into(&mut out);
        out
    }

    fn encode_into(&self, out: &mut String) {
        match self {
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::U32(n) => {
                let _ = write!(out, "{n}");
            }
            Self::F32(f) => {
                if !f.is_finite() {
                    out.push_str("null");
                } else {
                    let start = out.len();
                    let _ = write!(out, "{f}");
                    if !out.as_bytes()[start..]
                        .iter()
                        .any(|&b| b == b'.' || b == b'e' || b == b'E')
                    {
                        out.push_str(".0");
                    }
                }
            }
            Self::Str(s) => {
                out.push('"');
                for ch in s.chars() {
                    match ch {
                        '"' => out.push_str("\\\""),
                        '\\' => out.push_str("\\\\"),
                        '\x08' => out.push_str("\\b"),
                        '\x0c' => out.push_str("\\f"),
                        '\n' => out.push_str("\\n"),
                        '\r' => out.push_str("\\r"),
                        '\t' => out.push_str("\\t"),
                        c if (c as u32) < 0x20 => {
                            let _ = write!(out, "\\u{:04x}", c as u32);
                        }
                        c => out.push(c),
                    }
                }
                out.push('"');
            }
            Self::Object(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    Self::Str(k.clone()).encode_into(out);
                    out.push(':');
                    v.encode_into(out);
                }
                out.push('}');
            }
        }
    }
}

fn ref_preset_dom(p: &VrRecommendPresetView<'_>) -> RefJsonDom {
    RefJsonDom::obj(vec![
        ("title", RefJsonDom::Str(String::from(p.title))),
        ("summary", RefJsonDom::Str(String::from(p.summary))),
        ("fps", RefJsonDom::U32(p.fps)),
        (
            "stream_codec",
            RefJsonDom::Str(String::from(p.stream_codec)),
        ),
        (
            "foveation_level",
            RefJsonDom::Str(String::from(p.foveation_level)),
        ),
        ("mbps", RefJsonDom::U32(p.mbps)),
        ("ten_bit", RefJsonDom::Bool(p.ten_bit)),
        ("game_scale", RefJsonDom::F32(p.game_scale)),
        ("game_msaa_limit", RefJsonDom::U32(p.game_msaa_limit)),
    ])
}

fn ref_recommend_json(state: &VrRecommendStateView<'_>) -> String {
    let dom = match state {
        VrRecommendStateView::Idle => {
            RefJsonDom::obj(vec![("state", RefJsonDom::Str(String::from("idle")))])
        }
        VrRecommendStateView::Running => {
            RefJsonDom::obj(vec![("state", RefJsonDom::Str(String::from("running")))])
        }
        VrRecommendStateView::Failed(err) => RefJsonDom::obj(vec![
            ("state", RefJsonDom::Str(String::from("failed"))),
            ("error", RefJsonDom::Str(String::from(*err))),
        ]),
        VrRecommendStateView::Ready {
            measurements,
            reaction,
            clarity,
        } => RefJsonDom::obj(vec![
            ("state", RefJsonDom::Str(String::from("ready"))),
            ("measurements", RefJsonDom::Str(String::from(*measurements))),
            ("reaction", ref_preset_dom(reaction)),
            ("clarity", ref_preset_dom(clarity)),
        ]),
    };
    dom.encode()
}

// Original multi-Vec ELF64 relocatable object builder from `build_service.rs` HEAD.
fn ref_build_probe_elf64_rel(
    text: &[u8],
    rodata: &[u8],
    sym_defs: &[(&str, u8, u16, u64, u64)],
    relas: &[(u64, u32, u32, i64)],
) -> Vec<u8> {
    let mut shstrtab = vec![0u8];
    let add_str = |tab: &mut Vec<u8>, s: &str| -> u32 {
        let off = tab.len() as u32;
        tab.extend_from_slice(s.as_bytes());
        tab.push(0);
        off
    };
    let n_shstr = add_str(&mut shstrtab, ".shstrtab");
    let n_str = add_str(&mut shstrtab, ".strtab");
    let n_text = add_str(&mut shstrtab, ".text");
    let n_rodata = add_str(&mut shstrtab, ".rodata");
    let n_sym = add_str(&mut shstrtab, ".symtab");
    let n_rela = add_str(&mut shstrtab, ".rela.text");

    let mut strtab = vec![0u8];
    let mut symtab = vec![0u8; 24];
    for &(name, info, shndx, value, size) in sym_defs {
        let name_off = add_str(&mut strtab, name);
        let mut ent = [0u8; 24];
        ent[0..4].copy_from_slice(&name_off.to_le_bytes());
        ent[4] = info;
        ent[6..8].copy_from_slice(&shndx.to_le_bytes());
        ent[8..16].copy_from_slice(&value.to_le_bytes());
        ent[16..24].copy_from_slice(&size.to_le_bytes());
        symtab.extend_from_slice(&ent);
    }

    let mut rela_bytes = Vec::with_capacity(relas.len() * 24);
    for &(r_offset, sym_idx, r_type, r_addend) in relas {
        let r_info = ((sym_idx as u64) << 32) | (r_type as u64);
        rela_bytes.extend_from_slice(&r_offset.to_le_bytes());
        rela_bytes.extend_from_slice(&r_info.to_le_bytes());
        rela_bytes.extend_from_slice(&r_addend.to_le_bytes());
    }

    let mut out = vec![0u8; 64];
    let append_sec = |buf: &mut Vec<u8>, data: &[u8], align: usize| -> u64 {
        while !buf.len().is_multiple_of(align) {
            buf.push(0);
        }
        let off = buf.len() as u64;
        buf.extend_from_slice(data);
        off
    };
    let off_shstr = append_sec(&mut out, &shstrtab, 1);
    let off_str = append_sec(&mut out, &strtab, 1);
    let off_text = append_sec(&mut out, text, 16);
    let off_rodata = append_sec(&mut out, rodata, 8);
    let off_sym = append_sec(&mut out, &symtab, 8);
    let off_rela = append_sec(&mut out, &rela_bytes, 8);
    while !out.len().is_multiple_of(8) {
        out.push(0);
    }
    let shoff = out.len() as u64;

    let push_shdr = |buf: &mut Vec<u8>,
                     sh_name: u32,
                     sh_type: u32,
                     sh_flags: u64,
                     sh_offset: u64,
                     sh_size: u64,
                     sh_link: u32,
                     sh_info: u32,
                     sh_addralign: u64,
                     sh_entsize: u64| {
        let mut sh = [0u8; 64];
        sh[0..4].copy_from_slice(&sh_name.to_le_bytes());
        sh[4..8].copy_from_slice(&sh_type.to_le_bytes());
        sh[8..16].copy_from_slice(&sh_flags.to_le_bytes());
        sh[24..32].copy_from_slice(&sh_offset.to_le_bytes());
        sh[32..40].copy_from_slice(&sh_size.to_le_bytes());
        sh[40..44].copy_from_slice(&sh_link.to_le_bytes());
        sh[44..48].copy_from_slice(&sh_info.to_le_bytes());
        sh[48..56].copy_from_slice(&sh_addralign.to_le_bytes());
        sh[56..64].copy_from_slice(&sh_entsize.to_le_bytes());
        buf.extend_from_slice(&sh);
    };

    push_shdr(&mut out, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    push_shdr(
        &mut out,
        n_shstr,
        3,
        0,
        off_shstr,
        shstrtab.len() as u64,
        0,
        0,
        1,
        0,
    );
    push_shdr(
        &mut out,
        n_str,
        3,
        0,
        off_str,
        strtab.len() as u64,
        0,
        0,
        1,
        0,
    );
    push_shdr(
        &mut out,
        n_text,
        1,
        0x6,
        off_text,
        text.len() as u64,
        0,
        0,
        16,
        0,
    );
    push_shdr(
        &mut out,
        n_rodata,
        1,
        0x2,
        off_rodata,
        rodata.len() as u64,
        0,
        0,
        8,
        0,
    );
    push_shdr(
        &mut out,
        n_sym,
        2,
        0,
        off_sym,
        symtab.len() as u64,
        2,
        1,
        8,
        24,
    );
    push_shdr(
        &mut out,
        n_rela,
        4,
        0,
        off_rela,
        rela_bytes.len() as u64,
        5,
        3,
        8,
        24,
    );

    out[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
    out[4] = 2;
    out[5] = 1;
    out[6] = 1;
    out[16..18].copy_from_slice(&1u16.to_le_bytes());
    out[18..20].copy_from_slice(&62u16.to_le_bytes());
    out[20..24].copy_from_slice(&1u32.to_le_bytes());
    out[40..48].copy_from_slice(&shoff.to_le_bytes());
    out[52..54].copy_from_slice(&64u16.to_le_bytes());
    out[58..60].copy_from_slice(&64u16.to_le_bytes());
    out[60..62].copy_from_slice(&7u16.to_le_bytes());
    out[62..64].copy_from_slice(&1u16.to_le_bytes());
    out
}

fn ref_append_compiler_log(dst: &mut String, raw: &[u8], max_bytes: usize) {
    let owned = String::from_utf8_lossy(raw);
    let text = owned.trim_end();
    let remaining = max_bytes.saturating_sub(dst.len());
    if !text.is_empty() && remaining > 1 {
        let end = text.floor_char_boundary(remaining - 1);
        if end > 0 {
            let trimmed = text[..end].trim_end();
            if !trimmed.is_empty() {
                dst.push_str(trimmed);
                dst.push('\n');
            }
        }
    }
}

fn ref_format_window_title(
    window_name: Option<&str>,
    owner_name: Option<&str>,
    window_id: u32,
) -> String {
    let raw = window_name
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| owner_name.map(str::trim).filter(|s| !s.is_empty()));
    match raw {
        Some(text) => text.chars().take(48).collect(),
        None => format!("Window {window_id}"),
    }
}

// ============================================================================
// 1. Parity Tests Across All 5 Kernel Modules
// ============================================================================

#[test]
fn parity_driver_json_parsers_match_reference_dom() {
    let mut scratch = String::with_capacity(256);

    let call_cases = [
        r#"{"name":"usb-serial","payload":"AT+CGMR\r\n"}"#,
        r#"{"name":"hid\\kbd","payload_hex":"0102ff","extra":[1,{"k":"v"},true,null,-3.5e+2]}"#,
        r#"{"name":"u\u0073b\ud83d\ude80","payload":null,"payload_hex":null}"#,
        r#"{"name":"first","name":"second","payload":"ok"}"#,
        r#"{"payload":"missing_name"}"#,
        r#"{"name":123}"#,
        r#"{"name":"ok","payload":42}"#,
        r#"{"name":"ok","payload_hex":false}"#,
        r#"[]"#,
        r#"{bad"#,
        r#"{"name":"trail"} garbage"#,
        "{\"name\":\"ctrl\x01\"}",
    ];
    for body in call_cases {
        let got =
            parse_driver_service_call_request(body, &mut scratch).map(|r| OwnedServiceCallReq {
                name: String::from(r.name),
                payload: r.payload.map(String::from),
                payload_hex: r.payload_hex.map(String::from),
            });
        let exp = ref_parse_service_call(body);
        assert_eq!(got, exp, "call mismatch for {body}");
    }

    let cancel_cases = [
        r#"{"name":"nvme","id":0}"#,
        r#"{"name":"nvme","req_id":18446744073709551615}"#,
        r#"{"name":"nvme","id":7,"req_id":99}"#,
        r#"{"name":"nvme"}"#,
        r#"{"name":"nvme","id":null}"#,
        r#"{"name":"nvme","id":1.0}"#,
        r#"{"name":"nvme","id":-1}"#,
        r#"{"name":"nvme","id":01}"#,
        r#"{"name":"nvme","id":999999999999999999999}"#,
        r#"42"#,
    ];
    for body in cancel_cases {
        let got = parse_driver_service_cancel_request(body, &mut scratch)
            .map(|r| (String::from(r.name), r.req_id));
        let exp = ref_parse_service_cancel(body);
        assert_eq!(got, exp, "cancel mismatch for {body}");
    }

    for (body, inv, non_obj) in [
        (r#"{"name":"ahci"}"#, "inv", "non_obj"),
        (r#"{"other":"x"}"#, "inv", "non_obj"),
        (r#""str""#, "inv", "non_obj"),
        (r#"{"name":"a"#, "inv", "non_obj"),
    ] {
        let got = parse_named_driver_request(body, &mut scratch, inv, non_obj).map(String::from);
        let exp = ref_parse_json(body)
            .map_err(|_| String::from(inv))
            .and_then(|v| {
                v.as_object()
                    .ok_or_else(|| String::from(non_obj))
                    .and_then(|o| ref_req_str(o, "name").map(String::from))
            });
        assert_eq!(got, exp, "named mismatch for {body}");
    }

    let install_cases = [
        r#"{"name":"uvc-cam","revision":4294967295,"elf_sha256":"abcd","source_sha256":null}"#,
        r#"{"name":"uvc-cam","revision":null}"#,
        r#"{"name":"uvc-cam","revision":4294967296}"#,
        r#"{"name":"uvc-cam","revision":true}"#,
        r#"{"name":"uvc-cam","elf_sha256":12}"#,
        r#"null"#,
    ];
    for body in install_cases {
        let got = parse_driver_install_request(body, &mut scratch).map(|r| OwnedInstallReq {
            name: String::from(r.name),
            expected_rev: r.expected_rev,
            expected_elf_sha256: r.expected_elf_sha256.map(String::from),
            expected_source_sha256: r.expected_source_sha256.map(String::from),
        });
        let exp = ref_parse_install(body);
        assert_eq!(got, exp, "install mismatch for {body}");
    }

    let fault_cases = [
        r#"{}"#,
        r#"{"device_id":9,"fault_action":"reset","action":"ignored","mode":"stall"}"#,
        r#"{"device_id":null}"#,
        r#"{"device_id":4294967296}"#,
        r#"{"action":null,"mode":"ud"}"#,
    ];
    for body in fault_cases {
        let got = parse_driver_fault_request(body, &mut scratch).map(|r| OwnedFaultReq {
            device_id: r.device_id,
            fault_action: r.fault_action.map(String::from),
            action: r.action.map(String::from),
            mode: r.mode.map(String::from),
        });
        let exp = ref_parse_fault(body);
        assert_eq!(got, exp, "fault mismatch for {body}");
    }
}

#[test]
fn parity_vr_stream_config_and_recommend_json() {
    let mut scratch = String::with_capacity(256);
    let stream_cases = [
        r#"{"scale_pct":125,"fps":120,"bitrate_mbps":200,"codec":"hevc","predict_poses":true}"#,
        r#"{"scale_pct":"100","fps":"90","bitrate_mbps":null,"codec":"h264","predict_poses":"off"}"#,
        r#"{"bitrate_mbps":"auto"}"#,
        r#"{"fps":72,"predict_poses":false}"#,
        r#"{}"#,
        r#"{"zzz":1,"aaa":2}"#,
        r#"{"scale_pct":null}"#,
        r#"{"fps":true}"#,
        r#"{"bitrate_mbps":false}"#,
        r#"{"codec":99}"#,
        r#"{"predict_poses":1}"#,
        r#"{"fps":999}"#,
        r#"[]"#,
        r#"{"fps":01}"#,
    ];
    for body in stream_cases {
        let mut p_fast = StreamPreferences::new();
        let mut p_ref = StreamPreferences::new();
        let r_fast = apply_vr_stream_config_json(body, &mut scratch, &mut p_fast);
        let r_ref = ref_apply_vr_stream_config(body, &mut p_ref);
        assert_eq!(r_fast, r_ref, "error mismatch for {body}");
        assert_eq!(p_fast, p_ref, "prefs mismatch for {body}");
    }

    let states = [
        VrRecommendStateView::Idle,
        VrRecommendStateView::Running,
        VrRecommendStateView::Failed("NVENC \"timeout\"\nline2"),
        VrRecommendStateView::Ready {
            measurements: "USB3 5.0 Gbps · HEVC\nencode p95 = 2.1 ms",
            reaction: VrRecommendPresetView {
                title: "Extra reaction",
                summary: "120 Hz · 150 Mbps HEVC",
                fps: 120,
                stream_codec: "hevc",
                foveation_level: "medium",
                mbps: 150,
                ten_bit: true,
                game_scale: 1.0,
                game_msaa_limit: 2,
            },
            clarity: VrRecommendPresetView {
                title: "Extra clarity",
                summary: "90 Hz · 220 Mbps EAC (10-bit)",
                fps: 90,
                stream_codec: "eac",
                foveation_level: "high",
                mbps: 220,
                ten_bit: false,
                game_scale: 1.25,
                game_msaa_limit: 4,
            },
        },
    ];
    let mut out = String::new();
    for state in &states {
        out.clear();
        write_vr_recommend_state_json_into(&mut out, state);
        assert_eq!(out, ref_recommend_json(state));
    }

    let fp = [0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef];
    out.clear();
    write_vr_ready_log_into(&mut out, 26, &fp, 3);
    assert_eq!(
        out,
        "CranVR bare-metal host ready (proto v26, fp=0123456789abcdef, paired=3)"
    );

    out.clear();
    write_vr_virtual_display_label_into(&mut out, Some("Meta Quest 3"));
    assert_eq!(out, "CranVR Virtual Desktop (Meta Quest 3)");
    out.clear();
    write_vr_virtual_display_label_into(&mut out, None);
    assert_eq!(out, "CranVR Virtual Desktop (Quest)");

    out.clear();
    write_vr_stream_notice_into(&mut out, false, 1680, 1760, 120, 200, "HEVC");
    assert_eq!(
        out,
        "Stream updated: 1680x1760 per eye @ 120 Hz, 200 Mbps HEVC."
    );
    out.clear();
    write_vr_stream_notice_into(&mut out, true, 1680, 1760, 90, 180, "H264");
    assert_eq!(
        out,
        "Stream updated (90 Hz, 180 Mbps H264; 1680x1760 per eye applies on next VR app launch)."
    );

    for (w, o, id) in [
        (Some("  Beat Saber \n"), Some("Steam"), 42),
        (Some("   "), Some("  CranTerm  "), 7),
        (None, None, 99),
        (Some(&"€".repeat(60)), None, 1),
    ] {
        write_vr_window_title_into(&mut out, w, o, id);
        assert_eq!(out, ref_format_window_title(w, o, id));
    }

    assert_eq!(
        format_vr_floor_offset_notice(0),
        "Standing floor offset: +0 mm"
    );
    assert_eq!(
        format_vr_floor_offset_notice(40),
        "Standing floor offset: +40 mm"
    );
    assert_eq!(
        format_vr_floor_offset_notice(-120),
        "Standing floor offset: -120 mm"
    );
    assert_eq!(
        format_vr_floor_offset_notice(i16::MIN),
        "Standing floor offset: -32768 mm"
    );
}

#[test]
fn parity_build_elf64_metrics_compiler_log_and_driver_details() {
    let mut fast_elf = Vec::with_capacity(4096);
    type ElfProbeCase<'a> = (
        &'a [u8],
        &'a [u8],
        &'a [(&'a str, u8, u16, u64, u64)],
        &'a [(u64, u32, u32, i64)],
    );
    let cases: [ElfProbeCase<'_>; 3] = [
        (&[], &[], &[], &[]),
        (
            b"\x48\x8d\x3d\x00\x00\x00\x00\xc3",
            b"hello CranOS\0",
            &[("entry", 0x12, 3, 0, 8), ("banner", 0x11, 4, 0, 13)],
            &[(3, 2, 2, -4)],
        ),
        (
            &[0x90; 73],
            &[0xAB; 37],
            &[
                ("_start", 0x12, 3, 0, 73),
                (".LC0", 0x01, 4, 0, 19),
                (".LC1", 0x01, 4, 19, 18),
                ("extern_fn", 0x10, 0, 0, 0),
            ],
            &[(10, 4, 4, -4), (24, 2, 2, -4), (48, 3, 1, 16)],
        ),
    ];
    for &(text, rodata, syms, relas) in &cases {
        build_probe_elf64_rel_into(text, rodata, syms, relas, &mut fast_elf);
        let expected = ref_build_probe_elf64_rel(text, rodata, syms, relas);
        assert_eq!(
            fast_elf,
            expected,
            "ELF64 mismatch for text len {}",
            text.len()
        );
    }

    let mut s = String::new();
    write_linux_vm_metrics_into(u64::MAX, 1234, 56, 789_012, &mut s);
    assert_eq!(
        s,
        format!(
            "vm_exit={:#x} exits=1234 blk_reads=56 arena_bytes_after=789012",
            u64::MAX
        )
    );
    s.clear();
    write_linux_vm_metrics_into(0, 0, 1, 0, &mut s);
    assert_eq!(s, "vm_exit=0x0 exits=0 blk_reads=1 arena_bytes_after=0");
    s.clear();
    write_linux_vm_metrics_into(0x8000_0000, 5, 6, 7, &mut s);
    assert_eq!(
        s,
        "vm_exit=0x80000000 exits=5 blk_reads=6 arena_bytes_after=7"
    );

    s.clear();
    write_native_build_metrics_into(
        "standalone",
        12,
        64 << 20,
        3,
        16 << 20,
        4096,
        8192,
        " prov",
        &mut s,
    );
    assert_eq!(
        s,
        "backend=native layout=standalone rustc_slices=12 rustc_peak_mib=64 ld_slices=3 ld_peak_mib=16 worker_allocated_after=4096 arena_bytes_after=8192 prov"
    );

    let log_chunks: [&[u8]; 6] = [
        b"",
        b"   \n\t  ",
        b"warning: unused variable\n   ",
        b"bad\xffutf8\x80tail  \r\n",
        b"multi-\xe2\x82\xac-byte\xe2\x82",
        &[b'A'; 300],
    ];
    for cap in [2usize, 8, 16, 64, 512, usize::MAX] {
        let mut fast = String::from("hdr\n");
        let mut ref_log = String::from("hdr\n");
        for &chunk in &log_chunks {
            append_capped_compiler_log_into(&mut fast, chunk, cap);
            ref_append_compiler_log(&mut ref_log, chunk, cap);
        }
        assert_eq!(fast, ref_log, "compiler log mismatch at cap={cap}");
    }

    assert_eq!(
        format_driver_service_stop_detail(true, false, 9, 0, 0, "stopped"),
        "stopped (was_running=true cancelled_queued=false revoked=9 active_grants=0 leaked=0 state=stopped)"
    );
    assert_eq!(
        format_driver_service_fault_detail("crashed", 4, 0, 0, "backoff"),
        "crashed; revoked=4 active_grants=0 leaked=0 state=backoff"
    );
    assert_eq!(
        format_fault_recovery_pass_detail(200, 200, 12, 5, 64),
        "recovered 200/200 faults (12 Ring-3 #UD crashes), resets=5, revoked=64"
    );
    assert_eq!(
        format_driver_iommu_quarantine_detail(3, 12, 0),
        "quarantined on hardware IOMMU fault (evts=3 revoked=12 leaked=0)"
    );
    assert_eq!(
        format_service_instance_detail("started", 77),
        "started (instance=77)"
    );
    assert_eq!(format_sanitized_log_line("err\tline\n€!", 8), "err line");
    assert_eq!(format_sanitized_log_line("err\tline\n€!", 12), "err line  ");
    assert_eq!(
        format_sanitized_log_line("err\tline\n€!", 13),
        "err line  !"
    );
    assert_eq!(hex_encode_lower(&[0x00, 0xAB, 0xCD, 0xEF]), "00abcdef");

    let mut dst = String::with_capacity(64);
    let ptr_before = dst.as_ptr();
    assign_str_reusing_capacity(&mut dst, "CranOS VR session");
    assign_str_reusing_capacity(&mut dst, "updated");
    assert_eq!(dst, "updated");
    assert_eq!(dst.as_ptr(), ptr_before);
}

// ============================================================================
// 2. 700+ Fail-Closed Adversarial Probes (Zero Panics)
// ============================================================================

#[test]
fn adversarial_700_plus_fail_closed_probes() {
    let mut scratch = String::with_capacity(512);
    let mut probes = 0usize;

    let mut malformed = vec![
        String::new(),
        String::from("   "),
        String::from("null"),
        String::from("true"),
        String::from("false"),
        String::from("[]"),
        String::from("0"),
        String::from("-0"),
        String::from("1e999"),
        String::from("{"),
        String::from("}"),
        String::from("{\"name\""),
        String::from("{\"name\":}"),
        String::from("{\"name\":\"a\",}"),
        String::from("{\"name\":\"\\ud800\"}"),
        String::from("{\"name\":\"\\udc00\"}"),
        String::from("{\"name\":\"\\ud800\\u0041\"}"),
        String::from("{\"name\":\"\\u12\"}"),
        String::from("{\"name\":\"\\x41\"}"),
        String::from("{\"name\":\"\x00\"}"),
        String::from("{\"name\":\"\n\"}"),
        String::from("{\"name\":\"a\"} trailing"),
        String::from("{\"name\":\"ok\",\"id\":01}"),
        String::from("{\"name\":\"ok\",\"id\":1.5}"),
        String::from("{\"name\":\"ok\",\"id\":-5}"),
        String::from("{\"name\":\"ok\",\"id\":99999999999999999999999}"),
        String::from("{\"name\":\"ok\",\"revision\":18446744073709551615}"),
        String::from("{\"scale_pct\":\"nan\"}"),
        String::from("{\"fps\":999999}"),
        String::from("{\"bitrate_mbps\":999999}"),
        String::from("{\"codec\":\"av99\"}"),
        String::from("{\"predict_poses\":[]}"),
    ];
    for depth in [1usize, 8, 32, 33, 40, 64] {
        let mut nested = String::with_capacity(depth * 2 + 32);
        nested.push_str("{\"name\":\"d\",\"x\":");
        for _ in 0..depth {
            nested.push('[');
        }
        nested.push('1');
        for _ in 0..depth {
            nested.push(']');
        }
        nested.push('}');
        malformed.push(nested);
    }

    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    for i in 0..120 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let len = (seed as usize % 28) + 1;
        let mut s = String::with_capacity(len + 16);
        if i % 3 == 0 {
            s.push('{');
        }
        for _ in 0..len {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let ch = match (seed >> 24) % 12 {
                0 => '"',
                1 => '\\',
                2 => ':',
                3 => ',',
                4 => '{',
                5 => '}',
                6 => '[',
                7 => ']',
                8 => 'u',
                9 => '-',
                10 => '0',
                _ => 'a',
            };
            s.push(ch);
        }
        malformed.push(s);
    }

    for input in &malformed {
        let _ = parse_driver_service_call_request(input, &mut scratch);
        let _ = parse_driver_service_cancel_request(input, &mut scratch);
        let _ = parse_named_driver_request(input, &mut scratch, "inv", "non_obj");
        let _ = parse_driver_install_request(input, &mut scratch);
        let _ = parse_driver_fault_request(input, &mut scratch);
        let mut prefs = StreamPreferences::new();
        let _ = apply_vr_stream_config_json(input, &mut scratch, &mut prefs);
        probes += 6;
    }

    for scale in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, 1.0, 1.5] {
        let mut json = String::new();
        let view = VrRecommendStateView::Ready {
            measurements: "\x00\"\\\n\t",
            reaction: VrRecommendPresetView {
                title: "t",
                summary: "s",
                fps: 0,
                stream_codec: "hevc",
                foveation_level: "low",
                mbps: 0,
                ten_bit: false,
                game_scale: scale,
                game_msaa_limit: 0,
            },
            clarity: VrRecommendPresetView {
                title: "c",
                summary: "u",
                fps: u32::MAX,
                stream_codec: "h264",
                foveation_level: "high",
                mbps: u32::MAX,
                ten_bit: true,
                game_scale: scale,
                game_msaa_limit: u32::MAX,
            },
        };
        write_vr_recommend_state_json_into(&mut json, &view);
        assert!(json.starts_with('{') && json.ends_with('}'));
        probes += 1;
    }

    for cap in [0usize, 1, 2, 3, 4, 16] {
        let mut dst = String::with_capacity(32);
        append_capped_compiler_log_into(&mut dst, b"\xff\xfe\xf0\x9f\x9a\x80\x80 \n", cap);
        let sanitized = format_sanitized_log_line("a\x00\u{1F680}b", cap);
        assert!(sanitized.len() <= cap);
        probes += 2;
    }

    assert!(probes >= 700, "expected >=700 probes, got {probes}");
}

// ============================================================================
// 3. Steady-State (0, 0, 0) Heap Allocation Canary
// ============================================================================

#[test]
fn canary_steady_state_zero_allocations() {
    let mut json_scratch = String::with_capacity(1024);
    let mut out_str = String::with_capacity(4096);
    let mut menu_buf = String::with_capacity(4096);
    let mut title_buf = String::with_capacity(64);
    let mut elf_buf = Vec::with_capacity(4096);
    let mut wire_buf = Vec::with_capacity(1024);
    let mut log_buf = String::with_capacity(262_144);
    let mut pool = ByteBufPool::new(16, 4096);
    pool.recycle(Vec::with_capacity(2048));
    let mut prefs = StreamPreferences::new();

    let preset_r = VrRecommendPresetView {
        title: "Extra reaction",
        summary: "120 Hz · 150 Mbps HEVC",
        fps: 120,
        stream_codec: "hevc",
        foveation_level: "medium",
        mbps: 150,
        ten_bit: true,
        game_scale: 1.0,
        game_msaa_limit: 2,
    };
    let preset_c = VrRecommendPresetView {
        title: "Extra clarity",
        summary: "90 Hz · 220 Mbps EAC",
        fps: 90,
        stream_codec: "eac",
        foveation_level: "high",
        mbps: 220,
        ten_bit: false,
        game_scale: 1.25,
        game_msaa_limit: 4,
    };
    let rec_view = VrRecommendStateView::Ready {
        measurements: "USB3 5.0 Gbps | p95=1.8ms",
        reaction: preset_r,
        clarity: preset_c,
    };
    let syms = [
        ("entry", 0x12u8, 3u16, 0u64, 8u64),
        ("banner", 0x11, 4, 0, 13),
    ];
    let relas = [(3u64, 2u32, 2u32, -4i64)];
    let action = InputAction::PointerMoveAbs { x: 0.42, y: 0.58 };

    // Warm all paths before canary measurement.
    let _ = parse_driver_service_call_request(
        r#"{"name":"usb-serial","payload":"ping","payload_hex":null}"#,
        &mut json_scratch,
    );
    let _ = apply_vr_stream_config_json(
        r#"{"fps":120,"bitrate_mbps":200,"predict_poses":true}"#,
        &mut json_scratch,
        &mut prefs,
    );
    write_vr_recommend_state_json_into(&mut out_str, &rec_view);
    build_probe_elf64_rel_into(
        b"\x48\x8d\x3d\x00\x00\x00\x00\xc3",
        b"hello\0",
        &syms,
        &relas,
        &mut elf_buf,
    );
    encode_input_datagram_into(1, 1000, &action, &mut wire_buf);
    encode_pong_into(1, 1000, 1001, 1002, &mut wire_buf);
    encode_viewport_size_into(1920, 1080, &mut wire_buf);

    let fp = [1u8, 2, 3, 4, 5, 6, 7, 8];
    let mut ops = 0usize;
    let (allocs, reallocs, bytes) = measure_allocs(|| {
        for i in 0..1_200usize {
            let call = parse_driver_service_call_request(
                r#"{"name":"usb-serial","payload":"AT\\n","payload_hex":"0102"}"#,
                &mut json_scratch,
            )
            .unwrap();
            black_box(call.name.len());

            let cancel = parse_driver_service_cancel_request(
                r#"{"name":"usb-serial","req_id":42}"#,
                &mut json_scratch,
            )
            .unwrap();
            black_box(cancel.req_id);

            let inst = parse_driver_install_request(
                r#"{"name":"uvc-cam","revision":7,"elf_sha256":"deadbeef"}"#,
                &mut json_scratch,
            )
            .unwrap();
            black_box(inst.expected_rev);

            let fault = parse_driver_fault_request(
                r#"{"device_id":2,"fault_action":"recover"}"#,
                &mut json_scratch,
            )
            .unwrap();
            black_box(fault.device_id);

            apply_vr_stream_config_json(
                r#"{"scale_pct":125,"fps":120,"bitrate_mbps":200,"codec":"hevc","predict_poses":true}"#,
                &mut json_scratch,
                &mut prefs,
            )
            .unwrap();

            out_str.clear();
            write_vr_recommend_state_json_into(&mut out_str, &rec_view);
            write_vr_ready_log_into(&mut out_str, 26, &fp, i);
            write_vr_stream_notice_into(&mut out_str, false, 1680, 1760, 120, 200, "HEVC");
            write_linux_vm_metrics_into(0, i as u64, 4, 4096, &mut out_str);
            write_native_build_metrics_into(
                "app",
                4,
                16 << 20,
                1,
                8 << 20,
                1024,
                2048,
                "",
                &mut out_str,
            );
            black_box(out_str.len());

            assign_str_reusing_capacity(&mut menu_buf, &out_str);
            write_vr_window_title_into(&mut title_buf, Some("Beat Saber"), Some("Steam"), i as u32);
            black_box((menu_buf.len(), title_buf.len()));

            build_probe_elf64_rel_into(
                b"\x48\x8d\x3d\x00\x00\x00\x00\xc3",
                b"hello\0",
                &syms,
                &relas,
                &mut elf_buf,
            );
            black_box(elf_buf.len());

            if i < 600 {
                append_capped_compiler_log_into(&mut log_buf, b"warning: probe ok\n", 256 * 1024);
            }
            if i == 599 {
                log_buf.clear();
            }

            encode_input_datagram_into(i as u32, i as u64, &action, &mut wire_buf);
            encode_pong_into(i as u32, 999, 1000, 1001, &mut wire_buf);
            let pooled = pool.take_copy(&wire_buf);
            black_box(pooled.len());
            pool.recycle(pooled);

            ops += 13;
        }
    });

    assert!(ops >= 10_000);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "expected (0, 0, 0) steady-state allocations across {ops} ops"
    );
}

// ============================================================================
// 4. Paired --release ABAB Benchmarks
// ============================================================================

fn bench_abab<F, G>(name: &str, iters: usize, mut baseline: F, mut optimized: G)
where
    F: FnMut(usize) -> u64,
    G: FnMut(usize) -> u64,
{
    black_box(baseline(16));
    black_box(optimized(16));

    let t0 = Instant::now();
    let a1 = baseline(iters);
    let dt_a1 = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let b1 = optimized(iters);
    let dt_b1 = t1.elapsed().as_secs_f64();

    let t2 = Instant::now();
    let a2 = baseline(iters);
    let dt_a2 = t2.elapsed().as_secs_f64();

    let t3 = Instant::now();
    let b2 = optimized(iters);
    let dt_b2 = t3.elapsed().as_secs_f64();

    assert_ne!(a1, 0, "{name}: zero checksum");
    assert_eq!(a1, b1, "{name}: pair 1 checksum mismatch");
    assert_eq!(a2, b2, "{name}: pair 2 checksum mismatch");

    let mean_a = (dt_a1 + dt_a2) * 0.5;
    let mean_b = (dt_b1 + dt_b2) * 0.5;
    let speedup = mean_a / mean_b.max(1e-9);
    eprintln!(
        "[ABAB] {name:<24} A={:.3}ms B={:.3}ms speedup={speedup:.2}x (chk={b1:#018x})",
        mean_a * 1e3,
        mean_b * 1e3
    );
}

fn fnv_rot(acc: u64, bytes: &[u8]) -> u64 {
    let mut h = acc.rotate_left(7) ^ (bytes.len() as u64);
    for &b in bytes.iter().take(64) {
        h = h.wrapping_mul(1099511628211).wrapping_add(u64::from(b));
    }
    h
}

#[test]
fn paired_abab_benchmarks() {
    // 1. Driver JSON request parsing (DOM vs single-pass borrowed cursor).
    let install_payload =
        r#"{"name":"usb-uvc-cam","revision":4,"elf_sha256":"0123456789abcdef0123456789abcdef"}"#;
    let call_payload =
        r#"{"name":"usb-serial","payload":"AT+CGMI\\r\\n","payload_hex":"41540d0a"}"#;
    bench_abab(
        "driver_json_parse",
        4_000,
        |n| {
            let mut chk = 0x1234_5678_9abc_def0u64;
            for _ in 0..n {
                let i = ref_parse_install(black_box(install_payload)).unwrap();
                let c = ref_parse_service_call(black_box(call_payload)).unwrap();
                chk = fnv_rot(chk, i.name.as_bytes())
                    .wrapping_add(u64::from(i.expected_rev.unwrap()));
                chk = fnv_rot(chk, c.name.as_bytes());
                chk = fnv_rot(chk, c.payload.as_deref().unwrap().as_bytes());
            }
            chk
        },
        |n| {
            let mut scratch = String::with_capacity(256);
            let mut chk = 0x1234_5678_9abc_def0u64;
            for _ in 0..n {
                let i =
                    parse_driver_install_request(black_box(install_payload), &mut scratch).unwrap();
                chk = fnv_rot(chk, i.name.as_bytes())
                    .wrapping_add(u64::from(i.expected_rev.unwrap()));
                let c = parse_driver_service_call_request(black_box(call_payload), &mut scratch)
                    .unwrap();
                chk = fnv_rot(chk, c.name.as_bytes());
                chk = fnv_rot(chk, c.payload.unwrap().as_bytes());
            }
            chk
        },
    );

    // 2. vr_host POST /vr/stream JSON apply (DOM + format! vs zero-DOM).
    let stream_payload =
        r#"{"scale_pct":125,"fps":120,"bitrate_mbps":200,"codec":"hevc","predict_poses":true}"#;
    bench_abab(
        "vr_stream_config_json",
        4_000,
        |n| {
            let mut prefs = StreamPreferences::new();
            let mut chk = 0x5555_6666_7777_8888u64;
            for _ in 0..n {
                ref_apply_vr_stream_config(black_box(stream_payload), &mut prefs).unwrap();
                chk = chk
                    .rotate_left(5)
                    .wrapping_add(u64::from(prefs.refresh_hz))
                    .wrapping_add(u64::from(prefs.scale_pct));
            }
            chk
        },
        |n| {
            let mut prefs = StreamPreferences::new();
            let mut scratch = String::with_capacity(256);
            let mut chk = 0x5555_6666_7777_8888u64;
            for _ in 0..n {
                apply_vr_stream_config_json(black_box(stream_payload), &mut scratch, &mut prefs)
                    .unwrap();
                chk = chk
                    .rotate_left(5)
                    .wrapping_add(u64::from(prefs.refresh_hz))
                    .wrapping_add(u64::from(prefs.scale_pct));
            }
            chk
        },
    );

    // 3. vr_host RecommendState::Ready JSON formatting (BTreeMap DOM vs streaming writer).
    let rec = VrRecommendStateView::Ready {
        measurements: "USB3 5.0 Gbps | 120Hz | encode 1.9ms",
        reaction: VrRecommendPresetView {
            title: "Extra reaction",
            summary: "120 Hz · 150 Mbps HEVC",
            fps: 120,
            stream_codec: "hevc",
            foveation_level: "medium",
            mbps: 150,
            ten_bit: true,
            game_scale: 1.0,
            game_msaa_limit: 2,
        },
        clarity: VrRecommendPresetView {
            title: "Extra clarity",
            summary: "90 Hz · 220 Mbps EAC",
            fps: 90,
            stream_codec: "eac",
            foveation_level: "high",
            mbps: 220,
            ten_bit: false,
            game_scale: 1.25,
            game_msaa_limit: 4,
        },
    };
    bench_abab(
        "vr_recommend_json",
        3_000,
        |n| {
            let mut chk = 0x9999_aaaa_bbbb_ccccu64;
            for _ in 0..n {
                let s = ref_recommend_json(black_box(&rec));
                chk = fnv_rot(chk, s.as_bytes());
            }
            chk
        },
        |n| {
            let mut out = String::with_capacity(1024);
            let mut chk = 0x9999_aaaa_bbbb_ccccu64;
            for _ in 0..n {
                out.clear();
                write_vr_recommend_state_json_into(&mut out, black_box(&rec));
                chk = fnv_rot(chk, out.as_bytes());
            }
            chk
        },
    );

    // 4. build_service ELF64 relocatable probe object builder (6 Vecs vs 1 reused buffer).
    let text = [0x90u8; 96];
    let rodata = *b"cranos-native-probe-rodata-payload\0";
    let syms = [
        ("_start", 0x12u8, 3u16, 0u64, 96u64),
        ("banner", 0x01, 4, 0, 35),
        ("helper", 0x10, 0, 0, 0),
    ];
    let relas = [(12u64, 2u32, 2u32, -4i64), (40, 3, 4, -4)];
    bench_abab(
        "build_probe_elf64",
        5_000,
        |n| {
            let mut chk = 0x0f0e_0d0c_0b0a_0908u64;
            for _ in 0..n {
                let elf = ref_build_probe_elf64_rel(
                    black_box(&text),
                    black_box(&rodata),
                    black_box(&syms),
                    black_box(&relas),
                );
                chk = fnv_rot(chk, &elf);
            }
            chk
        },
        |n| {
            let mut elf = Vec::with_capacity(1024);
            let mut chk = 0x0f0e_0d0c_0b0a_0908u64;
            for _ in 0..n {
                build_probe_elf64_rel_into(
                    black_box(&text),
                    black_box(&rodata),
                    black_box(&syms),
                    black_box(&relas),
                    &mut elf,
                );
                chk = fnv_rot(chk, &elf);
            }
            chk
        },
    );

    // 5. build_service compiler log capture (String::from_utf8_lossy vs zero-alloc streaming).
    let log_sample = b"note: compiling cranos-probe v0.1.0\nwarning: unused\xffitem   \n";
    bench_abab(
        "build_compiler_log",
        10_000,
        |n| {
            let mut dst = String::with_capacity(16 * 1024);
            let mut chk = 0x1111_2222_3333_4444u64;
            for i in 0..n {
                if i % 64 == 0 {
                    dst.clear();
                }
                ref_append_compiler_log(&mut dst, black_box(log_sample), 16 * 1024);
                chk = fnv_rot(chk, &dst.as_bytes()[dst.len().saturating_sub(16)..]);
            }
            chk
        },
        |n| {
            let mut dst = String::with_capacity(16 * 1024);
            let mut chk = 0x1111_2222_3333_4444u64;
            for i in 0..n {
                if i % 64 == 0 {
                    dst.clear();
                }
                append_capped_compiler_log_into(&mut dst, black_box(log_sample), 16 * 1024);
                chk = fnv_rot(chk, &dst.as_bytes()[dst.len().saturating_sub(16)..]);
            }
            chk
        },
    );

    // 6. CranDesk wire encoding + ByteBufPool reuse check (parity & throughput).
    let action = InputAction::Key {
        key: WireKey::Space,
        pressed: true,
        modifiers: 0,
    };
    bench_abab(
        "crandesk_wire_into_pool",
        5_000,
        |n| {
            let mut chk = 0x7777_1111_2222_3333u64;
            let mut scratch = Vec::new();
            for i in 0..n {
                let mut pkt = Vec::new();
                encode_client_hello_into(
                    "CranOS",
                    0x3,
                    &[],
                    CodecMode::Tiles,
                    60,
                    30_000_000,
                    &[9; 32],
                    &mut pkt,
                );
                chk = fnv_rot(chk, &pkt);
                encode_input_datagram_into(i as u32, 42, &action, &mut scratch);
                chk = fnv_rot(chk, &scratch);
            }
            chk
        },
        |n| {
            let mut chk = 0x7777_1111_2222_3333u64;
            let mut pool = ByteBufPool::new(4, 256);
            let mut scratch = Vec::with_capacity(256);
            for i in 0..n {
                encode_client_hello_into(
                    "CranOS",
                    0x3,
                    &[],
                    CodecMode::Tiles,
                    60,
                    30_000_000,
                    &[9; 32],
                    &mut scratch,
                );
                let pkt = pool.take_copy(&scratch);
                chk = fnv_rot(chk, &pkt);
                pool.recycle(pkt);
                encode_input_datagram_into(i as u32, 42, &action, &mut scratch);
                chk = fnv_rot(chk, &scratch);
            }
            chk
        },
    );

    // 7. vr_host status notice + metrics (format! vs pre-sized _into).
    bench_abab(
        "vr_notice_and_metrics",
        5_000,
        |n| {
            let mut chk = 0x2468_ace0_1357_9bdfu64;
            for i in 0..n {
                let a = format!(
                    "Stream updated: {}x{} per eye @ {} Hz, {} Mbps {}.",
                    1680, 1760, 120, 200, "HEVC"
                );
                let b = format!(
                    "backend=native layout={} rustc_slices={} rustc_peak_mib={} ld_slices={} ld_peak_mib={} worker_allocated_after={} arena_bytes_after={}{}",
                    "standalone", i, 32, 2, 8, 4096, 8192, ""
                );
                let t = ref_format_window_title(Some("Beat Saber"), Some("Steam"), i as u32);
                chk = fnv_rot(chk, a.as_bytes());
                chk = fnv_rot(chk, b.as_bytes());
                chk = fnv_rot(chk, t.as_bytes());
            }
            chk
        },
        |n| {
            let mut chk = 0x2468_ace0_1357_9bdfu64;
            let mut buf = String::with_capacity(256);
            let mut title = String::with_capacity(64);
            for i in 0..n {
                buf.clear();
                write_vr_stream_notice_into(&mut buf, false, 1680, 1760, 120, 200, "HEVC");
                chk = fnv_rot(chk, buf.as_bytes());
                buf.clear();
                write_native_build_metrics_into(
                    "standalone",
                    i as u64,
                    32 << 20,
                    2,
                    8 << 20,
                    4096,
                    8192,
                    "",
                    &mut buf,
                );
                chk = fnv_rot(chk, buf.as_bytes());
                write_vr_window_title_into(&mut title, Some("Beat Saber"), Some("Steam"), i as u32);
                chk = fnv_rot(chk, title.as_bytes());
            }
            chk
        },
    );

    let _ = MouseButton::Left;
}
