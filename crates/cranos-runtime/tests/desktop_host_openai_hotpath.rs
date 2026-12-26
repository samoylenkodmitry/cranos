use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::desktop_host_openai_hotpath::{
    CatalogReply, ControlOwnerKind, INLINE_WINDOW_DESC_REFS, JsonArena, JsonRef, LiveContainerView,
    WindowDescRefBuf, clamp_window_rect_px, is_valid_json_value, load_limited_lines_into,
    parse_app_id_index, parse_canonical_linux_subject, parse_qwen_xml_tool_call_into,
    parse_snap_zone_index, push_u64_hex_prefixed, resolve_container_action_direct,
    truncate_utf8_chars_in_place, truncate_utf8_chars_slice, write_catalog_action_reply_into,
    write_control_owner_into, write_editor_status_into, write_parent_dir_into, write_ring3_ok_into,
    write_terminal_ls_entry_into, write_tool_call_id_into,
};
use cranos_runtime::host_desktop::{
    CatalogItem, CatalogKind, ContainerCommand, ContainerPersistence, DisplayRectPx,
    HostDesktopPolicy, RunningContainer, WindowDescriptor, WindowDescriptorRef, WindowIdentity,
};
use cranos_runtime::openai_sse::{push_json_escape_strict, push_u64_dec};
use cranos_runtime::surface::Binding;

struct CountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static REALLOCS: Cell<usize> = const { Cell::new(0) };
    static BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNTING.with(|c| {
            if c.get() {
                ALLOCS.with(|a| a.set(a.get() + 1));
                BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        COUNTING.with(|c| {
            if c.get() {
                REALLOCS.with(|r| r.set(r.get() + 1));
                BYTES.with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    ALLOCS.with(|a| a.set(0));
    REALLOCS.with(|r| r.set(0));
    BYTES.with(|b| b.set(0));
    COUNTING.with(|c| c.set(true));
    let res = f();
    COUNTING.with(|c| c.set(false));
    let a = ALLOCS.with(Cell::get);
    let r = REALLOCS.with(Cell::get);
    let b = BYTES.with(Cell::get);
    (res, a, r, b)
}

#[derive(Clone, Debug)]
enum LegacyJsonVal {
    Null,
    Bool(bool),
    Num(f64, String),
    Str(String),
    Arr(Vec<LegacyJsonVal>),
    Obj(Vec<(String, LegacyJsonVal)>),
}

impl LegacyJsonVal {
    fn field(&self, key: &str) -> Option<&LegacyJsonVal> {
        match self {
            LegacyJsonVal::Obj(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            LegacyJsonVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            LegacyJsonVal::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            LegacyJsonVal::Num(n, _) => Some(*n),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match self {
            LegacyJsonVal::Num(_, raw) => raw.parse::<u64>().ok(),
            _ => None,
        }
    }

    fn as_arr(&self) -> Option<&[LegacyJsonVal]> {
        match self {
            LegacyJsonVal::Arr(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    fn to_compact_json(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    fn write_json(&self, out: &mut String) {
        match self {
            LegacyJsonVal::Null => out.push_str("null"),
            LegacyJsonVal::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            LegacyJsonVal::Num(_, raw) => out.push_str(raw),
            LegacyJsonVal::Str(s) => {
                out.push('"');
                push_json_escape_strict(out, s);
                out.push('"');
            }
            LegacyJsonVal::Arr(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_json(out);
                }
                out.push(']');
            }
            LegacyJsonVal::Obj(entries) => {
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push('"');
                    push_json_escape_strict(out, k);
                    out.push_str("\":");
                    v.write_json(out);
                }
                out.push('}');
            }
        }
    }
}

struct LegacyJsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> LegacyJsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\n' | b'\r' | b'\t' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_val(&mut self, depth: usize) -> Option<LegacyJsonVal> {
        if depth > 48 {
            return None;
        }
        self.skip_ws();
        match self.peek()? {
            b'"' => self.parse_str().map(LegacyJsonVal::Str),
            b'{' => self.parse_obj(depth + 1),
            b'[' => self.parse_arr(depth + 1),
            b't' => self
                .consume_lit(b"true")
                .then_some(LegacyJsonVal::Bool(true)),
            b'f' => self
                .consume_lit(b"false")
                .then_some(LegacyJsonVal::Bool(false)),
            b'n' => self.consume_lit(b"null").then_some(LegacyJsonVal::Null),
            b'-' | b'0'..=b'9' => self.parse_num(),
            _ => None,
        }
    }

    fn consume_lit(&mut self, lit: &[u8]) -> bool {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            true
        } else {
            false
        }
    }

    fn parse_hex4(&mut self) -> Option<u16> {
        if self.pos + 4 > self.bytes.len() {
            return None;
        }
        let s = core::str::from_utf8(&self.bytes[self.pos..self.pos + 4]).ok()?;
        let v = u16::from_str_radix(s, 16).ok()?;
        self.pos += 4;
        Some(v)
    }

    fn parse_str(&mut self) -> Option<String> {
        if self.peek() != Some(b'"') {
            return None;
        }
        self.pos += 1;
        let fast_start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                let s = core::str::from_utf8(&self.bytes[fast_start..self.pos]).ok()?;
                self.pos += 1;
                return Some(String::from(s));
            }
            if b == b'\\' {
                break;
            }
            self.pos += 1;
        }
        let mut out = String::with_capacity((self.pos - fast_start) + 16);
        if self.pos > fast_start {
            let prefix = core::str::from_utf8(&self.bytes[fast_start..self.pos]).ok()?;
            out.push_str(prefix);
        }
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Some(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self.bytes.get(self.pos)?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0C'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let u1 = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&u1)
                            && self.bytes.get(self.pos..self.pos + 2) == Some(b"\\u")
                        {
                            self.pos += 2;
                            let u2 = self.parse_hex4()?;
                            if (0xDC00..=0xDFFF).contains(&u2) {
                                let cp =
                                    0x10000 + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                                out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                            } else {
                                out.push('\u{FFFD}');
                            }
                        } else {
                            out.push(char::from_u32(u1 as u32).unwrap_or('\u{FFFD}'));
                        }
                    }
                    other => out.push(other as char),
                }
                continue;
            }
            let start = self.pos;
            while self.pos < self.bytes.len()
                && self.bytes[self.pos] != b'"'
                && self.bytes[self.pos] != b'\\'
            {
                self.pos += 1;
            }
            let chunk = core::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
            out.push_str(chunk);
        }
        None
    }

    fn parse_num(&mut self) -> Option<LegacyJsonVal> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let raw = core::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
        let n = raw.parse::<f64>().ok()?;
        Some(LegacyJsonVal::Num(n, String::from(raw)))
    }

    fn parse_arr(&mut self, depth: usize) -> Option<LegacyJsonVal> {
        self.pos += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Some(LegacyJsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_val(depth)?);
            self.skip_ws();
            match self.peek()? {
                b',' => self.pos += 1,
                b']' => {
                    self.pos += 1;
                    return Some(LegacyJsonVal::Arr(items));
                }
                _ => return None,
            }
        }
    }

    fn parse_obj(&mut self, depth: usize) -> Option<LegacyJsonVal> {
        self.pos += 1;
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Some(LegacyJsonVal::Obj(entries));
        }
        loop {
            self.skip_ws();
            let key = self.parse_str()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return None;
            }
            self.pos += 1;
            let val = self.parse_val(depth)?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek()? {
                b',' => self.pos += 1,
                b'}' => {
                    self.pos += 1;
                    return Some(LegacyJsonVal::Obj(entries));
                }
                _ => return None,
            }
        }
    }
}

fn legacy_parse_json(input: &str) -> Option<LegacyJsonVal> {
    let mut p = LegacyJsonParser::new(input);
    let v = p.parse_val(0)?;
    p.skip_ws();
    Some(v)
}

fn legacy_parse_qwen_xml_tool_call(trimmed: &str) -> Option<(String, String)> {
    let fpos = trimmed.find("<function=")?;
    let after = &trimmed[fpos + 10..];
    let gt = after.find('>')?;
    let name = after[..gt].trim();
    if name.is_empty() {
        return None;
    }
    let end = after.find("</function>").unwrap_or(after.len());
    let mut cursor = &after[gt + 1..end];
    let mut json = String::from("{");
    let mut first = true;
    while let Some(ppos) = cursor.find("<parameter=") {
        let pafter = &cursor[ppos + 11..];
        let Some(pgt) = pafter.find('>') else {
            break;
        };
        let pkey = pafter[..pgt].trim();
        let val_area = &pafter[pgt + 1..];
        let (raw_val, rest) = if let Some(pend) = val_area.find("</parameter>") {
            (&val_area[..pend], &val_area[pend + 12..])
        } else {
            (val_area, "")
        };
        let val = raw_val.strip_prefix('\n').unwrap_or(raw_val);
        let val = val.strip_suffix('\n').unwrap_or(val);
        if !first {
            json.push(',');
        }
        first = false;
        json.push('"');
        push_json_escape_strict(&mut json, pkey);
        json.push_str("\":");
        let vt = val.trim();
        let is_typed_json = (vt == "true" || vt == "false" || vt == "null")
            || ((vt.starts_with('{') && vt.ends_with('}'))
                || (vt.starts_with('[') && vt.ends_with(']')))
                && legacy_parse_json(vt).is_some()
            || (!vt.is_empty()
                && (vt.starts_with('-') || vt.as_bytes()[0].is_ascii_digit())
                && !(vt.len() > 1 && vt.starts_with('0') && vt.as_bytes()[1].is_ascii_digit())
                && vt.parse::<f64>().is_ok());
        if is_typed_json {
            json.push_str(vt);
        } else {
            json.push('"');
            push_json_escape_strict(&mut json, val);
            json.push('"');
        }
        cursor = rest;
    }
    json.push('}');
    Some((String::from(name), json))
}

fn legacy_parent_dir(path: &str, vol_kind: Option<&str>) -> String {
    let trimmed = path.trim().trim_end_matches('/');
    if trimmed.is_empty() || trimmed == "/ram" || trimmed == "/esp0" || trimmed == "/data" {
        return String::from(path);
    }
    if matches!(vol_kind, Some("data" | "esp")) && trimmed.matches('/').count() <= 1 {
        return format!("{}/", trimmed);
    }
    if let Some((vol, rel)) = trimmed.split_once(':') {
        let r = rel.trim_end_matches('/');
        if r.is_empty() {
            return format!("{}:/", vol);
        }
        return match r.rfind('/') {
            Some(0) | None => format!("{}:/", vol),
            Some(i) => format!("{}:{}", vol, &r[..i]),
        };
    }
    if vol_kind == Some("ntfs") && trimmed.matches('/').count() <= 1 {
        return format!("{}/", trimmed);
    }
    match trimmed.rfind('/') {
        Some(0) | None => String::from("/"),
        Some(i) => String::from(&trimmed[..i]),
    }
}

fn legacy_app_id_parse(s: &str) -> Option<usize> {
    match s.trim().to_ascii_lowercase().as_str() {
        "chat" | "ai" => Some(0),
        "kiwix" | "zim" | "wiki" => Some(1),
        "files" | "fs" | "search" => Some(2),
        "editor" | "code" | "ide" | "studio" => Some(3),
        "web" | "browser" => Some(4),
        "models" | "model" | "gpu" => Some(5),
        "triage" | "system" | "sys" | "hw" | "diagnostics" => Some(6),
        "terminal" | "term" | "console" | "script" => Some(7),
        "apps" | "compose" | "composeapp" | "compose_app" => Some(8),
        "guest" | "linux" => Some(9),
        "vr" | "cranvr" | "quest" => Some(10),
        _ => None,
    }
}

fn legacy_snap_zone_parse(s: &str) -> Option<u8> {
    match s.trim().to_ascii_lowercase().as_str() {
        "left" | "l" => Some(0),
        "right" | "r" => Some(1),
        "max" | "maximize" | "full" | "top" => Some(2),
        "tl" | "top_left" | "topleft" => Some(3),
        "tr" | "top_right" | "topright" => Some(4),
        "bl" | "bottom_left" | "bottomleft" => Some(5),
        "br" | "bottom_right" | "bottomright" => Some(6),
        _ => None,
    }
}

const SAMPLE_OPENAI_REQUEST: &str = r#"{
  "model": "qwen4-35b-a3b-q2_k",
  "stream": true,
  "stream_options": { "include_usage": true },
  "temperature": 0.65,
  "top_p": 0.92,
  "max_completion_tokens": 1024,
  "seed": 424242,
  "stop": ["<|im_end|>", "\nUser:"],
  "chat_template_kwargs": { "enable_thinking": false },
  "reasoning_effort": "medium",
  "messages": [
    { "role": "system", "content": "You are CranOS assistant.\nKeep answers concise." },
    { "role": "user", "content": [{ "type": "text", "text": "Inspect GPU & disk \uD83D\uDE80" }, " now"] },
    {
      "role": "assistant",
      "content": "",
      "reasoning_content": "Let us check hardware telemetry first.",
      "tool_calls": [
        {
          "id": "call_1_0",
          "type": "function",
          "function": {
            "name": "read_file",
            "arguments": "{\"path\":\"/esp0/EFI/BOOT/config.toml\",\"limit\":128}"
          }
        }
      ]
    },
    { "role": "tool", "tool_call_id": "call_1_0", "content": "ok=true\nmode=\"gpu\"" }
  ],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "read_file",
        "description": "Read a text file from CranOS storage",
        "parameters": {
          "type": "object",
          "properties": {
            "path": { "type": "string", "description": "Absolute or volume path" },
            "limit": { "type": "integer", "minimum": 1, "maximum": 4096 }
          },
          "required": ["path"]
        }
      }
    },
    {
      "type": "function",
      "function": {
        "name": "run_script",
        "description": "Execute CranScript snippet safely",
        "parameters": {
          "type": "object",
          "properties": {
            "code": { "type": "string" },
            "timeout_ms": { "type": "integer" }
          },
          "required": ["code"]
        }
      }
    }
  ]
}"#;

const SAMPLE_QWEN_XML_TOOL: &str = "<function=search_files>\n<parameter=query>\nGPU \"RTX 2070\" \\ status\n</parameter>\n<parameter=limit>\n25\n</parameter>\n<parameter=recursive>\ntrue\n</parameter>\n<parameter=filters>\n{\"ext\":[\"rs\",\"toml\"],\"max_kb\":512}\n</parameter>\n<parameter=zip_code>\n00742\n</parameter>\n</function>";

#[test]
fn openai_json_arena_and_tool_call_parity() {
    let legacy = legacy_parse_json(SAMPLE_OPENAI_REQUEST).expect("legacy json parse");
    let mut arena = JsonArena::with_capacity_for(SAMPLE_OPENAI_REQUEST.len());
    let fast = arena
        .parse(SAMPLE_OPENAI_REQUEST)
        .expect("arena json parse");

    let mut fast_compact = String::with_capacity(SAMPLE_OPENAI_REQUEST.len());
    fast.write_compact_json_into(&mut fast_compact);
    assert_eq!(fast_compact, legacy.to_compact_json());

    assert_eq!(
        fast.field("model").and_then(JsonRef::as_str),
        legacy.field("model").and_then(LegacyJsonVal::as_str)
    );
    assert_eq!(
        fast.field("stream").and_then(JsonRef::as_bool),
        legacy.field("stream").and_then(LegacyJsonVal::as_bool)
    );
    assert_eq!(
        fast.field("temperature").and_then(JsonRef::as_f64),
        legacy.field("temperature").and_then(LegacyJsonVal::as_f64)
    );
    assert_eq!(
        fast.field("max_completion_tokens")
            .and_then(JsonRef::as_u64),
        legacy
            .field("max_completion_tokens")
            .and_then(LegacyJsonVal::as_u64)
    );
    assert_eq!(
        fast.field("seed").and_then(JsonRef::as_u64),
        legacy.field("seed").and_then(LegacyJsonVal::as_u64)
    );
    assert_eq!(
        fast.field("messages").and_then(JsonRef::arr_len),
        legacy
            .field("messages")
            .and_then(LegacyJsonVal::as_arr)
            .map(<[_]>::len)
    );
    let user_msg = fast
        .field("messages")
        .and_then(JsonRef::arr_iter)
        .unwrap()
        .nth(1)
        .unwrap();
    let user_part0 = user_msg
        .field("content")
        .and_then(JsonRef::arr_iter)
        .unwrap()
        .next()
        .unwrap();
    assert_eq!(
        user_part0.field("text").and_then(JsonRef::as_str),
        Some("Inspect GPU & disk 🚀")
    );

    // Duplicate keys: first occurrence must win identically to LegacyJsonVal::field.
    let dup = r#"{"a":1,"a":2,"b":"\uD800","c":"\uD83D\u0041","d":"\/\\\b\f\n\r\t\"","e":"\q"}"#;
    let l_dup = legacy_parse_json(dup).unwrap();
    let f_dup = arena.parse(dup).unwrap();
    assert_eq!(
        f_dup.field("a").and_then(JsonRef::as_u64),
        l_dup.field("a").and_then(LegacyJsonVal::as_u64)
    );
    for key in ["b", "c", "d", "e"] {
        assert_eq!(
            f_dup.field(key).and_then(JsonRef::as_str),
            l_dup.field(key).and_then(LegacyJsonVal::as_str),
            "key {key}"
        );
    }

    // Qwen4 XML tool call parity + tool-call ID parity.
    let (legacy_name, legacy_args) = legacy_parse_qwen_xml_tool_call(SAMPLE_QWEN_XML_TOOL).unwrap();
    let mut fast_args = String::new();
    let fast_name = parse_qwen_xml_tool_call_into(SAMPLE_QWEN_XML_TOOL, &mut fast_args).unwrap();
    assert_eq!(fast_name, legacy_name);
    assert_eq!(fast_args, legacy_args);

    let mut id_buf = String::new();
    for (prefix, idx) in [(0u64, 0usize), (42, 7), (u64::MAX, 12345)] {
        write_tool_call_id_into(&mut id_buf, prefix, idx);
        assert_eq!(id_buf, format!("call_{}_{}", prefix, idx));
    }
}

#[test]
fn desktop_bridge_and_ui_hotpath_parity() {
    // AppId & SnapZone zero-alloc parsers vs legacy to_ascii_lowercase.
    let app_cases = [
        "chat",
        " AI ",
        "Kiwix",
        "ZIM",
        "wiki",
        "Files",
        "fs",
        "search",
        "EDITOR",
        "code",
        "ide",
        "studio",
        "Web",
        "browser",
        "models",
        "model",
        "GPU",
        "triage",
        "system",
        "sys",
        "hw",
        "diagnostics",
        "terminal",
        "term",
        "console",
        "script",
        "apps",
        "compose",
        "composeapp",
        "compose_app",
        "guest",
        "LINUX",
        "vr",
        "CranVR",
        "quest",
        "unknown",
        "",
    ];
    for case in app_cases {
        assert_eq!(
            parse_app_id_index(case),
            legacy_app_id_parse(case),
            "{case}"
        );
    }

    let snap_cases = [
        "left",
        " L ",
        "right",
        "R",
        "max",
        "MAXIMIZE",
        "full",
        "top",
        "tl",
        "top_left",
        "topleft",
        "tr",
        "top_right",
        "topright",
        "bl",
        "bottom_left",
        "bottomleft",
        "br",
        "bottom_right",
        "bottomright",
        "center",
        "",
    ];
    for case in snap_cases {
        assert_eq!(
            parse_snap_zone_index(case),
            legacy_snap_zone_parse(case),
            "{case}"
        );
    }

    // parent_dir parity across all volume classes.
    let path_cases = [
        ("", None),
        ("/", None),
        ("/ram", None),
        ("/ram/", None),
        ("/esp0", Some("esp")),
        ("/esp0/EFI/BOOT", Some("esp")),
        ("/data", Some("data")),
        ("/data/models", Some("data")),
        ("/data/models/qwen", Some("data")),
        ("vol0:", None),
        ("vol0:/", None),
        ("vol0:/etc", None),
        ("vol0:/etc/cranos/conf", None),
        ("/ntfs0", Some("ntfs")),
        ("/ntfs0/Windows/System32", Some("ntfs")),
        ("/var/log/boot.log", None),
    ];
    let mut parent_buf = String::new();
    for (path, vk) in path_cases {
        write_parent_dir_into(&mut parent_buf, path, vk);
        assert_eq!(parent_buf, legacy_parent_dir(path, vk), "{path:?}");
    }

    // Code Studio lines + status + UTF-8 truncation + terminal ls + Ring-3 + owner + catalog replies.
    let src = "line0\nline1\nline2\nline3\nline4";
    let mut code_buf = String::new();
    let count = load_limited_lines_into(&mut code_buf, src, 3);
    assert_eq!(count, 3);
    assert_eq!(code_buf, "line0\nline1\nline2");

    let mut status_buf = String::new();
    write_editor_status_into(&mut status_buf, count, true);
    assert_eq!(status_buf, "3 lines (x86)");
    write_editor_status_into(&mut status_buf, 12, false);
    assert_eq!(status_buf, "12 lines (script)");

    let utf8_msg = "Привет 🚀 世界 abcdef";
    for limit in [0, 1, 6, 8, 12, 100] {
        let expected: String = utf8_msg.chars().take(limit).collect();
        assert_eq!(truncate_utf8_chars_slice(utf8_msg, limit), expected);
        let mut owned = String::from(utf8_msg);
        truncate_utf8_chars_in_place(&mut owned, limit);
        assert_eq!(owned, expected);
    }

    let mut ls_buf = String::new();
    write_terminal_ls_entry_into(&mut ls_buf, "EFI", true, 0);
    write_terminal_ls_entry_into(&mut ls_buf, "kernel.elf", false, 987_654);
    assert_eq!(ls_buf, "[DIR]  EFI/\n[FILE] kernel.elf (987654 B)\n");

    let mut r3_buf = String::new();
    for (rax, ns) in [(0u64, 0u64), (42, 1234), (0xDEAD_BEEF_CAFE_BABE, 999_999)] {
        write_ring3_ok_into(&mut r3_buf, rax, ns);
        assert_eq!(
            r3_buf,
            format!("Ring-3 W^X OK: RAX={} ({:#x}) in {} ns", rax, rax, ns)
        );
    }

    let mut owner_buf = String::new();
    write_control_owner_into(&mut owner_buf, ControlOwnerKind::Guest(77));
    assert_eq!(owner_buf, "guest:77");
    write_control_owner_into(&mut owner_buf, ControlOwnerKind::App(19));
    assert_eq!(owner_buf, "app:19");
    write_control_owner_into(&mut owner_buf, ControlOwnerKind::Desktop("chat"));
    assert_eq!(owner_buf, "desktop:chat");
    write_control_owner_into(&mut owner_buf, ControlOwnerKind::Shell);
    assert_eq!(owner_buf, "shell");

    let mut reply_buf = String::new();
    write_catalog_action_reply_into(&mut reply_buf, CatalogReply::Opened("AI Chat"));
    assert_eq!(reply_buf, "Opened AI Chat");
    write_catalog_action_reply_into(&mut reply_buf, CatalogReply::Closed("Terminal"));
    assert_eq!(reply_buf, "Closed Terminal");
    write_catalog_action_reply_into(&mut reply_buf, CatalogReply::StartingSaved("Firefox"));
    assert_eq!(reply_buf, "Starting Firefox (Saved)");
    write_catalog_action_reply_into(&mut reply_buf, CatalogReply::StartingTemporary("Chrome"));
    assert_eq!(reply_buf, "Starting Chrome (Temporary)");
    write_catalog_action_reply_into(&mut reply_buf, CatalogReply::SwitchedWorkspace(0));
    assert_eq!(reply_buf, "Switched to workspace 1");
    write_catalog_action_reply_into(&mut reply_buf, CatalogReply::SwitchedWorkspace(9));
    assert_eq!(reply_buf, "Switched to workspace 2");

    // Direct container action resolution parity against CatalogItem::resolve_container_action.
    let persistences = [
        ContainerPersistence::SavedAvailable,
        ContainerPersistence::SavedInUse,
        ContainerPersistence::TemporaryOnly,
    ];
    let live = [
        LiveContainerView {
            app_index: Some(1),
            binding: Binding {
                instance: 10,
                surface: 2,
            },
        },
        LiveContainerView {
            app_index: None,
            binding: Binding {
                instance: 99,
                surface: 1,
            },
        },
    ];
    let mut legacy_catalog = Vec::new();
    for (idx, &p) in persistences.iter().enumerate() {
        let mut id = String::from("linux:");
        push_u64_dec(&mut id, idx as u64);
        let running = if idx == 1 {
            Some(RunningContainer {
                binding: live[0].binding,
                saved: true,
            })
        } else {
            None
        };
        legacy_catalog.push(CatalogItem {
            id,
            title: format!("App{idx}"),
            detail: String::from(CatalogItem::container_detail(p, running)),
            kind: CatalogKind::Container {
                persistence: p,
                running,
            },
        });
    }
    let actions = [
        "cranos.open",
        "cranos.open_temp",
        "cranos.focus",
        "cranos.close",
        "cranos.other",
    ];
    let subjects = [
        "linux:0",
        "linux:1",
        "linux:2",
        "linux:3",
        "linux:01",
        "linux:+0",
        "linux:",
        "surface:10:2",
        "surface:99:1",
        "surface:10:9",
        "bad",
    ];
    for action in actions {
        for subject in subjects {
            let expected = CatalogItem::resolve_container_action(action, subject, &legacy_catalog);
            let actual = resolve_container_action_direct(
                action,
                subject,
                persistences.len(),
                &live,
                |idx| persistences[idx] == ContainerPersistence::SavedAvailable,
            );
            assert_eq!(actual, expected, "action={action} subject={subject}");
        }
    }

    // WindowDescRefBuf + sync_windows_refs parity against Vec<WindowDescriptor> + sync_windows.
    let mut pol_legacy = HostDesktopPolicy::new();
    let mut pol_fast = HostDesktopPolicy::new();
    let mut legacy_descs = Vec::new();
    let mut fast_descs = WindowDescRefBuf::new();
    for i in 0..40usize {
        let bounds = clamp_window_rect_px(
            (i * 17) as f32,
            (i * 11) as f32,
            400.0,
            300.0,
            30.0,
            1920,
            1080,
        )
        .unwrap();
        let identity = WindowIdentity::Native {
            app_index: (i % 10) as u8,
            open_gen: (i + 1) as u64,
        };
        legacy_descs.push(WindowDescriptor {
            identity,
            title: String::from("AI Chat"),
            owner: String::from("CranOS"),
            bounds,
            isolated_surface: false,
        });
        fast_descs.push(WindowDescriptorRef {
            identity,
            title: "AI Chat",
            owner: "CranOS",
            bounds,
            isolated_surface: false,
        });
    }
    assert!(fast_descs.as_slice().len() > INLINE_WINDOW_DESC_REFS);
    pol_legacy.sync_windows(&legacy_descs);
    pol_fast.sync_windows_refs(fast_descs.as_slice());
    assert_eq!(pol_fast.windows(), pol_legacy.windows());
}

#[test]
fn steady_state_zero_alloc_canary_10000_cycles() {
    let mut arena = JsonArena::with_capacity_for(SAMPLE_OPENAI_REQUEST.len());
    let mut compact_out = String::with_capacity(SAMPLE_OPENAI_REQUEST.len() * 2);
    let mut args_out = String::with_capacity(512);
    let mut scratch = String::with_capacity(256);
    let mut policy = HostDesktopPolicy::new();

    // Warm up backing buffers once.
    {
        let root = arena.parse(SAMPLE_OPENAI_REQUEST).unwrap();
        root.write_compact_json_into(&mut compact_out);
        let _ = parse_qwen_xml_tool_call_into(SAMPLE_QWEN_XML_TOOL, &mut args_out);
        let mut descs = WindowDescRefBuf::new();
        for i in 0..6u64 {
            descs.push(WindowDescriptorRef {
                identity: WindowIdentity::Native {
                    app_index: i as u8,
                    open_gen: i + 1,
                },
                title: "AI Chat",
                owner: "CranOS",
                bounds: clamp_window_rect_px(
                    (i * 40) as f32,
                    (i * 20) as f32,
                    800.0,
                    600.0,
                    30.0,
                    1920,
                    1080,
                )
                .unwrap(),
                isolated_surface: false,
            });
        }
        policy.sync_windows_refs(descs.as_slice());
        policy.sync_windows_refs(descs.as_slice());
    }

    let live = [LiveContainerView {
        app_index: Some(0),
        binding: Binding {
            instance: 7,
            surface: 3,
        },
    }];

    let (checksum, allocs, reallocs, bytes) = measure_allocs(|| {
        let mut acc = 0u64;
        for step in 0..10_000usize {
            let root = arena.parse(black_box(SAMPLE_OPENAI_REQUEST)).unwrap();
            compact_out.clear();
            root.field("tools")
                .unwrap()
                .write_compact_json_into(&mut compact_out);
            acc = acc.wrapping_add(compact_out.len() as u64);

            let name =
                parse_qwen_xml_tool_call_into(black_box(SAMPLE_QWEN_XML_TOOL), &mut args_out)
                    .unwrap();
            acc = acc.wrapping_add((name.len() + args_out.len()) as u64);
            acc = acc.wrapping_add(u64::from(is_valid_json_value(black_box(&args_out))));

            write_tool_call_id_into(&mut scratch, step as u64, step & 7);
            acc = acc.wrapping_add(scratch.len() as u64);

            acc = acc.wrapping_add(parse_app_id_index(black_box("  CranVR ")).unwrap_or(0) as u64);
            acc = acc.wrapping_add(u64::from(
                parse_snap_zone_index(black_box("TopRight")).unwrap_or(0),
            ));

            write_parent_dir_into(&mut scratch, "vol0:/etc/cranos/conf", None);
            acc = acc.wrapping_add(scratch.len() as u64);

            let lines = load_limited_lines_into(&mut scratch, "a\nb\nc\nd\ne", 4);
            acc = acc.wrapping_add(lines as u64);
            write_editor_status_into(&mut scratch, lines, (step & 1) == 0);
            acc = acc.wrapping_add(scratch.len() as u64);

            scratch.clear();
            write_terminal_ls_entry_into(&mut scratch, "kernel.elf", false, 4096);
            write_ring3_ok_into(&mut scratch, 0x2a, 500);
            write_control_owner_into(&mut scratch, ControlOwnerKind::Guest(step as u64));
            write_catalog_action_reply_into(&mut scratch, CatalogReply::StartingSaved("Firefox"));
            acc = acc.wrapping_add(scratch.len() as u64);

            let cmd =
                resolve_container_action_direct("cranos.focus", "surface:7:3", 2, &live, |_| true);
            acc = acc.wrapping_add(u64::from(cmd.is_ok()));

            let mut descs = WindowDescRefBuf::new();
            for i in 0..6u64 {
                descs.push(WindowDescriptorRef {
                    identity: WindowIdentity::Native {
                        app_index: i as u8,
                        open_gen: i + 1,
                    },
                    title: "AI Chat",
                    owner: "CranOS",
                    bounds: clamp_window_rect_px(
                        ((step & 31) as f32) + (i * 40) as f32,
                        (i * 20) as f32,
                        800.0,
                        600.0,
                        30.0,
                        1920,
                        1080,
                    )
                    .unwrap(),
                    isolated_surface: false,
                });
            }
            policy.sync_windows_refs(descs.as_slice());
            acc = acc.wrapping_add(policy.windows().len() as u64);
        }
        acc
    });

    assert!(checksum > 0);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "expected strict zero steady-state allocations over 10,000 cycles"
    );
}

#[test]
fn adversarial_probes_600_plus_fail_closed_zero_panics() {
    let mut arena = JsonArena::new();
    let mut buf = String::new();
    let mut probes = 0usize;

    // 1. Malformed & hostile JSON inputs (including non-ASCII backslash escapes & lone surrogates).
    let malformed_json = [
        "",
        "   ",
        "{",
        "}",
        "[",
        "]",
        "\"",
        "\"unterminated",
        "\"\\",
        "\"\\u\"",
        "\"\\u12\"",
        "\"\\u+123\"",
        "\"\\uZZZZ\"",
        "\"\\uD83D\\u\"",
        "\"\\uD83D\\u+123\"",
        "\"\\é\"",
        "{\"a\":\"\\🚀\"}",
        "{\"a\":1,}",
        "[1,2,]",
        "{\"a\" 1}",
        "{1:2}",
        "tru",
        "fals",
        "nul",
        "-",
        "--1",
        "1..2",
        "1e",
        "1e+",
        "NaN",
        "Infinity",
        "-Infinity",
        "{} trailing",
        "[] {}",
        "123 456",
        "{\"a\":1} {\"b\":2}",
    ];
    for case in malformed_json {
        assert!(!is_valid_json_value(case), "must reject: {case:?}");
        if let Some(v) = arena.parse(case) {
            buf.clear();
            v.write_compact_json_into(&mut buf);
        }
        probes += 1;
    }

    // 2. Deep nesting probes from depth 1..=96 (exact parity with legacy MAX_JSON_DEPTH=48).
    for depth in 1..=96usize {
        let mut arr = String::with_capacity(depth * 2 + 1);
        for _ in 0..depth {
            arr.push('[');
        }
        arr.push('0');
        for _ in 0..depth {
            arr.push(']');
        }
        let ok_legacy = legacy_parse_json(&arr).is_some();
        let ok_valid = is_valid_json_value(&arr);
        let ok_arena = arena.parse(&arr).is_some();
        assert_eq!(ok_valid, ok_legacy, "arr depth={depth}");
        assert_eq!(ok_arena, ok_legacy, "arena arr depth={depth}");
        assert_eq!(ok_valid, depth <= 48, "arr depth={depth}");
        probes += 2;
    }

    // 3. Deterministic pseudo-random fuzzing over JSON & Qwen XML tool-call inputs (250 probes).
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let alphabet = b"{}[]\":,\\u0123456789-+eEtfnal<>=/\n \t";
    let mut fuzz = String::new();
    for i in 0..250usize {
        fuzz.clear();
        let len = (i % 64) + 1;
        for _ in 0..len {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let ch = alphabet[(rng as usize) % alphabet.len()] as char;
            fuzz.push(ch);
        }
        let _ = is_valid_json_value(&fuzz);
        if let Some(v) = arena.parse(&fuzz) {
            buf.clear();
            v.write_compact_json_into(&mut buf);
        }
        let _ = parse_qwen_xml_tool_call_into(&fuzz, &mut buf);
        probes += 1;
    }

    // 4. Hostile Qwen XML tool-call edge cases (including trailing garbage JSON in parameter).
    let xml_cases = [
        "<function=></function>",
        "<function=   ></function>",
        "<function=foo",
        "<function=foo><parameter=a>{\"x\":1} garbage {}</parameter></function>",
        "<function=foo><parameter=a>[1,2] extra []</parameter></function>",
        "<function=foo><parameter=a>007</parameter><parameter=b>-0</parameter></function>",
        "<function=foo><parameter=unclosed",
        "<function=foo><parameter=a>unclosed_val",
        "<function=foo><parameter=a>\n\n</parameter></function>",
    ];
    for case in xml_cases {
        if let Some(name) = parse_qwen_xml_tool_call_into(case, &mut buf) {
            assert!(!name.is_empty());
            assert!(
                is_valid_json_value(&buf),
                "emitted tool JSON must ALWAYS be valid JSON for {case:?}, got {buf:?}"
            );
        }
        probes += 1;
    }

    // 5. Hostile window clamping, container subjects, parent dirs, UTF-8 truncation, hex formatting (150+ probes).
    let bad_floats = [
        0.0f32,
        -1.0,
        -1e9,
        1e9,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    for &x in &bad_floats {
        for &w in &bad_floats {
            let _ = clamp_window_rect_px(x, x, w, w, 30.0, 1920, 1080);
            let _ = clamp_window_rect_px(x, x, w, w, 30.0, 0, 0);
            probes += 2;
        }
    }

    let bad_subjects = [
        "",
        "linux:",
        "linux:00",
        "linux:01",
        "linux:-1",
        "linux:+1",
        "linux:99999999999999999999999999",
        "linux:1a",
        "surface:",
        "surface:0",
        "surface:a:b",
    ];
    for subj in bad_subjects {
        assert_eq!(parse_canonical_linux_subject(subj), None);
        assert!(resolve_container_action_direct("cranos.open", subj, 4, &[], |_| true).is_err());
        probes += 2;
    }

    for i in 0..40u64 {
        buf.clear();
        push_u64_hex_prefixed(&mut buf, i.wrapping_mul(0x0101_0101_0101_0101));
        assert_eq!(buf, format!("{:#x}", i.wrapping_mul(0x0101_0101_0101_0101)));
        probes += 1;
    }

    assert!(
        probes >= 600,
        "expected >= 600 adversarial probes, ran {probes}"
    );
}

#[test]
fn paired_abab_release_benchmarks() {
    fn bench_abab<R, FLeg, FOpt>(name: &str, iters: usize, mut legacy_fn: FLeg, mut opt_fn: FOpt)
    where
        R: PartialEq + core::fmt::Debug,
        FLeg: FnMut(usize) -> R,
        FOpt: FnMut(usize) -> R,
    {
        // Warmup twice on each leg (populates double-buffered scratch pools evenly).
        let w_leg = legacy_fn(2);
        let w_opt = opt_fn(2);
        assert_eq!(w_leg, w_opt, "{name} warmup checksum mismatch");

        let t_a1 = Instant::now();
        let (c_a1, a_leg, r_leg, b_leg) = measure_allocs(|| legacy_fn(iters));
        let dt_a1 = t_a1.elapsed().as_nanos() as f64;

        let t_b1 = Instant::now();
        let (c_b1, a_opt, r_opt, b_opt) = measure_allocs(|| opt_fn(iters));
        let dt_b1 = t_b1.elapsed().as_nanos() as f64;

        let t_a2 = Instant::now();
        let c_a2 = legacy_fn(iters);
        let dt_a2 = t_a2.elapsed().as_nanos() as f64;

        let t_b2 = Instant::now();
        let c_b2 = opt_fn(iters);
        let dt_b2 = t_b2.elapsed().as_nanos() as f64;

        assert_eq!(c_a1, c_b1, "{name} pair1 mismatch");
        assert_eq!(c_a2, c_b2, "{name} pair2 mismatch");
        assert_eq!(c_a1, c_a2, "{name} A1/A2 mismatch");

        let avg_a = (dt_a1 + dt_a2) * 0.5 / iters as f64;
        let avg_b = (dt_b1 + dt_b2) * 0.5 / iters as f64;
        let speedup = avg_a / avg_b.max(0.001);
        println!(
            "[ABAB] {name:<36} | A={avg_a:8.1} ns ({a_leg}+{r_leg} allocs, {b_leg} B) | B={avg_b:7.1} ns ({a_opt}+{r_opt} allocs, {b_opt} B) | {speedup:5.2}x"
        );
    }

    // 1. OpenAI chat request JSON parse + compact tools serialization.
    let mut arena = JsonArena::with_capacity_for(SAMPLE_OPENAI_REQUEST.len());
    let mut compact_buf = String::with_capacity(SAMPLE_OPENAI_REQUEST.len());
    bench_abab(
        "openai_chat_req_parse_and_tools",
        2_000,
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                let root = legacy_parse_json(black_box(SAMPLE_OPENAI_REQUEST)).unwrap();
                let msgs = root
                    .field("messages")
                    .and_then(LegacyJsonVal::as_arr)
                    .unwrap();
                let tools_json = root.field("tools").unwrap().to_compact_json();
                let temp = root
                    .field("temperature")
                    .and_then(LegacyJsonVal::as_f64)
                    .unwrap();
                sum = sum.wrapping_add(
                    msgs.len() as u64 + tools_json.len() as u64 + (temp * 100.0) as u64,
                );
            }
            sum
        },
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                let root = arena.parse(black_box(SAMPLE_OPENAI_REQUEST)).unwrap();
                let msgs = root.field("messages").and_then(JsonRef::arr_len).unwrap();
                compact_buf.clear();
                root.field("tools")
                    .unwrap()
                    .write_compact_json_into(&mut compact_buf);
                let temp = root.field("temperature").and_then(JsonRef::as_f64).unwrap();
                sum = sum
                    .wrapping_add(msgs as u64 + compact_buf.len() as u64 + (temp * 100.0) as u64);
            }
            sum
        },
    );

    // 2. OpenAI Qwen4 XML tool-call parse + JSON parameter validation + call ID.
    let mut args_buf = String::with_capacity(256);
    let mut id_buf = String::with_capacity(32);
    bench_abab(
        "openai_qwen_xml_tool_call",
        4_000,
        |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let (name, args) =
                    legacy_parse_qwen_xml_tool_call(black_box(SAMPLE_QWEN_XML_TOOL)).unwrap();
                let id = format!("call_{}_{}", 42u64, i);
                sum = sum.wrapping_add((name.len() + args.len() + id.len()) as u64);
            }
            sum
        },
        |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let name =
                    parse_qwen_xml_tool_call_into(black_box(SAMPLE_QWEN_XML_TOOL), &mut args_buf)
                        .unwrap();
                write_tool_call_id_into(&mut id_buf, 42u64, i);
                sum = sum.wrapping_add((name.len() + args_buf.len() + id_buf.len()) as u64);
            }
            sum
        },
    );

    // 3. Desktop bridge 60 Hz 8-window sync (String-cloning WindowDescriptor vs WindowDescRefBuf).
    let mut pol_leg = HostDesktopPolicy::new();
    let mut pol_opt = HostDesktopPolicy::new();
    let mut leg_scratch = Vec::with_capacity(8);
    let titles = [
        "Firefox — CranOS Docs",
        "AI Chat",
        "Terminal",
        "Files & Search",
        "Code Studio",
        "Models & GPU",
        "System & Triage",
        "CranVR",
    ];
    bench_abab(
        "desktop_bridge_60hz_sync_8win",
        5_000,
        |n| {
            let mut sum = 0u64;
            for step in 0..n {
                leg_scratch.clear();
                for (i, title) in titles.iter().enumerate() {
                    let bounds = DisplayRectPx {
                        x: ((step & 63) + i * 32) as u32,
                        y: (30 + i * 24) as u32,
                        width: 800,
                        height: 600,
                    };
                    leg_scratch.push(WindowDescriptor {
                        identity: WindowIdentity::Native {
                            app_index: i as u8,
                            open_gen: (i + 1) as u64,
                        },
                        title: String::from(*title),
                        owner: String::from(if i == 0 { "Linux" } else { "CranOS" }),
                        bounds,
                        isolated_surface: i == 0,
                    });
                }
                pol_leg.sync_windows(&leg_scratch);
                sum = sum.wrapping_add(pol_leg.windows().len() as u64);
            }
            sum
        },
        |n| {
            let mut sum = 0u64;
            for step in 0..n {
                let mut descs = WindowDescRefBuf::new();
                for (i, title) in titles.iter().enumerate() {
                    let bounds = DisplayRectPx {
                        x: ((step & 63) + i * 32) as u32,
                        y: (30 + i * 24) as u32,
                        width: 800,
                        height: 600,
                    };
                    descs.push(WindowDescriptorRef {
                        identity: WindowIdentity::Native {
                            app_index: i as u8,
                            open_gen: (i + 1) as u64,
                        },
                        title,
                        owner: if i == 0 { "Linux" } else { "CranOS" },
                        bounds,
                        isolated_surface: i == 0,
                    });
                }
                pol_opt.sync_windows_refs(descs.as_slice());
                sum = sum.wrapping_add(pol_opt.windows().len() as u64);
            }
            sum
        },
    );

    // 4. Desktop bridge container catalog action resolution (rebuild Vec<CatalogItem> vs direct).
    let persistences = [
        ContainerPersistence::SavedAvailable,
        ContainerPersistence::SavedInUse,
        ContainerPersistence::TemporaryOnly,
        ContainerPersistence::SavedAvailable,
        ContainerPersistence::SavedAvailable,
        ContainerPersistence::TemporaryOnly,
    ];
    let live = [LiveContainerView {
        app_index: Some(1),
        binding: Binding {
            instance: 5,
            surface: 2,
        },
    }];
    let mut reply_buf = String::with_capacity(64);
    bench_abab(
        "desktop_bridge_container_action",
        4_000,
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                let mut cat = Vec::with_capacity(persistences.len());
                for (idx, &p) in persistences.iter().enumerate() {
                    let mut id = String::with_capacity(12);
                    id.push_str("linux:");
                    push_u64_dec(&mut id, idx as u64);
                    let running = (idx == 1).then_some(RunningContainer {
                        binding: live[0].binding,
                        saved: true,
                    });
                    cat.push(CatalogItem {
                        id,
                        title: String::from("Firefox"),
                        detail: String::from(CatalogItem::container_detail(p, running)),
                        kind: CatalogKind::Container {
                            persistence: p,
                            running,
                        },
                    });
                }
                let cmd = CatalogItem::resolve_container_action(
                    black_box("cranos.open"),
                    black_box("linux:3"),
                    &cat,
                )
                .unwrap();
                let reply = format!("Starting {} (Saved)", "Firefox");
                sum = sum.wrapping_add(
                    u64::from(matches!(cmd, ContainerCommand::LaunchSaved(3))) + reply.len() as u64,
                );
            }
            sum
        },
        |n| {
            let mut sum = 0u64;
            for _ in 0..n {
                let cmd = resolve_container_action_direct(
                    black_box("cranos.open"),
                    black_box("linux:3"),
                    persistences.len(),
                    &live,
                    |idx| persistences[idx] == ContainerPersistence::SavedAvailable,
                )
                .unwrap();
                write_catalog_action_reply_into(
                    &mut reply_buf,
                    CatalogReply::StartingSaved("Firefox"),
                );
                sum = sum.wrapping_add(
                    u64::from(matches!(cmd, ContainerCommand::LaunchSaved(3)))
                        + reply_buf.len() as u64,
                );
            }
            sum
        },
    );

    // 5. Desktop parse + parent_dir + terminal ls + Cranpose owner formatting.
    const LS_NAMES: [&str; 8] = [
        "dir_0",
        "file_1.rs",
        "dir_2",
        "file_3.rs",
        "dir_4",
        "file_5.rs",
        "dir_6",
        "file_7.rs",
    ];
    let mut scratch = String::with_capacity(512);
    bench_abab(
        "desktop_parse_path_ls_owner",
        4_000,
        |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let a = legacy_app_id_parse(black_box("  CranVR ")).unwrap();
                let z = legacy_snap_zone_parse(black_box("TopRight")).unwrap();
                let p = legacy_parent_dir(black_box("vol0:/etc/cranos/conf"), None);
                let mut ls = String::new();
                for (k, &name) in LS_NAMES.iter().enumerate() {
                    if k % 2 == 0 {
                        ls.push_str(&format!("[DIR]  {name}/\n"));
                    } else {
                        ls.push_str(&format!("[FILE] {name} ({} B)\n", k * 1024));
                    }
                }
                let owner = format!("guest:{}", i);
                sum = sum.wrapping_add((a + z as usize + p.len() + ls.len() + owner.len()) as u64);
            }
            sum
        },
        |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let a = parse_app_id_index(black_box("  CranVR ")).unwrap();
                let z = parse_snap_zone_index(black_box("TopRight")).unwrap();
                write_parent_dir_into(&mut scratch, black_box("vol0:/etc/cranos/conf"), None);
                let plen = scratch.len();
                scratch.clear();
                for (k, &name) in LS_NAMES.iter().enumerate() {
                    write_terminal_ls_entry_into(&mut scratch, name, k % 2 == 0, (k * 1024) as u64);
                }
                let lslen = scratch.len();
                write_control_owner_into(&mut scratch, ControlOwnerKind::Guest(i as u64));
                sum = sum.wrapping_add((a + z as usize + plen + lslen + scratch.len()) as u64);
            }
            sum
        },
    );
}
