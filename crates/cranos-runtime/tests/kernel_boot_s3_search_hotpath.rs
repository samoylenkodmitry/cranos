use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::time::Instant;

use cranos_boot_info::slots::LoaderTiming;
use cranos_runtime::boot_budget::parse_trace_json;
use cranos_runtime::boot_profile::{ColdBootTrace, RawBootTrace};
use cranos_runtime::desktop_services_hotpath::find_best_matching_line;
use cranos_runtime::dev_loop::hex_decode_32;
use cranos_runtime::kernel_boot_s3_search_hotpath::{
    BootSlotDigestMismatchKind, DocIndexScratch, InlineLowRegions, InlinePostingLists,
    QueryTermsBuf, S3BlockerList, SearchHitTextView, StackSha256Hex, StickNotice, SticksApiOp,
    build_vfs_rename_payload, build_vfs_vol_root_payload, build_vfs_zero_write_payload,
    find_best_matching_line_terms, format_bootstrap_store_unavailable, format_prefixed_str,
    parse_boot_compare_opt_u64, parse_boot_compare_request, parse_bootstrap_promote_request,
    parse_bootstrap_rollback_request, parse_bootstrap_verify_request, parse_sticks_api_request,
    plan_handoff_meta_pt_layout, push_hex_32, push_u64_dec, score_bm25_into,
    write_boot_slot_digest_mismatch_into, write_boot_slot_tool_display_into,
    write_boot_slot_unknown_action_into, write_boot_slot_write_note_into,
    write_esp_cranos_path_into, write_group_container_key_into, write_install_program_name_into,
    write_installer_error_toast_into, write_installer_found_toast_into, write_prefixed_str_into,
    write_search_hits_text_into, write_service_home_path_into, write_shared_container_name_into,
    write_sntp_verdict_error_into, write_stick_notice_into, write_warm_oom_error_into,
    write_warm_trampoline_size_error_into, write_web_loaded_status_into,
    write_web_loading_status_into, write_web_search_done_status_into,
    write_web_searching_status_into,
};
use cranos_runtime::toolchain_bootstrap::{
    BootstrapChain, BootstrapStage, DifferentialCase, DifferentialCorpus, StageProvenance,
};
use cranos_runtime::warm_handoff::format_sha256_hex;

// ---------------------------------------------------------------------------
// Race-free thread-local CountingAllocator (safe under --test-threads=8)
// ---------------------------------------------------------------------------

struct CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static REALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACKING.try_with(|flag| {
            if flag.get() {
                let _ = ALLOC_CALLS.try_with(|c| c.set(c.get().saturating_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = TRACKING.try_with(|flag| {
            if flag.get() {
                let _ = ALLOC_CALLS.try_with(|c| c.set(c.get().saturating_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACKING.try_with(|flag| {
            if flag.get() {
                let _ = REALLOC_CALLS.try_with(|c| c.set(c.get().saturating_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().saturating_add(new_size)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    // Pre-touch thread locals outside tracking so lazy TLS init cannot skew counts.
    TRACKING.with(|t| t.set(false));
    ALLOC_CALLS.with(|c| c.set(0));
    REALLOC_CALLS.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));

    TRACKING.with(|t| t.set(true));
    let out = f();
    TRACKING.with(|t| t.set(false));

    let allocs = ALLOC_CALLS.with(Cell::get);
    let reallocs = REALLOC_CALLS.with(Cell::get);
    let bytes = ALLOC_BYTES.with(Cell::get);
    (out, allocs, reallocs, bytes)
}

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

// ---------------------------------------------------------------------------
// Reference DOM JSON parser & serializer (mirrors serde_json::Value behavior)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
enum RefVal {
    Null,
    Bool(bool),
    Int(i64),
    Uint(u64),
    Float(String),
    Str(String),
    Arr(Vec<RefVal>),
    Obj(BTreeMap<String, RefVal>),
}

impl RefVal {
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Uint(u) => Some(*u),
            Self::Int(i) if *i >= 0 => Some(*i as u64),
            _ => None,
        }
    }

    fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(i) => Some(*i),
            Self::Uint(u) => i64::try_from(*u).ok(),
            _ => None,
        }
    }

    fn as_object(&self) -> Option<&BTreeMap<String, RefVal>> {
        match self {
            Self::Obj(m) => Some(m),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[RefVal]> {
        match self {
            Self::Arr(a) => Some(a),
            _ => None,
        }
    }

    fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    fn write_json(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Int(i) => {
                let _ = write!(out, "{i}");
            }
            Self::Uint(u) => {
                let _ = write!(out, "{u}");
            }
            Self::Float(s) => out.push_str(s),
            Self::Str(s) => {
                out.push('"');
                for b in s.chars() {
                    match b {
                        '"' => out.push_str("\\\""),
                        '\\' => out.push_str("\\\\"),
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
            Self::Arr(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_json(out);
                }
                out.push(']');
            }
            Self::Obj(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    Self::Str(k.clone()).write_json(out);
                    out.push(':');
                    v.write_json(out);
                }
                out.push('}');
            }
        }
    }
}

struct RefDomParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> RefDomParser<'a> {
    fn parse(src: &'a str) -> Result<RefVal, &'static str> {
        let mut p = Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        };
        let v = p.parse_val(0)?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err("trailing");
        }
        Ok(v)
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\n' | b'\r')
        {
            self.pos += 1;
        }
    }

    fn parse_str(&mut self) -> Result<String, &'static str> {
        self.skip_ws();
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err("str");
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b < 0x20 {
                return Err("ctrl");
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self.bytes.get(self.pos).ok_or("eof")?;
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
                        let c = self.hex4()?;
                        if (0xD800..=0xDBFF).contains(&c) {
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err("surr");
                            }
                            self.pos += 2;
                            let lo = self.hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&lo) {
                                return Err("surr");
                            }
                            let cp = 0x10000 + (((c as u32 - 0xD800) << 10) | (lo as u32 - 0xDC00));
                            out.push(char::from_u32(cp).ok_or("cp")?);
                        } else if (0xDC00..=0xDFFF).contains(&c) {
                            return Err("surr");
                        } else {
                            out.push(char::from_u32(c as u32).ok_or("cp")?);
                        }
                    }
                    _ => return Err("esc"),
                }
            } else {
                let ch = self.src[self.pos..].chars().next().ok_or("utf8")?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err("eof")
    }

    fn hex4(&mut self) -> Result<u16, &'static str> {
        let slice = self.bytes.get(self.pos..self.pos + 4).ok_or("hex")?;
        let s = std::str::from_utf8(slice).map_err(|_| "hex")?;
        self.pos += 4;
        u16::from_str_radix(s, 16).map_err(|_| "hex")
    }

    fn parse_val(&mut self, depth: usize) -> Result<RefVal, &'static str> {
        if depth > 64 {
            return Err("depth");
        }
        self.skip_ws();
        let b = *self.bytes.get(self.pos).ok_or("eof")?;
        match b {
            b'"' => Ok(RefVal::Str(self.parse_str()?)),
            b'{' => {
                self.pos += 1;
                let mut map = BTreeMap::new();
                self.skip_ws();
                if self.bytes.get(self.pos) == Some(&b'}') {
                    self.pos += 1;
                    return Ok(RefVal::Obj(map));
                }
                loop {
                    let k = self.parse_str()?;
                    self.skip_ws();
                    if self.bytes.get(self.pos) != Some(&b':') {
                        return Err("colon");
                    }
                    self.pos += 1;
                    let v = self.parse_val(depth + 1)?;
                    map.insert(k, v);
                    self.skip_ws();
                    match self.bytes.get(self.pos) {
                        Some(&b',') => self.pos += 1,
                        Some(&b'}') => {
                            self.pos += 1;
                            return Ok(RefVal::Obj(map));
                        }
                        _ => return Err("obj"),
                    }
                }
            }
            b'[' => {
                self.pos += 1;
                let mut arr = Vec::new();
                self.skip_ws();
                if self.bytes.get(self.pos) == Some(&b']') {
                    self.pos += 1;
                    return Ok(RefVal::Arr(arr));
                }
                loop {
                    arr.push(self.parse_val(depth + 1)?);
                    self.skip_ws();
                    match self.bytes.get(self.pos) {
                        Some(&b',') => self.pos += 1,
                        Some(&b']') => {
                            self.pos += 1;
                            return Ok(RefVal::Arr(arr));
                        }
                        _ => return Err("arr"),
                    }
                }
            }
            b't' => {
                if self.bytes.get(self.pos..self.pos + 4) == Some(b"true") {
                    self.pos += 4;
                    Ok(RefVal::Bool(true))
                } else {
                    Err("lit")
                }
            }
            b'f' => {
                if self.bytes.get(self.pos..self.pos + 5) == Some(b"false") {
                    self.pos += 5;
                    Ok(RefVal::Bool(false))
                } else {
                    Err("lit")
                }
            }
            b'n' => {
                if self.bytes.get(self.pos..self.pos + 4) == Some(b"null") {
                    self.pos += 4;
                    Ok(RefVal::Null)
                } else {
                    Err("lit")
                }
            }
            b'-' | b'0'..=b'9' => {
                let start = self.pos;
                if self.bytes.get(self.pos) == Some(&b'-') {
                    self.pos += 1;
                }
                while self.pos < self.bytes.len()
                    && matches!(
                        self.bytes[self.pos],
                        b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-'
                    )
                {
                    self.pos += 1;
                }
                let s = &self.src[start..self.pos];
                if let Ok(u) = s.parse::<u64>() {
                    Ok(RefVal::Uint(u))
                } else if let Ok(i) = s.parse::<i64>() {
                    Ok(RefVal::Int(i))
                } else {
                    Ok(RefVal::Float(String::from(s)))
                }
            }
            _ => Err("tok"),
        }
    }
}

fn hex_of(byte: u8) -> String {
    let mut s = String::with_capacity(64);
    for _ in 0..32 {
        let _ = write!(s, "{byte:02x}");
    }
    s
}

fn sample_bootstrap_verify_json(cases: usize) -> String {
    let h_a = hex_of(0x11);
    let h_b = hex_of(0x22);
    let h_lnk = hex_of(0x33);
    let h_sys = hex_of(0x44);
    let h_src = hex_of(0x55);
    let h_art = hex_of(0x66);
    let h_krn = hex_of(0x77);
    let h_ref = hex_of(0x88);
    let mut cases_json = String::new();
    for i in 0..cases {
        if i > 0 {
            cases_json.push(',');
        }
        let h_out = hex_of(0x90 + (i as u8));
        let _ = write!(
            cases_json,
            r#"{{"name":"case_{i}","reference_output_sha256":"{h_out}","candidate_output_sha256":"{h_out}","reference_exit_code":0,"candidate_exit_code":0}}"#
        );
    }
    format!(
        r#"{{
  "recovery": {{
    "stage": "stage_a",
    "compiler_sha256": "{h_a}",
    "parent_compiler_sha256": null,
    "linker_sha256": "{h_lnk}",
    "sysroot_manifest_sha256": "{h_sys}",
    "source_closure_sha256": "{h_src}",
    "target_triple": "x86_64-unknown-cranos",
    "deterministic_flags": "-C opt-level=3 -C lto=thin",
    "built_artifact_sha256": "{h_art}",
    "built_kernel_sha256": "{h_krn}"
  }},
  "stage_a": {{
    "compiler_sha256": "{h_a}",
    "linker_sha256": "{h_lnk}",
    "sysroot_manifest_sha256": "{h_sys}",
    "source_closure_sha256": "{h_src}",
    "target_triple": "x86_64-unknown-cranos",
    "deterministic_flags": "-C opt-level=3",
    "built_artifact_sha256": "{h_art}"
  }},
  "stage_b": {{
    "stage": "stage_b",
    "compiler_sha256": "{h_b}",
    "parent_compiler_sha256": "{h_a}",
    "linker_sha256": "{h_lnk}",
    "sysroot_manifest_sha256": "{h_sys}",
    "source_closure_sha256": "{h_src}",
    "target_triple": "x86_64-unknown-cranos",
    "deterministic_flags": "-C opt-level=3",
    "built_artifact_sha256": "{h_art}",
    "built_kernel_sha256": "{h_krn}"
  }},
  "stage_c": {{
    "stage": "stage_c",
    "compiler_sha256": "{h_b}",
    "parent_compiler_sha256": "{h_b}",
    "linker_sha256": "{h_lnk}",
    "sysroot_manifest_sha256": "{h_sys}",
    "source_closure_sha256": "{h_src}",
    "target_triple": "x86_64-unknown-cranos",
    "deterministic_flags": "-C opt-level=3",
    "built_artifact_sha256": "{h_art}",
    "built_kernel_sha256": "{h_krn}"
  }},
  "differential": {{
    "reference_rustc_sha256": "{h_ref}",
    "cases": [{cases_json}]
  }}
}}"#
    )
}

fn sample_trace_json(offset_ms: u64) -> String {
    const HZ: u64 = 3_000_000_000;
    const MS: u64 = 3_000_000;
    const US: u64 = 3_000;
    let base = 10_000_000u64;
    let ms = |m: u64| base + (m + offset_ms) * MS;
    let raw = RawBootTrace {
        clock_source: String::from("CPUID"),
        tsc_hz: HZ,
        has_efi_handoff: true,
        base_tsc: base,
        kernel_entry_tsc: ms(220),
        uefi_timing: Some(LoaderTiming::new(
            base,
            base + 40 * MS,
            base + 80 * MS,
            base + 140 * MS,
            base + 180 * MS,
            ms(215),
        )),
        phases: vec![
            ("cpu", ms(220) + 500 * US),
            ("memory", ms(220) + 2_000 * US),
            ("nvme", ms(220) + 8_000 * US),
            ("smp", ms(238)),
            ("ui", ms(295)),
            ("frame", ms(305)),
        ],
        nic_link_tsc: Some(ms(330)),
        ipv4_ready_tsc: Some(ms(380)),
        dhcp_ready_tsc: Some(ms(380)),
        dns_configured_tsc: Some(ms(380)),
        dns_resolved_tsc: Some(ms(420)),
        snapshot_store_ready_tsc: Some(ms(310)),
        snapshot_ready_tsc: Some(ms(520)),
        snapshot_label: Some(String::from("base:@linux")),
        zygote_ready_tsc: Some(ms(560)),
        first_app_pixel_tsc: Some(ms(1100)),
    };
    ColdBootTrace::from_raw(&raw).to_json()
}

fn sample_rust_source_doc() -> String {
    let mut s = String::with_capacity(8192);
    for i in 0..80 {
        let _ = writeln!(
            s,
            "pub fn handle_vmexit_stage_{i}(vmcb_phys: u64, npt_cr3: u64, guest_rax: u64) -> Result<u64, &'static str> {{"
        );
        let _ = writeln!(
            s,
            "    let aligned = vmcb_phys.wrapping_add(npt_cr3 ^ {i}u64); // AMD SVM NPT page walk {i}"
        );
        let _ = writeln!(
            s,
            "    if aligned == 0 {{ return Err(\"invalid vmcb_phys\"); }} Ok(aligned.wrapping_add(guest_rax))"
        );
        s.push_str("}\n");
    }
    s
}

// ---------------------------------------------------------------------------
// 1. Bit-exact parity tests across all 10 kernel modules
// ---------------------------------------------------------------------------

#[test]
fn bootstrap_boot_budget_and_sticks_zero_dom_parity() {
    // Module 1: toolchain_bootstrap zero-DOM request parsers
    let verify_body = sample_bootstrap_verify_json(4);
    let parsed = parse_bootstrap_verify_request(&verify_body).expect("valid bootstrap verify");
    assert!(parsed.recovery.is_some());
    let chain = parsed.chain.expect("chain present");
    assert_eq!(chain.stage_a.stage, BootstrapStage::StageA);
    assert_eq!(chain.stage_b.stage, BootstrapStage::StageB);
    assert_eq!(chain.stage_c.stage, BootstrapStage::StageC);
    assert_eq!(chain.stage_a.compiler_sha256, [0x11; 32]);
    assert_eq!(chain.stage_b.compiler_sha256, [0x22; 32]);
    assert_eq!(chain.stage_c.compiler_sha256, [0x22; 32]);
    assert_eq!(chain.differential.cases.len(), 4);
    assert_eq!(chain.differential.cases[2].name, "case_2");
    assert_eq!(
        chain.differential.cases[2].reference_rustc_sha256,
        [0x88; 32]
    );

    // Recovery-only payload
    let rec_only = format!(
        r#"{{"recovery":{{"compiler_sha256":"{}","linker_sha256":"{}","sysroot_manifest_sha256":"{}","source_closure_sha256":"{}","target_triple":"x86_64-unknown-cranos","built_artifact_sha256":"{}"}}}}"#,
        hex_of(0xaa),
        hex_of(0xbb),
        hex_of(0xcc),
        hex_of(0xdd),
        hex_of(0xee)
    );
    let rec_parsed = parse_bootstrap_verify_request(&rec_only).expect("recovery-only");
    assert!(rec_parsed.recovery.is_some());
    assert!(rec_parsed.chain.is_none());

    // Promote + rollback + escaped Unicode surrogate pair + empty rollback defaults
    let promote_body = format!(r#"{{"provenance_hash":"{}"}}"#, hex_of(0x5a));
    assert_eq!(
        parse_bootstrap_promote_request(&promote_body).expect("promote"),
        [0x5a; 32]
    );
    assert_eq!(
        parse_bootstrap_rollback_request("   ").expect("empty rollback"),
        (
            "auto",
            std::borrow::Cow::Borrowed("operator requested rollback")
        )
    );
    assert_eq!(
        parse_bootstrap_rollback_request(
            r#"{"target":"recovery","reason":"bad\nbuild \uD83D\uDE80"}"#
        )
        .expect("recovery rollback"),
        (
            "recovery",
            std::borrow::Cow::Owned(String::from("bad\nbuild \u{1F680}"))
        )
    );
    assert_eq!(
        format_bootstrap_store_unavailable("io timeout"),
        "bootstrap ledger store unavailable: io timeout"
    );

    // Exact error parity on invalid inputs
    assert_eq!(
        parse_bootstrap_verify_request("").unwrap_err().message,
        "request body is empty"
    );
    assert_eq!(
        parse_bootstrap_verify_request("[1,2,3]")
            .unwrap_err()
            .message,
        "request body must be a JSON object"
    );
    assert_eq!(
        parse_bootstrap_verify_request("{}").unwrap_err().code,
        "invalid_request"
    );
    assert_eq!(
        parse_bootstrap_rollback_request(r#"{"target":"other"}"#)
            .unwrap_err()
            .message,
        "field 'target' must be 'auto' or 'recovery'"
    );
    assert_eq!(
        parse_bootstrap_rollback_request(r#"{"reason":42}"#)
            .unwrap_err()
            .message,
        "field 'reason' must be a string"
    );

    // Module 3: boot_budget zero-DOM compare extractor
    let base_trace = sample_trace_json(0);
    let cand_trace = sample_trace_json(1500);
    let wrapped = format!(
        r#"{{"max_regression_pct":15,"max_regression_us":25000,"profile":"bare_metal_daily_driver","baseline":{base_trace},"candidate":{cand_trace}}}"#
    );
    let req = parse_boot_compare_request(&wrapped).expect("wrapped compare");
    assert_eq!(
        parse_boot_compare_opt_u64(req.raw_max_regression_pct, "max_regression_pct").unwrap(),
        Some(15)
    );
    assert_eq!(
        parse_boot_compare_opt_u64(req.raw_max_regression_us, "max_regression_us").unwrap(),
        Some(25_000)
    );
    assert_eq!(req.profile.as_deref(), Some("bare_metal_daily_driver"));
    assert_eq!(req.baseline_raw, Some(base_trace.trim()));
    assert_eq!(req.candidate_raw, Some(cand_trace.trim()));
    // Confirm zero-copy slices parse identically via parse_trace_json vs DOM re-serialization.
    let dom = RefDomParser::parse(&wrapped).expect("dom");
    let dom_base = dom.as_object().unwrap()["baseline"].to_json_string();
    let dom_cand = dom.as_object().unwrap()["candidate"].to_json_string();
    assert_eq!(
        parse_trace_json(req.baseline_raw.unwrap()).unwrap(),
        parse_trace_json(&dom_base).unwrap()
    );
    assert_eq!(
        parse_trace_json(req.candidate_raw.unwrap()).unwrap(),
        parse_trace_json(&dom_cand).unwrap()
    );
    // Null optional fields & invalid integer error parity
    assert_eq!(
        parse_boot_compare_opt_u64(Some("null"), "max_regression_pct").unwrap(),
        None
    );
    assert_eq!(
        parse_boot_compare_opt_u64(Some("-5"), "max_regression_pct").unwrap_err(),
        "'max_regression_pct' must be an unsigned integer"
    );

    // Module 7: sticks zero-DOM API parser & error precedence
    let ok_open =
        parse_sticks_api_request(r#"{"op":"open","vol":"usb0p1"}"#, |v| v == "usb0p1").unwrap();
    assert_eq!(ok_open.op, SticksApiOp::Open);
    assert_eq!(ok_open.vol.as_ref(), "usb0p1");
    let ok_eject = parse_sticks_api_request(
        r#"{"vol":"usb0p1","op":"eject","extra":[1,2,{"a":true}]}"#,
        |v| v == "usb0p1",
    )
    .unwrap();
    assert_eq!(ok_eject.op, SticksApiOp::Eject);
    // Duplicate keys: last wins (matches serde_json::Map)
    let dup = parse_sticks_api_request(
        r#"{"vol":"missing","vol":"usb0p1","op":"bad","op":"open"}"#,
        |v| v == "usb0p1",
    )
    .unwrap();
    assert_eq!(dup.op, SticksApiOp::Open);
    assert_eq!(dup.vol.as_ref(), "usb0p1");
    // Exact error precedence
    assert_eq!(
        parse_sticks_api_request("{not json", |_| true).unwrap_err(),
        "The request is not JSON"
    );
    assert_eq!(
        parse_sticks_api_request("[1,2]", |_| true).unwrap_err(),
        "CranOS has no such stick"
    );
    assert_eq!(
        parse_sticks_api_request(r#"{"vol":"usb9p1","op":"invalid"}"#, |_| false).unwrap_err(),
        "CranOS has no such stick"
    );
    assert_eq!(
        parse_sticks_api_request(r#"{"vol":"usb0p1","op":"format"}"#, |v| v == "usb0p1")
            .unwrap_err(),
        "op is open or eject"
    );
}

#[test]
fn search_index_trigrams_terms_query_and_bm25_bit_exact_parity() {
    let doc_a = sample_rust_source_doc();
    let doc_b = "fn alpha_beta_gamma(x: u32) { alpha_beta_gamma(x + 1); // VMEXIT_NPF }\n";
    let doc_c = "The quick brown fox jumps over vmcb_phys and npt_cr3_table!\n";
    let docs = [doc_a.as_str(), doc_b, doc_c];

    let mut scratch = DocIndexScratch::new();
    let mut opt_trigrams: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut ref_trigrams: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut opt_terms: BTreeMap<String, Vec<(u32, u16)>> = BTreeMap::new();
    let mut ref_terms: BTreeMap<String, Vec<(u32, u16)>> = BTreeMap::new();
    let mut tok_counts_opt = Vec::new();
    let mut tok_counts_ref = Vec::new();

    for (did, &text) in docs.iter().enumerate() {
        let doc_id = did as u32;
        // Optimized path
        for &t in scratch.extract_trigrams(text) {
            opt_trigrams.entry(t).or_default().push(doc_id);
        }
        let tc = scratch.extract_terms(text, |term, tf| {
            if let Some(p) = opt_terms.get_mut(term) {
                p.push((doc_id, tf));
            } else {
                opt_terms.insert(String::from(term), vec![(doc_id, tf)]);
            }
        });
        tok_counts_opt.push(tc);

        // Original reference path
        let bytes = text.as_bytes();
        if bytes.len() >= 3 {
            let mut tris = Vec::new();
            for w in bytes.windows(3) {
                if w[0] >= 0x20
                    && w[1] >= 0x20
                    && w[2] >= 0x20
                    && w[0] < 0x7F
                    && w[1] < 0x7F
                    && w[2] < 0x7F
                {
                    let key = ((w[0].to_ascii_lowercase() as u32) << 16)
                        | ((w[1].to_ascii_lowercase() as u32) << 8)
                        | (w[2].to_ascii_lowercase() as u32);
                    tris.push(key);
                }
            }
            tris.sort_unstable();
            tris.dedup();
            for t in tris {
                ref_trigrams.entry(t).or_default().push(doc_id);
            }
        }
        let mut tf_map: BTreeMap<String, u16> = BTreeMap::new();
        let mut tc_ref = 0u32;
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let len = i - start;
                if (2..=48).contains(&len) {
                    tc_ref = tc_ref.saturating_add(1);
                    let tok: String = bytes[start..i]
                        .iter()
                        .map(|&b| b.to_ascii_lowercase() as char)
                        .collect();
                    let e = tf_map.entry(tok).or_insert(0);
                    *e = e.saturating_add(1);
                }
            } else {
                i += 1;
            }
        }
        for (term, tf) in tf_map {
            ref_terms.entry(term).or_default().push((doc_id, tf));
        }
        tok_counts_ref.push(tc_ref);
    }

    assert_eq!(opt_trigrams, ref_trigrams);
    assert_eq!(opt_terms, ref_terms);
    assert_eq!(tok_counts_opt, tok_counts_ref);

    // QueryTermsBuf inline + spill parity
    let q_inline = QueryTermsBuf::tokenize("VMCB_phys npt_cr3 vmcb_phys a x 12");
    let mut got_terms = Vec::new();
    q_inline.for_each(|t| got_terms.push(String::from(t)));
    assert_eq!(got_terms, vec!["12", "npt_cr3", "vmcb_phys"]);
    assert_eq!(
        find_best_matching_line_terms(doc_a.as_str(), "nonexistent_exact", &q_inline),
        find_best_matching_line(doc_a.as_str(), "nonexistent_exact", &got_terms)
    );

    let mut huge_q = String::new();
    for i in 0..45 {
        let _ = write!(huge_q, "term_{i:02} ");
    }
    let q_spill = QueryTermsBuf::tokenize(&huge_q);
    assert_eq!(q_spill.len(), 45);
    assert_eq!(q_spill.get(0), Some("term_00"));
    assert_eq!(q_spill.get(44), Some("term_44"));

    // InlinePostingLists inline & spill parity
    let p_a = [1u32, 2, 3, 4, 5];
    let p_b = [2u32, 4];
    let p_c = [1u32, 2, 4];
    let mut ipl = InlinePostingLists::new();
    ipl.push(&p_a);
    ipl.push(&p_b);
    ipl.push(&p_c);
    let sorted = ipl.sort_and_as_slice();
    assert_eq!(sorted.len(), 3);
    assert_eq!(sorted[0].len(), 2);
    assert_eq!(sorted[1].len(), 3);
    assert_eq!(sorted[2].len(), 5);

    let mut ipl_spill = InlinePostingLists::new();
    for k in 0..72 {
        ipl_spill.push(if k % 2 == 0 { &p_a } else { &p_b });
    }
    let spill_sorted = ipl_spill.sort_and_as_slice();
    assert_eq!(spill_sorted.len(), 72);
    assert_eq!(spill_sorted[0].len(), 2);
    assert_eq!(spill_sorted[71].len(), 5);

    // BM25 bit-exact parity across 1-term, sparse multi-term, and dense multi-term corpora
    let n_docs = 1024usize;
    let tok_counts: Vec<u32> = (0..n_docs).map(|i| 20 + ((i * 37) % 200) as u32).collect();
    let avg_dl = tok_counts.iter().map(|&c| f64::from(c)).sum::<f64>() / n_docs as f64;
    let t0: Vec<(u32, u16)> = (0..n_docs)
        .filter(|i| i % 29 == 0)
        .map(|i| (i as u32, (1 + i % 7) as u16))
        .collect();
    let t1: Vec<(u32, u16)> = (0..n_docs)
        .filter(|i| i % 41 == 0)
        .map(|i| (i as u32, (1 + i % 5) as u16))
        .collect();
    let t2: Vec<(u32, u16)> = (0..n_docs)
        .filter(|i| i % 3 == 0)
        .map(|i| (i as u32, (1 + i % 9) as u16))
        .collect();

    let idf = |df: usize| ((n_docs as f64 - df as f64 + 0.5) / (df as f64 + 0.5) + 1.0).ln();
    type TermPostings<'a> = (f64, &'a [(u32, u16)]);
    let cases: [&[TermPostings<'_>]; 3] = [
        &[(idf(t0.len()), t0.as_slice())],
        &[
            (idf(t0.len()), t0.as_slice()),
            (idf(t1.len()), t1.as_slice()),
        ],
        &[
            (idf(t0.len()), t0.as_slice()),
            (idf(t1.len()), t1.as_slice()),
            (idf(t2.len()), t2.as_slice()),
        ],
    ];

    let mut ranked = Vec::new();
    let mut merge_scratch = Vec::new();
    for (ci, term_list) in cases.iter().enumerate() {
        score_bm25_into(
            n_docs,
            avg_dl,
            term_list,
            |d| tok_counts[d],
            &mut ranked,
            &mut merge_scratch,
        );
        ranked.sort_by_key(|&(d, _)| d);

        // Reference original dense algorithm
        let mut scores = vec![0.0f64; n_docs];
        let mut touched = Vec::new();
        for &(term_idf, postings) in *term_list {
            for &(doc_id, tf_u) in postings {
                let d = doc_id as usize;
                let tf = f64::from(tf_u);
                let dl = f64::from(tok_counts[d]);
                let denom = tf + 1.2 * (1.0 - 0.75 + 0.75 * (dl / avg_dl));
                if scores[d] == 0.0 {
                    touched.push(doc_id);
                }
                scores[d] += term_idf * (tf * 2.2) / denom;
            }
        }
        let mut ref_ranked: Vec<(u32, f64)> = touched
            .into_iter()
            .map(|d| (d, scores[d as usize]))
            .collect();
        ref_ranked.sort_by_key(|&(d, _)| d);

        assert_eq!(ranked.len(), ref_ranked.len(), "case {ci} len mismatch");
        for (a, b) in ranked.iter().zip(ref_ranked.iter()) {
            assert_eq!(a.0, b.0, "case {ci} doc_id mismatch");
            assert_eq!(
                a.1.to_bits(),
                b.1.to_bits(),
                "case {ci} doc {} bit-exact f64 mismatch: {} vs {}",
                a.0,
                a.1,
                b.1
            );
        }
    }

    // write_search_hits_text_into parity (0 hits and multi hits)
    let mut out = String::new();
    write_search_hits_text_into(&mut out, "vmcb", "bm25", 42, &[]);
    assert_eq!(out, "search_index('vmcb', bm25, 42us): 0 hits");

    let hits = [
        SearchHitTextView {
            path: "/src/svm.rs",
            line: 120,
            score: 4.567,
            snippet: "pub fn probe() -> SvmCaps",
        },
        SearchHitTextView {
            path: "/src/svm_uefi.rs",
            line: 744,
            score: 2.005,
            snippet: "pub fn status_json() -> String",
        },
    ];
    write_search_hits_text_into(&mut out, "svm", "bm25", 315, &hits);
    let mut ref_text = String::new();
    let _ = writeln!(ref_text, "search_index('svm', bm25, 2 hits in 315us):");
    for (i, h) in hits.iter().enumerate() {
        let _ = writeln!(
            ref_text,
            "{}. {}:{} (score={:.2}) {}",
            i + 1,
            h.path,
            h.line,
            h.score,
            h.snippet
        );
    }
    assert_eq!(out, ref_text);
}

#[test]
fn boot_slots_s3_warm_handoff_session_create_and_net_tasks_parity() {
    let mut buf = String::new();

    // Module 2: boot_slots
    write_esp_cranos_path_into(&mut buf, 0, "SLOTB.MET");
    assert_eq!(buf, "/esp0/EFI/cranos/SLOTB.MET");
    write_boot_slot_write_note_into(&mut buf, 12_345_678, "CRANOS_B.ELF");
    assert_eq!(
        buf,
        "wrote 12345678 bytes to ESP 'EFI/cranos/CRANOS_B.ELF' with readback verified"
    );
    let d1 = [0x12u8; 32];
    let d2 = [0xabu8; 32];
    write_boot_slot_digest_mismatch_into(&mut buf, BootSlotDigestMismatchKind::SlotImage, &d1, &d2);
    assert_eq!(
        buf,
        format!(
            "requested sha256 {} does not match slot image digest {}",
            format_sha256_hex(&d1),
            format_sha256_hex(&d2)
        )
    );
    write_boot_slot_digest_mismatch_into(&mut buf, BootSlotDigestMismatchKind::TargetElf, &d1, &d2);
    assert_eq!(
        buf,
        format!(
            "target ELF SHA-256 mismatch (expected {}, got {})",
            format_sha256_hex(&d1),
            format_sha256_hex(&d2)
        )
    );
    write_boot_slot_tool_display_into(&mut buf, "promote", true);
    assert_eq!(buf, "[tool boot_slots(promote) -> ok]");
    write_boot_slot_tool_display_into(&mut buf, "promote", false);
    assert_eq!(buf, "[tool boot_slots(promote) -> error]");
    write_boot_slot_unknown_action_into(&mut buf, "nuke");
    assert_eq!(buf, "unknown action 'nuke'");
    assert_eq!(
        format_prefixed_str("error: ", "disk full"),
        "error: disk full"
    );

    // Module 4: s3_sleep
    let mut regions = InlineLowRegions::new();
    for i in 0..48u64 {
        regions.push((i * 0x1000, 0x1000, i % 2 == 0));
    }
    assert_eq!(regions.as_slice().len(), 48);
    assert_eq!(regions.as_slice()[0], (0, 0x1000, true));
    assert_eq!(regions.as_slice()[47], (47 * 0x1000, 0x1000, false));
    regions.clear();
    assert!(regions.as_slice().is_empty());

    let mut blockers = S3BlockerList::new();
    assert!(blockers.is_empty());
    for tag in ["b0", "b1", "b2", "b3", "b4", "b5", "b6", "b7", "b8_ignored"] {
        blockers.push(tag);
    }
    assert_eq!(blockers.as_slice().len(), 8);
    assert_eq!(blockers.as_slice()[7], "b7");
    assert_eq!(blockers.to_vec().len(), 8);
    write_prefixed_str_into(&mut buf, "refused: ", "iommu_busy");
    assert_eq!(buf, "refused: iommu_busy");

    // Module 5: warm_handoff
    let mut digest = [0u8; 32];
    for (i, slot) in digest.iter_mut().enumerate() {
        *slot = (i as u8).wrapping_mul(17).wrapping_add(3);
    }
    let stack_hex = StackSha256Hex::from_digest(&digest);
    let ref_hex = format_sha256_hex(&digest);
    assert_eq!(stack_hex.as_str(), ref_hex.as_str());
    assert_eq!(stack_hex.prefix16(), &ref_hex[..16]);

    let lay_1g = plan_handoff_meta_pt_layout(16 << 30, 16 << 20, 1024, 24, true).unwrap();
    assert_eq!(lay_1g.regions_pages, (1024usize * 24).div_ceil(4096));
    assert_eq!(lay_1g.id_pd_pages, 0);
    assert_eq!(
        lay_1g.kernel_pt_pages,
        ((16usize << 20) / 4096).div_ceil(512) + 8
    );
    assert_eq!(lay_1g.total_bytes, lay_1g.total_pages * 4096);

    let lay_2m = plan_handoff_meta_pt_layout(96 << 30, 16 << 20, 1024, 24, false).unwrap();
    assert_eq!(lay_2m.id_pd_pages, 96);
    assert_eq!(lay_2m.pt_pages, lay_1g.pt_pages + 96);

    write_warm_oom_error_into(&mut buf, 4096);
    assert_eq!(buf, "out of memory allocating 4096 KiB for warm handoff");
    write_warm_trampoline_size_error_into(&mut buf, 2049);
    assert_eq!(buf, "invalid warm-handoff trampoline size 2049");

    // Module 7: sticks notices
    write_stick_notice_into(&mut buf, StickNotice::Unreadable { product: "SanDisk" });
    assert_eq!(buf, "CranOS cannot read the USB stick SanDisk.");
    write_stick_notice_into(&mut buf, StickNotice::NoVolume { product: "SanDisk" });
    assert_eq!(
        buf,
        "The USB stick SanDisk has no volume that CranOS can open."
    );
    write_stick_notice_into(&mut buf, StickNotice::EjectOk { title: "Backup" });
    assert_eq!(buf, "You can pull out Backup now.");
    write_stick_notice_into(
        &mut buf,
        StickNotice::EjectErr {
            title: "Backup",
            why: "busy",
        },
    );
    assert_eq!(buf, "Backup: busy");

    // Module 8: session_end
    write_service_home_path_into(&mut buf, "vol0", "/home/user");
    assert_eq!(buf, "/vol0/home/user");
    write_group_container_key_into(&mut buf, "firefox", "web");
    assert_eq!(buf, "firefox+web");
    assert!(!write_shared_container_name_into(&mut buf, &[]));
    assert!(write_shared_container_name_into(
        &mut buf,
        &[String::from("Firefox")]
    ));
    assert_eq!(buf, "Firefox");
    assert!(write_shared_container_name_into(
        &mut buf,
        &[String::from("Firefox"), String::from("Code")]
    ));
    assert_eq!(buf, "The container of Firefox and Code");
    assert!(write_shared_container_name_into(
        &mut buf,
        &[
            String::from("Firefox"),
            String::from("Code"),
            String::from("Terminal"),
        ]
    ));
    assert_eq!(buf, "The container of Firefox, Code and Terminal");
    write_install_program_name_into(&mut buf, "vlc");
    assert_eq!(buf, "The install of vlc");

    // Module 9: vm_snapshot_store/create
    assert_eq!(build_vfs_vol_root_payload("vol0"), b"/vol0");
    assert_eq!(
        build_vfs_rename_payload("/cranos/.snapshots.img.tmp", "/cranos/snapshots.img"),
        b"/cranos/.snapshots.img.tmp/cranos/snapshots.img"
    );
    let zp = build_vfs_zero_write_payload(b"/cranos/.snapshots.img.tmp", 64);
    assert_eq!(zp.len(), b"/cranos/.snapshots.img.tmp".len() + 64);
    assert_eq!(&zp[..26], b"/cranos/.snapshots.img.tmp");
    assert!(zp[26..].iter().all(|&b| b == 0));

    // Module 10: net_tasks
    write_web_loading_status_into(&mut buf, "https://example.org");
    assert_eq!(buf, "Loading https://example.org...");
    write_web_searching_status_into(&mut buf, "rust os");
    assert_eq!(buf, "Searching 'rust os'...");
    write_web_loaded_status_into(&mut buf, 200, 142);
    assert_eq!(buf, "Loaded in 142 ms");
    write_web_loaded_status_into(&mut buf, 299, 0);
    assert_eq!(buf, "Loaded in 0 ms");
    write_web_loaded_status_into(&mut buf, 404, 15);
    assert_eq!(buf, "The site answered with the error 404");
    write_web_search_done_status_into(&mut buf, 0, 12);
    assert_eq!(buf, "0 results in 12 ms");
    write_web_search_done_status_into(&mut buf, 1, 12);
    assert_eq!(buf, "1 result in 12 ms");
    write_web_search_done_status_into(&mut buf, 7, 12);
    assert_eq!(buf, "7 results in 12 ms");
    write_installer_found_toast_into(&mut buf, 1);
    assert_eq!(buf, "Found 1 package");
    write_installer_found_toast_into(&mut buf, 5);
    assert_eq!(buf, "Found 5 packages");
    write_installer_error_toast_into(&mut buf, "offline");
    assert_eq!(buf, "App Installer cannot search for this: offline");
    write_sntp_verdict_error_into(&mut buf, "pool.ntp.org", 1_700_000_000, true);
    assert_eq!(
        buf,
        "pool.ntp.org gives unix=1700000000, far from the present time, and no second answer agrees"
    );
    write_sntp_verdict_error_into(&mut buf, "1.2.3.4", -86_400, false);
    assert_eq!(
        buf,
        "1.2.3.4 gives unix=-86400, before the build of this CranOS"
    );

    // Push primitives edge values (0, 9, 10, 99, 100, u64::MAX)
    for v in [0u64, 1, 9, 10, 99, 100, 999, 1000, 9999, 10_000, u64::MAX] {
        buf.clear();
        push_u64_dec(&mut buf, v);
        assert_eq!(buf, format!("{v}"));
    }
    buf.clear();
    push_hex_32(&mut buf, &digest);
    assert_eq!(buf, ref_hex);
}

// ---------------------------------------------------------------------------
// 2. 700+ fail-closed adversarial boundary probes (0 panics)
// ---------------------------------------------------------------------------

#[test]
fn adversarial_boundary_probes_zero_panics() {
    let mut probes = 0usize;

    let malformed_json: [&str; 28] = [
        "",
        "   \t\r\n ",
        "{",
        "}",
        "[",
        "{\"a\":}",
        "{\"a\":1,}",
        "[1,2,]",
        "{\"a\":01}",
        "{\"a\":-01}",
        "{\"a\":1.}",
        "{\"a\":1e}",
        "{\"a\":1e+}",
        "{\"a\":-}",
        "{\"a\":\"unterminated}",
        "{\"a\":\"raw\nnewline\"}",
        "{\"a\":\"raw\x00nul\"}",
        "{\"a\":\"\\x20\"}",
        "{\"a\":\"\\u123\"}",
        "{\"a\":\"\\uD800\"}",
        "{\"a\":\"\\uDC00\"}",
        "{\"a\":\"\\uD800\\u0041\"}",
        "{} trailing",
        "true false",
        "nul",
        "fals",
        "tru",
        "{\"vol\":\"usb0p1\",\"op\":\"open\"} garbage",
    ];

    for bad in malformed_json {
        assert!(parse_sticks_api_request(bad, |_| true).is_err());
        assert!(parse_boot_compare_request(bad).is_err());
        assert!(parse_bootstrap_verify_request(bad).is_err());
        assert!(parse_bootstrap_promote_request(bad).is_err());
        if !bad.trim().is_empty() {
            assert!(parse_bootstrap_rollback_request(bad).is_err());
        }
        probes += 5;
    }

    // Deep nesting JSON bombs (depth > 64 must fail closed without stack overflow)
    let deep_arr = format!("{}{}", "[".repeat(128), "]".repeat(128));
    let deep_obj = format!(
        "{}{}",
        "{\"a\":".repeat(128),
        "1".to_owned() + &"}".repeat(128)
    );
    for bomb in [&deep_arr, &deep_obj] {
        assert!(parse_sticks_api_request(bomb, |_| true).is_err());
        assert!(parse_boot_compare_request(bomb).is_err());
        assert!(parse_bootstrap_verify_request(bomb).is_err());
        assert!(parse_bootstrap_promote_request(bomb).is_err());
        assert!(parse_bootstrap_rollback_request(bomb).is_err());
        probes += 5;
    }

    // Every ASCII control byte 0x00..0x20 inside JSON strings must fail closed
    for ctrl in 0u8..0x20 {
        let mut s = String::from("{\"vol\":\"a");
        s.push(ctrl as char);
        s.push_str("\",\"op\":\"open\"}");
        assert!(parse_sticks_api_request(&s, |_| true).is_err());
        assert!(parse_boot_compare_request(&s).is_err());
        assert!(parse_bootstrap_promote_request(&s).is_err());
        probes += 3;
    }

    // Truncated prefixes of a valid bootstrap verify payload must fail closed (never panic)
    let valid_verify = sample_bootstrap_verify_json(2);
    for cut in (0..valid_verify.len()).step_by(9) {
        let slice = &valid_verify[..cut];
        assert!(parse_bootstrap_verify_request(slice).is_err());
        probes += 1;
    }

    // Invalid integer tokens for boot_budget compare
    for bad_int in [
        "-1",
        "1.5",
        "1e5",
        "\"10\"",
        "true",
        "[]",
        "{}",
        "99999999999999999999999999999",
    ] {
        assert!(parse_boot_compare_opt_u64(Some(bad_int), "max_regression_pct").is_err());
        probes += 1;
    }

    // Overflowing warm_handoff layout arguments must fail closed with None
    for (mp, img, mbr, rsz, g1) in [
        (u64::MAX, u64::MAX, usize::MAX, 24, true),
        (0, u64::MAX, 1024, usize::MAX, false),
        (u64::MAX, 16 << 20, usize::MAX / 2, 24, false),
        (16 << 30, u64::MAX - 4095, 1024, 24, true),
    ] {
        assert!(plan_handoff_meta_pt_layout(mp, img, mbr, rsz, g1).is_none());
        probes += 1;
    }

    // Search index adversarial inputs: empty, 1-byte, 48/49/256-byte words, non-ASCII UTF-8
    let mut scratch = DocIndexScratch::new();
    let long48 = "a".repeat(48);
    let long49 = "b".repeat(49);
    let long300 = "c".repeat(300);
    let weird_docs = [
        "",
        "x",
        "ab",
        "\0\x01\x02\x7F",
        "héllo wörld 🚀 日本語",
        long48.as_str(),
        long49.as_str(),
        long300.as_str(),
    ];
    for &doc in &weird_docs {
        let _ = scratch.extract_trigrams(doc);
        let mut count = 0usize;
        let _ = scratch.extract_terms(doc, |_, _| count += 1);
        let qt = QueryTermsBuf::tokenize(doc);
        let _ = find_best_matching_line_terms(doc, doc, &qt);
        probes += 4;
    }

    // Saturating term frequency (> u16::MAX occurrences of one token) must never overflow/panic
    let mut repeated = String::with_capacity(4 * 70_000);
    for _ in 0..70_000 {
        repeated.push_str("aa ");
    }
    let mut max_tf = 0u16;
    let tc = scratch.extract_terms(&repeated, |term, tf| {
        assert_eq!(term, "aa");
        max_tf = tf;
    });
    assert_eq!(tc, 70_000);
    assert_eq!(max_tf, u16::MAX);
    probes += 1;

    // 200+ extra random-ish malformed fuzz patterns on JSON & VFS helpers
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut scratch_str = String::new();
    for i in 0..240usize {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        scratch_str.clear();
        let alphabet = b"{}[]:,\"\\0123456789-eE.tfnu \t\n";
        let len = (seed as usize % 28) + 1;
        for k in 0..len {
            let idx = ((seed >> ((k % 8) * 7)) as usize + i + k) % alphabet.len();
            scratch_str.push(alphabet[idx] as char);
        }
        let _ = parse_sticks_api_request(&scratch_str, |_| false);
        let _ = parse_boot_compare_request(&scratch_str);
        let _ = parse_bootstrap_promote_request(&scratch_str);
        probes += 3;
    }

    assert!(
        probes >= 700,
        "expected >= 700 adversarial probes, ran {probes}"
    );
}

// ---------------------------------------------------------------------------
// 3. Steady-state (0, 0, 0) allocation canary across 15,000+ operations
// ---------------------------------------------------------------------------

#[test]
fn steady_state_zero_alloc_canary_15k_ops() {
    // Self-check that CountingAlloc genuinely observes heap allocations on this thread.
    let (_, probe_allocs, _, probe_bytes) = measure_allocs(|| {
        let b = Box::new([0u8; 64]);
        std::hint::black_box(b)
    });
    assert!(probe_allocs >= 1 && probe_bytes >= 64);

    let sticks_payload = r#"{"op":"open","vol":"usb0p1"}"#;
    let base_trace = sample_trace_json(0);
    let cand_trace = sample_trace_json(500);
    let compare_payload = format!(
        r#"{{"max_regression_pct":10,"max_regression_us":5000,"profile":"qemu_kvm_ci","baseline":{base_trace},"candidate":{cand_trace}}}"#
    );
    let promote_payload = format!(r#"{{"provenance_hash":"{}"}}"#, hex_of(0x42));
    let rollback_payload = r#"{"target":"recovery","reason":"operator rollback"}"#;
    let doc = sample_rust_source_doc();
    let d1 = [0x11u8; 32];
    let d2 = [0x22u8; 32];
    let shared_names = vec![
        String::from("Firefox"),
        String::from("Code"),
        String::from("Files"),
    ];
    let p0: Vec<(u32, u16)> = (0..32).map(|i| (i * 17, 2)).collect();
    let p1: Vec<(u32, u16)> = (0..24).map(|i| (i * 19, 3)).collect();
    let term_postings: [(f64, &[(u32, u16)]); 2] = [(2.5, &p0), (3.1, &p1)];
    let plist0 = [1u32, 3, 5, 7, 9];
    let plist1 = [3u32, 7, 11];
    let hits = [SearchHitTextView {
        path: "/src/svm.rs",
        line: 42,
        score: 3.25,
        snippet: "pub fn status_json() -> String",
    }];

    // Pre-warm all reusable scratch buffers before entering zero-alloc steady state.
    let mut doc_scratch = DocIndexScratch::new();
    let _ = doc_scratch.extract_trigrams(&doc);
    let _ = doc_scratch.extract_terms(&doc, |_, _| {});
    let mut ranked = Vec::with_capacity(128);
    let mut merge_scratch = Vec::with_capacity(128);
    score_bm25_into(
        4096,
        120.0,
        &term_postings,
        |d| 80 + (d as u32 % 64),
        &mut ranked,
        &mut merge_scratch,
    );
    let mut out = String::with_capacity(1024);

    let (checksum, allocs, reallocs, bytes) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..1000u64 {
            // 1. Zero-DOM JSON parsers (4 ops)
            let s = parse_sticks_api_request(sticks_payload, |v| v == "usb0p1").unwrap();
            acc ^= s.vol.len() as u64;
            let c = parse_boot_compare_request(&compare_payload).unwrap();
            acc ^= c.baseline_raw.unwrap().len() as u64;
            let p = parse_bootstrap_promote_request(&promote_payload).unwrap();
            acc ^= u64::from(p[0]);
            let (tgt, rsn) = parse_bootstrap_rollback_request(rollback_payload).unwrap();
            acc ^= (tgt.len() + rsn.len()) as u64;

            // 2. Search indexing & query hot paths (5 ops)
            if i < 100 {
                acc ^= doc_scratch.extract_trigrams(&doc).len() as u64;
                acc ^= u64::from(doc_scratch.extract_terms(&doc, |t, tf| {
                    acc ^= (t.len() as u64) ^ u64::from(tf);
                }));
            }
            let qt = QueryTermsBuf::tokenize("vmcb_phys npt_cr3 guest_rax");
            let (ln, txt) = find_best_matching_line_terms(&doc, "AMD SVM", &qt);
            acc ^= (ln + txt.len()) as u64;
            let mut ipl = InlinePostingLists::new();
            ipl.push(&plist0);
            ipl.push(&plist1);
            acc ^= ipl.sort_and_as_slice()[0].len() as u64;
            score_bm25_into(
                4096,
                120.0,
                &term_postings,
                |d| 80 + (d as u32 % 64),
                &mut ranked,
                &mut merge_scratch,
            );
            acc ^= ranked.len() as u64;

            // 3. S3 + warm_handoff stack structs (3 ops)
            let mut low = InlineLowRegions::new();
            low.push((0x1000, 0x9_E000, true));
            low.push((0xA_0000, 0x2_0000, false));
            acc ^= low.as_slice().len() as u64;
            let mut blk = S3BlockerList::new();
            blk.push("iommu_busy");
            blk.push("uefi_vm_active");
            acc ^= blk.as_slice().len() as u64;
            let sh = StackSha256Hex::from_digest(&d1);
            acc ^= sh.prefix16().len() as u64;
            acc ^= plan_handoff_meta_pt_layout(16 << 30, 16 << 20, 1024, 24, true)
                .unwrap()
                .total_pages as u64;

            // 4. All zero-core::fmt in-place formatters (10+ ops)
            write_esp_cranos_path_into(&mut out, 0, "SLOTB.MET");
            acc ^= out.len() as u64;
            write_boot_slot_write_note_into(&mut out, 4096, "SLOTB.MET");
            acc ^= out.len() as u64;
            write_boot_slot_digest_mismatch_into(
                &mut out,
                BootSlotDigestMismatchKind::SlotImage,
                &d1,
                &d2,
            );
            acc ^= out.len() as u64;
            write_boot_slot_tool_display_into(&mut out, "status", true);
            acc ^= out.len() as u64;
            write_warm_oom_error_into(&mut out, 2048);
            acc ^= out.len() as u64;
            write_stick_notice_into(&mut out, StickNotice::EjectOk { title: "Drive" });
            acc ^= out.len() as u64;
            write_shared_container_name_into(&mut out, &shared_names);
            acc ^= out.len() as u64;
            write_web_loaded_status_into(&mut out, 200, i);
            acc ^= out.len() as u64;
            write_web_search_done_status_into(&mut out, (i % 3) as usize, i);
            acc ^= out.len() as u64;
            write_sntp_verdict_error_into(
                &mut out,
                "pool.ntp.org",
                1_700_000_000i64 + i as i64,
                i % 2 == 0,
            );
            acc ^= out.len() as u64;
            write_search_hits_text_into(&mut out, "svm", "bm25", i, &hits);
            acc ^= out.len() as u64;
        }
        acc
    });

    assert_ne!(checksum, 0);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "steady-state hot paths must perform zero allocations (got allocs={allocs}, reallocs={reallocs}, bytes={bytes})"
    );
}

// ---------------------------------------------------------------------------
// 4. Paired --release ABAB microbenchmarks with rotating FNV-1a checksums
// ---------------------------------------------------------------------------

fn run_abab<A, B>(name: &str, iters: usize, mut baseline: A, mut optimized: B) -> (f64, f64, f64)
where
    A: FnMut(usize) -> u64,
    B: FnMut(usize) -> u64,
{
    let mut base_times = [0.0f64; 3];
    let mut opt_times = [0.0f64; 3];
    let mut ck_base = 0u64;
    let mut ck_opt = 0u64;

    let _ = std::hint::black_box(baseline(0));
    let _ = std::hint::black_box(optimized(0));
    for round in 0..3 {
        if round % 2 == 0 {
            let t0 = Instant::now();
            let mut acc = 0u64;
            for i in 0..iters {
                acc = acc.rotate_left(7) ^ baseline(i);
            }
            base_times[round] = t0.elapsed().as_nanos() as f64 / iters as f64;
            ck_base = std::hint::black_box(acc);

            let t1 = Instant::now();
            let mut acc = 0u64;
            for i in 0..iters {
                acc = acc.rotate_left(7) ^ optimized(i);
            }
            opt_times[round] = t1.elapsed().as_nanos() as f64 / iters as f64;
            ck_opt = std::hint::black_box(acc);
        } else {
            let t1 = Instant::now();
            let mut acc = 0u64;
            for i in 0..iters {
                acc = acc.rotate_left(7) ^ optimized(i);
            }
            opt_times[round] = t1.elapsed().as_nanos() as f64 / iters as f64;
            ck_opt = std::hint::black_box(acc);

            let t0 = Instant::now();
            let mut acc = 0u64;
            for i in 0..iters {
                acc = acc.rotate_left(7) ^ baseline(i);
            }
            base_times[round] = t0.elapsed().as_nanos() as f64 / iters as f64;
            ck_base = std::hint::black_box(acc);
        }
    }

    assert_ne!(ck_base, 0, "{name}: zero baseline checksum");
    assert_eq!(ck_base, ck_opt, "{name}: checksum mismatch");

    base_times.sort_by(|a, b| a.total_cmp(b));
    opt_times.sort_by(|a, b| a.total_cmp(b));
    let med_base = base_times[1];
    let med_opt = opt_times[1];
    let speedup = med_base / med_opt.max(1e-9);
    println!(
        "[ABAB] {name:<34} base={med_base:9.1} ns/op | opt={med_opt:9.1} ns/op | speedup={speedup:5.2}x | ck={ck_opt:#018x}"
    );
    (med_base, med_opt, speedup)
}

#[test]
fn abab_release_boot_s3_search_benchmarks() {
    // 1. search_index doc term extraction: DocIndexScratch flat sort vs per-token BTreeMap<String, u16>
    {
        let doc = sample_rust_source_doc();
        let mut scratch = DocIndexScratch::new();
        let _ = scratch.extract_terms(&doc, |_, _| {});
        run_abab(
            "search_index_doc_terms_scratch",
            300,
            |_i| {
                let bytes = doc.as_bytes();
                let mut tf_map: BTreeMap<String, u16> = BTreeMap::new();
                let mut idx = 0usize;
                let mut tc = 0u32;
                while idx < bytes.len() {
                    if bytes[idx].is_ascii_alphanumeric() || bytes[idx] == b'_' {
                        let start = idx;
                        while idx < bytes.len()
                            && (bytes[idx].is_ascii_alphanumeric() || bytes[idx] == b'_')
                        {
                            idx += 1;
                        }
                        let len = idx - start;
                        if (2..=48).contains(&len) {
                            tc = tc.saturating_add(1);
                            let mut tok = String::with_capacity(len);
                            for &b in &bytes[start..idx] {
                                tok.push(b.to_ascii_lowercase() as char);
                            }
                            let e = tf_map.entry(tok).or_insert(0);
                            *e = e.saturating_add(1);
                        }
                    } else {
                        idx += 1;
                    }
                }
                let mut h = 0xcbf2_9ce4_8422_2325u64;
                for (term, tf) in &tf_map {
                    h = h.rotate_left(5) ^ fnv1a_64(term.as_bytes()) ^ u64::from(*tf);
                }
                h ^ u64::from(tc)
            },
            |_i| {
                let mut h = 0xcbf2_9ce4_8422_2325u64;
                let tc = scratch.extract_terms(&doc, |term, tf| {
                    h = h.rotate_left(5) ^ fnv1a_64(term.as_bytes()) ^ u64::from(tf);
                });
                h ^ u64::from(tc)
            },
        );
    }

    // 2. search_index BM25 sparse 2-pointer merge vs dense vec![0.0; 16384]
    {
        let n_docs = 16_384usize;
        let tok_counts: Vec<u32> = (0..n_docs).map(|i| 40 + ((i * 29) % 300) as u32).collect();
        let avg_dl = 180.0f64;
        let t0: Vec<(u32, u16)> = (0..n_docs)
            .filter(|i| i % 211 == 0)
            .map(|i| (i as u32, (1 + i % 7) as u16))
            .collect();
        let t1: Vec<(u32, u16)> = (0..n_docs)
            .filter(|i| i % 307 == 0)
            .map(|i| (i as u32, (1 + i % 5) as u16))
            .collect();
        let t2: Vec<(u32, u16)> = (0..n_docs)
            .filter(|i| i % 401 == 0)
            .map(|i| (i as u32, (1 + i % 4) as u16))
            .collect();
        let term_postings: [(f64, &[(u32, u16)]); 3] = [(4.2, &t0), (4.8, &t1), (5.1, &t2)];
        let mut ranked = Vec::with_capacity(256);
        let mut merge_scratch = Vec::with_capacity(256);

        run_abab(
            "search_index_bm25_sparse_16k",
            1000,
            |_i| {
                let mut scores = vec![0.0f64; n_docs];
                let mut touched = Vec::new();
                for &(idf, postings) in &term_postings {
                    for &(doc_id, tf_u) in postings {
                        let d = doc_id as usize;
                        let tf = f64::from(tf_u);
                        let dl = f64::from(tok_counts[d]);
                        let denom = tf + 1.2 * (1.0 - 0.75 + 0.75 * (dl / avg_dl));
                        if scores[d] == 0.0 {
                            touched.push(doc_id);
                        }
                        scores[d] += idf * (tf * 2.2) / denom;
                    }
                }
                touched.sort_unstable();
                let mut h = 0xcbf2_9ce4_8422_2325u64;
                for d in touched {
                    h = h.rotate_left(7) ^ u64::from(d) ^ scores[d as usize].to_bits();
                }
                h
            },
            |_i| {
                score_bm25_into(
                    n_docs,
                    avg_dl,
                    &term_postings,
                    |d| tok_counts[d],
                    &mut ranked,
                    &mut merge_scratch,
                );
                let mut h = 0xcbf2_9ce4_8422_2325u64;
                for &(d, sc) in &ranked {
                    h = h.rotate_left(7) ^ u64::from(d) ^ sc.to_bits();
                }
                h
            },
        );
    }

    // 3. toolchain_bootstrap verify JSON: single-pass zero-DOM vs full BTreeMap DOM -> BootstrapChain
    {
        let body = sample_bootstrap_verify_json(4);
        let parse_dom_stage = |obj: &BTreeMap<String, RefVal>, default: BootstrapStage| {
            let h = |k: &str| hex_decode_32(obj[k].as_str().unwrap()).unwrap();
            let opt_h = |k: &str| match obj.get(k) {
                None | Some(RefVal::Null) => None,
                Some(v) => Some(hex_decode_32(v.as_str().unwrap()).unwrap()),
            };
            StageProvenance {
                stage: default,
                compiler_sha256: h("compiler_sha256"),
                parent_compiler_sha256: opt_h("parent_compiler_sha256"),
                linker_sha256: h("linker_sha256"),
                sysroot_manifest_sha256: h("sysroot_manifest_sha256"),
                source_closure_sha256: h("source_closure_sha256"),
                target_triple: String::from(obj["target_triple"].as_str().unwrap()),
                deterministic_flags: obj
                    .get("deterministic_flags")
                    .and_then(RefVal::as_str)
                    .map(String::from)
                    .unwrap_or_default(),
                built_artifact_sha256: h("built_artifact_sha256"),
                built_kernel_sha256: opt_h("built_kernel_sha256"),
            }
        };
        run_abab(
            "bootstrap_verify_zero_dom_json",
            400,
            |_i| {
                let dom = RefDomParser::parse(&body).unwrap();
                let obj = dom.as_object().unwrap();
                let rec =
                    parse_dom_stage(obj["recovery"].as_object().unwrap(), BootstrapStage::StageA);
                let sa =
                    parse_dom_stage(obj["stage_a"].as_object().unwrap(), BootstrapStage::StageA);
                let sb =
                    parse_dom_stage(obj["stage_b"].as_object().unwrap(), BootstrapStage::StageB);
                let sc =
                    parse_dom_stage(obj["stage_c"].as_object().unwrap(), BootstrapStage::StageC);
                let diff = obj["differential"].as_object().unwrap();
                let ref_rustc =
                    hex_decode_32(diff["reference_rustc_sha256"].as_str().unwrap()).unwrap();
                let raw_cases = diff["cases"].as_array().unwrap();
                let mut cases = Vec::with_capacity(raw_cases.len());
                for item in raw_cases {
                    let c = item.as_object().unwrap();
                    cases.push(DifferentialCase {
                        name: String::from(c["name"].as_str().unwrap()),
                        reference_rustc_sha256: ref_rustc,
                        reference_output_sha256: hex_decode_32(
                            c["reference_output_sha256"].as_str().unwrap(),
                        )
                        .unwrap(),
                        candidate_output_sha256: hex_decode_32(
                            c["candidate_output_sha256"].as_str().unwrap(),
                        )
                        .unwrap(),
                        reference_exit_code: c["reference_exit_code"].as_i64().unwrap() as i32,
                        candidate_exit_code: c["candidate_exit_code"].as_i64().unwrap() as i32,
                    });
                }
                let chain = BootstrapChain {
                    stage_a: sa,
                    stage_b: sb,
                    stage_c: sc,
                    differential: DifferentialCorpus {
                        reference_rustc_sha256: ref_rustc,
                        cases,
                    },
                };
                fnv1a_64(&rec.compiler_sha256)
                    ^ fnv1a_64(&chain.stage_c.compiler_sha256)
                    ^ (chain.differential.cases.len() as u64)
                    ^ fnv1a_64(chain.differential.cases[3].name.as_bytes())
            },
            |_i| {
                let req = parse_bootstrap_verify_request(&body).unwrap();
                let rec = req.recovery.unwrap();
                let chain = req.chain.unwrap();
                fnv1a_64(&rec.compiler_sha256)
                    ^ fnv1a_64(&chain.stage_c.compiler_sha256)
                    ^ (chain.differential.cases.len() as u64)
                    ^ fnv1a_64(chain.differential.cases[3].name.as_bytes())
            },
        );
    }

    // 4. boot_budget compare JSON: zero-DOM zero-copy slice vs DOM + re-serialization
    {
        let base_trace = sample_trace_json(0);
        let cand_trace = sample_trace_json(2500);
        let body = format!(
            r#"{{"max_regression_pct":15,"max_regression_us":25000,"profile":"bare_metal_daily_driver","baseline":{base_trace},"candidate":{cand_trace}}}"#
        );
        run_abab(
            "boot_compare_zero_dom_json",
            800,
            |_i| {
                let dom = RefDomParser::parse(&body).unwrap();
                let obj = dom.as_object().unwrap();
                let pct = obj["max_regression_pct"].as_u64().unwrap();
                let us = obj["max_regression_us"].as_u64().unwrap();
                let b_str = obj["baseline"].to_json_string();
                let c_str = obj["candidate"].to_json_string();
                let bt = parse_trace_json(&b_str).unwrap();
                let ct = parse_trace_json(&c_str).unwrap();
                pct ^ us
                    ^ bt.tsc_hz
                    ^ bt.uefi_to_first_frame_ms.unwrap_or(0)
                    ^ ct.uefi_to_first_frame_ms.unwrap_or(0)
                    ^ (bt.phases.len() as u64)
            },
            |_i| {
                let req = parse_boot_compare_request(&body).unwrap();
                let pct =
                    parse_boot_compare_opt_u64(req.raw_max_regression_pct, "max_regression_pct")
                        .unwrap()
                        .unwrap();
                let us = parse_boot_compare_opt_u64(req.raw_max_regression_us, "max_regression_us")
                    .unwrap()
                    .unwrap();
                let bt = parse_trace_json(req.baseline_raw.unwrap()).unwrap();
                let ct = parse_trace_json(req.candidate_raw.unwrap()).unwrap();
                pct ^ us
                    ^ bt.tsc_hz
                    ^ bt.uefi_to_first_frame_ms.unwrap_or(0)
                    ^ ct.uefi_to_first_frame_ms.unwrap_or(0)
                    ^ (bt.phases.len() as u64)
            },
        );
    }

    // 5. sticks::api JSON: zero-DOM vs DOM parser
    {
        let payload = r#"{"vol":"usb0p1","op":"eject","meta":{"source":"ui","rev":7}}"#;
        run_abab(
            "sticks_api_zero_dom_json",
            3000,
            |_i| {
                let dom = RefDomParser::parse(payload).unwrap();
                let obj = dom.as_object().unwrap();
                let vol = obj["vol"].as_str().unwrap();
                let op = obj["op"].as_str().unwrap();
                fnv1a_64(vol.as_bytes()) ^ u64::from(op == "eject")
            },
            |_i| {
                let req = parse_sticks_api_request(payload, |v| v == "usb0p1").unwrap();
                fnv1a_64(req.vol.as_bytes()) ^ u64::from(req.op == SticksApiOp::Eject)
            },
        );
    }

    // 6. s3_sleep + warm_handoff stack buffers vs heap Vec + String
    {
        let digest = [0x5Au8; 32];
        run_abab(
            "s3_warm_inline_regions_hex",
            3000,
            |_i| {
                let mut regs: Vec<(u64, u64, bool)> = Vec::new();
                for k in 0..12u64 {
                    regs.push((k * 0x1000, 0x1000, k % 2 == 0));
                }
                let mut blks: Vec<&'static str> = Vec::new();
                for tag in ["iommu_busy", "uefi_vm_active"] {
                    blks.push(tag);
                }
                let hx = format_sha256_hex(&digest);
                (regs.len() as u64) ^ (blks.len() as u64) ^ fnv1a_64(hx.as_bytes())
            },
            |_i| {
                let mut regs = InlineLowRegions::new();
                for k in 0..12u64 {
                    regs.push((k * 0x1000, 0x1000, k % 2 == 0));
                }
                let mut blks = S3BlockerList::new();
                blks.push("iommu_busy");
                blks.push("uefi_vm_active");
                let hx = StackSha256Hex::from_digest(&digest);
                (regs.as_slice().len() as u64)
                    ^ (blks.as_slice().len() as u64)
                    ^ fnv1a_64(hx.as_str().as_bytes())
            },
        );
    }

    // 7. boot_slots + session_end + net_tasks zero-core::fmt in-place formatters vs format!
    {
        let d1 = [0x12u8; 32];
        let d2 = [0xABu8; 32];
        let names = vec![
            String::from("Firefox"),
            String::from("VSCode"),
            String::from("Files"),
        ];
        let mut scratch = String::with_capacity(256);
        run_abab(
            "boot_session_net_formatters",
            2000,
            |i| {
                let s1 = format!("/esp{}/EFI/cranos/{}", i % 4, "SLOTB.MET");
                let s2 = format!(
                    "requested sha256 {} does not match slot image digest {}",
                    format_sha256_hex(&d1),
                    format_sha256_hex(&d2)
                );
                let s3 = format!(
                    "The container of {} and {}",
                    names[..2].join(", "),
                    names[2]
                );
                let noun = if i % 2 == 1 { "result" } else { "results" };
                let counted = format!("{} {noun}", i % 2);
                let s4 = format!("{counted} in {i} ms");
                let s5 = format!(
                    "pool.ntp.org gives unix={}, far from the present time, and no second answer agrees",
                    1_700_000_000u64 + i as u64
                );
                fnv1a_64(s1.as_bytes())
                    ^ fnv1a_64(s2.as_bytes())
                    ^ fnv1a_64(s3.as_bytes())
                    ^ fnv1a_64(s4.as_bytes())
                    ^ fnv1a_64(s5.as_bytes())
            },
            |i| {
                write_esp_cranos_path_into(&mut scratch, i % 4, "SLOTB.MET");
                let h1 = fnv1a_64(scratch.as_bytes());
                write_boot_slot_digest_mismatch_into(
                    &mut scratch,
                    BootSlotDigestMismatchKind::SlotImage,
                    &d1,
                    &d2,
                );
                let h2 = fnv1a_64(scratch.as_bytes());
                write_shared_container_name_into(&mut scratch, &names);
                let h3 = fnv1a_64(scratch.as_bytes());
                write_web_search_done_status_into(&mut scratch, i % 2, i as u64);
                let h4 = fnv1a_64(scratch.as_bytes());
                write_sntp_verdict_error_into(
                    &mut scratch,
                    "pool.ntp.org",
                    1_700_000_000i64 + i as i64,
                    true,
                );
                let h5 = fnv1a_64(scratch.as_bytes());
                h1 ^ h2 ^ h3 ^ h4 ^ h5
            },
        );
    }
}
