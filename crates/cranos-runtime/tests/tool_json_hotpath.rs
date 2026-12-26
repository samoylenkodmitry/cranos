use std::alloc::{GlobalAlloc, Layout, System};
use std::borrow::Cow;
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::dev_loop::{AutonomyPolicy, DevCaller, DevOp, DevReceipt, hex_encode_32};
use cranos_runtime::tool_json_hotpath::{
    contains_ascii_case_insensitive, extract_json_bool, extract_json_str_cow,
    extract_json_str_into, extract_json_u64, extract_json_usize, parse_hex16_trimmed,
    parse_subsys_hex, parse_underscored_f64, parse_underscored_i64_or_u64,
    parse_underscored_u64_radix, push_hex_u8, push_hex_u16, write_autonomy_policy_json_into,
    write_cranscript_float_into, write_custom_tool_schema_into, write_dev_receipt_json_into,
    write_gpu_upload_progress_into, write_hex32_lower_into, write_i64_dec_into,
    write_opt_hex32_json_into,
};

struct CountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING.try_with(|c| {
            if c.get() {
                let _ = THREAD_ALLOCS.try_with(|n| n.set(n.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

fn count_thread_allocs<R>(f: impl FnOnce() -> R) -> (usize, R) {
    THREAD_ALLOCS.with(|n| n.set(0));
    COUNTING.with(|c| c.set(true));
    let res = f();
    COUNTING.with(|c| c.set(false));
    let count = THREAD_ALLOCS.with(|n| n.get());
    (count, res)
}

fn ref_json_escape(s: &str) -> String {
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

fn ref_extract_json_str(json: &str, key: &str) -> Option<String> {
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
                        b'u' => {
                            let hex =
                                |start| u16::from_str_radix(json.get(start..start + 4)?, 16).ok();
                            let high = hex(i + 1)?;
                            i += 4;
                            let scalar = if (0xd800..=0xdbff).contains(&high) {
                                if json.get(i + 1..i + 3)? != "\\u" {
                                    return None;
                                }
                                let low = hex(i + 3)?;
                                if !(0xdc00..=0xdfff).contains(&low) {
                                    return None;
                                }
                                i += 6;
                                0x10000 + ((high as u32 - 0xd800) << 10) + (low as u32 - 0xdc00)
                            } else {
                                high as u32
                            };
                            out.push(char::from_u32(scalar)?);
                        }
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

fn ref_extract_json_u64(json: &str, key: &str) -> Option<u64> {
    let raw = ref_extract_json_str(json, key)?;
    let t = raw.trim();
    if let Some(h) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u64::from_str_radix(h, 16).ok()
    } else if let Some(b) = t.strip_prefix("0b").or_else(|| t.strip_prefix("0B")) {
        u64::from_str_radix(b, 2).ok()
    } else {
        t.parse::<u64>().ok()
    }
}

fn ref_extract_json_bool(json: &str, key: &str) -> Option<bool> {
    let s = ref_extract_json_str(json, key)?;
    if s.eq_ignore_ascii_case("true") || s == "1" {
        Some(true)
    } else if s.eq_ignore_ascii_case("false") || s == "0" {
        Some(false)
    } else {
        None
    }
}

fn ref_format_policy_json(p: AutonomyPolicy) -> String {
    format!(
        "{{\"allow_llm_build_and_test\":{},\"allow_llm_driver_trial\":{},\"allow_llm_driver_install\":{},\"allow_llm_pci_driver_install\":{},\"allow_llm_kernel_trial\":{},\"allow_llm_kernel_promote\":{},\"allow_llm_rollback\":{},\"revision\":{}}}",
        p.allow_llm_build_and_test,
        p.allow_llm_driver_trial,
        p.allow_llm_driver_install,
        p.allow_llm_pci_driver_install,
        p.allow_llm_kernel_trial,
        p.allow_llm_kernel_promote,
        p.allow_llm_rollback,
        p.revision
    )
}

fn ref_format_opt_hash(h: Option<[u8; 32]>) -> String {
    match h {
        Some(dig) => format!("\"{}\"", hex_encode_32(&dig)),
        None => String::from("null"),
    }
}

fn ref_format_receipt_json(r: &DevReceipt) -> String {
    let parent = r
        .parent_receipt_id
        .map_or_else(|| String::from("null"), |v| format!("{v}"));
    format!(
        "{{\"id\":{},\"timestamp_ns\":{},\"op\":\"{}\",\"caller\":\"{}\",\"ok\":{},\"policy_denied\":{},\"subject\":\"{}\",\"input_sha256\":{},\"artifact_sha256\":{},\"parent_receipt_id\":{},\"detail\":\"{}\",\"prev_hash\":\"{}\",\"entry_hash\":\"{}\"}}",
        r.id,
        r.timestamp_ns,
        r.op.as_str(),
        r.caller.as_str(),
        r.ok,
        r.policy_denied,
        ref_json_escape(&r.subject),
        ref_format_opt_hash(r.input_sha256),
        ref_format_opt_hash(r.artifact_sha256),
        parent,
        ref_json_escape(&r.detail),
        hex_encode_32(&r.prev_hash),
        hex_encode_32(&r.entry_hash)
    )
}

fn sample_receipt(id: u64) -> DevReceipt {
    DevReceipt {
        id,
        timestamp_ns: 1_735_123_456_789 + id * 1000,
        op: DevOp::BuildSubmit,
        caller: DevCaller::Llm,
        ok: true,
        policy_denied: false,
        subject: String::from("snap:42 \"quote\"\\path\nline2"),
        input_sha256: Some([0xAB; 32]),
        artifact_sha256: if id.is_multiple_of(2) {
            Some([0x0F; 32])
        } else {
            None
        },
        parent_receipt_id: if id > 1 { Some(id - 1) } else { None },
        detail: String::from("snapshot=42\tfiles=3\x07ok"),
        prev_hash: [0x12; 32],
        entry_hash: [0xFE; 32],
    }
}

#[test]
fn bit_exact_parity_zero_alloc_and_500_adversarial_probes() {
    let (canary, _) = count_thread_allocs(|| {
        let v: Vec<u8> = Vec::with_capacity(64);
        black_box(v.len())
    });
    assert!(
        canary >= 1,
        "allocator canary must observe real allocations"
    );

    // 1. JSON extractor exact parity across strings, escapes, surrogates, arrays, primitives,
    // key-as-value shadowing, whitespace, and missing fields.
    let payloads = [
        r#"{"name":"read_file","path":"/ram/src/main.rs","start_line":10,"max_lines":200,"append":false}"#,
        r#"{"note":"mentions \"path\" without colon","path":"line1\nline2\t\"quoted\"\\end\r"}"#,
        r#"{"emoji":"hi \uD83D\uDE80 rocket \u0041","hex":"0x1a2B","bin":"0b10110","flag":"TRUE","zero":0,"one":1}"#,
        r#"{"code":[0x0f, 0x31, [1, 2], 0xc3],"timeout_ms":5000,"ok":true}"#,
        r#"{"a":"unterminated string without quote"#,
        r#"{"bad_u":"\uZZZZ","lone":"\uD83D","bad_pair":"\uD83D\u0041","trunc_u":"\u12"}"#,
        r#"{"utf8":"日本語テスト😀🚀","empty":"","spaces"   :   "ok"}"#,
    ];
    let keys = [
        "name",
        "path",
        "start_line",
        "max_lines",
        "append",
        "note",
        "emoji",
        "hex",
        "bin",
        "flag",
        "zero",
        "one",
        "code",
        "timeout_ms",
        "ok",
        "a",
        "bad_u",
        "lone",
        "bad_pair",
        "trunc_u",
        "utf8",
        "empty",
        "spaces",
        "missing",
    ];
    let mut reuse = String::with_capacity(256);
    for &p in &payloads {
        for &k in &keys {
            let expected_s = ref_extract_json_str(p, k);
            let got_cow = extract_json_str_cow(p, k);
            assert_eq!(
                got_cow.as_deref(),
                expected_s.as_deref(),
                "str mismatch key={k:?} payload={p:?}"
            );
            let got_into = extract_json_str_into(&mut reuse, p, k);
            assert_eq!(got_into, expected_s.is_some());
            if let Some(exp) = &expected_s {
                assert_eq!(&reuse, exp);
            }
            assert_eq!(extract_json_u64(p, k), ref_extract_json_u64(p, k));
            assert_eq!(
                extract_json_usize(p, k),
                ref_extract_json_u64(p, k).map(|v| v as usize)
            );
            assert_eq!(extract_json_bool(p, k), ref_extract_json_bool(p, k));
        }
    }

    // 2. Hex, subsys, ASCII case-insensitive substring, and dev_loop receipt/policy JSON parity.
    assert_eq!(parse_hex16_trimmed(" 0x10De "), Some(0x10de));
    assert_eq!(parse_hex16_trimmed("1f02"), Some(0x1f02));
    assert_eq!(parse_hex16_trimmed("0x10000"), None);
    assert_eq!(parse_subsys_hex("10de:1f02"), Some((0x10de, 0x1f02)));
    assert_eq!(parse_subsys_hex("0x8086:0x2723"), Some((0x8086, 0x2723)));
    assert_eq!(parse_subsys_hex("bad"), None);

    let haystacks = [
        "",
        "Qwen4-35B-A3B-Q4_K_M.gguf",
        "/mnt/models/DeepSeek-Coder-V2.gguf",
        "日本語 MixedCase_Model.GGUF",
    ];
    let needles = [
        "",
        "q4_k_m",
        "QWEN4",
        "deepseek",
        "mixedcase",
        "missing",
        "gguf",
    ];
    for &h in &haystacks {
        for &n in &needles {
            assert_eq!(
                contains_ascii_case_insensitive(h, n),
                h.to_ascii_lowercase().contains(&n.to_ascii_lowercase())
            );
        }
    }

    let policy = AutonomyPolicy {
        allow_llm_build_and_test: true,
        allow_llm_driver_trial: true,
        allow_llm_driver_install: false,
        allow_llm_pci_driver_install: false,
        allow_llm_kernel_trial: true,
        allow_llm_kernel_promote: false,
        allow_llm_rollback: true,
        revision: 7,
    };
    reuse.clear();
    write_autonomy_policy_json_into(&mut reuse, policy);
    assert_eq!(reuse, ref_format_policy_json(policy));

    for id in 1..=4u64 {
        let r = sample_receipt(id);
        reuse.clear();
        write_dev_receipt_json_into(&mut reuse, &r);
        assert_eq!(reuse, ref_format_receipt_json(&r));
    }

    reuse.clear();
    write_hex32_lower_into(&mut reuse, &[0x0a; 32]);
    assert_eq!(reuse, hex_encode_32(&[0x0a; 32]));
    reuse.clear();
    write_opt_hex32_json_into(&mut reuse, None);
    assert_eq!(reuse, "null");
    reuse.clear();
    push_hex_u8(&mut reuse, 0x0f);
    push_hex_u16(&mut reuse, 0x10de);
    assert_eq!(reuse, "0f10de");

    reuse.clear();
    write_custom_tool_schema_into(&mut reuse, "my_tool", "Runs \"fast\"\nnow");
    assert_eq!(
        reuse,
        r#"{"description":"Runs \"fast\"\nnow","name":"my_tool","parameters":{"properties":{"arg":{"type":"string"}},"type":"object"},"type":"function"}"#
    );

    write_gpu_upload_progress_into(&mut reuse, 17, 40);
    assert_eq!(reuse, "Uploading weights to graphics card (17/40)...");

    // 3. CranScript numeric parser & value display parity.
    assert_eq!(
        parse_underscored_u64_radix("dead_beef", 16),
        Some(0xdead_beef)
    );
    assert_eq!(
        parse_underscored_u64_radix("1010_0101", 2),
        Some(0b1010_0101)
    );
    assert_eq!(parse_underscored_i64_or_u64("1_000_000"), Some(1_000_000));
    assert_eq!(
        parse_underscored_i64_or_u64("18_446_744_073_709_551_615"),
        Some(-1)
    );
    assert_eq!(parse_underscored_f64("3_141.59_26"), Some(3141.5926));
    let long_lit = format!("{}42", "0_".repeat(80));
    assert_eq!(parse_underscored_i64_or_u64(&long_lit), Some(42));

    for v in [i64::MIN, -123456789, -1, 0, 1, 987654321, i64::MAX] {
        reuse.clear();
        write_i64_dec_into(&mut reuse, v);
        assert_eq!(reuse, format!("{v}"));
    }
    for f in [
        0.0,
        -0.0,
        1.0,
        12.3456789,
        -0.000001,
        1e18,
        1e80,
        f64::NAN,
        f64::INFINITY,
    ] {
        reuse.clear();
        write_cranscript_float_into(&mut reuse, f);
        let exp = format!("{f:.6}");
        let exp = exp.trim_end_matches('0').trim_end_matches('.');
        assert_eq!(reuse, exp, "float={f}");
    }

    // 4. 500+ adversarial malformed JSON / truncated escapes / nested brackets / huge ints / UTF-8 probes.
    let mut state = 0x5EED_CAFE_1234_5678u64;
    let alphabet: &[u8] = b"\"\\:[]{},\n\r\t u0123456789abcdefABCDEF-xXkkey";
    let mut probe = String::with_capacity(128);
    let mut probe_count = 0usize;
    for round in 0..560usize {
        probe.clear();
        if round % 7 == 0 {
            probe.push_str("{\"k\":");
            for _ in 0..(round % 40) {
                probe.push('[');
            }
            probe.push_str("\\uD800\\u");
        } else if round % 11 == 0 {
            probe.push_str("{\"k\":\"");
            probe.push_str(&"\\".repeat(round % 19));
            probe.push_str("uD83D\\uDE");
            probe.push_str("😀é");
        } else if round % 13 == 0 {
            probe.push_str("{\"k\":");
            probe.push_str(&"9".repeat(30 + (round % 25)));
            probe.push('}');
        } else {
            let len = (round * 13) % 96;
            for _ in 0..len {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let idx = (state as usize) % alphabet.len();
                probe.push(alphabet[idx] as char);
            }
        }
        let expected = ref_extract_json_str(&probe, "k");
        let got = extract_json_str_cow(&probe, "k");
        assert_eq!(
            got.as_deref(),
            expected.as_deref(),
            "adversarial probe #{round} mismatch: {probe:?}"
        );
        let _ = extract_json_u64(&probe, "k");
        let _ = extract_json_bool(&probe, "k");
        probe_count += 1;
    }
    assert!(probe_count >= 500);

    // 5. Strict 0-allocation steady-state proof across 10,000 hot-path cycles!
    let json_sample = r#"{"action":"read","path":"/ram/src/main.rs","start_line":42,"max_lines":120,"append":false,"timeout_ms":5000,"subsys":"10de:1f02"}"#;
    let receipt = sample_receipt(99);
    let mut out = String::with_capacity(1024);
    let (allocs_json, acc1) = count_thread_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..10_000 {
            if let Some(Cow::Borrowed(a)) = extract_json_str_cow(json_sample, "action") {
                acc += a.len();
            }
            if let Some(Cow::Borrowed(p)) = extract_json_str_cow(json_sample, "path") {
                acc += p.len();
            }
            acc += extract_json_u64(json_sample, "start_line").unwrap_or(0) as usize;
            acc += extract_json_usize(json_sample, "max_lines").unwrap_or(0);
            acc += usize::from(extract_json_bool(json_sample, "append").unwrap_or(true));
            if let Some(Cow::Borrowed(sub)) = extract_json_str_cow(json_sample, "subsys")
                && let Some((v, d)) = parse_subsys_hex(sub)
            {
                acc += usize::from(v) + usize::from(d);
            }
        }
        acc
    });
    let (allocs_receipt, acc2) = count_thread_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..10_000 {
            out.clear();
            write_dev_receipt_json_into(&mut out, &receipt);
            write_autonomy_policy_json_into(&mut out, policy);
            acc += out.len();
        }
        acc
    });
    let (allocs_script_model, acc3) = count_thread_allocs(|| {
        let mut acc = 0usize;
        for i in 0..10_000usize {
            if contains_ascii_case_insensitive("Qwen4-35B-A3B-Q4_K_M.gguf", "q4_k_m") {
                acc += 1;
            }
            acc += parse_underscored_u64_radix("dead_beef", 16).unwrap_or(0) as usize;
            acc += parse_underscored_i64_or_u64("1_000_000").unwrap_or(0) as usize;
            acc += parse_underscored_f64("12.34_567").unwrap_or(0.0) as usize;
            out.clear();
            write_i64_dec_into(&mut out, i as i64);
            write_cranscript_float_into(&mut out, 19.3);
            write_gpu_upload_progress_into(&mut out, i & 31, 40);
            acc += out.len();
        }
        acc
    });
    assert_eq!(
        (allocs_json, allocs_receipt, allocs_script_model),
        (0, 0, 0),
        "10,000 steady-state hot-path ops must perform (0, 0, 0) heap allocations"
    );
    assert!(acc1 > 0 && acc2 > 0 && acc3 > 0);
}

#[test]
#[ignore]
fn bench_tool_json_dev_loop_and_loader_abab() {
    let payload = r#"{"action":"read","path":"/ram/src/main.rs","start_line":42,"max_lines":120,"append":false,"timeout_ms":5000,"query":"nvme smart"}"#;
    let receipts: Vec<DevReceipt> = (1..=32).map(sample_receipt).collect();
    let models = [
        (
            "Qwen3 4B Instruct",
            "qwen3-4b-q4_k_m.gguf",
            "/vol0/models/qwen3-4b-q4_k_m.gguf",
        ),
        (
            "Qwen4 35B MoE",
            "qwen4-35b-a3b-q4_k_m.gguf",
            "/vol0/models/qwen4-35b-a3b-q4_k_m.gguf",
        ),
        (
            "DeepSeek Coder",
            "deepseek-coder-v2-q4_k_m.gguf",
            "/ntfs0/AI/deepseek-coder-v2.gguf",
        ),
        (
            "Gemma 3 12B",
            "gemma3-12b-q4_k_m.gguf",
            "/vol0/models/gemma3-12b-q4_k_m.gguf",
        ),
        (
            "Llama 3.3 8B",
            "llama33-8b-q6_k.gguf",
            "/vol0/models/llama33-8b-q6_k.gguf",
        ),
        (
            "Mistral Small",
            "mistral-small-24b-q4_k_m.gguf",
            "/vol0/models/mistral-small.gguf",
        ),
    ];

    let run_base_json = |iters: usize| -> (f64, usize) {
        let mut allocs_one = 0usize;
        let t0 = Instant::now();
        let mut acc = 0usize;
        for i in 0..iters {
            let body = || {
                let a = ref_extract_json_str(payload, "action").unwrap_or_default();
                let p = ref_extract_json_str(payload, "path").unwrap_or_default();
                let s = ref_extract_json_u64(payload, "start_line").unwrap_or(0) as usize;
                let m = ref_extract_json_u64(payload, "max_lines").unwrap_or(0) as usize;
                let ap = usize::from(ref_extract_json_bool(payload, "append").unwrap_or(false));
                let q = ref_extract_json_str(payload, "query").unwrap_or_default();
                a.len() + p.len() + s + m + ap + q.len()
            };
            let (a, n) = if i == 0 {
                count_thread_allocs(body)
            } else {
                (0, body())
            };
            if i == 0 {
                allocs_one = a;
            }
            acc = acc.wrapping_add(black_box(n));
        }
        black_box(acc);
        (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs_one)
    };

    let run_opt_json = |iters: usize| -> (f64, usize) {
        let mut allocs_one = 0usize;
        let t0 = Instant::now();
        let mut acc = 0usize;
        for i in 0..iters {
            let body = || {
                let a = extract_json_str_cow(payload, "action").unwrap_or(Cow::Borrowed(""));
                let p = extract_json_str_cow(payload, "path").unwrap_or(Cow::Borrowed(""));
                let s = extract_json_u64(payload, "start_line").unwrap_or(0) as usize;
                let m = extract_json_usize(payload, "max_lines").unwrap_or(0);
                let ap = usize::from(extract_json_bool(payload, "append").unwrap_or(false));
                let q = extract_json_str_cow(payload, "query").unwrap_or(Cow::Borrowed(""));
                a.len() + p.len() + s + m + ap + q.len()
            };
            let (a, n) = if i == 0 {
                count_thread_allocs(body)
            } else {
                (0, body())
            };
            if i == 0 {
                allocs_one = a;
            }
            acc = acc.wrapping_add(black_box(n));
        }
        black_box(acc);
        (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs_one)
    };

    let run_base_receipts = |iters: usize| -> (f64, usize) {
        let mut allocs_one = 0usize;
        let t0 = Instant::now();
        let mut acc = 0usize;
        for i in 0..iters {
            let body = || {
                let items: Vec<String> = receipts.iter().map(ref_format_receipt_json).collect();
                let joined = format!("{{\"receipts\":[{}]}}\n", items.join(","));
                joined.len()
            };
            let (a, n) = if i == 0 {
                count_thread_allocs(body)
            } else {
                (0, body())
            };
            if i == 0 {
                allocs_one = a;
            }
            acc = acc.wrapping_add(black_box(n));
        }
        black_box(acc);
        (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs_one)
    };

    let run_opt_receipts = |iters: usize| -> (f64, usize) {
        let mut out = String::with_capacity(receipts.len() * 512 + 64);
        let mut allocs_one = 0usize;
        let t0 = Instant::now();
        let mut acc = 0usize;
        for i in 0..iters {
            let mut body = || {
                out.clear();
                out.push_str("{\"receipts\":[");
                for (idx, r) in receipts.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    write_dev_receipt_json_into(&mut out, r);
                }
                out.push_str("]}\n");
                out.len()
            };
            let (a, n) = if i == 0 {
                count_thread_allocs(body)
            } else {
                (0, body())
            };
            if i == 0 {
                allocs_one = a;
            }
            acc = acc.wrapping_add(black_box(n));
        }
        black_box(acc);
        (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs_one)
    };

    let run_base_selector = |iters: usize| -> (f64, usize) {
        let mut allocs_one = 0usize;
        let t0 = Instant::now();
        let mut acc = 0usize;
        for i in 0..iters {
            let body = || {
                let needle = "MISTRAL".trim().to_ascii_lowercase();
                let found = models.iter().position(|(t, f, p)| {
                    t.to_ascii_lowercase().contains(&needle)
                        || f.to_ascii_lowercase().contains(&needle)
                        || p.to_ascii_lowercase().contains(&needle)
                });
                found.unwrap_or(0)
            };
            let (a, n) = if i == 0 {
                count_thread_allocs(body)
            } else {
                (0, body())
            };
            if i == 0 {
                allocs_one = a;
            }
            acc = acc.wrapping_add(black_box(n));
        }
        black_box(acc);
        (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs_one)
    };

    let run_opt_selector = |iters: usize| -> (f64, usize) {
        let mut allocs_one = 0usize;
        let t0 = Instant::now();
        let mut acc = 0usize;
        for i in 0..iters {
            let body = || {
                let needle = "MISTRAL".trim();
                let found = models.iter().position(|(t, f, p)| {
                    contains_ascii_case_insensitive(t, needle)
                        || contains_ascii_case_insensitive(f, needle)
                        || contains_ascii_case_insensitive(p, needle)
                });
                found.unwrap_or(0)
            };
            let (a, n) = if i == 0 {
                count_thread_allocs(body)
            } else {
                (0, body())
            };
            if i == 0 {
                allocs_one = a;
            }
            acc = acc.wrapping_add(black_box(n));
        }
        black_box(acc);
        (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs_one)
    };

    let run_base_script_num = |iters: usize| -> (f64, usize) {
        let mut allocs_one = 0usize;
        let t0 = Instant::now();
        let mut acc = 0usize;
        for i in 0..iters {
            let body = || {
                let c1: String = "dead_beef".chars().filter(|&c| c != '_').collect();
                let v1 = u64::from_str_radix(&c1, 16).unwrap_or(0) as usize;
                let c2: String = "1_000_000".chars().filter(|&c| c != '_').collect();
                let v2 = c2.parse::<i64>().unwrap_or(0) as usize;
                let s = format!("{:.6}", 19.3f64)
                    .trim_end_matches('0')
                    .trim_end_matches('.')
                    .to_string();
                v1 + v2 + s.len()
            };
            let (a, n) = if i == 0 {
                count_thread_allocs(body)
            } else {
                (0, body())
            };
            if i == 0 {
                allocs_one = a;
            }
            acc = acc.wrapping_add(black_box(n));
        }
        black_box(acc);
        (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs_one)
    };

    let run_opt_script_num = |iters: usize| -> (f64, usize) {
        let mut out = String::with_capacity(32);
        let mut allocs_one = 0usize;
        let t0 = Instant::now();
        let mut acc = 0usize;
        for i in 0..iters {
            let mut body = || {
                let v1 = parse_underscored_u64_radix("dead_beef", 16).unwrap_or(0) as usize;
                let v2 = parse_underscored_i64_or_u64("1_000_000").unwrap_or(0) as usize;
                out.clear();
                write_cranscript_float_into(&mut out, 19.3);
                v1 + v2 + out.len()
            };
            let (a, n) = if i == 0 {
                count_thread_allocs(body)
            } else {
                (0, body())
            };
            if i == 0 {
                allocs_one = a;
            }
            acc = acc.wrapping_add(black_box(n));
        }
        black_box(acc);
        (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs_one)
    };

    fn abab<F1, F2>(name: &str, iters: usize, base: F1, opt: F2)
    where
        F1: Fn(usize) -> (f64, usize),
        F2: Fn(usize) -> (f64, usize),
    {
        let (a1, alloc_a) = base(iters);
        let (b1, alloc_b) = opt(iters);
        let (a2, _) = base(iters);
        let (b2, _) = opt(iters);
        let a_avg = 0.5 * (a1 + a2);
        let b_avg = 0.5 * (b1 + b2);
        let speedup = a_avg / b_avg.max(1e-9);
        println!(
            "{name}: baseline={a_avg:.3} us ({alloc_a} allocs) [A1={a1:.3}, A2={a2:.3}] -> opt={b_avg:.3} us ({alloc_b} allocs) [B1={b1:.3}, B2={b2:.3}] => {speedup:.2}x"
        );
        assert_eq!(alloc_b, 0, "{name} optimized path must perform 0 allocs");
    }

    abab("json_6_field_extract", 40_000, run_base_json, run_opt_json);
    abab(
        "dev_loop_32_receipts_json",
        3_000,
        run_base_receipts,
        run_opt_receipts,
    );
    abab(
        "model_selector_6_models",
        50_000,
        run_base_selector,
        run_opt_selector,
    );
    abab(
        "cranscript_num_and_float",
        40_000,
        run_base_script_num,
        run_opt_script_num,
    );
}
