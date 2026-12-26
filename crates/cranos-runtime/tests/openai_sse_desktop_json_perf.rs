use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::Instant;

use cranos_runtime::openai_sse::{
    SseToolCall, SseUsage, push_i32_dec, push_json_escape_loose, push_json_escape_strict,
    push_u64_dec, write_completion_json_into, write_desktop_window_json_into,
    write_sse_content_chunk_into, write_sse_done_into, write_sse_role_chunk_into,
    write_sse_tool_call_chunk_into, write_usage_json_into,
};

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_ALLOCS.with(|flag| {
            if flag.get() {
                THREAD_ALLOC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn count_thread_allocs<R>(f: impl FnOnce() -> R) -> (usize, R) {
    THREAD_ALLOC_COUNT.with(|c| c.set(0));
    TRACK_ALLOCS.with(|flag| flag.set(true));
    let res = f();
    TRACK_ALLOCS.with(|flag| flag.set(false));
    let count = THREAD_ALLOC_COUNT.with(|c| c.get());
    (count, res)
}

fn assert_alloc_canary_active() {
    let (n, boxed) = count_thread_allocs(|| Box::new([0x5Au8; 64]));
    std::hint::black_box(&boxed);
    assert!(
        n >= 1,
        "counting allocator canary failed to observe heap allocation"
    );
}

fn ref_json_escape_strict(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0C' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

fn ref_json_escape_loose(s: &str) -> String {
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

fn ref_usage_json(u: SseUsage) -> String {
    format!(
        "{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}}}}",
        u.prompt_tokens,
        u.completion_tokens,
        u.prompt_tokens + u.completion_tokens,
        u.cached_tokens,
    )
}

fn ref_sse_role_chunk(req_id: &str, created: u64, model: &str) -> String {
    format!(
        "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"\"}},\"finish_reason\":null}}]}}\n\n",
        ref_json_escape_loose(req_id),
        created,
        ref_json_escape_strict(model),
    )
}

fn ref_sse_content_chunk(req_id: &str, created: u64, model: &str, text: &str) -> String {
    format!(
        "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
        ref_json_escape_loose(req_id),
        created,
        ref_json_escape_strict(model),
        ref_json_escape_strict(text),
    )
}

fn ref_sse_tool_call_chunk(
    req_id: &str,
    created: u64,
    model: &str,
    tc_index: usize,
    tc: SseToolCall<'_>,
) -> String {
    format!(
        "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{},\"id\":\"{}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}]}},\"finish_reason\":null}}]}}\n\n",
        ref_json_escape_loose(req_id),
        created,
        ref_json_escape_strict(model),
        tc_index,
        ref_json_escape_strict(tc.id),
        ref_json_escape_strict(tc.name),
        ref_json_escape_strict(tc.arguments_json),
    )
}

fn ref_sse_done(
    req_id: &str,
    created: u64,
    model: &str,
    finish_reason: &str,
    usage: Option<SseUsage>,
) -> String {
    let mut out = format!(
        "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{}\"}}]}}\n\n",
        ref_json_escape_loose(req_id),
        created,
        ref_json_escape_strict(model),
        finish_reason,
    );
    if let Some(u) = usage {
        out.push_str(&format!(
            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[],\"usage\":{}}}\n\n",
            ref_json_escape_loose(req_id),
            created,
            ref_json_escape_strict(model),
            ref_usage_json(u),
        ));
    }
    out.push_str("data: [DONE]\n\n");
    out
}

#[allow(clippy::too_many_arguments)]
fn ref_completion_json(
    req_id: &str,
    created: u64,
    model: &str,
    content: &str,
    tool_calls: &[SseToolCall<'_>],
    finish_reason: &str,
    usage: SseUsage,
    token_ids: Option<&[u32]>,
) -> String {
    let content_field = if content.is_empty() && !tool_calls.is_empty() {
        String::from("null")
    } else {
        format!("\"{}\"", ref_json_escape_strict(content))
    };
    let tc_field = if tool_calls.is_empty() {
        String::new()
    } else {
        let mut arr = String::from("[");
        for (i, tc) in tool_calls.iter().enumerate() {
            if i > 0 {
                arr.push(',');
            }
            arr.push_str(&format!(
                "{{\"id\":\"{}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}",
                ref_json_escape_strict(tc.id),
                ref_json_escape_strict(tc.name),
                ref_json_escape_strict(tc.arguments_json),
            ));
        }
        arr.push(']');
        format!(",\"tool_calls\":{arr}")
    };
    let ids = token_ids.map_or_else(String::new, |tokens| {
        let mut arr = String::from("[");
        for (i, &t) in tokens.iter().enumerate() {
            if i > 0 {
                arr.push(',');
            }
            arr.push_str(&format!("{t}"));
        }
        arr.push(']');
        format!(",\"token_ids\":{arr}")
    });
    format!(
        "{{\"id\":\"{}\",\"object\":\"chat.completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{}{}}},\"finish_reason\":\"{}\"{ids}}}],\"usage\":{}}}\n",
        ref_json_escape_loose(req_id),
        created,
        ref_json_escape_strict(model),
        content_field,
        tc_field,
        finish_reason,
        ref_usage_json(usage),
    )
}

#[test]
fn openai_sse_and_json_escape_bit_exact_parity_and_zero_alloc() {
    assert_alloc_canary_active();

    let mut all_controls = String::from("plain\"quote\\slash\n\r\t\x08\x0C");
    for b in 0u8..=0x20 {
        all_controls.push(b as char);
    }
    all_controls.push_str("🚀日本語_tail");

    let mut got_strict = String::with_capacity(256);
    let mut got_loose = String::with_capacity(256);
    push_json_escape_strict(&mut got_strict, &all_controls);
    push_json_escape_loose(&mut got_loose, &all_controls);
    assert_eq!(got_strict, ref_json_escape_strict(&all_controls));
    assert_eq!(got_loose, ref_json_escape_loose(&all_controls));

    // Decimal formatting boundaries including i32::MIN and u64::MAX.
    let mut dec = String::with_capacity(64);
    for &u in &[0u64, 1, 9, 10, 999, 1_700_000_000, u64::MAX] {
        dec.clear();
        push_u64_dec(&mut dec, u);
        assert_eq!(dec, u.to_string());
    }
    for &i in &[i32::MIN, -123456, -1, 0, 1, 1920, i32::MAX] {
        dec.clear();
        push_i32_dec(&mut dec, i);
        assert_eq!(dec, i.to_string());
    }

    let req_id = "chatcmpl-42\x01\"test";
    let created = 1_765_432_100u64;
    let model = "Qwen4-35B-A3B\n\"Q4_K_M\"";
    let usage = SseUsage {
        prompt_tokens: 1024,
        cached_tokens: 768,
        completion_tokens: 128,
    };
    let tcs = [
        SseToolCall {
            id: "call_7_0",
            name: "read_file",
            arguments_json: "{\"path\":\"/ram/src/main.rs\",\"line\":42}",
        },
        SseToolCall {
            id: "call_7_1",
            name: "run_script",
            arguments_json: "{\"code\":\"print(\\\"ok\\\")\\n\"}",
        },
    ];
    let tok_ids = [151644u32, 8948, 198, 2610, 0, u32::MAX];

    let mut out = String::with_capacity(4096);

    out.clear();
    write_usage_json_into(&mut out, usage);
    assert_eq!(out, ref_usage_json(usage));

    out.clear();
    write_sse_role_chunk_into(&mut out, req_id, created, model);
    assert_eq!(out, ref_sse_role_chunk(req_id, created, model));

    out.clear();
    write_sse_content_chunk_into(&mut out, req_id, created, model, &all_controls);
    assert_eq!(
        out,
        ref_sse_content_chunk(req_id, created, model, &all_controls)
    );

    out.clear();
    write_sse_tool_call_chunk_into(&mut out, req_id, created, model, 1, tcs[1]);
    assert_eq!(
        out,
        ref_sse_tool_call_chunk(req_id, created, model, 1, tcs[1])
    );

    out.clear();
    write_sse_done_into(&mut out, req_id, created, model, "stop", None);
    assert_eq!(out, ref_sse_done(req_id, created, model, "stop", None));

    out.clear();
    write_sse_done_into(&mut out, req_id, created, model, "tool_calls", Some(usage));
    assert_eq!(
        out,
        ref_sse_done(req_id, created, model, "tool_calls", Some(usage))
    );

    // Completion JSON: content-only, tool-calls-with-null-content, and with token_ids.
    out.clear();
    write_completion_json_into(
        &mut out,
        req_id,
        created,
        model,
        &all_controls,
        &[],
        "stop",
        usage,
        Some(&tok_ids),
    );
    assert_eq!(
        out,
        ref_completion_json(
            req_id,
            created,
            model,
            &all_controls,
            &[],
            "stop",
            usage,
            Some(&tok_ids)
        )
    );

    out.clear();
    write_completion_json_into(
        &mut out,
        req_id,
        created,
        model,
        "",
        &tcs,
        "tool_calls",
        usage,
        None,
    );
    assert_eq!(
        out,
        ref_completion_json(req_id, created, model, "", &tcs, "tool_calls", usage, None)
    );

    // Desktop window JSON parity.
    out.clear();
    write_desktop_window_json_into(&mut out, "files", 2, true, false, true, -12, 30, 960, 640);
    assert_eq!(
        out,
        "{\"app\":\"files\",\"ws\":2,\"open\":true,\"minimized\":false,\"maximized\":true,\"x\":-12,\"y\":30,\"w\":960,\"h\":640}"
    );

    // Zero-alloc steady-state proofs over 2,000 SSE chunks + 500 completions + 2,000 desktop rows.
    let (allocs, bytes_written) = count_thread_allocs(|| {
        let mut total = 0usize;
        for i in 0..2000usize {
            out.clear();
            write_sse_content_chunk_into(
                &mut out,
                "chatcmpl-9",
                created,
                "qwen4-35b",
                "hello \"world\"\n",
            );
            total += out.len();
            if i % 4 == 0 {
                out.clear();
                write_completion_json_into(
                    &mut out,
                    "chatcmpl-9",
                    created,
                    "qwen4-35b",
                    "response text",
                    &tcs,
                    "tool_calls",
                    usage,
                    Some(&tok_ids),
                );
                total += out.len();
            }
            out.clear();
            write_desktop_window_json_into(
                &mut out, "chat", 1, true, false, false, 40, 48, 820, 620,
            );
            total += out.len();
        }
        total
    });
    assert_eq!(
        allocs, 0,
        "reusable SSE/completion/desktop JSON formatting must allocate 0 times"
    );
    assert!(bytes_written > 0);
}

fn paired_abab(mut run_base: impl FnMut() -> f64, mut run_opt: impl FnMut() -> f64) -> (f64, f64) {
    std::hint::black_box(run_base());
    std::hint::black_box(run_opt());
    let mut b = Vec::with_capacity(4);
    let mut o = Vec::with_capacity(4);
    for pair in 0..4 {
        if pair % 2 == 0 {
            b.push(run_base());
            o.push(run_opt());
        } else {
            o.push(run_opt());
            b.push(run_base());
        }
    }
    b.sort_by(f64::total_cmp);
    o.sort_by(f64::total_cmp);
    ((b[1] + b[2]) * 0.5, (o[1] + o[2]) * 0.5)
}

#[test]
#[ignore]
fn bench_openai_sse_and_desktop_json() {
    let req_id = "chatcmpl-000042";
    let created = 1_765_432_100u64;
    let model = "Qwen4-35B-A3B-Q4_K_M";
    let tokens: [&str; 8] = [
        "The ",
        "bare-metal ",
        "desktop ",
        "streams ",
        "\"JSON\" ",
        "chunks\n",
        "with ",
        "zero allocs.",
    ];

    // 1. 256-token OpenAI SSE content stream (reusable buffer & standalone single-alloc).
    let iters_sse = 400usize;
    let mut reuse_buf = String::with_capacity(512);
    let (b_sse, o_sse_reuse) = paired_abab(
        || {
            let t0 = Instant::now();
            for _ in 0..iters_sse {
                for i in 0..256 {
                    let s = ref_sse_content_chunk(req_id, created, model, tokens[i & 7]);
                    std::hint::black_box(&s);
                }
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_sse as f64
        },
        || {
            let t0 = Instant::now();
            for _ in 0..iters_sse {
                for i in 0..256 {
                    reuse_buf.clear();
                    write_sse_content_chunk_into(
                        &mut reuse_buf,
                        req_id,
                        created,
                        model,
                        tokens[i & 7],
                    );
                    std::hint::black_box(&reuse_buf);
                }
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_sse as f64
        },
    );
    let (base_sse_allocs, ()) = count_thread_allocs(|| {
        for i in 0..256 {
            let s = ref_sse_content_chunk(req_id, created, model, tokens[i & 7]);
            std::hint::black_box(&s);
        }
    });
    let (opt_sse_allocs, ()) = count_thread_allocs(|| {
        for i in 0..256 {
            reuse_buf.clear();
            write_sse_content_chunk_into(&mut reuse_buf, req_id, created, model, tokens[i & 7]);
            std::hint::black_box(&reuse_buf);
        }
    });
    let (opt_sse_1alloc, ()) = count_thread_allocs(|| {
        for i in 0..256 {
            let mut s = String::new();
            write_sse_content_chunk_into(&mut s, req_id, created, model, tokens[i & 7]);
            std::hint::black_box(&s);
        }
    });
    println!(
        "[bench_sse] 256-tok SSE stream: base={b_sse:.2} us ({base_sse_allocs} allocs) -> opt_into={o_sse_reuse:.2} us ({opt_sse_allocs} allocs, standalone={opt_sse_1alloc} allocs) | speedup={:.2}x",
        b_sse / o_sse_reuse
    );

    // 2. Non-streaming chat.completion with 4 tool calls + 64 token_ids.
    let tcs = [
        SseToolCall {
            id: "call_1_0",
            name: "read_file",
            arguments_json: "{\"path\":\"/ram/src/main.rs\"}",
        },
        SseToolCall {
            id: "call_1_1",
            name: "write_file",
            arguments_json: "{\"path\":\"/ram/src/lib.rs\",\"content\":\"fn ok() {}\"}",
        },
        SseToolCall {
            id: "call_1_2",
            name: "run_script",
            arguments_json: "{\"code\":\"status()\"}",
        },
        SseToolCall {
            id: "call_1_3",
            name: "compose_app",
            arguments_json: "{\"action\":\"preview\",\"name\":\"clock\"}",
        },
    ];
    let tok_ids: Vec<u32> = (1000..1064).collect();
    let usage = SseUsage {
        prompt_tokens: 512,
        cached_tokens: 400,
        completion_tokens: 64,
    };
    let iters_comp = 1000usize;
    let mut comp_buf = String::with_capacity(2048);
    let (b_comp, o_comp) = paired_abab(
        || {
            let t0 = Instant::now();
            for _ in 0..iters_comp {
                let s = ref_completion_json(
                    req_id,
                    created,
                    model,
                    "Completed all requested actions cleanly.",
                    &tcs,
                    "tool_calls",
                    usage,
                    Some(&tok_ids),
                );
                std::hint::black_box(&s);
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_comp as f64
        },
        || {
            let t0 = Instant::now();
            for _ in 0..iters_comp {
                comp_buf.clear();
                write_completion_json_into(
                    &mut comp_buf,
                    req_id,
                    created,
                    model,
                    "Completed all requested actions cleanly.",
                    &tcs,
                    "tool_calls",
                    usage,
                    Some(&tok_ids),
                );
                std::hint::black_box(&comp_buf);
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_comp as f64
        },
    );
    let (base_comp_allocs, _) = count_thread_allocs(|| {
        ref_completion_json(
            req_id,
            created,
            model,
            "Completed all requested actions cleanly.",
            &tcs,
            "tool_calls",
            usage,
            Some(&tok_ids),
        )
    });
    let (opt_comp_allocs, ()) = count_thread_allocs(|| {
        comp_buf.clear();
        write_completion_json_into(
            &mut comp_buf,
            req_id,
            created,
            model,
            "Completed all requested actions cleanly.",
            &tcs,
            "tool_calls",
            usage,
            Some(&tok_ids),
        );
    });
    println!(
        "[bench_completion] chat.completion + 4 tools + 64 token_ids: base={b_comp:.2} us ({base_comp_allocs} allocs) -> opt={o_comp:.2} us ({opt_comp_allocs} allocs) | speedup={:.2}x",
        b_comp / o_comp
    );

    // 3. /desktop 11-window JSON array serialization.
    let apps = [
        "chat", "kiwix", "files", "code", "web", "models", "system", "term", "apps", "guest",
        "cranvr",
    ];
    let iters_win = 4000usize;
    let mut win_buf = String::with_capacity(2048);
    let (b_win, o_win) = paired_abab(
        || {
            let t0 = Instant::now();
            for _ in 0..iters_win {
                let mut out = String::from("[");
                for (i, app) in apps.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&format!(
                        "{{\"app\":\"{}\",\"ws\":{},\"open\":{},\"minimized\":{},\"maximized\":{},\"x\":{},\"y\":{},\"w\":{},\"h\":{}}}",
                        app.to_ascii_lowercase(),
                        1,
                        i < 3,
                        false,
                        i == 0,
                        40 + (i as i32) * 20,
                        48,
                        820,
                        620
                    ));
                }
                out.push(']');
                std::hint::black_box(&out);
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_win as f64
        },
        || {
            let t0 = Instant::now();
            for _ in 0..iters_win {
                win_buf.clear();
                win_buf.push('[');
                for (i, &app) in apps.iter().enumerate() {
                    if i > 0 {
                        win_buf.push(',');
                    }
                    write_desktop_window_json_into(
                        &mut win_buf,
                        app,
                        1,
                        i < 3,
                        false,
                        i == 0,
                        40 + (i as i32) * 20,
                        48,
                        820,
                        620,
                    );
                }
                win_buf.push(']');
                std::hint::black_box(&win_buf);
            }
            t0.elapsed().as_secs_f64() * 1e6 / iters_win as f64
        },
    );
    let (base_win_allocs, ()) = count_thread_allocs(|| {
        let mut out = String::from("[");
        for (i, app) in apps.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"app\":\"{}\",\"ws\":{},\"open\":{},\"minimized\":{},\"maximized\":{},\"x\":{},\"y\":{},\"w\":{},\"h\":{}}}",
                app.to_ascii_lowercase(),
                1,
                i < 3,
                false,
                i == 0,
                40 + (i as i32) * 20,
                48,
                820,
                620
            ));
        }
        out.push(']');
        std::hint::black_box(&out);
    });
    let (opt_win_allocs, ()) = count_thread_allocs(|| {
        win_buf.clear();
        win_buf.push('[');
        for (i, &app) in apps.iter().enumerate() {
            if i > 0 {
                win_buf.push(',');
            }
            write_desktop_window_json_into(
                &mut win_buf,
                app,
                1,
                i < 3,
                false,
                i == 0,
                40 + (i as i32) * 20,
                48,
                820,
                620,
            );
        }
        win_buf.push(']');
    });
    println!(
        "[bench_desktop_win] 11-window /desktop JSON: base={b_win:.2} us ({base_win_allocs} allocs) -> opt={o_win:.2} us ({opt_win_allocs} allocs) | speedup={:.2}x",
        b_win / o_win
    );
}
