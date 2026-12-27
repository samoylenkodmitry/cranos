use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::kernel_lib_npt_pass2_hotpath::{
    FaultInfoView, NptTableStats, SandboxErrorView, SandboxFaultView, StackPanicBuf,
    append_npt_cow_frame_align_err_into, append_npt_cow_ram_align_err_into,
    append_npt_diff_pages_limit_err_into, append_npt_guest_ram_align_err_into,
    append_npt_invalid_dynamic_range_err_into, append_npt_invalid_page_alloc_err_into,
    append_npt_live_pages_limit_err_into, append_npt_range_overlaps_ram_err_into,
    append_npt_snapshot_chunk_oob_err_into, append_npt_snapshot_frame_align_err_into,
    append_npt_span_too_many_err_into, append_npt_sparse_frame_align_err_into,
    append_npt_sparse_ram_align_err_into, append_npt_table_stats_json_into,
    append_npt_unexpected_1g_leaf_err_into, append_npt_untracked_table_page_err_into,
    append_sandbox_error_debug_into, bitmap_word_mask, bitmap_words_count_mapped,
    bitmap_words_has_any_mapped, bitmap_words_has_any_unmapped, bitmap_words_range_all_set,
    bitmap_words_range_any_set, compute_sse_max_hold, compute_sse_safe_emit_end,
    find_stop_sequence_incremental, fmt_npt_cow_frame_align_err, fmt_npt_cow_ram_align_err,
    fmt_npt_diff_pages_limit_err, fmt_npt_guest_ram_align_err, fmt_npt_invalid_dynamic_range_err,
    fmt_npt_invalid_page_alloc_err, fmt_npt_live_pages_limit_err, fmt_npt_range_overlaps_ram_err,
    fmt_npt_snapshot_chunk_oob_err, fmt_npt_snapshot_frame_align_err, fmt_npt_span_too_many_err,
    fmt_npt_sparse_frame_align_err, fmt_npt_sparse_ram_align_err, fmt_npt_unexpected_1g_leaf_err,
    fmt_npt_untracked_table_page_err, format_panic_banner_into, push_rust_debug_str,
    write_npt_table_stats_json_into, write_sandbox_error_debug_into,
};

struct CountingAllocator;

thread_local! {
    static COUNTING_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        let _ = COUNTING_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().saturating_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        let _ = COUNTING_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = REALLOC_COUNT.try_with(|c| c.set(c.get().saturating_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().saturating_add(new_size)));
            }
        });
        out
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    REALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    COUNTING_ACTIVE.with(|a| a.set(true));
    let res = f();
    COUNTING_ACTIVE.with(|a| a.set(false));
    let allocs = ALLOC_COUNT.with(Cell::get);
    let reallocs = REALLOC_COUNT.with(Cell::get);
    let bytes = ALLOC_BYTES.with(Cell::get);
    (res, allocs, reallocs, bytes)
}

fn fnv1a_step(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x1000_0000_01B3);
    }
    h
}

#[derive(Debug)]
#[allow(dead_code)]
struct FaultInfo {
    vector: u64,
    error_code: u64,
    rip: u64,
    cr2: u64,
    rsp: u64,
    rax: u64,
    rbx: u64,
    rcx: u64,
    rdx: u64,
    rsi: u64,
    rdi: u64,
}

#[derive(Debug)]
#[allow(dead_code)]
struct SandboxFault {
    fault: FaultInfo,
    elapsed_ns: u64,
    code_bytes: usize,
    code_offset: Option<usize>,
    faulting_bytes_hex: String,
    pf_reason: String,
    patch_hint: String,
}

#[derive(Debug)]
#[allow(dead_code)]
enum SandboxError {
    NotReady(&'static str),
    Assemble(String),
    Fault(SandboxFault),
}

fn ref_bit_is_set(words: &[u64], chunk_count: usize, idx: usize) -> bool {
    if idx >= chunk_count {
        return true;
    }
    let w = idx >> 6;
    w < words.len() && (words[w] & (1u64 << (idx & 63))) != 0
}

#[test]
fn parity_npt_diags_stats_panic_sandbox_sse_and_bitmaps() {
    // 1. All 15 NPT error formatters: exact byte-for-byte parity + non-clearing append prefix check
    let pa = 0x1234_5678u64;
    let sz = 0x30_0001u64;
    let hpa = 0xDEAD_BEEF_1000u64;
    assert_eq!(
        fmt_npt_invalid_page_alloc_err(pa),
        format!("NPT page allocation {pa:#x} is not a valid 4 KiB physical frame")
    );
    assert_eq!(
        fmt_npt_sparse_ram_align_err(sz),
        format!("sparse NPT guest RAM ({sz:#x} B) must be non-zero and 2 MiB aligned")
    );
    assert_eq!(
        fmt_npt_sparse_frame_align_err(hpa),
        format!("sparse guest frame {hpa:#x} is not 2 MiB aligned")
    );
    assert_eq!(
        fmt_npt_cow_ram_align_err(sz),
        format!("CoW snapshot NPT guest RAM ({sz:#x} B) must be non-zero and 2 MiB aligned")
    );
    assert_eq!(
        fmt_npt_snapshot_chunk_oob_err(2049),
        format!("snapshot chunk {} out of guest RAM bounds", 2049usize)
    );
    assert_eq!(
        fmt_npt_snapshot_frame_align_err(hpa),
        format!("snapshot frame {hpa:#x} is not 2 MiB aligned")
    );
    assert_eq!(
        fmt_npt_guest_ram_align_err(hpa, sz),
        format!("NPT guest RAM {hpa:#x} ({sz:#x} B) must be non-zero and 2 MiB aligned")
    );
    assert_eq!(
        fmt_npt_cow_frame_align_err(hpa),
        format!("CoW private frame {hpa:#x} is not 2 MiB aligned")
    );
    assert_eq!(
        fmt_npt_diff_pages_limit_err(5000, 4096),
        format!(
            "NPT diff requires {} table pages (exceeds limit {})",
            5000, 4096
        )
    );
    assert_eq!(
        fmt_npt_live_pages_limit_err(3900, 300, 4096),
        format!(
            "NPT live table pages {} + {} exceeds limit {}",
            3900, 300, 4096
        )
    );
    for kind in ["PML4 entries", "PDPT entries", "4 KiB PT tables"] {
        assert_eq!(
            fmt_npt_span_too_many_err(kind, 4097),
            format!("NPT diff spans too many {kind} ({})", 4097u64)
        );
    }
    assert_eq!(
        fmt_npt_invalid_dynamic_range_err(0x1001, 0x5000),
        format!(
            "invalid dynamic NPT range {:#x}..{:#x}",
            0x1001u64, 0x5000u64
        )
    );
    assert_eq!(
        fmt_npt_range_overlaps_ram_err(0x1000, 0x9000, 0xC000_0000, None),
        format!(
            "dynamic NPT range {:#x}..{:#x} overlaps guest RAM (low=0..{:#x}, high={:?})",
            0x1000u64,
            0x9000u64,
            0xC000_0000u64,
            Option::<core::ops::Range<u64>>::None
        )
    );
    let high = Some(0x1_0000_0000u64..0x2_0000_0000u64);
    assert_eq!(
        fmt_npt_range_overlaps_ram_err(0x1_0000_0000, 0x1_0020_0000, 0xC000_0000, high.clone()),
        format!(
            "dynamic NPT range {:#x}..{:#x} overlaps guest RAM (low=0..{:#x}, high={:?})",
            0x1_0000_0000u64, 0x1_0020_0000u64, 0xC000_0000u64, high
        )
    );
    assert_eq!(
        fmt_npt_untracked_table_page_err(pa),
        format!("internal NPT error: untracked table page {pa:#x}")
    );
    assert_eq!(
        fmt_npt_unexpected_1g_leaf_err(0x4000_0000),
        format!("unexpected 1 GiB NPT leaf at GPA {:#x}", 0x4000_0000u64)
    );

    // Non-clearing append_*_into prefix preservation check
    let mut prefix = String::from("PREFIX:");
    append_npt_invalid_dynamic_range_err_into(&mut prefix, 0x1000, 0x2000);
    assert_eq!(prefix, "PREFIX:invalid dynamic NPT range 0x1000..0x2000");

    // 2. NptTableStats JSON: non-clearing append vs clearing write
    let stats = NptTableStats {
        total_ram_bytes: 4 << 30,
        table_page_count: 18,
        demand_faults: 320,
        cow_faults: 14,
        copied_bytes: 28 << 20,
        can_grow: true,
    };
    let mut embed = String::from("{\"vm\":1,\"npt\":");
    append_npt_table_stats_json_into(&mut embed, &stats);
    embed.push('}');
    assert_eq!(
        embed,
        "{\"vm\":1,\"npt\":{\"total_ram_bytes\":4294967296,\"table_page_count\":18,\"demand_faults\":320,\"cow_faults\":14,\"copied_bytes\":29360128,\"can_grow\":true}}"
    );
    let mut overwrite = String::from("STALE_PREFIX");
    write_npt_table_stats_json_into(&mut overwrite, &stats);
    assert!(!overwrite.contains("STALE_PREFIX"));
    assert_eq!(format!("{{\"vm\":1,\"npt\":{overwrite}}}"), embed);

    // 3. StackPanicBuf: exact banner + UTF-8 boundary-safe truncation
    let mut pbuf = StackPanicBuf::<1024>::new();
    let banner =
        format_panic_banner_into(&mut pbuf, format_args!("index out of bounds: {}/{}", 7, 4));
    assert_eq!(banner, "CRANOS RUST PANIC\nindex out of bounds: 7/4");
    assert!(!pbuf.is_truncated());

    let mut tiny = StackPanicBuf::<22>::new();
    let trunc = format_panic_banner_into(&mut tiny, format_args!("éééé"));
    assert_eq!(trunc, "CRANOS RUST PANIC\néé");
    assert!(tiny.is_truncated());

    // 4. SandboxError Debug parity against #[derive(Debug)]
    let e1 = SandboxError::NotReady("Ring-3 \"runner\"\tbusy\nline2\\end");
    let e2 = SandboxError::Assemble(String::from("bad opcode '\0' \x07 at line 3"));
    let e3 = SandboxError::Fault(SandboxFault {
        fault: FaultInfo {
            vector: 14,
            error_code: 6,
            rip: 0x1000_0042,
            cr2: 0xDEAD_BEEF,
            rsp: 0x7FFF_F000,
            rax: 1,
            rbx: 2,
            rcx: 3,
            rdx: 4,
            rsi: 5,
            rdi: 6,
        },
        elapsed_ns: 987_654,
        code_bytes: 128,
        code_offset: Some(66),
        faulting_bytes_hex: String::from("48 89 04 25 ef be ad de"),
        pf_reason: String::from("user write to non-present page"),
        patch_hint: String::from("stay inside \"scratch\" buffer"),
    });
    let e4 = SandboxError::Fault(SandboxFault {
        fault: FaultInfo {
            vector: 6,
            error_code: 0,
            rip: 0,
            cr2: 0,
            rsp: 0,
            rax: 0,
            rbx: 0,
            rcx: 0,
            rdx: 0,
            rsi: 0,
            rdi: 0,
        },
        elapsed_ns: 0,
        code_bytes: 0,
        code_offset: None,
        faulting_bytes_hex: String::new(),
        pf_reason: String::from("invalid opcode"),
        patch_hint: String::from("check UTF-8 ✓"),
    });

    let mut dbg_out = String::from("STALE");
    write_sandbox_error_debug_into(
        &mut dbg_out,
        SandboxErrorView::NotReady("Ring-3 \"runner\"\tbusy\nline2\\end"),
    );
    assert_eq!(dbg_out, format!("{e1:?}"));

    let mut dbg_embed = String::from("ERR=");
    append_sandbox_error_debug_into(
        &mut dbg_embed,
        SandboxErrorView::Assemble("bad opcode '\0' \x07 at line 3"),
    );
    assert_eq!(dbg_embed, format!("ERR={e2:?}"));

    fn to_view(e: &SandboxError) -> SandboxErrorView<'_> {
        match e {
            SandboxError::NotReady(s) => SandboxErrorView::NotReady(s),
            SandboxError::Assemble(s) => SandboxErrorView::Assemble(s),
            SandboxError::Fault(f) => SandboxErrorView::Fault(SandboxFaultView {
                fault: FaultInfoView {
                    vector: f.fault.vector,
                    error_code: f.fault.error_code,
                    rip: f.fault.rip,
                    cr2: f.fault.cr2,
                    rsp: f.fault.rsp,
                    rax: f.fault.rax,
                    rbx: f.fault.rbx,
                    rcx: f.fault.rcx,
                    rdx: f.fault.rdx,
                    rsi: f.fault.rsi,
                    rdi: f.fault.rdi,
                },
                elapsed_ns: f.elapsed_ns,
                code_bytes: f.code_bytes,
                code_offset: f.code_offset,
                faulting_bytes_hex: &f.faulting_bytes_hex,
                pf_reason: &f.pf_reason,
                patch_hint: &f.patch_hint,
            }),
        }
    }
    write_sandbox_error_debug_into(&mut dbg_out, to_view(&e3));
    assert_eq!(dbg_out, format!("{e3:?}"));
    write_sandbox_error_debug_into(&mut dbg_out, to_view(&e4));
    assert_eq!(dbg_out, format!("{e4:?}"));

    // 5. Incremental SSE stop-sequence scanner + emit window parity across multi-token stream
    let stops = vec![
        String::from("<|im_end|>"),
        String::from("\nUser:"),
        String::from("STOP_é_END"),
    ];
    let max_hold = compute_sse_max_hold(&stops, true);
    assert_eq!(max_hold, 12);
    let chunks = [
        "Hello ",
        "world, ",
        "checking ",
        "STOP_",
        "é",
        "_EN",
        "D trailing",
    ];
    let mut raw = String::new();
    let mut emitted = 0usize;
    let mut hit_pos = None;
    for piece in chunks {
        let prev = raw.len();
        raw.push_str(piece);
        let inc = find_stop_sequence_incremental(&raw, prev, &stops);
        let full = stops.iter().filter_map(|s| raw.find(s.as_str())).min();
        assert_eq!(inc, full, "mismatch on raw={raw:?}");
        if let Some(pos) = inc {
            hit_pos = Some(pos);
            break;
        }
        let end = compute_sse_safe_emit_end(&raw, emitted, max_hold, true);
        assert!(raw.is_char_boundary(end));
        assert!(end >= emitted);
        emitted = end;
    }
    assert_eq!(hit_pos, Some("Hello world, checking ".len()));

    // Check <tool_call> holding
    let tc_raw = "prefix text <tool_call>{\"name\":\"ls\"}";
    assert_eq!(
        compute_sse_safe_emit_end(tc_raw, 0, max_hold, true),
        "prefix text ".len()
    );

    // 6. Word-level bitmap parity vs bit-by-bit reference across non-multiple-of-64 chunk counts
    let chunk_count = 200usize;
    let mut words = [0u64; 4];
    for c in [0usize, 1, 63, 64, 65, 127, 128, 199] {
        words[c >> 6] |= 1u64 << (c & 63);
    }
    assert_eq!(bitmap_words_count_mapped(&words, chunk_count), 8);
    assert!(bitmap_words_has_any_unmapped(&words, chunk_count));
    assert!(bitmap_words_has_any_mapped(&words, chunk_count));
    for first in [0usize, 1, 62, 63, 64, 126, 127, 198, 199] {
        for last in first..chunk_count.min(first + 70) {
            let expected_all = (first..=last).all(|c| ref_bit_is_set(&words, chunk_count, c));
            let expected_any = (first..=last).any(|c| ref_bit_is_set(&words, chunk_count, c));
            assert_eq!(
                bitmap_words_range_all_set(&words, chunk_count, first, last),
                expected_all,
                "all_set mismatch for {first}..={last}"
            );
            assert_eq!(
                bitmap_words_range_any_set(&words, chunk_count, first, last),
                expected_any,
                "any_set mismatch for {first}..={last}"
            );
        }
    }
    let full_words = [u64::MAX; 4];
    assert!(!bitmap_words_has_any_unmapped(&full_words, chunk_count));
    assert_eq!(
        bitmap_words_count_mapped(&full_words, chunk_count),
        chunk_count
    );
    assert_eq!(bitmap_word_mask(3, chunk_count), (1u64 << 8) - 1);
    assert_eq!(bitmap_word_mask(4, chunk_count), 0);
}

#[test]
fn adversarial_fail_closed_650_plus_probes() {
    let mut probes = 0usize;

    // Group A (256 probes): StackPanicBuf UTF-8 truncation at every byte offset with 1..4 byte UTF-8
    let sample = "Aé€😀Bé€😀Cé€😀Dé€😀Eé€😀Fé€😀Gé€😀Hé€😀";
    for cap in 0..128usize {
        let mut buf = StackPanicBuf::<128>::new();
        let prefix_len = 128 - cap;
        for _ in 0..prefix_len {
            buf.push_str("x");
        }
        buf.push_str(sample);
        assert!(buf.len() <= 128);
        assert!(core::str::from_utf8(buf.as_str().as_bytes()).is_ok());
        if cap < sample.len() {
            assert!(buf.is_truncated());
        }
        probes += 1;
    }
    let mut dbg = String::new();
    for code in 0u8..128u8 {
        let bytes = [code];
        let s = core::str::from_utf8(&bytes).expect("ascii");
        dbg.clear();
        push_rust_debug_str(&mut dbg, s);
        assert_eq!(
            dbg,
            format!("{s:?}"),
            "Rust Debug escape mismatch for byte {code:#x}"
        );
        probes += 1;
    }

    // Group B (200 probes): bitmap edge cases (empty, reversed, out-of-bounds, non-64 tail bits)
    let words = [0xFFFF_FFFF_FFFF_FFFFu64, 0, 0x0000_0000_0000_0001u64];
    for i in 0..200usize {
        let cc = i;
        let has_un = bitmap_words_has_any_unmapped(&words, cc);
        let has_mp = bitmap_words_has_any_mapped(&words, cc);
        let cnt = bitmap_words_count_mapped(&words, cc);
        let ref_cnt = (0..cc)
            .filter(|&b| {
                let w = b >> 6;
                w < words.len() && (words[w] & (1u64 << (b & 63))) != 0
            })
            .count();
        assert_eq!(cnt, ref_cnt, "count mismatch at chunk_count={cc}");
        assert_eq!(
            has_un,
            ref_cnt < cc,
            "has_unmapped mismatch at chunk_count={cc}"
        );
        assert_eq!(
            has_mp,
            ref_cnt > 0,
            "has_mapped mismatch at chunk_count={cc}"
        );
        // Reversed range returns trivial identity (all=true, any=false) without panicking.
        assert!(bitmap_words_range_all_set(&words, cc, i + 5, i));
        assert!(!bitmap_words_range_any_set(&words, cc, i + 5, i));
        probes += 1;
    }

    // Group C (120 probes): incremental stop scanner with boundary splits & out-of-range prev_len
    let stops = vec![
        String::from("abac"),
        String::from("é€"),
        String::from("<<<"),
    ];
    for step in 0..120usize {
        let mut text = String::new();
        for _ in 0..(step % 15) {
            text.push_str("aba");
        }
        let prev = text.len();
        match step % 4 {
            0 => text.push('c'),
            1 => text.push_str("é€"),
            2 => text.push_str("<<"),
            _ => text.push_str("<<<"),
        }
        let inc = find_stop_sequence_incremental(&text, prev, &stops);
        let full = stops.iter().filter_map(|s| text.find(s.as_str())).min();
        assert_eq!(inc, full);
        // Oversized prev_len clamps safely without panic.
        let _ = find_stop_sequence_incremental(&text, usize::MAX, &stops);
        let end = compute_sse_safe_emit_end(&text, text.len().saturating_add(5), 16, true);
        assert!(end <= text.len());
        probes += 1;
    }

    // Group D (90 probes): extreme u64 NPT diagnostic formatting parity (0, u64::MAX, powers of 2)
    let mut buf = String::with_capacity(256);
    for i in 0..90u64 {
        let val = match i % 5 {
            0 => 0,
            1 => 1,
            2 => u64::MAX,
            3 => 1u64 << (i % 63),
            _ => (i.wrapping_mul(0x9E37_79B9_7F4A_7C15)) | 1,
        };
        buf.clear();
        append_npt_invalid_page_alloc_err_into(&mut buf, val);
        assert_eq!(
            buf,
            format!("NPT page allocation {val:#x} is not a valid 4 KiB physical frame")
        );
        buf.clear();
        append_npt_guest_ram_align_err_into(&mut buf, val, val ^ 0xFFF);
        assert_eq!(
            buf,
            format!(
                "NPT guest RAM {val:#x} ({:#x} B) must be non-zero and 2 MiB aligned",
                val ^ 0xFFF
            )
        );
        probes += 1;
    }

    assert!(probes >= 650, "expected >= 650 probes, ran {probes}");
}

#[test]
fn zero_alloc_steady_state_10500_ops() {
    // Canary: prove CountingAllocator observes a real heap allocation on this thread.
    let (canary, ca, cr, cb) = measure_allocs(|| black_box(Box::new([0u8; 64])));
    drop(canary);
    assert_eq!((ca, cr, cb), (1, 0, 64));

    let mut scratch = String::with_capacity(1024);
    let mut panic_buf = StackPanicBuf::<1024>::new();
    let stops = vec![String::from("<|im_end|>"), String::from("\nUser:")];
    let max_hold = compute_sse_max_hold(&stops, true);
    let stream_text = "The quick brown fox jumps over the lazy dog and streams cleanly over SSE.";
    let words = [u64::MAX; 32];
    let stats = NptTableStats {
        total_ram_bytes: 4 << 30,
        table_page_count: 16,
        demand_faults: 512,
        cow_faults: 8,
        copied_bytes: 16 << 20,
        can_grow: false,
    };
    let fault_view = SandboxErrorView::Fault(SandboxFaultView {
        fault: FaultInfoView {
            vector: 14,
            error_code: 6,
            rip: 0x1000_0042,
            cr2: 0xDEAD_BEEF,
            rsp: 0x7FFF_F000,
            rax: 1,
            rbx: 2,
            rcx: 3,
            rdx: 4,
            rsi: 5,
            rdi: 6,
        },
        elapsed_ns: 123_456,
        code_bytes: 64,
        code_offset: Some(12),
        faulting_bytes_hex: "48 89 04 25",
        pf_reason: "user write to non-present page",
        patch_hint: "stay inside scratch",
    });

    let (chk, allocs, reallocs, bytes) = measure_allocs(|| {
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        for step in 0..1_500u64 {
            // 1. StackPanicBuf (1,500 ops)
            let p = format_panic_banner_into(&mut panic_buf, format_args!("panic step={step}"));
            h ^= p.len() as u64;

            // 2. SandboxError debug formatter (1,500 ops)
            write_sandbox_error_debug_into(&mut scratch, fault_view);
            h ^= scratch.len() as u64;

            // 3. Incremental SSE stop scan + safe emit window (1,500 ops)
            let stop_hit = find_stop_sequence_incremental(stream_text, 60, &stops);
            let safe_end = compute_sse_safe_emit_end(stream_text, 0, max_hold, true);
            h ^= (safe_end as u64) ^ u64::from(stop_hit.is_some());

            // 4. Word-level NPT DemandRamBitmap checks (1,500 ops)
            let all = bitmap_words_range_all_set(&words, 2048, 0, 2047);
            let any = bitmap_words_range_any_set(&words, 2048, 100, 1500);
            let un = bitmap_words_has_any_unmapped(&words, 2048);
            let cnt = bitmap_words_count_mapped(&words, 2048);
            h ^= (cnt as u64) ^ u64::from(all) ^ u64::from(any) ^ u64::from(un);

            // 5. NPT error formatters (append_*_into) (3,000 ops)
            scratch.clear();
            append_npt_sparse_ram_align_err_into(&mut scratch, step * 4096 + 1);
            append_npt_cow_ram_align_err_into(&mut scratch, step * 4096 + 1);
            append_npt_snapshot_chunk_oob_err_into(&mut scratch, step as usize);
            append_npt_snapshot_frame_align_err_into(&mut scratch, step * 4096 + 1);
            append_npt_sparse_frame_align_err_into(&mut scratch, step * 4096 + 1);
            append_npt_cow_frame_align_err_into(&mut scratch, step * 4096 + 1);
            append_npt_diff_pages_limit_err_into(&mut scratch, 5000, 4096);
            append_npt_live_pages_limit_err_into(&mut scratch, 4000, 200, 4096);
            append_npt_span_too_many_err_into(&mut scratch, "PDPT entries", 5000);
            append_npt_range_overlaps_ram_err_into(
                &mut scratch,
                0x1000,
                0x4000,
                0xC000_0000,
                Some(0x1_0000_0000..0x2_0000_0000),
            );
            append_npt_untracked_table_page_err_into(&mut scratch, 0x2000_0000);
            append_npt_unexpected_1g_leaf_err_into(&mut scratch, 0x4000_0000);
            h ^= scratch.len() as u64;

            // 6. NptTableStats JSON non-clearing append (1,500 ops)
            scratch.clear();
            scratch.push_str("{\"npt\":");
            append_npt_table_stats_json_into(&mut scratch, &stats);
            scratch.push('}');
            h = fnv1a_step(h, &scratch.as_bytes()[..16]);
        }
        h
    });

    assert_ne!(chk, 0);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "10,500 steady-state operations must perform zero heap allocations"
    );
}

#[test]
fn paired_abab_kernel_lib_npt_pass2_benchmarks() {
    fn run_abab<FA, FB>(name: &str, iters: usize, mut baseline: FA, mut optimized: FB)
    where
        FA: FnMut() -> u64,
        FB: FnMut() -> u64,
    {
        let w_a = black_box(baseline());
        let w_b = black_box(optimized());
        assert_eq!(w_a, w_b, "{name}: warmup checksum mismatch");

        let mut ns_a = [0u128; 2];
        let mut ns_b = [0u128; 2];
        let mut alloc_a = 0usize;
        let mut alloc_b = 0usize;
        let mut chk_b = 0u64;

        for round in 0..2 {
            let t0 = Instant::now();
            let (ca, aa, ra, _) = measure_allocs(|| {
                let mut acc = 0xCBF2_9CE4_8422_2325u64;
                for _ in 0..iters {
                    acc = acc
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        .wrapping_add(black_box(baseline()));
                }
                acc
            });
            ns_a[round] = t0.elapsed().as_nanos();
            alloc_a = aa + ra;

            let t1 = Instant::now();
            let (cb, ab, rb, _) = measure_allocs(|| {
                let mut acc = 0xCBF2_9CE4_8422_2325u64;
                for _ in 0..iters {
                    acc = acc
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        .wrapping_add(black_box(optimized()));
                }
                acc
            });
            ns_b[round] = t1.elapsed().as_nanos();
            alloc_b = ab + rb;
            chk_b = cb;
            assert_eq!(ca, cb, "{name}: round {round} checksum mismatch");
        }

        let mean_a = (ns_a[0] + ns_a[1]) as f64 / (2.0 * iters as f64 * 1000.0);
        let mean_b = (ns_b[0] + ns_b[1]) as f64 / (2.0 * iters as f64 * 1000.0);
        let speedup = mean_a / mean_b.max(1e-9);
        println!(
            "  {name:<36} | base={mean_a:>7.3} us/op ({:>3} alloc/op) | opt={mean_b:>7.3} us/op ({:>3} alloc/op) | {speedup:>6.2}x | chk=0x{chk_b:016X}",
            alloc_a / iters,
            alloc_b / iters,
        );
    }

    println!("\n=== ABAB Paired Kernel lib.rs + npt.rs Pass-2 Hot-Path Benchmarks ===");

    // Bench 1: O(N) incremental SSE stop-sequence scan vs O(N^2) rescan over 512 tokens (~4 KiB)
    let stops = vec![
        String::from("<|im_end|>"),
        String::from("<|endoftext|>"),
        String::from("\nUser:"),
        String::from("\n### Human:"),
    ];
    let mut streamed = String::with_capacity(4096);
    let mut token_ends = Vec::with_capacity(512);
    for i in 0..512usize {
        if i % 4 == 0 {
            streamed.push_str("token ");
        } else {
            streamed.push_str("streamed ");
        }
        token_ends.push(streamed.len());
    }
    run_abab(
        "sse_stop_scan_512tok_inc_vs_o_n2",
        100,
        || {
            let mut hits = 0u64;
            for &end in &token_ends {
                let slice = &streamed[..end];
                let mut earliest: Option<usize> = None;
                for seq in &stops {
                    if let Some(p) = slice.find(seq.as_str()) {
                        earliest = Some(earliest.map_or(p, |cur| cur.min(p)));
                    }
                }
                hits ^= earliest.unwrap_or(0) as u64;
            }
            hits
        },
        || {
            let mut hits = 0u64;
            let mut prev = 0usize;
            for &end in &token_ends {
                let slice = &streamed[..end];
                let earliest = find_stop_sequence_incremental(slice, prev, &stops);
                prev = end;
                hits ^= earliest.unwrap_or(0) as u64;
            }
            hits
        },
    );

    // Bench 2: 4 GiB VM (2,048 chunks) DemandRamBitmap word-level scan vs bit-by-bit scan
    let mut bm_words = [u64::MAX; 32];
    bm_words[31] &= !(1u64 << 63);
    let chunk_count = 2048usize;
    run_abab(
        "npt_bitmap_can_grow_word_vs_bit",
        20_000,
        || {
            let unmapped =
                (0..chunk_count).any(|at| (bm_words[at >> 6] & (1u64 << (at & 63))) == 0);
            let range_ok = (0..1024usize).all(|at| (bm_words[at >> 6] & (1u64 << (at & 63))) != 0);
            u64::from(unmapped) | (u64::from(range_ok) << 1)
        },
        || {
            let unmapped = bitmap_words_has_any_unmapped(&bm_words, chunk_count);
            let range_ok = bitmap_words_range_all_set(&bm_words, chunk_count, 0, 1023);
            u64::from(unmapped) | (u64::from(range_ok) << 1)
        },
    );

    // Bench 3: NPT diagnostics zero-format reusable buffer vs alloc::format!
    let high_ram = Some(0x1_0000_0000u64..0x2_0000_0000u64);
    let mut npt_buf = String::with_capacity(256);
    run_abab(
        "npt_range_overlap_diag_zero_fmt",
        10_000,
        || {
            let s = format!(
                "dynamic NPT range {:#x}..{:#x} overlaps guest RAM (low=0..{:#x}, high={:?})",
                0x1_0000_0000u64, 0x1_0020_0000u64, 0xC000_0000u64, high_ram
            );
            fnv1a_step(0xCBF2_9CE4_8422_2325, s.as_bytes())
        },
        || {
            npt_buf.clear();
            append_npt_range_overlaps_ram_err_into(
                &mut npt_buf,
                0x1_0000_0000,
                0x1_0020_0000,
                0xC000_0000,
                high_ram.clone(),
            );
            fnv1a_step(0xCBF2_9CE4_8422_2325, npt_buf.as_bytes())
        },
    );

    // Bench 4: SandboxFault Debug formatting zero-core::fmt vs core::fmt::write!("{e:?}")
    let err_obj = SandboxError::Fault(SandboxFault {
        fault: FaultInfo {
            vector: 14,
            error_code: 6,
            rip: 0x1000_0042,
            cr2: 0xDEAD_BEEF,
            rsp: 0x7FFF_F000,
            rax: 1,
            rbx: 2,
            rcx: 3,
            rdx: 4,
            rsi: 5,
            rdi: 6,
        },
        elapsed_ns: 987_654,
        code_bytes: 128,
        code_offset: Some(66),
        faulting_bytes_hex: String::from("48 89 04 25 ef be ad de"),
        pf_reason: String::from("user write to non-present page"),
        patch_hint: String::from("stay inside scratch buffer"),
    });
    let err_view = match &err_obj {
        SandboxError::Fault(f) => SandboxErrorView::Fault(SandboxFaultView {
            fault: FaultInfoView {
                vector: f.fault.vector,
                error_code: f.fault.error_code,
                rip: f.fault.rip,
                cr2: f.fault.cr2,
                rsp: f.fault.rsp,
                rax: f.fault.rax,
                rbx: f.fault.rbx,
                rcx: f.fault.rcx,
                rdx: f.fault.rdx,
                rsi: f.fault.rsi,
                rdi: f.fault.rdi,
            },
            elapsed_ns: f.elapsed_ns,
            code_bytes: f.code_bytes,
            code_offset: f.code_offset,
            faulting_bytes_hex: &f.faulting_bytes_hex,
            pf_reason: &f.pf_reason,
            patch_hint: &f.patch_hint,
        }),
        _ => unreachable!(),
    };
    let mut sb_a = String::with_capacity(512);
    let mut sb_b = String::with_capacity(512);
    run_abab(
        "sandbox_fault_debug_zero_core_fmt",
        5_000,
        || {
            sb_a.clear();
            let _ = write!(sb_a, "{err_obj:?}");
            fnv1a_step(0xCBF2_9CE4_8422_2325, sb_a.as_bytes())
        },
        || {
            write_sandbox_error_debug_into(&mut sb_b, err_view);
            fnv1a_step(0xCBF2_9CE4_8422_2325, sb_b.as_bytes())
        },
    );

    // Bench 5: OOM-safe StackPanicBuf vs heap format!("CRANOS RUST PANIC\n{}")
    let mut panic_buf = StackPanicBuf::<1024>::new();
    run_abab(
        "panic_banner_stack_buf_vs_format",
        10_000,
        || {
            let s = format!(
                "CRANOS RUST PANIC\n{}",
                "assertion failed: guest_gpa < MAX_CANONICAL_GPA at npt.rs:1150"
            );
            fnv1a_step(0xCBF2_9CE4_8422_2325, s.as_bytes())
        },
        || {
            let s = format_panic_banner_into(
                &mut panic_buf,
                format_args!(
                    "{}",
                    "assertion failed: guest_gpa < MAX_CANONICAL_GPA at npt.rs:1150"
                ),
            );
            fnv1a_step(0xCBF2_9CE4_8422_2325, s.as_bytes())
        },
    );
}
