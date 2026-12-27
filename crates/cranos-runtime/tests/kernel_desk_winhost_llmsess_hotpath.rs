use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::cmp::Ordering;
use std::hint::black_box;
use std::time::Instant;

use cranos_boot_info::bad_memory;
use cranos_boot_info::watchdog::encode_trial_watchdog_word;
use cranos_boot_info::{MemoryKind, MemoryRegion};
use cranos_runtime::focus_contract::HostWindowId;
use cranos_runtime::kernel_desk_winhost_llmsess_hotpath::{
    DflashAdaptiveState, GlassBlurPlanError, InlineCopyBuf, KvPrefixPlan, VcpuPoolStatsJsonView,
    WinLinkEntry, WinLinkTable, append_cranscript_result_into, append_vcpu_pool_stats_json_into,
    append_warm_handoff_error_string_into, cmp_dir_entry_meta, compute_ui_bench_cpu_rates,
    compute_ui_bench_gpu_rates, effective_trial_watchdog_secs, format_warm_handoff_error_string,
    plan_frost_scratch, plan_glass_blur_rect, plan_kv_prefix_reuse, plan_vram_rect_extent,
    prepend_str_in_place, push_bounded_lines, push_utf8_stream_with_min_reserve_into,
    strip_prefix_repeated_in_place, trim_string_in_place, usable_ram_bytes_and_max_phys,
    with_initial_vcpu_states, write_vcpu_pool_stats_json_into,
};
use cranos_runtime::mp_table::MAX_VM_VCPUS;
use cranos_runtime::vcpu_sched::InitialVcpuState;
use cranos_runtime::vram_layout::push_utf8_stream_into;
use cranos_runtime::warm_handoff::{PhysRange, WarmHandoffError};

struct CountingAlloc;

std::thread_local! {
    static ALLOC_COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_STATS: Cell<(usize, usize, usize)> = const { Cell::new((0, 0, 0)) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        let _ = ALLOC_COUNTING.try_with(|active| {
            if active.get() {
                let _ = ALLOC_STATS.try_with(|st| {
                    let (a, r, b) = st.get();
                    st.set((a + 1, r, b + layout.size()));
                });
            }
        });
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        let _ = ALLOC_COUNTING.try_with(|active| {
            if active.get() {
                let _ = ALLOC_STATS.try_with(|st| {
                    let (a, r, b) = st.get();
                    st.set((a, r + 1, b + new_size));
                });
            }
        });
        out
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, (usize, usize, usize)) {
    ALLOC_STATS.with(|st| st.set((0, 0, 0)));
    ALLOC_COUNTING.with(|active| active.set(true));
    let res = f();
    ALLOC_COUNTING.with(|active| active.set(false));
    let counts = ALLOC_STATS.with(|st| st.get());
    (res, counts)
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct TestTermLine {
    text: String,
    kind: u8,
}

fn ref_sort_dir_entry(a_is_dir: bool, a_name: &str, b_is_dir: bool, b_name: &str) -> Ordering {
    b_is_dir
        .cmp(&a_is_dir)
        .then_with(|| a_name.starts_with('.').cmp(&b_name.starts_with('.')))
        .then_with(|| {
            a_name
                .bytes()
                .map(|c| c.to_ascii_lowercase())
                .cmp(b_name.bytes().map(|c| c.to_ascii_lowercase()))
        })
        .then_with(|| a_name.cmp(b_name))
}

#[test]
fn parity_svm_pool_and_win_link_table() {
    let mut ib = InlineCopyBuf::<u32, 4>::new(0);
    assert!(ib.is_empty());
    assert!(ib.try_push(10));
    assert!(ib.try_push(20));
    assert_eq!(ib.extend_from_slice_capped(&[30, 40, 50]), 2);
    assert!(!ib.try_push(99));
    assert_eq!(ib.len(), 4);
    assert_eq!(ib.as_slice(), &[10, 20, 30, 40]);
    ib.clear();
    assert!(ib.is_empty());

    for cnt in 0..=(MAX_VM_VCPUS + 2) {
        with_initial_vcpu_states(cnt, |states| {
            assert_eq!(states.len(), cnt);
            if cnt > 0 {
                assert_eq!(states[0], InitialVcpuState::Runnable);
                for s in &states[1..] {
                    assert_eq!(*s, InitialVcpuState::WaitingSipi);
                }
            }
        });
    }

    let stats = VcpuPoolStatsJsonView {
        active_workers: 12,
        busy_workers: 5,
        idle_workers: 7,
        pooled_vms: 3,
        runnable_vcpus: 9,
        preemptions: 123_456,
        wakeups: 78_901,
        migrations: 42,
        guest_us: 9_876_543,
        look_us: 12_345,
        empty_looks: 678,
    };
    let expected = format!(
        "{{\"active_workers\":{},\"busy_workers\":{},\"idle_workers\":{},\"pooled_vms\":{},\"runnable_vcpus\":{},\"preemptions\":{},\"wakeups\":{},\"migrations\":{},\"guest_us\":{},\"look_us\":{},\"empty_looks\":{}}}",
        stats.active_workers,
        stats.busy_workers,
        stats.idle_workers,
        stats.pooled_vms,
        stats.runnable_vcpus,
        stats.preemptions,
        stats.wakeups,
        stats.migrations,
        stats.guest_us,
        stats.look_us,
        stats.empty_looks,
    );
    let mut out = String::from("\"vcpu_pool\":");
    append_vcpu_pool_stats_json_into(&mut out, &stats);
    assert_eq!(out, format!("\"vcpu_pool\":{expected}"));
    write_vcpu_pool_stats_json_into(&mut out, &stats);
    assert_eq!(out, expected);

    // WinLinkTable parity against linear reference vector
    let mut table = WinLinkTable::new();
    let mut ref_vec: Vec<WinLinkEntry> = Vec::new();
    for step in 0..120u32 {
        let local_id = (step.wrapping_mul(37)) % 23 + 1;
        let host = HostWindowId(u64::from(step % 7 + 100));
        let tok = u64::from(step).wrapping_mul(0x9E37_79B9) ^ 0xA5A5;
        let entry = WinLinkEntry {
            local_win_id: local_id,
            host_id: host,
            host_token: tok,
        };
        table.insert_or_replace(entry);
        if let Some(pos) = ref_vec.iter().position(|e| e.local_win_id == local_id) {
            ref_vec[pos] = entry;
        } else {
            ref_vec.push(entry);
            ref_vec.sort_by_key(|e| e.local_win_id);
        }
        assert!(
            table
                .as_slice()
                .windows(2)
                .all(|w| w[0].local_win_id < w[1].local_win_id)
        );
        // Repeated hot lookup + miss + wrong token check
        assert_eq!(table.lookup_host_id(local_id, tok), Some(host));
        assert_eq!(table.lookup_host_id(local_id, tok), Some(host));
        assert_eq!(table.lookup_host_id(local_id, tok ^ 1), None);

        for probe in 0..25u32 {
            let expected_entry = ref_vec.iter().find(|e| e.local_win_id == probe);
            let want = expected_entry.map(|e| e.host_id);
            let tok_p = expected_entry.map_or(0, |e| e.host_token);
            assert_eq!(table.lookup_host_id(probe, tok_p), want);
        }
        if step % 9 == 0 {
            let target = HostWindowId(u64::from(step % 7 + 100));
            let r_pos = ref_vec.iter().position(|e| e.host_id == target);
            let removed_ref = r_pos.map(|idx| ref_vec.remove(idx));
            let removed_tbl = table.remove_first_by_host(target);
            assert_eq!(removed_tbl, removed_ref);
        }
        if step % 15 == 0 {
            let target = HostWindowId(101);
            ref_vec.retain(|e| e.host_id != target);
            table.remove_all_by_host(target);
            assert_eq!(table.find_by_host(target), None);
        }
    }
    let drained: Vec<_> = table.drain_all().collect();
    assert_eq!(drained.len(), ref_vec.len());
    assert!(table.is_empty());
}

#[test]
fn parity_desktop_strings_dirs_and_terminal_ring() {
    let sample_entries = [
        (true, "System"),
        (true, ".hidden_dir"),
        (true, "alpha_long_prefix_01"),
        (true, "Alpha_Long_Prefix_02"),
        (true, "alpha_long_prefix_01"),
        (false, "README.md"),
        (false, "readme.md"),
        (false, ".zshrc"),
        (false, ".BASHRC"),
        (false, "notes_123456789_a.txt"),
        (false, "Notes_123456789_B.txt"),
        (false, "caf\u{00E9}.rs"),
        (false, "Z.bin"),
    ];
    for &(ad, an) in &sample_entries {
        for &(bd, bn) in &sample_entries {
            assert_eq!(
                cmp_dir_entry_meta(ad, an, bd, bn),
                ref_sort_dir_entry(ad, an, bd, bn),
                "mismatch for ({ad}, {an}) vs ({bd}, {bn})"
            );
        }
    }

    for &(raw, pat) in &[
        ("", "/ram/"),
        ("/ram/notes.txt", "/ram/"),
        ("/ram//ram/deep/file", "/ram/"),
        ("/ram/deep/file", ""),
        ("plain.rs", "/ram/"),
        ("////", "/"),
    ] {
        let mut got = String::from(raw);
        let stripped = strip_prefix_repeated_in_place(&mut got, pat);
        let want = if pat.is_empty() {
            raw
        } else {
            raw.trim_start_matches(pat)
        };
        assert_eq!(got, want);
        assert_eq!(stripped, raw.len() - want.len());
    }

    for raw in [
        "",
        "   \t\r\n  ",
        "  hello world\n",
        "\u{2003}unicode\u{00A0}",
        "tight",
    ] {
        let mut got = String::from(raw);
        trim_string_in_place(&mut got);
        assert_eq!(got, raw.trim());
    }

    let mut prep = String::from("path/file.txt");
    prepend_str_in_place(&mut prep, "err: /ram/");
    assert_eq!(prep, "err: /ram/path/file.txt");
    prepend_str_in_place(&mut prep, "");
    assert_eq!(prep, "err: /ram/path/file.txt");

    let mut script_out = String::new();
    append_cranscript_result_into(&mut script_out, "42", 77);
    assert_eq!(script_out, "=> 42 (77 us)");
    append_cranscript_result_into(&mut script_out, "ok", 9);
    assert_eq!(script_out, "=> 42 (77 us)\n=> ok (9 us)");

    // Terminal line ring parity across single lines, CRLF, empty lines, and 240-line wrap
    let mut ring: Vec<TestTermLine> = Vec::new();
    let mut naive: Vec<TestTermLine> = Vec::new();
    let push_naive = |vec: &mut Vec<TestTermLine>, kind: u8, text: &str| {
        for ln in text.lines() {
            vec.push(TestTermLine {
                text: String::from(ln),
                kind,
            });
        }
        if vec.len() > 240 {
            let drop_n = vec.len() - 240;
            vec.drain(..drop_n);
        }
    };
    let inputs = [
        "line single",
        "",
        "alpha\nbeta\ngamma",
        "win1\r\nwin2\r\n",
        "\n\n",
        "single without newline",
    ];
    for i in 0..320usize {
        let txt = format!("{} #{i}", inputs[i % inputs.len()]);
        let kind = (i % 4) as u8;
        push_naive(&mut naive, kind, &txt);
        push_bounded_lines(
            &mut ring,
            240,
            kind,
            txt,
            |l| &mut l.text,
            |l| &mut l.kind,
            |text, kind| TestTermLine { text, kind },
        );
        assert_eq!(ring, naive);
    }
}

#[test]
fn parity_llm_nvgpu_and_warm_handoff() {
    // Stream UTF-8 parity + deferred reserve verification
    let sample = "Hello \u{20AC} world \u{1F980} CranOS!".as_bytes();
    let mut raw_stream = Vec::from(sample);
    raw_stream.extend_from_slice(&[0xFF, 0xE2, 0x82, 0xAC, b'!']);

    for chunk_size in 1..=5 {
        let mut p_ref = Vec::new();
        let mut o_ref = String::new();
        let mut p_opt = Vec::new();
        let mut o_opt = String::new();
        for ch in raw_stream.chunks(chunk_size) {
            push_utf8_stream_into(&mut p_ref, ch, &mut o_ref);
            push_utf8_stream_with_min_reserve_into(&mut p_opt, ch, &mut o_opt, 32);
        }
        assert_eq!(o_opt, o_ref);
        assert_eq!(p_opt, p_ref);
    }

    // DFlash adaptive parity against reference state transitions
    let mut df_opt = DflashAdaptiveState::default();
    let mut df_ref = (0u32, 0u32, 0u8, 0u8);
    for step in 0..200usize {
        let adaptive = step < 100;
        let drafted = (step % 7) + 1;
        let accepted = (step * 3) % (drafted + 1);
        df_opt.record_batch(adaptive, drafted, accepted);
        df_ref.0 += drafted as u32;
        df_ref.1 += accepted as u32;
        if adaptive {
            if df_ref.0 >= 20 {
                if df_ref.1 * 5 < df_ref.0 {
                    df_ref.2 = 12;
                    df_ref.3 = 4;
                } else if df_ref.1 * 100 < df_ref.0 * 35 {
                    df_ref.3 = 4;
                } else if df_ref.1 * 100 >= df_ref.0 * 45 {
                    df_ref.3 = 0;
                }
                df_ref.0 = 0;
                df_ref.1 = 0;
            }
        } else if df_ref.0 >= 28 {
            if df_ref.1 * 4 < df_ref.0 {
                df_ref.2 = 16;
            }
            df_ref.0 = 0;
            df_ref.1 = 0;
        }
        assert_eq!(df_opt.win_drafted, df_ref.0);
        assert_eq!(df_opt.win_accepted, df_ref.1);
        assert_eq!(df_opt.cooldown, df_ref.2);
        assert_eq!(df_opt.dyn_draft, df_ref.3);

        let cap = 8;
        let rem = 10;
        let ctx_left = 12;
        let got_max = df_opt.next_max_draft(adaptive, cap, rem, ctx_left);
        let ref_max = if df_ref.2 > 0 {
            df_ref.2 -= 1;
            0
        } else {
            let eff = if adaptive && df_ref.3 > 0 {
                cap.min(df_ref.3 as usize)
            } else {
                cap
            };
            rem.min(ctx_left).min(eff)
        };
        assert_eq!(got_max, ref_max);
    }
    df_opt.reset();
    assert_eq!(df_opt, DflashAdaptiveState::default());

    assert_eq!(
        plan_kv_prefix_reuse(64, 64, 80, 128, 64, true, false),
        KvPrefixPlan::ExactExtend { lcp: 64 }
    );
    assert_eq!(
        plan_kv_prefix_reuse(64, 64, 80, 128, 32, false, true),
        KvPrefixPlan::CpuRewind { lcp: 32 }
    );
    assert_eq!(
        plan_kv_prefix_reuse(64, 60, 80, 128, 60, true, true),
        KvPrefixPlan::ResetAndKeep { keep_tokens: 80 }
    );

    // nvgpu_ui geometry + rates
    let rect = plan_vram_rect_extent(100, 200, 3000, 3000, 1920, 1080).unwrap();
    assert_eq!(
        (rect.dst_x, rect.dst_y, rect.cw, rect.ch),
        (100, 200, 1820, 880)
    );
    let frost = plan_frost_scratch(40, 20, 0, 1080, 200, 6, 1024 * 1024)
        .unwrap()
        .unwrap();
    assert_eq!(
        (frost.hy0, frost.hh, frost.scratch_need),
        (34, 32, 200 * 32 * 4)
    );
    let glass = plan_glass_blur_rect(10, 10, 120, 80, 1920, 1080, 1024 * 1024).unwrap();
    assert_eq!((glass.rw, glass.rh, glass.need), (120, 80, 120 * 80 * 4));
    let cpu_r = compute_ui_bench_cpu_rates(16_000_000, 2000, 500);
    assert_eq!(
        (cpu_r.scalar_mbs, cpu_r.avx2_mbs, cpu_r.speedup_avx2_x10),
        (8000, 32000, 40)
    );
    let gpu_r = compute_ui_bench_gpu_rates(16_000_000, 2000, 10, 2_000_000, 10, 1_000_000);
    assert_eq!(
        (
            gpu_r.dma_us,
            gpu_r.dma_mbs,
            gpu_r.speedup_dma_x10,
            gpu_r.aurora_us,
            gpu_r.aurora_fps,
            gpu_r.aurora_gbs_x10
        ),
        (200, 80_000, 100, 100, 10_000, 1600)
    );

    // Warm handoff error formatting parity + non-clearing append check
    let sample_errs = [
        WarmHandoffError::InvalidElfMagic,
        WarmHandoffError::ElfTooSmall { len: 12 },
        WarmHandoffError::NoLoadSegments,
        WarmHandoffError::DigestMismatch {
            expected: [0x11; 32],
            actual: [0x22; 32],
        },
        WarmHandoffError::CollidesWithTrampoline {
            segment: 1,
            dest: PhysRange {
                start: 0x1000,
                len: 0x2000,
            },
            trampoline: PhysRange {
                start: 0x2000,
                len: 0x2000,
            },
        },
        WarmHandoffError::InvalidConstraint {
            reason: "bad range",
        },
    ];
    for e in &sample_errs {
        assert_eq!(format_warm_handoff_error_string(e), e.to_string());
        let mut s = String::from("prefix: ");
        append_warm_handoff_error_string_into(&mut s, e);
        assert_eq!(s, format!("prefix: {e}"));
    }

    let regions = [
        MemoryRegion {
            start: 0x10_0000,
            len: 0x4000_0000,
            kind: MemoryKind::Usable,
            note: 0,
        },
        MemoryRegion {
            start: 0x5000_0000,
            len: 0x1000_0000,
            kind: MemoryKind::Usable,
            note: bad_memory::NOTE,
        },
        MemoryRegion {
            start: 0x8000_0000,
            len: 0x200_0000,
            kind: MemoryKind::Reserved,
            note: 0,
        },
    ];
    let (usable, max_phys) = usable_ram_bytes_and_max_phys(&regions, 0xE000_0000, 0x80_0000);
    assert_eq!(usable, 0x4000_0000);
    assert_eq!(max_phys, 0xE080_0000);

    assert_eq!(
        effective_trial_watchdog_secs(encode_trial_watchdog_word(30), 0, 120),
        0
    );
    assert_eq!(
        effective_trial_watchdog_secs(encode_trial_watchdog_word(30), 1, 120),
        30
    );
    assert_eq!(effective_trial_watchdog_secs(0, 1, 120), 120);
}

#[test]
fn adversarial_fail_closed_probes() {
    let mut probes = 0usize;

    // 1. WinLinkTable wrong tokens, missing IDs, stale links after remove (240 probes)
    let mut links = WinLinkTable::new();
    for i in 1..=20u32 {
        links.insert_or_replace(WinLinkEntry {
            local_win_id: i,
            host_id: HostWindowId(u64::from(i % 5 + 1)),
            host_token: u64::from(i).wrapping_mul(0x1111_2222_3333_4445),
        });
    }
    for i in 1..=40u32 {
        assert_eq!(links.lookup_host_id(i, 0), None);
        probes += 1;
        assert_eq!(links.lookup_host_id(i + 1000, 0xDEAD_BEEF), None);
        probes += 1;
    }
    links.remove_all_by_host(HostWindowId(1));
    links.remove_first_by_host(HostWindowId(2));
    for i in 1..=20u32 {
        let tok = u64::from(i).wrapping_mul(0x1111_2222_3333_4445);
        if i % 5 == 0 || i == 1 {
            assert_eq!(links.lookup_host_id(i, tok), None);
        } else {
            assert_eq!(
                links.lookup_host_id(i, tok),
                Some(HostWindowId(u64::from(i % 5 + 1)))
            );
        }
        probes += 1;
    }

    // 2. Plan & bounds clamping checks (200 probes)
    for x in [0u32, 100, 1919, 1920, u32::MAX] {
        for y in [0u32, 1079, 1080, u32::MAX] {
            for w in [0u32, 1, u32::MAX] {
                let res_ext = plan_vram_rect_extent(x, y, w, w, 1920, 1080);
                let res_blur = plan_glass_blur_rect(x, y, w, w, 1920, 1080, 1024);
                if x >= 1920 || y >= 1080 || w == 0 {
                    assert!(res_ext.is_err());
                    assert_eq!(res_blur, Err(GlassBlurPlanError::OutOfBounds));
                }
                probes += 2;
            }
        }
    }
    assert!(matches!(
        plan_frost_scratch(0, 100, 0, 1080, 1920, 8, 512),
        Err((need, 512)) if need > 512
    ));
    assert_eq!(plan_frost_scratch(500, 0, 0, 100, 1920, 4, 1024), Ok(None));
    assert_eq!(
        plan_glass_blur_rect(0, 0, 64, 64, 1920, 1080, 1024),
        Err(GlassBlurPlanError::ScratchTooSmall {
            rw: 64,
            rh: 64,
            need: 64 * 64 * 4,
            cap: 1024,
        })
    );
    probes += 3;

    // Zero divisors in benchmark rates must never panic
    let cpu0 = compute_ui_bench_cpu_rates(0, 0, 0);
    assert_eq!(
        (cpu0.scalar_mbs, cpu0.avx2_mbs, cpu0.speedup_avx2_x10),
        (0, 0, 0)
    );
    let gpu0 = compute_ui_bench_gpu_rates(0, 0, 0, 0, 0, 0);
    assert_eq!(
        (gpu0.dma_us, gpu0.aurora_us, gpu0.dma_mbs, gpu0.aurora_fps),
        (1, 1, 0, 1_000_000_000)
    );
    probes += 2;

    // 3. UTF-8 malformed streams & zero reserve on incomplete prefix (150 probes)
    let bad_chunks: [&[u8]; 7] = [
        &[0x80],
        &[0xC0, 0xAF],
        &[0xE0, 0x80, 0xAF],
        &[0xF4, 0x90, 0x80, 0x80],
        &[0xE2],
        &[0xF0, 0x9F],
        &[b'a', 0xFF, b'b'],
    ];
    for rep in 0..20usize {
        for &chunk in &bad_chunks {
            let mut p = Vec::new();
            let mut o = String::new();
            push_utf8_stream_with_min_reserve_into(&mut p, chunk, &mut o, 64);
            if chunk == [0xE2] || chunk == [0xF0, 0x9F] {
                assert!(o.is_empty());
                assert_eq!(o.capacity(), 0);
            }
            if rep == 0 && !p.is_empty() {
                push_utf8_stream_with_min_reserve_into(&mut p, b"!", &mut o, 64);
                assert!(o.ends_with('!'));
            }
            probes += 1;
        }
    }

    // 4. KV plan overflow/mismatch fail-closed probes (100 probes)
    for max_ctx in [0usize, 1, 16, 128] {
        for kv_len in [0usize, 10, 64] {
            for state_pos in [0usize, 9, 10, 64] {
                let p = plan_kv_prefix_reuse(kv_len, state_pos, 999, max_ctx, kv_len, false, false);
                match p {
                    KvPrefixPlan::ResetAndKeep { keep_tokens } => {
                        assert!(keep_tokens <= max_ctx.saturating_sub(1));
                    }
                    other => panic!("expected fail-closed reset, got {other:?}"),
                }
                probes += 1;
            }
        }
    }

    // 5. Terminal ring boundary caps & memory-map u64::MAX saturation (80 probes)
    for cap in [0usize, 1, 3] {
        let mut v = vec![
            TestTermLine {
                text: String::from("old0"),
                kind: 0,
            },
            TestTermLine {
                text: String::from("old1"),
                kind: 0,
            },
            TestTermLine {
                text: String::from("old2"),
                kind: 0,
            },
            TestTermLine {
                text: String::from("old3"),
                kind: 0,
            },
        ];
        push_bounded_lines(
            &mut v,
            cap,
            7,
            String::from("fresh\nline2"),
            |l| &mut l.text,
            |l| &mut l.kind,
            |text, kind| TestTermLine { text, kind },
        );
        assert!(v.len() <= cap);
        probes += 1;
    }

    let ovf_regions = [
        MemoryRegion {
            start: u64::MAX - 10,
            len: 100,
            kind: MemoryKind::Usable,
            note: 0,
        },
        MemoryRegion {
            start: 0x1000,
            len: u64::MAX,
            kind: MemoryKind::Usable,
            note: 0,
        },
        MemoryRegion {
            start: 0x2000,
            len: 0x4000,
            kind: MemoryKind::Usable,
            note: bad_memory::NOTE,
        },
    ];
    for i in 0..77u64 {
        let (usable, max_p) = usable_ram_bytes_and_max_phys(&ovf_regions, i, 4096);
        assert_eq!(usable, u64::MAX);
        assert_eq!(max_p, u64::MAX);
        probes += 1;
    }

    // 6. Strict weak ordering invariants across dir comparator + forged trial watchdog + InlineCopyBuf caps
    let edge_dirs = [
        (true, ""),
        (true, "."),
        (true, ".."),
        (true, "aaaaaaaa0"),
        (true, "AAAAAAAA1"),
        (false, ""),
        (false, ".env"),
        (false, "readme_longprefix_A"),
    ];
    for &(ad, an) in &edge_dirs {
        for &(bd, bn) in &edge_dirs {
            let ab = cmp_dir_entry_meta(ad, an, bd, bn);
            let ba = cmp_dir_entry_meta(bd, bn, ad, an);
            assert_eq!(ab, ba.reverse());
            for &(cd, cn) in &edge_dirs {
                let bc = cmp_dir_entry_meta(bd, bn, cd, cn);
                let ac = cmp_dir_entry_meta(ad, an, cd, cn);
                if ab == Ordering::Less && bc == Ordering::Less {
                    assert_eq!(ac, Ordering::Less);
                }
                probes += 1;
            }
        }
    }
    for bad_tag in [0u32, 0xFFFF_001E, 0x5754_0001, 0x5754_FFFF, 0x0000_0078] {
        assert_eq!(effective_trial_watchdog_secs(bad_tag, 1, 90), 90);
        assert_eq!(effective_trial_watchdog_secs(bad_tag, 0, 90), 0);
        probes += 2;
    }
    let mut tiny = InlineCopyBuf::<u8, 4>::new(0);
    assert_eq!(tiny.extend_from_slice_capped(&[1, 2, 3, 4, 5, 6, 7]), 4);
    assert!(!tiny.try_push(8));
    assert_eq!(tiny.as_slice(), &[1, 2, 3, 4]);
    probes += 3;

    assert!(
        probes >= 700,
        "expected >=700 adversarial probes, ran {probes}"
    );
}

#[test]
fn zero_alloc_steady_state_canary() {
    // Pre-warm all reusable containers & TLS OUTSIDE measurement window
    let mut ib = InlineCopyBuf::<u32, 32>::new(0);
    let mut stats_json = String::with_capacity(512);
    let stats_view = VcpuPoolStatsJsonView {
        active_workers: 16,
        busy_workers: 10,
        idle_workers: 6,
        pooled_vms: 2,
        runnable_vcpus: 14,
        preemptions: 99_999,
        wakeups: 44_444,
        migrations: 777,
        guest_us: 12_345_678,
        look_us: 45_678,
        empty_looks: 901,
    };

    let mut links = WinLinkTable::new();
    for i in 1..=32u32 {
        links.insert_or_replace(WinLinkEntry {
            local_win_id: i,
            host_id: HostWindowId(u64::from(i + 10)),
            host_token: u64::from(i) * 17 + 9,
        });
    }

    let mut s_work = String::with_capacity(256);
    let mut s_script = String::with_capacity(256);
    let mut term_ring: Vec<TestTermLine> = (0..240)
        .map(|_| TestTermLine {
            text: String::with_capacity(128),
            kind: 0,
        })
        .collect();

    let mut utf8_pending = Vec::<u8>::with_capacity(8);
    let mut utf8_out = String::with_capacity(256);
    let mut dflash = DflashAdaptiveState::default();
    let mut err_out = String::with_capacity(256);
    let sample_err = WarmHandoffError::DigestMismatch {
        expected: [0xAB; 32],
        actual: [0xCD; 32],
    };
    let mem_regions = [
        MemoryRegion {
            start: 0x10_0000,
            len: 0x8000_0000,
            kind: MemoryKind::Usable,
            note: 0,
        },
        MemoryRegion {
            start: 0x9000_0000,
            len: 0x2000_0000,
            kind: MemoryKind::Reserved,
            note: 0,
        },
    ];

    // Touch TLS before measuring
    let _ = measure_allocs(|| 0usize);

    let (ops, counts) = measure_allocs(|| {
        let mut total_ops = 0usize;
        for step in 0..1500u32 {
            ib.clear();
            ib.try_push(step);
            ib.extend_from_slice_capped(&[1, 2, 3, 4]);
            black_box(ib.as_slice());

            with_initial_vcpu_states((step as usize % MAX_VM_VCPUS) + 1, |st| {
                black_box(st.len());
            });
            write_vcpu_pool_stats_json_into(&mut stats_json, &stats_view);

            let win_id = (step % 32) + 1;
            let tok = u64::from(win_id) * 17 + 9;
            black_box(links.lookup_host_id(win_id, tok));
            black_box(links.lookup_host_id(win_id, tok));

            black_box(cmp_dir_entry_meta(
                (step & 1) == 0,
                "alpha_123456789_file.rs",
                (step & 2) == 0,
                "Alpha_123456789_other.rs",
            ));

            s_work.clear();
            s_work.push_str("  /ram//ram/hello.txt  ");
            trim_string_in_place(&mut s_work);
            strip_prefix_repeated_in_place(&mut s_work, "/ram/");
            prepend_str_in_place(&mut s_work, "open: ");

            s_script.clear();
            s_script.push_str("ok");
            append_cranscript_result_into(&mut s_script, "42", u64::from(step));

            s_work.clear();
            s_work.push_str("tick line payload");
            push_bounded_lines(
                &mut term_ring,
                240,
                1,
                core::mem::take(&mut s_work),
                |l| &mut l.text,
                |l| &mut l.kind,
                |text, kind| TestTermLine { text, kind },
            );
            // Reclaim a fresh 128B buffer without allocating: swap back via capacity-preserving slot
            s_work = core::mem::take(&mut term_ring[0].text);

            utf8_out.clear();
            push_utf8_stream_with_min_reserve_into(
                &mut utf8_pending,
                b"token chunk \xE2\x82\xAC!",
                &mut utf8_out,
                64,
            );
            dflash.record_batch(true, 4, (step % 5) as usize);
            black_box(dflash.next_max_draft(true, 8, 128, 256));
            black_box(plan_kv_prefix_reuse(64, 64, 96, 512, 64, true, false));

            let _ = black_box(plan_vram_rect_extent(0, 0, 1920, 1080, 1920, 1080));
            let _ = black_box(plan_frost_scratch(10, 40, 0, 1080, 400, 4, 4 * 1024 * 1024));
            let _ = black_box(plan_glass_blur_rect(
                10,
                10,
                200,
                100,
                1920,
                1080,
                4 * 1024 * 1024,
            ));

            err_out.clear();
            append_warm_handoff_error_string_into(&mut err_out, &sample_err);
            black_box(usable_ram_bytes_and_max_phys(
                &mem_regions,
                0xE000_0000,
                0x80_0000,
            ));
            black_box(effective_trial_watchdog_secs(
                encode_trial_watchdog_word(60),
                1,
                120,
            ));

            total_ops += 13;
        }
        total_ops
    });

    assert!(ops >= 19_500);
    assert_eq!(
        counts,
        (0, 0, 0),
        "steady-state hot-path leaked allocations: {counts:?}"
    );
}

#[test]
fn paired_release_abab_benchmarks() {
    fn run_abab(
        name: &str,
        iters: usize,
        mut baseline: impl FnMut(usize) -> u64,
        mut optimized: impl FnMut(usize) -> u64,
    ) {
        let mut a1 = 0u64;
        let t0 = Instant::now();
        for i in 0..iters {
            a1 = a1.wrapping_add(baseline(black_box(i)));
        }
        let dt_a1 = t0.elapsed();

        let mut b1 = 0u64;
        let t1 = Instant::now();
        for i in 0..iters {
            b1 = b1.wrapping_add(optimized(black_box(i)));
        }
        let dt_b1 = t1.elapsed();

        let mut a2 = 0u64;
        let t2 = Instant::now();
        for i in 0..iters {
            a2 = a2.wrapping_add(baseline(black_box(i)));
        }
        let dt_a2 = t2.elapsed();

        let mut b2 = 0u64;
        let t3 = Instant::now();
        for i in 0..iters {
            b2 = b2.wrapping_add(optimized(black_box(i)));
        }
        let dt_b2 = t3.elapsed();

        assert_ne!(a1, 0);
        assert_eq!(a1, a2);
        assert_eq!(a1, b1);
        assert_eq!(b1, b2);
        let ns_base = (dt_a1 + dt_a2).as_nanos() as f64 / (2.0 * iters as f64);
        let ns_opt = (dt_b1 + dt_b2).as_nanos() as f64 / (2.0 * iters as f64);
        let ratio = ns_base / ns_opt.max(0.001);
        eprintln!(
            "[ABAB] {name}: base={ns_base:.1} ns/op opt={ns_opt:.1} ns/op ({ratio:.2}x) checksum={b1:#x}"
        );
    }

    // Bench 1: svm_smp/pool initial vcpu states + stats JSON formatting
    let mut stats_buf = String::with_capacity(512);
    let stats = VcpuPoolStatsJsonView {
        active_workers: 16,
        busy_workers: 7,
        idle_workers: 9,
        pooled_vms: 3,
        runnable_vcpus: 11,
        preemptions: 1_234_567,
        wakeups: 987_654,
        migrations: 321,
        guest_us: 88_776_655,
        look_us: 123_456,
        empty_looks: 4_321,
    };
    run_abab(
        "svm_pool_states_and_json",
        20_000,
        |i| {
            let n = (i % MAX_VM_VCPUS) + 1;
            let mut states = vec![InitialVcpuState::WaitingSipi; n];
            states[0] = InitialVcpuState::Runnable;
            let s = format!(
                "{{\"active_workers\":{},\"busy_workers\":{},\"idle_workers\":{},\"pooled_vms\":{},\"runnable_vcpus\":{},\"preemptions\":{},\"wakeups\":{},\"migrations\":{},\"guest_us\":{},\"look_us\":{},\"empty_looks\":{}}}",
                stats.active_workers,
                stats.busy_workers,
                stats.idle_workers,
                stats.pooled_vms,
                stats.runnable_vcpus,
                stats.preemptions + i as u64,
                stats.wakeups,
                stats.migrations,
                stats.guest_us,
                stats.look_us,
                stats.empty_looks,
            );
            (states.len() + s.len()) as u64
        },
        |i| {
            let n = (i % MAX_VM_VCPUS) + 1;
            let mut st_len = 0usize;
            with_initial_vcpu_states(n, |states| {
                st_len = states.len();
            });
            let mut cur = stats;
            cur.preemptions += i as u64;
            write_vcpu_pool_stats_json_into(&mut stats_buf, &cur);
            (st_len + stats_buf.len()) as u64
        },
    );

    // Bench 2: win_agent_host WinLinkTable O(log N) lookup vs linear scan across 64 windows
    let mut table = WinLinkTable::new();
    let mut linear = Vec::with_capacity(64);
    for id in 1..=64u32 {
        let entry = WinLinkEntry {
            local_win_id: id * 3,
            host_id: HostWindowId(u64::from(id + 50)),
            host_token: u64::from(id) * 0x1337,
        };
        table.insert_or_replace(entry);
        linear.push(entry);
    }
    let queries: Vec<(u32, u64)> = (0..64u32)
        .map(|k| {
            let idx = (k.wrapping_mul(17) & 63) + 1;
            (idx * 3, u64::from(idx) * 0x1337)
        })
        .collect();
    run_abab(
        "win_agent_link_lookup_64",
        100_000,
        |i| {
            let (lid, tok) = queries[i & 63];
            linear
                .iter()
                .find(|l| l.local_win_id == lid && l.host_token == tok)
                .map_or(0, |l| l.host_id.0)
        },
        |i| {
            let (lid, tok) = queries[i & 63];
            table.lookup_host_id(lid, tok).map_or(0, |h| h.0)
        },
    );

    // Bench 3: desktop dir comparator over 64 entries
    let names: Vec<(bool, String)> = (0..64usize)
        .map(|i| {
            (
                i % 5 == 0,
                format!("subdir_common_prefix_item_{:02}_entry_{}.txt", i ^ 19, i),
            )
        })
        .collect();
    run_abab(
        "desktop_dir_cmp_64",
        40_000,
        |i| {
            let a = &names[i & 63];
            let b = &names[(i.wrapping_mul(13) + 1) & 63];
            (ref_sort_dir_entry(a.0, &a.1, b.0, &b.1) as i8 + 2) as u64
        },
        |i| {
            let a = &names[i & 63];
            let b = &names[(i.wrapping_mul(13) + 1) & 63];
            (cmp_dir_entry_meta(a.0, &a.1, b.0, &b.1) as i8 + 2) as u64
        },
    );

    // Bench 4: desktop string prepend/strip/trim in-place vs String::from/format! churn
    let raw_inputs: Vec<&'static str> = vec![
        "  notes.txt  ",
        "  subdir/main.rs\n",
        "  another_entry_here  ",
        "  /ram/config.toml  ",
    ];
    let mut work_s = String::with_capacity(128);
    run_abab(
        "desktop_str_trim_prep_strip",
        40_000,
        |i| {
            let trimmed = String::from(raw_inputs[i & 3].trim());
            let prefixed = format!("/ram/{trimmed}");
            let stripped = String::from(prefixed.trim_start_matches("/ram/"));
            stripped.len() as u64
        },
        |i| {
            work_s.clear();
            work_s.push_str(raw_inputs[i & 3]);
            trim_string_in_place(&mut work_s);
            prepend_str_in_place(&mut work_s, "/ram/");
            strip_prefix_repeated_in_place(&mut work_s, "/ram/");
            work_s.len() as u64
        },
    );

    // Bench 5: desktop terminal line push on full 240-line ring
    let mut base_lines: Vec<TestTermLine> = (0..240)
        .map(|k| TestTermLine {
            text: format!("existing terminal line number {k:03}"),
            kind: 1,
        })
        .collect();
    let mut opt_lines: Vec<TestTermLine> = (0..240)
        .map(|k| TestTermLine {
            text: format!("existing terminal line number {k:03}"),
            kind: 1,
        })
        .collect();
    run_abab(
        "desktop_term_ring_240",
        30_000,
        |_| {
            let msg = String::from("stream output row 0123456789abcdef");
            for ln in msg.lines() {
                base_lines.push(TestTermLine {
                    text: String::from(ln),
                    kind: 2,
                });
            }
            if base_lines.len() > 240 {
                let d = base_lines.len() - 240;
                base_lines.drain(..d);
            }
            base_lines[239].text.len() as u64
        },
        |_| {
            let msg = String::from("stream output row 0123456789abcdef");
            push_bounded_lines(
                &mut opt_lines,
                240,
                2,
                msg,
                |l| &mut l.text,
                |l| &mut l.kind,
                |text, kind| TestTermLine { text, kind },
            );
            opt_lines[239].text.len() as u64
        },
    );

    // Bench 6: llm_session reused UTF-8 stream decode + DFlash adaptive state vs fresh String
    let mut p_base = Vec::with_capacity(8);
    let mut p_opt = Vec::with_capacity(8);
    let mut tok_out = String::with_capacity(64);
    let mut df = DflashAdaptiveState::default();
    let token_bytes: [&[u8]; 4] = [
        b"function ",
        b"compute_",
        b"delta\xE2\x82\xAC(",
        b"state: &str)",
    ];
    run_abab(
        "llm_utf8_stream_and_dflash",
        40_000,
        |i| {
            let mut s = String::new();
            push_utf8_stream_into(&mut p_base, token_bytes[i & 3], &mut s);
            let mut st = DflashAdaptiveState::default();
            st.record_batch(true, 4, i & 3);
            (s.len() + st.next_max_draft(true, 8, 64, 128)) as u64
        },
        |i| {
            tok_out.clear();
            push_utf8_stream_with_min_reserve_into(
                &mut p_opt,
                token_bytes[i & 3],
                &mut tok_out,
                32,
            );
            df.reset();
            df.record_batch(true, 4, i & 3);
            (tok_out.len() + df.next_max_draft(true, 8, 64, 128)) as u64
        },
    );

    // Bench 7: warm_handoff error format into reused buffer + single-pass mem scan
    let err = WarmHandoffError::CollidesWithTrampoline {
        segment: 2,
        dest: PhysRange {
            start: 0x20_0000,
            len: 0x8_0000,
        },
        trampoline: PhysRange {
            start: 0x21_0000,
            len: 0x1_0000,
        },
    };
    let mems = [
        MemoryRegion {
            start: 0x10_0000,
            len: 0x8000_0000,
            kind: MemoryKind::Usable,
            note: 0,
        },
        MemoryRegion {
            start: 0x9000_0000,
            len: 0x1000_0000,
            kind: MemoryKind::Reserved,
            note: 0,
        },
    ];
    let mut err_buf = String::with_capacity(128);
    run_abab(
        "warm_handoff_err_and_mem",
        30_000,
        |_| {
            let s = err.to_string();
            let usable: u64 = mems
                .iter()
                .filter(|r| r.kind == MemoryKind::Usable && r.note == 0)
                .map(|r| r.len)
                .sum();
            let max_p = mems
                .iter()
                .map(|r| r.start.saturating_add(r.len))
                .fold(0xE080_0000u64, u64::max);
            (s.len() as u64) + (usable ^ max_p)
        },
        |_| {
            err_buf.clear();
            append_warm_handoff_error_string_into(&mut err_buf, &err);
            let (usable, max_p) = usable_ram_bytes_and_max_phys(&mems, 0xE000_0000, 0x80_0000);
            (err_buf.len() as u64) + (usable ^ max_p)
        },
    );
}
