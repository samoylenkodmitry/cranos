#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::VecDeque;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use cranos_runtime::kernel_client_tasks_tray_hotpath::{
    parse_spatial_dock_json, parse_spatial_lift_json,
};
use cranos_runtime::kernel_net_process_hotpath::{TcpEthFrameSpec, build_tcp_ipv4_eth_frame_into};
use cranos_runtime::kernel_pass3_build_drv_vr_dock_audio_hotpath::{
    append_minimized_suffix_in_place, assign_join2_reusing_capacity, assign_join3_reusing_capacity,
    finalize_combined_build_log_in_place, find_retired_reply_shared, probe_elf64_rel_capacity,
    retire_replies_shared,
};
use cranos_runtime::kernel_subsys_iommu_zygote_vr_hotpath::format_minimized_name;
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{join2, join3};
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::{
    append_capped_compiler_log_into, build_probe_elf64_rel_into,
};

struct CountingAlloc;

thread_local! {
    static COUNTING_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            let _ = COUNTING_ACTIVE.try_with(|active| {
                if active.get() {
                    let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
                    let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
                }
            });
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let next = unsafe { System.realloc(ptr, layout, new_size) };
        if !next.is_null() {
            let _ = COUNTING_ACTIVE.try_with(|active| {
                if active.get() {
                    let _ = REALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
                    let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + new_size));
                }
            });
        }
        next
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    REALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    COUNTING_ACTIVE.with(|a| a.set(true));
    let out = f();
    COUNTING_ACTIVE.with(|a| a.set(false));
    let allocs = ALLOC_COUNT.with(Cell::get);
    let reallocs = REALLOC_COUNT.with(Cell::get);
    let bytes = ALLOC_BYTES.with(Cell::get);
    (out, allocs, reallocs, bytes)
}

fn verify_allocator_canary() {
    let (_, allocs, _, bytes) = measure_allocs(|| {
        let bx = black_box(Box::new([0xA5u8; 64]));
        black_box(bx[0]);
        drop(bx);
    });
    assert!(
        allocs >= 1 && bytes >= 64,
        "allocator canary failed: allocs={allocs}, bytes={bytes}"
    );
}

fn reference_combined_build_log(
    compiler_log: &str,
    linker_stdout: &[u8],
    linker_stderr: &[u8],
) -> String {
    let mut combined =
        String::with_capacity(compiler_log.len() + linker_stdout.len() + linker_stderr.len() + 2);
    append_capped_compiler_log_into(&mut combined, compiler_log.as_bytes(), usize::MAX);
    append_capped_compiler_log_into(&mut combined, linker_stdout, usize::MAX);
    append_capped_compiler_log_into(&mut combined, linker_stderr, usize::MAX);
    if combined.ends_with('\n') {
        combined.pop();
    }
    combined
}

#[test]
fn combined_build_log_and_probe_elf_parity() {
    verify_allocator_canary();

    let cases: &[(&str, &[u8], &[u8])] = &[
        ("", b"", b""),
        ("   \n\t  ", b"", b""),
        ("warning: unused\n", b"", b""),
        ("warning: unused\n", b"linked 42 objects\n", b""),
        ("note: ok\u{2003}\n", b"  \t\n", b"ld: warn\xffbad\n"),
        ("", b"only stdout", b"and stderr\n\n"),
        ("line1\nline2\n", b"ld-out\r\n", b"ld-err\n"),
    ];
    for &(comp, lout, lerr) in cases {
        let expected = reference_combined_build_log(comp, lout, lerr);
        let got = finalize_combined_build_log_in_place(String::from(comp), lout, lerr);
        assert_eq!(got, expected, "mismatch for comp={comp:?}");
    }

    // Verify probe_elf64_rel_capacity prevents growth reallocations during ELF construction.
    let text = [0x90u8; 48];
    let rodata = b"CRANOS_CARGO_PIPE_RING3_OK";
    let syms = [
        ("cranos_pipe_emit", 0x12u8, 3u16, 0u64, text.len() as u64),
        ("CRANOS_PIPE_MSG", 0x11, 4, 0, rodata.len() as u64),
    ];
    let relas = [(13u64, 2u32, 2u32, -4i64)];
    let cap = probe_elf64_rel_capacity(text.len(), rodata.len(), syms.len(), relas.len());
    let mut elf = Vec::with_capacity(cap);
    let (_, allocs, reallocs, bytes) = measure_allocs(|| {
        build_probe_elf64_rel_into(&text, rodata, &syms, &relas, &mut elf);
    });
    assert_eq!((allocs, reallocs, bytes), (0, 0, 0));
    assert!(elf.len() <= cap);
    assert_eq!(&elf[0..4], b"\x7fELF");
}

#[test]
fn retired_replies_dock_suffix_and_join_reuse_parity() {
    verify_allocator_canary();

    // 1. Shared Arc<str> reply retirement FIFO ring.
    let mut retired: VecDeque<(Arc<str>, u64)> = VecDeque::with_capacity(8);
    let (_, a_empty, r_empty, b_empty) = measure_allocs(|| {
        retire_replies_shared(&mut retired, 8, "usb-uvc", core::iter::empty::<u64>());
    });
    assert_eq!((a_empty, r_empty, b_empty), (0, 0, 0));
    assert!(retired.is_empty());

    let (_, a_batch, r_batch, _) = measure_allocs(|| {
        retire_replies_shared(&mut retired, 4, "usb-uvc", [10u64, 20, 30, 40, 50]);
    });
    assert_eq!(a_batch, 1, "only one Arc<str> allocation for whole batch");
    assert_eq!(r_batch, 0);
    assert_eq!(retired.len(), 4);
    assert_eq!(Arc::strong_count(&retired[0].0), 4);
    assert_eq!(
        find_retired_reply_shared(&retired, "usb-uvc", |&id| id == 10),
        None
    );
    assert_eq!(
        find_retired_reply_shared(&retired, "usb-uvc", |&id| id == 50),
        Some(&50)
    );
    assert_eq!(
        find_retired_reply_shared(&retired, "other", |&id| id == 50),
        None
    );

    // 2. append_minimized_suffix_in_place parity vs format_minimized_name.
    for sample in ["", "Firefox", "Terminal #2", "日本語アプリ", "a/b:c"] {
        let mut s = String::from(sample);
        append_minimized_suffix_in_place(&mut s);
        assert_eq!(s, format_minimized_name(sample));
    }

    // 3. assign_join2_reusing_capacity / assign_join3_reusing_capacity parity.
    let mut dst = String::with_capacity(128);
    let (_, a2, r2, b2) = measure_allocs(|| {
        assign_join2_reusing_capacity(&mut dst, "Opened Models for ", "qwen4.gguf");
    });
    assert_eq!(dst, join2("Opened Models for ", "qwen4.gguf"));
    assert_eq!((a2, r2, b2), (0, 0, 0));

    let (_, a3, r3, b3) = measure_allocs(|| {
        assign_join3_reusing_capacity(&mut dst, "Opened ", "main.rs", " in Code Studio");
    });
    assert_eq!(dst, join3("Opened ", "main.rs", " in Code Studio"));
    assert_eq!((a3, r3, b3), (0, 0, 0));
}

#[test]
fn adversarial_probes_over_700() {
    verify_allocator_canary();

    let mut probes = 0usize;

    // 1. Build log finalization parity probes across whitespace, Unicode, and invalid UTF-8 (250 probes).
    let comp_samples = [
        "",
        " ",
        "\n\r\t",
        "ok\n",
        "warn: x\u{2003}\u{3000}\n",
        "multi\nline\nlog\n\n",
        "trimmed",
        "a\u{00A0}",
        "long warning message with paths /src/main.rs:12:4\n",
        "end-nl\n",
    ];
    let ld_samples: [&[u8]; 5] = [
        b"",
        b"   \t\r\n",
        b"ld: ok\n",
        b"\xff\xfeinvalid\n",
        b"note: stripped 14 sections\n",
    ];
    for &c in &comp_samples {
        for &lo in &ld_samples {
            for &le in &ld_samples {
                let expected = reference_combined_build_log(c, lo, le);
                let got = finalize_combined_build_log_in_place(String::from(c), lo, le);
                assert_eq!(got, expected);
                probes += 1;
            }
        }
    }

    // 2. Shared retired-reply ring probes across caps 0..=12 and batch sizes 0..=19 (260 probes).
    for cap in 0..=12usize {
        for batch in 0..20usize {
            let mut ring: VecDeque<(Arc<str>, usize)> = VecDeque::with_capacity(cap.max(1));
            retire_replies_shared(&mut ring, cap, "svc-a", 0..batch);
            assert_eq!(ring.len(), cap.min(batch));
            if let Some((first_name, first_val)) = ring.front() {
                assert_eq!(first_name.as_ref(), "svc-a");
                assert_eq!(*first_val, batch - ring.len());
                assert_eq!(Arc::strong_count(first_name), ring.len());
            }
            probes += 1;
        }
    }

    // 3. Dock minimized suffix + join2/join3 reuse probes (120 probes).
    let mut reusable = String::with_capacity(256);
    for i in 0..60usize {
        let mut s = format!("Window-{i}-é");
        let expected = format_minimized_name(&s);
        append_minimized_suffix_in_place(&mut s);
        assert_eq!(s, expected);
        probes += 1;

        let a = "Opened ";
        let b = if i % 2 == 0 {
            "notes.md"
        } else {
            "archive.zim"
        };
        let c = " in Code Studio";
        assign_join3_reusing_capacity(&mut reusable, a, b, c);
        assert_eq!(reusable, join3(a, b, c));
        assign_join2_reusing_capacity(&mut reusable, a, b);
        assert_eq!(reusable, join2(a, b));
        probes += 1;
    }

    // 4. TCP/IPv4/Eth frame builder options alignment probes (`is_multiple_of(4)`, 64 probes).
    let spec = TcpEthFrameSpec {
        src_mac: [1, 2, 3, 4, 5, 6],
        dst_mac: [6, 5, 4, 3, 2, 1],
        local_ip: [10, 0, 2, 15],
        peer_ip: [10, 0, 2, 2],
        ip_id: 7,
        local_port: 12345,
        peer_port: 8080,
        seq: 1,
        ack: 2,
        flags: 0x18,
    };
    let mut frame = [0u8; 256];
    for opt_len in 0..64usize {
        let opts = vec![0x01u8; opt_len];
        let res = build_tcp_ipv4_eth_frame_into(spec, &opts, b"hi", &mut frame);
        let should_succeed = opt_len.is_multiple_of(4) && opt_len <= 40;
        assert_eq!(res.is_some(), should_succeed, "opt_len={opt_len}");
        probes += 1;
    }

    // 5. Unescaped VR spatial lift/dock JSON zero-scratch probes (60 probes).
    let mut scratch = String::new();
    for wid in 1..=30u64 {
        let lift_body =
            format!("{{\"window_id\":{wid},\"title\":\"Win{wid}\",\"width\":1280,\"height\":720}}");
        let req = parse_spatial_lift_json(&lift_body, &mut scratch).expect("valid lift");
        assert_eq!(req.window_id, Some(wid));
        assert_eq!(scratch.capacity(), 0);
        probes += 1;

        let dock_body = format!("{{\"panel_id\":{wid}}}");
        let dreq = parse_spatial_dock_json(&dock_body, &mut scratch).expect("valid dock");
        assert_eq!(dreq.panel_id, Some(wid));
        assert_eq!(scratch.capacity(), 0);
        probes += 1;
    }

    assert!(
        probes >= 700,
        "expected >= 700 adversarial probes, ran {probes}"
    );
}

#[test]
fn steady_state_zero_alloc_proof_10k_ops() {
    verify_allocator_canary();

    let mut retired: VecDeque<(Arc<str>, u64)> = VecDeque::with_capacity(16);
    retire_replies_shared(&mut retired, 16, "usb-camera", 1..=16u64);

    let mut status_buf = String::with_capacity(128);
    let mut dock_label = String::with_capacity(64);
    let mut log_buf = String::with_capacity(256);
    let mut json_scratch = String::new();
    let lift_json = r#"{"window_id":7,"title":"Terminal","width":1280,"height":720}"#;
    let dock_json = r#"{"panel_id":7}"#;

    let (checksum, allocs, reallocs, bytes) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..10_000usize {
            if let Some(&id) =
                find_retired_reply_shared(&retired, "usb-camera", |&v| v == ((i % 16) as u64 + 1))
            {
                acc = acc.wrapping_add(id as usize);
            }
            assign_join3_reusing_capacity(&mut status_buf, "Opened ", "lib.rs", " in Code Studio");
            acc = acc.wrapping_add(status_buf.len());
            assign_join2_reusing_capacity(&mut status_buf, "Opened Models for ", "qwen.gguf");
            acc = acc.wrapping_add(status_buf.len());

            dock_label.clear();
            dock_label.push_str("Firefox");
            append_minimized_suffix_in_place(&mut dock_label);
            acc = acc.wrapping_add(dock_label.len());

            log_buf.clear();
            log_buf.push_str("warning: ok\n");
            log_buf = finalize_combined_build_log_in_place(log_buf, b"ld: ok\n", b"");
            acc = acc.wrapping_add(log_buf.len());

            let lr = parse_spatial_lift_json(lift_json, &mut json_scratch).expect("lift");
            let dr = parse_spatial_dock_json(dock_json, &mut json_scratch).expect("dock");
            acc = acc
                .wrapping_add(lr.window_id.unwrap_or(0) as usize)
                .wrapping_add(dr.panel_id.unwrap_or(0) as usize);
        }
        black_box(acc)
    });

    assert!(checksum > 0);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "steady-state 10k-op loop must perform zero heap allocations"
    );
}

fn run_abab<A, B>(
    name: &str,
    iters: usize,
    mut baseline: A,
    mut optimized: B,
) -> (f64, usize, usize)
where
    A: FnMut() -> usize,
    B: FnMut() -> usize,
{
    for _ in 0..100 {
        black_box(baseline());
        black_box(optimized());
    }
    let mut base_ns = 0u128;
    let mut opt_ns = 0u128;
    let mut base_allocs = 0usize;
    let mut opt_allocs = 0usize;

    for round in 0..4usize {
        if round % 2 == 0 {
            let t0 = Instant::now();
            let (_, a, r, _) = measure_allocs(|| {
                let mut acc = 0usize;
                for _ in 0..iters {
                    acc = acc.wrapping_add(black_box(baseline()));
                }
                acc
            });
            base_ns += t0.elapsed().as_nanos();
            base_allocs += a + r;

            let t1 = Instant::now();
            let (_, a, r, _) = measure_allocs(|| {
                let mut acc = 0usize;
                for _ in 0..iters {
                    acc = acc.wrapping_add(black_box(optimized()));
                }
                acc
            });
            opt_ns += t1.elapsed().as_nanos();
            opt_allocs += a + r;
        } else {
            let t1 = Instant::now();
            let (_, a, r, _) = measure_allocs(|| {
                let mut acc = 0usize;
                for _ in 0..iters {
                    acc = acc.wrapping_add(black_box(optimized()));
                }
                acc
            });
            opt_ns += t1.elapsed().as_nanos();
            opt_allocs += a + r;

            let t0 = Instant::now();
            let (_, a, r, _) = measure_allocs(|| {
                let mut acc = 0usize;
                for _ in 0..iters {
                    acc = acc.wrapping_add(black_box(baseline()));
                }
                acc
            });
            base_ns += t0.elapsed().as_nanos();
            base_allocs += a + r;
        }
    }

    let speedup = (base_ns.max(1) as f64) / (opt_ns.max(1) as f64);
    println!(
        "ABAB {name:<28}: base={:.2} ms ({base_allocs} allocs) -> opt={:.2} ms ({opt_allocs} allocs) | speedup={speedup:.2}x",
        base_ns as f64 / 1e6,
        opt_ns as f64 / 1e6
    );
    (speedup, base_allocs, opt_allocs)
}

#[test]
fn abab_bench_pass3_build_drv_vr_dock_intents() {
    verify_allocator_canary();

    // 1. Track F build_service: 64 KiB compiler_log copy vs in-place reuse.
    let big_log: String = "warning: dead_code in crate unit 42\n".repeat(1800);
    let big_log_len = big_log.len();
    let mut opt_slot = String::with_capacity(big_log_len + 128);
    opt_slot.push_str(&big_log);
    let (_, b1, o1) = run_abab(
        "build_combined_log_64k",
        400,
        || {
            let out = reference_combined_build_log(black_box(&big_log), b"ld: ok\n", b"");
            let n = out.len();
            drop(black_box(out));
            n
        },
        || {
            opt_slot.truncate(big_log_len);
            let taken = core::mem::take(&mut opt_slot);
            let out = finalize_combined_build_log_in_place(taken, b"ld: ok\n", b"");
            let n = out.len();
            opt_slot = black_box(out);
            n
        },
    );
    assert!(b1 > 0 && o1 == 0);

    // 2. driver_service: retiring 64 archived replies (64 String allocs vs 1 Arc<str>).
    let mut base_ring: VecDeque<(String, u64)> = VecDeque::with_capacity(64);
    let mut opt_ring: VecDeque<(Arc<str>, u64)> = VecDeque::with_capacity(64);
    let (_, b2, o2) = run_abab(
        "driver_retire_64_replies",
        1_000,
        || {
            for id in 0..64u64 {
                while base_ring.len() >= 64 {
                    let _ = base_ring.pop_front();
                }
                base_ring.push_back((String::from("usb-uvc-camera-svc"), id));
            }
            base_ring.len()
        },
        || {
            retire_replies_shared(&mut opt_ring, 64, "usb-uvc-camera-svc", 0..64u64);
            opt_ring.len()
        },
    );
    assert!(b2 > o2 * 20);

    // 3. intents: status string assignment (fresh join3 vs capacity-reusing assign_join3).
    let mut status_slot = String::with_capacity(128);
    let (_, b3, o3) = run_abab(
        "intents_status_join3",
        10_000,
        || {
            let s = join3("Opened ", black_box("architecture.rs"), " in Code Studio");
            let n = s.len();
            drop(black_box(s));
            n
        },
        || {
            assign_join3_reusing_capacity(
                &mut status_slot,
                "Opened ",
                black_box("architecture.rs"),
                " in Code Studio",
            );
            status_slot.len()
        },
    );
    assert!(b3 > 0 && o3 == 0);

    // 4. vr_spatial_workspace: unescaped lift JSON parse (256B eager scratch vs lazy String::new).
    let lift_body = r#"{"window_id":42,"title":"CranOS Terminal","width":1280,"height":720}"#;
    let (_, b4, o4) = run_abab(
        "vr_spatial_parse_unescaped",
        10_000,
        || {
            let mut scratch = String::with_capacity(256);
            let req = parse_spatial_lift_json(black_box(lift_body), &mut scratch).expect("ok");
            let n = req.window_id.unwrap_or(0) as usize;
            drop(black_box(scratch));
            n
        },
        || {
            let mut scratch = String::new();
            let req = parse_spatial_lift_json(black_box(lift_body), &mut scratch).expect("ok");
            let n = req.window_id.unwrap_or(0) as usize;
            drop(black_box(scratch));
            n
        },
    );
    assert!(b4 > 0 && o4 == 0);

    // 5. dock_ui: minimized suffix (format_minimized_name copy vs in-place push).
    let mut label_slot = String::with_capacity(64);
    let (_, b5, o5) = run_abab(
        "dock_minimized_suffix",
        10_000,
        || {
            let s = format_minimized_name(black_box("Chromium Browser"));
            let n = s.len();
            drop(black_box(s));
            n
        },
        || {
            label_slot.clear();
            label_slot.push_str(black_box("Chromium Browser"));
            append_minimized_suffix_in_place(&mut label_slot);
            label_slot.len()
        },
    );
    assert!(b5 > 0 && o5 == 0);
}
