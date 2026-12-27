#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::rc::Rc;
use std::time::Instant;

use cranos_runtime::kernel_pass3_drv_script_tools_cfg_hotpath::{
    CowFuncTable, append_raw_json_array_into, assign_copy_slice_reusing_capacity,
    build_closure_scopes, flatten_scopes_into, truncate_utf8_prefix, write_raw_json_array_into,
};

struct CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACKING.with(|on| {
            if on.get() {
                ALLOC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
                ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TRACKING.with(|on| {
            if on.get() {
                REALLOC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
                ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(new_size)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (T, usize, usize, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    REALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACKING.with(|on| on.set(true));
    let out = f();
    TRACKING.with(|on| on.set(false));
    (
        out,
        ALLOC_COUNT.with(Cell::get),
        REALLOC_COUNT.with(Cell::get),
        ALLOC_BYTES.with(Cell::get),
    )
}

fn verify_allocator_canary() {
    let (len, allocs, _, bytes) = measure_allocs(|| {
        let bx = black_box(Box::new([0xA5u8; 64]));
        black_box(&bx);
        let len = bx.len();
        drop(black_box(bx));
        len
    });
    assert_eq!(len, 64);
    assert!(
        allocs >= 1 && bytes >= 64,
        "allocator canary failed: allocs={allocs} bytes={bytes}"
    );
}

#[test]
fn cow_func_table_sharing_and_copy_on_write() {
    let mut table: CowFuncTable<(String, u32)> = CowFuncTable::new();
    assert!(table.is_empty());
    table.upsert_cow(
        |(n, _)| n == "App",
        |s| s.1 = 1,
        || (String::from("App"), 1),
    );
    table.upsert_cow(
        |(n, _)| n == "helper",
        |s| s.1 = 2,
        || (String::from("helper"), 2),
    );
    assert_eq!(table.len(), 2);
    assert_eq!(table.strong_count(), 1);

    let (handle, allocs, reallocs, bytes) = measure_allocs(|| table.clone_handle());
    assert_eq!((allocs, reallocs, bytes), (0, 0, 0));
    assert_eq!(table.strong_count(), 2);
    assert_eq!(handle.as_slice(), table.as_slice());

    // Mutating after capture must copy-on-write without affecting captured handle.
    table.upsert_cow(
        |(n, _)| n == "helper",
        |s| s.1 = 99,
        || (String::from("helper"), 99),
    );
    assert_eq!(table.strong_count(), 1);
    assert_eq!(handle.strong_count(), 1);
    assert_eq!(handle.as_slice()[1].1, 2);
    assert_eq!(table.as_slice()[1].1, 99);
}

#[test]
fn closure_scopes_flatten_and_helpers_parity() {
    let captured = vec![(String::from("x"), 10i64), (String::from("y"), 20i64)];
    let params = vec![String::from("a"), String::from("b"), String::from("c")];
    let scopes = build_closure_scopes(&captured, &params, [100i64, 200i64], || -1);
    assert_eq!(scopes.len(), 2);
    assert_eq!(scopes[0], captured);
    assert_eq!(
        scopes[1],
        vec![
            (String::from("a"), 100),
            (String::from("b"), 200),
            (String::from("c"), -1),
        ]
    );

    // Shadowing outer binding with inner binding.
    let nested = vec![
        vec![(String::from("x"), 1i64), (String::from("y"), 2)],
        vec![(String::from("x"), 99), (String::from("z"), 3)],
    ];
    let mut flat = Vec::new();
    flatten_scopes_into(&nested, &mut flat);
    assert_eq!(
        flat,
        vec![
            (String::from("x"), 99),
            (String::from("y"), 2),
            (String::from("z"), 3),
        ]
    );

    // Empty scopes flatten cleanly to empty.
    flatten_scopes_into(&[Vec::<(String, i64)>::new()], &mut flat);
    assert!(flat.is_empty());

    // Prefix-preserving JSON array append + clearing write.
    let items = [r#"{"name":"a"}"#, r#"{"name":"b"}"#];
    let mut out = String::from("PREFIX:");
    append_raw_json_array_into(&mut out, items.iter().copied());
    assert_eq!(out, r#"PREFIX:[{"name":"a"},{"name":"b"}]"#);
    write_raw_json_array_into(&mut out, items.iter().copied());
    assert_eq!(out, r#"[{"name":"a"},{"name":"b"}]"#);

    // UTF-8 safe prefix truncation across 1-, 2-, 3-, and 4-byte scalars.
    let utf8 = "aé中🚀z";
    assert_eq!(truncate_utf8_prefix(utf8, 0), "");
    assert_eq!(truncate_utf8_prefix(utf8, 1), "a");
    assert_eq!(truncate_utf8_prefix(utf8, 2), "a");
    assert_eq!(truncate_utf8_prefix(utf8, 3), "aé");
    assert_eq!(truncate_utf8_prefix(utf8, 5), "aé");
    assert_eq!(truncate_utf8_prefix(utf8, 6), "aé中");
    assert_eq!(truncate_utf8_prefix(utf8, 9), "aé中");
    assert_eq!(truncate_utf8_prefix(utf8, 10), "aé中🚀");
    assert_eq!(truncate_utf8_prefix(utf8, 64), utf8);
}

#[test]
fn adversarial_probes_over_700() {
    let mut probes = 0usize;

    // 1. UTF-8 truncation boundary probes across mixed multi-byte strings (300+ probes).
    let samples = [
        "",
        "ascii_only_string_0123456789",
        "éééééééééééééééé",
        "日本語テスト文字列データ",
        "🚀🔥✨🎉🦀⚡🛡️🎯",
        "aé中🚀bñ漢🎉cß語🔥d",
    ];
    for s in samples {
        for max_b in 0..=(s.len() + 4) {
            let cut = truncate_utf8_prefix(s, max_b);
            assert!(cut.len() <= max_b);
            assert!(s.starts_with(cut));
            assert!(s.is_char_boundary(cut.len()));
            if cut.len() < s.len() {
                let next_ch = s[cut.len()..].chars().next().expect("char");
                assert!(cut.len() + next_ch.len_utf8() > max_b);
            }
            probes += 1;
        }
    }

    // 2. CowFuncTable upsert + CoW isolation probes (200 probes).
    let mut table = CowFuncTable::<(u32, u32)>::new();
    for i in 0..100u32 {
        let snap = table.clone_handle();
        let snap_len = snap.len();
        table.upsert_cow(|(k, _)| *k == i, |slot| slot.1 += 1, || (i, i * 10));
        assert_eq!(snap.len(), snap_len);
        assert_eq!(table.len(), snap_len + 1);
        probes += 1;

        let snap2 = table.clone_handle();
        table.upsert_cow(|(k, _)| *k == i, |slot| slot.1 = 999, || (i, 0));
        assert_eq!(snap2.as_slice()[i as usize].1, i * 10);
        assert_eq!(table.as_slice()[i as usize].1, 999);
        probes += 1;
    }

    // 3. Slice copy reuse & scope shadowing edge probes (250+ probes).
    let mut usb_dst: Vec<(u64, u8)> = Vec::with_capacity(16);
    for len in 0..=16usize {
        let src: Vec<(u64, u8)> = (0..len).map(|i| (i as u64, i as u8)).collect();
        let (_, allocs, reallocs, bytes) = measure_allocs(|| {
            assign_copy_slice_reusing_capacity(&mut usb_dst, &src);
        });
        assert_eq!(usb_dst, src);
        assert_eq!((allocs, reallocs, bytes), (0, 0, 0));
        probes += 1;
    }

    let mut flat = Vec::with_capacity(64);
    for depth in 0..=60usize {
        let scopes: Vec<Vec<(u32, u32)>> = (0..depth)
            .map(|d| vec![(0, d as u32), (d as u32 + 1, d as u32 * 3)])
            .collect();
        flatten_scopes_into(&scopes, &mut flat);
        if depth == 0 {
            assert!(flat.is_empty());
        } else {
            assert_eq!(flat[0], (0, (depth - 1) as u32));
            assert_eq!(flat.len(), depth + 1);
        }
        probes += 1;
    }

    let mut json_buf = String::with_capacity(1024);
    for n in 0..180usize {
        let slice = vec!["1"; n];
        json_buf.clear();
        json_buf.push_str("PRE:");
        append_raw_json_array_into(&mut json_buf, slice.iter().copied());
        assert!(json_buf.starts_with("PRE:["));
        assert!(json_buf.ends_with(']'));
        probes += 1;
    }

    // 4. build_closure_scopes arity mismatch / default-value probes (160 probes).
    for cap_n in 0..4usize {
        let cap: Vec<(u32, u32)> = (0..cap_n as u32).map(|k| (k, k + 100)).collect();
        for param_n in 0..5usize {
            let params: Vec<u32> = (0..param_n as u32).map(|k| k + 10).collect();
            for arg_n in 0..8usize {
                let args: Vec<u32> = (0..arg_n as u32).map(|a| a + 1000).collect();
                let scopes = build_closure_scopes(&cap, &params, args.iter().copied(), || 0xDEAD);
                assert_eq!(scopes.len(), 2);
                assert_eq!(scopes[0], cap);
                assert_eq!(scopes[1].len(), param_n);
                for (idx, &(k, v)) in scopes[1].iter().enumerate() {
                    assert_eq!(k, idx as u32 + 10);
                    let expected = if idx < arg_n {
                        idx as u32 + 1000
                    } else {
                        0xDEAD
                    };
                    assert_eq!(v, expected);
                }
                probes += 1;
            }
        }
    }

    assert!(
        probes >= 700,
        "expected >= 700 adversarial probes, ran {probes}"
    );
}

#[test]
fn steady_state_zero_alloc_proof_10k_ops() {
    verify_allocator_canary();

    let mut table: CowFuncTable<(String, u32)> = CowFuncTable::new();
    for i in 0..16u32 {
        table.upsert_cow(|(n, _)| n == "fn", |_| {}, || (format!("fn_{i}"), i));
    }
    let usb_src = [(1u64, 0u8), (2, 1), (3, 2)];
    let mut usb_dst = Vec::with_capacity(8);
    assign_copy_slice_reusing_capacity(&mut usb_dst, &usb_src);

    let json_items = [
        r#"{"name":"compose_app"}"#,
        r#"{"name":"read_file"}"#,
        r#"{"name":"write_file"}"#,
        r#"{"name":"run_script"}"#,
    ];
    let mut json_buf = String::with_capacity(512);
    write_raw_json_array_into(&mut json_buf, json_items.iter().copied());

    let scopes = [
        vec![(1u32, 10i64), (2, 20), (3, 30)],
        vec![(2u32, 99i64), (4, 40)],
    ];
    let mut flat = Vec::with_capacity(16);
    flatten_scopes_into(&scopes, &mut flat);

    let (acc, allocs, reallocs, bytes) = measure_allocs(|| {
        let mut total = 0usize;
        for _ in 0..10_000usize {
            let h = table.clone_handle();
            total = total.wrapping_add(h.len());
            drop(h);

            assign_copy_slice_reusing_capacity(&mut usb_dst, black_box(&usb_src));
            total = total.wrapping_add(usb_dst.len());

            write_raw_json_array_into(&mut json_buf, black_box(&json_items).iter().copied());
            total = total.wrapping_add(json_buf.len());

            flatten_scopes_into(black_box(&scopes), &mut flat);
            total = total.wrapping_add(flat.len());

            let cut = truncate_utf8_prefix(black_box("boot_restore: ok — 128 bytes 🚀"), 20);
            total = total.wrapping_add(cut.len());
        }
        total
    });
    assert!(acc > 0);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "steady-state 10k-op loop must perform (0, 0, 0) allocs"
    );
}

fn run_abab(
    name: &str,
    iters: usize,
    mut baseline: impl FnMut() -> usize,
    mut optimized: impl FnMut() -> usize,
) -> (f64, usize, usize) {
    let (_, b_a, b_r, _) = measure_allocs(|| {
        let mut s = 0usize;
        for _ in 0..iters {
            s = s.wrapping_add(baseline());
        }
        black_box(s)
    });
    let (_, o_a, o_r, _) = measure_allocs(|| {
        let mut s = 0usize;
        for _ in 0..iters {
            s = s.wrapping_add(optimized());
        }
        black_box(s)
    });

    let mut base_ns = 0u128;
    let mut opt_ns = 0u128;
    for round in 0..4 {
        if round % 2 == 0 {
            let t0 = Instant::now();
            let mut s = 0usize;
            for _ in 0..iters {
                s = s.wrapping_add(baseline());
            }
            black_box(s);
            base_ns += t0.elapsed().as_nanos();

            let t1 = Instant::now();
            let mut s = 0usize;
            for _ in 0..iters {
                s = s.wrapping_add(optimized());
            }
            black_box(s);
            opt_ns += t1.elapsed().as_nanos();
        } else {
            let t1 = Instant::now();
            let mut s = 0usize;
            for _ in 0..iters {
                s = s.wrapping_add(optimized());
            }
            black_box(s);
            opt_ns += t1.elapsed().as_nanos();

            let t0 = Instant::now();
            let mut s = 0usize;
            for _ in 0..iters {
                s = s.wrapping_add(baseline());
            }
            black_box(s);
            base_ns += t0.elapsed().as_nanos();
        }
    }
    let speedup = base_ns as f64 / opt_ns.max(1) as f64;
    let b_alloc = b_a + b_r;
    let o_alloc = o_a + o_r;
    println!(
        "ABAB {name:<28}: base={:.2} ms ({b_alloc} allocs) -> opt={:.2} ms ({o_alloc} allocs) | speedup={speedup:.2}x",
        base_ns as f64 / 1e6,
        opt_ns as f64 / 1e6
    );
    (speedup, b_alloc, o_alloc)
}

#[test]
fn abab_bench_cow_func_table_and_closure_hotpaths() {
    verify_allocator_canary();

    // 1. CranScript closure invocation func-table clone vs CowFuncTable::clone_handle (12 fns).
    type BenchFuncEntry = (String, Rc<Vec<String>>, u64);
    let raw_funcs: Rc<Vec<BenchFuncEntry>> = Rc::new(
        (0..12u64)
            .map(|i| {
                (
                    format!("component_helper_{i}"),
                    Rc::new(vec![String::from("x")]),
                    i,
                )
            })
            .collect(),
    );
    let mut cow_funcs: CowFuncTable<BenchFuncEntry> = CowFuncTable::new();
    for (n, p, id) in raw_funcs.iter() {
        cow_funcs.upsert_cow(|_| false, |_| {}, || (n.clone(), Rc::clone(p), *id));
    }

    let (_, b1, o1) = run_abab(
        "cranscript_closure_funcs",
        10_000,
        || {
            let cloned = black_box((*raw_funcs).clone());
            let n = cloned.len();
            drop(black_box(cloned));
            n
        },
        || {
            let handle = black_box(cow_funcs.clone_handle());
            let n = handle.len();
            drop(black_box(handle));
            n
        },
    );
    assert!(b1 > 0 && o1 == 0);

    // 2. Closure scope setup: old Vm::new_hosted (PI/pi/TAU + clear + push) vs build_closure_scopes.
    let (_, b2, o2) = run_abab(
        "cranscript_closure_scopes",
        10_000,
        || {
            let mut scopes: Vec<Vec<(String, f64)>> = vec![Vec::new()];
            scopes[0].push((String::from("PI"), core::f64::consts::PI));
            scopes[0].push((String::from("pi"), core::f64::consts::PI));
            scopes[0].push((String::from("TAU"), core::f64::consts::TAU));
            scopes.clear();
            scopes.push(Vec::new());
            scopes.push(Vec::new());
            let scopes = black_box(scopes);
            let n = scopes.len();
            drop(black_box(scopes));
            n
        },
        || {
            let scopes = black_box(build_closure_scopes::<String, f64>(
                &[],
                &[],
                core::iter::empty(),
                || 0.0,
            ));
            let n = scopes.len();
            drop(black_box(scopes));
            n
        },
    );
    assert!(b2 > o2);

    // 3. TrialUsbClaimGuard Vec double-clone vs assign_copy_slice_reusing_capacity.
    let pinned = [(1u64, 0u8), (2, 1), (3, 2), (4, 3)];
    let mut host_slot = Vec::with_capacity(8);
    assign_copy_slice_reusing_capacity(&mut host_slot, &pinned);
    let (_, b3, o3) = run_abab(
        "driver_trial_usb_claim",
        25_000,
        || {
            let g1 = black_box(pinned.to_vec());
            let g2 = black_box(g1.clone());
            let n = g1.len() + g2.len();
            drop(black_box(g2));
            drop(black_box(g1));
            n
        },
        || {
            assign_copy_slice_reusing_capacity(&mut host_slot, black_box(&pinned));
            black_box(host_slot.len())
        },
    );
    assert!(b3 > 0 && o3 == 0);

    // 4. UTF-8 truncation: allocating truncate_utf8_bytes vs zero-alloc truncate_utf8_prefix.
    let detail = "driver trial completed cleanly with zero IOMMU faults and zero leaked pages";
    let (_, b4, o4) = run_abab(
        "driver_detail_truncate",
        25_000,
        || {
            let s = black_box(cranos_runtime::driver_sdk::truncate_utf8_bytes(
                black_box(detail),
                48,
            ));
            let n = s.len();
            drop(black_box(s));
            n
        },
        || {
            let s = truncate_utf8_prefix(black_box(detail), 48);
            black_box(s.len())
        },
    );
    assert!(b4 > 0 && o4 == 0);
}
