use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::kernel_subsys_iommu_zygote_vr_hotpath::{
    InlineBdfSet, assign_option_str, assign_str, collect_descending_u32,
    collect_descending_u32_into, collect_unpinned_indices_into, format_direct_vfs_counts_json,
    format_minimized_name, joined_str_capacity, matches_guest_tag, matches_u64_dec,
    round_refresh_rates_into, update_cached_payload_if_changed, vec_into_utf8_lossy,
    write_direct_vfs_counts_json_into, write_minimized_name_into,
};
use cranos_runtime::storage_rpc::DirectEnd;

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

fn baseline_direct_vfs_counts_json(names: &[&str], counts: &[u64]) -> String {
    let mut out = String::from("{");
    for (name, count) in names.iter().zip(counts) {
        let comma = if out.len() > 1 { "," } else { "" };
        out.push_str(&format!("{comma}\"{name}\":{count}"));
    }
    out.push('}');
    out
}

fn baseline_matches_guest_tag(name: &str, surface: u64, launch: Option<u32>) -> bool {
    let matches_dec = |s: &str, v: u64| {
        let bytes = s.as_bytes();
        if bytes.is_empty() || (bytes.len() > 1 && bytes[0] == b'0') || !bytes[0].is_ascii_digit() {
            return false;
        }
        s.parse::<u64>().ok() == Some(v)
    };
    let Some(rest) = name.strip_prefix("guest:") else {
        return false;
    };
    match launch {
        Some(launch_id) => rest
            .split_once(':')
            .is_some_and(|(s, l)| matches_dec(s, surface) && matches_dec(l, u64::from(launch_id))),
        None => matches_dec(rest, surface),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SimDockTask {
    host_id: u64,
    title: String,
    app_label: String,
}

#[test]
fn parity_all_eight_kernel_subsystems() {
    // 1. svm_smp::direct_vfs counts JSON parity
    let samples: [[u64; DirectEnd::COUNT]; 4] = [
        [0; DirectEnd::COUNT],
        [1, 2, 3, 4, 5, 6, 7],
        [9_876_543_210, 0, 42, u64::MAX, 100, 999, 1_000_000],
        [u64::MAX, u64::MAX - 1, 10, 99, 100, 101, 0],
    ];
    let mut buf = String::with_capacity(256);
    for counts in &samples {
        let expected = baseline_direct_vfs_counts_json(&DirectEnd::NAMES, counts);
        let fast = format_direct_vfs_counts_json(&DirectEnd::NAMES, counts);
        assert_eq!(fast, expected);
        buf.clear();
        write_direct_vfs_counts_json_into(&mut buf, &DirectEnd::NAMES, counts);
        assert_eq!(buf, expected);
    }
    assert_eq!(format_direct_vfs_counts_json(&[], &[]), "{}");

    // 2. iommu InlineBdfSet parity (inline + spill + dedup + reuse)
    let mut set_small: InlineBdfSet<4> = InlineBdfSet::new();
    let mut expected_bdfs: Vec<(u8, u8, u8)> = Vec::new();
    let raw_bdfs = [
        (0, 1, 0),
        (0, 2, 0),
        (0, 1, 0),
        (1, 0, 0),
        (1, 0, 1),
        (1, 0, 2),
        (1, 0, 3),
        (0, 2, 0),
        (0x1f, 0x03, 7),
        (1, 0, 3),
    ];
    for &bdf in &raw_bdfs {
        let ins_fast = set_small.insert_unique(bdf);
        let ins_ref = if expected_bdfs.contains(&bdf) {
            false
        } else {
            expected_bdfs.push(bdf);
            true
        };
        assert_eq!(ins_fast, ins_ref);
    }
    assert_eq!(set_small.as_slice(), expected_bdfs.as_slice());
    assert_eq!(set_small.len(), expected_bdfs.len());
    assert!(set_small.contains((0x1f, 0x03, 7)));
    assert!(!set_small.contains((0xff, 0, 0)));
    set_small.clear();
    assert!(set_small.is_empty());
    set_small.extend_unique([(3, 4, 5), (3, 4, 5), (6, 7, 0)]);
    assert_eq!(set_small.as_slice(), &[(3, 4, 5), (6, 7, 0)]);

    // 3. storage_bridge vec_into_utf8_lossy parity + zero-copy proof
    let valid_payload =
        b"CranOS bare-metal storage text: \xCE\xB1\xCE\xB2\xCE\xB3 \xF0\x9F\x9A\x80\n".to_vec();
    let orig_ptr = valid_payload.as_ptr();
    let orig_cap = valid_payload.capacity();
    let expected_valid = String::from_utf8_lossy(&valid_payload).into_owned();
    let moved = vec_into_utf8_lossy(valid_payload);
    assert_eq!(moved, expected_valid);
    assert_eq!(
        moved.as_ptr(),
        orig_ptr,
        "valid UTF-8 must reuse allocation"
    );
    assert_eq!(moved.capacity(), orig_cap);

    let invalid_cases: &[&[u8]] = &[
        b"",
        b"\xFF",
        b"abc\x80def\xFE\xFFghi",
        b"\xF0\x9F\x9A",
        b"\xC0\xAF\xE0\x80\xAF",
        b"line1\0\xED\xA0\x80line2",
    ];
    for &raw in invalid_cases {
        let expected = String::from_utf8_lossy(raw).into_owned();
        let actual = vec_into_utf8_lossy(raw.to_vec());
        assert_eq!(actual, expected);
    }

    // 4. model_loader assign_str & assign_option_str parity + capacity reuse
    let mut stage = String::with_capacity(64);
    let stage_ptr = stage.as_ptr();
    assign_str(&mut stage, "Preparing model load (Esc to cancel)");
    assert_eq!(stage, "Preparing model load (Esc to cancel)");
    assert_eq!(stage.as_ptr(), stage_ptr);
    assign_str(&mut stage, "Uploading weights to graphics card...");
    assert_eq!(stage, "Uploading weights to graphics card...");
    assert_eq!(stage.as_ptr(), stage_ptr);

    let mut opt_err: Option<String> = None;
    assign_option_str(&mut opt_err, "Model load cancelled");
    assert_eq!(opt_err.as_deref(), Some("Model load cancelled"));
    let err_ptr = opt_err.as_ref().unwrap().as_ptr();
    assign_option_str(&mut opt_err, "short err");
    assert_eq!(opt_err.as_deref(), Some("short err"));
    assert_eq!(opt_err.as_ref().unwrap().as_ptr(), err_ptr);

    // 5. zygote_bridge descending u32 collection & joined_str_capacity parity
    for n in [0usize, 1, 2, 5, 15, 16, 17, 32, 100] {
        let input: Vec<u32> = (0..n)
            .map(|i| ((i as u32).wrapping_mul(2_654_435_761)) ^ 0x55AA_33CC)
            .collect();
        let mut expected = input.clone();
        expected.sort_unstable_by(|a, b| b.cmp(a));
        assert_eq!(collect_descending_u32(input.iter().copied()), expected);
        let mut out = Vec::with_capacity(128);
        collect_descending_u32_into(input.iter().copied(), &mut out);
        assert_eq!(out, expected);
    }
    assert_eq!(joined_str_capacity::<&str>(&[]), 0);
    assert_eq!(joined_str_capacity(&["/data0"]), 6);
    assert_eq!(joined_str_capacity(&["/data0", "/vol1", ""]), 13);

    // 6. dock_ui matches_u64_dec, matches_guest_tag, format_minimized_name, unpinned indices
    let nums = [0u64, 1, 9, 10, 42, 999_999, u64::from(u32::MAX), u64::MAX];
    for &v in &nums {
        let s = v.to_string();
        assert!(matches_u64_dec(&s, v));
        assert!(!matches_u64_dec(&s, v.wrapping_add(1)));
        let tag0 = format!("guest:{v}");
        assert!(matches_guest_tag(&tag0, v, None));
        assert_eq!(
            matches_guest_tag(&tag0, v, None),
            baseline_matches_guest_tag(&tag0, v, None)
        );
        assert!(!matches_guest_tag(&tag0, v, Some(0)));
        for launch in [0u32, 1, 77, u32::MAX] {
            let tag1 = format!("guest:{v}:{launch}");
            assert!(matches_guest_tag(&tag1, v, Some(launch)));
            assert_eq!(
                matches_guest_tag(&tag1, v, Some(launch)),
                baseline_matches_guest_tag(&tag1, v, Some(launch))
            );
            assert!(!matches_guest_tag(&tag1, v, None));
        }
    }
    let mut min_buf = String::with_capacity(32);
    for lbl in ["", "Files", "Chromium Browser"] {
        let expected = format!("{lbl} (minimized)");
        assert_eq!(format_minimized_name(lbl), expected);
        write_minimized_name_into(&mut min_buf, lbl);
        assert_eq!(min_buf, expected);
    }

    let tasks: Vec<SimDockTask> = (0..12)
        .map(|i| SimDockTask {
            host_id: i,
            title: format!("Window {i}"),
            app_label: format!("App {i}"),
        })
        .collect();
    let mut unpinned = Vec::with_capacity(12);
    collect_unpinned_indices_into(&tasks, |t| t.host_id % 3 == 0, &mut unpinned);
    let expected_unpinned: Vec<SimDockTask> = tasks
        .iter()
        .filter(|t| t.host_id % 3 != 0)
        .cloned()
        .collect();
    let actual_unpinned: Vec<&SimDockTask> = unpinned.iter().map(|&i| &tasks[i]).collect();
    assert_eq!(actual_unpinned.len(), expected_unpinned.len());
    for (a, e) in actual_unpinned.iter().zip(&expected_unpinned) {
        assert_eq!(*a, e);
    }

    // 7. vr_runtime update_cached_payload_if_changed parity
    let mut cached: Option<(u8, Vec<u8>)> = None;
    assert!(update_cached_payload_if_changed(
        &mut cached,
        1,
        b"\x00\x00\x00\x01\x40"
    ));
    assert!(!update_cached_payload_if_changed(
        &mut cached,
        1,
        b"\x00\x00\x00\x01\x40"
    ));
    let buf_ptr = cached.as_ref().unwrap().1.as_ptr();
    assert!(update_cached_payload_if_changed(
        &mut cached,
        2,
        b"\x00\x00\x01"
    ));
    assert_eq!(cached.as_ref().unwrap().1.as_ptr(), buf_ptr);
    assert!(!update_cached_payload_if_changed(
        &mut cached,
        2,
        b"\x00\x00\x01"
    ));

    // 8. vr_menu round_refresh_rates_into parity
    let rates = [
        0.0f32,
        59.94,
        60.0,
        72.0,
        89.5,
        90.0,
        120.0,
        144.0,
        -1.0,
        f32::NAN,
        f32::INFINITY,
    ];
    let expected_rates: Vec<u32> = rates.iter().map(|&r| (r + 0.5) as u32).collect();
    let mut actual_rates = Vec::new();
    round_refresh_rates_into(&rates, &mut actual_rates);
    assert_eq!(actual_rates, expected_rates);
}

#[test]
fn adversarial_fail_closed_650_plus_probes() {
    let mut probes = 0usize;

    // Probe group A (220 probes): malformed decimal strings & guest tags
    let bad_decimals = [
        "",
        "00",
        "01",
        "000",
        "+0",
        "+1",
        "-1",
        " 1",
        "1 ",
        "1\0",
        "18446744073709551616",
        "99999999999999999999",
        "184467440737095516150",
        "0x10",
        "1a",
        "a1",
        "\u{0661}",
        "1_000",
        "1:2",
        ":",
    ];
    for &s in &bad_decimals {
        for target in [0u64, 1, 10, 16, 1000, u64::MAX] {
            assert!(!matches_u64_dec(s, target));
            assert_eq!(
                matches_guest_tag(&format!("guest:{s}"), target, None),
                baseline_matches_guest_tag(&format!("guest:{s}"), target, None)
            );
            probes += 1;
        }
    }
    for i in 0..100u64 {
        let malformed = match i % 5 {
            0 => format!("dock:{i}"),
            1 => format!("guest:{i}:01"),
            2 => format!("guest:{i}:1:2"),
            3 => format!("guest:0{i}"),
            _ => format!("guest:{i}:"),
        };
        assert_eq!(
            matches_guest_tag(&malformed, i, Some(1)),
            baseline_matches_guest_tag(&malformed, i, Some(1))
        );
        assert_eq!(
            matches_guest_tag(&malformed, i, None),
            baseline_matches_guest_tag(&malformed, i, None)
        );
        probes += 1;
    }

    // Probe group B (180 probes): arbitrary invalid & boundary UTF-8 in vec_into_utf8_lossy
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    for len in 0..180usize {
        let mut raw = Vec::with_capacity(len);
        for _ in 0..len {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            raw.push((state >> 56) as u8);
        }
        let expected = String::from_utf8_lossy(&raw).into_owned();
        let actual = vec_into_utf8_lossy(raw);
        assert_eq!(actual, expected);
        probes += 1;
    }

    // Probe group C (120 probes): InlineBdfSet<0>, InlineBdfSet<1>, InlineBdfSet<4> extreme spills
    let mut zero_cap: InlineBdfSet<0> = InlineBdfSet::new();
    let mut one_cap: InlineBdfSet<1> = InlineBdfSet::new();
    for i in 0..60u16 {
        let bdf = ((i / 16) as u8, (i % 16) as u8, (i % 8) as u8);
        let a = zero_cap.insert_unique(bdf);
        let b = one_cap.insert_unique(bdf);
        assert_eq!(a, b);
        assert!(!zero_cap.insert_unique(bdf));
        assert!(!one_cap.insert_unique(bdf));
        probes += 2;
    }
    assert_eq!(zero_cap.as_slice(), one_cap.as_slice());

    // Probe group D (140 probes): mismatched slices, NaN/Inf rates, descending extremes, cache churn
    let mut json_buf = String::new();
    for n in 0..40usize {
        let names = &DirectEnd::NAMES[..(n % (DirectEnd::COUNT + 1))];
        let counts: Vec<u64> = (0..((n * 3) % 10))
            .map(|k| (k as u64).wrapping_mul(u64::MAX / 7))
            .collect();
        json_buf.clear();
        write_direct_vfs_counts_json_into(&mut json_buf, names, &counts);
        assert_eq!(json_buf, baseline_direct_vfs_counts_json(names, &counts));
        probes += 1;
    }
    let mut rate_out = Vec::new();
    for i in 0..50usize {
        let vals = [
            f32::NAN,
            f32::NEG_INFINITY,
            f32::INFINITY,
            -0.5,
            -0.49,
            0.0,
            (i as f32) * 3.75,
            f32::MAX,
        ];
        let expected: Vec<u32> = vals.iter().map(|&r| (r + 0.5) as u32).collect();
        round_refresh_rates_into(&vals, &mut rate_out);
        assert_eq!(rate_out, expected);
        probes += 1;
    }
    let mut cached: Option<(u32, Vec<u8>)> = None;
    for i in 0..50u32 {
        let pay: Vec<u8> = (0..(i as usize % 33))
            .map(|b| (b as u8).wrapping_add(i as u8))
            .collect();
        let changed = update_cached_payload_if_changed(&mut cached, i % 3, &pay);
        assert!(changed || i == 0);
        assert!(!update_cached_payload_if_changed(&mut cached, i % 3, &pay));
        probes += 1;
    }

    assert!(
        probes >= 650,
        "expected >= 650 adversarial probes, ran {probes}"
    );
}

#[test]
fn zero_alloc_steady_state_12000_ops() {
    // Canary: verify CountingAllocator catches a real allocation on this thread.
    let (canary_box, c_allocs, c_reallocs, c_bytes) =
        measure_allocs(|| black_box(Box::new([0u8; 64])));
    drop(canary_box);
    assert_eq!((c_allocs, c_reallocs, c_bytes), (1, 0, 64));

    // Pre-warm reusable buffers once outside the measurement window.
    let mut json_buf = String::with_capacity(256);
    let mut bdf_set: InlineBdfSet<64> = InlineBdfSet::new();
    let mut stage_buf = String::with_capacity(96);
    let mut opt_err: Option<String> = Some(String::with_capacity(96));
    let mut desc_buf: Vec<u32> = Vec::with_capacity(32);
    let mut min_buf = String::with_capacity(64);
    let mut idx_buf: Vec<usize> = Vec::with_capacity(64);
    let mut rate_buf: Vec<u32> = Vec::with_capacity(16);
    let mut eye_cache: Option<(u8, Vec<u8>)> = Some((1, Vec::with_capacity(64)));
    let valid_utf8_pool: Vec<Vec<u8>> = (0..1_200)
        .map(|i| format!("CranOS live file chunk #{i}: UTF-8 ok").into_bytes())
        .collect();
    let mut moved_strings: Vec<String> = Vec::with_capacity(valid_utf8_pool.len());

    let tasks: Vec<u64> = (0..48).collect();
    let rates = [60.0f32, 72.0, 80.0, 90.0, 120.0];
    let counts = [123_456u64, 7, 19, 0, 3, 88, 4];
    let eye_a = [0u8, 0, 0, 1, 0x40, 0x01, 0x0C, 0x01];
    let eye_b = [0u8, 0, 0, 1, 0x42, 0x01, 0x01, 0x02];

    let (chk, allocs, reallocs, bytes) = measure_allocs(|| {
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        for step in 0..1_200usize {
            // 1. direct_vfs JSON (1,200 ops)
            json_buf.clear();
            write_direct_vfs_counts_json_into(&mut json_buf, &DirectEnd::NAMES, &counts);
            h = fnv1a_step(h, json_buf.as_bytes());

            // 2. iommu InlineBdfSet<64> (1,200 ops)
            bdf_set.clear();
            for k in 0..12u8 {
                let _ = bdf_set.insert_unique((k >> 3, k & 7, k & 3));
            }
            h ^= bdf_set.len() as u64;

            // 3. model_loader assign_str (1,200 ops)
            assign_str(
                &mut stage_buf,
                "Streaming model via async NVMe DMA (Esc to cancel)",
            );
            h ^= stage_buf.len() as u64;

            // 4. model_loader assign_option_str (1,200 ops)
            assign_option_str(&mut opt_err, "Model load cancelled");
            h ^= opt_err.as_ref().map_or(0, String::len) as u64;

            // 5. zygote_bridge collect_descending_u32_into (1,200 ops)
            collect_descending_u32_into([4u32, 12, 7, 1, 9, 3, 15, 2], &mut desc_buf);
            h ^= u64::from(desc_buf[0]);

            // 6. dock_ui matches_guest_tag (1,200 ops)
            let ok = matches_guest_tag("guest:4294967297:19", 4_294_967_297, Some(19));
            h ^= u64::from(ok);

            // 7. dock_ui write_minimized_name_into (1,200 ops)
            write_minimized_name_into(&mut min_buf, "Chromium");
            h ^= min_buf.len() as u64;

            // 8. dock_ui collect_unpinned_indices_into (1,200 ops)
            collect_unpinned_indices_into(&tasks, |&id| id % 4 == 0, &mut idx_buf);
            h ^= idx_buf.len() as u64;

            // 9. vr_runtime update_cached_payload_if_changed (1,200 ops)
            let pay = if step & 1 == 0 {
                &eye_a[..]
            } else {
                &eye_b[..]
            };
            let ch = update_cached_payload_if_changed(&mut eye_cache, (step & 1) as u8, pay);
            h ^= u64::from(ch);

            // 10. vr_menu round_refresh_rates_into (1,200 ops)
            round_refresh_rates_into(&rates, &mut rate_buf);
            h ^= u64::from(rate_buf[4]);
        }
        // Plus 1,200 zero-copy UTF-8 Vec -> String moves (total 13,200 steady-state ops).
        for raw in valid_utf8_pool {
            let s = vec_into_utf8_lossy(raw);
            h ^= s.len() as u64;
            moved_strings.push(s);
        }
        h
    });
    assert_ne!(chk, 0);
    assert_eq!(moved_strings.len(), 1_200);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "steady-state 13,200 kernel-subsystem ops must allocate 0 bytes"
    );
}

#[test]
fn paired_abab_kernel_subsys_benchmarks() {
    fn run_abab<FA, FB>(name: &str, iters: usize, mut baseline: FA, mut optimized: FB)
    where
        FA: FnMut() -> u64,
        FB: FnMut() -> u64,
    {
        // Warmup
        let chk_w_a = black_box(baseline());
        let chk_w_b = black_box(optimized());
        assert_eq!(chk_w_a, chk_w_b, "{name}: warmup checksum mismatch");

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
            "  {name:<34} | base={mean_a:>7.3} us/op ({:>3} alloc/op) | opt={mean_b:>7.3} us/op ({:>3} alloc/op) | {speedup:>5.2}x | chk=0x{chk_b:016X}",
            alloc_a / iters,
            alloc_b / iters,
        );
    }

    println!("\n=== ABAB Paired Kernel Subsystems Benchmarks ===");

    // Bench 1: direct_vfs counts_json (7 counters)
    let counts = [4_821_093u64, 19, 341, 2, 87, 15_220, 64];
    let mut json_scratch = String::with_capacity(256);
    run_abab(
        "direct_vfs_counts_json_7_ends",
        10_000,
        || {
            let s = baseline_direct_vfs_counts_json(&DirectEnd::NAMES, &counts);
            fnv1a_step(0xCBF2_9CE4_8422_2325, s.as_bytes())
        },
        || {
            json_scratch.clear();
            write_direct_vfs_counts_json_into(&mut json_scratch, &DirectEnd::NAMES, &counts);
            fnv1a_step(0xCBF2_9CE4_8422_2325, json_scratch.as_bytes())
        },
    );

    // Bench 2: iommu claimed_host_pci_bdfs dedup (24 PCI BDFs with duplicates)
    let pci_inputs: [(u8, u8, u8); 24] = [
        (0, 1, 0),
        (0, 2, 0),
        (0, 3, 0),
        (0, 4, 0),
        (0, 1, 0),
        (0, 5, 0),
        (1, 0, 0),
        (1, 0, 1),
        (1, 0, 2),
        (1, 0, 3),
        (2, 0, 0),
        (2, 0, 0),
        (3, 0, 0),
        (4, 0, 0),
        (5, 0, 0),
        (5, 0, 1),
        (6, 0, 0),
        (7, 0, 0),
        (8, 0, 0),
        (9, 0, 0),
        (1, 0, 0),
        (1, 0, 1),
        (0x0a, 0, 0),
        (0x0b, 0, 0),
    ];
    run_abab(
        "iommu_claimed_bdf_dedup_24",
        20_000,
        || {
            let mut v: Vec<(u8, u8, u8)> = Vec::new();
            for &bdf in &pci_inputs {
                if !v.contains(&bdf) {
                    v.push(bdf);
                }
            }
            let mut h = v.len() as u64;
            for &(b, d, f) in &v {
                h = h.rotate_left(5) ^ ((u64::from(b) << 8) | (u64::from(d) << 3) | u64::from(f));
            }
            h
        },
        || {
            let mut s: InlineBdfSet<64> = InlineBdfSet::new();
            for &bdf in &pci_inputs {
                let _ = s.insert_unique(bdf);
            }
            let mut h = s.len() as u64;
            for &(b, d, f) in s.as_slice() {
                h = h.rotate_left(5) ^ ((u64::from(b) << 8) | (u64::from(d) << 3) | u64::from(f));
            }
            h
        },
    );

    // Bench 3: storage_bridge try_read_text_live valid UTF-8 16 KiB buffer conversion
    let sample_16k: Vec<u8> = "CranOS storage service live UTF-8 document payload line!\n"
        .repeat(290)
        .into_bytes();
    let sample_clone_a = sample_16k.clone();
    let sample_clone_b = sample_16k.clone();
    // Pre-allocate equal payload batches outside timed loop? Better: compare copy+alloc vs zero-copy
    // by passing fresh Vec<u8> of identical size and measuring the UTF-8 conversion step alone:
    let mut pool_a: Vec<Vec<u8>> = Vec::new();
    let mut pool_b: Vec<Vec<u8>> = Vec::new();
    let bench3_iters = 2_000usize;
    let mut ns3_a = [0u128; 2];
    let mut ns3_b = [0u128; 2];
    let mut alloc3_a = 0usize;
    let mut alloc3_b = 0usize;
    let mut chk3_b = 0u64;
    for round in 0..2 {
        pool_a.clear();
        pool_a.extend((0..bench3_iters).map(|_| sample_clone_a.clone()));
        let t0 = Instant::now();
        let (ca, aa, ra, _) = measure_allocs(|| {
            let mut acc = 0xCBF2_9CE4_8422_2325u64;
            for raw in pool_a.drain(..) {
                let s = String::from_utf8_lossy(&raw).into_owned();
                acc = acc
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(s.len() as u64 ^ u64::from(s.as_bytes()[0]));
                black_box(s);
            }
            acc
        });
        ns3_a[round] = t0.elapsed().as_nanos();
        alloc3_a = aa + ra;

        pool_b.clear();
        pool_b.extend((0..bench3_iters).map(|_| sample_clone_b.clone()));
        let t1 = Instant::now();
        let (cb, ab, rb, _) = measure_allocs(|| {
            let mut acc = 0xCBF2_9CE4_8422_2325u64;
            for raw in pool_b.drain(..) {
                let s = vec_into_utf8_lossy(raw);
                acc = acc
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(s.len() as u64 ^ u64::from(s.as_bytes()[0]));
                black_box(s);
            }
            acc
        });
        ns3_b[round] = t1.elapsed().as_nanos();
        alloc3_b = ab + rb;
        chk3_b = cb;
        assert_eq!(ca, cb, "storage_read_text_utf8_16kib checksum mismatch");
    }
    let m3_a = (ns3_a[0] + ns3_a[1]) as f64 / (2.0 * bench3_iters as f64 * 1000.0);
    let m3_b = (ns3_b[0] + ns3_b[1]) as f64 / (2.0 * bench3_iters as f64 * 1000.0);
    println!(
        "  {:<34} | base={m3_a:>7.3} us/op ({:>3} alloc/op) | opt={m3_b:>7.3} us/op ({:>3} alloc/op) | {:>5.2}x | chk=0x{chk3_b:016X}",
        "storage_read_text_utf8_16kib",
        alloc3_a / bench3_iters,
        alloc3_b / bench3_iters,
        m3_a / m3_b.max(1e-9),
    );

    // Bench 4: dock_ui unpinned 48 V2DockTasks (clone Vec<Task> vs index Vec<usize>) + tag match
    let dock_tasks: Vec<SimDockTask> = (0..48)
        .map(|i| SimDockTask {
            host_id: 1000 + i,
            title: format!("Linux Application Window #{i} - Workspace"),
            app_label: format!("ContainerApp-{i}"),
        })
        .collect();
    let mut unpinned_idx = Vec::with_capacity(48);
    run_abab(
        "dock_unpinned_48_tasks_and_tags",
        5_000,
        || {
            let cloned: Vec<SimDockTask> = dock_tasks
                .iter()
                .filter(|t| t.host_id % 4 != 0)
                .cloned()
                .collect();
            let mut h = cloned.len() as u64;
            for t in &cloned {
                h = h.wrapping_add(t.host_id ^ (t.title.len() as u64));
            }
            if baseline_matches_guest_tag("guest:4294967297:19", 4_294_967_297, Some(19)) {
                h ^= 0xA5A5;
            }
            h
        },
        || {
            collect_unpinned_indices_into(&dock_tasks, |t| t.host_id % 4 == 0, &mut unpinned_idx);
            let mut h = unpinned_idx.len() as u64;
            for &idx in &unpinned_idx {
                let t = &dock_tasks[idx];
                h = h.wrapping_add(t.host_id ^ (t.title.len() as u64));
            }
            if matches_guest_tag("guest:4294967297:19", 4_294_967_297, Some(19)) {
                h ^= 0xA5A5;
            }
            h
        },
    );

    // Bench 5: model_loader 14 stage transitions + vr_runtime eye config buffer reuse
    let stages = [
        "Preparing model load (Esc to cancel)",
        "Finishing previous GPU unload...",
        "Releasing idle graphics service...",
        "Attaching shared graphics card...",
        "Starting graphics card...",
        "Streaming model via async NVMe DMA (Esc to cancel)",
        "Parsing GGUF weights and KV buffers...",
        "Waiting for shared graphics card...",
        "Mapping weights window to graphics card...",
        "Uploading weights to graphics card...",
    ];
    let eye_cfgs: [(u8, &[u8]); 2] = [
        (
            1,
            &[
                0, 0, 0, 1, 0x40, 0x01, 0x0C, 0x01, 0xFF, 0xFF, 0x01, 0x60, 0x00, 0x00, 0x03, 0x00,
            ],
        ),
        (
            2,
            &[
                0, 0, 0, 1, 0x67, 0x64, 0x00, 0x28, 0xAC, 0xD9, 0x40, 0x78, 0x02, 0x27, 0xE5, 0xC0,
            ],
        ),
    ];
    let mut stage_opt = String::with_capacity(96);
    let mut eye_opt: Option<(u8, Vec<u8>)> = Some((0, Vec::with_capacity(32)));
    let mut eye_base: Option<(u8, Vec<u8>)> = None;
    run_abab(
        "model_stages_and_vr_eye_cfg_reuse",
        10_000,
        || {
            let mut h = 0u64;
            for &s in &stages {
                let st = String::from(s);
                h = h.wrapping_add(st.len() as u64);
                black_box(st);
            }
            for &(c, bytes) in &eye_cfgs {
                let v = bytes.to_vec();
                if eye_base
                    .as_ref()
                    .is_none_or(|(pc, pb)| *pc != c || pb.as_slice() != v.as_slice())
                {
                    eye_base = Some((c, v.clone()));
                    h ^= u64::from(c) ^ (v.len() as u64);
                }
            }
            h
        },
        || {
            let mut h = 0u64;
            for &s in &stages {
                assign_str(&mut stage_opt, s);
                h = h.wrapping_add(stage_opt.len() as u64);
            }
            for &(c, bytes) in &eye_cfgs {
                if update_cached_payload_if_changed(&mut eye_opt, c, bytes) {
                    h ^= u64::from(c) ^ (bytes.len() as u64);
                }
            }
            h
        },
    );
}
