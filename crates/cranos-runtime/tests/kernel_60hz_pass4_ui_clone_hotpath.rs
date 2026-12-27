#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use cranos_runtime::kernel_60hz_pass4_ui_clone_hotpath::{
    CachedRcSlice, CachedStrRc, SharedArcStrSlot, VrBaseStreamDecision, plan_vr_base_stream_update,
};
use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::{UiFingerprint, UiFingerprintHasher};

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

#[derive(Clone, Debug, PartialEq, Eq)]
struct MockModelEntry {
    path: String,
    filename: String,
    title: String,
    arch: String,
    size_bytes: u64,
}

fn fp_models_list(models: &[MockModelEntry]) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_usize(models.len());
    for m in models {
        h.write_str(&m.path);
        h.write_str(&m.filename);
        h.write_str(&m.title);
        h.write_str(&m.arch);
        h.write_u64(m.size_bytes);
    }
    h.finish()
}

#[test]
fn shared_arc_str_slot_and_cached_rc_parity() {
    verify_allocator_canary();

    // 1. SharedArcStrSlot: const init, zero-alloc empty, zero-alloc hit, clean transition.
    let mut slot = SharedArcStrSlot::new();
    assert_eq!(slot.as_str(), "");
    let (empty_snap, a0, r0, b0) = measure_allocs(|| slot.sync_from(""));
    assert!(empty_snap.is_none());
    assert_eq!((a0, r0, b0), (0, 0, 0));

    let s1 = slot
        .sync_from("Connected to Mac Studio")
        .expect("non-empty");
    assert_eq!(s1.as_ref(), "Connected to Mac Studio");
    let (s2, a1, r1, b1) = measure_allocs(|| slot.sync_from("Connected to Mac Studio"));
    assert_eq!((a1, r1, b1), (0, 0, 0));
    assert!(Arc::ptr_eq(&s1, s2.as_ref().expect("hit")));

    slot.set("Connected to Mac Studio");
    assert!(Arc::ptr_eq(
        &s1,
        slot.snapshot().as_ref().expect("still shared")
    ));
    slot.set("Streaming 60 FPS");
    assert_eq!(slot.as_str(), "Streaming 60 FPS");
    slot.clear();
    assert_eq!(slot.as_str(), "");
    assert!(slot.snapshot().is_none());

    // 2. CachedStrRc: zero-alloc empty, None, and cache hits.
    let mut str_cache = CachedStrRc::new();
    let (e1, ae, re, be) = measure_allocs(|| str_cache.get_or_update(""));
    assert_eq!(e1.as_ref(), "");
    assert_eq!((ae, re, be), (0, 0, 0));
    let (n1, an, rn, bn) = measure_allocs(|| str_cache.get_or_update_opt(None));
    assert!(n1.is_none());
    assert_eq!((an, rn, bn), (0, 0, 0));

    let p1 = str_cache.get_or_update("Balanced");
    let (p2, ah, rh, bh) = measure_allocs(|| str_cache.get_or_update("Balanced"));
    assert_eq!((ah, rh, bh), (0, 0, 0));
    assert!(Rc::ptr_eq(&p1, &p2));

    let p3 = str_cache.get_or_update("Performance");
    assert_eq!(p3.as_ref(), "Performance");
    assert!(!Rc::ptr_eq(&p1, &p3));

    // 3. CachedRcSlice: zero-alloc empty & fingerprint hits.
    let mut slice_cache: CachedRcSlice<MockModelEntry> = CachedRcSlice::new();
    let (empty_rc, a_emp, r_emp, b_emp) =
        measure_allocs(|| slice_cache.get_or_clone(fp_models_list(&[]), &[]));
    assert!(empty_rc.is_empty());
    assert_eq!((a_emp, r_emp, b_emp), (0, 0, 0));

    let items = vec![
        MockModelEntry {
            path: String::from("/vol0/models/qwen4.gguf"),
            filename: String::from("qwen4.gguf"),
            title: String::from("Qwen4 35B A3B"),
            arch: String::from("qwen4moe"),
            size_bytes: 20 << 30,
        },
        MockModelEntry {
            path: String::from("/vol0/models/inkling2.gguf"),
            filename: String::from("inkling2.gguf"),
            title: String::from("Inkling 2 Mini"),
            arch: String::from("inkling2"),
            size_bytes: 2 << 30,
        },
    ];
    let fp = fp_models_list(&items);
    let m1 = slice_cache.get_or_clone(fp, &items);
    let (m2, a_hit, r_hit, b_hit) = measure_allocs(|| slice_cache.get_or_clone(fp, &items));
    assert_eq!((a_hit, r_hit, b_hit), (0, 0, 0));
    assert!(Rc::ptr_eq(&m1, &m2));
    assert_eq!(&*m2, &items);
}

#[test]
fn vr_base_stream_decision_exhaustive_parity() {
    verify_allocator_canary();

    for game_runs in [false, true] {
        for base_changed in [false, true] {
            for active_changed in [false, true] {
                let d = plan_vr_base_stream_update(game_runs, base_changed, active_changed);
                let expected = if !game_runs {
                    VrBaseStreamDecision {
                        bump_epoch: base_changed,
                        update_base: base_changed,
                        replace_active: active_changed,
                        sync_active_bitrate: false,
                        mark_eye_dirty: active_changed,
                    }
                } else {
                    VrBaseStreamDecision {
                        bump_epoch: base_changed,
                        update_base: base_changed,
                        replace_active: false,
                        sync_active_bitrate: true,
                        mark_eye_dirty: false,
                    }
                };
                assert_eq!(d, expected);
            }
        }
    }
}

#[test]
fn adversarial_probes_over_700() {
    verify_allocator_canary();

    let mut probes = 0usize;

    // 1. SharedArcStrSlot rapid transitions, empty/non-empty toggles, UTF-8 (250 probes).
    let mut slot = SharedArcStrSlot::new();
    for i in 0..125usize {
        let val = if i.is_multiple_of(5) {
            String::new()
        } else {
            format!("host-{i}-日本語-🚀")
        };
        let first = slot.sync_from(&val);
        assert_eq!(first.as_deref().unwrap_or(""), val.as_str());
        probes += 1;

        let (second, a, r, b) = measure_allocs(|| slot.sync_from(&val));
        assert_eq!((a, r, b), (0, 0, 0));
        assert_eq!(second.as_deref().unwrap_or(""), val.as_str());
        probes += 1;
    }

    // 2. CachedStrRc alternating strings, Some/None, identical-length mutations (260 probes).
    let mut sc = CachedStrRc::new();
    for i in 0..130usize {
        let a_str = format!("query_{i:04}");
        let r1 = sc.get_or_update(&a_str);
        assert_eq!(r1.as_ref(), a_str.as_str());
        let (r2, a, r, b) = measure_allocs(|| sc.get_or_update(&a_str));
        assert_eq!((a, r, b), (0, 0, 0));
        assert!(Rc::ptr_eq(&r1, &r2));
        probes += 1;

        let opt = if i.is_multiple_of(3) {
            None
        } else {
            Some(a_str.as_str())
        };
        let o1 = sc.get_or_update_opt(opt);
        assert_eq!(o1.as_deref(), opt);
        probes += 1;
    }

    // 3. CachedRcSlice length-mismatch / fingerprint-collision safety + growth/shrink (200 probes).
    let mut rc_slice: CachedRcSlice<String> = CachedRcSlice::new();
    let mut data: Vec<String> = Vec::new();
    for i in 0..100usize {
        data.push(format!("/ram/script_{i}.cs"));
        let mut h = UiFingerprintHasher::new();
        h.write_usize(data.len());
        for s in &data {
            h.write_str(s);
        }
        let fp = h.finish();
        let v1 = rc_slice.get_or_clone(fp, &data);
        assert_eq!(&*v1, &data);
        probes += 1;

        // Same fingerprint with different slice length must NOT falsely alias.
        let (v2, a, r, b) = measure_allocs(|| rc_slice.get_or_clone(fp, &data));
        assert_eq!((a, r, b), (0, 0, 0));
        assert!(Rc::ptr_eq(&v1, &v2));
        let shorter = rc_slice.get_or_clone(fp, &data[..data.len() - 1]);
        assert_eq!(shorter.len(), data.len() - 1);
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

    let mut arc_slot = SharedArcStrSlot::new();
    let _ = arc_slot.sync_from("Streaming from MacBookPro");

    let mut str_cache = CachedStrRc::new();
    let _ = str_cache.get_or_update("Balanced");

    let mut opt_cache = CachedStrRc::new();
    let _ = opt_cache.get_or_update_opt(Some("hotkey.launcher"));

    let models = vec![
        MockModelEntry {
            path: String::from("/vol0/models/qwen4-35b.gguf"),
            filename: String::from("qwen4-35b.gguf"),
            title: String::from("Qwen4 35B"),
            arch: String::from("qwen4moe"),
            size_bytes: 20 << 30,
        },
        MockModelEntry {
            path: String::from("/vol0/models/inkling2.gguf"),
            filename: String::from("inkling2.gguf"),
            title: String::from("Inkling 2"),
            arch: String::from("inkling2"),
            size_bytes: 2 << 30,
        },
    ];
    let fp = fp_models_list(&models);
    let mut models_cache: CachedRcSlice<MockModelEntry> = CachedRcSlice::new();
    let _ = models_cache.get_or_clone(fp, &models);

    let (checksum, allocs, reallocs, bytes) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..10_000usize {
            let s = arc_slot
                .sync_from("Streaming from MacBookPro")
                .expect("cached");
            acc = acc.wrapping_add(s.len());

            let p = str_cache.get_or_update("Balanced");
            acc = acc.wrapping_add(p.len());

            let h = opt_cache
                .get_or_update_opt(Some("hotkey.launcher"))
                .expect("cached");
            acc = acc.wrapping_add(h.len());

            let m = models_cache.get_or_clone(fp, &models);
            acc = acc.wrapping_add(m.len());

            let dec = plan_vr_base_stream_update(false, true, true);
            acc = acc.wrapping_add(usize::from(dec.mark_eye_dirty));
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
        if round.is_multiple_of(2) {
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
fn abab_bench_pass4_60hz_ui_clone_elimination() {
    verify_allocator_canary();

    // 1. Models 60 Hz loading progress: cloning Vec<DiscoveredModel> vs CachedRcSlice.
    let models: Vec<MockModelEntry> = (0..8u64)
        .map(|i| MockModelEntry {
            path: format!("/vol0/models/model_{i}_q8_0.gguf"),
            filename: format!("model_{i}_q8_0.gguf"),
            title: format!("CranOS Local Model {i}"),
            arch: String::from("qwen4moe"),
            size_bytes: (i + 1) << 30,
        })
        .collect();
    let fp = fp_models_list(&models);
    let mut models_cache: CachedRcSlice<MockModelEntry> = CachedRcSlice::new();
    let _ = models_cache.get_or_clone(fp, &models);
    let (_, b1, o1) = run_abab(
        "ui_models_60hz_list_cache",
        5_000,
        || {
            let cloned = black_box(models.clone());
            let n = cloned.len();
            drop(black_box(cloned));
            n
        },
        || {
            let rc = black_box(models_cache.get_or_clone(fp, &models));
            let n = rc.len();
            drop(black_box(rc));
            n
        },
    );
    assert!(b1 > 0 && o1 == 0);

    // 2. CranDesk 60 Hz mount: cloning host_name + status Strings vs SharedArcStrSlot.
    let status_src = String::from("Connected to Mac Studio (192.168.1.42:9940)");
    let host_src = String::from("Mac Studio");
    let mut status_slot = SharedArcStrSlot::new();
    let mut host_slot = SharedArcStrSlot::new();
    let _ = status_slot.sync_from(&status_src);
    host_slot.set(&host_src);
    let (_, b2, o2) = run_abab(
        "crandesk_60hz_mount_strings",
        10_000,
        || {
            let s = Rc::new(black_box(status_src.clone()));
            let h = black_box(host_src.clone());
            let n = s.len() + h.len();
            drop(black_box((s, h)));
            n
        },
        || {
            let s = black_box(status_slot.sync_from(&status_src));
            let h = black_box(host_slot.snapshot());
            let n = s.as_deref().map_or(0, str::len) + h.as_deref().map_or(0, str::len);
            drop(black_box((s, h)));
            n
        },
    );
    assert!(b2 > 0 && o2 == 0);

    // 3. System Settings 60 Hz props: power_label + installer_query + hotkey_id String clones vs CachedStrRc.
    let power_src = String::from("Balanced");
    let query_src = String::from("firefox");
    let rec_src = Some(String::from("hotkey.launcher"));
    let mut power_c = CachedStrRc::new();
    let mut query_c = CachedStrRc::new();
    let mut rec_c = CachedStrRc::new();
    let _ = power_c.get_or_update(&power_src);
    let _ = query_c.get_or_update(&query_src);
    let _ = rec_c.get_or_update_opt(rec_src.as_deref());
    let (_, b3, o3) = run_abab(
        "sysui_60hz_props_strings",
        10_000,
        || {
            let p = black_box(power_src.clone());
            let q = black_box(query_src.clone());
            let r = black_box(rec_src.clone());
            let n = p.len() + q.len() + r.as_ref().map_or(0, String::len);
            drop(black_box((p, q, r)));
            n
        },
        || {
            let p = black_box(power_c.get_or_update(&power_src));
            let q = black_box(query_c.get_or_update(&query_src));
            let r = black_box(rec_c.get_or_update_opt(rec_src.as_deref()));
            let n = p.len() + q.len() + r.as_deref().map_or(0, str::len);
            drop(black_box((p, q, r)));
            n
        },
    );
    assert!(b3 > 0 && o3 == 0);

    // 4. links.rs 60 Hz QuestionPanel: cloning 4 Strings on cache hit vs Rc<CachedQuestionView>.
    let link_tuple = (
        String::from("Firefox"),
        String::from("Web"),
        String::from("docs.rust-lang.org"),
        String::from("https://docs.rust-lang.org/std/rc/struct.Rc.html"),
    );
    let link_rc = Rc::new(link_tuple.clone());
    let (_, b4, o4) = run_abab(
        "links_60hz_question_cache",
        10_000,
        || {
            let c = black_box(link_tuple.clone());
            let n = c.0.len() + c.1.len() + c.2.len() + c.3.len();
            drop(black_box(c));
            n
        },
        || {
            let c = black_box(Rc::clone(&link_rc));
            let n = c.0.len() + c.1.len() + c.2.len() + c.3.len();
            drop(black_box(c));
            n
        },
    );
    assert!(b4 > 0 && o4 == 0);
}
