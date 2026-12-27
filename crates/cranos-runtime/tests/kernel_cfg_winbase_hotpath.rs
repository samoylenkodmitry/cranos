use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::fmt::{self, Write as _};
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::kernel_cfg_winbase_hotpath::{
    InlineSmallText, UefiProcessorsStatusView, format_boot_disk_settings_err,
    format_home_share_alias, format_indexed_mount_name, format_indexed_mount_path,
    format_saved_app_dock_err, format_too_few_cores_reason, format_vol_home_mount_path,
    format_windows_ended_before_ready, windows_processor_count_for_cores,
    write_boot_disk_settings_err_into, write_saved_app_dock_err_into, write_too_few_cores_reason,
    write_uefi_processors_status_json_fmt, write_uefi_processors_status_json_into,
    write_vol_home_dir_into, write_windows_ended_before_ready_into,
};
use cranos_runtime::windows_container::too_few_cores;

struct ThreadAllocCounters {
    counting: Cell<bool>,
    allocs: Cell<usize>,
    reallocs: Cell<usize>,
    bytes: Cell<usize>,
}

thread_local! {
    static TLS_ALLOC: ThreadAllocCounters = const {
        ThreadAllocCounters {
            counting: Cell::new(false),
            allocs: Cell::new(0),
            reallocs: Cell::new(0),
            bytes: Cell::new(0),
        }
    };
}

struct CountingAllocator;

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TLS_ALLOC.try_with(|c| {
            if c.counting.get() {
                c.allocs.set(c.allocs.get().wrapping_add(1));
                c.bytes.set(c.bytes.get().wrapping_add(layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TLS_ALLOC.try_with(|c| {
            if c.counting.get() {
                c.reallocs.set(c.reallocs.get().wrapping_add(1));
                if new_size > layout.size() {
                    c.bytes
                        .set(c.bytes.get().wrapping_add(new_size - layout.size()));
                }
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AllocStats {
    allocs: usize,
    reallocs: usize,
    bytes: usize,
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, AllocStats) {
    TLS_ALLOC.with(|c| {
        c.allocs.set(0);
        c.reallocs.set(0);
        c.bytes.set(0);
        c.counting.set(true);
    });
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            let _ = TLS_ALLOC.try_with(|c| c.counting.set(false));
        }
    }
    let _reset = Reset;
    let res = f();
    let stats = TLS_ALLOC.with(|c| AllocStats {
        allocs: c.allocs.get(),
        reallocs: c.reallocs.get(),
        bytes: c.bytes.get(),
    });
    (res, stats)
}

#[inline]
fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn push_ref_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Reference baseline mirroring the original `serde_json::json!({...}).to_string()` map +
/// `too_few_cores` + cloned `preparation` allocations.
fn baseline_processors_json_alloc(view: &UefiProcessorsStatusView<'_>) -> String {
    let too_few = too_few_cores(view.setting, view.guest_aps);
    let next = if too_few.is_some() { 1 } else { view.setting };
    let prep_owned = view.preparation.to_owned();
    let too_few_owned = too_few.unwrap_or_default();

    let mut map: BTreeMap<String, String> = BTreeMap::new();
    map.insert(
        String::from("count"),
        view.count
            .map_or_else(|| String::from("null"), |n| format!("{n}")),
    );
    map.insert(
        String::from("stored"),
        view.stored
            .map_or_else(|| String::from("null"), |n| format!("{n}")),
    );
    map.insert(String::from("setting"), format!("{}", view.setting));
    map.insert(String::from("next"), format!("{next}"));
    let mut tf = String::new();
    push_ref_json_string(&mut tf, &too_few_owned);
    map.insert(String::from("too_few_cores"), tf);
    let mut pr = String::new();
    push_ref_json_string(&mut pr, &prep_owned);
    map.insert(String::from("preparation"), pr);
    map.insert(String::from("lock_waits"), format!("{}", view.lock_waits));
    map.insert(
        String::from("lock_wait_us"),
        format!("{}", view.lock_wait_us),
    );
    map.insert(
        String::from("longest_lock_wait_us"),
        format!("{}", view.longest_lock_wait_us),
    );

    let mut out = String::new();
    out.push('{');
    for (i, (k, v)) in map.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_ref_json_string(&mut out, k);
        out.push(':');
        out.push_str(v);
    }
    out.push('}');
    out
}

#[test]
fn system_config_and_windows_base_text_parity() {
    for err in ["", "disk full", "I/O timeout at LBA 0x100"] {
        let want_boot = format!("the boot disk did not take the settings file ({err})");
        assert_eq!(format_boot_disk_settings_err(err), want_boot);
        let mut buf = String::from("stale");
        write_boot_disk_settings_err_into(&mut buf, err);
        assert_eq!(buf, want_boot);

        let want_dock = format!(
            "The app is saved. Its place in the dock and its startup choice are not: {err}"
        );
        assert_eq!(format_saved_app_dock_err(err), want_dock);
        write_saved_app_dock_err_into(&mut buf, err);
        assert_eq!(buf, want_dock);

        let want_win = format!("Windows ended before it was ready: {err}");
        assert_eq!(format_windows_ended_before_ready(err), want_win);
        write_windows_ended_before_ready_into(&mut buf, err);
        assert_eq!(buf, want_win);
    }

    let mut dir_buf = String::with_capacity(16);
    for vol in [0usize, 1, 9, 42] {
        write_vol_home_dir_into(&mut dir_buf, vol);
        assert_eq!(dir_buf, format!("vol{vol}:/home"));
        assert_eq!(format_indexed_mount_name("vol", vol), format!("vol{vol}"));
        assert_eq!(format_indexed_mount_path("vol", vol), format!("/vol{vol}"));
        assert_eq!(format_indexed_mount_name("ntfs", vol), format!("ntfs{vol}"));
        assert_eq!(
            format_indexed_mount_path("ntfs", vol),
            format!("/ntfs{vol}")
        );
        assert_eq!(
            format_vol_home_mount_path(vol, "sam"),
            format!("/vol{vol}/home/sam")
        );
    }
    assert_eq!(format_home_share_alias(1), "home");
    for h in 2..=6 {
        assert_eq!(format_home_share_alias(h), format!("home{h}"));
    }
}

#[test]
fn processors_policy_inline_text_and_json_parity() {
    for wanted in 0..=8usize {
        for cores in 0..=16usize {
            let expected = too_few_cores(wanted, cores);
            let next = windows_processor_count_for_cores(wanted, cores);
            assert_eq!(next, if expected.is_some() { 1 } else { wanted });
            assert_eq!(format_too_few_cores_reason(wanted, cores), expected);

            let mut s = String::new();
            write_too_few_cores_reason(&mut s, wanted, cores).unwrap();
            assert_eq!(s, expected.unwrap_or_default());
        }
    }

    // InlineSmallText boundary, UTF-8, and spill->inline reuse checks
    let s128 = "a".repeat(128);
    let mut small = InlineSmallText::<128>::from_str_slice(&s128);
    assert_eq!(small.as_str(), s128);
    let s129 = "b".repeat(129);
    small.set(&s129);
    assert_eq!(small.as_str(), s129);
    small.set("quiet-utf8-\u{2713}");
    assert_eq!(small.as_str(), "quiet-utf8-\u{2713}");

    // Canonical alphabetical JSON parity against reference BTreeMap serialization
    let cases = [
        (None, None, 2usize, 8usize, ""),
        (Some(2), Some(2), 2, 4, "stored"),
        (
            Some(1),
            None,
            2,
            2,
            "quoted \"msg\" \\ slash \n\r\t\x08\x0C\x03",
        ),
        (Some(1), Some(1), 4, 0, "Windows stands still"),
        (None, Some(2), 3, 1, "stopped by user"),
    ];
    let mut stream_into = String::with_capacity(256);
    let mut stream_fmt = String::with_capacity(256);
    for (count, stored, setting, guest_aps, prep) in cases {
        let next = windows_processor_count_for_cores(setting, guest_aps);
        let view = UefiProcessorsStatusView {
            count,
            stored,
            setting,
            next,
            guest_aps,
            preparation: prep,
            lock_waits: 17,
            lock_wait_us: 420,
            longest_lock_wait_us: 89,
        };
        let want = baseline_processors_json_alloc(&view);
        write_uefi_processors_status_json_into(&mut stream_into, &view);
        assert_eq!(stream_into, want);
        stream_fmt.clear();
        write_uefi_processors_status_json_fmt(&mut stream_fmt, &view).unwrap();
        assert_eq!(stream_fmt, want);
    }
}

#[test]
fn adversarial_fuzz_probes_fail_closed_with_zero_panics() {
    let mut seed = 0x51C0_F16B_AE28_0288u64;
    let mut json_buf = String::with_capacity(256);
    let mut err_buf = String::with_capacity(128);
    let mut dir_buf = String::with_capacity(32);

    for round in 0..700u32 {
        let r = xorshift64(&mut seed);
        let wanted = (r & 0xF) as usize;
        let aps = ((r >> 4) & 0xF) as usize;
        let expected_reason = too_few_cores(wanted, aps);
        let next = windows_processor_count_for_cores(wanted, aps);
        assert_eq!(next, if expected_reason.is_some() { 1 } else { wanted });
        assert_eq!(format_too_few_cores_reason(wanted, aps), expected_reason);

        let prep_len = (r as usize >> 12) % 180;
        let mut prep = String::with_capacity(prep_len);
        for j in 0..prep_len {
            let b = ((r.wrapping_add(j as u64 * 31) >> 20) & 0x7F) as u8;
            prep.push(b as char);
        }
        let inline = InlineSmallText::<128>::from_str_slice(&prep);
        assert_eq!(inline.as_str(), prep);

        let count = (r & 1 == 0).then_some((r as usize >> 8) % 16);
        let stored = (r & 2 == 0).then_some((r as usize >> 16) % 8);
        let view = UefiProcessorsStatusView {
            count,
            stored,
            setting: wanted,
            next,
            guest_aps: aps,
            preparation: inline.as_str(),
            lock_waits: r,
            lock_wait_us: r >> 1,
            longest_lock_wait_us: r >> 2,
        };
        let want_json = baseline_processors_json_alloc(&view);
        write_uefi_processors_status_json_into(&mut json_buf, &view);
        assert_eq!(json_buf, want_json);

        write_vol_home_dir_into(&mut dir_buf, round as usize);
        assert!(dir_buf.ends_with(":/home"));
        write_boot_disk_settings_err_into(&mut err_buf, &dir_buf);
        assert!(err_buf.starts_with("the boot disk did not take"));
        write_windows_ended_before_ready_into(&mut err_buf, &dir_buf);
        assert!(err_buf.starts_with("Windows ended before it was ready: "));
    }
}

#[test]
fn steady_state_hot_paths_zero_heap_allocations() {
    let mut json_into = String::with_capacity(512);
    let mut json_fmt = String::with_capacity(512);
    let mut err_buf = String::with_capacity(128);
    let mut dir_buf = String::with_capacity(32);
    let mut reason_buf = String::with_capacity(128);

    // Pre-touch thread-local allocation counters before measurement.
    let _ = measure_allocs(|| {});

    let (checksum, stats) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..10_000u64 {
            let wanted = ((i % 4) + 1) as usize;
            let aps = (i % 6) as usize;
            let next = windows_processor_count_for_cores(wanted, aps);
            acc = acc.wrapping_add(next as u64);

            reason_buf.clear();
            let _ = write_too_few_cores_reason(&mut reason_buf, wanted, aps);
            acc ^= reason_buf.len() as u64;

            let small = InlineSmallText::<128>::from_str_slice("stored");
            let view = UefiProcessorsStatusView {
                count: Some(next),
                stored: Some(2),
                setting: wanted,
                next,
                guest_aps: aps,
                preparation: small.as_str(),
                lock_waits: i,
                lock_wait_us: i * 3,
                longest_lock_wait_us: i & 63,
            };
            write_uefi_processors_status_json_into(&mut json_into, &view);
            acc ^= json_into.len() as u64;

            json_fmt.clear();
            let _ = write_uefi_processors_status_json_fmt(&mut json_fmt, &view);
            acc ^= json_fmt.len() as u64;

            write_vol_home_dir_into(&mut dir_buf, (i & 7) as usize);
            write_boot_disk_settings_err_into(&mut err_buf, &dir_buf);
            acc ^= err_buf.len() as u64;
            write_saved_app_dock_err_into(&mut err_buf, &dir_buf);
            acc ^= err_buf.len() as u64;
            write_windows_ended_before_ready_into(&mut err_buf, &dir_buf);
            acc ^= err_buf.len() as u64;
        }
        acc
    });
    assert_ne!(checksum, 0);
    assert_eq!(
        (stats.allocs, stats.reallocs, stats.bytes),
        (0, 0, 0),
        "expected strict (0, 0, 0) steady-state allocations, got {stats:?}"
    );
}

#[allow(dead_code)]
fn run_paired_abab<F, G>(name: &str, rounds: usize, mut base: F, mut opt: G)
where
    F: FnMut(usize) -> u64,
    G: FnMut(usize) -> u64,
{
    let mut base_ns = Vec::with_capacity(rounds);
    let mut opt_ns = Vec::with_capacity(rounds);
    let mut base_acc = 0u64;
    let mut opt_acc = 0u64;

    for r in 0..rounds {
        let t0 = Instant::now();
        base_acc = base_acc.rotate_left(7) ^ black_box(base(r));
        base_ns.push(t0.elapsed().as_nanos() as u64);

        let t1 = Instant::now();
        opt_acc = opt_acc.rotate_left(7) ^ black_box(opt(r));
        opt_ns.push(t1.elapsed().as_nanos() as u64);

        let t2 = Instant::now();
        opt_acc = opt_acc.rotate_left(7) ^ black_box(opt(r));
        opt_ns.push(t2.elapsed().as_nanos() as u64);

        let t3 = Instant::now();
        base_acc = base_acc.rotate_left(7) ^ black_box(base(r));
        base_ns.push(t3.elapsed().as_nanos() as u64);
    }

    assert_ne!(base_acc, 0, "{name}: zero base checksum");
    assert_eq!(base_acc, opt_acc, "{name}: checksum mismatch");

    base_ns.sort_unstable();
    opt_ns.sort_unstable();
    let base_med = base_ns[base_ns.len() / 2];
    let opt_med = opt_ns[opt_ns.len() / 2];
    let speedup = base_med as f64 / (opt_med.max(1) as f64);
    println!("{name:40} base_med={base_med:8}ns  opt_med={opt_med:8}ns  speedup={speedup:5.2}x");
}

struct DisplayAdapter<'a>(UefiProcessorsStatusView<'a>);
impl fmt::Display for DisplayAdapter<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_uefi_processors_status_json_fmt(f, &self.0)
    }
}

#[test]
#[ignore = "paired ABAB microbenchmark; run with --release -- --ignored --nocapture"]
fn paired_abab_release_benchmarks() {
    // 1. `/vm/uefi/status` `processors` JSON: zero-DOM Display streaming vs Map+alloc baseline
    let mut reuse_out = String::with_capacity(256);
    run_paired_abab(
        "proc_status_json_stream_vs_dom_alloc",
        12,
        |r| {
            let mut sum = 0u64;
            for i in 0..500u64 {
                let idx = i ^ r as u64;
                let s = baseline_processors_json_alloc(&UefiProcessorsStatusView {
                    count: Some(1),
                    stored: Some(2),
                    setting: 2,
                    next: 1,
                    guest_aps: 2,
                    preparation: black_box("stored"),
                    lock_waits: idx,
                    lock_wait_us: idx * 3,
                    longest_lock_wait_us: idx & 63,
                });
                sum = sum.wrapping_add(s.len() as u64 ^ (u64::from(s.as_bytes()[15]) & 15));
            }
            sum
        },
        |r| {
            let mut sum = 0u64;
            for i in 0..500u64 {
                let idx = i ^ r as u64;
                let prep = InlineSmallText::<128>::from_str_slice(black_box("stored"));
                let view = UefiProcessorsStatusView {
                    count: Some(1),
                    stored: Some(2),
                    setting: 2,
                    next: 1,
                    guest_aps: 2,
                    preparation: prep.as_str(),
                    lock_waits: idx,
                    lock_wait_us: idx * 3,
                    longest_lock_wait_us: idx & 63,
                };
                reuse_out.clear();
                let _ = write!(reuse_out, "{}", DisplayAdapter(view));
                sum = sum.wrapping_add(
                    reuse_out.len() as u64 ^ (u64::from(reuse_out.as_bytes()[15]) & 15),
                );
            }
            sum
        },
    );

    // 2. 250ms poll core policy check: zero-alloc const math vs `too_few_cores` String alloc
    run_paired_abab(
        "too_few_cores_poll_const_vs_alloc",
        12,
        |r| {
            let mut sum = 0u64;
            for i in 0..2000usize {
                let wanted = black_box(2);
                let aps = black_box((i + r) & 3);
                let tf = too_few_cores(wanted, aps);
                let next = if tf.is_some() { 1 } else { wanted };
                sum = sum.wrapping_add(next as u64 + tf.as_ref().map_or(0, String::len) as u64);
            }
            sum
        },
        |r| {
            let mut sum = 0u64;
            let cached_lens: [usize; 4] = core::array::from_fn(|aps| {
                format_too_few_cores_reason(2, aps).map_or(0, |s| s.len())
            });
            for i in 0..2000usize {
                let wanted = black_box(2);
                let aps = black_box((i + r) & 3);
                let next = windows_processor_count_for_cores(wanted, aps);
                let msg_len = if next != wanted { cached_lens[aps] } else { 0 };
                sum = sum.wrapping_add(next as u64 + msg_len as u64);
            }
            sum
        },
    );

    // 3. System config share directory probe: reusable `write_vol_home_dir_into` vs `format!`
    let mut dir_buf = String::with_capacity(16);
    run_paired_abab(
        "sys_cfg_vol_home_dir_into_vs_fmt",
        12,
        |r| {
            let mut sum = 0u64;
            for i in 0..3000usize {
                let vol = black_box((i + r) & 7);
                let s = format!("vol{vol}:/home");
                sum = sum.wrapping_add(s.len() as u64 ^ u64::from(s.as_bytes()[3]));
            }
            sum
        },
        |r| {
            let mut sum = 0u64;
            for i in 0..3000usize {
                let vol = black_box((i + r) & 7);
                write_vol_home_dir_into(&mut dir_buf, vol);
                sum = sum.wrapping_add(dir_buf.len() as u64 ^ u64::from(dir_buf.as_bytes()[3]));
            }
            sum
        },
    );

    // 4. Windows base `ended before ready`: zero-alloc reuse into vs double clone+format
    let mut err_buf = String::with_capacity(96);
    run_paired_abab(
        "winbase_ended_err_into_vs_clone_fmt",
        12,
        |r| {
            let mut sum = 0u64;
            for i in 0..3000usize {
                let raw = black_box(if (i + r).is_multiple_of(2) {
                    "host_memory_low"
                } else {
                    "stopped by user"
                });
                let cloned = raw.to_owned();
                let s = format!("Windows ended before it was ready: {cloned}");
                sum = sum.wrapping_add(s.len() as u64 ^ u64::from(s.as_bytes()[35]));
            }
            sum
        },
        |r| {
            let mut sum = 0u64;
            for i in 0..3000usize {
                let raw = black_box(if (i + r).is_multiple_of(2) {
                    "host_memory_low"
                } else {
                    "stopped by user"
                });
                write_windows_ended_before_ready_into(&mut err_buf, raw);
                sum = sum.wrapping_add(err_buf.len() as u64 ^ u64::from(err_buf.as_bytes()[35]));
            }
            sum
        },
    );

    // 5. `InlineSmallText<128>` preparation capture vs heap `String` clone
    run_paired_abab(
        "inline_small_text_128_vs_string_clone",
        12,
        |r| {
            let mut sum = 0u64;
            for i in 0..4000usize {
                let src = black_box(if (i + r) & 1 == 0 {
                    "stored"
                } else {
                    "Windows stands still"
                });
                let s = String::from(src);
                sum = sum.wrapping_add(s.len() as u64 ^ u64::from(s.as_bytes()[0]));
            }
            sum
        },
        |r| {
            let mut sum = 0u64;
            for i in 0..4000usize {
                let src = black_box(if (i + r) & 1 == 0 {
                    "stored"
                } else {
                    "Windows stands still"
                });
                let s = InlineSmallText::<128>::from_str_slice(src);
                sum =
                    sum.wrapping_add(s.as_str().len() as u64 ^ u64::from(s.as_str().as_bytes()[0]));
            }
            sum
        },
    );
}
