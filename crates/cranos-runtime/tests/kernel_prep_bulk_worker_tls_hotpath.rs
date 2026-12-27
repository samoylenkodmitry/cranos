use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::kernel_apps_bridge_hotpath::{StickStatusEntry, write_sticks_status_json_into};
use cranos_runtime::kernel_prep_bulk_worker_tls_hotpath::{
    SNAPSHOT_CACHE_NAME_STACK_CAP, SnapshotCacheNameBuf, append_prepare_status_json_into,
    append_sticks_status_json_stream_into, append_tcp_io_error_into, hwids_db_is_empty,
    nvme_bulk_has_queue_room, nvme_bulk_should_use_first_queue, parse_toolchain_scan_request_fast,
    tcp_io_error_kind_label, tls_bounded_read_cap, validate_worker_path_len,
    write_prepare_status_json_into, write_sticks_status_json_stream_into,
};
use cranos_runtime::kernel_zim_config_hotpath::{
    PrepareJobView, parse_toolchain_scan_request_into, write_prepare_now_prefix,
    write_prepare_tried_suffix,
};
use cranos_runtime::toolchain::digest;
use cranos_runtime::vm_snapshot::cache_name;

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

#[derive(Clone, Copy, Debug)]
enum MockIoKind {
    TimedOut,
    BrokenPipe,
}

#[test]
fn parity_all_ten_kernel_subsystem_helpers() {
    // 1. SnapshotCacheNameBuf vs cache_name across base, app, boundary (156 B), and heap fallback
    for slot in ["", "firefox", "base:linux-v2", "steam/proton-9", "a"] {
        let fast = SnapshotCacheNameBuf::from_slot(slot);
        assert!(fast.is_inline());
        assert_eq!(fast.as_str(), cache_name(slot));
    }
    let exact_inline = "k".repeat(SNAPSHOT_CACHE_NAME_STACK_CAP - 4);
    let fast_exact = SnapshotCacheNameBuf::from_slot(&exact_inline);
    assert!(fast_exact.is_inline());
    assert_eq!(fast_exact.as_str(), cache_name(&exact_inline));

    let overflow_key = "k".repeat(SNAPSHOT_CACHE_NAME_STACK_CAP - 3);
    let fast_heap = SnapshotCacheNameBuf::from_slot(&overflow_key);
    assert!(!fast_heap.is_inline());
    assert_eq!(fast_heap.as_str(), cache_name(&overflow_key));

    // 2. prepare status JSON: non-clearing append vs clearing write vs legacy prefix+suffix
    let job = PrepareJobView {
        app_key: "app/\"chrome\"\nline",
        step: "waits",
        surface: 42,
    };
    let tried = ["steam", "blender\\3d"];
    let mut legacy = String::new();
    write_prepare_now_prefix(&mut legacy, Some(job));
    write_prepare_tried_suffix(&mut legacy, tried.iter().copied());

    let mut cleared = String::from("STALE_PREFIX");
    write_prepare_status_json_into(&mut cleared, Some(job), tried.iter().copied());
    assert_eq!(cleared, legacy);

    let mut embedded = String::from("{\"prep\":");
    append_prepare_status_json_into(&mut embedded, Some(job), tried.iter().copied());
    embedded.push('}');
    assert_eq!(embedded, format!("{{\"prep\":{legacy}}}"));

    let mut none_legacy = String::new();
    write_prepare_now_prefix(&mut none_legacy, None);
    write_prepare_tried_suffix(&mut none_legacy, core::iter::empty::<&str>());
    let mut none_fast = String::from("OLD");
    write_prepare_status_json_into(&mut none_fast, None, core::iter::empty());
    assert_eq!(none_fast, none_legacy);

    // 3. sticks streaming JSON vs slice-based write_sticks_status_json_into + non-clearing append
    let stick_entries = [
        StickStatusEntry {
            vol: "usb0p1",
            title: "Backup \"Drive\"\t1",
            fs: Some("exfat"),
            mib: Some(61_440),
            open: true,
            ends: false,
            ready: true,
            rw: false,
            why: None,
        },
        StickStatusEntry {
            vol: "usb1p1",
            title: "Rescue\nStick",
            fs: None,
            mib: None,
            open: false,
            ends: true,
            ready: false,
            rw: false,
            why: Some("unreadable \"sector\" 0"),
        },
    ];
    let mut sticks_ref = String::new();
    write_sticks_status_json_into(&mut sticks_ref, &stick_entries);

    let mut sticks_fast = String::from("STALE");
    write_sticks_status_json_stream_into(&mut sticks_fast, stick_entries.iter().copied());
    assert_eq!(sticks_fast, sticks_ref);

    let mut sticks_embed = String::from("{\"usb\":");
    append_sticks_status_json_stream_into(&mut sticks_embed, stick_entries.iter().copied());
    sticks_embed.push('}');
    assert_eq!(sticks_embed, format!("{{\"usb\":{sticks_ref}}}"));

    // 4. NVMe bulk queue dispatch gates
    for bulk_works in [false, true] {
        for has_data in [false, true] {
            for has_place in [false, true] {
                let expected = !bulk_works || (has_data && !has_place);
                assert_eq!(
                    nvme_bulk_should_use_first_queue(bulk_works, has_data, has_place),
                    expected
                );
            }
        }
    }
    assert!(nvme_bulk_has_queue_room(0, 16));
    assert!(nvme_bulk_has_queue_room(15, 16));
    assert!(!nvme_bulk_has_queue_room(16, 16));
    assert!(!nvme_bulk_has_queue_room(0, 0));

    // 5. TLS bounded read cap & TcpIoErr zero-fmt labels
    assert_eq!(tls_bounded_read_cap(0, 10_000, 4096), 4096);
    assert_eq!(tls_bounded_read_cap(9_000, 10_000, 4096), 1_000);
    assert_eq!(tls_bounded_read_cap(10_000, 10_000, 4096), 0);
    assert_eq!(tls_bounded_read_cap(12_000, 10_000, 4096), 0);
    assert_eq!(tcp_io_error_kind_label(13), "TimedOut");
    assert_eq!(tcp_io_error_kind_label(9), "BrokenPipe");
    assert_eq!(tcp_io_error_kind_label(255), "Other");
    let mut tls_err = String::from("PREFIX:");
    append_tcp_io_error_into(&mut tls_err, 13);
    assert_eq!(tls_err, "PREFIX:tcp io error: TimedOut");

    // 6. Worker path length validation & HWIDs empty fast-fail
    assert_eq!(validate_worker_path_len(0, 240, -36), Ok(0));
    assert_eq!(validate_worker_path_len(240, 240, -36), Ok(240));
    assert_eq!(validate_worker_path_len(241, 240, -36), Err(-36));
    assert_eq!(validate_worker_path_len(u64::MAX, 240, -36), Err(-36));
    assert!(hwids_db_is_empty(""));
    assert!(!hwids_db_is_empty("8086  Intel"));

    // 7. Toolchain scan request fast stack parser vs legacy parser across valid & edge payloads
    let sha64 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let commit40 = "deadbeef0123456789abcdef0123456789abcdef";
    let payloads = [
        format!("{{\"sha256\":\"{sha64}\"}}"),
        format!("  {{ \"sha256\" : \"{sha64}\" , \"commit\" : \"{commit40}\" }} \n"),
        format!("{{\"commit\":\"{commit40}\",\"sha256\":\"{sha64}\"}}"),
        format!("{{\"extra\":[1,2,3],\"sha256\":\"{sha64}\",\"commit\":\"{commit40}\"}}"),
        format!("{{\"sha256\":\"\\u0030{}\"}}", &sha64[1..]),
        format!("{{\"sha256\":\"{sha64}\",\"commit\":\"short-commit\"}}"),
    ];
    let mut ref_sha = String::new();
    let mut ref_commit = String::new();
    for p in &payloads {
        let has_c =
            parse_toolchain_scan_request_into(p, &mut ref_sha, &mut ref_commit).expect("legacy ok");
        let ref_pin = digest(&ref_sha).expect("digest ok");
        let fast = parse_toolchain_scan_request_fast(p).expect("fast ok");
        assert_eq!(fast.pin, ref_pin, "pin mismatch on {p}");
        assert_eq!(
            fast.commit.as_deref(),
            has_c.then_some(ref_commit.as_str()),
            "commit mismatch on {p}"
        );
    }
}

#[test]
fn adversarial_fail_closed_650_plus_probes() {
    let mut probes = 0usize;

    // Group A (220 probes): SnapshotCacheNameBuf lengths 0..220 (base + app prefixes)
    for len in 0..220usize {
        let raw = if len % 3 == 0 {
            format!("base:{}", "b".repeat(len))
        } else {
            "x".repeat(len)
        };
        let buf = SnapshotCacheNameBuf::from_slot(&raw);
        let expected = cache_name(&raw);
        assert_eq!(buf.as_str(), expected);
        assert_eq!(
            buf.is_inline(),
            expected.len() <= SNAPSHOT_CACHE_NAME_STACK_CAP
        );
        probes += 1;
    }

    // Group B (200 probes): malformed / adversarial toolchain scan JSON payloads vs reference
    let valid_sha = "a".repeat(64);
    let mut ref_sha = String::new();
    let mut ref_commit = String::new();
    let static_bad = [
        "",
        "null",
        "[]",
        "{}",
        "{",
        "{\"sha256\":123}",
        "{\"sha256\":null}",
        "{\"sha256\":\"xyz\"}",
        "{\"sha256\":\"deadbeef\"}",
        "{\"sha256\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\" trailing",
        "{\"sha256\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\",}",
        "{\"sha256\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\",\"commit\":123}",
        "{\"sha256\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\",\"commit\":null}",
        "{\"sha256\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\" \"commit\":\"abc\"}",
    ];
    for &bad in &static_bad {
        let ref_res = parse_toolchain_scan_request_into(bad, &mut ref_sha, &mut ref_commit)
            .and_then(|_| digest(&ref_sha));
        let fast_res = parse_toolchain_scan_request_fast(bad).map(|p| p.pin);
        assert_eq!(fast_res, ref_res, "mismatch on bad payload {bad:?}");
        assert!(fast_res.is_err());
        probes += 1;
    }
    for i in 0..186usize {
        let payload = match i % 6 {
            0 => format!("{{\"sha256\":\"{}\"}}", "g".repeat((i % 70) + 1)),
            1 => format!("{{\"sha256\":\"{}\"}}", &valid_sha[..(i % 63)]),
            2 => format!("{{\"sha256\":\"{valid_sha}\",\"commit\":{i}}}"),
            3 => format!("{{\"sha256\":\"{valid_sha}\"}} junk{i}"),
            4 => format!("{{\"k{i}\":\"v{i}\"}}"),
            _ => format!("{{\"sha256\":\"{valid_sha}\",\"unterminated\":\"abc"),
        };
        let ref_res = parse_toolchain_scan_request_into(&payload, &mut ref_sha, &mut ref_commit)
            .and_then(|_| digest(&ref_sha));
        let fast_res = parse_toolchain_scan_request_fast(&payload).map(|p| p.pin);
        assert_eq!(fast_res, ref_res, "mismatch on fuzz payload {payload:?}");
        assert!(fast_res.is_err());
        probes += 1;
    }

    // Group C (128 probes): JSON control-char & escape parity for sticks + prepare streaming
    let mut s_ref = String::new();
    let mut s_fast = String::new();
    for b in 0u8..128u8 {
        let bytes = [b];
        let ch = core::str::from_utf8(&bytes).expect("ascii");
        let entry = StickStatusEntry {
            vol: ch,
            title: ch,
            fs: Some(ch),
            mib: Some(u64::from(b)),
            open: (b & 1) != 0,
            ends: (b & 2) != 0,
            ready: (b & 4) != 0,
            rw: (b & 8) != 0,
            why: Some(ch),
        };
        write_sticks_status_json_into(&mut s_ref, &[entry]);
        write_sticks_status_json_stream_into(&mut s_fast, core::iter::once(entry));
        assert_eq!(s_fast, s_ref, "sticks JSON escape mismatch for byte {b:#x}");
        probes += 1;
    }

    // Group D (120 probes): worker path length bounds & TLS read cap saturation
    for i in 0..120u64 {
        let len = if i < 60 { 241 + i * 17 } else { u64::MAX - i };
        assert_eq!(validate_worker_path_len(len, 240, -36), Err(-36));
        let cap = tls_bounded_read_cap(i as usize * 100, 1024, 4096);
        assert!(cap <= 4096);
        assert!(cap <= 1024usize.saturating_sub(i as usize * 100));
        probes += 1;
    }

    assert!(probes >= 650, "expected >= 650 probes, ran {probes}");
}

#[test]
fn zero_alloc_steady_state_10500_ops() {
    // Canary: verify CountingAllocator observes a real heap allocation on this thread.
    let (canary, ca, cr, cb) = measure_allocs(|| black_box(Box::new([0u8; 64])));
    drop(canary);
    assert_eq!((ca, cr, cb), (1, 0, 64));

    let sha_only_json =
        "{\"sha256\":\"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\"}";
    let job = PrepareJobView {
        app_key: "chromium",
        step: "starts",
        surface: 7,
    };
    let tried = ["steam", "gimp", "obs"];
    let stick_entries = [
        StickStatusEntry {
            vol: "usb0p1",
            title: "Archive",
            fs: Some("exfat"),
            mib: Some(32_768),
            open: true,
            ends: false,
            ready: true,
            rw: false,
            why: None,
        },
        StickStatusEntry {
            vol: "usb1p1",
            title: "Boot",
            fs: Some("fat32"),
            mib: Some(4_096),
            open: false,
            ends: false,
            ready: false,
            rw: false,
            why: Some("closed"),
        },
    ];
    let mut json_buf = String::with_capacity(1024);

    let (chk, allocs, reallocs, bytes) = measure_allocs(|| {
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        for step in 0..1_500u64 {
            // 1. SnapshotCacheNameBuf inline (1,500 ops)
            let k = SnapshotCacheNameBuf::from_slot("firefox-esr-container");
            h ^= k.as_str().len() as u64;

            // 2. prepare status JSON non-clearing append (1,500 ops)
            json_buf.clear();
            json_buf.push_str("{\"prep\":");
            append_prepare_status_json_into(&mut json_buf, Some(job), tried.iter().copied());
            json_buf.push('}');
            h ^= json_buf.len() as u64;

            // 3. sticks status JSON streaming append (1,500 ops)
            json_buf.clear();
            json_buf.push_str("{\"usb\":");
            append_sticks_status_json_stream_into(&mut json_buf, stick_entries.iter().copied());
            json_buf.push('}');
            h ^= json_buf.len() as u64;

            // 4. toolchain scan SHA-only stack parse (1,500 ops)
            let parsed = parse_toolchain_scan_request_fast(sha_only_json).expect("parse");
            h ^= u64::from(parsed.pin[0]);

            // 5. NVMe bulk queue gates (1,500 ops)
            let use_q1 = nvme_bulk_should_use_first_queue(true, true, true);
            let room = nvme_bulk_has_queue_room((step as usize) & 15, 16);
            h ^= u64::from(use_q1) ^ (u64::from(room) << 1);

            // 6. TLS bounded read cap + TcpIoErr append (1,500 ops)
            let cap = tls_bounded_read_cap((step as usize) & 4095, 8192, 4096);
            json_buf.clear();
            append_tcp_io_error_into(&mut json_buf, (step % 18) as u8);
            h ^= (cap as u64) ^ (json_buf.len() as u64);

            // 7. Worker path len validation + HWIDs empty check (1,500 ops)
            let plen = validate_worker_path_len(step % 240, 240, -36).unwrap_or(0);
            let empty = hwids_db_is_empty("");
            h ^= (plen as u64) ^ u64::from(empty);
        }
        h
    });

    assert_ne!(chk, 0);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "10,500 steady-state operations across all 10 kernel subsystem helpers must allocate 0 bytes"
    );
}

#[test]
fn paired_abab_kernel_prep_bulk_worker_tls_benchmarks() {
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

    println!("\n=== ABAB Paired Kernel Prep/Bulk/Worker/TLS/Toolchain/Sticks Benchmarks ===");

    // Bench 1: SnapshotCacheNameBuf stack key vs heap cache_name()
    let slots = [
        "firefox-container",
        "steam-proton",
        "libreoffice-writer",
        "base:linux-v3",
    ];
    run_abab(
        "snapshot_cache_name_stack_vs_heap",
        20_000,
        || {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for s in slots {
                let k = cache_name(s);
                h = fnv1a_step(h, k.as_bytes());
            }
            h
        },
        || {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for s in slots {
                let k = SnapshotCacheNameBuf::from_slot(s);
                h = fnv1a_step(h, k.as_str().as_bytes());
            }
            h
        },
    );

    // Bench 2: sticks status JSON direct streaming vs intermediate Vec<StickStatusEntry>
    let stick_rows = [
        (
            "usb0p1",
            "Backup Drive",
            Some("exfat"),
            Some(61_440u64),
            true,
            false,
            true,
            false,
            None,
        ),
        (
            "usb1p1",
            "Photos",
            Some("fat32"),
            Some(16_384),
            true,
            false,
            true,
            false,
            None,
        ),
        (
            "usb2p1",
            "Install ISO",
            Some("iso9660"),
            Some(4_096),
            false,
            false,
            false,
            false,
            Some("closed"),
        ),
        (
            "usb3p1",
            "Scratch",
            Some("ext4"),
            Some(128_000),
            true,
            false,
            true,
            false,
            None,
        ),
    ];
    let mut s_buf_a = String::with_capacity(1024);
    let mut s_buf_b = String::with_capacity(1024);
    run_abab(
        "sticks_status_json_stream_vs_vec",
        10_000,
        || {
            let mut entries = Vec::with_capacity(stick_rows.len());
            for &(vol, title, fs, mib, open, ends, ready, rw, why) in &stick_rows {
                entries.push(StickStatusEntry {
                    vol,
                    title,
                    fs,
                    mib,
                    open,
                    ends,
                    ready,
                    rw,
                    why,
                });
            }
            write_sticks_status_json_into(&mut s_buf_a, &entries);
            s_buf_a.len() as u64 ^ u64::from(s_buf_a.as_bytes()[12])
        },
        || {
            write_sticks_status_json_stream_into(
                &mut s_buf_b,
                stick_rows
                    .iter()
                    .map(
                        |&(vol, title, fs, mib, open, ends, ready, rw, why)| StickStatusEntry {
                            vol,
                            title,
                            fs,
                            mib,
                            open,
                            ends,
                            ready,
                            rw,
                            why,
                        },
                    ),
            );
            s_buf_b.len() as u64 ^ u64::from(s_buf_b.as_bytes()[12])
        },
    );

    // Bench 3: toolchain scan SHA-only stack fast parser vs heap String + legacy parser
    let scan_req =
        "{\"sha256\":\"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\"}";
    run_abab(
        "toolchain_scan_parse_stack_vs_alloc",
        20_000,
        || {
            let mut sha = String::with_capacity(64);
            let mut commit = String::new();
            let _ = parse_toolchain_scan_request_into(scan_req, &mut sha, &mut commit).expect("ok");
            let id = digest(&sha).expect("digest");
            u64::from_le_bytes([id[0], id[1], id[2], id[3], id[4], id[5], id[6], id[7]])
        },
        || {
            let parsed = parse_toolchain_scan_request_fast(scan_req).expect("ok");
            let id = parsed.pin;
            u64::from_le_bytes([id[0], id[1], id[2], id[3], id[4], id[5], id[6], id[7]])
        },
    );

    // Bench 4: prepare status JSON non-clearing append embed vs allocate + format!
    let job = PrepareJobView {
        app_key: "firefox",
        step: "waits",
        surface: 19,
    };
    let tried = ["steam", "blender", "obs"];
    let mut prep_buf = String::with_capacity(256);
    run_abab(
        "prepare_status_json_embed_append",
        20_000,
        || {
            let mut inner = String::with_capacity(128);
            write_prepare_now_prefix(&mut inner, Some(job));
            write_prepare_tried_suffix(&mut inner, tried.iter().copied());
            let wrapped = format!("{{\"prep\":{inner}}}");
            wrapped.len() as u64 ^ u64::from(wrapped.as_bytes()[20])
        },
        || {
            prep_buf.clear();
            prep_buf.push_str("{\"prep\":");
            append_prepare_status_json_into(&mut prep_buf, Some(job), tried.iter().copied());
            prep_buf.push('}');
            prep_buf.len() as u64 ^ u64::from(prep_buf.as_bytes()[20])
        },
    );

    // Bench 5: tls TcpIoErr zero-fmt label vs core::fmt::write!("{:?}")
    let mut err_a = String::with_capacity(64);
    let mut err_b = String::with_capacity(64);
    run_abab(
        "tcp_io_err_label_vs_fmt_debug",
        50_000,
        || {
            err_a.clear();
            let _ = write!(err_a, "tcp io error: {:?}", MockIoKind::TimedOut);
            let _ = write!(err_a, "|tcp io error: {:?}", MockIoKind::BrokenPipe);
            err_a.len() as u64 ^ u64::from(err_a.as_bytes()[14])
        },
        || {
            err_b.clear();
            append_tcp_io_error_into(&mut err_b, 13);
            err_b.push('|');
            append_tcp_io_error_into(&mut err_b, 9);
            err_b.len() as u64 ^ u64::from(err_b.as_bytes()[14])
        },
    );
}
