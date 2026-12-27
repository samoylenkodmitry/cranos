use std::alloc::{GlobalAlloc, Layout, System};
use std::borrow::Cow;
use std::cell::Cell;
use std::fmt;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::kernel_system_ui_vr_host_hotpath::{
    StackOrSpillWriter, WifiCountersView, append_after_minutes_into,
    append_audio_input_buffer_into, append_audio_peak_level_into,
    append_container_summary_detail_into, append_cpu_triage_into, append_disk_partition_into,
    append_gigabytes_into, append_hex_u8_lower, append_home_dir_path_into, append_i64_dec,
    append_iface_detail_into, append_iface_title_into, append_mac_lower_into,
    append_mem_triage_into, append_nvme_facts_into, append_nvme_namespace_into,
    append_open_file_detail_into, append_partition_detail_into, append_saved_as_label_into,
    append_saved_home_label_into, append_screen_dims_into, append_u64_suffix_into,
    append_volume_choice_label_into, append_vr_floor_height_cm_notice_into,
    append_vr_lifted_slots_full_into, append_vr_unsupported_eye_size_into,
    append_wifi_connected_detail_into, append_wifi_counters_line_into,
    append_wifi_scan_detail_into, format_debug_wrapped, format_file_stop_tag_stack,
    format_vr_approved_notice, format_vr_recommend_ready, u8_dec_stack, with_display_prefixed,
    with_joined_pair_str, write_vr_pair_toast_into,
};
use cranos_runtime::ui_frame_hotpath::{write_gigabytes_into, write_mac_lower_into};

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

struct CountingAlloc;

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK_ALLOCS.try_with(Cell::get).unwrap_or(false) {
            let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACK_ALLOCS.try_with(Cell::get).unwrap_or(false) {
            let _ = REALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + new_size));
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    // Pre-touch all TLS slots while tracking is disabled so lazy init is excluded.
    ALLOC_COUNT.with(|c| c.set(0));
    REALLOC_COUNT.with(|r| r.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|a| a.set(true));
    let out = f();
    TRACK_ALLOCS.with(|a| a.set(false));
    (
        out,
        ALLOC_COUNT.with(Cell::get),
        REALLOC_COUNT.with(Cell::get),
        ALLOC_BYTES.with(Cell::get),
    )
}

#[derive(Debug)]
struct SampleProtoErr {
    code: u16,
    msg: &'static str,
}

impl fmt::Display for SampleProtoErr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "err({}: {})", self.code, self.msg)
    }
}

fn assert_append_exact(expected_suffix: &str, mut f: impl FnMut(&mut String)) {
    let mut empty = String::new();
    f(&mut empty);
    assert_eq!(empty, expected_suffix, "empty-buffer mismatch");

    let mut prefixed = String::from("PREFIX|");
    f(&mut prefixed);
    assert_eq!(
        prefixed,
        format!("PREFIX|{expected_suffix}"),
        "append-must-not-clear violation"
    );
}

#[test]
fn parity_stack_or_spill_writer_and_numeric_helpers() {
    // 1. Stack fit with 0 allocations vs exact format!
    let short_err = SampleProtoErr {
        code: 42,
        msg: "unexpected EOF",
    };
    let (got_len, allocs, reallocs, bytes) = measure_allocs(|| {
        with_display_prefixed::<192, _, _>("protocol error: ", &short_err, |s| {
            assert_eq!(s, "protocol error: err(42: unexpected EOF)");
            s.len()
        })
    });
    assert!(got_len > 0);
    assert_eq!((allocs, reallocs, bytes), (0, 0, 0));

    let long_msg = "x".repeat(250);
    with_display_prefixed::<64, _, _>("accept failed: ", &long_msg, |s| {
        assert_eq!(s, format!("accept failed: {long_msg}"));
    });

    // Multi-byte UTF-8 boundary crossing across 16-byte stack cap
    let mut utf8_w = StackOrSpillWriter::<16>::new();
    utf8_w.push_str("12345678901234");
    utf8_w.push_str("🦀extra");
    assert_eq!(utf8_w.as_str(), "12345678901234🦀extra");

    let (pair_ok, a2, r2, b2) = measure_allocs(|| {
        with_joined_pair_str::<64, _>("wifi", " TCP closed", |s| {
            assert_eq!(s, "wifi TCP closed");
            true
        })
    });
    assert!(pair_ok);
    assert_eq!((a2, r2, b2), (0, 0, 0));

    assert_eq!(
        format_debug_wrapped("Focus failed (", &short_err, ")."),
        format!("Focus failed ({short_err:?}).")
    );

    // 2. Exhaustive u8_dec_stack
    let mut u8_buf = [0u8; 4];
    for v in 0u8..=u8::MAX {
        assert_eq!(u8_dec_stack(v, &mut u8_buf), v.to_string());
    }

    // 3. Exhaustive append_i64_dec and append_hex_u8_lower with append-only guard
    for v in [i64::MIN, -1000, -1, 0, 1, 9, 10, 99, 123_456, i64::MAX] {
        assert_append_exact(&v.to_string(), |out| append_i64_dec(out, v));
    }
    for b in 0u8..=u8::MAX {
        assert_append_exact(&format!("{b:02x}"), |out| append_hex_u8_lower(out, b));
    }

    let mac = [0x0A, 0x1B, 0x2C, 0x00, 0xFF, 0x9E];
    let mut mac_tmp = String::new();
    write_mac_lower_into(&mut mac_tmp, mac);
    assert_append_exact(&mac_tmp, |out| append_mac_lower_into(out, mac));

    for mib in [0u64, 512, 10_239, 10_240, 65_536] {
        let mut gb_tmp = String::new();
        write_gigabytes_into(&mut gb_tmp, mib);
        assert_append_exact(&gb_tmp, |out| append_gigabytes_into(out, mib));
    }
    assert_append_exact("128 MB", |out| append_u64_suffix_into(out, 128, " MB"));
}

#[test]
fn parity_system_ui_and_vr_host_appenders_exact() {
    assert_append_exact("After 15 minutes", |o| append_after_minutes_into(o, 15));

    let mut tag_buf = [0u8; 64];
    assert_eq!(
        format_file_stop_tag_stack(u64::MAX, 42, &mut tag_buf),
        format!("file:stop:{}:42", u64::MAX)
    );

    assert_append_exact("Firefox can change this file. /home/user/doc.txt", |o| {
        append_open_file_detail_into(o, "Firefox", "can change this file", "/home/user/doc.txt")
    });

    assert_append_exact("Disk 1, partition 2", |o| {
        append_disk_partition_into(o, true, 0, 2)
    });
    assert_append_exact("disk 3, partition 5", |o| {
        append_disk_partition_into(o, false, 2, 5)
    });

    for esp in [false, true] {
        let gb = |mib: u64| {
            let mut s = String::new();
            write_gigabytes_into(&mut s, mib);
            s
        };
        let place = "disk 2, partition 4";
        let detail = if esp {
            String::from(place)
        } else {
            format!("{place}, ntfs3")
        };
        let expected = format!("{}, {detail}", gb(32_768));
        assert_append_exact(&expected, |o| {
            append_partition_detail_into(o, 32_768, 1, 4, esp, "ntfs3")
        });
    }

    assert_append_exact("nvme1 namespace 3", |o| append_nvme_namespace_into(o, 1, 3));
    assert_append_exact(
        &format!(
            "{}, {} byte sectors, PCI {:02x}:{:02x}.{}",
            "Samsung PM9A1", 512, 0x03u8, 0x1fu8, 2u8
        ),
        |o| append_nvme_facts_into(o, "Samsung PM9A1", 512, 0x03, 0x1f, 2),
    );

    for (mem, vcpu) in [(0, 0), (512, 1), (16_384, 8)] {
        let m_str = if mem == 0 {
            String::from("Automatic memory")
        } else {
            let mut s = String::new();
            write_gigabytes_into(&mut s, u64::from(mem));
            s
        };
        let c_str = match vcpu {
            0 => String::from("automatic cores"),
            1 => String::from("1 core"),
            n => format!("{n} cores"),
        };
        let expected = format!("{m_str}, {c_str}, temporary home");
        assert_append_exact(&expected, |o| {
            append_container_summary_detail_into(o, mem, vcpu, "temporary home")
        });
    }

    assert_append_exact("/ext4_0/cranos/homes/firefox", |o| {
        append_home_dir_path_into(o, "ext4_0", "firefox")
    });
    assert_append_exact("Saved on Linux Disk 1 (ext4)", |o| {
        append_saved_home_label_into(o, "Linux Disk 1", "ext4")
    });
    assert_append_exact("Saved as Docs (read-only)", |o| {
        append_saved_as_label_into(o, "Docs", true)
    });
    assert_append_exact("Saved as Docs", |o| {
        append_saved_as_label_into(o, "Docs", false)
    });
    assert_append_exact("work (20 GB, ext4)", |o| {
        append_volume_choice_label_into(o, "work", 20_480, "ext4")
    });
    assert_append_exact("output 42 %, input 7 %", |o| {
        append_audio_peak_level_into(o, 42, 7)
    });
    assert_append_exact("12 packets, 4096 bytes", |o| {
        append_audio_input_buffer_into(o, 12, 4096)
    });

    assert_append_exact("Wireless (wlan0)", |o| {
        append_iface_title_into(o, "wireless", "wlan0")
    });
    assert_append_exact("Ethernet (eth0)", |o| {
        append_iface_title_into(o, "Ethernet", "eth0")
    });
    assert_append_exact(" (x)", |o| append_iface_title_into(o, "", "x"));
    assert_append_exact(
        "Address 192.168.1.5, router 192.168.1.1, 1000 Mbit/s, r8169, MAC 00:11:22:33:44:55",
        |o| {
            append_iface_detail_into(
                o,
                "192.168.1.5",
                "192.168.1.1",
                1000,
                "r8169",
                "00:11:22:33:44:55",
            )
        },
    );
    assert_append_exact("Channel 36, 5180 MHz, -54 dBm, WPA2", |o| {
        append_wifi_connected_detail_into(o, 36, 5180, -54, "WPA2")
    });
    assert_append_exact("Channel 6, 2.4 GHz, -65 dBm, open", |o| {
        append_wifi_scan_detail_into(o, 6, 2437, -65, "open")
    });
    assert_append_exact("Channel 149, 5 GHz, -48 dBm, WPA3", |o| {
        append_wifi_scan_detail_into(o, 149, 5745, -48, "WPA3")
    });
    assert_append_exact(
        "MAC 01:02:03:ab:cd:ef, firmware 77.2.0, sent 10, received 20, errors 1, CCMP errors 2, replays 3",
        |o| {
            append_wifi_counters_line_into(
                o,
                &WifiCountersView {
                    mac: [0x01, 0x02, 0x03, 0xAB, 0xCD, 0xEF],
                    fw_version: "77.2.0",
                    tx_packets: 10,
                    rx_packets: 20,
                    tx_errors: 1,
                    rx_ccmp_errors: 2,
                    rx_replays: 3,
                },
            )
        },
    );
    assert_append_exact("2560 x 1600", |o| append_screen_dims_into(o, 2560, 1600));
    assert_append_exact("AMD Ryzen 9, 16 threads on 8 cores, AVX2", |o| {
        append_cpu_triage_into(o, "AMD Ryzen 9", 16, 8, "AVX2")
    });
    assert_append_exact("32768 MiB, pages of 1 GiB, 20480 MiB for models", |o| {
        append_mem_triage_into(o, 32_768, true, 20_480)
    });
    assert_append_exact("16384 MiB, 8192 MiB for models", |o| {
        append_mem_triage_into(o, 16_384, false, 8_192)
    });

    // vr_host helpers + exhaustive floor-height cm parity across -1000..=1000
    let mut toast_w = StackOrSpillWriter::<192>::new();
    write_vr_pair_toast_into(&mut toast_w, "Quest 3", "123 456");
    assert_eq!(
        toast_w.as_str(),
        "CranVR pair 'Quest 3' code: 123 456 (POST /vr/pair/approve)"
    );
    assert_eq!(
        format_vr_approved_notice("Quest 3", "123 456"),
        "Approved 'Quest 3' (code 123 456)"
    );
    assert_append_exact(
        "All 3 lifted VR window slots are in use. Drop one first.",
        |o| append_vr_lifted_slots_full_into(o, 3),
    );
    for cm in -1000i16..=1000i16 {
        let expected = format!("Floor height set to {:.2} m.", f32::from(cm) / 100.0);
        let mut actual = String::new();
        append_vr_floor_height_cm_notice_into(&mut actual, cm);
        assert_eq!(actual, expected, "cm={cm}");
    }
    assert_eq!(
        format_vr_recommend_ready("90Hz HEVC", "120Hz HEVC"),
        "Recommended settings ready: 90Hz HEVC | 120Hz HEVC"
    );
    assert_append_exact(
        "unsupported eye size 4096x4096 (NVENC requires even 64..=2048 x 64..=4096)",
        |o| append_vr_unsupported_eye_size_into(o, 4096, 4096),
    );
}

#[test]
fn adversarial_fail_closed_720_probes_zero_panics() {
    let mut state = 0xCAFE_BABE_5EED_9876u64;
    let mut next_u64 = || -> u64 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    let mut scratch = String::with_capacity(256);
    let mut tag_buf = [0u8; 64];
    let mut u8_buf = [0u8; 4];

    for i in 0..720usize {
        let a = next_u64();
        let b = next_u64();

        scratch.clear();
        let _ = u8_dec_stack((a & 0xFF) as u8, &mut u8_buf);
        let _ = format_file_stop_tag_stack(a, b, &mut tag_buf);
        append_i64_dec(&mut scratch, a as i64);
        append_hex_u8_lower(&mut scratch, (b & 0xFF) as u8);
        append_vr_floor_height_cm_notice_into(&mut scratch, a as i16);
        append_vr_unsupported_eye_size_into(&mut scratch, a as u32, b as u32);
        append_nvme_facts_into(
            &mut scratch,
            if i % 2 == 0 { "" } else { "NVMe\tModel" },
            (b as usize).max(1),
            (a & 0xFF) as u8,
            ((a >> 8) & 0xFF) as u8,
            ((a >> 16) & 0xFF) as u8,
        );
        append_iface_title_into(
            &mut scratch,
            if i % 3 == 0 { "" } else { "usb-ncm" },
            "eth0",
        );

        let mut w = StackOrSpillWriter::<32>::new();
        for _ in 0..((i % 5) + 1) {
            w.push_str(if i % 2 == 0 { "🦀_123456789" } else { "abc" });
        }
        assert!(!w.as_str().is_empty());
    }
}

#[test]
fn canary_steady_state_zero_allocs_16000_ops() {
    let mut str_buf = String::with_capacity(512);
    let mut tag_buf = [0u8; 64];
    let mut u8_buf = [0u8; 4];
    let err = SampleProtoErr {
        code: 7,
        msg: "timed out",
    };
    let counters = WifiCountersView {
        mac: [0x10, 0x20, 0x30, 0x40, 0x50, 0x60],
        fw_version: "77.2.0",
        tx_packets: 1234,
        rx_packets: 5678,
        tx_errors: 0,
        rx_ccmp_errors: 0,
        rx_replays: 0,
    };

    // Warm up
    append_wifi_counters_line_into(&mut str_buf, &counters);
    str_buf.clear();

    let (checksum, allocs, reallocs, bytes) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..2_500usize {
            str_buf.clear();
            append_after_minutes_into(&mut str_buf, (i & 63) as u64);
            append_partition_detail_into(&mut str_buf, 65_536, 0, 2, false, "ext4");
            append_container_summary_detail_into(&mut str_buf, 4096, 4, "saved home");
            append_nvme_facts_into(&mut str_buf, "PM9A1", 512, 1, 0, 0);
            append_wifi_counters_line_into(&mut str_buf, &counters);
            append_vr_floor_height_cm_notice_into(&mut str_buf, ((i % 200) as i16) - 100);
            acc = acc.wrapping_add(str_buf.len() as u64);

            let tag = format_file_stop_tag_stack(i as u64, 99, &mut tag_buf);
            let ws = u8_dec_stack((i & 1) as u8, &mut u8_buf);
            acc = acc.wrapping_add((tag.len() + ws.len()) as u64);

            acc = acc.wrapping_add(with_display_prefixed::<192, _, _>(
                "protocol error: ",
                &err,
                |s| s.len() as u64,
            ));
            acc = acc.wrapping_add(with_joined_pair_str::<64, _>(
                "ethernet",
                " TCP closed",
                |s| s.len() as u64,
            ));
            let mut toast = StackOrSpillWriter::<192>::new();
            write_vr_pair_toast_into(&mut toast, "Quest 3", "445 812");
            acc = acc.wrapping_add(toast.as_str().len() as u64);
        }
        acc
    });
    assert!(checksum > 0);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "steady-state system_ui + vr_host helpers must execute with (0, 0, 0) heap allocations"
    );
}

#[test]
fn paired_release_abab_benchmarks() {
    fn bench_pair<F1, F2>(name: &str, rounds: usize, mut base_fn: F1, mut opt_fn: F2)
    where
        F1: FnMut() -> u64,
        F2: FnMut() -> u64,
    {
        let mut base_ns = [0u128; 2];
        let mut opt_ns = [0u128; 2];
        let mut base_sum = 0u64;
        let mut opt_sum = 0u64;
        let _ = black_box((base_fn(), opt_fn()));

        for leg in 0..2 {
            let t0 = Instant::now();
            let b = base_fn();
            base_ns[leg] = t0.elapsed().as_nanos();
            base_sum = base_sum.wrapping_add(b);

            let t1 = Instant::now();
            let o = opt_fn();
            opt_ns[leg] = t1.elapsed().as_nanos();
            opt_sum = opt_sum.wrapping_add(o);
        }
        assert_eq!(base_sum, opt_sum, "checksum mismatch in {name}");
        assert_ne!(opt_sum, 0, "zero checksum in {name}");
        let base_min = base_ns[0].min(base_ns[1]).max(1);
        let opt_min = opt_ns[0].min(opt_ns[1]).max(1);
        let speedup = (base_min as f64) / (opt_min as f64);
        println!(
            "[ABAB {name}] iters={rounds} base_min_ns={base_min} opt_min_ns={opt_min} speedup={speedup:.2}x checksum={opt_sum:#x}"
        );
    }

    // 1. CranVR teardown reason formatting (stack vs heap format!)
    let err = SampleProtoErr {
        code: 503,
        msg: "unexpected control frame",
    };
    let iters_tear = 80_000usize;
    bench_pair(
        "vr_teardown_reason_stack",
        iters_tear,
        || {
            let mut acc = 0u64;
            for _ in 0..iters_tear {
                let s = format!("protocol error: {}", black_box(&err));
                acc = acc.wrapping_add(s.len() as u64 + u64::from(s.as_bytes()[0]));
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for _ in 0..iters_tear {
                acc = acc.wrapping_add(with_display_prefixed::<192, _, _>(
                    "protocol error: ",
                    black_box(&err),
                    |s| s.len() as u64 + u64::from(s.as_bytes()[0]),
                ));
            }
            acc
        },
    );

    // 2. System UI storage partition detail (single pre-sized buffer vs 4-String format! cascade)
    let iters_part = 50_000usize;
    bench_pair(
        "ui_storage_partition_detail",
        iters_part,
        || {
            let mut acc = 0u64;
            for i in 0..iters_part {
                let mib = black_box(32_768 + (i as u64 & 1023));
                let mut gb = String::with_capacity(16);
                write_gigabytes_into(&mut gb, mib);
                let place = format!("disk {}, partition {}", 1, (i & 7) + 1);
                let detail = format!("{place}, ntfs3");
                let out = format!("{gb}, {detail}");
                acc = acc.wrapping_add(out.len() as u64 + u64::from(out.as_bytes()[0]));
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for i in 0..iters_part {
                let mib = black_box(32_768 + (i as u64 & 1023));
                let mut out = String::with_capacity(56);
                append_partition_detail_into(&mut out, mib, 0, (i & 7) + 1, false, "ntfs3");
                acc = acc.wrapping_add(out.len() as u64 + u64::from(out.as_bytes()[0]));
            }
            acc
        },
    );

    // 3. System UI Wi-Fi telemetry counters line (single pass vs write_mac + format!)
    let counters = WifiCountersView {
        mac: [0x14, 0xAB, 0xC5, 0x77, 0x09, 0xE2],
        fw_version: "77.2.0-ax200",
        tx_packets: 987_654,
        rx_packets: 1_234_567,
        tx_errors: 2,
        rx_ccmp_errors: 1,
        rx_replays: 0,
    };
    let iters_wifi = 40_000usize;
    bench_pair(
        "ui_wifi_counters_line",
        iters_wifi,
        || {
            let mut acc = 0u64;
            for _ in 0..iters_wifi {
                let c = black_box(&counters);
                let mut mac_str = String::with_capacity(17);
                write_mac_lower_into(&mut mac_str, c.mac);
                let s = format!(
                    "MAC {mac_str}, firmware {}, sent {}, received {}, errors {}, CCMP errors {}, replays {}",
                    c.fw_version,
                    c.tx_packets,
                    c.rx_packets,
                    c.tx_errors,
                    c.rx_ccmp_errors,
                    c.rx_replays
                );
                acc = acc.wrapping_add(s.len() as u64 + u64::from(s.as_bytes()[0]));
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for _ in 0..iters_wifi {
                let c = black_box(&counters);
                let mut s = String::with_capacity(108 + c.fw_version.len());
                append_wifi_counters_line_into(&mut s, c);
                acc = acc.wrapping_add(s.len() as u64 + u64::from(s.as_bytes()[0]));
            }
            acc
        },
    );

    // 4. System UI container row detail (`Cow::Borrowed` + single pass vs 4-String cascade)
    let iters_cont = 50_000usize;
    bench_pair(
        "ui_container_summary_detail",
        iters_cont,
        || {
            let mut acc = 0u64;
            for i in 0..iters_cont {
                let mem = black_box(2048u32 + ((i as u32 & 3) * 1024));
                let vcpus = black_box(4u32);
                let mut memory = String::with_capacity(16);
                write_gigabytes_into(&mut memory, u64::from(mem));
                let cores = format!("{vcpus} cores");
                let home = String::from("saved home");
                let out = format!("{memory}, {cores}, {home}");
                acc = acc.wrapping_add(out.len() as u64 + u64::from(out.as_bytes()[0]));
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for i in 0..iters_cont {
                let mem = black_box(2048u32 + ((i as u32 & 3) * 1024));
                let vcpus = black_box(4u32);
                let home: Cow<'_, str> = Cow::Borrowed("saved home");
                let mut out = String::with_capacity(48 + home.len());
                append_container_summary_detail_into(&mut out, mem, vcpus, &home);
                acc = acc.wrapping_add(out.len() as u64 + u64::from(out.as_bytes()[0]));
            }
            acc
        },
    );

    // 5. CranVR floor height cm notice (integer dec vs float `{:.2}`)
    let iters_floor = 80_000usize;
    bench_pair(
        "vr_floor_cm_notice",
        iters_floor,
        || {
            let mut acc = 0u64;
            for i in 0..iters_floor {
                let cm = black_box(((i % 200) as i16) - 50);
                let s = format!("Floor height set to {:.2} m.", f32::from(cm) / 100.0);
                acc = acc.wrapping_add(s.len() as u64 + u64::from(s.as_bytes()[0]));
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for i in 0..iters_floor {
                let cm = black_box(((i % 200) as i16) - 50);
                let mut s = String::with_capacity(28);
                append_vr_floor_height_cm_notice_into(&mut s, cm);
                acc = acc.wrapping_add(s.len() as u64 + u64::from(s.as_bytes()[0]));
            }
            acc
        },
    );

    // 6. Open-file stop control tag (stack `[u8; 64]` vs heap `format!`)
    let iters_tag = 80_000usize;
    let mut tag_buf = [0u8; 64];
    bench_pair(
        "ui_file_stop_tag_stack",
        iters_tag,
        || {
            let mut acc = 0u64;
            for i in 0..iters_tag {
                let s = format!("file:stop:{}:{}", black_box(i as u64), black_box(17u64));
                acc = acc.wrapping_add(s.len() as u64 + u64::from(s.as_bytes()[10]));
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for i in 0..iters_tag {
                let s =
                    format_file_stop_tag_stack(black_box(i as u64), black_box(17u64), &mut tag_buf);
                acc = acc.wrapping_add(s.len() as u64 + u64::from(s.as_bytes()[10]));
            }
            acc
        },
    );
}
