use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::kernel_apps_bridge_hotpath::{
    StickStatusEntry, select_default_kiwix_archive, set_rgbx_alpha_opaque_in_place,
    swizzle_bgrx_to_rgba_in_place, write_capture_filename_into, write_crandesk_detail_into,
    write_crandesk_host_port_into, write_crandesk_hud_line_into, write_crandesk_lan_subtitle_into,
    write_crandesk_peer_label_into, write_json_error_joined_loose_into,
    write_json_error_strict_into, write_kiwix_open_status_into, write_kiwix_search_status_into,
    write_link_open_error_into, write_link_page_rel_into, write_lowercase_ext_into,
    write_ntp_endpoint_into, write_ntp_host_into, write_search_indexed_status_into,
    write_sticks_status_json_into, write_string_map_json_into, write_web_fetch_json_into,
};
use cranos_runtime::openai_sse::{push_json_escape_loose, push_json_escape_strict};

struct CountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING.try_with(|c| {
            if c.get() {
                let _ = THREAD_ALLOCS.try_with(|n| n.set(n.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = COUNTING.try_with(|c| {
            if c.get() {
                let _ = THREAD_ALLOCS.try_with(|n| n.set(n.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

fn count_thread_allocs<R>(f: impl FnOnce() -> R) -> (usize, R) {
    THREAD_ALLOCS.with(|n| n.set(0));
    COUNTING.with(|c| c.set(true));
    let res = f();
    COUNTING.with(|c| c.set(false));
    let count = THREAD_ALLOCS.with(|n| n.get());
    (count, res)
}

fn ref_json_escape_strict(s: &str) -> String {
    let mut out = String::new();
    push_json_escape_strict(&mut out, s);
    out
}

fn ref_json_escape_loose(s: &str) -> String {
    let mut out = String::new();
    push_json_escape_loose(&mut out, s);
    out
}

fn ref_swizzle_bgrx(pixels: &mut [u8]) {
    let mut i = 0usize;
    while i + 4 <= pixels.len() {
        pixels.swap(i, i + 2);
        pixels[i + 3] = 0xFF;
        i += 4;
    }
}

fn ref_rgbx_alpha(pixels: &mut [u8]) {
    let mut i = 0usize;
    while i + 4 <= pixels.len() {
        pixels[i + 3] = 0xFF;
        i += 4;
    }
}

fn ref_string_map_json(entries: &BTreeMap<String, String>) -> String {
    let pairs: Vec<String> = entries
        .iter()
        .map(|(k, v)| {
            format!(
                "\"{}\":\"{}\"",
                ref_json_escape_strict(k),
                ref_json_escape_strict(v)
            )
        })
        .collect();
    format!("{{{}}}", pairs.join(","))
}

fn ref_capture_filename(prefix: &str, ext: &str, dt: Option<(i32, u8, u8, u8, u8, u8)>) -> String {
    if let Some((year, month, day, hour, minute, second)) = dt {
        format!("{prefix} {year:04}-{month:02}-{day:02} at {hour:02}.{minute:02}.{second:02}.{ext}")
    } else {
        format!("{prefix}.{ext}")
    }
}

fn ref_crandesk_hud(host_name: &str, fw: u32, fh: u32, fps: u32, rtt_us: Option<u32>) -> String {
    let rtt_text = match rtt_us {
        Some(us) => format!("{:.1} ms", us as f32 / 1000.0),
        None => String::from("-- ms"),
    };
    format!("{host_name}  •  {fw}x{fh}  •  {fps} fps  •  RTT {rtt_text}  •  Tiles")
}

fn ref_sticks_status_json(entries: &[StickStatusEntry<'_>]) -> String {
    let rows: Vec<String> = entries
        .iter()
        .map(|e| {
            let fs = match e.fs {
                Some(s) => format!("\"{}\"", ref_json_escape_strict(s)),
                None => String::from("null"),
            };
            let mib = match e.mib {
                Some(v) => format!("{v}"),
                None => String::from("null"),
            };
            let why = match e.why {
                Some(s) => format!("\"{}\"", ref_json_escape_strict(s)),
                None => String::from("null"),
            };
            format!(
                "{{\"vol\":\"{}\",\"title\":\"{}\",\"fs\":{fs},\"mib\":{mib},\"open\":{},\"ends\":{},\"ready\":{},\"rw\":{},\"why\":{why}}}",
                ref_json_escape_strict(e.vol),
                ref_json_escape_strict(e.title),
                e.open,
                e.ends,
                e.ready,
                e.rw,
            )
        })
        .collect();
    format!("{{\"sticks\":[{}]}}", rows.join(","))
}

fn ref_select_kiwix_archive<'a>(list: &'a [&'a str]) -> String {
    list.iter()
        .find(|z| z.to_ascii_lowercase().contains("wikipedia_en_all"))
        .or_else(|| list.first())
        .map(|z| String::from(*z))
        .unwrap_or_else(|| String::from("all"))
}

#[test]
fn parity_zero_alloc_and_500_adversarial_probes() {
    // Canary: verify CountingAlloc genuinely detects heap allocations on this thread.
    let (canary_allocs, canary_s) = count_thread_allocs(|| {
        let mut v = Vec::with_capacity(64);
        v.push(42u8);
        format!("canary-{}", v.len())
    });
    assert!(canary_allocs >= 2 && canary_s == "canary-1");

    let mut out = String::with_capacity(4096);

    // 1. Pixel swizzle parity across unaligned and aligned lengths.
    for len in [
        0usize, 1, 2, 3, 4, 7, 15, 16, 17, 19, 31, 32, 35, 63, 64, 65, 260,
    ] {
        let seed: Vec<u8> = (0..len).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
        let mut a = seed.clone();
        let mut b = seed.clone();
        ref_swizzle_bgrx(&mut a);
        swizzle_bgrx_to_rgba_in_place(&mut b);
        assert_eq!(a, b, "BGRX swizzle parity failed at len={len}");

        let mut c = seed.clone();
        let mut d = seed;
        ref_rgbx_alpha(&mut c);
        set_rgbx_alpha_opaque_in_place(&mut d);
        assert_eq!(c, d, "RGBX alpha parity failed at len={len}");
    }

    // 2. Preferences JSON & capture filename & ext parity.
    let mut prefs = BTreeMap::new();
    prefs.insert(String::from("theme"), String::from("dark"));
    prefs.insert(
        String::from("save\"dir\\path"),
        String::from("/esp/shots\nline2\t\x08\x0c\x01"),
    );
    prefs.insert(String::from("unicode"), String::from("日本語😀"));
    write_string_map_json_into(&mut out, &prefs);
    assert_eq!(out, ref_string_map_json(&prefs));

    for dt in [
        None,
        Some((2026, 12, 26, 9, 5, 3)),
        Some((0, 1, 1, 0, 0, 0)),
        Some((-5, 11, 30, 23, 59, 59)),
        Some((12345, 2, 28, 14, 7, 42)),
    ] {
        write_capture_filename_into(&mut out, "CranOS", "png", dt);
        assert_eq!(out, ref_capture_filename("CranOS", "png", dt));
    }
    for (fname, fb, expected) in [
        ("shot.PNG", "png", "png"),
        ("archive.tar.ZST", "png", "zst"),
        ("noext", "png", "png"),
        ("trailing.", "png", ""),
        ("clip.Mp4", "png", "mp4"),
    ] {
        write_lowercase_ext_into(&mut out, fname, fb);
        assert_eq!(out, expected);
    }

    // 3. CranDesk viewer & lobby formatters parity.
    write_crandesk_detail_into(&mut out, "MacBook Pro", [192, 168, 1, 42], 9970);
    assert_eq!(out, "MacBook Pro  (192.168.1.42:9970)");

    write_crandesk_host_port_into(&mut out, "10.0.2.15", 9970);
    assert_eq!(out, "10.0.2.15:9970");

    for rtt in [
        None,
        Some(0),
        Some(49),
        Some(50),
        Some(150),
        Some(250),
        Some(12_349),
        Some(12_350),
        Some(999_999),
    ] {
        write_crandesk_hud_line_into(&mut out, "Workstation", 2560, 1440, 60, rtt);
        assert_eq!(out, ref_crandesk_hud("Workstation", 2560, 1440, 60, rtt));
    }

    write_crandesk_peer_label_into(&mut out, "LAN", "Pixel 9", [10, 0, 0, 99], 9970);
    assert_eq!(out, "[LAN]  Pixel 9  (10.0.0.99:9970)");

    write_crandesk_lan_subtitle_into(&mut out, "192.168.1.10", 9970, 17);
    assert_eq!(out, "Direct LAN  •  192.168.1.10:9970  •  17 queries");

    // 4. NetTasks & ToolsLook JSON / NTP / status / archive selector parity.
    write_json_error_strict_into(&mut out, "bad \"host\"\nline2\x03");
    assert_eq!(
        out,
        format!(
            "{{\"ok\":false,\"error\":\"{}\"}}\n",
            ref_json_escape_strict("bad \"host\"\nline2\x03")
        )
    );

    let errs = vec![
        String::from("aur: timeout\n"),
        String::from("pacman: \"404\""),
    ];
    write_json_error_joined_loose_into(&mut out, &errs);
    assert_eq!(
        out,
        format!(
            "{{\"ok\":false,\"error\":\"{}\"}}\n",
            ref_json_escape_loose(&errs.join("; "))
        )
    );

    write_web_fetch_json_into(
        &mut out,
        200,
        "https://example.org/a?x=1&y=\"2\"",
        "# Title\nBody with \\backslash\\ and \"quotes\"\t\x07",
    );
    assert_eq!(
        out,
        format!(
            "{{\"ok\":true,\"status\":200,\"url\":\"{}\",\"content\":\"{}\"}}\n",
            ref_json_escape_strict("https://example.org/a?x=1&y=\"2\""),
            ref_json_escape_strict("# Title\nBody with \\backslash\\ and \"quotes\"\t\x07"),
        )
    );

    write_ntp_endpoint_into(&mut out, [162, 159, 200, 1], 123, 123);
    assert_eq!(out, "162.159.200.1");
    write_ntp_endpoint_into(&mut out, [162, 159, 200, 1], 1123, 123);
    assert_eq!(out, "162.159.200.1:1123");
    write_ntp_host_into(&mut out, "time.cloudflare.com", 123, 123);
    assert_eq!(out, "time.cloudflare.com");
    write_ntp_host_into(&mut out, "time.cloudflare.com", 1123, 123);
    assert_eq!(out, "time.cloudflare.com:1123");

    write_kiwix_search_status_into(&mut out, 1, 1450, "wiki.zim");
    assert_eq!(out, "1 match in 1.4 ms (wiki.zim)");
    write_kiwix_search_status_into(&mut out, 15, 25_900, "all");
    assert_eq!(out, "15 matches in 25.9 ms (all)");

    write_kiwix_open_status_into(&mut out, false, 3210, 6000);
    assert_eq!(out, "Loaded in 3.2 ms (6000 chars)");
    write_kiwix_open_status_into(&mut out, true, 900, 412);
    assert_eq!(out, "Back in 0.9 ms (412 chars)");

    write_search_indexed_status_into(&mut out, 1234, "/ram/src", 48);
    assert_eq!(out, "Indexed 1234 files of /ram/src in 48 ms");

    let archs = [
        "archwiki_en_2025.zim",
        "WIKIPEDIA_EN_ALL_maxi_2026.zim",
        "mdn_docs.zim",
    ];
    assert_eq!(
        select_default_kiwix_archive(archs.iter().copied()),
        ref_select_kiwix_archive(&archs)
    );
    let no_wiki = ["archwiki.zim", "mdn.zim"];
    assert_eq!(
        select_default_kiwix_archive(no_wiki.iter().copied()),
        ref_select_kiwix_archive(&no_wiki)
    );
    let empty_archs: [&str; 0] = [];
    assert_eq!(
        select_default_kiwix_archive(empty_archs.iter().copied()),
        ref_select_kiwix_archive(&empty_archs)
    );

    // 5. USB sticks JSON & links helpers parity.
    let stick_entries = [
        StickStatusEntry {
            vol: "usb1",
            title: "Backup \"Drive\" \\ 1",
            fs: Some("ext4"),
            mib: Some(61_057),
            open: true,
            ends: false,
            ready: true,
            rw: false,
            why: None,
        },
        StickStatusEntry {
            vol: "usb2",
            title: "FAT32 Stick",
            fs: None,
            mib: None,
            open: false,
            ends: true,
            ready: false,
            rw: false,
            why: Some("The stick is closed."),
        },
    ];
    write_sticks_status_json_into(&mut out, &stick_entries);
    assert_eq!(out, ref_sticks_status_json(&stick_entries));

    write_link_page_rel_into(&mut out, 42);
    assert_eq!(out, "open/link-42.html");
    write_link_open_error_into(&mut out, "Firefox", "it is not installed");
    assert_eq!(out, "Firefox did not open the address: it is not installed");

    // 6. 550 adversarial/corner-case probes (malformed UTF-8/controls, injections, huge strings).
    let mut rng = 0x517C_C1B7_2722_0A95u64;
    let mut probe = String::with_capacity(256);
    let mut probes_done = 0usize;
    let mut pix_probe = [0u8; 71];
    for round in 0..550usize {
        probe.clear();
        if round % 4 == 0 {
            probe.push_str("\x00\x01\x08\x0c\x1f\"\\<script>\r\n\t日本語😀");
        } else if round % 4 == 1 {
            probe.push_str("prefix.WIKIPEDIA_EN_ALL.");
            for _ in 0..(round % 24) {
                probe.push('X');
            }
        } else {
            for _ in 0..(round % 96) {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                probe.push((rng % 128) as u8 as char);
            }
        }
        write_json_error_strict_into(&mut out, &probe);
        assert!(out.starts_with("{\"ok\":false,\"error\":\"") && out.ends_with("\"}\n"));
        assert!(!out[..out.len() - 1].bytes().any(|b| b < 0x20));

        write_web_fetch_json_into(&mut out, (round % 600) as u16, &probe, &probe);
        assert!(out.starts_with("{\"ok\":true,\"status\":") && out.ends_with("\"}\n"));
        assert!(!out[..out.len() - 1].bytes().any(|b| b < 0x20));

        write_lowercase_ext_into(&mut out, &probe, "png");
        write_crandesk_peer_label_into(
            &mut out,
            "WAN",
            &probe,
            [(round & 0xFF) as u8, 1, 2, 3],
            (round % 65535) as u16,
        );
        let one = [StickStatusEntry {
            vol: "usb9",
            title: &probe,
            fs: Some("exfat"),
            mib: Some(round as u64),
            open: round % 2 == 0,
            ends: false,
            ready: round % 3 == 0,
            rw: false,
            why: Some(&probe),
        }];
        write_sticks_status_json_into(&mut out, &one);
        assert!(!out.bytes().any(|b| b < 0x20));

        let slice_len = round % pix_probe.len();
        swizzle_bgrx_to_rgba_in_place(&mut pix_probe[..slice_len]);
        set_rgbx_alpha_opaque_in_place(&mut pix_probe[..slice_len]);
        probes_done += 1;
    }
    assert!(probes_done >= 550);

    // 7. Strict (0, 0, 0) zero-allocation proof over 10,000 steady-state operations!
    let mut buf = String::with_capacity(8192);
    let mut swiz_buf = vec![0x22u8; 4096];

    let (allocs_crandesk_links, acc1) = count_thread_allocs(|| {
        let mut acc = 0usize;
        for i in 0..10_000u64 {
            write_crandesk_detail_into(&mut buf, "Mac Studio", [192, 168, 1, 5], 9970);
            acc += buf.len();
            write_crandesk_hud_line_into(&mut buf, "Mac Studio", 1920, 1080, 60, Some(1450));
            acc += buf.len();
            write_crandesk_peer_label_into(&mut buf, "LAN", "Android", [10, 0, 0, 7], 9970);
            acc += buf.len();
            write_crandesk_lan_subtitle_into(&mut buf, "192.168.1.9", 9970, i);
            acc += buf.len();
            write_link_page_rel_into(&mut buf, i);
            acc += buf.len();
            write_link_open_error_into(&mut buf, "Firefox", "timed out");
            acc += buf.len();
        }
        acc
    });

    let (allocs_net_tools, acc2) = count_thread_allocs(|| {
        let mut acc = 0usize;
        for i in 0..10_000u64 {
            write_json_error_strict_into(&mut buf, "DNS timeout");
            acc += buf.len();
            write_json_error_joined_loose_into(&mut buf, &errs);
            acc += buf.len();
            write_web_fetch_json_into(&mut buf, 200, "https://example.org", "hello\nworld");
            acc += buf.len();
            write_ntp_endpoint_into(&mut buf, [162, 159, 200, 1], 123, 123);
            acc += buf.len();
            write_kiwix_search_status_into(&mut buf, 12, i, "wikipedia.zim");
            acc += buf.len();
            write_kiwix_open_status_into(&mut buf, (i & 1) == 0, 1250, 6000);
            acc += buf.len();
            write_search_indexed_status_into(&mut buf, 4000, "/ram", 82);
            acc += buf.len();
            acc += select_default_kiwix_archive(archs.iter().copied()).len();
        }
        acc
    });

    let (allocs_services_sticks, acc3) = count_thread_allocs(|| {
        let mut acc = 0usize;
        for i in 0..10_000usize {
            let chunk = &mut swiz_buf[(i & 31) * 64..(i & 31) * 64 + 64];
            swizzle_bgrx_to_rgba_in_place(chunk);
            set_rgbx_alpha_opaque_in_place(chunk);
            acc += usize::from(chunk[3]);
            write_string_map_json_into(&mut buf, &prefs);
            acc += buf.len();
            write_capture_filename_into(&mut buf, "CranOS", "png", Some((2026, 12, 26, 12, 0, 1)));
            acc += buf.len();
            write_lowercase_ext_into(&mut buf, "clip.PNG", "png");
            acc += buf.len();
            write_sticks_status_json_into(&mut buf, &stick_entries);
            acc += buf.len();
        }
        acc
    });

    assert_eq!(
        (
            allocs_crandesk_links,
            allocs_net_tools,
            allocs_services_sticks
        ),
        (0, 0, 0),
        "10,000 steady-state kernel-bridge ops must perform (0, 0, 0) allocations"
    );
    assert!(acc1 > 0 && acc2 > 0 && acc3 > 0);
}

#[test]
fn bench_kernel_apps_bridge_hotpaths_abab() {
    let scale = if cfg!(debug_assertions) {
        1usize
    } else {
        20usize
    };

    // Fixtures across all 6 domains.
    let peers = [
        ("LAN", "MacBook Pro", [192, 168, 1, 12], 9970u16),
        ("LAN", "Linux Box", [192, 168, 1, 18], 9970),
        ("USB", "Pixel 9", [192, 168, 1, 27], 9970),
        ("WAN", "Studio Rig", [100, 64, 0, 5], 9970),
        ("LAN", "Mini Server", [192, 168, 1, 44], 9970),
        ("LAN", "Workstation", [192, 168, 1, 51], 9970),
        ("LAN", "Tablet", [192, 168, 1, 63], 9970),
        ("WAN", "Build Node", [100, 64, 0, 9], 9970),
    ];

    let mut md_16k = String::with_capacity(16_384);
    for i in 0..240 {
        md_16k.push_str(&format!(
            "Paragraph {i}: CranOS bare-metal \"markdown\" line with \\path\\ and\ttabs.\n"
        ));
    }
    let errs = vec![
        String::from("aur: timeout"),
        String::from("pacman: mirror 503"),
    ];

    let kiwix_catalog: Vec<String> = (0..32)
        .map(|i| {
            if i == 25 {
                String::from("WIKIPEDIA_EN_ALL_maxi_2026-01.zim")
            } else {
                format!("docs_bundle_{i:02}_en_2026.zim")
            }
        })
        .collect();
    let kiwix_refs: Vec<&str> = kiwix_catalog.iter().map(String::as_str).collect();

    let mut prefs = BTreeMap::new();
    for i in 0..24 {
        prefs.insert(
            format!("pref.key.{i:02}"),
            format!("value_{i:02}_\"quoted\"_path\\dir"),
        );
    }
    let swiz_seed: Vec<u8> = (0..65_536).map(|i| (i & 0xFF) as u8).collect();

    let stick_entries = [
        StickStatusEntry {
            vol: "usb1",
            title: "Backup Drive",
            fs: Some("ext4"),
            mib: Some(61_057),
            open: true,
            ends: false,
            ready: true,
            rw: false,
            why: None,
        },
        StickStatusEntry {
            vol: "usb2",
            title: "Photos \"RAW\"",
            fs: Some("exfat"),
            mib: Some(122_114),
            open: true,
            ends: false,
            ready: true,
            rw: false,
            why: None,
        },
        StickStatusEntry {
            vol: "usb3",
            title: "Installer ISO",
            fs: Some("fat32"),
            mib: Some(15_360),
            open: false,
            ends: false,
            ready: false,
            rw: false,
            why: Some("The stick is closed."),
        },
        StickStatusEntry {
            vol: "usb4",
            title: "Audio Archive",
            fs: Some("ntfs"),
            mib: Some(244_228),
            open: false,
            ends: true,
            ready: false,
            rw: false,
            why: Some("The stick is being ejected."),
        },
        StickStatusEntry {
            vol: "usb5",
            title: "Docs",
            fs: Some("ext4"),
            mib: Some(8192),
            open: false,
            ends: false,
            ready: false,
            rw: false,
            why: Some("The stick is closed."),
        },
        StickStatusEntry {
            vol: "usb6",
            title: "Projects",
            fs: Some("ext4"),
            mib: Some(32_768),
            open: true,
            ends: false,
            ready: true,
            rw: true,
            why: None,
        },
        StickStatusEntry {
            vol: "usb7",
            title: "Recovery",
            fs: Some("fat32"),
            mib: Some(4096),
            open: false,
            ends: false,
            ready: false,
            rw: false,
            why: None,
        },
        StickStatusEntry {
            vol: "usb8",
            title: "Scratch",
            fs: None,
            mib: None,
            open: false,
            ends: false,
            ready: false,
            rw: false,
            why: Some("CranOS cannot read this volume."),
        },
    ];

    fn abab<F1, F2>(name: &str, iters: usize, base: F1, opt: F2)
    where
        F1: Fn(usize) -> (f64, usize),
        F2: Fn(usize) -> (f64, usize),
    {
        let (a1, alloc_a) = base(iters);
        let (b1, alloc_b) = opt(iters);
        let (a2, _) = base(iters);
        let (b2, _) = opt(iters);
        let a_avg = 0.5 * (a1 + a2);
        let b_avg = 0.5 * (b1 + b2);
        let speedup = a_avg / b_avg.max(1e-9);
        println!(
            "{name}: baseline={a_avg:.3} us ({alloc_a} allocs) [A1={a1:.3}, A2={a2:.3}] -> opt={b_avg:.3} us ({alloc_b} allocs) [B1={b1:.3}, B2={b2:.3}] => {speedup:.2}x"
        );
        assert_eq!(alloc_b, 0, "{name} optimized path must perform 0 allocs");
    }

    // 1. CranDesk HUD + detail + 8 peer cards + LAN subtitle.
    abab(
        "crandesk_hud_and_8_peers",
        250 * scale,
        |iters| {
            let mut allocs = 0;
            let t0 = Instant::now();
            let mut acc = 0usize;
            for i in 0..iters {
                let body = || {
                    let mut n = 0usize;
                    n +=
                        format!("{}  ({}.{}.{}.{}:{})", "MacBook Pro", 192, 168, 1, 12, 9970).len();
                    n += ref_crandesk_hud("MacBook Pro", 2560, 1440, 60, Some(2350)).len();
                    n += format!(
                        "Direct LAN  •  {}:{}  •  {} queries",
                        "192.168.1.9", 9970, 42
                    )
                    .len();
                    for &(badge, name, ip, port) in &peers {
                        n += format!(
                            "[{badge}]  {name}  ({}.{}.{}.{}:{port})",
                            ip[0], ip[1], ip[2], ip[3]
                        )
                        .len();
                    }
                    n
                };
                let (a, n) = if i == 0 {
                    count_thread_allocs(body)
                } else {
                    (0, body())
                };
                if i == 0 {
                    allocs = a;
                }
                acc = acc.wrapping_add(black_box(n));
            }
            black_box(acc);
            (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs)
        },
        |iters| {
            let mut buf = String::with_capacity(256);
            let mut allocs = 0;
            let t0 = Instant::now();
            let mut acc = 0usize;
            for i in 0..iters {
                let mut body = || {
                    let mut n = 0usize;
                    write_crandesk_detail_into(&mut buf, "MacBook Pro", [192, 168, 1, 12], 9970);
                    n += buf.len();
                    write_crandesk_hud_line_into(
                        &mut buf,
                        "MacBook Pro",
                        2560,
                        1440,
                        60,
                        Some(2350),
                    );
                    n += buf.len();
                    write_crandesk_lan_subtitle_into(&mut buf, "192.168.1.9", 9970, 42);
                    n += buf.len();
                    for &(badge, name, ip, port) in &peers {
                        write_crandesk_peer_label_into(&mut buf, badge, name, ip, port);
                        n += buf.len();
                    }
                    n
                };
                let (a, n) = if i == 0 {
                    count_thread_allocs(body)
                } else {
                    (0, body())
                };
                if i == 0 {
                    allocs = a;
                }
                acc = acc.wrapping_add(black_box(n));
            }
            black_box(acc);
            (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs)
        },
    );

    // 2. NetTasks 16 KiB WebFetch JSON + joined error + NTP endpoints.
    abab(
        "net_tasks_16k_webfetch_and_ntp",
        40 * scale,
        |iters| {
            let mut allocs = 0;
            let t0 = Instant::now();
            let mut acc = 0usize;
            for i in 0..iters {
                let body = || {
                    let s1 = format!(
                        "{{\"ok\":true,\"status\":{},\"url\":\"{}\",\"content\":\"{}\"}}\n",
                        200,
                        ref_json_escape_strict("https://example.org/docs/guide"),
                        ref_json_escape_strict(&md_16k),
                    );
                    let msg = errs.join("; ");
                    let s2 = format!(
                        "{{\"ok\":false,\"error\":\"{}\"}}\n",
                        ref_json_escape_loose(&msg)
                    );
                    let s3 = format!("{}.{}.{}.{}:{}", 162, 159, 200, 1, 1123);
                    s1.len() + s2.len() + s3.len()
                };
                let (a, n) = if i == 0 {
                    count_thread_allocs(body)
                } else {
                    (0, body())
                };
                if i == 0 {
                    allocs = a;
                }
                acc = acc.wrapping_add(black_box(n));
            }
            black_box(acc);
            (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs)
        },
        |iters| {
            let mut out = String::with_capacity(md_16k.len() + 2048);
            let mut allocs = 0;
            let t0 = Instant::now();
            let mut acc = 0usize;
            for i in 0..iters {
                let mut body = || {
                    write_web_fetch_json_into(
                        &mut out,
                        200,
                        "https://example.org/docs/guide",
                        &md_16k,
                    );
                    let l1 = out.len();
                    write_json_error_joined_loose_into(&mut out, &errs);
                    let l2 = out.len();
                    write_ntp_endpoint_into(&mut out, [162, 159, 200, 1], 1123, 123);
                    l1 + l2 + out.len()
                };
                let (a, n) = if i == 0 {
                    count_thread_allocs(body)
                } else {
                    (0, body())
                };
                if i == 0 {
                    allocs = a;
                }
                acc = acc.wrapping_add(black_box(n));
            }
            black_box(acc);
            (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs)
        },
    );

    // 3. ToolsLook Kiwix 32-archive selection + search/open/index status lines.
    abab(
        "tools_look_kiwix_32arch_status",
        250 * scale,
        |iters| {
            let mut allocs = 0;
            let t0 = Instant::now();
            let mut acc = 0usize;
            for i in 0..iters {
                let body = || {
                    let sel = ref_select_kiwix_archive(&kiwix_refs);
                    let s1 = format!(
                        "{} matches in {}.{} ms ({})",
                        15,
                        1450 / 1000,
                        (1450 % 1000) / 100,
                        sel
                    );
                    let s2 = format!(
                        "Loaded in {}.{} ms ({} chars)",
                        3210 / 1000,
                        (3210 % 1000) / 100,
                        6000
                    );
                    let s3 = format!("Indexed {} files of {} in {} ms", 4000, "/ram", 82);
                    sel.len() + s1.len() + s2.len() + s3.len()
                };
                let (a, n) = if i == 0 {
                    count_thread_allocs(body)
                } else {
                    (0, body())
                };
                if i == 0 {
                    allocs = a;
                }
                acc = acc.wrapping_add(black_box(n));
            }
            black_box(acc);
            (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs)
        },
        |iters| {
            let mut buf = String::with_capacity(256);
            let mut allocs = 0;
            let t0 = Instant::now();
            let mut acc = 0usize;
            for i in 0..iters {
                let mut body = || {
                    let sel = select_default_kiwix_archive(kiwix_refs.iter().copied());
                    write_kiwix_search_status_into(&mut buf, 15, 1450, sel);
                    let l1 = buf.len();
                    write_kiwix_open_status_into(&mut buf, false, 3210, 6000);
                    let l2 = buf.len();
                    write_search_indexed_status_into(&mut buf, 4000, "/ram", 82);
                    sel.len() + l1 + l2 + buf.len()
                };
                let (a, n) = if i == 0 {
                    count_thread_allocs(body)
                } else {
                    (0, body())
                };
                if i == 0 {
                    allocs = a;
                }
                acc = acc.wrapping_add(black_box(n));
            }
            black_box(acc);
            (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs)
        },
    );

    // 4. Services Host: 64 KiB BGRX->RGBA swizzle + 24-key prefs JSON + capture filename.
    abab(
        "services_host_swizzle_and_prefs",
        40 * scale,
        |iters| {
            let mut pix = swiz_seed.clone();
            let mut allocs = 0;
            let t0 = Instant::now();
            let mut acc = 0usize;
            for i in 0..iters {
                let mut body = || {
                    ref_swizzle_bgrx(&mut pix);
                    let j = ref_string_map_json(&prefs);
                    let f = ref_capture_filename("CranOS", "png", Some((2026, 12, 26, 12, 34, 56)));
                    usize::from(pix[0]) + j.len() + f.len()
                };
                let (a, n) = if i == 0 {
                    count_thread_allocs(body)
                } else {
                    (0, body())
                };
                if i == 0 {
                    allocs = a;
                }
                acc = acc.wrapping_add(black_box(n));
            }
            black_box(acc);
            (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs)
        },
        |iters| {
            let mut pix = swiz_seed.clone();
            let mut buf = String::with_capacity(2048);
            let mut allocs = 0;
            let t0 = Instant::now();
            let mut acc = 0usize;
            for i in 0..iters {
                let mut body = || {
                    swizzle_bgrx_to_rgba_in_place(&mut pix);
                    write_string_map_json_into(&mut buf, &prefs);
                    let l1 = buf.len();
                    write_capture_filename_into(
                        &mut buf,
                        "CranOS",
                        "png",
                        Some((2026, 12, 26, 12, 34, 56)),
                    );
                    usize::from(pix[0]) + l1 + buf.len()
                };
                let (a, n) = if i == 0 {
                    count_thread_allocs(body)
                } else {
                    (0, body())
                };
                if i == 0 {
                    allocs = a;
                }
                acc = acc.wrapping_add(black_box(n));
            }
            black_box(acc);
            (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs)
        },
    );

    // 5. USB Sticks 8-volume status JSON.
    abab(
        "sticks_8_volumes_status_json",
        250 * scale,
        |iters| {
            let mut allocs = 0;
            let t0 = Instant::now();
            let mut acc = 0usize;
            for i in 0..iters {
                let body = || ref_sticks_status_json(&stick_entries).len();
                let (a, n) = if i == 0 {
                    count_thread_allocs(body)
                } else {
                    (0, body())
                };
                if i == 0 {
                    allocs = a;
                }
                acc = acc.wrapping_add(black_box(n));
            }
            black_box(acc);
            (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs)
        },
        |iters| {
            let mut out = String::with_capacity(2048);
            let mut allocs = 0;
            let t0 = Instant::now();
            let mut acc = 0usize;
            for i in 0..iters {
                let mut body = || {
                    write_sticks_status_json_into(&mut out, &stick_entries);
                    out.len()
                };
                let (a, n) = if i == 0 {
                    count_thread_allocs(body)
                } else {
                    (0, body())
                };
                if i == 0 {
                    allocs = a;
                }
                acc = acc.wrapping_add(black_box(n));
            }
            black_box(acc);
            (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs)
        },
    );

    // 6. Links fallback page path & open-error formatting.
    abab(
        "links_rel_and_error_format",
        1_000 * scale,
        |iters| {
            let mut allocs = 0;
            let t0 = Instant::now();
            let mut acc = 0usize;
            for i in 0..iters {
                let id = black_box(1042u64 + i as u64);
                let prog = black_box("Firefox");
                let reason = black_box("timed out");
                let body = || {
                    let s1 = format!("open/link-{id}.html");
                    let s2 = format!("{prog} did not open the address: {reason}");
                    s1.len() + s2.len()
                };
                let (a, n) = if i == 0 {
                    count_thread_allocs(body)
                } else {
                    (0, body())
                };
                if i == 0 {
                    allocs = a;
                }
                acc = acc.wrapping_add(black_box(n));
            }
            black_box(acc);
            (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs)
        },
        |iters| {
            let mut buf = String::with_capacity(128);
            let mut allocs = 0;
            let t0 = Instant::now();
            let mut acc = 0usize;
            for i in 0..iters {
                let id = black_box(1042u64 + i as u64);
                let prog = black_box("Firefox");
                let reason = black_box("timed out");
                let mut body = || {
                    write_link_page_rel_into(&mut buf, id);
                    let l1 = buf.len();
                    write_link_open_error_into(&mut buf, prog, reason);
                    l1 + buf.len()
                };
                let (a, n) = if i == 0 {
                    count_thread_allocs(body)
                } else {
                    (0, body())
                };
                if i == 0 {
                    allocs = a;
                }
                acc = acc.wrapping_add(black_box(n));
            }
            black_box(acc);
            (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs)
        },
    );
}
