use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::builder::normalize_ram_path;
use cranos_runtime::kernel_tools_devloop_zim_hotpath::{
    KernelGuestStderrView, SysInfoView, UsbDiskLineView, ZimArticleJsonView, ZimCatalogJsonView,
    ZimHitJsonView, decode_trimmed_utf8_lossy_into, fill_worker_input_pattern,
    format_vm_exec_cancelled, parse_port_scan_list, push_f32_2d_into, push_os_tune_accent,
    push_os_tune_fans, push_os_tune_sep, ram_path_matches, truncate_chars_in_place,
    write_build_arena_err_into, write_dev_build_detail_into, write_dev_cancel_ok_json_into,
    write_dev_err_receipt_unpersisted_into, write_dev_field_err_into,
    write_dev_field_range_err_into, write_dev_policy_503_err_into,
    write_dev_policy_denial_err_into, write_dev_side_effect_receipt_err_into,
    write_dev_store_unavailable_into, write_dev_test_detail_into, write_dev_test_submit_json_into,
    write_driver_trial_rev_detail_into, write_error_prefixed_into, write_esp_cranos_path_into,
    write_index_oob_err_into, write_kernel_guest_stderr_into, write_kernel_trial_detail_into,
    write_rollback_detail_into, write_sandbox_elf_run_json_into, write_slash_prefixed_into,
    write_step_limit_err_into, write_sys_info_into, write_tool_arg_display_into,
    write_tool_arg_err_display_into, write_tool_display_into, write_undefined_var_err_into,
    write_unexpected_char_err_into, write_unknown_control_err_into, write_usb_disk_line_into,
    write_vm_exec_report_into, write_zim_article_json_into, write_zim_article_not_found_into,
    write_zim_catalog_json_into, write_zim_catalog_text_into, write_zim_hits_json_into,
    write_zim_hits_text_into, write_zim_no_match_into, write_zim_read_outcome_into,
    write_zim_unsupported_version_into,
};
use cranos_runtime::worker::{Workspace, resolve_scoped_path, resolve_scoped_path_into};
use cranos_runtime::zim_core::write_json_escaped;

struct CountingAlloc;

thread_local! {
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
    static ALLOC_DEPTH: Cell<usize> = const { Cell::new(0) };
}

fn touch_tls() {
    let _ = ALLOC_COUNT.try_with(|c| c.get());
    let _ = ALLOC_BYTES.try_with(|b| b.get());
    let _ = ALLOC_DEPTH.try_with(|d| d.get());
}

#[allow(unsafe_code)]
mod alloc_impl {
    use super::*;

    unsafe impl GlobalAlloc for CountingAlloc {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let mut active = false;
            let _ = ALLOC_DEPTH.try_with(|d| {
                let cur = d.get();
                if cur == 0 {
                    active = true;
                }
                d.set(cur + 1);
            });
            let ptr = unsafe { System.alloc(layout) };
            if active && !ptr.is_null() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(layout.size())));
            }
            let _ = ALLOC_DEPTH.try_with(|d| d.set(d.get().saturating_sub(1)));
            ptr
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            let mut active = false;
            let _ = ALLOC_DEPTH.try_with(|d| {
                let cur = d.get();
                if cur == 0 {
                    active = true;
                }
                d.set(cur + 1);
            });
            let out = unsafe { System.realloc(ptr, layout, new_size) };
            if active && !out.is_null() && new_size > layout.size() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
                let _ =
                    ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(new_size - layout.size())));
            }
            let _ = ALLOC_DEPTH.try_with(|d| d.set(d.get().saturating_sub(1)));
            out
        }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (usize, usize, R) {
    touch_tls();
    let _ = ALLOC_COUNT.try_with(|c| c.set(0));
    let _ = ALLOC_BYTES.try_with(|b| b.set(0));
    let out = f();
    let count = ALLOC_COUNT.try_with(Cell::get).unwrap_or(0);
    let bytes = ALLOC_BYTES.try_with(Cell::get).unwrap_or(0);
    (count, bytes, out)
}

#[inline]
fn rot_hash(acc: u64, bytes: &[u8]) -> u64 {
    let mut h = acc;
    for &b in bytes {
        h = h
            .rotate_left(7)
            .wrapping_add(u64::from(b).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ 0xA5A5_5A5A_1234_5678;
    }
    h
}

fn ref_catalog_json(list: &[ZimCatalogJsonView<'_>]) -> String {
    let mut out = String::with_capacity(32 + list.len() * 256);
    let _ = write!(out, "{{\"ok\":true,\"count\":{},\"archives\":[", list.len());
    for (i, z) in list.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"filename\":\"");
        write_json_escaped(&mut out, z.filename);
        out.push_str("\",\"path\":\"");
        write_json_escaped(&mut out, z.path);
        let _ = write!(
            out,
            "\",\"size_bytes\":{},\"version\":\"{}.{}\",\"articles\":{},\"clusters\":{},\"title\":\"",
            z.size_bytes, z.major, z.minor, z.article_count, z.cluster_count
        );
        write_json_escaped(&mut out, z.title);
        out.push_str("\",\"date\":\"");
        write_json_escaped(&mut out, z.date);
        out.push_str("\",\"lang\":\"");
        write_json_escaped(&mut out, z.language);
        out.push_str("\",\"description\":\"");
        write_json_escaped(&mut out, z.description);
        let _ = write!(
            out,
            "\",\"xapian_title\":{},\"xapian_full\":{},\"title_v1\":{}}}",
            z.has_title_xapian, z.has_fulltext_xapian, z.has_title_listing_v1
        );
    }
    out.push_str("]}\n");
    out
}

fn ref_catalog_text(list: &[ZimCatalogJsonView<'_>]) -> String {
    if list.is_empty() {
        return String::from("No offline Kiwix .zim archives found on mounted ext4/NTFS disks.");
    }
    let total_gib: u64 = list.iter().map(|z| z.size_bytes).sum::<u64>() / (1024 * 1024 * 1024);
    let mut out = String::with_capacity(64 + list.len().min(48) * 96);
    let _ = writeln!(
        out,
        "Offline Kiwix archives ({} files, {} GiB total):",
        list.len(),
        total_gib
    );
    for (i, z) in list.iter().take(48).enumerate() {
        let xtag = match (z.has_title_xapian, z.has_fulltext_xapian) {
            (true, true) => "xapian:title+full",
            (true, false) => "xapian:title",
            (false, true) => "xapian:full",
            (false, false) => "prefix-only",
        };
        let date = if z.date.is_empty() { "-" } else { z.date };
        if z.size_bytes >= 1024 * 1024 * 1024 {
            let _ = writeln!(
                out,
                "{}. {} ({}.{} GiB, v{}.{}, {} entries, {}, {})",
                i + 1,
                z.filename,
                z.size_bytes / (1024 * 1024 * 1024),
                (z.size_bytes / (102 * 1024 * 1024)) % 10,
                z.major,
                z.minor,
                z.article_count,
                date,
                xtag
            );
        } else {
            let _ = writeln!(
                out,
                "{}. {} ({} MiB, v{}.{}, {} entries, {}, {})",
                i + 1,
                z.filename,
                z.size_bytes / (1024 * 1024),
                z.major,
                z.minor,
                z.article_count,
                date,
                xtag
            );
        }
    }
    out
}

fn ref_hits_json(
    query: &str,
    archive: &str,
    mode: &str,
    us: u64,
    hits: &[ZimHitJsonView<'_>],
) -> String {
    let mut out = String::with_capacity(96 + query.len() + archive.len() + hits.len() * 144);
    out.push_str("{\"ok\":true,\"query\":\"");
    write_json_escaped(&mut out, query);
    out.push_str("\",\"archive\":\"");
    write_json_escaped(&mut out, archive);
    out.push_str("\",\"mode\":\"");
    write_json_escaped(&mut out, mode);
    let _ = write!(
        out,
        "\",\"query_us\":{},\"count\":{},\"hits\":[",
        us,
        hits.len()
    );
    for (i, h) in hits.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"archive\":\"");
        write_json_escaped(&mut out, h.archive);
        out.push_str("\",\"path\":\"");
        write_json_escaped(&mut out, h.path);
        out.push_str("\",\"title\":\"");
        write_json_escaped(&mut out, h.title);
        let _ = write!(
            out,
            "\",\"score\":{:.2},\"source\":\"{}\"}}",
            h.score, h.source
        );
    }
    out.push_str("]}\n");
    out
}

fn ref_hits_text(query: &str, archive: &str, us: u64, hits: &[ZimHitJsonView<'_>]) -> String {
    if hits.is_empty() {
        return format!("zim_search('{}' in {}, {}us): 0 hits", query, archive, us);
    }
    let mut out = String::with_capacity(64 + query.len() + archive.len() + hits.len() * 80);
    let _ = writeln!(
        out,
        "zim_search('{}' in {}, {} hits in {}us):",
        query,
        archive,
        hits.len(),
        us
    );
    for (i, h) in hits.iter().enumerate() {
        let _ = writeln!(
            out,
            "{}. [{}] {} -> {} ({})",
            i + 1,
            h.archive,
            h.title,
            h.path,
            h.source
        );
    }
    out
}

fn ref_sys_info(v: &SysInfoView<'_>) -> (String, String) {
    let cpu_t = v
        .cpu_temp_c
        .map(|t| format!("{}C", t))
        .unwrap_or_else(|| String::from("N/A"));
    let gpu_t = v
        .gpu_temp_c
        .map(|t| format!("{}C", t))
        .unwrap_or_else(|| String::from("N/A"));
    let cpu_fan = v
        .fan_duty
        .map(|d| format!("{}%", ((d as u32) * 100) / 255))
        .unwrap_or_else(|| String::from("auto"));
    let gpu_fan = v
        .gpu_fan_duty
        .map(|d| format!("{}%", ((d as u32) * 100) / 255))
        .unwrap_or_else(|| String::from("auto"));
    let pstate = if v.has_pstate {
        format!(
            "P{}({}MHz,boost={})",
            v.pstate,
            v.pstate_mhz,
            if v.boost_enabled { "ON" } else { "OFF" }
        )
    } else {
        String::from("N/A")
    };
    let result = format!(
        "os=CranOS v0.22 Ring-0+Ring-3 Rescue+Forensics+Net+KVM Rust; cores={}/{} (prefill={},decode={}); profile={}; target={}C; cpu={}; gpu={}; pstate={}; fan_cpu={}; fan_gpu={}; ram={}MiB (heap={}MiB,arena={}/{}MiB); nvme={}disks/{}ext4/{}ntfs; sata={}; zims={}; esp={}; ntfs={}; usb_hid={}; hda={}; net={}; sandbox={}; ring0_write={}; jit_arena={:#x}; model={}({}MiB); loopcd={}; kv={}/{}; uptime={}s",
        v.physical_cores,
        v.online_cores,
        v.prefill_cores,
        v.decode_cores,
        v.profile_label,
        v.target_temp_c,
        cpu_t,
        gpu_t,
        pstate,
        cpu_fan,
        gpu_fan,
        v.total_mib,
        v.allocated_mib,
        v.arena_used_mib,
        v.arena_cap_mib,
        v.nvme_disks,
        v.ext4_volumes,
        v.ntfs_volumes,
        v.sata_summary,
        v.zims,
        v.esp_summary,
        v.ntfs_summary,
        v.usb_hid,
        v.hda_summary,
        v.net_summary,
        v.sandbox_summary,
        if v.ring0_unlocked {
            "UNLOCKED"
        } else {
            "LOCKED"
        },
        v.jit_arena_phys,
        v.model_name,
        v.model_size_mib,
        v.loopcd_label,
        v.kv_pos,
        v.max_seq_len,
        v.uptime_s
    );
    let display = format!(
        "[tool sys_info -> CPU {} GPU {} | {} | fan {}/{} | Ring-0 {}]",
        cpu_t,
        gpu_t,
        pstate,
        cpu_fan,
        gpu_fan,
        if v.ring0_unlocked {
            "UNLOCKED"
        } else {
            "LOCKED"
        }
    );
    (display, result)
}

#[test]
fn parity_zim_formatters_and_metadata_match_bit_exact() {
    let archives = [
        ZimCatalogJsonView {
            filename: "wikipedia_en_all_maxi_2025-12.zim",
            path: "vol0:/kiwix/wikipedia_en_all_maxi_2025-12.zim",
            size_bytes: 108_421_120_512,
            major: 6,
            minor: 1,
            article_count: 6_850_123,
            cluster_count: 912_345,
            title: "Wikipedia \"Live\" Edition\nVol 1",
            date: "2025-12",
            language: "eng",
            description: "Full offline\\escaped\tdesc",
            has_title_xapian: true,
            has_fulltext_xapian: true,
            has_title_listing_v1: true,
        },
        ZimCatalogJsonView {
            filename: "archlinux_mini.zim",
            path: "/ntfs0/zim/archlinux_mini.zim",
            size_bytes: 512 * 1024 * 1024 + 123_456,
            major: 5,
            minor: 0,
            article_count: 14_200,
            cluster_count: 420,
            title: "ArchWiki",
            date: "",
            language: "eng",
            description: "",
            has_title_xapian: false,
            has_fulltext_xapian: true,
            has_title_listing_v1: false,
        },
    ];
    let mut got_json = String::new();
    write_zim_catalog_json_into(&mut got_json, archives.iter().copied());
    assert_eq!(got_json, ref_catalog_json(&archives));

    let mut got_text = String::new();
    write_zim_catalog_text_into(&mut got_text, archives.iter().copied());
    assert_eq!(got_text, ref_catalog_text(&archives));

    write_zim_catalog_text_into(&mut got_text, [].into_iter());
    assert_eq!(got_text, ref_catalog_text(&[]));

    let hits = [
        ZimHitJsonView {
            archive: "wikipedia.zim",
            path: "C/Rust_(programming_language)",
            title: "Rust (programming language)",
            score: 200.0,
            source: "exact",
        },
        ZimHitJsonView {
            archive: "wikipedia.zim",
            path: "C/Zero\tQuote\"Test",
            title: "BM25 Edge",
            score: 12.3456,
            source: "xapian-full",
        },
        ZimHitJsonView {
            archive: "arch.zim",
            path: "A/Sysctl",
            title: "Sysctl",
            score: 0.125,
            source: "xapian-title",
        },
    ];
    let mut hjson = String::new();
    write_zim_hits_json_into(
        &mut hjson,
        "rust \"lang\"",
        "all",
        "auto",
        412,
        hits.iter().copied(),
    );
    assert_eq!(
        hjson,
        ref_hits_json("rust \"lang\"", "all", "auto", 412, &hits)
    );

    let mut htext = String::new();
    write_zim_hits_text_into(&mut htext, "rust", "all", 412, hits.iter().copied());
    assert_eq!(htext, ref_hits_text("rust", "all", 412, &hits));
    write_zim_hits_text_into(&mut htext, "rust", "all", 99, [].into_iter());
    assert_eq!(htext, ref_hits_text("rust", "all", 99, &[]));

    for &f in &[
        0.0f32,
        -0.0,
        0.004,
        0.005,
        0.125,
        1.005,
        1.225,
        1.235,
        199.999,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -42.75,
        1e12,
    ] {
        let mut s = String::new();
        push_f32_2d_into(&mut s, f);
        assert_eq!(s, format!("{f:.2}"), "float mismatch on {f:?}");
    }

    let art = ZimArticleJsonView {
        archive: "wiki.zim",
        path: "C/Rust",
        title: "Rust",
        mime: "text/html",
        total_chars: 12345,
        offset: 500,
        content: "Body with \"quotes\" and\nnewlines",
    };
    let mut ajson = String::new();
    write_zim_article_json_into(&mut ajson, &art, 876);
    let mut ref_art = String::new();
    ref_art.push_str("{\"ok\":true,\"archive\":\"wiki.zim\",\"path\":\"C/Rust\",\"title\":\"Rust\",\"mime\":\"text/html\",");
    let _ = writeln!(
        ref_art,
        "\"total_chars\":12345,\"offset\":500,\"read_us\":876,\"content\":\"Body with \\\"quotes\\\" and\\nnewlines\"}}"
    );
    assert_eq!(ajson, ref_art);

    let mut tmp = String::new();
    decode_trimmed_utf8_lossy_into(b"  hello \xff world \n ", &mut tmp);
    assert_eq!(
        tmp,
        String::from_utf8_lossy(b"  hello \xff world \n ").trim()
    );
    decode_trimmed_utf8_lossy_into(b"   \t\r\n  ", &mut tmp);
    assert!(tmp.is_empty());

    write_zim_article_not_found_into(&mut tmp, "missing/page", "wiki.zim");
    assert_eq!(tmp, "article 'missing/page' not found in wiki.zim");
    write_zim_no_match_into(&mut tmp, "stack");
    assert_eq!(tmp, "no Kiwix archive matches 'stack'");
    write_zim_unsupported_version_into(&mut tmp, 7, 2);
    assert_eq!(tmp, "unsupported ZIM version 7.2");
}

#[test]
fn parity_worker_devloop_cranscript_tools_match_bit_exact() {
    for &len in &[0usize, 1, 7, 15, 255, 256, 257, 1024, 65539] {
        let mut buf = vec![0u8; len];
        fill_worker_input_pattern(&mut buf);
        for (i, &b) in buf.iter().enumerate() {
            assert_eq!(b, (i.wrapping_mul(31).wrapping_add(7) & 0xff) as u8);
        }
    }

    let mut out = String::new();
    write_dev_store_unavailable_into(&mut out, "disk full");
    assert_eq!(out, "dev ledger store unavailable: disk full");

    write_dev_field_err_into(&mut out, "build_id", "must be a positive integer");
    assert_eq!(out, "field 'build_id' must be a positive integer");

    write_dev_field_err_into(&mut out, "sha", "");
    out.pop();
    out.push_str(": bad hex");
    assert_eq!(out, "field 'sha': bad hex");

    write_dev_field_range_err_into(&mut out, "tries", 1, 5);
    assert_eq!(out, "field 'tries' must be an integer in 1..=5");

    write_dev_cancel_ok_json_into(&mut out, "build", 7, 19, 4096);
    assert_eq!(
        out,
        "{\"ok\":true,\"kind\":\"build\",\"id\":7,\"cancelled\":true,\"receipt_id\":19,\"receipt_persisted\":true,\"allocated_bytes\":4096}\n"
    );

    write_dev_side_effect_receipt_err_into(&mut out, "build 7 cancelled", "io err");
    assert_eq!(
        out,
        "side_effect_applied=true (build 7 cancelled); durable receipt commit failed: io err"
    );

    write_dev_build_detail_into(&mut out, 3, true, "native_process", "app.elf");
    assert_eq!(out, "build 3 (native_process) ok artifact=app.elf");
    write_dev_build_detail_into(&mut out, 4, false, "linux_guest", "compile err");
    assert_eq!(out, "build 4 failed: compile err");

    write_dev_test_detail_into(&mut out, 9, true, 0, None, "");
    assert_eq!(out, "test 9 passed exit=0");
    write_dev_test_detail_into(&mut out, 10, false, -1, Some(14), "page fault");
    assert_eq!(out, "test 10 failed exit=-1 fault=Some(14) page fault");
    write_dev_test_detail_into(&mut out, 11, false, 2, None, "");
    assert_eq!(out, "test 11 failed exit=2 fault=None ");

    write_dev_policy_denial_err_into(&mut out, "denied", Some(88), None);
    assert_eq!(out, "denied (receipt_id=88)");
    write_dev_policy_denial_err_into(&mut out, "denied", None, Some("disk err"));
    assert_eq!(out, "denied (receipt_persisted=false: disk err)");
    write_dev_policy_503_err_into(&mut out, "denied", "503 err");
    assert_eq!(out, "denied; 503 err");
    write_dev_err_receipt_unpersisted_into(&mut out, "trial failed", "crc");
    assert_eq!(out, "trial failed (receipt_persisted=false: crc)");

    write_kernel_guest_stderr_into(
        &mut out,
        &KernelGuestStderrView {
            marker_seen: true,
            mem_mib: 512,
            total_exits: 12345,
            elapsed_ms: 42,
            guest_rax: 0xDEAD_BEEF,
            guest_rip: 0,
            arena_reclaimed: true,
        },
    );
    assert_eq!(
        out,
        "marker=true mem_mib=512 exits=12345 elapsed_ms=42 rax=0xdeadbeef rip=0x0 arena_reclaimed=true"
    );

    let sha = [0xABu8; 32];
    write_dev_test_submit_json_into(&mut out, "kernel_guest", 17, &sha);
    assert_eq!(
        out,
        format!(
            "{{\"ok\":true,\"op\":\"test.run\",\"kind\":\"kernel_guest\",\"test_id\":17,\"artifact_sha256\":\"{}\",\"running\":true}}\n",
            "ab".repeat(32)
        )
    );

    write_esp_cranos_path_into(&mut out, "WORKER.ELF");
    assert_eq!(out, "/esp/EFI/cranos/WORKER.ELF");
    write_driver_trial_rev_detail_into(&mut out, 3, "passed");
    assert_eq!(out, "rev=3 passed");
    write_kernel_trial_detail_into(&mut out, 2, true);
    assert_eq!(out, "staged candidate kernel tries=2 guest_verified=true");
    write_rollback_detail_into(&mut out, "driver");
    assert_eq!(out, "rollback target=driver completed");

    for raw in [
        "main.cs",
        " /ram/main.cs ",
        "ram/src/lib.rs",
        "/src/app.rs",
        "/",
        "",
        "/ram/",
    ] {
        let norm = normalize_ram_path(raw);
        assert!(ram_path_matches(&norm, raw), "should match {raw} vs {norm}");
        assert!(!ram_path_matches("/ram/other.cs", raw) || norm == "/ram/other.cs");
    }

    write_unexpected_char_err_into(&mut out, '@');
    assert_eq!(out, "unexpected character '@'");
    write_step_limit_err_into(&mut out, 2_000_000);
    assert_eq!(out, "step limit exceeded (2000000 steps)");
    write_undefined_var_err_into(&mut out, "foo_bar");
    assert_eq!(out, "undefined variable 'foo_bar'");
    write_unknown_control_err_into(&mut out, "ButtonX");
    assert_eq!(out, "unknown control 'ButtonX'");
    write_index_oob_err_into(&mut out, "list index ", -3, " out of bounds");
    assert_eq!(out, "list index -3 out of bounds");

    let sys_v = SysInfoView {
        physical_cores: 16,
        online_cores: 16,
        prefill_cores: 14,
        decode_cores: 8,
        profile_label: "Performance",
        target_temp_c: 88,
        cpu_temp_c: Some(67),
        gpu_temp_c: None,
        has_pstate: true,
        pstate: 0,
        pstate_mhz: 4300,
        boost_enabled: true,
        fan_duty: Some(128),
        gpu_fan_duty: None,
        total_mib: 65536,
        allocated_mib: 2048,
        arena_used_mib: 4096,
        arena_cap_mib: 32768,
        nvme_disks: 2,
        ext4_volumes: 3,
        ntfs_volumes: 1,
        sata_summary: "1 disk",
        zims: 4,
        esp_summary: "ready",
        ntfs_summary: "mounted",
        usb_hid: 2,
        hda_summary: "ALC1220",
        net_summary: "192.168.1.50",
        sandbox_summary: "ready",
        ring0_unlocked: false,
        jit_arena_phys: 0x10_0000,
        model_name: "qwen3-32b",
        model_size_mib: 18500,
        loopcd_label: "off",
        kv_pos: 512,
        max_seq_len: 8192,
        uptime_s: 1234,
    };
    let mut d = String::new();
    let mut r = String::new();
    write_sys_info_into(&mut d, &mut r, &sys_v);
    let (rd, rr) = ref_sys_info(&sys_v);
    assert_eq!(d, rd);
    assert_eq!(r, rr);

    let sys_v_idle = SysInfoView {
        cpu_temp_c: None,
        gpu_temp_c: Some(-5),
        has_pstate: false,
        fan_duty: None,
        gpu_fan_duty: Some(255),
        ring0_unlocked: true,
        jit_arena_phys: 0,
        ..sys_v
    };
    write_sys_info_into(&mut d, &mut r, &sys_v_idle);
    let (rd2, rr2) = ref_sys_info(&sys_v_idle);
    assert_eq!(d, rd2);
    assert_eq!(r, rr2);

    out.clear();
    write_usb_disk_line_into(
        &mut out,
        &UsbDiskLineView {
            idx: 0,
            bus: 0x0A,
            dev: 0x00,
            func: 3,
            port: "1-2",
            vendor_product: "SanDisk",
            gib: 128,
            total_sectors: 250_000_000,
            sector_size: 512,
        },
    );
    assert_eq!(
        out,
        "  usb0: xhci 0a:00.3 port=1-2 'SanDisk' 128 GiB (250000000 x 512B)\n"
    );

    let mut pstack = [0u16; 64];
    let mut pover = Vec::new();
    assert_eq!(
        parse_port_scan_list("22, 80 443,invalid,8080", &mut pstack, &mut pover),
        4
    );
    assert!(pover.is_empty());
    assert_eq!(&pstack[..4], &[22, 80, 443, 8080]);

    let many_ports: String = (1..=80).map(|p| format!("{p},")).collect();
    assert_eq!(
        parse_port_scan_list(&many_ports, &mut pstack, &mut pover),
        80
    );
    assert_eq!(pover.len(), 80);
    assert_eq!(pover[79], 80);

    out.clear();
    let base_prefix = "applied live OS changes: ";
    out.push_str(base_prefix);
    push_os_tune_sep(&mut out, base_prefix.len());
    push_os_tune_fans(&mut out, Some(128), None);
    push_os_tune_sep(&mut out, base_prefix.len());
    push_os_tune_accent(&mut out, (56, 189, 248));
    assert_eq!(
        out,
        "applied live OS changes: fan_override=cpu:Some(128)/gpu:None, accent=#38BDF8"
    );

    write_sandbox_elf_run_json_into(&mut out, "test\"bin", 4096, 42, 120, 999);
    assert_eq!(
        out,
        "{\"ok\":true,\"artifact\":\"test\\\"bin\",\"bytes\":4096,\"rax\":42,\"code_bytes\":120,\"elapsed_ns\":999}\n"
    );

    let mut zdisp = String::new();
    let mut zbody = String::new();
    write_zim_read_outcome_into(
        &mut zdisp,
        &mut zbody,
        &ZimArticleJsonView {
            archive: "wiki.zim",
            path: "C/Rust",
            title: "Rust",
            mime: "text/html",
            total_chars: 500,
            offset: 10,
            content: "abc\u{1F980}",
        },
        250,
    );
    assert_eq!(
        zdisp,
        "[tool zim_read(wiki.zim, C/Rust) -> 4 chars in 250us]"
    );
    assert_eq!(
        zbody,
        "# Rust (wiki.zim | C/Rust, chars 10..14/500)\n\nabc\u{1F980}"
    );

    write_build_arena_err_into(&mut out, 12, "bad input", 8192);
    assert_eq!(out, "error: build_id=12 bad input arena_bytes_after=8192");

    let mut vdisp = String::new();
    let mut vrep = String::new();
    let lines = [String::from("  app.elf (4096 B, sha256=dead)")];
    write_vm_exec_report_into(
        &mut vdisp,
        &mut vrep,
        5,
        "0",
        "elapsed=10ms",
        &lines,
        "ok\n",
    );
    assert_eq!(vdisp, "[tool vm_exec(rc=0) -> 1 out file(s)]");
    assert_eq!(
        vrep,
        "build_id=5 exit_status=0 elapsed=10ms\nout_files (1):\n  app.elf (4096 B, sha256=dead)\noutput:\nok\n"
    );

    let (cd, cb) = format_vm_exec_cancelled(9, 1024);
    assert_eq!(cd, "[vm_exec 9 cancelled]");
    assert_eq!(cb, "error: build_id=9 cancelled arena_bytes_after=1024");

    let mut trunc = String::from("a\u{1F980}bcde");
    truncate_chars_in_place(&mut trunc, 3);
    assert_eq!(trunc, "a\u{1F980}b");

    write_error_prefixed_into(&mut out, "denied");
    assert_eq!(out, "error: denied");
    write_tool_display_into(&mut out, "sys", "ok");
    assert_eq!(out, "[tool sys -> ok]");
    write_tool_arg_display_into(&mut out, "wifi", "scan", "ok");
    assert_eq!(out, "[tool wifi(scan) -> ok]");
    write_tool_arg_err_display_into(&mut out, "wifi", "scan", "down");
    assert_eq!(out, "[tool wifi(scan) -> error: down]");
    write_slash_prefixed_into(&mut out, "etc/hosts");
    assert_eq!(out, "/etc/hosts");
}

#[test]
fn adversarial_probes_never_panic_and_stay_fail_closed() {
    let mut buf_s = String::new();
    let mut ports = [0u16; 64];
    let mut overflow = Vec::new();
    let mut rng = 0x5A17_C0DE_1234_5678u64;
    let mut next_u64 = || -> u64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    for i in 0..700u32 {
        let r = next_u64();
        // 1. Random bytes in UTF-8 lossy metadata trimmer
        let raw_bytes: Vec<u8> = (0..(r % 64) as usize)
            .map(|k| ((next_u64() >> ((k % 8) * 8)) & 0xFF) as u8)
            .collect();
        decode_trimmed_utf8_lossy_into(&raw_bytes, &mut buf_s);
        assert!(core::str::from_utf8(buf_s.as_bytes()).is_ok());

        // 2. Exotic f32 formatting values
        let f = f32::from_bits((next_u64() & 0xFFFF_FFFF) as u32);
        buf_s.clear();
        push_f32_2d_into(&mut buf_s, f);
        assert!(!buf_s.is_empty());

        // 3. Adversarial /ram normalization & control paths
        let nasty_path = match i % 5 {
            0 => "",
            1 => "///ram//../etc/passwd",
            2 => "/ram/\0\n\t",
            3 => "ram/app.cs\u{202E}",
            _ => "  \t/ram/a/b/c  ",
        };
        let norm = normalize_ram_path(nasty_path);
        assert!(ram_path_matches(&norm, nasty_path));

        // 4. Adversarial port scan lists (extremes, non-numbers, negatives, overflow)
        let port_input = match i % 4 {
            0 => "0,65535,65536,-1,99999999999999999999,abc,,",
            1 => "1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20",
            2 => ",,,\t\n\r,,,",
            _ => "80,443,8080,8443",
        };
        let cnt = parse_port_scan_list(port_input, &mut ports, &mut overflow);
        assert!(cnt <= 64 || overflow.len() == cnt);

        // 5. UTF-8 truncation around multi-byte scalars
        let mut buf_s2 = String::from("\u{1F980}\u{00E9}\u{4E2D}ASCII\u{1F680}");
        truncate_chars_in_place(&mut buf_s2, (r % 16) as usize);
        assert!(buf_s2.chars().count() <= (r % 16) as usize);

        // 6. Worker pattern edge slices
        let mut pat = [0u8; 300];
        let take = (r % 300) as usize;
        fill_worker_input_pattern(&mut pat[..take]);

        // 7. Extreme signed OOB values & dev_loop formatters
        write_index_oob_err_into(&mut buf_s, "list index ", i64::MIN, " out of bounds");
        assert!(buf_s.contains("-9223372036854775808"));
        write_dev_test_detail_into(&mut buf_s, r, false, i32::MIN, Some(u64::MAX), "\"err\"");
        assert!(buf_s.starts_with("test "));
    }
}

#[test]
fn steady_state_zero_allocation_canary_all_hot_paths() {
    let mut out1 = String::with_capacity(4096);
    let mut out2 = String::with_capacity(4096);
    let mut path_buf = String::with_capacity(256);
    let mut list_buf = Vec::with_capacity(2048);
    let mut port_stack = [0u16; 64];
    let mut port_over = Vec::with_capacity(128);
    let mut worker_buf = vec![0u8; 4096];

    let mut ws = Workspace::default();
    ws.insert("src/main.rs", b"fn main() {}".to_vec()).unwrap();
    ws.insert("src/lib.rs", b"pub fn x() {}".to_vec()).unwrap();

    let archives = [ZimCatalogJsonView {
        filename: "wiki.zim",
        path: "vol0:/kiwix/wiki.zim",
        size_bytes: 2 * 1024 * 1024 * 1024,
        major: 6,
        minor: 1,
        article_count: 100_000,
        cluster_count: 5_000,
        title: "Wiki",
        date: "2026-01",
        language: "eng",
        description: "Offline wiki",
        has_title_xapian: true,
        has_fulltext_xapian: true,
        has_title_listing_v1: true,
    }];
    let hits = [ZimHitJsonView {
        archive: "wiki.zim",
        path: "C/Rust",
        title: "Rust",
        score: 185.25,
        source: "xapian-title",
    }];
    let art = ZimArticleJsonView {
        archive: "wiki.zim",
        path: "C/Rust",
        title: "Rust",
        mime: "text/html",
        total_chars: 1200,
        offset: 0,
        content: "Safe systems language.",
    };
    let sys_v = SysInfoView {
        physical_cores: 16,
        online_cores: 16,
        prefill_cores: 14,
        decode_cores: 8,
        profile_label: "Balanced",
        target_temp_c: 85,
        cpu_temp_c: Some(61),
        gpu_temp_c: Some(54),
        has_pstate: true,
        pstate: 0,
        pstate_mhz: 4100,
        boost_enabled: true,
        fan_duty: Some(110),
        gpu_fan_duty: Some(90),
        total_mib: 65536,
        allocated_mib: 1024,
        arena_used_mib: 2048,
        arena_cap_mib: 32768,
        nvme_disks: 2,
        ext4_volumes: 2,
        ntfs_volumes: 1,
        sata_summary: "none",
        zims: 1,
        esp_summary: "ready",
        ntfs_summary: "ready",
        usb_hid: 1,
        hda_summary: "ready",
        net_summary: "up",
        sandbox_summary: "ready",
        ring0_unlocked: false,
        jit_arena_phys: 0x200_0000,
        model_name: "qwen3-8b",
        model_size_mib: 8192,
        loopcd_label: "off",
        kv_pos: 128,
        max_seq_len: 8192,
        uptime_s: 900,
    };
    let lines = [String::from("  worker.elf (8192 B)")];
    let sha = [0x42u8; 32];

    let (allocs, bytes, checksum) = measure_allocs(|| {
        let mut acc = 0u64;
        for _ in 0..10_000 {
            write_zim_catalog_json_into(&mut out1, archives.iter().copied());
            acc = rot_hash(acc, out1.as_bytes());
            write_zim_hits_json_into(
                &mut out1,
                "rust",
                "wiki.zim",
                "auto",
                25,
                hits.iter().copied(),
            );
            acc = rot_hash(acc, out1.as_bytes());
            write_zim_hits_text_into(&mut out1, "rust", "wiki.zim", 25, hits.iter().copied());
            acc = rot_hash(acc, out1.as_bytes());
            write_zim_article_json_into(&mut out1, &art, 33);
            acc = rot_hash(acc, out1.as_bytes());
            decode_trimmed_utf8_lossy_into(b"  Clean Metadata  ", &mut out1);
            acc = rot_hash(acc, out1.as_bytes());

            fill_worker_input_pattern(&mut worker_buf);
            acc = rot_hash(acc, &worker_buf[..16]);
            resolve_scoped_path_into("src", "./main.rs", &mut path_buf).unwrap();
            ws.readdir_into("src", &mut list_buf).unwrap();
            ws.list_matching_into("src", &mut list_buf).unwrap();
            acc = rot_hash(acc, &list_buf);

            write_dev_test_submit_json_into(&mut out1, "worker", 5, &sha);
            write_dev_build_detail_into(&mut out2, 5, true, "native_process", "app.elf");
            acc = rot_hash(acc, out2.as_bytes());

            assert!(ram_path_matches("/ram/src/main.rs", "ram/src/main.rs"));
            write_sys_info_into(&mut out1, &mut out2, &sys_v);
            acc = rot_hash(acc, out2.as_bytes());
            write_zim_read_outcome_into(&mut out1, &mut out2, &art, 12);
            acc = rot_hash(acc, out2.as_bytes());
            let pc = parse_port_scan_list("22,80,443,8080", &mut port_stack, &mut port_over);
            acc ^= pc as u64;
            write_vm_exec_report_into(&mut out1, &mut out2, 1, "0", "1ms", &lines, "done");
            acc = rot_hash(acc, out2.as_bytes());
        }
        acc
    });

    assert_ne!(checksum, 0);
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "steady-state hot paths must allocate 0 bytes"
    );
}

#[test]
fn paired_abab_benchmarks_report_measured_gains() {
    let archives = [
        ZimCatalogJsonView {
            filename: "wikipedia_en_all.zim",
            path: "vol0:/kiwix/wikipedia_en_all.zim",
            size_bytes: 95_000_000_000,
            major: 6,
            minor: 1,
            article_count: 6_500_000,
            cluster_count: 850_000,
            title: "Wikipedia",
            date: "2025-12",
            language: "eng",
            description: "Encyclopedia",
            has_title_xapian: true,
            has_fulltext_xapian: true,
            has_title_listing_v1: true,
        },
        ZimCatalogJsonView {
            filename: "archlinux.zim",
            path: "vol0:/kiwix/archlinux.zim",
            size_bytes: 800 * 1024 * 1024,
            major: 6,
            minor: 0,
            article_count: 25_000,
            cluster_count: 900,
            title: "ArchWiki",
            date: "2026-01",
            language: "eng",
            description: "Arch Linux Docs",
            has_title_xapian: true,
            has_fulltext_xapian: false,
            has_title_listing_v1: true,
        },
    ];
    let hits = [
        ZimHitJsonView {
            archive: "wikipedia_en_all.zim",
            path: "C/Rust",
            title: "Rust",
            score: 200.0,
            source: "exact",
        },
        ZimHitJsonView {
            archive: "archlinux.zim",
            path: "C/Cargo",
            title: "Cargo",
            score: 154.25,
            source: "xapian-title",
        },
    ];
    let sys_v = SysInfoView {
        physical_cores: 16,
        online_cores: 16,
        prefill_cores: 14,
        decode_cores: 8,
        profile_label: "Performance",
        target_temp_c: 88,
        cpu_temp_c: Some(64),
        gpu_temp_c: Some(58),
        has_pstate: true,
        pstate: 0,
        pstate_mhz: 4250,
        boost_enabled: true,
        fan_duty: Some(140),
        gpu_fan_duty: Some(120),
        total_mib: 65536,
        allocated_mib: 1536,
        arena_used_mib: 4096,
        arena_cap_mib: 32768,
        nvme_disks: 2,
        ext4_volumes: 2,
        ntfs_volumes: 1,
        sata_summary: "none",
        zims: 2,
        esp_summary: "ok",
        ntfs_summary: "ok",
        usb_hid: 2,
        hda_summary: "ALC1220",
        net_summary: "up",
        sandbox_summary: "ok",
        ring0_unlocked: false,
        jit_arena_phys: 0x10_0000,
        model_name: "qwen3-32b",
        model_size_mib: 18500,
        loopcd_label: "off",
        kv_pos: 256,
        max_seq_len: 8192,
        uptime_s: 3600,
    };

    let mut ws = Workspace::default();
    ws.insert("src/main.rs", b"fn main() {}".to_vec()).unwrap();
    ws.insert("src/lib.rs", b"pub fn helper() {}".to_vec())
        .unwrap();

    fn run_abab<F1, F2>(name: &str, iters: usize, mut base: F1, mut opt: F2)
    where
        F1: FnMut() -> (usize, u64),
        F2: FnMut() -> (usize, u64),
    {
        let mut t_a = 0f64;
        let mut t_b = 0f64;
        let mut a_allocs = 0usize;
        let mut b_allocs = 0usize;
        let mut hash_a = 0u64;
        let mut hash_b = 0u64;
        for round in 0..2 {
            let t0 = Instant::now();
            let (ac, ha) = base();
            t_a += t0.elapsed().as_secs_f64();
            if round == 0 {
                a_allocs = ac;
                hash_a = ha;
            }
            let t1 = Instant::now();
            let (bc, hb) = opt();
            t_b += t1.elapsed().as_secs_f64();
            if round == 0 {
                b_allocs = bc;
                hash_b = hb;
            }
            assert_eq!(ha, hb, "checksum mismatch on {name}");
            assert_ne!(ha, 0);
        }
        assert_eq!(hash_a, hash_b);
        let ns_a = (t_a * 1e9) / ((iters * 2) as f64);
        let ns_b = (t_b * 1e9) / ((iters * 2) as f64);
        let speedup = ns_a / ns_b.max(1e-9);
        println!(
            "[ABAB] {name:<26} before={ns_a:8.1}ns ({a_allocs:>6} allocs) -> after={ns_b:7.1}ns ({b_allocs:>3} allocs) | {speedup:5.2}x"
        );
    }

    // 1. ZIM catalog + hits JSON formatting
    let iters_zim = 20_000usize;
    let mut s1 = String::with_capacity(4096);
    let mut s2 = String::with_capacity(4096);
    run_abab(
        "zim_catalog+hits_json",
        iters_zim,
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for _ in 0..iters_zim {
                    let c = ref_catalog_json(black_box(&archives));
                    let h = ref_hits_json(black_box("rust"), "all", "auto", 42, black_box(&hits));
                    acc = rot_hash(acc, c.as_bytes());
                    acc = rot_hash(acc, h.as_bytes());
                }
                acc
            })
            .pipe_res()
        },
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for _ in 0..iters_zim {
                    write_zim_catalog_json_into(&mut s1, black_box(&archives).iter().copied());
                    write_zim_hits_json_into(
                        &mut s2,
                        black_box("rust"),
                        "all",
                        "auto",
                        42,
                        black_box(&hits).iter().copied(),
                    );
                    acc = rot_hash(acc, s1.as_bytes());
                    acc = rot_hash(acc, s2.as_bytes());
                }
                acc
            })
            .pipe_res()
        },
    );

    // 2. tools::sys_info formatting
    let iters_sys = 25_000usize;
    let mut d_buf = String::with_capacity(256);
    let mut r_buf = String::with_capacity(1024);
    run_abab(
        "tools_sys_info",
        iters_sys,
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for _ in 0..iters_sys {
                    let (d, r) = ref_sys_info(black_box(&sys_v));
                    acc = rot_hash(acc, d.as_bytes());
                    acc = rot_hash(acc, r.as_bytes());
                }
                acc
            })
            .pipe_res()
        },
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for _ in 0..iters_sys {
                    write_sys_info_into(&mut d_buf, &mut r_buf, black_box(&sys_v));
                    acc = rot_hash(acc, d_buf.as_bytes());
                    acc = rot_hash(acc, r_buf.as_bytes());
                }
                acc
            })
            .pipe_res()
        },
    );

    // 3. worker path + readdir + list_matching
    let iters_wrk = 40_000usize;
    let mut p_buf = String::with_capacity(256);
    let mut list_buf = Vec::with_capacity(512);
    run_abab(
        "worker_path+readdir",
        iters_wrk,
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for _ in 0..iters_wrk {
                    let p = resolve_scoped_path(black_box("src"), black_box("./main.rs")).unwrap();
                    let ls = ws.readdir(black_box("src")).unwrap();
                    acc = rot_hash(acc, p.as_bytes());
                    acc = rot_hash(acc, &ls);
                }
                acc
            })
            .pipe_res()
        },
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for _ in 0..iters_wrk {
                    resolve_scoped_path_into(black_box("src"), black_box("./main.rs"), &mut p_buf)
                        .unwrap();
                    ws.readdir_into(black_box("src"), &mut list_buf).unwrap();
                    acc = rot_hash(acc, p_buf.as_bytes());
                    acc = rot_hash(acc, &list_buf);
                }
                acc
            })
            .pipe_res()
        },
    );

    // 4. dev_loop receipt detail & test telemetry
    let iters_dev = 50_000usize;
    let kg_view = KernelGuestStderrView {
        marker_seen: true,
        mem_mib: 512,
        total_exits: 9876,
        elapsed_ms: 19,
        guest_rax: 0x1234_5678,
        guest_rip: 0xFFFF_8000_0010,
        arena_reclaimed: true,
    };
    let mut dev_buf = String::with_capacity(256);
    run_abab(
        "dev_loop_telemetry",
        iters_dev,
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for i in 0..iters_dev {
                    let s = format!(
                        "marker={} mem_mib={} exits={} elapsed_ms={} rax={:#x} rip={:#x} arena_reclaimed={}",
                        kg_view.marker_seen,
                        kg_view.mem_mib,
                        kg_view.total_exits,
                        kg_view.elapsed_ms,
                        kg_view.guest_rax,
                        kg_view.guest_rip,
                        kg_view.arena_reclaimed
                    );
                    let d = format!("build {} ({}) ok artifact={}", i as u64, "native_process", "out.elf");
                    acc = rot_hash(acc, s.as_bytes());
                    acc = rot_hash(acc, d.as_bytes());
                }
                acc
            })
            .pipe_res()
        },
        || {
            measure_allocs(|| {
                let mut acc = 0u64;
                for i in 0..iters_dev {
                    write_kernel_guest_stderr_into(&mut dev_buf, black_box(&kg_view));
                    acc = rot_hash(acc, dev_buf.as_bytes());
                    write_dev_build_detail_into(
                        &mut dev_buf,
                        i as u64,
                        true,
                        "native_process",
                        "out.elf",
                    );
                    acc = rot_hash(acc, dev_buf.as_bytes());
                }
                acc
            })
            .pipe_res()
        },
    );

    // 5. cranscript /ram path matching
    let iters_ram = 200_000usize;
    run_abab(
        "cranscript_ram_match",
        iters_ram,
        || {
            measure_allocs(|| {
                let mut acc = 1u64;
                for i in 0..iters_ram {
                    let n = normalize_ram_path(black_box(if i & 1 == 0 {
                        "src/main.cs"
                    } else {
                        " /ram/app.rs "
                    }));
                    let m = n == "/ram/src/main.cs";
                    acc = acc.rotate_left(1) ^ u64::from(m);
                }
                acc
            })
            .pipe_res()
        },
        || {
            measure_allocs(|| {
                let mut acc = 1u64;
                for i in 0..iters_ram {
                    let m = ram_path_matches(
                        "/ram/src/main.cs",
                        black_box(if i & 1 == 0 {
                            "src/main.cs"
                        } else {
                            " /ram/app.rs "
                        }),
                    );
                    acc = acc.rotate_left(1) ^ u64::from(m);
                }
                acc
            })
            .pipe_res()
        },
    );
}

trait PipeRes {
    fn pipe_res(self) -> (usize, u64);
}

impl PipeRes for (usize, usize, u64) {
    fn pipe_res(self) -> (usize, u64) {
        (self.0, self.2)
    }
}
