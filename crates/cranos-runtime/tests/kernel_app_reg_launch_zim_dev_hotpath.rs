#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::borrow::Cow;
use std::cell::Cell;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::dev_loop::{AutonomyPolicy, DevCaller, DevLedger, DevOp, NewReceipt};
use cranos_runtime::kernel_app_reg_launch_zim_dev_hotpath::{
    DevDocHitView, DevHardwareInspectHeader, DevMediatedUsbView, DevPciDeviceView,
    DevReceiptsJsonView, DevSnapshotHitView, DevStatusJsonView, DevUsbDeviceView,
    JsonArrayVisitError, JsonError, JsonPatchFilesError, LauncherStep,
    append_dev_cancel_detail_into, append_dev_field_colon_err_into,
    append_dev_hardware_inspect_json_into, append_dev_receipts_json_into,
    append_dev_source_patch_json_into, append_dev_source_search_json_into,
    append_dev_status_json_into, append_zim_ext4_dir_into, append_zim_ext4_file_into,
    append_zim_home_sub_into, append_zim_ntfs_dir_into, append_zim_ntfs_file_into,
    assign_opt_string_reusing_capacity, borrow_or_decode_utf8_lossy, extract_steam_acf_fields_into,
    fnv1a_64_bytes, native_builtin_app_id, parse_installer_request_json, parse_json_object,
    step_launcher_grid, step_launcher_list, take_named_output_bytes, write_dev_cancel_detail_into,
    write_dev_field_colon_err_into, write_dev_hardware_inspect_json_into,
    write_dev_receipts_json_into, write_dev_source_patch_json_into,
    write_dev_source_search_json_into, write_dev_status_json_into, write_zim_ext4_dir_into,
    write_zim_ext4_file_into, write_zim_home_sub_into, write_zim_ntfs_dir_into,
    write_zim_ntfs_file_into, zim_article_json_capacity, zim_catalog_json_capacity,
    zim_catalog_text_capacity, zim_hits_json_capacity, zim_hits_text_capacity,
};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::{
    ZimArticleJsonView, write_zim_article_json_into,
};
use cranos_runtime::openai_sse::{push_json_escape_loose, push_u64_dec};
use cranos_runtime::system_config::BuiltinBootApp;
use cranos_runtime::tool_json_hotpath::{
    write_autonomy_policy_json_into, write_dev_receipt_json_into, write_hex32_lower_into,
};
use cranos_runtime::vr_host_hotpath::parse_vdf_value_borrowed;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static REALLOCS: Cell<usize> = const { Cell::new(0) };
    static BYTES: Cell<usize> = const { Cell::new(0) };
}

struct CountingAlloc;

#[allow(unsafe_code)]
mod alloc_shim {
    use super::*;

    unsafe impl GlobalAlloc for CountingAlloc {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let ptr = unsafe { System.alloc(layout) };
            let _ = COUNTING.try_with(|active| {
                if active.get() {
                    let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
                    let _ = BYTES.try_with(|b| b.set(b.get() + layout.size()));
                }
            });
            ptr
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            let ptr = unsafe { System.alloc_zeroed(layout) };
            let _ = COUNTING.try_with(|active| {
                if active.get() {
                    let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
                    let _ = BYTES.try_with(|b| b.set(b.get() + layout.size()));
                }
            });
            ptr
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            let out = unsafe { System.realloc(ptr, layout, new_size) };
            let _ = COUNTING.try_with(|active| {
                if active.get() {
                    let _ = REALLOCS.try_with(|r| r.set(r.get() + 1));
                    let _ = BYTES.try_with(|b| b.set(b.get() + new_size));
                }
            });
            out
        }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (T, (usize, usize, usize)) {
    ALLOCS.with(|c| c.set(0));
    REALLOCS.with(|c| c.set(0));
    BYTES.with(|b| b.set(0));
    COUNTING.with(|a| a.set(true));
    let out = f();
    COUNTING.with(|a| a.set(false));
    let counts = (
        ALLOCS.with(Cell::get),
        REALLOCS.with(Cell::get),
        BYTES.with(Cell::get),
    );
    (out, counts)
}

fn verify_allocator_canary() {
    let (len, (allocs, _, bytes)) = measure_allocs(|| {
        let bx = black_box(Box::new([0xA5u8; 128]));
        black_box(&bx);
        let len = bx.len();
        drop(black_box(bx));
        len
    });
    assert_eq!(len, 128);
    assert!(
        allocs >= 1 && bytes >= 128,
        "allocator canary failed: allocs={allocs}, bytes={bytes}"
    );
}

// Reference Board::grid step model matching `cranos_shell::launcher::Board::grid().step()`.
fn reference_board_grid_step(
    section_counts: &[usize],
    columns: usize,
    from: Option<usize>,
    step: LauncherStep,
) -> Option<usize> {
    if columns == 0 {
        return None;
    }
    let mut rows: Vec<std::ops::Range<usize>> = Vec::new();
    let mut base = 0usize;
    for &count in section_counts {
        if count == 0 {
            continue;
        }
        let end = base + count;
        let mut s = base;
        while s < end {
            let e = (s + columns).min(end);
            rows.push(s..e);
            s = e;
        }
        base = end;
    }
    let last = rows.last()?.end - 1;
    let Some(at) = from else {
        return Some(0);
    };
    let row_idx = rows.iter().position(|r| r.contains(&at))?;
    let col = at - rows[row_idx].start;
    let in_row = |r: &std::ops::Range<usize>| (r.start + col).min(r.end - 1);
    Some(match step {
        LauncherStep::Left => at.saturating_sub(1),
        LauncherStep::Right => (at + 1).min(last),
        LauncherStep::Up => {
            if row_idx == 0 {
                at
            } else {
                in_row(&rows[row_idx - 1])
            }
        }
        LauncherStep::Down => rows.get(row_idx + 1).map_or(at, in_row),
    })
}

// Legacy DOM-style baseline allocating a `BTreeMap<String, String>` for every JSON object field.
fn legacy_dom_parse_flat_object(input: &str) -> Result<BTreeMap<String, String>, &'static str> {
    let trimmed = input.trim();
    if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
        return Err("not object");
    }
    let inner = &trimmed[1..trimmed.len() - 1];
    let mut map = BTreeMap::new();
    let bytes = inner.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n' | b',') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        if bytes[i] != b'"' {
            return Err("bad key");
        }
        let ks = i + 1;
        i += 1;
        while i < bytes.len() && bytes[i] != b'"' {
            if bytes[i] == b'\\' {
                i += 1;
            }
            i += 1;
        }
        let ke = i;
        i += 1;
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n') {
            i += 1;
        }
        if bytes.get(i) != Some(&b':') {
            return Err("missing colon");
        }
        i += 1;
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n') {
            i += 1;
        }
        let vs = i;
        if bytes.get(i) == Some(&b'"') {
            i += 1;
            while i < bytes.len() && bytes[i] != b'"' {
                if bytes[i] == b'\\' {
                    i += 1;
                }
                i += 1;
            }
            i += 1;
        } else {
            while i < bytes.len() && !matches!(bytes[i], b',' | b'}' | b' ' | b'\t' | b'\r' | b'\n')
            {
                i += 1;
            }
        }
        let ve = i;
        map.insert(String::from(&inner[ks..ke]), String::from(&inner[vs..ve]));
    }
    Ok(map)
}

#[test]
fn test_bit_exact_parity_and_prefix_preservation() {
    verify_allocator_canary();

    // 1. Strict zero-DOM JSON scanner: escapes, surrogates, duplicate keys, nested values, rewrite.
    let payload = concat!(
        r#"  { "op" : "driver.trial", "name": "usb_cam", "revision": 7, "#,
        r#""build_id": 42, "source_sha256": "0000000000000000000000000000000000000000000000000000000000000000", "#,
        r#""note": "hi\n\"world\" \u0041 \uD83D\uDE80", "nested": {"k":[1,-2.5e3,true,false,null]}, "#,
        r#""revision": 9, "\u0066lag": true }  "#
    );
    let obj = parse_json_object(payload).expect("valid JSON object");
    assert_eq!(obj.len(), 9);
    assert!(!obj.is_empty());
    assert!(obj.contains_key("build_id"));
    assert!(obj.contains_key("flag"));
    assert!(!obj.contains_key("missing"));
    assert_eq!(obj.get_str("op"), Some(Ok(Cow::Borrowed("driver.trial"))));
    assert_eq!(obj.get_u64("revision"), Some(Ok(9))); // duplicate key: last wins
    assert_eq!(obj.get_u64("build_id"), Some(Ok(42)));
    assert_eq!(obj.get_bool("flag"), Some(Ok(true))); // escaped key match
    assert_eq!(
        obj.get_str("note"),
        Some(Ok(Cow::Owned(String::from("hi\n\"world\" A \u{1F680}"))))
    );
    let mut scratch = String::new();
    assert_eq!(
        obj.get_str_into("note", &mut scratch),
        Some(Ok("hi\n\"world\" A \u{1F680}"))
    );
    assert_eq!(obj.get_str_into("name", &mut scratch), Some(Ok("usb_cam")));
    assert_eq!(obj.get_u64("name"), Some(Err(())));
    assert_eq!(obj.get_bool("revision"), Some(Err(())));

    let auth_sha = [0xABu8; 32];
    let mut rewritten = String::from("PREFIX|");
    obj.append_with_source_sha256_into(Some(&auth_sha), &mut rewritten);
    assert!(rewritten.starts_with("PREFIX|{"));
    let body_part = &rewritten["PREFIX|".len()..];
    let reparsed = parse_json_object(body_part).expect("rewritten JSON must remain strictly valid");
    let expected_hex = "ab".repeat(32);
    assert_eq!(
        reparsed.get_str("source_sha256"),
        Some(Ok(Cow::Borrowed(expected_hex.as_str())))
    );
    assert_eq!(reparsed.get_u64("build_id"), Some(Ok(42)));
    assert_eq!(reparsed.get_str("name"), Some(Ok(Cow::Borrowed("usb_cam"))));

    // 2. visit_string_array & visit_patch_files_object
    let test_req = parse_json_object(
        r#"{"op":"test.run","args":["alpha","line\ntwo"],"files":{"src/main.rs":"fn main() {}","old.rs":null}}"#,
    )
    .expect("valid test/patch JSON");
    let mut args = Vec::new();
    assert_eq!(
        test_req.visit_string_array("args", |s| args.push(s.into_owned())),
        Ok(true)
    );
    assert_eq!(args, vec!["alpha", "line\ntwo"]);
    assert_eq!(test_req.visit_string_array("absent", |_| {}), Ok(false));

    let mut files = Vec::new();
    let n_files = test_req
        .visit_patch_files_object("files", |k, v| {
            files.push((k.into_owned(), v.map(Cow::into_owned)));
        })
        .expect("valid files map");
    assert_eq!(n_files, 2);
    assert_eq!(
        files,
        vec![
            (
                String::from("src/main.rs"),
                Some(String::from("fn main() {}"))
            ),
            (String::from("old.rs"), None),
        ]
    );

    // 3. Installer request parser
    let inst = parse_installer_request_json(
        r#"{"package":"firefox","source":"official","target_container":"work","web":false,"auto_clipboard":true}"#,
    )
    .expect("valid installer request");
    assert_eq!(inst.package, "firefox");
    assert_eq!(inst.source.as_deref(), Some("official"));
    assert_eq!(inst.target_container.as_deref(), Some("work"));
    assert!(!inst.web);
    assert!(inst.gpu);
    assert!(inst.audio);
    assert!(inst.persistent_home);
    assert!(inst.auto_clipboard);

    let inst_empty_target =
        parse_installer_request_json(r#"{"package":"vlc","target_container":""}"#)
            .expect("empty target container maps to None");
    assert_eq!(inst_empty_target.target_container, None);

    // 4. dev_loop JSON streamers parity + prefix preservation
    let mut ledger = DevLedger::new();
    let r1 = ledger.record_receipt_id(NewReceipt {
        timestamp_ns: 123_456,
        op: DevOp::HardwareInspect,
        caller: DevCaller::User,
        ok: true,
        policy_denied: false,
        subject: "hardware",
        input_sha256: None,
        artifact_sha256: Some([0x11; 32]),
        parent_receipt_id: None,
        detail: "pci=2 usb=1",
    });
    assert_eq!(r1, 1);

    let head = ledger.chain_head_hash();
    let anchor = ledger.chain_anchor_hash();
    let status_view = DevStatusJsonView {
        store_error: Some("disk \"io\" err"),
        chain_valid: true,
        chain_head_hash: &head,
        chain_anchor_id: ledger.chain_anchor_id(),
        generation: ledger.generation(),
        active_bank: Some(1),
        receipts_count: ledger.receipts().len(),
        snapshots_count: 3,
        build_busy: true,
        test_busy: false,
        allocated_bytes: 8192,
        policy: AutonomyPolicy::default(),
    };
    let mut legacy_status = String::new();
    legacy_status.push_str("{\"ok\":true,\"store_available\":false,\"store_error\":\"");
    push_json_escape_loose(&mut legacy_status, "disk \"io\" err");
    legacy_status.push_str("\",\"chain_valid\":true,\"chain_head_hash\":\"");
    write_hex32_lower_into(&mut legacy_status, &head);
    legacy_status.push_str("\",\"chain_anchor_id\":");
    push_u64_dec(&mut legacy_status, ledger.chain_anchor_id());
    legacy_status.push_str(",\"generation\":");
    push_u64_dec(&mut legacy_status, ledger.generation());
    legacy_status.push_str(",\"active_bank\":1,\"receipts_count\":1,\"snapshots_count\":3,\"build_busy\":true,\"test_busy\":false,\"allocated_bytes\":8192,\"policy\":");
    write_autonomy_policy_json_into(&mut legacy_status, AutonomyPolicy::default());
    legacy_status.push_str("}\n");

    let mut out = String::from("PRE|");
    append_dev_status_json_into(&mut out, &status_view);
    assert_eq!(out, format!("PRE|{legacy_status}"));
    write_dev_status_json_into(&mut out, &status_view);
    assert_eq!(out, legacy_status);

    let rec_view = DevReceiptsJsonView {
        chain_valid: true,
        chain_anchor_id: ledger.chain_anchor_id(),
        chain_anchor_hash: &anchor,
        chain_head_hash: &head,
        generation: ledger.generation(),
        receipts: ledger.receipts(),
    };
    let mut legacy_rec = String::new();
    legacy_rec.push_str("{\"ok\":true,\"chain_valid\":true,\"chain_anchor_id\":");
    push_u64_dec(&mut legacy_rec, ledger.chain_anchor_id());
    legacy_rec.push_str(",\"chain_anchor_hash\":\"");
    write_hex32_lower_into(&mut legacy_rec, &anchor);
    legacy_rec.push_str("\",\"chain_head_hash\":\"");
    write_hex32_lower_into(&mut legacy_rec, &head);
    legacy_rec.push_str("\",\"generation\":");
    push_u64_dec(&mut legacy_rec, ledger.generation());
    legacy_rec.push_str(",\"receipts\":[");
    write_dev_receipt_json_into(&mut legacy_rec, &ledger.receipts()[0]);
    legacy_rec.push_str("]}\n");

    out.clear();
    out.push_str("REC|");
    append_dev_receipts_json_into(&mut out, &rec_view);
    assert_eq!(out, format!("REC|{legacy_rec}"));
    write_dev_receipts_json_into(&mut out, &rec_view);
    assert_eq!(out, legacy_rec);

    // hardware.inspect, source.search, source.patch, cancel detail, field colon err
    let pci = [DevPciDeviceView {
        bus: 0x01,
        dev: 0x00,
        func: 0,
        vendor: 0x10de,
        device: 0x2204,
        class: 0x03,
        subclass: 0x00,
        prog_if: 0x00,
        class_name: "VGA controller",
    }];
    let usb = [DevUsbDeviceView {
        vendor: 0x046d,
        product: 0xc52b,
        port: 2,
        speed: 3,
        dev_class: 0x03,
        dev_subclass: 0x01,
        dev_proto: 0x02,
    }];
    let med = [DevMediatedUsbView {
        instance_id: 99,
        vendor_id: 0x1234,
        product_id: 0x5678,
        interface: 1,
        class: 0x0e,
        subclass: 0x01,
        protocol: 0x00,
    }];
    out = String::from("HW|");
    let hw_hdr = DevHardwareInspectHeader {
        receipt_id: 7,
        iommu_hw_present: true,
        iommu_pci_isolatable: false,
        active_boot_slot: "slot_a",
    };
    append_dev_hardware_inspect_json_into(&mut out, &hw_hdr, pci, usb, med);
    let expected_hw = concat!(
        r#"{"ok":true,"op":"hardware.inspect","receipt_id":7,"receipt_persisted":true,"#,
        r#""iommu_hw_present":true,"iommu_pci_isolatable":false,"active_boot_slot":"slot_a","#,
        r#""pci":[{"bdf":"01:00.0","id":"10de:2204","class":"03:00:00","name":"VGA controller"}],"#,
        r#""usb":[{"id":"046d:c52b","port":2,"speed":3,"class":"03:01:02"}],"#,
        r#""mediated_usb":[{"instance_id":99,"id":"1234:5678","iface":1,"class":"0e:01:00"}]}"#,
        "\n"
    );
    assert_eq!(out, format!("HW|{expected_hw}"));
    write_dev_hardware_inspect_json_into(&mut out, &hw_hdr, pci, usb, med);
    assert_eq!(out, expected_hw);

    let snap_hits = [DevSnapshotHitView {
        snapshot_id: 3,
        path: "src/lib.rs",
        line: 42,
        excerpt: "pub fn ok() {}",
    }];
    let doc_hits = [DevDocHitView {
        archive: "wiki.zim",
        title: "Rust",
        path: "C/Rust",
    }];
    out = String::from("SR|");
    append_dev_source_search_json_into(&mut out, 8, "ok()", snap_hits, doc_hits);
    let expected_sr = concat!(
        r#"{"ok":true,"op":"source.search","receipt_id":8,"receipt_persisted":true,"query":"ok()","#,
        r#""snapshot_hits":[{"snapshot_id":3,"path":"src/lib.rs","line":42,"excerpt":"pub fn ok() {}"}],"#,
        r#""doc_hits":[{"archive":"wiki.zim","title":"Rust","path":"C/Rust"}]}"#,
        "\n"
    );
    assert_eq!(out, format!("SR|{expected_sr}"));
    write_dev_source_search_json_into(&mut out, 8, "ok()", snap_hits, doc_hits);
    assert_eq!(out, expected_sr);

    out = String::from("SP|");
    append_dev_source_patch_json_into(&mut out, 9, 4, Some(3), &[0x0f; 32], ["a.rs", "b.rs"]);
    let expected_sp = format!(
        "{{\"ok\":true,\"op\":\"source.patch\",\"receipt_id\":9,\"receipt_persisted\":true,\"snapshot_id\":4,\"parent_id\":3,\"source_sha256\":\"{}\",\"files\":[\"a.rs\",\"b.rs\"]}}\n",
        "0f".repeat(32)
    );
    assert_eq!(out, format!("SP|{expected_sp}"));
    write_dev_source_patch_json_into(&mut out, 9, 4, Some(3), &[0x0f; 32], ["a.rs", "b.rs"]);
    assert_eq!(out, expected_sp);

    out = String::from("C|");
    append_dev_cancel_detail_into(&mut out, "build", 12);
    assert_eq!(out, "C|build 12 cancelled");
    write_dev_cancel_detail_into(&mut out, "test", 34);
    assert_eq!(out, "test 34 cancelled");

    out = String::from("E|");
    append_dev_field_colon_err_into(&mut out, "source_sha256", "bad hex");
    assert_eq!(out, "E|field 'source_sha256': bad hex");
    write_dev_field_colon_err_into(&mut out, "source_sha256", "bad hex");
    assert_eq!(out, "field 'source_sha256': bad hex");

    // 5. Steam ACF single-pass extractor parity (including invalid UTF-8 + CRLF)
    let mut acf = Vec::new();
    acf.extend_from_slice(b"\"AppState\"\r\n{\r\n\t\"appid\"\t\t\"620980\"\r\n\t\"Name\"\t\t\"Space \xFF Odyssey\"\r\n\t\"installdir\"\t\t\"SpaceOdyssey\"\r\n\t\"name\"\t\t\"IgnoredSecond\"\r\n}\r\n");
    let mut name_out = String::new();
    let mut dir_out = String::new();
    assert!(extract_steam_acf_fields_into(
        &acf,
        &mut name_out,
        &mut dir_out
    ));
    let lossy = String::from_utf8_lossy(&acf);
    assert_eq!(name_out, parse_vdf_value_borrowed(&lossy, "name").unwrap());
    assert_eq!(
        dir_out,
        parse_vdf_value_borrowed(&lossy, "installdir").unwrap()
    );

    // 6. All 11 BuiltinBootApp static native IDs
    for app in [
        BuiltinBootApp::Chat,
        BuiltinBootApp::Kiwix,
        BuiltinBootApp::Files,
        BuiltinBootApp::Editor,
        BuiltinBootApp::Web,
        BuiltinBootApp::Models,
        BuiltinBootApp::Triage,
        BuiltinBootApp::Terminal,
        BuiltinBootApp::ComposeApp,
        BuiltinBootApp::CranVr,
        BuiltinBootApp::Installer,
    ] {
        assert_eq!(native_builtin_app_id(app), format!("native_{}", app.id()));
    }

    // 7. Exhaustive Launcher grid & list navigation parity
    for sections in [
        &[0usize, 0][..],
        &[1][..],
        &[6, 11][..],
        &[7, 11][..],
        &[13, 11][..],
        &[3, 0, 8, 2][..],
    ] {
        let total: usize = sections.iter().sum();
        for cols in [1usize, 3, 6] {
            for from in [None].into_iter().chain((0..=total + 1).map(Some)) {
                for step in [
                    LauncherStep::Left,
                    LauncherStep::Right,
                    LauncherStep::Up,
                    LauncherStep::Down,
                ] {
                    assert_eq!(
                        step_launcher_grid(sections, cols, from, step),
                        reference_board_grid_step(sections, cols, from, step),
                        "mismatch for sections={sections:?} cols={cols} from={from:?} step={step:?}"
                    );
                }
            }
        }
    }
    assert_eq!(step_launcher_list(0, None, LauncherStep::Down), None);
    assert_eq!(step_launcher_list(5, None, LauncherStep::Down), Some(0));
    assert_eq!(step_launcher_list(5, Some(0), LauncherStep::Left), Some(0));
    assert_eq!(step_launcher_list(5, Some(4), LauncherStep::Right), Some(4));
    assert_eq!(step_launcher_list(5, Some(2), LauncherStep::Up), Some(1));
    assert_eq!(step_launcher_list(5, Some(2), LauncherStep::Down), Some(3));
    assert_eq!(step_launcher_list(5, Some(5), LauncherStep::Down), None);
    assert_ne!(fnv1a_64_bytes(b"abc"), fnv1a_64_bytes(b"abd"));

    // 8. Interactive draft reuse & zero-copy ELF move
    let mut draft = Some(String::with_capacity(64));
    let ptr_before = draft.as_ref().unwrap().as_ptr();
    assign_opt_string_reusing_capacity(&mut draft, "hello world");
    assert_eq!(draft.as_deref(), Some("hello world"));
    assert_eq!(draft.as_ref().unwrap().as_ptr(), ptr_before);

    let elf_payload = vec![0x7f, b'E', b'L', b'F', 2, 1, 1, 0];
    let elf_ptr = elf_payload.as_ptr();
    let mut out_files = vec![
        (String::from(".vm_log.txt"), b"build log".to_vec()),
        (String::from("app.elf"), elf_payload),
    ];
    assert!(take_named_output_bytes(&mut out_files, ".vm_log.txt").is_err());
    assert!(take_named_output_bytes(&mut out_files, ".vm_status.txt").is_err());
    assert!(take_named_output_bytes(&mut out_files, "missing.elf").is_err());
    let moved = take_named_output_bytes(&mut out_files, "app.elf").expect("take app.elf");
    assert_eq!(moved.as_ptr(), elf_ptr);

    // 9. ZIM path helpers + UTF-8 borrow + capacity hints
    let mut z = String::from("Z|");
    append_zim_ext4_dir_into(&mut z, 2, "/kiwix");
    assert_eq!(z, "Z|vol2:/kiwix");
    write_zim_ext4_dir_into(&mut z, 2, "/kiwix");
    assert_eq!(z, "vol2:/kiwix");

    z = String::from("Z|");
    append_zim_ext4_file_into(&mut z, 0, "/", "wiki.zim");
    assert_eq!(z, "Z|vol0:/wiki.zim");
    write_zim_ext4_file_into(&mut z, 1, "/zim", "docs.zim");
    assert_eq!(z, "vol1:/zim/docs.zim");

    z = String::from("Z|");
    append_zim_ntfs_dir_into(&mut z, 3, "/kiwix");
    assert_eq!(z, "Z|/ntfs3/kiwix");
    write_zim_ntfs_dir_into(&mut z, 3, "/zim");
    assert_eq!(z, "/ntfs3/zim");

    z = String::from("Z|");
    append_zim_ntfs_file_into(&mut z, "/ntfs0/zim", "a.zim");
    assert_eq!(z, "Z|/ntfs0/zim/a.zim");
    write_zim_ntfs_file_into(&mut z, "/ntfs0/zim", "a.zim");
    assert_eq!(z, "/ntfs0/zim/a.zim");

    z = String::from("Z|");
    append_zim_home_sub_into(&mut z, "alice", "/Downloads");
    assert_eq!(z, "Z|/home/alice/Downloads");
    write_zim_home_sub_into(&mut z, "alice", "/Downloads");
    assert_eq!(z, "/home/alice/Downloads");

    let valid_html = b"<h1>Hello</h1>";
    let mut html_scratch = String::with_capacity(64);
    let borrowed = borrow_or_decode_utf8_lossy(valid_html, &mut html_scratch);
    assert_eq!(borrowed.as_ptr(), valid_html.as_ptr());
    let invalid_html = b"<p>bad\xFFbyte</p>";
    let decoded = borrow_or_decode_utf8_lossy(invalid_html, &mut html_scratch);
    assert_eq!(decoded, "<p>bad\u{FFFD}byte</p>");
    assert!(zim_catalog_json_capacity(4) >= 64 + 4 * 320);
    assert!(zim_catalog_text_capacity(4) >= 64 + 4 * 192);
    assert!(zim_hits_json_capacity(8, 12, 10) >= 128);
    assert!(zim_hits_text_capacity(8, 12, 10) >= 96);
    assert!(zim_article_json_capacity(10, 10, 10, 10, 1000) >= 1200);
}

#[test]
fn test_adversarial_fail_closed_probes_over_650() {
    let mut probes = 0usize;

    // 1. Malformed JSON strings (control chars 0x00..0x20, bad escapes, lone surrogates, unclosed)
    for ctrl in 0u8..0x20 {
        let mut s = String::from("{\"op\":\"a");
        s.push(ctrl as char);
        s.push_str("\"}");
        assert_eq!(parse_json_object(&s).unwrap_err(), JsonError::InvalidJson);
        assert_eq!(
            parse_installer_request_json(&s).unwrap_err(),
            "invalid JSON"
        );
        probes += 2;
    }

    let invalid_json_cases = [
        "",
        "   ",
        "{",
        "}",
        "{,}",
        "{\"a\":1,}",
        "{\"a\":}",
        "{a:1}",
        "{\"a\" 1}",
        "{\"a\":01}",
        "{\"a\":-01}",
        "{\"a\":-}",
        "{\"a\":1.}",
        "{\"a\":.5}",
        "{\"a\":1e}",
        "{\"a\":1e+}",
        "{\"a\":+1}",
        "{\"a\":NaN}",
        "{\"a\":Infinity}",
        "{\"a\":tru}",
        "{\"a\":fals}",
        "{\"a\":nul}",
        "{\"a\":true} trailing",
        "{\"a\":\"unclosed}",
        "{\"a\":\"\\x20\"}",
        "{\"a\":\"\\u123\"}",
        "{\"a\":\"\\uZZZZ\"}",
        "{\"a\":\"\\uD800\"}",
        "{\"a\":\"\\uDC00\"}",
        "{\"a\":\"\\uD800\\u0041\"}",
        "{\"a\":\"\\uD800\\n\"}",
        "[1,2,]",
        "{\"a\":[1,]}",
        "{\"a\":{\"b\":1,}}",
    ];
    for &bad in &invalid_json_cases {
        assert_eq!(
            parse_json_object(bad).unwrap_err(),
            JsonError::InvalidJson,
            "expected InvalidJson for {bad:?}"
        );
        assert_eq!(
            parse_installer_request_json(bad).unwrap_err(),
            "invalid JSON"
        );
        probes += 2;
    }

    // 2. Valid non-object JSON roots -> NotAnObject / "missing package name"
    for &root in [
        "null",
        "true",
        "false",
        "0",
        "-42",
        "3.14",
        "\"hello\"",
        "[]",
        "[1,{\"a\":2}]",
    ]
    .iter()
    {
        assert_eq!(
            parse_json_object(root).unwrap_err(),
            JsonError::NotAnObject,
            "expected NotAnObject for {root:?}"
        );
        assert_eq!(
            parse_installer_request_json(root).unwrap_err(),
            "missing package name"
        );
        probes += 2;
    }

    // 3. Deep nesting DoS defense (depths 65..120)
    for depth in 65..120 {
        let mut s = String::with_capacity(depth * 2 + 8);
        s.push_str("{\"a\":");
        for _ in 0..depth {
            s.push('[');
        }
        for _ in 0..depth {
            s.push(']');
        }
        s.push('}');
        assert_eq!(parse_json_object(&s).unwrap_err(), JsonError::InvalidJson);
        probes += 1;
    }

    // 4. Wide objects (>24 keys spilling cleanly to Vec) + last-wins lookup
    for width in 25..65 {
        let mut s = String::from("{");
        for i in 0..width {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&format!("\"k{i}\":{i}"));
        }
        s.push_str(",\"k0\":9999}");
        let obj = parse_json_object(&s).expect("wide object parses cleanly");
        assert_eq!(obj.len(), width + 1);
        assert_eq!(obj.get_u64("k0"), Some(Ok(9999)));
        assert_eq!(
            obj.get_u64(&format!("k{}", width - 1)),
            Some(Ok((width - 1) as u64))
        );
        probes += 1;
    }

    // 5. Type confusion probes on u64 / bool / str / array / files map
    let typed = parse_json_object(
        r#"{"neg":-1,"flt":1.0,"exp":1e2,"ovf":18446744073709551616,"zero":0,"max":18446744073709551615,"s":"1","b":true,"n":null,"arr":[1,"ok"],"not_arr":42,"bad_files":{"ok":"hi","bad":123}}"#,
    )
    .expect("typed JSON");
    assert_eq!(typed.get_u64("neg"), Some(Err(())));
    assert_eq!(typed.get_u64("flt"), Some(Err(())));
    assert_eq!(typed.get_u64("exp"), Some(Err(())));
    assert_eq!(typed.get_u64("ovf"), Some(Err(())));
    assert_eq!(typed.get_u64("zero"), Some(Ok(0)));
    assert_eq!(typed.get_u64("max"), Some(Ok(u64::MAX)));
    assert_eq!(typed.get_u64("s"), Some(Err(())));
    assert_eq!(typed.get_u64("b"), Some(Err(())));
    assert_eq!(typed.get_u64("n"), Some(Err(())));
    assert_eq!(typed.get_bool("s"), Some(Err(())));
    assert_eq!(typed.get_bool("n"), Some(Err(())));
    assert_eq!(typed.get_str("max"), Some(Err(())));
    assert_eq!(typed.get_str("n"), Some(Err(())));
    assert_eq!(
        typed.visit_string_array("not_arr", |_| {}),
        Err(JsonArrayVisitError::NotAnArray)
    );
    assert_eq!(
        typed.visit_string_array("arr", |_| {}),
        Err(JsonArrayVisitError::NonStringElement)
    );
    assert_eq!(
        typed.visit_patch_files_object("not_arr", |_, _| {}),
        Err(JsonPatchFilesError::NotAnObject)
    );
    assert_eq!(
        typed.visit_patch_files_object("bad_files", |_, _| {}),
        Err(JsonPatchFilesError::InvalidValue {
            key: Cow::Borrowed("bad")
        })
    );
    probes += 17;

    // 6. Adversarial Steam ACF manifests (200 probes: random/broken quotes, invalid UTF-8, partial)
    let mut name_buf = String::new();
    let mut dir_buf = String::new();
    for b in 0u8..=200 {
        let mut raw = vec![b, b'"', b'n', b'a', b'm', b'e', b'"', b'\t'];
        if b % 3 == 0 {
            raw.extend_from_slice(b"\"Game\"\n\"installdir\"\t\"Dir\"");
            let ok = extract_steam_acf_fields_into(&raw, &mut name_buf, &mut dir_buf);
            if b == b'"' || b == b'\n' {
                let _ = ok;
            } else {
                assert!(ok, "valid line probe {b}");
            }
        } else {
            raw.extend_from_slice(b"\"OnlyName\"\n");
            assert!(!extract_steam_acf_fields_into(
                &raw,
                &mut name_buf,
                &mut dir_buf
            ));
        }
        probes += 1;
    }

    // 7. Adversarial launcher grid & list edge cases (250+ probes)
    assert_eq!(
        step_launcher_grid(&[usize::MAX, 1], 6, Some(0), LauncherStep::Down),
        None
    );
    assert_eq!(
        step_launcher_grid(&[5], 0, Some(0), LauncherStep::Right),
        None
    );
    for len in 0usize..25 {
        for from in [None, Some(0), Some(len), Some(usize::MAX)] {
            for step in [
                LauncherStep::Left,
                LauncherStep::Right,
                LauncherStep::Up,
                LauncherStep::Down,
            ] {
                let res = step_launcher_list(len, from, step);
                if len == 0 || matches!(from, Some(x) if x >= len) {
                    assert_eq!(res, None);
                } else {
                    assert!(res.unwrap() < len);
                }
                probes += 1;
            }
        }
    }

    assert!(
        probes >= 650,
        "expected >= 650 adversarial probes, ran {probes}"
    );
}

#[test]
fn test_steady_state_zero_alloc_over_10000_ops() {
    verify_allocator_canary();

    let dev_payload = r#"{"op":"driver.trial","name":"usb_uvc","revision":3,"build_id":17,"source_sha256":"0000000000000000000000000000000000000000000000000000000000000000"}"#;
    let inst_payload = r#"{"package":"keepassxc","source":"official","target_container":"work","web":true,"gpu":true,"audio":false,"persistent_home":true,"auto_clipboard":false}"#;
    let acf_bytes = b"\"AppState\"\n{\n\t\"appid\"\t\"12345\"\n\t\"name\"\t\"Demo Game\"\n\t\"installdir\"\t\"DemoGame\"\n}\n";
    let auth_sha = [0x42u8; 32];
    let mut ledger = DevLedger::new();
    let _ = ledger.record_receipt_id(NewReceipt {
        timestamp_ns: 99,
        op: DevOp::BuildSubmit,
        caller: DevCaller::User,
        ok: true,
        policy_denied: false,
        subject: "build:1",
        input_sha256: Some([0x22; 32]),
        artifact_sha256: Some([0x33; 32]),
        parent_receipt_id: None,
        detail: "ok",
    });
    let head = ledger.chain_head_hash();
    let anchor = ledger.chain_anchor_hash();
    let pci = [DevPciDeviceView {
        bus: 0,
        dev: 2,
        func: 0,
        vendor: 0x8086,
        device: 0x1234,
        class: 3,
        subclass: 0,
        prog_if: 0,
        class_name: "VGA",
    }];
    let usb = [DevUsbDeviceView {
        vendor: 0x1234,
        product: 0x5678,
        port: 1,
        speed: 3,
        dev_class: 3,
        dev_subclass: 1,
        dev_proto: 1,
    }];
    let med = [DevMediatedUsbView {
        instance_id: 1,
        vendor_id: 0x1234,
        product_id: 0x5678,
        interface: 0,
        class: 0xe,
        subclass: 1,
        protocol: 0,
    }];
    let snap_hits = [DevSnapshotHitView {
        snapshot_id: 1,
        path: "a.rs",
        line: 5,
        excerpt: "fn x() {}",
    }];
    let doc_hits = [DevDocHitView {
        archive: "wiki.zim",
        title: "Rust",
        path: "C/Rust",
    }];

    let mut out = String::with_capacity(4096);
    let mut name_buf = String::with_capacity(64);
    let mut dir_buf = String::with_capacity(64);
    let mut draft = Some(String::with_capacity(128));
    let mut html_scratch = String::with_capacity(128);
    let valid_html = b"<h1>Title</h1><p>Content</p>";
    let invalid_html = b"<h1>Bad\xFFUtf8</h1>";

    // Warm buffers once
    let obj0 = parse_json_object(dev_payload).unwrap();
    obj0.write_with_source_sha256_into(Some(&auth_sha), &mut out);
    let _ = extract_steam_acf_fields_into(acf_bytes, &mut name_buf, &mut dir_buf);
    let _ = borrow_or_decode_utf8_lossy(invalid_html, &mut html_scratch);

    let (checksum, counts) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..10_000usize {
            let obj = parse_json_object(black_box(dev_payload)).unwrap();
            acc = acc.wrapping_add(obj.get_u64("build_id").unwrap().unwrap() as usize);
            obj.write_with_source_sha256_into(Some(&auth_sha), &mut out);
            acc = acc.wrapping_add(out.len());

            let inst = parse_installer_request_json(black_box(inst_payload)).unwrap();
            acc = acc.wrapping_add(inst.package.len());

            write_dev_status_json_into(
                &mut out,
                &DevStatusJsonView {
                    store_error: None,
                    chain_valid: true,
                    chain_head_hash: &head,
                    chain_anchor_id: ledger.chain_anchor_id(),
                    generation: ledger.generation(),
                    active_bank: Some(0),
                    receipts_count: ledger.receipts().len(),
                    snapshots_count: 1,
                    build_busy: false,
                    test_busy: false,
                    allocated_bytes: 0,
                    policy: AutonomyPolicy::default(),
                },
            );
            acc = acc.wrapping_add(out.len());

            write_dev_receipts_json_into(
                &mut out,
                &DevReceiptsJsonView {
                    chain_valid: true,
                    chain_anchor_id: ledger.chain_anchor_id(),
                    chain_anchor_hash: &anchor,
                    chain_head_hash: &head,
                    generation: ledger.generation(),
                    receipts: ledger.receipts(),
                },
            );
            acc = acc.wrapping_add(out.len());

            write_dev_hardware_inspect_json_into(
                &mut out,
                &DevHardwareInspectHeader {
                    receipt_id: 1,
                    iommu_hw_present: true,
                    iommu_pci_isolatable: true,
                    active_boot_slot: "slot_a",
                },
                pci,
                usb,
                med,
            );
            acc = acc.wrapping_add(out.len());

            write_dev_source_search_json_into(&mut out, 2, "fn", snap_hits, doc_hits);
            acc = acc.wrapping_add(out.len());

            write_dev_source_patch_json_into(&mut out, 3, 2, Some(1), &auth_sha, ["a.rs", "b.rs"]);
            acc = acc.wrapping_add(out.len());

            write_dev_cancel_detail_into(&mut out, "build", i as u64);
            acc = acc.wrapping_add(out.len());

            write_dev_field_colon_err_into(&mut out, "source_sha256", "bad");
            acc = acc.wrapping_add(out.len());

            let _ =
                extract_steam_acf_fields_into(black_box(acf_bytes), &mut name_buf, &mut dir_buf);
            acc = acc.wrapping_add(name_buf.len() + dir_buf.len());

            acc = acc.wrapping_add(
                step_launcher_grid(&[9, 11], 6, Some(i % 20), LauncherStep::Down).unwrap_or(0),
            );
            acc = acc
                .wrapping_add(step_launcher_list(12, Some(i % 12), LauncherStep::Up).unwrap_or(0));
            acc = acc.wrapping_add(fnv1a_64_bytes(b"firefox") as usize);

            assign_opt_string_reusing_capacity(&mut draft, "typing text");
            acc = acc.wrapping_add(draft.as_ref().unwrap().len());

            write_zim_ext4_dir_into(&mut out, 0, "/kiwix");
            write_zim_ext4_file_into(&mut out, 0, "/kiwix", "wiki.zim");
            write_zim_ntfs_dir_into(&mut out, 1, "/zim");
            write_zim_ntfs_file_into(&mut out, "/ntfs1/zim", "docs.zim");
            write_zim_home_sub_into(&mut out, "user", "/Downloads");
            acc = acc.wrapping_add(out.len());

            let s1 = borrow_or_decode_utf8_lossy(valid_html, &mut html_scratch);
            acc = acc.wrapping_add(s1.len());
            let s2 = borrow_or_decode_utf8_lossy(invalid_html, &mut html_scratch);
            acc = acc.wrapping_add(s2.len());
        }
        acc
    });
    assert!(checksum > 0);
    assert_eq!(
        counts,
        (0, 0, 0),
        "steady-state hot paths must perform 0 allocations over 10,000 ops, got {counts:?}"
    );
}

fn bench_abab(
    name: &str,
    iters: usize,
    mut baseline: impl FnMut() -> usize,
    mut optimized: impl FnMut() -> usize,
) {
    let iters = if cfg!(debug_assertions) {
        iters.min(32)
    } else {
        iters
    };
    let (_, base_alloc) = measure_allocs(&mut baseline);
    let (_, opt_alloc) = measure_allocs(&mut optimized);

    let mut base_ns = [0u128; 2];
    let mut opt_ns = [0u128; 2];
    for round in 0..2 {
        let t0 = Instant::now();
        let mut acc_a = 0usize;
        for _ in 0..iters {
            acc_a = acc_a.wrapping_add(baseline());
        }
        black_box(acc_a);
        base_ns[round] = t0.elapsed().as_nanos();

        let t1 = Instant::now();
        let mut acc_b = 0usize;
        for _ in 0..iters {
            acc_b = acc_b.wrapping_add(optimized());
        }
        black_box(acc_b);
        opt_ns[round] = t1.elapsed().as_nanos();
    }
    let b_avg = (base_ns[0] + base_ns[1]) as f64 / 2.0 / iters as f64;
    let o_avg = (opt_ns[0] + opt_ns[1]) as f64 / 2.0 / iters as f64;
    let speedup = b_avg / o_avg.max(0.001);
    println!(
        "ABAB {name:<34} | base={b_avg:8.1} ns/op allocs={:?} | opt={o_avg:8.1} ns/op allocs={:?} | speedup={speedup:5.2}x",
        base_alloc, opt_alloc
    );
}

#[test]
fn test_paired_abab_release_hotpaths() {
    verify_allocator_canary();

    // 1. dev_loop zero-DOM parse + source_sha256 rewrite
    let dev_req = r#"{"op":"driver.trial","name":"usb_uvc","revision":4,"build_id":29,"artifact":"usb_uvc.elf","source_sha256":"0000000000000000000000000000000000000000000000000000000000000000"}"#;
    let auth_sha = [0x5Au8; 32];
    let mut rewrite_buf = String::with_capacity(512);
    bench_abab(
        "dev_op_json_parse_rewrite",
        20_000,
        || {
            let map = legacy_dom_parse_flat_object(black_box(dev_req)).unwrap();
            let mut body = String::with_capacity(256);
            body.push('{');
            let mut first = true;
            for (k, v) in &map {
                if k == "source_sha256" {
                    continue;
                }
                if !first {
                    body.push(',');
                }
                first = false;
                body.push('"');
                body.push_str(k);
                body.push_str("\":");
                body.push_str(v);
            }
            body.push_str(",\"source_sha256\":\"");
            write_hex32_lower_into(&mut body, &auth_sha);
            body.push_str("\"}");
            black_box(body.len())
        },
        || {
            let obj = parse_json_object(black_box(dev_req)).unwrap();
            let bid = obj.get_u64("build_id").unwrap().unwrap();
            obj.write_with_source_sha256_into(Some(&auth_sha), &mut rewrite_buf);
            black_box(rewrite_buf.len() + bid as usize)
        },
    );

    // 2. app_installer HTTP install request JSON parse
    let inst_req = r#"{"package":"libreoffice-fresh","source":"official","target_container":"office","web":true,"gpu":true,"audio":true,"persistent_home":true,"auto_clipboard":false}"#;
    bench_abab(
        "installer_http_json_parse",
        30_000,
        || {
            let map = legacy_dom_parse_flat_object(black_box(inst_req)).unwrap();
            let pkg = map.get("package").map(String::len).unwrap_or(0);
            let src = map.get("source").map(String::len).unwrap_or(0);
            let web = map.get("web").is_some_and(|v| v == "true") as usize;
            black_box(pkg + src + web)
        },
        || {
            let spec = parse_installer_request_json(black_box(inst_req)).unwrap();
            black_box(
                spec.package.len() + spec.source.as_deref().map_or(0, str::len) + spec.web as usize,
            )
        },
    );

    // 3. app_registry Steam ACF manifest extraction (8 KiB manifest with invalid UTF-8 in footer)
    let mut big_acf = Vec::with_capacity(8192);
    big_acf.extend_from_slice(b"\"AppState\"\n{\n");
    for i in 0..80 {
        big_acf.extend_from_slice(format!("\t\"depot_{i}\"\t\t\"{}\"\n", i * 1000).as_bytes());
    }
    big_acf.extend_from_slice(b"\t\"name\"\t\t\"Half-Life: Alyx\"\n");
    big_acf.extend_from_slice(b"\t\"installdir\"\t\t\"Half-Life Alyx\"\n");
    for i in 0..160 {
        big_acf.extend_from_slice(format!("\t\"extra_{i}\"\t\t\"payload_{i}_value\"\n").as_bytes());
    }
    big_acf.extend_from_slice(b"\t\"comment\"\t\t\"legacy \xFF byte\"\n}\n");
    let mut acf_name = String::with_capacity(64);
    let mut acf_dir = String::with_capacity(64);
    bench_abab(
        "steam_acf_8k_extract",
        10_000,
        || {
            let text = String::from_utf8_lossy(black_box(&big_acf));
            let n = parse_vdf_value_borrowed(&text, "name")
                .map(String::from)
                .unwrap();
            let d = parse_vdf_value_borrowed(&text, "installdir")
                .map(String::from)
                .unwrap();
            black_box(n.len() + d.len())
        },
        || {
            assert!(extract_steam_acf_fields_into(
                black_box(&big_acf),
                &mut acf_name,
                &mut acf_dir
            ));
            black_box(acf_name.len() + acf_dir.len())
        },
    );

    // 4. launcher empty-query grid arrow navigation
    bench_abab(
        "launcher_grid_arrow_step",
        50_000,
        || {
            let next =
                reference_board_grid_step(black_box(&[13, 11]), 6, Some(7), LauncherStep::Down);
            black_box(next.unwrap_or(0))
        },
        || {
            let next = step_launcher_grid(black_box(&[13, 11]), 6, Some(7), LauncherStep::Down);
            black_box(next.unwrap_or(0))
        },
    );

    // 5. interactive draft edit + 64 KiB ELF output extraction
    let mut base_draft = Some(String::from("previous draft text line"));
    let mut draft_opt = Some(String::with_capacity(128));
    let sample_elf = vec![0x7fu8; 64 * 1024];
    bench_abab(
        "interactive_draft_keystroke",
        100_000,
        || {
            base_draft = Some(String::from(black_box("updated draft text while typing")));
            black_box(base_draft.as_ref().unwrap().len())
        },
        || {
            assign_opt_string_reusing_capacity(
                &mut draft_opt,
                black_box("updated draft text while typing"),
            );
            black_box(draft_opt.as_ref().unwrap().len())
        },
    );
    let base_files = vec![(String::from("app.elf"), sample_elf.clone())];
    let mut opt_files = vec![(String::from("app.elf"), sample_elf)];
    bench_abab(
        "interactive_64k_elf_take",
        10_000,
        || {
            let copied = cranos_runtime::builder::select_named_output(&base_files, "app.elf")
                .unwrap()
                .to_vec();
            let copied = black_box(copied);
            let len = copied.len() + usize::from(copied[0]);
            drop(black_box(copied));
            len
        },
        || {
            let moved = take_named_output_bytes(&mut opt_files, "app.elf").unwrap();
            let moved = black_box(moved);
            let len = moved.len() + usize::from(moved[0]);
            opt_files.push((String::from("app.elf"), moved));
            len
        },
    );

    // 6. ZIM article JSON pre-sizing + UTF-8 HTML borrow (realistic HTML with quoted attributes)
    let html_article = "<p class=\"lead\">Hello</p>".repeat(500);
    let html_bytes = html_article.as_bytes();
    let mut html_scratch = String::with_capacity(64);
    let art_view = ZimArticleJsonView {
        archive: "wikipedia_en_all.zim",
        path: "C/Rust_(programming_language)",
        title: "Rust (programming language)",
        mime: "text/html",
        total_chars: html_article.len(),
        offset: 0,
        content: &html_article,
    };
    bench_abab(
        "zim_article_12k_json_presized",
        5_000,
        || {
            let mut out = String::new();
            let lossy = String::from_utf8_lossy(black_box(html_bytes));
            write_zim_article_json_into(&mut out, &art_view, 420);
            black_box(out.len() + lossy.len())
        },
        || {
            let mut out = String::with_capacity(zim_article_json_capacity(
                art_view.archive.len(),
                art_view.path.len(),
                art_view.title.len(),
                art_view.mime.len(),
                art_view.content.len(),
            ));
            let borrowed = borrow_or_decode_utf8_lossy(black_box(html_bytes), &mut html_scratch);
            write_zim_article_json_into(&mut out, &art_view, 420);
            black_box(out.len() + borrowed.len())
        },
    );

    // 7. dev_loop hardware.inspect JSON streaming into reusable buffer
    let pci: Vec<DevPciDeviceView<'_>> = (0..12)
        .map(|i| DevPciDeviceView {
            bus: i as u8,
            dev: 0,
            func: 0,
            vendor: 0x10de,
            device: 0x2200 + i as u16,
            class: 0x03,
            subclass: 0x00,
            prog_if: 0x00,
            class_name: "Display controller",
        })
        .collect();
    let usb = [DevUsbDeviceView {
        vendor: 0x046d,
        product: 0xc52b,
        port: 1,
        speed: 3,
        dev_class: 3,
        dev_subclass: 1,
        dev_proto: 2,
    }];
    let med = [DevMediatedUsbView {
        instance_id: 1,
        vendor_id: 0x1234,
        product_id: 0x5678,
        interface: 0,
        class: 0x0e,
        subclass: 1,
        protocol: 0,
    }];
    let mut hw_buf = String::with_capacity(2048);
    let bench_hw_hdr = DevHardwareInspectHeader {
        receipt_id: 42,
        iommu_hw_present: true,
        iommu_pci_isolatable: true,
        active_boot_slot: "slot_a",
    };
    bench_abab(
        "dev_hardware_inspect_json",
        10_000,
        || {
            let mut out = String::new();
            write_dev_hardware_inspect_json_into(
                &mut out,
                &bench_hw_hdr,
                pci.iter().copied(),
                usb,
                med,
            );
            black_box(out.len())
        },
        || {
            write_dev_hardware_inspect_json_into(
                &mut hw_buf,
                &bench_hw_hdr,
                pci.iter().copied(),
                usb,
                med,
            );
            black_box(hw_buf.len())
        },
    );
}
