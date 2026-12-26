use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::block_volume::Id as BlockVolumeId;
use cranos_runtime::compose_shell_files_hotpath::ComposeEasingKind;
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    BuilderReceiptOutcome, CompactVolName, ComposeSlotIndex, QMD_PROF_INLINE_CAP, QmdProfTable,
    Qwen4GraphSlotKey, SidebarRootsCursor, compose_cubic_bezier_y, compose_eval_easing,
    compose_hsv_to_rgba, compose_ink_is_dark, compose_next_node_key, files_last_name,
    first_sidebar_volume_root, is_valid_arch_package_name, parse_builder_receipt_json,
    parse_compose_hex_color, push_i64_dec, push_u32_dec, qwen4_moe_launch_grid,
    qwen4_qsa_sparse_params, sanitize_receipt_error_into, scan_arch_official_results,
    scan_aur_rpc_results, select_qwen4_graph_slot, shell_banner_rows, shell_battery_level_index,
    shell_wallpaper_band_rows, validate_compose_app_name, vfs_ancestor_folder,
    vfs_checked_read_end, vfs_pack_two_bases, vfs_path_buf_capacity, vfs_slice_bounds,
    vfs_split_parent_name, vfs_stat_reply_flags, vram_slab_align_alloc,
    write_block_volume_id_debug_into, write_compose_action_grant_err_into,
    write_compose_app_list_into, write_compose_app_not_found_into,
    write_compose_cannot_call_method_into, write_compose_cannot_read_field_into,
    write_compose_control_not_found_into, write_compose_missing_arg_into,
    write_compose_missing_brush_arg_into, write_compose_only_during_composition_into,
    write_compose_sensor_grant_err_into, write_compose_unknown_action_into,
    write_compose_unknown_field_into, write_compose_unknown_method_into,
    write_compose_unknown_ns_field_into, write_compose_unknown_ns_method_into,
    write_compose_unknown_sensor_into, write_dense_cols_err_into, write_dense_group_cols_err_into,
    write_files_place_tag_into, write_installer_added_no_app_ok_into,
    write_installer_already_installing_err_into, write_installer_builder_missing_disk_err_into,
    write_installer_builder_row_into, write_installer_cannot_install_err_into,
    write_installer_cfg_reject_err_into, write_installer_cfg_update_failed_err_into,
    write_installer_containers_changed_err_into, write_installer_invalid_pkg_err_into,
    write_installer_no_result_err_into, write_installer_not_built_err_into,
    write_installer_not_in_container_err_into, write_installer_starting_storage_status_into,
    write_installer_stopping_err_into, write_numbered_program_name_into, write_q8_len_err_into,
    write_qwen4_invalid_batch_err_into, write_qwen4_invalid_commit_err_into,
    write_qwen4_vram_insufficient_err_into, write_scoped_i64_key_into,
    write_shell_ram_programs_warning_into, write_shell_unsaved_files_warning_into,
    write_shortcut_modifiers_into, write_vram_slab_overflow_err_into,
};
use cranos_runtime::nvgpu_host_hotpath::{QmdProfKernel, write_qmd_prof_json_into};

struct CountingAlloc;

thread_local! {
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
        let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(layout.size())));
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
        let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(layout.size())));
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = REALLOC_COUNT.try_with(|r| r.set(r.get().wrapping_add(1)));
        let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
        let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(new_size)));
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn touch_tls() {
    ALLOC_COUNT.with(|c| c.set(c.get()));
    ALLOC_BYTES.with(|b| b.set(b.get()));
    REALLOC_COUNT.with(|r| r.set(r.get()));
}

fn alloc_snapshot() -> (usize, usize, usize) {
    touch_tls();
    (
        ALLOC_COUNT.with(Cell::get),
        ALLOC_BYTES.with(Cell::get),
        REALLOC_COUNT.with(Cell::get),
    )
}

fn alloc_delta(before: (usize, usize, usize)) -> (usize, usize, usize) {
    let after = alloc_snapshot();
    (
        after.0.wrapping_sub(before.0),
        after.1.wrapping_sub(before.1),
        after.2.wrapping_sub(before.2),
    )
}

#[inline]
fn sample_bytes_tag(bytes: &[u8]) -> u64 {
    let len = bytes.len();
    let b0 = bytes.first().copied().unwrap_or(0) as u64;
    let bm = bytes.get(len / 2).copied().unwrap_or(0) as u64;
    let bl = bytes.last().copied().unwrap_or(0) as u64;
    ((len as u64) << 24) ^ (b0 << 16) ^ (bm << 8) ^ bl
}

#[test]
fn compose_rt_bit_exact() {
    let mut store: Vec<(String, u64)> = Vec::new();
    let mut index = ComposeSlotIndex::new();
    assert!(index.is_empty());
    assert_eq!(index.lookup("missing", |i| store[i].0.as_str()), None);

    for i in 0..256usize {
        let key = format!("row/{}/rem#{}", i / 4, i);
        let idx = store.len();
        store.push((key, i as u64 * 17 + 3));
        index.insert_index(idx, |j| store[j].0.as_str());
    }
    assert_eq!(index.len(), 256);
    for (expected_idx, (k, expected_val)) in store.iter().enumerate() {
        let got = index.lookup(k, |j| store[j].0.as_str());
        assert_eq!(got, Some(expected_idx));
        assert_eq!(store[got.unwrap()].1, *expected_val);
    }
    assert_eq!(index.lookup("row/999/rem#0", |j| store[j].0.as_str()), None);

    index.clear();
    store.clear();
    assert!(index.is_empty());
    store.push((String::from("after_clear"), 42));
    index.insert_index(0, |j| store[j].0.as_str());
    assert_eq!(
        index.lookup("after_clear", |j| store[j].0.as_str()),
        Some(0)
    );

    assert_eq!(
        parse_compose_hex_color("#38bdf8"),
        Ok([0x38, 0xbd, 0xf8, 0xff])
    );
    assert_eq!(
        parse_compose_hex_color("  #A78BFA80 "),
        Ok([0xa7, 0x8b, 0xfa, 0x80])
    );
    assert_eq!(
        parse_compose_hex_color("0f172a"),
        Ok([0x0f, 0x17, 0x2a, 0xff])
    );
    assert_eq!(parse_compose_hex_color("#12345g"), Err("invalid hex color"));
    assert_eq!(
        parse_compose_hex_color("#1234"),
        Err("hex color expects #RRGGBB or #RRGGBBAA")
    );

    for (h, s, v, a) in [
        (0.0f32, 1.0, 1.0, 1.0),
        (75.0, 0.5, 0.8, 0.6),
        (150.0, 0.9, 0.4, 1.0),
        (210.0, 0.7, 0.9, 0.3),
        (275.0, 0.6, 0.7, 1.0),
        (340.0, 0.8, 0.5, 0.9),
        (-30.0, 1.5, -0.2, 2.0),
    ] {
        let fast = compose_hsv_to_rgba(h, s, v, a);
        let hue = ((h % 360.0) + 360.0) % 360.0;
        let sc = s.clamp(0.0, 1.0);
        let vc = v.clamp(0.0, 1.0);
        let c = vc * sc;
        let x = c * (1.0 - (((hue / 60.0) % 2.0) - 1.0).abs());
        let m = vc - c;
        let (r, g, b) = if hue < 60.0 {
            (c, x, 0.0)
        } else if hue < 120.0 {
            (x, c, 0.0)
        } else if hue < 180.0 {
            (0.0, c, x)
        } else if hue < 240.0 {
            (0.0, x, c)
        } else if hue < 300.0 {
            (x, 0.0, c)
        } else {
            (c, 0.0, x)
        };
        assert_eq!(fast, [r + m, g + m, b + m, a.clamp(0.0, 1.0)]);
    }

    for kind in [
        ComposeEasingKind::Linear,
        ComposeEasingKind::Ease,
        ComposeEasingKind::EaseIn,
        ComposeEasingKind::EaseOut,
        ComposeEasingKind::EaseInOut,
        ComposeEasingKind::FastOutSlowIn,
    ] {
        let y0 = compose_eval_easing(kind, 0.0);
        let y5 = compose_eval_easing(kind, 0.5);
        let y1 = compose_eval_easing(kind, 1.0);
        assert!((y0 - 0.0).abs() < 1e-4);
        assert!((0.0..=1.0).contains(&y5));
        assert!((y1 - 1.0).abs() < 1e-4);
    }
    assert!(
        (compose_cubic_bezier_y(0.4, 0.0, 0.2, 1.0, 0.5)
            - compose_eval_easing(ComposeEasingKind::FastOutSlowIn, 0.5))
        .abs()
            < 1e-6
    );

    assert!(compose_ink_is_dark(1.0, 1.0, 1.0));
    assert!(!compose_ink_is_dark(0.0, 0.0, 0.0));

    let prefix = vec![String::from("list"), String::from("42")];
    let mut seq = 0u64;
    let k1 = compose_next_node_key(&mut seq, &prefix);
    let k2 = compose_next_node_key(&mut seq, &prefix);
    assert_eq!(seq, 2);
    assert_ne!(k1, k2);

    let mut buf = String::new();
    push_i64_dec(&mut buf, i64::MIN);
    assert_eq!(buf, i64::MIN.to_string());
    buf.clear();
    push_u32_dec(&mut buf, u32::MAX);
    assert_eq!(buf, u32::MAX.to_string());

    write_scoped_i64_key_into(&mut buf, &prefix, -99);
    assert_eq!(buf, "list/42/-99");
    write_scoped_i64_key_into(&mut buf, &[], 0);
    assert_eq!(buf, "0");

    assert_eq!(
        validate_compose_app_name("  demo_1-2.cp.cs "),
        Ok("demo_1-2")
    );
    assert!(validate_compose_app_name("").is_err());
    assert!(validate_compose_app_name("bad/name").is_err());

    write_compose_app_list_into(&mut buf, "showcase", &[]);
    assert_eq!(
        buf,
        "active: showcase\nsaved: (none; built-in 'showcase' available)"
    );
    write_compose_app_list_into(&mut buf, "calc", &[String::from("a"), String::from("b")]);
    assert_eq!(buf, "active: calc\nsaved (2): a, b");

    write_compose_app_not_found_into(&mut buf, "demo");
    assert_eq!(buf, format!("compose app '{}' not found", "demo"));
    write_compose_unknown_action_into(&mut buf, "bogus");
    assert_eq!(
        buf,
        format!(
            "unknown action '{}' (expected docs, run, check, list, open, remove, undo, query, spawn, invoke, actions, invoke_action)",
            "bogus"
        )
    );
    write_compose_sensor_grant_err_into(&mut buf, "cpu_temp");
    assert_eq!(
        buf,
        format!(
            "sensor read '{}' requires explicit ReadSensor grant",
            "cpu_temp"
        )
    );
    write_compose_action_grant_err_into(&mut buf, 77);
    assert_eq!(
        buf,
        format!("action {} requires explicit InvokeAction grant", 77)
    );
    write_compose_only_during_composition_into(&mut buf, "Column");
    assert_eq!(
        buf,
        format!("'{}' can only be called during composition", "Column")
    );
    write_compose_unknown_ns_method_into(&mut buf, "Color", "foo");
    assert_eq!(buf, format!("unknown Color.{}()", "foo"));
    write_compose_unknown_ns_field_into(&mut buf, "Alignment", "bar");
    assert_eq!(buf, format!("unknown Alignment.{}", "bar"));
    write_compose_missing_arg_into(&mut buf, "Modifier", "padding", 2);
    assert_eq!(buf, format!("Modifier.{}: missing arg {}", "padding", 2));
    write_compose_missing_brush_arg_into(&mut buf, "rect");
    assert_eq!(buf, format!("canvas.{}: missing color/brush", "rect"));
    write_compose_cannot_read_field_into(&mut buf, "x");
    assert_eq!(buf, format!("cannot read '.{}' on value", "x"));
    write_compose_unknown_field_into(&mut buf, "y");
    assert_eq!(buf, format!("unknown field '.{}'", "y"));
    write_compose_cannot_call_method_into(&mut buf, "m");
    assert_eq!(buf, format!("cannot call '.{}()' on value", "m"));
    write_compose_unknown_method_into(&mut buf, "z");
    assert_eq!(buf, format!("unknown method '.{}()'", "z"));
    write_compose_unknown_sensor_into(&mut buf, "gpu_pwr");
    assert_eq!(buf, format!("unknown sensor '{}'", "gpu_pwr"));
    write_compose_control_not_found_into(&mut buf, "Submit");
    assert_eq!(buf, format!("control '{}' not found", "Submit"));
}

#[test]
fn shell_ui_and_files_ui_bit_exact() {
    for p in 0..=100u8 {
        assert_eq!(shell_battery_level_index(p), (p + 12) / 25);
    }
    assert_eq!(shell_battery_level_index(255), ((255u16 + 12) / 25) as u8);

    assert_eq!(shell_banner_rows(0.0, 344.0), 1);
    assert_eq!(
        shell_banner_rows(300.0, 344.0),
        (300.0f32 / (344.0 - 80.0)) as usize + 1
    );
    assert_eq!(shell_wallpaper_band_rows(10, 100, 3, 4), (85, 110));
    assert_eq!(shell_wallpaper_band_rows(10, 100, 0, 0), (10, 10));

    let mut out = String::new();
    write_shell_ram_programs_warning_into(
        &mut out,
        &[String::from("Chrome"), String::from("Firefox")],
    );
    assert_eq!(
        out,
        "Chrome, Firefox will start new, because no disk has a place for the memory."
    );

    assert!(!write_shell_unsaved_files_warning_into(
        &mut out,
        "Editor",
        &[]
    ));
    assert!(write_shell_unsaved_files_warning_into(
        &mut out,
        "Editor",
        &[String::from("a.rs")]
    ));
    assert_eq!(
        out,
        "Editor keeps files only until the restart. You will lose a.rs."
    );
    assert!(write_shell_unsaved_files_warning_into(
        &mut out,
        "Editor",
        &[
            String::from("a.rs"),
            String::from("b.rs"),
            String::from("c.rs")
        ]
    ));
    assert_eq!(
        out,
        "Editor keeps files only until the restart. You will lose a.rs, b.rs, c.rs."
    );
    assert!(write_shell_unsaved_files_warning_into(
        &mut out,
        "Editor",
        &[
            String::from("a.rs"),
            String::from("b.rs"),
            String::from("c.rs"),
            String::from("d.rs"),
        ]
    ));
    assert_eq!(
        out,
        "Editor keeps files only until the restart. You will lose a.rs and 3 more files."
    );

    write_shortcut_modifiers_into(&mut out, true, false, true, true);
    assert_eq!(out, "Ctrl+Shift+Super+");
    write_shortcut_modifiers_into(&mut out, false, false, false, false);
    assert_eq!(out, "");

    write_numbered_program_name_into(&mut out, "Terminal", 7);
    assert_eq!(out, "Terminal #7");

    for hex in [
        "0102030405060708090a0b0c0d0e0f10",
        "ff00fe01fd02fc03fb04fa05f906f807",
        "deadbeefcafebabe0123456789abcdef",
    ] {
        let id = BlockVolumeId::parse(hex).unwrap();
        write_block_volume_id_debug_into(id, &mut out);
        assert_eq!(out, format!("{id:?}"));
    }

    assert_eq!(first_sidebar_volume_root([2, 1, 1, 1]), "/vol0");
    assert_eq!(first_sidebar_volume_root([0, 2, 1, 1]), "/ntfs0");
    assert_eq!(first_sidebar_volume_root([0, 0, 1, 1]), "/data0");
    assert_eq!(first_sidebar_volume_root([0, 0, 0, 1]), "/esp0");
    assert_eq!(first_sidebar_volume_root([0, 0, 0, 0]), "/ram");

    let mut cur = SidebarRootsCursor::new([2, 1, 1, 1]);
    let mut stack = [0u8; 24];
    let mut roots = Vec::new();
    while let Some(r) = cur.next_into(&mut stack) {
        roots.push(String::from(r));
    }
    assert_eq!(
        roots,
        vec!["/vol0", "/vol1", "/ntfs0", "/data0", "/esp0", "/ram"]
    );

    write_files_place_tag_into(&mut out, "/vol0/");
    assert_eq!(out, "files:place:vol0");
    write_files_place_tag_into(&mut out, "usb0:");
    assert_eq!(out, "files:place:usb0");
    assert_eq!(files_last_name("/vol0/home/notes.md"), "notes.md");
    assert_eq!(files_last_name("vol0:dir/sub/"), "sub");
    assert_eq!(files_last_name("/"), "/");
}

#[test]
fn app_installer_json_and_messages_bit_exact() {
    assert!(is_valid_arch_package_name("keepassxc-git"));
    assert!(is_valid_arch_package_name("g++14@2.0_test"));
    assert!(!is_valid_arch_package_name(""));
    assert!(!is_valid_arch_package_name("-bad"));
    assert!(!is_valid_arch_package_name("BadUpper"));

    let mut out = String::new();
    sanitize_receipt_error_into("err\n\t\x00line\r!", 8, &mut out);
    assert_eq!(out, "errline!");

    let official_json = br#"{
        "version": 2,
        "valid": true,
        "results": [
            {"pkgname": "firefox", "repo": "extra", "pkgver": "134.0", "pkgdesc": "Fast \"private\" browser\nwith GPU", "depends": ["gtk3", "nss"]},
            {"pkgname": "vlc", "pkgver": "3.0.21", "pkgdesc": "Media \u0050layer \uD83D\uDE80", "licenses": ["GPL"]},
            {"repo": "core", "pkgver": "1.0"},
            {"pkgname": "gimp", "repo": "extra", "pkgver": "3.0", "pkgdesc": "Image editor"}
        ]
    }"#;
    let mut official_hits = Vec::new();
    let count = scan_arch_official_results(official_json, 2, |n, r, v, d| {
        official_hits.push((n.to_owned(), r.to_owned(), v.to_owned(), d.to_owned()));
    });
    assert_eq!(count, 2);
    assert_eq!(
        official_hits,
        vec![
            (
                "firefox".to_owned(),
                "extra".to_owned(),
                "134.0".to_owned(),
                "Fast \"private\" browser\nwith GPU".to_owned()
            ),
            (
                "vlc".to_owned(),
                "extra".to_owned(),
                "3.0.21".to_owned(),
                "Media Player \u{1F680}".to_owned()
            ),
        ]
    );

    let aur_json = br#"{
        "version": 5,
        "type": "search",
        "resultcount": 3,
        "results": [
            {"ID": 1, "Name": "keepassxc-git", "Version": "2.7.9.r10", "Description": "KeePassXC from git", "NumVotes": 142, "Keywords": ["password"]},
            {"ID": 2, "Name": "neg-votes", "Version": "1.0", "Description": null, "NumVotes": -5},
            {"ID": 3, "Name": "float-votes", "Version": "1.1", "Description": "desc", "NumVotes": 12.5}
        ]
    }"#;
    let mut aur_hits = Vec::new();
    let aur_count = scan_aur_rpc_results(aur_json, 10, |n, v, d, votes| {
        aur_hits.push((n.to_owned(), v.to_owned(), d.to_owned(), votes));
    });
    assert_eq!(aur_count, 3);
    assert_eq!(
        aur_hits,
        vec![
            (
                "keepassxc-git".to_owned(),
                "2.7.9.r10".to_owned(),
                "KeePassXC from git".to_owned(),
                142
            ),
            ("neg-votes".to_owned(), "1.0".to_owned(), "".to_owned(), 0),
            (
                "float-votes".to_owned(),
                "1.1".to_owned(),
                "desc".to_owned(),
                0
            ),
        ]
    );

    let (mut prog, mut label, mut err) = (String::new(), String::new(), String::new());
    let ok = parse_builder_receipt_json(
        r#"{"package":"vlc","job_id":99,"ok":true,"program":"vlc","label":"VLC \"Media\""}"#,
        "vlc",
        99,
        &mut prog,
        &mut label,
        &mut err,
    );
    assert_eq!(
        ok,
        BuilderReceiptOutcome::Ok {
            has_program: true,
            has_label: true
        }
    );
    assert_eq!(prog, "vlc");
    assert_eq!(label, "VLC \"Media\"");

    let dict_ok = parse_builder_receipt_json(
        r#"{"package":"hunspell-en","job_id":7,"ok":true,"program":"","label":null}"#,
        "hunspell-en",
        7,
        &mut prog,
        &mut label,
        &mut err,
    );
    assert_eq!(
        dict_ok,
        BuilderReceiptOutcome::Ok {
            has_program: true,
            has_label: false
        }
    );
    assert_eq!(prog, "");
    assert_eq!(label, "");

    let fail = parse_builder_receipt_json(
        r#"{"package":"vlc","job_id":99,"ok":false,"error":"bad\n\tbuild"}"#,
        "vlc",
        99,
        &mut prog,
        &mut label,
        &mut err,
    );
    assert_eq!(fail, BuilderReceiptOutcome::BuildFailed);
    assert_eq!(err, "badbuild");

    assert_eq!(
        parse_builder_receipt_json(
            r#"{"package":"other","job_id":99,"ok":true}"#,
            "vlc",
            99,
            &mut prog,
            &mut label,
            &mut err
        ),
        BuilderReceiptOutcome::WrongInstall
    );
    assert_eq!(
        parse_builder_receipt_json("[1, 2, 3]", "vlc", 99, &mut prog, &mut label, &mut err),
        BuilderReceiptOutcome::WrongInstall
    );
    assert_eq!(
        parse_builder_receipt_json(
            r#"{"package":"vlc"} trailing"#,
            "vlc",
            99,
            &mut prog,
            &mut label,
            &mut err
        ),
        BuilderReceiptOutcome::BrokenJson
    );

    write_installer_invalid_pkg_err_into(&mut out, "BAD!");
    assert_eq!(out, format!("Invalid Arch/AUR package name '{}'", "BAD!"));
    write_installer_already_installing_err_into(&mut out, "vlc");
    assert_eq!(out, format!("Already installing '{}'.", "vlc"));
    write_installer_stopping_err_into(&mut out, "vlc");
    assert_eq!(
        out,
        format!(
            "Previous install of '{}' is still stopping. Try again in a moment.",
            "vlc"
        )
    );
    write_installer_starting_storage_status_into(&mut out, "vlc");
    assert_eq!(
        out,
        format!(
            "Starting the storage service for the install of '{}'.",
            "vlc"
        )
    );
    write_installer_not_built_err_into(&mut out, "chrome");
    assert_eq!(
        out,
        format!(
            "The installer did not build {}.img. Add the package on a host.",
            "chrome"
        )
    );
    write_installer_builder_missing_disk_err_into(&mut out, "vol0:/cranos/pkgbuilder.img");
    assert_eq!(
        out,
        format!(
            "LINUX.CFG lists pkgbuilder, but {} was not found on disk.",
            "vol0:/cranos/pkgbuilder.img"
        )
    );
    write_installer_containers_changed_err_into(&mut out, "vlc");
    assert_eq!(
        out,
        format!(
            "The containers changed at the start of the install. Install '{}' again.",
            "vlc"
        )
    );
    write_installer_cannot_install_err_into(&mut out, "vlc", "busy");
    assert_eq!(out, format!("Cannot install '{}': {}", "vlc", "busy"));
    write_installer_builder_row_into(&mut out, "pkgbuilder", "pkgbuilder", "Arch Package Builder");
    assert_eq!(
        out,
        format!(
            "{} {}+web {}",
            "pkgbuilder", "pkgbuilder", "Arch Package Builder"
        )
    );
    write_installer_no_result_err_into(&mut out, "eof");
    assert_eq!(
        out,
        format!("the builder ended without a result ({})", "eof")
    );
    write_installer_cfg_reject_err_into(&mut out, "full");
    assert_eq!(
        out,
        format!("LINUX.CFG cannot take the new entry: {}", "full")
    );
    write_installer_added_no_app_ok_into(&mut out, "ttf-dejavu", "chrome");
    assert_eq!(
        out,
        format!(
            "Added '{}' to {}.img. It has no application of its own.",
            "ttf-dejavu", "chrome"
        )
    );
    write_installer_cfg_update_failed_err_into(&mut out, "pkg_vlc", "ro");
    assert_eq!(
        out,
        format!(
            "Built '{}.img' but LINUX.CFG update failed: {}",
            "pkg_vlc", "ro"
        )
    );
    write_installer_not_in_container_err_into(&mut out, "vlc", "Media", "missing");
    assert_eq!(
        out,
        format!(
            "'{}' is not in the container '{}' yet: {}. Install again.",
            "vlc", "Media", "missing"
        )
    );
}

#[test]
fn vfs_ro_and_nvgpu_qwen4_bit_exact() {
    let inline = CompactVolName::from_str_inline("vol0");
    assert!(inline.is_inline());
    assert_eq!(&*inline, "vol0");
    let edge31 = CompactVolName::from_str_inline("1234567890123456789012345678901");
    assert!(edge31.is_inline());
    assert_eq!(edge31.as_str().len(), 31);
    let spill = CompactVolName::from_str_inline("12345678901234567890123456789012");
    assert!(!spill.is_inline());
    assert_eq!(spill.as_str().len(), 32);

    assert_eq!(vfs_stat_reply_flags(0xF0, true, true, 0x02, 0x04), 0xF6);
    assert_eq!(vfs_stat_reply_flags(0xFF, true, false, 0x02, 0x04), 0xFB);
    assert_eq!(vfs_stat_reply_flags(0xFF, false, true, 0x02, 0x04), 0xF9);
    assert_eq!(vfs_pack_two_bases(12, 34), 12 | (34 << 16));
    assert_eq!(vfs_ancestor_folder("/a/b/c/d/", 2), "/a/b");
    assert_eq!(vfs_ancestor_folder("/a", 5), "");
    assert_eq!(
        vfs_split_parent_name("/cranos/LINUX.CFG"),
        ("/cranos", "LINUX.CFG")
    );
    assert_eq!(vfs_split_parent_name("/LINUX.CFG"), ("/", "LINUX.CFG"));
    assert_eq!(vfs_split_parent_name("LINUX.CFG"), ("/", "LINUX.CFG"));
    assert_eq!(
        vfs_checked_read_end(1024, 4096, 64 * 1024 * 1024),
        Some(5120)
    );
    assert_eq!(vfs_checked_read_end(u64::MAX, 16, 64 * 1024 * 1024), None);
    assert_eq!(vfs_slice_bounds(100, 30, 50), (30, 80));
    assert_eq!(vfs_slice_bounds(100, 999, 50), (100, 100));
    assert_eq!(vfs_path_buf_capacity(20, 4096), 4148);

    // QmdProfTable inline + overflow bit-exact parity vs legacy Vec + write_qmd_prof_json_into.
    const KERNELS: [&str; 6] = [
        "q4_init_hc_b",
        "q4_hc_norm_q_b",
        "q4_mm_q4_b",
        "q4_gdn_step_b",
        "q4_qsa_attn_b",
        "q4_argmax_b",
    ];
    let mut table = QmdProfTable::new();
    let mut legacy: Vec<(&'static str, u64, u64)> = Vec::new();
    for i in 0..300usize {
        let name = KERNELS[i % KERNELS.len()];
        let delta = ((i as u64) * 37 + 11) * 100;
        table.record(name, delta);
        if let Some(ent) = legacy.iter_mut().find(|e| e.0 == name) {
            ent.1 += 1;
            ent.2 += delta;
        } else {
            legacy.push((name, 1, delta));
        }
    }
    let mut fast_json = String::new();
    table.write_json_into(&mut fast_json, true, true, 12, 48);
    let legacy_rows: Vec<QmdProfKernel<'_>> = legacy
        .iter()
        .map(|&(name, calls, total_ns)| QmdProfKernel {
            name,
            calls,
            total_ns,
        })
        .collect();
    let mut legacy_json = String::new();
    write_qmd_prof_json_into(&mut legacy_json, true, true, 12, 48, &legacy_rows);
    assert_eq!(fast_json, legacy_json);

    // Overflow beyond 64 distinct static kernel names.
    table.clear();
    assert!(table.is_empty());
    let overflow_names: Vec<&'static str> = (0..(QMD_PROF_INLINE_CAP + 8))
        .map(|i| Box::leak(format!("kern_{i:02}").into_boxed_str()) as &'static str)
        .collect();
    for (i, &name) in overflow_names.iter().enumerate() {
        table.record(name, (i as u64 + 1) * 1000);
        table.record(name, 500);
    }
    assert_eq!(table.len(), QMD_PROF_INLINE_CAP + 8);
    let mut ov_json = String::new();
    table.write_json_into(&mut ov_json, true, true, 1, 1);
    assert!(ov_json.contains("kern_71"));

    assert_eq!(
        vram_slab_align_alloc(0x1000, 0x1001, 0x3000, 512, 64),
        Ok((0x1100, 0x1300))
    );
    assert_eq!(
        vram_slab_align_alloc(0x1000, 0x2F00, 0x3000, 512, 256),
        Err((0x2100, 0x2000))
    );
    assert!(vram_slab_align_alloc(0, u64::MAX - 16, u64::MAX, 256, 256).is_err());

    let qsa = qwen4_qsa_sparse_params(1, 1024, 16, 512);
    assert_eq!(qsa.n_pool_max, 64);
    assert!(qsa.any_sparse);
    assert!(qsa.use_sk);
    assert_eq!(qsa.sc_gx, 16);

    let g_merged = qwen4_moe_launch_grid(4, 2, 16, 16, 32, 0x4000_0000, true);
    assert_eq!(g_merged.launch_e, 4);
    assert_eq!(g_merged.gate_grid_x, 128);
    assert_eq!(g_merged.silu_grid_x, 32);
    assert_eq!(g_merged.down_grid_x, 128);
    assert_eq!(g_merged.merged_up_va, 0x4000_0000 + 4 * 2 * 512 * 4);

    let slots = [
        Qwen4GraphSlotKey {
            btok: 1,
            commit: true,
            head_tag: 2,
            qmd_prof: false,
            last_use: 10,
        },
        Qwen4GraphSlotKey {
            btok: 8,
            commit: true,
            head_tag: 0,
            qmd_prof: false,
            last_use: 5,
        },
        Qwen4GraphSlotKey {
            btok: 0,
            commit: false,
            head_tag: 0,
            qmd_prof: false,
            last_use: 0,
        },
    ];
    assert_eq!(select_qwen4_graph_slot(&slots, 8, true, 0, false), Ok(1));
    assert_eq!(select_qwen4_graph_slot(&slots, 4, false, 2, false), Err(2));
    assert_eq!(
        select_qwen4_graph_slot(&slots[..2], 4, false, 2, false),
        Err(1)
    );

    let mut out = String::new();
    write_vram_slab_overflow_err_into(&mut out, 8192, 4096);
    assert_eq!(
        out,
        format!("VramSlab overflow: need {}B, cap {}B", 8192, 4096)
    );
    write_dense_cols_err_into(&mut out, 30);
    assert_eq!(out, format!("dense mat cols {} not multiple of 32", 30));
    write_q8_len_err_into(&mut out, 100, 4, 64);
    assert_eq!(out, format!("invalid Q8_0 len {} for {}x{}", 100, 4, 64));
    write_dense_group_cols_err_into(&mut out, 256, 128);
    assert_eq!(
        out,
        format!("dense group incompatible cols {} vs {}", 256, 128)
    );
    write_qwen4_vram_insufficient_err_into(&mut out, 5200, true, 4096, 4800, 256);
    assert_eq!(
        out,
        format!(
            "qwen4exp needs >= {} MiB VRAM (dense={}, ctx={}), only {} MiB free (ui_reserve={}MiB)",
            5200, "Q4_0", 4096, 4800, 256
        )
    );
    write_qwen4_invalid_batch_err_into(&mut out, 9);
    assert_eq!(out, format!("invalid GPU batch size {}", 9));
    write_qwen4_invalid_commit_err_into(&mut out, 5, 3);
    assert_eq!(
        out,
        format!("invalid commit_batch k_acc={} pending={}", 5, 3)
    );
}

#[test]
fn adversarial_probes_700_plus_fail_closed() {
    let mut probes = 0usize;
    let mut p_buf = String::with_capacity(64);
    let mut l_buf = String::with_capacity(64);
    let mut e_buf = String::with_capacity(512);

    // 1. 200 malformed / nested / truncated / invalid-escape JSON inputs across all 3 scanners.
    let nasty_jsons: [&[u8]; 10] = [
        b"",
        b"{",
        b"{\"results\": [",
        b"{\"results\": [{\"pkgname\": \"bad\\uD800\"}]}",
        b"{\"results\": [{\"pkgname\": \"bad\\uDC00\"}]}",
        b"{\"results\": [{\"pkgname\": \"ctrl\x01byte\"}]}",
        b"{\"results\": [{\"Name\": \"x\", \"NumVotes\": 01}]}",
        b"{\"results\": [{\"Name\": \"x\", \"NumVotes\": 99999999999999999999999999}]}",
        b"{\"package\":\"a\",\"job_id\":1,\"ok\":true} garbage",
        b"{\"results\": \"not-an-array\"}",
    ];
    for i in 0..200usize {
        let base = nasty_jsons[i % nasty_jsons.len()];
        let slice = &base[..i.min(base.len())];
        let _ = scan_arch_official_results(slice, 8, |_, _, _, _| {});
        let _ = scan_aur_rpc_results(slice, 8, |_, _, _, _| {});
        if let Ok(s) = core::str::from_utf8(slice) {
            let res = parse_builder_receipt_json(s, "a", 1, &mut p_buf, &mut l_buf, &mut e_buf);
            assert_ne!(
                res,
                BuilderReceiptOutcome::Ok {
                    has_program: true,
                    has_label: true
                }
            );
        }
        probes += 1;
    }

    // Deeply nested JSON (> MAX_JSON_DEPTH) must fail closed without stack overflow.
    let mut deep = String::new();
    for _ in 0..120 {
        deep.push_str("{\"a\":");
    }
    deep.push('1');
    for _ in 0..120 {
        deep.push('}');
    }
    assert_eq!(
        parse_builder_receipt_json(&deep, "a", 1, &mut p_buf, &mut l_buf, &mut e_buf),
        BuilderReceiptOutcome::BrokenJson
    );
    probes += 1;

    // 2. 150 adversarial hex color / app name / package name probes.
    let mut scratch = String::with_capacity(96);
    for i in 0..150usize {
        scratch.clear();
        for j in 0..(i % 80) {
            scratch.push(char::from(b'!' + ((i + j) % 90) as u8));
        }
        let _ = parse_compose_hex_color(&scratch);
        let _ = validate_compose_app_name(&scratch);
        let _ = is_valid_arch_package_name(&scratch);
        probes += 1;
    }

    // 3. 150 adversarial shell / files / VFS boundary probes.
    let weird_floats = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -100.0,
        0.0,
        1e30,
    ];
    for i in 0..150usize {
        let w = weird_floats[i % weird_floats.len()];
        let bw = weird_floats[(i / 6) % weird_floats.len()];
        assert!(shell_banner_rows(w, bw) >= 1);
        let _ = shell_battery_level_index((i % 256) as u8);
        let (a, b) = shell_wallpaper_band_rows(usize::MAX - (i % 7), i * 13, i % 5, i % 4);
        assert!(a <= b || b == usize::MAX);
        let _ = vfs_ancestor_folder("////a///b///", i);
        let _ = vfs_split_parent_name(&scratch[..i.min(scratch.len())]);
        let _ = vfs_checked_read_end(
            u64::MAX.saturating_sub(i as u64),
            i * 4096,
            64 * 1024 * 1024,
        );
        let (s0, s1) = vfs_slice_bounds(i, u64::MAX.saturating_sub((i % 13) as u64), i * 2);
        assert!(s0 <= s1 && s1 <= i);
        probes += 1;
    }

    // 4. 200+ adversarial VRAM slab / QSA / MoE / graph slot probes.
    for i in 0..220usize {
        let base = (i as u64) << 40;
        let cap = ((i % 16) as u64) * 4096;
        let end = base.saturating_add(cap);
        let bytes = if i % 3 == 0 {
            u64::MAX
        } else {
            (i as u64) * 1024
        };
        let align = if i % 5 == 0 { 0 } else { (i as u64) * 13 };
        if let Ok((ptr, next)) = vram_slab_align_alloc(base, base, end, bytes, align) {
            assert!(ptr >= base && next <= end && next >= ptr);
        }
        let qsa = qwen4_qsa_sparse_params(i % 16, i * 33, i % 4, i % 64);
        assert!(qsa.sc_gx <= (i % 16) as u32 * (qsa.n_pool_max as u32).div_ceil(4).max(1));
        let grid = qwen4_moe_launch_grid(
            i % 16,
            (i % 8) as u32,
            8,
            8,
            16,
            u64::MAX - 4096,
            i % 2 == 0,
        );
        assert!(grid.launch_e >= 1);
        let _ = select_qwen4_graph_slot(&[], 1, true, 0, false);
        probes += 1;
    }

    assert!(
        probes >= 700,
        "expected >=700 adversarial probes, ran {probes}"
    );
}

#[test]
fn steady_state_zero_alloc_canary_10000_cycles() {
    // Pre-initialize all reusable state outside the allocation window.
    let keys: Vec<(String, u64)> = (0..64)
        .map(|i| (format!("panel/{}/slot#{}", i / 8, i), i as u64 * 11 + 1))
        .collect();
    let mut slot_index = ComposeSlotIndex::new();
    for i in 0..keys.len() {
        slot_index.insert_index(i, |j| keys[j].0.as_str());
    }
    let key_prefix = vec![String::from("row"), String::from("7")];
    let mut qmd_table = QmdProfTable::new();
    const QMD_NAMES: [&str; 8] = [
        "q4_init_hc_b",
        "q4_hc_norm_q_b",
        "q4_mm_q4_b",
        "q4_gdn_conv_b",
        "q4_gdn_step_b",
        "q4_qsa_attn_b",
        "q4_moe_down_b",
        "q4_argmax_b",
    ];
    let mut out_a = String::with_capacity(2048);
    let mut out_b = String::with_capacity(256);
    let mut out_c = String::with_capacity(256);
    let mut out_d = String::with_capacity(256);
    let mut stack_root = [0u8; 24];
    let vol_id = BlockVolumeId::parse("0102030405060708090a0b0c0d0e0f10").unwrap();
    let ram_progs = vec![String::from("Chrome"), String::from("VLC")];
    let unsaved = vec![
        String::from("a.rs"),
        String::from("b.rs"),
        String::from("c.rs"),
        String::from("d.rs"),
    ];
    let official_payload = br#"{"version":2,"results":[{"pkgname":"firefox","repo":"extra","pkgver":"134.0","pkgdesc":"Browser"},{"pkgname":"vlc","repo":"extra","pkgver":"3.0.21","pkgdesc":"Player"}]}"#;
    let aur_payload = br#"{"version":5,"results":[{"Name":"keepassxc-git","Version":"2.7.9","Description":"Passwords","NumVotes":120}]}"#;
    let receipt_payload =
        r#"{"package":"firefox","job_id":42,"ok":true,"program":"firefox","label":"Firefox"}"#;
    let slots = [
        Qwen4GraphSlotKey {
            btok: 1,
            commit: true,
            head_tag: 2,
            qmd_prof: false,
            last_use: 9,
        },
        Qwen4GraphSlotKey {
            btok: 8,
            commit: true,
            head_tag: 0,
            qmd_prof: false,
            last_use: 7,
        },
    ];
    let mut node_seq = 0u64;

    let before = alloc_snapshot();
    let mut checksum = 0xCBF2_9CE4_8422_2325u64;
    for i in 0..10_000usize {
        let idx = slot_index
            .lookup(&keys[i & 63].0, |j| keys[j].0.as_str())
            .unwrap();
        let rgba = parse_compose_hex_color("#38bdf8cc").unwrap();
        let nk = compose_next_node_key(&mut node_seq, &key_prefix);
        write_scoped_i64_key_into(&mut out_b, &key_prefix, i as i64);
        write_compose_missing_arg_into(&mut out_c, "Modifier", "padding", i & 3);

        write_shell_ram_programs_warning_into(&mut out_d, &ram_progs);
        let _ = write_shell_unsaved_files_warning_into(&mut out_d, "Editor", &unsaved);
        write_block_volume_id_debug_into(vol_id, &mut out_d);
        let mut cur = SidebarRootsCursor::new([2, 1, 0, 1]);
        let mut root_cnt = 0u64;
        while let Some(r) = cur.next_into(&mut stack_root) {
            root_cnt += r.len() as u64;
        }

        let mut hit_bytes = 0u64;
        let _ = scan_arch_official_results(official_payload, 4, |n, r, v, d| {
            hit_bytes += (n.len() + r.len() + v.len() + d.len()) as u64;
        });
        let _ = scan_aur_rpc_results(aur_payload, 4, |n, v, d, votes| {
            hit_bytes += (n.len() + v.len() + d.len()) as u64 + u64::from(votes);
        });
        let rc = parse_builder_receipt_json(
            receipt_payload,
            "firefox",
            42,
            &mut out_b,
            &mut out_c,
            &mut out_d,
        );
        assert!(matches!(rc, BuilderReceiptOutcome::Ok { .. }));

        let vname = CompactVolName::from_str_inline("vol0");
        let flags = vfs_stat_reply_flags(0x10, true, true, 2, 4);
        let anc = vfs_ancestor_folder("/vol0/a/b/c", 1);

        qmd_table.record(QMD_NAMES[i & 7], 1250 + (i as u64 & 15));
        if (i & 63) == 63 {
            qmd_table.write_json_into(&mut out_a, true, true, (i as u64) + 1, (i as u64) + 1);
            qmd_table.clear();
        }
        let qsa = qwen4_qsa_sparse_params(1, 512 + (i & 511), 16, 512);
        let grid = qwen4_moe_launch_grid(4, 1, 16, 16, 32, 0x1000_0000, true);
        let ghit = select_qwen4_graph_slot(&slots, 1, true, 2, false).unwrap();

        checksum = checksum.rotate_left(5)
            ^ (idx as u64)
            ^ u64::from(rgba[0])
            ^ nk
            ^ root_cnt
            ^ hit_bytes
            ^ (vname.as_str().len() as u64)
            ^ u64::from(flags)
            ^ (anc.len() as u64)
            ^ u64::from(qsa.sc_gx)
            ^ u64::from(grid.gate_grid_x)
            ^ (ghit as u64)
            ^ sample_bytes_tag(out_a.as_bytes());
    }
    let delta = alloc_delta(before);
    assert_ne!(black_box(checksum), 0);
    assert_eq!(
        delta,
        (0, 0, 0),
        "steady-state 10,000-cycle canary must perform (0 allocs, 0 bytes, 0 reallocs), got {delta:?}"
    );
}

struct AbabReport {
    name: &'static str,
    legacy_ns: f64,
    fast_ns: f64,
    legacy_allocs: usize,
    legacy_bytes: usize,
    fast_allocs: usize,
    fast_bytes: usize,
}

fn run_abab<FL, FF>(name: &'static str, iters: usize, mut legacy: FL, mut fast: FF) -> AbabReport
where
    FL: FnMut(usize) -> u64,
    FF: FnMut(usize) -> u64,
{
    // Warm up branch predictors and instruction cache.
    let mut warm_l = 0xCBF2_9CE4_8422_2325u64;
    let mut warm_f = 0xCBF2_9CE4_8422_2325u64;
    for i in 0..iters.min(256) {
        warm_l = warm_l.rotate_left(5) ^ legacy(i);
        warm_f = warm_f.rotate_left(5) ^ fast(i);
    }
    assert_eq!(warm_l, warm_f, "{name}: warmup checksum mismatch");

    let mut legacy_ns_total = 0u128;
    let mut fast_ns_total = 0u128;
    let mut legacy_allocs = 0usize;
    let mut legacy_bytes = 0usize;
    let mut fast_allocs = 0usize;
    let mut fast_bytes = 0usize;
    let mut chk_l = 0xCBF2_9CE4_8422_2325u64;
    let mut chk_f = 0xCBF2_9CE4_8422_2325u64;

    for pair in 0..2 {
        let base = pair * iters;
        let b_l = alloc_snapshot();
        let t0 = Instant::now();
        for i in 0..iters {
            chk_l = chk_l.rotate_left(5) ^ legacy(base + i);
        }
        legacy_ns_total += t0.elapsed().as_nanos();
        let d_l = alloc_delta(b_l);
        legacy_allocs += d_l.0;
        legacy_bytes += d_l.1;

        let b_f = alloc_snapshot();
        let t1 = Instant::now();
        for i in 0..iters {
            chk_f = chk_f.rotate_left(5) ^ fast(base + i);
        }
        fast_ns_total += t1.elapsed().as_nanos();
        let d_f = alloc_delta(b_f);
        fast_allocs += d_f.0;
        fast_bytes += d_f.1;
    }

    assert_ne!(black_box(chk_l), 0, "{name}: zero checksum");
    assert_eq!(chk_l, chk_f, "{name}: legacy vs fast checksum mismatch");
    assert_eq!(
        fast_allocs, 0,
        "{name}: fast path allocated ({fast_allocs} allocs, {fast_bytes} B)"
    );

    let total_ops = (iters * 2) as f64;
    let rep = AbabReport {
        name,
        legacy_ns: legacy_ns_total as f64 / total_ops,
        fast_ns: fast_ns_total as f64 / total_ops,
        legacy_allocs,
        legacy_bytes,
        fast_allocs,
        fast_bytes,
    };
    let speedup = if rep.fast_ns > 0.0 {
        rep.legacy_ns / rep.fast_ns
    } else {
        0.0
    };
    println!(
        "[ABAB] {:46} legacy={:8.1} ns/op ({} allocs, {} B) | fast={:6.1} ns/op ({} allocs, {} B) | speedup={:5.2}x",
        rep.name,
        rep.legacy_ns,
        rep.legacy_allocs,
        rep.legacy_bytes,
        rep.fast_ns,
        rep.fast_allocs,
        rep.fast_bytes,
        speedup
    );
    rep
}

#[test]
fn paired_abab_hotpath_benchmarks() {
    // 1. compose_rt: 128-entry remember lookup + scoped int key + hex color decode (60 Hz frame)
    let entries: Vec<(String, u64)> = (0..128)
        .map(|i| (format!("grid/{i}"), (i as u64).wrapping_mul(31) + 7))
        .collect();
    let mut slot_index = ComposeSlotIndex::new();
    for i in 0..entries.len() {
        slot_index.insert_index(i, |j| entries[j].0.as_str());
    }
    let key_prefix = vec![String::from("grid")];
    let hex_palette = ["#38bdf8", "#a78bfa", "#0f172a80", "#1e3a5fff"];
    let mut key_buf = String::with_capacity(32);
    let r1 = run_abab(
        "compose_remember_lookup_and_hex_color_60hz",
        10_000,
        |i| {
            let k = black_box(i & 127);
            let scoped = format!("grid/{}", k);
            let val = entries
                .iter()
                .find(|(ek, _)| *ek == scoped)
                .map_or(0, |(_, v)| *v);
            let raw = black_box(hex_palette[i & 3]);
            let h = raw.trim().trim_start_matches('#');
            let r = u8::from_str_radix(&h[0..2], 16).unwrap_or(0);
            let g = u8::from_str_radix(&h[2..4], 16).unwrap_or(0);
            let b = u8::from_str_radix(&h[4..6], 16).unwrap_or(0);
            let a = if h.len() == 8 {
                u8::from_str_radix(&h[6..8], 16).unwrap_or(255)
            } else {
                255
            };
            val ^ ((u64::from(r) << 24) | (u64::from(g) << 16) | (u64::from(b) << 8) | u64::from(a))
        },
        |i| {
            let k = black_box(i & 127);
            write_scoped_i64_key_into(&mut key_buf, &key_prefix, k as i64);
            let val = slot_index
                .lookup(&key_buf, |j| entries[j].0.as_str())
                .map_or(0, |idx| entries[idx].1);
            let raw = black_box(hex_palette[i & 3]);
            let [r, g, b, a] = parse_compose_hex_color(raw).unwrap();
            val ^ ((u64::from(r) << 24) | (u64::from(g) << 16) | (u64::from(b) << 8) | u64::from(a))
        },
    );

    // 2. app_installer: streaming JSON scan vs allocating per-entry/per-field Strings on 120-item Arch API
    let mut big_official = String::from(r#"{"version":2,"limit":250,"valid":true,"results":["#);
    for i in 0..120usize {
        if i > 0 {
            big_official.push(',');
        }
        big_official.push_str(&format!(
            r#"{{"pkgname":"pkg-{i}","repo":"extra","pkgver":"1.{i}.0","pkgdesc":"Package number {i} for CranOS","depends":["glibc","zlib","openssl"]}}"#
        ));
    }
    big_official.push_str("]}");
    let big_bytes = big_official.into_bytes();
    let r2 = run_abab(
        "app_installer_arch_json_stream_scan_24",
        2_000,
        |i| {
            let body = black_box(big_bytes.as_slice());
            let lim = black_box(20 + (i & 3));
            // Legacy model: allocate owned Strings for every parsed entry & field like DOM build.
            let mut acc = 0u64;
            let mut owned: Vec<(String, String, String, String)> = Vec::new();
            let _ = scan_arch_official_results(body, lim, |n, r, v, d| {
                owned.push((
                    String::from(n),
                    String::from(r),
                    String::from(v),
                    String::from(d),
                ));
            });
            for (n, r, v, d) in &owned {
                acc ^= sample_bytes_tag(n.as_bytes())
                    ^ sample_bytes_tag(r.as_bytes())
                    ^ sample_bytes_tag(v.as_bytes())
                    ^ sample_bytes_tag(d.as_bytes());
            }
            acc
        },
        |i| {
            let body = black_box(big_bytes.as_slice());
            let lim = black_box(20 + (i & 3));
            let mut acc = 0u64;
            let _ = scan_arch_official_results(body, lim, |n, r, v, d| {
                acc ^= sample_bytes_tag(n.as_bytes())
                    ^ sample_bytes_tag(r.as_bytes())
                    ^ sample_bytes_tag(v.as_bytes())
                    ^ sample_bytes_tag(d.as_bytes());
            });
            acc
        },
    );

    // 3. nvgpu_qwen4: 1,200-slot QMD prof accumulation across 36 kernels + JSON export
    const Q4_KERNS: [&str; 36] = [
        "q4_init_hc_b",
        "q4_ple_gate_b",
        "q4_hc_norm_q_b",
        "q4_hc_lo_silu_b",
        "q4_hc_pre_mix_b",
        "q4_mm_q4_qkv_b",
        "q4_mm_q8_qkv_b",
        "q4_gdn_conv_b",
        "q4_gdn_step_b",
        "q4_gdn_out_b",
        "q4_qsa_norm_rope_b",
        "q4_idx_q_b",
        "q4_idx_pool_upd_b",
        "q4_idx_score_b",
        "q4_idx_top_b",
        "q4_qsa_attn_b",
        "q4_qsa_sk_part_b",
        "q4_qsa_sk_red_b",
        "q4_qsa_out_b",
        "q4_combine_nq_b",
        "q4_router_b",
        "q4_shexp_gu_b",
        "q4_shexp_silu_b",
        "q4_shexp_dn_b",
        "q4_moe_gate_b",
        "q4_moe_up_b",
        "q4_moe_silu_b",
        "q4_moe_dn_b",
        "q4_combine_b",
        "q4_tail_norm_b",
        "q4_tail_lo_b",
        "q4_tail_up_b",
        "q4_tail_mix_b",
        "q4_lm_head_b",
        "q4_argmax_b",
        "q4_commit_b",
    ];
    let mut prof_table = QmdProfTable::new();
    let mut prof_json_buf = String::with_capacity(4096);
    let r3 = run_abab(
        "nvgpu_qwen4_qmd_prof_1200_slot_and_json",
        1_000,
        |i| {
            let mut stats: Vec<(&'static str, u64, u64)> = Vec::new();
            let base_ns = black_box(500 + (i as u64 & 63));
            for s in 0..1_200usize {
                let name = Q4_KERNS[(s * 7 + i) % Q4_KERNS.len()];
                let delta = base_ns + (s as u64 & 31);
                if let Some(ent) = stats.iter_mut().find(|e| e.0 == name) {
                    ent.1 += 1;
                    ent.2 += delta;
                } else {
                    stats.push((name, 1, delta));
                }
            }
            let rows: Vec<QmdProfKernel<'_>> = stats
                .iter()
                .map(|&(name, calls, total_ns)| QmdProfKernel {
                    name,
                    calls,
                    total_ns,
                })
                .collect();
            let mut out = String::with_capacity(4096);
            write_qmd_prof_json_into(&mut out, true, true, 1, 8, &rows);
            sample_bytes_tag(out.as_bytes())
        },
        |i| {
            prof_table.clear();
            let base_ns = black_box(500 + (i as u64 & 63));
            for s in 0..1_200usize {
                let name = Q4_KERNS[(s * 7 + i) % Q4_KERNS.len()];
                let delta = base_ns + (s as u64 & 31);
                prof_table.record(name, delta);
            }
            prof_table.write_json_into(&mut prof_json_buf, true, true, 1, 8);
            sample_bytes_tag(prof_json_buf.as_bytes())
        },
    );

    // 4. vfs_ro: per-RPC CompactVolName vs heap String::from(vol) + path capacity
    let vols = ["vol0", "ntfs0", "btrfs0", "usb0"];
    let paths = [
        "/home/user/doc.txt",
        "/grants/7/report.pdf",
        "/mounts/src/main.rs",
        "/vol0/a/b/c",
    ];
    let r4 = run_abab(
        "vfs_ro_inline_vol_and_symlink_ancestor",
        20_000,
        |i| {
            let v = black_box(vols[i & 3]);
            let p = black_box(paths[(i >> 2) & 3]);
            let owned_vol = String::from(v);
            let mut folder = p.trim_end_matches('/');
            for _ in 0..2 {
                folder = folder.rfind('/').map_or(folder, |end| &folder[..end]);
            }
            sample_bytes_tag(owned_vol.as_bytes()) ^ sample_bytes_tag(folder.as_bytes())
        },
        |i| {
            let v = black_box(vols[i & 3]);
            let p = black_box(paths[(i >> 2) & 3]);
            let inline_vol = CompactVolName::from_str_inline(v);
            let folder = vfs_ancestor_folder(p, 2);
            sample_bytes_tag(inline_vol.as_bytes()) ^ sample_bytes_tag(folder.as_bytes())
        },
    );

    // 5. files_ui + shell_ui + error writers: SidebarRootsCursor + BlockVolumeId Debug + unsaved warning
    let inside_cases = [[2, 1, 1, 1], [0, 2, 1, 0], [1, 0, 0, 1], [0, 0, 0, 0]];
    let id_cases = [
        BlockVolumeId::parse("0102030405060708090a0b0c0d0e0f10").unwrap(),
        BlockVolumeId::parse("ff00fe01fd02fc03fb04fa05f906f807").unwrap(),
    ];
    let unsaved = vec![
        String::from("main.rs"),
        String::from("lib.rs"),
        String::from("mod.rs"),
        String::from("test.rs"),
    ];
    let mut id_buf = String::with_capacity(96);
    let mut warn_buf = String::with_capacity(128);
    let mut root_buf = [0u8; 24];
    let r5 = run_abab(
        "files_sidebar_roots_vol_id_and_shell_warn",
        10_000,
        |i| {
            let inside = black_box(inside_cases[i & 3]);
            let id = black_box(id_cases[(i >> 2) & 1]);
            let mut roots: Vec<String> = Vec::new();
            for (count, kind) in [
                (inside[0], "vol"),
                (inside[1], "ntfs"),
                (inside[2], "data"),
                (inside[3], "esp"),
            ] {
                for idx in 0..count {
                    roots.push(format!("/{kind}{idx}"));
                }
            }
            roots.push(String::from("/ram"));
            let mut acc = 0u64;
            for r in &roots {
                acc ^= sample_bytes_tag(r.as_bytes());
            }
            let id_s = format!("{id:?}");
            let warn_s = format!(
                "Editor keeps files only until the restart. You will lose {} and {} more files.",
                unsaved[0],
                unsaved.len() - 1
            );
            acc ^ sample_bytes_tag(id_s.as_bytes()) ^ sample_bytes_tag(warn_s.as_bytes())
        },
        |i| {
            let inside = black_box(inside_cases[i & 3]);
            let id = black_box(id_cases[(i >> 2) & 1]);
            let mut cur = SidebarRootsCursor::new(inside);
            let mut acc = 0u64;
            while let Some(r) = cur.next_into(&mut root_buf) {
                acc ^= sample_bytes_tag(r.as_bytes());
            }
            write_block_volume_id_debug_into(id, &mut id_buf);
            let _ = write_shell_unsaved_files_warning_into(&mut warn_buf, "Editor", &unsaved);
            acc ^ sample_bytes_tag(id_buf.as_bytes()) ^ sample_bytes_tag(warn_buf.as_bytes())
        },
    );

    let total_legacy_allocs = r1.legacy_allocs
        + r2.legacy_allocs
        + r3.legacy_allocs
        + r4.legacy_allocs
        + r5.legacy_allocs;
    let total_fast_allocs =
        r1.fast_allocs + r2.fast_allocs + r3.fast_allocs + r4.fast_allocs + r5.fast_allocs;
    assert!(total_legacy_allocs > 100_000);
    assert_eq!(total_fast_allocs, 0);
}
