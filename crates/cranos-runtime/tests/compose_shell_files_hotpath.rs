use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fmt::Write as _;
use std::hint::black_box;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use cranos_runtime::app_catalog_policy::{
    AppCatalogSelftestSummary, DEFAULT_GROUP_MAX_WINDOWS, MAX_BOOT_AUTOSTART_APPS,
    MAX_CATALOG_APPS, MAX_CONTAINER_GROUPS, RuntimeKind, run_selftest as run_app_catalog_selftest,
};
use cranos_runtime::compose_shell_files_hotpath::{
    ComposeEasingKind, ComposeResizeDir, S3PolicyJsonScratch, mark_duplicate_names_in,
    match_sidebar_volume_for_path_into, parse_compose_easing, parse_compose_resize_dir,
    parse_compose_sensor_key, push_compose_action_line, push_human_bytes_text,
    resolve_disk_label_and_root_into, volume_display_name, write_app_catalog_selftest_json_into,
    write_app_catalog_status_json_into, write_clipboard_about_into,
    write_clipboard_kept_status_into, write_compose_cell_key_into, write_compose_check_ok_into,
    write_compose_invoke_action_result_into, write_compose_invoke_app_json_into,
    write_compose_invoke_instance_json_into, write_compose_query_json_into,
    write_compose_ram_path_into, write_compose_run_ok_into, write_compose_spawn_json_into,
    write_compose_undo_ok_into, write_container_detail_into, write_delete_confirm_into,
    write_end_lines_joined_into, write_end_tag_into, write_files_title_into, write_ipv4_into,
    write_item_count_command_into, write_joined_path_into, write_perf_facts_into,
    write_prefixed_str_into, write_preview_detail_into, write_quoted_field_error_into,
    write_s3_policy_json_into, write_search_hit_place_into, write_search_index_title_into,
    write_suffixed_str_into, write_volume_numbered_name_into, write_volume_root_into,
    write_window_count_hint_into, write_work_progress_detail_into,
};
use cranos_runtime::s3_device_policy::{
    DeviceClass, DeviceNodeId, DevicePowerState, S3HistoryEntry, S3HistoryRing, S3TargetProfile,
    SuspendDag, WakePolicy, WakeSource,
};
use cranos_runtime::sticks::{Row as StickRow, is_stick};
use cranos_runtime::tasks::Sensor;
use cranos_runtime::ui_frame_hotpath::normalized_path_starts_with_root;

struct CountingAlloc;

static ACTIVE_THREAD: AtomicU64 = AtomicU64::new(0);
static NEXT_THREAD_ID: AtomicU64 = AtomicU64::new(1);
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static REALLOCS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static THREAD_TAG: Cell<u64> = const { Cell::new(0) };
}

fn current_thread_tag() -> u64 {
    THREAD_TAG.with(|cell| {
        let cur = cell.get();
        if cur != 0 {
            return cur;
        }
        let next = NEXT_THREAD_ID.fetch_add(1, Ordering::Relaxed);
        cell.set(next);
        next
    })
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if ACTIVE_THREAD.load(Ordering::Relaxed) == current_thread_tag() {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
            BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if ACTIVE_THREAD.load(Ordering::Relaxed) == current_thread_tag() {
            REALLOCS.fetch_add(1, Ordering::Relaxed);
            BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

static ALLOC_LOCK: Mutex<()> = Mutex::new(());

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, (usize, usize, usize)) {
    let _guard = ALLOC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tag = current_thread_tag();
    ALLOCS.store(0, Ordering::SeqCst);
    REALLOCS.store(0, Ordering::SeqCst);
    BYTES.store(0, Ordering::SeqCst);
    ACTIVE_THREAD.store(tag, Ordering::SeqCst);
    let result = f();
    ACTIVE_THREAD.store(0, Ordering::SeqCst);
    (
        result,
        (
            ALLOCS.load(Ordering::SeqCst),
            REALLOCS.load(Ordering::SeqCst),
            BYTES.load(Ordering::SeqCst),
        ),
    )
}

fn legacy_json_string_strict(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 2);
    out.push('"');
    for ch in raw.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0C' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn legacy_json_escape_loose(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

fn legacy_s3_policy_json(
    target: S3TargetProfile,
    dag: &SuspendDag,
    wake_policy: WakePolicy,
    history: &S3HistoryRing,
    persist_status: Option<(bool, &str)>,
) -> String {
    let budget = target.budget();
    let mut out = String::with_capacity(2048);
    let _ = write!(
        out,
        "{{\"ok\":true,\"target\":\"{}\",\"budgets\":{{\"firmware_wake_us\":{},\"platform_iommu_us\":{},\"i8042_restore_us\":{},\"nvme_ready_us\":{},\"display_cover_us\":{},\"input_ready_us\":{},\"total_resume_us\":{}}},\"dag\":{{\"node_count\":{},\"edge_count\":{},\"suspend_order\":[",
        target.as_str(),
        budget.firmware_wake_us,
        budget.platform_iommu_us,
        budget.i8042_restore_us,
        budget.nvme_ready_us,
        budget.display_cover_us,
        budget.input_ready_us,
        budget.total_resume_us,
        dag.nodes().len(),
        dag.edges().len(),
    );

    if let Ok(order) = dag.suspend_order() {
        for (idx, id) in order.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            let _ = write!(out, "\"{}\"", id.label());
        }
    }

    out.push_str("],\"resume_order\":[");
    if let Ok(order) = dag.resume_order() {
        for (idx, id) in order.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            let _ = write!(out, "\"{}\"", id.label());
        }
    }

    out.push_str("],\"nodes\":[");
    for (idx, n) in dag.nodes().iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"id\":\"{}\",\"class\":\"{}\",\"target_sleep_state\":\"{}\",\"power_state\":\"{}\",\"suspend_priority\":{}}}",
            n.id.label(),
            n.class.as_str(),
            n.target_sleep_state.as_str(),
            n.power_state.as_str(),
            n.suspend_priority,
        );
    }

    let _ = write!(
        out,
        "]}},\"wake_policy\":{},\"history\":{}",
        wake_policy.to_json(),
        history.to_json(),
    );
    if let Some((ok, note)) = persist_status {
        let escaped = legacy_json_string_strict(note);
        let _ = write!(out, ",\"persisted\":{},\"persist_note\":{}", ok, escaped);
    }
    out.push_str("}\n");
    out
}

fn legacy_app_catalog_status_json(
    selftest_runs: u64,
    last_summary: Option<&AppCatalogSelftestSummary>,
) -> String {
    let runtimes: Vec<String> = RuntimeKind::ALL
        .iter()
        .map(|rt| format!("\"{}\"", rt.as_str()))
        .collect();
    let selftest_json = match last_summary {
        Some(s) => format!(
            "{{\"runs\":{},\"ingested_apps\":{},\"rejected_unsafe_entries\":{},\"multi_window_attachments\":{},\"preserved_overrides_on_rediscovery\":{},\"ledger_roundtrips\":{},\"zero_hardcoded_app_names\":{}}}",
            selftest_runs,
            s.ingested_apps,
            s.rejected_unsafe_entries,
            s.multi_window_attachments,
            s.preserved_overrides_on_rediscovery,
            s.ledger_roundtrips,
            s.zero_hardcoded_app_names,
        ),
        None => format!("{{\"runs\":{},\"last\":null}}", selftest_runs),
    };
    format!(
        "{{\"ok\":true,\"zero_hardcoded_app_names\":true,\"ledger_format\":\"CRNCAT01\",\"supported_runtimes\":[{}],\"bounds\":{{\"max_catalog_apps\":{},\"max_container_groups\":{},\"max_boot_autostart_apps\":{},\"default_group_max_windows\":{}}},\"selftest\":{}}}\n",
        runtimes.join(","),
        MAX_CATALOG_APPS,
        MAX_CONTAINER_GROUPS,
        MAX_BOOT_AUTOSTART_APPS,
        DEFAULT_GROUP_MAX_WINDOWS,
        selftest_json,
    )
}

fn legacy_app_catalog_selftest_json(runs: u64, summary: &AppCatalogSelftestSummary) -> String {
    format!(
        "{{\"ok\":true,\"selftest_runs\":{},\"ingested_apps\":{},\"rejected_unsafe_entries\":{},\"multi_window_attachments\":{},\"preserved_overrides_on_rediscovery\":{},\"ledger_roundtrips\":{},\"zero_hardcoded_app_names\":{}}}\n",
        runs,
        summary.ingested_apps,
        summary.rejected_unsafe_entries,
        summary.multi_window_attachments,
        summary.preserved_overrides_on_rediscovery,
        summary.ledger_roundtrips,
        summary.zero_hardcoded_app_names,
    )
}

fn legacy_compose_parse_easing(name: &str) -> ComposeEasingKind {
    match name.trim().to_ascii_lowercase().as_str() {
        "linear" => ComposeEasingKind::Linear,
        "ease" => ComposeEasingKind::Ease,
        "ease_in" | "easein" => ComposeEasingKind::EaseIn,
        "ease_out" | "easeout" => ComposeEasingKind::EaseOut,
        "ease_in_out" | "easeinout" => ComposeEasingKind::EaseInOut,
        _ => ComposeEasingKind::FastOutSlowIn,
    }
}

fn legacy_compose_parse_sensor_key(raw: &str) -> Option<Sensor> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "cpu_c" | "cpu" => Some(Sensor::Cpu),
        "gpu_c" | "gpu" => Some(Sensor::Gpu),
        "cpu_fan_pct" | "cpu_fan" => Some(Sensor::CpuFan),
        "gpu_fan_pct" | "gpu_fan" => Some(Sensor::GpuFan),
        "cpu_w" | "power" => Some(Sensor::Power),
        "cpu_mhz" | "clock" => Some(Sensor::Clock),
        _ => None,
    }
}

fn legacy_compose_parse_resize_dir(raw: &str) -> ComposeResizeDir {
    match raw.to_ascii_lowercase().as_str() {
        "n" | "north" => ComposeResizeDir::North,
        "s" | "south" => ComposeResizeDir::South,
        "e" | "east" => ComposeResizeDir::East,
        "w" | "west" => ComposeResizeDir::West,
        "ne" | "northeast" => ComposeResizeDir::NorthEast,
        "nw" | "northwest" => ComposeResizeDir::NorthWest,
        "sw" | "southwest" => ComposeResizeDir::SouthWest,
        _ => ComposeResizeDir::SouthEast,
    }
}

fn legacy_compose_query_json(
    name: &str,
    title: &str,
    revision: u64,
    undo_available: bool,
    state_slots: usize,
    texts: &[String],
) -> String {
    let mut out = format!(
        "{{\"name\":\"{}\",\"title\":\"{}\",\"revision\":{},\"undo_available\":{},\"state_slots\":{},\"texts\":[",
        legacy_json_escape_loose(name),
        legacy_json_escape_loose(title),
        revision,
        undo_available,
        state_slots,
    );
    for (idx, t) in texts.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push('"');
        out.push_str(&legacy_json_escape_loose(t));
        out.push('"');
    }
    out.push_str("]}");
    out
}

fn legacy_compose_spawn_json(
    handle: u64,
    instance: u64,
    surface: u64,
    name: &str,
    title: &str,
) -> String {
    format!(
        "{{\"handle\":{},\"instance\":{},\"surface\":{},\"name\":\"{}\",\"title\":\"{}\"}}",
        handle,
        instance,
        surface,
        legacy_json_escape_loose(name),
        legacy_json_escape_loose(title),
    )
}

fn legacy_compose_invoke_instance_json(
    instance: u64,
    surface: u64,
    nodes: usize,
    texts: &[String],
) -> String {
    let mut out = format!(
        "{{\"instance\":{},\"surface\":{},\"nodes\":{},\"texts\":[",
        instance, surface, nodes
    );
    for (idx, t) in texts.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push('"');
        out.push_str(&legacy_json_escape_loose(t));
        out.push('"');
    }
    out.push_str("]}");
    out
}

fn legacy_compose_invoke_app_json(name: &str, nodes: usize, texts: &[String]) -> String {
    let mut out = format!(
        "{{\"name\":\"{}\",\"nodes\":{},\"texts\":[",
        legacy_json_escape_loose(name),
        nodes,
    );
    for (idx, t) in texts.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push('"');
        out.push_str(&legacy_json_escape_loose(t));
        out.push('"');
    }
    out.push_str("]}");
    out
}

fn legacy_shell_end_lines(lines: &[String], max_shown: usize) -> String {
    let mut shown: Vec<String> = lines.iter().take(max_shown).cloned().collect();
    if lines.len() > max_shown {
        shown.push(format!(
            "{} more programs still run.",
            lines.len() - max_shown
        ));
    }
    shown.join("\n")
}

fn legacy_shell_mark_duplicates(names: &[String]) -> Vec<bool> {
    (0..names.len())
        .map(|i| {
            names
                .iter()
                .enumerate()
                .any(|(j, other)| i != j && other == &names[i])
        })
        .collect()
}

fn legacy_files_bytes_text(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["bytes", "KB", "MB", "GB", "TB"];
    let (mut value, mut unit) = (bytes, 0usize);
    let mut tenths = 0u64;
    while value >= 1000 && unit + 1 < UNITS.len() {
        let next = ((u128::from(value) * 10 + 500) / 1000) as u64;
        (value, tenths) = (next / 10, next % 10);
        unit += 1;
    }
    if unit < 2 || value >= 100 || tenths == 0 {
        format!("{value} {}", UNITS[unit])
    } else {
        format!("{value}.{tenths} {}", UNITS[unit])
    }
}

fn legacy_files_title(full_path: &str, root: &str, volume_name: &str, in_trash: bool) -> String {
    let trimmed_root = root.trim_end_matches('/');
    let tail = full_path.strip_prefix(trimmed_root).unwrap_or("");
    let mut crumbs: Vec<(&str, String)> = vec![(volume_name, root.to_string())];
    for seg in tail.split('/').filter(|s| !s.is_empty()) {
        crumbs.push((seg, String::new()));
    }
    if in_trash && crumbs.len() > 2 {
        crumbs.remove(1);
        crumbs[1].0 = "Trash";
    }
    let mut title = String::new();
    for (idx, (label, _)) in crumbs.iter().enumerate() {
        if idx > 0 {
            title.push('/');
        }
        title.push_str(label);
    }
    title
}

fn legacy_files_volumes(inside: [usize; 4], sticks: &[StickRow]) -> Vec<(String, String, String)> {
    let [linux, windows, data, boot] = inside;
    let mut out = Vec::new();
    let mut add = |count: usize, kind: &str, base: &str| {
        for i in 0..count {
            let name = if count > 1 {
                format!("{base} {}", i + 1)
            } else {
                base.to_string()
            };
            let vol = if kind == "esp" {
                "esp0".to_string()
            } else {
                format!("{kind}{i}")
            };
            let root = match kind {
                "vol" => format!("vol{i}:/"),
                "ntfs" => format!("/ntfs{i}/"),
                "data" => format!("/data{i}/"),
                "esp" => "/esp0/".to_string(),
                _ => format!("/{vol}/"),
            };
            out.push((vol, name, root));
        }
    };
    add(linux, "vol", "Linux Disk");
    add(windows, "ntfs", "Windows Disk");
    add(data, "data", "CranOS Storage");
    add(boot, "esp", "Boot Volume");
    for row in sticks {
        out.push((row.vol.clone(), row.title.clone(), format!("/{}/", row.vol)));
    }
    out.push(("ram".to_string(), "Memory".to_string(), "/ram".to_string()));
    out
}

fn legacy_files_resolve_disk(
    inside: [usize; 4],
    sticks: &[StickRow],
    vol: &str,
) -> (String, String) {
    let vols = legacy_files_volumes(inside, sticks);
    if let Some((_, name, root)) = vols.into_iter().find(|(v, _, _)| v == vol) {
        (name, root)
    } else {
        (volume_display_name(vol).to_string(), format!("/{vol}/"))
    }
}

fn legacy_files_match_sidebar(
    inside: [usize; 4],
    sticks: &[StickRow],
    path: &str,
) -> (bool, String, String) {
    let vols = legacy_files_volumes(inside, sticks);
    if let Some((_, name, root)) = vols
        .into_iter()
        .find(|(_, _, root)| normalized_path_starts_with_root(path, root, is_stick))
    {
        (true, root, name)
    } else {
        (false, "/".to_string(), "Files".to_string())
    }
}

fn sample_history_ring(count: usize) -> S3HistoryRing {
    let mut ring = S3HistoryRing::new();
    for i in 1..=count {
        let base = 40_000 + (i as u64) * 3_117;
        ring.push(S3HistoryEntry {
            cycle_seq: i as u64,
            target: if i % 2 == 0 {
                S3TargetProfile::BareMetalTarget
            } else {
                S3TargetProfile::QemuKvmTarget
            },
            wake_source: if i % 5 == 0 {
                None
            } else {
                Some(WakeSource::ALL[i % WakeSource::ALL.len()])
            },
            spurious_wake: i % 5 == 0,
            passed: i % 7 != 0,
            security_ok: true,
            stages_us: [base, base / 4, base / 6, base / 2, base / 3, base / 5],
            total_us: base * 2 + 17_500,
        });
    }
    ring
}

fn sample_sticks() -> Vec<StickRow> {
    vec![
        StickRow {
            vol: String::from("usb1"),
            title: String::from("Archive Stick"),
            open: true,
            ends: false,
        },
        StickRow {
            vol: String::from("usb2"),
            title: String::from("Photos Backup"),
            open: false,
            ends: false,
        },
    ]
}

#[test]
fn s3_and_app_catalog_policy_byte_exact_parity() {
    let dag = SuspendDag::cranos_default();
    let mut wake = WakePolicy::safe_default();
    wake.set_enabled(WakeSource::WakeOnLan, true);
    wake.set_enabled(WakeSource::UsbKeyboard, false);
    let ring_empty = S3HistoryRing::new();
    let ring_full = sample_history_ring(20);

    let mut scratch = S3PolicyJsonScratch::new();
    let mut out = String::new();

    for target in [
        S3TargetProfile::BareMetalTarget,
        S3TargetProfile::QemuKvmTarget,
    ] {
        for ring in [&ring_empty, &ring_full] {
            for persist in [
                None,
                Some((true, "wrote /esp/CRNS3P01.DAT cleanly")),
                Some((false, "quote \" slash \\ ctrl \x01\x08\x0c\n\r\t end")),
            ] {
                let want = legacy_s3_policy_json(target, &dag, wake, ring, persist);
                write_s3_policy_json_into(
                    target,
                    &dag,
                    wake,
                    ring,
                    persist,
                    &mut scratch,
                    &mut out,
                );
                assert_eq!(out, want, "S3 policy JSON mismatch for target={target:?}");
            }
        }
    }

    write_quoted_field_error_into("unknown wake source '", "bad_src", "'", &mut out);
    assert_eq!(out, "unknown wake source 'bad_src'");

    let summary = run_app_catalog_selftest().expect("app catalog selftest");
    for (runs, opt) in [(0, None), (1, Some(&summary)), (42, Some(&summary))] {
        let want = legacy_app_catalog_status_json(runs, opt);
        write_app_catalog_status_json_into(runs, opt, &mut out);
        assert_eq!(out, want);
    }

    let want_selftest = legacy_app_catalog_selftest_json(9, &summary);
    write_app_catalog_selftest_json_into(9, &summary, &mut out);
    assert_eq!(out, want_selftest);
}

#[test]
fn compose_rt_hotpath_byte_exact_parity() {
    for raw in [
        "linear",
        " LINEAR ",
        "ease",
        "Ease",
        "ease_in",
        "EaseIn",
        "ease_out",
        "EASEOUT",
        "ease_in_out",
        "easeInOut",
        "fast_out_slow_in",
        "",
        "unknown",
    ] {
        assert_eq!(
            parse_compose_easing(raw),
            legacy_compose_parse_easing(raw),
            "easing mismatch for {raw:?}"
        );
    }

    for raw in [
        "cpu",
        "CPU_C",
        " gpu ",
        "GPU_C",
        "cpu_fan",
        "CPU_FAN_PCT",
        "gpu_fan",
        "gpu_fan_pct",
        "power",
        "cpu_w",
        "clock",
        "CPU_MHZ",
        "",
        "disk_temp",
    ] {
        assert_eq!(
            parse_compose_sensor_key(raw),
            legacy_compose_parse_sensor_key(raw),
            "sensor mismatch for {raw:?}"
        );
    }

    for raw in [
        "n",
        "N",
        "north",
        "NORTH",
        "s",
        "south",
        "e",
        "east",
        "w",
        "west",
        "ne",
        "northeast",
        "nw",
        "NorthWest",
        "sw",
        "southwest",
        "se",
        "southeast",
        "",
        "center",
    ] {
        assert_eq!(
            parse_compose_resize_dir(raw),
            legacy_compose_parse_resize_dir(raw),
            "resize dir mismatch for {raw:?}"
        );
    }

    let mut out = String::new();
    write_compose_cell_key_into("row-42", &mut out);
    assert_eq!(out, "__cell:row-42");

    write_compose_ram_path_into("clock_widget", &mut out);
    assert_eq!(out, "/ram/apps/clock_widget.cp.cs");

    let texts = vec![
        String::from("Plain title"),
        String::from("Quoted \"val\" & slash \\"),
        String::from("Line1\nLine2\r\t\x01\x07end"),
        String::from("Unicode 日本語 ✓"),
    ];
    let want_q = legacy_compose_query_json("demo\"app", "My\\App\nTitle", 7, true, 12, &texts);
    write_compose_query_json_into("demo\"app", "My\\App\nTitle", 7, true, 12, &texts, &mut out);
    assert_eq!(out, want_q);

    let want_spawn = legacy_compose_spawn_json(11, 22, 33, "calc\"1", "Calc\\Pro");
    write_compose_spawn_json_into(11, 22, 33, "calc\"1", "Calc\\Pro", &mut out);
    assert_eq!(out, want_spawn);

    let want_inst = legacy_compose_invoke_instance_json(4, 9, 18, &texts);
    write_compose_invoke_instance_json_into(4, 9, 18, &texts, &mut out);
    assert_eq!(out, want_inst);

    let want_app = legacy_compose_invoke_app_json("notes\"v2", 25, &texts);
    write_compose_invoke_app_json_into("notes\"v2", 25, &texts, &mut out);
    assert_eq!(out, want_app);

    write_compose_check_ok_into(14, 62, 5, 2, &mut out);
    assert_eq!(
        out,
        "ok: previewed 14 top-level statements (62 nodes, 5 controls, timers_cancelled=2)"
    );

    write_compose_run_ok_into("timer", 9, "/ram/apps/timer.cp.cs", &mut out);
    assert_eq!(
        out,
        "validated 'timer' (9 statements), saved to /ram/apps/timer.cp.cs, requested Cranpose Apps window."
    );

    write_compose_undo_ok_into("timer", 3, 8, &mut out);
    assert_eq!(out, "restored 'timer' to revision 3 (state slots=8)");

    out.clear();
    push_compose_action_line(&mut out, 7, "refresh", "Refresh Feed");
    assert_eq!(out, "action_id=7 key=refresh title='Refresh Feed'");

    write_compose_invoke_action_result_into(7, "monitor", 3, true, &mut out);
    assert_eq!(
        out,
        "action_id=7 task=monitor instance=3 reused_sampler=true"
    );
}

#[test]
fn shell_ui_hotpath_byte_exact_parity() {
    let mut out = String::new();

    write_prefixed_str_into("menu:", "close", &mut out);
    assert_eq!(out, "menu:close");
    write_suffixed_str_into("Move to Space", " 2", &mut out);
    assert_eq!(out, "Move to Space 2");

    for (n, want) in [
        (0, ""),
        (1, "1 window"),
        (2, "2 windows"),
        (19, "19 windows"),
    ] {
        write_window_count_hint_into(n, &mut out);
        assert_eq!(out, want);
    }

    for oct in [
        [0, 0, 0, 0],
        [10, 0, 2, 15],
        [192, 168, 1, 42],
        [255, 255, 255, 255],
    ] {
        write_ipv4_into(oct, &mut out);
        assert_eq!(out, format!("{}.{}.{}.{}", oct[0], oct[1], oct[2], oct[3]));
    }

    write_perf_facts_into(0, 450, 1024, &mut out);
    assert_eq!(out, "");
    write_perf_facts_into(247, 813, 4096, &mut out);
    assert_eq!(out, "24.7 tok/s, 81.3 GB/s, context 4096");

    for saved in [false, true] {
        for wins in [0, 1, 2, 5] {
            write_container_detail_into("Work Linux", saved, wins, &mut out);
            let mut want = format!("Work Linux, {}", if saved { "Saved" } else { "Temporary" });
            if wins > 1 {
                let _ = write!(want, ", {wins} windows");
            }
            assert_eq!(out, want);
        }
    }

    write_clipboard_about_into("Editor", "text/plain", 4096, &mut out);
    assert_eq!(out, "Editor, text/plain, 4096 B");

    let all_lines: Vec<String> = (0..10)
        .map(|i| format!("Program {i} still holds files."))
        .collect();
    for len in 0..=10 {
        for max_shown in [0, 1, 4, 6, 12] {
            write_end_lines_joined_into(&all_lines[..len], max_shown, &mut out);
            assert_eq!(out, legacy_shell_end_lines(&all_lines[..len], max_shown));
        }
    }

    write_end_tag_into(10, 10, "end-wait", &mut out);
    assert_eq!(out, "end-wait");
    write_end_tag_into(25, 10, "end-wait", &mut out);
    assert_eq!(out, "end-wait:25");

    for n in [0usize, 1, 2, 7, 32, 64, 65, 96, 160] {
        let names: Vec<String> = (0..n)
            .map(|i| match i % 7 {
                0 | 3 => format!("dup-{}", i % 5),
                _ => format!("unique-{i}"),
            })
            .collect();
        let want = legacy_shell_mark_duplicates(&names);
        let mut got = vec![false; n];
        mark_duplicate_names_in(&names, |s| s.as_str(), |idx, dup| got[idx] = dup);
        assert_eq!(got, want, "duplicate mask mismatch for n={n}");
    }
}

#[test]
fn files_ui_hotpath_byte_exact_parity() {
    let mut out = String::new();
    for bytes in [
        0u64,
        1,
        512,
        999,
        1000,
        1001,
        1024,
        999_499,
        999_500,
        999_999,
        1_000_000,
        1_050_000,
        9_949_999,
        9_950_000,
        99_949_999,
        99_950_000,
        100_000_000,
        999_999_999_999,
        1_000_000_000_000,
        12_345_678_901_234,
        u64::MAX / 100,
        u64::MAX,
    ] {
        out.clear();
        push_human_bytes_text(&mut out, bytes);
        assert_eq!(out, legacy_files_bytes_text(bytes), "bytes={bytes}");
    }

    for (dir, child, want) in [
        ("vol0:/", "notes.txt", "vol0:/notes.txt"),
        ("vol0:/docs/", "a.rs", "vol0:/docs/a.rs"),
        ("/ram", "app.cp.cs", "/ram/app.cp.cs"),
        ("/data0///", "sub", "/data0/sub"),
    ] {
        write_joined_path_into(dir, child, &mut out);
        assert_eq!(out, want);
    }

    for (path, root, vol_name, in_trash) in [
        ("vol0:/", "vol0:/", "Linux Disk", false),
        ("vol0:/docs/work/plan.md", "vol0:/", "Linux Disk", false),
        ("vol0:/.Trash/1000/files/old", "vol0:/", "Linux Disk", true),
        ("vol0:/.Trash/item", "vol0:/", "Linux Disk", true),
        ("vol0:/.Trash", "vol0:/", "Linux Disk", true),
        ("/data0///a//b///", "/data0/", "CranOS Storage", false),
        ("/other/place", "/data0/", "CranOS Storage", false),
    ] {
        write_files_title_into(path, root, vol_name, in_trash, &mut out);
        assert_eq!(
            out,
            legacy_files_title(path, root, vol_name, in_trash),
            "title mismatch for path={path:?}"
        );
    }

    for (prefix, count, suffix, want) in [
        ("Copy", 1, "", "Copy"),
        ("Copy", 3, "", "Copy 3 Items"),
        ("Move", 1, " to Trash", "Move to Trash"),
        ("Move", 4, " to Trash", "Move 4 Items to Trash"),
    ] {
        write_item_count_command_into(prefix, count, suffix, &mut out);
        assert_eq!(out, want);
    }

    write_clipboard_kept_status_into(1, true, &mut out);
    assert_eq!(out, "1 item copied. Open a folder and paste.");
    write_clipboard_kept_status_into(5, false, &mut out);
    assert_eq!(out, "5 items cut. Open a folder and paste.");

    write_delete_confirm_into(1, &mut out);
    assert_eq!(out, "Delete 1 item for good? You cannot bring it back.");
    write_delete_confirm_into(3, &mut out);
    assert_eq!(out, "Delete 3 items for good? You cannot bring them back.");

    for (bytes, all, done, name, want) in [
        (0, 0, 0, "notes.txt", "notes.txt"),
        (0, 0, 4, "notes.txt", "4 done. notes.txt"),
        (
            2_500_000,
            10_000_000,
            1,
            "archive.tar",
            "2.5 MB of 10 MB. archive.tar",
        ),
        (
            12_000_000,
            10_000_000,
            1,
            "archive.tar",
            "12 MB of 12 MB. archive.tar",
        ),
    ] {
        write_work_progress_detail_into(bytes, all, done, name, &mut out);
        assert_eq!(out, want);
    }

    write_preview_detail_into("Folder", None, &mut out);
    assert_eq!(out, "Folder");
    write_preview_detail_into("Text", Some(24_500_000), &mut out);
    assert_eq!(out, "Text, 24.5 MB");

    write_search_hit_place_into("vol0:/src/main.rs", 128, &mut out);
    assert_eq!(out, "vol0:/src/main.rs, line 128");
    write_search_index_title_into(1234, "vol0:/src", &mut out);
    assert_eq!(out, "Index: 1234 files of vol0:/src");

    write_volume_numbered_name_into("Linux Disk", 1, 0, &mut out);
    assert_eq!(out, "Linux Disk");
    write_volume_numbered_name_into("Linux Disk", 3, 1, &mut out);
    assert_eq!(out, "Linux Disk 2");

    write_volume_root_into("vol", 2, &mut out);
    assert_eq!(out, "vol2:/");
    write_volume_root_into("ntfs", 1, &mut out);
    assert_eq!(out, "/ntfs1/");
    write_volume_root_into("data", 0, &mut out);
    assert_eq!(out, "/data0/");
    write_volume_root_into("esp", 0, &mut out);
    assert_eq!(out, "/esp0/");
    write_volume_root_into("usb3", 0, &mut out);
    assert_eq!(out, "/usb3/");

    let sticks = sample_sticks();
    let mut name_out = String::new();
    let mut root_out = String::new();
    for inside in [[1, 1, 1, 1], [3, 2, 2, 1], [0, 0, 0, 0]] {
        for vol in [
            "vol0", "vol1", "vol2", "vol00", "vol+0", "ntfs0", "ntfs1", "ntfs01", "data0", "data1",
            "esp0", "esp1", "usb1", "usb2", "usb9", "ram", "custom9",
        ] {
            let (want_name, want_root) = legacy_files_resolve_disk(inside, &sticks, vol);
            resolve_disk_label_and_root_into(inside, &sticks, vol, &mut name_out, &mut root_out);
            assert_eq!(
                (&name_out, &root_out),
                (&want_name, &want_root),
                "resolve_disk mismatch for inside={inside:?} vol={vol:?}"
            );
        }

        for path in [
            "vol0:/docs/a.txt",
            "vol1:/src",
            "/ntfs0/Games/title",
            "/ntfs1/file",
            "/data0/media/pic.png",
            "/esp0/EFI/BOOT",
            "/usb1/photos/img.jpg",
            "/usb2/readme.md",
            "/ram/apps/demo.cp.cs",
            "/ram2/not_ram",
            "/unknown/path",
        ] {
            let (want_hit, want_root, want_name) =
                legacy_files_match_sidebar(inside, &sticks, path);
            let hit = match_sidebar_volume_for_path_into(
                inside,
                &sticks,
                path,
                &mut root_out,
                &mut name_out,
            );
            assert_eq!(
                (hit, &root_out, &name_out),
                (want_hit, &want_root, &want_name),
                "match_sidebar mismatch for inside={inside:?} path={path:?}"
            );
        }
    }
}

#[test]
fn adversarial_probes_fail_closed_and_parity() {
    let mut probes = 0usize;
    let mut out = String::new();
    let mut name_out = String::new();
    let mut root_out = String::new();
    let mut scratch = S3PolicyJsonScratch::new();

    // 1. S3 cyclic DAGs, custom nodes, hostile persist strings, and ring wraparounds (140 probes).
    let mut cyclic = SuspendDag::new();
    let _ = cyclic.add_node(
        DeviceNodeId::Custom(10),
        DeviceClass::Platform,
        DevicePowerState::D3Hot,
        1,
    );
    let _ = cyclic.add_node(
        DeviceNodeId::Custom(20),
        DeviceClass::Storage,
        DevicePowerState::D3Cold,
        2,
    );
    let _ = cyclic.add_dependency(DeviceNodeId::Custom(10), DeviceNodeId::Custom(20));
    let _ = cyclic.add_dependency(DeviceNodeId::Custom(20), DeviceNodeId::Custom(10));
    let default_dag = SuspendDag::cranos_default();
    let wake = WakePolicy::none_enabled();

    for i in 0..140usize {
        let ring = sample_history_ring(i % 24);
        let note = format!(
            "probe-{i}:\"\\{}\x00\x07\x08\x0c\n\r\t\x1f-日本語",
            char::from_u32((i % 32) as u32).unwrap_or(' ')
        );
        let dag = if i % 3 == 0 { &cyclic } else { &default_dag };
        let target = if i % 2 == 0 {
            S3TargetProfile::BareMetalTarget
        } else {
            S3TargetProfile::QemuKvmTarget
        };
        let want = legacy_s3_policy_json(target, dag, wake, &ring, Some((i % 2 == 0, &note)));
        write_s3_policy_json_into(
            target,
            dag,
            wake,
            &ring,
            Some((i % 2 == 0, &note)),
            &mut scratch,
            &mut out,
        );
        assert_eq!(out, want);
        probes += 1;
    }

    // 2. Compose parsers + all 128 ASCII bytes through JSON streamers (200 probes).
    for byte in 0u8..128u8 {
        let ch = byte as char;
        let sample = format!("a{ch}b\"\\c{ch}");
        let texts = vec![sample.clone()];
        let want_q =
            legacy_compose_query_json(&sample, &sample, byte as u64, byte % 2 == 0, 3, &texts);
        write_compose_query_json_into(
            &sample,
            &sample,
            byte as u64,
            byte % 2 == 0,
            3,
            &texts,
            &mut out,
        );
        assert_eq!(out, want_q);
        probes += 1;
    }
    for i in 0..72usize {
        let probe = format!("  EaSe_In_{i}  ");
        assert_eq!(
            parse_compose_easing(&probe),
            legacy_compose_parse_easing(&probe)
        );
        assert_eq!(
            parse_compose_sensor_key(&probe),
            legacy_compose_parse_sensor_key(&probe)
        );
        assert_eq!(
            parse_compose_resize_dir(&probe),
            legacy_compose_parse_resize_dir(&probe)
        );
        probes += 1;
    }

    // 3. Shell UI duplicate detection & boundary lines across 0..=160 items (160 probes).
    for n in 0..160usize {
        let items: Vec<String> = (0..n)
            .map(|k| {
                if k % 11 == 0 {
                    String::from("clone-app")
                } else {
                    format!("app-{}", k % 37)
                }
            })
            .collect();
        let want = legacy_shell_mark_duplicates(&items);
        let mut got = vec![false; n];
        mark_duplicate_names_in(&items, |s| s.as_str(), |idx, dup| got[idx] = dup);
        assert_eq!(got, want);
        probes += 1;
    }

    // 4. Files UI non-canonical volumes, malformed paths, and extreme byte sizes (300 probes).
    let sticks = sample_sticks();
    let inside = [2, 2, 2, 1];
    let bad_vols = [
        "",
        "vol",
        "vol00",
        "vol000",
        "vol01",
        "vol+0",
        "vol-1",
        "vol99999999999999999999999999",
        "ntfs00",
        "ntfs+1",
        "data00",
        "data99999",
        "esp",
        "esp00",
        "esp1",
        "usb",
        "usb0",
        "usb1",
        "ram0",
        "ram",
    ];
    for i in 0..300usize {
        let vol = bad_vols[i % bad_vols.len()];
        let (want_name, want_root) = legacy_files_resolve_disk(inside, &sticks, vol);
        resolve_disk_label_and_root_into(inside, &sticks, vol, &mut name_out, &mut root_out);
        assert_eq!((&name_out, &root_out), (&want_name, &want_root));

        let hostile_path = match i % 5 {
            0 => format!("vol0:///../..//dir{i}///file"),
            1 => format!("/ntfs0///sub{i}/"),
            2 => format!("/usb1/item-{i}"),
            3 => String::from("////"),
            _ => format!("/ram/apps/p{i}"),
        };
        let (want_hit, want_mroot, want_mname) =
            legacy_files_match_sidebar(inside, &sticks, &hostile_path);
        let hit = match_sidebar_volume_for_path_into(
            inside,
            &sticks,
            &hostile_path,
            &mut root_out,
            &mut name_out,
        );
        assert_eq!(
            (hit, &root_out, &name_out),
            (want_hit, &want_mroot, &want_mname)
        );

        write_files_title_into(&hostile_path, &root_out, &name_out, i % 2 == 0, &mut out);
        assert_eq!(
            out,
            legacy_files_title(&hostile_path, &root_out, &name_out, i % 2 == 0)
        );

        let sz = u64::MAX.wrapping_sub((i as u64).wrapping_mul(1_000_000_007));
        out.clear();
        push_human_bytes_text(&mut out, sz);
        assert_eq!(out, legacy_files_bytes_text(sz));
        probes += 1;
    }

    assert!(probes >= 800, "expected >= 800 probes, ran {probes}");
}

#[test]
fn steady_state_zero_alloc_canary() {
    let dag = SuspendDag::cranos_default();
    let wake = WakePolicy::safe_default();
    let ring = sample_history_ring(16);
    let summary = run_app_catalog_selftest().expect("app catalog selftest");
    let texts = vec![
        String::from("Header"),
        String::from("Status: \"ready\" \\ 60Hz"),
        String::from("Items: 42"),
    ];
    let end_lines = vec![
        String::from("Editor has unsaved changes."),
        String::from("Terminal has a running job."),
        String::from("Files is copying an archive."),
        String::from("Browser has active downloads."),
        String::from("Notes is syncing."),
    ];
    let dup_items: Vec<String> = (0..24)
        .map(|i| {
            if i % 6 == 0 {
                String::from("Terminal")
            } else {
                format!("App-{i}")
            }
        })
        .collect();
    let sticks = sample_sticks();
    let inside = [2, 2, 1, 1];

    let mut scratch = S3PolicyJsonScratch::new();
    let mut out = String::with_capacity(4096);
    let mut aux_a = String::with_capacity(128);
    let mut aux_b = String::with_capacity(128);

    // Warm DAG scratch once before entering steady state.
    write_s3_policy_json_into(
        S3TargetProfile::BareMetalTarget,
        &dag,
        wake,
        &ring,
        Some((true, "ok")),
        &mut scratch,
        &mut out,
    );

    let (ops, allocs) = measure_allocs(|| {
        let mut ops = 0usize;
        for i in 0..1_000usize {
            write_s3_policy_json_into(
                S3TargetProfile::BareMetalTarget,
                &dag,
                wake,
                &ring,
                Some((true, "persisted")),
                &mut scratch,
                &mut out,
            );
            write_app_catalog_status_json_into(i as u64, Some(&summary), &mut out);
            write_app_catalog_selftest_json_into(i as u64, &summary, &mut out);

            black_box(parse_compose_easing("FastOutSlowIn"));
            black_box(parse_compose_sensor_key("CPU_FAN_PCT"));
            black_box(parse_compose_resize_dir("NorthEast"));
            write_compose_cell_key_into("slot-7", &mut aux_a);
            write_compose_ram_path_into("clock", &mut aux_b);
            write_compose_query_json_into("clock", "Clock", i as u64, true, 12, &texts, &mut out);
            write_compose_spawn_json_into(1, 2, 3, "clock", "Clock", &mut out);
            write_compose_invoke_instance_json_into(2, 3, 18, &texts, &mut out);
            write_compose_invoke_app_json_into("clock", 18, &texts, &mut out);
            write_compose_check_ok_into(12, 40, 4, 1, &mut out);
            write_compose_run_ok_into("clock", 12, "/ram/apps/clock.cp.cs", &mut out);
            write_compose_undo_ok_into("clock", 3, 9, &mut out);
            out.clear();
            push_compose_action_line(&mut out, 4, "inc", "Increment");
            write_compose_invoke_action_result_into(4, "clock", 2, true, &mut out);

            write_window_count_hint_into(3, &mut aux_a);
            write_ipv4_into([192, 168, 1, 25], &mut aux_a);
            write_perf_facts_into(245, 782, 4096, &mut out);
            write_container_detail_into("Linux", true, 3, &mut out);
            write_clipboard_about_into("Editor", "text/plain", 1280, &mut out);
            write_end_lines_joined_into(&end_lines, 4, &mut out);
            write_end_tag_into(9, 1, "end-wait", &mut aux_a);
            let mut dup_hits = 0usize;
            mark_duplicate_names_in(
                &dup_items,
                |s| s.as_str(),
                |_, dup| {
                    if dup {
                        dup_hits += 1;
                    }
                },
            );
            black_box(dup_hits);

            write_files_title_into(
                "vol0:/docs/work/notes",
                "vol0:/",
                "Linux Disk",
                false,
                &mut out,
            );
            write_item_count_command_into("Move", 4, " to Trash", &mut aux_a);
            write_clipboard_kept_status_into(4, true, &mut out);
            write_delete_confirm_into(4, &mut out);
            write_work_progress_detail_into(4_200_000, 12_000_000, 2, "bundle.tar", &mut out);
            write_preview_detail_into("Document", Some(4_200_000), &mut out);
            write_search_hit_place_into("vol0:/src/lib.rs", 88, &mut out);
            write_search_index_title_into(640, "vol0:/src", &mut out);
            resolve_disk_label_and_root_into(inside, &sticks, "vol1", &mut aux_a, &mut aux_b);
            let hit = match_sidebar_volume_for_path_into(
                inside,
                &sticks,
                "/usb1/photos/pic.png",
                &mut aux_a,
                &mut aux_b,
            );
            black_box(hit);

            ops += 35;
        }
        ops
    });

    assert_eq!(ops, 35_000);
    assert_eq!(
        allocs,
        (0, 0, 0),
        "steady-state canary must perform zero heap allocations across 35,000 operations"
    );
}

#[test]
fn paired_abab_benchmarks() {
    let dag = SuspendDag::cranos_default();
    let wake = WakePolicy::safe_default();
    let ring = sample_history_ring(16);
    let summary = run_app_catalog_selftest().expect("app catalog selftest");
    let texts = vec![
        String::from("Dashboard"),
        String::from("Latency: 2.4 ms \"ok\""),
        String::from("Containers: 3 active"),
        String::from("Storage: 84% free"),
    ];
    let end_lines = vec![
        String::from("Editor has unsaved work."),
        String::from("Files is copying data."),
        String::from("Terminal has a build running."),
        String::from("Browser is downloading."),
        String::from("Notes is syncing."),
    ];
    let dup_items: Vec<String> = (0..24)
        .map(|i| {
            if i % 5 == 0 {
                String::from("Terminal")
            } else {
                format!("Window-{i}")
            }
        })
        .collect();
    let sticks = sample_sticks();
    let inside = [2, 2, 1, 1];

    fn run_abab<FA, FB>(name: &str, iters: usize, mut run_a: FA, mut run_b: FB)
    where
        FA: FnMut(usize) -> usize,
        FB: FnMut(usize) -> usize,
    {
        let mut a_us = [0u128; 2];
        let mut b_us = [0u128; 2];
        let mut a_alloc = (0usize, 0usize, 0usize);
        let mut b_alloc = (0usize, 0usize, 0usize);

        for round in 0..2 {
            let t0 = Instant::now();
            let (hash_a, alloc_a) = measure_allocs(|| run_a(iters));
            a_us[round] = t0.elapsed().as_micros();
            a_alloc = alloc_a;

            let t1 = Instant::now();
            let (hash_b, alloc_b) = measure_allocs(|| run_b(iters));
            b_us[round] = t1.elapsed().as_micros();
            b_alloc = alloc_b;

            assert_eq!(hash_a, hash_b, "parity checksum mismatch on {name}");
            assert_eq!(alloc_b, (0, 0, 0), "B leg must have 0 allocs on {name}");
        }

        let a_best = a_us[0].min(a_us[1]).max(1);
        let b_best = b_us[0].min(b_us[1]).max(1);
        let speedup = a_best as f64 / b_best as f64;
        println!(
            "ABAB {name:<36} | A={a_best:>7}us ({:>6} allocs, {:>10} B) | B={b_best:>7}us ({:>2} allocs, {:>2} B) | {speedup:>5.2}x",
            a_alloc.0 + a_alloc.1,
            a_alloc.2,
            b_alloc.0 + b_alloc.1,
            b_alloc.2,
        );
    }

    // 1. S3 & app catalog policy JSON endpoints.
    let mut s3_scratch = S3PolicyJsonScratch::new();
    let mut s3_out = String::with_capacity(4096);
    write_s3_policy_json_into(
        S3TargetProfile::BareMetalTarget,
        &dag,
        wake,
        &ring,
        Some((true, "saved")),
        &mut s3_scratch,
        &mut s3_out,
    );
    run_abab(
        "s3_and_catalog_policy_json",
        3_000,
        |iters| {
            let mut acc = 0usize;
            for i in 0..iters {
                let a = legacy_s3_policy_json(
                    S3TargetProfile::BareMetalTarget,
                    &dag,
                    wake,
                    &ring,
                    Some((true, "saved")),
                );
                let b = legacy_app_catalog_status_json(i as u64, Some(&summary));
                let c = legacy_app_catalog_selftest_json(i as u64, &summary);
                acc = acc.wrapping_add(a.len() + b.len() + c.len());
                black_box((a, b, c));
            }
            acc
        },
        |iters| {
            let mut acc = 0usize;
            for i in 0..iters {
                write_s3_policy_json_into(
                    S3TargetProfile::BareMetalTarget,
                    &dag,
                    wake,
                    &ring,
                    Some((true, "saved")),
                    &mut s3_scratch,
                    &mut s3_out,
                );
                acc = acc.wrapping_add(s3_out.len());
                write_app_catalog_status_json_into(i as u64, Some(&summary), &mut s3_out);
                acc = acc.wrapping_add(s3_out.len());
                write_app_catalog_selftest_json_into(i as u64, &summary, &mut s3_out);
                acc = acc.wrapping_add(s3_out.len());
                black_box(s3_out.as_str());
            }
            acc
        },
    );

    // 2. Compose runtime parsers, keys & JSON responses.
    let mut cmp_out = String::with_capacity(1024);
    run_abab(
        "compose_rt_parse_keys_and_json",
        15_000,
        |iters| {
            let mut acc = 0usize;
            for i in 0..iters {
                let e = legacy_compose_parse_easing("EaseInOut") as usize;
                let s = legacy_compose_parse_sensor_key("GPU_FAN_PCT").map_or(0, |v| v as usize);
                let d = legacy_compose_parse_resize_dir("NorthWest") as usize;
                let q = legacy_compose_query_json("monitor", "Monitor", i as u64, true, 16, &texts);
                let sp = legacy_compose_spawn_json(1, 2, 3, "monitor", "Monitor");
                acc = acc.wrapping_add(e + s + d + q.len() + sp.len());
                black_box((q, sp));
            }
            acc
        },
        |iters| {
            let mut acc = 0usize;
            for i in 0..iters {
                let e = parse_compose_easing("EaseInOut") as usize;
                let s = parse_compose_sensor_key("GPU_FAN_PCT").map_or(0, |v| v as usize);
                let d = parse_compose_resize_dir("NorthWest") as usize;
                write_compose_query_json_into(
                    "monitor",
                    "Monitor",
                    i as u64,
                    true,
                    16,
                    &texts,
                    &mut cmp_out,
                );
                let q_len = cmp_out.len();
                write_compose_spawn_json_into(1, 2, 3, "monitor", "Monitor", &mut cmp_out);
                acc = acc.wrapping_add(e + s + d + q_len + cmp_out.len());
                black_box(cmp_out.as_str());
            }
            acc
        },
    );

    // 3. Shell UI menus, Control Center, notifications & duplicate detection.
    let mut sh_out = String::with_capacity(512);
    run_abab(
        "shell_ui_menus_cc_notif_and_dups",
        15_000,
        |iters| {
            let mut acc = 0usize;
            for _ in 0..iters {
                let ip = format!("{}.{}.{}.{}", 192, 168, 1, 25);
                let perf = format!("{}.{} tok/s, {}.{} GB/s, context {}", 24, 5, 78, 2, 4096);
                let cont = format!("{}, {}, {} windows", "Work Linux", "Saved", 3);
                let clip = format!("{}, {}, {} B", "Editor", "text/plain", 4096);
                let end = legacy_shell_end_lines(&end_lines, 4);
                let dups = legacy_shell_mark_duplicates(&dup_items);
                let dup_count = dups.iter().filter(|&&d| d).count();
                acc = acc.wrapping_add(
                    ip.len() + perf.len() + cont.len() + clip.len() + end.len() + dup_count,
                );
                black_box((ip, perf, cont, clip, end, dups));
            }
            acc
        },
        |iters| {
            let mut acc = 0usize;
            for _ in 0..iters {
                write_ipv4_into([192, 168, 1, 25], &mut sh_out);
                let l1 = sh_out.len();
                write_perf_facts_into(245, 782, 4096, &mut sh_out);
                let l2 = sh_out.len();
                write_container_detail_into("Work Linux", true, 3, &mut sh_out);
                let l3 = sh_out.len();
                write_clipboard_about_into("Editor", "text/plain", 4096, &mut sh_out);
                let l4 = sh_out.len();
                write_end_lines_joined_into(&end_lines, 4, &mut sh_out);
                let l5 = sh_out.len();
                let mut dup_count = 0usize;
                mark_duplicate_names_in(
                    &dup_items,
                    |s| s.as_str(),
                    |_, d| {
                        if d {
                            dup_count += 1;
                        }
                    },
                );
                acc = acc.wrapping_add(l1 + l2 + l3 + l4 + l5 + dup_count);
                black_box(sh_out.as_str());
            }
            acc
        },
    );

    // 4. Files UI titles, volume matching, transfer progress & menu commands.
    let mut f_out = String::with_capacity(256);
    let mut f_root = String::with_capacity(64);
    let mut f_name = String::with_capacity(64);
    run_abab(
        "files_ui_title_disk_progress_and_cmds",
        15_000,
        |iters| {
            let mut acc = 0usize;
            for _ in 0..iters {
                let (_, mroot, mname) =
                    legacy_files_match_sidebar(inside, &sticks, "/usb1/photos/album/img.jpg");
                let (dname, droot) = legacy_files_resolve_disk(inside, &sticks, "ntfs1");
                let title = legacy_files_title(
                    "vol0:/.Trash/1000/files/project",
                    "vol0:/",
                    "Linux Disk",
                    true,
                );
                let prog = format!(
                    "{} of {}. {}",
                    legacy_files_bytes_text(4_200_000),
                    legacy_files_bytes_text(12_000_000),
                    "bundle.tar"
                );
                let cmd = format!("Move {} Items to Trash", 4);
                acc = acc.wrapping_add(
                    mroot.len()
                        + mname.len()
                        + dname.len()
                        + droot.len()
                        + title.len()
                        + prog.len()
                        + cmd.len(),
                );
                black_box((mroot, mname, dname, droot, title, prog, cmd));
            }
            acc
        },
        |iters| {
            let mut acc = 0usize;
            for _ in 0..iters {
                let _ = match_sidebar_volume_for_path_into(
                    inside,
                    &sticks,
                    "/usb1/photos/album/img.jpg",
                    &mut f_root,
                    &mut f_name,
                );
                let l1 = f_root.len() + f_name.len();
                resolve_disk_label_and_root_into(
                    inside,
                    &sticks,
                    "ntfs1",
                    &mut f_name,
                    &mut f_root,
                );
                let l2 = f_name.len() + f_root.len();
                write_files_title_into(
                    "vol0:/.Trash/1000/files/project",
                    "vol0:/",
                    "Linux Disk",
                    true,
                    &mut f_out,
                );
                let l3 = f_out.len();
                write_work_progress_detail_into(4_200_000, 12_000_000, 1, "bundle.tar", &mut f_out);
                let l4 = f_out.len();
                write_item_count_command_into("Move", 4, " to Trash", &mut f_out);
                let l5 = f_out.len();
                acc = acc.wrapping_add(l1 + l2 + l3 + l4 + l5);
                black_box(f_out.as_str());
            }
            acc
        },
    );

    // 5. Combined 60 Hz frame + live policy snapshot.
    run_abab(
        "combined_60hz_frame_and_policy",
        3_000,
        |iters| {
            let mut acc = 0usize;
            for i in 0..iters {
                let s3 = legacy_s3_policy_json(
                    S3TargetProfile::BareMetalTarget,
                    &dag,
                    wake,
                    &ring,
                    None,
                );
                let q = legacy_compose_query_json("shell", "Shell", i as u64, false, 8, &texts);
                let perf = format!("{}.{} tok/s, {}.{} GB/s, context {}", 24, 5, 78, 2, 4096);
                let (_, mroot, mname) =
                    legacy_files_match_sidebar(inside, &sticks, "vol0:/docs/notes.md");
                let title = legacy_files_title("vol0:/docs/notes.md", &mroot, &mname, false);
                acc = acc.wrapping_add(s3.len() + q.len() + perf.len() + title.len());
                black_box((s3, q, perf, title));
            }
            acc
        },
        |iters| {
            let mut acc = 0usize;
            for i in 0..iters {
                write_s3_policy_json_into(
                    S3TargetProfile::BareMetalTarget,
                    &dag,
                    wake,
                    &ring,
                    None,
                    &mut s3_scratch,
                    &mut s3_out,
                );
                let l1 = s3_out.len();
                write_compose_query_json_into(
                    "shell",
                    "Shell",
                    i as u64,
                    false,
                    8,
                    &texts,
                    &mut cmp_out,
                );
                let l2 = cmp_out.len();
                write_perf_facts_into(245, 782, 4096, &mut sh_out);
                let l3 = sh_out.len();
                let _ = match_sidebar_volume_for_path_into(
                    inside,
                    &sticks,
                    "vol0:/docs/notes.md",
                    &mut f_root,
                    &mut f_name,
                );
                write_files_title_into("vol0:/docs/notes.md", &f_root, &f_name, false, &mut f_out);
                let l4 = f_out.len();
                acc = acc.wrapping_add(l1 + l2 + l3 + l4);
                black_box((s3_out.as_str(), f_out.as_str()));
            }
            acc
        },
    );
}
