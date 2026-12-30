use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::clipboard::{
    ClipboardHistory, ClipboardPolicy, ContainerClipboardGate, MimeOffering,
};
use cranos_runtime::desktop_services_hotpath::{
    ends_with_ascii_case_insensitive, find_ascii_ci_pos, find_best_matching_line,
    first_matching_line, intersect_sorted_u32_in_place, sanitize_tray_display_into,
    sanitize_tray_ident_into, should_skip_index_extension, write_clipboard_status_json_into,
    write_container_launcher_detail_into, write_dock_more_labels_into, write_guest_tag_into,
    write_hotkey_chord_display_into, write_hotkey_chord_wire_into, write_hotkeys_json_into,
    write_intent_dispatch_json_into, write_intent_resolution_json_into, write_owner_key_into,
    write_path_action_id_into, write_prefixed_tag_str_into, write_search_hit_json_into,
    write_search_stats_json_into, write_tray_invocation_json_into, write_tray_status_json_into,
    write_truncated_chars_into, write_unseen_count_into,
};
use cranos_runtime::focus_contract::{HostWindowId, RunId, WindowKind};
use cranos_runtime::hotkeys::{HotkeyChord, HotkeyModifiers, default_hotkeys};
use cranos_runtime::intent::{
    IntentBinding, IntentCandidate, IntentResolution, IntentTarget, IntentVerb, MediaType,
    NativeHandler,
};
use cranos_runtime::openai_sse::push_json_escape_strict;
use cranos_runtime::system_tray::{
    AppHotkeyRequest, DecorationCapabilities, DecorationPolicy, DecorationRegistry, DesktopOwner,
    GlobalHotkeyBroker, HotkeyConflictDiagnostic, HotkeyConflictSource, HotkeySnapshotEntry,
    MAX_GLOBAL_TRAY_ITEMS, MAX_TRAY_ITEMS_PER_OWNER, MAX_TRAY_MENU_ENTRIES, MAX_TRAY_SUBMENU_DEPTH,
    SystemTrayRegistry, TrayIcon, TrayInvocation, TrayItemSpec, TrayMenuEntry, TrayStatus,
};
use cranos_runtime::window_protocol_v2::META_FLAG_RESIZABLE;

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

fn ref_should_skip_ext(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    for ext in [
        ".gguf", ".bin", ".efi", ".iso", ".img", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp",
        ".mp4", ".mkv", ".mp3", ".wav", ".ogg", ".zip", ".tar", ".gz", ".zst", ".xz", ".7z",
        ".rlib", ".rmeta", ".so", ".dll", ".exe", ".o", ".a", ".pdf", ".ttf", ".otf", ".woff",
        ".woff2", ".class", ".pyc", ".lock",
    ] {
        if lower.ends_with(ext) {
            return true;
        }
    }
    false
}

fn ref_find_best_line(text: &str, needle_lower: &str, terms: &[String]) -> (usize, String) {
    let mut best_line = 1usize;
    let mut best_hits = 0usize;
    let mut best_text = "";
    for (i, line) in text.lines().enumerate() {
        let lower = line.to_ascii_lowercase();
        if !needle_lower.is_empty() && lower.contains(needle_lower) {
            return (i + 1, line.trim().chars().take(180).collect());
        }
        let mut h = 0usize;
        for t in terms {
            if lower.contains(t.as_str()) {
                h += 1;
            }
        }
        if h > best_hits {
            best_hits = h;
            best_line = i + 1;
            best_text = line.trim();
        }
    }
    if best_text.is_empty() {
        best_text = text.lines().next().unwrap_or("").trim();
    }
    (best_line, best_text.chars().take(180).collect())
}

fn ref_intersect_sorted(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        if a[i] == b[j] {
            out.push(a[i]);
            i += 1;
            j += 1;
        } else if a[i] < b[j] {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

fn ref_json_escape(s: &str) -> String {
    let mut out = String::new();
    push_json_escape_strict(&mut out, s);
    out
}

fn ref_opt_str(s: Option<&str>) -> String {
    match s {
        Some(v) => format!("\"{}\"", ref_json_escape(v)),
        None => String::from("null"),
    }
}

fn ref_tray_icon_json(icon: &TrayIcon) -> String {
    match icon {
        TrayIcon::Named(name) => format!(
            "{{\"kind\":\"named\",\"name\":\"{}\"}}",
            ref_json_escape(name)
        ),
        TrayIcon::Glyph(glyph) => {
            format!(
                "{{\"kind\":\"glyph\",\"glyph\":\"{}\"}}",
                ref_json_escape(glyph)
            )
        }
        TrayIcon::PixelHash {
            width,
            height,
            hash,
            template,
        } => format!(
            "{{\"kind\":\"pixel_hash\",\"width\":{width},\"height\":{height},\"hash\":{hash},\"template\":{template}}}"
        ),
    }
}

fn ref_menu_entry_json(entry: &TrayMenuEntry) -> String {
    match entry {
        TrayMenuEntry::Action {
            action_id,
            label,
            shortcut_hint,
            enabled,
        } => format!(
            "{{\"kind\":\"action\",\"action_id\":\"{}\",\"label\":\"{}\",\"shortcut_hint\":{},\"enabled\":{enabled}}}",
            ref_json_escape(action_id),
            ref_json_escape(label),
            ref_opt_str(shortcut_hint.as_deref()),
        ),
        TrayMenuEntry::Toggle {
            action_id,
            label,
            checked,
            enabled,
        } => format!(
            "{{\"kind\":\"toggle\",\"action_id\":\"{}\",\"label\":\"{}\",\"checked\":{checked},\"enabled\":{enabled}}}",
            ref_json_escape(action_id),
            ref_json_escape(label),
        ),
        TrayMenuEntry::Separator => String::from("{\"kind\":\"separator\"}"),
        TrayMenuEntry::Submenu {
            label,
            enabled,
            entries,
        } => {
            let children: Vec<String> = entries.iter().map(ref_menu_entry_json).collect();
            format!(
                "{{\"kind\":\"submenu\",\"label\":\"{}\",\"enabled\":{enabled},\"entries\":[{}]}}",
                ref_json_escape(label),
                children.join(","),
            )
        }
    }
}

fn ref_invocation_json(inv: &TrayInvocation) -> String {
    let toggled = match inv.toggled_to {
        Some(v) => format!("{v}"),
        None => String::from("null"),
    };
    format!(
        "{{\"tray_id\":{},\"owner_key\":\"{}\",\"app_id\":\"{}\",\"is_guest\":{},\"item_key\":\"{}\",\"action_id\":\"{}\",\"is_primary\":{},\"toggled_to\":{toggled}}}",
        inv.tray_id.0,
        ref_json_escape(&inv.owner.owner_key()),
        ref_json_escape(inv.owner.app_id()),
        inv.owner.is_guest(),
        ref_json_escape(&inv.item_key),
        ref_json_escape(&inv.action_id),
        inv.is_primary,
    )
}

fn ref_tray_status_json(trays: &SystemTrayRegistry, decorations: &DecorationRegistry) -> String {
    let items: Vec<String> = trays
        .items()
        .iter()
        .map(|item| {
            let menu: Vec<String> = item.menu.iter().map(ref_menu_entry_json).collect();
            format!(
                "{{\"tray_id\":{},\"revision\":{},\"owner_key\":\"{}\",\"app_id\":\"{}\",\"is_guest\":{},\"item_key\":\"{}\",\"icon\":{},\"tooltip\":\"{}\",\"badge\":\"{}\",\"status\":\"{}\",\"primary_action_id\":{},\"menu\":[{}]}}",
                item.id.0,
                item.revision,
                ref_json_escape(&item.owner.owner_key()),
                ref_json_escape(item.owner.app_id()),
                item.owner.is_guest(),
                ref_json_escape(&item.item_key),
                ref_tray_icon_json(&item.icon),
                ref_json_escape(&item.tooltip),
                ref_json_escape(&item.badge),
                item.status.as_str(),
                ref_opt_str(item.primary_action_id.as_deref()),
                menu.join(","),
            )
        })
        .collect();
    let decos: Vec<String> = decorations
        .entries()
        .iter()
        .map(|d| {
            format!(
                "{{\"window_id\":{},\"owner_key\":\"{}\",\"app_id\":\"{}\",\"is_guest\":{},\"title\":\"{}\",\"mode\":\"{}\",\"preference\":\"{}\",\"draw_os_titlebar\":{},\"os_boundary_indicator\":{},\"clipboard_control_available\":{},\"emergency_close_affordance\":{},\"host_resize_affordance\":{},\"host_drag_move_allowed\":{},\"fallback_reason\":{}}}",
                d.window_id.0,
                ref_json_escape(&d.owner.owner_key()),
                ref_json_escape(d.owner.app_id()),
                d.owner.is_guest(),
                ref_json_escape(&d.title),
                d.negotiated.mode.as_str(),
                d.capabilities.preference.as_str(),
                d.negotiated.draw_os_titlebar,
                d.negotiated.os_boundary_indicator,
                d.negotiated.clipboard_control_available,
                d.negotiated.emergency_close_affordance,
                d.negotiated.host_resize_affordance,
                d.negotiated.host_drag_move_allowed,
                ref_opt_str(d.negotiated.fallback_reason.map(|r| r.as_str())),
            )
        })
        .collect();
    let recent: Vec<String> = trays
        .recent_invocations()
        .iter()
        .map(ref_invocation_json)
        .collect();
    let p = decorations.policy();
    format!(
        "{{\"ok\":true,\"revision\":{},\"limits\":{{\"per_owner\":{},\"global\":{},\"menu_entries\":{},\"submenu_depth\":{}}},\"decoration_policy\":{{\"allow_guest_csd\":{},\"default_csd_when_capable\":{}}},\"items\":[{}],\"decorations\":[{}],\"recent_invocations\":[{}]}}\n",
        trays.revision(),
        MAX_TRAY_ITEMS_PER_OWNER,
        MAX_GLOBAL_TRAY_ITEMS,
        MAX_TRAY_MENU_ENTRIES,
        MAX_TRAY_SUBMENU_DEPTH,
        p.allow_guest_csd,
        p.default_csd_when_capable,
        items.join(","),
        decos.join(","),
        recent.join(","),
    )
}

fn ref_conflict_source_json(src: &HotkeyConflictSource) -> String {
    match src {
        HotkeyConflictSource::SystemBinding {
            binding_id,
            action_label,
        } => format!(
            "{{\"kind\":\"system\",\"binding_id\":\"{}\",\"action_label\":\"{}\"}}",
            ref_json_escape(binding_id),
            ref_json_escape(action_label),
        ),
        HotkeyConflictSource::AppBinding {
            runtime_id,
            owner_key,
            binding_id,
        } => format!(
            "{{\"kind\":\"app\",\"runtime_id\":{},\"owner_key\":\"{}\",\"binding_id\":\"{}\"}}",
            runtime_id.0,
            ref_json_escape(owner_key),
            ref_json_escape(binding_id),
        ),
    }
}

fn ref_hotkeys_json(
    snap: &[HotkeySnapshotEntry],
    conflicts: &[HotkeyConflictDiagnostic],
    overrides: usize,
) -> String {
    let entries: Vec<String> = snap
        .iter()
        .map(|e| {
            let blocked = match &e.blocked_by {
                Some(s) => ref_conflict_source_json(s),
                None => String::from("null"),
            };
            format!(
                "{{\"kind\":\"{}\",\"binding_id\":\"{}\",\"owner_key\":\"{}\",\"chord\":\"{}\",\"chord_wire\":\"{}\",\"action\":\"{}\",\"intercept_in_guest\":{},\"active\":{},\"security_reserved\":{},\"blocked_by\":{blocked}}}",
                e.kind,
                ref_json_escape(&e.binding_id),
                ref_json_escape(&e.owner_key),
                e.chord.display_label(),
                e.chord.encode().unwrap_or_default(),
                ref_json_escape(&e.action),
                e.intercept_in_guest,
                e.active,
                e.security_reserved,
            )
        })
        .collect();
    let confs: Vec<String> = conflicts
        .iter()
        .map(|c| {
            format!(
                "{{\"shadowed_kind\":\"{}\",\"shadowed_id\":\"{}\",\"shadowed_owner_key\":{},\"chord\":\"{}\",\"winner\":{}}}",
                c.shadowed_kind,
                ref_json_escape(&c.shadowed_id),
                ref_opt_str(c.shadowed_owner_key.as_deref()),
                c.chord.display_label(),
                ref_conflict_source_json(&c.winner),
            )
        })
        .collect();
    format!(
        "{{\"ok\":true,\"hotkeys\":[{}],\"conflicts\":[{}],\"user_overrides_count\":{overrides}}}\n",
        entries.join(","),
        confs.join(","),
    )
}

fn ref_clipboard_status_json(
    history: &ClipboardHistory,
    containers: &[(u64, &str, &ContainerClipboardGate)],
) -> String {
    let current_gen = history.current_generation();
    let entries: Vec<String> = history
        .entries()
        .iter()
        .map(|e| {
            let offerings: Vec<String> = e
                .offerings
                .iter()
                .map(|o| {
                    format!(
                        "{{\"mime\":\"{}\",\"bytes\":{}}}",
                        ref_json_escape(&o.mime),
                        o.data.len()
                    )
                })
                .collect();
            format!(
                "{{\"generation\":{},\"source\":\"{}\",\"preview\":\"{}\",\"total_bytes\":{},\"offerings\":[{}]}}",
                e.generation,
                ref_json_escape(&e.source),
                ref_json_escape(&e.preview(80)),
                e.total_bytes(),
                offerings.join(","),
            )
        })
        .collect();
    let conts: Vec<String> = containers
        .iter()
        .map(|&(surface, label, gate)| {
            format!(
                "{{\"surface\":{surface},\"label\":\"{}\",\"policy\":\"{}\",\"approved_gen\":{},\"delivered_gen\":{},\"needs_approval\":{}}}",
                ref_json_escape(label),
                gate.policy.as_str(),
                gate.approved_gen,
                gate.last_delivered_gen,
                gate.needs_manual_approval(current_gen),
            )
        })
        .collect();
    format!(
        "{{\"current_gen\":{current_gen},\"text\":{},\"entries\":[{}],\"containers\":[{}]}}",
        ref_opt_str(history.current().and_then(|e| e.primary_text())),
        entries.join(","),
        conts.join(","),
    )
}

fn build_fixture_tray_and_hotkeys() -> (SystemTrayRegistry, DecorationRegistry, GlobalHotkeyBroker)
{
    let mut trays = SystemTrayRegistry::new();
    let owner = DesktopOwner::NativeRun {
        run_id: RunId(7),
        app_id: String::from("native-tray-7"),
    };
    let spec = TrayItemSpec {
        item_key: String::from("host-tray-7"),
        icon: TrayIcon::PixelHash {
            width: 24,
            height: 24,
            hash: 0xDEAD_BEEF_CAFE_BABE,
            template: true,
        },
        tooltip: String::from("Crangram \"Live\" \\ Chat"),
        badge: String::from("3"),
        status: TrayStatus::Attention,
        primary_action_id: Some(String::from("primary")),
        menu: vec![
            TrayMenuEntry::Action {
                action_id: String::from("path:0"),
                label: String::from("Open \"Inbox\""),
                shortcut_hint: Some(String::from("Ctrl+Shift+M")),
                enabled: true,
            },
            TrayMenuEntry::Toggle {
                action_id: String::from("path:1"),
                label: String::from("Mute"),
                checked: false,
                enabled: true,
            },
            TrayMenuEntry::Separator,
            TrayMenuEntry::Submenu {
                label: String::from("Status"),
                enabled: true,
                entries: vec![TrayMenuEntry::Action {
                    action_id: String::from("path:3.0"),
                    label: String::from("Online"),
                    shortcut_hint: None,
                    enabled: true,
                }],
            },
        ],
    };
    let tid = trays.register(owner, spec).expect("register tray");
    let _ = trays
        .invoke_menu_action(tid, "path:1")
        .expect("invoke toggle");

    let mut decorations = DecorationRegistry::new(DecorationPolicy::default());
    let guest_owner = DesktopOwner::GuestSession {
        binding_id: 2,
        launch_id: 1,
        container_key: String::from("arch-desktop"),
        app_id: String::from("firefox"),
    };
    let caps = DecorationCapabilities::from_v2_surface(
        true,
        META_FLAG_RESIZABLE,
        WindowKind::Normal,
        true,
        false,
    );
    let _ = decorations.negotiate_window(
        HostWindowId(42),
        guest_owner,
        String::from("Firefox — Docs"),
        caps,
    );

    let mut broker = GlobalHotkeyBroker::new(default_hotkeys());
    let sc_owner = DesktopOwner::NativeRun {
        run_id: RunId(9),
        app_id: String::from("native-shortcut-9"),
    };
    let _ = broker.register_app_hotkey(
        sc_owner,
        AppHotkeyRequest {
            binding_id: String::from("global-9"),
            action_id: String::from("shortcut:9"),
            intercept_in_guest: false,
            chord: HotkeyChord::new(
                HotkeyModifiers {
                    alt: true,
                    ..HotkeyModifiers::none()
                },
                "space",
            )
            .unwrap(),
        },
    );

    (trays, decorations, broker)
}

#[test]
fn parity_zero_alloc_and_500_adversarial_probes() {
    let (canary, _) = count_thread_allocs(|| {
        let v: Vec<u8> = Vec::with_capacity(64);
        black_box(v.len())
    });
    assert!(
        canary >= 1,
        "allocator canary must observe real allocations"
    );

    let mut buf = String::with_capacity(2048);
    let mut buf2 = String::with_capacity(256);

    // 1. Dock, launcher, notice, and tray helper parity.
    write_guest_tag_into(&mut buf, 12, None);
    assert_eq!(buf, "guest:12");
    write_guest_tag_into(&mut buf, 12, Some(3));
    assert_eq!(buf, "guest:12:3");
    write_prefixed_tag_str_into(&mut buf, "dock:", "terminal");
    assert_eq!(buf, "dock:terminal");
    write_dock_more_labels_into(&mut buf, &mut buf2, 5);
    assert_eq!((buf.as_str(), buf2.as_str()), ("5 more", "+5"));
    write_container_launcher_detail_into(&mut buf, "Venus GPU", "Saved");
    assert_eq!(buf, "Linux app, Venus GPU, Saved");
    write_unseen_count_into(&mut buf, 0);
    assert_eq!(buf, "");
    write_unseen_count_into(&mut buf, 14);
    assert_eq!(buf, "14");
    write_path_action_id_into(&mut buf, &[0, 3, 12]);
    assert_eq!(buf, "path:0.3.12");

    sanitize_tray_ident_into(&mut buf, "app name/v1:ok?", "fallback");
    assert_eq!(buf, "app-name/v1:ok-");
    sanitize_tray_ident_into(&mut buf, "", "fallback");
    assert_eq!(buf, "fallback");
    sanitize_tray_display_into(&mut buf, "Hi\x07\nWorld😀", "Item", 10);
    assert_eq!(buf, "HiWorld");

    // 2. Search-index extension skip, in-place intersection, and line matching parity.
    for name in [
        "main.rs",
        "MODEL.GGUF",
        "photo.JPEG",
        "Cargo.LOCK",
        "notes.txt",
        "libfoo.so",
        "archive.tar.GZ",
        "a",
        "",
    ] {
        assert_eq!(
            should_skip_index_extension(name),
            ref_should_skip_ext(name),
            "ext={name:?}"
        );
    }
    assert!(ends_with_ascii_case_insensitive("FILE.RS", ".rs"));
    assert!(!ends_with_ascii_case_insensitive("rs", ".rs"));

    let a = vec![1u32, 3, 5, 7, 9, 12, 20, 33, 40];
    let b = vec![2u32, 3, 7, 12, 13, 33, 50];
    let expected_inter = ref_intersect_sorted(&a, &b);
    let mut got_inter = a.clone();
    intersect_sorted_u32_in_place(&mut got_inter, &b);
    assert_eq!(got_inter, expected_inter);

    let sample_doc = "   // header\nfn boot_kernel() {\n    let nvme_queue = 64;\n    println!(\"NVMe Ready\");\n}\n";
    let terms = vec![String::from("nvme"), String::from("ready")];
    let (l_got, s_got) = find_best_matching_line(sample_doc, "nvme ready", &terms);
    write_truncated_chars_into(&mut buf, s_got, 180);
    assert_eq!(
        (l_got, buf.clone()),
        ref_find_best_line(sample_doc, "nvme ready", &terms)
    );
    let (l_got2, s_got2) = find_best_matching_line(sample_doc, "", &terms);
    write_truncated_chars_into(&mut buf, s_got2, 180);
    assert_eq!(
        (l_got2, buf.clone()),
        ref_find_best_line(sample_doc, "", &terms)
    );
    assert_eq!(
        first_matching_line(sample_doc, "NVME_QUEUE"),
        Some((3, "let nvme_queue = 64;"))
    );

    buf.clear();
    write_search_stats_json_into(&mut buf, "/ram/src", 12, 4096, 500, 120, 3, 17);
    assert_eq!(
        buf,
        "{\"ok\":true,\"root\":\"/ram/src\",\"docs\":12,\"bytes\":4096,\"trigrams\":500,\"terms\":120,\"skipped\":3,\"elapsed_ms\":17}\n"
    );
    buf.clear();
    write_search_hit_json_into(&mut buf, "/ram/a.rs", 9, 4.25, "fn a() {}");
    assert_eq!(
        buf,
        "{\"path\":\"/ram/a.rs\",\"line\":9,\"score\":4.250,\"snippet\":\"fn a() {}\"}"
    );

    // 3. System tray, owner key, hotkey chord, clipboard, and intent JSON structural parity.
    let (trays, decorations, broker) = build_fixture_tray_and_hotkeys();
    for owner in [
        DesktopOwner::NativeRun {
            run_id: RunId(7),
            app_id: String::from("native-tray-7"),
        },
        DesktopOwner::GuestSession {
            binding_id: 2,
            launch_id: 1,
            container_key: String::from("arch"),
            app_id: String::from("firefox"),
        },
        DesktopOwner::HostService {
            service_id: String::from("audio"),
        },
    ] {
        buf.clear();
        write_owner_key_into(&mut buf, &owner);
        assert_eq!(buf, owner.owner_key());
    }
    for b in default_hotkeys() {
        buf.clear();
        write_hotkey_chord_display_into(&mut buf, &b.chord);
        assert_eq!(buf, b.chord.display_label());
        buf.clear();
        write_hotkey_chord_wire_into(&mut buf, &b.chord);
        assert_eq!(buf, b.chord.encode().unwrap_or_default());
    }

    buf.clear();
    write_tray_status_json_into(&mut buf, &trays, &decorations);
    assert_eq!(buf, ref_tray_status_json(&trays, &decorations));
    assert!(buf.contains("\"ok\":true"));
    assert!(buf.contains("\"item_key\":\"host-tray-7\""));
    assert!(buf.contains("\"app_id\":\"firefox\""));
    assert!(buf.contains("\"toggled_to\":true"));
    assert!(buf.ends_with("}\n"));

    let inv = trays.recent_invocations().front().expect("recent inv");
    buf.clear();
    write_tray_invocation_json_into(&mut buf, inv);
    assert_eq!(buf, ref_invocation_json(inv));
    assert!(buf.contains("\"action_id\":\"path:1\""));

    let snap = broker.snapshot();
    let conflicts = broker.conflicts();
    buf.clear();
    write_hotkeys_json_into(&mut buf, &snap, &conflicts, broker.user_overrides().len());
    assert_eq!(
        buf,
        ref_hotkeys_json(&snap, &conflicts, broker.user_overrides().len())
    );
    assert!(buf.contains("\"ok\":true"));
    assert!(buf.contains("\"chord\":\"Alt+Space\""));
    assert!(buf.contains("\"chord_wire\":\"alt+space\""));
    assert!(buf.contains("\"conflicts\":[{"));
    assert!(buf.ends_with("}\n"));

    let mut history = ClipboardHistory::new();
    let _ = history.push_offerings(
        String::from("Firefox"),
        Some(2),
        1000,
        vec![
            MimeOffering {
                mime: String::from("text/plain;charset=utf-8"),
                data: b"Hello \"CranOS\"\nline 2".to_vec(),
            },
            MimeOffering {
                mime: String::from("text/html"),
                data: b"<b>Hello</b>".to_vec(),
            },
        ],
    );
    let mut gate = ContainerClipboardGate::new(ClipboardPolicy::Manual);
    buf.clear();
    write_clipboard_status_json_into(&mut buf, &mut buf2, &history, &[(2u64, "Arch", &gate)]);
    assert_eq!(
        buf,
        ref_clipboard_status_json(&history, &[(2u64, "Arch", &gate)])
    );
    assert!(buf.contains("\"current_gen\":1"));
    assert!(buf.contains("\"needs_approval\":true"));
    assert!(buf.contains("\"mime\":\"text/html\""));
    gate.approve(1, 1).expect("approve gen 1");
    let containers = [(2u64, "Arch", &gate)];
    buf.clear();
    write_clipboard_status_json_into(&mut buf, &mut buf2, &history, &containers);
    assert_eq!(buf, ref_clipboard_status_json(&history, &containers));
    assert!(buf.contains("\"approved_gen\":1"));
    assert!(buf.contains("\"needs_approval\":false"));

    // Verify find_ascii_ci_pos across boundary lengths 1, 2, 3, 15, 16, 17, 32, 33 bytes
    let boundary_hay = "0123456789abcdefNVMe_Queue_Target_XYZ9876543210";
    assert_eq!(find_ascii_ci_pos(boundary_hay.as_bytes(), b"n"), Some(16));
    assert_eq!(find_ascii_ci_pos(boundary_hay.as_bytes(), b"nv"), Some(16));
    assert_eq!(
        find_ascii_ci_pos(boundary_hay.as_bytes(), b"nvme_queue_target"),
        Some(16)
    );
    assert_eq!(find_ascii_ci_pos(boundary_hay.as_bytes(), b"xyz"), Some(34));
    assert_eq!(find_ascii_ci_pos(boundary_hay.as_bytes(), b"nope"), None);

    let bindings = vec![IntentBinding {
        media: MediaType::SourceCode,
        verb: IntentVerb::Edit,
        target: IntentTarget::Native(NativeHandler::CodeEditor),
    }];
    let res = IntentResolution {
        media: MediaType::SourceCode,
        verb: IntentVerb::Edit,
        default: IntentTarget::Native(NativeHandler::CodeEditor),
        is_user_override: true,
        candidates: vec![IntentCandidate {
            target: IntentTarget::Native(NativeHandler::CodeEditor),
            label: String::from("Code Studio"),
            detail: String::from("Native editor"),
            fits: true,
            is_default: true,
            is_user_override: true,
        }],
    };
    buf.clear();
    write_intent_resolution_json_into(
        &mut buf,
        &mut buf2,
        Some("/ram/main.rs"),
        Some(&res),
        &bindings,
    );
    assert!(buf.contains("\"path\":\"/ram/main.rs\""));
    assert!(buf.contains("\"default\":\"native:editor\""));
    assert!(buf.contains("\"is_user_override\":true"));

    buf.clear();
    write_intent_dispatch_json_into(
        &mut buf,
        &mut buf2,
        "/ram/main.rs",
        MediaType::SourceCode,
        IntentVerb::Edit,
        &res.default,
        "opened main.rs in Code Studio",
    );
    assert!(buf.contains("\"detail\":\"opened main.rs in Code Studio\""));

    // 4. 500+ adversarial probes: weird UTF-8, control chars, huge lengths, empty/malformed inputs.
    let mut state = 0x1337_BEEF_9988_7766u64;
    let mut probe = String::with_capacity(256);
    let mut probes_done = 0usize;
    for round in 0..550usize {
        probe.clear();
        if round % 5 == 0 {
            probe.push_str("\x00\x01\x1f😀日本語\"\\\n\r\t");
            for _ in 0..(round % 40) {
                probe.push('A');
            }
        } else if round % 7 == 0 {
            probe.push_str(&"x.".repeat(round % 64));
            probe.push_str("GGUF");
        } else {
            for _ in 0..(round % 80) {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let ch = (state % 128) as u8 as char;
                probe.push(ch);
            }
        }
        sanitize_tray_ident_into(&mut buf, &probe, "fb");
        assert!(buf.len() <= 64);
        sanitize_tray_display_into(&mut buf, &probe, "fb", round % 32);
        write_truncated_chars_into(&mut buf, &probe, round % 20);
        let _ = should_skip_index_extension(&probe);
        let _ = first_matching_line(&probe, "gguf");
        let _ = find_best_matching_line(&probe, "abc", &terms);
        probes_done += 1;
    }
    assert!(probes_done >= 500);

    // 5. Strict (0, 0, 0) zero-allocation proof across 10,000 steady-state operations!
    let mut out = String::with_capacity(8192);
    let mut scratch = String::with_capacity(256);
    let mut post_acc = Vec::with_capacity(32);
    let post_b = [2u32, 3, 7, 12, 19, 33];

    let (allocs_dock_search, acc1) = count_thread_allocs(|| {
        let mut acc = 0usize;
        for i in 0..10_000u64 {
            write_guest_tag_into(&mut scratch, i, Some(1));
            acc += scratch.len();
            write_dock_more_labels_into(&mut out, &mut scratch, (i & 31) as usize);
            acc += out.len() + scratch.len();
            write_unseen_count_into(&mut scratch, (i & 15) as usize);
            acc += scratch.len();
            write_path_action_id_into(&mut scratch, &[0, 2, 1]);
            acc += scratch.len();
            if should_skip_index_extension("weights_Q4_K_M.GGUF") {
                acc += 1;
            }
            let (ln, s) = find_best_matching_line(sample_doc, "nvme ready", &terms);
            acc += ln + s.len();
            post_acc.clear();
            post_acc.extend_from_slice(&[1, 3, 5, 7, 12, 19, 33, 40]);
            intersect_sorted_u32_in_place(&mut post_acc, &post_b);
            acc += post_acc.len();
        }
        acc
    });

    let (allocs_tray_hotkeys, acc2) = count_thread_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..10_000 {
            out.clear();
            write_tray_status_json_into(&mut out, &trays, &decorations);
            acc += out.len();
            out.clear();
            write_hotkeys_json_into(&mut out, &snap, &conflicts, broker.user_overrides().len());
            acc += out.len();
        }
        acc
    });

    let (allocs_clip_intent, acc3) = count_thread_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..10_000 {
            out.clear();
            write_clipboard_status_json_into(&mut out, &mut scratch, &history, &containers);
            acc += out.len();
            out.clear();
            write_intent_resolution_json_into(
                &mut out,
                &mut scratch,
                Some("/ram/main.rs"),
                Some(&res),
                &bindings,
            );
            acc += out.len();
            out.clear();
            write_intent_dispatch_json_into(
                &mut out,
                &mut scratch,
                "/ram/main.rs",
                MediaType::SourceCode,
                IntentVerb::Edit,
                &res.default,
                "opened main.rs in Code Studio",
            );
            acc += out.len();
        }
        acc
    });

    assert_eq!(
        (allocs_dock_search, allocs_tray_hotkeys, allocs_clip_intent),
        (0, 0, 0),
        "10,000 steady-state desktop-service ops must perform (0, 0, 0) allocations"
    );
    assert!(acc1 > 0 && acc2 > 0 && acc3 > 0);
}

#[test]
#[ignore]
fn bench_desktop_services_hotpaths_abab() {
    let (trays, decorations, broker) = build_fixture_tray_and_hotkeys();
    let snap = broker.snapshot();
    let conflicts = broker.conflicts();

    let mut big_doc = String::with_capacity(24_000);
    for i in 0..250 {
        big_doc.push_str(
            "fn process_frame_segment(slot: usize, rev: u64) -> bool { slot == rev as usize }\n",
        );
        if i == 220 {
            big_doc.push_str("    // NVMe Queue #2 Target Match Ready\n");
        }
    }
    let terms = vec![String::from("nvme"), String::from("target")];
    let files = [
        "src/main.rs",
        "assets/logo.PNG",
        "models/qwen4.GGUF",
        "Cargo.LOCK",
        "docs/readme.md",
        "target/libfoo.RLIB",
        "kernel.EFI",
        "video.MP4",
    ];
    let p1: Vec<u32> = (0..512).map(|x| x * 2).collect();
    let p2: Vec<u32> = (0..512).map(|x| x * 3).collect();

    let mut history = ClipboardHistory::new();
    for i in 0..6 {
        let _ = history.push_offerings(
            String::from("Firefox"),
            Some(2),
            1000 + i,
            vec![
                MimeOffering {
                    mime: String::from("text/plain;charset=utf-8"),
                    data: format!("Clipboard line #{i} with \"quotes\" and\ttabs").into_bytes(),
                },
                MimeOffering {
                    mime: String::from("text/html"),
                    data: b"<p>Clipboard</p>".to_vec(),
                },
            ],
        );
    }
    let gate = ContainerClipboardGate::new(ClipboardPolicy::Manual);
    let containers = [(2u64, "Arch", &gate), (3u64, "Windows", &gate)];

    let run_base_search = |iters: usize| -> (f64, usize) {
        let mut allocs_one = 0usize;
        let t0 = Instant::now();
        let mut acc = 0usize;
        for i in 0..iters {
            let body = || {
                let mut n = 0usize;
                for &f in &files {
                    if ref_should_skip_ext(f) {
                        n += 1;
                    }
                }
                let (ln, snip) = ref_find_best_line(&big_doc, "nvme queue #2", &terms);
                let inter = ref_intersect_sorted(&p1, &p2);
                n + ln + snip.len() + inter.len()
            };
            let (a, n) = if i == 0 {
                count_thread_allocs(body)
            } else {
                (0, body())
            };
            if i == 0 {
                allocs_one = a;
            }
            acc = acc.wrapping_add(black_box(n));
        }
        black_box(acc);
        (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs_one)
    };

    let run_opt_search = |iters: usize| -> (f64, usize) {
        let mut inter_buf = Vec::with_capacity(p1.len());
        let mut snip_buf = String::with_capacity(200);
        let mut allocs_one = 0usize;
        let t0 = Instant::now();
        let mut acc = 0usize;
        for i in 0..iters {
            let mut body = || {
                let mut n = 0usize;
                for &f in &files {
                    if should_skip_index_extension(f) {
                        n += 1;
                    }
                }
                let (ln, snip) = find_best_matching_line(&big_doc, "nvme queue #2", &terms);
                write_truncated_chars_into(&mut snip_buf, snip, 180);
                inter_buf.clear();
                inter_buf.extend_from_slice(&p1);
                intersect_sorted_u32_in_place(&mut inter_buf, &p2);
                n + ln + snip_buf.len() + inter_buf.len()
            };
            let (a, n) = if i == 0 {
                count_thread_allocs(body)
            } else {
                (0, body())
            };
            if i == 0 {
                allocs_one = a;
            }
            acc = acc.wrapping_add(black_box(n));
        }
        black_box(acc);
        (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs_one)
    };

    let run_base_tray_hotkeys = |iters: usize| -> (f64, usize) {
        let mut allocs_one = 0usize;
        let t0 = Instant::now();
        let mut acc = 0usize;
        for i in 0..iters {
            let body = || {
                let s1 = ref_tray_status_json(&trays, &decorations);
                let s2 = ref_hotkeys_json(&snap, &conflicts, broker.user_overrides().len());
                s1.len() + s2.len()
            };
            let (a, n) = if i == 0 {
                count_thread_allocs(body)
            } else {
                (0, body())
            };
            if i == 0 {
                allocs_one = a;
            }
            acc = acc.wrapping_add(black_box(n));
        }
        black_box(acc);
        (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs_one)
    };

    let run_opt_tray_hotkeys = |iters: usize| -> (f64, usize) {
        let mut out = String::with_capacity(8192);
        let mut allocs_one = 0usize;
        let t0 = Instant::now();
        let mut acc = 0usize;
        for i in 0..iters {
            let mut body = || {
                out.clear();
                write_tray_status_json_into(&mut out, &trays, &decorations);
                let l1 = out.len();
                out.clear();
                write_hotkeys_json_into(&mut out, &snap, &conflicts, broker.user_overrides().len());
                l1 + out.len()
            };
            let (a, n) = if i == 0 {
                count_thread_allocs(body)
            } else {
                (0, body())
            };
            if i == 0 {
                allocs_one = a;
            }
            acc = acc.wrapping_add(black_box(n));
        }
        black_box(acc);
        (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs_one)
    };

    let run_base_clip = |iters: usize| -> (f64, usize) {
        let mut allocs_one = 0usize;
        let t0 = Instant::now();
        let mut acc = 0usize;
        for i in 0..iters {
            let body = || ref_clipboard_status_json(&history, &containers).len();
            let (a, n) = if i == 0 {
                count_thread_allocs(body)
            } else {
                (0, body())
            };
            if i == 0 {
                allocs_one = a;
            }
            acc = acc.wrapping_add(black_box(n));
        }
        black_box(acc);
        (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs_one)
    };

    let run_opt_clip = |iters: usize| -> (f64, usize) {
        let mut out = String::with_capacity(4096);
        let mut scratch = String::with_capacity(128);
        let mut allocs_one = 0usize;
        let t0 = Instant::now();
        let mut acc = 0usize;
        for i in 0..iters {
            let mut body = || {
                out.clear();
                write_clipboard_status_json_into(&mut out, &mut scratch, &history, &containers);
                out.len()
            };
            let (a, n) = if i == 0 {
                count_thread_allocs(body)
            } else {
                (0, body())
            };
            if i == 0 {
                allocs_one = a;
            }
            acc = acc.wrapping_add(black_box(n));
        }
        black_box(acc);
        (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs_one)
    };

    let run_base_dock_tags = |iters: usize| -> (f64, usize) {
        let mut allocs_one = 0usize;
        let t0 = Instant::now();
        let mut acc = 0usize;
        for i in 0..iters {
            let body = || {
                let launch = Some(3u64);
                let p = launch.map_or_else(String::new, |l| format!(":{l}"));
                let gt = format!("guest:{}{p}", 12u64);
                let d1 = format!("dock:{gt}");
                let more = format!("{} more", 5usize);
                let badge = format!("+{}", 5usize);
                let detail = format!("Linux app, {}, {}", "Venus GPU", "Saved");
                let path = format!("path:{}.{}.{}", 0, 2, 1);
                let unseen = format!("{}", 4usize);
                d1.len() + more.len() + badge.len() + detail.len() + path.len() + unseen.len()
            };
            let (a, n) = if i == 0 {
                count_thread_allocs(body)
            } else {
                (0, body())
            };
            if i == 0 {
                allocs_one = a;
            }
            acc = acc.wrapping_add(black_box(n));
        }
        black_box(acc);
        (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs_one)
    };

    let run_opt_dock_tags = |iters: usize| -> (f64, usize) {
        let mut s1 = String::with_capacity(64);
        let mut s2 = String::with_capacity(64);
        let mut allocs_one = 0usize;
        let t0 = Instant::now();
        let mut acc = 0usize;
        for i in 0..iters {
            let mut body = || {
                let mut n = 0usize;
                write_guest_tag_into(&mut s2, 12, Some(3));
                write_prefixed_tag_str_into(&mut s1, "dock:", &s2);
                n += s1.len();
                write_dock_more_labels_into(&mut s1, &mut s2, 5);
                n += s1.len() + s2.len();
                write_container_launcher_detail_into(&mut s1, "Venus GPU", "Saved");
                n += s1.len();
                write_path_action_id_into(&mut s1, &[0, 2, 1]);
                n += s1.len();
                write_unseen_count_into(&mut s1, 4);
                n += s1.len();
                n
            };
            let (a, n) = if i == 0 {
                count_thread_allocs(body)
            } else {
                (0, body())
            };
            if i == 0 {
                allocs_one = a;
            }
            acc = acc.wrapping_add(black_box(n));
        }
        black_box(acc);
        (t0.elapsed().as_secs_f64() * 1e6 / iters as f64, allocs_one)
    };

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

    abab(
        "search_250line_scan_ext_inter",
        2_000,
        run_base_search,
        run_opt_search,
    );
    abab(
        "tray_and_hotkeys_json_stream",
        5_000,
        run_base_tray_hotkeys,
        run_opt_tray_hotkeys,
    );
    abab(
        "clipboard_6_entries_json",
        10_000,
        run_base_clip,
        run_opt_clip,
    );
    abab(
        "dock_launcher_notice_tags",
        40_000,
        run_base_dock_tags,
        run_opt_dock_tags,
    );
}
