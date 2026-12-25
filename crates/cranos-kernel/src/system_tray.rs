//! Kernel bridge for app-agnostic system tray registry, global hotkey conflict broker,
//! and CSD/SSD window decoration negotiation.
//!
//! Exposes `/desktop/tray` (`GET`), `/desktop/tray/invoke` (`POST`), and
//! `/desktop/hotkeys` (`GET`) cleanly without hardcoding application identities.

use alloc::{collections::BTreeMap, format, string::String, vec::Vec};

use cranos_runtime::focus_contract::{HostWindowId, RunId};
use cranos_runtime::hotkeys::{HotkeyChord, HotkeyModifiers};
use cranos_runtime::system_tray::{
    AppHotkeyRequest, DecorationCapabilities, DecorationPolicy, DecorationRegistry, DesktopOwner,
    GlobalHotkeyBroker, HotkeyConflictSource, HotkeySnapshotEntry, MAX_GLOBAL_TRAY_ITEMS,
    MAX_TRAY_ITEMS_PER_OWNER, MAX_TRAY_LABEL_BYTES, MAX_TRAY_MENU_ENTRIES, MAX_TRAY_SUBMENU_DEPTH,
    MAX_TRAY_TOOLTIP_BYTES, SystemTrayRegistry, TrayError, TrayIcon, TrayId, TrayInvocation,
    TrayItemSpec, TrayMenuEntry, TrayStatus,
};
use cranos_runtime::window_protocol_v2::META_FLAG_RESIZABLE;

use crate::live_window;
use crate::sync::SpinMutex;
use crate::system_config;
use crate::tools::json_escape;

struct KernelSystemTrayState {
    trays: SystemTrayRegistry,
    hotkeys: GlobalHotkeyBroker,
    decorations: DecorationRegistry,
    native_tray_owners: BTreeMap<TrayId, u64>,
    native_shortcut_owners: Vec<u64>,
    last_menu_rev: Option<u64>,
}

impl KernelSystemTrayState {
    fn new() -> Self {
        Self {
            trays: SystemTrayRegistry::new(),
            hotkeys: GlobalHotkeyBroker::new(system_config::effective_hotkeys()),
            decorations: DecorationRegistry::new(DecorationPolicy::default()),
            native_tray_owners: BTreeMap::new(),
            native_shortcut_owners: Vec::new(),
            last_menu_rev: None,
        }
    }
}

static SYSTEM_TRAY_STATE: SpinMutex<Option<KernelSystemTrayState>> = SpinMutex::new(None);

fn sanitize_ident(raw: &str, fallback: &str) -> String {
    let mut out = String::new();
    for b in raw.bytes() {
        if out.len() >= 64 {
            break;
        }
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':' | b'/') {
            out.push(b as char);
        } else {
            out.push('-');
        }
    }
    if out.is_empty() {
        String::from(fallback)
    } else {
        out
    }
}

fn sanitize_display_text(raw: &str, fallback: &str, max_bytes: usize) -> String {
    let mut out = String::new();
    for ch in raw.chars() {
        if ch.is_control() {
            continue;
        }
        let needed = ch.len_utf8();
        if out.len() + needed > max_bytes {
            break;
        }
        out.push(ch);
    }
    if out.is_empty() {
        String::from(fallback)
    } else {
        out
    }
}

fn format_path_action_id(path: &[usize]) -> String {
    let mut out = String::from("path:");
    for (i, seg) in path.iter().enumerate() {
        if i > 0 {
            out.push('.');
        }
        out.push_str(&format!("{seg}"));
    }
    out
}

fn parse_path_action_id(action_id: &str) -> Option<Vec<usize>> {
    let rest = action_id.strip_prefix("path:")?;
    if rest.is_empty() {
        return None;
    }
    let mut out = Vec::new();
    for part in rest.split('.') {
        out.push(part.parse::<usize>().ok()?);
    }
    Some(out)
}

fn cranpose_shortcut_hint(sc: cranpose::menu_host::KeyShortcut) -> Option<String> {
    let m = sc.modifiers;
    let mut out = String::new();
    for (held, label) in [
        (m.ctrl, "Ctrl+"),
        (m.alt, "Alt+"),
        (m.shift, "Shift+"),
        (m.meta, "Super+"),
    ] {
        if held {
            out.push_str(label);
        }
    }
    let key = cranpose_key_to_token(sc.key)?;
    out.push_str(key);
    Some(out)
}

fn convert_cranpose_entries(
    entries: &[cranpose::menu_host::MenuEntry],
    path: &mut Vec<usize>,
    depth: usize,
    total_count: &mut usize,
) -> Vec<TrayMenuEntry> {
    use cranpose::menu_host::MenuEntry;

    if depth > MAX_TRAY_SUBMENU_DEPTH {
        return Vec::new();
    }
    let mut out = Vec::new();
    for (idx, entry) in entries.iter().enumerate() {
        if *total_count >= MAX_TRAY_MENU_ENTRIES {
            break;
        }
        *total_count += 1;
        path.push(idx);
        match entry {
            MenuEntry::Item(item) => {
                out.push(TrayMenuEntry::Action {
                    action_id: format_path_action_id(path),
                    label: sanitize_display_text(&item.label, "Item", MAX_TRAY_LABEL_BYTES),
                    shortcut_hint: item.shortcut.and_then(cranpose_shortcut_hint),
                    enabled: item.enabled,
                });
            }
            MenuEntry::Check(item) => {
                out.push(TrayMenuEntry::Toggle {
                    action_id: format_path_action_id(path),
                    label: sanitize_display_text(&item.label, "Option", MAX_TRAY_LABEL_BYTES),
                    checked: item.checked,
                    enabled: item.enabled,
                });
            }
            MenuEntry::Separator => out.push(TrayMenuEntry::Separator),
            MenuEntry::Submenu(sub) => {
                if depth < MAX_TRAY_SUBMENU_DEPTH {
                    let children =
                        convert_cranpose_entries(&sub.entries, path, depth + 1, total_count);
                    out.push(TrayMenuEntry::Submenu {
                        label: sanitize_display_text(&sub.title, "Menu", MAX_TRAY_LABEL_BYTES),
                        enabled: true,
                        entries: children,
                    });
                }
            }
        }
        path.pop();
    }
    out
}

fn cranpose_key_to_token(key: cranpose_ui::Key) -> Option<&'static str> {
    use cranpose_ui::Key;
    Some(match key {
        Key::A => "a",
        Key::B => "b",
        Key::C => "c",
        Key::D => "d",
        Key::E => "e",
        Key::F => "f",
        Key::G => "g",
        Key::H => "h",
        Key::I => "i",
        Key::J => "j",
        Key::K => "k",
        Key::L => "l",
        Key::M => "m",
        Key::N => "n",
        Key::O => "o",
        Key::P => "p",
        Key::Q => "q",
        Key::R => "r",
        Key::S => "s",
        Key::T => "t",
        Key::U => "u",
        Key::V => "v",
        Key::W => "w",
        Key::X => "x",
        Key::Y => "y",
        Key::Z => "z",
        Key::Zero => "0",
        Key::One => "1",
        Key::Two => "2",
        Key::Three => "3",
        Key::Four => "4",
        Key::Five => "5",
        Key::Six => "6",
        Key::Seven => "7",
        Key::Eight => "8",
        Key::Nine => "9",
        Key::Spacebar => "space",
        Key::Enter => "enter",
        Key::Backspace => "backspace",
        Key::Delete => "delete",
        Key::Tab => "tab",
        Key::Escape => "escape",
        Key::DirectionLeft => "left",
        Key::DirectionRight => "right",
        Key::DirectionUp => "up",
        Key::DirectionDown => "down",
        Key::MoveHome => "home",
        Key::MoveEnd => "end",
        Key::PageUp => "pageup",
        Key::PageDown => "pagedown",
        Key::F1 => "f1",
        Key::F2 => "f2",
        Key::F3 => "f3",
        Key::F4 => "f4",
        Key::F5 => "f5",
        Key::F6 => "f6",
        Key::F7 => "f7",
        Key::F8 => "f8",
        Key::F9 => "f9",
        Key::F10 => "f10",
        Key::F11 => "f11",
        Key::F12 => "f12",
        Key::F13 => "f13",
        Key::PrintScreen => "printscreen",
        _ => return None,
    })
}

fn native_tray_owner(owner_id: u64) -> DesktopOwner {
    DesktopOwner::NativeRun {
        run_id: RunId(owner_id.max(1)),
        app_id: format!("native-tray-{}", owner_id),
    }
}

fn native_shortcut_owner(owner_id: u64) -> DesktopOwner {
    DesktopOwner::NativeRun {
        run_id: RunId(owner_id.max(1)),
        app_id: format!("native-shortcut-{}", owner_id),
    }
}

fn sync_from_live_desktop() {
    let menu_rev = cranpose::menu_host::revision();
    let native_trays = cranpose::menu_host::trays();
    let native_shortcuts = cranpose::menu_host::shortcuts();
    let v2_windows = live_window::v2_windows_snapshot();
    let v2_window_meta: Vec<(HostWindowId, DesktopOwner, String, DecorationCapabilities)> =
        v2_windows
            .into_iter()
            .map(|w| {
                let binding_id = w.binding.surface.max(1);
                let launch_id = w.launch_id.max(1);
                let container = live_window::containers_of(w.binding, w.launch_id)
                    .into_iter()
                    .next()
                    .unwrap_or_else(|| format!("surface-{binding_id}"));
                let owner = DesktopOwner::GuestSession {
                    binding_id,
                    launch_id,
                    container_key: sanitize_ident(&container, "guest"),
                    app_id: sanitize_ident(&w.app_id, "guest-window"),
                };
                let v2_flags = if w.resizable { META_FLAG_RESIZABLE } else { 0 };
                let caps = DecorationCapabilities::from_v2_surface(
                    w.has_frame,
                    v2_flags,
                    w.kind,
                    true,
                    live_window::is_v2_window_fullscreen(w.host_id),
                );
                (w.host_id, owner, w.title, caps)
            })
            .collect();
    let eff_system_hotkeys = system_config::effective_hotkeys();

    let mut guard = SYSTEM_TRAY_STATE.lock();
    let st = guard.get_or_insert_with(KernelSystemTrayState::new);

    st.hotkeys.set_system_hotkeys(eff_system_hotkeys);

    if st.last_menu_rev != Some(menu_rev) {
        st.last_menu_rev = Some(menu_rev);

        let mut live_tray_ids: Vec<u64> = Vec::with_capacity(native_trays.len());
        for t in native_trays {
            live_tray_ids.push(t.owner);
            let owner = native_tray_owner(t.owner);
            let mut total = 0usize;
            let menu = convert_cranpose_entries(&t.spec.menu, &mut Vec::new(), 0, &mut total);
            let icon = TrayIcon::PixelHash {
                width: t.spec.icon.width().clamp(1, u32::from(u16::MAX)) as u16,
                height: t.spec.icon.height().clamp(1, u32::from(u16::MAX)) as u16,
                hash: t.spec.icon.id(),
                template: t.spec.template,
            };
            let tooltip =
                sanitize_display_text(&t.spec.tooltip, "App Tray", MAX_TRAY_TOOLTIP_BYTES);
            let spec = TrayItemSpec {
                item_key: format!("host-tray-{}", t.owner),
                icon,
                tooltip: if t.spec.tooltip.is_empty() {
                    String::new()
                } else {
                    tooltip
                },
                badge: String::new(),
                status: TrayStatus::Active,
                primary_action_id: t.spec.on_action.as_ref().map(|_| String::from("primary")),
                menu,
            };
            if let Ok(id) = st.trays.register(owner, spec) {
                st.native_tray_owners.insert(id, t.owner);
            }
        }
        let gone_trays: Vec<(TrayId, u64)> = st
            .native_tray_owners
            .iter()
            .filter(|&(_, owner_id)| !live_tray_ids.contains(owner_id))
            .map(|(tid, oid)| (*tid, *oid))
            .collect();
        for (tid, oid) in gone_trays {
            st.native_tray_owners.remove(&tid);
            st.trays.reclaim_owner(&native_tray_owner(oid));
        }

        let mut live_shortcut_ids: Vec<u64> = Vec::with_capacity(native_shortcuts.len());
        for s in native_shortcuts {
            live_shortcut_ids.push(s.owner);
            if let Some(tok) = cranpose_key_to_token(s.shortcut.key) {
                let mods = HotkeyModifiers {
                    ctrl: s.shortcut.modifiers.ctrl,
                    alt: s.shortcut.modifiers.alt,
                    shift: s.shortcut.modifiers.shift,
                    meta: s.shortcut.modifiers.meta,
                };
                if let Ok(chord) = HotkeyChord::new(mods, tok) {
                    let owner = native_shortcut_owner(s.owner);
                    let _ = st.hotkeys.register_app_hotkey(
                        owner,
                        AppHotkeyRequest {
                            binding_id: format!("global-{}", s.owner),
                            action_id: format!("shortcut:{}", s.owner),
                            intercept_in_guest: matches!(
                                s.shortcut.key,
                                cranpose_ui::Key::PrintScreen
                            ),
                            chord,
                        },
                    );
                }
            }
        }
        let gone_shortcuts: Vec<u64> = st
            .native_shortcut_owners
            .iter()
            .copied()
            .filter(|oid| !live_shortcut_ids.contains(oid))
            .collect();
        for oid in gone_shortcuts {
            st.hotkeys.reclaim_owner(&native_shortcut_owner(oid));
        }
        st.native_shortcut_owners = live_shortcut_ids;
    }

    let live_win_ids: Vec<HostWindowId> = v2_window_meta.iter().map(|(id, ..)| *id).collect();
    let dead_win_ids: Vec<HostWindowId> = st
        .decorations
        .entries()
        .iter()
        .filter(|e| e.owner.is_guest() && !live_win_ids.contains(&e.window_id))
        .map(|e| e.window_id)
        .collect();
    for wid in dead_win_ids {
        st.decorations.unmap_window(wid);
    }
    for (wid, owner, title, caps) in v2_window_meta {
        let _ = st.decorations.negotiate_window(wid, owner, title, caps);
    }
}

fn menu_entry_json(entry: &TrayMenuEntry) -> serde_json::Value {
    match entry {
        TrayMenuEntry::Action {
            action_id,
            label,
            shortcut_hint,
            enabled,
        } => serde_json::json!({
            "kind": "action",
            "action_id": action_id,
            "label": label,
            "shortcut_hint": shortcut_hint,
            "enabled": enabled,
        }),
        TrayMenuEntry::Toggle {
            action_id,
            label,
            checked,
            enabled,
        } => serde_json::json!({
            "kind": "toggle",
            "action_id": action_id,
            "label": label,
            "checked": checked,
            "enabled": enabled,
        }),
        TrayMenuEntry::Separator => serde_json::json!({
            "kind": "separator",
        }),
        TrayMenuEntry::Submenu {
            label,
            enabled,
            entries,
        } => serde_json::json!({
            "kind": "submenu",
            "label": label,
            "enabled": enabled,
            "entries": entries.iter().map(menu_entry_json).collect::<Vec<_>>(),
        }),
    }
}

fn tray_icon_json(icon: &TrayIcon) -> serde_json::Value {
    match icon {
        TrayIcon::Named(name) => serde_json::json!({ "kind": "named", "name": name }),
        TrayIcon::Glyph(glyph) => serde_json::json!({ "kind": "glyph", "glyph": glyph }),
        TrayIcon::PixelHash {
            width,
            height,
            hash,
            template,
        } => serde_json::json!({
            "kind": "pixel_hash",
            "width": width,
            "height": height,
            "hash": hash,
            "template": template,
        }),
    }
}

fn conflict_source_json(src: &HotkeyConflictSource) -> serde_json::Value {
    match src {
        HotkeyConflictSource::SystemBinding {
            binding_id,
            action_label,
        } => serde_json::json!({
            "kind": "system",
            "binding_id": binding_id,
            "action_label": action_label,
        }),
        HotkeyConflictSource::AppBinding {
            runtime_id,
            owner_key,
            binding_id,
        } => serde_json::json!({
            "kind": "app",
            "runtime_id": runtime_id.0,
            "owner_key": owner_key,
            "binding_id": binding_id,
        }),
    }
}

fn hotkey_entry_json(entry: &HotkeySnapshotEntry) -> serde_json::Value {
    serde_json::json!({
        "kind": entry.kind,
        "binding_id": entry.binding_id,
        "owner_key": entry.owner_key,
        "chord": entry.chord.display_label(),
        "chord_wire": entry.chord.encode().unwrap_or_default(),
        "action": entry.action,
        "intercept_in_guest": entry.intercept_in_guest,
        "active": entry.active,
        "security_reserved": entry.security_reserved,
        "blocked_by": entry.blocked_by.as_ref().map(conflict_source_json),
    })
}

fn invocation_json(inv: &TrayInvocation) -> serde_json::Value {
    serde_json::json!({
        "tray_id": inv.tray_id.0,
        "owner_key": inv.owner.owner_key(),
        "app_id": inv.owner.app_id(),
        "is_guest": inv.owner.is_guest(),
        "item_key": inv.item_key,
        "action_id": inv.action_id,
        "is_primary": inv.is_primary,
        "toggled_to": inv.toggled_to,
    })
}

/// Returns live registered tray items, menus, recent invocations, and negotiated
/// CSD/SSD decoration states (`GET /desktop/tray`).
pub fn tray_status_json() -> String {
    sync_from_live_desktop();
    let mut guard = SYSTEM_TRAY_STATE.lock();
    let st = guard.get_or_insert_with(KernelSystemTrayState::new);

    let items: Vec<serde_json::Value> = st
        .trays
        .items()
        .iter()
        .map(|item| {
            serde_json::json!({
                "tray_id": item.id.0,
                "revision": item.revision,
                "owner_key": item.owner.owner_key(),
                "app_id": item.owner.app_id(),
                "is_guest": item.owner.is_guest(),
                "item_key": item.item_key,
                "icon": tray_icon_json(&item.icon),
                "tooltip": item.tooltip,
                "badge": item.badge,
                "status": item.status.as_str(),
                "primary_action_id": item.primary_action_id,
                "menu": item.menu.iter().map(menu_entry_json).collect::<Vec<_>>(),
            })
        })
        .collect();

    let decorations: Vec<serde_json::Value> = st
        .decorations
        .entries()
        .iter()
        .map(|d| {
            serde_json::json!({
                "window_id": d.window_id.0,
                "owner_key": d.owner.owner_key(),
                "app_id": d.owner.app_id(),
                "is_guest": d.owner.is_guest(),
                "title": d.title,
                "mode": d.negotiated.mode.as_str(),
                "preference": d.capabilities.preference.as_str(),
                "draw_os_titlebar": d.negotiated.draw_os_titlebar,
                "os_boundary_indicator": d.negotiated.os_boundary_indicator,
                "clipboard_control_available": d.negotiated.clipboard_control_available,
                "emergency_close_affordance": d.negotiated.emergency_close_affordance,
                "host_resize_affordance": d.negotiated.host_resize_affordance,
                "host_drag_move_allowed": d.negotiated.host_drag_move_allowed,
                "fallback_reason": d.negotiated.fallback_reason.map(|r| r.as_str()),
            })
        })
        .collect();

    let recent: Vec<serde_json::Value> = st
        .trays
        .recent_invocations()
        .iter()
        .map(invocation_json)
        .collect();

    let policy = st.decorations.policy();
    let out = serde_json::json!({
        "ok": true,
        "revision": st.trays.revision(),
        "limits": {
            "per_owner": MAX_TRAY_ITEMS_PER_OWNER,
            "global": MAX_GLOBAL_TRAY_ITEMS,
            "menu_entries": MAX_TRAY_MENU_ENTRIES,
            "submenu_depth": MAX_TRAY_SUBMENU_DEPTH,
        },
        "decoration_policy": {
            "allow_guest_csd": policy.allow_guest_csd,
            "default_csd_when_capable": policy.default_csd_when_capable,
        },
        "items": items,
        "decorations": decorations,
        "recent_invocations": recent,
    });
    format!("{out}\n")
}

/// Validates and dispatches a tray action (`POST /desktop/tray/invoke`).
pub fn invoke_tray_json(body: &str) -> (&'static str, String) {
    let parsed: serde_json::Value = match serde_json::from_str(body) {
        Ok(v) => v,
        Err(_) => {
            return (
                "400 Bad Request",
                String::from("{\"ok\":false,\"error\":\"invalid JSON body\"}\n"),
            );
        }
    };
    let Some(raw_tray_id) = parsed
        .get("tray_id")
        .and_then(|v| v.as_u64())
        .filter(|id| *id > 0)
    else {
        return (
            "400 Bad Request",
            String::from("{\"ok\":false,\"error\":\"missing or zero tray_id\"}\n"),
        );
    };
    let primary = parsed
        .get("primary")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let action_id = parsed
        .get("action_id")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if !primary && action_id.is_empty() {
        return (
            "400 Bad Request",
            String::from("{\"ok\":false,\"error\":\"missing action_id or primary=true\"}\n"),
        );
    }

    sync_from_live_desktop();

    let (result, native_owner) = {
        let mut guard = SYSTEM_TRAY_STATE.lock();
        let st = guard.get_or_insert_with(KernelSystemTrayState::new);
        let tray_id = TrayId(raw_tray_id);
        let res = if primary {
            st.trays.invoke_primary_action(tray_id)
        } else {
            st.trays.invoke_menu_action(tray_id, action_id)
        };
        let owner = st.native_tray_owners.get(&tray_id).copied();
        (res, owner)
    };

    match result {
        Ok(inv) => {
            // Invoke live Cranpose callbacks only after dropping SYSTEM_TRAY_STATE.
            let host_dispatched = if let Some(cranpose_owner) = native_owner {
                if inv.is_primary {
                    cranpose::menu_host::invoke_tray_action(cranpose_owner)
                } else if let Some(path) = parse_path_action_id(&inv.action_id) {
                    cranpose::menu_host::invoke_tray_entry(cranpose_owner, &path)
                } else {
                    false
                }
            } else {
                false
            };
            let json = serde_json::json!({
                "ok": true,
                "host_dispatched": host_dispatched,
                "invocation": invocation_json(&inv),
            });
            ("200 OK", format!("{json}\n"))
        }
        Err(err) => {
            let status = match err {
                TrayError::TrayNotFound(_) | TrayError::ActionNotFound(_) => "404 Not Found",
                TrayError::ActionDisabled(_) | TrayError::ForeignOwner => "403 Forbidden",
                _ => "400 Bad Request",
            };
            let msg = format!("{err}");
            (
                status,
                format!("{{\"ok\":false,\"error\":\"{}\"}}\n", json_escape(&msg)),
            )
        }
    }
}

/// Returns the effective system + app-registered global hotkey table and conflict
/// diagnostics (`GET /desktop/hotkeys`).
pub fn hotkeys_json() -> String {
    sync_from_live_desktop();
    let mut guard = SYSTEM_TRAY_STATE.lock();
    let st = guard.get_or_insert_with(KernelSystemTrayState::new);

    let hotkeys: Vec<serde_json::Value> = st
        .hotkeys
        .snapshot()
        .iter()
        .map(hotkey_entry_json)
        .collect();
    let conflicts: Vec<serde_json::Value> = st
        .hotkeys
        .conflicts()
        .iter()
        .map(|c| {
            serde_json::json!({
                "shadowed_kind": c.shadowed_kind,
                "shadowed_id": c.shadowed_id,
                "shadowed_owner_key": c.shadowed_owner_key,
                "chord": c.chord.display_label(),
                "winner": conflict_source_json(&c.winner),
            })
        })
        .collect();
    let out = serde_json::json!({
        "ok": true,
        "hotkeys": hotkeys,
        "conflicts": conflicts,
        "user_overrides_count": st.hotkeys.user_overrides().len(),
    });
    format!("{out}\n")
}
