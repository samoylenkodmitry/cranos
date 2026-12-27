//! Kernel bridge for app-agnostic system tray registry, global hotkey conflict broker,
//! and CSD/SSD window decoration negotiation.
//!
//! Exposes `/desktop/tray` (`GET`), `/desktop/tray/invoke` (`POST`), and
//! `/desktop/hotkeys` (`GET`) cleanly without hardcoding application identities.

use alloc::{string::String, vec::Vec};

use cranos_runtime::desktop_services_hotpath::{
    sanitize_tray_display_into, sanitize_tray_ident_into, write_hotkeys_json_into,
    write_path_action_id_into, write_tray_invocation_json_into, write_tray_status_json_into,
};
use cranos_runtime::focus_contract::{HostWindowId, RunId};
use cranos_runtime::hotkeys::{HotkeyChord, HotkeyModifiers};
use cranos_runtime::kernel_client_tasks_tray_hotpath::{
    StackU64Set, TrayActionPath, parse_tray_invoke_json, write_cranpose_shortcut_hint_into,
    write_json_error_display_strict_into,
};
use cranos_runtime::system_tray::{
    AppHotkeyRequest, DecorationCapabilities, DecorationPolicy, DecorationRegistry, DesktopOwner,
    GlobalHotkeyBroker, MAX_TRAY_LABEL_BYTES, MAX_TRAY_MENU_ENTRIES, MAX_TRAY_SUBMENU_DEPTH,
    MAX_TRAY_TOOLTIP_BYTES, SystemTrayRegistry, TrayError, TrayIcon, TrayId, TrayItemSpec,
    TrayMenuEntry, TrayStatus,
};
use cranos_runtime::ui_frame_hotpath::write_prefixed_u64_into;
use cranos_runtime::window_protocol_v2::META_FLAG_RESIZABLE;

use crate::live_window;
use crate::sync::SpinMutex;
use crate::system_config;

struct KernelSystemTrayState {
    trays: SystemTrayRegistry,
    hotkeys: GlobalHotkeyBroker,
    decorations: DecorationRegistry,
    native_tray_owners: Vec<(TrayId, u64)>,
    native_shortcut_owners: Vec<u64>,
    last_menu_rev: Option<u64>,
}

impl KernelSystemTrayState {
    fn new() -> Self {
        Self {
            trays: SystemTrayRegistry::new(),
            hotkeys: GlobalHotkeyBroker::new(system_config::effective_hotkeys()),
            decorations: DecorationRegistry::new(DecorationPolicy::default()),
            native_tray_owners: Vec::new(),
            native_shortcut_owners: Vec::new(),
            last_menu_rev: None,
        }
    }

    fn set_native_tray_owner(&mut self, id: TrayId, owner: u64) {
        if let Some((_, existing)) = self
            .native_tray_owners
            .iter_mut()
            .find(|(tid, _)| *tid == id)
        {
            *existing = owner;
        } else {
            self.native_tray_owners.push((id, owner));
        }
    }

    fn native_tray_owner_for(&self, id: TrayId) -> Option<u64> {
        self.native_tray_owners
            .iter()
            .find(|(tid, _)| *tid == id)
            .map(|&(_, owner)| owner)
    }
}

static SYSTEM_TRAY_STATE: SpinMutex<Option<KernelSystemTrayState>> = SpinMutex::new(None);

fn sanitize_ident(raw: &str, fallback: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(64).max(fallback.len()));
    sanitize_tray_ident_into(&mut out, raw, fallback);
    out
}

fn sanitize_display_text(raw: &str, fallback: &str, max_bytes: usize) -> String {
    let mut out = String::with_capacity(raw.len().min(max_bytes).max(fallback.len()));
    sanitize_tray_display_into(&mut out, raw, fallback, max_bytes);
    out
}

fn format_path_action_id(path: &[usize]) -> String {
    let mut out = String::with_capacity(5 + path.len() * 3);
    write_path_action_id_into(&mut out, path);
    out
}

fn cranpose_shortcut_hint(sc: cranpose::menu_host::KeyShortcut) -> Option<String> {
    let m = sc.modifiers;
    let key = cranpose_key_to_token(sc.key)?;
    let mut out = String::with_capacity(24 + key.len());
    write_cranpose_shortcut_hint_into(&mut out, m.ctrl, m.alt, m.shift, m.meta, key);
    Some(out)
}

fn convert_cranpose_entries(
    entries: &[cranpose::menu_host::MenuEntry],
    path: &mut [usize; MAX_TRAY_SUBMENU_DEPTH + 2],
    depth: usize,
    total_count: &mut usize,
) -> Vec<TrayMenuEntry> {
    use cranpose::menu_host::MenuEntry;

    if depth > MAX_TRAY_SUBMENU_DEPTH {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(entries.len().min(MAX_TRAY_MENU_ENTRIES));
    for (idx, entry) in entries.iter().enumerate() {
        if *total_count >= MAX_TRAY_MENU_ENTRIES {
            break;
        }
        *total_count += 1;
        path[depth] = idx;
        let path_slice = &path[..=depth];
        match entry {
            MenuEntry::Item(item) => {
                out.push(TrayMenuEntry::Action {
                    action_id: format_path_action_id(path_slice),
                    label: sanitize_display_text(&item.label, "Item", MAX_TRAY_LABEL_BYTES),
                    shortcut_hint: item.shortcut.and_then(cranpose_shortcut_hint),
                    enabled: item.enabled,
                });
            }
            MenuEntry::Check(item) => {
                out.push(TrayMenuEntry::Toggle {
                    action_id: format_path_action_id(path_slice),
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
    let mut app_id = String::with_capacity(28);
    write_prefixed_u64_into(&mut app_id, "native-tray-", owner_id);
    DesktopOwner::NativeRun {
        run_id: RunId(owner_id.max(1)),
        app_id,
    }
}

fn native_shortcut_owner(owner_id: u64) -> DesktopOwner {
    let mut app_id = String::with_capacity(32);
    write_prefixed_u64_into(&mut app_id, "native-shortcut-", owner_id);
    DesktopOwner::NativeRun {
        run_id: RunId(owner_id.max(1)),
        app_id,
    }
}

fn sync_from_live_desktop() {
    let menu_rev = cranpose::menu_host::revision();
    let menu_changed = {
        let guard = SYSTEM_TRAY_STATE.lock();
        guard
            .as_ref()
            .is_none_or(|st| st.last_menu_rev != Some(menu_rev))
    };
    let (native_trays, native_shortcuts) = if menu_changed {
        (
            Some(cranpose::menu_host::trays()),
            Some(cranpose::menu_host::shortcuts()),
        )
    } else {
        (None, None)
    };
    let v2_windows = live_window::v2_windows_snapshot();
    let mut v2_window_meta: Vec<(HostWindowId, DesktopOwner, String, DecorationCapabilities)> =
        Vec::with_capacity(v2_windows.len());
    for w in v2_windows {
        let binding_id = w.binding.surface.max(1);
        let launch_id = w.launch_id.max(1);
        let container = live_window::containers_of(w.binding, w.launch_id)
            .into_iter()
            .next()
            .unwrap_or_else(|| {
                let mut s = String::with_capacity(24);
                write_prefixed_u64_into(&mut s, "surface-", binding_id);
                s
            });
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
        v2_window_meta.push((w.host_id, owner, w.title, caps));
    }
    let eff_system_hotkeys = system_config::effective_hotkeys();

    let mut guard = SYSTEM_TRAY_STATE.lock();
    let st = guard.get_or_insert_with(KernelSystemTrayState::new);

    st.hotkeys.set_system_hotkeys(eff_system_hotkeys);

    if st.last_menu_rev != Some(menu_rev)
        && let (Some(native_trays), Some(native_shortcuts)) = (native_trays, native_shortcuts)
    {
        st.last_menu_rev = Some(menu_rev);

        let mut live_tray_ids = StackU64Set::<32>::new();
        let mut path_scratch = [0usize; MAX_TRAY_SUBMENU_DEPTH + 2];
        for t in native_trays {
            live_tray_ids.insert_unique(t.owner);
            let owner = native_tray_owner(t.owner);
            let mut total = 0usize;
            let menu = convert_cranpose_entries(&t.spec.menu, &mut path_scratch, 0, &mut total);
            let icon = TrayIcon::PixelHash {
                width: t.spec.icon.width().clamp(1, u32::from(u16::MAX)) as u16,
                height: t.spec.icon.height().clamp(1, u32::from(u16::MAX)) as u16,
                hash: t.spec.icon.id(),
                template: t.spec.template,
            };
            let tooltip = if t.spec.tooltip.is_empty() {
                String::new()
            } else {
                sanitize_display_text(&t.spec.tooltip, "App Tray", MAX_TRAY_TOOLTIP_BYTES)
            };
            let mut item_key = String::with_capacity(28);
            write_prefixed_u64_into(&mut item_key, "host-tray-", t.owner);
            let spec = TrayItemSpec {
                item_key,
                icon,
                tooltip,
                badge: String::new(),
                status: TrayStatus::Active,
                primary_action_id: t.spec.on_action.as_ref().map(|_| String::from("primary")),
                menu,
            };
            if let Ok(id) = st.trays.register(owner, spec) {
                st.set_native_tray_owner(id, t.owner);
            }
        }
        let mut gone_owners = StackU64Set::<32>::new();
        st.native_tray_owners.retain(|&(_, owner_id)| {
            if live_tray_ids.contains(owner_id) {
                true
            } else {
                gone_owners.insert_unique(owner_id);
                false
            }
        });
        for oid in gone_owners.iter() {
            st.trays.reclaim_owner(&native_tray_owner(oid));
        }

        let mut live_shortcut_ids = StackU64Set::<32>::new();
        for s in native_shortcuts {
            live_shortcut_ids.insert_unique(s.owner);
            if let Some(tok) = cranpose_key_to_token(s.shortcut.key) {
                let mods = HotkeyModifiers {
                    ctrl: s.shortcut.modifiers.ctrl,
                    alt: s.shortcut.modifiers.alt,
                    shift: s.shortcut.modifiers.shift,
                    meta: s.shortcut.modifiers.meta,
                };
                if let Ok(chord) = HotkeyChord::new(mods, tok) {
                    let owner = native_shortcut_owner(s.owner);
                    let mut binding_id = String::with_capacity(24);
                    write_prefixed_u64_into(&mut binding_id, "global-", s.owner);
                    let mut action_id = String::with_capacity(28);
                    write_prefixed_u64_into(&mut action_id, "shortcut:", s.owner);
                    let _ = st.hotkeys.register_app_hotkey(
                        owner,
                        AppHotkeyRequest {
                            binding_id,
                            action_id,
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
        let mut gone_shortcuts = StackU64Set::<32>::new();
        for &oid in &st.native_shortcut_owners {
            if !live_shortcut_ids.contains(oid) {
                gone_shortcuts.insert_unique(oid);
            }
        }
        for oid in gone_shortcuts.iter() {
            st.hotkeys.reclaim_owner(&native_shortcut_owner(oid));
        }
        st.native_shortcut_owners.clear();
        st.native_shortcut_owners.extend(live_shortcut_ids.iter());
    }

    let mut dead_win_ids = StackU64Set::<32>::new();
    for e in st.decorations.entries() {
        if e.owner.is_guest() && !v2_window_meta.iter().any(|(id, ..)| *id == e.window_id) {
            dead_win_ids.insert_unique(e.window_id.0);
        }
    }
    for wid_raw in dead_win_ids.iter() {
        st.decorations.unmap_window(HostWindowId(wid_raw));
    }
    for (wid, owner, title, caps) in v2_window_meta {
        let _ = st.decorations.negotiate_window(wid, owner, title, caps);
    }
}

/// Returns live registered tray items, menus, recent invocations, and negotiated
/// CSD/SSD decoration states (`GET /desktop/tray`).
pub fn tray_status_json() -> String {
    sync_from_live_desktop();
    let mut guard = SYSTEM_TRAY_STATE.lock();
    let st = guard.get_or_insert_with(KernelSystemTrayState::new);
    let est = 320
        + st.trays.items().len() * 384
        + st.decorations.entries().len() * 384
        + st.trays.recent_invocations().len() * 192;
    let mut out = String::with_capacity(est);
    write_tray_status_json_into(&mut out, &st.trays, &st.decorations);
    out
}

/// Validates and dispatches a tray action (`POST /desktop/tray/invoke`).
pub fn invoke_tray_json(body: &str) -> (&'static str, String) {
    let mut json_scratch = String::new();
    let Ok(req) = parse_tray_invoke_json(body, &mut json_scratch) else {
        return (
            "400 Bad Request",
            String::from("{\"ok\":false,\"error\":\"invalid JSON body\"}\n"),
        );
    };
    let Some(raw_tray_id) = req.tray_id.filter(|id| *id > 0) else {
        return (
            "400 Bad Request",
            String::from("{\"ok\":false,\"error\":\"missing or zero tray_id\"}\n"),
        );
    };
    let primary = req.primary;
    let action_id = req.action_id.resolve(&json_scratch);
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
        let owner = st.native_tray_owner_for(tray_id);
        (res, owner)
    };

    match result {
        Ok(inv) => {
            // Invoke live Cranpose callbacks only after dropping SYSTEM_TRAY_STATE.
            let host_dispatched = if let Some(cranpose_owner) = native_owner {
                if inv.is_primary {
                    cranpose::menu_host::invoke_tray_action(cranpose_owner)
                } else if let Some(path) = TrayActionPath::parse(&inv.action_id) {
                    cranpose::menu_host::invoke_tray_entry(cranpose_owner, path.as_slice())
                } else {
                    false
                }
            } else {
                false
            };
            let mut out = String::with_capacity(256);
            out.push_str("{\"ok\":true,\"host_dispatched\":");
            out.push_str(if host_dispatched { "true" } else { "false" });
            out.push_str(",\"invocation\":");
            write_tray_invocation_json_into(&mut out, &inv);
            out.push_str("}\n");
            ("200 OK", out)
        }
        Err(err) => {
            let status = match err {
                TrayError::TrayNotFound(_) | TrayError::ActionNotFound(_) => "404 Not Found",
                TrayError::ActionDisabled(_) | TrayError::ForeignOwner => "403 Forbidden",
                _ => "400 Bad Request",
            };
            let mut out = String::with_capacity(64);
            write_json_error_display_strict_into(&mut out, &err);
            (status, out)
        }
    }
}

/// Returns the effective system + app-registered global hotkey table and conflict
/// diagnostics (`GET /desktop/hotkeys`).
pub fn hotkeys_json() -> String {
    sync_from_live_desktop();
    let mut guard = SYSTEM_TRAY_STATE.lock();
    let st = guard.get_or_insert_with(KernelSystemTrayState::new);

    let snapshot = st.hotkeys.snapshot();
    let conflicts = st.hotkeys.conflicts();
    let est = 96 + snapshot.len() * 256 + conflicts.len() * 224;
    let mut out = String::with_capacity(est);
    write_hotkeys_json_into(
        &mut out,
        &snapshot,
        &conflicts,
        st.hotkeys.user_overrides().len(),
    );
    out
}
