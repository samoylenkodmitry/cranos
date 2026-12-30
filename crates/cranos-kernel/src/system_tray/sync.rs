use alloc::{string::String, vec::Vec};

use cranos_runtime::focus_contract::HostWindowId;
use cranos_runtime::hotkeys::{HotkeyChord, HotkeyModifiers};
use cranos_runtime::kernel_client_tasks_tray_hotpath::StackU64Set;
use cranos_runtime::system_tray::{
    AppHotkeyRequest, DecorationCapabilities, DesktopOwner, MAX_TRAY_SUBMENU_DEPTH,
    MAX_TRAY_TOOLTIP_BYTES, TrayIcon, TrayItemSpec, TrayStatus,
};
use cranos_runtime::ui_frame_hotpath::write_prefixed_u64_into;
use cranos_runtime::window_protocol_v2::META_FLAG_RESIZABLE;

use crate::live_window;
use crate::system_config;

use super::menu_map::{
    convert_cranpose_entries, cranpose_key_to_token, sanitize_display_text, sanitize_ident,
};
use super::state::{
    KernelSystemTrayState, SYSTEM_TRAY_STATE, native_shortcut_owner, native_tray_owner,
};

pub(super) fn sync_from_live_desktop() {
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
