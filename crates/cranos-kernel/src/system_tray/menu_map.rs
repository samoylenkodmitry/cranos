use alloc::{string::String, vec::Vec};

use cranos_runtime::desktop_services_hotpath::{
    sanitize_tray_display_into, sanitize_tray_ident_into, write_path_action_id_into,
};
use cranos_runtime::kernel_client_tasks_tray_hotpath::write_cranpose_shortcut_hint_into;
use cranos_runtime::system_tray::{
    MAX_TRAY_LABEL_BYTES, MAX_TRAY_MENU_ENTRIES, MAX_TRAY_SUBMENU_DEPTH, TrayMenuEntry,
};

pub(super) fn sanitize_ident(raw: &str, fallback: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(64).max(fallback.len()));
    sanitize_tray_ident_into(&mut out, raw, fallback);
    out
}

pub(super) fn sanitize_display_text(raw: &str, fallback: &str, max_bytes: usize) -> String {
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

pub(super) fn convert_cranpose_entries(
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

pub(super) fn cranpose_key_to_token(key: cranpose_ui::Key) -> Option<&'static str> {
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
