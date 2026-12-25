#![forbid(unsafe_code)]

//! Generic app-agnostic system tray registry, global hotkey conflict broker, and
//! capability-based client/server window decoration negotiation.

mod decorations;
mod hotkeys;
mod owner;
mod tray;

pub use decorations::{
    DecorationCapabilities, DecorationEntry, DecorationFallbackReason, DecorationMode,
    DecorationPolicy, DecorationPreference, DecorationRegistry, NegotiatedDecoration,
    negotiate_decoration,
};
pub use hotkeys::{
    AppHotkeyBinding, AppHotkeyEntry, AppHotkeyRequest, GlobalHotkeyBroker, HotkeyBindStatus,
    HotkeyConflictDiagnostic, HotkeyConflictSource, HotkeyDispatchTarget, HotkeyError, HotkeyOwner,
    HotkeySnapshotEntry, MAX_RUNTIME_HOTKEYS_GLOBAL, MAX_RUNTIME_HOTKEYS_PER_OWNER,
    MAX_USER_OVERRIDES, OVERRIDE_STORE_MAGIC, RuntimeHotkeyId, UserHotkeyOverride,
    decode_overrides, encode_overrides, is_unsafe_unmodified_key, reserved_security_reason,
};
pub use owner::DesktopOwner;
pub use tray::{
    MAX_GLOBAL_TRAY_ITEMS, MAX_RECENT_INVOCATIONS, MAX_TRAY_BADGE_BYTES, MAX_TRAY_HINT_BYTES,
    MAX_TRAY_ID_BYTES, MAX_TRAY_ITEMS_PER_OWNER, MAX_TRAY_LABEL_BYTES, MAX_TRAY_MENU_ENTRIES,
    MAX_TRAY_SUBMENU_DEPTH, MAX_TRAY_TOOLTIP_BYTES, SystemTrayRegistry, TrayError, TrayIcon,
    TrayId, TrayInvocation, TrayItem, TrayItemSpec, TrayMenuEntry, TrayOwner, TrayStatus,
};
