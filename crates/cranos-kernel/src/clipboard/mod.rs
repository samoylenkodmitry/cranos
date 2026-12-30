//! Kernel-side multi-MIME Clipboard Manager & per-container transfer policy bridge.
//!
//! - Container -> CranOS copies arrive immediately via `HC_CLIPBOARD_PUT` (`CLP1` bundle)
//!   preserving all Linux MIME offerings (`text/plain;charset=utf-8`, `text/html`, `image/png`,
//!   `text/uri-list`, custom binary types) and immediately become readable by native CranOS UI
//!   (including `cranpose_ui::clipboard_session::PlatformClipboard`).
//! - CranOS -> Container transfers are gated per live container
//!   [`cranos_runtime::surface::Binding`] by [`cranos_runtime::clipboard::ContainerClipboardGate`]:
//!   - `Manual` (default): held until the user clicks **Paste Clip** on the container window
//!     header or **Send to Container** in the top-bar Clipboard Manager.
//!   - `Auto` (`+clip=auto` or live toggle): automatically exposed on `HC_CLIPBOARD_POLL`.

mod container;
mod guest;
mod host;
mod snapshot;
mod state;

pub use container::{
    approve_container, register_container, set_container_policy, toggle_container_policy,
    unregister_container,
};
pub use guest::{guest_poll, guest_put_bundle, guest_read_chunk};
pub use host::{
    clear_history, current_text, install_cranpose_clipboard, remove_history, select_history,
    set_host_png, set_host_text,
};
pub use snapshot::{ClipboardUiSnapshot, status_json, ui_snapshot};
pub use state::revision;
