use alloc::string::String;
use alloc::sync::Arc;

use cranos_runtime::focus_contract::{HostWindowId, ModalScope, WindowKind};
use cranos_runtime::surface::Binding;
use cranos_runtime::window_protocol_v2::{FrameV2, LogicalRect, Placeholder};

/// Bit flags carried by `HC_SURFACE_META` (`0xC4A0_0021`).
/// Bit 0 comes from an older image, for a program with a title bar of its own. The desktop draws the
/// same title bar for each program, so it does not ask.
pub const SURFACE_META_START_MOVE: u64 = 1 << 1;
/// The guest knows the event `KEYBOARD`. It sends this at its start and after its saved memory returns.
pub const SURFACE_META_LAYOUTS: u64 = 1 << 2;
/// The guest knows the event `CLOSE`. The number of its windows is exact, also zero.
pub const SURFACE_META_ASKS: u64 = 1 << 3;
/// The display server shows each window once after the start from saved memory.
pub const SURFACE_META_RESTORES: u64 = 1 << 4;
/// The display program can ask its programs if they still answer. See [`cranos_runtime::silence`].
pub const SURFACE_META_PINGS: u64 = 1 << 5;
/// Each program has answered the last question.
pub const SURFACE_META_ANSWERED: u64 = 1 << 6;
/// The guest came back from its saved memory, or it goes on after a copy.
pub const SURFACE_META_WOKE: u64 = 1 << 7;
/// No program has a window with a frame, but one without a frame is there, for example a splash screen.
pub const SURFACE_META_BARE: u64 = 1 << 8;

/// Live metadata for the currently focused container window, consumed by the Global System Menu Bar.
#[derive(Clone, Debug)]
pub struct FocusedContainerInfo {
    pub binding: Binding,
    pub app_index: Option<usize>,
    pub label: String,
    pub image: String,
    pub saved: bool,
    pub active_windows: u32,
}

/// Snapshot of one live Wire ABI v2 guest window for multi-window compositing and CranVR.
#[derive(Clone, Debug)]
pub struct V2WindowSnapshot {
    pub binding: Binding,
    pub host_id: HostWindowId,
    pub local_win_id: u32,
    pub parent_host_id: Option<HostWindowId>,
    pub launch_id: u32,
    pub is_behind: bool,
    pub kind: WindowKind,
    pub modal_scope: ModalScope,
    pub has_frame: bool,
    pub resizable: bool,
    pub min_size: (u32, u32),
    /// Size of the newest picture when the program chose it.
    pub chosen_size: Option<(u32, u32)>,
    pub grab_input: bool,
    pub title: String,
    pub app_id: String,
    pub anchor: Option<LogicalRect>,
    pub placeholder: Option<Placeholder>,
    pub front: Option<Arc<FrameV2>>,
}
