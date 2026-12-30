use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::focus_contract::HostWindowId;
use cranos_runtime::guest_keyboard::GuestKeyboard;
use cranos_runtime::intent::KeptOpen;
use cranos_runtime::render::{Backend, Stats};
use cranos_runtime::surface::{Binding, Channel};
use cranos_runtime::win_platform::FixedGuestFit;
use cranos_runtime::window_protocol_v2::{MetaResultV2, WindowSurfaceTableV2};
use cranpose_ui::ImageBitmap;

use crate::sync::SpinMutex;

use super::super::{OpenInboxItem, PersonInput, windows};

pub(in crate::live_window) struct Windows {
    pub(in crate::live_window) items: Vec<Window>,
    pub(in crate::live_window) hidden: Vec<Window>,
    pub(in crate::live_window) menu: bool,
    pub(in crate::live_window) shown: Option<Binding>,
    pub(in crate::live_window) closed: Option<String>,
    pub(in crate::live_window) last_tick: u64,
}

pub(in crate::live_window) static HIDDEN: [AtomicU64; crate::tools::APP_SLOTS] =
    [const { AtomicU64::new(0) }; crate::tools::APP_SLOTS];

/// No person has seen this guest yet.
pub fn is_hidden(surface: u64) -> bool {
    surface != 0
        && HIDDEN
            .iter()
            .any(|hidden| hidden.load(Ordering::Acquire) == surface)
}

pub fn is_hidden_instance(instance: u64) -> bool {
    windows()
        .hidden
        .iter()
        .any(|w| w.channel.id.instance == instance)
}

pub(in crate::live_window) static WINDOWS: SpinMutex<Windows> = SpinMutex::new(Windows {
    items: Vec::new(),
    hidden: Vec::new(),
    menu: false,
    shown: None,
    closed: None,
    last_tick: 0,
});

pub(in crate::live_window) struct Window {
    pub(in crate::live_window) saved: bool,
    pub(in crate::live_window) app: Option<usize>,
    pub(in crate::live_window) channel: Channel,
    pub(in crate::live_window) front: Option<ImageBitmap>,
    pub(in crate::live_window) raw_rgba: Option<Vec<u8>>,
    pub(in crate::live_window) front_seq: u64,
    pub(in crate::live_window) size: (u32, u32),
    pub(in crate::live_window) viewport: (u32, u32),
    pub(in crate::live_window) viewport_ns: u64,
    pub(in crate::live_window) opening: bool,
    pub(in crate::live_window) leaves: bool,
    pub(in crate::live_window) origin: Option<(u32, u32)>,
    pub(in crate::live_window) focused: bool,
    pub(in crate::live_window) keys: GuestKeyboard,
    pub(in crate::live_window) idle_until: u64,
    pub(in crate::live_window) active_until: u64,
    pub(in crate::live_window) seq: u64,
    pub(in crate::live_window) drawn: u64,
    pub(in crate::live_window) presented: u64,
    pub(in crate::live_window) input_ns: Option<u64>,
    pub(in crate::live_window) latency_us: u64,
    pub(in crate::live_window) input_frames: u64,
    pub(in crate::live_window) max_tick_us: u64,
    pub(in crate::live_window) gpu_imports: u64,
    pub(in crate::live_window) cpu_imports: u64,
    pub(in crate::live_window) venus_imports: u64,
    pub(in crate::live_window) fast_blits: u64,
    pub(in crate::live_window) import_us: u64,
    pub(in crate::live_window) render: Option<(Backend, Stats)>,
    pub(in crate::live_window) inbox_supported: bool,
    pub(in crate::live_window) live_grants_supported: bool,
    pub(in crate::live_window) active_windows: u32,
    pub(in crate::live_window) front_launch: u32,
    pub(in crate::live_window) pending_move_drag: bool,
    pub(in crate::live_window) meta_dirty: bool,
    pub(in crate::live_window) shared_title: Option<String>,
    pub(in crate::live_window) profile_id: Option<String>,
    pub(in crate::live_window) profile_program: Option<String>,
    pub(in crate::live_window) fixed_mode: bool,
    pub(in crate::live_window) hides_screen: bool,
    pub(in crate::live_window) fixed_fit: FixedGuestFit,
    pub(in crate::live_window) pressed_buttons: u8,
    pub(in crate::live_window) open_inbox: VecDeque<OpenInboxItem>,
    pub(in crate::live_window) kept_open: Option<KeptOpen>,
    pub(in crate::live_window) links_supported: bool,
    pub(in crate::live_window) notices_supported: bool,
    pub(in crate::live_window) person_input: Option<PersonInput>,
    pub(in crate::live_window) v2: WindowSurfaceTableV2,
    pub(in crate::live_window) shown_launches: Vec<u32>,
    pub(in crate::live_window) pending_v2_move: Option<HostWindowId>,
    pub(in crate::live_window) pending_v2_state: Vec<MetaResultV2>,
    pub(in crate::live_window) v2_keys: GuestKeyboard,
    pub(in crate::live_window) alive_ns: u64,
    pub(in crate::live_window) adds_windows: bool,
    pub(in crate::live_window) asks: Asks,
    pub(in crate::live_window) restores: bool,
    pub(in crate::live_window) pings: bool,
    pub(in crate::live_window) answered: bool,
    pub(in crate::live_window) bare: bool,
    pub(in crate::live_window) woke_ns: Option<u64>,
    pub(in crate::live_window) ending: bool,
    pub(in crate::live_window) bridge_closes: bool,
    pub(in crate::live_window) ignores_end: bool,
    pub(in crate::live_window) pictures: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::live_window) enum Asks {
    Nothing,
    EachWindow,
    AllAtOnce { windows: u32 },
}
