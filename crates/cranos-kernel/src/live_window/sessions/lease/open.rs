use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::guest_keyboard::{GuestKeyboard, GuestLayouts};
use cranos_runtime::linux_app;
use cranos_runtime::surface::{Binding, Channel};
use cranos_runtime::win_platform::FixedGuestFit;
use cranos_runtime::window_protocol_v2::WindowSurfaceTableV2;

use crate::cpu;

use super::super::super::{Asks, Window, catalog, picture_budget};
use super::super::windows_impl::windows;
use super::handle::Lease;

pub(super) struct OpenSpec {
    pub(super) instance: u64,
    pub(super) origin: Option<(u32, u32)>,
    pub(super) app: Option<usize>,
    pub(super) saved: bool,
    pub(super) shared_title: Option<String>,
    pub(super) profile_id: Option<String>,
    pub(super) profile_program: Option<String>,
    pub(super) fixed_mode: bool,
    pub(super) hides_screen: bool,
    pub(super) hidden: bool,
}

impl Lease {
    pub(super) fn open(spec: OpenSpec) -> Result<Self, &'static str> {
        let OpenSpec {
            instance,
            origin,
            app,
            saved,
            shared_title,
            profile_id,
            profile_program,
            fixed_mode,
            hides_screen,
            hidden,
        } = spec;
        let mut slots = windows();
        slots.place(app.is_some() || shared_title.is_some(), hidden)?;
        if saved
            && let Some(candidate) = app
            && {
                let cat = catalog();
                slots.items.iter().any(|w| {
                    w.saved
                        && w.app.is_some_and(|running| {
                            linux_app::saved_home_conflict(&cat, running, candidate)
                        })
                })
            }
        {
            return Err("Saved session already running. Use Resume or Temporary.");
        }
        if !hidden {
            slots.blur();
            slots.menu = false;
        }
        let id = Binding {
            instance,
            surface: cranos_runtime::lifecycle::allocate_id(),
        };
        let (clip_label, clip_policy) = if let Some(idx) = app {
            let cat = catalog();
            cat.get(idx).map_or_else(
                || {
                    (
                        String::from("Container"),
                        cranos_runtime::clipboard::ClipboardPolicy::Manual,
                    )
                },
                |e| (e.label.clone(), e.clipboard_policy),
            )
        } else {
            (
                shared_title
                    .clone()
                    .unwrap_or_else(|| String::from("Container")),
                cranos_runtime::clipboard::ClipboardPolicy::Manual,
            )
        };
        // Windows and other systems with an own start have their own layout setting.
        let layouts = if fixed_mode {
            GuestLayouts::Own
        } else {
            GuestLayouts::Us
        };
        let fixed_fit = if slots.common().is_some() {
            FixedGuestFit::in_place()
        } else {
            FixedGuestFit::new()
        };
        let window = Window {
            saved,
            app,
            channel: Channel::new(id),
            front: None,
            raw_rgba: None,
            front_seq: 0,
            size: (0, 0),
            viewport: (0, 0),
            viewport_ns: 0,
            opening: true,
            leaves: false,
            origin,
            focused: false,
            keys: GuestKeyboard::new(layouts),
            idle_until: 0,
            active_until: 0,
            seq: 0,
            drawn: 0,
            presented: 0,
            input_ns: None,
            latency_us: 0,
            input_frames: 0,
            max_tick_us: 0,
            gpu_imports: 0,
            cpu_imports: 0,
            venus_imports: 0,
            fast_blits: 0,
            import_us: 0,
            render: None,
            inbox_supported: false,
            live_grants_supported: false,
            active_windows: 1,
            front_launch: 0,
            pending_move_drag: false,
            meta_dirty: false,
            shared_title,
            profile_id,
            profile_program,
            fixed_mode,
            hides_screen,
            fixed_fit,
            pressed_buttons: 0,
            open_inbox: VecDeque::new(),
            kept_open: None,
            links_supported: false,
            notices_supported: false,
            person_input: None,
            v2: WindowSurfaceTableV2::new(picture_budget(crate::fb::scale_120())),
            shown_launches: Vec::new(),
            pending_v2_move: None,
            pending_v2_state: Vec::new(),
            v2_keys: GuestKeyboard::new(layouts),
            alive_ns: cpu::now_nanos(),
            adds_windows: false,
            asks: Asks::Nothing,
            restores: false,
            pings: false,
            answered: false,
            bare: false,
            woke_ns: None,
            ending: false,
            bridge_closes: false,
            ignores_end: false,
            pictures: 0,
        };
        if hidden {
            slots.hidden.push(window);
            slots.publish_hidden();
            return Ok(Self(id, None));
        }
        slots.items.push(window);
        drop(slots);
        crate::clipboard::register_container(id, clip_label, clip_policy);
        Ok(Self(id, None))
    }
}
