use alloc::collections::VecDeque;

use cranos_runtime::guest_keyboard::{GuestKeyboard, GuestLayouts};
use cranos_runtime::linux_app;
use cranos_runtime::surface::{Binding, Channel};
use cranos_runtime::win_platform::FixedGuestFit;
use cranos_runtime::window_protocol_v2::WindowSurfaceTableV2;

use crate::cpu;

use super::super::*;
use super::metadata::end_display;
use super::windows_impl::windows;

pub struct Lease(pub Binding, Option<String>);

struct OpenSpec {
    instance: u64,
    origin: Option<(u32, u32)>,
    app: Option<usize>,
    saved: bool,
    shared_title: Option<String>,
    profile_id: Option<String>,
    profile_program: Option<String>,
    fixed_mode: bool,
    hides_screen: bool,
    hidden: bool,
}

impl Lease {
    // Instance zero belongs to the CRNW connection. Build and application IDs are nonzero.
    pub fn attach(instance: u64, origin: Option<(u32, u32)>) -> Result<Self, &'static str> {
        Self::open(OpenSpec {
            instance,
            origin,
            app: None,
            saved: false,
            shared_title: None,
            profile_id: None,
            profile_program: None,
            fixed_mode: false,
            hides_screen: false,
            hidden: false,
        })
    }

    pub fn application_for_profile(
        instance: u64,
        index: usize,
        saved: bool,
        profile_id: Option<String>,
    ) -> Result<Self, &'static str> {
        Self::open(OpenSpec {
            instance,
            origin: None,
            app: Some(index),
            saved,
            shared_title: None,
            profile_id,
            profile_program: None,
            fixed_mode: false,
            hides_screen: false,
            hidden: false,
        })
    }

    pub fn shared_group(instance: u64, title: String, saved: bool) -> Result<Self, &'static str> {
        Self::open(OpenSpec {
            instance,
            origin: None,
            app: None,
            saved,
            shared_title: Some(title),
            profile_id: None,
            profile_program: None,
            fixed_mode: false,
            hides_screen: false,
            hidden: false,
        })
    }

    /// Opens a shared guest window for a fixed-mode scanout guest (such as UEFI Bochs VBE)
    /// that cannot resize to match the host viewport and auto-fits `AppId::Guest` 1:1 instead.
    /// With `hides_screen` a person sees only the windows of its programs, and the screen for a repair.
    pub fn fixed_mode_group(
        instance: u64,
        title: String,
        hides_screen: bool,
    ) -> Result<Self, &'static str> {
        Self::open(OpenSpec {
            instance,
            origin: None,
            app: None,
            saved: false,
            shared_title: Some(title),
            profile_id: None,
            profile_program: None,
            fixed_mode: true,
            hides_screen,
            hidden: false,
        })
    }

    pub fn profile_app(
        instance: u64,
        title: String,
        profile_id: String,
        program: String,
        saved: bool,
    ) -> Result<Self, &'static str> {
        Self::open(OpenSpec {
            instance,
            origin: None,
            app: None,
            saved,
            shared_title: Some(title),
            profile_id: Some(profile_id),
            profile_program: Some(program),
            fixed_mode: false,
            hides_screen: false,
            hidden: false,
        })
    }

    /// Opens a guest that no person asked for. See [`reveal`].
    /// `title`: the name of a shared container. It is no catalog entry.
    pub fn hidden(
        instance: u64,
        index: usize,
        saved: bool,
        title: Option<String>,
    ) -> Result<Self, &'static str> {
        Self::open(OpenSpec {
            instance,
            origin: None,
            app: title.is_none().then_some(index),
            saved,
            shared_title: title,
            profile_id: None,
            profile_program: None,
            fixed_mode: false,
            hides_screen: false,
            hidden: true,
        })
    }

    fn open(spec: OpenSpec) -> Result<Self, &'static str> {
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

    /// Gives the window of a group host to one application.
    pub fn set_application(
        &self,
        index: Option<usize>,
        entry: &linux_app::Entry,
        profile_id: Option<String>,
    ) {
        let mut slots = windows();
        if let Some(w) = slots.items.iter_mut().find(|w| w.channel.id == self.0) {
            w.app = index;
            w.shared_title = index.is_none().then(|| entry.label.clone());
            w.profile_program = index.is_none().then(|| String::from(entry.program()));
            w.profile_id = profile_id;
        }
    }

    /// The guest ended with an error. `programs` ran in it.
    pub fn ended(&mut self, programs: Vec<(String, Option<linux_app::Entry>)>, reason: &str) {
        if let Some(text) = crate::ended_programs::guest_ended(self.0, programs, reason) {
            self.failed(&text);
        }
    }

    pub fn failed(&mut self, result: &str) {
        let first_line = result.lines().next().unwrap_or("Linux stopped");
        let end = first_line
            .char_indices()
            .nth(115)
            .map_or(first_line.len(), |(idx, _)| idx);
        self.1 = Some(String::from(&first_line[..end]));
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut slots = windows();
        slots.hidden.retain(|w| w.channel.id != self.0);
        slots.publish_hidden();
        crate::prepare::look_again();
        let Some(i) = slots.items.iter().position(|w| w.channel.id == self.0) else {
            return;
        };
        slots.items.remove(i);
        slots.closed = Some(self.1.take().unwrap_or_default());
        drop(slots);
        let _ = purge_v2_binding(self.0);
        crate::clipboard::unregister_container(self.0);
    }
}

/// A person wants a guest that started without one, for the program `entry`. Returns false when it ended before.
pub fn reveal(surface: u64, entry: &linux_app::Entry) -> bool {
    let mut slots = windows();
    let Some(at) = slots
        .hidden
        .iter()
        .position(|w| w.channel.id.surface == surface)
    else {
        return false;
    };
    let mut window = slots.hidden.remove(at);
    slots.publish_hidden();
    window.alive_ns = cpu::now_nanos();
    let (id, title) = (window.channel.id, window.shared_title.clone());
    slots.items.push(window);
    let last = slots.items.len() - 1;
    slots.bring_to_front(last);
    drop(slots);
    let label = title.unwrap_or_else(|| entry.label.clone());
    crate::clipboard::register_container(id, label, entry.clipboard_policy);
    true
}

/// The number of pictures of a guest without a person, 0 without an open window. `None`: it has ended, or
/// a person has it now.
pub fn hidden_pictures(surface: u64) -> Option<u64> {
    let slots = windows();
    let window = slots
        .hidden
        .iter()
        .find(|w| w.channel.id.surface == surface)?;
    Some(if window.is_open() {
        window.pictures_drawn()
    } else {
        0
    })
}

/// Tells the program of a hidden guest to end. Returns false when it takes no such request.
pub fn end_hidden(surface: u64) -> bool {
    let id = windows()
        .hidden
        .iter()
        .find(|w| w.channel.id.surface == surface)
        .map(|w| w.channel.id);
    id.is_some_and(|id| crate::zygote_bridge::request_shutdown(id) || end_display(id))
}
