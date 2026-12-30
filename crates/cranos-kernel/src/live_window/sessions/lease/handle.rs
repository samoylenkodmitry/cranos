use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::linux_app;
use cranos_runtime::surface::Binding;

use super::super::super::purge_v2_binding;
use super::super::windows_impl::windows;
use super::open::OpenSpec;

pub struct Lease(pub Binding, pub(super) Option<String>);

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

    /// Opens a guest that no person asked for. See [`super::reveal`].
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
