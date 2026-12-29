//! Starts programs before a person needs them and keeps their memory, so the first click continues the
//! program. The rules are in [`cranos_runtime::prepare`].
//!
//! One program at a time starts without a window, without sound and without the network. After its first
//! picture is complete it is kept like a program that a person closed. A program that holds the graphics card
//! itself leaves the card in the service, see [`crate::kept_cards::takes_prepared`]. A program that CranOS
//! cannot keep gets one try for each version of its image. Nothing of the person is in such a guest, so CranOS can end
//! it at any time.
//!
//! A program that starts Temporary by default gets a copy with a new home. Each copy serves one start. It leaves the
//! RAM and the disk before the program goes on, so two sessions never share random numbers or a sign-in. CranOS makes
//! the next copy in the next quiet moment.
//!
//! A clean start is a preparation with an empty home. CranOS makes one for each version of a program that uses the
//! graphics card. It keeps only the files of the graphics driver. A temporary start, a new container and a program
//! that keeps no memory start with these files, see [`crate::compiled_shaders`].

mod lifecycle;
mod search;
mod session;
mod state;

pub use lifecycle::poll;
pub use session::{
    OneStart, abandon, click, gives_memory, is_running, look_again, make_way, note_installed,
    note_no_place, note_opened, note_request, refuse_copies, start_fresh, status_json, try_again,
};
