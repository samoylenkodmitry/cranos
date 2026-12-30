//! Opens the web and mail addresses that programs send. The person chooses the program for them in
//! the same way as the program for a type of file.

mod open;
mod panel;
mod poll;

pub use open::{open, open_after_wait};
pub use panel::QuestionPanel;
pub use poll::{Question, note_press, poll, resolve, takes_press};
