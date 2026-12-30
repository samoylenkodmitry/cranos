mod dispatch;
mod linux;
mod native_win;

pub(super) use dispatch::launch_error;
pub use dispatch::{launch_app, trigger_screenshot};
