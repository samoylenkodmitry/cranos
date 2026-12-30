mod lock;
mod overview;
mod time;

pub(super) use lock::lock_page;
pub use overview::{DIAGNOSTICS, INSTALLER};
pub(super) use overview::{appearance_page, general_page};
pub use time::TIME_ZONE;
pub(super) use time::zone_choices;
