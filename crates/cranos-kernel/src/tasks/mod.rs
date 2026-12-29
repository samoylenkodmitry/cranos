//! CranOS adapter for generated, read-only time series. The registry owns runtime
//! state and scheduling. Cranpose only holds a snapshot for the current frame.

mod actions;
mod state;
mod ui;

pub use actions::{dispatch, entries, handle, value};
pub(crate) use state::{invoke_action, sensor_reading};
pub use state::{poll, restore, sample, surface_of, view_revision, window_state};
pub use ui::{TaskLauncher, TaskWindows};
