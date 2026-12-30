use alloc::rc::Rc;

use cranos_shell::theme::space;
use cranpose::prelude::*;

use super::super::chrome::{Popover, Shared};
use super::groups::{HardwareControls, PowerFooter, QuickTiles};
use super::snapshot::ControlCenterSnapshot;
use crate::ui::UiShared;

#[composable(no_skip)]
pub(in crate::shell_ui) fn ControlCenter(shared: &Shared, s: &UiShared) {
    let snap = Rc::new(ControlCenterSnapshot::from_ui(s));
    let place = snap.place;
    let shared = Rc::clone(shared);
    Popover("__quick_settings", place, move || {
        let snap = Rc::clone(&snap);
        let shared = Rc::clone(&shared);
        Column(
            Modifier::empty().fill_max_size().padding(space::M),
            ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(space::S)),
            move || {
                QuickTiles(&shared, &snap);
                HardwareControls(&shared, &snap);
                PowerFooter(&shared, &snap);
            },
        );
    });
}
