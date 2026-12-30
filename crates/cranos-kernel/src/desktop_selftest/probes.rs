use alloc::rc::Rc;
use alloc::vec::Vec;
use core::cell::{Cell, RefCell};

use cranpose::WindowState;
use cranpose::prelude::ScrollState;
use cranpose_core::MutableState;
use cranpose_ui::Point;

pub(super) const BG_RGB: (u8, u8, u8) = (12, 60, 96);

pub(super) struct SelftestProbes {
    pub(super) events: RefCell<Vec<&'static str>>,
    pub(super) moved: Cell<(f32, f32)>,
    pub(super) resized: Cell<(f32, f32)>,
    pub(super) closed: Cell<bool>,
    pub(super) presented_seen: Cell<bool>,
    pub(super) last_screen_pos: Cell<Option<Point>>,
    pub(super) v_scroll: Cell<Option<ScrollState>>,
    pub(super) h_scroll: Cell<Option<ScrollState>>,
    pub(super) main_vis: Cell<Option<MutableState<bool>>>,
    pub(super) pane_det: Cell<Option<MutableState<bool>>>,
    pub(super) pane_cnt: Cell<Option<MutableState<i32>>>,
    pub(super) decor_state: Cell<Option<WindowState>>,
}

impl SelftestProbes {
    pub(super) fn new() -> Rc<Self> {
        Rc::new(Self {
            events: RefCell::new(Vec::new()),
            moved: Cell::new((0.0, 0.0)),
            resized: Cell::new((0.0, 0.0)),
            closed: Cell::new(false),
            presented_seen: Cell::new(false),
            last_screen_pos: Cell::new(None),
            v_scroll: Cell::new(None),
            h_scroll: Cell::new(None),
            main_vis: Cell::new(None),
            pane_det: Cell::new(None),
            pane_cnt: Cell::new(None),
            decor_state: Cell::new(None),
        })
    }
}
