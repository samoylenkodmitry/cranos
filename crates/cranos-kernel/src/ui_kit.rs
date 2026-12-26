//! Callbacks, pop-up menus and texts that the windows of the desktop share.

use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranos_runtime::kernel_core_loop_hotpath::{
    write_choice_tag_into, write_counted_label_into, write_suffixed_tag_into,
};
use cranos_runtime::user_message::NetFailure;
use cranos_shell::controls::{Action, ButtonKind, Details, Note, PopUpButton, PushButton};
use cranos_shell::menu::{Command, MenuItem};
use cranos_shell::text_mouse::OnEdit;

use cranos_shell::theme::palette;

use crate::desktop::{ChoiceMenu, InputTarget};
use crate::system_ui::SystemTab;
use crate::ui::{UiAction, UiShared};

pub type Shared = Rc<RefCell<UiShared>>;

/// Number with its noun, like "1 item" or "3 items".
pub fn counted(number: usize, one: &str, many: &str) -> String {
    let noun = if number == 1 { one } else { many };
    let mut out = String::with_capacity(noun.len() + 21);
    write_counted_label_into(&mut out, number, one, many);
    out
}

/// Callback that hands one action to the desktop.
pub fn act(shared: &Shared, action: UiAction) -> impl Fn() + 'static {
    edit(shared, move |s| s.actions.push(action.clone()))
}

/// Callback that changes the state of a window.
pub fn edit(shared: &Shared, change: impl Fn(&mut UiShared) + 'static) -> impl Fn() + 'static {
    let shared = Rc::clone(shared);
    move || {
        let mut s = shared.borrow_mut();
        change(&mut s);
        s.notify();
    }
}

/// Callback that gives the keyboard to a field and moves its cursor.
pub fn type_into(shared: &Shared, field: InputTarget) -> OnEdit {
    let shared = Rc::clone(shared);
    OnEdit::new(move |edit| {
        let mut s = shared.borrow_mut();
        s.edit_field(field, edit);
        s.notify();
    })
}

/// Opens a menu at the pointer, or under the control that a key pressed. The desktop draws it, so the
/// menu can leave the window.
pub fn open_menu(shared: &Shared, items: Vec<MenuItem>) {
    let mut s = shared.borrow_mut();
    let (x, y) = s.ring_place.unwrap_or_else(pointer);
    s.desktop.close_popovers();
    s.desktop.choices = Some(ChoiceMenu { x, y, items });
    s.notify();
}

/// Place of the pointer in desktop units. The last painted frame can show an older place.
fn pointer() -> (f32, f32) {
    let (x, y) = crate::fb::live_cursor_pos();
    let (width, _) = crate::cranpose_services_host::screen_size();
    let (pixels, _) = crate::cranpose_services_host::screen_pixels();
    let scale = pixels as f32 / width;
    (x as f32 / scale, y as f32 / scale)
}

/// One line of a pop-up menu: its label, whether it is the present value, and its effect.
#[derive(Clone)]
pub struct Choice {
    label: String,
    pub on: bool,
    pick: Action,
}

pub fn choice(label: impl Into<String>, on: bool, pick: impl Fn() + 'static) -> Choice {
    Choice { label: label.into(), on, pick: Action::new(pick) }
}

/// Opens a menu of choices at the pointer.
pub fn open_choices(shared: &Shared, choices: Vec<Choice>) {
    let mut items = Vec::with_capacity(choices.len());
    for (index, c) in choices.into_iter().enumerate() {
        let (pick, shared) = (c.pick, Rc::clone(shared));
        let mut tag = String::with_capacity(27);
        write_choice_tag_into(&mut tag, index);
        items.push(
            Command::new(c.label, move || {
                shared.borrow_mut().desktop.close_popovers();
                pick.run();
            })
            .tag(tag)
            .checked(c.on)
            .into(),
        );
    }
    open_menu(shared, items);
}

/// Pop-up button with its menu.
#[allow(non_snake_case)]
pub fn PopUp(shared: &Shared, tag: &str, name: &str, choices: Vec<Choice>) {
    let value = choices.iter().find(|c| c.on).map_or_else(|| String::from("Choose"), |c| c.label.clone());
    let shared = Rc::clone(shared);
    PopUpButton(tag.into(), name.into(), value, move || open_choices(&shared, choices.clone()));
}

/// Button for a computer without a network, and the words of the network code behind "Details".
#[allow(non_snake_case)]
pub fn NetworkHelp(shared: &Shared, tag: &str, failure: &NetFailure) {
    if failure.offline {
        let open = crate::shell_ui::open_settings(shared, SystemTab::Network);
        let mut net_tag = String::with_capacity(tag.len() + 8);
        write_suffixed_tag_into(&mut net_tag, tag, ":network");
        PushButton(net_tag, "Open Network Settings".into(), ButtonKind::Normal, true, open);
    }
    if !failure.cause.is_empty() {
        let cause = failure.cause.clone();
        let mut details_tag = String::with_capacity(tag.len() + 8);
        write_suffixed_tag_into(&mut details_tag, tag, ":details");
        Details(details_tag, move || Note(cause.clone(), palette().label_secondary));
    }
}
