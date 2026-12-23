//! Callbacks, pop-up menus and texts that the windows of the desktop share.

use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use alloc::format;
use core::cell::RefCell;

use cranos_shell::controls::{Action, PopUpButton};
use cranos_shell::menu::{Command, MenuItem};

use crate::desktop::{ChoiceMenu, InputTarget};
use crate::ui::{UiAction, UiShared};

pub type Shared = Rc<RefCell<UiShared>>;

/// Number with its noun, like "1 item" or "3 items".
pub fn counted(number: usize, one: &str, many: &str) -> String {
    format!("{number} {}", if number == 1 { one } else { many })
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

/// Callback that gives the keyboard to a field.
pub fn type_into(shared: &Shared, field: InputTarget) -> impl Fn() + 'static {
    edit(shared, move |s| s.desktop.active_input = field)
}

/// Opens a menu at the pointer. The desktop draws it, so the menu can leave the window.
pub fn open_menu(shared: &Shared, items: Vec<MenuItem>) {
    let at = crate::fb::cursor_snapshot();
    let mut s = shared.borrow_mut();
    s.desktop.close_popovers();
    s.desktop.choices = Some(ChoiceMenu { x: at.x as f32, y: at.y as f32, items });
    s.notify();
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
    let items = choices
        .into_iter()
        .enumerate()
        .map(|(index, c)| {
            let (pick, shared) = (c.pick, Rc::clone(shared));
            Command::new(c.label, move || {
                shared.borrow_mut().desktop.close_popovers();
                pick.run();
            })
            .tag(format!("choice:{index}"))
            .checked(c.on)
            .into()
        })
        .collect();
    open_menu(shared, items);
}

/// Pop-up button with its menu.
#[allow(non_snake_case)]
pub fn PopUp(shared: &Shared, tag: &str, name: &str, choices: Vec<Choice>) {
    let value = choices.iter().find(|c| c.on).map_or_else(|| String::from("Choose"), |c| c.label.clone());
    let shared = Rc::clone(shared);
    PopUpButton(tag.into(), name.into(), value, move || open_choices(&shared, choices.clone()));
}
