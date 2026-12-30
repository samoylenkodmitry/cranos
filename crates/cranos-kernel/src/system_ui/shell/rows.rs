use alloc::rc::Rc;
use alloc::string::String;
use core::cell::Cell;

use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::ui_value_wraps_below;
use cranos_shell::controls::{ButtonKind, GroupRow, PageTitle, PushButton, Separator, Switch};
use cranos_shell::theme::{palette, size, space, text};
use cranpose::prelude::*;

use super::tabs::SystemTab;
use crate::ui::{ContainerEditorDraft, UiAction};
use crate::ui_kit::{Shared, act, edit};

pub(in crate::system_ui) fn draft(
    shared: &Shared,
    change: impl Fn(&mut ContainerEditorDraft) + 'static,
) -> impl Fn() + 'static {
    edit(shared, move |s| {
        if let Some(draft) = s.container_editor.as_mut() {
            change(draft);
        }
    })
}

#[derive(Default)]
pub(in crate::system_ui) struct Rows(Cell<bool>);

impl Rows {
    pub(in crate::system_ui) fn next(&self) {
        if self.0.replace(true) {
            Separator(0.0);
        }
    }

    pub(in crate::system_ui) fn row(
        &self,
        title: impl Into<String>,
        detail: impl Into<String>,
        trailing: impl Fn() + 'static,
    ) {
        self.next();
        GroupRow(title.into(), detail.into(), trailing);
    }

    pub(in crate::system_ui) fn switch(
        &self,
        tag: &str,
        title: &'static str,
        detail: &str,
        on: bool,
        toggle: impl Fn() + 'static,
    ) {
        let (tag, toggle): (Rc<str>, Rc<dyn Fn()>) = (Rc::from(tag), Rc::new(toggle));
        self.row(title, detail, move || {
            let toggle = Rc::clone(&toggle);
            Switch(String::from(&*tag), String::from(title), on, move || {
                toggle()
            });
        });
    }

    pub(in crate::system_ui) fn switch_static(
        &self,
        tag: &'static str,
        title: &'static str,
        detail: &str,
        on: bool,
        toggle: impl Fn() + 'static,
    ) {
        let toggle = Rc::new(toggle);
        self.row(title, detail, move || {
            let toggle = Rc::clone(&toggle);
            Switch(String::from(tag), String::from(title), on, move || toggle());
        });
    }

    pub(in crate::system_ui) fn value(&self, title: impl Into<String>, value: impl Into<String>) {
        let (title, value) = (title.into(), value.into());
        if ui_value_wraps_below(&title, &value, is_narrow()) {
            return self.row(title, value, || {});
        }
        self.row(title, "", move || {
            Text(
                value.clone(),
                Modifier::empty(),
                text(palette().label_secondary, size::BODY),
            );
        });
    }

    pub(in crate::system_ui) fn note(&self, value: impl Into<String>) {
        self.next();
        Text(
            value.into(),
            Modifier::empty()
                .fill_max_width()
                .padding_symmetric(0.0, space::S),
            text(palette().label_secondary, size::CAPTION),
        );
    }

    pub(in crate::system_ui) fn warning_note(&self, value: impl Into<String>) {
        self.next();
        Text(
            value.into(),
            Modifier::empty()
                .fill_max_width()
                .padding_symmetric(0.0, space::S),
            text(palette().orange, size::CAPTION),
        );
    }
}

pub(in crate::system_ui) fn is_narrow() -> bool {
    crate::fb::screen_dims().0 < 1000
}

pub(in crate::system_ui) fn button(
    shared: &Shared,
    tag: impl Into<String>,
    label: &str,
    kind: ButtonKind,
    action: UiAction,
) {
    PushButton(tag.into(), label.into(), kind, true, act(shared, action));
}

pub(in crate::system_ui) fn title(tab: SystemTab, trailing: impl Fn() + 'static) {
    PageTitle(tab.name().into(), trailing);
}

pub(in crate::system_ui) fn hint(label: &str) {
    Text(
        String::from(label),
        Modifier::empty(),
        text(palette().label_secondary, size::CAPTION),
    );
}
