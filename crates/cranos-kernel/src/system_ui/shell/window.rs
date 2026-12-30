use alloc::rc::Rc;
use alloc::string::String;

use cranos_shell::controls::{Sidebar, SidebarRow};
use cranos_shell::icons::Symbol;
use cranos_shell::theme::{metric, palette, space};
use cranpose::prelude::*;

use super::super::apps::apps_page;
use super::super::general::{appearance_page, general_page, lock_page};
use super::super::hardware::{diagnostics_page, displays_page, network_page, sound_page};
use super::super::input::{keyboard_page, shortcuts_page};
use super::super::installer::installer_page;
use super::super::storage::{container_page, storage_page};
use super::props::SystemViewProps;
use super::tabs::{SystemTab, select_tab};
use crate::ui_kit::{Shared, edit};

const PAGES: [&[(SystemTab, Symbol)]; 3] = [
    &[
        (SystemTab::General, Symbol::Gear),
        (SystemTab::Appearance, Symbol::Moon),
        (SystemTab::Network, Symbol::Globe),
        (SystemTab::Audio, Symbol::Speaker),
        (SystemTab::Displays, Symbol::Display),
        (SystemTab::LockScreen, Symbol::Lock),
    ],
    &[
        (SystemTab::Apps, Symbol::Grid),
        (SystemTab::Installer, Symbol::Download),
        (SystemTab::Storage, Symbol::Drive),
    ],
    &[
        (SystemTab::Keyboard, Symbol::Keyboard),
        (SystemTab::Shortcuts, Symbol::Grid),
        (SystemTab::Triage, Symbol::Pulse),
    ],
];

fn tint(tab: SystemTab) -> Color {
    let p = palette();
    match tab {
        SystemTab::General
        | SystemTab::Storage
        | SystemTab::Keyboard
        | SystemTab::Shortcuts
        | SystemTab::LockScreen => p.gray,
        SystemTab::Network | SystemTab::Installer => p.blue,
        SystemTab::Audio => p.pink,
        SystemTab::Displays => p.teal,
        SystemTab::Appearance => p.orange,
        SystemTab::Apps => p.purple,
        SystemTab::Triage => p.green,
    }
}

/// System Settings: the pages on the left, one page on the right.
#[allow(non_snake_case)]
#[composable(no_skip)]
pub fn SystemWindowView(props: Rc<SystemViewProps>, scroll: ScrollState, shared: Shared) {
    Row(
        Modifier::empty().fill_max_size(),
        RowSpec::default(),
        move || {
            let (tab, nav) = (props.tab, Rc::clone(&shared));
            Sidebar(metric::SIDEBAR_WIDE_W, move || {
                for (index, pages) in PAGES.iter().enumerate() {
                    if index > 0 {
                        Spacer(Modifier::empty().height(space::M));
                    }
                    for &(page, symbol) in *pages {
                        SidebarRow(
                            String::from(page.tag()),
                            symbol,
                            Some(tint(page)),
                            page.name().into(),
                            page == tab,
                            edit(&nav, move |s| {
                                scroll.scroll_to(0.0);
                                select_tab(s, page);
                            }),
                        );
                    }
                }
            });
            let (props, shared) = (Rc::clone(&props), Rc::clone(&shared));
            Column(
                Modifier::empty()
                    .weight(1.0)
                    .fill_max_height()
                    .vertical_scroll(scroll, false)
                    .padding(space::L),
                ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(space::XS)),
                move || match props.tab {
                    SystemTab::General => general_page(&props, &shared),
                    SystemTab::Appearance => appearance_page(&props, &shared),
                    SystemTab::Apps => apps_page(&props, &shared),
                    SystemTab::Storage => match &props.container_editor {
                        Some(draft) => container_page(draft, &props, &shared),
                        None => storage_page(&props, &shared),
                    },
                    SystemTab::Keyboard => keyboard_page(&props, &shared),
                    SystemTab::Shortcuts => shortcuts_page(&props, &shared),
                    SystemTab::Installer => installer_page(&props, &shared),
                    SystemTab::Audio => sound_page(&props, &shared),
                    SystemTab::Network => network_page(&props, &shared),
                    SystemTab::Displays => displays_page(&props, &shared),
                    SystemTab::LockScreen => lock_page(&shared),
                    SystemTab::Triage => diagnostics_page(&props, &shared),
                },
            );
        },
    );
}
