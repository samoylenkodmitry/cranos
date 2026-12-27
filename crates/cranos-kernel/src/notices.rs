//! Messages of programs and of the desktop: the banners at the top right and the list of the last
//! ones. The rules for a message are in the runtime.

use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::desktop_services_hotpath::write_unseen_count_into;
use cranos_runtime::notices::{MAX_BANNERS, Notice, NoticeList, Request, Source, age};
use cranos_shell::controls::Action;
use cranos_shell::notices::{NoticeBanner, NoticePanel, NoticeText, WIDTH, banner_height};
use cranpose::prelude::*;

use crate::cpu::now_nanos;
use crate::desktop::{AppId, DOCK_AREA_H, DesktopState, TOP_BAR_H};
use crate::shell_ui::{Banner, GAP, Popover, Shared, change};
use crate::ui::UiAction;
use crate::{guest_requests, live_window, system_config, system_ui};

const PANEL_HEIGHT: f32 = 520.0;
const BANNERS: [&str; MAX_BANNERS] = ["__notice_1", "__notice_2", "__notice_3"];

#[derive(Default)]
pub struct Notices {
    pub list: NoticeList,
    /// The panel with the last messages is open.
    pub open: bool,
}

/// Takes the messages of the guests. Returns `true` when the desktop changed.
pub fn poll(shared: &Shared) -> bool {
    let mut changed = false;
    let mut cfg_cache: Option<cranos_runtime::system_config::SystemConfig> = None;
    while let Some(request) = guest_requests::take_notice() {
        let mut s = shared.borrow_mut();
        let notices = &mut s.desktop.notices;
        match request {
            Request::Show(message) if live_window::is_hidden(message.guest.surface) => continue,
            Request::Show(message) => {
                let name = live_window::trusted_label(message.guest, message.launch_id);
                let cfg = cfg_cache.get_or_insert_with(system_config::snapshot);
                let quiet = !cfg.muted.is_empty()
                    && live_window::containers_of(message.guest, message.launch_id).iter().any(|key| cfg.is_muted(key));
                notices.list.add(message, name, quiet, now_nanos());
            }
            Request::TakeBack { guest, number } => notices.list.take_back(guest, number),
        }
        if notices.open {
            notices.list.see_all();
        }
        s.notify();
        changed = true;
    }
    changed
}

/// Opens the panel, or closes it when it is open.
pub fn toggle(d: &mut DesktopState, was_open: bool) {
    d.notices.open = !was_open;
    if d.notices.open {
        d.notices.list.see_all();
    }
}

fn open(shared: &Shared, id: u64) {
    let mut s = shared.borrow_mut();
    let Some(notice) = s.desktop.notices.list.find(id).filter(|n| n.takes_click(now_nanos())) else { return };
    let (source, setting) = (notice.source, notice.setting);
    s.desktop.close_popovers();
    s.desktop.notices.list.end_banner(id);
    if let Some(setting) = setting {
        system_ui::show_setting(&mut s, setting);
    }
    if let Source::Program { guest, launch_id, number } = source
        && live_window::open_notice(guest, launch_id, number)
    {
        s.desktop.open_or_focus(AppId::Guest);
        s.actions.push(UiAction::WinOpen(AppId::Guest));
    }
    s.notify();
}

fn show_files(shared: &Shared, id: u64, folder: String) {
    let mut s = shared.borrow_mut();
    s.desktop.close_popovers();
    s.desktop.notices.list.end_banner(id);
    s.desktop.open_or_focus(AppId::Files);
    s.actions.push(UiAction::FilesNavigate(folder));
    s.notify();
}

fn text_of(shared: &Shared, notice: &Notice) -> NoticeText {
    let id = notice.id;
    let folder = (!notice.folder.is_empty()).then(|| notice.folder.clone());
    let running = matches!(notice.source, Source::Program { guest, .. } if live_window::is_running(guest));
    NoticeText {
        id,
        name: notice.name.clone(),
        own: notice.source == Source::Desktop,
        time: age(notice.at_ns, now_nanos()),
        title: notice.title.clone(),
        text: notice.text.clone(),
        picture: notice
            .picture
            .as_ref()
            .and_then(|p| ImageBitmap::from_rgba8(p.width, p.height, p.rgba.clone()).ok()),
        open: (running || notice.setting.is_some()).then(|| {
            let shared = Rc::clone(shared);
            Action::new(move || open(&shared, id))
        }),
        show_files: folder.map(|folder| {
            let shared = Rc::clone(shared);
            Action::new(move || show_files(&shared, id, folder.clone()))
        }),
    }
}

/// The banners of new messages below the other banners. `y` is the first free place.
#[composable(no_skip)]
pub fn Banners(shared: &Shared, d: &DesktopState, mut y: f32) {
    for (name, notice) in BANNERS.into_iter().zip(d.notices.list.banners()) {
        let text = text_of(shared, notice);
        let height = banner_height(&text);
        let place = Rect { x: d.screen_w - WIDTH - 2.0 * GAP, y, width: WIDTH, height };
        y += height + 2.0 * GAP;
        if y > d.screen_h - DOCK_AREA_H {
            break;
        }
        let shared = Rc::clone(shared);
        let id = text.id;
        Banner(String::from(name), place, move || {
            let shared = Rc::clone(&shared);
            let hide = Action::new(move || {
                let mut s = shared.borrow_mut();
                s.desktop.notices.list.end_banner(id);
                s.notify();
            });
            NoticeBanner(text.clone(), hide);
        });
    }
}

/// The panel with the last messages.
#[composable(no_skip)]
pub fn Panel(shared: &Shared, d: &DesktopState) {
    let place = Rect {
        x: d.screen_w - WIDTH - GAP,
        y: TOP_BAR_H + GAP,
        width: WIDTH,
        height: PANEL_HEIGHT.min(d.screen_h - TOP_BAR_H - DOCK_AREA_H - 2.0 * GAP),
    };
    let recent = d.notices.list.recent();
    let mut notices = Vec::with_capacity(recent.size_hint().0);
    for n in recent {
        notices.push(text_of(shared, n));
    }
    let clear = Action::new(change(shared, |d| {
        d.notices.list.clear();
        d.notices.open = true;
    }));
    Popover("__notices", place, move || NoticePanel(notices.clone(), clear.clone()));
}

/// The number of new messages for the menu bar.
pub fn unseen(d: &DesktopState) -> String {
    let count = d.notices.list.unseen();
    if count == 0 {
        return String::new();
    }
    let mut out = String::with_capacity(8);
    write_unseen_count_into(&mut out, count);
    out
}
