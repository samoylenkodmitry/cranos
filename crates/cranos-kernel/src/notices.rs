//! Messages of programs and of the desktop: the banners at the top right and the list of the last
//! ones. The rules for a message are in the runtime.

use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranos_runtime::desktop_services_hotpath::write_unseen_count_into;
use cranos_runtime::kernel_dock_native_vr_storage_pass2_hotpath::{
    NoticePanelBoundsSpec, NoticeProjectionKey, compute_notice_panel_rect,
    notice_age_display_bucket,
};
use cranos_runtime::notices::{MAX_BANNERS, Notice, NoticeList, Request, Source, age_into};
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
                    && live_window::containers_of(message.guest, message.launch_id)
                        .iter()
                        .any(|key| cfg.is_muted(key));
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
    let Some(notice) = s
        .desktop
        .notices
        .list
        .find(id)
        .filter(|n| n.takes_click(now_nanos()))
    else {
        return;
    };
    let (source, setting) = (notice.source, notice.setting);
    s.desktop.close_popovers();
    s.desktop.notices.list.end_banner(id);
    if let Some(setting) = setting {
        system_ui::show_setting(&mut s, setting);
    }
    if let Source::Program {
        guest,
        launch_id,
        number,
    } = source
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

#[derive(Clone)]
struct CachedNotice {
    key: NoticeProjectionKey,
    height: f32,
    text: NoticeText,
}

#[derive(Default)]
struct NoticePanelCache {
    entries: Vec<Rc<CachedNotice>>,
    texts: Rc<Vec<NoticeText>>,
}

fn notice_projection_key(notice: &Notice, now_ns: u64) -> NoticeProjectionKey {
    let running =
        matches!(notice.source, Source::Program { guest, .. } if live_window::is_running(guest));
    let (has_picture, picture_w, picture_h) = match notice.picture.as_ref() {
        Some(p) => (true, p.width, p.height),
        None => (false, 0, 0),
    };
    NoticeProjectionKey {
        id: notice.id,
        age_bucket: notice_age_display_bucket(notice.at_ns, now_ns),
        has_open: running || notice.setting.is_some(),
        has_picture,
        picture_w,
        picture_h,
    }
}

fn open_action(shared: &Shared, id: u64) -> Action {
    let shared = Rc::clone(shared);
    Action::new(move || open(&shared, id))
}

fn build_notice_entry(
    shared: &Shared,
    notice: &Notice,
    now_ns: u64,
    prev: Option<&Rc<CachedNotice>>,
    measure_banner_height: bool,
) -> Rc<CachedNotice> {
    let key = notice_projection_key(notice, now_ns);
    if let Some(cached) = prev {
        if cached.key == key && (!measure_banner_height || cached.height > 0.0) {
            return Rc::clone(cached);
        }
        if cached.key.same_picture(&key) {
            let mut text = cached.text.clone();
            if cached.key.age_bucket != key.age_bucket {
                age_into(notice.at_ns, now_ns, &mut text.time);
            }
            if cached.key.has_open != key.has_open {
                text.open = key.has_open.then(|| open_action(shared, notice.id));
            }
            let height = if measure_banner_height {
                banner_height(&text)
            } else {
                0.0
            };
            return Rc::new(CachedNotice { key, height, text });
        }
    }
    let id = notice.id;
    let folder = (!notice.folder.is_empty()).then(|| notice.folder.clone());
    let mut time = String::with_capacity(20);
    age_into(notice.at_ns, now_ns, &mut time);
    let text = NoticeText {
        id,
        name: notice.name.clone(),
        own: notice.source == Source::Desktop,
        time,
        title: notice.title.clone(),
        text: notice.text.clone(),
        picture: notice
            .picture
            .as_ref()
            .and_then(|p| ImageBitmap::from_rgba8(p.width, p.height, p.rgba.clone()).ok()),
        open: key.has_open.then(|| open_action(shared, id)),
        show_files: folder.map(|folder| {
            let shared = Rc::clone(shared);
            Action::new(move || show_files(&shared, id, folder.clone()))
        }),
    };
    let height = if measure_banner_height {
        banner_height(&text)
    } else {
        0.0
    };
    Rc::new(CachedNotice { key, height, text })
}

/// The banners of new messages below the other banners. `y` is the first free place.
#[composable(no_skip)]
pub fn Banners(shared: &Shared, d: &DesktopState, mut y: f32) {
    let cache = remember(|| {
        Rc::new(RefCell::new(
            [const { None::<Rc<CachedNotice>> }; MAX_BANNERS],
        ))
    })
    .with(Rc::clone);
    let now_ns = now_nanos();
    let mut prev_slots = [const { None::<Rc<CachedNotice>> }; MAX_BANNERS];
    {
        let mut guard = cache.borrow_mut();
        for (dst, src) in prev_slots.iter_mut().zip(guard.iter_mut()) {
            *dst = src.take();
        }
    }
    let mut next_slots = [const { None::<Rc<CachedNotice>> }; MAX_BANNERS];
    for (slot_idx, (name, notice)) in BANNERS
        .into_iter()
        .zip(d.notices.list.banners())
        .enumerate()
    {
        let prev = prev_slots.iter().flatten().find(|c| c.key.id == notice.id);
        let projected = build_notice_entry(shared, notice, now_ns, prev, true);
        let height = projected.height;
        next_slots[slot_idx] = Some(Rc::clone(&projected));
        let place = Rect {
            x: d.screen_w - WIDTH - 2.0 * GAP,
            y,
            width: WIDTH,
            height,
        };
        y += height + 2.0 * GAP;
        if y > d.screen_h - DOCK_AREA_H {
            break;
        }
        let shared = Rc::clone(shared);
        let id = projected.text.id;
        Banner(String::from(name), place, move || {
            let shared = Rc::clone(&shared);
            let hide = Action::new(move || {
                let mut s = shared.borrow_mut();
                s.desktop.notices.list.end_banner(id);
                s.notify();
            });
            NoticeBanner(projected.text.clone(), hide);
        });
    }
    *cache.borrow_mut() = next_slots;
}

/// The panel with the last messages.
#[composable(no_skip)]
pub fn Panel(shared: &Shared, d: &DesktopState) {
    let (px, py, pw, ph) = compute_notice_panel_rect(&NoticePanelBoundsSpec {
        screen_w: d.screen_w,
        screen_h: d.screen_h,
        width: WIDTH,
        top_bar_h: TOP_BAR_H,
        dock_area_h: DOCK_AREA_H,
        gap: GAP,
        panel_max_h: PANEL_HEIGHT,
    });
    let place = Rect {
        x: px,
        y: py,
        width: pw,
        height: ph,
    };
    let cache = remember(|| Rc::new(RefCell::new(NoticePanelCache::default()))).with(Rc::clone);
    let now_ns = now_nanos();
    let notices = {
        let mut cache_ref = cache.borrow_mut();
        let recent_count = d.notices.list.recent().size_hint().0;
        let unchanged = cache_ref.entries.len() == recent_count
            && cache_ref
                .entries
                .iter()
                .zip(d.notices.list.recent())
                .all(|(c, n)| c.key == notice_projection_key(n, now_ns));
        if !unchanged {
            let prev = core::mem::take(&mut cache_ref.entries);
            cache_ref.entries.reserve(recent_count);
            let mut next_texts = Vec::with_capacity(recent_count);
            for n in d.notices.list.recent() {
                let old = prev.iter().find(|c| c.key.id == n.id);
                let built = build_notice_entry(shared, n, now_ns, old, false);
                next_texts.push(built.text.clone());
                cache_ref.entries.push(built);
            }
            cache_ref.texts = Rc::new(next_texts);
        }
        Rc::clone(&cache_ref.texts)
    };
    let clear = Action::new(change(shared, |d| {
        d.notices.list.clear();
        d.notices.open = true;
    }));
    Popover("__notices", place, move || {
        NoticePanel((*notices).clone(), clear.clone())
    });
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
