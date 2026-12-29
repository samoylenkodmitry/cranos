use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_client_tasks_tray_hotpath::{
    LauncherCommandKind, write_launcher_command_label_into,
};
use cranos_runtime::kernel_ui_registry_launcher_hotpath::move_indexed_items_into;
use cranos_shell::controls::Action;
use cranos_shell::icons::AppIcon;
use cranos_shell::launcher::{Board, LaunchItem, search_indices_into};

use crate::desktop::AppId;
use crate::shell_ui::Shared;
use crate::ui::{UiAction, UiShared};

use super::catalog::all_items;

// Appends commands that pass the query to an app directly into `out`.
fn push_commands_into(out: &mut Vec<LaunchItem>, shared: &Shared, s: &UiShared, query: &str) {
    let extra = if s.sys.has_model { 3 } else { 2 };
    out.reserve(extra);
    let shared_query: Rc<str> = Rc::from(query);
    let command = |tag: &str, kind: LauncherCommandKind, detail: &str, icon, open| {
        let mut name = String::with_capacity(28 + query.len());
        write_launcher_command_label_into(&mut name, kind, query);
        LaunchItem {
            tag: String::from(tag),
            name,
            detail: String::from(detail),
            icon,
            running: false,
            section: None,
            words: "",
            open,
        }
    };
    let with = |id: AppId, set: fn(&mut UiShared, String), action: UiAction| {
        let (shared, query) = (Rc::clone(shared), Rc::clone(&shared_query));
        Action::new(move || {
            let mut s = shared.borrow_mut();
            set(&mut s, String::from(&*query));
            s.actions.push(UiAction::WinOpen(id));
            s.actions.push(action.clone());
            s.desktop.close_popovers();
            s.notify();
        })
    };
    out.push(command(
        "launcher:web",
        LauncherCommandKind::Web,
        "Web Search",
        AppIcon::Web,
        with(AppId::Web, |s, q| s.web.query = q, UiAction::WebGo),
    ));
    out.push(command(
        "launcher:files",
        LauncherCommandKind::Files,
        "Files",
        AppIcon::Files,
        with(
            AppId::Files,
            |s, q| s.files.search_query = q,
            UiAction::FilesQuery,
        ),
    ));
    if s.sys.has_model {
        let (shared, query) = (Rc::clone(shared), shared_query);
        out.push(command(
            "launcher:chat",
            LauncherCommandKind::Chat,
            "AI Chat",
            AppIcon::Chat,
            Action::new(move || {
                let mut s = shared.borrow_mut();
                s.actions.push(UiAction::SendPrompt(String::from(&*query)));
                s.desktop.close_popovers();
                s.notify();
            }),
        ));
    }
}

fn dummy_launch_item(noop: Action) -> LaunchItem {
    LaunchItem {
        tag: String::new(),
        name: String::new(),
        detail: String::new(),
        icon: AppIcon::Settings,
        running: false,
        section: None,
        words: "",
        open: noop,
    }
}

fn collect_matched_items(mut all: Vec<LaunchItem>, query: &str) -> Vec<LaunchItem> {
    let mut scored = Vec::with_capacity(16);
    let mut indices = Vec::with_capacity(16);
    search_indices_into(&all, query, &mut scored, &mut indices);
    let mut out = Vec::with_capacity(indices.len() + 3);
    let noop = Action::new(|| {});
    move_indexed_items_into(&mut all, &indices, &mut out, || {
        dummy_launch_item(noop.clone())
    });
    out
}

// Computes visible items, layout board, and empty-query grid height in one pass over `all_items`.
pub(super) fn visible_with_grid_height(
    shared: &Shared,
    s: &UiShared,
    query: &str,
) -> (Vec<LaunchItem>, Board, f32) {
    let query = query.trim();
    if query.is_empty() {
        let (all, _) = all_items(shared, s, false);
        let board = Board::grid(&all);
        let grid_height = board.height();
        return (all, board, grid_height);
    }
    let (all, sectioned_len) = all_items(shared, s, true);
    let grid_height = Board::grid(&all[..sectioned_len]).height();
    let mut items = collect_matched_items(all, query);
    push_commands_into(&mut items, shared, s, query);
    let board = Board::list(items.len());
    (items, board, grid_height)
}

// Items that the panel shows and their places.
pub(super) fn visible(shared: &Shared, s: &UiShared, query: &str) -> (Vec<LaunchItem>, Board) {
    let query = query.trim();
    if query.is_empty() {
        let (all, _) = all_items(shared, s, false);
        let board = Board::grid(&all);
        return (all, board);
    }
    let (all, _) = all_items(shared, s, true);
    let mut items = collect_matched_items(all, query);
    push_commands_into(&mut items, shared, s, query);
    let board = Board::list(items.len());
    (items, board)
}
