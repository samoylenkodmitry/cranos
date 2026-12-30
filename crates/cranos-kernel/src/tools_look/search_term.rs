use alloc::collections::VecDeque;
use alloc::rc::Rc;
use alloc::string::String;
use core::cell::RefCell;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::{
    write_tools_indexing_status_into, write_tools_prefixed_status_into,
};
use cranos_runtime::kernel_apps_bridge_hotpath::write_search_indexed_status_into;

use crate::read_later::Look;
use crate::sync::SpinMutex;
use crate::ui::{UiAction, UiShared};
use crate::{desktop, search_index};

static SEARCH_UI: SpinMutex<Look<Result<search_index::IndexStats, String>>> =
    SpinMutex::new(Look::new());
// Re-run the pending Files search once the in-flight index finishes building.
static SEARCH_QUERY_AFTER: AtomicBool = AtomicBool::new(false);
static TERM_LOOK: SpinMutex<Look<(u8, String)>> = SpinMutex::new(Look::new());
static TERM_QUEUE: SpinMutex<VecDeque<String>> = SpinMutex::new(VecDeque::new());

/// Builds the file search index asynchronously for Files.
pub fn start_search_index(shared: &Rc<RefCell<UiShared>>, path: String) {
    {
        let mut s = shared.borrow_mut();
        write_tools_indexing_status_into(&mut s.files.status, &path);
        s.files.reading = true;
        s.notify();
    }
    SEARCH_UI
        .lock()
        .start(search_index::build_index_later(path, 4000, 64));
}

pub fn is_search_indexing() -> bool {
    SEARCH_UI.lock().is_running()
}

/// Requests a `UiAction::FilesQuery` as soon as the current index build completes.
pub fn queue_search_query() {
    SEARCH_QUERY_AFTER.store(true, Ordering::Relaxed);
}

/// Enqueues a disk-reading terminal command (`ls`, `cat`, `zims`, `smart`) to run cooperatively.
pub fn terminal_exec(cmd: String) {
    let mut look = TERM_LOOK.lock();
    if look.is_running() {
        TERM_QUEUE.lock().push_back(cmd);
    } else {
        look.start(desktop::exec_terminal_later(cmd));
    }
}

pub(super) fn poll_search_and_terminal(shared: &Rc<RefCell<UiShared>>) -> bool {
    let (search_done, search_busy) = {
        let mut look = SEARCH_UI.lock();
        (look.poll(), look.is_running())
    };
    if let Some(result) = search_done {
        let rerun = SEARCH_QUERY_AFTER.swap(false, Ordering::Relaxed);
        let mut s = shared.borrow_mut();
        s.files.reading = false;
        match result {
            Ok(st) => {
                write_search_indexed_status_into(
                    &mut s.files.status,
                    st.docs,
                    &st.root,
                    st.elapsed_ms,
                );
                if rerun && !s.files.search_query.trim().is_empty() {
                    s.actions.push(UiAction::FilesQuery);
                }
            }
            Err(e) => {
                write_tools_prefixed_status_into(&mut s.files.status, "Index error: ", &e);
            }
        }
        s.notify();
    }

    let (term_done, mut term_busy) = {
        let mut look = TERM_LOOK.lock();
        (look.poll(), look.is_running())
    };
    if let Some((kind, out)) = term_done {
        if let Some(next_cmd) = TERM_QUEUE.lock().pop_front() {
            TERM_LOOK
                .lock()
                .start(desktop::exec_terminal_later(next_cmd));
            term_busy = true;
        }
        let mut s = shared.borrow_mut();
        if !out.is_empty() {
            s.terminal.push(kind, out);
        }
        s.scroll_app_to_end(desktop::AppId::Terminal);
        s.notify();
    }

    search_busy || term_busy
}
