use alloc::rc::Rc;
use core::cell::RefCell;

use crate::ui::UiShared;

/// Polls in-flight Kiwix, search-index, terminal, and HTTP disk tasks. Returns true while busy.
pub fn poll(shared: &Rc<RefCell<UiShared>>) -> bool {
    let kiwix_busy = super::kiwix::poll_kiwix(shared);
    let search_term_busy = super::search_term::poll_search_and_terminal(shared);
    let http_busy = super::http_jobs::poll_http();
    kiwix_busy || search_term_busy || http_busy
}
