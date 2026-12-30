//! Cooperative disk work for Kiwix, file search indexing, and built-in terminal commands.

mod http_jobs;
mod kiwix;
mod poll;
mod search_term;

pub use http_jobs::{http_search_index, http_zim_list, http_zim_read, http_zim_search};
pub use kiwix::{kiwix_discover, kiwix_discover_silent, kiwix_open, kiwix_search};
pub use poll::poll;
pub use search_term::{is_search_indexing, queue_search_query, start_search_index, terminal_exec};
