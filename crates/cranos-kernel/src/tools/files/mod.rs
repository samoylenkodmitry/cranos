// Filesystem browsing, `/ram` workspace, grep, search index, and offline Kiwix ZIM tools.

mod dispatch;
mod io;
mod list;
mod search;
mod zim;

pub(super) use dispatch::dispatch;
pub(super) use io::exec_write_file_tool;
