//! Desktop-loop coordinator for non-blocking Web Reader, App Installer search,
//! SNTP network time sync, and HTTP control-API network requests.

mod desktop;
mod http;
mod sntp;
mod tasks;

pub use tasks::NetTasks;
