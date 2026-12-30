//! Built-in apps: chat, models, offline library, web, terminal and code editor.

mod chat;
mod common;
mod containers;
mod dev_tools;
mod kiwix;
mod models;
mod web;

pub use chat::{ChatState, ChatView};
pub use containers::{Container, ContainersState, ContainersView, Session};
pub use dev_tools::{EditorView, TerminalView};
pub use kiwix::KiwixView;
pub(crate) use models::model_place;
pub use models::{ModelsState, ModelsView};
pub use web::WebView;
