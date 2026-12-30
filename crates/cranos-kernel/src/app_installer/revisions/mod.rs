//! Bare-metal kernel host for user-installable Linux app immutable revisions,
//! untrusted AUR disposable-builder provenance, and isolated <-> shared saved homes.

mod home;
mod json;
mod lifecycle;
mod store;

pub(crate) use home::{home_list_json, home_read_bytes, home_write_json};
pub(crate) use lifecycle::{
    catalog_json, publish_json, remove_app_json, rollback_json, switch_mode_json,
};
