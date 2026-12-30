//! Bare-metal kernel personal-data volume host bridging
//! [`cranos_runtime::personal_volume::PersonalVolumeStore`] onto a dedicated
//! non-ESP writable FAT32 data volume (`/data0`, never `/esp*`).

mod files;
mod namespaces;
mod store;

pub(crate) use files::{
    delete_file_json, list_files_json, read_file_bytes, rename_file_json, write_file_json,
};
pub(crate) use namespaces::{open_namespace_json, set_quota_json, status_json};
