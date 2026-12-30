//! Bare-metal kernel host for [`UnifiedVfsService`]: exposes stable opaque volume/file handles,
//! per-view revocable grants, explicit unified VFS mounts (for tools such as `ranger`),
//! in-flight operation cancellation, and hot-removal invalidation across CranOS storage,
//! NTFS, ext4, exFAT, and ISO 9660 volumes.

mod backend;
mod grants;
mod handles;
mod volumes;

pub(crate) use grants::{create_grant_json, list_grants_json, revoke_grant_json};
pub(crate) use handles::{
    begin_op_json, cancel_op_json, finish_op_bytes, list_handle_json, mount_list_json,
    mount_read_bytes, open_handle_json, read_handle_bytes,
};
pub(crate) use volumes::{detach_volume_json, volumes_json};
