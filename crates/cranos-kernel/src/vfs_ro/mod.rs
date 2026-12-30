//! Kernel host-mediated VFS service (`HC_VFS_RO = 0xC4A0_0012`, `VFS1` RO + `VFS2` POSIX RO+RW).
//!
//! Strictly capability-gated per running guest [`Binding`](cranos_runtime::surface::Binding) via
//! [`Lease`]:
//! - `/home[/...]` exposes a container's native host directory home (writable when configured).
//! - `/grants/<id>/<name>[/...]` exposes only files or directories explicitly granted
//!   to that container by the user (zero copying, unlimited file size).
//! - `/mounts/<alias>[/...]` exposes only host folders configured on that container (`ro`/`cow`/`rw`).
//! - Ambient `/vol0..N`, `/ntfs0..N`, `/btrfs0..N`, `/xfs0..N`, `/exfat0..N`, `/vfat0..N`,
//!   `/f2fs0..N`, `/iso0..N`, `/esp0`, `/data`, `/ram` are exposed strictly read-only when
//!   `+vfs=ro` is granted, with restricted secret paths stripped.
//!
//! For any physical volume owned by the single-owner `storage-service` VM, both reads and
//! capability-authorized writes forward through [`crate::storage_bridge::execute_vfs2_rpc`]
//! so host RO caches are bypassed and concurrent containers share one POSIX VFS safely.

mod dispatch;
mod document;
mod forward;
mod host_read;
mod leases;
mod remembered;
pub mod unified;

pub use dispatch::{DesktopDispatch, VfsRpcDispatch, handle_rpc_v2, prepare_rpc_v2};
pub use forward::{PendingStorageReply, VfsReply};
pub use leases::{
    Lease, PendingGrant, add_live_grant, guest_paths, has_old_bridge, is_authorized, keeps_home,
    open_files, stop_changes, take_back, uses_hidden, writer_of,
};
