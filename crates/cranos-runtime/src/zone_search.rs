//! The time zone of the other Linux systems on this computer, from their link `/etc/localtime`.

use alloc::{format, string::String, vec::Vec};
use core::future::Future;

use crate::storage_service::FsKind;
use crate::time_zone::Zone;

/// The link of a Linux system, below its root.
pub const LINK: &str = "/etc/localtime";
/// A Btrfs volume with more folders at its top holds data.
const MAX_FOLDERS: usize = 64;

/// The answers of the storage service. A path starts at the root of the volume.
pub trait Disks {
    /// Target of a link. Any other entry gives `None`.
    fn link(&self, volume: &str, path: &str) -> impl Future<Output = Option<String>> + Send;
    /// Names of the folders at the top of the volume.
    fn folders(&self, volume: &str) -> impl Future<Output = Vec<String>> + Send;
}

/// The desktop itself reads ext4 only. Linux can also start from these.
pub fn needs_service(kind: FsKind) -> bool {
    matches!(kind, FsKind::Btrfs | FsKind::Xfs | FsKind::F2fs)
}

/// Zones of the Linux systems on a volume. The system of a Btrfs volume often lives in a subvolume like
/// `@`. The mount of the volume shows it as a folder.
pub async fn zones(disks: &impl Disks, volume: &str, kind: FsKind) -> Vec<Zone> {
    if let Some(target) = disks.link(volume, LINK).await {
        return Zone::from_link(&target).into_iter().collect();
    }
    if kind != FsKind::Btrfs {
        return Vec::new();
    }
    let folders = disks.folders(volume).await;
    if folders.len() > MAX_FOLDERS {
        return Vec::new();
    }
    let mut zones = Vec::new();
    for folder in folders {
        let target = disks.link(volume, &format!("/{folder}{LINK}")).await;
        zones.extend(target.and_then(|target| Zone::from_link(&target)));
    }
    zones
}

/// The one zone of all systems. Systems with different zones give none, because CranOS cannot know
/// which one is right.
pub fn common(zones: &[Zone]) -> Option<Zone> {
    let (first, others) = zones.split_first()?;
    others.iter().all(|zone| zone == first).then_some(*first)
}
