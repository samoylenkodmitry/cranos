//! The Linux kernel can be shared before it has seen a single application disk.
//! An image template is a later checkpoint. It still needs the exact ext4 image.
use crate::vm_snapshot::{SNAPSHOT_COOKIE_VERSION_V2, SnapshotImage, SnapshotManifest};
use sha2::{Digest, Sha256};

/// The catalog accepts no '@' in image names. Only a diskless host job owns this slot.
pub const KEY: &str = "base:@linux";

/// Only the diskless PID 1 interprets the flags word as a CPU mask.
/// The requested count includes the boot processor of the guest.
pub fn affinity(vcpus: u8, allowed: u8) -> Option<u32> {
    (vcpus >= 2
        && vcpus as usize <= crate::mp_table::MAX_VM_VCPUS
        && (1..=vcpus).contains(&allowed))
    .then(|| (1u32 << allowed) - 1)
}

/// Hash the three immutable inputs in order. A caller can yield between chunks.
/// The domain also identifies the point at which PID 1 and the host stop the guest.
pub struct BootIdentity {
    hash: Sha256,
    bytes: u64,
}

impl BootIdentity {
    pub fn start(kernel_len: usize, initrd_len: usize, tools_len: usize) -> Self {
        let mut hash = Sha256::new();
        hash.update(b"cranos/linux-before-disks/1");
        for length in [kernel_len, initrd_len, tools_len] {
            hash.update((length as u64).to_le_bytes());
        }
        Self { hash, bytes: 0 }
    }

    pub fn add(&mut self, data: &[u8]) {
        self.hash.update(data);
        self.bytes += data.len() as u64;
    }

    pub fn finish(self) -> SnapshotImage {
        SnapshotImage {
            size: self.bytes,
            superblock_sha256: self.hash.finalize().into(),
        }
    }
}

/// A stale or incomplete capture cannot be used as a diskless guest. The ordinary
/// loader also checks the RAM size, processor count and contents of the boot files.
pub fn ready(manifest: &SnapshotManifest, cookie: u32) -> bool {
    cookie == SNAPSHOT_COOKIE_VERSION_V2
        && manifest.platform.as_ref().is_some_and(|p| {
            p.app_key == KEY
                && p.home_write_seq == 0
                && p.cookie_gpa != 0
                && manifest.vcpus.len() >= 2
                && p.smp_vcpus.len() == manifest.vcpus.len()
                && !p.virtio_devs.iter().any(|dev| dev.device_id == 2)
        })
}
