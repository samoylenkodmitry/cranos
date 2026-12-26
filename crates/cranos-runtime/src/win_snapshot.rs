//! Portable, SHA-256-verified `CRANWIN1` Windows/UEFI base-snapshot format and atomic dual-bank
//! NVMe store (#415 point 102).
//!
//! Kept strictly separate from Linux's `CRANSNP1` (`crate::vm_snapshot`) manifest and store:
//! - Enforces provenance (`TemplateOrigin`) and encryption-at-rest key-header metadata
//!   (`WinStoreKeyHeader`) from v1 so a signed-in personal Windows snapshot can never be persisted
//!   unencrypted or exported as a shared public template.
//! - Pins exact source compatibility (`firmware_sha256`, `disk_rev_tag`, `total_sectors`,
//!   `mem_mib`, `guest_layout_version`) and fails closed on any mismatch or chunk corruption.
//! - Rebase-normalizes monotonic clocks (`TSC`, Hyper-V `TimeRefCount`, HPET, ACPI PM, LAPIC)
//!   across restores while leaving wall-clock RTC live.
//! - Persists sparse 2 MiB RAM frames, 16 MiB Bochs VBE framebuffer frames, OVMF NVRAM, the full
//!   `0xC00`-byte AMD SVM VMCB save area, all Q35/UEFI device state, and zero-copy slab-backed
//!   frozen base `CowOverlay` layers in an atomic ping-pong dual-bank store where cancelling or
//!   failing a write mid-stream leaves the prior valid base intact.

pub mod bin;
mod manifest;
mod on_disk;
mod store;

pub use bin::{BinReader, BinWriter};
pub use manifest::{
    MAX_WIN_COW_PAGES, MAX_WIN_FW_VARSTORE_BYTES, MAX_WIN_MANIFEST_BYTES, MAX_WIN_RAM_CHUNKS,
    MAX_WIN_XSAVE_BYTES, TemplateOrigin, WIN_CHUNK_MAX_BYTES, WIN_DISK_SNAPSHOT_MAGIC,
    WIN_FB_CHUNK_COUNT, WIN_GUEST_LAYOUT_VERSION, WIN_SNAPSHOT_MAGIC, WIN_SNAPSHOT_VERSION,
    WIN_STORE_DATA_OFFSET, WIN_STORE_INDEX_BYTES, WIN_STORE_INDEX_MAGIC, WIN_VMCB_SAVE_BYTES,
    WinChunkDesc, WinClockAnchor, WinCloneAllocator, WinCloneIdentity, WinCowPageDesc,
    WinSnapshotError, WinSnapshotManifest, WinSourceFingerprint, WinVcpuState, decode_manifest,
    encode_manifest, sha256_bytes,
};
pub use on_disk::{StoredProcessor, StoredWindows};
pub use store::{
    RestoredWinBase, WIN_DISK_HEADER_BYTES, WIN_NONCE_KIND_COW, WIN_NONCE_KIND_FB,
    WIN_NONCE_KIND_MANIFEST, WIN_NONCE_KIND_RAM, WinDiskHeader, WinSnapshotBlockDevice,
    WinSnapshotPayload, WinSnapshotStore, WinStoreCipher, WinStoreIndex, WinStoreKeyHeader,
    WinStoreSlot, WinStoreWriteJob, decode_disk_header, decode_store_index, encode_disk_header,
    encode_store_index, newest_store_index, win_block_nonce,
};
