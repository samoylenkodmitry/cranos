use alloc::string::String;
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_runtime::guest_tcp::LocalTcpServer;
use cranos_runtime::kernel_llm_loader_audio_idt_hotpath::WinSnapshotSha256;
use cranos_runtime::kernel_mmio_snap_tls_hotpath::{
    StoredGuestStatusView, write_stored_guest_describe_into, write_stored_guest_status_json_into,
};
use cranos_runtime::kernel_pass3_svm_uefi_hw_hotpath::with_stored_guest_describe;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::page_copies::{PageSet, StartPages};
use cranos_runtime::read_blocks::ReadBlocks;
use cranos_runtime::virtual_nvme::FrozenCowLayer;
use cranos_runtime::win_snapshot::{StoredProcessor, WinSnapshotManifest, sha256_bytes};

use super::disk;
use crate::mem;
use crate::sync::SpinMutex;

pub(super) static STORED: SpinMutex<Option<Arc<StoredGuest>>> = SpinMutex::new(None);
static LEAVING: SpinMutex<Weak<StoredGuest>> = SpinMutex::new(Weak::new());

pub(in crate::svm_uefi) struct StoredGuest {
    pub(super) manifest: WinSnapshotManifest,
    pub(super) others: Vec<StoredProcessor>,
    pub(super) ram: Vec<(usize, u64)>,
    pub(super) picture: Vec<(usize, u64)>,
    pub(super) disks: Vec<Arc<FrozenCowLayer>>,
    pub(super) read: Arc<SpinMutex<ReadBlocks>>,
    pub(super) network_card: bool,
    pub(super) agent: Option<LocalTcpServer>,
    pub(super) quiet: bool,
    pub(super) start_pages: SpinMutex<StartPages>,
    pub(super) record: SpinMutex<Option<[u8; 32]>>,
    pub(super) saved: AtomicBool,
    pub(super) starts: AtomicU64,
}

impl Drop for StoredGuest {
    fn drop(&mut self) {
        mem::release_kept_guest_frames(&self.ram);
        mem::release_kept_guest_frames(&self.picture);
    }
}

impl StoredGuest {
    pub(in crate::svm_uefi) fn processors(&self) -> usize {
        1 + self.others.len()
    }

    pub(in crate::svm_uefi) fn disks(&self) -> &[Arc<FrozenCowLayer>] {
        &self.disks
    }

    pub(in crate::svm_uefi) fn read_blocks(&self) -> Arc<SpinMutex<ReadBlocks>> {
        self.read.clone()
    }

    fn changed_pages(&self) -> usize {
        self.disks.iter().map(|disk| disk.page_count()).sum()
    }

    pub(in crate::svm_uefi) fn agent(&self) -> Option<LocalTcpServer> {
        self.agent.clone()
    }

    pub(in crate::svm_uefi) fn varstore(&self) -> &[u8] {
        &self.manifest.fw_varstore
    }

    pub(in crate::svm_uefi) fn picture_gpa(&self) -> u64 {
        self.manifest.bochs_fb_gpa
    }

    pub(in crate::svm_uefi) fn learn(&self, changed: PageSet) {
        let mut pages = self.start_pages.lock();
        if !disk::has_pages() {
            pages.save_again();
        }
        pages.learn(changed);
    }

    pub(super) fn describe(&self) -> String {
        let mut out = String::with_capacity(80 + self.manifest.source.disk_rev_tag.len());
        write_stored_guest_describe_into(
            &mut out,
            self.processors(),
            self.ram.len(),
            self.manifest.source.mem_mib,
            self.changed_pages(),
            &self.manifest.source.disk_rev_tag,
        );
        out
    }

    fn hash(&self) -> [u8; 32] {
        let mut hasher = WinSnapshotSha256::new();
        for &(_, frame) in self.ram.iter().chain(&self.picture) {
            let bytes =
                unsafe { core::slice::from_raw_parts(frame as *const u8, PAGE_2M as usize) };
            hasher.update(&sha256_bytes(bytes));
        }
        for (index, page) in self.disks.iter().flat_map(|disk| disk.pages()) {
            hasher.update(&index.to_le_bytes());
            hasher.update(&sha256_bytes(page));
        }
        hasher.finalize()
    }
}

pub fn is_there() -> bool {
    STORED.lock().is_some()
}

pub fn is_quiet() -> bool {
    STORED.lock().as_ref().is_some_and(|copy| copy.quiet)
}

pub(in crate::svm_uefi) fn is_current(count: usize) -> bool {
    STORED
        .lock()
        .as_ref()
        .is_some_and(|copy| copy.quiet && copy.processors() == count)
}

pub(in crate::svm_uefi) fn processors() -> Option<usize> {
    STORED.lock().as_ref().map(|copy| copy.processors())
}

pub(in crate::svm_uefi) fn current() -> Option<Arc<StoredGuest>> {
    STORED.lock().clone()
}

/// The memory that [`forget_unused`] can give to another program.
pub fn unused_bytes() -> u64 {
    let saving = disk::is_saving();
    let stored = STORED.lock();
    let unused = stored
        .as_ref()
        .filter(|copy| Arc::strong_count(copy) == 1 + saving as usize);
    unused.map_or(0, |copy| copy.ram.len() as u64 * PAGE_2M)
}

/// Gives the memory of the copy to another program, but not while a container runs from it.
pub fn forget_unused() -> bool {
    let saving = disk::is_saving();
    let unused = STORED
        .lock()
        .take_if(|copy| Arc::strong_count(copy) == 1 + saving as usize);
    if let Some(copy) = unused.as_ref().filter(|_| saving) {
        *LEAVING.lock() = Arc::downgrade(copy);
        disk::cancel();
    }
    unused.is_some() || LEAVING.lock().strong_count() > 0
}

/// Like [`forget_unused`] for a copy that comes back from the disk.
pub fn forget_saved() -> bool {
    disk::is_saved() && forget_unused()
}

/// Drops the copy and deletes it from the disk. A container that runs from it keeps its memory until its end.
pub fn forget() -> bool {
    let old = STORED.lock().take();
    let on_disk = disk::delete();
    old.is_some() || on_disk
}

pub fn status_json(with_hash: bool) -> String {
    let copy = STORED.lock().clone();
    let mut out = String::with_capacity(if copy.is_some() { 384 } else { 32 });
    match copy {
        None => write_stored_guest_status_json_into(&mut out, None),
        Some(copy) => {
            let start_pages = copy.start_pages.lock().known().count();
            let ram_bytes = copy.ram.len() as u64 * PAGE_2M;
            let changed_pages = copy.changed_pages();
            let disk_bytes = changed_pages as u64 * 4096;
            let starts = copy.starts.load(Ordering::Relaxed);
            let hash = with_hash.then(|| copy.hash());
            let disk_state = disk::state();
            with_stored_guest_describe(
                copy.processors(),
                copy.ram.len(),
                copy.manifest.source.mem_mib,
                changed_pages,
                &copy.manifest.source.disk_rev_tag,
                |about| {
                    let view = StoredGuestStatusView {
                        about,
                        processors: copy.processors(),
                        ram_bytes,
                        disk_bytes,
                        quiet: copy.quiet,
                        disk: disk_state,
                        start_pages,
                        starts,
                        hash,
                    };
                    write_stored_guest_status_json_into(&mut out, Some(&view));
                },
            );
        }
    }
    out
}
