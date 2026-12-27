//! The stored guest on the disk, so that a Windows program does not wait for a start of Windows after a cold
//! power-on. The copy is encrypted, see [`crate::store_key`]. The chunks have the RAM of the guest first, then
//! its picture and then the changed pages of its disks.
//!
//! Only a quiet copy goes to the disk. An early one would repeat the work after a start of Windows in each
//! container, on every day.
//!
//! The pages that the containers change at their start lie in a small copy of their own. They come from the
//! containers, so CranOS knows them later than the stored guest.

use cranos_runtime::kernel_submod_snap_mmio_blk_hotpath::{
    StoredDiskPageCursor, compute_processor_fingerprint,
};
use cranos_runtime::kept_memory::{WINDOWS, WINDOWS_PAGES};
use cranos_runtime::packed_chunk::CHUNK;
use cranos_runtime::virtual_nvme::{COW_PAGE_BYTES, LayerBuilder};
use cranos_runtime::win_snapshot::StoredWindows;
use sha2::{Digest, Sha256};

use super::super::Machine;
use super::*;
use crate::store_key::{self, Kind};
use crate::vm_snapshot_store::pack::Memory;
use crate::vm_snapshot_store::save::{self, System};
use crate::vm_snapshot_store::system::{self, Loaded, Missing};

const PAGES: usize = CHUNK / COW_PAGE_BYTES;
const FULL: Missing = Missing::NotNow("the memory is full");
const WRONG: Missing = Missing::Useless("its record does not fit its memory");

/// What Windows found out about the processor at its start.
fn processor() -> [u8; 32] {
    const LEAVES: [u32; 11] = [
        0,
        1,
        7,
        0xD,
        0x8000_0001,
        0x8000_0002,
        0x8000_0003,
        0x8000_0004,
        0x8000_0008,
        0x8000_000A,
        0x8000_0021,
    ];
    let mut words = [[0u32; 4]; 11];
    for (dst, &leaf) in words.iter_mut().zip(&LEAVES) {
        let (a, mut b, mut c, d) = crate::ring0::cpuid_read(leaf, 0);
        match leaf {
            // The number of the processor that asks, and what CranOS has switched on.
            1 => (b, c) = (0, c & !(1 << 27)),
            0xD => b = 0,
            _ => {}
        }
        *dst = [a, b, c, d];
    }
    compute_processor_fingerprint(&words)
}

/// The parts of the stored guest in the order of the chunks.
struct Parts {
    copy: Arc<StoredGuest>,
    /// The disk and the place of each changed page.
    pages: Vec<(usize, u32)>,
}

impl Parts {
    fn new(copy: Arc<StoredGuest>) -> Self {
        let mut pages = Vec::new();
        let mut scratch = Vec::new();
        for (disk, layer) in copy.disks.iter().enumerate() {
            layer.places_into(&mut scratch);
            pages.reserve(scratch.len());
            for &place in &scratch {
                pages.push((disk, place));
            }
        }
        Self { copy, pages }
    }

    #[inline]
    fn frame_count(&self) -> usize {
        self.copy.ram.len() + self.copy.picture.len()
    }

    #[inline]
    fn frame_at(&self, number: usize) -> Option<u64> {
        let ram_len = self.copy.ram.len();
        if number < ram_len {
            Some(self.copy.ram[number].1)
        } else {
            self.copy.picture.get(number - ram_len).map(|&(_, frame)| frame)
        }
    }
}

impl Memory for Parts {
    fn chunks(&self) -> usize {
        self.frame_count() + self.pages.len().div_ceil(PAGES)
    }

    fn chunk(&self, number: usize) -> Option<&[u8]> {
        // SAFETY: the copy keeps the frame, and nobody writes into it.
        self.frame_at(number)
            .map(|frame| unsafe { core::slice::from_raw_parts(frame as *const u8, CHUNK) })
    }

    fn collect(&self, number: usize) -> Vec<u8> {
        let mut all = Vec::with_capacity(CHUNK);
        let start = (number - self.frame_count()) * PAGES;
        let end = (start + PAGES).min(self.pages.len());
        for &(disk, place) in &self.pages[start..end] {
            all.extend_from_slice(self.copy.disks[disk].page_at(place));
        }
        all.resize(CHUNK, 0);
        all
    }
}

/// A [`PageSet`] with zeros behind it.
struct Pages(Vec<u8>);

impl Memory for Pages {
    fn chunks(&self) -> usize {
        1
    }

    fn chunk(&self, _number: usize) -> Option<&[u8]> {
        Some(&self.0)
    }
}

/// Queues the pages for the disk when the containers changed other ones than before. The disk has the stored guest.
pub(in crate::svm_uefi) fn save_pages() {
    let Some(copy) = current().filter(|_| may_save() && is_saved()) else { return };
    let Some(record) = *copy.record.lock() else { return };
    let Some(pages) = copy.start_pages.lock().take_for_disk() else { return };
    let mut bytes = pages.to_bytes(&record);
    if bytes.len() > CHUNK {
        return;
    }
    bytes.resize(CHUNK, 0);
    save::start_system(System {
        memory: Arc::new(Pages(bytes)),
        key: WINDOWS_PAGES,
        label: "Windows",
        about: Vec::new(),
        mem_mib: (CHUNK >> 20) as u32,
        vcpus: 1,
        only_free: true,
    });
}

/// The disk has the last list of pages or gets it now. A save can fail, for example without a free place.
pub(super) fn has_pages() -> bool {
    save::time_left_ns(WINDOWS_PAGES).is_some() || save::is_saved(WINDOWS_PAGES)
}

/// The pages for the stored guest with this record. Without them the first containers copy each page at its first write.
async fn load_pages(record: &[u8; 32], urgent: impl Fn() -> bool) -> Option<PageSet> {
    let check = async |_: &[u8], bytes: usize| crate::vm_snapshot_host::has_room(bytes).map_err(|_| FULL);
    let loaded = system::load(WINDOWS_PAGES, check, urgent).await.ok()?;
    let _owner = Frames(loaded.owner);
    // SAFETY: the frame belongs to `_owner`, and nobody else knows it.
    let bytes = unsafe { core::slice::from_raw_parts(*loaded.frames.first()? as *const u8, CHUNK) };
    PageSet::from_bytes(bytes, record)
}

/// A copy can go to the disk. After the first password the store first overwrites a copy with the key of the
/// firmware.
fn may_save() -> bool {
    store_key::can_save(Kind::Systems) && !store_key::has_old_system()
}

/// The disk can have a copy, and its key comes with the password of a person.
pub(in crate::svm_uefi) fn waits_for_key() -> bool {
    !store_key::is_settled() && crate::vm_snapshot_store::may_have_slot(WINDOWS)
}

/// Queues the copy for the disk when it is not there yet.
pub(in crate::svm_uefi) fn save() {
    let Some(copy) = current().filter(|copy| copy.quiet) else { return };
    if !may_save() || copy.saved.swap(true, Ordering::Relaxed) {
        return;
    }
    let record = StoredWindows {
        processor: processor(),
        manifest: copy.manifest.clone(),
        others: copy.others.clone(),
        network_card: copy.network_card,
        agent: copy.agent.clone(),
        disks: copy.disks.iter().map(|disk| disk.runs()).collect(),
    };
    let (mem_mib, vcpus) = (copy.manifest.source.mem_mib, copy.processors() as u8);
    match record.encode() {
        Ok(about) => {
            *copy.record.lock() = Some(Sha256::digest(&about).into());
            save::start_system(System {
                memory: Arc::new(Parts::new(copy)),
                key: WINDOWS,
                label: "Windows",
                about,
                mem_mib,
                vcpus,
                only_free: false,
            });
        }
        Err(why) => kprintln!("[uefi] the stored guest stays in the RAM: {why}"),
    }
}

/// The disk does not have the copy any more, and the copy in the RAM can go there again. The memory of closed
/// programs pushed it out and the store has more room now, or CranOS removed it together with its old key.
pub(in crate::svm_uefi) fn save_again() {
    if let Some(copy) = current().filter(|_| !is_saving() && !save::is_saved(WINDOWS)) {
        copy.saved.store(false, Ordering::Relaxed);
        copy.start_pages.lock().save_again();
    }
}

/// The save reads the copy now.
pub(super) fn is_saving() -> bool {
    save::time_left_ns(WINDOWS).is_some()
}

/// The next start of CranOS finds the copy on the disk.
pub(super) fn is_saved() -> bool {
    let tried = STORED.lock().as_ref().is_some_and(|copy| copy.saved.load(Ordering::Relaxed));
    tried && save::is_saved(WINDOWS)
}

pub(super) fn cancel() {
    save::cancel(WINDOWS);
}

pub(super) fn delete() -> bool {
    let had_pages = crate::vm_snapshot_store::delete_slot(WINDOWS_PAGES);
    crate::vm_snapshot_store::delete_slot(WINDOWS) | had_pages
}

pub(super) fn state() -> &'static str {
    match () {
        _ if is_saving() => "saving",
        _ if is_saved() => "saved",
        // CranOS found no place for the new one, or its save comes.
        _ if crate::vm_snapshot_store::has_slot(WINDOWS) => "older copy",
        _ => "no copy",
    }
}

/// The frames that a load left behind.
struct Frames(SparseVmId);

impl Drop for Frames {
    fn drop(&mut self) {
        mem::release_all_sparse_guest_frames(self.0);
    }
}

/// Loads the copy from the disk when it fits `container`. Its number of processors can differ from the setting. Programs
/// use it until CranOS has the other copy, see [`windows_base`].
pub(in crate::svm_uefi) async fn load(container: UefiVmLaunchConfig) -> Result<(), Missing> {
    // A click can come before the store is open. Without this wait the disk seems to have no copy.
    crate::vm_snapshot_store::opened().await;
    if system::disk_mib(WINDOWS).is_none() {
        return Err(Missing::NoCopy);
    }
    let machine = Machine::open(&container).map_err(|_| Missing::NotNow("the disk with Windows does not open"))?;
    let wanted = source_of(&machine.fw_bytes, &machine.disk, machine.ram_bytes);
    let wanted = wanted.map_err(|_| Missing::NotNow("the disk with Windows gives no answer"))?;
    let room = machine.one_container();
    drop(machine);
    let urgent = crate::win_agent_host::is_waited_for;
    let check = async |about: &[u8], bytes: usize| {
        let record = StoredWindows::decode(about).map_err(|_| Missing::Unfit)?;
        let fits = record.processor == processor()
            && record.others.len() < MOST_PROCESSORS
            && record.agent.is_some() == container.agent_mode
            && record.network_card == (container.network != GuestNetwork::NoCard)
            && record.manifest.source.validate_for_restore(&wanted, false).is_ok();
        if !fits {
            return Err(Missing::Unfit);
        }
        let need = crate::guest_room::with_reserves(bytes + room);
        if urgent() {
            crate::vm_snapshot_host::make_room(&[], need).await;
        }
        crate::vm_snapshot_host::has_room(need).map_err(|_| FULL)
    };
    let loaded = system::load(WINDOWS, check, urgent).await?;
    let record = Sha256::digest(&loaded.about).into();
    let copy = Arc::new(put_together(loaded).await?);
    *copy.record.lock() = Some(record);
    let pages = load_pages(&record, urgent).await.unwrap_or_default();
    kprintln!("[uefi] the stored guest came from the disk: {}, {} known pages", copy.describe(), pages.count());
    *copy.start_pages.lock() = StartPages::from_disk(pages);
    let old = STORED.lock().replace(copy);
    drop(old);
    Ok(())
}

async fn put_together(loaded: Loaded) -> Result<StoredGuest, Missing> {
    let owner = Frames(loaded.owner);
    let record = StoredWindows::decode(&loaded.about).map_err(|_| WRONG)?;
    let manifest = record.manifest;
    let numbers = manifest.ram_chunks.iter().map(|chunk| chunk.chunk_idx as usize).chain(0..manifest.fb_chunks.len());
    let count = manifest.ram_chunks.len() + manifest.fb_chunks.len();
    let (memory, changes) = loaded.frames.split_at_checked(count).ok_or(WRONG)?;
    let mut layers: Vec<_> = record.disks.into_iter().map(LayerBuilder::new).collect();
    let total_pages: usize = layers.iter().map(LayerBuilder::pages).sum();
    if total_pages.div_ceil(PAGES) != changes.len() {
        return Err(WRONG);
    }
    let mut cursor = StoredDiskPageCursor::new(layers.first().map_or(0, LayerBuilder::pages));
    let disk_count = layers.len();
    for &frame in changes {
        cursor.step_chunk(
            &mut layers,
            disk_count,
            PAGES,
            |layers, disk| layers[disk].pages(),
            |layers, disk, start_slot, count| {
                for at in start_slot..(start_slot + count) {
                    // SAFETY: the frame belongs to `owner`, and nobody else knows it.
                    let page = unsafe {
                        &*((frame as usize + at * COW_PAGE_BYTES) as *const [u8; COW_PAGE_BYTES])
                    };
                    if !layers[disk].add(page) {
                        return Err(FULL);
                    }
                }
                Ok(())
            },
        )?;
        mem::free_sparse_guest_frame(owner.0, frame);
        cranos_runtime::checkpoint().await;
    }
    let disks = layers.into_iter().map(|layer| layer.finish().map(Arc::new)).collect::<Option<Vec<_>>>().ok_or(WRONG)?;
    let mut ram = Vec::with_capacity(count);
    ram.extend(numbers.zip(memory.iter().copied()));
    if !mem::keep_guest_frames(owner.0, &ram) {
        return Err(FULL);
    }
    let picture = ram.split_off(manifest.ram_chunks.len());
    Ok(StoredGuest {
        manifest,
        others: record.others,
        ram,
        picture,
        disks,
        read: Arc::default(),
        network_card: record.network_card,
        agent: record.agent,
        // No other copy goes to the disk.
        quiet: true,
        start_pages: SpinMutex::default(),
        record: SpinMutex::new(None),
        saved: AtomicBool::new(true),
        starts: AtomicU64::new(0),
    })
}
