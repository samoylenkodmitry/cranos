use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64};

use cranos_runtime::kept_memory::{WINDOWS, WINDOWS_PAGES};
use cranos_runtime::kernel_submod_snap_mmio_blk_hotpath::StoredDiskPageCursor;
use cranos_runtime::packed_chunk::CHUNK;
use cranos_runtime::virtual_nvme::{COW_PAGE_BYTES, LayerBuilder};
use cranos_runtime::win_snapshot::StoredWindows;
use cranos_runtime::windows_container::MOST_PROCESSORS;
use sha2::{Digest, Sha256};

use super::super::super::boot::Machine;
use super::super::{
    GuestNetwork, PageSet, STORED, StartPages, StoredGuest, UefiVmLaunchConfig, source_of,
};
use super::layout::{FULL, Frames, PAGES, WRONG, processor};
use crate::kprintln;
use crate::mem;
use crate::sync::SpinMutex;
use crate::vm_snapshot_store::system::{self, Loaded, Missing};

async fn load_pages(record: &[u8; 32], urgent: impl Fn() -> bool) -> Option<PageSet> {
    let check =
        async |_: &[u8], bytes: usize| crate::vm_snapshot_host::has_room(bytes).map_err(|_| FULL);
    let loaded = system::load(WINDOWS_PAGES, check, urgent).await.ok()?;
    let _owner = Frames(loaded.owner);
    // SAFETY: the frame belongs to `_owner`, and nobody else knows it.
    let bytes = unsafe { core::slice::from_raw_parts(*loaded.frames.first()? as *const u8, CHUNK) };
    PageSet::from_bytes(bytes, record)
}

pub(in crate::svm_uefi) async fn load(container: UefiVmLaunchConfig) -> Result<(), Missing> {
    // A click can come before the store is open. Without this wait the disk seems to have no copy.
    crate::vm_snapshot_store::opened().await;
    if system::disk_mib(WINDOWS).is_none() {
        return Err(Missing::NoCopy);
    }
    let machine = Machine::open(&container)
        .map_err(|_| Missing::NotNow("the disk with Windows does not open"))?;
    let wanted = source_of(machine.fw_sha256, &machine.disk, machine.ram_bytes);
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
            && record
                .manifest
                .source
                .validate_for_restore(&wanted, false)
                .is_ok();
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
    kprintln!(
        "[uefi] the stored guest came from the disk: {}, {} known pages",
        copy.describe(),
        pages.count()
    );
    *copy.start_pages.lock() = StartPages::from_disk(pages);
    let old = STORED.lock().replace(copy);
    drop(old);
    Ok(())
}

async fn put_together(loaded: Loaded) -> Result<StoredGuest, Missing> {
    let owner = Frames(loaded.owner);
    let record = StoredWindows::decode(&loaded.about).map_err(|_| WRONG)?;
    let manifest = record.manifest;
    let numbers = manifest
        .ram_chunks
        .iter()
        .map(|chunk| chunk.chunk_idx as usize)
        .chain(0..manifest.fb_chunks.len());
    let count = manifest.ram_chunks.len() + manifest.fb_chunks.len();
    let (memory, changes) = loaded.frames.split_at_checked(count).ok_or(WRONG)?;
    let mut layers = Vec::with_capacity(record.disks.len());
    for runs in record.disks {
        layers.push(LayerBuilder::new(runs));
    }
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
    let mut disks = Vec::with_capacity(layers.len());
    for layer in layers {
        disks.push(Arc::new(layer.finish().ok_or(WRONG)?));
    }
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
