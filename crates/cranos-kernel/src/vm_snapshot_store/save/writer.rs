use super::super::STEP_NS;
use super::super::pack::{Chunks, Packed};
use super::head::{Head, Rank, Source, failed};
use super::output::{FLUSH_BYTES, Output, PIECE};
use super::queue::{BEGAN_NS, DONE_MIB};
use super::room::make_room;
use crate::chunk_writer::ChunkWriter;
use crate::cpu::now_nanos;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;
use cranos_runtime::checkpoint;
use cranos_runtime::kernel_mmio_snap_tls_hotpath::next_snapshot_chunk_offset;
use cranos_runtime::packed_chunk::{CHUNK, pack_cache_budget_bytes};
use cranos_runtime::sealed::Block;
use cranos_runtime::vm_snapshot::{DISK_SNAPSHOT_ALIGN, SnapshotStoreIndex, SnapshotStoreSlot};

pub(super) async fn write(source: Source) -> Result<(), String> {
    let Source {
        memory,
        about,
        rank,
        only_free,
        version,
        entry,
    } = source;
    let key = entry.app_key.clone();
    let began = now_nanos();
    BEGAN_NS.store(began, Ordering::Relaxed);
    DONE_MIB.store(0, Ordering::Relaxed);
    if key.is_empty() || key.len() > 128 {
        return Err(String::from("invalid name"));
    }
    let head = Head::new(&key, about).await?;
    let mut out = Output::open().await?;
    super::super::closed::look(out.number).await;
    if out.store(|store| store.index.is_held(&key))? {
        return Err(String::from(
            "the disk has an older memory of this program, and this computer has no key for it",
        ));
    }
    // The new copy can need the place of another one. A program that starts now may still read it.
    // Such a start ends before the last eject.
    let loads_end = async || {
        while super::super::LOADS.load(Ordering::Acquire) > 0 {
            checkpoint().await;
        }
    };
    loads_end().await;
    let count = memory.chunks();
    let (first, most_bytes) = head.span_uniform(count, CHUNK as u32)?;
    let is_system = rank == Rank::System;
    let evict_prepared = !only_free && rank != Rank::Prepared;
    let find = |index: &mut SnapshotStoreIndex, capacity: u64| {
        // The memory of a person stays when a prepared program has the same version.
        let is_refused =
            rank == Rank::Prepared && index.has_version(&key, version) && !index.is_prepared(&key);
        if is_refused {
            return None;
        }
        let mut ignored_prepared = Vec::new();
        index.single_pass_place_into(
            capacity,
            most_bytes,
            &key,
            is_system,
            evict_prepared,
            &mut ignored_prepared,
        )
    };
    let mut place = None;
    let can_single_pass = out.store(|store| {
        let is_refused = rank == Rank::Prepared
            && store.index.has_version(&key, version)
            && !store.index.is_prepared(&key);
        !is_refused
            && store.index.can_single_pass_place(
                store.capacity,
                most_bytes,
                &key,
                is_system,
                evict_prepared,
            )
    })?;
    if can_single_pass {
        place = out
            .change_index(|store| find(&mut store.index, store.capacity))
            .await?;
    }
    let has_older = is_system && super::super::has_slot(&key);
    let mut size_ms = 0;
    let mut cached_chunks = None;
    // A chunk has 2 MiB. Each pass over it counts as a half.
    let (place, room, mib) = match place {
        Some(place) => (place, most_bytes, 2),
        None if only_free => return Err(String::from("no free place")),
        None => {
            let began = now_nanos();
            let cache_budget = pack_cache_budget_bytes(crate::mem::heap_free_bytes());
            let mut stored = Vec::with_capacity(count);
            let mut measured = Vec::with_capacity(count);
            let mut chunks = Chunks::measure(&memory, cache_budget);
            while let Some(chunk) = chunks.next_measured().await {
                stored.push(chunk.len());
                measured.push(Some(chunk));
                DONE_MIB.fetch_add(1, Ordering::Relaxed);
            }
            size_ms = now_nanos().saturating_sub(began) / 1_000_000;
            loads_end().await;
            let byte_len = head.span_lens(&stored)?.1;
            let place = make_room(&out, rank, &key, version, byte_len).await?;
            cached_chunks = Some(measured);
            (place, byte_len, 1)
        }
    };

    if has_older {
        if super::super::has_slot(&key) {
            crate::kprintln!(
                "[vm-snapshot-store] the older copy of '{key}' stays until the new one is complete"
            );
        } else {
            crate::kprintln!(
                "[vm-snapshot-store] the older copy of '{key}' left first, because the store has no place for both"
            );
        }
    }

    let save_key = match &head {
        Head::Sealed(save, _) => Some(save.key().clone()),
        Head::Open(_) => None,
    };
    let mut chunks = match cached_chunks {
        Some(measured) => Chunks::from_measured(&memory, save_key, measured),
        None => Chunks::new(&memory, save_key),
    };
    let mut blocks = Vec::with_capacity(count);
    let mut writer = ChunkWriter::<Packed>::new(out.disk).map_err(failed)?;
    let mut unsafe_bytes = 0;
    let mut at = first;
    loop {
        while unsafe_bytes < FLUSH_BYTES
            && writer.wants_more()
            && let Some(packed) = chunks.take()
        {
            let (len, sha256) = (packed.len, packed.sha256);
            if at + u64::from(len) > room {
                return Err(String::from("the memory of the copy changed"));
            }
            writer
                .add(out.ranges(place + at, len as usize)?, packed)
                .map_err(failed)?;
            blocks.push(Block { len, sha256 });
            at = next_snapshot_chunk_offset(at, len, DISK_SNAPSHOT_ALIGN as u64);
            unsafe_bytes += len as usize;
            DONE_MIB.fetch_add(mib, Ordering::Relaxed);
        }
        let is_last = blocks.len() == count;
        if writer.step().map_err(failed)? && (is_last || unsafe_bytes >= FLUSH_BYTES) {
            writer.flush().await.map_err(failed)?;
            unsafe_bytes = 0;
            if is_last {
                break;
            }
        }
        crate::spare_work::help(now_nanos() + STEP_NS);
        checkpoint().await;
        // The job ends when the store opened again.
        out.store(|_| ())?;
    }
    let byte_len = head.span_blocks(&blocks)?.1;
    for (i, piece) in head.finish(&key, &blocks)?.chunks(PIECE).enumerate() {
        out.write(place + (i * PIECE) as u64, piece).await?;
    }
    out.flush().await?;

    let (vcpus, home_seq) = (entry.vcpu_count, entry.home_write_seq);
    let entry = SnapshotStoreSlot {
        offset: place,
        byte_len,
        ..entry
    };
    let named = out
        .change_index(|store| store.index.add_copy(entry, version, rank == Rank::Prepared))
        .await;
    if named.is_err() {
        // The drive can lose this entry. The next change of the index removes it for sure.
        out.store(|store| store.remove(&key))?;
    }
    named?;
    crate::kprintln!(
        "[vm-snapshot-store] persisted '{key}' ({} MiB for {} chunks, vcpus={vcpus}, home_seq={home_seq}) in {} us, {size_ms} ms of it for the size, {} requests at one time",
        byte_len >> 20,
        blocks.len(),
        now_nanos().saturating_sub(began) / 1_000,
        writer.most(),
    );
    Ok(())
}
