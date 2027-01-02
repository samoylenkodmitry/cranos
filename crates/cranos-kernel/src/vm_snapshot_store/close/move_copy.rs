use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::checkpoint;
use cranos_runtime::packed_chunk::BLOCK;
use cranos_runtime::sealed::{self, Block};
use cranos_runtime::store_keys::Kind;
use cranos_runtime::vm_snapshot::{SnapshotStoreSlot, encode_manifest};
use sha2::{Digest, Sha256};

use super::super::cancel_prefetch_for;
use super::super::load::{Header, header_len};
use super::super::save::{FLUSH_BYTES, Output, PIECE};
use crate::store_key;

pub(super) enum End {
    Closed,
    Gone,
    Stays,
    Damaged,
}

pub(super) async fn read(out: &mut Output, at: u64, len: usize) -> Result<Option<Vec<u8>>, String> {
    let bytes = out.read(at, len).await;
    out.store(|_| ())?;
    Ok(bytes.ok())
}

pub(super) async fn move_copy(
    out: &mut Output,
    slot: &SnapshotStoreSlot,
    start: Vec<u8>,
) -> Result<End, String> {
    let name = &slot.app_key;
    let Some(len) = header_len(&start) else {
        return Ok(End::Damaged);
    };
    let head = if len > start.len() {
        read(out, slot.offset, len).await?
    } else {
        Some(start)
    };
    let Some(head) = head else {
        return Ok(End::Stays);
    };
    let Ok(old) = Header::open(name, &head) else {
        return Ok(End::Damaged);
    };
    let save = store_key::new_save(Kind::Programs)
        .await?
        .ok_or("the computer has no password now")?;
    let about = encode_manifest(&old.manifest)?;
    let (_, places, byte_len) = sealed::places(about.len(), old.chunks.iter().map(|chunk| chunk.1));
    let is_there = |out: &Output| out.store(|store| store.index.slots.contains(slot));
    let place = out
        .change_index(|store| store.index.place_beside(store.capacity, byte_len, name))
        .await?;
    let Some(place) = place else {
        return Ok(End::Stays);
    };
    let mut blocks = Vec::with_capacity(places.len());
    let mut unsafe_bytes = 0;
    for (number, (&(from, len, sha256), &to)) in old.chunks.iter().zip(&places).enumerate() {
        // The program can use up its copy at any time.
        if !is_there(out)? {
            return Ok(End::Gone);
        }
        let Some(mut chunk) = read(out, slot.offset + from, len as usize).await? else {
            return Ok(End::Stays);
        };
        let (mut was, mut is) = (Sha256::new(), Sha256::new());
        for (i, part) in chunk.chunks_mut(BLOCK).enumerate() {
            was.update(&*part);
            if let Some(key) = &old.key {
                key.crypt(number as u64, i * BLOCK, part);
            }
            save.key().crypt(number as u64, i * BLOCK, part);
            is.update(&*part);
            checkpoint().await;
        }
        if was.finalize()[..] != sha256 {
            return Ok(End::Damaged);
        }
        blocks.push(Block {
            len,
            sha256: is.finalize().into(),
        });
        for (i, piece) in chunk.chunks(PIECE).enumerate() {
            out.write(place + to + (i * PIECE) as u64, piece).await?;
        }
        unsafe_bytes += chunk.len();
        if unsafe_bytes >= FLUSH_BYTES {
            out.flush().await?;
            unsafe_bytes = 0;
        }
    }
    for (i, piece) in save
        .finish(name, &about, &blocks)?
        .chunks(PIECE)
        .enumerate()
    {
        out.write(place + (i * PIECE) as u64, piece).await?;
    }
    out.flush().await?;
    // A preparation would read the old place.
    cancel_prefetch_for(|key| key == name);
    Ok(
        match out
            .change_index(|store| store.index.move_copy(slot, place, byte_len))
            .await?
        {
            true => End::Closed,
            false => End::Gone,
        },
    )
}
