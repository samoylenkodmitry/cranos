//! Reads the encrypted copy of a started system from the store. See [`super::save::System`].
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::checkpoint;
use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::sealed::{self, SaveKey, Sealed};
use cranos_runtime::store_keys::Closed;
use cranos_runtime::vm_snapshot::SnapshotStoreSlot;

use super::{LOADS, STEP_NS, STORE, StoreBacking, ensure_store_open, opened, run, wipe};
use crate::chunk_reader::{CHUNK, ChunkPlaces, ChunkReader};
use crate::cpu::now_nanos;

const PIECE: usize = 512 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Missing {
    /// The store has no copy, or CranOS must not use it.
    NoCopy,
    /// The computer has no key for it, or the copy is damaged. The next copy of this system takes its place.
    Useless(&'static str),
    /// The copy belongs to another state of the system.
    Unfit,
    /// The RAM has no place, or the drive gives no answer. A later try can work.
    NotNow(&'static str),
}

/// The memory of a system in new frames. The caller is their owner.
pub struct Loaded {
    pub about: Vec<u8>,
    pub owner: SparseVmId,
    /// In the order of the chunks.
    pub frames: Vec<u64>,
}

struct Reader {
    number: u64,
    slot: SnapshotStoreSlot,
}

impl Reader {
    fn open(key: &str) -> Result<Self, Missing> {
        if !wipe::allows(key) {
            return Err(Missing::NoCopy);
        }
        let mut guard = STORE.lock();
        let store = ensure_store_open(&mut guard).ok_or(Missing::NoCopy)?;
        let slot = store
            .index
            .slots
            .iter()
            .find(|slot| slot.app_key == key)
            .ok_or(Missing::NoCopy)?;
        Ok(Self {
            number: store.number,
            slot: slot.clone(),
        })
    }

    fn store<T>(
        &self,
        work: impl FnOnce(&StoreBacking) -> Result<T, Missing>,
    ) -> Result<T, Missing> {
        let mut guard = STORE.lock();
        let store = ensure_store_open(&mut guard).filter(|store| store.number == self.number);
        let store = store.ok_or(Missing::NotNow("the store opened again"))?;
        if !wipe::allows(&self.slot.app_key) || !store.index.slots.contains(&self.slot) {
            return Err(Missing::NoCopy);
        }
        work(store)
    }

    async fn head(&self) -> Result<Vec<u8>, Missing> {
        let (mut head, mut len) = (Vec::with_capacity(sealed::PREFIX), sealed::PREFIX);
        while head.len() < len {
            let at = head.len();
            let job = self.store(|store| {
                store
                    .read(self.slot.offset + at as u64, PIECE.min(len - at))
                    .map_err(Missing::NotNow)
            })?;
            let part = run(job).await.1.map_err(Missing::NotNow)?;
            head.extend_from_slice(&part);
            if at == 0 {
                len = sealed::head_len(&head).ok_or(Missing::Useless("it has no head"))?;
                if len > head.len() {
                    head.reserve(len - head.len());
                }
            }
        }
        Ok(head)
    }

    fn chunks(&self, copy: &Sealed) -> Result<ChunkReader, Missing> {
        self.store(|store| {
            let mut chunks = Vec::with_capacity(copy.blocks.len());
            for (block, place) in copy.blocks.iter().zip(&copy.places) {
                let places = store.translate_slices(self.slot.offset + place, block.len as usize);
                let places = places.filter(|_| block.len as usize <= CHUNK);
                let places = places.ok_or(Missing::Useless("its list is wrong"))?;
                chunks.push(ChunkPlaces {
                    places,
                    sha256: block.sha256,
                });
            }
            let key: Arc<SaveKey> = copy.key.clone();
            ChunkReader::new(store.disk, &chunks, Some(key)).map_err(|fault| match fault {
                crate::chunk_reader::Fault::Refused => Missing::NotNow("the memory is full"),
                _ => Missing::NotNow("the drive gives no answer"),
            })
        })
    }
}

/// Loads the copy of the system `key`. `check` sees what the save knew about the copy and the size of its memory,
/// before the memory comes. `urgent`: a person waits. The other loads leave the drive to the programs.
pub async fn load(
    key: &str,
    check: impl AsyncFnOnce(&[u8], usize) -> Result<(), Missing>,
    urgent: impl Fn() -> bool,
) -> Result<Loaded, Missing> {
    opened().await;
    let began = now_nanos();
    let reader = Reader::open(key)?;
    let head = reader.head().await?;
    let copy = crate::store_key::open(key, &head).map_err(|why| match why {
        Closed::NoKey | Closed::Damaged => Missing::Useless(why.text()),
        Closed::Later | Closed::Unreadable => Missing::NotNow(why.text()),
    })?;
    drop(head);
    check(&copy.about, copy.blocks.len() * CHUNK).await?;
    let mut chunks = reader.chunks(&copy)?;
    loop {
        let urgent = urgent();
        // A program that starts has the drive for itself.
        if urgent || LOADS.load(Ordering::Acquire) == 0 {
            match chunks.step(urgent, now_nanos() + STEP_NS) {
                Ok(true) => break,
                Ok(false) => {}
                Err(crate::chunk_reader::Fault::Hash) => {
                    // Another copy can stand there since the last look.
                    reader.store(|_| Ok(()))?;
                    return Err(Missing::Useless("its memory is damaged"));
                }
                Err(_) => return Err(Missing::NotNow("the drive gives no answer")),
            }
        }
        reader.store(|_| Ok(()))?;
        checkpoint().await;
    }
    let most = chunks.most();
    let (owner, frames) = chunks.keep();
    crate::kprintln!(
        "[vm-snapshot-store] loaded '{key}' ({} MiB from {} MiB on the disk) in {} ms, {most} requests at one time",
        frames.len() * 2,
        reader.slot.byte_len >> 20,
        (now_nanos() - began) / 1_000_000,
    );
    Ok(Loaded {
        about: copy.about,
        owner,
        frames,
    })
}

/// The size of the copy on the disk.
pub fn disk_mib(key: &str) -> Option<u64> {
    let reader = Reader::open(key).ok()?;
    Some(reader.slot.byte_len >> 20)
}

impl Missing {
    pub fn text(self) -> String {
        String::from(match self {
            Self::NoCopy => "the disk has no copy",
            Self::Unfit => "the copy on the disk belongs to another state of the system",
            Self::Useless(why) | Self::NotNow(why) => why,
        })
    }
}
