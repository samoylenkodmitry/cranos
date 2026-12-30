//! Reads the image of a program before the program needs it.
//!
//! The first start after a power-on finds no file of its image in memory. The program reads about a thousand
//! small parts, and each one waits for the disk. CranOS keeps a list of these parts beside the image. At the
//! next start it asks the disk for large pieces and keeps them until the program reads them. See
//! [`cranos_runtime::start_reads`] for the list. Only the storage service writes the list.
//!
//! A read of the program waits for a few pieces at most. The data lives as long as the start.
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::start_reads::{Ahead, Lists, Reads, end_of_start};
pub use cranos_runtime::start_reads::{Answer, Bytes};
use cranos_runtime::vfs_bridge::MAX_VFS_BULK_PAYLOAD_BYTES;

use crate::nvme::Work;
use crate::read_later::read_later;
use crate::storage_bridge::{
    Direct, active_service_vol, direct_read, read_file_later, write_in_place,
};
use crate::svm_mmio::ImageSource;
use crate::sync::SpinMutex;

const MOST_IMAGES: usize = 32;
/// One start can hold this part of the free memory until its first picture.
const FREE_PART: usize = 8;

struct Known {
    image: String,
    lists: Lists,
    /// The disk has no copy of the last change.
    is_new: bool,
}

static LISTS: SpinMutex<Vec<Known>> = SpinMutex::new(Vec::new());

fn keep(all: &mut Vec<Known>, known: Known) {
    all.retain(|old| old.image != known.image);
    if all.len() >= MOST_IMAGES {
        all.remove(0);
    }
    all.push(known);
}

fn ahead(lists: &Lists, program: u64, len: u64) -> Ahead {
    lists
        .get(program)
        .map(|list| Ahead::new(list, len))
        .unwrap_or_default()
}

/// Returns the text for the disk when the disk has another one.
fn update(image: &str, program: u64, seen: Reads) -> Option<String> {
    let mut all = LISTS.lock();
    let old = all.iter().position(|known| known.image == image);
    let mut known = old.map_or_else(
        || Known {
            image: String::from(image),
            lists: Lists::default(),
            is_new: false,
        },
        |index| all.remove(index),
    );
    if known
        .lists
        .get(program)
        .is_none_or(|list| seen.differs(list))
    {
        known.lists.put(program, seen);
        known.is_new = true;
    }
    let text = known.is_new.then(|| known.lists.text());
    keep(&mut all, known);
    text
}

/// The disk has this text now.
fn is_saved(image: &str, text: &str) {
    let mut all = LISTS.lock();
    if let Some(known) = all.iter_mut().find(|known| known.image == image) {
        known.is_new &= known.lists.text() != text;
    }
}

fn file_of(image: &str) -> String {
    let mut path = String::with_capacity(image.len() + 6);
    path.push_str(image);
    path.push_str(".reads");
    path
}

/// `image` begins with the name of its volume, like `/vol0/cranos/images/first.img`.
fn volume_of(image: &str) -> &str {
    image.split('/').nth(1).unwrap_or_default()
}

/// The lists beside the image. `None`: nobody can read them now.
async fn lists_on_disk(image: &str) -> Option<Lists> {
    let (vol, file) = (volume_of(image), file_of(image));
    let text = if active_service_vol(vol).is_some() {
        read_file_later(String::from(vol), file, 0, MAX_VFS_BULK_PAYLOAD_BYTES)
            .await
            .ok()
    } else if matches!(direct_read(vol), Direct::Now) {
        let path = file.strip_prefix('/')?.replacen('/', ":/", 1);
        read_later(|| crate::ext4::read_file_all(&path, MAX_VFS_BULK_PAYLOAD_BYTES))
            .await
            .ok()
    } else {
        return None;
    };
    let lists = text.and_then(|text| Lists::from_text(core::str::from_utf8(&text).ok()?));
    Some(lists.unwrap_or_default())
}

/// All cores use it. Nobody works with the disk under its lock.
struct State {
    ahead: Ahead,
    seen: Option<Reads>,
}

/// The work of the desktop core.
struct Desk {
    /// The pieces on their way and their places in the image.
    pieces: VecDeque<(u64, Work<Result<Vec<u8>, &'static str>>)>,
    save: Option<Work<()>>,
}

/// The reads of one start.
pub struct StartReads {
    source: ImageSource,
    image: String,
    program: u64,
    began: u64,
    recording: AtomicBool,
    active: AtomicBool,
    state: SpinMutex<State>,
    desk: SpinMutex<Desk>,
}

impl StartReads {
    /// `image` is the path of the image with its volume, and `len` is its length. `program` tells the programs of
    /// one image apart. `None`: nobody can read the lists now.
    pub async fn begin(source: ImageSource, image: &str, len: u64, program: u64) -> Option<Self> {
        let known = |all: &[Known]| {
            let known = all.iter().find(|known| known.image == image)?;
            Some(ahead(&known.lists, program, len))
        };
        let in_memory = known(&LISTS.lock());
        let ahead = match in_memory {
            Some(ahead) => ahead,
            None => {
                let lists = lists_on_disk(image).await?;
                let ahead = ahead(&lists, program, len);
                let image = String::from(image);
                keep(
                    &mut LISTS.lock(),
                    Known {
                        image,
                        lists,
                        is_new: false,
                    },
                );
                ahead
            }
        };
        let most_asked = source.prefetch_concurrency();
        let start = Self {
            source,
            image: String::from(image),
            program,
            began: crate::cpu::now_nanos(),
            recording: AtomicBool::new(true),
            active: AtomicBool::new(true),
            state: SpinMutex::new(State {
                ahead: ahead
                    .with_room(crate::mem::heap_free_bytes() / FREE_PART)
                    .with_most_asked(most_asked),
                seen: Some(Reads::default()),
            }),
            desk: SpinMutex::new(Desk {
                pieces: VecDeque::new(),
                save: None,
            }),
        };
        start.advance(&mut start.desk.lock());
        Some(start)
    }

    fn next(&self) -> Option<(u64, usize)> {
        self.state.lock().ahead.next()
    }

    fn advance(&self, desk: &mut Desk) -> bool {
        let mut came = false;
        loop {
            let mut index = 0;
            while let Some((at, piece)) = desk.pieces.get_mut(index) {
                let (at, Some(data)) = (*at, piece.poll()) else {
                    index += 1;
                    continue;
                };
                desk.pieces.remove(index);
                self.state.lock().ahead.came(at, data.ok());
                came = true;
            }
            let on_their_way = desk.pieces.len();
            while let Some((at, len)) = self.next() {
                let read = self.source.clone().read_prefetch(at, len);
                desk.pieces.push_back((at, Work::new(read).without_wait()));
            }
            if desk.pieces.len() == on_their_way {
                return came;
            }
        }
    }

    /// The program asks for these bytes for the first time.
    pub fn note(&self, at: u64, len: usize) {
        if !self.recording.load(Ordering::Acquire) {
            return;
        }
        if let Some(seen) = &mut self.state.lock().seen {
            seen.add(at, len);
        }
    }

    /// The data for a read of the program, if it is in the memory now. Any core can call this. It never waits for
    /// the disk. The desktop core wakes for the next pieces.
    pub fn look(&self, at: u64, len: usize) -> Option<Bytes> {
        if !self.recording.load(Ordering::Acquire) {
            return None;
        }
        let mut state = self.state.lock();
        let Answer::Data(data) = state.ahead.read(at, len) else {
            return None;
        };
        if let Some(seen) = &mut state.seen {
            seen.add(at, len);
        }
        if !state.ahead.is_done() {
            crate::smp::wake_bsp();
        }
        Some(data)
    }

    /// The data for a read of the program. Only for the desktop core.
    pub fn read(&self, at: u64, len: usize) -> Answer {
        if !self.recording.load(Ordering::Acquire) {
            return Answer::None;
        }
        self.advance(&mut self.desk.lock());
        self.state.lock().ahead.read(at, len)
    }

    fn finish_recording(&self, desk: &mut Desk) {
        desk.pieces.clear();
        let (ahead, seen) = {
            let mut state = self.state.lock();
            self.recording.store(false, Ordering::Release);
            (core::mem::take(&mut state.ahead), state.seen.take())
        };
        let (reads, bytes) = ahead.given();
        drop(ahead);
        let Some(seen) = seen else {
            if desk.save.is_none() {
                self.active.store(false, Ordering::Release);
            }
            return;
        };
        crate::kprintln!(
            "[start] {reads} reads with {} KiB came from the memory. The start used {} KiB in {} parts of its image.",
            bytes >> 10,
            seen.bytes() >> 10,
            seen.parts().len(),
        );
        if !seen.is_empty()
            && let Some(text) = update(&self.image, self.program, seen)
        {
            let image = self.image.clone();
            desk.save = Some(
                Work::new(async move {
                    // A list that only the memory has still helps. The next start writes it again.
                    match write_in_place(volume_of(&image), &file_of(&image), &text).await {
                        Ok(()) => is_saved(&image, &text),
                        Err(why) => {
                            crate::kprintln!(
                                "[start] the list of the parts is not on the disk: {why}"
                            );
                        }
                    }
                })
                .without_wait(),
            );
        } else if desk.save.is_none() {
            self.active.store(false, Ordering::Release);
        }
    }

    /// One step of the desktop core. `picture` is the time of the first picture. Returns true after a piece.
    pub fn step(&self, picture: Option<u64>) -> bool {
        if !self.active.load(Ordering::Acquire) {
            return false;
        }
        let mut desk = self.desk.lock();
        if desk.save.as_mut().is_some_and(|save| save.poll().is_some()) {
            desk.save = None;
        }
        if !self.recording.load(Ordering::Acquire) {
            if desk.save.is_none() {
                self.active.store(false, Ordering::Release);
            }
            return false;
        }
        if crate::cpu::now_nanos() < end_of_start(self.began, picture) {
            return self.advance(&mut desk);
        }
        self.finish_recording(&mut desk);
        false
    }

    /// Completes recording and waits briefly for any background save of the start-read list to finish.
    pub async fn finish(&self) {
        if !self.active.load(Ordering::Acquire) {
            return;
        }
        {
            let mut desk = self.desk.lock();
            if self.recording.load(Ordering::Acquire) {
                self.finish_recording(&mut desk);
            }
        }
        let deadline = crate::cpu::now_nanos().saturating_add(2_000_000_000);
        while self.active.load(Ordering::Acquire) && crate::cpu::now_nanos() < deadline {
            self.step(None);
            if !self.active.load(Ordering::Acquire) {
                break;
            }
            cranos_runtime::checkpoint().await;
        }
    }
}
