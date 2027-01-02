use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::start_reads::{Ahead, Answer, Bytes, Reads, end_of_start};

use crate::nvme::Work;
use crate::storage_bridge::write_in_place;
use crate::svm_mmio::ImageSource;
use crate::sync::SpinMutex;

use super::cache::{
    ahead, file_of, is_saved, lists_on_disk, lookup_ahead, store_loaded, update, volume_of,
};

// One start can hold this part of the free memory until its first picture.
const FREE_PART: usize = 8;

// All cores use it. Nobody works with the disk under its lock.
struct State {
    ahead: Ahead,
    seen: Option<Reads>,
}

type PieceWork = Work<Result<Vec<u8>, &'static str>>;

// The work of the desktop core.
struct Desk {
    // The pieces on their way and their places in the image.
    pieces: VecDeque<(u64, PieceWork)>,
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
        let ahead = match lookup_ahead(image, program, len) {
            Some(ahead) => ahead,
            None => {
                let lists = lists_on_disk(image).await?;
                let ahead = ahead(&lists, program, len);
                store_loaded(String::from(image), lists);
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
