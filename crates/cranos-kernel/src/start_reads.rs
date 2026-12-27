//! Reads the image of a program before the program needs it.
//!
//! The first start after a power-on finds no file of its image in memory. The program reads about a thousand
//! small parts, and each one waits for the disk. CranOS keeps a list of these parts beside the image. At the
//! next start it asks the storage service for large pieces and keeps them until the program reads them. See
//! [`cranos_runtime::start_reads`] for the list.
//!
//! A read of the program waits for at most one piece. The data lives as long as the start.
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::start_reads::{Ahead, Answer, Lists, Reads, end_of_start};
use cranos_runtime::vfs_bridge::MAX_VFS_BULK_PAYLOAD_BYTES;

use crate::nvme::Work;
use crate::storage_bridge::{read_file_later, write_in_place};
use crate::sync::SpinMutex;

const MOST_IMAGES: usize = 32;

static LISTS: SpinMutex<Vec<(String, Lists)>> = SpinMutex::new(Vec::new());

fn keep(image: &str, lists: Lists) {
    let mut all = LISTS.lock();
    all.retain(|(name, _)| name != image);
    if all.len() >= MOST_IMAGES {
        all.remove(0);
    }
    all.push((String::from(image), lists));
}

fn ahead_from_known(image: &str, program: u64, len: u64) -> Option<Ahead> {
    let all = LISTS.lock();
    let (_, lists) = all.iter().find(|(name, _)| name == image)?;
    Some(
        lists
            .get(program)
            .map(|list| Ahead::new(list, len))
            .unwrap_or_default(),
    )
}

fn update_if_changed(image: &str, program: u64, seen: Reads) -> Option<String> {
    let mut all = LISTS.lock();
    if let Some(pos) = all.iter().position(|(name, _)| name == image) {
        if all[pos]
            .1
            .get(program)
            .is_some_and(|list| !seen.differs(list))
        {
            return None;
        }
        let mut entry = all.remove(pos);
        entry.1.put(program, seen);
        let text = entry.1.text();
        all.push(entry);
        Some(text)
    } else {
        let mut lists = Lists::default();
        lists.put(program, seen);
        let text = lists.text();
        if all.len() >= MOST_IMAGES {
            all.remove(0);
        }
        all.push((String::from(image), lists));
        Some(text)
    }
}

fn file_of(image: &str) -> String {
    let mut path = String::with_capacity(image.len() + 6);
    path.push_str(image);
    path.push_str(".reads");
    path
}

struct State {
    ahead: Ahead,
    piece: Option<Work<Result<Vec<u8>, &'static str>>>,
    seen: Option<Reads>,
    save: Option<Work<()>>,
}

/// The reads of one start.
pub struct StartReads {
    vol: String,
    image: String,
    program: u64,
    began: u64,
    recording: AtomicBool,
    active: AtomicBool,
    state: SpinMutex<State>,
}

impl StartReads {
    /// `image` is the path of the image in the storage service with `len` bytes. `program` tells the programs
    /// of one image apart.
    pub async fn begin(vol: &str, image: &str, len: u64, program: u64) -> Self {
        let ahead = match ahead_from_known(image, program, len) {
            Some(ahead) => ahead,
            None => {
                let file = read_file_later(
                    String::from(vol),
                    file_of(image),
                    0,
                    MAX_VFS_BULK_PAYLOAD_BYTES,
                )
                .await;
                let lists = file
                    .ok()
                    .and_then(|file| Lists::from_text(core::str::from_utf8(&file).ok()?))
                    .unwrap_or_default();
                let ahead = lists
                    .get(program)
                    .map(|list| Ahead::new(list, len))
                    .unwrap_or_default();
                keep(image, lists);
                ahead
            }
        };
        let start = Self {
            vol: String::from(vol),
            image: String::from(image),
            program,
            began: crate::cpu::now_nanos(),
            recording: AtomicBool::new(true),
            active: AtomicBool::new(true),
            state: SpinMutex::new(State {
                ahead,
                piece: None,
                seen: Some(Reads::default()),
                save: None,
            }),
        };
        start.advance(&mut start.state.lock());
        start
    }

    fn advance(&self, state: &mut State) -> bool {
        let mut came = false;
        loop {
            if let Some(piece) = &mut state.piece {
                let Some(data) = piece.poll() else {
                    return came;
                };
                state.piece = None;
                state.ahead.came(data.ok());
                came = true;
            }
            let Some((at, len)) = state.ahead.next() else {
                return came;
            };
            let read = read_file_later(self.vol.clone(), self.image.clone(), at, len);
            state.piece = Some(Work::new(read).without_wait());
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

    /// The data for a read of the program.
    pub fn read(&self, at: u64, len: usize) -> Answer {
        if !self.recording.load(Ordering::Acquire) {
            return Answer::None;
        }
        let mut state = self.state.lock();
        self.advance(&mut state);
        state.ahead.read(at, len)
    }

    /// One step of the desktop core. `picture` is the time of the first picture. Returns true after a piece.
    pub fn step(&self, picture: Option<u64>) -> bool {
        if !self.active.load(Ordering::Acquire) {
            return false;
        }
        let mut state = self.state.lock();
        if state
            .save
            .as_mut()
            .is_some_and(|save| save.poll().is_some())
        {
            state.save = None;
        }
        if state.seen.is_none() {
            if state.save.is_none() {
                self.active.store(false, Ordering::Release);
            }
            return false;
        }
        if crate::cpu::now_nanos() < end_of_start(self.began, picture) {
            return self.advance(&mut state);
        }
        let (reads, bytes) = state.ahead.given();
        state.ahead = Ahead::default();
        state.piece = None;
        let Some(seen) = state.seen.take() else {
            return false;
        };
        self.recording.store(false, Ordering::Release);
        crate::kprintln!(
            "[start] {reads} reads with {} KiB came from the memory. The start used {} KiB in {} parts of its image.",
            bytes >> 10,
            seen.bytes() >> 10,
            seen.parts().len(),
        );
        if !seen.is_empty()
            && let Some(text) = update_if_changed(&self.image, self.program, seen)
        {
            let (vol, file) = (self.vol.clone(), file_of(&self.image));
            state.save = Some(
                Work::new(async move {
                    // A list that only the memory has still helps until the power-off.
                    if let Err(why) = write_in_place(&vol, &file, &text).await {
                        crate::kprintln!("[start] the list of the parts is not on the disk: {why}");
                    }
                })
                .without_wait(),
            );
        } else if state.save.is_none() {
            self.active.store(false, Ordering::Release);
        }
        false
    }
}
