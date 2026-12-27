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

use cranos_runtime::start_reads::{Ahead, Answer, Lists, Reads};
use cranos_runtime::vfs_bridge::MAX_VFS_BULK_PAYLOAD_BYTES;

use crate::nvme::Work;
use crate::storage_bridge::{read_file_later, write_text};
use crate::sync::SpinMutex;

/// A program reads more files right after its first picture. The list holds them too.
const AFTER_PICTURE_NS: u64 = 1_000_000_000;
/// The lists of so many images stay in memory.
const MOST_IMAGES: usize = 32;

/// The lists of the images since the power-on. The last used one is the last one.
static LISTS: SpinMutex<Vec<(String, Lists)>> = SpinMutex::new(Vec::new());

fn keep(image: &str, lists: Lists) {
    let mut all = LISTS.lock();
    all.retain(|(name, _)| name != image);
    if all.len() >= MOST_IMAGES {
        all.remove(0);
    }
    all.push((String::from(image), lists));
}

fn known(image: &str) -> Option<Lists> {
    LISTS.lock().iter().find(|(name, _)| name == image).map(|(_, lists)| lists.clone())
}

/// The file with the lists of an image lies beside it.
fn file_of(image: &str) -> String {
    let mut path = String::with_capacity(image.len() + 6);
    path.push_str(image);
    path.push_str(".reads");
    path
}

struct State {
    ahead: Ahead,
    /// The piece on its way.
    piece: Option<Work<Result<Vec<u8>, &'static str>>>,
    /// The parts of this start. `None`: the start is over.
    seen: Option<Reads>,
    save: Option<Work<()>>,
}

/// The reads of one start.
pub struct StartReads {
    vol: String,
    image: String,
    program: u64,
    state: SpinMutex<State>,
}

impl StartReads {
    /// `image` is the path of the image in the storage service with `len` bytes. `program` tells the programs
    /// of one image apart.
    pub async fn begin(vol: &str, image: &str, len: u64, program: u64) -> Self {
        let lists = match known(image) {
            Some(lists) => lists,
            None => {
                let file = read_file_later(String::from(vol), file_of(image), 0, MAX_VFS_BULK_PAYLOAD_BYTES).await;
                let lists = file.ok().and_then(|file| Lists::from_text(core::str::from_utf8(&file).ok()?));
                let lists = lists.unwrap_or_default();
                keep(image, lists.clone());
                lists
            }
        };
        let ahead = lists.get(program).map(|list| Ahead::new(list, len)).unwrap_or_default();
        let start = Self {
            vol: String::from(vol),
            image: String::from(image),
            program,
            state: SpinMutex::new(State { ahead, piece: None, seen: Some(Reads::default()), save: None }),
        };
        start.advance(&mut start.state.lock());
        start
    }

    /// Takes the piece that came and asks for the next one. Returns true after a piece.
    fn advance(&self, state: &mut State) -> bool {
        let mut came = false;
        loop {
            if let Some(piece) = &mut state.piece {
                let Some(data) = piece.poll() else { return came };
                state.piece = None;
                state.ahead.came(data.ok());
                came = true;
            }
            let Some((at, len)) = state.ahead.next() else { return came };
            let read = read_file_later(self.vol.clone(), self.image.clone(), at, len);
            state.piece = Some(Work::new(read).without_wait());
        }
    }

    /// The program asks for these bytes for the first time.
    pub fn note(&self, at: u64, len: usize) {
        if let Some(seen) = &mut self.state.lock().seen {
            seen.add(at, len);
        }
    }

    /// The data for a read of the program.
    pub fn read(&self, at: u64, len: usize) -> Answer {
        let mut state = self.state.lock();
        self.advance(&mut state);
        state.ahead.read(at, len)
    }

    /// One step of the desktop core. `picture` is the time of the first picture. Returns true after a piece.
    pub fn step(&self, picture: Option<u64>) -> bool {
        let mut state = self.state.lock();
        if state.save.as_mut().is_some_and(|save| save.poll().is_some()) {
            state.save = None;
        }
        if state.seen.is_none() {
            return false;
        }
        if picture.is_none_or(|at| crate::cpu::now_nanos() < at.saturating_add(AFTER_PICTURE_NS)) {
            return self.advance(&mut state);
        }
        let (reads, bytes) = state.ahead.given();
        state.ahead = Ahead::default();
        state.piece = None;
        let Some(seen) = state.seen.take() else { return false };
        crate::kprintln!(
            "[start] {reads} reads with {} KiB came from the memory. The start used {} KiB in {} parts of its image.",
            bytes >> 10,
            seen.bytes() >> 10,
            seen.parts().len(),
        );
        let mut lists = known(&self.image).unwrap_or_default();
        if !seen.is_empty() && lists.get(self.program).is_none_or(|list| seen.differs(list)) {
            lists.put(self.program, seen);
            let text = lists.text();
            keep(&self.image, lists);
            let file = file_of(&self.image);
            state.save = Some(
                Work::new(async move {
                    // A list that only the memory has still helps until the power-off.
                    if let Err(why) = write_text(file, text).await {
                        crate::kprintln!("[start] the list of the parts is not on the disk: {why}");
                    }
                })
                .without_wait(),
            );
        }
        false
    }
}
