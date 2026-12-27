//! A key that lies in the firmware of the computer and not on a drive.
//!
//! CranOS keeps the memory of a started Windows on a drive, and Windows can be signed in there. Without a
//! password of CranOS nobody types a key after a cold power on. So the loader reads one from a variable of the
//! firmware. A drive in another computer has no key. Another system on this computer cannot read the variable,
//! because the firmware shows it only before a system has started.
//!
//! The variable is written once. The loader never changes a variable that has other contents.

use crate::digest::sha256;
use core::sync::atomic::{Ordering, compiler_fence};

pub const NAME: &str = "CranosBoardKey";
/// The vendor number of the variables of CranOS, in the order of the fields of an EFI GUID.
pub const VENDOR: (u32, u16, u16, [u8; 8]) = (
    0x9d1f_7c52,
    0x3b0e,
    0x4a86,
    [0xb4, 0x6d, 0x51, 0x8e, 0x0a, 0xf3, 0xc7, 0x29],
);
/// The variable stays without power, and only a loader can read it.
pub const ATTRIBUTES: u32 = 0b11;
/// A person erased the saved memory. The file names the key that must go.
pub const RETIRE_FILE: &str = "BOARDKEY.OLD";

pub type Id = [u8; 16];
pub type Secret = [u8; 32];

const MAGIC: &[u8; 8] = b"CRANBRD1";
const RETIRE_MAGIC: &[u8; 8] = b"CRANBRDX";
/// The mark, the number, the key and the start of their checksum.
pub const LEN: usize = 8 + 16 + 32 + 8;
/// A buffer of this length also shows a variable that is too long.
pub const BUFFER: usize = LEN + 1;

/// Overwrites a secret. The compiler cannot remove these writes.
pub fn wipe(bytes: &mut [u8]) {
    for byte in bytes {
        // SAFETY: the reference is valid for one write.
        unsafe { core::ptr::write_volatile(byte, 0) };
    }
    compiler_fence(Ordering::SeqCst);
}

/// The key on its way from the loader to the kernel. It has no `Debug` and no copy.
#[repr(C)]
pub struct BoardKey {
    mark: u64,
    id: Id,
    key: Secret,
}

impl BoardKey {
    const MARK: u64 = u64::from_le_bytes(*b"CRANBRDK");
    pub const NONE: Self = Self {
        mark: 0,
        id: [0; 16],
        key: [0; 32],
    };

    /// Moves the key and overwrites its old place. `None`: the computer has no key.
    pub fn take(&mut self) -> Option<(Id, Secret)> {
        let found = (self.mark == Self::MARK).then_some((self.id, self.key));
        self.mark = 0;
        wipe(&mut self.key);
        found
    }

    /// Moves the key into the memory that the kernel reads.
    pub fn move_to(mut self, place: &mut Self) {
        *place = Self::NONE;
        if let Some((id, mut key)) = self.take() {
            (place.id, place.key, place.mark) = (id, key, Self::MARK);
            wipe(&mut key);
        }
    }

    /// Places a live key into `self` for warm kernel handoff and wipes `secret`.
    pub fn place(&mut self, id: Id, secret: &mut Secret) {
        *self = Self::NONE;
        (self.id, self.key, self.mark) = (id, *secret, Self::MARK);
        wipe(secret);
    }
}

/// The answer of the firmware.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Found {
    Nothing,
    /// The length in the buffer and the attributes.
    Variable(usize, u32),
    /// The firmware does not answer, or the variable is longer than the buffer.
    Unknown,
}

/// One variable of the firmware.
pub trait Variable {
    fn read(&mut self, out: &mut [u8; BUFFER]) -> Found;
    /// Returns false when the firmware refuses the write.
    fn write(&mut self, data: &[u8; LEN]) -> bool;
}

fn encode(id: &Id, key: &Secret) -> [u8; LEN] {
    let mut data = [0; LEN];
    data[..8].copy_from_slice(MAGIC);
    data[8..24].copy_from_slice(id);
    data[24..56].copy_from_slice(key);
    let sum = sha256(&data[..56]);
    data[56..].copy_from_slice(&sum[..8]);
    data
}

fn is_good(data: &[u8; BUFFER]) -> bool {
    data.starts_with(MAGIC) && data[56..LEN] == sha256(&data[..56])[..8]
}

/// The contents of [`RETIRE_FILE`].
pub type Retired = [u8; 24];

/// The file that asks the loader for another key instead of the key with this number.
pub fn retire(id: &Id) -> Retired {
    let mut file = [0; 24];
    file[..8].copy_from_slice(RETIRE_MAGIC);
    file[8..].copy_from_slice(id);
    file
}

/// Gives the key of this computer. The first call makes it. `retired` has the files of
/// [`retire`] from all drives.
/// `random` gives good random bytes or nothing. Without a sure key the answer is [`BoardKey::NONE`].
pub fn obtain(
    variable: &mut impl Variable,
    retired: &[Retired],
    random: impl FnOnce() -> Option<([u8; 32], [u8; 32])>,
) -> BoardKey {
    let mut data = [0; BUFFER];
    let mut out = BoardKey::NONE;
    let is_ours =
        |found, data: &[u8; BUFFER]| found == Found::Variable(LEN, ATTRIBUTES) && is_good(data);
    let mut ready = match variable.read(&mut data) {
        Found::Nothing => false,
        found if !is_ours(found, &data) => return out,
        // The loader reads this file in each start. The new key has another number, so it stays.
        _ => retired
            .iter()
            .all(|file| file[..8] != *RETIRE_MAGIC || file[8..] != data[8..24]),
    };
    if !ready {
        wipe(&mut data);
        let Some((number, mut key)) = random() else {
            return out;
        };
        let id = core::array::from_fn(|index| number[index]);
        let mut wanted = encode(&id, &key);
        wipe(&mut key);
        // Only the variable itself shows that the firmware keeps it.
        ready = variable.write(&wanted)
            && is_ours(variable.read(&mut data), &data)
            && data[..LEN] == wanted;
        wipe(&mut wanted);
    }
    if ready {
        out.mark = BoardKey::MARK;
        out.id.copy_from_slice(&data[8..24]);
        out.key.copy_from_slice(&data[24..56]);
    }
    wipe(&mut data);
    out
}

fn all_differ(words: &[u64]) -> bool {
    words
        .iter()
        .enumerate()
        .all(|(at, word)| *word != 0 && *word != u64::MAX && !words[..at].contains(word))
}

/// Mixes the random numbers of the processor and of the firmware with the times of waits. Some processors
/// give the same number again and again after a sleep. So one of the two sources must be good, and the times
/// must differ.
pub fn mix(
    processor: Option<[u64; 8]>,
    firmware: Option<&[u8; 64]>,
    times: &[u64; 32],
) -> Option<([u8; 32], [u8; 32])> {
    let firmware = firmware.map(|bytes| {
        let words = bytes.as_chunks::<8>().0;
        core::array::from_fn::<u64, 8, _>(|at| u64::from_le_bytes(words[at]))
    });
    let sources = [processor, firmware];
    let mut any_source = false;
    for words in sources.iter().flatten() {
        any_source = true;
        if !all_differ(words) {
            return None;
        }
    }
    if !any_source {
        return None;
    }
    let first_wait = times[1].wrapping_sub(times[0]);
    let waits_vary = (1..31).any(|at| times[at + 1].wrapping_sub(times[at]) != first_wait);
    if !waits_vary {
        return None;
    }
    let mut all = [0u8; 8 * (1 + 8 + 8 + 32)];
    let words = sources
        .iter()
        .map(|words| words.unwrap_or_default())
        .flat_map(|words| words.into_iter());
    for (place, word) in all[8..]
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip(words.chain(times.iter().copied()))
    {
        *place = word.to_le_bytes();
    }
    all[0] = 1;
    let first = sha256(&all);
    all[0] = 2;
    let second = sha256(&all);
    wipe(&mut all);
    Some((first, second))
}
