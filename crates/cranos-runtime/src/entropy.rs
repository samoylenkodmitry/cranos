//! Random bytes for keys, salts, guests and connections.
//!
//! One source can fail. The random instruction of some processors gives the same number again and again
//! after a sleep. So the pool mixes the numbers of the processor and of the firmware with the times of
//! events. A key that stays on a disk needs a source that shows no fault.

use sha2::{Digest, Sha256};

/// New numbers of the processor for one request.
pub type Words = [u64; 8];

pub const REPEATS: &str = "The random numbers of this processor repeat themselves.";
pub const NO_SOURCE: &str = "This computer has no source of random numbers.";

pub struct Pool {
    state: [u8; 32],
    /// The last number of the processor.
    last: Option<u64>,
    /// The firmware gave good bytes at the start.
    firmware: bool,
}

/// Two equal numbers of 64 bits come by chance once in many billion years.
fn all_differ(words: impl Iterator<Item = u64> + Clone) -> bool {
    let mut rest = words.clone();
    words.into_iter().all(|word| {
        rest.next();
        word != 0 && word != u64::MAX && rest.clone().all(|other| other != word)
    })
}

impl Pool {
    pub const fn new() -> Self {
        Self {
            state: [0; 32],
            last: None,
            firmware: false,
        }
    }

    fn hash(&self, purpose: u8, bytes: &[u8]) -> [u8; 32] {
        Sha256::new()
            .chain_update(self.state)
            .chain_update([purpose])
            .chain_update(bytes)
            .finalize()
            .into()
    }

    /// A bad source takes no quality from the pool.
    pub fn mix(&mut self, bytes: &[u8]) {
        self.state = self.hash(0, bytes);
    }

    /// Takes the bytes that the firmware gave at the start.
    pub fn add_firmware(&mut self, bytes: &[u8]) {
        let words = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&word| u64::from_le_bytes(word));
        self.firmware |= bytes.len() >= 32 && all_differ(words);
        self.mix(bytes);
    }

    /// Fills `out`. `words` has new numbers of the processor when it has the instruction. `times` has clocks.
    /// The error means: good enough for a network, but not for a key that stays on a disk.
    pub fn draw(
        &mut self,
        words: Option<&Words>,
        times: &[u64],
        out: &mut [u8],
    ) -> Result<(), &'static str> {
        let quality = match words {
            Some(words) if all_differ(self.last.into_iter().chain(words.iter().copied())) => Ok(()),
            Some(_) => Err(REPEATS),
            None if self.firmware => Ok(()),
            None => Err(NO_SOURCE),
        };
        self.last = words.map(|words| words[7]).or(self.last);
        words
            .into_iter()
            .flatten()
            .chain(times)
            .for_each(|word| self.mix(&word.to_le_bytes()));
        for (number, part) in out.chunks_mut(32).enumerate() {
            part.copy_from_slice(&self.hash(1, &(number as u64).to_le_bytes())[..part.len()]);
        }
        // A person who reads the memory later cannot compute the earlier bytes.
        self.state = self.hash(2, &[]);
        quality
    }
}

impl Default for Pool {
    fn default() -> Self {
        Self::new()
    }
}
