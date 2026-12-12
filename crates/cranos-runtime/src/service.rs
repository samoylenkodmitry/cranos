//! Service results share a status field. Inputs select operations only.
//! The loader supplies the identity from the exact image in memory.
use alloc::string::String;
use sha2::{Digest, Sha256};

pub const LENGTH: u64 = 0xffff;
pub const MAX_REQUESTS: usize = 4;
pub const OK: u64 = 0x4653_0001_0000_0000;
pub const MISSING: u64 = 0x4653_0002_0000_0000;
pub const DENIED: u64 = 0x4653_0003_0000_0000;
pub const INVALID: u64 = 0x4653_0004_0000_0000;
pub const FULL: u64 = 0x4653_0005_0000_0000;
pub const IO: u64 = 0x4653_0006_0000_0000;
pub const UNAVAILABLE: u64 = 0x4653_0007_0000_0000;
pub type Result<T> = core::result::Result<T, u64>;

pub(crate) fn hex<const N: usize>(s: &str) -> Option<[u8; N]> {
    if s.len() != N * 2 || !s.bytes().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    let mut result = [0; N];
    for (i, b) in result.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(result)
}

pub fn valid_filename(file: &str) -> bool {
    let Some(stem) = file.strip_suffix(".ELF") else {
        return false;
    };
    (1..=8).contains(&stem.len())
        && stem
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
}

pub(crate) struct Identity {
    pub(crate) file: String,
    hash: [u8; 32],
}
impl Identity {
    pub(crate) fn parse(file: &str, hash: &str) -> Option<Self> {
        if !valid_filename(file) {
            return None;
        }
        Some(Self {
            file: file.into(),
            hash: hex(hash)?,
        })
    }
    pub(crate) fn matches(&self, file: &str, executable: &[u8]) -> bool {
        self.file == file && Sha256::digest(executable)[..] == self.hash
    }
}
