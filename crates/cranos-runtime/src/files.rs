//! A small, dedicated data volume for private application files. Each namespace
//! owns two complete snapshots. The operator provisions slots outside the OS.
use alloc::{string::String, vec, vec::Vec};
use sha2::{Digest, Sha256};

pub const SLOTS: u8 = 16;
pub const PAGE: usize = 4096;
pub const BANK: usize = 17 * PAGE;
pub const SIZE: usize = PAGE + SLOTS as usize * 2 * BANK;
pub const MAX_FILE: usize = 16 * 1024;
pub const QUOTA: usize = 64 * 1024;
pub const MAX_FILES: usize = 8;
pub const KEY: usize = 32;
pub const FRAME: usize = KEY + MAX_FILE;
const MAGIC: &[u8; 8] = b"CRDIR001";
pub const READ: u64 = 0x4352_4649_0001_0000;
pub const WRITE: u64 = 0x4352_4649_0002_0000;
pub use crate::service::{
    DENIED, FULL, INVALID, IO, LENGTH, MAX_REQUESTS, MISSING, OK, Result, UNAVAILABLE,
};

pub trait Volume {
    fn read(&mut self, offset: usize, out: &mut [u8]) -> Result<()>;
    /// A successful return includes a completed flush.
    fn write(&mut self, offset: usize, data: &[u8]) -> Result<()>;
}

/// Each transfer owns the borrowed bytes until its future completes. A
/// cancelled future must leave no DMA mapping into the caller's memory.
pub trait AsyncVolume {
    fn read_pages(
        &mut self,
        offset: usize,
        out: &mut [u8],
    ) -> impl Future<Output = Result<()>> + Send;
    fn write_pages(
        &mut self,
        offset: usize,
        data: &[u8],
    ) -> impl Future<Output = Result<()>> + Send;
}

struct Immediate<'a, V>(&'a mut V);
impl<V: Volume> AsyncVolume for Immediate<'_, V> {
    fn read_pages(
        &mut self,
        offset: usize,
        out: &mut [u8],
    ) -> impl Future<Output = Result<()>> + Send {
        core::future::ready(self.0.read(offset, out))
    }

    fn write_pages(
        &mut self,
        offset: usize,
        data: &[u8],
    ) -> impl Future<Output = Result<()>> + Send {
        core::future::ready(self.0.write(offset, data))
    }
}

pub fn header(id: &[u8; 16]) -> Vec<u8> {
    let mut out = vec![0; PAGE];
    out[..8].copy_from_slice(b"CRVOL001");
    out[8..24].copy_from_slice(id);
    out[24..32].copy_from_slice(&(SIZE as u64).to_le_bytes());
    let digest = Sha256::digest(&out[..PAGE - 32]);
    out[PAGE - 32..].copy_from_slice(&digest);
    out
}

pub use crate::service::valid_filename;
use crate::service::{Identity, hex};
struct Grant {
    slot: u8,
    identity: Identity,
}
pub struct Config {
    pub volume: [u8; 16],
    grants: Vec<Grant>,
}

impl Config {
    pub fn parse(text: &str) -> Option<Self> {
        if text.len() > 4096 {
            return None;
        }
        let mut lines = text.lines();
        let volume = hex(lines.next()?)?;
        if volume == [0; 16] {
            return None;
        }
        let mut grants = Vec::<Grant>::new();
        for line in lines {
            let mut cols = line.split_ascii_whitespace();
            let slot = cols.next()?.parse::<u8>().ok()?;
            let file = cols.next()?;
            let identity = Identity::parse(file, cols.next()?)?;
            if cols.next().is_some()
                || slot >= SLOTS
                || grants
                    .iter()
                    .any(|g| g.slot == slot || g.identity.file == file)
            {
                return None;
            }
            grants.push(Grant { slot, identity });
        }
        Some(Self { volume, grants })
    }

    /// Only the loader supplies file and executable. A process has no slot
    /// selector in its request or response.
    pub fn open(&self, file: &str, executable: &[u8]) -> Option<Namespace> {
        let grant = self.grants.iter().find(|g| g.identity.file == file)?;
        if !grant.identity.matches(file, executable) {
            return None;
        }
        let mut owner = [0u8; 12];
        owner[..file.len()].copy_from_slice(file.as_bytes());
        Some(Namespace {
            volume: self.volume,
            slot: grant.slot,
            owner,
        })
    }
}

#[derive(Clone)]
pub struct Namespace {
    owner: [u8; 12],
    volume: [u8; 16],
    slot: u8,
}

struct File {
    name: String,
    bytes: Vec<u8>,
}

#[derive(Default)]
struct Directory {
    generation: u64,
    entries: Vec<File>,
}

fn name(raw: &[u8]) -> Result<&str> {
    if raw.len() > KEY
        || raw.is_empty()
        || raw[0] == b'.'
        || !raw
            .iter()
            .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(c))
    {
        return Err(INVALID);
    }
    core::str::from_utf8(raw).map_err(|_| INVALID)
}

impl Directory {
    fn put(&mut self, key: &str, data: &[u8]) -> Result<()> {
        let used: usize = self
            .entries
            .iter()
            .filter(|e| e.name != key)
            .map(|e| e.bytes.len())
            .sum();
        if data.len() > MAX_FILE || used + data.len() > QUOTA {
            return Err(FULL);
        }
        if let Some(e) = self.entries.iter_mut().find(|e| e.name == key) {
            e.bytes = data.into();
        } else {
            if self.entries.len() == MAX_FILES {
                return Err(FULL);
            }
            self.entries.push(File {
                name: key.into(),
                bytes: data.into(),
            });
        }
        Ok(())
    }
}

impl Namespace {
    fn offset(&self, bank: u8) -> usize {
        PAGE + (self.slot as usize * 2 + bank as usize) * BANK
    }

    fn encode(&self, dir: &Directory) -> Vec<u8> {
        let mut data = Vec::with_capacity(BANK);
        data.extend(MAGIC);
        data.extend(self.volume);
        data.push(self.slot);
        data.extend(dir.generation.to_le_bytes());
        data.push(dir.entries.len() as u8);
        data.extend(self.owner);
        for entry in &dir.entries {
            data.push(entry.name.len() as u8);
            data.extend((entry.bytes.len() as u32).to_le_bytes());
            data.extend(entry.name.as_bytes());
            data.extend(&entry.bytes);
        }
        data.resize(BANK - 32, 0);
        data.extend(Sha256::digest(&data));
        data
    }
    fn decode(&self, b: &[u8], bank: u8) -> Option<Directory> {
        let generation = u64::from_le_bytes(b[25..33].try_into().ok()?);
        if generation == 0 || generation % 2 != bank as u64 || b[33] as usize > MAX_FILES {
            return None;
        }
        let mut dir = Directory {
            generation,
            entries: Vec::new(),
        };
        let mut rest = &b[46..BANK - 32];
        for _ in 0..b[33] {
            let (meta, next) = rest.split_at_checked(5)?;
            let n = u32::from_le_bytes(meta[1..].try_into().ok()?) as usize;
            let (key, next) = next.split_at_checked(meta[0] as usize)?;
            let key = name(key).ok()?;
            if dir.entries.iter().any(|e| e.name == key) {
                return None;
            }
            let (bytes, end) = next.split_at_checked(n)?;
            dir.put(key, bytes).ok()?;
            rest = end;
        }
        if rest.iter().any(|&x| x != 0) {
            return None;
        }
        Some(dir)
    }

    async fn load(&self, disk: &mut impl AsyncVolume) -> Result<Directory> {
        let mut bytes = vec![0; BANK];
        disk.read_pages(0, &mut bytes[..PAGE]).await?;
        if bytes[..PAGE] != header(&self.volume) {
            return Err(UNAVAILABLE);
        }
        let mut selected = Directory::default();
        let mut dirty = false;
        for bank in 0..2 {
            disk.read_pages(self.offset(bank), &mut bytes).await?;
            if bytes.iter().all(|&b| b == 0) {
                continue;
            }
            dirty = true;
            if bytes[BANK - 32..] != Sha256::digest(&bytes[..BANK - 32])[..] {
                continue;
            }
            if !bytes.starts_with(MAGIC) || bytes[8..24] != self.volume || bytes[24] != self.slot {
                return Err(IO);
            }
            if bytes[34..46] != self.owner {
                return Err(DENIED);
            }
            let candidate = self.decode(&bytes, bank).ok_or(IO)?;
            if candidate.generation > selected.generation {
                selected = candidate;
            }
        }
        if dirty && selected.generation == 0 {
            return Err(IO);
        }
        Ok(selected)
    }

    pub fn access(
        &self,
        disk: &mut impl Volume,
        op: u64,
        len: usize,
        buf: &mut [u8],
    ) -> Result<usize> {
        use core::task::{Context, Poll, Waker};
        let mut immediate = Immediate(disk);
        let mut request = core::pin::pin!(self.access_async(&mut immediate, op, len, buf));
        match request
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
        {
            Poll::Ready(result) => result,
            Poll::Pending => unreachable!("a synchronous volume cannot suspend"),
        }
    }

    pub async fn access_async(
        &self,
        disk: &mut impl AsyncVolume,
        op: u64,
        len: usize,
        buf: &mut [u8],
    ) -> Result<usize> {
        if buf.len() < FRAME
            || len > MAX_FILE
            || !(op == WRITE || op == READ)
            || (op == READ && len != 0)
        {
            return Err(INVALID);
        }
        let (raw, payload) = buf.split_at_mut(KEY);
        let n = raw.iter().position(|&b| b == 0).unwrap_or(KEY);
        if raw[n..].iter().any(|&c| c != 0) {
            return Err(INVALID);
        }
        let key = name(&raw[..n])?;
        let mut dir = self.load(disk).await?;
        if op == READ {
            let entry = dir.entries.iter().find(|e| e.name == key).ok_or(MISSING)?;
            let n = entry.bytes.len();
            payload[..n].copy_from_slice(&entry.bytes);
            return Ok(n);
        }
        dir.put(key, &payload[..len])?;
        dir.generation = dir.generation.checked_add(1).ok_or(FULL)?;
        let offset = self.offset((dir.generation % 2) as u8);
        let bytes = self.encode(&dir);
        disk.write_pages(offset, &bytes).await?;
        let mut verify = vec![0; BANK];
        disk.read_pages(offset, &mut verify).await?;
        if verify != bytes {
            return Err(IO);
        }
        Ok(len)
    }
}
