//! A small, dedicated data volume for private application files. Each namespace
//! owns two complete snapshots. The operator provisions slots outside the OS.
use alloc::{
    boxed::Box,
    string::String,
    sync::{Arc, Weak},
    vec,
    vec::Vec,
};
use core::pin::Pin;
use core::sync::atomic::{AtomicBool, Ordering};
use core::task::{Context, Poll, Waker};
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
/// The desktop selects the name. The caller supplies no path, slot or payload.
pub const READ_SELECTED: u64 = 0x4352_4649_0003_0000;
/// A new desktop grant or a revocation prompts a fresh service request.
pub const SELECTION_CHANGED: u64 = 0x4352_4649_0004_0000;
/// Atomically deletes one named file from the caller's private namespace, reclaiming quota and slots.
pub const DELETE: u64 = 0x4352_4649_0005_0000;
/// A write that returns at once. `OK` says that CranOS has a copy of the data. The event [`SAVED`] brings the
/// result. Until then each other file request of the program gets `BUSY`.
pub const WRITE_LATER: u64 = 0x4352_4649_0006_0000;
/// The end of a [`WRITE_LATER`]. [`saved`] gives its result.
pub const SAVED: u64 = 0x4352_4649_0007_0000;
pub const EXISTS: u64 = 0x4653_0009_0000_0000;
pub const BUSY: u64 = 0x4653_0008_0000_0000;
pub use crate::service::{
    DENIED, FULL, INVALID, IO, LENGTH, MAX_REQUESTS, MISSING, OK, Result, UNAVAILABLE,
};

/// The result of a save, if `event` is its end.
pub fn saved(event: u64) -> Option<u64> {
    (event & !LENGTH == SAVED).then_some(OK >> 48 << 48 | (event & LENGTH) << 32)
}

/// A request owns its message. It returns the result and the message for the program.
pub type Request = Pin<Box<dyn Future<Output = Result<(u64, Vec<u8>)>> + Send>>;

/// The save of one program that goes on beside its other work.
#[derive(Default)]
pub enum Save {
    #[default]
    None,
    Runs(Request),
    /// The program does not know the result yet.
    Ended(u64),
}

impl Save {
    pub fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }

    pub fn has_ended(&self) -> bool {
        matches!(self, Self::Ended(_))
    }

    /// One turn of the desktop core. It never waits.
    pub fn step(&mut self) {
        if let Self::Runs(request) = self
            && let Poll::Ready(result) = request
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
        {
            *self = Self::Ended(result.map_or_else(|error| error, |_| OK));
        }
    }

    /// The event for the program, once after the end of the save.
    pub fn event(&mut self) -> Option<u64> {
        let Self::Ended(status) = *self else {
            return None;
        };
        *self = Self::None;
        Some(SAVED | status >> 32 & LENGTH)
    }
}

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

/// Writes the canonical 4 KiB `CRVOL001` volume header for `id` into `out`.
pub fn header_into(id: &[u8; 16], out: &mut [u8; PAGE]) {
    out[..8].copy_from_slice(b"CRVOL001");
    out[8..24].copy_from_slice(id);
    out[24..32].copy_from_slice(&(SIZE as u64).to_le_bytes());
    out[32..PAGE - 32].fill(0);
    let digest = Sha256::digest(&out[..PAGE - 32]);
    out[PAGE - 32..].copy_from_slice(&digest);
}

/// Verifies in place that `page` matches the exact `CRVOL001` volume header for `id` without allocation.
pub fn header_matches(page: &[u8], id: &[u8; 16]) -> bool {
    const ZERO_64: [u8; 64] = [0; 64];
    page.len() == PAGE
        && &page[..8] == b"CRVOL001"
        && &page[8..24] == id
        && page[24..32] == (SIZE as u64).to_le_bytes()
        && page[32..PAGE - 32]
            .as_chunks::<64>()
            .0
            .iter()
            .all(|chunk| *chunk == ZERO_64)
        && page[PAGE - 32..] == Sha256::digest(&page[..PAGE - 32])[..]
}

pub fn header(id: &[u8; 16]) -> Vec<u8> {
    let mut out = vec![0; PAGE];
    header_into(id, (&mut *out).try_into().expect("PAGE byte slice"));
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
            writing: Arc::new(AtomicBool::new(false)),
            owner,
        })
    }
}

#[derive(Clone)]
pub struct Namespace {
    owner: [u8; 12],
    volume: [u8; 16],
    slot: u8,
    writing: Arc<AtomicBool>,
}

struct Writer<'a>(&'a AtomicBool);
impl Drop for Writer<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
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

    fn remove(&mut self, key: &str) -> Result<usize> {
        let pos = self
            .entries
            .iter()
            .position(|e| e.name == key)
            .ok_or(MISSING)?;
        Ok(self.entries.remove(pos).bytes.len())
    }
}

impl Namespace {
    fn offset(&self, bank: u8) -> usize {
        PAGE + (self.slot as usize * 2 + bank as usize) * BANK
    }

    fn encode_into(&self, dir: &Directory, out: &mut [u8]) -> [u8; 32] {
        let data = &mut out[..BANK];
        data[..8].copy_from_slice(MAGIC);
        data[8..24].copy_from_slice(&self.volume);
        data[24] = self.slot;
        data[25..33].copy_from_slice(&dir.generation.to_le_bytes());
        data[33] = dir.entries.len() as u8;
        data[34..46].copy_from_slice(&self.owner);
        let mut pos = 46usize;
        for entry in &dir.entries {
            data[pos] = entry.name.len() as u8;
            data[pos + 1..pos + 5].copy_from_slice(&(entry.bytes.len() as u32).to_le_bytes());
            pos += 5;
            data[pos..pos + entry.name.len()].copy_from_slice(entry.name.as_bytes());
            pos += entry.name.len();
            data[pos..pos + entry.bytes.len()].copy_from_slice(&entry.bytes);
            pos += entry.bytes.len();
        }
        data[pos..BANK - 32].fill(0);
        let sum = Sha256::digest(&data[..BANK - 32]);
        data[BANK - 32..].copy_from_slice(&sum);
        Sha256::digest(&data[..]).into()
    }

    fn decode(&self, b: &[u8], bank: u8) -> Option<Directory> {
        let generation = u64::from_le_bytes(b[25..33].try_into().ok()?);
        let count = usize::from(b[33]);
        if generation == 0 || generation % 2 != bank as u64 || count > MAX_FILES {
            return None;
        }
        let mut entries = Vec::with_capacity(count);
        let mut used = 0usize;
        let mut rest = &b[46..BANK - 32];
        for _ in 0..count {
            let (meta, next) = rest.split_at_checked(5)?;
            let n = u32::from_le_bytes(meta[1..].try_into().ok()?) as usize;
            let (key, next) = next.split_at_checked(meta[0] as usize)?;
            let key = name(key).ok()?;
            if n > MAX_FILE
                || used.checked_add(n).is_none_or(|total| total > QUOTA)
                || entries.iter().any(|e: &File| e.name == key)
            {
                return None;
            }
            let (bytes, end) = next.split_at_checked(n)?;
            used += n;
            entries.push(File {
                name: key.into(),
                bytes: bytes.into(),
            });
            rest = end;
        }
        if rest.iter().any(|&x| x != 0) {
            return None;
        }
        Some(Directory {
            generation,
            entries,
        })
    }

    async fn load_with(&self, disk: &mut impl AsyncVolume, bytes: &mut [u8]) -> Result<Directory> {
        disk.read_pages(0, &mut bytes[..PAGE]).await?;
        if !header_matches(&bytes[..PAGE], &self.volume) {
            return Err(UNAVAILABLE);
        }
        let mut selected = Directory::default();
        let mut dirty = false;
        for bank in 0..2 {
            disk.read_pages(self.offset(bank), &mut bytes[..BANK])
                .await?;
            if bytes[..BANK].iter().all(|&b| b == 0) {
                continue;
            }
            dirty = true;
            if bytes[BANK - 32..BANK] != Sha256::digest(&bytes[..BANK - 32])[..] {
                continue;
            }
            if !bytes[..BANK].starts_with(MAGIC)
                || bytes[8..24] != self.volume
                || bytes[24] != self.slot
            {
                return Err(IO);
            }
            if bytes[34..46] != self.owner {
                return Err(DENIED);
            }
            let candidate = self.decode(&bytes[..BANK], bank).ok_or(IO)?;
            if candidate.generation > selected.generation {
                selected = candidate;
            }
        }
        if dirty && selected.generation == 0 {
            return Err(IO);
        }
        Ok(selected)
    }

    async fn load(&self, disk: &mut impl AsyncVolume) -> Result<Directory> {
        let mut bytes = vec![0; BANK];
        self.load_with(disk, &mut bytes).await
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
            || !(op == WRITE || op == READ || op == DELETE)
            || ((op == READ || op == DELETE) && len != 0)
        {
            return Err(INVALID);
        }
        let (raw, payload) = buf.split_at_mut(KEY);
        let n = raw.iter().position(|&b| b == 0).unwrap_or(KEY);
        if raw[n..].iter().any(|&c| c != 0) {
            return Err(INVALID);
        }
        let key = name(&raw[..n])?;
        let _writer = (op == WRITE || op == DELETE)
            .then(|| self.writer())
            .transpose()?;
        let mut scratch = vec![0; BANK];
        let mut dir = self.load_with(disk, &mut scratch).await?;
        if op == READ {
            let entry = dir.entries.iter().find(|e| e.name == key).ok_or(MISSING)?;
            let n = entry.bytes.len();
            payload[..n].copy_from_slice(&entry.bytes);
            return Ok(n);
        }
        if op == DELETE {
            let freed = dir.remove(key)?;
            self.commit_with(disk, dir, &mut scratch).await?;
            return Ok(freed);
        }
        dir.put(key, &payload[..len])?;
        self.commit_with(disk, dir, &mut scratch).await?;
        Ok(len)
    }

    fn writer(&self) -> Result<Writer<'_>> {
        self.writing
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .map_err(|_| BUSY)?;
        Ok(Writer(&self.writing))
    }

    async fn commit_with(
        &self,
        disk: &mut impl AsyncVolume,
        mut dir: Directory,
        bytes: &mut [u8],
    ) -> Result<()> {
        dir.generation = dir.generation.checked_add(1).ok_or(FULL)?;
        let offset = self.offset((dir.generation % 2) as u8);
        let written_digest = self.encode_into(&dir, bytes);
        disk.write_pages(offset, &bytes[..BANK]).await?;
        disk.read_pages(offset, &mut bytes[..BANK]).await?;
        if <[u8; 32]>::from(Sha256::digest(&bytes[..BANK])) != written_digest {
            return Err(IO);
        }
        Ok(())
    }

    async fn commit(&self, disk: &mut impl AsyncVolume, dir: Directory) -> Result<()> {
        let mut bytes = vec![0; BANK];
        self.commit_with(disk, dir, &mut bytes).await
    }

    pub fn volume_id(&self) -> [u8; 16] {
        self.volume
    }

    /// Bind the same installation and slot on a separate, provisioned volume.
    /// The trusted loader reads this ID from BACKUP.ID in the launch snapshot.
    pub fn backup(&self, raw: &[u8]) -> Option<Self> {
        let id = hex::<16>(core::str::from_utf8(raw).ok()?.trim())?;
        if id == self.volume || id == [0; 16] {
            return None;
        }
        Some(Self {
            volume: id,
            ..self.clone()
        })
    }

    pub async fn names(&self, disk: &mut impl AsyncVolume) -> Result<Vec<String>> {
        let entries = self.load(disk).await?.entries;
        let mut out = Vec::with_capacity(entries.len());
        for entry in entries {
            out.push(entry.name);
        }
        Ok(out)
    }

    /// The desktop can copy in either direction. Refuse replacement of a
    /// different document. A retry after uncertain completion is idempotent.
    pub async fn copy_new(
        &self,
        src: &mut impl AsyncVolume,
        key: &str,
        target: &Self,
        dst: &mut impl AsyncVolume,
    ) -> Result<usize> {
        if self.volume == target.volume || self.slot != target.slot || self.owner != target.owner {
            return Err(DENIED);
        }
        let _writer = target.writer()?;
        let data = self
            .load(src)
            .await?
            .entries
            .into_iter()
            .find(|e| e.name == key)
            .ok_or(MISSING)?
            .bytes;
        let mut directory = target.load(dst).await?;
        match directory.entries.iter().find(|e| e.name == key) {
            Some(e) if e.bytes != data => return Err(EXISTS),
            Some(_) => return Ok(data.len()),
            None => directory.put(key, &data)?,
        }
        target.commit(dst, directory).await?;
        // Reopen via the normal recovery path. A block comparison alone does
        // not prove the new bank wins on the next mount.
        let verified = target
            .load(dst)
            .await?
            .entries
            .into_iter()
            .find(|e| e.name == key)
            .ok_or(IO)?;
        if verified.bytes != data {
            return Err(IO);
        }
        Ok(data.len())
    }
}

/// Owned by the receiver's service set. Only the trusted desktop creates a
/// selection. Dropping either the source run or this grant cuts off requests.
pub struct Selection {
    owner: Weak<Namespace>,
    key: String,
    live: Arc<()>,
}

impl Selection {
    pub fn new(owner: &Arc<Namespace>, key: &str) -> Result<Self> {
        name(key.as_bytes())?;
        Ok(Self {
            owner: Arc::downgrade(owner),
            key: key.into(),
            live: Arc::new(()),
        })
    }

    pub fn from_owner(&self, owner: &Arc<Namespace>) -> bool {
        self.owner.ptr_eq(&Arc::downgrade(owner))
    }

    pub fn key(&self) -> &str {
        &self.key
    }

    pub fn request(&self) -> Result<SelectedRead> {
        let source = (*self.owner.upgrade().ok_or(DENIED)?).clone();
        Ok(SelectedRead {
            source,
            key: self.key.clone(),
            owner: self.owner.clone(),
            live: Arc::downgrade(&self.live),
        })
    }
}

/// No strong reference keeps the source process or the grant alive across I/O.
pub struct SelectedRead {
    source: Namespace,
    key: String,
    owner: Weak<Namespace>,
    live: Weak<()>,
}

impl SelectedRead {
    pub fn volume_id(&self) -> [u8; 16] {
        self.source.volume
    }

    pub async fn read(&self, disk: &mut impl AsyncVolume) -> Result<(u64, Vec<u8>)> {
        use core::task::Poll;
        let mut frame = vec![0; FRAME];
        frame[..self.key.len()].copy_from_slice(self.key.as_bytes());
        let size = {
            let mut io = core::pin::pin!(self.source.access_async(disk, READ, 0, &mut frame));
            core::future::poll_fn(|cx| {
                if self.live.strong_count() == 0 || self.owner.strong_count() == 0 {
                    return Poll::Ready(Err(DENIED));
                }
                io.as_mut().poll(cx)
            })
            .await?
        };
        Ok((OK | size as u64, frame))
    }
}
