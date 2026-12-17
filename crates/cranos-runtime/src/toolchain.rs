//! Immutable, page-aligned toolchain volumes. The caller pins the digest of the
//! whole manifest, which fixes every file name, byte count and digest in order.
//! The same reader serves the host extractor and the CranOS NVMe driver.
use crate::worker::{WORKER_ABI_VERSION, WORKER_IMAGE_LIMIT, Workspace};
use alloc::{format, string::String, vec, vec::Vec};
use core::future::Future;
use sha2::{Digest, Sha256};

pub const PAGE: usize = 4096;
pub const CHUNK: usize = 128 * 1024;
pub const TARGET: &str = "x86_64-unknown-cranos";
const SPEC: &[u8] = include_bytes!("../../../x86_64-unknown-cranos.json");
const MAGIC: &[u8; 8] = b"CRANBLD1";
const INDEX_LIMIT: usize = 128 * 1024;
type Result<T> = core::result::Result<T, &'static str>;
pub type Id = [u8; 32];

pub fn digest(text: &str) -> Result<Id> {
    if text.len() != 64 || !text.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err("invalid SHA-256");
    }
    let mut out = [0; 32];
    for (b, pair) in out.iter_mut().zip(text.as_bytes().chunks_exact(2)) {
        *b = u8::from_str_radix(core::str::from_utf8(pair).unwrap(), 16).unwrap();
    }
    Ok(out)
}

pub trait Source {
    fn size(&self) -> usize;
    fn read(&mut self, at: usize, data: &mut [u8]) -> impl Future<Output = Result<()>> + Send;
}

#[derive(Debug)]
pub struct Entry {
    pub path: String,
    pub size: usize,
    pub hash: Id,
    offset: usize,
}

#[derive(Debug)]
pub struct Catalog {
    pub release: String,
    pub commit: String,
    pub files: Vec<Entry>,
}

fn align(n: usize) -> Result<usize> {
    n.checked_next_multiple_of(PAGE)
        .ok_or("volume size overflow")
}

fn safe_name(path: &str) -> bool {
    !path.is_empty()
        && path.len() <= 240
        && path.split('/').all(|part| {
            !part.is_empty()
                && !part.starts_with('.')
                && part
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || b"_.-".contains(&c))
        })
}

impl Catalog {
    pub fn find(&self, path: &str) -> Option<&Entry> {
        self.files
            .binary_search_by_key(&path, |e| e.path.as_str())
            .ok()
            .map(|i| &self.files[i])
    }

    fn parse(bytes: &[u8], total: usize) -> Result<Self> {
        let text = core::str::from_utf8(bytes).map_err(|_| "invalid manifest text")?;
        let mut lines = text.lines();
        let release = lines
            .next()
            .and_then(|l| l.strip_prefix("rustc="))
            .ok_or("missing rustc release")?;
        let commit = lines
            .next()
            .and_then(|l| l.strip_prefix("commit="))
            .ok_or("missing rustc commit")?;
        if !safe_name(release)
            || release.contains('/')
            || commit.len() != 40
            || !commit.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Err("invalid compiler identity");
        }
        if lines.next() != Some(&format!("target={TARGET}"))
            || lines.next() != Some(&format!("abi={WORKER_ABI_VERSION:016x}"))
        {
            return Err("incompatible target or worker ABI");
        }
        let mut files: Vec<Entry> = Vec::new();
        let mut offset = PAGE + align(bytes.len())?;
        for row in lines {
            let mut fields = row.splitn(3, ' ');
            let hash = digest(fields.next().unwrap_or_default())?;
            let size = fields
                .next()
                .and_then(|n| n.parse::<usize>().ok())
                .filter(|&s| s != 0)
                .ok_or("invalid file size")?;
            let path = fields.next().ok_or("missing file path")?;
            if files.len() >= 1024
                || !safe_name(path)
                || files.last().is_some_and(|last| last.path.as_str() >= path)
            {
                return Err("invalid or unordered manifest path");
            }
            files.push(Entry {
                path: path.into(),
                size,
                hash,
                offset,
            });
            offset = offset
                .checked_add(align(size)?)
                .ok_or("file offset overflow")?;
        }
        if total != offset {
            return Err("build volume length mismatch");
        }
        let catalog = Catalog {
            release: release.into(),
            commit: commit.into(),
            files,
        };
        let spec_name = format!("{TARGET}.json");
        let target = catalog.find(&spec_name).ok_or("missing target")?;
        if target.hash != Id::from(Sha256::digest(SPEC)) || target.size != SPEC.len() {
            return Err("target specification mismatch");
        }
        for (name, expected) in [
            (
                "link/app.ld",
                include_bytes!("../../cranos-user/app.ld").as_slice(),
            ),
            (
                "link/sandbox.ld",
                include_bytes!("../../../scripts/sandbox.ld").as_slice(),
            ),
        ] {
            if catalog.find(name).is_none_or(|e| {
                e.hash != Id::from(Sha256::digest(expected)) || e.size != expected.len()
            }) {
                return Err("linker script mismatch");
            }
        }
        // Only the v1 layout is extractable. Each Rust archive has a
        // separate metadata file from the same cargo build.
        let libs = format!("lib/rustlib/{TARGET}/lib/lib");
        for entry in &catalog.files {
            let path = entry.path.as_str();
            if matches!(
                path,
                "link/app.ld" | "link/sandbox.ld" | "bin/ld" | "bin/rustc"
            ) || path == spec_name
                || path
                    .strip_prefix("link/")
                    .is_some_and(|name| !name.contains('/') && name.ends_with(".o"))
            {
                continue;
            }
            let name = path
                .strip_prefix(&libs)
                .ok_or("unexpected toolchain input")?;
            let (stem, ext) = name.rsplit_once('.').ok_or("invalid library name")?;
            let (lib, disambiguator) = stem.rsplit_once('-').ok_or("invalid library name")?;
            if lib.is_empty()
                || !lib.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                || disambiguator.is_empty()
                || !disambiguator.bytes().all(|b| b.is_ascii_hexdigit())
            {
                return Err("invalid library name");
            }
            let other = match ext {
                "rmeta" => "rlib",
                "rlib" => "rmeta",
                _ => return Err("invalid library extension"),
            };
            if catalog.find(&format!("{libs}{stem}.{other}")).is_none() {
                return Err("incomplete library pair");
            }
        }
        for name in [
            "core",
            "alloc",
            "std",
            "compiler_builtins",
            "panic_abort",
            "cranos_hosted",
        ] {
            let prefix = format!("lib/rustlib/{TARGET}/lib/lib{name}-");
            if catalog
                .files
                .iter()
                .filter(|f| f.path.starts_with(&prefix) && f.path.ends_with(".rlib"))
                .count()
                != 1
            {
                return Err("missing or ambiguous sysroot library");
            }
        }
        Ok(catalog)
    }

    /// Consume the workspace so a failure or cancellation drops all partial
    /// inputs. Only selected files reach the process or its children.
    pub async fn grant(
        &self,
        source: &mut impl Source,
        workspace: Workspace,
        paths: &[String],
    ) -> Result<Workspace> {
        self.grant_with_executable(source, workspace, paths, None)
            .await
            .map(|(ws, _)| ws)
    }

    /// Grants selected inputs into `workspace`, while optionally loading one
    /// explicitly-selected executable (`bin/rustc` or `bin/ld`) directly into a
    /// caller-owned buffer bounded by `WORKER_IMAGE_LIMIT` so large tools do not
    /// consume workspace quota or stay pinned after ELF loading.
    pub async fn grant_with_executable(
        &self,
        source: &mut impl Source,
        mut workspace: Workspace,
        paths: &[String],
        executable: Option<&str>,
    ) -> Result<(Workspace, Option<Vec<u8>>)> {
        if paths.is_empty() || paths.len() > self.files.len() {
            return Err("invalid toolchain selection");
        }
        let mut remaining = workspace.remaining_bytes();
        let mut selected = alloc::collections::BTreeSet::new();
        let mut exec_entry: Option<&Entry> = None;
        for name in paths {
            let file = self.find(name).ok_or("unknown toolchain input")?;
            if !selected.insert(name.as_str()) {
                return Err("duplicate toolchain input");
            }
            if executable == Some(name.as_str()) {
                if file.size > WORKER_IMAGE_LIMIT {
                    return Err("toolchain executable exceeds worker image limit");
                }
                exec_entry = Some(file);
                continue;
            }
            if workspace.get(name).is_some() {
                return Err("duplicate toolchain input");
            }
            remaining = remaining
                .checked_sub(file.size)
                .ok_or("toolchain inputs exceed workspace quota")?;
        }
        if executable.is_some() && exec_entry.is_none() {
            return Err("missing toolchain executable grant");
        }
        let exec_bytes = match exec_entry {
            Some(file) => Some(file.load(source, WORKER_IMAGE_LIMIT).await?),
            None => None,
        };
        for name in selected {
            if executable == Some(name) {
                continue;
            }
            let file = self.find(name).unwrap();
            let data = file.load(source, workspace.remaining_bytes()).await?;
            workspace
                .insert_input(name, data)
                .map_err(|_| "toolchain input grant failed")?;
        }
        Ok((workspace, exec_bytes))
    }

    /// Skip unrelated disks. A caller must reject duplicate matches.
    pub async fn open(source: &mut impl Source, pin: Id) -> Result<Option<Self>> {
        let Some(index) = read_index(source, pin, MAGIC, INDEX_LIMIT).await? else {
            return Ok(None);
        };
        Self::parse(&index, source.size()).map(Some)
    }
}

/// The source and compiler volumes share a page-aligned, pinned index envelope.
pub(crate) async fn read_index(
    source: &mut impl Source,
    pin: Id,
    magic: &[u8; 8],
    limit: usize,
) -> Result<Option<Vec<u8>>> {
    if source.size() < PAGE {
        return Ok(None);
    }
    let mut header = vec![0; PAGE];
    source.read(0, &mut header).await?;
    if &header[..8] != magic || header[12..44] != pin {
        return Ok(None);
    }
    let len = u32::from_le_bytes(header[8..12].try_into().unwrap()) as usize;
    if !(1..=limit).contains(&len)
        || header[44..].iter().any(|&byte| byte != 0)
        || PAGE + align(len)? > source.size()
    {
        return Err("invalid build volume header");
    }
    let mut index = vec![0; align(len)?];
    let mut hash = Sha256::new();
    for (i, chunk) in index.chunks_mut(CHUNK).enumerate() {
        source.read(PAGE + i * CHUNK, chunk).await?;
        hash.update(&chunk[..chunk.len().min(len - i * CHUNK)]);
    }
    if Id::from(hash.finalize()) != pin {
        return Err("manifest digest mismatch");
    }
    index.truncate(len);
    Ok(Some(index))
}

impl Entry {
    async fn check(&self, source: &mut impl Source, mut out: Option<&mut Vec<u8>>) -> Result<()> {
        let mut sha = Sha256::new();
        let mut scratch = vec![0; CHUNK.min(align(self.size)?)];
        for pos in (0..self.size).step_by(CHUNK) {
            let n = (self.size - pos).min(CHUNK);
            source
                .read(self.offset + pos, &mut scratch[..align(n)?])
                .await?;
            sha.update(&scratch[..n]);
            if let Some(ref mut bytes) = out {
                bytes.extend_from_slice(&scratch[..n]);
            }
        }
        if Id::from(sha.finalize()) != self.hash {
            return Err("toolchain file digest mismatch");
        }
        Ok(())
    }

    pub async fn verify(&self, source: &mut impl Source) -> Result<()> {
        self.check(source, None).await
    }

    /// Recheck every load. A past scan cannot vouch for replaceable storage.
    pub async fn load(&self, source: &mut impl Source, budget: usize) -> Result<Vec<u8>> {
        if self.size > budget {
            return Err("toolchain input exceeds memory budget");
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(self.size)
            .map_err(|_| "toolchain input allocation failed")?;
        self.check(source, Some(&mut bytes)).await?;
        Ok(bytes)
    }
}
