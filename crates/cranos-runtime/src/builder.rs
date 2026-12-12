//! Result contract shared by Rust and shader builds. No device or UI dependencies.
use alloc::{format, string::String, vec::Vec};

pub type File = (String, Vec<u8>);

/// Read a boot image directly into its final buffer. Only one chunk is live
/// per poll. Cancellation drops the buffer before guest RAM is reserved.
pub async fn read_image(
    len: u64,
    limit: usize,
    mut read: impl FnMut(u64, &mut [u8]) -> Result<usize, &'static str>,
) -> Result<Vec<u8>, &'static str> {
    const CHUNK: usize = 512 * 1024;
    if len > limit as u64 {
        return Err("builder image exceeds size limit");
    }
    let len = len as usize;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|_| "builder image allocation failed")?;
    while bytes.len() < len {
        let offset = bytes.len();
        let end = offset.saturating_add(CHUNK).min(len);
        bytes.resize(end, 0);
        if read(offset as u64, &mut bytes[offset..])? != end - offset {
            return Err("short builder image read");
        }
        crate::checkpoint().await;
    }
    Ok(bytes)
}

pub fn decode_output(disk: &[u8], shutdown: Option<u64>) -> Result<Vec<File>, String> {
    let code = shutdown.ok_or("builder interrupted before shutdown")?;
    if disk.get(..8) != Some(b"CRWS0001") {
        return Err("missing workspace header".into());
    }
    let mut bytes = &disk[8..];
    fn take<'a>(bytes: &mut &'a [u8], n: usize) -> Result<&'a [u8], &'static str> {
        let (v, rest) = bytes
            .split_at_checked(n)
            .ok_or("truncated workspace output")?;
        *bytes = rest;
        Ok(v)
    }
    fn word(bytes: &mut &[u8]) -> Result<usize, &'static str> {
        let raw = take(bytes, 4)?;
        Ok(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize)
    }
    let count = word(&mut bytes)?;
    if count > 128 {
        return Err("invalid workspace count".into());
    }
    let mut files: Vec<File> = Vec::with_capacity(count);
    for _ in 0..count {
        let len = word(&mut bytes)?;
        let size = word(&mut bytes)?;
        let path =
            core::str::from_utf8(take(&mut bytes, len)?).map_err(|_| "invalid workspace path")?;
        if len > 240
            || path.chars().any(char::is_control)
            || path.split('/').any(|s| matches!(s, "" | "." | ".."))
            || files.iter().any(|(p, _)| p == path)
        {
            return Err("invalid or duplicate workspace path".into());
        }
        files.push((path.into(), take(&mut bytes, size)?.to_vec()));
    }
    let read = |name: &str| {
        files
            .iter()
            .find(|(p, _)| p == name)
            .map(|(_, data)| data.as_slice())
    };
    let status = read(".vm_status.txt")
        .and_then(|raw| core::str::from_utf8(raw).ok())
        .and_then(|s| s.trim().parse::<u8>().ok())
        .ok_or("missing or invalid builder status")?;
    if status != 0 || code != 0 {
        let log = read(".vm_log.txt").unwrap_or_default();
        let tail = String::from_utf8_lossy(&log[log.len().saturating_sub(6000)..]);
        return Err(format!("exit_status={status} shutdown={code}\n{tail}"));
    }
    Ok(files)
}

/// Only the latest successful invocation owns transient outputs. Installed modules
/// have their own lifetime in the persistent module store.
pub struct Builds {
    generation: u64,
    outputs: Vec<File>,
    kernel: Option<String>,
}

impl Builds {
    pub const fn new() -> Self {
        Self {
            generation: 0,
            outputs: Vec::new(),
            kernel: None,
        }
    }

    /// Restored applications retain both revision IDs across boots.
    pub fn reserve_through(&mut self, id: u64) {
        self.generation = self.generation.max(id);
    }

    pub fn begin(&mut self) -> u64 {
        self.outputs.clear();
        self.kernel = None;
        self.generation += 1;
        self.generation
    }

    pub fn publish(
        &mut self,
        generation: u64,
        files: Vec<File>,
        kernel: Option<String>,
    ) -> Result<(), &'static str> {
        if generation != self.generation || generation == 0 {
            return Err("obsolete build");
        }
        let outputs: Vec<_> = files
            .into_iter()
            .filter(|(_, data)| data.starts_with(b"\x7fELF"))
            .collect();
        if kernel
            .as_ref()
            .is_some_and(|name| !outputs.iter().any(|(path, _)| path == name))
        {
            return Err("declared kernel output missing");
        }
        self.outputs = outputs;
        self.kernel = kernel;
        Ok(())
    }

    pub fn select(
        &self,
        build: Option<u64>,
        artifact: Option<&str>,
        kernel: bool,
    ) -> Result<&File, &'static str> {
        if kernel && (build.is_none() || artifact.is_none()) {
            return Err("specify build_id and artifact from vm_exec(kernel_output=...)");
        }
        if build.is_some_and(|id| id != self.generation) {
            return Err("stale build_id");
        }
        if artifact.is_some() && build.is_none() {
            return Err("named output requires build_id");
        }
        let mut candidates = self.outputs.iter().filter(|(name, _)| {
            let is_kernel = self.kernel.as_ref() == Some(name);
            kernel == is_kernel && artifact.is_none_or(|path| path == name)
        });
        let file = candidates
            .next()
            .ok_or("no matching successful vm_exec ELF")?;
        if candidates.next().is_some() {
            return Err("ambiguous outputs: specify build_id and artifact");
        }
        Ok(file)
    }
}

impl Default for Builds {
    fn default() -> Self {
        Self::new()
    }
}
