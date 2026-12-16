//! Result contract shared by Rust, application, and shader builds. No device or UI dependencies.
use alloc::{format, string::String, vec::Vec};

pub type File = (String, Vec<u8>);

/// Maximum number of deliberately pinned known-good builds retained alongside the current build.
pub const MAX_PINNED_BUILDS: usize = 4;
/// Total ELF byte cap across all pinned builds.
pub const MAX_PINNED_BYTES: usize = 16 * 1024 * 1024;
/// Maximum number of files permitted in `/ram`.
pub const RAM_MAX_FILES: usize = 128;
/// Maximum size in bytes of a single `/ram` file.
pub const RAM_MAX_FILE_BYTES: usize = 256 * 1024;

/// Classification of one workspace output artifact returned by a builder VM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputKind {
    /// Declared kernel image (`kernel_output`) eligible only for Slot B staging.
    Kernel,
    /// Non-kernel ELF64 binary eligible for Ring-3 sandbox launch or install.
    Elf,
    /// UTF-8 text output without NUL bytes.
    Text,
    /// Non-ELF binary artifact.
    Binary,
}

impl OutputKind {
    /// Stable lowercase kind tag reported to callers.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Kernel => "kernel",
            Self::Elf => "elf",
            Self::Text => "text",
            Self::Binary => "binary",
        }
    }
}

/// Returns `true` for internal builder control files that must never be published, launched, or
/// pinned as executable or kernel artifacts.
pub fn is_control_output(name: &str) -> bool {
    matches!(name, ".vm_log.txt" | ".vm_status.txt")
}

/// Returns `true` when two relative paths are identical or one is an ancestor directory of the
/// other (so they cannot coexist in the same filesystem tree).
fn paths_collide(a: &str, b: &str) -> bool {
    a == b
        || a.strip_prefix(b).is_some_and(|rest| rest.starts_with('/'))
        || b.strip_prefix(a).is_some_and(|rest| rest.starts_with('/'))
}

/// Classifies one returned builder file by content and declared `kernel_output`.
pub fn classify_output(name: &str, data: &[u8], declared_kernel: Option<&str>) -> OutputKind {
    if !is_control_output(name) && data.starts_with(b"\x7fELF") {
        if declared_kernel == Some(name) {
            OutputKind::Kernel
        } else {
            OutputKind::Elf
        }
    } else if !data.contains(&0) && core::str::from_utf8(data).is_ok() {
        OutputKind::Text
    } else {
        OutputKind::Binary
    }
}

/// Returns `true` when `path` is a safe relative workspace path that does not collide with
/// reserved control/output slots (`out`, `.cmd.sh`, or their descendants).
pub fn is_safe_workspace_path(path: &str) -> bool {
    !path.is_empty()
        && path.len() <= 240
        && !path.chars().any(char::is_control)
        && !path.split('/').any(|s| matches!(s, "" | "." | ".."))
        && !paths_collide(path, ".cmd.sh")
        && !paths_collide(path, "out")
}

/// Scopes `/ram` snapshot entries into the input workspace for a builder invocation.
///
/// - When `declared` is `Some("")` (or blank), returns an empty input list.
/// - When `declared` lists newline-separated paths, every path must be safe, free of collisions
///   with reserved paths (including ancestors/descendants) or other declared paths, and present in
///   `snap`; unrelated `/ram` files are excluded.
/// - When `declared` is `None`: interactive (`window`) sessions import no `/ram` files, while
///   non-interactive builds exclude `out`, `.cmd.sh`, `apps` (interactive Compose apps), and any
///   `reserved` paths (including descendants/ancestors).
pub fn select_workspace_inputs(
    snap: &[(String, String)],
    declared: Option<&str>,
    interactive: bool,
    reserved: &[&str],
) -> Result<Vec<File>, String> {
    if let Some(raw) = declared {
        let mut selected = Vec::new();
        let mut seen: Vec<&str> = Vec::new();
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let rel = trimmed.strip_prefix("/ram/").unwrap_or(trimmed);
            if !is_safe_workspace_path(rel) {
                return Err(format!("invalid declared input path: {rel}"));
            }
            if reserved.iter().any(|r| paths_collide(rel, r)) {
                return Err(format!("reserved workspace path cannot be declared: {rel}"));
            }
            if seen.contains(&rel) {
                continue;
            }
            if seen.iter().any(|existing| paths_collide(rel, existing)) {
                return Err(format!("conflicting declared input path: {rel}"));
            }
            let Some((_, body)) = snap
                .iter()
                .find(|(path, _)| path.strip_prefix("/ram/").unwrap_or(path.as_str()) == rel)
            else {
                return Err(format!("declared input not found in /ram: {rel}"));
            };
            seen.push(rel);
            selected.push((String::from(rel), body.as_bytes().to_vec()));
        }
        return Ok(selected);
    }

    if interactive {
        return Ok(Vec::new());
    }

    let mut out: Vec<File> = Vec::new();
    for (path, body) in snap {
        let rel = path.strip_prefix("/ram/").unwrap_or(path.as_str());
        if !is_safe_workspace_path(rel)
            || paths_collide(rel, "apps")
            || reserved.iter().any(|r| paths_collide(rel, r))
            || out.iter().any(|(existing, _)| paths_collide(rel, existing))
        {
            continue;
        }
        out.push((String::from(rel), body.as_bytes().to_vec()));
    }
    Ok(out)
}

/// Normalizes a `/ram/...` virtual filesystem path matching `cranscript::norm_ram_path`.
pub fn normalize_ram_path(raw: &str) -> String {
    let t = raw.trim();
    let stripped = t
        .strip_prefix("/ram/")
        .or_else(|| t.strip_prefix("ram/"))
        .or_else(|| t.strip_prefix('/'))
        .unwrap_or(t);
    format!("/ram/{stripped}")
}

/// Preflights a batch of `/ram` writes against existing normalized paths, the `256 KiB` file cap,
/// and the `128` file directory limit before any mutation or build publication occurs.
pub fn preflight_ram_writes(
    existing_paths: &[String],
    writes: &[(String, String)],
) -> Result<Vec<(String, String)>, &'static str> {
    let mut planned: Vec<(String, String)> = Vec::with_capacity(writes.len());
    let mut new_files = 0usize;
    for (raw_path, body) in writes {
        let norm = normalize_ram_path(raw_path);
        if norm == "/ram/" {
            return Err("filename cannot be empty");
        }
        if body.len() > RAM_MAX_FILE_BYTES {
            return Err("file exceeds 256 KiB /ram limit");
        }
        if let Some((_, prev)) = planned.iter_mut().find(|(p, _)| *p == norm) {
            *prev = body.clone();
            continue;
        }
        if !existing_paths.iter().any(|p| p == &norm) {
            new_files += 1;
            if existing_paths.len().saturating_add(new_files) > RAM_MAX_FILES {
                return Err("/ram directory full (max 128 files)");
            }
        }
        planned.push((norm, body.clone()));
    }
    Ok(planned)
}

/// Extracts one named artifact from a validated builder output set.
pub fn select_named_output<'a>(files: &'a [File], name: &str) -> Result<&'a [u8], &'static str> {
    if is_control_output(name) {
        return Err("control file is not a build artifact");
    }
    files
        .iter()
        .find(|(path, _)| path == name)
        .map(|(_, data)| data.as_slice())
        .ok_or("declared builder output missing")
}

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

fn parse_workspace_entries(disk: &[u8]) -> Result<Vec<File>, &'static str> {
    if disk.get(..8) != Some(b"CRWS0001") {
        return Err("missing workspace header");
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
        return Err("invalid workspace count");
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
            return Err("invalid or duplicate workspace path");
        }
        files.push((path.into(), take(&mut bytes, size)?.to_vec()));
    }
    Ok(files)
}

fn log_tail(files: &[File]) -> Option<String> {
    let raw = files
        .iter()
        .find(|(p, _)| p == ".vm_log.txt")
        .map(|(_, data)| data.as_slice())?;
    if raw.is_empty() {
        return None;
    }
    let mut start = raw.len().saturating_sub(6000);
    while start < raw.len() && (raw[start] & 0xC0) == 0x80 {
        start += 1;
    }
    Some(String::from_utf8_lossy(&raw[start..]).into_owned())
}

fn with_diag(reason: impl core::fmt::Display, diag: Option<String>) -> String {
    match diag {
        Some(tail) if !tail.is_empty() => format!("{reason}\n{tail}"),
        _ => format!("{reason}"),
    }
}

/// Validates a completed workspace exchange (`shutdown == Some(0)` + valid `CRWS0001` archive +
/// explicit `.vm_status.txt == 0`). On any failure (timeout, non-zero exit, missing status, or
/// truncated workspace), returns an error preserving available `.vm_log.txt` diagnostics while
/// never publishing partial outputs.
pub fn decode_output(disk: &[u8], shutdown: Option<u64>) -> Result<Vec<File>, String> {
    let parsed = parse_workspace_entries(disk);
    let diag = parsed.as_ref().ok().and_then(|files| log_tail(files));
    let Some(code) = shutdown else {
        return Err(with_diag("builder interrupted before shutdown", diag));
    };
    let files = match parsed {
        Ok(files) => files,
        Err(err) => return Err(format!("{err}")),
    };
    let status = files
        .iter()
        .find(|(p, _)| p == ".vm_status.txt")
        .and_then(|(_, raw)| core::str::from_utf8(raw).ok())
        .and_then(|s| s.trim().parse::<u8>().ok());
    let Some(status) = status else {
        return Err(with_diag("missing or invalid builder status", diag));
    };
    if status != 0 || code != 0 {
        return Err(with_diag(format!("exit_status={status} shutdown={code}"), diag));
    }
    Ok(files)
}

struct PinnedBuild {
    id: u64,
    outputs: Vec<File>,
    kernel: Option<String>,
}

/// Tracks the latest transient `vm_exec` build alongside explicitly pinned known-good builds.
///
/// - Starting a new build (`begin`) immediately clears the latest transient outputs so a failed,
///   cancelled, or log-only build can never leave an older binary implicitly selected.
/// - Deliberately pinned builds (`pin`) remain launchable ONLY by an explicit `(build_id, artifact)`
///   pair and never serve as an implicit default when `build_id` or `artifact` is omitted.
/// - Control files (`.vm_log.txt`, `.vm_status.txt`) are never published or pinned as outputs.
/// - Kernel outputs (`kernel_output`) stay strictly separated from application ELFs.
pub struct Builds {
    generation: u64,
    outputs: Vec<File>,
    kernel: Option<String>,
    pinned: Vec<PinnedBuild>,
}

impl Builds {
    pub const fn new() -> Self {
        Self {
            generation: 0,
            outputs: Vec::new(),
            kernel: None,
            pinned: Vec::new(),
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
        if let Some(name) = kernel.as_deref()
            && (is_control_output(name) || !is_safe_workspace_path(name))
        {
            return Err("invalid kernel_output path");
        }
        let outputs: Vec<_> = files
            .into_iter()
            .filter(|(name, data)| !is_control_output(name) && data.starts_with(b"\x7fELF"))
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

    /// Deliberately pins the current successful `build_id` so it remains launchable by explicit
    /// `(build_id, artifact)` across subsequent failed or newer builds.
    pub fn pin(&mut self, build_id: u64) -> Result<usize, &'static str> {
        if let Some(existing) = self.pinned.iter().find(|p| p.id == build_id) {
            return Ok(existing.outputs.len());
        }
        if build_id == 0 || build_id != self.generation {
            return Err("stale build_id");
        }
        if self.outputs.is_empty() {
            return Err("no successful ELF outputs to pin");
        }
        if self.pinned.len() >= MAX_PINNED_BUILDS {
            return Err("pinned build limit reached");
        }
        let used_bytes: usize = self
            .pinned
            .iter()
            .flat_map(|p| p.outputs.iter())
            .map(|(_, data)| data.len())
            .sum();
        let add_bytes: usize = self.outputs.iter().map(|(_, data)| data.len()).sum();
        if used_bytes.saturating_add(add_bytes) > MAX_PINNED_BYTES {
            return Err("pinned build byte budget exceeded");
        }
        let count = self.outputs.len();
        self.pinned.push(PinnedBuild {
            id: build_id,
            outputs: self.outputs.clone(),
            kernel: self.kernel.clone(),
        });
        Ok(count)
    }

    /// Removes a deliberately pinned build ID.
    pub fn unpin(&mut self, build_id: u64) -> Result<(), &'static str> {
        let Some(pos) = self.pinned.iter().position(|p| p.id == build_id) else {
            return Err("build_id is not pinned");
        };
        self.pinned.swap_remove(pos);
        Ok(())
    }

    /// Summarizes all currently pinned builds as `(build_id, [(artifact_name, bytes, is_kernel)])`.
    pub fn pinned_summary(&self) -> Vec<(u64, Vec<(&str, usize, bool)>)> {
        self.pinned
            .iter()
            .map(|p| {
                let items = p
                    .outputs
                    .iter()
                    .map(|(name, data)| {
                        (
                            name.as_str(),
                            data.len(),
                            p.kernel.as_deref() == Some(name.as_str()),
                        )
                    })
                    .collect();
                (p.id, items)
            })
            .collect()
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
        if artifact.is_some() && build.is_none() {
            return Err("named output requires build_id");
        }
        let (outputs, declared_kernel, is_pinned): (&[File], Option<&str>, bool) = match build {
            None => (&self.outputs, self.kernel.as_deref(), false),
            Some(id) if id != 0 && id == self.generation => {
                (&self.outputs, self.kernel.as_deref(), false)
            }
            Some(id) => {
                let Some(pinned) = self.pinned.iter().find(|p| p.id == id) else {
                    return Err("stale build_id");
                };
                (&pinned.outputs, pinned.kernel.as_deref(), true)
            }
        };
        if is_pinned && artifact.is_none() {
            return Err("pinned build requires explicit build_id and artifact");
        }
        let mut candidates = outputs.iter().filter(|(name, _)| {
            let is_kernel = declared_kernel == Some(name.as_str());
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
