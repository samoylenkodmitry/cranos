//! Result contract shared by Rust, application, and shader builds. No device or UI dependencies.
use alloc::{format, string::String, vec::Vec};
use sha2::{Digest, Sha256};

pub type File = (String, Vec<u8>);

/// Execution backend selected for a build request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BuildBackend {
    /// Disposable Linux AMD SVM builder VM (reference backend).
    #[default]
    LinuxGuest,
    /// Isolated native Ring-3 CranOS compiler process (Track F Stages 1–2).
    NativeProcess,
}

impl BuildBackend {
    /// Stable lowercase identifier reported in build diagnostics and backend listings.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LinuxGuest => "linux_guest",
            Self::NativeProcess => "native_process",
        }
    }

    /// Parses an explicit backend selector string.
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "linux" | "linux_guest" => Ok(Self::LinuxGuest),
            "native" | "native_process" => Ok(Self::NativeProcess),
            other => Err(format!(
                "unknown build backend '{other}' (expected linux_guest or native_process)"
            )),
        }
    }

    /// Resolves an optional caller backend selector against `default`.
    /// `None` or `"auto"` preserves the configured default backend.
    pub fn resolve(requested: Option<&str>, default: Self) -> Result<Self, String> {
        match requested.map(str::trim) {
            None | Some("") | Some("auto") => Ok(default),
            Some(raw) => Self::parse(raw),
        }
    }

    /// Validates whether this backend supports the requested execution mode.
    pub const fn validate_mode(self, interactive_window: bool) -> Result<(), &'static str> {
        if interactive_window && matches!(self, Self::NativeProcess) {
            return Err("native_process backend does not support interactive guest windows");
        }
        Ok(())
    }

    /// Explicit error returned when a selected backend is not yet installed.
    pub const fn unavailable_error(self) -> &'static str {
        match self {
            Self::LinuxGuest => "linux_guest build backend is unavailable",
            Self::NativeProcess => {
                "native_process build backend is not installed (Track F Stage 1/2 native compiler runtime unavailable)"
            }
        }
    }
}

/// Target executable layout for the native CranOS compiler + linker pipeline (`BuildBackend::NativeProcess`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NativeLayout {
    /// Standalone headless Ring-3 process (`0x80_0020_0000`, `cranos_hosted` + `alloc` + `core`).
    #[default]
    Standalone,
    /// Ring-3 sandbox interactive app (`0x80_0000_1010`, `core` + `compiler_builtins`).
    Sandbox,
    /// Higher-half bare-metal CranOS kernel (`0xFFFF_FFFF_8000_0000`, `core` + `alloc` + `compiler_builtins`).
    Kernel,
}

impl NativeLayout {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Standalone => "standalone",
            Self::Sandbox => "sandbox",
            Self::Kernel => "kernel",
        }
    }

    pub const fn output_name(self) -> &'static str {
        match self {
            Self::Standalone | Self::Sandbox => "app.elf",
            Self::Kernel => "kernel.elf",
        }
    }
}

/// Role of a pinned native build executable selected during self-hosting bootstrap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeToolRole {
    /// Native Rust compiler candidate (`--compiler-build ID`).
    Compiler,
    /// Native static ELF linker candidate (`--linker-build ID`).
    Linker,
}

/// Typed command specification for [`BuildBackend::NativeProcess`].
///
/// The native backend does not execute arbitrary shell scripts; callers select an explicit build
/// mode rather than passing a bash pipeline.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NativeBuildSpec {
    pub layout: NativeLayout,
    pub exec: bool,
    pub frozen: Option<crate::toolchain::Id>,
    pub compiler_build: Option<u64>,
    pub linker_build: Option<u64>,
}

fn parse_positive_build_id(flag: &str, next: Option<&str>) -> Result<u64, String> {
    let id_raw = next.ok_or_else(|| format!("native_process: {flag} requires a positive build_id"))?;
    id_raw
        .parse::<u64>()
        .ok()
        .filter(|&n| n > 0)
        .ok_or_else(|| format!("native_process: invalid {flag} '{id_raw}' (expected positive integer)"))
}

impl NativeBuildSpec {
    /// Workspace paths reserved for the native toolchain and scratch files (in addition to `out`
    /// and `.cmd.sh`, which are already rejected by [`is_safe_workspace_path`]).
    pub const RESERVED_INPUT_PATHS: &'static [&'static str] =
        &["tmp", "lib", "bin", "x86_64-unknown-cranos.json"];

    /// Typed preset for Ring-3 sandbox interactive apps (`rust_app`).
    pub const fn sandbox() -> Self {
        Self {
            layout: NativeLayout::Sandbox,
            exec: false,
            frozen: None,
            compiler_build: None,
            linker_build: None,
        }
    }

    /// Typed preset for higher-half bare-metal CranOS kernel images.
    pub const fn kernel() -> Self {
        Self {
            layout: NativeLayout::Kernel,
            exec: false,
            frozen: None,
            compiler_build: None,
            linker_build: None,
        }
    }

    /// Parses an exact `vm_exec(backend="native", cmd=...)` command string.
    ///
    /// Accepted forms:
    /// - `"build"` / `"build --standalone"` -> compile+link `out/app.elf` (compile-only default)
    /// - `"build --exec"` / `"build --standalone --exec"` -> compile+link and execute in child worker
    /// - `"build --sandbox"` -> compile+link Ring-3 sandbox `out/app.elf` (compile-only)
    /// - `"build --kernel"` -> compile+link higher-half `out/kernel.elf` (compile-only)
    /// - `"build --frozen SHA256 [--exec|--kernel]"` -> use only the named source volume
    /// - Any form may append `--compiler-build ID` and/or `--linker-build ID` to compile or link
    ///   with a pinned native build's `app.elf`.
    pub fn parse_command(raw: &str) -> Result<Self, String> {
        let tokens: Vec<&str> = raw.split_whitespace().collect();
        if tokens.first().copied() != Some("build") {
            return Err(format!(
                "native_process: unsupported cmd '{}' (expected 'build', 'build --exec', 'build --sandbox', 'build --kernel', or 'build --frozen SHA256 [--exec|--kernel] [--compiler-build ID] [--linker-build ID]')",
                raw.trim()
            ));
        }
        let mut layout: Option<NativeLayout> = None;
        let mut exec = false;
        let mut frozen: Option<crate::toolchain::Id> = None;
        let mut compiler_build: Option<u64> = None;
        let mut linker_build: Option<u64> = None;
        let mut i = 1usize;
        while i < tokens.len() {
            match tokens[i] {
                "--standalone" if layout.is_none() => layout = Some(NativeLayout::Standalone),
                "--sandbox" if layout.is_none() => layout = Some(NativeLayout::Sandbox),
                "--kernel" if layout.is_none() => layout = Some(NativeLayout::Kernel),
                "--exec" if !exec => exec = true,
                "--frozen" if frozen.is_none() => {
                    i += 1;
                    let pin = tokens.get(i).ok_or_else(|| {
                        String::from("native_process: --frozen requires a SHA-256 pin")
                    })?;
                    frozen = Some(crate::toolchain::digest(pin).map_err(String::from)?);
                }
                "--compiler-build" if compiler_build.is_none() => {
                    i += 1;
                    compiler_build = Some(parse_positive_build_id(
                        "--compiler-build",
                        tokens.get(i).copied(),
                    )?);
                }
                "--linker-build" if linker_build.is_none() => {
                    i += 1;
                    linker_build = Some(parse_positive_build_id(
                        "--linker-build",
                        tokens.get(i).copied(),
                    )?);
                }
                _ => {
                    return Err(format!(
                        "native_process: unsupported cmd '{}' (expected 'build', 'build --exec', 'build --sandbox', 'build --kernel', or 'build --frozen SHA256 [--exec|--kernel] [--compiler-build ID] [--linker-build ID]')",
                        raw.trim()
                    ));
                }
            }
            i += 1;
        }
        let layout = layout.unwrap_or(NativeLayout::Standalone);
        if frozen.is_some() && layout == NativeLayout::Sandbox {
            return Err(String::from(
                "native_process: --frozen does not support --sandbox layout",
            ));
        }
        if exec && layout != NativeLayout::Standalone {
            return Err(String::from(
                "native_process: --exec is only supported with standalone layout",
            ));
        }
        Ok(Self {
            layout,
            exec,
            frozen,
            compiler_build,
            linker_build,
        })
    }

    /// Resolves and validates `kernel_output` for [`BuildBackend::NativeProcess`].
    pub fn resolve_kernel_output(
        self,
        kernel_output: Option<String>,
    ) -> Result<Option<String>, String> {
        if self.layout == NativeLayout::Kernel {
            let expected = NativeLayout::Kernel.output_name();
            if let Some(ref name) = kernel_output
                && name != expected
            {
                return Err(format!(
                    "native_process kernel layout always publishes '{expected}'"
                ));
            }
            Ok(Some(String::from(expected)))
        } else if kernel_output.is_some() {
            Err(String::from(
                "kernel_output requires kernel layout on native_process",
            ))
        } else {
            Ok(None)
        }
    }

    /// Returns `true` when `path` collides with any reserved native toolchain, scratch, or output
    /// workspace path.
    pub fn is_reserved_input_path(path: &str) -> bool {
        !is_safe_workspace_path(path)
            || Self::RESERVED_INPUT_PATHS
                .iter()
                .any(|reserved| paths_collide(path, reserved))
    }
}

/// Runtime availability of a build backend on the active machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendStatus {
    /// Compiled into this kernel and supported by the current CPU/runtime.
    Available,
    /// Compiled into this kernel, but unsupported on the current CPU (e.g. no AMD SVM/NPT).
    Unsupported,
    /// Not yet installed in this kernel (Track F Stages 1–2).
    NotInstalled,
}

impl BackendStatus {
    /// Stable lowercase status tag reported by build backend discovery.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Available => "available",
            Self::Unsupported => "unsupported",
            Self::NotInstalled => "not_installed",
        }
    }
}

/// Formats the canonical backend availability summary reported by build discovery actions.
pub fn format_backends_report(
    default: BuildBackend,
    linux_status: BackendStatus,
    native_status: BackendStatus,
) -> String {
    format!(
        "default={} backends=linux_guest({}),native_process({})",
        default.as_str(),
        linux_status.as_str(),
        native_status.as_str(),
    )
}

/// Backend-independent execution result returned by any build backend runner.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuildExecution {
    pub backend: BuildBackend,
    pub out_files: Vec<File>,
    /// Backend-supplied fallback log used only when `.vm_log.txt` is missing or empty.
    pub fallback_log: String,
    /// Backend-specific execution metrics appended after `exit_status=<rc>`.
    pub metrics: String,
    pub arena_bytes_after: usize,
}

/// Backend-independent output summary prepared before publishing artifacts or writing `/ram/out`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedOutputs {
    pub exit_status: String,
    pub log_tail: Option<String>,
    pub artifact_lines: Vec<String>,
    pub pending_ram_writes: Vec<(String, String)>,
}

/// Classifies outputs, computes SHA-256 digests, collects `/ram/out` text writes, and extracts
/// status/log control metadata identically across all build backends.
pub fn prepare_build_outputs(files: &[File], kernel_output: Option<&str>) -> PreparedOutputs {
    let mut artifact_lines = Vec::new();
    let mut pending_ram_writes = Vec::new();
    let mut log_tail = None;
    let mut exit_status = None;

    for (rel, data) in files {
        if rel == ".vm_log.txt" {
            let text = String::from_utf8_lossy(data);
            let clipped = if text.len() > 6000 {
                let mut start = text.len() - 6000;
                while !text.is_char_boundary(start) {
                    start += 1;
                }
                format!("...{}", &text[start..])
            } else {
                text.into_owned()
            };
            log_tail = Some(clipped);
            continue;
        }
        if rel == ".vm_status.txt" {
            exit_status = Some(String::from_utf8_lossy(data).trim().into());
            continue;
        }
        let kind = classify_output(rel, data, kernel_output);
        let ram_note = if kind == OutputKind::Text
            && let Ok(txt) = core::str::from_utf8(data)
        {
            pending_ram_writes.push((format!("/ram/out/{rel}"), String::from(txt)));
            " -> /ram/out"
        } else {
            ""
        };
        let digest = Sha256::digest(data);
        artifact_lines.push(format!(
            "  {rel} ({} bytes, kind={}{ram_note}) sha256={digest:x}",
            data.len(),
            kind.as_str(),
        ));
    }

    PreparedOutputs {
        exit_status: exit_status.unwrap_or_else(|| String::from("?")),
        log_tail,
        artifact_lines,
        pending_ram_writes,
    }
}

/// Maximum number of deliberately pinned known-good builds retained alongside the current build.
pub const MAX_PINNED_BUILDS: usize = 4;
/// Total ELF byte cap across all pinned builds (exceeds `WORKER_IMAGE_LIMIT` so a Cranelift-built
/// self-hosted compiler or full kernel image can be deliberately pinned alongside auxiliary tools).
pub const MAX_PINNED_BYTES: usize = 512 * 1024 * 1024;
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
    mut read: impl AsyncFnMut(u64, &mut [u8]) -> Result<usize, &'static str>,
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
        if read(offset as u64, &mut bytes[offset..]).await? != end - offset {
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

/// Returns the last 6000 bytes of the guest log.
pub fn log_tail(files: &[File]) -> Option<String> {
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

/// Reads the files, the command status and the shutdown code of a guest that shut down.
fn guest_output(disk: &[u8], shutdown: Option<u64>) -> Result<(Vec<File>, u8, u64), String> {
    let parsed = parse_workspace_entries(disk);
    let diag = parsed.as_ref().ok().and_then(|files| log_tail(files));
    let Some(code) = shutdown else {
        return Err(with_diag("guest interrupted before shutdown", diag));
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
    match status {
        Some(status) => Ok((files, status, code)),
        None => Err(with_diag("missing or invalid guest status", diag)),
    }
}

/// Validates a completed workspace exchange (`shutdown == Some(0)` + valid `CRWS0001` archive +
/// explicit `.vm_status.txt == 0`). On any failure (timeout, non-zero exit, missing status, or
/// truncated workspace), returns an error preserving available `.vm_log.txt` diagnostics while
/// never publishing partial outputs.
pub fn decode_output(disk: &[u8], shutdown: Option<u64>) -> Result<Vec<File>, String> {
    let (files, status, code) = guest_output(disk, shutdown)?;
    if status != 0 || code != 0 {
        let diag = log_tail(&files);
        return Err(with_diag(format!("exit_status={status} shutdown={code}"), diag));
    }
    Ok(files)
}

/// Reads the result of an installed application. The files of a failed application
/// hold its status and its log. `application_failure` makes the reason from them.
pub fn decode_application(disk: &[u8], shutdown: Option<u64>) -> Result<Vec<File>, String> {
    let (files, status, code) = guest_output(disk, shutdown)?;
    // The guest init shuts down with 2 after a failed command. Any other code is
    // an error of the guest itself.
    if code == if status == 0 { 0 } else { 2 } {
        return Ok(files);
    }
    let diag = log_tail(&files);
    Err(with_diag(format!("exit_status={status} shutdown={code}"), diag))
}

/// Names the status of a failed application and the last line of its log. The
/// desktop shows this line. A session that ended by SIGINT or SIGTERM did not fail.
pub fn application_failure(label: &str, files: &[File]) -> Option<String> {
    let (_, status) = files.iter().find(|(path, _)| path == ".vm_status.txt")?;
    let status = String::from_utf8_lossy(status.trim_ascii());
    if matches!(&*status, "0" | "130" | "143") {
        return None;
    }
    let log = log_tail(files).unwrap_or_default();
    let reason = format!("Linux container '{label}' exited with status {status}");
    Some(match log.lines().rev().map(str::trim).find(|l| !l.is_empty()) {
        Some(line) => format!("{reason}: {line}"),
        None => reason,
    })
}

struct PinnedBuild {
    id: u64,
    backend: BuildBackend,
    outputs: Vec<File>,
    kernel: Option<String>,
}

/// Tracks the latest transient build alongside explicitly pinned known-good builds,
/// independent of which [`BuildBackend`] produced the artifacts.
///
/// - Starting a new build (`begin`) immediately clears the latest transient outputs so a failed,
///   cancelled, or log-only build can never leave an older binary implicitly selected.
/// - Deliberately pinned builds (`pin`) remain launchable ONLY by an explicit `(build_id, artifact)`
///   pair and never serve as an implicit default when `build_id` or `artifact` is omitted.
/// - Control files (`.vm_log.txt`, `.vm_status.txt`) are never published or pinned as outputs.
/// - Kernel outputs (`kernel_output`) stay strictly separated from application ELFs.
pub struct Builds {
    generation: u64,
    backend: Option<BuildBackend>,
    outputs: Vec<File>,
    kernel: Option<String>,
    pinned: Vec<PinnedBuild>,
}

impl Builds {
    pub const fn new() -> Self {
        Self {
            generation: 0,
            backend: None,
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
        self.backend = None;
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
        self.publish_with_backend(generation, BuildBackend::LinuxGuest, files, kernel)
    }

    pub fn publish_with_backend(
        &mut self,
        generation: u64,
        backend: BuildBackend,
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
        self.backend = Some(backend);
        self.outputs = outputs;
        self.kernel = kernel;
        Ok(())
    }

    /// Returns the backend that produced a current or pinned `build_id`.
    pub fn backend_of(&self, build_id: u64) -> Option<BuildBackend> {
        if build_id != 0 && build_id == self.generation {
            return self.backend;
        }
        self.pinned
            .iter()
            .find(|p| p.id == build_id)
            .map(|p| p.backend)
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
            backend: self.backend.unwrap_or_default(),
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

    /// Selects an explicit non-kernel ELF artifact produced by a deliberately pinned
    /// [`BuildBackend::NativeProcess`] build (used for self-hosting compiler/linker bootstrap).
    pub fn select_pinned_native(
        &self,
        build_id: u64,
        artifact: &str,
        role: NativeToolRole,
    ) -> Result<&File, &'static str> {
        let Some(pinned) = self.pinned.iter().find(|p| p.id == build_id) else {
            return Err(match role {
                NativeToolRole::Compiler => "compiler build_id must be pinned",
                NativeToolRole::Linker => "linker build_id must be pinned",
            });
        };
        if pinned.backend != BuildBackend::NativeProcess {
            return Err(match role {
                NativeToolRole::Compiler => "compiler build_id must come from native_process backend",
                NativeToolRole::Linker => "linker build_id must come from native_process backend",
            });
        }
        if pinned.kernel.as_deref() == Some(artifact) {
            return Err(match role {
                NativeToolRole::Compiler => "compiler build_id cannot reference a kernel image",
                NativeToolRole::Linker => "linker build_id cannot reference a kernel image",
            });
        }
        pinned
            .outputs
            .iter()
            .find(|(name, _)| name == artifact)
            .ok_or(match role {
                NativeToolRole::Compiler => "pinned compiler build missing app.elf artifact",
                NativeToolRole::Linker => "pinned linker build missing app.elf artifact",
            })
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
