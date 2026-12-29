#![forbid(unsafe_code)]
//! Result contract shared by Rust, application, and shader builds. No device or UI dependencies.
use alloc::{string::String, vec::Vec};
use sha2::{Digest, Sha256};

pub type File = (String, Vec<u8>);

/// Summary of one pinned build: `(build_id, [(artifact_name, byte_len, is_kernel)])`.
pub type PinnedBuildSummary<'a> = (u64, Vec<(&'a str, usize, bool)>);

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

    /// Parses an explicit backend selector string with zero heap allocations on reuse.
    ///
    /// Returns `Some(backend)` on success (with `err_out` cleared) or `None` after writing the
    /// diagnostic message into `err_out`.
    pub fn parse_into(raw: &str, err_out: &mut String) -> Option<Self> {
        err_out.clear();
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("linux") || trimmed.eq_ignore_ascii_case("linux_guest") {
            Some(Self::LinuxGuest)
        } else if trimmed.eq_ignore_ascii_case("native")
            || trimmed.eq_ignore_ascii_case("native_process")
        {
            Some(Self::NativeProcess)
        } else {
            err_out.reserve(64 + trimmed.len());
            err_out.push_str("unknown build backend '");
            err_out.push_str(trimmed);
            err_out.push_str("' (expected linux_guest or native_process)");
            None
        }
    }

    /// Parses an explicit backend selector string.
    pub fn parse(raw: &str) -> Result<Self, String> {
        let mut err = String::new();
        Self::parse_into(raw, &mut err).ok_or(err)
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

fn parse_positive_build_id_into(
    flag: &str,
    next: Option<&str>,
    err_out: &mut String,
) -> Option<u64> {
    let Some(id_raw) = next else {
        err_out.clear();
        err_out.reserve(48 + flag.len());
        err_out.push_str("native_process: ");
        err_out.push_str(flag);
        err_out.push_str(" requires a positive build_id");
        return None;
    };
    if let Ok(n) = id_raw.parse::<u64>()
        && n > 0
    {
        return Some(n);
    }
    err_out.clear();
    err_out.reserve(56 + flag.len() + id_raw.len());
    err_out.push_str("native_process: invalid ");
    err_out.push_str(flag);
    err_out.push_str(" '");
    err_out.push_str(id_raw);
    err_out.push_str("' (expected positive integer)");
    None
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

    /// Parses an exact `vm_exec(backend="native", cmd=...)` command string with zero heap
    /// allocations on reuse.
    ///
    /// Returns `Some(spec)` on success (with `err_out` cleared) or `None` after writing the
    /// error message into `err_out`.
    pub fn parse_command_into(raw: &str, err_out: &mut String) -> Option<Self> {
        err_out.clear();
        let mut tokens = raw.split_whitespace();
        let write_unsupported = |out: &mut String| {
            let trimmed = raw.trim();
            out.clear();
            out.reserve(192 + trimmed.len());
            out.push_str("native_process: unsupported cmd '");
            out.push_str(trimmed);
            out.push_str(
                "' (expected 'build', 'build --exec', 'build --sandbox', 'build --kernel', or 'build --frozen SHA256 [--exec|--kernel] [--compiler-build ID] [--linker-build ID]')",
            );
        };
        if tokens.next() != Some("build") {
            write_unsupported(err_out);
            return None;
        }
        let mut layout: Option<NativeLayout> = None;
        let mut exec = false;
        let mut frozen: Option<crate::toolchain::Id> = None;
        let mut compiler_build: Option<u64> = None;
        let mut linker_build: Option<u64> = None;
        while let Some(tok) = tokens.next() {
            match tok {
                "--standalone" if layout.is_none() => layout = Some(NativeLayout::Standalone),
                "--sandbox" if layout.is_none() => layout = Some(NativeLayout::Sandbox),
                "--kernel" if layout.is_none() => layout = Some(NativeLayout::Kernel),
                "--exec" if !exec => exec = true,
                "--frozen" if frozen.is_none() => {
                    let Some(pin) = tokens.next() else {
                        err_out.push_str("native_process: --frozen requires a SHA-256 pin");
                        return None;
                    };
                    match crate::toolchain::digest(pin) {
                        Ok(d) => frozen = Some(d),
                        Err(e) => {
                            err_out.push_str(e);
                            return None;
                        }
                    }
                }
                "--compiler-build" if compiler_build.is_none() => {
                    compiler_build = Some(parse_positive_build_id_into(
                        "--compiler-build",
                        tokens.next(),
                        err_out,
                    )?);
                }
                "--linker-build" if linker_build.is_none() => {
                    linker_build = Some(parse_positive_build_id_into(
                        "--linker-build",
                        tokens.next(),
                        err_out,
                    )?);
                }
                _ => {
                    write_unsupported(err_out);
                    return None;
                }
            }
        }
        let layout = layout.unwrap_or(NativeLayout::Standalone);
        if frozen.is_some() && layout == NativeLayout::Sandbox {
            err_out.push_str("native_process: --frozen does not support --sandbox layout");
            return None;
        }
        if exec && layout != NativeLayout::Standalone {
            err_out.push_str("native_process: --exec is only supported with standalone layout");
            return None;
        }
        Some(Self {
            layout,
            exec,
            frozen,
            compiler_build,
            linker_build,
        })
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
        let mut err = String::new();
        Self::parse_command_into(raw, &mut err).ok_or(err)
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
                let mut err = String::with_capacity(48 + expected.len());
                err.push_str("native_process kernel layout always publishes '");
                err.push_str(expected);
                err.push('\'');
                return Err(err);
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

/// Appends the canonical backend availability summary directly into `out`, preserving any
/// existing prefix in `out`.
pub fn append_backends_report_into(
    default: BuildBackend,
    linux_status: BackendStatus,
    native_status: BackendStatus,
    out: &mut String,
) {
    let def_s = default.as_str();
    let lin_s = linux_status.as_str();
    let nat_s = native_status.as_str();
    out.reserve(42 + def_s.len() + lin_s.len() + nat_s.len());
    out.push_str("default=");
    out.push_str(def_s);
    out.push_str(" backends=linux_guest(");
    out.push_str(lin_s);
    out.push_str("),native_process(");
    out.push_str(nat_s);
    out.push(')');
}

/// Writes the canonical backend availability summary directly into `out`, clearing `out` first
/// and reusing its buffer capacity.
pub fn format_backends_report_into(
    default: BuildBackend,
    linux_status: BackendStatus,
    native_status: BackendStatus,
    out: &mut String,
) {
    out.clear();
    append_backends_report_into(default, linux_status, native_status, out);
}

/// Formats the canonical backend availability summary reported by build discovery actions.
pub fn format_backends_report(
    default: BuildBackend,
    linux_status: BackendStatus,
    native_status: BackendStatus,
) -> String {
    let mut out = String::with_capacity(160);
    append_backends_report_into(default, linux_status, native_status, &mut out);
    out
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
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PreparedOutputs {
    pub exit_status: String,
    pub log_tail: Option<String>,
    pub artifact_lines: Vec<String>,
    pub pending_ram_writes: Vec<(String, String)>,
}

fn write_hex32(bytes: &[u8; 32], out: &mut String) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = [0u8; 64];
    for (i, &b) in bytes.iter().enumerate() {
        buf[i * 2] = HEX[(b >> 4) as usize];
        buf[i * 2 + 1] = HEX[(b & 0x0F) as usize];
    }
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

fn push_usize(dst: &mut String, mut n: usize) {
    let mut buf = [0u8; 20];
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        dst.push_str(s);
    }
}

/// Classifies outputs, computes SHA-256 digests, and collects `/ram/out` writes into `out`,
/// reusing existing buffer capacities across calls.
pub fn prepare_build_outputs_into(
    files: &[File],
    kernel_output: Option<&str>,
    out: &mut PreparedOutputs,
) {
    out.exit_status.clear();
    let mut reusable_log = out.log_tail.take();
    let mut saw_log = false;
    let mut line_idx = 0usize;
    let mut ram_idx = 0usize;
    let mut saw_status = false;
    let mut small_text_count = 0usize;
    for (rel, data) in files {
        if !is_control_output(rel)
            && data.len() <= RAM_MAX_FILE_BYTES
            && classify_output(rel, data, kernel_output) == OutputKind::Text
        {
            small_text_count += 1;
        }
    }
    let mirror_text_to_ram = small_text_count <= RAM_MAX_FILES;

    for (rel, data) in files {
        if rel == ".vm_log.txt" {
            saw_log = true;
            let tail = reusable_log.get_or_insert_with(String::new);
            tail.clear();
            if data.len() > 6000 {
                // Fast O(6000) tail scan: avoid validating or allocating lossy UTF-8 over
                // multi-megabyte log prefixes that are immediately discarded.
                let mut start = data.len() - 6000;
                while start < data.len() && (data[start] & 0xC0) == 0x80 {
                    start += 1;
                }
                tail.push_str("...");
                match core::str::from_utf8(&data[start..]) {
                    Ok(s) => tail.push_str(s),
                    Err(_) => {
                        tail.push_str(&alloc::string::String::from_utf8_lossy(&data[start..]))
                    }
                }
            } else {
                match core::str::from_utf8(data) {
                    Ok(s) => tail.push_str(s),
                    Err(_) => tail.push_str(&alloc::string::String::from_utf8_lossy(data)),
                }
            }
            continue;
        }
        if rel == ".vm_status.txt" {
            saw_status = true;
            out.exit_status.clear();
            match core::str::from_utf8(data) {
                Ok(s) => out.exit_status.push_str(s.trim()),
                Err(_) => {
                    let lossy = String::from_utf8_lossy(data);
                    out.exit_status.push_str(lossy.trim());
                }
            }
            continue;
        }
        let kind = classify_output(rel, data, kernel_output);
        let ram_note = if mirror_text_to_ram
            && kind == OutputKind::Text
            && data.len() <= RAM_MAX_FILE_BYTES
            && ram_idx < RAM_MAX_FILES
            && let Ok(txt) = core::str::from_utf8(data)
        {
            if let Some((path_dst, body_dst)) = out.pending_ram_writes.get_mut(ram_idx) {
                path_dst.clear();
                path_dst.push_str("/ram/out/");
                path_dst.push_str(rel);
                body_dst.clear();
                body_dst.push_str(txt);
            } else {
                let mut p = String::with_capacity(9 + rel.len());
                p.push_str("/ram/out/");
                p.push_str(rel);
                out.pending_ram_writes.push((p, String::from(txt)));
            }
            ram_idx += 1;
            " -> /ram/out"
        } else {
            ""
        };
        let digest: [u8; 32] = Sha256::digest(data).into();
        let line = if let Some(existing) = out.artifact_lines.get_mut(line_idx) {
            existing.clear();
            existing
        } else {
            out.artifact_lines
                .push(String::with_capacity(112 + rel.len()));
            &mut out.artifact_lines[line_idx]
        };
        line.push_str("  ");
        line.push_str(rel);
        line.push_str(" (");
        push_usize(line, data.len());
        line.push_str(" bytes, kind=");
        line.push_str(kind.as_str());
        line.push_str(ram_note);
        line.push_str(") sha256=");
        write_hex32(&digest, line);
        line_idx += 1;
    }

    if saw_log {
        out.log_tail = reusable_log;
    }
    if !saw_status {
        out.exit_status.push('?');
    }
    out.artifact_lines.truncate(line_idx);
    out.pending_ram_writes.truncate(ram_idx);
}

/// Classifies outputs, computes SHA-256 digests, collects `/ram/out` text writes, and extracts
/// status/log control metadata identically across all build backends.
pub fn prepare_build_outputs(files: &[File], kernel_output: Option<&str>) -> PreparedOutputs {
    let mut out = PreparedOutputs::default();
    prepare_build_outputs_into(files, kernel_output, &mut out);
    out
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
/// Maximum number of files permitted in a `CRWS0001` disposable builder workspace exchange.
pub const WORKSPACE_MAX_FILES: usize = 4096;
/// Maximum nested subdirectory depth permitted in a `CRWS0001` workspace exchange (`a/b/...`).
pub const WORKSPACE_MAX_DEPTH: usize = 16;
/// Maximum byte length of a single artifact packed into a `CRWS0001` workspace exchange (256 MiB).
pub const WORKSPACE_MAX_FILE_BYTES: usize = 256 << 20;
/// Minimum `CRWS0001` workspace transport disk size in MiB.
pub const WORKSPACE_MIN_DISK_MIB: usize = 2;
/// Maximum `CRWS0001` workspace transport disk size in MiB.
pub const WORKSPACE_MAX_DISK_MIB: usize = 256;
/// Maximum relative path byte length permitted inside `CRWS0001`.
pub const WORKSPACE_MAX_PATH_BYTES: usize = 240;

/// Returns the subdirectory nesting depth of a normalized relative path (`"a.txt"` -> `0`,
/// `"a/b/c.txt"` -> `2`).
#[inline]
pub fn workspace_path_depth(path: &str) -> usize {
    path.as_bytes().iter().filter(|&&b| b == b'/').count()
}

/// Computes a safe `CRWS0001` transport disk size in MiB that fits `files` with headroom while
/// respecting `[WORKSPACE_MIN_DISK_MIB, WORKSPACE_MAX_DISK_MIB]`.
pub fn required_workspace_disk_mib(files: &[(&str, &[u8])], requested_mib: usize) -> usize {
    let mut input_bytes = 12usize;
    for &(path, data) in files {
        input_bytes = input_bytes
            .saturating_add(8)
            .saturating_add(path.len())
            .saturating_add(data.len());
    }
    let min_for_inputs = input_bytes.div_ceil(1 << 20).saturating_add(2);
    requested_mib
        .max(min_for_inputs)
        .clamp(WORKSPACE_MIN_DISK_MIB, WORKSPACE_MAX_DISK_MIB)
}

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

// Returns `true` when two relative paths are identical or one is an ancestor directory of the
// other (so they cannot coexist in the same filesystem tree).
fn paths_collide(a: &str, b: &str) -> bool {
    a == b
        || a.strip_prefix(b).is_some_and(|rest| rest.starts_with('/'))
        || b.strip_prefix(a).is_some_and(|rest| rest.starts_with('/'))
}

#[inline]
fn is_control_free_path(path: &str) -> bool {
    if path.is_ascii() {
        !path.as_bytes().iter().any(|&b| b < 0x20 || b == 0x7f)
    } else {
        !path.chars().any(char::is_control)
    }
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
        && path.len() <= WORKSPACE_MAX_PATH_BYTES
        && workspace_path_depth(path) <= WORKSPACE_MAX_DEPTH
        && is_control_free_path(path)
        && !path.split('/').any(|s| matches!(s, "" | "." | ".."))
        && !paths_collide(path, ".cmd.sh")
        && !paths_collide(path, "out")
}

#[derive(Clone, Copy)]
struct StrHashSlot {
    hash: u32,
    index_plus_1: u32,
}

impl StrHashSlot {
    const EMPTY: Self = Self {
        hash: 0,
        index_plus_1: 0,
    };
}

#[derive(Clone, Copy)]
struct ColSlot {
    hash: u32,
    idx: u32,
    kind_and_prefix: u32,
}

impl ColSlot {
    const EMPTY: Self = Self {
        hash: 0,
        idx: 0,
        kind_and_prefix: 0,
    };

    #[inline]
    const fn kind(self) -> u8 {
        (self.kind_and_prefix >> 24) as u8
    }

    #[inline]
    const fn prefix_len(self) -> usize {
        (self.kind_and_prefix & 0x00FF_FFFF) as usize
    }

    #[inline]
    fn key<'a>(self, out: &[(&'a str, &'a [u8])]) -> &'a str {
        let s = out[self.idx as usize].0;
        if self.kind() == 1 {
            s
        } else {
            &s[..self.prefix_len()]
        }
    }
}

#[inline]
fn fnv1a_32_str(s: &str) -> u32 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in s.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    ((h >> 32) as u32) ^ (h as u32)
}

struct CollisionSlots<'s> {
    stack: &'s mut [ColSlot],
    heap: Vec<ColSlot>,
    occupied: usize,
}

impl<'s> CollisionSlots<'s> {
    fn new(stack: &'s mut [ColSlot]) -> Self {
        Self {
            stack,
            heap: Vec::new(),
            occupied: 0,
        }
    }

    #[inline]
    fn as_slice(&self) -> &[ColSlot] {
        if self.heap.is_empty() {
            self.stack
        } else {
            &self.heap
        }
    }

    #[inline]
    fn contains_with_hash(&self, out: &[(&str, &[u8])], key: &str, h: u32, want_kind: u8) -> bool {
        let slots = self.as_slice();
        let mask = slots.len() - 1;
        let mut pos = (h as usize) & mask;
        loop {
            let slot = slots[pos];
            let k = slot.kind();
            if k == 0 {
                return false;
            }
            if k == want_kind && slot.hash == h && slot.key(out) == key {
                return true;
            }
            pos = (pos + 1) & mask;
        }
    }

    fn classify_collision(&self, out: &[(&str, &[u8])], key: &str) -> (u8, u32) {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for (i, &b) in key.as_bytes().iter().enumerate() {
            if b == b'/' {
                let prefix_h = ((h >> 32) as u32) ^ (h as u32);
                if self.contains_with_hash(out, &key[..i], prefix_h, 1) {
                    return (2, 0);
                }
            }
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let full_h = ((h >> 32) as u32) ^ (h as u32);
        let slots = self.as_slice();
        let mask = slots.len() - 1;
        let mut pos = (full_h as usize) & mask;
        loop {
            let slot = slots[pos];
            let k = slot.kind();
            if k == 0 {
                break;
            }
            if slot.hash == full_h && slot.key(out) == key {
                return (k, full_h);
            }
            pos = (pos + 1) & mask;
        }
        (0, full_h)
    }

    fn insert_entry_hashed(
        &mut self,
        out: &[(&str, &[u8])],
        key: &str,
        h: u32,
        idx: usize,
        kind: u8,
        prefix_len: usize,
    ) {
        let entry = ColSlot {
            hash: h,
            idx: idx as u32,
            kind_and_prefix: (u32::from(kind) << 24) | (prefix_len as u32),
        };
        let cap = self.as_slice().len();
        if (self.occupied + 1) * 2 > cap {
            let new_cap = cap * 2;
            let mut next = alloc::vec![ColSlot::EMPTY; new_cap];
            let mask = new_cap - 1;
            let mut new_occ = 0usize;
            for &slot in self.as_slice() {
                if slot.kind() != 0 {
                    let mut pos = (slot.hash as usize) & mask;
                    while next[pos].kind() != 0 {
                        pos = (pos + 1) & mask;
                    }
                    next[pos] = slot;
                    new_occ += 1;
                }
            }
            self.heap = next;
            self.occupied = new_occ;
        }

        let slots = if self.heap.is_empty() {
            &mut *self.stack
        } else {
            &mut self.heap
        };
        let mask = slots.len() - 1;
        let mut pos = (h as usize) & mask;
        loop {
            let slot = slots[pos];
            if slot.kind() == 0 {
                slots[pos] = entry;
                self.occupied += 1;
                return;
            }
            if slot.kind() == kind && slot.hash == h && slot.key(out) == key {
                return;
            }
            pos = (pos + 1) & mask;
        }
    }

    fn insert_path_hashed(
        &mut self,
        out: &[(&str, &[u8])],
        key: &str,
        full_h: u32,
        out_idx: usize,
    ) {
        self.insert_entry_hashed(out, key, full_h, out_idx, 1, 0);
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for (i, &b) in key.as_bytes().iter().enumerate() {
            if b == b'/' {
                let prefix_h = ((h >> 32) as u32) ^ (h as u32);
                self.insert_entry_hashed(out, &key[..i], prefix_h, out_idx, 2, i);
            }
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

/// Zero-allocation borrowed variant of [`select_workspace_inputs`] that also writes any
/// validation error directly into reusable `err_out`.
///
/// Returns `true` on success (with `err_out` cleared) or `false` after writing the diagnostic
/// message into `err_out`.
pub fn select_workspace_inputs_ref_into<'a>(
    snap: &'a [(String, String)],
    declared: Option<&str>,
    interactive: bool,
    reserved: &[&str],
    out: &mut Vec<(&'a str, &'a [u8])>,
    err_out: &mut String,
) -> bool {
    out.clear();
    err_out.clear();
    if let Some(raw) = declared {
        if snap.len() <= 16 {
            for line in raw.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let rel = trimmed.strip_prefix("/ram/").unwrap_or(trimmed);
                if !is_safe_workspace_path(rel) {
                    err_out.push_str("invalid declared input path: ");
                    err_out.push_str(rel);
                    return false;
                }
                if reserved.iter().any(|r| paths_collide(rel, r)) {
                    err_out.push_str("reserved workspace path cannot be declared: ");
                    err_out.push_str(rel);
                    return false;
                }
                let mut duplicate = false;
                for &(prev, _) in out.iter() {
                    if prev == rel {
                        duplicate = true;
                        break;
                    }
                    if paths_collide(prev, rel) {
                        err_out.push_str("conflicting declared input path: ");
                        err_out.push_str(rel);
                        return false;
                    }
                }
                if duplicate {
                    continue;
                }
                let mut found = None;
                for (path, body) in snap {
                    let srel = path.strip_prefix("/ram/").unwrap_or(path.as_str());
                    if srel == rel {
                        found = Some((srel, body.as_bytes()));
                        break;
                    }
                }
                let Some((srel, bytes)) = found else {
                    err_out.push_str("declared input not found in /ram: ");
                    err_out.push_str(rel);
                    return false;
                };
                out.push((srel, bytes));
            }
            return true;
        }

        let mut stack_cols = [ColSlot::EMPTY; 512];
        let mut inline_slots = [StrHashSlot::EMPTY; 256];
        let mut heap_slots: Vec<StrHashSlot> = Vec::new();
        let snap_slots: &mut [StrHashSlot] = if snap.len() <= 128 {
            &mut inline_slots
        } else {
            heap_slots.resize(
                (snap.len().max(4) * 2).next_power_of_two(),
                StrHashSlot::EMPTY,
            );
            &mut heap_slots
        };
        let smask = snap_slots.len() - 1;
        for (idx, (path, _)) in snap.iter().enumerate() {
            let rel = path.strip_prefix("/ram/").unwrap_or(path.as_str());
            let h = fnv1a_32_str(rel);
            let mut pos = (h as usize) & smask;
            let mut dup = false;
            while snap_slots[pos].index_plus_1 != 0 {
                let prev_idx = (snap_slots[pos].index_plus_1 - 1) as usize;
                let prev_rel = snap[prev_idx]
                    .0
                    .strip_prefix("/ram/")
                    .unwrap_or(snap[prev_idx].0.as_str());
                if snap_slots[pos].hash == h && prev_rel == rel {
                    dup = true;
                    break;
                }
                pos = (pos + 1) & smask;
            }
            if !dup {
                snap_slots[pos] = StrHashSlot {
                    hash: h,
                    index_plus_1: (idx + 1) as u32,
                };
            }
        }

        let mut seen = CollisionSlots::new(&mut stack_cols);
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let rel = trimmed.strip_prefix("/ram/").unwrap_or(trimmed);
            if !is_safe_workspace_path(rel) {
                err_out.push_str("invalid declared input path: ");
                err_out.push_str(rel);
                return false;
            }
            if reserved.iter().any(|r| paths_collide(rel, r)) {
                err_out.push_str("reserved workspace path cannot be declared: ");
                err_out.push_str(rel);
                return false;
            }
            let (status, full_h) = seen.classify_collision(out, rel);
            if status == 1 {
                continue;
            }
            if status != 0 {
                err_out.push_str("conflicting declared input path: ");
                err_out.push_str(rel);
                return false;
            }
            let mut pos = (full_h as usize) & smask;
            let mut found = None;
            while snap_slots[pos].index_plus_1 != 0 {
                let idx = (snap_slots[pos].index_plus_1 - 1) as usize;
                let (path, body) = &snap[idx];
                let srel = path.strip_prefix("/ram/").unwrap_or(path.as_str());
                if snap_slots[pos].hash == full_h && srel == rel {
                    found = Some((srel, body.as_bytes()));
                    break;
                }
                pos = (pos + 1) & smask;
            }
            let Some((srel, bytes)) = found else {
                err_out.push_str("declared input not found in /ram: ");
                err_out.push_str(rel);
                return false;
            };
            let out_idx = out.len();
            out.push((srel, bytes));
            seen.insert_path_hashed(out, srel, full_h, out_idx);
        }
        return true;
    }

    if interactive {
        return true;
    }

    if snap.len() <= 16 {
        for (path, body) in snap {
            let rel = path.strip_prefix("/ram/").unwrap_or(path.as_str());
            if !is_safe_workspace_path(rel)
                || paths_collide(rel, "apps")
                || reserved.iter().any(|r| paths_collide(rel, r))
            {
                continue;
            }
            if out.iter().any(|&(prev, _)| paths_collide(prev, rel)) {
                continue;
            }
            out.push((rel, body.as_bytes()));
        }
        return true;
    }

    let mut stack_cols = [ColSlot::EMPTY; 512];
    let mut seen = CollisionSlots::new(&mut stack_cols);
    for (path, body) in snap {
        let rel = path.strip_prefix("/ram/").unwrap_or(path.as_str());
        if !is_safe_workspace_path(rel)
            || paths_collide(rel, "apps")
            || reserved.iter().any(|r| paths_collide(rel, r))
        {
            continue;
        }
        let (status, full_h) = seen.classify_collision(out, rel);
        if status != 0 {
            continue;
        }
        let out_idx = out.len();
        out.push((rel, body.as_bytes()));
        seen.insert_path_hashed(out, rel, full_h, out_idx);
    }
    true
}

/// Zero-allocation borrowed variant of [`select_workspace_inputs`], appending selected `(rel, bytes)`
/// slices directly into `out`.
pub fn select_workspace_inputs_ref<'a>(
    snap: &'a [(String, String)],
    declared: Option<&str>,
    interactive: bool,
    reserved: &[&str],
    out: &mut Vec<(&'a str, &'a [u8])>,
) -> Result<(), String> {
    let mut err = String::new();
    if select_workspace_inputs_ref_into(snap, declared, interactive, reserved, out, &mut err) {
        Ok(())
    } else {
        Err(err)
    }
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
    let mut borrowed = Vec::with_capacity(if interactive && declared.is_none() {
        0
    } else {
        snap.len().min(32)
    });
    select_workspace_inputs_ref(snap, declared, interactive, reserved, &mut borrowed)?;
    let mut out = Vec::with_capacity(borrowed.len());
    for (rel, bytes) in borrowed {
        out.push((String::from(rel), bytes.to_vec()));
    }
    Ok(out)
}

#[inline]
fn normalize_ram_stripped(raw: &str) -> &str {
    let t = raw.trim();
    t.strip_prefix("/ram/")
        .or_else(|| t.strip_prefix("ram/"))
        .or_else(|| t.strip_prefix('/'))
        .unwrap_or(t)
}

/// Writes a normalized `/ram/...` virtual filesystem path into caller-owned `out` without
/// allocating a new `String` when `out` has capacity.
pub fn normalize_ram_path_into(raw: &str, out: &mut String) {
    let stripped = normalize_ram_stripped(raw);
    out.clear();
    out.reserve(5 + stripped.len());
    out.push_str("/ram/");
    out.push_str(stripped);
}

/// Normalizes a `/ram/...` virtual filesystem path matching `cranscript::norm_ram_path`.
pub fn normalize_ram_path(raw: &str) -> String {
    let mut out = String::new();
    normalize_ram_path_into(raw, &mut out);
    out
}

fn preflight_ram_writes_impl<E: AsRef<str>, P: AsRef<str>, B: AsRef<str>>(
    existing_paths: &[E],
    writes: &[(P, B)],
    out: &mut Vec<(String, String)>,
) -> Result<(), &'static str> {
    if writes.is_empty() {
        out.clear();
        return Ok(());
    }

    let mut inline_existing = [StrHashSlot::EMPTY; 256];
    let mut heap_existing: Vec<StrHashSlot> = Vec::new();
    let ex_slots: &mut [StrHashSlot] = if existing_paths.len() <= 128 {
        &mut inline_existing
    } else {
        heap_existing.resize(
            (existing_paths.len() * 2).next_power_of_two(),
            StrHashSlot::EMPTY,
        );
        &mut heap_existing
    };
    let ex_mask = ex_slots.len() - 1;
    for (idx, full) in existing_paths.iter().enumerate() {
        if let Some(rel) = full.as_ref().strip_prefix("/ram/") {
            let h = fnv1a_32_str(rel);
            let mut pos = (h as usize) & ex_mask;
            let mut dup = false;
            while ex_slots[pos].index_plus_1 != 0 {
                let prev = (ex_slots[pos].index_plus_1 - 1) as usize;
                if ex_slots[pos].hash == h
                    && existing_paths[prev].as_ref().strip_prefix("/ram/") == Some(rel)
                {
                    dup = true;
                    break;
                }
                pos = (pos + 1) & ex_mask;
            }
            if !dup {
                ex_slots[pos] = StrHashSlot {
                    hash: h,
                    index_plus_1: (idx + 1) as u32,
                };
            }
        }
    }

    let mut inline_planned = [StrHashSlot::EMPTY; 256];
    let mut heap_planned: Vec<StrHashSlot> = Vec::new();
    let pl_slots: &mut [StrHashSlot] = if writes.len() <= 128 {
        &mut inline_planned
    } else {
        heap_planned.resize((writes.len() * 2).next_power_of_two(), StrHashSlot::EMPTY);
        &mut heap_planned
    };
    let pl_mask = pl_slots.len() - 1;

    let mut planned_len = 0usize;
    let mut new_files = 0usize;

    for (raw_path, body) in writes {
        let stripped = normalize_ram_stripped(raw_path.as_ref());
        let body = body.as_ref();
        if stripped.is_empty() {
            out.clear();
            return Err("filename cannot be empty");
        }
        if body.len() > RAM_MAX_FILE_BYTES {
            out.clear();
            return Err("file exceeds 256 KiB /ram limit");
        }

        let h = fnv1a_32_str(stripped);
        let mut ppos = (h as usize) & pl_mask;
        let mut existing_planned = None;
        while pl_slots[ppos].index_plus_1 != 0 {
            let pidx = (pl_slots[ppos].index_plus_1 - 1) as usize;
            if pl_slots[ppos].hash == h && out[pidx].0.strip_prefix("/ram/") == Some(stripped) {
                existing_planned = Some(pidx);
                break;
            }
            ppos = (ppos + 1) & pl_mask;
        }
        if let Some(pidx) = existing_planned {
            out[pidx].1.clear();
            out[pidx].1.push_str(body);
            continue;
        }

        let mut epos = (h as usize) & ex_mask;
        let mut in_existing = false;
        while ex_slots[epos].index_plus_1 != 0 {
            let eidx = (ex_slots[epos].index_plus_1 - 1) as usize;
            if ex_slots[epos].hash == h
                && existing_paths[eidx].as_ref().strip_prefix("/ram/") == Some(stripped)
            {
                in_existing = true;
                break;
            }
            epos = (epos + 1) & ex_mask;
        }
        if !in_existing {
            new_files += 1;
            if existing_paths.len().saturating_add(new_files) > RAM_MAX_FILES {
                out.clear();
                return Err("/ram directory full (max 128 files)");
            }
        }

        if let Some((path_dst, body_dst)) = out.get_mut(planned_len) {
            path_dst.clear();
            path_dst.push_str("/ram/");
            path_dst.push_str(stripped);
            body_dst.clear();
            body_dst.push_str(body);
        } else {
            let mut norm = String::with_capacity(5 + stripped.len());
            norm.push_str("/ram/");
            norm.push_str(stripped);
            out.push((norm, String::from(body)));
        }
        pl_slots[ppos] = StrHashSlot {
            hash: h,
            index_plus_1: (planned_len + 1) as u32,
        };
        planned_len += 1;
    }

    out.truncate(planned_len);
    Ok(())
}

/// Reusable-buffer variant of [`preflight_ram_writes`] accepting borrowed `&str` slices so
/// callers avoid allocating temporary `String` inputs.
pub fn preflight_ram_writes_borrowed_into(
    existing_paths: &[&str],
    writes: &[(&str, &str)],
    out: &mut Vec<(String, String)>,
) -> Result<(), &'static str> {
    preflight_ram_writes_impl(existing_paths, writes, out)
}

/// Reusable-buffer variant of [`preflight_ram_writes`] updating `out` in place.
pub fn preflight_ram_writes_into(
    existing_paths: &[String],
    writes: &[(String, String)],
    out: &mut Vec<(String, String)>,
) -> Result<(), &'static str> {
    preflight_ram_writes_impl(existing_paths, writes, out)
}

/// Preflights a batch of `/ram` writes against existing normalized paths, the `256 KiB` file cap,
/// and the `128` file directory limit before any mutation or build publication occurs.
pub fn preflight_ram_writes(
    existing_paths: &[String],
    writes: &[(String, String)],
) -> Result<Vec<(String, String)>, &'static str> {
    let mut planned: Vec<(String, String)> = Vec::with_capacity(writes.len().min(RAM_MAX_FILES));
    preflight_ram_writes_into(existing_paths, writes, &mut planned)?;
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

fn is_safe_crws_entry_path(path: &str) -> bool {
    if path.is_empty()
        || path.len() > WORKSPACE_MAX_PATH_BYTES
        || path.starts_with('/')
        || !is_control_free_path(path)
        || workspace_path_depth(path) > WORKSPACE_MAX_DEPTH
    {
        return false;
    }
    for seg in path.split('/') {
        if seg.is_empty() || seg == ".." || seg == "." {
            return false;
        }
    }
    true
}

/// Packs validated `(path, data)` entries into a raw `CRWS0001` workspace buffer without
/// allocating, returning total bytes written on success.
pub fn pack_workspace_into(
    files: &[(&str, &[u8])],
    disk: &mut [u8],
) -> Result<usize, &'static str> {
    if disk.len() < 12 {
        return Err("workspace disk too small");
    }
    if files.len() > WORKSPACE_MAX_FILES {
        return Err("workspace exceeds maximum input file limit");
    }
    disk[..8].copy_from_slice(b"CRWS0001");
    disk[8..12].copy_from_slice(&(files.len() as u32).to_le_bytes());
    let mut pos = 12usize;
    for &(rel, data) in files {
        if !is_safe_crws_entry_path(rel) {
            return Err("unsafe workspace input path");
        }
        if data.len() > WORKSPACE_MAX_FILE_BYTES {
            return Err("workspace entry exceeds maximum file size");
        }
        let pb = rel.as_bytes();
        let need = 8usize
            .checked_add(pb.len())
            .and_then(|n| n.checked_add(data.len()))
            .ok_or("workspace size overflow")?;
        let end = pos.checked_add(need).ok_or("workspace size overflow")?;
        if end > disk.len() {
            return Err("workspace exceeds disk capacity");
        }
        disk[pos..pos + 4].copy_from_slice(&(pb.len() as u32).to_le_bytes());
        disk[pos + 4..pos + 8].copy_from_slice(&(data.len() as u32).to_le_bytes());
        pos += 8;
        disk[pos..pos + pb.len()].copy_from_slice(pb);
        pos += pb.len();
        disk[pos..pos + data.len()].copy_from_slice(data);
        pos += data.len();
    }
    Ok(pos)
}

/// Validates and streams all `(path, data)` files from a `CRWS0001` workspace buffer without
/// allocating `Vec<File>` or copying entry payloads.
pub fn scan_workspace_entries<'a, F>(disk: &'a [u8], mut on_file: F) -> Result<(), &'static str>
where
    F: FnMut(usize, &'a str, &'a [u8]),
{
    if disk.get(..8) != Some(b"CRWS0001") {
        return Err("missing workspace header");
    }
    let mut bytes = &disk[8..];
    #[inline]
    fn take<'a>(bytes: &mut &'a [u8], n: usize) -> Result<&'a [u8], &'static str> {
        let (v, rest) = bytes
            .split_at_checked(n)
            .ok_or("truncated workspace output")?;
        *bytes = rest;
        Ok(v)
    }
    #[inline]
    fn word(bytes: &mut &[u8]) -> Result<usize, &'static str> {
        let raw = take(bytes, 4)?;
        Ok(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize)
    }
    let count = word(&mut bytes)?;
    if count > WORKSPACE_MAX_FILES {
        return Err("invalid workspace count");
    }
    let mut stack_paths = [""; 128];
    let mut stack_slots = [StrHashSlot::EMPTY; 256];
    let mut heap_paths: Vec<&'a str> = Vec::new();
    let mut heap_slots: Vec<StrHashSlot> = Vec::new();
    let (seen_paths, seen_slots): (&mut [&'a str], &mut [StrHashSlot]) = if count <= 128 {
        (&mut stack_paths[..count], &mut stack_slots[..])
    } else {
        heap_paths.resize(count, "");
        let slot_cap = count.saturating_mul(2).next_power_of_two();
        heap_slots.resize(slot_cap, StrHashSlot::EMPTY);
        (&mut heap_paths[..], &mut heap_slots[..])
    };
    let mask = seen_slots.len() - 1;
    for idx in 0..count {
        let len = word(&mut bytes)?;
        let size = word(&mut bytes)?;
        if size > WORKSPACE_MAX_FILE_BYTES {
            return Err("workspace entry exceeds maximum file size");
        }
        let path =
            core::str::from_utf8(take(&mut bytes, len)?).map_err(|_| "invalid workspace path")?;
        if !is_safe_crws_entry_path(path) {
            return Err("invalid or duplicate workspace path");
        }
        let h = fnv1a_32_str(path);
        let mut pos = (h as usize) & mask;
        while seen_slots[pos].index_plus_1 != 0 {
            let pidx = (seen_slots[pos].index_plus_1 - 1) as usize;
            if seen_slots[pos].hash == h && seen_paths[pidx] == path {
                return Err("invalid or duplicate workspace path");
            }
            pos = (pos + 1) & mask;
        }
        seen_paths[idx] = path;
        seen_slots[pos] = StrHashSlot {
            hash: h,
            index_plus_1: (idx + 1) as u32,
        };
        let payload = take(&mut bytes, size)?;
        on_file(count, path, payload);
    }
    Ok(())
}

/// Parses validated `CRWS0001` workspace entries into reusable `out`, retaining existing
/// `String` and `Vec<u8>` buffer capacities across repeated invocations.
pub fn parse_workspace_entries_into(disk: &[u8], out: &mut Vec<File>) -> Result<(), &'static str> {
    let mut idx = 0usize;
    let res = scan_workspace_entries(disk, |count, path, payload| {
        if idx == 0 {
            out.reserve(count.saturating_sub(out.len()));
        }
        if let Some((dst_path, dst_bytes)) = out.get_mut(idx) {
            dst_path.clear();
            dst_path.push_str(path);
            dst_bytes.clear();
            dst_bytes.extend_from_slice(payload);
        } else {
            out.push((String::from(path), payload.to_vec()));
        }
        idx += 1;
    });
    if let Err(err) = res {
        out.clear();
        return Err(err);
    }
    out.truncate(idx);
    Ok(())
}

fn append_log_tail_bytes(raw: &[u8], out: &mut String) -> bool {
    if raw.is_empty() {
        return false;
    }
    let mut start = raw.len().saturating_sub(6000);
    while start < raw.len() && (raw[start] & 0xC0) == 0x80 {
        start += 1;
    }
    match core::str::from_utf8(&raw[start..]) {
        Ok(s) => out.push_str(s),
        Err(_) => out.push_str(&String::from_utf8_lossy(&raw[start..])),
    }
    true
}

fn push_log_tail_bytes(raw: &[u8], out: &mut String) -> bool {
    if raw.is_empty() {
        return false;
    }
    out.clear();
    append_log_tail_bytes(raw, out)
}

/// Writes the last 6000 bytes of the guest log into caller-owned `out`, returning `true` when
/// `.vm_log.txt` is present and non-empty.
pub fn log_tail_into(files: &[File], out: &mut String) -> bool {
    let Some(raw) = files
        .iter()
        .find(|(p, _)| p == ".vm_log.txt")
        .map(|(_, data)| data.as_slice())
    else {
        out.clear();
        return false;
    };
    push_log_tail_bytes(raw, out)
}

/// The processes that a session still had when CranOS ended it. `cranos_init.c` writes this line.
pub fn programs_left(files: &[File]) -> Option<&str> {
    let (_, log) = files.iter().find(|(path, _)| path == ".vm_log.txt")?;
    let line = log.rsplit(|&b| b == b'\n').find_map(|line| line.strip_prefix(b"[left] "))?;
    core::str::from_utf8(line).ok()
}

/// Returns the last 6000 bytes of the guest log.
pub fn log_tail(files: &[File]) -> Option<String> {
    let mut out = String::new();
    log_tail_into(files, &mut out).then_some(out)
}

fn push_u64_dec(dst: &mut String, mut n: u64) {
    let mut buf = [0u8; 20];
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        dst.push_str(s);
    }
}

fn format_diag_str(reason: &str, log: Option<&[u8]>) -> String {
    let tail_cap = log.map_or(0, |raw| raw.len().min(6000) + 1);
    let mut out = String::with_capacity(reason.len() + tail_cap);
    out.push_str(reason);
    if let Some(raw) = log
        && !raw.is_empty()
    {
        out.push('\n');
        let _ = append_log_tail_bytes(raw, &mut out);
    }
    out
}

fn format_diag_exit(status: u8, code: u64, log: Option<&[u8]>) -> String {
    let tail_cap = log.map_or(0, |raw| raw.len().min(6000) + 1);
    let mut out = String::with_capacity(48 + tail_cap);
    out.push_str("exit_status=");
    push_u64_dec(&mut out, u64::from(status));
    out.push_str(" shutdown=");
    push_u64_dec(&mut out, code);
    if let Some(raw) = log
        && !raw.is_empty()
    {
        out.push('\n');
        let _ = append_log_tail_bytes(raw, &mut out);
    }
    out
}

fn inspect_workspace_status_and_log<'a>(
    disk: &'a [u8],
) -> Result<(Option<&'a [u8]>, Option<u8>), &'static str> {
    let mut log_slice: Option<&'a [u8]> = None;
    let mut status: Option<u8> = None;
    scan_workspace_entries(disk, |_count, path, payload| {
        if path == ".vm_log.txt" && !payload.is_empty() {
            log_slice = Some(payload);
        } else if path == ".vm_status.txt" {
            status = core::str::from_utf8(payload)
                .ok()
                .and_then(|s| s.trim().parse::<u8>().ok());
        }
    })?;
    Ok((log_slice, status))
}

// Reads the files, the command status and the shutdown code of a guest that shut down.
fn guest_output_for(
    disk: &[u8],
    shutdown: Option<u64>,
    is_ok: impl Fn(u8, u64) -> bool,
    out: &mut Vec<File>,
) -> Result<(), String> {
    let Some(code) = shutdown else {
        let log = inspect_workspace_status_and_log(disk)
            .ok()
            .and_then(|(log, _)| log);
        return Err(format_diag_str("guest interrupted before shutdown", log));
    };
    let (log, status) = inspect_workspace_status_and_log(disk).map_err(String::from)?;
    let Some(status) = status else {
        return Err(format_diag_str("missing or invalid guest status", log));
    };
    if !is_ok(status, code) {
        return Err(format_diag_exit(status, code, log));
    }
    parse_workspace_entries_into(disk, out).map_err(String::from)
}

/// Reusable-buffer variant of [`decode_output`] updating `out` in place when execution succeeds.
pub fn decode_output_into(
    disk: &[u8],
    shutdown: Option<u64>,
    out: &mut Vec<File>,
) -> Result<(), String> {
    guest_output_for(disk, shutdown, |status, code| status == 0 && code == 0, out)
}

/// Validates a completed workspace exchange (`shutdown == Some(0)` + valid `CRWS0001` archive +
/// explicit `.vm_status.txt == 0`). On any failure (timeout, non-zero exit, missing status, or
/// truncated workspace), returns an error preserving available `.vm_log.txt` diagnostics while
/// never publishing partial outputs.
pub fn decode_output(disk: &[u8], shutdown: Option<u64>) -> Result<Vec<File>, String> {
    let mut files = Vec::new();
    decode_output_into(disk, shutdown, &mut files)?;
    Ok(files)
}

/// Reusable-buffer variant of [`decode_application`] updating `out` in place when execution
/// completes with a valid status code.
pub fn decode_application_into(
    disk: &[u8],
    shutdown: Option<u64>,
    out: &mut Vec<File>,
) -> Result<(), String> {
    guest_output_for(
        disk,
        shutdown,
        |status, code| code == if status == 0 { 0 } else { 2 },
        out,
    )
}

/// Reads the result of an installed application. The files of a failed application
/// hold its status and its log. `application_failure` makes the reason from them.
pub fn decode_application(disk: &[u8], shutdown: Option<u64>) -> Result<Vec<File>, String> {
    let mut files = Vec::new();
    decode_application_into(disk, shutdown, &mut files)?;
    Ok(files)
}

/// Formats the failure banner and last log line for a failed application into caller-owned `out`,
/// returning `true` when the container exited with a non-signal failure.
pub fn application_failure_into(label: &str, files: &[File], out: &mut String) -> bool {
    out.clear();
    let Some((_, raw_status)) = files.iter().find(|(path, _)| path == ".vm_status.txt") else {
        return false;
    };
    let trimmed = raw_status.trim_ascii();
    if matches!(trimmed, b"0" | b"130" | b"143") {
        return false;
    }
    let status = String::from_utf8_lossy(trimmed);
    let log_owned: String;
    let last_line = match files
        .iter()
        .find(|(p, _)| p == ".vm_log.txt")
        .map(|(_, data)| data.as_slice())
    {
        Some(raw) if !raw.is_empty() => {
            let mut start = raw.len().saturating_sub(6000);
            while start < raw.len() && (raw[start] & 0xC0) == 0x80 {
                start += 1;
            }
            match core::str::from_utf8(&raw[start..]) {
                Ok(s) => s.lines().rev().map(str::trim).find(|l| !l.is_empty()),
                Err(_) => {
                    log_owned = String::from_utf8_lossy(&raw[start..]).into_owned();
                    log_owned
                        .lines()
                        .rev()
                        .map(str::trim)
                        .find(|l| !l.is_empty())
                }
            }
        }
        _ => None,
    };
    let extra = last_line.map_or(0, |l| 2 + l.len());
    out.reserve(38 + label.len() + status.len() + extra);
    out.push_str("Linux container '");
    out.push_str(label);
    out.push_str("' exited with status ");
    out.push_str(&status);
    if let Some(line) = last_line {
        out.push_str(": ");
        out.push_str(line);
    }
    true
}

/// Names the status of a failed application and the last line of its log. The
/// desktop shows this line. A session that ended by SIGINT or SIGTERM did not fail.
pub fn application_failure(label: &str, files: &[File]) -> Option<String> {
    let mut out = String::new();
    application_failure_into(label, files, &mut out).then_some(out)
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
        let mut elf_count = 0usize;
        let mut has_kernel = kernel.is_none();
        for (name, data) in &files {
            if !is_control_output(name) && data.starts_with(b"\x7fELF") {
                elf_count += 1;
                if !has_kernel && kernel.as_deref() == Some(name.as_str()) {
                    has_kernel = true;
                }
            }
        }
        if !has_kernel {
            return Err("declared kernel output missing");
        }
        self.outputs.clear();
        self.outputs.reserve(elf_count);
        for (name, data) in files {
            if !is_control_output(&name) && data.starts_with(b"\x7fELF") {
                self.outputs.push((name, data));
            }
        }
        self.backend = Some(backend);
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

    /// Visits every pinned `(build_id, artifact_name, byte_len, is_kernel)` tuple without
    /// heap allocation.
    pub fn visit_pinned(&self, mut f: impl FnMut(u64, &str, usize, bool)) {
        for p in &self.pinned {
            for (name, data) in &p.outputs {
                f(
                    p.id,
                    name.as_str(),
                    data.len(),
                    p.kernel.as_deref() == Some(name.as_str()),
                );
            }
        }
    }

    /// Summarizes all currently pinned builds as `(build_id, [(artifact_name, bytes, is_kernel)])`.
    pub fn pinned_summary(&self) -> Vec<PinnedBuildSummary<'_>> {
        let mut out = Vec::with_capacity(self.pinned.len());
        for p in &self.pinned {
            let mut items = Vec::with_capacity(p.outputs.len());
            for (name, data) in &p.outputs {
                items.push((
                    name.as_str(),
                    data.len(),
                    p.kernel.as_deref() == Some(name.as_str()),
                ));
            }
            out.push((p.id, items));
        }
        out
    }

    /// Appends a compact JSON status summary of the active and pinned builds directly into `out`,
    /// preserving any existing prefix in `out` with zero heap allocations.
    pub fn append_status_json_into(&self, out: &mut String) {
        out.push_str("{\"generation\":");
        push_u64_dec(out, self.generation);
        out.push_str(",\"backend\":");
        match self.backend {
            Some(b) => {
                out.push('"');
                out.push_str(b.as_str());
                out.push('"');
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"outputs_count\":");
        push_usize(out, self.outputs.len());
        out.push_str(",\"pinned_count\":");
        push_usize(out, self.pinned.len());
        out.push_str(",\"pinned\":[");
        for (idx, p) in self.pinned.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str("{\"id\":");
            push_u64_dec(out, p.id);
            out.push_str(",\"backend\":\"");
            out.push_str(p.backend.as_str());
            out.push_str("\",\"artifacts\":");
            push_usize(out, p.outputs.len());
            out.push('}');
        }
        out.push_str("]}");
    }

    /// Writes a compact JSON status summary of the active and pinned builds directly into `out`,
    /// clearing `out` first and reusing its buffer capacity.
    pub fn write_status_json_into(&self, out: &mut String) {
        out.clear();
        self.append_status_json_into(out);
    }

    /// Serializes a compact JSON status summary of the active and pinned builds.
    pub fn to_status_json(&self) -> String {
        let mut out = String::with_capacity(96 + self.pinned.len() * 64);
        self.append_status_json_into(&mut out);
        out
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
                NativeToolRole::Compiler => {
                    "compiler build_id must come from native_process backend"
                }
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
