//! Pure-safe offline `Cargo.toml` / `Cargo.lock` parser, host/target split build-graph planner,
//! and content-addressed SHA-256 incremental build cache engine (Track F Stage 3).
//!
//! Designed for CranOS native offline compilation (`#173`, `#7`, `#1`) with `#![no_std]` + `alloc`
//! and zero external TOML dependencies:
//! - Zero-allocation streaming [`parse_lock_packages_iter`] and indexed [`Lockfile`] parser for
//!   `Cargo.lock` v3 and v4,
//! - Pure-safe [`Manifest`] parser for `Cargo.toml` (`[package]`, `[lib]`, `[[bin]]`,
//!   `[dependencies]`, `[build-dependencies]`, `[features]`, workspace inheritance, inline tables,
//!   multi-line arrays, escaped/literal strings, and comments),
//! - Resolver-2 host/target compilation plane separation (`proc-macro`, `build.rs`, and transitive
//!   `[build-dependencies]` on [`CompileTarget::Host`]; target libraries/binaries on
//!   [`CompileTarget::Target`]) so a shared crate compiled for both host and target gets distinct
//!   units with isolated feature sets,
//! - Fixed-point Cargo feature unification (`default`, explicit features, `dep:alias`,
//!   `alias/feat`, and weak `alias?/feat`),
//! - Deterministic Kahn topological wave scheduling with exact cycle reporting,
//! - Domain-separated SHA-256 content-addressed unit cache keys, minimal [`BuildGraph::dirty_cone`]
//!   incremental rebuild sets, zero-allocation [`BuildGraph::find_unit_by_key`] and
//!   [`BuildGraph::wave_slice`] lookups, and concrete [`RustcInvocation`] command synthesis.

#![forbid(unsafe_code)]

use alloc::{
    collections::{BTreeMap, VecDeque},
    string::String,
    vec,
    vec::Vec,
};
use core::fmt;
use sha2::{Digest, Sha256};

/// Maximum accepted byte length for a `Cargo.lock` input (8 MiB).
pub const MAX_LOCK_BYTES: usize = 8 * 1024 * 1024;
/// Maximum accepted byte length for a single `Cargo.toml` manifest (1 MiB).
pub const MAX_MANIFEST_BYTES: usize = 1024 * 1024;
/// Maximum packages accepted in a single `Cargo.lock`.
pub const MAX_LOCK_PACKAGES: usize = 4_096;
/// Maximum compilation units allowed in one planned [`BuildGraph`].
pub const MAX_GRAPH_UNITS: usize = 4_096;
/// Maximum dependencies accepted on a single package manifest or lockfile entry.
pub const MAX_DEPS_PER_PACKAGE: usize = 512;
/// Maximum feature definitions accepted on a single package manifest.
pub const MAX_FEATURES_PER_PACKAGE: usize = 512;

const CACHE_KEY_DOMAIN: &[u8] = b"CRANOS-CARGO-UNIT-V1\0";

/// Fail-closed error returned while parsing manifests/lockfiles or planning a [`BuildGraph`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CargoGraphError {
    /// Input text exceeded its configured safety size ceiling.
    InputTooLarge {
        /// Kind of input (`"Cargo.lock"` or `"Cargo.toml"`).
        kind: &'static str,
        /// Actual input length in bytes.
        len: usize,
        /// Maximum permitted length in bytes.
        max: usize,
    },
    /// Lockfile declared an unsupported format version (only v3 and v4 are supported).
    UnsupportedLockVersion(u32),
    /// Malformed TOML syntax encountered at 1-based line number `line`.
    ParseError {
        /// 1-based line number where the syntax error occurred.
        line: usize,
        /// Human-readable description of the syntax violation.
        message: &'static str,
    },
    /// A required field was missing from a TOML table.
    MissingField {
        /// Name of the table or section.
        section: &'static str,
        /// Name of the missing required field.
        field: &'static str,
    },
    /// A field carried an invalid type or malformed value.
    InvalidField {
        /// 1-based line number of the field assignment.
        line: usize,
        /// Field name.
        field: &'static str,
        /// Description of the validation failure.
        message: &'static str,
    },
    /// A structural cardinality limit was exceeded.
    LimitExceeded {
        /// Name of the bounded resource.
        kind: &'static str,
        /// Configured upper bound.
        limit: usize,
    },
    /// Lockfile contained duplicate `(name, version, source)` package records.
    DuplicatePackage {
        /// Duplicate package name.
        name: String,
        /// Duplicate package version.
        version: String,
    },
    /// A required dependency or root crate was absent from the offline `Cargo.lock`.
    MissingLockPackage {
        /// Requested package name.
        name: String,
        /// Optional version constraint or hint.
        version_hint: Option<String>,
    },
    /// Multiple lockfile versions matched a dependency name without disambiguation.
    AmbiguousLockPackage {
        /// Ambiguous package name.
        name: String,
        /// Number of matching candidates in the lockfile.
        candidates: usize,
    },
    /// A locked package required by the build graph had no manifest provided.
    MissingManifest {
        /// Package name.
        name: String,
        /// Package version.
        version: String,
    },
    /// A requested feature was neither declared in `[features]` nor an optional dependency.
    UnknownFeature {
        /// Owning package name.
        package: String,
        /// Unknown feature identifier.
        feature: String,
    },
    /// A feature rule or manifest referenced an undeclared dependency alias.
    UnknownDependency {
        /// Owning package name.
        package: String,
        /// Missing dependency alias.
        dep: String,
    },
    /// A target binary specified in `BuildPlanConfig::root_bin` was not found in the manifest.
    UnknownBinTarget {
        /// Owning package name.
        package: String,
        /// Requested binary target name.
        bin: String,
    },
    /// Dependency graph contained a cycle; `cycle` lists the exact closed cycle chain.
    DependencyCycle {
        /// Ordered chain of unit labels starting and ending with the repeated unit.
        cycle: Vec<String>,
    },
}

impl fmt::Display for CargoGraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InputTooLarge { kind, len, max } => {
                write!(f, "{kind} size {len} exceeds maximum {max} bytes")
            }
            Self::UnsupportedLockVersion(v) => {
                write!(f, "unsupported Cargo.lock version {v} (expected 3 or 4)")
            }
            Self::ParseError { line, message } => {
                write!(f, "TOML parse error on line {line}: {message}")
            }
            Self::MissingField { section, field } => {
                write!(f, "missing required field '{field}' in [{section}]")
            }
            Self::InvalidField {
                line,
                field,
                message,
            } => write!(f, "invalid field '{field}' on line {line}: {message}"),
            Self::LimitExceeded { kind, limit } => {
                write!(f, "{kind} count exceeded limit {limit}")
            }
            Self::DuplicatePackage { name, version } => {
                write!(f, "duplicate lockfile package {name} {version}")
            }
            Self::MissingLockPackage { name, version_hint } => match version_hint {
                Some(v) => write!(f, "package '{name} {v}' not found in Cargo.lock"),
                None => write!(f, "package '{name}' not found in Cargo.lock"),
            },
            Self::AmbiguousLockPackage { name, candidates } => {
                write!(
                    f,
                    "package '{name}' has {candidates} matching versions in Cargo.lock"
                )
            }
            Self::MissingManifest { name, version } => {
                write!(f, "manifest missing for locked package {name} {version}")
            }
            Self::UnknownFeature { package, feature } => {
                write!(f, "unknown feature '{feature}' on package '{package}'")
            }
            Self::UnknownDependency { package, dep } => {
                write!(f, "unknown dependency '{dep}' on package '{package}'")
            }
            Self::UnknownBinTarget { package, bin } => {
                write!(f, "unknown [[bin]] target '{bin}' on package '{package}'")
            }
            Self::DependencyCycle { cycle } => {
                write!(f, "dependency cycle detected: {}", cycle.join(" -> "))
            }
        }
    }
}

impl core::error::Error for CargoGraphError {}

/// Dense identifier of one planned compilation unit inside a [`BuildGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct UnitId(pub u32);

impl UnitId {
    /// Returns the unit index as `usize`.
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Stable `(name, version)` package key.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PackageId {
    /// Package name as declared in `Cargo.toml` / `Cargo.lock`.
    pub name: String,
    /// Package semantic version string.
    pub version: String,
}

impl PackageId {
    /// Constructs a new [`PackageId`].
    pub fn new(name: &str, version: &str) -> Self {
        Self {
            name: String::from(name),
            version: String::from(version),
        }
    }
}

/// Compilation target plane separating host build/macro execution from the CranOS target.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CompileTarget {
    /// Compiled for the build host (`proc-macro`, `build.rs`, and `[build-dependencies]`).
    Host,
    /// Compiled for the CranOS target triple (e.g. `x86_64-unknown-cranos`).
    Target,
}

impl CompileTarget {
    /// Returns `"host"` or `"target"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Host => "host",
            Self::Target => "target",
        }
    }
}

/// Rust compilation artifact kind for a single [`BuildUnit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum UnitKind {
    /// Library crate (`--crate-type rlib`).
    Lib,
    /// Procedural macro dynamic library (`--crate-type proc-macro`, always [`CompileTarget::Host`]).
    ProcMacro,
    /// Package `build.rs` script executable (`--crate-type bin`, always [`CompileTarget::Host`]).
    BuildScript,
    /// Executable binary target (`--crate-type bin`, [`CompileTarget::Target`]).
    Bin,
}

impl UnitKind {
    /// Returns the `--crate-type` value passed to `rustc`.
    pub const fn rustc_crate_type(self) -> &'static str {
        match self {
            Self::Lib => "rlib",
            Self::ProcMacro => "proc-macro",
            Self::BuildScript | Self::Bin => "bin",
        }
    }

    /// Returns a canonical label for diagnostics and hashing.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lib => "lib",
            Self::ProcMacro => "proc-macro",
            Self::BuildScript => "build-script",
            Self::Bin => "bin",
        }
    }
}

/// Zero-copy parsed dependency reference inside a `Cargo.lock` `dependencies = [...]` entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LockDepRef<'a> {
    /// Referenced crate package name.
    pub name: &'a str,
    /// Optional explicit version disambiguator (present when multiple versions exist in lockfile).
    pub version: Option<&'a str>,
    /// Optional explicit source URI disambiguator (e.g. `"registry+https://..."`).
    pub source: Option<&'a str>,
}

/// Zero-copy view of one `[[package]]` record streamed directly from a `Cargo.lock` buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LockPackageView<'a> {
    /// Package name.
    pub name: &'a str,
    /// Package version.
    pub version: &'a str,
    /// Optional source URI (`None` for local path/workspace packages).
    pub source: Option<&'a str>,
    /// Optional 64-hex SHA-256 checksum (`None` for local/git packages).
    pub checksum: Option<&'a str>,
    deps_inner: &'a str,
    deps_start_line: usize,
}

impl<'a> LockPackageView<'a> {
    /// Returns a zero-allocation iterator over the package's `dependencies = [...]` entries.
    pub const fn iter_deps(&self) -> LockDepIter<'a> {
        LockDepIter {
            src: self.deps_inner,
            pos: 0,
            line: self.deps_start_line,
            done: self.deps_inner.is_empty(),
        }
    }
}

/// Zero-allocation iterator over [`LockDepRef`] entries inside one `[[package]]` block.
#[derive(Clone, Debug)]
pub struct LockDepIter<'a> {
    src: &'a str,
    pos: usize,
    line: usize,
    done: bool,
}

impl<'a> Iterator for LockDepIter<'a> {
    type Item = Result<LockDepRef<'a>, CargoGraphError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let bytes = self.src.as_bytes();
        while self.pos < bytes.len() {
            let b = bytes[self.pos];
            if b == b' ' || b == b'\t' || b == b'\r' || b == b',' {
                self.pos += 1;
            } else if b == b'\n' {
                self.pos += 1;
                self.line += 1;
            } else if b == b'#' {
                while self.pos < bytes.len() && bytes[self.pos] != b'\n' {
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
        if self.pos >= bytes.len() {
            self.done = true;
            return None;
        }
        let quote = bytes[self.pos];
        if quote != b'"' && quote != b'\'' {
            self.done = true;
            return Some(Err(CargoGraphError::ParseError {
                line: self.line,
                message: "expected quoted string inside lockfile dependencies array",
            }));
        }
        let start = self.pos + 1;
        self.pos = start;
        let mut end = None;
        while self.pos < bytes.len() {
            let b = bytes[self.pos];
            if b == b'\n' {
                break;
            }
            if quote == b'"' && b == b'\\' {
                self.pos = self.pos.saturating_add(2);
                continue;
            }
            if b == quote {
                end = Some(self.pos);
                self.pos += 1;
                break;
            }
            self.pos += 1;
        }
        let Some(end_idx) = end else {
            self.done = true;
            return Some(Err(CargoGraphError::ParseError {
                line: self.line,
                message: "unterminated string in lockfile dependencies array",
            }));
        };
        let raw = &self.src[start..end_idx];
        Some(parse_lock_dep_spec(raw, self.line))
    }
}

/// Zero-allocation streaming iterator over `[[package]]` entries in a `Cargo.lock` (v3/v4) buffer.
#[derive(Clone, Debug)]
pub struct LockPackageIter<'a> {
    src: &'a str,
    pos: usize,
    line: usize,
    version: u32,
    yielded: usize,
    failed: bool,
}

impl<'a> LockPackageIter<'a> {
    /// Returns the detected lockfile format version (`3` or `4`).
    pub const fn format_version(&self) -> u32 {
        self.version
    }
}

/// Creates a zero-allocation streaming iterator over all `[[package]]` blocks in `Cargo.lock`.
pub fn parse_lock_packages_iter(src: &str) -> Result<LockPackageIter<'_>, CargoGraphError> {
    if src.len() > MAX_LOCK_BYTES {
        return Err(CargoGraphError::InputTooLarge {
            kind: "Cargo.lock",
            len: src.len(),
            max: MAX_LOCK_BYTES,
        });
    }
    let mut pos = 0usize;
    let mut line = 1usize;
    let mut version = 3u32;

    // Scan optional top-level header (comments + `version = 3|4`) until first `[[...]]` or `[...]`.
    while pos < src.len() {
        let line_start = pos;
        let line_end = find_line_end(src, pos);
        let raw_line = &src[line_start..line_end];
        let trimmed = strip_comment_outside_strings(raw_line).trim();
        if trimmed.is_empty() {
            pos = advance_past_newline(src, line_end);
            line += 1;
            continue;
        }
        if trimmed.starts_with('[') {
            break;
        }
        if let Some((k, v)) = split_key_value(trimmed) {
            if k == "version" {
                let parsed_ver =
                    v.trim()
                        .parse::<u32>()
                        .map_err(|_| CargoGraphError::InvalidField {
                            line,
                            field: "version",
                            message: "expected integer Cargo.lock version",
                        })?;
                if parsed_ver != 3 && parsed_ver != 4 {
                    return Err(CargoGraphError::UnsupportedLockVersion(parsed_ver));
                }
                version = parsed_ver;
            } else {
                return Err(CargoGraphError::ParseError {
                    line,
                    message: "unexpected top-level key in Cargo.lock",
                });
            }
        } else {
            return Err(CargoGraphError::ParseError {
                line,
                message: "malformed top-level line in Cargo.lock",
            });
        }
        pos = advance_past_newline(src, line_end);
        line += 1;
    }

    Ok(LockPackageIter {
        src,
        pos,
        line,
        version,
        yielded: 0,
        failed: false,
    })
}

impl<'a> Iterator for LockPackageIter<'a> {
    type Item = Result<LockPackageView<'a>, CargoGraphError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.failed {
            return None;
        }
        // Advance to next `[[package]]` header, skipping blank lines/comments and trailing
        // `[metadata]` sections (present in some lockfiles).
        let mut in_package = false;
        while self.pos < self.src.len() {
            let line_start = self.pos;
            let line_end = find_line_end(self.src, self.pos);
            let trimmed = strip_comment_outside_strings(&self.src[line_start..line_end]).trim();
            self.pos = advance_past_newline(self.src, line_end);
            self.line += 1;
            if trimmed.is_empty() {
                continue;
            }
            if trimmed == "[[package]]" {
                in_package = true;
                break;
            }
            if trimmed == "[metadata]" || trimmed == "[patch.unused]" {
                // Skip optional Cargo.lock auxiliary tables until next header or EOF.
                while self.pos < self.src.len() {
                    let peek_end = find_line_end(self.src, self.pos);
                    let peek = strip_comment_outside_strings(&self.src[self.pos..peek_end]).trim();
                    if peek.starts_with('[') {
                        break;
                    }
                    self.pos = advance_past_newline(self.src, peek_end);
                    self.line += 1;
                }
                continue;
            }
            self.failed = true;
            return Some(Err(CargoGraphError::ParseError {
                line: self.line.saturating_sub(1),
                message: "expected [[package]] header in Cargo.lock",
            }));
        }

        if !in_package {
            return None;
        }

        self.yielded += 1;
        if self.yielded > MAX_LOCK_PACKAGES {
            self.failed = true;
            return Some(Err(CargoGraphError::LimitExceeded {
                kind: "Cargo.lock packages",
                limit: MAX_LOCK_PACKAGES,
            }));
        }

        let mut name: Option<&'a str> = None;
        let mut version: Option<&'a str> = None;
        let mut source: Option<&'a str> = None;
        let mut checksum: Option<&'a str> = None;
        let mut deps_inner: &'a str = "";
        let mut deps_start_line: usize = self.line;

        while self.pos < self.src.len() {
            let line_start = self.pos;
            let line_end = find_line_end(self.src, self.pos);
            let raw_line = &self.src[line_start..line_end];
            let trimmed = strip_comment_outside_strings(raw_line).trim();
            if trimmed.is_empty() {
                self.pos = advance_past_newline(self.src, line_end);
                self.line += 1;
                continue;
            }
            if trimmed.starts_with('[') {
                // Next section header begins here; leave `self.pos` pointing at it.
                break;
            }
            let cur_line = self.line;
            let Some((key, val_after_eq)) = split_key_value_offsets(self.src, line_start, line_end)
            else {
                self.failed = true;
                return Some(Err(CargoGraphError::ParseError {
                    line: cur_line,
                    message: "malformed key/value assignment inside [[package]]",
                }));
            };

            match key {
                "name" | "version" | "source" | "checksum" => {
                    let val_trim =
                        strip_comment_outside_strings(&self.src[val_after_eq..line_end]).trim();
                    let parsed = match parse_borrowed_toml_string(val_trim, cur_line) {
                        Ok(s) => s,
                        Err(e) => {
                            self.failed = true;
                            return Some(Err(e));
                        }
                    };
                    match key {
                        "name" => name = Some(parsed),
                        "version" => version = Some(parsed),
                        "source" => source = Some(parsed),
                        "checksum" => {
                            if !is_valid_sha256_hex(parsed) {
                                self.failed = true;
                                return Some(Err(CargoGraphError::InvalidField {
                                    line: cur_line,
                                    field: "checksum",
                                    message: "expected 64-character lowercase/uppercase hex SHA-256",
                                }));
                            }
                            checksum = Some(parsed);
                        }
                        _ => {}
                    }
                    self.pos = advance_past_newline(self.src, line_end);
                    self.line += 1;
                }
                "dependencies" => {
                    let scan = scan_bracketed_array_slice(self.src, val_after_eq, cur_line);
                    match scan {
                        Ok((inner, next_pos, next_line)) => {
                            deps_inner = inner;
                            deps_start_line = cur_line;
                            self.pos = next_pos;
                            self.line = next_line;
                        }
                        Err(e) => {
                            self.failed = true;
                            return Some(Err(e));
                        }
                    }
                }
                _ => {
                    // Forward-compatible handling for unknown fields inside [[package]] (e.g.
                    // `replace`), consuming multi-line arrays if present.
                    let val_trim =
                        strip_comment_outside_strings(&self.src[val_after_eq..line_end]).trim();
                    if val_trim.starts_with('[') {
                        match scan_bracketed_array_slice(self.src, val_after_eq, cur_line) {
                            Ok((_, next_pos, next_line)) => {
                                self.pos = next_pos;
                                self.line = next_line;
                            }
                            Err(e) => {
                                self.failed = true;
                                return Some(Err(e));
                            }
                        }
                    } else {
                        self.pos = advance_past_newline(self.src, line_end);
                        self.line += 1;
                    }
                }
            }
        }

        let Some(pkg_name) = name else {
            self.failed = true;
            return Some(Err(CargoGraphError::MissingField {
                section: "package",
                field: "name",
            }));
        };
        let Some(pkg_version) = version else {
            self.failed = true;
            return Some(Err(CargoGraphError::MissingField {
                section: "package",
                field: "version",
            }));
        };
        if pkg_name.is_empty() || pkg_version.is_empty() {
            self.failed = true;
            return Some(Err(CargoGraphError::InvalidField {
                line: self.line.saturating_sub(1),
                field: "name/version",
                message: "lockfile package name and version must be non-empty",
            }));
        }

        Some(Ok(LockPackageView {
            name: pkg_name,
            version: pkg_version,
            source,
            checksum,
            deps_inner,
            deps_start_line,
        }))
    }
}

/// Owned, indexed representation of one locked package inside a parsed [`Lockfile`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LockPackage<'a> {
    /// Package name.
    pub name: &'a str,
    /// Package semantic version.
    pub version: &'a str,
    /// Optional source URI (`None` for local workspace/path crates).
    pub source: Option<&'a str>,
    /// Optional 64-hex SHA-256 package checksum.
    pub checksum: Option<&'a str>,
    /// Locked dependency references declared by this package.
    pub dependencies: Vec<LockDepRef<'a>>,
}

/// Validated, sorted offline `Cargo.lock` (v3/v4) package index.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lockfile<'a> {
    version: u32,
    packages: Vec<LockPackage<'a>>,
}

impl<'a> Lockfile<'a> {
    /// Parses and validates an entire `Cargo.lock` (v3/v4) file into a sorted package index.
    pub fn parse(src: &'a str) -> Result<Self, CargoGraphError> {
        let mut iter = parse_lock_packages_iter(src)?;
        let version = iter.format_version();
        let est_pkgs = (src.len() / 160).clamp(8, MAX_LOCK_PACKAGES);
        let mut packages: Vec<LockPackage<'a>> = Vec::with_capacity(est_pkgs);

        let mut sorted = true;
        for pkg_res in &mut iter {
            let view = pkg_res?;
            let mut deps = Vec::new();
            if !view.deps_inner.is_empty() {
                let est_deps = view
                    .deps_inner
                    .bytes()
                    .filter(|&b| b == b'\n')
                    .count()
                    .max(1);
                deps.reserve(est_deps.min(MAX_DEPS_PER_PACKAGE));
            }
            for dep_res in view.iter_deps() {
                if deps.len() >= MAX_DEPS_PER_PACKAGE {
                    return Err(CargoGraphError::LimitExceeded {
                        kind: "lockfile package dependencies",
                        limit: MAX_DEPS_PER_PACKAGE,
                    });
                }
                deps.push(dep_res?);
            }
            if sorted && let Some(prev) = packages.last() {
                match prev
                    .name
                    .cmp(view.name)
                    .then_with(|| prev.version.cmp(view.version))
                    .then_with(|| prev.source.cmp(&view.source))
                {
                    core::cmp::Ordering::Less => {}
                    core::cmp::Ordering::Equal => {
                        return Err(CargoGraphError::DuplicatePackage {
                            name: String::from(view.name),
                            version: String::from(view.version),
                        });
                    }
                    core::cmp::Ordering::Greater => sorted = false,
                }
            }
            packages.push(LockPackage {
                name: view.name,
                version: view.version,
                source: view.source,
                checksum: view.checksum,
                dependencies: deps,
            });
        }

        if !sorted {
            packages.sort_unstable_by(|a, b| {
                a.name
                    .cmp(b.name)
                    .then_with(|| a.version.cmp(b.version))
                    .then_with(|| a.source.cmp(&b.source))
            });

            for pair in packages.windows(2) {
                if pair[0].name == pair[1].name
                    && pair[0].version == pair[1].version
                    && pair[0].source == pair[1].source
                {
                    return Err(CargoGraphError::DuplicatePackage {
                        name: String::from(pair[0].name),
                        version: String::from(pair[0].version),
                    });
                }
            }
        }

        Ok(Self { version, packages })
    }

    /// Returns the lockfile format version (`3` or `4`).
    pub const fn format_version(&self) -> u32 {
        self.version
    }

    /// Returns all locked packages sorted canonically by `(name, version, source)`.
    pub fn packages(&self) -> &[LockPackage<'a>] {
        &self.packages
    }

    /// Looks up a locked package index by `name` and optional `(version, source)` disambiguators
    /// using binary search with zero heap allocations.
    pub fn find_package(
        &self,
        name: &str,
        version: Option<&str>,
        source: Option<&str>,
    ) -> Result<usize, CargoGraphError> {
        let start = self.packages.partition_point(|p| p.name < name);
        let mut matched: Option<usize> = None;
        let mut count = 0usize;
        let mut i = start;
        while i < self.packages.len() && self.packages[i].name == name {
            let p = &self.packages[i];
            let ver_ok = version.is_none_or(|v| p.version == v);
            let src_ok = source.is_none_or(|s| p.source == Some(s));
            if ver_ok && src_ok {
                matched = Some(i);
                count += 1;
            }
            i += 1;
        }
        match (count, matched) {
            (1, Some(idx)) => Ok(idx),
            (0, _) => Err(CargoGraphError::MissingLockPackage {
                name: String::from(name),
                version_hint: version.map(String::from),
            }),
            (n, _) => Err(CargoGraphError::AmbiguousLockPackage {
                name: String::from(name),
                candidates: n,
            }),
        }
    }
}

/// Workspace-inherited defaults parsed from `[workspace.package]` in the root `Cargo.toml`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkspaceDefaults {
    /// Inherited package version (`version.workspace = true`).
    pub version: String,
    /// Inherited Rust edition (`edition.workspace = true`).
    pub edition: String,
}

impl Default for WorkspaceDefaults {
    fn default() -> Self {
        Self {
            version: String::from("0.0.0"),
            edition: String::from("2021"),
        }
    }
}

/// Reusable scratch storage for single-pass TOML manifest and workspace-defaults parsing
/// ([`parse_workspace_defaults_into`], [`Manifest::parse_into`], [`Manifest::parse_with_scratch`]).
#[derive(Clone, Debug, Default)]
pub struct CargoTomlScratch {
    cur_section: String,
    key_buf: String,
    val_buf: String,
    inline_key: String,
    str_pool: Vec<String>,
    dep_pool: Vec<ManifestDep>,
    bin_pool: Vec<BinTarget>,
    vec_pool: Vec<Vec<String>>,
}

impl CargoTomlScratch {
    /// Creates empty reusable TOML parser scratch buffers.
    pub const fn new() -> Self {
        Self {
            cur_section: String::new(),
            key_buf: String::new(),
            val_buf: String::new(),
            inline_key: String::new(),
            str_pool: Vec::new(),
            dep_pool: Vec::new(),
            bin_pool: Vec::new(),
            vec_pool: Vec::new(),
        }
    }

    #[inline]
    fn take_string(&mut self) -> String {
        if let Some(mut s) = self.str_pool.pop() {
            s.clear();
            s
        } else {
            String::new()
        }
    }

    #[inline]
    fn recycle_string(&mut self, mut s: String) {
        if self.str_pool.len() < 256 && s.capacity() > 0 {
            s.clear();
            self.str_pool.push(s);
        }
    }

    #[inline]
    fn take_vec_string(&mut self) -> Vec<String> {
        self.vec_pool.pop().unwrap_or_default()
    }

    fn recycle_vec_string(&mut self, mut v: Vec<String>) {
        for s in v.drain(..) {
            self.recycle_string(s);
        }
        if self.vec_pool.len() < 128 && v.capacity() > 0 {
            self.vec_pool.push(v);
        }
    }

    fn take_dep(&mut self, alias: &str) -> ManifestDep {
        if let Some(mut dep) = self.dep_pool.pop() {
            dep.alias.clear();
            dep.alias.push_str(alias);
            dep.package.clear();
            dep.package.push_str(alias);
            if let Some(v) = dep.version.take() {
                self.recycle_string(v);
            }
            if let Some(p) = dep.path.take() {
                self.recycle_string(p);
            }
            for s in dep.features.drain(..) {
                self.recycle_string(s);
            }
            dep.default_features = true;
            dep.optional = false;
            dep
        } else {
            ManifestDep {
                alias: String::from(alias),
                package: String::from(alias),
                version: None,
                path: None,
                features: Vec::new(),
                default_features: true,
                optional: false,
            }
        }
    }

    fn recycle_dep(&mut self, mut dep: ManifestDep) {
        dep.alias.clear();
        dep.package.clear();
        if let Some(v) = dep.version.take() {
            self.recycle_string(v);
        }
        if let Some(p) = dep.path.take() {
            self.recycle_string(p);
        }
        for s in dep.features.drain(..) {
            self.recycle_string(s);
        }
        if self.dep_pool.len() < 128 {
            self.dep_pool.push(dep);
        }
    }

    fn take_bin(&mut self) -> BinTarget {
        if let Some(mut bin) = self.bin_pool.pop() {
            bin.name.clear();
            bin.path.clear();
            for s in bin.required_features.drain(..) {
                self.recycle_string(s);
            }
            bin
        } else {
            BinTarget {
                name: String::new(),
                path: String::new(),
                required_features: Vec::new(),
            }
        }
    }

    fn recycle_bin(&mut self, mut bin: BinTarget) {
        bin.name.clear();
        bin.path.clear();
        for s in bin.required_features.drain(..) {
            self.recycle_string(s);
        }
        if self.bin_pool.len() < 32 {
            self.bin_pool.push(bin);
        }
    }
}

/// Parses `[workspace.package]` defaults (`version`, `edition`) from a workspace root `Cargo.toml`
/// directly into `out` using `scratch`, performing zero steady-state heap allocations once warmed.
pub fn parse_workspace_defaults_into(
    src: &str,
    out: &mut WorkspaceDefaults,
    scratch: &mut CargoTomlScratch,
) -> Result<(), CargoGraphError> {
    if src.len() > MAX_MANIFEST_BYTES {
        return Err(CargoGraphError::InputTooLarge {
            kind: "Cargo.toml",
            len: src.len(),
            max: MAX_MANIFEST_BYTES,
        });
    }
    out.version.clear();
    out.version.push_str("0.0.0");
    out.edition.clear();
    out.edition.push_str("2021");

    parse_toml_stream(src, scratch, |section, _bin_idx, key, cur, line, sc| {
        if section == "workspace.package" {
            match key {
                "version" => cur.read_string_into(&mut out.version, line, "version")?,
                "edition" => cur.read_string_into(&mut out.edition, line, "edition")?,
                _ => cur.skip_validate_value()?,
            }
        } else {
            let _ = sc;
            cur.skip_validate_value()?;
        }
        Ok(())
    })
}

/// Parses `[workspace.package]` defaults (`version`, `edition`) from a workspace root `Cargo.toml`.
pub fn parse_workspace_defaults(src: &str) -> Result<WorkspaceDefaults, CargoGraphError> {
    let mut defaults = WorkspaceDefaults::default();
    let mut scratch = CargoTomlScratch::new();
    parse_workspace_defaults_into(src, &mut defaults, &mut scratch)?;
    Ok(defaults)
}

/// Parsed `[lib]` section metadata from a `Cargo.toml` manifest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LibTarget {
    /// Explicit crate name override (if omitted, defaults to package name with `-` -> `_`).
    pub name: Option<String>,
    /// Source file path relative to package root (defaults to `"src/lib.rs"`).
    pub path: String,
    /// `true` when `proc-macro = true` is set.
    pub proc_macro: bool,
    /// Explicit `crate-type = [...]` list (empty implies standard `rlib` or `proc-macro`).
    pub crate_types: Vec<String>,
}

impl Default for LibTarget {
    fn default() -> Self {
        Self {
            name: None,
            path: String::from("src/lib.rs"),
            proc_macro: false,
            crate_types: Vec::new(),
        }
    }
}

/// Parsed `[[bin]]` target entry from a `Cargo.toml` manifest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BinTarget {
    /// Binary target name.
    pub name: String,
    /// Source file path relative to package root.
    pub path: String,
    /// Features listed in `required-features = [...]`.
    pub required_features: Vec<String>,
}

/// Build script configuration declared via `package.build`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BuildScriptConfig {
    /// Automatic discovery (`build.rs` present if caller reports `has_default_build_rs`).
    Auto,
    /// Explicitly disabled (`build = false`).
    Disabled,
    /// Explicit custom script path (`build = "custom_build.rs"`).
    Path(String),
}

/// One dependency entry parsed from `[dependencies]` or `[build-dependencies]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ManifestDep {
    /// Dependency key / alias used in Rust code (`--extern <alias>=...`) and `[features]`.
    pub alias: String,
    /// Actual crate package name (`package = "..."` override or equal to `alias`).
    pub package: String,
    /// Optional version requirement string.
    pub version: Option<String>,
    /// Optional local path dependency.
    pub path: Option<String>,
    /// Explicitly requested features on this dependency.
    pub features: Vec<String>,
    /// Whether this dependency's `"default"` feature is enabled (`true` unless set to `false`).
    pub default_features: bool,
    /// Whether this dependency is optional (activated only by a feature rule).
    pub optional: bool,
}

/// Parsed subset of a `Cargo.toml` manifest sufficient for offline host/target build planning.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Manifest {
    /// Package name (`[package].name`).
    pub name: String,
    /// Package version (`[package].version`).
    pub version: String,
    /// Rust edition (`"2015"`, `"2018"`, `"2021"`, or `"2024"`).
    pub edition: String,
    /// Build script policy (`Auto`, `Disabled`, or explicit path).
    pub build_script: BuildScriptConfig,
    /// Optional `[lib]` target metadata.
    pub lib: Option<LibTarget>,
    /// Declared `[[bin]]` targets.
    pub bins: Vec<BinTarget>,
    /// Normal `[dependencies]` sorted by alias.
    pub dependencies: Vec<ManifestDep>,
    /// Host `[build-dependencies]` sorted by alias.
    pub build_dependencies: Vec<ManifestDep>,
    /// Feature table mapping feature name -> list of feature activation directives.
    pub features: BTreeMap<String, Vec<String>>,
}

impl Default for Manifest {
    fn default() -> Self {
        Self {
            name: String::new(),
            version: String::new(),
            edition: String::new(),
            build_script: BuildScriptConfig::Auto,
            lib: None,
            bins: Vec::new(),
            dependencies: Vec::new(),
            build_dependencies: Vec::new(),
            features: BTreeMap::new(),
        }
    }
}

impl Manifest {
    /// Parses a `Cargo.toml` manifest using optional [`WorkspaceDefaults`] for `.workspace = true`
    /// inherited fields.
    pub fn parse(
        src: &str,
        workspace: Option<&WorkspaceDefaults>,
    ) -> Result<Self, CargoGraphError> {
        let mut scratch = CargoTomlScratch::new();
        Self::parse_with_scratch(src, workspace, &mut scratch)
    }

    /// Parses a `Cargo.toml` manifest reusing single-pass scratch buffers in `scratch`.
    pub fn parse_with_scratch(
        src: &str,
        workspace: Option<&WorkspaceDefaults>,
        scratch: &mut CargoTomlScratch,
    ) -> Result<Self, CargoGraphError> {
        let mut out = Self::default();
        out.parse_into(src, workspace, scratch)?;
        Ok(out)
    }

    /// Parses `src` into `self` reusing existing buffer capacities in `self` and `scratch`.
    pub fn parse_into(
        &mut self,
        src: &str,
        workspace: Option<&WorkspaceDefaults>,
        scratch: &mut CargoTomlScratch,
    ) -> Result<(), CargoGraphError> {
        if src.len() > MAX_MANIFEST_BYTES {
            return Err(CargoGraphError::InputTooLarge {
                kind: "Cargo.toml",
                len: src.len(),
                max: MAX_MANIFEST_BYTES,
            });
        }

        self.name.clear();
        self.version.clear();
        self.edition.clear();
        self.build_script = BuildScriptConfig::Auto;
        if let Some(lib) = self.lib.as_mut() {
            if let Some(n) = lib.name.take() {
                scratch.recycle_string(n);
            }
            lib.path.clear();
            lib.proc_macro = false;
            for ct in lib.crate_types.drain(..) {
                scratch.recycle_string(ct);
            }
        }
        let mut has_lib = false;
        let mut has_name = false;
        let mut has_version = false;
        let mut has_edition = false;

        for bin in self.bins.drain(..) {
            scratch.recycle_bin(bin);
        }
        for dep in self.dependencies.drain(..) {
            scratch.recycle_dep(dep);
        }
        for dep in self.build_dependencies.drain(..) {
            scratch.recycle_dep(dep);
        }
        let prev_features = core::mem::take(&mut self.features);
        for (k, v) in prev_features {
            scratch.recycle_string(k);
            scratch.recycle_vec_string(v);
        }

        parse_toml_stream(src, scratch, |section, bin_index, key, cur, line, sc| {
            if section == "package" {
                match key {
                    "name" => {
                        cur.read_string_into(&mut self.name, line, "name")?;
                        has_name = true;
                    }
                    "version" => {
                        cur.read_string_into(&mut self.version, line, "version")?;
                        has_version = true;
                    }
                    "version.workspace" => {
                        if cur.read_bool(line, "version.workspace")? {
                            self.version.clear();
                            if let Some(ws) = workspace {
                                self.version.push_str(&ws.version);
                            } else {
                                self.version.push_str("0.0.0");
                            }
                            has_version = true;
                        }
                    }
                    "edition" => {
                        cur.read_string_into(&mut self.edition, line, "edition")?;
                        has_edition = true;
                    }
                    "edition.workspace" => {
                        if cur.read_bool(line, "edition.workspace")? {
                            self.edition.clear();
                            if let Some(ws) = workspace {
                                self.edition.push_str(&ws.edition);
                            } else {
                                self.edition.push_str("2021");
                            }
                            has_edition = true;
                        }
                    }
                    "build" => {
                        self.build_script = cur.read_build_script(line, sc)?;
                    }
                    _ => cur.skip_validate_value()?,
                }
            } else if section == "lib" {
                if !has_lib {
                    has_lib = true;
                    let target = self.lib.get_or_insert_with(LibTarget::default);
                    target.path.clear();
                    target.path.push_str("src/lib.rs");
                }
                let target = self.lib.as_mut().unwrap();
                match key {
                    "name" => {
                        let mut s = target.name.take().unwrap_or_else(|| sc.take_string());
                        cur.read_string_into(&mut s, line, "lib.name")?;
                        target.name = Some(s);
                    }
                    "path" => cur.read_string_into(&mut target.path, line, "lib.path")?,
                    "proc-macro" | "proc_macro" => {
                        target.proc_macro = cur.read_bool(line, "lib.proc-macro")?;
                    }
                    "crate-type" | "crate_type" => {
                        cur.read_string_array_into(
                            &mut target.crate_types,
                            &mut sc.str_pool,
                            line,
                            "lib.crate-type",
                        )?;
                    }
                    _ => cur.skip_validate_value()?,
                }
            } else if let Some(bin_idx) = bin_index {
                while self.bins.len() <= bin_idx {
                    self.bins.push(sc.take_bin());
                }
                let bin = &mut self.bins[bin_idx];
                match key {
                    "name" => cur.read_string_into(&mut bin.name, line, "bin.name")?,
                    "path" => cur.read_string_into(&mut bin.path, line, "bin.path")?,
                    "required-features" => {
                        cur.read_string_array_into(
                            &mut bin.required_features,
                            &mut sc.str_pool,
                            line,
                            "bin.required-features",
                        )?;
                    }
                    _ => cur.skip_validate_value()?,
                }
            } else if section == "dependencies" || section == "build-dependencies" {
                let target_vec = if section == "dependencies" {
                    &mut self.dependencies
                } else {
                    &mut self.build_dependencies
                };
                if let Some((alias, subkey)) = key.split_once('.') {
                    let entry = ensure_dep_entry_vec(target_vec, alias, sc)?;
                    cur.apply_dep_field_direct(entry, subkey, line, sc)?;
                } else {
                    let dep = cur.read_manifest_dep(key, line, sc)?;
                    match target_vec.binary_search_by(|d| d.alias.as_str().cmp(dep.alias.as_str()))
                    {
                        Ok(pos) => {
                            let old = core::mem::replace(&mut target_vec[pos], dep);
                            sc.recycle_dep(old);
                        }
                        Err(pos) => {
                            if target_vec.len() >= MAX_DEPS_PER_PACKAGE {
                                sc.recycle_dep(dep);
                                return Err(CargoGraphError::LimitExceeded {
                                    kind: "manifest dependencies",
                                    limit: MAX_DEPS_PER_PACKAGE,
                                });
                            }
                            target_vec.insert(pos, dep);
                        }
                    }
                }
            } else if let Some(alias) = section.strip_prefix("dependencies.") {
                let entry = ensure_dep_entry_vec(&mut self.dependencies, alias, sc)?;
                cur.apply_dep_field_direct(entry, key, line, sc)?;
            } else if let Some(alias) = section.strip_prefix("build-dependencies.") {
                let entry = ensure_dep_entry_vec(&mut self.build_dependencies, alias, sc)?;
                cur.apply_dep_field_direct(entry, key, line, sc)?;
            } else if section == "features" {
                if self.features.len() >= MAX_FEATURES_PER_PACKAGE
                    && !self.features.contains_key(key)
                {
                    return Err(CargoGraphError::LimitExceeded {
                        kind: "manifest features",
                        limit: MAX_FEATURES_PER_PACKAGE,
                    });
                }
                let mut items = sc.take_vec_string();
                cur.read_string_array_into(&mut items, &mut sc.str_pool, line, "features")?;
                let mut k = sc.take_string();
                k.push_str(key);
                if let Some(old_vec) = self.features.insert(k, items) {
                    sc.recycle_vec_string(old_vec);
                }
            } else {
                cur.skip_validate_value()?;
            }
            Ok(())
        })?;

        if !has_lib && let Some(lib) = self.lib.take() {
            if let Some(n) = lib.name {
                scratch.recycle_string(n);
            }
            scratch.recycle_string(lib.path);
            scratch.recycle_vec_string(lib.crate_types);
        }
        if !has_name {
            return Err(CargoGraphError::MissingField {
                section: "package",
                field: "name",
            });
        }
        if self.name.is_empty() {
            return Err(CargoGraphError::InvalidField {
                line: 1,
                field: "name",
                message: "package name must be non-empty",
            });
        }
        if !has_version {
            self.version.clear();
            if let Some(ws) = workspace {
                self.version.push_str(&ws.version);
            } else {
                self.version.push_str("0.0.0");
            }
        }
        if !has_edition {
            self.edition.clear();
            self.edition.push_str("2021");
        }
        if !matches!(self.edition.as_str(), "2015" | "2018" | "2021" | "2024") {
            return Err(CargoGraphError::InvalidField {
                line: 1,
                field: "edition",
                message: "expected Rust edition 2015, 2018, 2021, or 2024",
            });
        }

        for bin in &mut self.bins {
            if bin.name.is_empty() {
                return Err(CargoGraphError::MissingField {
                    section: "bin",
                    field: "name",
                });
            }
            if bin.path.is_empty() {
                if bin.name == self.name {
                    bin.path.push_str("src/main.rs");
                } else {
                    bin.path.push_str("src/bin/");
                    bin.path.push_str(&bin.name);
                    bin.path.push_str(".rs");
                }
            }
        }

        Ok(())
    }

    /// Returns `true` when this package compiles as a host procedural macro crate.
    pub fn is_proc_macro(&self) -> bool {
        self.lib
            .as_ref()
            .is_some_and(|l| l.proc_macro || l.crate_types.iter().any(|ct| ct == "proc-macro"))
    }

    /// Returns the effective Rust library crate name (`[lib].name` or package name with `-` -> `_`).
    pub fn lib_crate_name(&self) -> String {
        self.lib
            .as_ref()
            .and_then(|l| l.name.clone())
            .unwrap_or_else(|| normalize_crate_name(&self.name))
    }

    /// Returns the effective library source entry path (`[lib].path` or `"src/lib.rs"`).
    pub fn lib_path(&self) -> &str {
        self.lib
            .as_ref()
            .map(|l| l.path.as_str())
            .unwrap_or("src/lib.rs")
    }
}

/// Package manifest plus content-addressed source digest supplied to [`BuildGraph::plan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackageSourceInput {
    /// Parsed `Cargo.toml` manifest for this package version.
    pub manifest: Manifest,
    /// SHA-256 digest of the package's verified offline source tree.
    pub source_tree_sha256: [u8; 32],
    /// Whether a default `build.rs` file exists in the package root when `package.build` is `Auto`.
    pub has_default_build_rs: bool,
}

/// Top-level configuration controlling offline [`BuildGraph::plan`] resolution and codegen flags.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuildPlanConfig {
    /// Target triple used for host units (`proc-macro`, `build.rs`, `[build-dependencies]`).
    pub host_triple: String,
    /// Target triple used for CranOS target units (e.g. `"x86_64-unknown-cranos"`).
    pub target_triple: String,
    /// SHA-256 fingerprint of the active `rustc` toolchain binary/sysroot.
    pub rustc_fingerprint: [u8; 32],
    /// Root package name to build.
    pub root_package: String,
    /// Optional explicit root package version when multiple versions exist in `Cargo.lock`.
    pub root_version: Option<String>,
    /// Optional `[[bin]]` target name to build on the root package (if `None`, builds `[lib]`).
    pub root_bin: Option<String>,
    /// Explicitly enabled root features (`--features`).
    pub root_features: Vec<String>,
    /// Whether the root package's `"default"` feature is enabled (`false` = `--no-default-features`).
    pub use_default_features: bool,
    /// Optimization level passed via `-C opt-level=<opt_level>` (e.g. `"2"` or `"3"`).
    pub opt_level: String,
    /// Optional native linker binary passed via `-C linker=<linker>` for target binaries.
    pub linker: Option<String>,
    /// Whether target units compile with `-C panic=abort`.
    pub panic_abort: bool,
}

impl BuildPlanConfig {
    /// Constructs a default CranOS Ring-3 offline build configuration for `root_package`.
    pub fn cranos_default(root_package: &str, rustc_fingerprint: [u8; 32]) -> Self {
        Self {
            host_triple: String::from("x86_64-unknown-linux-gnu"),
            target_triple: String::from("x86_64-unknown-cranos"),
            rustc_fingerprint,
            root_package: String::from(root_package),
            root_version: None,
            root_bin: None,
            root_features: Vec::new(),
            use_default_features: true,
            opt_level: String::from("2"),
            linker: Some(String::from("cranos-ld")),
            panic_abort: true,
        }
    }
}

/// Direct dependency link from one [`BuildUnit`] to a prerequisite [`BuildUnit`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitDep {
    /// Crate extern alias (`--extern <extern_name>=...`); empty for build-script prerequisite edges.
    pub extern_name: String,
    /// Prerequisite compilation unit ID.
    pub unit_id: UnitId,
    /// `true` when this edge represents executing the package's `build.rs` prior to compilation.
    pub is_build_script: bool,
}

/// One deterministic compilation unit inside a planned [`BuildGraph`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuildUnit {
    /// Dense unit identifier (`0..units.len()`).
    pub id: UnitId,
    /// Owning package name and version.
    pub package: PackageId,
    /// Rust `--crate-name` passed to `rustc`.
    pub crate_name: String,
    /// Relative source entry path passed to `rustc` (e.g. `"src/lib.rs"`, `"build.rs"`).
    pub source_path: String,
    /// Rust edition (`"2015"`, `"2018"`, `"2021"`, or `"2024"`).
    pub edition: String,
    /// Host vs target compilation plane.
    pub target: CompileTarget,
    /// Target triple string (`host_triple` or `target_triple`).
    pub target_triple: String,
    /// Artifact role (`Lib`, `ProcMacro`, `BuildScript`, `Bin`).
    pub kind: UnitKind,
    /// Canonical sorted active `--cfg feature="..."` names for this unit.
    pub features: Vec<String>,
    /// Direct dependency edges sorted deterministically.
    pub deps: Vec<UnitDep>,
    /// Content-addressed SHA-256 build cache key for this unit.
    pub cache_key: [u8; 32],
    /// Parallel topological wave index (`0` = leaves with no dependencies).
    pub wave: usize,
}

impl BuildUnit {
    /// Writes the 64-character lowercase hex SHA-256 cache key directly into `out` with zero
    /// allocations.
    pub fn write_cache_key_hex(&self, out: &mut String) {
        hex_encode_into(&self.cache_key, out);
    }

    /// Returns the unit's 64-character lowercase hex SHA-256 cache key.
    pub fn cache_key_hex(&self) -> String {
        let mut out = String::with_capacity(64);
        self.write_cache_key_hex(&mut out);
        out
    }

    /// Writes the deterministic output artifact filename directly into `out` with zero
    /// intermediate heap allocations.
    pub fn write_artifact_filename(&self, out: &mut String) {
        match self.kind {
            UnitKind::Lib => {
                out.push_str("lib");
                out.push_str(&self.crate_name);
                out.push('-');
                hex_encode_into(&self.cache_key[..8], out);
                out.push_str(".rlib");
            }
            UnitKind::ProcMacro => {
                out.push_str("lib");
                out.push_str(&self.crate_name);
                out.push('-');
                hex_encode_into(&self.cache_key[..8], out);
                out.push_str(".so");
            }
            UnitKind::BuildScript | UnitKind::Bin => {
                out.push_str(&self.crate_name);
                out.push('-');
                hex_encode_into(&self.cache_key[..8], out);
            }
        }
    }

    /// Returns the deterministic output artifact filename for this compilation unit.
    pub fn artifact_filename(&self) -> String {
        let mut out = String::with_capacity(self.crate_name.len() + 26);
        self.write_artifact_filename(&mut out);
        out
    }
}

/// Concrete `rustc` invocation synthesized for one [`BuildUnit`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RustcInvocation {
    /// Compilation unit this invocation builds.
    pub unit_id: UnitId,
    /// Target plane (`Host` or `Target`).
    pub target: CompileTarget,
    /// Artifact output path (`<artifact_dir>/<artifact_filename>`).
    pub output_path: String,
    /// Exact ordered `rustc` CLI argument vector.
    pub args: Vec<String>,
}

/// Reusable scratch space for zero-allocation `rustc` CLI argument vector construction via
/// [`BuildGraph::rustc_invocation_into`].
#[derive(Clone, Debug, Default)]
pub struct RustcInvocationScratch {
    arg_pool: Vec<String>,
}

impl RustcInvocationScratch {
    /// Creates an empty reusable invocation scratch pool.
    pub const fn new() -> Self {
        Self {
            arg_pool: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn take_str(&mut self) -> String {
        if let Some(mut s) = self.arg_pool.pop() {
            s.clear();
            s
        } else {
            String::with_capacity(96)
        }
    }

    #[inline]
    fn recycle_one(&mut self, mut s: String) {
        if self.arg_pool.len() < 256 {
            s.clear();
            self.arg_pool.push(s);
        }
    }
}

/// Compact summary of one planned compilation unit recorded in [`CargoPlanScratch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedCargoUnit {
    /// Dense canonical unit ID (`0..unit_count`).
    pub id: UnitId,
    /// Package index inside the [`Lockfile`].
    pub lock_idx: usize,
    /// Host vs target compilation plane.
    pub target: CompileTarget,
    /// Compilation artifact role.
    pub kind: UnitKind,
    /// Parallel execution wave depth (`0` = leaves).
    pub wave: usize,
    /// Content-addressed SHA-256 build cache key.
    pub cache_key: [u8; 32],
}

/// Zero-allocation summary returned by [`CargoPlanScratch::plan_into_scratch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CargoPlanSummary {
    /// Root compilation unit ID.
    pub root_unit: UnitId,
    /// Total planned compilation units.
    pub unit_count: usize,
    /// Total parallel execution waves.
    pub wave_count: usize,
    /// Deterministic SHA-256 digest over `(unit_id, wave, cache_key)` across all units.
    pub plan_sha256: [u8; 32],
}

#[derive(Clone, Copy, Debug)]
struct HashSlot {
    hash: u32,
    index_plus_1: u32,
}

impl HashSlot {
    const EMPTY: Self = Self {
        hash: 0,
        index_plus_1: 0,
    };
}

#[derive(Clone, Debug, Default)]
struct StringArena {
    text: String,
    spans: Vec<(u32, u32)>,
    slots: Vec<HashSlot>,
}

impl StringArena {
    fn clear(&mut self) {
        self.text.clear();
        self.spans.clear();
        if self.slots.len() < 64 {
            self.slots.resize(64, HashSlot::EMPTY);
        } else {
            self.slots.fill(HashSlot::EMPTY);
        }
    }

    #[inline]
    fn get(&self, sym: u32) -> &str {
        let (start, end) = self.spans[sym as usize];
        &self.text[start as usize..end as usize]
    }

    fn intern(&mut self, s: &str) -> u32 {
        let h = fnv1a_32_str(s.as_bytes());
        let mask = self.slots.len() - 1;
        let mut pos = (h as usize) & mask;
        loop {
            let slot = self.slots[pos];
            if slot.index_plus_1 == 0 {
                break;
            }
            let idx = (slot.index_plus_1 - 1) as usize;
            if slot.hash == h && self.get(idx as u32) == s {
                return idx as u32;
            }
            pos = (pos + 1) & mask;
        }

        let start = self.text.len() as u32;
        self.text.push_str(s);
        let end = self.text.len() as u32;
        let idx = self.spans.len() as u32;
        self.spans.push((start, end));

        if (self.spans.len() + 1) * 2 > self.slots.len() {
            let new_cap = (self.slots.len() * 2).max(64);
            self.slots.clear();
            self.slots.resize(new_cap, HashSlot::EMPTY);
            let nmask = new_cap - 1;
            for (i, &(st, en)) in self.spans.iter().enumerate() {
                let ih = fnv1a_32_str(&self.text.as_bytes()[st as usize..en as usize]);
                let mut ipos = (ih as usize) & nmask;
                while self.slots[ipos].index_plus_1 != 0 {
                    ipos = (ipos + 1) & nmask;
                }
                self.slots[ipos] = HashSlot {
                    hash: ih,
                    index_plus_1: (i + 1) as u32,
                };
            }
        } else {
            self.slots[pos] = HashSlot {
                hash: h,
                index_plus_1: idx + 1,
            };
        }
        idx
    }
}

#[inline]
fn fnv1a_32_str(bytes: &[u8]) -> u32 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    ((h >> 32) as u32) ^ (h as u32)
}

#[inline]
fn hash_name_ver(name: &[u8], version: &[u8]) -> u32 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in name {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h ^= 0xFF;
    h = h.wrapping_mul(0x0000_0100_0000_01b3);
    for &b in version {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    ((h >> 32) as u32) ^ (h as u32)
}

#[inline]
fn hash_work_node(
    lock_idx: usize,
    target: CompileTarget,
    kind: UnitKind,
    crate_name: &str,
    source_path: &str,
) -> u32 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (lock_idx as u64);
    h = h.wrapping_mul(0x0000_0100_0000_01b3);
    h ^= ((target as u8) as u64) << 8 | (kind as u8) as u64;
    h = h.wrapping_mul(0x0000_0100_0000_01b3);
    for &b in crate_name.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h ^= 0xFE;
    h = h.wrapping_mul(0x0000_0100_0000_01b3);
    for &b in source_path.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    ((h >> 32) as u32) ^ (h as u32)
}

#[derive(Clone, Debug)]
struct CargoWorkNode {
    lock_idx: usize,
    man_idx: usize,
    target: CompileTarget,
    kind: UnitKind,
    crate_name_sym: u32,
    source_path_sym: u32,
    features: Vec<u32>,
    features_sorted: Vec<u32>,
    enabled_opts: Vec<u32>,
    strong_feats: Vec<(u32, u32)>,
    weak_feats: Vec<(u32, u32)>,
    dep_nodes: Vec<u32>,
    extern_deps: Vec<(u32, u32)>,
    build_script: Option<u32>,
    feat_cursor: usize,
    strong_cursor: usize,
    weak_cursor: usize,
    in_work: bool,
    explicit_dep_syms: Vec<u32>,
    explicit_dep_computed: bool,
}

#[derive(Clone, Copy)]
struct WorkNodeInit<'a> {
    lock_idx: usize,
    man_idx: usize,
    target: CompileTarget,
    kind: UnitKind,
    crate_name_sym: u32,
    source_path: &'a str,
}

impl CargoWorkNode {
    fn new(spec: WorkNodeInit<'_>, source_path_sym: u32, dep_len: usize) -> Self {
        let mut dep_nodes = Vec::new();
        dep_nodes.resize(dep_len, u32::MAX);
        Self {
            lock_idx: spec.lock_idx,
            man_idx: spec.man_idx,
            target: spec.target,
            kind: spec.kind,
            crate_name_sym: spec.crate_name_sym,
            source_path_sym,
            features: Vec::new(),
            features_sorted: Vec::new(),
            enabled_opts: Vec::new(),
            strong_feats: Vec::new(),
            weak_feats: Vec::new(),
            dep_nodes,
            extern_deps: Vec::new(),
            build_script: None,
            feat_cursor: 0,
            strong_cursor: 0,
            weak_cursor: 0,
            in_work: false,
            explicit_dep_syms: Vec::new(),
            explicit_dep_computed: false,
        }
    }

    fn reset(&mut self, spec: WorkNodeInit<'_>, source_path_sym: u32, dep_len: usize) {
        self.lock_idx = spec.lock_idx;
        self.man_idx = spec.man_idx;
        self.target = spec.target;
        self.kind = spec.kind;
        self.crate_name_sym = spec.crate_name_sym;
        self.source_path_sym = source_path_sym;
        self.features.clear();
        self.features_sorted.clear();
        self.enabled_opts.clear();
        self.strong_feats.clear();
        self.weak_feats.clear();
        self.dep_nodes.clear();
        self.dep_nodes.resize(dep_len, u32::MAX);
        self.extern_deps.clear();
        self.build_script = None;
        self.feat_cursor = 0;
        self.strong_cursor = 0;
        self.weak_cursor = 0;
        self.in_work = false;
        self.explicit_dep_syms.clear();
        self.explicit_dep_computed = false;
    }

    #[inline]
    fn add_feature(&mut self, sym: u32) -> bool {
        if self.features_sorted.is_empty() && self.features.len() < 24 {
            if self.features.contains(&sym) {
                return false;
            }
            self.features.push(sym);
            return true;
        }
        if self.features_sorted.is_empty() {
            self.features_sorted.extend_from_slice(&self.features);
            self.features_sorted.sort_unstable();
        }
        match self.features_sorted.binary_search(&sym) {
            Ok(_) => false,
            Err(pos) => {
                self.features_sorted.insert(pos, sym);
                self.features.push(sym);
                true
            }
        }
    }

    #[inline]
    fn add_opt(&mut self, alias_sym: u32) -> bool {
        if self.enabled_opts.contains(&alias_sym) {
            false
        } else {
            self.enabled_opts.push(alias_sym);
            true
        }
    }

    #[inline]
    fn is_opt_active(&self, alias_sym: u32) -> bool {
        self.enabled_opts.contains(&alias_sym)
    }

    #[inline]
    fn add_strong_feat(&mut self, alias_sym: u32, sub_sym: u32) -> bool {
        let pair = (alias_sym, sub_sym);
        if self.strong_feats.contains(&pair) {
            false
        } else {
            self.strong_feats.push(pair);
            true
        }
    }

    #[inline]
    fn add_weak_feat(&mut self, alias_sym: u32, sub_sym: u32) -> bool {
        let pair = (alias_sym, sub_sym);
        if self.weak_feats.contains(&pair) {
            false
        } else {
            self.weak_feats.push(pair);
            true
        }
    }

    fn set_extern_dep(&mut self, alias_sym: u32, dst_node: u32) {
        for (cur_alias, cur_dst) in &mut self.extern_deps {
            if *cur_alias == alias_sym {
                *cur_dst = dst_node;
                return;
            }
        }
        self.extern_deps.push((alias_sym, dst_node));
    }
}

/// Reusable scratch storage for offline [`BuildGraph`] planning and steady-state zero-allocation
/// dependency/feature unification, wave scheduling, and cache-key synthesis via
/// [`CargoPlanScratch::plan_into_scratch`].
#[derive(Clone, Debug)]
pub struct CargoPlanScratch {
    arena: StringArena,
    man_slots: Vec<HashSlot>,
    node_slots: Vec<HashSlot>,
    nodes: Vec<CargoWorkNode>,
    node_count: usize,
    work_queue: VecDeque<u32>,
    tmp_str: String,
    ordered_nodes: Vec<u32>,
    node_to_unit: Vec<UnitId>,
    dep_items: Vec<(bool, u32, UnitId)>,
    dep_starts: Vec<usize>,
    dep_lens: Vec<usize>,
    in_degree: Vec<usize>,
    rdep_counts: Vec<usize>,
    rdep_starts: Vec<usize>,
    rdep_cursor: Vec<usize>,
    rdep_targets: Vec<UnitId>,
    current_wave: Vec<UnitId>,
    next_wave: Vec<UnitId>,
    wave_units: Vec<UnitId>,
    wave_ranges: Vec<(u32, u32)>,
    unit_waves: Vec<usize>,
    unit_keys: Vec<[u8; 32]>,
    feat_sort: Vec<u32>,
    planned_units: Vec<PlannedCargoUnit>,
    key_index: Vec<([u8; 32], UnitId)>,
    root_unit: UnitId,
}

impl Default for CargoPlanScratch {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn enqueue_work_node(nodes: &mut [CargoWorkNode], work_queue: &mut VecDeque<u32>, node_id: u32) {
    let n = &mut nodes[node_id as usize];
    if !n.in_work {
        n.in_work = true;
        work_queue.push_back(node_id);
    }
}

impl CargoPlanScratch {
    /// Creates an empty reusable cargo planner scratch workspace.
    pub const fn new() -> Self {
        Self {
            arena: StringArena {
                text: String::new(),
                spans: Vec::new(),
                slots: Vec::new(),
            },
            man_slots: Vec::new(),
            node_slots: Vec::new(),
            nodes: Vec::new(),
            node_count: 0,
            work_queue: VecDeque::new(),
            tmp_str: String::new(),
            ordered_nodes: Vec::new(),
            node_to_unit: Vec::new(),
            dep_items: Vec::new(),
            dep_starts: Vec::new(),
            dep_lens: Vec::new(),
            in_degree: Vec::new(),
            rdep_counts: Vec::new(),
            rdep_starts: Vec::new(),
            rdep_cursor: Vec::new(),
            rdep_targets: Vec::new(),
            current_wave: Vec::new(),
            next_wave: Vec::new(),
            wave_units: Vec::new(),
            wave_ranges: Vec::new(),
            unit_waves: Vec::new(),
            unit_keys: Vec::new(),
            feat_sort: Vec::new(),
            planned_units: Vec::new(),
            key_index: Vec::new(),
            root_unit: UnitId(0),
        }
    }

    /// Returns planned compilation units in canonical dense [`UnitId`] order.
    pub fn planned_units(&self) -> &[PlannedCargoUnit] {
        &self.planned_units
    }

    /// Returns the [`UnitId`]s scheduled in topological wave `wave` with zero allocations.
    pub fn wave_slice(&self, wave: usize) -> Option<&[UnitId]> {
        let &(start, end) = self.wave_ranges.get(wave)?;
        self.wave_units.get(start as usize..end as usize)
    }

    /// Looks up a planned unit by 32-byte cache key with zero heap allocations.
    pub fn find_unit_by_key(&self, key: &[u8; 32]) -> Option<UnitId> {
        let pos = self.key_index.binary_search_by_key(key, |&(k, _)| k).ok()?;
        Some(self.key_index[pos].1)
    }

    /// Returns reverse dependents for `unit_id` with zero heap allocations.
    pub fn reverse_deps(&self, unit_id: UnitId) -> &[UnitId] {
        let idx = unit_id.index();
        if idx >= self.rdep_starts.len() {
            return &[];
        }
        let st = self.rdep_starts[idx];
        let len = self.rdep_counts[idx];
        &self.rdep_targets[st..st + len]
    }

    /// Computes the topological rebuild cone for `changed_packages` directly into `out` with zero
    /// steady-state heap allocations once `out` has capacity.
    pub fn dirty_cone_into(
        &self,
        lockfile: &Lockfile<'_>,
        changed_packages: &[(&str, &str)],
        out: &mut Vec<UnitId>,
    ) {
        out.clear();
        let n = self.planned_units.len();
        if n == 0 || changed_packages.is_empty() {
            return;
        }
        if n <= MAX_GRAPH_UNITS {
            let mut bits = [0u64; MAX_GRAPH_UNITS / 64];
            let lock_pkgs = lockfile.packages();
            for u in &self.planned_units {
                let pkg = &lock_pkgs[u.lock_idx];
                if changed_packages
                    .iter()
                    .any(|&(name, ver)| pkg.name == name && (ver.is_empty() || pkg.version == ver))
                {
                    let idx = u.id.index();
                    bits[idx >> 6] |= 1u64 << (idx & 63);
                }
            }
            for &uid in &self.wave_units {
                let idx = uid.index();
                if (bits[idx >> 6] & (1u64 << (idx & 63))) != 0 {
                    out.push(uid);
                    for &dep_on_me in self.reverse_deps(uid) {
                        let d = dep_on_me.index();
                        bits[d >> 6] |= 1u64 << (d & 63);
                    }
                }
            }
        }
    }

    /// Resolves, waves, and computes content-addressed SHA-256 cache keys across the full
    /// build graph inside reusable `self` storage with zero steady-state heap allocations.
    pub fn plan_into_scratch(
        &mut self,
        lockfile: &Lockfile<'_>,
        packages: &[PackageSourceInput],
        config: &BuildPlanConfig,
    ) -> Result<CargoPlanSummary, CargoGraphError> {
        self.plan_core(lockfile, packages, config)?;
        let n = self.node_count;
        self.planned_units.clear();
        let mut ph = Sha256::new();
        ph.update(b"CRANOS-CARGO-PLAN-V1\0");
        ph.update((n as u64).to_le_bytes());
        for (i, &work_idx_u32) in self.ordered_nodes.iter().enumerate() {
            let uid = UnitId(i as u32);
            let node = &self.nodes[work_idx_u32 as usize];
            let wave = self.unit_waves[i];
            let key = self.unit_keys[i];
            self.planned_units.push(PlannedCargoUnit {
                id: uid,
                lock_idx: node.lock_idx,
                target: node.target,
                kind: node.kind,
                wave,
                cache_key: key,
            });
            ph.update(uid.0.to_le_bytes());
            ph.update((wave as u64).to_le_bytes());
            ph.update(key);
        }
        Ok(CargoPlanSummary {
            root_unit: self.root_unit,
            unit_count: n,
            wave_count: self.wave_ranges.len(),
            plan_sha256: ph.finalize().into(),
        })
    }

    fn reset_index_and_nodes(&mut self, packages: &[PackageSourceInput]) {
        self.arena.clear();
        self.node_count = 0;
        self.work_queue.clear();

        let man_cap = (packages.len().max(1) * 2).next_power_of_two().max(16);
        self.man_slots.clear();
        self.man_slots.resize(man_cap, HashSlot::EMPTY);
        let mmask = man_cap - 1;
        for (idx, pkg_in) in packages.iter().enumerate() {
            let h = hash_name_ver(
                pkg_in.manifest.name.as_bytes(),
                pkg_in.manifest.version.as_bytes(),
            );
            let mut pos = (h as usize) & mmask;
            loop {
                let slot = self.man_slots[pos];
                if slot.index_plus_1 == 0 {
                    self.man_slots[pos] = HashSlot {
                        hash: h,
                        index_plus_1: (idx + 1) as u32,
                    };
                    break;
                }
                let prev = (slot.index_plus_1 - 1) as usize;
                let pm = &packages[prev].manifest;
                if slot.hash == h
                    && pm.name == pkg_in.manifest.name
                    && pm.version == pkg_in.manifest.version
                {
                    self.man_slots[pos].index_plus_1 = (idx + 1) as u32;
                    break;
                }
                pos = (pos + 1) & mmask;
            }
        }

        let node_cap = (packages.len().max(1) * 4).next_power_of_two().max(32);
        self.node_slots.clear();
        self.node_slots.resize(node_cap, HashSlot::EMPTY);
    }

    #[inline]
    fn find_manifest_idx(
        &self,
        packages: &[PackageSourceInput],
        name: &str,
        version: &str,
    ) -> Option<usize> {
        let mask = self.man_slots.len().checked_sub(1)?;
        let h = hash_name_ver(name.as_bytes(), version.as_bytes());
        let mut pos = (h as usize) & mask;
        loop {
            let slot = self.man_slots[pos];
            if slot.index_plus_1 == 0 {
                return None;
            }
            let idx = (slot.index_plus_1 - 1) as usize;
            let m = &packages[idx].manifest;
            if slot.hash == h && m.name == name && m.version == version {
                return Some(idx);
            }
            pos = (pos + 1) & mask;
        }
    }

    fn ensure_node(
        &mut self,
        packages: &[PackageSourceInput],
        spec: WorkNodeInit<'_>,
    ) -> Result<u32, CargoGraphError> {
        let crate_name = self.arena.get(spec.crate_name_sym);
        let h = hash_work_node(
            spec.lock_idx,
            spec.target,
            spec.kind,
            crate_name,
            spec.source_path,
        );
        let mask = self.node_slots.len() - 1;
        let mut pos = (h as usize) & mask;
        loop {
            let slot = self.node_slots[pos];
            if slot.index_plus_1 == 0 {
                break;
            }
            let idx = (slot.index_plus_1 - 1) as usize;
            let n = &self.nodes[idx];
            if slot.hash == h
                && n.lock_idx == spec.lock_idx
                && n.target == spec.target
                && n.kind == spec.kind
                && self.arena.get(n.crate_name_sym) == crate_name
                && self.arena.get(n.source_path_sym) == spec.source_path
            {
                return Ok(idx as u32);
            }
            pos = (pos + 1) & mask;
        }

        if self.node_count >= MAX_GRAPH_UNITS {
            return Err(CargoGraphError::LimitExceeded {
                kind: "build graph units",
                limit: MAX_GRAPH_UNITS,
            });
        }

        let source_path_sym = self.arena.intern(spec.source_path);
        let dep_len = if spec.kind == UnitKind::BuildScript {
            packages[spec.man_idx].manifest.build_dependencies.len()
        } else {
            packages[spec.man_idx].manifest.dependencies.len()
        };

        let idx = self.node_count;
        if idx < self.nodes.len() {
            self.nodes[idx].reset(spec, source_path_sym, dep_len);
        } else {
            self.nodes
                .push(CargoWorkNode::new(spec, source_path_sym, dep_len));
        }
        self.node_count += 1;
        self.enqueue(idx as u32);

        if (self.node_count + 1) * 2 > self.node_slots.len() {
            let new_cap = (self.node_slots.len() * 2).max(32);
            self.node_slots.clear();
            self.node_slots.resize(new_cap, HashSlot::EMPTY);
            let nmask = new_cap - 1;
            for i in 0..self.node_count {
                let n = &self.nodes[i];
                let nh = hash_work_node(
                    n.lock_idx,
                    n.target,
                    n.kind,
                    self.arena.get(n.crate_name_sym),
                    self.arena.get(n.source_path_sym),
                );
                let mut npos = (nh as usize) & nmask;
                while self.node_slots[npos].index_plus_1 != 0 {
                    npos = (npos + 1) & nmask;
                }
                self.node_slots[npos] = HashSlot {
                    hash: nh,
                    index_plus_1: (i + 1) as u32,
                };
            }
        } else {
            self.node_slots[pos] = HashSlot {
                hash: h,
                index_plus_1: (idx + 1) as u32,
            };
        }

        Ok(idx as u32)
    }

    #[inline]
    fn enqueue(&mut self, node_id: u32) {
        enqueue_work_node(&mut self.nodes, &mut self.work_queue, node_id);
    }

    #[inline]
    fn intern_crate_name(&mut self, name: &str) -> u32 {
        if !name.as_bytes().contains(&b'-') {
            self.arena.intern(name)
        } else {
            normalize_crate_name_into(name, &mut self.tmp_str);
            self.arena.intern(&self.tmp_str)
        }
    }

    fn validate_node_feature(
        &mut self,
        node_id: u32,
        manifest: &Manifest,
        feat: &str,
    ) -> Result<(), CargoGraphError> {
        if manifest.features.contains_key(feat) {
            return Ok(());
        }
        let is_opt = manifest
            .dependencies
            .iter()
            .any(|d| d.optional && d.alias == feat);
        if !is_opt {
            return Err(CargoGraphError::UnknownFeature {
                package: manifest.name.clone(),
                feature: String::from(feat),
            });
        }
        if !self.nodes[node_id as usize].explicit_dep_computed {
            for rules in manifest.features.values() {
                for rule in rules {
                    if let Some(alias) = rule.strip_prefix("dep:") {
                        let sym = self.arena.intern(alias);
                        let list = &mut self.nodes[node_id as usize].explicit_dep_syms;
                        if let Err(pos) = list.binary_search(&sym) {
                            list.insert(pos, sym);
                        }
                    }
                }
            }
            self.nodes[node_id as usize].explicit_dep_computed = true;
        }
        let feat_sym = self.arena.intern(feat);
        if self.nodes[node_id as usize]
            .explicit_dep_syms
            .binary_search(&feat_sym)
            .is_ok()
        {
            return Err(CargoGraphError::UnknownFeature {
                package: manifest.name.clone(),
                feature: String::from(feat),
            });
        }
        Ok(())
    }

    fn add_feature_to_node(&mut self, node_id: u32, feat: &str) {
        let sym = self.arena.intern(feat);
        if self.nodes[node_id as usize].add_feature(sym) {
            self.enqueue(node_id);
        }
    }

    fn activate_dep_at(
        &mut self,
        lockfile: &Lockfile<'_>,
        packages: &[PackageSourceInput],
        node_id: u32,
        dep_idx: usize,
        dep: &ManifestDep,
    ) -> Result<u32, CargoGraphError> {
        let parent_lock_idx = self.nodes[node_id as usize].lock_idx;
        let parent_kind = self.nodes[node_id as usize].kind;
        let parent_target = self.nodes[node_id as usize].target;
        let lock_pkg = &lockfile.packages()[parent_lock_idx];

        let dep_lock_idx = resolve_locked_dependency(lockfile, lock_pkg, dep)?;
        let dep_lock = &lockfile.packages()[dep_lock_idx];
        let dep_man_idx = self
            .find_manifest_idx(packages, dep_lock.name, dep_lock.version)
            .ok_or_else(|| CargoGraphError::MissingManifest {
                name: String::from(dep_lock.name),
                version: String::from(dep_lock.version),
            })?;
        let dep_manifest = &packages[dep_man_idx].manifest;

        let (dep_target, dep_kind) = if dep_manifest.is_proc_macro() {
            (CompileTarget::Host, UnitKind::ProcMacro)
        } else if parent_kind == UnitKind::BuildScript || parent_target == CompileTarget::Host {
            (CompileTarget::Host, UnitKind::Lib)
        } else {
            (CompileTarget::Target, UnitKind::Lib)
        };

        let dep_crate_sym = match dep_manifest.lib.as_ref().and_then(|l| l.name.as_deref()) {
            Some(explicit) => self.arena.intern(explicit),
            None => self.intern_crate_name(&dep_manifest.name),
        };
        let dst_node = self.ensure_node(
            packages,
            WorkNodeInit {
                lock_idx: dep_lock_idx,
                man_idx: dep_man_idx,
                target: dep_target,
                kind: dep_kind,
                crate_name_sym: dep_crate_sym,
                source_path: dep_manifest.lib_path(),
            },
        )?;
        self.nodes[node_id as usize].dep_nodes[dep_idx] = dst_node;
        let extern_sym = self.intern_crate_name(&dep.alias);
        self.nodes[node_id as usize].set_extern_dep(extern_sym, dst_node);

        if dep.default_features && dep_manifest.features.contains_key("default") {
            self.add_feature_to_node(dst_node, "default");
        }
        for f in &dep.features {
            validate_feature_exists(dep_manifest, f)?;
            self.add_feature_to_node(dst_node, f);
        }

        let alias_sym = self.arena.intern(&dep.alias);
        let strong_len = self.nodes[node_id as usize].strong_feats.len();
        for si in 0..strong_len {
            let (al, sub) = self.nodes[node_id as usize].strong_feats[si];
            if al == alias_sym {
                validate_feature_exists(dep_manifest, self.arena.get(sub))?;
                if self.nodes[dst_node as usize].add_feature(sub) {
                    self.enqueue(dst_node);
                }
            }
        }
        let weak_len = self.nodes[node_id as usize].weak_feats.len();
        for wi in 0..weak_len {
            let (al, sub) = self.nodes[node_id as usize].weak_feats[wi];
            if al == alias_sym {
                validate_feature_exists(dep_manifest, self.arena.get(sub))?;
                if self.nodes[dst_node as usize].add_feature(sub) {
                    self.enqueue(dst_node);
                }
            }
        }
        Ok(dst_node)
    }

    fn plan_core(
        &mut self,
        lockfile: &Lockfile<'_>,
        packages: &[PackageSourceInput],
        config: &BuildPlanConfig,
    ) -> Result<(), CargoGraphError> {
        self.reset_index_and_nodes(packages);

        let root_lock_idx = lockfile.find_package(
            config.root_package.as_str(),
            config.root_version.as_deref(),
            None,
        )?;
        let root_lock = &lockfile.packages()[root_lock_idx];
        let root_man_idx = self
            .find_manifest_idx(packages, root_lock.name, root_lock.version)
            .ok_or_else(|| CargoGraphError::MissingManifest {
                name: String::from(root_lock.name),
                version: String::from(root_lock.version),
            })?;
        let root_manifest = &packages[root_man_idx].manifest;

        let (root_kind, root_crate_sym, root_source_path, root_target, root_bin_idx) =
            if let Some(bin_name) = &config.root_bin {
                let (b_idx, bin) = root_manifest
                    .bins
                    .iter()
                    .enumerate()
                    .find(|(_, b)| &b.name == bin_name)
                    .ok_or_else(|| CargoGraphError::UnknownBinTarget {
                        package: root_manifest.name.clone(),
                        bin: bin_name.clone(),
                    })?;
                (
                    UnitKind::Bin,
                    self.intern_crate_name(&bin.name),
                    bin.path.as_str(),
                    CompileTarget::Target,
                    Some(b_idx),
                )
            } else if root_manifest.is_proc_macro() {
                let crate_sym = match root_manifest.lib.as_ref().and_then(|l| l.name.as_deref()) {
                    Some(explicit) => self.arena.intern(explicit),
                    None => self.intern_crate_name(&root_manifest.name),
                };
                (
                    UnitKind::ProcMacro,
                    crate_sym,
                    root_manifest.lib_path(),
                    CompileTarget::Host,
                    None,
                )
            } else {
                let crate_sym = match root_manifest.lib.as_ref().and_then(|l| l.name.as_deref()) {
                    Some(explicit) => self.arena.intern(explicit),
                    None => self.intern_crate_name(&root_manifest.name),
                };
                (
                    UnitKind::Lib,
                    crate_sym,
                    root_manifest.lib_path(),
                    CompileTarget::Target,
                    None,
                )
            };

        let root_node = self.ensure_node(
            packages,
            WorkNodeInit {
                lock_idx: root_lock_idx,
                man_idx: root_man_idx,
                target: root_target,
                kind: root_kind,
                crate_name_sym: root_crate_sym,
                source_path: root_source_path,
            },
        )?;
        if config.use_default_features && root_manifest.features.contains_key("default") {
            self.add_feature_to_node(root_node, "default");
        }
        for feat in &config.root_features {
            self.validate_node_feature(root_node, root_manifest, feat)?;
            self.add_feature_to_node(root_node, feat);
        }
        if let Some(b_idx) = root_bin_idx {
            for feat in &root_manifest.bins[b_idx].required_features {
                self.validate_node_feature(root_node, root_manifest, feat)?;
                self.add_feature_to_node(root_node, feat);
            }
        }

        // Worklist Resolver-2 host/target reachability + incremental feature propagation.
        while let Some(node_id) = self.work_queue.pop_front() {
            self.nodes[node_id as usize].in_work = false;
            let (man_idx, lock_idx, kind) = {
                let n = &self.nodes[node_id as usize];
                (n.man_idx, n.lock_idx, n.kind)
            };
            let pkg_input = &packages[man_idx];
            let manifest = &pkg_input.manifest;

            if kind != UnitKind::BuildScript {
                while self.nodes[node_id as usize].feat_cursor
                    < self.nodes[node_id as usize].features.len()
                {
                    let cur = self.nodes[node_id as usize].feat_cursor;
                    let feat_sym = self.nodes[node_id as usize].features[cur];
                    self.nodes[node_id as usize].feat_cursor = cur + 1;
                    let feat_str = self.arena.get(feat_sym);
                    if let Some((_k, rules)) = manifest.features.get_key_value(feat_str) {
                        for rule in rules {
                            if let Some(dep_alias) = rule.strip_prefix("dep:") {
                                ensure_normal_dep_exists(manifest, dep_alias)?;
                                let al_sym = self.arena.intern(dep_alias);
                                self.nodes[node_id as usize].add_opt(al_sym);
                            } else if let Some((dep_alias, sub_feat)) = rule.split_once("?/") {
                                ensure_normal_dep_exists(manifest, dep_alias)?;
                                let al_sym = self.arena.intern(dep_alias);
                                let sub_sym = self.arena.intern(sub_feat);
                                self.nodes[node_id as usize].add_weak_feat(al_sym, sub_sym);
                            } else if let Some((dep_alias, sub_feat)) = rule.split_once('/') {
                                ensure_normal_dep_exists(manifest, dep_alias)?;
                                let al_sym = self.arena.intern(dep_alias);
                                let sub_sym = self.arena.intern(sub_feat);
                                self.nodes[node_id as usize].add_opt(al_sym);
                                self.nodes[node_id as usize].add_strong_feat(al_sym, sub_sym);
                            } else {
                                self.validate_node_feature(node_id, manifest, rule)?;
                                let rule_sym = self.arena.intern(rule);
                                self.nodes[node_id as usize].add_feature(rule_sym);
                            }
                        }
                    } else if manifest
                        .dependencies
                        .iter()
                        .any(|d| d.optional && d.alias == feat_str)
                    {
                        self.nodes[node_id as usize].add_opt(feat_sym);
                    } else {
                        return Err(CargoGraphError::UnknownFeature {
                            package: manifest.name.clone(),
                            feature: String::from(feat_str),
                        });
                    }
                }

                if self.nodes[node_id as usize].build_script.is_none()
                    && let Some(script_path) = resolve_build_script_path_str(pkg_input)
                {
                    let crate_name_sym = self.arena.intern("build_script_build");
                    let bs_node = self.ensure_node(
                        packages,
                        WorkNodeInit {
                            lock_idx,
                            man_idx,
                            target: CompileTarget::Host,
                            kind: UnitKind::BuildScript,
                            crate_name_sym,
                            source_path: script_path,
                        },
                    )?;
                    self.nodes[node_id as usize].build_script = Some(bs_node);
                }
            }

            let dep_list = if kind == UnitKind::BuildScript {
                &manifest.build_dependencies
            } else {
                &manifest.dependencies
            };
            for (dep_idx, dep) in dep_list.iter().enumerate() {
                if self.nodes[node_id as usize].dep_nodes[dep_idx] != u32::MAX {
                    continue;
                }
                if dep.optional {
                    let al_sym = self.arena.intern(&dep.alias);
                    if !self.nodes[node_id as usize].is_opt_active(al_sym) {
                        continue;
                    }
                }
                self.activate_dep_at(lockfile, packages, node_id, dep_idx, dep)?;
            }

            let strong_start = self.nodes[node_id as usize].strong_cursor;
            let strong_end = self.nodes[node_id as usize].strong_feats.len();
            if strong_start < strong_end {
                for si in strong_start..strong_end {
                    let (al_sym, sub_sym) = self.nodes[node_id as usize].strong_feats[si];
                    self.forward_feat_to_active_dep(packages, node_id, dep_list, al_sym, sub_sym)?;
                }
                self.nodes[node_id as usize].strong_cursor = strong_end;
            }
            let weak_start = self.nodes[node_id as usize].weak_cursor;
            let weak_end = self.nodes[node_id as usize].weak_feats.len();
            if weak_start < weak_end {
                for wi in weak_start..weak_end {
                    let (al_sym, sub_sym) = self.nodes[node_id as usize].weak_feats[wi];
                    self.forward_feat_to_active_dep(packages, node_id, dep_list, al_sym, sub_sym)?;
                }
                self.nodes[node_id as usize].weak_cursor = weak_end;
            }
        }

        let n = self.node_count;
        self.ordered_nodes.clear();
        for i in 0..n {
            self.ordered_nodes.push(i as u32);
        }
        let lock_pkgs = lockfile.packages();
        let nodes_ref = &self.nodes;
        let arena_ref = &self.arena;
        self.ordered_nodes.sort_unstable_by(|&a, &b| {
            let na = &nodes_ref[a as usize];
            let nb = &nodes_ref[b as usize];
            let pa = &lock_pkgs[na.lock_idx];
            let pb = &lock_pkgs[nb.lock_idx];
            pa.name
                .cmp(pb.name)
                .then_with(|| pa.version.cmp(pb.version))
                .then_with(|| na.target.cmp(&nb.target))
                .then_with(|| na.kind.cmp(&nb.kind))
                .then_with(|| {
                    arena_ref
                        .get(na.crate_name_sym)
                        .cmp(arena_ref.get(nb.crate_name_sym))
                })
                .then_with(|| {
                    arena_ref
                        .get(na.source_path_sym)
                        .cmp(arena_ref.get(nb.source_path_sym))
                })
        });

        self.node_to_unit.clear();
        self.node_to_unit.resize(n, UnitId(0));
        for (unit_idx, &work_idx) in self.ordered_nodes.iter().enumerate() {
            self.node_to_unit[work_idx as usize] = UnitId(unit_idx as u32);
        }
        self.root_unit = self.node_to_unit[root_node as usize];

        self.dep_items.clear();
        self.dep_starts.clear();
        self.dep_lens.clear();
        self.in_degree.clear();
        self.rdep_counts.clear();
        self.rdep_counts.resize(n, 0);

        for &work_idx in &self.ordered_nodes {
            let node = &self.nodes[work_idx as usize];
            let start = self.dep_items.len();
            self.dep_starts.push(start);
            if let Some(bs_work) = node.build_script {
                self.dep_items
                    .push((true, u32::MAX, self.node_to_unit[bs_work as usize]));
            }
            for &(alias_sym, dst_work) in &node.extern_deps {
                self.dep_items
                    .push((false, alias_sym, self.node_to_unit[dst_work as usize]));
            }
            let end = self.dep_items.len();
            self.dep_lens.push(end - start);
            self.dep_items[start..end].sort_unstable_by(|a, b| {
                a.0.cmp(&b.0)
                    .then_with(|| {
                        let ea = if a.1 == u32::MAX {
                            ""
                        } else {
                            self.arena.get(a.1)
                        };
                        let eb = if b.1 == u32::MAX {
                            ""
                        } else {
                            self.arena.get(b.1)
                        };
                        ea.cmp(eb)
                    })
                    .then_with(|| a.2.cmp(&b.2))
            });

            let mut deg = 0usize;
            for k in start..end {
                let dep_id = self.dep_items[k].2;
                let seen_before = self.dep_items[start..k].iter().any(|x| x.2 == dep_id);
                if !seen_before {
                    deg += 1;
                    self.rdep_counts[dep_id.index()] += 1;
                }
            }
            self.in_degree.push(deg);
        }

        self.rdep_starts.clear();
        let mut total_rdeps = 0usize;
        for &c in &self.rdep_counts {
            self.rdep_starts.push(total_rdeps);
            total_rdeps += c;
        }
        self.rdep_cursor.clear();
        self.rdep_cursor.extend_from_slice(&self.rdep_starts);
        self.rdep_targets.clear();
        self.rdep_targets.resize(total_rdeps, UnitId(0));
        for i in 0..n {
            let st = self.dep_starts[i];
            let en = st + self.dep_lens[i];
            let uid = UnitId(i as u32);
            for k in st..en {
                let dep_id = self.dep_items[k].2;
                let dup = self.dep_items[st..k].iter().any(|x| x.2 == dep_id);
                if !dup {
                    let pos = self.rdep_cursor[dep_id.index()];
                    self.rdep_cursor[dep_id.index()] = pos + 1;
                    self.rdep_targets[pos] = uid;
                }
            }
        }

        self.current_wave.clear();
        for i in 0..n {
            if self.in_degree[i] == 0 {
                self.current_wave.push(UnitId(i as u32));
            }
        }
        if self.current_wave.capacity() < n {
            let need = n - self.current_wave.capacity();
            self.current_wave.reserve(need);
        }
        if self.next_wave.capacity() < n {
            let need = n - self.next_wave.capacity();
            self.next_wave.reserve(need);
        }
        self.wave_units.clear();
        self.wave_ranges.clear();
        self.unit_waves.clear();
        self.unit_waves.resize(n, 0);
        let mut wave_idx = 0usize;

        while !self.current_wave.is_empty() {
            self.current_wave.sort_unstable();
            let start = self.wave_units.len() as u32;
            self.next_wave.clear();
            for wi in 0..self.current_wave.len() {
                let uid = self.current_wave[wi];
                self.unit_waves[uid.index()] = wave_idx;
                self.wave_units.push(uid);
                let rst = self.rdep_starts[uid.index()];
                let rlen = self.rdep_counts[uid.index()];
                for ri in rst..rst + rlen {
                    let dependent = self.rdep_targets[ri];
                    let deg = &mut self.in_degree[dependent.index()];
                    *deg -= 1;
                    if *deg == 0 {
                        self.next_wave.push(dependent);
                    }
                }
            }
            let end = self.wave_units.len() as u32;
            self.wave_ranges.push((start, end));
            core::mem::swap(&mut self.current_wave, &mut self.next_wave);
            wave_idx += 1;
        }

        if self.wave_units.len() < n {
            let cycle = self.extract_cycle_labels(lockfile);
            return Err(CargoGraphError::DependencyCycle { cycle });
        }

        self.unit_keys.clear();
        self.unit_keys.resize(n, [0u8; 32]);
        for wi in 0..self.wave_units.len() {
            let uid = self.wave_units[wi];
            let idx = uid.index();
            let work_idx = self.ordered_nodes[idx] as usize;
            let node = &self.nodes[work_idx];
            let lock_pkg = &lock_pkgs[node.lock_idx];
            let pkg_in = &packages[node.man_idx];
            let manifest = &pkg_in.manifest;
            let target_triple = match node.target {
                CompileTarget::Host => config.host_triple.as_str(),
                CompileTarget::Target => config.target_triple.as_str(),
            };

            self.feat_sort.clear();
            self.feat_sort.extend_from_slice(&node.features);
            self.feat_sort
                .sort_unstable_by(|&a, &b| self.arena.get(a).cmp(self.arena.get(b)));

            let mut hasher = Sha256::new();
            hasher.update(CACHE_KEY_DOMAIN);
            hasher.update(config.rustc_fingerprint);
            hash_len_str(&mut hasher, target_triple);
            hash_len_str(&mut hasher, node.target.as_str());
            hash_len_str(&mut hasher, node.kind.as_str());
            hash_len_str(&mut hasher, lock_pkg.name);
            hash_len_str(&mut hasher, lock_pkg.version);
            hash_len_str(&mut hasher, self.arena.get(node.crate_name_sym));
            hash_len_str(&mut hasher, self.arena.get(node.source_path_sym));
            hash_len_str(&mut hasher, &manifest.edition);
            hash_len_str(&mut hasher, &config.opt_level);
            hasher.update([u8::from(
                node.target == CompileTarget::Target && config.panic_abort,
            )]);
            if node.target == CompileTarget::Target && node.kind == UnitKind::Bin {
                hash_len_str(&mut hasher, config.linker.as_deref().unwrap_or(""));
            }
            hasher.update(pkg_in.source_tree_sha256);
            hash_len_str(&mut hasher, lock_pkg.checksum.unwrap_or(""));

            hasher.update((self.feat_sort.len() as u64).to_le_bytes());
            for &fsym in &self.feat_sort {
                hash_len_str(&mut hasher, self.arena.get(fsym));
            }

            let dst_st = self.dep_starts[idx];
            let dst_en = dst_st + self.dep_lens[idx];
            hasher.update(((dst_en - dst_st) as u64).to_le_bytes());
            for &(is_bs, al_sym, dep_uid) in &self.dep_items[dst_st..dst_en] {
                hasher.update([u8::from(is_bs)]);
                let ext_name = if al_sym == u32::MAX {
                    ""
                } else {
                    self.arena.get(al_sym)
                };
                hash_len_str(&mut hasher, ext_name);
                hasher.update(self.unit_keys[dep_uid.index()]);
            }

            self.unit_keys[idx] = hasher.finalize().into();
        }

        self.key_index.clear();
        for i in 0..n {
            self.key_index.push((self.unit_keys[i], UnitId(i as u32)));
        }
        self.key_index
            .sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        Ok(())
    }

    fn forward_feat_to_active_dep(
        &mut self,
        packages: &[PackageSourceInput],
        node_id: u32,
        dep_list: &[ManifestDep],
        alias_sym: u32,
        sub_sym: u32,
    ) -> Result<(), CargoGraphError> {
        let alias = self.arena.get(alias_sym);
        let sub = self.arena.get(sub_sym);
        for (dep_idx, dep) in dep_list.iter().enumerate() {
            if dep.alias == alias {
                let dst_node = self.nodes[node_id as usize].dep_nodes[dep_idx];
                if dst_node != u32::MAX {
                    let dst_man_idx = self.nodes[dst_node as usize].man_idx;
                    let dep_manifest = &packages[dst_man_idx].manifest;
                    validate_feature_exists(dep_manifest, sub)?;
                    if self.nodes[dst_node as usize].add_feature(sub_sym) {
                        enqueue_work_node(&mut self.nodes, &mut self.work_queue, dst_node);
                    }
                }
            }
        }
        Ok(())
    }

    fn extract_cycle_labels(&self, lockfile: &Lockfile<'_>) -> Vec<String> {
        let n = self.node_count;
        let mut color = vec![0u8; n];
        let mut stack = Vec::new();
        let lock_pkgs = lockfile.packages();
        for start in 0..n {
            if self.in_degree[start] == 0 || color[start] != 0 {
                continue;
            }
            if let Some(cycle_ids) = self.dfs_find_cycle(start, &mut color, &mut stack) {
                let mut labels = Vec::with_capacity(cycle_ids.len());
                for id in cycle_ids {
                    let node = &self.nodes[self.ordered_nodes[id] as usize];
                    let pkg = &lock_pkgs[node.lock_idx];
                    let target = node.target.as_str();
                    let kind = node.kind.as_str();
                    let mut label = String::with_capacity(
                        pkg.name.len() + pkg.version.len() + target.len() + kind.len() + 6,
                    );
                    label.push_str(pkg.name);
                    label.push(' ');
                    label.push_str(pkg.version);
                    label.push_str(" (");
                    label.push_str(target);
                    label.push_str(", ");
                    label.push_str(kind);
                    label.push(')');
                    labels.push(label);
                }
                return labels;
            }
        }
        Vec::new()
    }

    fn dfs_find_cycle(
        &self,
        u: usize,
        color: &mut [u8],
        stack: &mut Vec<usize>,
    ) -> Option<Vec<usize>> {
        color[u] = 1;
        stack.push(u);
        let st = self.dep_starts[u];
        let en = st + self.dep_lens[u];
        for k in st..en {
            let v = self.dep_items[k].2.index();
            if self.in_degree[v] == 0 {
                continue;
            }
            if color[v] == 1 {
                let pos = stack.iter().position(|&x| x == v).unwrap_or(0);
                let mut cycle = stack[pos..].to_vec();
                cycle.push(v);
                return Some(cycle);
            }
            if color[v] == 0
                && let Some(found) = self.dfs_find_cycle(v, color, stack)
            {
                return Some(found);
            }
        }
        stack.pop();
        color[u] = 2;
        None
    }
}

/// Planned, topologically waved, content-addressed offline build graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuildGraph {
    root_unit: UnitId,
    opt_level: String,
    linker: Option<String>,
    panic_abort: bool,
    units: Vec<BuildUnit>,
    rdeps: Vec<Vec<UnitId>>,
    wave_units: Vec<UnitId>,
    wave_ranges: Vec<(u32, u32)>,
    key_index: Vec<([u8; 32], UnitId)>,
}

impl BuildGraph {
    /// Plans a complete offline host/target split build graph from a validated [`Lockfile`],
    /// package manifests/source digests, and [`BuildPlanConfig`].
    pub fn plan(
        lockfile: &Lockfile<'_>,
        packages: &[PackageSourceInput],
        config: &BuildPlanConfig,
    ) -> Result<Self, CargoGraphError> {
        let mut scratch = CargoPlanScratch::new();
        Self::plan_with_scratch(lockfile, packages, config, &mut scratch)
    }

    /// Plans a complete [`BuildGraph`] directly into `self`, reusing all unit, string, reverse-dep,
    /// wave, and key-index capacities for zero steady-state allocations across incremental re-plans.
    pub fn plan_into(
        &mut self,
        lockfile: &Lockfile<'_>,
        packages: &[PackageSourceInput],
        config: &BuildPlanConfig,
        scratch: &mut CargoPlanScratch,
    ) -> Result<(), CargoGraphError> {
        scratch.plan_core(lockfile, packages, config)?;

        let n = scratch.node_count;
        let lock_pkgs = lockfile.packages();
        if self.units.capacity() < n {
            self.units.reserve(n - self.units.len());
        }
        if self.rdeps.capacity() < n {
            self.rdeps.reserve(n - self.rdeps.len());
        }

        for (i, &work_idx_u32) in scratch.ordered_nodes.iter().enumerate() {
            let uid = UnitId(i as u32);
            let node = &scratch.nodes[work_idx_u32 as usize];
            let lock_pkg = &lock_pkgs[node.lock_idx];
            let manifest = &packages[node.man_idx].manifest;

            scratch.feat_sort.clear();
            scratch.feat_sort.extend_from_slice(&node.features);
            scratch
                .feat_sort
                .sort_unstable_by(|&a, &b| scratch.arena.get(a).cmp(scratch.arena.get(b)));

            let dst_st = scratch.dep_starts[i];
            let dst_en = dst_st + scratch.dep_lens[i];
            let dep_slice = &scratch.dep_items[dst_st..dst_en];

            let triple_str = match node.target {
                CompileTarget::Host => config.host_triple.as_str(),
                CompileTarget::Target => config.target_triple.as_str(),
            };
            let crate_name_str = scratch.arena.get(node.crate_name_sym);
            let source_path_str = scratch.arena.get(node.source_path_sym);

            if let Some(unit) = self.units.get_mut(i) {
                unit.id = uid;
                unit.package.name.clear();
                unit.package.name.push_str(lock_pkg.name);
                unit.package.version.clear();
                unit.package.version.push_str(lock_pkg.version);
                unit.crate_name.clear();
                unit.crate_name.push_str(crate_name_str);
                unit.source_path.clear();
                unit.source_path.push_str(source_path_str);
                unit.edition.clear();
                unit.edition.push_str(&manifest.edition);
                unit.target = node.target;
                unit.target_triple.clear();
                unit.target_triple.push_str(triple_str);
                unit.kind = node.kind;
                for (fi, &fsym) in scratch.feat_sort.iter().enumerate() {
                    let fstr = scratch.arena.get(fsym);
                    if let Some(dst_f) = unit.features.get_mut(fi) {
                        dst_f.clear();
                        dst_f.push_str(fstr);
                    } else {
                        unit.features.push(String::from(fstr));
                    }
                }
                unit.features.truncate(scratch.feat_sort.len());
                for (di, &(is_bs, al_sym, dep_uid)) in dep_slice.iter().enumerate() {
                    let alias_str = if al_sym == u32::MAX {
                        ""
                    } else {
                        scratch.arena.get(al_sym)
                    };
                    if let Some(dst_d) = unit.deps.get_mut(di) {
                        dst_d.extern_name.clear();
                        dst_d.extern_name.push_str(alias_str);
                        dst_d.unit_id = dep_uid;
                        dst_d.is_build_script = is_bs;
                    } else {
                        unit.deps.push(UnitDep {
                            extern_name: if alias_str.is_empty() {
                                String::new()
                            } else {
                                String::from(alias_str)
                            },
                            unit_id: dep_uid,
                            is_build_script: is_bs,
                        });
                    }
                }
                unit.deps.truncate(dep_slice.len());
                unit.cache_key = scratch.unit_keys[i];
                unit.wave = scratch.unit_waves[i];
            } else {
                let mut features = Vec::with_capacity(scratch.feat_sort.len());
                for &fsym in &scratch.feat_sort {
                    features.push(String::from(scratch.arena.get(fsym)));
                }
                let mut deps = Vec::with_capacity(dep_slice.len());
                for &(is_bs, al_sym, dep_uid) in dep_slice {
                    deps.push(UnitDep {
                        extern_name: if al_sym == u32::MAX {
                            String::new()
                        } else {
                            String::from(scratch.arena.get(al_sym))
                        },
                        unit_id: dep_uid,
                        is_build_script: is_bs,
                    });
                }
                self.units.push(BuildUnit {
                    id: uid,
                    package: PackageId::new(lock_pkg.name, lock_pkg.version),
                    crate_name: String::from(crate_name_str),
                    source_path: String::from(source_path_str),
                    edition: manifest.edition.clone(),
                    target: node.target,
                    target_triple: String::from(triple_str),
                    kind: node.kind,
                    features,
                    deps,
                    cache_key: scratch.unit_keys[i],
                    wave: scratch.unit_waves[i],
                });
            }

            let rst = scratch.rdep_starts[i];
            let rlen = scratch.rdep_counts[i];
            let rslice = &scratch.rdep_targets[rst..rst + rlen];
            if let Some(dst_r) = self.rdeps.get_mut(i) {
                dst_r.clear();
                dst_r.extend_from_slice(rslice);
            } else {
                self.rdeps.push(rslice.to_vec());
            }
        }
        self.units.truncate(n);
        self.rdeps.truncate(n);

        self.root_unit = scratch.root_unit;
        self.opt_level.clear();
        self.opt_level.push_str(&config.opt_level);
        match (&mut self.linker, config.linker.as_deref()) {
            (Some(dst), Some(src)) => {
                dst.clear();
                dst.push_str(src);
            }
            (slot, Some(src)) => *slot = Some(String::from(src)),
            (slot, None) => *slot = None,
        }
        self.panic_abort = config.panic_abort;
        self.wave_units.clear();
        self.wave_units.extend_from_slice(&scratch.wave_units);
        self.wave_ranges.clear();
        self.wave_ranges.extend_from_slice(&scratch.wave_ranges);
        self.key_index.clear();
        self.key_index.extend_from_slice(&scratch.key_index);
        Ok(())
    }

    /// Plans a complete [`BuildGraph`] reusing planner buffers in `scratch`.
    pub fn plan_with_scratch(
        lockfile: &Lockfile<'_>,
        packages: &[PackageSourceInput],
        config: &BuildPlanConfig,
        scratch: &mut CargoPlanScratch,
    ) -> Result<Self, CargoGraphError> {
        let mut graph = Self {
            root_unit: UnitId(0),
            opt_level: String::new(),
            linker: None,
            panic_abort: false,
            units: Vec::new(),
            rdeps: Vec::new(),
            wave_units: Vec::new(),
            wave_ranges: Vec::new(),
            key_index: Vec::new(),
        };
        graph.plan_into(lockfile, packages, config, scratch)?;
        Ok(graph)
    }

    /// Returns the root compilation unit ID for this planned build.
    pub const fn root_unit(&self) -> UnitId {
        self.root_unit
    }

    /// Returns all compilation units in dense canonical [`UnitId`] order.
    pub fn units(&self) -> &[BuildUnit] {
        &self.units
    }

    /// Returns one compilation unit by [`UnitId`] with zero allocations.
    pub fn unit(&self, id: UnitId) -> Option<&BuildUnit> {
        self.units.get(id.index())
    }

    /// Returns the total number of parallel topological execution waves.
    pub const fn wave_count(&self) -> usize {
        self.wave_ranges.len()
    }

    /// Returns the exact slice of [`UnitId`]s belonging to topological wave `wave` with zero
    /// heap allocations.
    pub fn wave_slice(&self, wave: usize) -> Option<&[UnitId]> {
        let &(start, end) = self.wave_ranges.get(wave)?;
        self.wave_units.get(start as usize..end as usize)
    }

    /// Looks up a compilation unit by exact 32-byte content-addressed SHA-256 cache key in
    /// `O(log N)` with strictly zero heap allocations.
    pub fn find_unit_by_key(&self, key: &[u8; 32]) -> Option<UnitId> {
        let pos = self.key_index.binary_search_by_key(key, |&(k, _)| k).ok()?;
        Some(self.key_index[pos].1)
    }

    /// Returns all units that depend directly on `unit_id` with zero allocations.
    pub fn reverse_deps(&self, unit_id: UnitId) -> &[UnitId] {
        self.rdeps
            .get(unit_id.index())
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Computes the exact minimal set of [`UnitId`]s (in topological wave order) that must rebuild
    /// when any `(package_name, package_version)` in `changed_packages` changes directly into
    /// `out`, using a stack bitset and single forward pass with zero allocations once `out` has
    /// capacity.
    pub fn dirty_cone_into(&self, changed_packages: &[(&str, &str)], out: &mut Vec<UnitId>) {
        out.clear();
        let n = self.units.len();
        if n == 0 || changed_packages.is_empty() {
            return;
        }
        if n <= MAX_GRAPH_UNITS {
            let mut bits = [0u64; MAX_GRAPH_UNITS / 64];
            for unit in &self.units {
                if changed_packages.iter().any(|&(name, ver)| {
                    unit.package.name == name && (ver.is_empty() || unit.package.version == ver)
                }) {
                    let idx = unit.id.index();
                    bits[idx >> 6] |= 1u64 << (idx & 63);
                }
            }
            for &uid in &self.wave_units {
                let idx = uid.index();
                if (bits[idx >> 6] & (1u64 << (idx & 63))) != 0 {
                    out.push(uid);
                    for &dep_on_me in &self.rdeps[idx] {
                        let d = dep_on_me.index();
                        bits[d >> 6] |= 1u64 << (d & 63);
                    }
                }
            }
            return;
        }
        let mut bits = vec![0u64; n.div_ceil(64)];
        for unit in &self.units {
            if changed_packages.iter().any(|&(name, ver)| {
                unit.package.name == name && (ver.is_empty() || unit.package.version == ver)
            }) {
                let idx = unit.id.index();
                bits[idx >> 6] |= 1u64 << (idx & 63);
            }
        }
        for &uid in &self.wave_units {
            let idx = uid.index();
            if (bits[idx >> 6] & (1u64 << (idx & 63))) != 0 {
                out.push(uid);
                for &dep_on_me in &self.rdeps[idx] {
                    let d = dep_on_me.index();
                    bits[d >> 6] |= 1u64 << (d & 63);
                }
            }
        }
    }

    /// Computes the exact minimal set of [`UnitId`]s (in topological wave order) that must rebuild
    /// when any `(package_name, package_version)` in `changed_packages` changes.
    pub fn dirty_cone(&self, changed_packages: &[(&str, &str)]) -> Vec<UnitId> {
        let mut out = Vec::with_capacity(self.units.len().min(64));
        self.dirty_cone_into(changed_packages, &mut out);
        out
    }

    /// Populates `out` with the exact topological wave list of units whose cache keys are absent
    /// from `previous`, with zero heap allocations once `out` has capacity.
    pub fn cache_misses_against_into(&self, previous: &BuildGraph, out: &mut Vec<UnitId>) {
        out.clear();
        let n = self.units.len();
        if n == 0 {
            return;
        }
        if previous.key_index.is_empty() {
            out.extend_from_slice(&self.wave_units);
            return;
        }
        if n <= MAX_GRAPH_UNITS {
            // Both `key_index` slices are sorted ascending by 32-byte cache key: merge in O(N+M).
            let mut hit_bits = [0u64; MAX_GRAPH_UNITS / 64];
            let a = &self.key_index;
            let b = &previous.key_index;
            let (mut i, mut j) = (0usize, 0usize);
            while i < a.len() && j < b.len() {
                match a[i].0.cmp(&b[j].0) {
                    core::cmp::Ordering::Less => i += 1,
                    core::cmp::Ordering::Greater => j += 1,
                    core::cmp::Ordering::Equal => {
                        let idx = a[i].1.index();
                        hit_bits[idx >> 6] |= 1u64 << (idx & 63);
                        i += 1;
                    }
                }
            }
            for &uid in &self.wave_units {
                let idx = uid.index();
                if (hit_bits[idx >> 6] & (1u64 << (idx & 63))) == 0 {
                    out.push(uid);
                }
            }
            return;
        }
        for &uid in &self.wave_units {
            if previous
                .find_unit_by_key(&self.units[uid.index()].cache_key)
                .is_none()
            {
                out.push(uid);
            }
        }
    }

    /// Compares this graph against a previously built `previous` graph and returns the exact
    /// topological wave list of units whose content-addressed SHA-256 cache keys are absent from
    /// `previous` (cache misses).
    pub fn cache_misses_against(&self, previous: &BuildGraph) -> Vec<UnitId> {
        let mut out = Vec::with_capacity(self.units.len().min(64));
        self.cache_misses_against_into(previous, &mut out);
        out
    }

    /// Synthesizes a deterministic `rustc` invocation for `unit_id` directly into `out` reusing
    /// pooled argument strings via `scratch` with zero steady-state heap allocations.
    pub fn rustc_invocation_into(
        &self,
        unit_id: UnitId,
        artifact_dir: &str,
        out: &mut RustcInvocation,
        scratch: &mut RustcInvocationScratch,
    ) -> Option<()> {
        let unit = self.unit(unit_id)?;
        let dir = artifact_dir.trim_end_matches('/');

        out.unit_id = unit_id;
        out.target = unit.target;
        out.output_path.clear();
        out.output_path.push_str(dir);
        out.output_path.push('/');
        unit.write_artifact_filename(&mut out.output_path);

        let mut arg_idx = 0usize;

        push_arg_str(&mut out.args, &mut arg_idx, scratch, "--crate-name");
        push_arg_str(&mut out.args, &mut arg_idx, scratch, &unit.crate_name);
        push_arg_kv(
            &mut out.args,
            &mut arg_idx,
            scratch,
            "--edition=",
            &unit.edition,
        );
        push_arg_str(&mut out.args, &mut arg_idx, scratch, &unit.source_path);
        push_arg_str(&mut out.args, &mut arg_idx, scratch, "--crate-type");
        push_arg_str(
            &mut out.args,
            &mut arg_idx,
            scratch,
            unit.kind.rustc_crate_type(),
        );
        push_arg_str(&mut out.args, &mut arg_idx, scratch, "--target");
        push_arg_str(&mut out.args, &mut arg_idx, scratch, &unit.target_triple);
        push_arg_str(&mut out.args, &mut arg_idx, scratch, "-C");
        push_arg_kv(
            &mut out.args,
            &mut arg_idx,
            scratch,
            "opt-level=",
            &self.opt_level,
        );

        if unit.target == CompileTarget::Target {
            if self.panic_abort {
                push_arg_str(&mut out.args, &mut arg_idx, scratch, "-C");
                push_arg_str(&mut out.args, &mut arg_idx, scratch, "panic=abort");
            }
            if unit.kind == UnitKind::Bin
                && let Some(linker) = &self.linker
            {
                push_arg_str(&mut out.args, &mut arg_idx, scratch, "-C");
                push_arg_kv(&mut out.args, &mut arg_idx, scratch, "linker=", linker);
            }
        }

        for feat in &unit.features {
            push_arg_str(&mut out.args, &mut arg_idx, scratch, "--cfg");
            let s = next_arg_slot(&mut out.args, &mut arg_idx, scratch);
            s.push_str("feature=\"");
            s.push_str(feat);
            s.push('"');
        }

        for dep in &unit.deps {
            if dep.is_build_script {
                continue;
            }
            let dep_unit = &self.units[dep.unit_id.index()];
            push_arg_str(&mut out.args, &mut arg_idx, scratch, "--extern");
            let s = next_arg_slot(&mut out.args, &mut arg_idx, scratch);
            s.push_str(&dep.extern_name);
            s.push('=');
            s.push_str(dir);
            s.push('/');
            dep_unit.write_artifact_filename(s);
        }

        push_arg_str(&mut out.args, &mut arg_idx, scratch, "-o");
        push_arg_str(&mut out.args, &mut arg_idx, scratch, &out.output_path);

        while out.args.len() > arg_idx {
            if let Some(extra) = out.args.pop() {
                scratch.recycle_one(extra);
            }
        }
        Some(())
    }

    /// Synthesizes a concrete deterministic `rustc` invocation for `unit_id` writing outputs into
    /// `artifact_dir`.
    pub fn rustc_invocation(&self, unit_id: UnitId, artifact_dir: &str) -> Option<RustcInvocation> {
        let unit = self.unit(unit_id)?;
        let mut out = RustcInvocation {
            unit_id,
            target: unit.target,
            output_path: String::new(),
            args: Vec::with_capacity(16 + unit.features.len() * 2 + unit.deps.len() * 2),
        };
        let mut scratch = RustcInvocationScratch::new();
        self.rustc_invocation_into(unit_id, artifact_dir, &mut out, &mut scratch)?;
        Some(out)
    }
}

#[inline]
fn next_arg_slot<'a>(
    args: &'a mut Vec<String>,
    idx: &mut usize,
    scratch: &mut RustcInvocationScratch,
) -> &'a mut String {
    let pos = *idx;
    *idx += 1;
    if pos < args.len() {
        args[pos].clear();
    } else {
        args.push(scratch.take_str());
    }
    &mut args[pos]
}

#[inline]
fn push_arg_str(
    args: &mut Vec<String>,
    idx: &mut usize,
    scratch: &mut RustcInvocationScratch,
    val: &str,
) {
    let s = next_arg_slot(args, idx, scratch);
    s.push_str(val);
}

#[inline]
fn push_arg_kv(
    args: &mut Vec<String>,
    idx: &mut usize,
    scratch: &mut RustcInvocationScratch,
    prefix: &str,
    val: &str,
) {
    let s = next_arg_slot(args, idx, scratch);
    s.push_str(prefix);
    s.push_str(val);
}

fn normalize_crate_name_into(name: &str, out: &mut String) {
    out.clear();
    if out.capacity() < name.len() {
        out.reserve(name.len() - out.capacity());
    }
    for &b in name.as_bytes() {
        out.push(if b == b'-' { '_' } else { b as char });
    }
}

fn normalize_crate_name(name: &str) -> String {
    if !name.as_bytes().contains(&b'-') {
        return String::from(name);
    }
    let mut out = String::with_capacity(name.len());
    normalize_crate_name_into(name, &mut out);
    out
}

fn resolve_build_script_path_str(pkg: &PackageSourceInput) -> Option<&str> {
    match &pkg.manifest.build_script {
        BuildScriptConfig::Disabled => None,
        BuildScriptConfig::Path(p) => Some(p.as_str()),
        BuildScriptConfig::Auto => pkg.has_default_build_rs.then_some("build.rs"),
    }
}

fn ensure_normal_dep_exists(manifest: &Manifest, alias: &str) -> Result<(), CargoGraphError> {
    if manifest.dependencies.iter().any(|d| d.alias == alias) {
        Ok(())
    } else {
        Err(CargoGraphError::UnknownDependency {
            package: manifest.name.clone(),
            dep: String::from(alias),
        })
    }
}

fn has_explicit_dep_syntax(manifest: &Manifest, alias: &str) -> bool {
    manifest.features.values().any(|rules| {
        rules
            .iter()
            .any(|rule| rule.strip_prefix("dep:") == Some(alias))
    })
}

fn validate_feature_exists(manifest: &Manifest, feat: &str) -> Result<(), CargoGraphError> {
    if manifest.features.contains_key(feat)
        || (manifest
            .dependencies
            .iter()
            .any(|d| d.optional && d.alias == feat)
            && !has_explicit_dep_syntax(manifest, feat))
    {
        Ok(())
    } else {
        Err(CargoGraphError::UnknownFeature {
            package: manifest.name.clone(),
            feature: String::from(feat),
        })
    }
}

fn resolve_locked_dependency(
    lockfile: &Lockfile<'_>,
    parent_lock: &LockPackage<'_>,
    dep: &ManifestDep,
) -> Result<usize, CargoGraphError> {
    let mut count = 0usize;
    let mut first_match: Option<LockDepRef<'_>> = None;
    let mut narrowed_count = 0usize;
    let mut narrowed_match: Option<LockDepRef<'_>> = None;
    let clean_req = dep
        .version
        .as_deref()
        .map(|v| v.trim_start_matches(['^', '~', '=', ' ']));

    for d in &parent_lock.dependencies {
        if d.name == dep.package {
            count += 1;
            if count == 1 {
                first_match = Some(*d);
            }
            if let Some(req) = clean_req
                && d.version.is_some_and(|v| v == req || v.starts_with(req))
            {
                narrowed_count += 1;
                if narrowed_count == 1 {
                    narrowed_match = Some(*d);
                }
            }
        }
    }

    if count == 1
        && let Some(d) = first_match
    {
        return lockfile.find_package(d.name, d.version, d.source);
    }
    if count > 1 {
        if narrowed_count == 1
            && let Some(first) = narrowed_match
        {
            return lockfile.find_package(first.name, first.version, first.source);
        }
        return Err(CargoGraphError::AmbiguousLockPackage {
            name: dep.package.clone(),
            candidates: count,
        });
    }
    // Fallback: when a lockfile entry omits a dep or uses a single unique version in lockfile.
    lockfile.find_package(dep.package.as_str(), None, None)
}

fn hash_len_str(hasher: &mut Sha256, s: &str) {
    hasher.update((s.len() as u64).to_le_bytes());
    hasher.update(s.as_bytes());
}

fn hex_encode_into(bytes: &[u8], out: &mut String) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = [0u8; 64];
    let mut pos = 0usize;
    for &b in bytes {
        if pos + 2 > buf.len() {
            if let Ok(s) = core::str::from_utf8(&buf[..pos]) {
                out.push_str(s);
            }
            pos = 0;
        }
        buf[pos] = HEX[(b >> 4) as usize];
        buf[pos + 1] = HEX[(b & 0x0f) as usize];
        pos += 2;
    }
    if pos > 0
        && let Ok(s) = core::str::from_utf8(&buf[..pos])
    {
        out.push_str(s);
    }
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn parse_lock_dep_spec(raw: &str, line: usize) -> Result<LockDepRef<'_>, CargoGraphError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CargoGraphError::InvalidField {
            line,
            field: "dependencies",
            message: "empty dependency string in Cargo.lock",
        });
    }
    let mut parts = trimmed.splitn(3, ' ');
    let name = parts.next().unwrap_or("");
    let version = parts.next();
    let source = parts.next().map(|s| {
        s.strip_prefix('(')
            .and_then(|t| t.strip_suffix(')'))
            .unwrap_or(s)
    });
    Ok(LockDepRef {
        name,
        version,
        source,
    })
}

fn find_line_end(src: &str, start: usize) -> usize {
    let bytes = src.as_bytes();
    let end = match bytes[start..].iter().position(|&b| b == b'\n') {
        Some(rel) => start + rel,
        None => bytes.len(),
    };
    if end > start && bytes[end - 1] == b'\r' {
        end - 1
    } else {
        end
    }
}

fn advance_past_newline(src: &str, line_end: usize) -> usize {
    let bytes = src.as_bytes();
    let mut i = line_end;
    if i < bytes.len() && bytes[i] == b'\r' {
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b'\n' {
        i += 1;
    }
    i
}

fn strip_comment_outside_strings(line: &str) -> &str {
    let bytes = line.as_bytes();
    if !bytes.contains(&b'#') {
        return line;
    }
    let mut in_double = false;
    let mut in_single = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_double {
            if b == b'\\' {
                i = i.saturating_add(2);
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
        } else if in_single {
            if b == b'\'' {
                in_single = false;
            }
        } else if b == b'"' {
            in_double = true;
        } else if b == b'\'' {
            in_single = true;
        } else if b == b'#' {
            return &line[..i];
        }
        i += 1;
    }
    line
}

fn split_key_value(line: &str) -> Option<(&str, &str)> {
    let bytes = line.as_bytes();
    let mut in_double = false;
    let mut in_single = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_double {
            if b == b'\\' {
                i = i.saturating_add(2);
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
        } else if in_single {
            if b == b'\'' {
                in_single = false;
            }
        } else if b == b'"' {
            in_double = true;
        } else if b == b'\'' {
            in_single = true;
        } else if b == b'=' {
            return Some((line[..i].trim(), line[i + 1..].trim()));
        }
        i += 1;
    }
    None
}

fn split_key_value_offsets(src: &str, line_start: usize, line_end: usize) -> Option<(&str, usize)> {
    let slice = &src[line_start..line_end];
    let bytes = slice.as_bytes();
    if !bytes.contains(&b'"') && !bytes.contains(&b'\'') {
        return bytes
            .iter()
            .position(|&b| b == b'=')
            .map(|i| (slice[..i].trim(), line_start + i + 1));
    }
    let mut in_double = false;
    let mut in_single = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_double {
            if b == b'\\' {
                i = i.saturating_add(2);
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
        } else if in_single {
            if b == b'\'' {
                in_single = false;
            }
        } else if b == b'"' {
            in_double = true;
        } else if b == b'\'' {
            in_single = true;
        } else if b == b'=' {
            return Some((slice[..i].trim(), line_start + i + 1));
        }
        i += 1;
    }
    None
}

fn parse_borrowed_toml_string(val: &str, line: usize) -> Result<&str, CargoGraphError> {
    let bytes = val.as_bytes();
    if bytes.len() < 2 {
        return Err(CargoGraphError::ParseError {
            line,
            message: "expected quoted TOML string",
        });
    }
    let quote = bytes[0];
    if (quote != b'"' && quote != b'\'') || bytes[bytes.len() - 1] != quote {
        return Err(CargoGraphError::ParseError {
            line,
            message: "unterminated or mismatched TOML string quote",
        });
    }
    let inner = &val[1..val.len() - 1];
    if quote == b'"' {
        let ib = inner.as_bytes();
        let mut i = 0usize;
        while i < ib.len() {
            if ib[i] == b'\\' {
                if i + 1 >= ib.len() {
                    return Err(CargoGraphError::ParseError {
                        line,
                        message: "trailing backslash in TOML string",
                    });
                }
                i += 2;
                continue;
            }
            if ib[i] == b'"' {
                return Err(CargoGraphError::ParseError {
                    line,
                    message: "unescaped quote inside TOML string",
                });
            }
            i += 1;
        }
    } else if inner.contains('\'') {
        return Err(CargoGraphError::ParseError {
            line,
            message: "unescaped single quote inside literal TOML string",
        });
    }
    Ok(inner)
}

fn scan_bracketed_array_slice(
    src: &str,
    start_after_eq: usize,
    start_line: usize,
) -> Result<(&str, usize, usize), CargoGraphError> {
    let bytes = src.as_bytes();
    let mut pos = start_after_eq;
    let mut line = start_line;

    while pos < bytes.len() && (bytes[pos] == b' ' || bytes[pos] == b'\t') {
        pos += 1;
    }
    if pos >= bytes.len() || bytes[pos] != b'[' {
        return Err(CargoGraphError::ParseError {
            line,
            message: "expected '[' to start TOML array",
        });
    }
    let inner_start = pos + 1;
    pos += 1;
    let mut depth = 1usize;
    let mut in_double = false;
    let mut in_single = false;
    let mut in_comment = false;

    while pos < bytes.len() {
        let b = bytes[pos];
        if in_comment {
            if b == b'\n' {
                in_comment = false;
                line += 1;
            }
            pos += 1;
            continue;
        }
        if in_double {
            if b == b'\\' {
                pos = pos.saturating_add(2);
                continue;
            }
            if b == b'\n' {
                return Err(CargoGraphError::ParseError {
                    line,
                    message: "unterminated string inside array",
                });
            }
            if b == b'"' {
                in_double = false;
            }
            pos += 1;
            continue;
        }
        if in_single {
            if b == b'\n' {
                return Err(CargoGraphError::ParseError {
                    line,
                    message: "unterminated literal string inside array",
                });
            }
            if b == b'\'' {
                in_single = false;
            }
            pos += 1;
            continue;
        }
        match b {
            b'#' => in_comment = true,
            b'"' => in_double = true,
            b'\'' => in_single = true,
            b'[' => depth += 1,
            b']' => {
                depth -= 1;
                if depth == 0 {
                    let inner = &src[inner_start..pos];
                    let line_end = find_line_end(src, pos + 1);
                    let trailing = strip_comment_outside_strings(&src[pos + 1..line_end]).trim();
                    if !trailing.is_empty() {
                        return Err(CargoGraphError::ParseError {
                            line,
                            message: "unexpected trailing tokens after ']'",
                        });
                    }
                    let next_pos = advance_past_newline(src, line_end);
                    return Ok((inner, next_pos, line + 1));
                }
            }
            b'\n' => line += 1,
            _ => {}
        }
        pos += 1;
    }

    Err(CargoGraphError::ParseError {
        line: start_line,
        message: "unclosed '[' array in Cargo.lock",
    })
}

fn parse_toml_stream(
    src: &str,
    scratch: &mut CargoTomlScratch,
    on_kv: impl FnMut(
        &str,
        Option<usize>,
        &str,
        &mut TomlCursor<'_>,
        usize,
        &mut CargoTomlScratch,
    ) -> Result<(), CargoGraphError>,
) -> Result<(), CargoGraphError> {
    let mut section_buf = core::mem::take(&mut scratch.cur_section);
    section_buf.clear();
    let mut key_buf = core::mem::take(&mut scratch.key_buf);
    key_buf.clear();

    let res = parse_toml_stream_inner(src, scratch, &mut section_buf, &mut key_buf, on_kv);

    scratch.cur_section = section_buf;
    scratch.key_buf = key_buf;
    res
}

fn parse_toml_stream_inner(
    src: &str,
    scratch: &mut CargoTomlScratch,
    section_buf: &mut String,
    key_buf: &mut String,
    mut on_kv: impl FnMut(
        &str,
        Option<usize>,
        &str,
        &mut TomlCursor<'_>,
        usize,
        &mut CargoTomlScratch,
    ) -> Result<(), CargoGraphError>,
) -> Result<(), CargoGraphError> {
    let mut cur_borrowed_section: Option<&str> = Some("");
    let mut cur_bin_index: Option<usize> = None;
    let mut next_bin_index = 0usize;

    let mut pos = 0usize;
    let mut line = 1usize;

    while pos < src.len() {
        let line_start = pos;
        let line_end = find_line_end(src, pos);
        let raw_line = &src[line_start..line_end];
        let trimmed = strip_comment_outside_strings(raw_line).trim();
        if trimmed.is_empty() {
            pos = advance_past_newline(src, line_end);
            line += 1;
            continue;
        }
        if trimmed.starts_with("[[") {
            if !trimmed.ends_with("]]") || trimmed.len() <= 4 {
                return Err(CargoGraphError::ParseError {
                    line,
                    message: "malformed [[array-table]] header",
                });
            }
            let header = trimmed[2..trimmed.len() - 2].trim();
            if header.is_empty() {
                return Err(CargoGraphError::ParseError {
                    line,
                    message: "empty [[array-table]] header",
                });
            }
            cur_borrowed_section = Some(header);
            if header == "bin" {
                cur_bin_index = Some(next_bin_index);
                next_bin_index += 1;
            } else {
                cur_bin_index = None;
            }
            pos = advance_past_newline(src, line_end);
            line += 1;
            continue;
        }
        if trimmed.starts_with('[') {
            if !trimmed.ends_with(']') || trimmed.len() <= 2 {
                return Err(CargoGraphError::ParseError {
                    line,
                    message: "malformed [table] header",
                });
            }
            let header = trimmed[1..trimmed.len() - 1].trim();
            if header.is_empty() {
                return Err(CargoGraphError::ParseError {
                    line,
                    message: "empty [table] header",
                });
            }
            let h_bytes = header.as_bytes();
            if !h_bytes
                .iter()
                .any(|&b| b == b'"' || b == b'\'' || b.is_ascii_whitespace())
                && !h_bytes.starts_with(b".")
                && !h_bytes.ends_with(b".")
                && !header.contains("..")
            {
                cur_borrowed_section = Some(header);
            } else {
                normalize_section_header_into(header, line, section_buf)?;
                cur_borrowed_section = None;
            }
            cur_bin_index = None;
            pos = advance_past_newline(src, line_end);
            line += 1;
            continue;
        }

        let Some((raw_key, val_offset)) = split_key_value_offsets(src, line_start, line_end) else {
            return Err(CargoGraphError::ParseError {
                line,
                message: "expected key = value assignment",
            });
        };
        let key_slice = match parse_toml_key_borrowed(raw_key, line, key_buf)? {
            Some(borrowed) => borrowed,
            None => key_buf.as_str(),
        };
        let bytes = src.as_bytes();
        let mut vpos = val_offset;
        while vpos < bytes.len() && (bytes[vpos] == b' ' || bytes[vpos] == b'\t') {
            vpos += 1;
        }
        if vpos >= bytes.len()
            || bytes[vpos] == b'\n'
            || bytes[vpos] == b'\r'
            || bytes[vpos] == b'#'
        {
            return Err(CargoGraphError::ParseError {
                line,
                message: "missing value after '='",
            });
        }

        let mut cur = TomlCursor {
            src,
            pos: vpos,
            line,
            depth: 0,
        };
        let sec_slice = cur_borrowed_section.unwrap_or(section_buf.as_str());
        on_kv(sec_slice, cur_bin_index, key_slice, &mut cur, line, scratch)?;

        let end_line = find_line_end(src, cur.pos);
        let trailing = strip_comment_outside_strings(&src[cur.pos..end_line]).trim();
        if !trailing.is_empty() {
            return Err(CargoGraphError::ParseError {
                line: cur.line,
                message: "unexpected trailing tokens after TOML value",
            });
        }
        pos = advance_past_newline(src, end_line);
        line = cur.line + 1;
    }

    Ok(())
}

fn normalize_section_header_into(
    header: &str,
    line: usize,
    out: &mut String,
) -> Result<(), CargoGraphError> {
    out.clear();
    let bytes = header.as_bytes();
    let mut i = 0usize;
    let mut parts = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        if parts > 0 {
            out.push('.');
        }
        let seg_start = out.len();
        if bytes[i] == b'"' || bytes[i] == b'\'' {
            let q = bytes[i];
            let start = i;
            i += 1;
            while i < bytes.len() && bytes[i] != q {
                if q == b'"' && bytes[i] == b'\\' {
                    i = i.saturating_add(2);
                    continue;
                }
                i += 1;
            }
            if i >= bytes.len() {
                return Err(CargoGraphError::ParseError {
                    line,
                    message: "unterminated quoted segment in [table] header",
                });
            }
            i += 1;
            scan_unescape_toml_string(&header[start..i], line, Some(out))?;
        } else {
            let start = i;
            while i < bytes.len() && bytes[i] != b'.' && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            out.push_str(&header[start..i]);
        }
        if out.len() == seg_start {
            return Err(CargoGraphError::ParseError {
                line,
                message: "empty segment in [table] header",
            });
        }
        parts += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < bytes.len() {
            if bytes[i] != b'.' {
                return Err(CargoGraphError::ParseError {
                    line,
                    message: "expected '.' between [table] header segments",
                });
            }
            i += 1;
        }
    }
    if parts == 0 {
        return Err(CargoGraphError::ParseError {
            line,
            message: "empty [table] header",
        });
    }
    Ok(())
}

fn parse_toml_key_borrowed<'a>(
    raw: &'a str,
    line: usize,
    scratch_buf: &mut String,
) -> Result<Option<&'a str>, CargoGraphError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CargoGraphError::ParseError {
            line,
            message: "empty key before '='",
        });
    }
    if trimmed.starts_with('"') || trimmed.starts_with('\'') {
        scratch_buf.clear();
        scan_unescape_toml_string(trimmed, line, Some(scratch_buf))?;
        return Ok(None);
    }
    if trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.')
    {
        Ok(Some(trimmed))
    } else {
        Err(CargoGraphError::ParseError {
            line,
            message: "invalid bare TOML key characters",
        })
    }
}

struct TomlCursor<'a> {
    src: &'a str,
    pos: usize,
    line: usize,
    depth: usize,
}

impl<'a> TomlCursor<'a> {
    fn skip_ws_and_comments(&mut self, allow_newlines: bool) {
        let bytes = self.src.as_bytes();
        while self.pos < bytes.len() {
            match bytes[self.pos] {
                b' ' | b'\t' | b'\r' => self.pos += 1,
                b'\n' if allow_newlines => {
                    self.pos += 1;
                    self.line += 1;
                }
                b'#' if allow_newlines => {
                    while self.pos < bytes.len() && bytes[self.pos] != b'\n' {
                        self.pos += 1;
                    }
                }
                _ => break,
            }
        }
    }

    fn scan_string_literal(&mut self, out: Option<&mut String>) -> Result<(), CargoGraphError> {
        let bytes = self.src.as_bytes();
        let start = self.pos;
        let quote = bytes[self.pos];
        self.pos += 1;
        while self.pos < bytes.len() {
            let b = bytes[self.pos];
            if b == b'\n' {
                return Err(CargoGraphError::ParseError {
                    line: self.line,
                    message: "unterminated TOML string",
                });
            }
            if quote == b'"' && b == b'\\' {
                if self.pos + 1 >= bytes.len() {
                    return Err(CargoGraphError::ParseError {
                        line: self.line,
                        message: "trailing escape in TOML string",
                    });
                }
                self.pos += 2;
                continue;
            }
            if b == quote {
                self.pos += 1;
                return scan_unescape_toml_string(&self.src[start..self.pos], self.line, out);
            }
            self.pos += 1;
        }
        Err(CargoGraphError::ParseError {
            line: self.line,
            message: "unterminated TOML string at EOF",
        })
    }

    fn scan_scalar_bool_or_int(&mut self) -> Result<Option<bool>, CargoGraphError> {
        let bytes = self.src.as_bytes();
        let start = self.pos;
        while self.pos < bytes.len() {
            let b = bytes[self.pos];
            if b.is_ascii_whitespace() || b == b',' || b == b']' || b == b'}' || b == b'#' {
                break;
            }
            self.pos += 1;
        }
        let tok = &self.src[start..self.pos];
        match tok {
            "true" => Ok(Some(true)),
            "false" => Ok(Some(false)),
            _ => {
                parse_toml_i64(tok, self.line)?;
                Ok(None)
            }
        }
    }

    fn skip_validate_value(&mut self) -> Result<(), CargoGraphError> {
        self.depth += 1;
        if self.depth > 16 {
            self.depth -= 1;
            return Err(CargoGraphError::ParseError {
                line: self.line,
                message: "TOML nesting depth exceeded",
            });
        }
        let bytes = self.src.as_bytes();
        if self.pos >= bytes.len() {
            self.depth -= 1;
            return Err(CargoGraphError::ParseError {
                line: self.line,
                message: "unexpected EOF while parsing TOML value",
            });
        }
        let res = match bytes[self.pos] {
            b'"' | b'\'' => self.scan_string_literal(None),
            b'[' => self.skip_validate_array(),
            b'{' => self.skip_validate_inline_table_only(),
            _ => self.scan_scalar_bool_or_int().map(|_| ()),
        };
        self.depth -= 1;
        res
    }

    fn skip_validate_array(&mut self) -> Result<(), CargoGraphError> {
        let start_line = self.line;
        self.pos += 1;
        let mut count = 0usize;
        loop {
            self.skip_ws_and_comments(true);
            let bytes = self.src.as_bytes();
            if self.pos >= bytes.len() {
                return Err(CargoGraphError::ParseError {
                    line: start_line,
                    message: "unclosed '[' array",
                });
            }
            if bytes[self.pos] == b']' {
                self.pos += 1;
                return Ok(());
            }
            if count >= MAX_FEATURES_PER_PACKAGE {
                return Err(CargoGraphError::LimitExceeded {
                    kind: "TOML array elements",
                    limit: MAX_FEATURES_PER_PACKAGE,
                });
            }
            count += 1;
            self.skip_validate_value()?;
            self.skip_ws_and_comments(true);
            let bytes = self.src.as_bytes();
            if self.pos >= bytes.len() {
                return Err(CargoGraphError::ParseError {
                    line: start_line,
                    message: "unclosed '[' array",
                });
            }
            if bytes[self.pos] == b',' {
                self.pos += 1;
            } else if bytes[self.pos] == b']' {
                self.pos += 1;
                return Ok(());
            } else {
                return Err(CargoGraphError::ParseError {
                    line: self.line,
                    message: "expected ',' or ']' in TOML array",
                });
            }
        }
    }

    fn skip_validate_inline_table_only(&mut self) -> Result<(), CargoGraphError> {
        let start_line = self.line;
        self.pos += 1;
        loop {
            self.skip_ws_and_comments(true);
            let bytes = self.src.as_bytes();
            if self.pos >= bytes.len() {
                return Err(CargoGraphError::ParseError {
                    line: start_line,
                    message: "unclosed '{' inline table",
                });
            }
            if bytes[self.pos] == b'}' {
                self.pos += 1;
                return Ok(());
            }
            if bytes[self.pos] == b'"' || bytes[self.pos] == b'\'' {
                self.scan_string_literal(None)?;
            } else {
                let kstart = self.pos;
                while self.pos < bytes.len()
                    && (bytes[self.pos].is_ascii_alphanumeric()
                        || bytes[self.pos] == b'_'
                        || bytes[self.pos] == b'-'
                        || bytes[self.pos] == b'.')
                {
                    self.pos += 1;
                }
                if self.pos == kstart {
                    return Err(CargoGraphError::ParseError {
                        line: self.line,
                        message: "expected key inside inline table",
                    });
                }
            }
            self.skip_ws_and_comments(false);
            if self.pos >= self.src.len() || self.src.as_bytes()[self.pos] != b'=' {
                return Err(CargoGraphError::ParseError {
                    line: self.line,
                    message: "expected '=' after inline table key",
                });
            }
            self.pos += 1;
            self.skip_ws_and_comments(false);
            self.skip_validate_value()?;
            self.skip_ws_and_comments(true);
            let bytes = self.src.as_bytes();
            if self.pos >= bytes.len() {
                return Err(CargoGraphError::ParseError {
                    line: start_line,
                    message: "unclosed '{' inline table",
                });
            }
            if bytes[self.pos] == b',' {
                self.pos += 1;
            } else if bytes[self.pos] == b'}' {
                self.pos += 1;
                return Ok(());
            } else {
                return Err(CargoGraphError::ParseError {
                    line: self.line,
                    message: "expected ',' or '}' in inline table",
                });
            }
        }
    }

    fn read_inline_dep_table(
        &mut self,
        dep: &mut ManifestDep,
        stmt_line: usize,
        sc: &mut CargoTomlScratch,
    ) -> Result<(), CargoGraphError> {
        let start_line = self.line;
        self.pos += 1;
        loop {
            self.skip_ws_and_comments(true);
            let bytes = self.src.as_bytes();
            if self.pos >= bytes.len() {
                return Err(CargoGraphError::ParseError {
                    line: start_line,
                    message: "unclosed '{' inline table",
                });
            }
            if bytes[self.pos] == b'}' {
                self.pos += 1;
                return Ok(());
            }
            let key_range = if bytes[self.pos] == b'"' || bytes[self.pos] == b'\'' {
                sc.inline_key.clear();
                self.scan_string_literal(Some(&mut sc.inline_key))?;
                None
            } else {
                let kstart = self.pos;
                while self.pos < bytes.len()
                    && (bytes[self.pos].is_ascii_alphanumeric()
                        || bytes[self.pos] == b'_'
                        || bytes[self.pos] == b'-'
                        || bytes[self.pos] == b'.')
                {
                    self.pos += 1;
                }
                if self.pos == kstart {
                    return Err(CargoGraphError::ParseError {
                        line: self.line,
                        message: "expected key inside inline table",
                    });
                }
                Some(kstart..self.pos)
            };
            self.skip_ws_and_comments(false);
            if self.pos >= self.src.len() || self.src.as_bytes()[self.pos] != b'=' {
                return Err(CargoGraphError::ParseError {
                    line: self.line,
                    message: "expected '=' after inline table key",
                });
            }
            self.pos += 1;
            self.skip_ws_and_comments(false);
            match key_range {
                Some(r) => self.apply_dep_field_direct(dep, &self.src[r], stmt_line, sc)?,
                None => {
                    let ik = core::mem::take(&mut sc.inline_key);
                    let res = self.apply_dep_field_direct(dep, ik.as_str(), stmt_line, sc);
                    sc.inline_key = ik;
                    res?;
                }
            }
            self.skip_ws_and_comments(true);
            let bytes = self.src.as_bytes();
            if self.pos >= bytes.len() {
                return Err(CargoGraphError::ParseError {
                    line: start_line,
                    message: "unclosed '{' inline table",
                });
            }
            if bytes[self.pos] == b',' {
                self.pos += 1;
            } else if bytes[self.pos] == b'}' {
                self.pos += 1;
                return Ok(());
            } else {
                return Err(CargoGraphError::ParseError {
                    line: self.line,
                    message: "expected ',' or '}' in inline table",
                });
            }
        }
    }

    fn read_string_into(
        &mut self,
        out: &mut String,
        line: usize,
        field: &'static str,
    ) -> Result<(), CargoGraphError> {
        let bytes = self.src.as_bytes();
        if self.pos < bytes.len() && matches!(bytes[self.pos], b'"' | b'\'') {
            out.clear();
            self.scan_string_literal(Some(out))
        } else {
            self.skip_validate_value()?;
            Err(CargoGraphError::InvalidField {
                line,
                field,
                message: "expected string value",
            })
        }
    }

    fn read_bool(&mut self, line: usize, field: &'static str) -> Result<bool, CargoGraphError> {
        let bytes = self.src.as_bytes();
        if self.pos < bytes.len()
            && !matches!(bytes[self.pos], b'"' | b'\'' | b'[' | b'{')
            && let Some(b) = self.scan_scalar_bool_or_int()?
        {
            return Ok(b);
        }
        if self.pos < bytes.len() && matches!(bytes[self.pos], b'"' | b'\'' | b'[' | b'{') {
            self.skip_validate_value()?;
        }
        Err(CargoGraphError::InvalidField {
            line,
            field,
            message: "expected boolean value",
        })
    }

    fn read_string_array_into(
        &mut self,
        out: &mut Vec<String>,
        pool: &mut Vec<String>,
        stmt_line: usize,
        field: &'static str,
    ) -> Result<(), CargoGraphError> {
        for mut s in out.drain(..) {
            if pool.len() < 256 && s.capacity() > 0 {
                s.clear();
                pool.push(s);
            }
        }
        let bytes = self.src.as_bytes();
        if self.pos >= bytes.len() || bytes[self.pos] != b'[' {
            self.skip_validate_value()?;
            return Err(CargoGraphError::InvalidField {
                line: stmt_line,
                field,
                message: "expected array of strings",
            });
        }
        let start_line = self.line;
        self.depth += 1;
        if self.depth > 16 {
            self.depth -= 1;
            return Err(CargoGraphError::ParseError {
                line: self.line,
                message: "TOML nesting depth exceeded",
            });
        }
        self.pos += 1;
        let mut count = 0usize;
        let mut non_string = false;
        loop {
            self.skip_ws_and_comments(true);
            let bytes = self.src.as_bytes();
            if self.pos >= bytes.len() {
                self.depth -= 1;
                return Err(CargoGraphError::ParseError {
                    line: start_line,
                    message: "unclosed '[' array",
                });
            }
            if bytes[self.pos] == b']' {
                self.pos += 1;
                self.depth -= 1;
                if non_string {
                    return Err(CargoGraphError::InvalidField {
                        line: stmt_line,
                        field,
                        message: "expected string value",
                    });
                }
                return Ok(());
            }
            if count >= MAX_FEATURES_PER_PACKAGE {
                self.depth -= 1;
                return Err(CargoGraphError::LimitExceeded {
                    kind: "TOML array elements",
                    limit: MAX_FEATURES_PER_PACKAGE,
                });
            }
            count += 1;
            if matches!(bytes[self.pos], b'"' | b'\'') {
                let mut s = if let Some(mut p) = pool.pop() {
                    p.clear();
                    p
                } else {
                    String::new()
                };
                self.scan_string_literal(Some(&mut s))?;
                out.push(s);
            } else {
                non_string = true;
                self.skip_validate_value()?;
            }
            self.skip_ws_and_comments(true);
            let bytes = self.src.as_bytes();
            if self.pos >= bytes.len() {
                self.depth -= 1;
                return Err(CargoGraphError::ParseError {
                    line: start_line,
                    message: "unclosed '[' array",
                });
            }
            if bytes[self.pos] == b',' {
                self.pos += 1;
            } else if bytes[self.pos] == b']' {
                self.pos += 1;
                self.depth -= 1;
                if non_string {
                    return Err(CargoGraphError::InvalidField {
                        line: stmt_line,
                        field,
                        message: "expected string value",
                    });
                }
                return Ok(());
            } else {
                self.depth -= 1;
                return Err(CargoGraphError::ParseError {
                    line: self.line,
                    message: "expected ',' or ']' in TOML array",
                });
            }
        }
    }

    fn read_build_script(
        &mut self,
        line: usize,
        sc: &mut CargoTomlScratch,
    ) -> Result<BuildScriptConfig, CargoGraphError> {
        let bytes = self.src.as_bytes();
        if self.pos >= bytes.len() {
            return Err(CargoGraphError::ParseError {
                line: self.line,
                message: "unexpected EOF while parsing TOML value",
            });
        }
        match bytes[self.pos] {
            b'"' | b'\'' => {
                sc.val_buf.clear();
                self.scan_string_literal(Some(&mut sc.val_buf))?;
                if sc.val_buf.is_empty() {
                    return Err(CargoGraphError::InvalidField {
                        line,
                        field: "build",
                        message: "build script path must be non-empty",
                    });
                }
                let mut s = sc.take_string();
                s.push_str(&sc.val_buf);
                Ok(BuildScriptConfig::Path(s))
            }
            b'[' | b'{' => {
                self.skip_validate_value()?;
                Err(CargoGraphError::InvalidField {
                    line,
                    field: "build",
                    message: "expected string path or boolean",
                })
            }
            _ => {
                if let Some(b) = self.scan_scalar_bool_or_int()? {
                    Ok(if b {
                        BuildScriptConfig::Auto
                    } else {
                        BuildScriptConfig::Disabled
                    })
                } else {
                    Err(CargoGraphError::InvalidField {
                        line,
                        field: "build",
                        message: "expected string path or boolean",
                    })
                }
            }
        }
    }

    fn read_manifest_dep(
        &mut self,
        alias: &str,
        stmt_line: usize,
        sc: &mut CargoTomlScratch,
    ) -> Result<ManifestDep, CargoGraphError> {
        let mut dep = sc.take_dep(alias);
        let bytes = self.src.as_bytes();
        if self.pos >= bytes.len() {
            sc.recycle_dep(dep);
            return Err(CargoGraphError::ParseError {
                line: self.line,
                message: "unexpected EOF while parsing TOML value",
            });
        }
        match bytes[self.pos] {
            b'"' | b'\'' => {
                let mut v = sc.take_string();
                if let Err(e) = self.scan_string_literal(Some(&mut v)) {
                    sc.recycle_string(v);
                    sc.recycle_dep(dep);
                    return Err(e);
                }
                dep.version = Some(v);
                Ok(dep)
            }
            b'{' => {
                self.depth += 1;
                if self.depth > 16 {
                    self.depth -= 1;
                    sc.recycle_dep(dep);
                    return Err(CargoGraphError::ParseError {
                        line: self.line,
                        message: "TOML nesting depth exceeded",
                    });
                }
                let res = self.read_inline_dep_table(&mut dep, stmt_line, sc);
                self.depth -= 1;
                if let Err(e) = res {
                    sc.recycle_dep(dep);
                    return Err(e);
                }
                Ok(dep)
            }
            _ => {
                self.skip_validate_value()?;
                sc.recycle_dep(dep);
                Err(CargoGraphError::InvalidField {
                    line: stmt_line,
                    field: "dependency",
                    message: "expected version string or inline table",
                })
            }
        }
    }

    fn apply_dep_field_direct(
        &mut self,
        dep: &mut ManifestDep,
        key: &str,
        line: usize,
        sc: &mut CargoTomlScratch,
    ) -> Result<(), CargoGraphError> {
        match key {
            "package" => self.read_string_into(&mut dep.package, line, "package"),
            "version" => {
                let mut s = dep.version.take().unwrap_or_else(|| sc.take_string());
                let res = self.read_string_into(&mut s, line, "version");
                if res.is_err() {
                    sc.recycle_string(s);
                } else {
                    dep.version = Some(s);
                }
                res
            }
            "path" => {
                let mut s = dep.path.take().unwrap_or_else(|| sc.take_string());
                let res = self.read_string_into(&mut s, line, "path");
                if res.is_err() {
                    sc.recycle_string(s);
                } else {
                    dep.path = Some(s);
                }
                res
            }
            "features" => {
                self.read_string_array_into(&mut dep.features, &mut sc.str_pool, line, "features")
            }
            "default-features" | "default_features" => {
                dep.default_features = self.read_bool(line, "default-features")?;
                Ok(())
            }
            "optional" => {
                dep.optional = self.read_bool(line, "optional")?;
                Ok(())
            }
            _ => self.skip_validate_value(),
        }
    }
}

fn parse_toml_i64(tok: &str, line: usize) -> Result<i64, CargoGraphError> {
    if !tok.as_bytes().contains(&b'_') {
        return tok.parse::<i64>().map_err(|_| CargoGraphError::ParseError {
            line,
            message: "unsupported or malformed TOML scalar value",
        });
    }
    let err = CargoGraphError::ParseError {
        line,
        message: "unsupported or malformed TOML scalar value",
    };
    let mut neg = false;
    let mut seen_sign = false;
    let mut seen_digit = false;
    let mut acc = 0u64;
    let limit = i64::MAX as u64;
    for &b in tok.as_bytes() {
        if b == b'_' {
            continue;
        }
        if !seen_digit && !seen_sign && (b == b'+' || b == b'-') {
            neg = b == b'-';
            seen_sign = true;
            continue;
        }
        if !b.is_ascii_digit() {
            return Err(err);
        }
        seen_digit = true;
        let digit = u64::from(b - b'0');
        let max_allowed = if neg { limit + 1 } else { limit };
        acc = acc
            .checked_mul(10)
            .and_then(|v| v.checked_add(digit))
            .ok_or(CargoGraphError::ParseError {
                line,
                message: "unsupported or malformed TOML scalar value",
            })?;
        if acc > max_allowed {
            return Err(err);
        }
    }
    if !seen_digit {
        return Err(err);
    }
    if neg {
        if acc == limit + 1 {
            Ok(i64::MIN)
        } else {
            Ok(-(acc as i64))
        }
    } else {
        Ok(acc as i64)
    }
}

fn scan_unescape_toml_string(
    quoted: &str,
    line: usize,
    mut out: Option<&mut String>,
) -> Result<(), CargoGraphError> {
    let bytes = quoted.as_bytes();
    if bytes.len() < 2 {
        return Err(CargoGraphError::ParseError {
            line,
            message: "malformed TOML string literal",
        });
    }
    let quote = bytes[0];
    if (quote != b'"' && quote != b'\'') || bytes[bytes.len() - 1] != quote {
        return Err(CargoGraphError::ParseError {
            line,
            message: "mismatched TOML string delimiters",
        });
    }
    let inner = &quoted[1..quoted.len() - 1];
    if quote == b'\'' || !inner.as_bytes().contains(&b'\\') {
        if let Some(dst) = out {
            dst.push_str(inner);
        }
        return Ok(());
    }
    if let Some(ref mut dst) = out
        && dst.capacity() < dst.len() + inner.len()
    {
        dst.reserve(inner.len());
    }
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            if let Some(dst) = out.as_deref_mut() {
                dst.push(c);
            }
            continue;
        }
        let Some(esc) = chars.next() else {
            return Err(CargoGraphError::ParseError {
                line,
                message: "trailing backslash escape",
            });
        };
        let resolved = match esc {
            '"' => '"',
            '\\' => '\\',
            'n' => '\n',
            'r' => '\r',
            't' => '\t',
            'b' => '\u{0008}',
            'f' => '\u{000C}',
            'u' => {
                let mut code = 0u32;
                for _ in 0..4 {
                    let digit = chars.next().and_then(|d| d.to_digit(16)).ok_or(
                        CargoGraphError::ParseError {
                            line,
                            message: "invalid \\uXXXX escape sequence",
                        },
                    )?;
                    code = (code << 4) | digit;
                }
                char::from_u32(code).ok_or(CargoGraphError::ParseError {
                    line,
                    message: "invalid Unicode scalar value in \\uXXXX escape",
                })?
            }
            _ => {
                return Err(CargoGraphError::ParseError {
                    line,
                    message: "unsupported escape sequence in TOML string",
                });
            }
        };
        if let Some(dst) = out.as_deref_mut() {
            dst.push(resolved);
        }
    }
    Ok(())
}

fn ensure_dep_entry_vec<'m>(
    vec: &'m mut Vec<ManifestDep>,
    alias: &str,
    sc: &mut CargoTomlScratch,
) -> Result<&'m mut ManifestDep, CargoGraphError> {
    match vec.binary_search_by(|d| d.alias.as_str().cmp(alias)) {
        Ok(pos) => Ok(&mut vec[pos]),
        Err(pos) => {
            if vec.len() >= MAX_DEPS_PER_PACKAGE {
                return Err(CargoGraphError::LimitExceeded {
                    kind: "manifest dependencies",
                    limit: MAX_DEPS_PER_PACKAGE,
                });
            }
            let dep = sc.take_dep(alias);
            vec.insert(pos, dep);
            Ok(&mut vec[pos])
        }
    }
}
