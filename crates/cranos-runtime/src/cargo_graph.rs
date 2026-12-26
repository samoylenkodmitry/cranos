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
    collections::{BTreeMap, BTreeSet},
    format,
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

const MAX_FEATURE_PROPAGATION_ITERS: usize = 64;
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
        let mut packages = Vec::new();

        for pkg_res in &mut iter {
            let view = pkg_res?;
            let mut deps = Vec::new();
            for dep_res in view.iter_deps() {
                if deps.len() >= MAX_DEPS_PER_PACKAGE {
                    return Err(CargoGraphError::LimitExceeded {
                        kind: "lockfile package dependencies",
                        limit: MAX_DEPS_PER_PACKAGE,
                    });
                }
                deps.push(dep_res?);
            }
            packages.push(LockPackage {
                name: view.name,
                version: view.version,
                source: view.source,
                checksum: view.checksum,
                dependencies: deps,
            });
        }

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

/// Parses `[workspace.package]` defaults (`version`, `edition`) from a workspace root `Cargo.toml`.
pub fn parse_workspace_defaults(src: &str) -> Result<WorkspaceDefaults, CargoGraphError> {
    if src.len() > MAX_MANIFEST_BYTES {
        return Err(CargoGraphError::InputTooLarge {
            kind: "Cargo.toml",
            len: src.len(),
            max: MAX_MANIFEST_BYTES,
        });
    }
    let mut defaults = WorkspaceDefaults::default();
    let stmts = parse_toml_statements(src)?;
    for stmt in stmts {
        if stmt.section == "workspace.package" {
            match stmt.key.as_str() {
                "version" => {
                    defaults.version = expect_toml_string(&stmt.value, stmt.line, "version")?;
                }
                "edition" => {
                    defaults.edition = expect_toml_string(&stmt.value, stmt.line, "edition")?;
                }
                _ => {}
            }
        }
    }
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

impl Manifest {
    /// Parses a `Cargo.toml` manifest using optional [`WorkspaceDefaults`] for `.workspace = true`
    /// inherited fields.
    pub fn parse(
        src: &str,
        workspace: Option<&WorkspaceDefaults>,
    ) -> Result<Self, CargoGraphError> {
        if src.len() > MAX_MANIFEST_BYTES {
            return Err(CargoGraphError::InputTooLarge {
                kind: "Cargo.toml",
                len: src.len(),
                max: MAX_MANIFEST_BYTES,
            });
        }
        let stmts = parse_toml_statements(src)?;

        let mut name: Option<String> = None;
        let mut version: Option<String> = None;
        let mut edition: Option<String> = None;
        let mut build_script = BuildScriptConfig::Auto;
        let mut lib: Option<LibTarget> = None;
        let mut bins: Vec<BinTarget> = Vec::new();
        let mut deps_map: BTreeMap<String, ManifestDep> = BTreeMap::new();
        let mut build_deps_map: BTreeMap<String, ManifestDep> = BTreeMap::new();
        let mut features: BTreeMap<String, Vec<String>> = BTreeMap::new();

        for stmt in stmts {
            let section = stmt.section.as_str();
            if section == "package" {
                match stmt.key.as_str() {
                    "name" => name = Some(expect_toml_string(&stmt.value, stmt.line, "name")?),
                    "version" => {
                        version = Some(expect_toml_string(&stmt.value, stmt.line, "version")?);
                    }
                    "version.workspace" => {
                        if expect_toml_bool(&stmt.value, stmt.line, "version.workspace")? {
                            let ws = workspace.cloned().unwrap_or_default();
                            version = Some(ws.version);
                        }
                    }
                    "edition" => {
                        edition = Some(expect_toml_string(&stmt.value, stmt.line, "edition")?);
                    }
                    "edition.workspace" => {
                        if expect_toml_bool(&stmt.value, stmt.line, "edition.workspace")? {
                            let ws = workspace.cloned().unwrap_or_default();
                            edition = Some(ws.edition);
                        }
                    }
                    "build" => match &stmt.value {
                        TomlValue::Bool(false) => build_script = BuildScriptConfig::Disabled,
                        TomlValue::Bool(true) => build_script = BuildScriptConfig::Auto,
                        TomlValue::Str(p) => {
                            if p.is_empty() {
                                return Err(CargoGraphError::InvalidField {
                                    line: stmt.line,
                                    field: "build",
                                    message: "build script path must be non-empty",
                                });
                            }
                            build_script = BuildScriptConfig::Path(p.clone());
                        }
                        _ => {
                            return Err(CargoGraphError::InvalidField {
                                line: stmt.line,
                                field: "build",
                                message: "expected string path or boolean",
                            });
                        }
                    },
                    _ => {}
                }
            } else if section == "lib" {
                let target = lib.get_or_insert_with(LibTarget::default);
                match stmt.key.as_str() {
                    "name" => {
                        target.name = Some(expect_toml_string(&stmt.value, stmt.line, "lib.name")?);
                    }
                    "path" => {
                        target.path = expect_toml_string(&stmt.value, stmt.line, "lib.path")?;
                    }
                    "proc-macro" | "proc_macro" => {
                        target.proc_macro =
                            expect_toml_bool(&stmt.value, stmt.line, "lib.proc-macro")?;
                    }
                    "crate-type" | "crate_type" => {
                        target.crate_types =
                            expect_toml_string_array(&stmt.value, stmt.line, "lib.crate-type")?;
                    }
                    _ => {}
                }
            } else if let Some(bin_idx) = stmt.bin_index {
                while bins.len() <= bin_idx {
                    bins.push(BinTarget {
                        name: String::new(),
                        path: String::new(),
                        required_features: Vec::new(),
                    });
                }
                let bin = &mut bins[bin_idx];
                match stmt.key.as_str() {
                    "name" => bin.name = expect_toml_string(&stmt.value, stmt.line, "bin.name")?,
                    "path" => bin.path = expect_toml_string(&stmt.value, stmt.line, "bin.path")?,
                    "required-features" => {
                        bin.required_features = expect_toml_string_array(
                            &stmt.value,
                            stmt.line,
                            "bin.required-features",
                        )?;
                    }
                    _ => {}
                }
            } else if section == "dependencies" || section == "build-dependencies" {
                let target_map = if section == "dependencies" {
                    &mut deps_map
                } else {
                    &mut build_deps_map
                };
                if let Some((alias, subkey)) = stmt.key.split_once('.') {
                    let entry = ensure_dep_entry(target_map, alias)?;
                    apply_dep_field(entry, subkey, &stmt.value, stmt.line)?;
                } else {
                    let dep = parse_manifest_dep(&stmt.key, &stmt.value, stmt.line)?;
                    if target_map.len() >= MAX_DEPS_PER_PACKAGE
                        && !target_map.contains_key(&dep.alias)
                    {
                        return Err(CargoGraphError::LimitExceeded {
                            kind: "manifest dependencies",
                            limit: MAX_DEPS_PER_PACKAGE,
                        });
                    }
                    target_map.insert(dep.alias.clone(), dep);
                }
            } else if let Some(alias) = section.strip_prefix("dependencies.") {
                let entry = ensure_dep_entry(&mut deps_map, alias)?;
                apply_dep_field(entry, &stmt.key, &stmt.value, stmt.line)?;
            } else if let Some(alias) = section.strip_prefix("build-dependencies.") {
                let entry = ensure_dep_entry(&mut build_deps_map, alias)?;
                apply_dep_field(entry, &stmt.key, &stmt.value, stmt.line)?;
            } else if section == "features" {
                if features.len() >= MAX_FEATURES_PER_PACKAGE && !features.contains_key(&stmt.key) {
                    return Err(CargoGraphError::LimitExceeded {
                        kind: "manifest features",
                        limit: MAX_FEATURES_PER_PACKAGE,
                    });
                }
                let items = expect_toml_string_array(&stmt.value, stmt.line, "features")?;
                features.insert(stmt.key, items);
            }
        }

        let pkg_name = name.ok_or(CargoGraphError::MissingField {
            section: "package",
            field: "name",
        })?;
        if pkg_name.is_empty() {
            return Err(CargoGraphError::InvalidField {
                line: 1,
                field: "name",
                message: "package name must be non-empty",
            });
        }
        let pkg_version = version.unwrap_or_else(|| {
            workspace
                .map(|w| w.version.clone())
                .unwrap_or_else(|| String::from("0.0.0"))
        });
        let pkg_edition = edition.unwrap_or_else(|| String::from("2021"));
        if !matches!(pkg_edition.as_str(), "2015" | "2018" | "2021" | "2024") {
            return Err(CargoGraphError::InvalidField {
                line: 1,
                field: "edition",
                message: "expected Rust edition 2015, 2018, 2021, or 2024",
            });
        }

        for bin in &mut bins {
            if bin.name.is_empty() {
                return Err(CargoGraphError::MissingField {
                    section: "bin",
                    field: "name",
                });
            }
            if bin.path.is_empty() {
                bin.path = if bin.name == pkg_name {
                    String::from("src/main.rs")
                } else {
                    format!("src/bin/{}.rs", bin.name)
                };
            }
        }

        Ok(Self {
            name: pkg_name,
            version: pkg_version,
            edition: pkg_edition,
            build_script,
            lib,
            bins,
            dependencies: deps_map.into_values().collect(),
            build_dependencies: build_deps_map.into_values().collect(),
            features,
        })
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
    /// Returns the unit's 64-character lowercase hex SHA-256 cache key.
    pub fn cache_key_hex(&self) -> String {
        hex_encode(&self.cache_key)
    }

    /// Returns the deterministic output artifact filename for this compilation unit.
    pub fn artifact_filename(&self) -> String {
        let short = hex_encode(&self.cache_key[..8]);
        match self.kind {
            UnitKind::Lib => format!("lib{}-{short}.rlib", self.crate_name),
            UnitKind::ProcMacro => format!("lib{}-{short}.so", self.crate_name),
            UnitKind::BuildScript | UnitKind::Bin => format!("{}-{short}", self.crate_name),
        }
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
        // Index supplied manifests by `(name, version)` -> index into `packages`.
        let mut manifest_index: BTreeMap<(&str, &str), usize> = BTreeMap::new();
        for (idx, pkg_in) in packages.iter().enumerate() {
            manifest_index.insert(
                (
                    pkg_in.manifest.name.as_str(),
                    pkg_in.manifest.version.as_str(),
                ),
                idx,
            );
        }

        let root_lock_idx = lockfile.find_package(
            config.root_package.as_str(),
            config.root_version.as_deref(),
            None,
        )?;
        let root_lock = &lockfile.packages()[root_lock_idx];
        let root_man_idx = *manifest_index
            .get(&(root_lock.name, root_lock.version))
            .ok_or_else(|| CargoGraphError::MissingManifest {
                name: String::from(root_lock.name),
                version: String::from(root_lock.version),
            })?;
        let root_manifest = &packages[root_man_idx].manifest;

        let (root_kind, root_crate_name, root_source_path, root_target, bin_required_feats) =
            if let Some(bin_name) = &config.root_bin {
                let bin = root_manifest
                    .bins
                    .iter()
                    .find(|b| &b.name == bin_name)
                    .ok_or_else(|| CargoGraphError::UnknownBinTarget {
                        package: root_manifest.name.clone(),
                        bin: bin_name.clone(),
                    })?;
                (
                    UnitKind::Bin,
                    normalize_crate_name(&bin.name),
                    bin.path.clone(),
                    CompileTarget::Target,
                    bin.required_features.clone(),
                )
            } else if root_manifest.is_proc_macro() {
                (
                    UnitKind::ProcMacro,
                    root_manifest.lib_crate_name(),
                    String::from(root_manifest.lib_path()),
                    CompileTarget::Host,
                    Vec::new(),
                )
            } else {
                (
                    UnitKind::Lib,
                    root_manifest.lib_crate_name(),
                    String::from(root_manifest.lib_path()),
                    CompileTarget::Target,
                    Vec::new(),
                )
            };

        let root_key = NodeKey {
            lock_idx: root_lock_idx,
            target: root_target,
            kind: root_kind,
            crate_name: root_crate_name,
            source_path: root_source_path,
        };

        let mut nodes: BTreeMap<NodeKey, NodeWorkState> = BTreeMap::new();
        {
            let root_state = NodeWorkState::new(root_man_idx);
            nodes.insert(root_key.clone(), root_state);
            let st = nodes.get_mut(&root_key).unwrap();
            if config.use_default_features && root_manifest.features.contains_key("default") {
                st.features.insert(String::from("default"));
            }
            for feat in &config.root_features {
                validate_feature_exists(root_manifest, feat)?;
                st.features.insert(feat.clone());
            }
            for feat in &bin_required_feats {
                validate_feature_exists(root_manifest, feat)?;
                st.features.insert(feat.clone());
            }
        }

        // Fixed-point Resolver-2 host/target reachability + feature unification loop.
        for _iter in 0..MAX_FEATURE_PROPAGATION_ITERS {
            let mut changed = false;
            let keys: Vec<NodeKey> = nodes.keys().cloned().collect();

            for key in keys {
                let man_idx = nodes[&key].manifest_idx;
                let pkg_input = &packages[man_idx];
                let manifest = &pkg_input.manifest;
                let lock_pkg = &lockfile.packages()[key.lock_idx];

                // 1. Expand local feature expressions on non-build-script units.
                let mut strong_dep_feats: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
                if key.kind != UnitKind::BuildScript {
                    loop {
                        let current_feats: Vec<String> =
                            nodes[&key].features.iter().cloned().collect();
                        let mut local_added = false;
                        for feat in current_feats {
                            if let Some(rules) = manifest.features.get(&feat) {
                                for rule in rules {
                                    if let Some(dep_alias) = rule.strip_prefix("dep:") {
                                        ensure_normal_dep_exists(manifest, dep_alias)?;
                                        if nodes
                                            .get_mut(&key)
                                            .unwrap()
                                            .enabled_optional_deps
                                            .insert(String::from(dep_alias))
                                        {
                                            changed = true;
                                            local_added = true;
                                        }
                                    } else if let Some((dep_alias, sub_feat)) =
                                        rule.split_once("?/")
                                    {
                                        ensure_normal_dep_exists(manifest, dep_alias)?;
                                        if nodes
                                            .get_mut(&key)
                                            .unwrap()
                                            .weak_dep_features
                                            .entry(String::from(dep_alias))
                                            .or_default()
                                            .insert(String::from(sub_feat))
                                        {
                                            changed = true;
                                        }
                                    } else if let Some((dep_alias, sub_feat)) = rule.split_once('/')
                                    {
                                        ensure_normal_dep_exists(manifest, dep_alias)?;
                                        if nodes
                                            .get_mut(&key)
                                            .unwrap()
                                            .enabled_optional_deps
                                            .insert(String::from(dep_alias))
                                        {
                                            changed = true;
                                            local_added = true;
                                        }
                                        strong_dep_feats
                                            .entry(String::from(dep_alias))
                                            .or_default()
                                            .insert(String::from(sub_feat));
                                    } else {
                                        validate_feature_exists(manifest, rule)?;
                                        if nodes
                                            .get_mut(&key)
                                            .unwrap()
                                            .features
                                            .insert(rule.clone())
                                        {
                                            changed = true;
                                            local_added = true;
                                        }
                                    }
                                }
                            } else if manifest
                                .dependencies
                                .iter()
                                .any(|d| d.optional && d.alias == feat)
                            {
                                // Implicit Cargo feature matching an optional dependency name.
                                if nodes
                                    .get_mut(&key)
                                    .unwrap()
                                    .enabled_optional_deps
                                    .insert(feat)
                                {
                                    changed = true;
                                    local_added = true;
                                }
                            } else {
                                return Err(CargoGraphError::UnknownFeature {
                                    package: manifest.name.clone(),
                                    feature: feat,
                                });
                            }
                        }
                        if !local_added {
                            break;
                        }
                    }

                    // 2. Attach host `build.rs` unit if package has a build script.
                    if let Some(script_path) = resolve_build_script_path(pkg_input) {
                        let bs_key = NodeKey {
                            lock_idx: key.lock_idx,
                            target: CompileTarget::Host,
                            kind: UnitKind::BuildScript,
                            crate_name: String::from("build_script_build"),
                            source_path: script_path,
                        };
                        if !nodes.contains_key(&bs_key) {
                            if nodes.len() >= MAX_GRAPH_UNITS {
                                return Err(CargoGraphError::LimitExceeded {
                                    kind: "build graph units",
                                    limit: MAX_GRAPH_UNITS,
                                });
                            }
                            nodes.insert(bs_key.clone(), NodeWorkState::new(man_idx));
                            changed = true;
                        }
                        if nodes.get_mut(&key).unwrap().build_script.as_ref() != Some(&bs_key) {
                            nodes.get_mut(&key).unwrap().build_script = Some(bs_key);
                            changed = true;
                        }
                    }
                }

                // 3. Resolve outgoing dependencies (build-dependencies for BuildScript, normal
                //    dependencies for Lib / ProcMacro / Bin).
                let dep_list = if key.kind == UnitKind::BuildScript {
                    &manifest.build_dependencies
                } else {
                    &manifest.dependencies
                };
                let enabled_opt = nodes[&key].enabled_optional_deps.clone();
                let weak_map = nodes[&key].weak_dep_features.clone();

                for dep in dep_list {
                    if dep.optional && !enabled_opt.contains(&dep.alias) {
                        continue;
                    }
                    let dep_lock_idx = resolve_locked_dependency(lockfile, lock_pkg, dep)?;
                    let dep_lock = &lockfile.packages()[dep_lock_idx];
                    let dep_man_idx = *manifest_index
                        .get(&(dep_lock.name, dep_lock.version))
                        .ok_or_else(|| CargoGraphError::MissingManifest {
                            name: String::from(dep_lock.name),
                            version: String::from(dep_lock.version),
                        })?;
                    let dep_manifest = &packages[dep_man_idx].manifest;

                    let (dep_target, dep_kind) = if dep_manifest.is_proc_macro() {
                        (CompileTarget::Host, UnitKind::ProcMacro)
                    } else if key.kind == UnitKind::BuildScript || key.target == CompileTarget::Host
                    {
                        (CompileTarget::Host, UnitKind::Lib)
                    } else {
                        (CompileTarget::Target, UnitKind::Lib)
                    };

                    let dep_key = NodeKey {
                        lock_idx: dep_lock_idx,
                        target: dep_target,
                        kind: dep_kind,
                        crate_name: dep_manifest.lib_crate_name(),
                        source_path: String::from(dep_manifest.lib_path()),
                    };
                    if !nodes.contains_key(&dep_key) {
                        if nodes.len() >= MAX_GRAPH_UNITS {
                            return Err(CargoGraphError::LimitExceeded {
                                kind: "build graph units",
                                limit: MAX_GRAPH_UNITS,
                            });
                        }
                        nodes.insert(dep_key.clone(), NodeWorkState::new(dep_man_idx));
                        changed = true;
                    }

                    let extern_alias = normalize_crate_name(&dep.alias);
                    let edge_changed = nodes
                        .get_mut(&key)
                        .unwrap()
                        .extern_deps
                        .insert(extern_alias, dep_key.clone())
                        .as_ref()
                        != Some(&dep_key);
                    if edge_changed {
                        changed = true;
                    }

                    // Propagate dependency features (default + explicit + strong + weak).
                    let dep_state = nodes.get_mut(&dep_key).unwrap();
                    if dep.default_features
                        && dep_manifest.features.contains_key("default")
                        && dep_state.features.insert(String::from("default"))
                    {
                        changed = true;
                    }
                    for f in &dep.features {
                        validate_feature_exists(dep_manifest, f)?;
                        if dep_state.features.insert(f.clone()) {
                            changed = true;
                        }
                    }
                    if let Some(strongs) = strong_dep_feats.get(&dep.alias) {
                        for f in strongs {
                            validate_feature_exists(dep_manifest, f)?;
                            if dep_state.features.insert(f.clone()) {
                                changed = true;
                            }
                        }
                    }
                    if let Some(weaks) = weak_map.get(&dep.alias) {
                        for f in weaks {
                            validate_feature_exists(dep_manifest, f)?;
                            if dep_state.features.insert(f.clone()) {
                                changed = true;
                            }
                        }
                    }
                }
            }

            if !changed {
                break;
            }
        }

        // Assign canonical dense UnitIds sorted by `(pkg.name, pkg.version, target, kind, crate_name)`.
        let mut ordered_keys: Vec<NodeKey> = nodes.keys().cloned().collect();
        ordered_keys.sort_by(|a, b| {
            let pa = &lockfile.packages()[a.lock_idx];
            let pb = &lockfile.packages()[b.lock_idx];
            pa.name
                .cmp(pb.name)
                .then_with(|| pa.version.cmp(pb.version))
                .then_with(|| a.target.cmp(&b.target))
                .then_with(|| a.kind.cmp(&b.kind))
                .then_with(|| a.crate_name.cmp(&b.crate_name))
        });

        let mut key_to_id: BTreeMap<NodeKey, UnitId> = BTreeMap::new();
        for (i, k) in ordered_keys.iter().enumerate() {
            key_to_id.insert(k.clone(), UnitId(i as u32));
        }

        let unit_count = ordered_keys.len();
        let mut units: Vec<BuildUnit> = Vec::with_capacity(unit_count);
        let mut rdeps: Vec<Vec<UnitId>> = vec![Vec::new(); unit_count];
        let mut in_degree: Vec<usize> = vec![0usize; unit_count];

        for (i, key) in ordered_keys.iter().enumerate() {
            let uid = UnitId(i as u32);
            let st = &nodes[key];
            let lock_pkg = &lockfile.packages()[key.lock_idx];
            let manifest = &packages[st.manifest_idx].manifest;

            let mut deps: Vec<UnitDep> = Vec::new();
            let mut seen_prereq: BTreeSet<UnitId> = BTreeSet::new();

            if let Some(bs_key) = &st.build_script {
                let bs_id = key_to_id[bs_key];
                deps.push(UnitDep {
                    extern_name: String::new(),
                    unit_id: bs_id,
                    is_build_script: true,
                });
                if seen_prereq.insert(bs_id) {
                    in_degree[i] += 1;
                    rdeps[bs_id.index()].push(uid);
                }
            }
            for (extern_name, dep_key) in &st.extern_deps {
                let dep_id = key_to_id[dep_key];
                deps.push(UnitDep {
                    extern_name: extern_name.clone(),
                    unit_id: dep_id,
                    is_build_script: false,
                });
                if seen_prereq.insert(dep_id) {
                    in_degree[i] += 1;
                    rdeps[dep_id.index()].push(uid);
                }
            }
            deps.sort_by(|a, b| {
                a.is_build_script
                    .cmp(&b.is_build_script)
                    .then_with(|| a.extern_name.cmp(&b.extern_name))
                    .then_with(|| a.unit_id.cmp(&b.unit_id))
            });

            let target_triple = match key.target {
                CompileTarget::Host => config.host_triple.clone(),
                CompileTarget::Target => config.target_triple.clone(),
            };

            units.push(BuildUnit {
                id: uid,
                package: PackageId::new(lock_pkg.name, lock_pkg.version),
                crate_name: key.crate_name.clone(),
                source_path: key.source_path.clone(),
                edition: manifest.edition.clone(),
                target: key.target,
                target_triple,
                kind: key.kind,
                features: st.features.iter().cloned().collect(),
                deps,
                cache_key: [0u8; 32],
                wave: 0,
            });
        }
        for rev in &mut rdeps {
            rev.sort_unstable();
            rev.dedup();
        }

        // Kahn topological wave scheduling with deterministic ascending UnitId ordering.
        let mut current_wave: Vec<UnitId> = (0..unit_count)
            .filter(|&i| in_degree[i] == 0)
            .map(|i| UnitId(i as u32))
            .collect();
        let mut wave_units: Vec<UnitId> = Vec::with_capacity(unit_count);
        let mut wave_ranges: Vec<(u32, u32)> = Vec::new();
        let mut wave_idx = 0usize;

        while !current_wave.is_empty() {
            current_wave.sort_unstable();
            let start = wave_units.len() as u32;
            let mut next_wave: Vec<UnitId> = Vec::new();
            for &uid in &current_wave {
                units[uid.index()].wave = wave_idx;
                wave_units.push(uid);
                for &dependent in &rdeps[uid.index()] {
                    let deg = &mut in_degree[dependent.index()];
                    *deg -= 1;
                    if *deg == 0 {
                        next_wave.push(dependent);
                    }
                }
            }
            let end = wave_units.len() as u32;
            wave_ranges.push((start, end));
            current_wave = next_wave;
            wave_idx += 1;
        }

        if wave_units.len() < unit_count {
            let cycle = extract_exact_cycle(&units, &in_degree);
            return Err(CargoGraphError::DependencyCycle { cycle });
        }

        // Compute content-addressed SHA-256 cache keys strictly in topological wave order.
        for &uid in &wave_units {
            let idx = uid.index();
            let key = &ordered_keys[idx];
            let st = &nodes[key];
            let lock_pkg = &lockfile.packages()[key.lock_idx];
            let src_sha = packages[st.manifest_idx].source_tree_sha256;
            let digest = compute_unit_cache_key(&units, idx, src_sha, lock_pkg.checksum, config);
            units[idx].cache_key = digest;
        }

        let mut key_index: Vec<([u8; 32], UnitId)> =
            units.iter().map(|u| (u.cache_key, u.id)).collect();
        key_index.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let root_unit = key_to_id[&root_key];

        Ok(Self {
            root_unit,
            opt_level: config.opt_level.clone(),
            linker: config.linker.clone(),
            panic_abort: config.panic_abort,
            units,
            rdeps,
            wave_units,
            wave_ranges,
            key_index,
        })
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
    /// when any `(package_name, package_version)` in `changed_packages` changes.
    pub fn dirty_cone(&self, changed_packages: &[(&str, &str)]) -> Vec<UnitId> {
        let mut dirty = vec![false; self.units.len()];
        let mut stack: Vec<UnitId> = Vec::new();
        for unit in &self.units {
            if changed_packages.iter().any(|&(n, v)| {
                unit.package.name == n && (v.is_empty() || unit.package.version == v)
            }) {
                dirty[unit.id.index()] = true;
                stack.push(unit.id);
            }
        }
        while let Some(uid) = stack.pop() {
            for &dep_on_me in &self.rdeps[uid.index()] {
                if !dirty[dep_on_me.index()] {
                    dirty[dep_on_me.index()] = true;
                    stack.push(dep_on_me);
                }
            }
        }
        self.wave_units
            .iter()
            .copied()
            .filter(|uid| dirty[uid.index()])
            .collect()
    }

    /// Compares this graph against a previously built `previous` graph and returns the exact
    /// topological wave list of units whose content-addressed SHA-256 cache keys are absent from
    /// `previous` (cache misses).
    pub fn cache_misses_against(&self, previous: &BuildGraph) -> Vec<UnitId> {
        self.wave_units
            .iter()
            .copied()
            .filter(|&uid| {
                previous
                    .find_unit_by_key(&self.units[uid.index()].cache_key)
                    .is_none()
            })
            .collect()
    }

    /// Synthesizes a concrete deterministic `rustc` invocation for `unit_id` writing outputs into
    /// `artifact_dir`.
    pub fn rustc_invocation(&self, unit_id: UnitId, artifact_dir: &str) -> Option<RustcInvocation> {
        let unit = self.unit(unit_id)?;
        let dir = artifact_dir.trim_end_matches('/');
        let output_path = format!("{dir}/{}", unit.artifact_filename());

        let mut args = Vec::with_capacity(16 + unit.features.len() * 2 + unit.deps.len() * 2);
        args.push(String::from("--crate-name"));
        args.push(unit.crate_name.clone());
        args.push(format!("--edition={}", unit.edition));
        args.push(unit.source_path.clone());
        args.push(String::from("--crate-type"));
        args.push(String::from(unit.kind.rustc_crate_type()));
        args.push(String::from("--target"));
        args.push(unit.target_triple.clone());
        args.push(String::from("-C"));
        args.push(format!("opt-level={}", self.opt_level));

        if unit.target == CompileTarget::Target {
            if self.panic_abort {
                args.push(String::from("-C"));
                args.push(String::from("panic=abort"));
            }
            if unit.kind == UnitKind::Bin
                && let Some(linker) = &self.linker
            {
                args.push(String::from("-C"));
                args.push(format!("linker={linker}"));
            }
        }

        for feat in &unit.features {
            args.push(String::from("--cfg"));
            args.push(format!("feature=\"{feat}\""));
        }

        for dep in &unit.deps {
            if dep.is_build_script {
                continue;
            }
            let dep_unit = &self.units[dep.unit_id.index()];
            let dep_path = format!("{dir}/{}", dep_unit.artifact_filename());
            args.push(String::from("--extern"));
            args.push(format!("{}={dep_path}", dep.extern_name));
        }

        args.push(String::from("-o"));
        args.push(output_path.clone());

        Some(RustcInvocation {
            unit_id,
            target: unit.target,
            output_path,
            args,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct NodeKey {
    lock_idx: usize,
    target: CompileTarget,
    kind: UnitKind,
    crate_name: String,
    source_path: String,
}

#[derive(Clone, Debug)]
struct NodeWorkState {
    manifest_idx: usize,
    features: BTreeSet<String>,
    enabled_optional_deps: BTreeSet<String>,
    weak_dep_features: BTreeMap<String, BTreeSet<String>>,
    extern_deps: BTreeMap<String, NodeKey>,
    build_script: Option<NodeKey>,
}

impl NodeWorkState {
    fn new(manifest_idx: usize) -> Self {
        Self {
            manifest_idx,
            features: BTreeSet::new(),
            enabled_optional_deps: BTreeSet::new(),
            weak_dep_features: BTreeMap::new(),
            extern_deps: BTreeMap::new(),
            build_script: None,
        }
    }
}

fn normalize_crate_name(name: &str) -> String {
    name.replace('-', "_")
}

fn resolve_build_script_path(pkg: &PackageSourceInput) -> Option<String> {
    match &pkg.manifest.build_script {
        BuildScriptConfig::Disabled => None,
        BuildScriptConfig::Path(p) => Some(p.clone()),
        BuildScriptConfig::Auto => {
            if pkg.has_default_build_rs {
                Some(String::from("build.rs"))
            } else {
                None
            }
        }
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
    let matching: Vec<&LockDepRef<'_>> = parent_lock
        .dependencies
        .iter()
        .filter(|d| d.name == dep.package)
        .collect();
    if matching.len() == 1 {
        let d = matching[0];
        return lockfile.find_package(d.name, d.version, d.source);
    }
    if matching.len() > 1 {
        if let Some(req) = &dep.version {
            let clean_req = req.trim_start_matches(['^', '~', '=', ' ']);
            let mut narrowed = matching.iter().filter(|d| {
                d.version
                    .is_some_and(|v| v == clean_req || v.starts_with(clean_req))
            });
            if let Some(first) = narrowed.next()
                && narrowed.next().is_none()
            {
                return lockfile.find_package(first.name, first.version, first.source);
            }
        }
        return Err(CargoGraphError::AmbiguousLockPackage {
            name: dep.package.clone(),
            candidates: matching.len(),
        });
    }
    // Fallback: when a lockfile entry omits a dep or uses a single unique version in lockfile.
    lockfile.find_package(dep.package.as_str(), None, None)
}

fn extract_exact_cycle(units: &[BuildUnit], in_degree: &[usize]) -> Vec<String> {
    let n = units.len();
    let mut color = vec![0u8; n];
    let mut stack: Vec<usize> = Vec::new();

    for start in 0..n {
        if in_degree[start] == 0 || color[start] != 0 {
            continue;
        }
        if let Some(cycle_ids) = dfs_find_cycle(start, units, in_degree, &mut color, &mut stack) {
            return cycle_ids
                .into_iter()
                .map(|id| {
                    let u = &units[id];
                    format!(
                        "{} {} ({}, {})",
                        u.package.name,
                        u.package.version,
                        u.target.as_str(),
                        u.kind.as_str()
                    )
                })
                .collect();
        }
    }
    Vec::new()
}

fn dfs_find_cycle(
    u: usize,
    units: &[BuildUnit],
    in_degree: &[usize],
    color: &mut [u8],
    stack: &mut Vec<usize>,
) -> Option<Vec<usize>> {
    color[u] = 1;
    stack.push(u);
    for dep in &units[u].deps {
        let v = dep.unit_id.index();
        if in_degree[v] == 0 {
            continue;
        }
        if color[v] == 1 {
            let pos = stack.iter().position(|&x| x == v).unwrap_or(0);
            let mut cycle = stack[pos..].to_vec();
            cycle.push(v);
            return Some(cycle);
        }
        if color[v] == 0
            && let Some(found) = dfs_find_cycle(v, units, in_degree, color, stack)
        {
            return Some(found);
        }
    }
    stack.pop();
    color[u] = 2;
    None
}

fn compute_unit_cache_key(
    units: &[BuildUnit],
    unit_idx: usize,
    source_tree_sha256: [u8; 32],
    lock_checksum: Option<&str>,
    config: &BuildPlanConfig,
) -> [u8; 32] {
    let unit = &units[unit_idx];
    let mut hasher = Sha256::new();
    hasher.update(CACHE_KEY_DOMAIN);
    hasher.update(config.rustc_fingerprint);
    hash_len_str(&mut hasher, &unit.target_triple);
    hash_len_str(&mut hasher, unit.target.as_str());
    hash_len_str(&mut hasher, unit.kind.as_str());
    hash_len_str(&mut hasher, &unit.package.name);
    hash_len_str(&mut hasher, &unit.package.version);
    hash_len_str(&mut hasher, &unit.crate_name);
    hash_len_str(&mut hasher, &unit.source_path);
    hash_len_str(&mut hasher, &unit.edition);
    hash_len_str(&mut hasher, &config.opt_level);
    hasher.update([u8::from(
        unit.target == CompileTarget::Target && config.panic_abort,
    )]);
    if unit.target == CompileTarget::Target && unit.kind == UnitKind::Bin {
        hash_len_str(&mut hasher, config.linker.as_deref().unwrap_or(""));
    }
    hasher.update(source_tree_sha256);
    hash_len_str(&mut hasher, lock_checksum.unwrap_or(""));

    hasher.update((unit.features.len() as u64).to_le_bytes());
    for feat in &unit.features {
        hash_len_str(&mut hasher, feat);
    }

    hasher.update((unit.deps.len() as u64).to_le_bytes());
    for dep in &unit.deps {
        hasher.update([u8::from(dep.is_build_script)]);
        hash_len_str(&mut hasher, &dep.extern_name);
        hasher.update(units[dep.unit_id.index()].cache_key);
    }

    hasher.finalize().into()
}

fn hash_len_str(hasher: &mut Sha256, s: &str) {
    hasher.update((s.len() as u64).to_le_bytes());
    hasher.update(s.as_bytes());
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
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
    let mut i = start;
    while i < bytes.len() && bytes[i] != b'\n' {
        i += 1;
    }
    if i > start && bytes[i - 1] == b'\r' {
        i - 1
    } else {
        i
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

#[derive(Clone, Debug)]
enum TomlValue {
    Str(String),
    Bool(bool),
    Int,
    Array(Vec<TomlValue>),
    InlineTable(BTreeMap<String, TomlValue>),
}

#[derive(Clone, Debug)]
struct TomlStatement {
    section: String,
    bin_index: Option<usize>,
    key: String,
    value: TomlValue,
    line: usize,
}

fn parse_toml_statements(src: &str) -> Result<Vec<TomlStatement>, CargoGraphError> {
    let mut out = Vec::new();
    let mut cur_section = String::new();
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
            cur_section = String::from(header);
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
            cur_section = normalize_section_header(header, line)?;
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
        let key = parse_toml_key(raw_key, line)?;
        let (value, next_pos, next_line) = parse_toml_value(src, val_offset, line)?;
        out.push(TomlStatement {
            section: cur_section.clone(),
            bin_index: cur_bin_index,
            key,
            value,
            line,
        });
        pos = next_pos;
        line = next_line;
    }

    Ok(out)
}

fn normalize_section_header(header: &str, line: usize) -> Result<String, CargoGraphError> {
    let mut parts = Vec::new();
    let bytes = header.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let seg = if bytes[i] == b'"' || bytes[i] == b'\'' {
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
            unescape_toml_string(&header[start..i], line)?
        } else {
            let start = i;
            while i < bytes.len() && bytes[i] != b'.' && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            String::from(&header[start..i])
        };
        if seg.is_empty() {
            return Err(CargoGraphError::ParseError {
                line,
                message: "empty segment in [table] header",
            });
        }
        parts.push(seg);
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
    if parts.is_empty() {
        return Err(CargoGraphError::ParseError {
            line,
            message: "empty [table] header",
        });
    }
    Ok(parts.join("."))
}

fn parse_toml_key(raw: &str, line: usize) -> Result<String, CargoGraphError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CargoGraphError::ParseError {
            line,
            message: "empty key before '='",
        });
    }
    if trimmed.starts_with('"') || trimmed.starts_with('\'') {
        return unescape_toml_string(trimmed, line);
    }
    if trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.')
    {
        Ok(String::from(trimmed))
    } else {
        Err(CargoGraphError::ParseError {
            line,
            message: "invalid bare TOML key characters",
        })
    }
}

fn parse_toml_value(
    src: &str,
    start: usize,
    start_line: usize,
) -> Result<(TomlValue, usize, usize), CargoGraphError> {
    let bytes = src.as_bytes();
    let mut pos = start;
    while pos < bytes.len() && (bytes[pos] == b' ' || bytes[pos] == b'\t') {
        pos += 1;
    }
    if pos >= bytes.len() || bytes[pos] == b'\n' || bytes[pos] == b'\r' || bytes[pos] == b'#' {
        return Err(CargoGraphError::ParseError {
            line: start_line,
            message: "missing value after '='",
        });
    }

    let mut cur = TomlCursor {
        src,
        pos,
        line: start_line,
        depth: 0,
    };
    let val = cur.parse_value()?;
    let line_end = find_line_end(src, cur.pos);
    let trailing = strip_comment_outside_strings(&src[cur.pos..line_end]).trim();
    if !trailing.is_empty() {
        return Err(CargoGraphError::ParseError {
            line: cur.line,
            message: "unexpected trailing tokens after TOML value",
        });
    }
    let next_pos = advance_past_newline(src, line_end);
    Ok((val, next_pos, cur.line + 1))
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

    fn parse_value(&mut self) -> Result<TomlValue, CargoGraphError> {
        self.depth += 1;
        if self.depth > 16 {
            return Err(CargoGraphError::ParseError {
                line: self.line,
                message: "TOML nesting depth exceeded",
            });
        }
        let bytes = self.src.as_bytes();
        if self.pos >= bytes.len() {
            return Err(CargoGraphError::ParseError {
                line: self.line,
                message: "unexpected EOF while parsing TOML value",
            });
        }
        let res = match bytes[self.pos] {
            b'"' | b'\'' => self.parse_string().map(TomlValue::Str),
            b'[' => self.parse_array().map(TomlValue::Array),
            b'{' => self.parse_inline_table().map(TomlValue::InlineTable),
            _ => self.parse_scalar(),
        };
        self.depth -= 1;
        res
    }

    fn parse_string(&mut self) -> Result<String, CargoGraphError> {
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
                return unescape_toml_string(&self.src[start..self.pos], self.line);
            }
            self.pos += 1;
        }
        Err(CargoGraphError::ParseError {
            line: self.line,
            message: "unterminated TOML string at EOF",
        })
    }

    fn parse_array(&mut self) -> Result<Vec<TomlValue>, CargoGraphError> {
        let start_line = self.line;
        self.pos += 1; // skip '['
        let mut items = Vec::new();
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
                return Ok(items);
            }
            if items.len() >= MAX_FEATURES_PER_PACKAGE {
                return Err(CargoGraphError::LimitExceeded {
                    kind: "TOML array elements",
                    limit: MAX_FEATURES_PER_PACKAGE,
                });
            }
            items.push(self.parse_value()?);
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
                return Ok(items);
            } else {
                return Err(CargoGraphError::ParseError {
                    line: self.line,
                    message: "expected ',' or ']' in TOML array",
                });
            }
        }
    }

    fn parse_inline_table(&mut self) -> Result<BTreeMap<String, TomlValue>, CargoGraphError> {
        let start_line = self.line;
        self.pos += 1; // skip '{'
        let mut map = BTreeMap::new();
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
                return Ok(map);
            }
            let key = if bytes[self.pos] == b'"' || bytes[self.pos] == b'\'' {
                self.parse_string()?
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
                String::from(&self.src[kstart..self.pos])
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
            let val = self.parse_value()?;
            map.insert(key, val);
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
                return Ok(map);
            } else {
                return Err(CargoGraphError::ParseError {
                    line: self.line,
                    message: "expected ',' or '}' in inline table",
                });
            }
        }
    }

    fn parse_scalar(&mut self) -> Result<TomlValue, CargoGraphError> {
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
            "true" => Ok(TomlValue::Bool(true)),
            "false" => Ok(TomlValue::Bool(false)),
            _ => {
                let clean: String = tok.chars().filter(|&c| c != '_').collect();
                clean.parse::<i64>().map(|_| TomlValue::Int).map_err(|_| {
                    CargoGraphError::ParseError {
                        line: self.line,
                        message: "unsupported or malformed TOML scalar value",
                    }
                })
            }
        }
    }
}

fn unescape_toml_string(quoted: &str, line: usize) -> Result<String, CargoGraphError> {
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
    if quote == b'\'' {
        return Ok(String::from(inner));
    }
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        let Some(esc) = chars.next() else {
            return Err(CargoGraphError::ParseError {
                line,
                message: "trailing backslash escape",
            });
        };
        match esc {
            '"' => out.push('"'),
            '\\' => out.push('\\'),
            'n' => out.push('\n'),
            'r' => out.push('\r'),
            't' => out.push('\t'),
            'b' => out.push('\u{0008}'),
            'f' => out.push('\u{000C}'),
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
                let ch = char::from_u32(code).ok_or(CargoGraphError::ParseError {
                    line,
                    message: "invalid Unicode scalar value in \\uXXXX escape",
                })?;
                out.push(ch);
            }
            _ => {
                return Err(CargoGraphError::ParseError {
                    line,
                    message: "unsupported escape sequence in TOML string",
                });
            }
        }
    }
    Ok(out)
}

fn expect_toml_string(
    val: &TomlValue,
    line: usize,
    field: &'static str,
) -> Result<String, CargoGraphError> {
    match val {
        TomlValue::Str(s) => Ok(s.clone()),
        _ => Err(CargoGraphError::InvalidField {
            line,
            field,
            message: "expected string value",
        }),
    }
}

fn expect_toml_bool(
    val: &TomlValue,
    line: usize,
    field: &'static str,
) -> Result<bool, CargoGraphError> {
    match val {
        TomlValue::Bool(b) => Ok(*b),
        _ => Err(CargoGraphError::InvalidField {
            line,
            field,
            message: "expected boolean value",
        }),
    }
}

fn expect_toml_string_array(
    val: &TomlValue,
    line: usize,
    field: &'static str,
) -> Result<Vec<String>, CargoGraphError> {
    match val {
        TomlValue::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(expect_toml_string(item, line, field)?);
            }
            Ok(out)
        }
        _ => Err(CargoGraphError::InvalidField {
            line,
            field,
            message: "expected array of strings",
        }),
    }
}

fn ensure_dep_entry<'m>(
    map: &'m mut BTreeMap<String, ManifestDep>,
    alias: &str,
) -> Result<&'m mut ManifestDep, CargoGraphError> {
    if !map.contains_key(alias) {
        if map.len() >= MAX_DEPS_PER_PACKAGE {
            return Err(CargoGraphError::LimitExceeded {
                kind: "manifest dependencies",
                limit: MAX_DEPS_PER_PACKAGE,
            });
        }
        map.insert(
            String::from(alias),
            ManifestDep {
                alias: String::from(alias),
                package: String::from(alias),
                version: None,
                path: None,
                features: Vec::new(),
                default_features: true,
                optional: false,
            },
        );
    }
    Ok(map.get_mut(alias).unwrap())
}

fn parse_manifest_dep(
    alias: &str,
    val: &TomlValue,
    line: usize,
) -> Result<ManifestDep, CargoGraphError> {
    let mut dep = ManifestDep {
        alias: String::from(alias),
        package: String::from(alias),
        version: None,
        path: None,
        features: Vec::new(),
        default_features: true,
        optional: false,
    };
    match val {
        TomlValue::Str(ver) => {
            dep.version = Some(ver.clone());
            Ok(dep)
        }
        TomlValue::InlineTable(tbl) => {
            for (k, v) in tbl {
                apply_dep_field(&mut dep, k.as_str(), v, line)?;
            }
            Ok(dep)
        }
        _ => Err(CargoGraphError::InvalidField {
            line,
            field: "dependency",
            message: "expected version string or inline table",
        }),
    }
}

fn apply_dep_field(
    dep: &mut ManifestDep,
    key: &str,
    val: &TomlValue,
    line: usize,
) -> Result<(), CargoGraphError> {
    match key {
        "package" => dep.package = expect_toml_string(val, line, "package")?,
        "version" => dep.version = Some(expect_toml_string(val, line, "version")?),
        "path" => dep.path = Some(expect_toml_string(val, line, "path")?),
        "features" => dep.features = expect_toml_string_array(val, line, "features")?,
        "default-features" | "default_features" => {
            dep.default_features = expect_toml_bool(val, line, "default-features")?;
        }
        "optional" => dep.optional = expect_toml_bool(val, line, "optional")?,
        "git" | "rev" | "branch" | "tag" | "registry" | "workspace" => {}
        _ => {}
    }
    Ok(())
}
