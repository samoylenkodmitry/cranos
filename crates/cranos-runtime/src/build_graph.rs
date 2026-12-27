#![forbid(unsafe_code)]
//! Offline content-addressed incremental build graph, Cargo-compatible feature unification,
//! strict host/target plane separation, and sandboxed `build.rs` + proc-macro scheduling
//! (`#173` / `#7`, Track F Stage 3).
//!
//! Pure `#![no_std]` + `alloc` with zero `unsafe`:
//! - Separates compilation units into [`BuildPlane`] domains so host build scripts and procedural
//!   macros (`std`, host triple) never leak features or flags into `no_std` target crates, even
//!   when the exact same crate is compiled for both host and target.
//! - Resolves transitive dependencies with Cargo-compatible `default`, `dep:alias`, `alias/feat`,
//!   and weak `alias?/feat` feature unification while rejecting cycles, missing packages, and
//!   unknown features fail-closed.
//! - Computes deterministic domain-separated SHA-256 [`ArtifactFingerprint`]s and verifies
//!   [`IncrementalArtifactCache`] entries on every lookup so unaffected crates retain 100% cache hits.
//! - Enforces [`SandboxBuildDirectives`] and [`ProcMacroPolicyEnvelope`] invariants so build scripts
//!   and procedural macros cannot perform network I/O, traverse paths, or escape workspace stores.

use alloc::{
    collections::{BTreeMap, VecDeque},
    string::String,
    vec,
    vec::Vec,
};
use core::borrow::Borrow;
use core::cmp::Ordering;
use core::fmt::{self, Write as _};

use sha2::{Digest, Sha256};

/// Maximum packages allowed in a single offline workspace graph.
pub const MAX_WORKSPACE_PACKAGES: usize = 512;
/// Default maximum bytes accepted from a sandboxed `build.rs` directive stream.
pub const DEFAULT_MAX_DIRECTIVE_BYTES: usize = 64 * 1024;
/// Default maximum `cargo:rustc-cfg=` entries emitted by a single build script.
pub const DEFAULT_MAX_CFGS: usize = 64;
/// Default maximum `cargo:rustc-env=` entries emitted by a single build script.
pub const DEFAULT_MAX_ENVS: usize = 64;
/// Default maximum `cargo:rerun-if-changed=` entries emitted by a single build script.
pub const DEFAULT_MAX_RERUN_PATHS: usize = 128;
/// Default maximum `cargo:rustc-link-search=` entries emitted by a single build script.
pub const DEFAULT_MAX_LINK_SEARCH_PATHS: usize = 16;

/// Stable identifier of one crate version inside an offline workspace.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PackageId {
    pub name: String,
    pub version: String,
}

impl PackageId {
    /// Creates a canonical package identifier `(name, version)`.
    pub fn new(name: &str, version: &str) -> Self {
        Self {
            name: String::from(name),
            version: String::from(version),
        }
    }
}

/// Compilation domain and artifact role separating host tools from bare-metal/Ring-3 targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BuildPlane {
    HostBuildScript,
    HostProcMacro,
    TargetLib,
    TargetBin,
    TargetKernel,
}

impl BuildPlane {
    /// Returns the canonical lowercase plane label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HostBuildScript => "host_build_script",
            Self::HostProcMacro => "host_proc_macro",
            Self::TargetLib => "target_lib",
            Self::TargetBin => "target_bin",
            Self::TargetKernel => "target_kernel",
        }
    }

    /// Returns `true` when this unit compiles and executes on the host tool plane (`std`).
    pub const fn is_host(self) -> bool {
        matches!(self, Self::HostBuildScript | Self::HostProcMacro)
    }

    /// Returns `true` when this unit compiles for the `no_std` CranOS target plane.
    pub const fn is_target(self) -> bool {
        !self.is_host()
    }
}

/// Cargo dependency edge classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DepKind {
    Normal,
    Build,
    ProcMacro,
}

/// Declarative dependency edge inside a package manifest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DependencySpec {
    pub pkg: PackageId,
    pub dep_name: String,
    pub kind: DepKind,
    pub optional: bool,
    pub default_features: bool,
    pub features: Vec<String>,
}

impl DependencySpec {
    /// Constructs a required dependency edge with default features enabled.
    pub fn required(pkg: PackageId, kind: DepKind) -> Self {
        let dep_name = pkg.name.clone();
        Self {
            pkg,
            dep_name,
            kind,
            optional: false,
            default_features: true,
            features: Vec::new(),
        }
    }

    /// Overrides the Cargo manifest alias (`dep:<alias>`, `<alias>/<feat>`, `<alias>?/<feat>`).
    pub fn with_alias(mut self, alias: &str) -> Self {
        self.dep_name = String::from(alias);
        self
    }

    /// Marks whether the dependency is optional (`dep:<alias>` activation).
    pub fn with_optional(mut self, optional: bool) -> Self {
        self.optional = optional;
        self
    }

    /// Sets whether Cargo's `"default"` feature on the dependency is requested.
    pub fn with_default_features(mut self, enabled: bool) -> Self {
        self.default_features = enabled;
        self
    }

    /// Appends features requested across this dependency edge.
    pub fn with_features(mut self, features: &[&str]) -> Self {
        let mut out = Vec::with_capacity(features.len());
        for &s in features {
            out.push(String::from(s));
        }
        self.features = out;
        self
    }
}

/// Package manifest registered in an offline [`WorkspaceGraph`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackageSpec {
    pub id: PackageId,
    pub proc_macro: bool,
    pub has_build_script: bool,
    pub source_tree_sha256: [u8; 32],
    pub build_script_sha256: Option<[u8; 32]>,
    pub features: BTreeMap<String, Vec<String>>,
    pub dependencies: Vec<DependencySpec>,
    pub build_dependencies: Vec<DependencySpec>,
}

impl PackageSpec {
    /// Creates a library/binary package specification pinned to `source_tree_sha256`.
    pub fn new(id: PackageId, source_tree_sha256: [u8; 32]) -> Self {
        Self {
            id,
            proc_macro: false,
            has_build_script: false,
            source_tree_sha256,
            build_script_sha256: None,
            features: BTreeMap::new(),
            dependencies: Vec::new(),
            build_dependencies: Vec::new(),
        }
    }

    /// Marks this crate as a host procedural macro crate (`proc-macro = true`).
    pub fn as_proc_macro(mut self, enabled: bool) -> Self {
        self.proc_macro = enabled;
        self
    }

    /// Enables a sandboxed `build.rs` script pinned to `script_sha256`.
    pub fn with_build_script(mut self, script_sha256: [u8; 32]) -> Self {
        self.has_build_script = true;
        self.build_script_sha256 = Some(script_sha256);
        self
    }

    /// Declares a named feature (`features[name] = activates`).
    pub fn with_feature(mut self, name: &str, activates: &[&str]) -> Self {
        let mut out = Vec::with_capacity(activates.len());
        for &s in activates {
            out.push(String::from(s));
        }
        self.features.insert(String::from(name), out);
        self
    }

    /// Appends a normal or proc-macro dependency edge.
    pub fn with_dep(mut self, dep: DependencySpec) -> Self {
        match dep.kind {
            DepKind::Build => self.build_dependencies.push(dep),
            DepKind::Normal | DepKind::ProcMacro => self.dependencies.push(dep),
        }
        self
    }
}

/// Fail-closed typed errors emitted during graph validation, feature unification, sandboxing, or
/// cache verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BuildGraphError {
    DuplicatePackage(String),
    MissingPackage(String),
    MissingDependency { package: String, dep: String },
    UnknownFeature { package: String, feature: String },
    DependencyCycle(Vec<String>),
    HostTargetLeak(String),
    SandboxPolicyViolation(String),
    CorruptCacheEntry(String),
    CacheCapacityExceeded(String),
}

/// Unique node key in a resolved build graph separating host vs target domains and build scripts
/// from library/macro units.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BuildUnitKey {
    pub package: PackageId,
    pub plane: BuildPlane,
    pub is_build_script: bool,
}

/// Root build target request supplied to [`WorkspaceGraph::resolve`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuildRequest {
    pub root: PackageId,
    pub root_plane: BuildPlane,
    pub default_features: bool,
    pub features: Vec<String>,
}

/// Resolved compilation environment defining distinct host vs target triples, rustflags, and
/// pinned offline toolchain/sysroot digests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuildEnvironment {
    pub host_triple: String,
    pub target_triple: String,
    pub host_rustflags: Vec<String>,
    pub target_rustflags: Vec<String>,
    pub compiler_sha256: [u8; 32],
    pub sysroot_sha256: [u8; 32],
}

impl Default for BuildEnvironment {
    fn default() -> Self {
        Self {
            host_triple: String::from("x86_64-unknown-cranos"),
            target_triple: String::from("x86_64-cranos"),
            host_rustflags: vec![String::from("-Copt-level=2")],
            target_rustflags: vec![String::from("-Cpanic=abort"), String::from("-Copt-level=3")],
            compiler_sha256: [0xC1; 32],
            sysroot_sha256: [0x51; 32],
        }
    }
}

impl BuildEnvironment {
    /// Returns the target triple bound to `plane` (`host_triple` vs `target_triple`).
    pub fn triple_for(&self, plane: BuildPlane) -> &str {
        if plane.is_host() {
            &self.host_triple
        } else {
            &self.target_triple
        }
    }

    /// Returns compiler flags bound strictly to `plane`.
    pub fn rustflags_for(&self, plane: BuildPlane) -> &[String] {
        if plane.is_host() {
            &self.host_rustflags
        } else {
            &self.target_rustflags
        }
    }
}

/// Policy limits enforced when parsing untrusted `build.rs` outputs and running proc macros.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SandboxPolicyLimits {
    pub max_directive_bytes: usize,
    pub max_cfgs: usize,
    pub max_envs: usize,
    pub max_rerun_paths: usize,
    pub max_link_search_paths: usize,
    pub allowed_store_prefixes: Vec<String>,
}

impl Default for SandboxPolicyLimits {
    fn default() -> Self {
        Self {
            max_directive_bytes: DEFAULT_MAX_DIRECTIVE_BYTES,
            max_cfgs: DEFAULT_MAX_CFGS,
            max_envs: DEFAULT_MAX_ENVS,
            max_rerun_paths: DEFAULT_MAX_RERUN_PATHS,
            max_link_search_paths: DEFAULT_MAX_LINK_SEARCH_PATHS,
            allowed_store_prefixes: Vec::new(),
        }
    }
}

/// Capability envelope enforced for `HostBuildScript` and `HostProcMacro` execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProcMacroPolicyEnvelope {
    pub allow_network: bool,
    pub allow_host_fs: bool,
    pub allow_subprocess: bool,
    pub max_output_bytes: usize,
}

impl Default for ProcMacroPolicyEnvelope {
    fn default() -> Self {
        Self {
            allow_network: false,
            allow_host_fs: false,
            allow_subprocess: false,
            max_output_bytes: 2 * 1024 * 1024,
        }
    }
}

impl ProcMacroPolicyEnvelope {
    /// Strict zero-network, zero-host-FS, zero-subprocess offline policy validation.
    pub fn validate(&self) -> Result<(), BuildGraphError> {
        if self.allow_network || self.allow_host_fs || self.allow_subprocess {
            return Err(BuildGraphError::SandboxPolicyViolation(String::from(
                "proc-macro/build.rs sandbox forbids network, ambient host FS, and subprocess spawning",
            )));
        }
        if self.max_output_bytes == 0 {
            return Err(BuildGraphError::SandboxPolicyViolation(String::from(
                "proc-macro max_output_bytes must be non-zero",
            )));
        }
        Ok(())
    }
}

/// Validated directives parsed from an isolated `build.rs` stdout stream.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SandboxBuildDirectives {
    pub cfgs: Vec<String>,
    pub envs: Vec<(String, String)>,
    pub rerun_if_changed: Vec<String>,
    pub link_search: Vec<String>,
}

impl SandboxBuildDirectives {
    /// Parses and validates `cargo:*` lines fail-closed against `limits`.
    pub fn parse_stdout(raw: &str, limits: &SandboxPolicyLimits) -> Result<Self, BuildGraphError> {
        let mut out = Self::default();
        out.parse_stdout_into(raw, limits)?;
        Ok(out)
    }

    /// Parses and validates `cargo:*` lines directly into `self`, reusing existing vector
    /// capacities and preserving exact sorted deduplicated field order without `BTreeSet`/`BTreeMap`.
    pub fn parse_stdout_into(
        &mut self,
        raw: &str,
        limits: &SandboxPolicyLimits,
    ) -> Result<(), BuildGraphError> {
        let mut str_pool = [const { String::new() }; 32];
        let mut str_pool_len = 0usize;
        for list in [
            &mut self.cfgs,
            &mut self.rerun_if_changed,
            &mut self.link_search,
        ] {
            while str_pool_len < str_pool.len()
                && let Some(mut s) = list.pop()
            {
                s.clear();
                str_pool[str_pool_len] = s;
                str_pool_len += 1;
            }
            list.clear();
        }
        let mut env_pool = [const { (String::new(), String::new()) }; 16];
        let mut env_pool_len = 0usize;
        while env_pool_len < env_pool.len()
            && let Some((mut k, mut v)) = self.envs.pop()
        {
            k.clear();
            v.clear();
            env_pool[env_pool_len] = (k, v);
            env_pool_len += 1;
        }
        self.envs.clear();

        if raw.len() > limits.max_directive_bytes {
            let mut s = String::with_capacity(64);
            s.push_str("build.rs directive stream (");
            crate::notices::push_u64_dec(&mut s, raw.len() as u64);
            s.push_str(" B) exceeds limit (");
            crate::notices::push_u64_dec(&mut s, limits.max_directive_bytes as u64);
            s.push_str(" B)");
            return Err(BuildGraphError::SandboxPolicyViolation(s));
        }

        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Some(rest) = trimmed.strip_prefix("cargo:") else {
                continue;
            };
            if let Some(cfg) = rest.strip_prefix("rustc-cfg=") {
                validate_cfg_expr(cfg)?;
                insert_sorted_unique_str_pooled(
                    &mut self.cfgs,
                    cfg,
                    limits.max_cfgs,
                    "cargo:rustc-cfg",
                    &mut str_pool,
                    &mut str_pool_len,
                )?;
            } else if let Some(env_kv) = rest.strip_prefix("rustc-env=") {
                let (k, v) = env_kv.split_once('=').ok_or_else(|| {
                    BuildGraphError::SandboxPolicyViolation(String::from(
                        "cargo:rustc-env missing '=' separator",
                    ))
                })?;
                validate_env_pair(k, v)?;
                match self
                    .envs
                    .binary_search_by(|(cur_k, _)| cur_k.as_str().cmp(k))
                {
                    Ok(idx) => {
                        self.envs[idx].1.clear();
                        self.envs[idx].1.push_str(v);
                    }
                    Err(idx) => {
                        if self.envs.len() >= limits.max_envs {
                            let mut s = String::with_capacity(48);
                            s.push_str("cargo:rustc-env count exceeds limit ");
                            crate::notices::push_u64_dec(&mut s, limits.max_envs as u64);
                            return Err(BuildGraphError::SandboxPolicyViolation(s));
                        }
                        let (mut ks, mut vs) = if env_pool_len > 0 {
                            env_pool_len -= 1;
                            core::mem::take(&mut env_pool[env_pool_len])
                        } else {
                            (String::new(), String::new())
                        };
                        ks.push_str(k);
                        vs.push_str(v);
                        self.envs.insert(idx, (ks, vs));
                    }
                }
            } else if let Some(path) = rest.strip_prefix("rerun-if-changed=") {
                let clean = validate_in_store_path(path, &limits.allowed_store_prefixes)?;
                insert_sorted_unique_str_pooled(
                    &mut self.rerun_if_changed,
                    clean,
                    limits.max_rerun_paths,
                    "cargo:rerun-if-changed",
                    &mut str_pool,
                    &mut str_pool_len,
                )?;
            } else if let Some(spec) = rest.strip_prefix("rustc-link-search=") {
                let path = spec.split_once('=').map_or(spec, |(_, p)| p);
                let clean = validate_in_store_path(path, &limits.allowed_store_prefixes)?;
                insert_sorted_unique_str_pooled(
                    &mut self.link_search,
                    clean,
                    limits.max_link_search_paths,
                    "cargo:rustc-link-search",
                    &mut str_pool,
                    &mut str_pool_len,
                )?;
            } else if let Some(msg) = rest.strip_prefix("warning=") {
                if msg.contains('\0') {
                    return Err(BuildGraphError::SandboxPolicyViolation(String::from(
                        "control byte in cargo:warning directive",
                    )));
                }
            } else {
                let mut s = String::with_capacity(48 + rest.len());
                s.push_str("unsupported or unsafe build.rs directive 'cargo:");
                s.push_str(rest);
                s.push('\'');
                return Err(BuildGraphError::SandboxPolicyViolation(s));
            }
        }

        Ok(())
    }

    /// Computes a canonical SHA-256 digest over every validated directive field.
    pub fn canonical_sha256(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"CRANOS_SANDBOX_DIR_V1");
        hash_str_list(&mut h, &self.cfgs);
        h.update((self.envs.len() as u32).to_le_bytes());
        for (k, v) in &self.envs {
            hash_len_bytes(&mut h, k.as_bytes());
            hash_len_bytes(&mut h, v.as_bytes());
        }
        hash_str_list(&mut h, &self.rerun_if_changed);
        hash_str_list(&mut h, &self.link_search);
        h.finalize().into()
    }
}

/// Content-addressed SHA-256 build fingerprint of a single compilation unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ArtifactFingerprint(pub [u8; 32]);

impl ArtifactFingerprint {
    /// Formats the 256-bit fingerprint into a stack-allocated 64-byte lowercase ASCII hex array.
    #[inline]
    pub const fn to_hex_array(self) -> [u8; 64] {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut buf = [0u8; 64];
        let mut i = 0usize;
        while i < 32 {
            let b = self.0[i];
            buf[i * 2] = HEX[(b >> 4) as usize];
            buf[i * 2 + 1] = HEX[(b & 0x0F) as usize];
            i += 1;
        }
        buf
    }

    /// Appends the 64-char lowercase hex fingerprint directly into `out` without clearing `out`
    /// or invoking `core::fmt`.
    #[inline]
    pub fn append_hex_into(self, out: &mut String) {
        let buf = self.to_hex_array();
        if let Ok(s) = core::str::from_utf8(&buf) {
            out.push_str(s);
        }
    }

    /// Clears `out` and writes the 64-char lowercase hex fingerprint directly into `out`.
    #[inline]
    pub fn write_hex_into(self, out: &mut String) {
        out.clear();
        self.append_hex_into(out);
    }

    /// Writes the 64-char lowercase hex fingerprint directly into `out` without allocating.
    pub fn write_hex(self, out: &mut impl core::fmt::Write) {
        let buf = self.to_hex_array();
        if let Ok(s) = core::str::from_utf8(&buf) {
            let _ = out.write_str(s);
        }
    }

    /// Formats the 256-bit fingerprint as lowercase hex.
    pub fn to_hex(self) -> String {
        let mut out = String::with_capacity(64);
        self.append_hex_into(&mut out);
        out
    }
}

trait UnitKeyLookup {
    fn key_parts(&self) -> (&str, &str, BuildPlane, bool);
}

impl UnitKeyLookup for BuildUnitKey {
    #[inline]
    fn key_parts(&self) -> (&str, &str, BuildPlane, bool) {
        (
            self.package.name.as_str(),
            self.package.version.as_str(),
            self.plane,
            self.is_build_script,
        )
    }
}

struct BorrowedUnitKey<'a>(&'a PackageId, BuildPlane, bool);

impl UnitKeyLookup for BorrowedUnitKey<'_> {
    #[inline]
    fn key_parts(&self) -> (&str, &str, BuildPlane, bool) {
        (
            self.0.name.as_str(),
            self.0.version.as_str(),
            self.1,
            self.2,
        )
    }
}

impl PartialEq for dyn UnitKeyLookup + '_ {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.key_parts() == other.key_parts()
    }
}

impl Eq for dyn UnitKeyLookup + '_ {}

impl PartialOrd for dyn UnitKeyLookup + '_ {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for dyn UnitKeyLookup + '_ {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.key_parts().cmp(&other.key_parts())
    }
}

impl<'a> Borrow<dyn UnitKeyLookup + 'a> for BuildUnitKey {
    #[inline]
    fn borrow(&self) -> &(dyn UnitKeyLookup + 'a) {
        self
    }
}

/// Validated, feature-unified node inside a [`ResolvedBuildGraph`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedUnit {
    pub key: BuildUnitKey,
    pub source_tree_sha256: [u8; 32],
    pub unified_features: Vec<String>,
    pub active_optional_deps: Vec<String>,
    pub deps: Vec<(String, BuildUnitKey)>,
}

/// Completely validated and host/target-separated build dependency graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedBuildGraph {
    pub root: BuildUnitKey,
    pub units: BTreeMap<BuildUnitKey, ResolvedUnit>,
}

impl ResolvedBuildGraph {
    /// Looks up a resolved compilation unit by `(package, plane)` with zero heap allocations.
    pub fn unit(
        &self,
        pkg: &PackageId,
        plane: BuildPlane,
        is_build_script: bool,
    ) -> Option<&ResolvedUnit> {
        let key = BorrowedUnitKey(pkg, plane, is_build_script);
        self.units.get(&key as &dyn UnitKeyLookup)
    }
}

/// In-memory workspace package registry supporting dependency/feature validation and resolution.
#[derive(Clone, Debug, Default)]
pub struct WorkspaceGraph {
    packages: BTreeMap<PackageId, PackageSpec>,
}

impl WorkspaceGraph {
    /// Creates an empty offline workspace registry.
    pub const fn new() -> Self {
        Self {
            packages: BTreeMap::new(),
        }
    }

    /// Registers a validated [`PackageSpec`]. Rejects duplicate package IDs or out-of-budget graphs.
    pub fn add_package(&mut self, spec: PackageSpec) -> Result<(), BuildGraphError> {
        if self.packages.len() >= MAX_WORKSPACE_PACKAGES {
            return Err(BuildGraphError::CacheCapacityExceeded(String::from(
                "workspace package count exceeds limit",
            )));
        }
        if spec.id.name.is_empty() || spec.id.version.is_empty() {
            return Err(BuildGraphError::MissingPackage(String::from(
                "package name and version must be non-empty",
            )));
        }
        if self.packages.contains_key(&spec.id) {
            return Err(BuildGraphError::DuplicatePackage(fmt_at_pair(
                &spec.id.name,
                &spec.id.version,
            )));
        }
        if spec.has_build_script && spec.build_script_sha256.is_none() {
            let mut s = String::with_capacity(56 + spec.id.name.len() + spec.id.version.len());
            s.push_str("package ");
            s.push_str(&spec.id.name);
            s.push('@');
            s.push_str(&spec.id.version);
            s.push_str(" declares build script without SHA-256 pin");
            return Err(BuildGraphError::SandboxPolicyViolation(s));
        }
        self.packages.insert(spec.id.clone(), spec);
        Ok(())
    }

    /// Updates the `source_tree_sha256` pin of an existing crate to simulate an incremental edit.
    pub fn update_source_sha256(
        &mut self,
        pkg: &PackageId,
        new_sha256: [u8; 32],
    ) -> Result<(), BuildGraphError> {
        let Some(spec) = self.packages.get_mut(pkg) else {
            return Err(BuildGraphError::MissingPackage(fmt_at_pair(
                &pkg.name,
                &pkg.version,
            )));
        };
        spec.source_tree_sha256 = new_sha256;
        Ok(())
    }

    /// Resolves `request`, unifies Cargo features independently per host vs target plane, verifies
    /// static feature validity, and rejects dependency cycles fail-closed.
    pub fn resolve(&self, request: &BuildRequest) -> Result<ResolvedBuildGraph, BuildGraphError> {
        let mut scratch = ResolveScratch::new();
        self.resolve_with_scratch(request, &mut scratch)
    }

    fn resolve_core_into<'a>(
        &'a self,
        request: &BuildRequest,
        scratch: &mut ResolveScratch,
        specs_buf: &mut [Option<&'a PackageSpec>; MAX_WORKSPACE_PACKAGES],
    ) -> Result<usize, BuildGraphError> {
        let mut pkg_count = 0usize;
        for spec in self.packages.values() {
            if pkg_count >= MAX_WORKSPACE_PACKAGES {
                return Err(BuildGraphError::CacheCapacityExceeded(String::from(
                    "workspace package count exceeds limit",
                )));
            }
            specs_buf[pkg_count] = Some(spec);
            pkg_count += 1;
        }
        let specs = &specs_buf[..pkg_count];
        scratch.reset(specs);

        let Some(root_idx) = scratch.find_pkg_idx(specs, &request.root) else {
            return Err(BuildGraphError::MissingPackage(fmt_at_pair(
                &request.root.name,
                &request.root.version,
            )));
        };
        let root_spec = specs[root_idx as usize].expect("bounded package index");
        self.validate_all_packages(specs, scratch)?;

        if request.root_plane.is_target() && root_spec.proc_macro {
            let plane_s = request.root_plane.as_str();
            let mut s = String::with_capacity(48 + root_spec.id.name.len() + plane_s.len());
            s.push_str("proc-macro crate ");
            s.push_str(&root_spec.id.name);
            s.push_str(" cannot be resolved on target plane ");
            s.push_str(plane_s);
            return Err(BuildGraphError::HostTargetLeak(s));
        }

        let root_unit = scratch.ensure_unit(root_idx, request.root_plane, false);
        if request.default_features && root_spec.features.contains_key("default") {
            scratch.queue_feature(root_unit, "default", root_spec)?;
        }
        for f in &request.features {
            scratch.queue_feature(root_unit, f, root_spec)?;
        }

        while let Some(unit_idx) = scratch.work.pop_front() {
            scratch.nodes[unit_idx as usize].in_work = false;
            let (pkg_idx, plane, is_build_script, expanded_base) = {
                let n = &scratch.nodes[unit_idx as usize];
                (n.pkg_idx, n.plane, n.is_build_script, n.expanded_base)
            };
            let spec = specs[pkg_idx as usize].expect("bounded package index");

            if !expanded_base {
                if is_build_script {
                    for bdep in &spec.build_dependencies {
                        let bdep_alias = scratch.arena.intern(&bdep.dep_name);
                        if !bdep.optional || scratch.is_opt_active(unit_idx, bdep_alias) {
                            scratch
                                .activate_dep_edge_sym(specs, unit_idx, plane, bdep, bdep_alias)?;
                        }
                    }
                } else {
                    if spec.has_build_script {
                        let bs_unit =
                            scratch.ensure_unit(pkg_idx, BuildPlane::HostBuildScript, true);
                        let bs_alias = scratch.arena.intern("build-script");
                        scratch.ensure_edge(unit_idx, bs_alias, bs_unit);
                    }
                    for dep in &spec.dependencies {
                        let dep_alias = scratch.arena.intern(&dep.dep_name);
                        if !dep.optional || scratch.is_opt_active(unit_idx, dep_alias) {
                            scratch
                                .activate_dep_edge_sym(specs, unit_idx, plane, dep, dep_alias)?;
                        }
                    }
                }
                scratch.nodes[unit_idx as usize].expanded_base = true;
            }

            if is_build_script {
                loop {
                    let next_opt = {
                        let n = &mut scratch.nodes[unit_idx as usize];
                        if n.opt_cursor >= n.opt_deps.len() {
                            None
                        } else {
                            let sym = n.opt_deps[n.opt_cursor];
                            n.opt_cursor += 1;
                            Some(sym)
                        }
                    };
                    let Some(opt_sym) = next_opt else {
                        break;
                    };
                    for bdep in &spec.build_dependencies {
                        if bdep.optional && bdep.dep_name == scratch.arena.get(opt_sym) {
                            scratch.activate_dep_edge_sym(specs, unit_idx, plane, bdep, opt_sym)?;
                        }
                    }
                }
                continue;
            }

            loop {
                if let Some(opt_sym) = {
                    let n = &mut scratch.nodes[unit_idx as usize];
                    if n.opt_cursor < n.opt_deps.len() {
                        let sym = n.opt_deps[n.opt_cursor];
                        n.opt_cursor += 1;
                        Some(sym)
                    } else {
                        None
                    }
                } {
                    for dep in &spec.dependencies {
                        if dep.optional && dep.dep_name == scratch.arena.get(opt_sym) {
                            scratch.activate_dep_edge_sym(specs, unit_idx, plane, dep, opt_sym)?;
                        }
                    }
                    // Promote any earlier `<alias>?/<feat>` rules whose weak optional dep just activated.
                    let mut p = 0usize;
                    while p < scratch.nodes[unit_idx as usize].pending_weak.len() {
                        let (alias_sym, sub_sym) = scratch.nodes[unit_idx as usize].pending_weak[p];
                        if alias_sym == opt_sym {
                            scratch.nodes[unit_idx as usize].pending_weak.swap_remove(p);
                            let alias_str = scratch.arena.get(alias_sym);
                            let dep = find_dep_by_alias(spec, alias_str, false)?;
                            let dep_idx =
                                scratch.find_pkg_idx(specs, &dep.pkg).ok_or_else(|| {
                                    BuildGraphError::MissingPackage(dep.pkg.name.clone())
                                })?;
                            let dep_spec = specs[dep_idx as usize].expect("bounded package index");
                            let target_plane = dep_target_plane(plane, dep, dep_spec);
                            let target_unit = scratch.ensure_unit(dep_idx, target_plane, false);
                            validate_feature_target(dep_spec, scratch.arena.get(sub_sym))?;
                            scratch.queue_feature_sym(target_unit, sub_sym);
                        } else {
                            p += 1;
                        }
                    }
                    continue;
                }

                let next_feat = {
                    let n = &mut scratch.nodes[unit_idx as usize];
                    if n.feat_cursor < n.features.len() {
                        let sym = n.features[n.feat_cursor];
                        n.feat_cursor += 1;
                        Some(sym)
                    } else {
                        None
                    }
                };
                let Some(feat_sym) = next_feat else {
                    break;
                };
                let feat_name = scratch.arena.get(feat_sym);
                let Some((_k, items)) = spec.features.get_key_value(feat_name) else {
                    let is_implicit_opt = spec
                        .dependencies
                        .iter()
                        .any(|d| d.optional && d.dep_name == feat_name);
                    if is_implicit_opt {
                        scratch.activate_opt_dep_sym(unit_idx, feat_sym);
                    }
                    continue;
                };
                for item in items {
                    if let Some(opt_alias) = item.strip_prefix("dep:") {
                        scratch.activate_opt_dep(unit_idx, opt_alias);
                    } else if let Some((alias, sub_feat)) = item.split_once("?/") {
                        let dep = find_dep_by_alias(spec, alias, false)?;
                        let alias_sym = scratch.arena.intern(alias);
                        if !dep.optional || scratch.is_opt_active(unit_idx, alias_sym) {
                            let dep_idx =
                                scratch.find_pkg_idx(specs, &dep.pkg).ok_or_else(|| {
                                    BuildGraphError::MissingPackage(dep.pkg.name.clone())
                                })?;
                            let dep_spec = specs[dep_idx as usize].expect("bounded package index");
                            let target_plane = dep_target_plane(plane, dep, dep_spec);
                            let target_unit = scratch.ensure_unit(dep_idx, target_plane, false);
                            scratch.queue_feature(target_unit, sub_feat, dep_spec)?;
                        } else {
                            let sub_sym = scratch.arena.intern(sub_feat);
                            let weak = &mut scratch.nodes[unit_idx as usize].pending_weak;
                            if !weak.contains(&(alias_sym, sub_sym)) {
                                weak.push((alias_sym, sub_sym));
                            }
                        }
                    } else if let Some((alias, sub_feat)) = item.split_once('/') {
                        let dep = find_dep_by_alias(spec, alias, false)?;
                        if dep.optional {
                            scratch.activate_opt_dep(unit_idx, alias);
                        }
                        scratch.activate_dep_edge(specs, unit_idx, plane, dep)?;
                        let dep_idx = scratch
                            .find_pkg_idx(specs, &dep.pkg)
                            .ok_or_else(|| BuildGraphError::MissingPackage(dep.pkg.name.clone()))?;
                        let dep_spec = specs[dep_idx as usize].expect("bounded package index");
                        let target_plane = dep_target_plane(plane, dep, dep_spec);
                        let target_unit = scratch.ensure_unit(dep_idx, target_plane, false);
                        scratch.queue_feature(target_unit, sub_feat, dep_spec)?;
                    } else {
                        scratch.queue_feature(unit_idx, item, spec)?;
                    }
                }
            }
        }

        scratch.detect_cycles(specs)?;
        Ok(pkg_count)
    }

    /// Resolves `request` using reusable `scratch` storage to avoid repeated per-node tree and
    /// string allocations during graph traversal and validation.
    pub fn resolve_with_scratch(
        &self,
        request: &BuildRequest,
        scratch: &mut ResolveScratch,
    ) -> Result<ResolvedBuildGraph, BuildGraphError> {
        const NONE_SPEC: Option<&PackageSpec> = None;
        let mut specs_buf: [Option<&PackageSpec>; MAX_WORKSPACE_PACKAGES] =
            [NONE_SPEC; MAX_WORKSPACE_PACKAGES];
        let pkg_count = self.resolve_core_into(request, scratch, &mut specs_buf)?;
        let specs = &specs_buf[..pkg_count];
        let root_node = &scratch.nodes[0];
        let root_key = scratch.materialize_unit_key(root_node, specs);
        let mut units = BTreeMap::new();

        for i in 0..scratch.node_count {
            let node = &scratch.nodes[i];
            let key = scratch.materialize_unit_key(node, specs);
            let spec = specs[node.pkg_idx as usize].expect("bounded package index");
            let source_tree_sha256 = if key.is_build_script {
                spec.build_script_sha256.unwrap_or(spec.source_tree_sha256)
            } else {
                spec.source_tree_sha256
            };

            scratch.sort_buf.clear();
            scratch.sort_buf.extend_from_slice(&node.features);
            scratch
                .sort_buf
                .sort_unstable_by(|&a, &b| scratch.arena.get(a).cmp(scratch.arena.get(b)));
            let mut unified_features = Vec::with_capacity(scratch.sort_buf.len());
            for &sym in &scratch.sort_buf {
                unified_features.push(String::from(scratch.arena.get(sym)));
            }

            scratch.sort_buf.clear();
            scratch.sort_buf.extend_from_slice(&node.opt_deps);
            scratch
                .sort_buf
                .sort_unstable_by(|&a, &b| scratch.arena.get(a).cmp(scratch.arena.get(b)));
            let mut active_optional_deps = Vec::with_capacity(scratch.sort_buf.len());
            for &sym in &scratch.sort_buf {
                active_optional_deps.push(String::from(scratch.arena.get(sym)));
            }

            scratch.edge_sort_buf.clear();
            scratch.edge_sort_buf.extend_from_slice(&node.edges);
            scratch
                .edge_sort_buf
                .sort_unstable_by(|&(a_sym, a_dst), &(b_sym, b_dst)| {
                    scratch
                        .arena
                        .get(a_sym)
                        .cmp(scratch.arena.get(b_sym))
                        .then_with(|| {
                            let na = &scratch.nodes[a_dst as usize];
                            let nb = &scratch.nodes[b_dst as usize];
                            na.pkg_idx
                                .cmp(&nb.pkg_idx)
                                .then(na.plane.cmp(&nb.plane))
                                .then(na.is_build_script.cmp(&nb.is_build_script))
                        })
                });
            let mut deps = Vec::with_capacity(scratch.edge_sort_buf.len());
            for &(alias_sym, dst_idx) in &scratch.edge_sort_buf {
                let dst_node = &scratch.nodes[dst_idx as usize];
                deps.push((
                    String::from(scratch.arena.get(alias_sym)),
                    scratch.materialize_unit_key(dst_node, specs),
                ));
            }

            units.insert(
                key.clone(),
                ResolvedUnit {
                    key,
                    source_tree_sha256,
                    unified_features,
                    active_optional_deps,
                    deps,
                },
            );
        }

        Ok(ResolvedBuildGraph {
            root: root_key,
            units,
        })
    }

    /// Resolves and validates the dependency DAG inside `scratch` with zero heap allocations in
    /// steady state once `scratch` capacities are warmed.
    pub fn resolve_into_scratch(
        &self,
        request: &BuildRequest,
        scratch: &mut ResolveScratch,
    ) -> Result<(), BuildGraphError> {
        const NONE_SPEC: Option<&PackageSpec> = None;
        let mut specs_buf: [Option<&PackageSpec>; MAX_WORKSPACE_PACKAGES] =
            [NONE_SPEC; MAX_WORKSPACE_PACKAGES];
        let _ = self.resolve_core_into(request, scratch, &mut specs_buf)?;
        Ok(())
    }

    /// Resolves the dependency DAG and plans execution waves with content-addressed fingerprints
    /// in a single workspace scan and zero steady-state heap allocations once warmed.
    pub fn resolve_and_plan_into(
        &self,
        request: &BuildRequest,
        resolve: &mut ResolveScratch,
        plan: &mut PlanScratch,
        env: &BuildEnvironment,
        cache: Option<&IncrementalArtifactCache>,
        build_script_outputs: &BTreeMap<PackageId, SandboxBuildDirectives>,
    ) -> Result<PlannedWaveSummary, BuildGraphError> {
        const NONE_SPEC: Option<&PackageSpec> = None;
        let mut specs_buf: [Option<&PackageSpec>; MAX_WORKSPACE_PACKAGES] =
            [NONE_SPEC; MAX_WORKSPACE_PACKAGES];
        let pkg_count = self.resolve_core_into(request, resolve, &mut specs_buf)?;
        plan.plan_from_specs(
            &specs_buf[..pkg_count],
            resolve,
            env,
            cache,
            build_script_outputs,
        )
    }

    fn validate_all_packages(
        &self,
        specs: &[Option<&PackageSpec>],
        scratch: &mut ResolveScratch,
    ) -> Result<(), BuildGraphError> {
        for &slot in specs {
            let spec = slot.expect("bounded package index");
            for dep in spec
                .dependencies
                .iter()
                .chain(spec.build_dependencies.iter())
            {
                let Some(target_idx) = scratch.find_pkg_idx(specs, &dep.pkg) else {
                    return Err(BuildGraphError::MissingDependency {
                        package: spec.id.name.clone(),
                        dep: dep.pkg.name.clone(),
                    });
                };
                let target = specs[target_idx as usize].expect("bounded package index");
                for req_f in &dep.features {
                    validate_feature_target(target, req_f)?;
                }
            }

            let has_opt_dep = spec.dependencies.iter().any(|d| d.optional);
            let mut explicit_deps_cached = false;
            scratch.sort_buf.clear();

            // Validate every declared feature expression strictly fail-closed.
            for items in spec.features.values() {
                for item in items {
                    if let Some(opt_alias) = item.strip_prefix("dep:") {
                        let dep = find_dep_by_alias(spec, opt_alias, true)?;
                        if !dep.optional {
                            return Err(BuildGraphError::UnknownFeature {
                                package: spec.id.name.clone(),
                                feature: item.clone(),
                            });
                        }
                    } else if let Some((alias, sub_feat)) =
                        item.split_once("?/").or_else(|| item.split_once('/'))
                    {
                        let dep = find_dep_by_alias(spec, alias, false)?;
                        let target_idx =
                            scratch.find_pkg_idx(specs, &dep.pkg).ok_or_else(|| {
                                BuildGraphError::MissingDependency {
                                    package: spec.id.name.clone(),
                                    dep: dep.pkg.name.clone(),
                                }
                            })?;
                        let target = specs[target_idx as usize].expect("bounded package index");
                        validate_feature_target(target, sub_feat)?;
                    } else if !spec.features.contains_key(item) {
                        let is_opt = has_opt_dep
                            && spec
                                .dependencies
                                .iter()
                                .any(|d| d.optional && d.dep_name == *item);
                        if !is_opt {
                            return Err(BuildGraphError::UnknownFeature {
                                package: spec.id.name.clone(),
                                feature: item.clone(),
                            });
                        }
                        if !explicit_deps_cached {
                            for dep_items in spec.features.values() {
                                for rule in dep_items {
                                    if let Some(alias) = rule.strip_prefix("dep:") {
                                        let sym = scratch.arena.intern(alias);
                                        if let Err(pos) = scratch.sort_buf.binary_search(&sym) {
                                            scratch.sort_buf.insert(pos, sym);
                                        }
                                    }
                                }
                            }
                            explicit_deps_cached = true;
                        }
                        let sym = scratch.arena.intern(item);
                        if scratch.sort_buf.binary_search(&sym).is_ok() {
                            return Err(BuildGraphError::UnknownFeature {
                                package: spec.id.name.clone(),
                                feature: item.clone(),
                            });
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

#[inline]
fn dep_target_plane(
    parent_plane: BuildPlane,
    dep: &DependencySpec,
    target: &PackageSpec,
) -> BuildPlane {
    match dep.kind {
        DepKind::Build => BuildPlane::HostBuildScript,
        DepKind::ProcMacro => BuildPlane::HostProcMacro,
        DepKind::Normal => {
            if target.proc_macro || parent_plane.is_host() {
                BuildPlane::HostProcMacro
            } else {
                BuildPlane::TargetLib
            }
        }
    }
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

#[inline]
fn fnv1a_32_parts(parts: &[&[u8]]) -> u32 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for part in parts {
        for &b in *part {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    ((h >> 32) as u32) ^ (h as u32)
}

#[inline]
fn compact_unit_hash(pkg_idx: u16, plane: BuildPlane, is_build_script: bool) -> u32 {
    let mut v =
        (u32::from(pkg_idx) << 16) | (u32::from(plane as u8) << 1) | u32::from(is_build_script);
    v ^= v >> 16;
    v = v.wrapping_mul(0x7feb_352d);
    v ^= v >> 15;
    v = v.wrapping_mul(0x846c_a68b);
    v ^ (v >> 16)
}

#[derive(Clone, Debug, Default)]
struct StringArena {
    text: String,
    spans: Vec<(u32, u32)>,
    slots: Vec<HashSlot>,
}

impl StringArena {
    fn clear(&mut self) {
        let was_non_empty = !self.spans.is_empty();
        self.text.clear();
        self.spans.clear();
        if self.slots.len() < 64 {
            self.slots.resize(64, HashSlot::EMPTY);
        } else if was_non_empty {
            self.slots.fill(HashSlot::EMPTY);
        }
    }

    #[inline]
    fn get(&self, sym: u32) -> &str {
        let (start, end) = self.spans[sym as usize];
        &self.text[start as usize..end as usize]
    }

    fn intern(&mut self, s: &str) -> u32 {
        let h = fnv1a_32_parts(&[s.as_bytes()]);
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
                let ih = fnv1a_32_parts(&[&self.text.as_bytes()[st as usize..en as usize]]);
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

#[derive(Clone, Debug)]
struct ResolveNode {
    pkg_idx: u16,
    plane: BuildPlane,
    is_build_script: bool,
    expanded_base: bool,
    in_work: bool,
    opt_cursor: usize,
    feat_cursor: usize,
    features: Vec<u32>,
    features_sorted: Vec<u32>,
    opt_deps: Vec<u32>,
    edges: Vec<(u32, u32)>,
    pending_weak: Vec<(u32, u32)>,
}

impl ResolveNode {
    fn new(pkg_idx: u16, plane: BuildPlane, is_build_script: bool) -> Self {
        Self {
            pkg_idx,
            plane,
            is_build_script,
            expanded_base: false,
            in_work: false,
            opt_cursor: 0,
            feat_cursor: 0,
            features: Vec::new(),
            features_sorted: Vec::new(),
            opt_deps: Vec::new(),
            edges: Vec::new(),
            pending_weak: Vec::new(),
        }
    }

    fn reset(&mut self, pkg_idx: u16, plane: BuildPlane, is_build_script: bool) {
        self.pkg_idx = pkg_idx;
        self.plane = plane;
        self.is_build_script = is_build_script;
        self.expanded_base = false;
        self.in_work = false;
        self.opt_cursor = 0;
        self.feat_cursor = 0;
        self.features.clear();
        self.features_sorted.clear();
        self.opt_deps.clear();
        self.edges.clear();
        self.pending_weak.clear();
    }

    #[inline]
    fn insert_feature(&mut self, sym: u32) -> bool {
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
}

/// Reusable scratch buffers for zero-allocation steady-state workspace resolution via
/// [`WorkspaceGraph::resolve_into_scratch`] and [`PlanScratch`].
#[derive(Clone, Debug, Default)]
pub struct ResolveScratch {
    arena: StringArena,
    pkg_slots: Vec<HashSlot>,
    unit_slots: Vec<HashSlot>,
    nodes: Vec<ResolveNode>,
    node_count: usize,
    work: VecDeque<u32>,
    dfs_marks: Vec<u8>,
    dfs_stack: Vec<u32>,
    sort_buf: Vec<u32>,
    edge_sort_buf: Vec<(u32, u32)>,
}

impl ResolveScratch {
    /// Creates empty reusable workspace resolution scratch storage.
    pub const fn new() -> Self {
        Self {
            arena: StringArena {
                text: String::new(),
                spans: Vec::new(),
                slots: Vec::new(),
            },
            pkg_slots: Vec::new(),
            unit_slots: Vec::new(),
            nodes: Vec::new(),
            node_count: 0,
            work: VecDeque::new(),
            dfs_marks: Vec::new(),
            dfs_stack: Vec::new(),
            sort_buf: Vec::new(),
            edge_sort_buf: Vec::new(),
        }
    }

    fn reset(&mut self, specs: &[Option<&PackageSpec>]) {
        self.arena.clear();
        self.node_count = 0;
        self.work.clear();

        let pkg_cap = (specs.len().max(1) * 2).next_power_of_two().max(16);
        self.pkg_slots.clear();
        self.pkg_slots.resize(pkg_cap, HashSlot::EMPTY);
        let pmask = pkg_cap - 1;
        for (i, slot) in specs.iter().enumerate() {
            let spec = slot.expect("bounded package index");
            let h = fnv1a_32_parts(&[spec.id.name.as_bytes(), b"\0", spec.id.version.as_bytes()]);
            let mut pos = (h as usize) & pmask;
            while self.pkg_slots[pos].index_plus_1 != 0 {
                pos = (pos + 1) & pmask;
            }
            self.pkg_slots[pos] = HashSlot {
                hash: h,
                index_plus_1: (i + 1) as u32,
            };
        }

        let unit_cap = (specs.len().max(1) * 4).next_power_of_two().max(32);
        self.unit_slots.clear();
        self.unit_slots.resize(unit_cap, HashSlot::EMPTY);
    }

    #[inline]
    fn find_pkg_idx(&self, specs: &[Option<&PackageSpec>], pkg: &PackageId) -> Option<u16> {
        let mask = self.pkg_slots.len().checked_sub(1)?;
        let h = fnv1a_32_parts(&[pkg.name.as_bytes(), b"\0", pkg.version.as_bytes()]);
        let mut pos = (h as usize) & mask;
        loop {
            let slot = self.pkg_slots[pos];
            if slot.index_plus_1 == 0 {
                return None;
            }
            let idx = (slot.index_plus_1 - 1) as usize;
            if slot.hash == h && specs[idx].expect("bounded package index").id == *pkg {
                return Some(idx as u16);
            }
            pos = (pos + 1) & mask;
        }
    }

    fn ensure_unit(&mut self, pkg_idx: u16, plane: BuildPlane, is_build_script: bool) -> u32 {
        let h = compact_unit_hash(pkg_idx, plane, is_build_script);
        let mask = self.unit_slots.len() - 1;
        let mut pos = (h as usize) & mask;
        loop {
            let slot = self.unit_slots[pos];
            if slot.index_plus_1 == 0 {
                break;
            }
            let idx = (slot.index_plus_1 - 1) as usize;
            let n = &self.nodes[idx];
            if slot.hash == h
                && n.pkg_idx == pkg_idx
                && n.plane == plane
                && n.is_build_script == is_build_script
            {
                return idx as u32;
            }
            pos = (pos + 1) & mask;
        }

        let idx = self.node_count;
        if idx < self.nodes.len() {
            self.nodes[idx].reset(pkg_idx, plane, is_build_script);
        } else {
            self.nodes
                .push(ResolveNode::new(pkg_idx, plane, is_build_script));
        }
        self.node_count += 1;
        self.enqueue(idx as u32);

        if (self.node_count + 1) * 2 > self.unit_slots.len() {
            let new_cap = (self.unit_slots.len() * 2).max(32);
            self.unit_slots.clear();
            self.unit_slots.resize(new_cap, HashSlot::EMPTY);
            let nmask = new_cap - 1;
            for i in 0..self.node_count {
                let n = &self.nodes[i];
                let nh = compact_unit_hash(n.pkg_idx, n.plane, n.is_build_script);
                let mut npos = (nh as usize) & nmask;
                while self.unit_slots[npos].index_plus_1 != 0 {
                    npos = (npos + 1) & nmask;
                }
                self.unit_slots[npos] = HashSlot {
                    hash: nh,
                    index_plus_1: (i + 1) as u32,
                };
            }
        } else {
            self.unit_slots[pos] = HashSlot {
                hash: h,
                index_plus_1: (idx + 1) as u32,
            };
        }

        idx as u32
    }

    #[inline]
    fn enqueue(&mut self, unit_idx: u32) {
        let n = &mut self.nodes[unit_idx as usize];
        if !n.in_work {
            n.in_work = true;
            self.work.push_back(unit_idx);
        }
    }

    #[inline]
    fn is_opt_active(&self, unit_idx: u32, alias_sym: u32) -> bool {
        self.nodes[unit_idx as usize].opt_deps.contains(&alias_sym)
    }

    fn activate_opt_dep(&mut self, unit_idx: u32, alias: &str) {
        let sym = self.arena.intern(alias);
        self.activate_opt_dep_sym(unit_idx, sym);
    }

    fn activate_opt_dep_sym(&mut self, unit_idx: u32, sym: u32) {
        let opt_deps = &mut self.nodes[unit_idx as usize].opt_deps;
        if !opt_deps.contains(&sym) {
            opt_deps.push(sym);
            self.enqueue(unit_idx);
        }
    }

    fn ensure_edge(&mut self, parent_idx: u32, alias_sym: u32, target_idx: u32) {
        let edges = &mut self.nodes[parent_idx as usize].edges;
        let pair = (alias_sym, target_idx);
        if !edges.contains(&pair) {
            edges.push(pair);
        }
    }

    #[inline]
    fn queue_feature_sym(&mut self, unit_idx: u32, sym: u32) {
        if self.nodes[unit_idx as usize].insert_feature(sym) {
            self.enqueue(unit_idx);
        }
    }

    fn queue_feature(
        &mut self,
        unit_idx: u32,
        feat: &str,
        spec: &PackageSpec,
    ) -> Result<(), BuildGraphError> {
        validate_feature_target(spec, feat)?;
        let sym = self.arena.intern(feat);
        self.queue_feature_sym(unit_idx, sym);
        Ok(())
    }

    fn activate_dep_edge(
        &mut self,
        specs: &[Option<&PackageSpec>],
        parent_idx: u32,
        parent_plane: BuildPlane,
        dep: &DependencySpec,
    ) -> Result<(), BuildGraphError> {
        let alias_sym = self.arena.intern(&dep.dep_name);
        self.activate_dep_edge_sym(specs, parent_idx, parent_plane, dep, alias_sym)
    }

    fn activate_dep_edge_sym(
        &mut self,
        specs: &[Option<&PackageSpec>],
        parent_idx: u32,
        parent_plane: BuildPlane,
        dep: &DependencySpec,
        alias_sym: u32,
    ) -> Result<(), BuildGraphError> {
        let dep_idx = self
            .find_pkg_idx(specs, &dep.pkg)
            .ok_or_else(|| BuildGraphError::MissingPackage(dep.pkg.name.clone()))?;
        let dep_spec = specs[dep_idx as usize].expect("bounded package index");
        let target_plane = dep_target_plane(parent_plane, dep, dep_spec);
        let target_idx = self.ensure_unit(dep_idx, target_plane, false);
        self.ensure_edge(parent_idx, alias_sym, target_idx);
        if dep.default_features && dep_spec.features.contains_key("default") {
            self.queue_feature(target_idx, "default", dep_spec)?;
        }
        for feat in &dep.features {
            self.queue_feature(target_idx, feat, dep_spec)?;
        }
        Ok(())
    }

    fn materialize_unit_key(
        &self,
        node: &ResolveNode,
        specs: &[Option<&PackageSpec>],
    ) -> BuildUnitKey {
        BuildUnitKey {
            package: specs[node.pkg_idx as usize]
                .expect("bounded package index")
                .id
                .clone(),
            plane: node.plane,
            is_build_script: node.is_build_script,
        }
    }

    fn detect_cycles(&mut self, specs: &[Option<&PackageSpec>]) -> Result<(), BuildGraphError> {
        self.dfs_marks.clear();
        self.dfs_marks.resize(self.node_count, 0);
        self.dfs_stack.clear();

        for start in 0..self.node_count {
            if self.dfs_marks[start] == 0
                && let Some(cycle_node) = self.dfs_visit(start as u32)?
            {
                let mut cycle = Vec::with_capacity(self.dfs_stack.len() + 1);
                for &idx in &self.dfs_stack {
                    let n = &self.nodes[idx as usize];
                    cycle.push(fmt_at_pair(
                        &specs[n.pkg_idx as usize]
                            .expect("bounded package index")
                            .id
                            .name,
                        n.plane.as_str(),
                    ));
                }
                let cyc_n = &self.nodes[cycle_node as usize];
                cycle.push(fmt_at_pair(
                    &specs[cyc_n.pkg_idx as usize]
                        .expect("bounded package index")
                        .id
                        .name,
                    cyc_n.plane.as_str(),
                ));
                return Err(BuildGraphError::DependencyCycle(cycle));
            }
        }
        Ok(())
    }

    fn dfs_visit(&mut self, node_idx: u32) -> Result<Option<u32>, BuildGraphError> {
        self.dfs_marks[node_idx as usize] = 1;
        self.dfs_stack.push(node_idx);
        let edge_len = self.nodes[node_idx as usize].edges.len();
        for ei in 0..edge_len {
            let dst = self.nodes[node_idx as usize].edges[ei].1;
            match self.dfs_marks[dst as usize] {
                1 => return Ok(Some(dst)),
                0 => {
                    if let Some(hit) = self.dfs_visit(dst)? {
                        return Ok(Some(hit));
                    }
                }
                _ => {}
            }
        }
        let _ = self.dfs_stack.pop();
        self.dfs_marks[node_idx as usize] = 2;
        Ok(None)
    }
}

/// One planned unit inside a deterministic topological execution wave.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuildUnitPlan {
    pub key: BuildUnitKey,
    pub wave: usize,
    pub target_triple: String,
    pub unified_features: Vec<String>,
    pub rustflags: Vec<String>,
    pub fingerprint: ArtifactFingerprint,
    pub build_script_output_sha256: Option<[u8; 32]>,
    pub dep_fingerprints: Vec<(String, ArtifactFingerprint)>,
    pub cache_hit: bool,
}

/// Parallelizable batch of independent compilation units sharing topological depth `wave`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuildWave {
    pub wave: usize,
    pub units: Vec<BuildUnitPlan>,
}

/// Complete topological parallel schedule + incremental cache hit/rebuild plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionPlan {
    pub waves: Vec<BuildWave>,
    pub build_order: Vec<BuildUnitPlan>,
    pub cache_hits: usize,
    pub rebuilds: usize,
    pub plan_sha256: [u8; 32],
}

impl ExecutionPlan {
    /// Finds the planned unit metadata matching `(package, plane)`.
    pub fn find_unit(
        &self,
        pkg: &PackageId,
        plane: BuildPlane,
        is_build_script: bool,
    ) -> Option<&BuildUnitPlan> {
        self.build_order.iter().find(|u| {
            u.key.package == *pkg
                && u.key.plane == plane
                && u.key.is_build_script == is_build_script
        })
    }
}

/// Zero-allocation summary of one planned compilation unit recorded in [`PlanScratch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedUnitRef {
    /// Topological execution wave depth (`0` = no dependencies).
    pub wave: usize,
    /// Dense package slot inside the sorted workspace package table.
    pub pkg_idx: u16,
    /// Compilation plane (`HostBuildScript`, `HostProcMacro`, `TargetLib`, ...).
    pub plane: BuildPlane,
    /// Whether this node executes a sandboxed `build.rs`.
    pub is_build_script: bool,
    /// Content-addressed SHA-256 build fingerprint.
    pub fingerprint: ArtifactFingerprint,
    /// Verified cache hit flag from [`IncrementalArtifactCache`].
    pub cache_hit: bool,
}

/// Zero-allocation summary returned by [`PlanScratch::plan_from_resolve`] without constructing
/// heap-backed [`ExecutionPlan`] trees.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedWaveSummary {
    /// Total execution waves scheduled.
    pub waves: usize,
    /// Total planned compilation units.
    pub units_planned: usize,
    /// Units satisfied by verified cache hits.
    pub cache_hits: usize,
    /// Units requiring compilation.
    pub rebuilds: usize,
    /// Deterministic SHA-256 digest matching [`ExecutionPlan::plan_sha256`] bit-for-bit.
    pub plan_sha256: [u8; 32],
}

/// Reusable scratch storage for zero-allocation steady-state topological wave planning,
/// SHA-256 artifact fingerprinting, and incremental cache verification across 100+ crate DAGs.
#[derive(Clone, Debug, Default)]
pub struct PlanScratch {
    rev_offsets: Vec<usize>,
    rev_cursor: Vec<usize>,
    rev_targets: Vec<usize>,
    in_deg: Vec<usize>,
    waves_of: Vec<usize>,
    queue: VecDeque<usize>,
    wave_offsets: Vec<usize>,
    order_indices: Vec<usize>,
    fingerprints: Vec<ArtifactFingerprint>,
    feat_sort: Vec<u32>,
    dep_sort: Vec<(u32, u32)>,
    dep_starts: Vec<usize>,
    dep_indices: Vec<usize>,
    dep_order: Vec<(usize, usize)>,
    planned_units: Vec<PlannedUnitRef>,
}

impl PlanScratch {
    /// Creates an empty reusable wave planner scratch space.
    pub const fn new() -> Self {
        Self {
            rev_offsets: Vec::new(),
            rev_cursor: Vec::new(),
            rev_targets: Vec::new(),
            in_deg: Vec::new(),
            waves_of: Vec::new(),
            queue: VecDeque::new(),
            wave_offsets: Vec::new(),
            order_indices: Vec::new(),
            fingerprints: Vec::new(),
            feat_sort: Vec::new(),
            dep_sort: Vec::new(),
            dep_starts: Vec::new(),
            dep_indices: Vec::new(),
            dep_order: Vec::new(),
            planned_units: Vec::new(),
        }
    }

    /// Returns the planned units ordered identically to [`ExecutionPlan::build_order`].
    pub fn planned_units(&self) -> &[PlannedUnitRef] {
        &self.planned_units
    }

    /// Resolves wave ordering, content-addressed fingerprints, and verified incremental cache
    /// hits directly from `(ws, resolve_scratch)` with zero steady-state heap allocations.
    pub fn plan_from_resolve(
        &mut self,
        ws: &WorkspaceGraph,
        resolve: &ResolveScratch,
        env: &BuildEnvironment,
        cache: Option<&IncrementalArtifactCache>,
        build_script_outputs: &BTreeMap<PackageId, SandboxBuildDirectives>,
    ) -> Result<PlannedWaveSummary, BuildGraphError> {
        const NONE_SPEC: Option<&PackageSpec> = None;
        let mut specs_buf: [Option<&PackageSpec>; MAX_WORKSPACE_PACKAGES] =
            [NONE_SPEC; MAX_WORKSPACE_PACKAGES];
        let mut pkg_count = 0usize;
        for spec in ws.packages.values() {
            if pkg_count >= MAX_WORKSPACE_PACKAGES {
                break;
            }
            specs_buf[pkg_count] = Some(spec);
            pkg_count += 1;
        }
        self.plan_from_specs(
            &specs_buf[..pkg_count],
            resolve,
            env,
            cache,
            build_script_outputs,
        )
    }

    fn plan_from_specs(
        &mut self,
        specs: &[Option<&PackageSpec>],
        resolve: &ResolveScratch,
        env: &BuildEnvironment,
        cache: Option<&IncrementalArtifactCache>,
        build_script_outputs: &BTreeMap<PackageId, SandboxBuildDirectives>,
    ) -> Result<PlannedWaveSummary, BuildGraphError> {
        let n = resolve.node_count;
        if n == 0 {
            self.planned_units.clear();
            let mut h = Sha256::new();
            h.update(b"CRANOS_BUILD_PLAN_V1");
            h.update(0u32.to_le_bytes());
            return Ok(PlannedWaveSummary {
                waves: 0,
                units_planned: 0,
                cache_hits: 0,
                rebuilds: 0,
                plan_sha256: h.finalize().into(),
            });
        }

        self.rev_offsets.clear();
        self.rev_offsets.resize(n + 1, 0);
        self.in_deg.clear();
        self.waves_of.clear();
        self.waves_of.resize(n, 0);
        self.queue.clear();

        for (i, node) in resolve.nodes[..n].iter().enumerate() {
            let edges = &node.edges;
            let len = edges.len();
            self.in_deg.push(len);
            if len == 0 {
                self.queue.push_back(i);
            }
            for &(_, dst) in edges {
                self.rev_offsets[dst as usize + 1] += 1;
            }
        }

        for i in 0..n {
            self.rev_offsets[i + 1] += self.rev_offsets[i];
        }
        let total_rev = self.rev_offsets[n];
        self.rev_cursor.clear();
        self.rev_cursor.extend_from_slice(&self.rev_offsets[..n]);
        self.rev_targets.clear();
        self.rev_targets.resize(total_rev, 0);
        for (i, node) in resolve.nodes[..n].iter().enumerate() {
            for &(_, dst) in &node.edges {
                let d = dst as usize;
                let pos = self.rev_cursor[d];
                self.rev_cursor[d] = pos + 1;
                self.rev_targets[pos] = i;
            }
        }

        let mut processed = 0usize;
        let mut max_wave = 0usize;
        while let Some(u) = self.queue.pop_front() {
            processed += 1;
            let next_wave = self.waves_of[u] + 1;
            let st = self.rev_offsets[u];
            let en = self.rev_offsets[u + 1];
            for &consumer in &self.rev_targets[st..en] {
                if next_wave > self.waves_of[consumer] {
                    self.waves_of[consumer] = next_wave;
                }
                self.in_deg[consumer] -= 1;
                if self.in_deg[consumer] == 0 {
                    if self.waves_of[consumer] > max_wave {
                        max_wave = self.waves_of[consumer];
                    }
                    self.queue.push_back(consumer);
                }
            }
        }
        if processed != n {
            return Err(BuildGraphError::DependencyCycle(vec![String::from(
                "unresolved cycle in wave scheduler",
            )]));
        }

        let wave_count = max_wave + 1;
        self.wave_offsets.clear();
        self.wave_offsets.resize(wave_count + 1, 0);
        for &w in &self.waves_of {
            self.wave_offsets[w + 1] += 1;
        }
        for w in 0..wave_count {
            self.wave_offsets[w + 1] += self.wave_offsets[w];
        }
        self.order_indices.clear();
        self.order_indices.resize(n, 0);
        self.rev_cursor.clear();
        self.rev_cursor
            .extend_from_slice(&self.wave_offsets[..wave_count]);
        for (i, &w) in self.waves_of.iter().enumerate() {
            let pos = self.rev_cursor[w];
            self.rev_cursor[w] = pos + 1;
            self.order_indices[pos] = i;
        }

        for w in 0..wave_count {
            let st = self.wave_offsets[w];
            let en = self.wave_offsets[w + 1];
            self.order_indices[st..en].sort_unstable_by(|&ia, &ib| {
                let na = &resolve.nodes[ia];
                let nb = &resolve.nodes[ib];
                plane_sort_rank(na.plane)
                    .cmp(&plane_sort_rank(nb.plane))
                    .then(na.pkg_idx.cmp(&nb.pkg_idx))
                    .then(na.is_build_script.cmp(&nb.is_build_script))
            });
        }

        self.fingerprints.clear();
        self.fingerprints.resize(n, ArtifactFingerprint([0; 32]));
        self.planned_units.clear();
        let mut cache_hits = 0usize;
        let mut rebuilds = 0usize;

        for idx_in_order in 0..n {
            let u = self.order_indices[idx_in_order];
            let node = &resolve.nodes[u];
            let spec = specs[node.pkg_idx as usize].expect("bounded package index");
            let source_tree_sha256 = if node.is_build_script {
                spec.build_script_sha256.unwrap_or(spec.source_tree_sha256)
            } else {
                spec.source_tree_sha256
            };
            let triple = env.triple_for(node.plane);
            let rustflags = env.rustflags_for(node.plane);
            let bs_sha = if !node.is_build_script && !build_script_outputs.is_empty() {
                build_script_outputs
                    .get(&spec.id)
                    .map(SandboxBuildDirectives::canonical_sha256)
            } else {
                None
            };

            self.feat_sort.clear();
            self.feat_sort.extend_from_slice(&node.features);
            if self.feat_sort.len() > 1 {
                self.feat_sort
                    .sort_unstable_by(|&a, &b| resolve.arena.get(a).cmp(resolve.arena.get(b)));
            }

            self.dep_sort.clear();
            self.dep_sort.extend_from_slice(&node.edges);
            if self.dep_sort.len() > 1 {
                let fps_slice = &self.fingerprints;
                let nodes_slice = &resolve.nodes;
                self.dep_sort
                    .sort_unstable_by(|&(al_a, dst_a), &(al_b, dst_b)| {
                        let da = &nodes_slice[dst_a as usize];
                        let db = &nodes_slice[dst_b as usize];
                        let pa = specs[da.pkg_idx as usize]
                            .expect("bounded package index")
                            .id
                            .name
                            .as_str();
                        let pb = specs[db.pkg_idx as usize]
                            .expect("bounded package index")
                            .id
                            .name
                            .as_str();
                        cmp_dep_label_parts(
                            resolve.arena.get(al_a),
                            pa,
                            da.plane.as_str(),
                            resolve.arena.get(al_b),
                            pb,
                            db.plane.as_str(),
                        )
                        .then_with(|| fps_slice[dst_a as usize].cmp(&fps_slice[dst_b as usize]))
                        .then_with(|| dst_a.cmp(&dst_b))
                    });
            }

            let mut h = Sha256::new();
            hash_unit_header(
                &mut h,
                &spec.id,
                node.plane,
                node.is_build_script,
                triple,
                source_tree_sha256,
            );
            h.update((self.feat_sort.len() as u32).to_le_bytes());
            for &fsym in &self.feat_sort {
                hash_len_bytes(&mut h, resolve.arena.get(fsym).as_bytes());
            }
            hash_unit_env_deps_len(&mut h, rustflags, env, self.dep_sort.len());
            for &(al_sym, dst_idx) in &self.dep_sort {
                let dst = &resolve.nodes[dst_idx as usize];
                let alias_s = resolve.arena.get(al_sym);
                let dname = specs[dst.pkg_idx as usize]
                    .expect("bounded package index")
                    .id
                    .name
                    .as_str();
                let dplane = dst.plane.as_str();
                let total_len = alias_s.len() + 1 + dname.len() + 1 + dplane.len();
                h.update((total_len as u32).to_le_bytes());
                h.update(alias_s.as_bytes());
                h.update(b":");
                h.update(dname.as_bytes());
                h.update(b"@");
                h.update(dplane.as_bytes());
                h.update(self.fingerprints[dst_idx as usize].0);
            }
            hash_unit_bs_sha(&mut h, bs_sha);

            let fp = ArtifactFingerprint(h.finalize().into());
            self.fingerprints[u] = fp;

            let hit = match cache {
                Some(c) => c.get_verified(fp)?.is_some(),
                None => false,
            };
            if hit {
                cache_hits += 1;
            } else {
                rebuilds += 1;
            }

            self.planned_units.push(PlannedUnitRef {
                wave: self.waves_of[u],
                pkg_idx: node.pkg_idx,
                plane: node.plane,
                is_build_script: node.is_build_script,
                fingerprint: fp,
                cache_hit: hit,
            });
        }

        let mut ph = Sha256::new();
        ph.update(b"CRANOS_BUILD_PLAN_V1");
        ph.update((self.planned_units.len() as u32).to_le_bytes());
        for pu in &self.planned_units {
            let pkg_id = &specs[pu.pkg_idx as usize]
                .expect("bounded package index")
                .id;
            hash_plan_entry(
                &mut ph,
                pu.wave,
                pkg_id,
                pu.plane,
                pu.is_build_script,
                pu.fingerprint,
            );
        }

        Ok(PlannedWaveSummary {
            waves: wave_count,
            units_planned: n,
            cache_hits,
            rebuilds,
            plan_sha256: ph.finalize().into(),
        })
    }

    fn schedule_resolved_units(
        &mut self,
        units: &[(&BuildUnitKey, &ResolvedUnit)],
    ) -> Result<usize, BuildGraphError> {
        let n = units.len();
        self.in_deg.clear();
        self.rev_offsets.clear();
        self.rev_offsets.resize(n + 1, 0);
        self.dep_starts.clear();
        self.dep_indices.clear();
        self.waves_of.clear();
        self.waves_of.resize(n, 0);
        self.queue.clear();

        for (i, (_, unit)) in units.iter().enumerate() {
            self.dep_starts.push(self.dep_indices.len());
            self.in_deg.push(unit.deps.len());
            if unit.deps.is_empty() {
                self.queue.push_back(i);
            }
            for (_, dep_key) in &unit.deps {
                let Ok(dep_idx) = units.binary_search_by_key(&dep_key, |(k, _)| *k) else {
                    return Err(BuildGraphError::DependencyCycle(vec![String::from(
                        "unresolved dependency in wave scheduler",
                    )]));
                };
                self.rev_offsets[dep_idx + 1] += 1;
                self.dep_indices.push(dep_idx);
            }
        }
        self.dep_starts.push(self.dep_indices.len());

        for i in 0..n {
            self.rev_offsets[i + 1] += self.rev_offsets[i];
        }
        let total_rev = self.rev_offsets[n];
        self.rev_cursor.clear();
        self.rev_cursor.extend_from_slice(&self.rev_offsets[..n]);
        self.rev_targets.clear();
        self.rev_targets.resize(total_rev, 0);
        for i in 0..n {
            for &dep_idx in &self.dep_indices[self.dep_starts[i]..self.dep_starts[i + 1]] {
                let pos = self.rev_cursor[dep_idx];
                self.rev_cursor[dep_idx] = pos + 1;
                self.rev_targets[pos] = i;
            }
        }

        let mut processed = 0usize;
        let mut max_wave = 0usize;
        while let Some(u) = self.queue.pop_front() {
            processed += 1;
            let next_wave = self.waves_of[u] + 1;
            let st = self.rev_offsets[u];
            let en = self.rev_offsets[u + 1];
            for &consumer in &self.rev_targets[st..en] {
                if next_wave > self.waves_of[consumer] {
                    self.waves_of[consumer] = next_wave;
                }
                self.in_deg[consumer] -= 1;
                if self.in_deg[consumer] == 0 {
                    if self.waves_of[consumer] > max_wave {
                        max_wave = self.waves_of[consumer];
                    }
                    self.queue.push_back(consumer);
                }
            }
        }
        if processed != n {
            return Err(BuildGraphError::DependencyCycle(vec![String::from(
                "unresolved cycle in wave scheduler",
            )]));
        }

        let wave_count = max_wave + 1;
        self.wave_offsets.clear();
        self.wave_offsets.resize(wave_count + 1, 0);
        for &w in &self.waves_of {
            self.wave_offsets[w + 1] += 1;
        }
        for w in 0..wave_count {
            self.wave_offsets[w + 1] += self.wave_offsets[w];
        }
        self.order_indices.clear();
        self.order_indices.resize(n, 0);
        self.rev_cursor.clear();
        self.rev_cursor
            .extend_from_slice(&self.wave_offsets[..wave_count]);
        for (i, &w) in self.waves_of.iter().enumerate() {
            let pos = self.rev_cursor[w];
            self.rev_cursor[w] = pos + 1;
            self.order_indices[pos] = i;
        }

        for w in 0..wave_count {
            let st = self.wave_offsets[w];
            let en = self.wave_offsets[w + 1];
            self.order_indices[st..en].sort_unstable_by(|&ia, &ib| {
                let ka = units[ia].0;
                let kb = units[ib].0;
                plane_sort_rank(ka.plane)
                    .cmp(&plane_sort_rank(kb.plane))
                    .then_with(|| ia.cmp(&ib))
            });
        }

        self.fingerprints.clear();
        self.fingerprints.resize(n, ArtifactFingerprint([0; 32]));
        Ok(wave_count)
    }

    /// Computes wave schedule, deterministic content-addressed SHA-256 fingerprints, and verified
    /// incremental cache hits directly from an already-resolved [`ResolvedBuildGraph`] with zero
    /// steady-state heap allocations (for graphs up to 256 units once `self` is warmed).
    pub fn plan_resolved_graph(
        &mut self,
        graph: &ResolvedBuildGraph,
        env: &BuildEnvironment,
        cache: Option<&IncrementalArtifactCache>,
        build_script_outputs: &BTreeMap<PackageId, SandboxBuildDirectives>,
    ) -> Result<PlannedWaveSummary, BuildGraphError> {
        let n = graph.units.len();
        if n == 0 {
            self.planned_units.clear();
            return Ok(PlannedWaveSummary {
                waves: 0,
                units_planned: 0,
                cache_hits: 0,
                rebuilds: 0,
                plan_sha256: compute_plan_digest(&[]),
            });
        }

        const STACK_UNITS: usize = 256;
        if n <= STACK_UNITS {
            let mut iter = graph.units.iter();
            let first = iter.next().expect("n > 0");
            let mut dense = [first; STACK_UNITS];
            for (slot, pair) in dense[1..n].iter_mut().zip(iter) {
                *slot = pair;
            }
            self.plan_resolved_slice(&dense[..n], env, cache, build_script_outputs)
        } else {
            let mut heap_units: Vec<(&BuildUnitKey, &ResolvedUnit)> = Vec::with_capacity(n);
            heap_units.extend(graph.units.iter());
            self.plan_resolved_slice(&heap_units, env, cache, build_script_outputs)
        }
    }

    fn plan_resolved_slice(
        &mut self,
        units: &[(&BuildUnitKey, &ResolvedUnit)],
        env: &BuildEnvironment,
        cache: Option<&IncrementalArtifactCache>,
        build_script_outputs: &BTreeMap<PackageId, SandboxBuildDirectives>,
    ) -> Result<PlannedWaveSummary, BuildGraphError> {
        let n = units.len();
        let wave_count = self.schedule_resolved_units(units)?;
        self.planned_units.clear();
        let mut cache_hits = 0usize;
        let mut rebuilds = 0usize;

        let mut ph = Sha256::new();
        ph.update(b"CRANOS_BUILD_PLAN_V1");
        ph.update((n as u32).to_le_bytes());

        for idx_in_order in 0..n {
            let idx = self.order_indices[idx_in_order];
            let (key, unit) = units[idx];
            let triple = env.triple_for(key.plane);
            let rustflags = env.rustflags_for(key.plane);
            let bs_sha = if !key.is_build_script && !build_script_outputs.is_empty() {
                build_script_outputs
                    .get(&key.package)
                    .map(SandboxBuildDirectives::canonical_sha256)
            } else {
                None
            };

            self.dep_order.clear();
            let dep_st = self.dep_starts[idx];
            let dep_en = self.dep_starts[idx + 1];
            for (local_i, &dep_idx) in self.dep_indices[dep_st..dep_en].iter().enumerate() {
                self.dep_order.push((local_i, dep_idx));
            }
            if self.dep_order.len() > 1 {
                let fps_slice = &self.fingerprints;
                self.dep_order.sort_unstable_by(|&(la, da), &(lb, db)| {
                    let (alias_a, key_a) = &unit.deps[la];
                    let (alias_b, key_b) = &unit.deps[lb];
                    cmp_dep_label_parts(
                        alias_a,
                        &key_a.package.name,
                        key_a.plane.as_str(),
                        alias_b,
                        &key_b.package.name,
                        key_b.plane.as_str(),
                    )
                    .then_with(|| fps_slice[da].cmp(&fps_slice[db]))
                    .then_with(|| da.cmp(&db))
                });
            }

            let mut h = Sha256::new();
            hash_unit_header(
                &mut h,
                &key.package,
                key.plane,
                key.is_build_script,
                triple,
                unit.source_tree_sha256,
            );
            hash_str_list(&mut h, &unit.unified_features);
            hash_unit_env_deps_len(&mut h, rustflags, env, self.dep_order.len());
            for &(local_i, dep_idx) in &self.dep_order {
                let (alias, dep_key) = &unit.deps[local_i];
                let dplane = dep_key.plane.as_str();
                let total_len = alias.len() + 1 + dep_key.package.name.len() + 1 + dplane.len();
                h.update((total_len as u32).to_le_bytes());
                h.update(alias.as_bytes());
                h.update(b":");
                h.update(dep_key.package.name.as_bytes());
                h.update(b"@");
                h.update(dplane.as_bytes());
                h.update(self.fingerprints[dep_idx].0);
            }
            hash_unit_bs_sha(&mut h, bs_sha);

            let fp = ArtifactFingerprint(h.finalize().into());
            self.fingerprints[idx] = fp;

            let hit = match cache {
                Some(c) => c.get_verified(fp)?.is_some(),
                None => false,
            };
            if hit {
                cache_hits += 1;
            } else {
                rebuilds += 1;
            }

            let wave = self.waves_of[idx];
            hash_plan_entry(
                &mut ph,
                wave,
                &key.package,
                key.plane,
                key.is_build_script,
                fp,
            );
            self.planned_units.push(PlannedUnitRef {
                wave,
                pkg_idx: idx as u16,
                plane: key.plane,
                is_build_script: key.is_build_script,
                fingerprint: fp,
                cache_hit: hit,
            });
        }

        Ok(PlannedWaveSummary {
            waves: wave_count,
            units_planned: n,
            cache_hits,
            rebuilds,
            plan_sha256: ph.finalize().into(),
        })
    }
}

/// Computes parallel execution waves and deterministic content-addressed fingerprints across
/// every unit in `graph`, reusing `scratch` to avoid repeated graph-scheduler allocations.
pub fn plan_execution_waves_with_scratch(
    graph: &ResolvedBuildGraph,
    env: &BuildEnvironment,
    cache: Option<&IncrementalArtifactCache>,
    build_script_outputs: &BTreeMap<PackageId, SandboxBuildDirectives>,
    scratch: &mut PlanScratch,
) -> Result<ExecutionPlan, BuildGraphError> {
    let n = graph.units.len();
    if n == 0 {
        return Ok(ExecutionPlan {
            waves: Vec::new(),
            build_order: Vec::new(),
            cache_hits: 0,
            rebuilds: 0,
            plan_sha256: compute_plan_digest(&[]),
        });
    }

    let mut units: Vec<(&BuildUnitKey, &ResolvedUnit)> = Vec::with_capacity(n);
    for pair in &graph.units {
        units.push(pair);
    }
    let wave_count = scratch.schedule_resolved_units(&units)?;

    let mut waves = Vec::with_capacity(wave_count);
    let mut build_order = Vec::with_capacity(n);
    let mut cache_hits = 0usize;
    let mut rebuilds = 0usize;

    for wave_idx in 0..wave_count {
        let st = scratch.wave_offsets[wave_idx];
        let en = scratch.wave_offsets[wave_idx + 1];
        let mut planned_units = Vec::with_capacity(en - st);
        for pos in st..en {
            let idx = scratch.order_indices[pos];
            let (key, unit) = units[idx];
            let triple = env.triple_for(key.plane);
            let rustflags = env.rustflags_for(key.plane);
            let bs_sha = if !key.is_build_script && !build_script_outputs.is_empty() {
                build_script_outputs
                    .get(&key.package)
                    .map(SandboxBuildDirectives::canonical_sha256)
            } else {
                None
            };

            let dep_st = scratch.dep_starts[idx];
            let dep_en = scratch.dep_starts[idx + 1];
            scratch.dep_order.clear();
            for (local_i, &dep_idx) in scratch.dep_indices[dep_st..dep_en].iter().enumerate() {
                scratch.dep_order.push((local_i, dep_idx));
            }
            if scratch.dep_order.len() > 1 {
                let fps_slice = &scratch.fingerprints;
                scratch.dep_order.sort_unstable_by(|&(la, da), &(lb, db)| {
                    let (alias_a, key_a) = &unit.deps[la];
                    let (alias_b, key_b) = &unit.deps[lb];
                    cmp_dep_label_parts(
                        alias_a,
                        &key_a.package.name,
                        key_a.plane.as_str(),
                        alias_b,
                        &key_b.package.name,
                        key_b.plane.as_str(),
                    )
                    .then_with(|| fps_slice[da].cmp(&fps_slice[db]))
                    .then_with(|| da.cmp(&db))
                });
            }
            let mut dep_fps: Vec<(String, ArtifactFingerprint)> =
                Vec::with_capacity(scratch.dep_order.len());
            for &(local_i, dep_idx) in &scratch.dep_order {
                let (alias, dep_key) = &unit.deps[local_i];
                let dfp = scratch.fingerprints[dep_idx];
                let plane_s = dep_key.plane.as_str();
                let mut label = String::with_capacity(
                    alias.len() + 2 + dep_key.package.name.len() + plane_s.len(),
                );
                label.push_str(alias);
                label.push(':');
                label.push_str(&dep_key.package.name);
                label.push('@');
                label.push_str(plane_s);
                dep_fps.push((label, dfp));
            }

            let fp = compute_unit_fingerprint(unit, triple, rustflags, env, &dep_fps, bs_sha);
            scratch.fingerprints[idx] = fp;

            let hit = match cache {
                Some(c) => c.get_verified(fp)?.is_some(),
                None => false,
            };
            if hit {
                cache_hits += 1;
            } else {
                rebuilds += 1;
            }

            let plan = BuildUnitPlan {
                key: key.clone(),
                wave: wave_idx,
                target_triple: String::from(triple),
                unified_features: unit.unified_features.clone(),
                rustflags: rustflags.to_vec(),
                fingerprint: fp,
                build_script_output_sha256: bs_sha,
                dep_fingerprints: dep_fps,
                cache_hit: hit,
            };
            build_order.push(plan.clone());
            planned_units.push(plan);
        }
        waves.push(BuildWave {
            wave: wave_idx,
            units: planned_units,
        });
    }

    let plan_sha256 = compute_plan_digest(&build_order);
    Ok(ExecutionPlan {
        waves,
        build_order,
        cache_hits,
        rebuilds,
        plan_sha256,
    })
}

/// Computes parallel execution waves and deterministic content-addressed fingerprints across
/// every unit in `graph`, checking `cache` for clean incremental hits without stale mismatches.
pub fn plan_execution_waves(
    graph: &ResolvedBuildGraph,
    env: &BuildEnvironment,
    cache: Option<&IncrementalArtifactCache>,
    build_script_outputs: &BTreeMap<PackageId, SandboxBuildDirectives>,
) -> Result<ExecutionPlan, BuildGraphError> {
    let mut scratch = PlanScratch::new();
    plan_execution_waves_with_scratch(graph, env, cache, build_script_outputs, &mut scratch)
}

/// Content-addressed artifact stored in [`IncrementalArtifactCache`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachedArtifact {
    pub fingerprint: ArtifactFingerprint,
    pub artifact_sha256: [u8; 32],
    pub payload: Vec<u8>,
}

/// Bounded content-addressed artifact store verifying SHA-256 integrity on every read and
/// protecting pinned entries against LRU eviction.
#[derive(Clone, Debug)]
pub struct IncrementalArtifactCache {
    max_entries: usize,
    max_total_bytes: usize,
    total_bytes: usize,
    seq_clock: u64,
    entries: FlatCacheTable,
    pins: Vec<ArtifactFingerprint>,
    lru_queue: VecDeque<(u64, ArtifactFingerprint)>,
    deferred_pins: Vec<(u64, ArtifactFingerprint)>,
    evictions: u64,
}

#[derive(Clone, Debug)]
struct CacheSlot {
    artifact: CachedArtifact,
    last_touch_seq: u64,
}

#[derive(Clone, Debug)]
struct FlatCacheTable {
    len: usize,
    slots: Vec<Option<CacheSlot>>,
}

impl FlatCacheTable {
    const fn new() -> Self {
        Self {
            len: 0,
            slots: Vec::new(),
        }
    }

    #[inline]
    fn slot_hash(fp: ArtifactFingerprint) -> usize {
        u64::from_le_bytes([
            fp.0[0], fp.0[1], fp.0[2], fp.0[3], fp.0[4], fp.0[5], fp.0[6], fp.0[7],
        ]) as usize
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn find_slot(&self, fp: ArtifactFingerprint) -> Option<usize> {
        let cap = self.slots.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut idx = Self::slot_hash(fp) & mask;
        loop {
            match &self.slots[idx] {
                Some(slot) if slot.artifact.fingerprint == fp => return Some(idx),
                Some(_) => idx = (idx + 1) & mask,
                None => return None,
            }
        }
    }

    #[inline]
    fn get(&self, fp: ArtifactFingerprint) -> Option<&CacheSlot> {
        let idx = self.find_slot(fp)?;
        self.slots[idx].as_ref()
    }

    #[inline]
    fn get_mut(&mut self, fp: ArtifactFingerprint) -> Option<&mut CacheSlot> {
        let idx = self.find_slot(fp)?;
        self.slots[idx].as_mut()
    }

    fn grow(&mut self, min_cap: usize) {
        let new_cap = min_cap.max(16).next_power_of_two();
        let mut new_slots: Vec<Option<CacheSlot>> = Vec::with_capacity(new_cap);
        new_slots.resize_with(new_cap, || None);
        let mask = new_cap - 1;
        for slot in self.slots.drain(..).flatten() {
            let mut idx = Self::slot_hash(slot.artifact.fingerprint) & mask;
            while new_slots[idx].is_some() {
                idx = (idx + 1) & mask;
            }
            new_slots[idx] = Some(slot);
        }
        self.slots = new_slots;
    }

    fn insert(&mut self, slot: CacheSlot) {
        let cap = self.slots.len();
        if cap == 0 || (self.len + 1) * 2 > cap {
            self.grow(cap.saturating_mul(2).max(16));
        }
        let mask = self.slots.len() - 1;
        let fp = slot.artifact.fingerprint;
        let mut idx = Self::slot_hash(fp) & mask;
        loop {
            match &mut self.slots[idx] {
                Some(existing) if existing.artifact.fingerprint == fp => {
                    *existing = slot;
                    return;
                }
                Some(_) => idx = (idx + 1) & mask,
                None => {
                    self.slots[idx] = Some(slot);
                    self.len += 1;
                    return;
                }
            }
        }
    }

    fn remove(&mut self, fp: ArtifactFingerprint) -> Option<CacheSlot> {
        let mut hole = self.find_slot(fp)?;
        let removed = self.slots[hole].take();
        self.len -= 1;
        let mask = self.slots.len() - 1;
        let mut cur = (hole + 1) & mask;
        while let Some(slot) = self.slots[cur].as_ref() {
            let ideal = Self::slot_hash(slot.artifact.fingerprint) & mask;
            let dist_hole = hole.wrapping_sub(ideal) & mask;
            let dist_cur = cur.wrapping_sub(ideal) & mask;
            if dist_hole < dist_cur {
                self.slots[hole] = self.slots[cur].take();
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
        removed
    }
}

impl IncrementalArtifactCache {
    /// Creates an empty cache bounded by `max_entries` and `max_total_bytes`.
    pub fn new(max_entries: usize, max_total_bytes: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            max_total_bytes: max_total_bytes.max(1),
            total_bytes: 0,
            seq_clock: 0,
            entries: FlatCacheTable::new(),
            pins: Vec::new(),
            lru_queue: VecDeque::new(),
            deferred_pins: Vec::new(),
            evictions: 0,
        }
    }

    /// Number of cached artifacts currently held.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when zero artifacts are cached.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Total payload bytes currently stored.
    pub const fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Number of unpinned entries evicted due to entry or byte capacity bounds.
    pub const fn evictions(&self) -> u64 {
        self.evictions
    }

    /// Pins `fp` so cache pressure never evicts an artifact needed by an active build.
    pub fn pin(&mut self, fp: ArtifactFingerprint) {
        if let Err(pos) = self.pins.binary_search(&fp) {
            self.pins.insert(pos, fp);
        }
    }

    /// Releases an active build pin on `fp`.
    pub fn unpin(&mut self, fp: ArtifactFingerprint) {
        if let Ok(pos) = self.pins.binary_search(&fp) {
            self.pins.remove(pos);
        }
    }

    /// Returns `true` if `fp` is currently pinned.
    pub fn is_pinned(&self, fp: ArtifactFingerprint) -> bool {
        self.pins.binary_search(&fp).is_ok()
    }

    /// Inserts `payload` keyed by `fp` and verifies `expected_sha256` against actual content.
    pub fn insert(
        &mut self,
        fp: ArtifactFingerprint,
        expected_sha256: [u8; 32],
        payload: Vec<u8>,
    ) -> Result<(), BuildGraphError> {
        let actual: [u8; 32] = Sha256::digest(&payload).into();
        if actual != expected_sha256 {
            return Err(BuildGraphError::CorruptCacheEntry(err_cache_fp(
                "artifact digest mismatch on insert for ",
                fp,
            )));
        }
        if payload.len() > self.max_total_bytes {
            return Err(BuildGraphError::CacheCapacityExceeded(String::from(
                "single artifact exceeds cache byte capacity",
            )));
        }

        let old_len = self.entries.get(fp).map_or(0, |s| s.artifact.payload.len());
        let adjusted_bytes = self.total_bytes.saturating_sub(old_len);
        let need_evict = (old_len == 0 && self.entries.len() >= self.max_entries)
            || adjusted_bytes.saturating_add(payload.len()) > self.max_total_bytes;

        if !need_evict && let Some(slot) = self.entries.get_mut(fp) {
            self.seq_clock += 1;
            let seq = self.seq_clock;
            self.total_bytes = adjusted_bytes.saturating_add(payload.len());
            slot.artifact.artifact_sha256 = expected_sha256;
            slot.artifact.payload = payload;
            slot.last_touch_seq = seq;
            self.lru_queue.push_back((seq, fp));
            self.prune_stale_lru_front();
            return Ok(());
        }

        if let Some(old) = self.entries.remove(fp) {
            self.total_bytes = self.total_bytes.saturating_sub(old.artifact.payload.len());
        }

        while self.entries.len() >= self.max_entries
            || self.total_bytes.saturating_add(payload.len()) > self.max_total_bytes
        {
            if !self.evict_oldest_unpinned() {
                return Err(BuildGraphError::CacheCapacityExceeded(String::from(
                    "all cached artifacts are pinned; cannot satisfy capacity bound",
                )));
            }
        }

        self.seq_clock += 1;
        let seq = self.seq_clock;
        self.total_bytes = self.total_bytes.saturating_add(payload.len());
        self.lru_queue.push_back((seq, fp));
        self.entries.insert(CacheSlot {
            artifact: CachedArtifact {
                fingerprint: fp,
                artifact_sha256: expected_sha256,
                payload,
            },
            last_touch_seq: seq,
        });
        Ok(())
    }

    /// Reads an artifact strictly after recomputing and verifying its SHA-256 content digest.
    pub fn get_verified(
        &self,
        fp: ArtifactFingerprint,
    ) -> Result<Option<&CachedArtifact>, BuildGraphError> {
        let Some(slot) = self.entries.get(fp) else {
            return Ok(None);
        };
        let actual: [u8; 32] = Sha256::digest(&slot.artifact.payload).into();
        if actual != slot.artifact.artifact_sha256 {
            return Err(BuildGraphError::CorruptCacheEntry(err_cache_fp(
                "corrupt payload detected in cache for ",
                fp,
            )));
        }
        Ok(Some(&slot.artifact))
    }

    /// Mutates a byte inside stored cache payload for adversarial corruption-detection tests.
    pub fn corrupt_payload_for_test(&mut self, fp: ArtifactFingerprint) -> bool {
        if let Some(slot) = self.entries.get_mut(fp)
            && let Some(first) = slot.artifact.payload.first_mut()
        {
            *first ^= 0xFF;
            return true;
        }
        false
    }

    fn prune_stale_lru_front(&mut self) {
        if self.lru_queue.len() <= self.max_entries.saturating_mul(4) {
            return;
        }
        while let Some(&(seq, fp)) = self.lru_queue.front() {
            let stale = match self.entries.get(fp) {
                Some(slot) => slot.last_touch_seq != seq,
                None => true,
            };
            if stale {
                let _ = self.lru_queue.pop_front();
            } else {
                break;
            }
        }
    }

    fn evict_oldest_unpinned(&mut self) -> bool {
        self.deferred_pins.clear();
        let mut evicted = false;
        while let Some((seq, fp)) = self.lru_queue.pop_front() {
            let Some(slot) = self.entries.get(fp) else {
                continue;
            };
            if slot.last_touch_seq != seq {
                continue;
            }
            if self.is_pinned(fp) {
                self.deferred_pins.push((seq, fp));
                continue;
            }
            if let Some(removed) = self.entries.remove(fp) {
                self.total_bytes = self
                    .total_bytes
                    .saturating_sub(removed.artifact.payload.len());
                self.evictions += 1;
                evicted = true;
                break;
            }
        }
        for pair in self.deferred_pins.drain(..).rev() {
            self.lru_queue.push_front(pair);
        }
        evicted
    }
}

/// Summary produced by [`run_selftest`] for host verification and `POST /build/graph/selftest`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuildGraphSelftestReport {
    pub ok: bool,
    pub total_checks: usize,
    pub passed_checks: usize,
    pub waves: usize,
    pub units_planned: usize,
    pub incremental_cache_hits: usize,
    pub incremental_rebuilds: usize,
    pub rejected_invalid_cases: usize,
    pub detail: String,
}

impl BuildGraphSelftestReport {
    /// Appends the selftest report as JSON directly into `out` without clearing `out`.
    pub fn append_json_into(&self, out: &mut String) {
        out.push_str("{\"ok\":");
        out.push_str(if self.ok { "true" } else { "false" });
        out.push_str(",\"total_checks\":");
        crate::notices::push_u64_dec(out, self.total_checks as u64);
        out.push_str(",\"passed_checks\":");
        crate::notices::push_u64_dec(out, self.passed_checks as u64);
        out.push_str(",\"waves\":");
        crate::notices::push_u64_dec(out, self.waves as u64);
        out.push_str(",\"units_planned\":");
        crate::notices::push_u64_dec(out, self.units_planned as u64);
        out.push_str(",\"incremental_cache_hits\":");
        crate::notices::push_u64_dec(out, self.incremental_cache_hits as u64);
        out.push_str(",\"incremental_rebuilds\":");
        crate::notices::push_u64_dec(out, self.incremental_rebuilds as u64);
        out.push_str(",\"rejected_invalid_cases\":");
        crate::notices::push_u64_dec(out, self.rejected_invalid_cases as u64);
        out.push_str(",\"detail\":\"");
        crate::dev_loop::escape_json_control_space_into(out, &self.detail);
        out.push_str("\"}\n");
    }

    /// Writes the selftest report as JSON directly into `out`.
    pub fn write_json_into(&self, out: &mut String) {
        self.append_json_into(out);
    }

    /// Formats the selftest report cleanly as JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(224 + self.detail.len());
        self.append_json_into(&mut out);
        out
    }
}

/// Runs the self-contained offline build-graph selftest verifying host/target isolation,
/// wave ordering, incremental leaf invalidation, sandbox directive enforcement, and cycle rejection.
pub fn run_selftest() -> BuildGraphSelftestReport {
    match run_selftest_inner() {
        Ok(rep) => rep,
        Err(err) => BuildGraphSelftestReport {
            ok: false,
            total_checks: 5,
            passed_checks: 0,
            waves: 0,
            units_planned: 0,
            incremental_cache_hits: 0,
            incremental_rebuilds: 0,
            rejected_invalid_cases: 0,
            detail: err,
        },
    }
}

fn run_selftest_inner() -> Result<BuildGraphSelftestReport, String> {
    let mut ws = WorkspaceGraph::new();
    let shared_id = PackageId::new("shared-geom", "0.1.0");
    let macro_id = PackageId::new("ui-macros", "0.1.0");
    let rt_id = PackageId::new("cranos-rt", "0.1.0");
    let kernel_id = PackageId::new("app-kernel", "0.1.0");

    ws.add_package(
        PackageSpec::new(shared_id.clone(), [0x11; 32])
            .with_feature("default", &["std"])
            .with_feature("std", &[])
            .with_feature("no_std", &[]),
    )
    .map_err(|e| err_dbg("add shared failed: ", &e))?;

    ws.add_package(
        PackageSpec::new(macro_id.clone(), [0x22; 32])
            .as_proc_macro(true)
            .with_dep(DependencySpec::required(shared_id.clone(), DepKind::Normal)),
    )
    .map_err(|e| err_dbg("add macro failed: ", &e))?;

    ws.add_package(
        PackageSpec::new(rt_id.clone(), [0x33; 32])
            .with_build_script([0x44; 32])
            .with_dep(
                DependencySpec::required(shared_id.clone(), DepKind::Normal)
                    .with_default_features(false)
                    .with_features(&["no_std"]),
            ),
    )
    .map_err(|e| err_dbg("add rt failed: ", &e))?;

    ws.add_package(
        PackageSpec::new(kernel_id.clone(), [0x55; 32])
            .with_dep(DependencySpec::required(rt_id.clone(), DepKind::Normal))
            .with_dep(DependencySpec::required(
                macro_id.clone(),
                DepKind::ProcMacro,
            )),
    )
    .map_err(|e| err_dbg("add kernel failed: ", &e))?;

    let req = BuildRequest {
        root: kernel_id,
        root_plane: BuildPlane::TargetKernel,
        default_features: true,
        features: Vec::new(),
    };
    let mut scratch = ResolveScratch::new();
    let graph = ws
        .resolve_with_scratch(&req, &mut scratch)
        .map_err(|e| err_dbg("resolve failed: ", &e))?;

    // Check 1: host/target plane isolation on `shared-geom`.
    let shared_host = graph
        .unit(&shared_id, BuildPlane::HostProcMacro, false)
        .ok_or_else(|| String::from("missing host unit for shared-geom"))?;
    let shared_target = graph
        .unit(&shared_id, BuildPlane::TargetLib, false)
        .ok_or_else(|| String::from("missing target unit for shared-geom"))?;
    if !shared_host.unified_features.iter().any(|f| f == "std")
        || shared_target.unified_features.iter().any(|f| f == "std")
    {
        return Err(String::from("host std feature leaked into target unit"));
    }

    // Check 2: sandbox directive parse & network/escape rejection.
    ProcMacroPolicyEnvelope::default()
        .validate()
        .map_err(|e| err_dbg("policy validate: ", &e))?;
    let bs_dir = SandboxBuildDirectives::parse_stdout(
        "cargo:rustc-cfg=feature_x\ncargo:rustc-env=CRANOS_GEN=1\ncargo:rerun-if-changed=src/gen.rs\n",
        &SandboxPolicyLimits::default(),
    )
    .map_err(|e| err_dbg("valid sandbox parse failed: ", &e))?;
    let mut bs_map = BTreeMap::new();
    bs_map.insert(rt_id.clone(), bs_dir);

    let bad_dir = SandboxBuildDirectives::parse_stdout(
        "cargo:rustc-link-search=../escape",
        &SandboxPolicyLimits::default(),
    );
    let mut rejected = usize::from(bad_dir.is_err());

    // Check 3: populate cache, then edit target leaf `cranos-rt` and verify host proc-macro hits cache!
    let env = BuildEnvironment::default();
    let plan1 = plan_execution_waves(&graph, &env, None, &bs_map)
        .map_err(|e| err_dbg("plan1 failed: ", &e))?;
    let mut cache = IncrementalArtifactCache::new(64, 4 * 1024 * 1024);
    for u in &plan1.build_order {
        let hex_arr = u.fingerprint.to_hex_array();
        let sha: [u8; 32] = Sha256::digest(hex_arr).into();
        cache
            .insert(u.fingerprint, sha, hex_arr.to_vec())
            .map_err(|e| err_dbg("cache insert: ", &e))?;
    }

    ws.update_source_sha256(&rt_id, [0x99; 32])
        .map_err(|e| err_dbg("source update: ", &e))?;
    let graph2 = ws
        .resolve_with_scratch(&req, &mut scratch)
        .map_err(|e| err_dbg("resolve2: ", &e))?;
    let plan2 = plan_execution_waves(&graph2, &env, Some(&cache), &bs_map)
        .map_err(|e| err_dbg("plan2: ", &e))?;
    if plan2.cache_hits == 0 || plan2.rebuilds != 2 {
        let mut s = String::with_capacity(64);
        s.push_str("unexpected incremental counts hits=");
        crate::notices::push_u64_dec(&mut s, plan2.cache_hits as u64);
        s.push_str(" rebuilds=");
        crate::notices::push_u64_dec(&mut s, plan2.rebuilds as u64);
        return Err(s);
    }

    // Check 4: dependency cycle detection.
    let mut cyc = WorkspaceGraph::new();
    let a = PackageId::new("a", "0.1.0");
    let b = PackageId::new("b", "0.1.0");
    let _ = cyc.add_package(
        PackageSpec::new(a.clone(), [1; 32])
            .with_dep(DependencySpec::required(b.clone(), DepKind::Normal)),
    );
    let _ = cyc.add_package(
        PackageSpec::new(b.clone(), [2; 32])
            .with_dep(DependencySpec::required(a.clone(), DepKind::Normal)),
    );
    let cyc_res = cyc.resolve_into_scratch(
        &BuildRequest {
            root: a,
            root_plane: BuildPlane::TargetBin,
            default_features: true,
            features: Vec::new(),
        },
        &mut scratch,
    );
    if matches!(cyc_res, Err(BuildGraphError::DependencyCycle(_))) {
        rejected += 1;
    } else {
        return Err(String::from("cycle was not rejected"));
    }

    // Check 5: host waves execute strictly before target consumers.
    let macro_plan = plan1
        .find_unit(&macro_id, BuildPlane::HostProcMacro, false)
        .ok_or_else(|| String::from("missing macro plan"))?;
    let root_plan = plan1
        .find_unit(&req.root, BuildPlane::TargetKernel, false)
        .ok_or_else(|| String::from("missing kernel plan"))?;
    if macro_plan.wave >= root_plan.wave {
        return Err(String::from("host proc-macro did not precede kernel wave"));
    }

    Ok(BuildGraphSelftestReport {
        ok: true,
        total_checks: 5,
        passed_checks: 5,
        waves: plan2.waves.len(),
        units_planned: plan2.build_order.len(),
        incremental_cache_hits: plan2.cache_hits,
        incremental_rebuilds: plan2.rebuilds,
        rejected_invalid_cases: rejected,
        detail: String::from(
            "host/target feature isolation, wave ordering, incremental hits, sandbox, and cycle rejection verified",
        ),
    })
}

fn insert_sorted_unique_str_pooled(
    list: &mut Vec<String>,
    val: &str,
    limit: usize,
    kind: &str,
    pool: &mut [String],
    pool_len: &mut usize,
) -> Result<(), BuildGraphError> {
    if let Err(idx) = list.binary_search_by(|s| s.as_str().cmp(val)) {
        if list.len() >= limit {
            let mut s = String::with_capacity(kind.len() + 32);
            s.push_str(kind);
            s.push_str(" count exceeds limit ");
            crate::notices::push_u64_dec(&mut s, limit as u64);
            return Err(BuildGraphError::SandboxPolicyViolation(s));
        }
        let mut s = if *pool_len > 0 {
            *pool_len -= 1;
            core::mem::take(&mut pool[*pool_len])
        } else {
            String::new()
        };
        s.push_str(val);
        list.insert(idx, s);
    }
    Ok(())
}

fn find_dep_by_alias<'a>(
    spec: &'a PackageSpec,
    alias: &str,
    search_all: bool,
) -> Result<&'a DependencySpec, BuildGraphError> {
    spec.dependencies
        .iter()
        .chain(if search_all {
            spec.build_dependencies.iter()
        } else {
            [].iter()
        })
        .find(|d| d.dep_name == alias)
        .ok_or_else(|| BuildGraphError::UnknownFeature {
            package: spec.id.name.clone(),
            feature: String::from(alias),
        })
}

fn has_explicit_dep_target(spec: &PackageSpec, alias: &str) -> bool {
    spec.features
        .values()
        .flatten()
        .any(|item| item.strip_prefix("dep:") == Some(alias))
}

fn has_implicit_optional_feature(spec: &PackageSpec, feature: &str) -> bool {
    spec.dependencies
        .iter()
        .any(|d| d.optional && d.dep_name == feature)
        && !has_explicit_dep_target(spec, feature)
}

fn validate_feature_target(spec: &PackageSpec, feature: &str) -> Result<(), BuildGraphError> {
    if spec.features.contains_key(feature) || has_implicit_optional_feature(spec, feature) {
        Ok(())
    } else {
        Err(BuildGraphError::UnknownFeature {
            package: spec.id.name.clone(),
            feature: String::from(feature),
        })
    }
}

fn cmp_dep_label_parts(
    alias_a: &str,
    pkg_a: &str,
    plane_a: &str,
    alias_b: &str,
    pkg_b: &str,
    plane_b: &str,
) -> Ordering {
    let parts_a = [
        alias_a.as_bytes(),
        b":",
        pkg_a.as_bytes(),
        b"@",
        plane_a.as_bytes(),
    ];
    let parts_b = [
        alias_b.as_bytes(),
        b":",
        pkg_b.as_bytes(),
        b"@",
        plane_b.as_bytes(),
    ];
    let (mut ia, mut oa) = (0usize, 0usize);
    let (mut ib, mut ob) = (0usize, 0usize);
    loop {
        while ia < parts_a.len() && oa == parts_a[ia].len() {
            ia += 1;
            oa = 0;
        }
        while ib < parts_b.len() && ob == parts_b[ib].len() {
            ib += 1;
            ob = 0;
        }
        match (ia < parts_a.len(), ib < parts_b.len()) {
            (false, false) => return Ordering::Equal,
            (false, true) => return Ordering::Less,
            (true, false) => return Ordering::Greater,
            (true, true) => {
                let sa = &parts_a[ia][oa..];
                let sb = &parts_b[ib][ob..];
                let n = sa.len().min(sb.len());
                let ord = sa[..n].cmp(&sb[..n]);
                if ord != Ordering::Equal {
                    return ord;
                }
                oa += n;
                ob += n;
            }
        }
    }
}

fn validate_cfg_expr(cfg: &str) -> Result<(), BuildGraphError> {
    if cfg.is_empty() || cfg.len() > 256 {
        return Err(BuildGraphError::SandboxPolicyViolation(String::from(
            "cargo:rustc-cfg length out of bounds",
        )));
    }
    let ok = cfg.bytes().all(|b| {
        b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'=' | b'"' | b'(' | b')' | b',')
    });
    if !ok || cfg.contains("--") || cfg.contains(';') {
        return Err(BuildGraphError::SandboxPolicyViolation(err_quoted(
            "unsafe cargo:rustc-cfg expression '",
            cfg,
            "'",
        )));
    }
    Ok(())
}

fn validate_env_pair(key: &str, val: &str) -> Result<(), BuildGraphError> {
    if key.is_empty()
        || key.len() > 96
        || !key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return Err(BuildGraphError::SandboxPolicyViolation(err_quoted(
            "invalid cargo:rustc-env key '",
            key,
            "'",
        )));
    }
    const FORBIDDEN_ENVS: [&str; 8] = [
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "DYLD_INSERT_LIBRARIES",
        "DYLD_LIBRARY_PATH",
        "RUSTC_WRAPPER",
        "RUSTC_WORKSPACE_WRAPPER",
        "HTTP_PROXY",
        "HTTPS_PROXY",
    ];
    if FORBIDDEN_ENVS
        .iter()
        .any(|bad| key.eq_ignore_ascii_case(bad))
    {
        return Err(BuildGraphError::SandboxPolicyViolation(err_quoted(
            "forbidden sandbox environment override '",
            key,
            "'",
        )));
    }
    if val.len() > 4096 || val.bytes().any(|b| b == 0 || b == b'\n' || b == b'\r') {
        return Err(BuildGraphError::SandboxPolicyViolation(err_quoted(
            "unsafe cargo:rustc-env value for '",
            key,
            "'",
        )));
    }
    Ok(())
}

fn validate_in_store_path<'a>(
    raw: &'a str,
    allowed_prefixes: &[String],
) -> Result<&'a str, BuildGraphError> {
    let p = raw.trim();
    if p.is_empty()
        || p.len() > 256
        || p.starts_with('/')
        || p.contains('\\')
        || p.contains("//")
        || p.contains(':')
        || p.contains('\0')
    {
        return Err(BuildGraphError::SandboxPolicyViolation(err_quoted(
            "path escapes sandbox store: '",
            raw,
            "'",
        )));
    }
    for seg in p.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(BuildGraphError::SandboxPolicyViolation(err_quoted(
                "path traversal or empty segment rejected: '",
                raw,
                "'",
            )));
        }
    }
    if !allowed_prefixes.is_empty()
        && !allowed_prefixes
            .iter()
            .any(|pref| p.starts_with(pref.as_str()))
    {
        return Err(BuildGraphError::SandboxPolicyViolation(err_quoted(
            "path '",
            p,
            "' outside allowed store prefixes",
        )));
    }
    Ok(p)
}

#[cold]
#[inline(never)]
fn fmt_at_pair(a: &str, b: &str) -> String {
    let mut s = String::with_capacity(a.len() + 1 + b.len());
    s.push_str(a);
    s.push('@');
    s.push_str(b);
    s
}

#[cold]
#[inline(never)]
fn err_quoted(prefix: &str, middle: &str, suffix: &str) -> String {
    let mut s = String::with_capacity(prefix.len() + middle.len() + suffix.len());
    s.push_str(prefix);
    s.push_str(middle);
    s.push_str(suffix);
    s
}

#[cold]
#[inline(never)]
fn err_cache_fp(prefix: &str, fp: ArtifactFingerprint) -> String {
    let mut s = String::with_capacity(prefix.len() + 64);
    s.push_str(prefix);
    fp.append_hex_into(&mut s);
    s
}

#[cold]
#[inline(never)]
fn err_dbg(prefix: &str, err: &dyn fmt::Debug) -> String {
    let mut s = String::with_capacity(prefix.len() + 48);
    s.push_str(prefix);
    let _ = write!(s, "{err:?}");
    s
}

const fn plane_sort_rank(plane: BuildPlane) -> u8 {
    match plane {
        BuildPlane::HostBuildScript => 0,
        BuildPlane::HostProcMacro => 1,
        BuildPlane::TargetLib => 2,
        BuildPlane::TargetBin => 3,
        BuildPlane::TargetKernel => 4,
    }
}

fn hash_len_bytes(h: &mut Sha256, bytes: &[u8]) {
    h.update((bytes.len() as u32).to_le_bytes());
    h.update(bytes);
}

fn hash_str_list(h: &mut Sha256, items: &[String]) {
    h.update((items.len() as u32).to_le_bytes());
    for item in items {
        hash_len_bytes(h, item.as_bytes());
    }
}

fn hash_unit_header(
    h: &mut Sha256,
    pkg: &PackageId,
    plane: BuildPlane,
    is_build_script: bool,
    triple: &str,
    source_tree_sha256: [u8; 32],
) {
    h.update(b"CRANOS_ART_FP_V1");
    hash_len_bytes(h, pkg.name.as_bytes());
    hash_len_bytes(h, pkg.version.as_bytes());
    hash_len_bytes(h, plane.as_str().as_bytes());
    h.update([u8::from(is_build_script)]);
    hash_len_bytes(h, triple.as_bytes());
    h.update(source_tree_sha256);
}

fn hash_unit_env_deps_len(
    h: &mut Sha256,
    rustflags: &[String],
    env: &BuildEnvironment,
    dep_count: usize,
) {
    hash_str_list(h, rustflags);
    h.update(env.compiler_sha256);
    h.update(env.sysroot_sha256);
    h.update((dep_count as u32).to_le_bytes());
}

fn hash_unit_bs_sha(h: &mut Sha256, bs_sha: Option<[u8; 32]>) {
    match bs_sha {
        Some(dig) => {
            h.update([1]);
            h.update(dig);
        }
        None => h.update([0]),
    }
}

fn hash_plan_entry(
    h: &mut Sha256,
    wave: usize,
    pkg: &PackageId,
    plane: BuildPlane,
    is_build_script: bool,
    fingerprint: ArtifactFingerprint,
) {
    h.update((wave as u64).to_le_bytes());
    hash_len_bytes(h, pkg.name.as_bytes());
    hash_len_bytes(h, pkg.version.as_bytes());
    hash_len_bytes(h, plane.as_str().as_bytes());
    h.update([u8::from(is_build_script)]);
    h.update(fingerprint.0);
}

fn compute_unit_fingerprint(
    unit: &ResolvedUnit,
    triple: &str,
    rustflags: &[String],
    env: &BuildEnvironment,
    sorted_dep_fps: &[(String, ArtifactFingerprint)],
    build_script_output_sha256: Option<[u8; 32]>,
) -> ArtifactFingerprint {
    let mut h = Sha256::new();
    hash_unit_header(
        &mut h,
        &unit.key.package,
        unit.key.plane,
        unit.key.is_build_script,
        triple,
        unit.source_tree_sha256,
    );
    hash_str_list(&mut h, &unit.unified_features);
    hash_unit_env_deps_len(&mut h, rustflags, env, sorted_dep_fps.len());
    for (dep_label, dep_fp) in sorted_dep_fps {
        hash_len_bytes(&mut h, dep_label.as_bytes());
        h.update(dep_fp.0);
    }
    hash_unit_bs_sha(&mut h, build_script_output_sha256);
    ArtifactFingerprint(h.finalize().into())
}

fn compute_plan_digest(order: &[BuildUnitPlan]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"CRANOS_BUILD_PLAN_V1");
    h.update((order.len() as u32).to_le_bytes());
    for u in order {
        hash_plan_entry(
            &mut h,
            u.wave,
            &u.key.package,
            u.key.plane,
            u.key.is_build_script,
            u.fingerprint,
        );
    }
    h.finalize().into()
}
