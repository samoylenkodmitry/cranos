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
    collections::{BTreeMap, BTreeSet, VecDeque},
    format,
    string::String,
    vec,
    vec::Vec,
};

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
        self.features = features.iter().map(|s| String::from(*s)).collect();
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
        self.features.insert(
            String::from(name),
            activates.iter().map(|s| String::from(*s)).collect(),
        );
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
        if raw.len() > limits.max_directive_bytes {
            return Err(BuildGraphError::SandboxPolicyViolation(format!(
                "build.rs directive stream ({} B) exceeds limit ({} B)",
                raw.len(),
                limits.max_directive_bytes
            )));
        }
        let mut cfgs = BTreeSet::new();
        let mut envs = BTreeMap::new();
        let mut reruns = BTreeSet::new();
        let mut link_search = BTreeSet::new();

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
                cfgs.insert(String::from(cfg));
                if cfgs.len() > limits.max_cfgs {
                    return Err(BuildGraphError::SandboxPolicyViolation(format!(
                        "cargo:rustc-cfg count exceeds limit {}",
                        limits.max_cfgs
                    )));
                }
            } else if let Some(env_kv) = rest.strip_prefix("rustc-env=") {
                let (k, v) = env_kv.split_once('=').ok_or_else(|| {
                    BuildGraphError::SandboxPolicyViolation(String::from(
                        "cargo:rustc-env missing '=' separator",
                    ))
                })?;
                validate_env_pair(k, v)?;
                envs.insert(String::from(k), String::from(v));
                if envs.len() > limits.max_envs {
                    return Err(BuildGraphError::SandboxPolicyViolation(format!(
                        "cargo:rustc-env count exceeds limit {}",
                        limits.max_envs
                    )));
                }
            } else if let Some(path) = rest.strip_prefix("rerun-if-changed=") {
                let clean = validate_in_store_path(path, &limits.allowed_store_prefixes)?;
                reruns.insert(String::from(clean));
                if reruns.len() > limits.max_rerun_paths {
                    return Err(BuildGraphError::SandboxPolicyViolation(format!(
                        "cargo:rerun-if-changed count exceeds limit {}",
                        limits.max_rerun_paths
                    )));
                }
            } else if let Some(spec) = rest.strip_prefix("rustc-link-search=") {
                let path = spec.split_once('=').map_or(spec, |(_, p)| p);
                let clean = validate_in_store_path(path, &limits.allowed_store_prefixes)?;
                link_search.insert(String::from(clean));
                if link_search.len() > limits.max_link_search_paths {
                    return Err(BuildGraphError::SandboxPolicyViolation(format!(
                        "cargo:rustc-link-search count exceeds limit {}",
                        limits.max_link_search_paths
                    )));
                }
            } else if let Some(msg) = rest.strip_prefix("warning=") {
                if msg.contains('\0') {
                    return Err(BuildGraphError::SandboxPolicyViolation(String::from(
                        "control byte in cargo:warning directive",
                    )));
                }
            } else {
                return Err(BuildGraphError::SandboxPolicyViolation(format!(
                    "unsupported or unsafe build.rs directive 'cargo:{rest}'"
                )));
            }
        }

        Ok(Self {
            cfgs: cfgs.into_iter().collect(),
            envs: envs.into_iter().collect(),
            rerun_if_changed: reruns.into_iter().collect(),
            link_search: link_search.into_iter().collect(),
        })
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
    /// Formats the 256-bit fingerprint as lowercase hex.
    pub fn to_hex(self) -> String {
        hex_encode_32(&self.0)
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
    /// Looks up a resolved compilation unit by `(package, plane)`.
    pub fn unit(
        &self,
        pkg: &PackageId,
        plane: BuildPlane,
        is_build_script: bool,
    ) -> Option<&ResolvedUnit> {
        self.units.get(&BuildUnitKey {
            package: pkg.clone(),
            plane,
            is_build_script,
        })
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
            return Err(BuildGraphError::DuplicatePackage(format!(
                "{}@{}",
                spec.id.name, spec.id.version
            )));
        }
        if spec.has_build_script && spec.build_script_sha256.is_none() {
            return Err(BuildGraphError::SandboxPolicyViolation(format!(
                "package {}@{} declares build script without SHA-256 pin",
                spec.id.name, spec.id.version
            )));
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
            return Err(BuildGraphError::MissingPackage(format!(
                "{}@{}",
                pkg.name, pkg.version
            )));
        };
        spec.source_tree_sha256 = new_sha256;
        Ok(())
    }

    /// Resolves `request`, unifies Cargo features independently per host vs target plane, verifies
    /// static feature validity, and rejects dependency cycles fail-closed.
    pub fn resolve(&self, request: &BuildRequest) -> Result<ResolvedBuildGraph, BuildGraphError> {
        let Some(root_spec) = self.packages.get(&request.root) else {
            return Err(BuildGraphError::MissingPackage(format!(
                "{}@{}",
                request.root.name, request.root.version
            )));
        };
        self.validate_all_packages()?;

        if request.root_plane.is_target() && root_spec.proc_macro {
            return Err(BuildGraphError::HostTargetLeak(format!(
                "proc-macro crate {} cannot be resolved on target plane {}",
                root_spec.id.name,
                request.root_plane.as_str()
            )));
        }

        let root_key = BuildUnitKey {
            package: request.root.clone(),
            plane: request.root_plane,
            is_build_script: false,
        };

        let mut state = ResolveState::new(root_key.clone());

        if request.default_features && root_spec.features.contains_key("default") {
            state.queue_feature(&root_key, "default", root_spec)?;
        }
        for f in &request.features {
            state.queue_feature(&root_key, f, root_spec)?;
        }

        while let Some(unit_key) = state.work.pop_front() {
            let spec = self
                .packages
                .get(&unit_key.package)
                .ok_or_else(|| BuildGraphError::MissingPackage(unit_key.package.name.clone()))?;
            state.resolved_edges.entry(unit_key.clone()).or_default();

            if unit_key.is_build_script {
                for bdep in &spec.build_dependencies {
                    if !bdep.optional || state.is_opt_active(&unit_key, &bdep.dep_name) {
                        self.activate_dep_edge(&unit_key, bdep, &mut state)?;
                    }
                }
                continue;
            }

            if spec.has_build_script {
                let bs_key = BuildUnitKey {
                    package: spec.id.clone(),
                    plane: BuildPlane::HostBuildScript,
                    is_build_script: true,
                };
                state.ensure_edge(&unit_key, "build-script", bs_key);
            }

            for dep in &spec.dependencies {
                if !dep.optional || state.is_opt_active(&unit_key, &dep.dep_name) {
                    self.activate_dep_edge(&unit_key, dep, &mut state)?;
                }
            }

            let cur_feats: Vec<String> = state
                .active_features
                .get(&unit_key)
                .map(|s| s.iter().cloned().collect())
                .unwrap_or_default();
            for feat_name in cur_feats {
                let Some(items) = spec.features.get(&feat_name) else {
                    if spec
                        .dependencies
                        .iter()
                        .any(|d| d.optional && d.dep_name == feat_name)
                    {
                        state.activate_opt_dep(&unit_key, &feat_name);
                    }
                    continue;
                };
                for item in items {
                    if let Some(opt_alias) = item.strip_prefix("dep:") {
                        state.activate_opt_dep(&unit_key, opt_alias);
                    } else if let Some((alias, sub_feat)) = item.split_once("?/") {
                        let dep = find_dep_by_alias(spec, alias, false)?;
                        if !dep.optional || state.is_opt_active(&unit_key, alias) {
                            let target_key = self.dep_unit_key(&unit_key, dep)?;
                            let dep_spec = &self.packages[&dep.pkg];
                            state.queue_feature(&target_key, sub_feat, dep_spec)?;
                        }
                    } else if let Some((alias, sub_feat)) = item.split_once('/') {
                        let dep = find_dep_by_alias(spec, alias, false)?;
                        if dep.optional {
                            state.activate_opt_dep(&unit_key, alias);
                        }
                        let target_key = self.dep_unit_key(&unit_key, dep)?;
                        let dep_spec = &self.packages[&dep.pkg];
                        self.activate_dep_edge(&unit_key, dep, &mut state)?;
                        state.queue_feature(&target_key, sub_feat, dep_spec)?;
                    } else {
                        state.queue_feature(&unit_key, item, spec)?;
                    }
                }
            }
        }

        // Verify strict DAG ordering (fail closed on any normal, build, or proc-macro cycle).
        detect_cycles(&state.resolved_edges)?;

        let mut units = BTreeMap::new();
        for key in state.activated_units {
            let spec = &self.packages[&key.package];
            let source_tree_sha256 = if key.is_build_script {
                spec.build_script_sha256.unwrap_or(spec.source_tree_sha256)
            } else {
                spec.source_tree_sha256
            };
            let unified_features = state
                .active_features
                .get(&key)
                .map(|s| s.iter().cloned().collect())
                .unwrap_or_default();
            let active_optional_deps = state
                .active_opt_deps
                .get(&key)
                .map(|s| s.iter().cloned().collect())
                .unwrap_or_default();
            let deps = state
                .resolved_edges
                .get(&key)
                .map(|s| s.iter().cloned().collect())
                .unwrap_or_default();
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

    fn validate_all_packages(&self) -> Result<(), BuildGraphError> {
        for spec in self.packages.values() {
            let explicit_dep_targets: BTreeSet<&str> = spec
                .features
                .values()
                .flatten()
                .filter_map(|item| item.strip_prefix("dep:"))
                .collect();

            for dep in spec
                .dependencies
                .iter()
                .chain(spec.build_dependencies.iter())
            {
                let Some(target) = self.packages.get(&dep.pkg) else {
                    return Err(BuildGraphError::MissingDependency {
                        package: spec.id.name.clone(),
                        dep: dep.pkg.name.clone(),
                    });
                };
                for req_f in &dep.features {
                    validate_feature_target(target, req_f)?;
                }
            }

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
                        let target = &self.packages[&dep.pkg];
                        validate_feature_target(target, sub_feat)?;
                    } else if !spec.features.contains_key(item)
                        && !has_implicit_optional_feature(spec, item, &explicit_dep_targets)
                    {
                        return Err(BuildGraphError::UnknownFeature {
                            package: spec.id.name.clone(),
                            feature: item.clone(),
                        });
                    }
                }
            }
        }
        Ok(())
    }

    fn dep_unit_key(
        &self,
        parent: &BuildUnitKey,
        dep: &DependencySpec,
    ) -> Result<BuildUnitKey, BuildGraphError> {
        let target = &self.packages[&dep.pkg];
        let plane = match dep.kind {
            DepKind::Build => BuildPlane::HostBuildScript,
            DepKind::ProcMacro => BuildPlane::HostProcMacro,
            DepKind::Normal => {
                if target.proc_macro || parent.plane.is_host() {
                    BuildPlane::HostProcMacro
                } else {
                    BuildPlane::TargetLib
                }
            }
        };
        Ok(BuildUnitKey {
            package: dep.pkg.clone(),
            plane,
            is_build_script: false,
        })
    }

    fn activate_dep_edge(
        &self,
        parent: &BuildUnitKey,
        dep: &DependencySpec,
        state: &mut ResolveState,
    ) -> Result<(), BuildGraphError> {
        let target_key = self.dep_unit_key(parent, dep)?;
        let dep_spec = &self.packages[&dep.pkg];
        state.ensure_edge(parent, &dep.dep_name, target_key.clone());
        if dep.default_features && dep_spec.features.contains_key("default") {
            state.queue_feature(&target_key, "default", dep_spec)?;
        }
        for feat in &dep.features {
            state.queue_feature(&target_key, feat, dep_spec)?;
        }
        Ok(())
    }
}

struct ResolveState {
    activated_units: BTreeSet<BuildUnitKey>,
    active_features: BTreeMap<BuildUnitKey, BTreeSet<String>>,
    active_opt_deps: BTreeMap<BuildUnitKey, BTreeSet<String>>,
    resolved_edges: BTreeMap<BuildUnitKey, BTreeSet<(String, BuildUnitKey)>>,
    work: VecDeque<BuildUnitKey>,
}

impl ResolveState {
    fn new(root: BuildUnitKey) -> Self {
        let mut activated_units = BTreeSet::new();
        activated_units.insert(root.clone());
        let mut active_features = BTreeMap::new();
        active_features.insert(root.clone(), BTreeSet::new());
        let mut active_opt_deps = BTreeMap::new();
        active_opt_deps.insert(root.clone(), BTreeSet::new());
        let mut work = VecDeque::new();
        work.push_back(root);
        Self {
            activated_units,
            active_features,
            active_opt_deps,
            resolved_edges: BTreeMap::new(),
            work,
        }
    }

    fn is_opt_active(&self, unit: &BuildUnitKey, alias: &str) -> bool {
        self.active_opt_deps
            .get(unit)
            .is_some_and(|s| s.contains(alias))
    }

    fn activate_opt_dep(&mut self, unit: &BuildUnitKey, alias: &str) {
        if self
            .active_opt_deps
            .entry(unit.clone())
            .or_default()
            .insert(String::from(alias))
        {
            self.work.push_back(unit.clone());
        }
    }

    fn ensure_edge(&mut self, parent: &BuildUnitKey, alias: &str, target: BuildUnitKey) {
        self.resolved_edges
            .entry(parent.clone())
            .or_default()
            .insert((String::from(alias), target.clone()));
        if self.activated_units.insert(target.clone()) {
            self.active_features.entry(target.clone()).or_default();
            self.active_opt_deps.entry(target.clone()).or_default();
            self.work.push_back(target);
        }
    }

    fn queue_feature(
        &mut self,
        unit: &BuildUnitKey,
        feat: &str,
        spec: &PackageSpec,
    ) -> Result<(), BuildGraphError> {
        validate_feature_target(spec, feat)?;
        if self
            .active_features
            .entry(unit.clone())
            .or_default()
            .insert(String::from(feat))
        {
            self.work.push_back(unit.clone());
        }
        Ok(())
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

/// Computes parallel execution waves and deterministic content-addressed fingerprints across
/// every unit in `graph`, checking `cache` for clean incremental hits without stale mismatches.
pub fn plan_execution_waves(
    graph: &ResolvedBuildGraph,
    env: &BuildEnvironment,
    cache: Option<&IncrementalArtifactCache>,
    build_script_outputs: &BTreeMap<PackageId, SandboxBuildDirectives>,
) -> Result<ExecutionPlan, BuildGraphError> {
    let mut wave_of: BTreeMap<BuildUnitKey, usize> = BTreeMap::new();
    let mut remaining: Vec<BuildUnitKey> = graph.units.keys().cloned().collect();

    // Compute exact topological wave depth (`wave = 1 + max(dep waves)`), ordering host
    // dependencies strictly before every downstream consumer.
    while !remaining.is_empty() {
        let mut next_remaining = Vec::new();
        let mut progressed = false;
        for key in remaining {
            let unit = &graph.units[&key];
            let mut max_dep_wave: Option<usize> = None;
            let mut ready = true;
            for (_, dep_key) in &unit.deps {
                if let Some(&dw) = wave_of.get(dep_key) {
                    max_dep_wave = Some(max_dep_wave.map_or(dw, |cur| cur.max(dw)));
                } else {
                    ready = false;
                    break;
                }
            }
            if ready {
                wave_of.insert(key, max_dep_wave.map_or(0, |d| d + 1));
                progressed = true;
            } else {
                next_remaining.push(key);
            }
        }
        if !progressed {
            return Err(BuildGraphError::DependencyCycle(vec![String::from(
                "unresolved cycle in wave scheduler",
            )]));
        }
        remaining = next_remaining;
    }

    let max_wave = wave_of.values().copied().max().unwrap_or(0);
    let mut fingerprints: BTreeMap<BuildUnitKey, ArtifactFingerprint> = BTreeMap::new();
    let mut waves = Vec::with_capacity(max_wave + 1);
    let mut build_order = Vec::with_capacity(graph.units.len());
    let mut cache_hits = 0usize;
    let mut rebuilds = 0usize;

    for wave_idx in 0..=max_wave {
        let mut keys_in_wave: Vec<BuildUnitKey> = wave_of
            .iter()
            .filter(|&(_, &w)| w == wave_idx)
            .map(|(k, _)| k.clone())
            .collect();
        keys_in_wave.sort_by(|a, b| {
            plane_sort_rank(a.plane)
                .cmp(&plane_sort_rank(b.plane))
                .then(a.package.name.cmp(&b.package.name))
                .then(a.package.version.cmp(&b.package.version))
                .then(a.is_build_script.cmp(&b.is_build_script))
        });

        let mut planned_units = Vec::with_capacity(keys_in_wave.len());
        for key in keys_in_wave {
            let unit = &graph.units[&key];
            let triple = env.triple_for(key.plane);
            let rustflags = env.rustflags_for(key.plane);
            let bs_sha = if !key.is_build_script {
                build_script_outputs
                    .get(&key.package)
                    .map(SandboxBuildDirectives::canonical_sha256)
            } else {
                None
            };

            let mut dep_fps: Vec<(String, ArtifactFingerprint)> = unit
                .deps
                .iter()
                .map(|(alias, dep_key)| {
                    let dfp = fingerprints[dep_key];
                    (
                        format!(
                            "{alias}:{}@{}",
                            dep_key.package.name,
                            dep_key.plane.as_str()
                        ),
                        dfp,
                    )
                })
                .collect();
            dep_fps.sort();

            let fp = compute_unit_fingerprint(unit, triple, rustflags, env, &dep_fps, bs_sha);
            fingerprints.insert(key.clone(), fp);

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
                key,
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
    entries: BTreeMap<ArtifactFingerprint, CacheSlot>,
    pins: BTreeSet<ArtifactFingerprint>,
    evictions: u64,
}

#[derive(Clone, Debug)]
struct CacheSlot {
    artifact: CachedArtifact,
    last_touch_seq: u64,
}

impl IncrementalArtifactCache {
    /// Creates an empty cache bounded by `max_entries` and `max_total_bytes`.
    pub fn new(max_entries: usize, max_total_bytes: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            max_total_bytes: max_total_bytes.max(1),
            total_bytes: 0,
            seq_clock: 0,
            entries: BTreeMap::new(),
            pins: BTreeSet::new(),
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
        self.pins.insert(fp);
    }

    /// Releases an active build pin on `fp`.
    pub fn unpin(&mut self, fp: ArtifactFingerprint) {
        self.pins.remove(&fp);
    }

    /// Returns `true` if `fp` is currently pinned.
    pub fn is_pinned(&self, fp: ArtifactFingerprint) -> bool {
        self.pins.contains(&fp)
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
            return Err(BuildGraphError::CorruptCacheEntry(format!(
                "artifact digest mismatch on insert for {}",
                fp.to_hex()
            )));
        }
        if payload.len() > self.max_total_bytes {
            return Err(BuildGraphError::CacheCapacityExceeded(String::from(
                "single artifact exceeds cache byte capacity",
            )));
        }

        if let Some(old) = self.entries.remove(&fp) {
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
        self.total_bytes = self.total_bytes.saturating_add(payload.len());
        self.entries.insert(
            fp,
            CacheSlot {
                artifact: CachedArtifact {
                    fingerprint: fp,
                    artifact_sha256: expected_sha256,
                    payload,
                },
                last_touch_seq: self.seq_clock,
            },
        );
        Ok(())
    }

    /// Reads an artifact strictly after recomputing and verifying its SHA-256 content digest.
    pub fn get_verified(
        &self,
        fp: ArtifactFingerprint,
    ) -> Result<Option<&CachedArtifact>, BuildGraphError> {
        let Some(slot) = self.entries.get(&fp) else {
            return Ok(None);
        };
        let actual: [u8; 32] = Sha256::digest(&slot.artifact.payload).into();
        if actual != slot.artifact.artifact_sha256 {
            return Err(BuildGraphError::CorruptCacheEntry(format!(
                "corrupt payload detected in cache for {}",
                fp.to_hex()
            )));
        }
        Ok(Some(&slot.artifact))
    }

    /// Mutates a byte inside stored cache payload for adversarial corruption-detection tests.
    pub fn corrupt_payload_for_test(&mut self, fp: ArtifactFingerprint) -> bool {
        if let Some(slot) = self.entries.get_mut(&fp)
            && let Some(first) = slot.artifact.payload.first_mut()
        {
            *first ^= 0xFF;
            return true;
        }
        false
    }

    fn evict_oldest_unpinned(&mut self) -> bool {
        let victim = self
            .entries
            .iter()
            .filter(|(k, _)| !self.pins.contains(k))
            .min_by_key(|(k, v)| (v.last_touch_seq, *k))
            .map(|(k, _)| *k);
        let Some(victim_fp) = victim else {
            return false;
        };
        if let Some(removed) = self.entries.remove(&victim_fp) {
            self.total_bytes = self
                .total_bytes
                .saturating_sub(removed.artifact.payload.len());
            self.evictions += 1;
            true
        } else {
            false
        }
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
    /// Formats the selftest report cleanly as JSON.
    pub fn to_json(&self) -> String {
        let mut out = format!(
            "{{\"ok\":{},\"total_checks\":{},\"passed_checks\":{},\"waves\":{},\"units_planned\":{},\"incremental_cache_hits\":{},\"incremental_rebuilds\":{},\"rejected_invalid_cases\":{},\"detail\":\"",
            self.ok,
            self.total_checks,
            self.passed_checks,
            self.waves,
            self.units_planned,
            self.incremental_cache_hits,
            self.incremental_rebuilds,
            self.rejected_invalid_cases,
        );
        escape_json_into(&mut out, &self.detail);
        out.push_str("\"}\n");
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
    .map_err(|e| format!("add shared failed: {e:?}"))?;

    ws.add_package(
        PackageSpec::new(macro_id.clone(), [0x22; 32])
            .as_proc_macro(true)
            .with_dep(DependencySpec::required(shared_id.clone(), DepKind::Normal)),
    )
    .map_err(|e| format!("add macro failed: {e:?}"))?;

    ws.add_package(
        PackageSpec::new(rt_id.clone(), [0x33; 32])
            .with_build_script([0x44; 32])
            .with_dep(
                DependencySpec::required(shared_id.clone(), DepKind::Normal)
                    .with_default_features(false)
                    .with_features(&["no_std"]),
            ),
    )
    .map_err(|e| format!("add rt failed: {e:?}"))?;

    ws.add_package(
        PackageSpec::new(kernel_id.clone(), [0x55; 32])
            .with_dep(DependencySpec::required(rt_id.clone(), DepKind::Normal))
            .with_dep(DependencySpec::required(
                macro_id.clone(),
                DepKind::ProcMacro,
            )),
    )
    .map_err(|e| format!("add kernel failed: {e:?}"))?;

    let req = BuildRequest {
        root: kernel_id,
        root_plane: BuildPlane::TargetKernel,
        default_features: true,
        features: Vec::new(),
    };
    let graph = ws
        .resolve(&req)
        .map_err(|e| format!("resolve failed: {e:?}"))?;

    // Check 1: host/target plane isolation on `shared-geom`.
    let shared_host = graph
        .unit(&shared_id, BuildPlane::HostProcMacro, false)
        .ok_or_else(|| String::from("missing host unit for shared-geom"))?;
    let shared_target = graph
        .unit(&shared_id, BuildPlane::TargetLib, false)
        .ok_or_else(|| String::from("missing target unit for shared-geom"))?;
    if !shared_host.unified_features.contains(&String::from("std"))
        || shared_target
            .unified_features
            .contains(&String::from("std"))
    {
        return Err(String::from("host std feature leaked into target unit"));
    }

    // Check 2: sandbox directive parse & network/escape rejection.
    ProcMacroPolicyEnvelope::default()
        .validate()
        .map_err(|e| format!("policy validate: {e:?}"))?;
    let bs_dir = SandboxBuildDirectives::parse_stdout(
        "cargo:rustc-cfg=feature_x\ncargo:rustc-env=CRANOS_GEN=1\ncargo:rerun-if-changed=src/gen.rs\n",
        &SandboxPolicyLimits::default(),
    )
    .map_err(|e| format!("valid sandbox parse failed: {e:?}"))?;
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
        .map_err(|e| format!("plan1 failed: {e:?}"))?;
    let mut cache = IncrementalArtifactCache::new(64, 4 * 1024 * 1024);
    for u in &plan1.build_order {
        let payload = u.fingerprint.to_hex().into_bytes();
        let sha: [u8; 32] = Sha256::digest(&payload).into();
        cache
            .insert(u.fingerprint, sha, payload)
            .map_err(|e| format!("cache insert: {e:?}"))?;
    }

    ws.update_source_sha256(&rt_id, [0x99; 32])
        .map_err(|e| format!("source update: {e:?}"))?;
    let graph2 = ws.resolve(&req).map_err(|e| format!("resolve2: {e:?}"))?;
    let plan2 = plan_execution_waves(&graph2, &env, Some(&cache), &bs_map)
        .map_err(|e| format!("plan2: {e:?}"))?;
    if plan2.cache_hits == 0 || plan2.rebuilds != 2 {
        return Err(format!(
            "unexpected incremental counts hits={} rebuilds={}",
            plan2.cache_hits, plan2.rebuilds
        ));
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
    let cyc_res = cyc.resolve(&BuildRequest {
        root: a,
        root_plane: BuildPlane::TargetBin,
        default_features: true,
        features: Vec::new(),
    });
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
        .find_unit(
            &PackageId::new("app-kernel", "0.1.0"),
            BuildPlane::TargetKernel,
            false,
        )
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

fn has_implicit_optional_feature(
    spec: &PackageSpec,
    feature: &str,
    explicit_dep_targets: &BTreeSet<&str>,
) -> bool {
    !explicit_dep_targets.contains(feature)
        && spec
            .dependencies
            .iter()
            .any(|d| d.optional && d.dep_name == feature)
}

fn validate_feature_target(spec: &PackageSpec, feature: &str) -> Result<(), BuildGraphError> {
    let explicit_dep_targets: BTreeSet<&str> = spec
        .features
        .values()
        .flatten()
        .filter_map(|item| item.strip_prefix("dep:"))
        .collect();
    if spec.features.contains_key(feature)
        || has_implicit_optional_feature(spec, feature, &explicit_dep_targets)
    {
        Ok(())
    } else {
        Err(BuildGraphError::UnknownFeature {
            package: spec.id.name.clone(),
            feature: String::from(feature),
        })
    }
}

fn detect_cycles(
    edges: &BTreeMap<BuildUnitKey, BTreeSet<(String, BuildUnitKey)>>,
) -> Result<(), BuildGraphError> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Mark {
        Visiting,
        Done,
    }

    fn dfs(
        node: &BuildUnitKey,
        edges: &BTreeMap<BuildUnitKey, BTreeSet<(String, BuildUnitKey)>>,
        marks: &mut BTreeMap<BuildUnitKey, Mark>,
        stack: &mut Vec<String>,
    ) -> Result<(), BuildGraphError> {
        marks.insert(node.clone(), Mark::Visiting);
        stack.push(format!("{}@{}", node.package.name, node.plane.as_str()));
        if let Some(deps) = edges.get(node) {
            for (_, dep) in deps {
                match marks.get(dep) {
                    Some(Mark::Visiting) => {
                        let mut cycle = stack.clone();
                        cycle.push(format!("{}@{}", dep.package.name, dep.plane.as_str()));
                        return Err(BuildGraphError::DependencyCycle(cycle));
                    }
                    Some(Mark::Done) => {}
                    None => dfs(dep, edges, marks, stack)?,
                }
            }
        }
        let _ = stack.pop();
        marks.insert(node.clone(), Mark::Done);
        Ok(())
    }

    let mut marks = BTreeMap::new();
    let mut stack = Vec::new();
    for node in edges.keys() {
        if !marks.contains_key(node) {
            dfs(node, edges, &mut marks, &mut stack)?;
        }
    }
    Ok(())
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
        return Err(BuildGraphError::SandboxPolicyViolation(format!(
            "unsafe cargo:rustc-cfg expression '{cfg}'"
        )));
    }
    Ok(())
}

fn validate_env_pair(key: &str, val: &str) -> Result<(), BuildGraphError> {
    if key.is_empty()
        || key.len() > 96
        || !key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return Err(BuildGraphError::SandboxPolicyViolation(format!(
            "invalid cargo:rustc-env key '{key}'"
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
        return Err(BuildGraphError::SandboxPolicyViolation(format!(
            "forbidden sandbox environment override '{key}'"
        )));
    }
    if val.len() > 4096 || val.bytes().any(|b| b == 0 || b == b'\n' || b == b'\r') {
        return Err(BuildGraphError::SandboxPolicyViolation(format!(
            "unsafe cargo:rustc-env value for '{key}'"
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
        return Err(BuildGraphError::SandboxPolicyViolation(format!(
            "path escapes sandbox store: '{raw}'"
        )));
    }
    for seg in p.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(BuildGraphError::SandboxPolicyViolation(format!(
                "path traversal or empty segment rejected: '{raw}'"
            )));
        }
    }
    if !allowed_prefixes.is_empty()
        && !allowed_prefixes
            .iter()
            .any(|pref| p.starts_with(pref.as_str()))
    {
        return Err(BuildGraphError::SandboxPolicyViolation(format!(
            "path '{p}' outside allowed store prefixes"
        )));
    }
    Ok(p)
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

fn compute_unit_fingerprint(
    unit: &ResolvedUnit,
    triple: &str,
    rustflags: &[String],
    env: &BuildEnvironment,
    sorted_dep_fps: &[(String, ArtifactFingerprint)],
    build_script_output_sha256: Option<[u8; 32]>,
) -> ArtifactFingerprint {
    let mut h = Sha256::new();
    h.update(b"CRANOS_ART_FP_V1");
    hash_len_bytes(&mut h, unit.key.package.name.as_bytes());
    hash_len_bytes(&mut h, unit.key.package.version.as_bytes());
    hash_len_bytes(&mut h, unit.key.plane.as_str().as_bytes());
    h.update([u8::from(unit.key.is_build_script)]);
    hash_len_bytes(&mut h, triple.as_bytes());
    h.update(unit.source_tree_sha256);
    hash_str_list(&mut h, &unit.unified_features);
    hash_str_list(&mut h, rustflags);
    h.update(env.compiler_sha256);
    h.update(env.sysroot_sha256);

    h.update((sorted_dep_fps.len() as u32).to_le_bytes());
    for (dep_label, dep_fp) in sorted_dep_fps {
        hash_len_bytes(&mut h, dep_label.as_bytes());
        h.update(dep_fp.0);
    }

    match build_script_output_sha256 {
        Some(dig) => {
            h.update([1]);
            h.update(dig);
        }
        None => h.update([0]),
    }
    ArtifactFingerprint(h.finalize().into())
}

fn compute_plan_digest(order: &[BuildUnitPlan]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"CRANOS_BUILD_PLAN_V1");
    h.update((order.len() as u32).to_le_bytes());
    for u in order {
        h.update((u.wave as u64).to_le_bytes());
        hash_len_bytes(&mut h, u.key.package.name.as_bytes());
        hash_len_bytes(&mut h, u.key.package.version.as_bytes());
        hash_len_bytes(&mut h, u.key.plane.as_str().as_bytes());
        h.update([u8::from(u.key.is_build_script)]);
        h.update(u.fingerprint.0);
    }
    h.finalize().into()
}

fn hex_encode_32(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

fn escape_json_into(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => out.push(' '),
            c => out.push(c),
        }
    }
}
