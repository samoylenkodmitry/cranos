//! A frozen build is a small projection of a source snapshot. The pinned
//! index covers the plan and every byte the compiler can read from it.
use super::{Index, Objects, Result};
use crate::{
    builder::NativeLayout,
    toolchain::{CHUNK, Id, PAGE, Source, digest, read_index},
    worker::{Workspace, is_valid_rel_path},
};
use alloc::{
    collections::{BTreeMap, BTreeSet},
    format,
    string::String,
    vec,
    vec::Vec,
};

const MAX_UNITS: usize = 32;
const MAX_BYTES: usize = 16 << 20;
const SCOPED_UNITS: usize = 256;
const SCOPED_BYTES: usize = 256 << 20;
const SCOPED_INDEX: usize = 4 << 20;
const SCOPED_PLAN: usize = 256 << 10;
const INPUT_LIST: usize = 256 << 10;
const MAX_MACRO_WORKERS: usize = 8;
const SCOPED_MACRO_WORKERS: usize = 24;
const MAX_MACRO_WORKER_BYTES: usize = 16 << 20;
const MAX_MACRO_WORKERS_TOTAL: usize = 32 << 20;
const SCOPED_MACRO_WORKERS_TOTAL: usize = 64 << 20;
/// Maximum combined byte size of inline proc-macro workers live in a single hosted compilation stage.
pub const LIVE_MACRO_WORKERS_LIMIT: usize = MAX_MACRO_WORKERS_TOTAL;
const MAX_UNIT_INPUT_FILES: usize = 960;
const MAX_UNIT_GENERATED: usize = 32;
const SCOPED_UNIT_GENERATED: usize = 64;
const MAX_UNIT_ARGS: usize = 32;
const SCOPED_UNIT_ARGS: usize = 96;
const MAX_UNIT_SETTINGS: usize = 32;
const SCOPED_UNIT_SETTINGS: usize = 128;
const MAX_MACROS_PER_UNIT: usize = 8;
const MAX_TOTAL_MACROS: usize = 32;
pub const MAX_MACRO_REQUEST_BYTES: usize = 512 * 1024;
pub const MAX_MACRO_REPLY_BYTES: usize = 4000 * 1024;
const PLAN: &str = "plan";
const LOCK: &str = "cranos/Cargo.lock";

/// Verified closure metrics for a frozen build graph across all units and macro stages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClosureReport {
    pub units: usize,
    pub total_source_files: usize,
    pub total_source_bytes: usize,
    pub max_unit_files: usize,
    pub max_unit_source_bytes: usize,
    pub generated_files: usize,
    pub generated_bytes: usize,
    pub distinct_macro_workers: usize,
    pub total_macro_worker_bytes: usize,
    pub peak_live_macro_workers: usize,
    pub peak_live_macro_bytes: usize,
    pub live_macro_budget_bytes: usize,
}

/// Summary of intermediate archive, live macro-worker, and link-prune accounting across stages.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageBudgetSummary {
    pub stages_completed: usize,
    pub sealed_archives: usize,
    pub live_archive_bytes: usize,
    pub peak_archive_bytes: usize,
    pub reclaimed_archive_bytes: usize,
    pub live_macro_bytes: usize,
    pub peak_live_macro_bytes: usize,
    pub reclaimed_macro_bytes: usize,
    pub link_output_bytes: usize,
}

/// Enforces per-stage live proc-macro worker budgets, stage-boundary reclamation,
/// intermediate archive budgets, and final link output caps across a native build.
#[derive(Clone, Copy, Debug)]
pub struct StageBudgetTracker {
    scoped: bool,
    max_live_macro_bytes: usize,
    max_archive_bytes: usize,
    max_link_output_bytes: usize,
    summary: StageBudgetSummary,
}

impl StageBudgetTracker {
    pub const fn new(
        scoped: bool,
        max_live_macro_bytes: usize,
        max_archive_bytes: usize,
        max_link_output_bytes: usize,
    ) -> Self {
        Self {
            scoped,
            max_live_macro_bytes,
            max_archive_bytes,
            max_link_output_bytes,
            summary: StageBudgetSummary {
                stages_completed: 0,
                sealed_archives: 0,
                live_archive_bytes: 0,
                peak_archive_bytes: 0,
                reclaimed_archive_bytes: 0,
                live_macro_bytes: 0,
                peak_live_macro_bytes: 0,
                reclaimed_macro_bytes: 0,
                link_output_bytes: 0,
            },
        }
    }

    /// Checks live macro-worker and archive budgets immediately before launching a unit compiler.
    pub fn begin_stage(&mut self, ws: &Workspace) -> Result<()> {
        let usage = ws.usage();
        if usage.macro_worker_bytes > self.max_live_macro_bytes {
            return Err("live macro workers exceed budget");
        }
        if usage.archive_bytes > self.max_archive_bytes {
            return Err("intermediate archives exceed budget");
        }
        self.summary.live_macro_bytes = usage.macro_worker_bytes;
        self.summary.peak_live_macro_bytes = self
            .summary
            .peak_live_macro_bytes
            .max(usage.macro_worker_bytes);
        self.summary.live_archive_bytes = usage.archive_bytes;
        self.summary.peak_archive_bytes = self.summary.peak_archive_bytes.max(usage.archive_bytes);
        Ok(())
    }

    /// Verifies post-seal macro-worker reclamation (in scoped builds) and archive budget compliance.
    pub fn finish_stage(&mut self, ws_after_seal: &Workspace) -> Result<()> {
        let usage = ws_after_seal.usage();
        if self.scoped && usage.macro_worker_bytes != 0 {
            return Err("macro workers were not reclaimed at stage boundary");
        }
        if usage.macro_worker_bytes > self.max_live_macro_bytes {
            return Err("live macro workers exceed budget");
        }
        if usage.archive_bytes > self.max_archive_bytes {
            return Err("intermediate archives exceed budget");
        }
        let reclaimed_macro = self
            .summary
            .live_macro_bytes
            .saturating_sub(usage.macro_worker_bytes);
        self.summary.reclaimed_macro_bytes = self
            .summary
            .reclaimed_macro_bytes
            .saturating_add(reclaimed_macro);
        self.summary.live_macro_bytes = usage.macro_worker_bytes;
        self.summary.stages_completed += 1;
        self.summary.sealed_archives = usage.archive_files;
        self.summary.live_archive_bytes = usage.archive_bytes;
        self.summary.peak_archive_bytes = self.summary.peak_archive_bytes.max(usage.archive_bytes);
        Ok(())
    }

    /// Records bytes reclaimed by [`Workspace::prune_for_link`] before launching the static linker.
    pub fn record_link_prune(&mut self, ws_after_prune: &Workspace) {
        let usage = ws_after_prune.usage();
        let reclaimed_archives = self
            .summary
            .live_archive_bytes
            .saturating_sub(usage.archive_bytes);
        let reclaimed_macros = self
            .summary
            .live_macro_bytes
            .saturating_sub(usage.macro_worker_bytes);
        self.summary.reclaimed_archive_bytes = self
            .summary
            .reclaimed_archive_bytes
            .saturating_add(reclaimed_archives);
        self.summary.reclaimed_macro_bytes = self
            .summary
            .reclaimed_macro_bytes
            .saturating_add(reclaimed_macros);
        self.summary.live_archive_bytes = usage.archive_bytes;
        self.summary.sealed_archives = usage.archive_files;
        self.summary.live_macro_bytes = usage.macro_worker_bytes;
    }

    /// Enforces the final linked ELF output size budget.
    pub fn check_link_output(&mut self, elf_bytes: usize) -> Result<()> {
        if elf_bytes == 0 || elf_bytes > self.max_link_output_bytes {
            return Err("linked ELF output exceeds budget");
        }
        self.summary.link_output_bytes = elf_bytes;
        Ok(())
    }

    pub const fn summary(&self) -> StageBudgetSummary {
        self.summary
    }
}

pub struct LoadedFrozen {
    pub workspace: Workspace,
    pub plan: Plan,
    pub macro_workers: BTreeMap<String, Vec<u8>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MacroExpansion {
    pub worker: String,
    pub request: String,
    pub output: String,
}

/// Decodes and validates a `CRNMAC1\n<byte_len>\n<body>` proc-macro worker reply.
pub fn decode_macro_reply(stdout: &[u8]) -> Result<&str> {
    let text = core::str::from_utf8(stdout).map_err(|_| "macro reply is not valid UTF-8")?;
    let rest = text
        .strip_prefix("CRNMAC1\n")
        .ok_or("invalid macro reply protocol")?;
    let (len_str, body) = rest.split_once('\n').ok_or("missing macro reply length")?;
    if len_str.is_empty()
        || len_str.len() > 7
        || !len_str.bytes().all(|b| b.is_ascii_digit())
        || (len_str.len() > 1 && len_str.starts_with('0'))
    {
        return Err("invalid macro reply length");
    }
    let len = len_str
        .parse::<usize>()
        .map_err(|_| "invalid macro reply length")?;
    if len > MAX_MACRO_REPLY_BYTES || body.len() != len {
        return Err("macro reply length mismatch or exceeds limit");
    }
    Ok(body)
}

fn is_safe_scoped_path(path: &str, prefix: &str, suffix: &str) -> bool {
    path.starts_with(prefix)
        && path.ends_with(suffix)
        && path.len() > prefix.len() + suffix.len()
        && path.len() <= 128
        && is_valid_rel_path(path)
        && path
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-/".contains(&b))
}

pub struct Volume {
    index: Index,
    offsets: BTreeMap<Id, (usize, usize)>,
    lists: usize,
}

struct Payloads<'a, S> {
    disk: &'a mut S,
    offsets: &'a BTreeMap<Id, (usize, usize)>,
}
impl<S: Source + Send> Objects for Payloads<'_, S> {
    async fn read(&mut self, id: Id, limit: usize) -> Result<Vec<u8>> {
        let &(offset, size) = self.offsets.get(&id).ok_or("missing frozen object")?;
        if size > limit {
            return Err("oversized frozen object");
        }
        let mut data = vec![0; size.next_multiple_of(PAGE)];
        for (i, buf) in data.chunks_mut(CHUNK).enumerate() {
            self.disk.read(offset + i * CHUNK, buf).await?;
        }
        data.truncate(size);
        Ok(data)
    }
}

impl Volume {
    pub async fn open(disk: &mut impl Source, pin: Id) -> Result<Option<Self>> {
        let Some(bytes) = read_index(disk, pin, b"CRANSRC1", SCOPED_INDEX).await? else {
            return Ok(None);
        };
        let index = Index::parse(&bytes).await?;
        let scoped = index.find("inputs/0").is_some();
        let plan_limit = if scoped { SCOPED_PLAN } else { 32768 };
        let source_limit = if scoped { SCOPED_BYTES } else { MAX_BYTES };
        let worker_limit = if scoped {
            SCOPED_MACRO_WORKERS
        } else {
            MAX_MACRO_WORKERS
        };
        let macro_bytes_limit = if scoped {
            SCOPED_MACRO_WORKERS_TOTAL
        } else {
            MAX_MACRO_WORKERS_TOTAL
        };
        if (!scoped && bytes.len() > 128 << 10)
            || index.find(LOCK).is_none_or(|f| f.size == 0)
            || index.find(PLAN).is_none_or(|f| f.size > plan_limit)
        {
            return Err("invalid frozen source selection");
        }
        let mut offset = PAGE + bytes.len().next_multiple_of(PAGE);
        drop(bytes);
        let mut offsets = BTreeMap::new();
        let mut source_bytes = 0usize;
        let mut macro_workers = 0usize;
        let mut macro_bytes = 0usize;
        let mut lists = 0;
        for (n, file) in index.files().iter().enumerate() {
            if n > 0 && n % super::BATCH_FILES == 0 {
                crate::checkpoint().await;
            }
            if let Some(suffix) = file.path.strip_prefix("inputs/") {
                let i = suffix
                    .parse::<usize>()
                    .map_err(|_| "invalid frozen input list")?;
                if !scoped
                    || i >= SCOPED_UNITS
                    || file.path != format!("inputs/{i}")
                    || file.executable()
                    || !(1..=INPUT_LIST).contains(&file.size)
                {
                    return Err("invalid frozen input list");
                }
                lists += 1;
            } else if file.path == PLAN || source_path(&file.path) {
                source_bytes = source_bytes
                    .checked_add(file.size)
                    .ok_or("invalid frozen source selection")?;
                if source_bytes > source_limit {
                    return Err("invalid frozen source selection");
                }
            } else if is_safe_scoped_path(&file.path, "macros/", ".elf") && file.executable() {
                macro_workers += 1;
                if macro_workers > worker_limit
                    || file.size == 0
                    || file.size > MAX_MACRO_WORKER_BYTES
                {
                    return Err("invalid frozen macro worker");
                }
                macro_bytes = macro_bytes
                    .checked_add(file.size)
                    .ok_or("invalid frozen macro worker")?;
                if macro_bytes > macro_bytes_limit {
                    return Err("invalid frozen macro worker");
                }
            } else {
                return Err("unexpected frozen source path");
            }
            match offsets.entry(file.id) {
                alloc::collections::btree_map::Entry::Vacant(e) => {
                    e.insert((offset, file.size));
                    offset += file.size.next_multiple_of(PAGE);
                }
                alloc::collections::btree_map::Entry::Occupied(e) if e.get().1 != file.size => {
                    return Err("conflicting frozen source lengths");
                }
                _ => {}
            }
        }
        if offset != disk.size() {
            return Err("frozen volume length mismatch");
        }
        Ok(Some(Self {
            index,
            offsets,
            lists,
        }))
    }

    pub fn is_scoped(&self) -> bool {
        self.lists != 0
    }

    pub async fn load(
        &self,
        disk: &mut (impl Source + Send),
        compiler: Id,
    ) -> Result<LoadedFrozen> {
        let mut store = Payloads {
            disk,
            offsets: &self.offsets,
        };
        let data = self
            .index
            .find(PLAN)
            .unwrap()
            .load(&mut store, SCOPED_PLAN)
            .await?;
        let plan = Plan::parse(&data, &self.index, compiler, self.is_scoped())?;
        if self.is_scoped() {
            if self.lists != plan.units.len()
                || (0..self.lists).any(|i| self.index.find(&format!("inputs/{i}")).is_none())
            {
                return Err("frozen input lists do not match plan");
            }
            return Ok(LoadedFrozen {
                workspace: Workspace::default(),
                plan,
                macro_workers: BTreeMap::new(),
            });
        }
        let paths: Vec<_> = self
            .index
            .files()
            .iter()
            .map(|f| f.path())
            .filter(|p| *p != PLAN && !p.starts_with("macros/"))
            .collect();
        let workspace = self
            .index
            .grant(&mut store, Workspace::default(), &paths)
            .await?;
        let mut macro_workers = BTreeMap::new();
        for worker_path in plan.referenced_macro_workers() {
            let file = self
                .index
                .find(worker_path)
                .ok_or("missing frozen macro worker")?;
            let elf = file.load(&mut store, MAX_MACRO_WORKER_BYTES).await?;
            macro_workers.insert(String::from(worker_path), elf);
        }
        Ok(LoadedFrozen {
            workspace,
            plan,
            macro_workers,
        })
    }

    /// Returns the combined verified byte size of all inline macro workers live during unit `i`.
    pub fn unit_live_macro_bytes(&self, plan: &Plan, i: usize) -> Result<usize> {
        if i >= plan.units.len() {
            return Err("unknown frozen unit");
        }
        let mut total = 0usize;
        for worker in plan.unit_inline_workers(i) {
            let file = self
                .index
                .find(worker)
                .filter(|f| f.executable())
                .ok_or("missing frozen macro worker")?;
            total = total
                .checked_add(file.size)
                .ok_or("frozen unit macro workers exceed budget")?;
        }
        Ok(total)
    }

    fn collect_unit_generated_paths<'a>(&'a self, unit: &'a Unit, scoped: bool) -> Result<Vec<&'a str>> {
        let mut required = BTreeSet::new();
        if let Some(out_dir) = &unit.out_dir {
            let prefix = format!("{}/", out_dir.trim_start_matches('/'));
            let mut found = 0usize;
            for file in self.index.files() {
                if file.path.starts_with(&prefix) {
                    if file.executable() {
                        return Err("executable file in generated OUT_DIR");
                    }
                    required.insert(file.path.as_str());
                    found += 1;
                }
            }
            if found == 0 {
                return Err("missing generated OUT_DIR input");
            }
        }
        if let Some(isle_dir) = unit.isle_dir() {
            let prefix = format!("{}/", isle_dir.trim_start_matches('/'));
            let mut found = 0usize;
            for file in self.index.files() {
                if file.path.starts_with(&prefix) {
                    if file.executable() {
                        return Err("executable file in generated ISLE_DIR");
                    }
                    required.insert(file.path.as_str());
                    found += 1;
                }
            }
            if scoped && found == 0 {
                return Err("missing generated ISLE_DIR input");
            }
        }
        for (path, expected_id) in &unit.generated {
            let file = self
                .index
                .find(path)
                .ok_or("missing verified generated input")?;
            if file.executable() || file.id != *expected_id {
                return Err("generated input integrity mismatch");
            }
            required.insert(file.path.as_str());
        }
        Ok(required.into_iter().collect())
    }

    async fn parse_unit_input_list<'a>(
        &'a self,
        store: &mut impl Objects,
        plan: &'a Plan,
        i: usize,
        max_files: usize,
    ) -> Result<(Vec<&'a str>, usize, Vec<&'a str>)> {
        let unit = plan.units.get(i).ok_or("unknown frozen unit")?;
        let data = self
            .index
            .find(&format!("inputs/{i}"))
            .ok_or("missing frozen input list")?
            .load(store, INPUT_LIST)
            .await?;
        let list = core::str::from_utf8(&data)
            .ok()
            .and_then(|s| s.strip_suffix('\n'))
            .ok_or("invalid frozen input list")?;
        let mut remaining = MAX_BYTES;
        let mut source_bytes = 0usize;
        let mut paths = Vec::new();
        for (n, raw_path) in list.split('\n').enumerate() {
            if n > 0 && n % super::BATCH_FILES == 0 {
                crate::checkpoint().await;
            }
            if !source_path(raw_path)
                || paths.last().is_some_and(|&prev| prev >= raw_path)
                || paths.len() >= max_files
            {
                return Err("invalid frozen unit input");
            }
            let file = self.index.find(raw_path).ok_or("unknown frozen unit input")?;
            remaining = remaining
                .checked_sub(file.size)
                .ok_or("frozen unit sources too large")?;
            source_bytes += file.size;
            paths.push(file.path.as_str());
        }
        if paths.binary_search(&unit.path.as_str()).is_err() {
            return Err("missing frozen unit entry");
        }
        let generated = self.collect_unit_generated_paths(unit, true)?;
        for gen_path in &generated {
            if paths.binary_search(gen_path).is_err() {
                return Err("missing verified generated input in unit selection");
            }
        }
        Ok((paths, source_bytes, generated))
    }

    /// Pre-flight verifies the complete build closure across all compilation units:
    /// every unit's pinned `inputs/N` list (for `v5`), generated-input presence and on-disk
    /// SHA-256 payloads (`OUT_DIR`, `ISLE_DIR`, and `generated:` entries), and per-stage live
    /// proc-macro worker memory limits before launching any compiler process.
    pub async fn verify_closure(
        &self,
        disk: &mut (impl Source + Send),
        plan: &Plan,
    ) -> Result<ClosureReport> {
        let mut store = Payloads {
            disk,
            offsets: &self.offsets,
        };
        let live_macro_budget_bytes = plan.live_macro_worker_limit();
        let mut total_source_files = 0usize;
        let mut total_source_bytes = 0usize;
        let mut distinct_macro_workers = 0usize;
        let mut total_macro_worker_bytes = 0usize;
        for file in self.index.files() {
            if source_path(&file.path) {
                total_source_files += 1;
                total_source_bytes += file.size;
            } else if file.path.starts_with("macros/") {
                distinct_macro_workers += 1;
                total_macro_worker_bytes += file.size;
            }
        }

        let mut max_unit_files = 0usize;
        let mut max_unit_source_bytes = 0usize;
        let mut peak_live_macro_workers = 0usize;
        let mut peak_live_macro_bytes = 0usize;
        let mut verified_generated = BTreeSet::new();
        let mut generated_bytes = 0usize;

        for (i, unit) in plan.units.iter().enumerate() {
            if i > 0 && i % super::BATCH_FILES == 0 {
                crate::checkpoint().await;
            }
            let live_workers = plan.unit_inline_workers(i);
            let live_macro_bytes = self.unit_live_macro_bytes(plan, i)?;
            if live_macro_bytes > live_macro_budget_bytes {
                return Err("frozen unit macro workers exceed budget");
            }
            peak_live_macro_workers = peak_live_macro_workers.max(live_workers.len());
            peak_live_macro_bytes = peak_live_macro_bytes.max(live_macro_bytes);

            let unit_generated = if self.is_scoped() {
                let (paths, source_bytes, generated) = self
                    .parse_unit_input_list(&mut store, plan, i, MAX_UNIT_INPUT_FILES)
                    .await?;
                max_unit_files = max_unit_files.max(paths.len());
                max_unit_source_bytes = max_unit_source_bytes.max(source_bytes);
                generated
            } else {
                max_unit_files = total_source_files;
                max_unit_source_bytes = total_source_bytes;
                self.collect_unit_generated_paths(unit, false)?
            };

            // Verify actual on-disk payload SHA-256 of every distinct generated input up front.
            for gen_path in unit_generated {
                if verified_generated.insert(gen_path) {
                    let file = self
                        .index
                        .find(gen_path)
                        .ok_or("missing verified generated input")?;
                    let _ = file.load(&mut store, file.size).await?;
                    generated_bytes += file.size;
                }
            }
        }

        Ok(ClosureReport {
            units: plan.units.len(),
            total_source_files,
            total_source_bytes,
            max_unit_files,
            max_unit_source_bytes,
            generated_files: verified_generated.len(),
            generated_bytes,
            distinct_macro_workers,
            total_macro_worker_bytes,
            peak_live_macro_workers,
            peak_live_macro_bytes,
            live_macro_budget_bytes,
        })
    }

    /// Grant exactly one pinned file list and the macro workers needed to
    /// read this unit's dependencies, enforcing generated-input coverage and
    /// per-stage live macro-worker memory budgets. Sealing the output revokes both.
    pub async fn grant_unit(
        &self,
        disk: &mut (impl Source + Send),
        plan: &Plan,
        i: usize,
        mut workspace: Workspace,
    ) -> Result<Workspace> {
        let live_macro_bytes = self.unit_live_macro_bytes(plan, i)?;
        if live_macro_bytes > plan.live_macro_worker_limit() {
            return Err("frozen unit macro workers exceed budget");
        }
        let mut store = Payloads {
            disk,
            offsets: &self.offsets,
        };
        let max_files = workspace.remaining_files().min(MAX_UNIT_INPUT_FILES);
        let (mut paths, _, _) = self
            .parse_unit_input_list(&mut store, plan, i, max_files)
            .await?;
        paths.extend(plan.unit_inline_workers(i));
        workspace
            .scope_inputs(&paths)
            .map_err(|_| "overlapping frozen units")?;
        self.index.grant(&mut store, workspace, &paths).await
    }
}

fn source_path(path: &str) -> bool {
    path.starts_with("cranos/") || path.starts_with("vendor/")
}

/// Deterministic target specification for a frozen native build plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetSpec {
    /// Standard `x86_64-unknown-cranos` (`os = "zkvm"`) target mounted from `CRANBLD1`.
    Hosted,
    /// Compiler-host `x86_64-cranos-none-elf` (`os = "cranos"`) target synthesized by the kernel
    /// strictly for self-hosted sysroot (`core` + `compiler_builtins`) compiler bootstrap plans.
    CompilerHost,
}

const CRANOS_COMPILER_TARGET_JSON: &str = r#"{
  "arch": "x86_64",
  "code-model": "large",
  "cpu": "x86-64",
  "crt-objects-fallback": "false",
  "data-layout": "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128",
  "disable-redzone": false,
  "features": "+sse,+sse2,+fxsr",
  "linker": "rust-lld",
  "linker-flavor": "gnu-lld",
  "llvm-target": "x86_64-unknown-none-elf",
  "max-atomic-width": 64,
  "os": "cranos",
  "panic-strategy": "abort",
  "plt-by-default": false,
  "position-independent-executables": false,
  "relocation-model": "static",
  "singlethread": true,
  "stack-probes": {
    "kind": "inline"
  },
  "target-pointer-width": 64
}
"#;

impl TargetSpec {
    /// Workspace filename for `--target=/<file>`.
    pub const fn spec_filename(self) -> &'static str {
        match self {
            Self::Hosted => "x86_64-unknown-cranos.json",
            Self::CompilerHost => "x86_64-cranos-none-elf.json",
        }
    }

    /// Returns the deterministic built-in JSON target specification when not mounted from `CRANBLD1`.
    pub const fn builtin_json(self) -> Option<&'static str> {
        match self {
            Self::Hosted => None,
            Self::CompilerHost => Some(CRANOS_COMPILER_TARGET_JSON),
        }
    }
}

pub struct Plan {
    pub snapshot: Id,
    target_spec: TargetSpec,
    units: Vec<Unit>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DepKind {
    Public,
    Private,
    NoPrelude,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProcMacroVis {
    Public,
    Private,
}

struct Unit {
    name: String,
    edition: String,
    path: String,
    manifest_dir: String,
    out_dir: Option<String>,
    features: Vec<String>,
    deps: Vec<(DepKind, String, usize)>,
    settings: Settings,
    macros: Vec<MacroExpansion>,
    proc_macros: Vec<(ProcMacroVis, String, String)>,
    generated: Vec<(String, Id)>,
}

impl Unit {
    fn isle_dir(&self) -> Option<&str> {
        self.settings
            .env
            .iter()
            .find(|(k, _)| k == "ISLE_DIR")
            .map(|(_, v)| v.as_str())
    }
}

fn resolve_manifest_dir(path: &str, index: Option<&Index>) -> String {
    let parent = path.rsplit_once('/').map_or("", |(dir, _)| dir);
    if let Some(index) = index {
        let mut cursor = parent;
        while !cursor.is_empty() {
            if index.find(&format!("{cursor}/Cargo.toml")).is_some() {
                return format!("/{cursor}");
            }
            cursor = cursor.rsplit_once('/').map_or("", |(dir, _)| dir);
        }
    }
    if parent.is_empty() {
        String::from("/")
    } else {
        format!("/{parent}")
    }
}

fn resolve_out_dir(manifest_dir: &str, index: &Index) -> Result<Option<String>> {
    let rel = manifest_dir.trim_start_matches('/');
    if rel.is_empty() {
        return Ok(None);
    }
    let prefix = format!("{rel}/out/");
    let mut found = false;
    for file in index.files() {
        if file.path.starts_with(&prefix) {
            if file.executable() {
                return Err("executable file in generated OUT_DIR");
            }
            found = true;
        }
    }
    Ok(found.then(|| format!("/{rel}/out")))
}

/// Only compiler inputs from the pinned plan can reach the invocation.
/// An environment value is always a single value, never an argument string.
#[derive(Default)]
struct Settings {
    flags: Vec<String>,
    env: Vec<(String, String)>,
}

pub struct Invocation {
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    pub output: String,
}

fn is_allowed_env_key(key: &str) -> bool {
    if key.starts_with("CFG_") {
        return (5..=64).contains(&key.len())
            && key
                .bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_');
    }
    matches!(
        key,
        "CARGO_PKG_VERSION"
            | "CARGO_PKG_VERSION_MAJOR"
            | "CARGO_PKG_VERSION_MINOR"
            | "CARGO_PKG_VERSION_PATCH"
            | "CARGO_PKG_VERSION_PRE"
            | "CARGO_PKG_DESCRIPTION"
            | "CARGO_PKG_AUTHORS"
            | "CARGO_PKG_REPOSITORY"
            | "CARGO_PKG_HOMEPAGE"
            | "CARGO_PKG_LICENSE"
            | "CARGO_PKG_LICENSE_FILE"
            | "STD_ENV_ARCH"
            | "RUSTC_INSTALL_BINDIR"
            | "REAL_LIBRARY_PATH_VAR"
            | "ISLE_DIR"
    )
}

fn is_valid_cfg_name(name: &str) -> bool {
    ident(name)
        && name.as_bytes()[0].is_ascii_lowercase()
        && !matches!(name, "test" | "debug_assertions" | "feature" | "proc_macro")
}

fn is_valid_cfg_value(val: &str) -> bool {
    val.len() <= 64
        && val
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_.-+".contains(&b))
}

fn parse_quoted_cfg_value(raw: &str) -> Option<&str> {
    let inner = raw.strip_prefix('"')?.strip_suffix('"')?;
    is_valid_cfg_value(inner).then_some(inner)
}

fn is_std_sysroot_unit(unit: &Unit) -> bool {
    matches!(
        unit.name.as_str(),
        "core"
            | "compiler_builtins"
            | "alloc"
            | "std"
            | "panic_abort"
            | "panic_unwind"
            | "unwind"
            | "std_detect"
            | "proc_macro"
            | "rustc_std_workspace_core"
            | "rustc_std_workspace_alloc"
            | "rustc_std_workspace_std"
    ) || unit.features.iter().any(|f| f == "rustc-dep-of-std")
}

impl Settings {
    fn record(&mut self, field: &str, max_settings: usize) -> Result<()> {
        if self.flags.len() + self.env.len() >= max_settings {
            return Err("too many frozen compiler settings");
        }
        if let Some(pair) = field.strip_prefix("rustc-env=") {
            let (key, value) = pair.split_once('=').ok_or("invalid frozen environment")?;
            // Allow configuration and immutable package/stdlib metadata only.
            // No rustc, loader, or process controls.
            if !is_allowed_env_key(key)
                || value.len() > 256
                || !value.bytes().all(|b| (b' '..=b'~').contains(&b))
                || (key == "ISLE_DIR"
                    && !value
                        .strip_prefix('/')
                        .is_some_and(|rel| is_valid_rel_path(rel) && source_path(rel)))
                || self.env.iter().any(|(k, _)| k == key)
            {
                return Err("invalid or repeated frozen environment key or value");
            }
            self.env.push((key.into(), value.into()));
            return Ok(());
        }
        let flag = if let Some(raw) = field.strip_prefix("rustc-cfg=") {
            if let Some((name, quoted)) = raw.split_once('=') {
                if !is_valid_cfg_name(name) {
                    return Err("invalid frozen cfg name");
                }
                let val = parse_quoted_cfg_value(quoted).ok_or("invalid frozen cfg value")?;
                format!("--cfg={name}=\"{val}\"")
            } else {
                if !is_valid_cfg_name(raw) {
                    return Err("invalid frozen cfg name");
                }
                format!("--cfg={raw}")
            }
        } else if let Some(inner) = field
            .strip_prefix("rustc-check-cfg=cfg(")
            .and_then(|s| s.strip_suffix(')'))
        {
            if let Some((name_raw, rest)) = inner.split_once(',') {
                let name = name_raw.trim();
                if !is_valid_cfg_name(name) {
                    return Err("invalid frozen cfg name");
                }
                let values_inner = rest
                    .trim()
                    .strip_prefix("values(")
                    .and_then(|s| s.strip_suffix(')'))
                    .ok_or("unsupported frozen compiler setting")?;
                let mut normalized = Vec::new();
                for item in values_inner.split(',') {
                    let trimmed = item.trim();
                    if normalized.len() >= 32 {
                        return Err("too many frozen check-cfg values");
                    }
                    if trimmed == "none()" {
                        normalized.push(String::from("none()"));
                    } else if let Some(val) = parse_quoted_cfg_value(trimmed) {
                        normalized.push(format!("\"{val}\""));
                    } else {
                        return Err("invalid frozen cfg value");
                    }
                }
                if normalized.is_empty() {
                    return Err("invalid frozen cfg value");
                }
                format!("--check-cfg=cfg({name}, values({}))", normalized.join(", "))
            } else {
                if !is_valid_cfg_name(inner) {
                    return Err("invalid frozen cfg name");
                }
                format!("--check-cfg=cfg({inner})")
            }
        } else {
            return Err("unsupported frozen compiler setting");
        };
        if self.flags.contains(&flag) {
            return Err("duplicate frozen cfg");
        }
        self.flags.push(flag);
        Ok(())
    }
}

fn ident(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && !s.as_bytes()[0].is_ascii_digit()
        && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

impl Plan {
    fn parse(bytes: &[u8], index: &Index, compiler: Id, scoped: bool) -> Result<Self> {
        let mut rows = core::str::from_utf8(bytes)
            .map_err(|_| "invalid frozen plan encoding")?
            .lines();
        let header: Vec<_> = rows.next().unwrap_or_default().split(' ').collect();
        let [
            version @ ("v1" | "v2" | "v3" | "v4" | "v5"),
            toolchain,
            snapshot,
        ] = header.as_slice()
        else {
            return Err("invalid frozen plan header");
        };
        if scoped != (*version == "v5") {
            return Err("frozen version and input lists disagree");
        }
        let unit_limit = if scoped { SCOPED_UNITS } else { MAX_UNITS };
        let max_unit_args = if scoped {
            SCOPED_UNIT_ARGS
        } else {
            MAX_UNIT_ARGS
        };
        let max_unit_settings = if scoped {
            SCOPED_UNIT_SETTINGS
        } else {
            MAX_UNIT_SETTINGS
        };
        let max_unit_generated = if scoped {
            SCOPED_UNIT_GENERATED
        } else {
            MAX_UNIT_GENERATED
        };
        if digest(toolchain)? != compiler {
            return Err("frozen toolchain mismatch");
        }
        let snapshot = digest(snapshot)?;
        let mut units: Vec<Unit> = Vec::new();
        let mut target_spec: Option<TargetSpec> = None;
        let mut macro_outputs: BTreeSet<String> = BTreeSet::new();
        let mut referenced_workers: BTreeSet<String> = BTreeSet::new();
        let mut total_macros = 0usize;
        for row in rows {
            if *version == "v5"
                && let Some(target_name) = row.strip_prefix("target:")
            {
                if !units.is_empty() || target_spec.is_some() {
                    return Err("invalid or repeated frozen target directive");
                }
                target_spec = Some(match target_name {
                    "x86_64-cranos-none-elf" => TargetSpec::CompilerHost,
                    _ => return Err("unsupported frozen target directive"),
                });
                continue;
            }
            if *version != "v1"
                && let Some(field) = row.strip_prefix("cargo:")
            {
                let unit = units
                    .last_mut()
                    .ok_or("compiler setting before first unit")?;
                unit.settings.record(field, max_unit_settings)?;
                continue;
            }
            if matches!(*version, "v3" | "v4")
                && let Some(rest) = row.strip_prefix("macro:")
            {
                let unit = units
                    .last_mut()
                    .ok_or("macro expansion before first unit")?;
                if unit.macros.len() >= MAX_MACROS_PER_UNIT || total_macros >= MAX_TOTAL_MACROS {
                    return Err("too many frozen macro expansions");
                }
                let fields: Vec<_> = rest.split(' ').collect();
                let [worker, request, output] = fields.as_slice() else {
                    return Err("invalid frozen macro expansion");
                };
                if !is_safe_scoped_path(worker, "macros/", ".elf")
                    || index.find(worker).is_none_or(|f| !f.executable())
                {
                    return Err("invalid frozen macro worker");
                }
                if (!request.starts_with("cranos/") && !request.starts_with("vendor/"))
                    || index
                        .find(request)
                        .is_none_or(|f| f.size == 0 || f.size > MAX_MACRO_REQUEST_BYTES)
                {
                    return Err("invalid frozen macro request");
                }
                let collides = macro_outputs.iter().any(|existing| {
                    existing == *output
                        || existing
                            .strip_prefix(*output)
                            .is_some_and(|rest| rest.starts_with('/'))
                        || output
                            .strip_prefix(existing.as_str())
                            .is_some_and(|rest| rest.starts_with('/'))
                });
                if !is_safe_scoped_path(output, "gen/", ".rs")
                    || index.find(output).is_some()
                    || collides
                {
                    return Err("invalid or duplicate frozen macro output");
                }
                macro_outputs.insert(String::from(*output));
                referenced_workers.insert(String::from(*worker));
                unit.macros.push(MacroExpansion {
                    worker: (*worker).into(),
                    request: (*request).into(),
                    output: (*output).into(),
                });
                total_macros += 1;
                continue;
            }
            if matches!(*version, "v4" | "v5")
                && let Some(rest) = row.strip_prefix("generated:")
            {
                let unit = units
                    .last_mut()
                    .ok_or("generated input before first unit")?;
                if unit.generated.len() >= max_unit_generated {
                    return Err("too many frozen generated inputs");
                }
                let fields: Vec<_> = rest.split(' ').collect();
                let [gen_path, expected_hex] = fields.as_slice() else {
                    return Err("invalid frozen generated input");
                };
                if !source_path(gen_path)
                    || !is_valid_rel_path(gen_path)
                    || expected_hex.bytes().any(|b| b.is_ascii_uppercase())
                    || unit.generated.iter().any(|(p, _)| p == gen_path)
                {
                    return Err("invalid or duplicate frozen generated input");
                }
                let expected_id = digest(expected_hex)?;
                let file = index
                    .find(gen_path)
                    .ok_or("missing verified generated input")?;
                if file.executable() || file.id != expected_id {
                    return Err("generated input integrity mismatch");
                }
                unit.generated.push(((*gen_path).into(), expected_id));
                continue;
            }
            if matches!(*version, "v4" | "v5")
                && let Some(rest) = row.strip_prefix("proc-macro:")
            {
                let unit = units
                    .last_mut()
                    .ok_or("proc-macro dependency before first unit")?;
                if unit.proc_macros.len() >= MAX_MACROS_PER_UNIT
                    || unit.features.len() + unit.deps.len() + unit.proc_macros.len()
                        >= max_unit_args
                {
                    return Err("too many frozen proc-macro dependencies");
                }
                let fields: Vec<_> = rest.split(' ').collect();
                let [spec, worker] = fields.as_slice() else {
                    return Err("invalid frozen proc-macro dependency");
                };
                let (vis, alias) = if let Some(rest) = spec.strip_prefix("priv:") {
                    (ProcMacroVis::Private, rest)
                } else {
                    (ProcMacroVis::Public, *spec)
                };
                if !ident(alias)
                    || alias == "cranos_hosted"
                    || unit.deps.iter().any(|(_, a, _)| a == alias)
                    || unit.proc_macros.iter().any(|(_, a, _)| a == alias)
                {
                    return Err("invalid or duplicate frozen proc-macro alias");
                }
                if !is_safe_scoped_path(worker, "macros/", ".elf")
                    || index.find(worker).is_none_or(|f| !f.executable())
                {
                    return Err("invalid frozen macro worker");
                }
                referenced_workers.insert(String::from(*worker));
                unit.proc_macros
                    .push((vis, alias.into(), (*worker).into()));
                continue;
            }
            let mut parts = row.split(' ');
            let name = parts.next().unwrap_or_default();
            let edition = parts.next().unwrap_or_default();
            let path = parts.next().unwrap_or_default();
            if units.len() >= unit_limit
                || !ident(name)
                || !matches!(edition, "2015" | "2018" | "2021" | "2024")
                || !path.ends_with(".rs")
                || index.find(path).is_none()
            {
                return Err("invalid frozen crate");
            }
            let mut features = Vec::new();
            let mut deps = Vec::new();
            let mut aliases = BTreeSet::new();
            for field in parts {
                if let Some(f) = field.strip_prefix('+') {
                    if f.is_empty()
                        || f.len() > 64
                        || !f
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b"_-+.".contains(&b))
                        || features.iter().any(|s| s == f)
                    {
                        return Err("invalid frozen feature");
                    }
                    features.push(String::from(f));
                } else {
                    let (spec, dep) = field.split_once('=').ok_or("invalid frozen dependency")?;
                    let (kind, alias) = if let Some(rest) = spec.strip_prefix("priv:") {
                        (DepKind::Private, rest)
                    } else if let Some(rest) = spec.strip_prefix("noprelude:") {
                        (DepKind::NoPrelude, rest)
                    } else {
                        (DepKind::Public, spec)
                    };
                    let dep = dep
                        .parse::<usize>()
                        .map_err(|_| "invalid frozen dependency index")?;
                    if !ident(alias)
                        || !aliases.insert(alias)
                        || dep >= units.len()
                        || (alias == "cranos_hosted" && units[dep].name != "cranos_hosted")
                    {
                        return Err("invalid frozen dependency edge");
                    }
                    deps.push((kind, String::from(alias), dep));
                }
                if features.len() + deps.len() > max_unit_args {
                    return Err("too many frozen compiler arguments");
                }
            }
            let manifest_dir = resolve_manifest_dir(path, Some(index));
            let out_dir = resolve_out_dir(&manifest_dir, index)?;
            units.push(Unit {
                name: name.into(),
                edition: edition.into(),
                path: path.into(),
                manifest_dir,
                out_dir,
                features,
                deps,
                settings: Settings::default(),
                macros: Vec::new(),
                proc_macros: Vec::new(),
                generated: Vec::new(),
            });
        }
        for unit in &units {
            if let Some(isle_dir) = unit.isle_dir() {
                let prefix = format!("{}/", isle_dir.trim_start_matches('/'));
                if index
                    .files()
                    .iter()
                    .any(|f| f.path.starts_with(&prefix) && f.executable())
                {
                    return Err("executable file in generated ISLE_DIR");
                }
            }
        }
        // Every macro worker in the volume must be reachable from the plan.
        for file in index.files() {
            if file.path.starts_with("macros/") && !referenced_workers.contains(&file.path) {
                return Err("unreferenced frozen macro worker");
            }
        }
        let mut used = vec![false; units.len()];
        *used.last_mut().ok_or("empty frozen plan")? = true;
        for (i, unit) in units.iter().enumerate().rev() {
            if !used[i] {
                return Err("unreachable frozen crate");
            }
            for &(_, _, dep) in &unit.deps {
                used[dep] = true;
            }
        }
        let last = units.len() - 1;
        let mut core_idx: Option<usize> = None;
        let mut builtins_idx: Option<usize> = None;
        let mut std_idx: Option<usize> = None;
        let mut hosted_idx: Option<usize> = None;
        for (i, unit) in units.iter().enumerate() {
            match unit.name.as_str() {
                "core" => {
                    if i == last || core_idx.replace(i).is_some() || !unit.deps.is_empty() {
                        return Err("invalid self-hosted core unit");
                    }
                }
                "compiler_builtins" => {
                    if i == last || builtins_idx.replace(i).is_some() {
                        return Err("invalid self-hosted compiler_builtins unit");
                    }
                }
                "std" => {
                    if i == last || std_idx.replace(i).is_some() {
                        return Err("invalid self-hosted std unit");
                    }
                }
                "cranos_hosted" => {
                    if i == last || hosted_idx.replace(i).is_some() {
                        return Err("invalid self-hosted cranos_hosted unit");
                    }
                }
                _ => {}
            }
        }
        match (core_idx, builtins_idx) {
            (None, None) => {
                if std_idx.is_some() {
                    return Err("incomplete self-hosted sysroot");
                }
            }
            (Some(c), Some(b)) => {
                if !units[b]
                    .deps
                    .iter()
                    .any(|(_, a, d)| a == "core" && *d == c)
                {
                    return Err("self-hosted compiler_builtins must depend on core");
                }
            }
            _ => return Err("incomplete self-hosted sysroot"),
        }
        let target_spec = target_spec.unwrap_or(TargetSpec::Hosted);
        if target_spec == TargetSpec::CompilerHost && core_idx.is_none() {
            return Err("compiler target requires self-hosted sysroot");
        }
        Ok(Self {
            snapshot,
            target_spec,
            units,
        })
    }

    /// Returns the validated target specification for this build plan.
    pub const fn target_spec(&self) -> TargetSpec {
        self.target_spec
    }

    /// Returns the per-stage live combined proc-macro worker byte ceiling for this plan.
    /// Standard hosted builds enforce the strict 32 MiB combined worker limit at every stage;
    /// self-hosted compiler-host bootstrap plans permit up to 64 MiB.
    pub const fn live_macro_worker_limit(&self) -> usize {
        match self.target_spec {
            TargetSpec::Hosted => LIVE_MACRO_WORKERS_LIMIT,
            TargetSpec::CompilerHost => SCOPED_MACRO_WORKERS_TOTAL,
        }
    }

    /// Returns the total number of compilation units in dependency order.
    pub fn unit_count(&self) -> usize {
        self.units.len()
    }

    /// Returns `(core_rlib, compiler_builtins_rlib)` workspace paths when the plan
    /// compiles its own `core` and `compiler_builtins` from source instead of mounting
    /// prebuilt target libraries from `CRANBLD1`.
    pub fn self_hosted_core_archives(&self) -> Option<(String, String)> {
        let last = self.units.len().checked_sub(1)?;
        let core = self.units[..last].iter().position(|u| u.name == "core")?;
        let builtins = self.units[..last]
            .iter()
            .position(|u| u.name == "compiler_builtins")?;
        Some((self.archive(core), self.archive(builtins)))
    }

    /// Returns `true` when the plan compiles `cranos_hosted` from source instead of
    /// linking against `CRANBLD1`'s prebuilt `libcranos_hosted` archive.
    pub fn has_self_hosted_runtime(&self) -> bool {
        let Some(last) = self.units.len().checked_sub(1) else {
            return false;
        };
        self.units[..last].iter().any(|u| u.name == "cranos_hosted")
    }

    fn archive(&self, i: usize) -> String {
        format!("tmp/lib{}-{i}.rlib", self.units[i].name)
    }

    pub fn macro_count(&self) -> usize {
        self.units.iter().map(|u| u.macros.len()).sum()
    }

    pub fn macro_expansions(&self) -> impl Iterator<Item = (usize, &MacroExpansion)> {
        self.units
            .iter()
            .enumerate()
            .flat_map(|(i, u)| u.macros.iter().map(move |m| (i, m)))
    }

    pub fn referenced_macro_workers(&self) -> BTreeSet<&str> {
        self.units
            .iter()
            .flat_map(|u| {
                u.macros
                    .iter()
                    .map(|m| m.worker.as_str())
                    .chain(u.proc_macros.iter().map(|(_, _, w)| w.as_str()))
            })
            .collect()
    }

    pub fn inline_macro_workers(&self) -> BTreeSet<&str> {
        self.units
            .iter()
            .flat_map(|u| u.proc_macros.iter().map(|(_, _, w)| w.as_str()))
            .collect()
    }

    /// Returns the exact set of inline macro workers live when compiling unit `i`:
    /// all proc-macros declared directly on unit `i` plus any public (re-exported)
    /// proc-macros declared on its transitive dependencies. Private (`priv:`) proc-macros
    /// on earlier dependencies are reclaimed at their stage boundary and excluded here.
    pub fn unit_inline_workers(&self, i: usize) -> BTreeSet<&str> {
        let Some(_) = self.units.get(i) else {
            return BTreeSet::new();
        };
        let mut stack = vec![i];
        let mut workers = BTreeSet::new();
        let mut seen = vec![false; self.units.len()];
        while let Some(idx) = stack.pop() {
            if seen[idx] {
                continue;
            }
            seen[idx] = true;
            let unit = &self.units[idx];
            for (vis, _, worker) in &unit.proc_macros {
                if idx == i || *vis == ProcMacroVis::Public {
                    workers.insert(worker.as_str());
                }
            }
            for &(_, _, dep) in &unit.deps {
                stack.push(dep);
            }
        }
        workers
    }

    /// The ordinary single-file compiler also uses the same invocation builder.
    pub fn single(path: &str) -> Self {
        Self {
            snapshot: [0; 32],
            target_spec: TargetSpec::Hosted,
            units: vec![Unit {
                name: "app".into(),
                edition: "2024".into(),
                path: path.into(),
                manifest_dir: resolve_manifest_dir(path, None),
                out_dir: None,
                features: Vec::new(),
                deps: Vec::new(),
                settings: Settings::default(),
                macros: Vec::new(),
                proc_macros: Vec::new(),
                generated: Vec::new(),
            }],
        }
    }

    pub fn invocations(&self, layout: NativeLayout) -> impl ExactSizeIterator<Item = Invocation> {
        (0..self.units.len()).map(move |i| self.invocation(i, layout))
    }

    pub fn output(layout: NativeLayout) -> &'static str {
        match layout {
            NativeLayout::Sandbox => "tmp/libapp.rlib",
            NativeLayout::Standalone | NativeLayout::Kernel => "tmp/libapp.a",
        }
    }

    fn invocation(&self, i: usize, layout: NativeLayout) -> Invocation {
        let root = i + 1 == self.units.len();
        let unit = &self.units[i];
        let output = if !root {
            self.archive(i)
        } else {
            Self::output(layout).into()
        };
        let mut args = vec![
            "/bin/rustc".into(),
            format!("--edition={}", unit.edition),
            if root && layout != NativeLayout::Sandbox {
                "--crate-type=staticlib".into()
            } else {
                "--crate-type=rlib".into()
            },
            format!("--crate-name={}", unit.name),
            format!("--target=/{}", self.target_spec.spec_filename()),
            "-Zunstable-options".into(),
            "-Cpanic=abort".into(),
            "-Copt-level=2".into(),
            "--sysroot=/".into(),
        ];
        if layout == NativeLayout::Kernel {
            args.push("-Cno-redzone=yes".into());
        }
        let std_sysroot_unit =
            self.self_hosted_core_archives().is_some() && is_std_sysroot_unit(unit);
        if self.self_hosted_core_archives().is_none() {
            args.push("-Lall=/lib/rustlib/x86_64-unknown-cranos/lib".into());
        } else if std_sysroot_unit {
            args.push("-Zforce-unstable-if-unmarked".into());
            args.push("--cap-lints=allow".into());
        }
        if unit.path.starts_with("vendor/") && !std_sysroot_unit {
            args.push("--cap-lints=allow".into());
        }
        if !root {
            args.push(format!("-Cmetadata=unit{i}"));
        }
        if root
            && layout == NativeLayout::Standalone
            && self.self_hosted_core_archives().is_none()
            && !self.has_self_hosted_runtime()
        {
            args.push("--extern=cranos_hosted".into());
        }
        if !unit.deps.is_empty() {
            args.push("-Ldependency=/tmp".into());
        }
        if !self.unit_inline_workers(i).is_empty() {
            args.push("-Ldependency=/macros".into());
        }
        for (kind, alias, dep) in &unit.deps {
            let prefix = match kind {
                DepKind::Public => "",
                DepKind::Private => "priv:",
                DepKind::NoPrelude => "noprelude:",
            };
            args.push(format!("--extern={prefix}{alias}=/{}", self.archive(*dep)));
        }
        for (_, alias, worker) in &unit.proc_macros {
            args.push(format!("--extern={alias}=/{worker}"));
        }
        for feature in &unit.features {
            args.push(format!("--cfg=feature=\"{feature}\""));
        }
        args.extend(unit.settings.flags.iter().cloned());
        args.extend(["-o".into(), format!("/{output}"), format!("/{}", unit.path)]);
        let mut env = Vec::with_capacity(unit.settings.env.len() + 3);
        env.push((
            String::from("CARGO_MANIFEST_DIR"),
            unit.manifest_dir.clone(),
        ));
        env.push((String::from("CARGO_PKG_NAME"), unit.name.clone()));
        if let Some(out_dir) = &unit.out_dir {
            env.push((String::from("OUT_DIR"), out_dir.clone()));
        }
        env.extend(unit.settings.env.iter().cloned());
        Invocation { args, output, env }
    }
}
