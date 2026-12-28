//! A frozen build is a small projection of a source snapshot. The pinned
//! index covers the plan and every byte the compiler can read from it.
use super::{File, GrantScratch, Index, Objects, Result};
use crate::{
    builder::NativeLayout,
    openai_sse::push_u64_dec,
    toolchain::{CHUNK, Id, PAGE, Source, digest, read_index},
    worker::{Workspace, is_valid_rel_path},
};
use alloc::{
    collections::{BTreeMap, BTreeSet},
    string::String,
    vec,
    vec::Vec,
};
use sha2::{Digest, Sha256};

const MAX_UNITS: usize = 32;
const MAX_BYTES: usize = 16 << 20;
const SCOPED_UNITS: usize = 256;
/// Maximum verified source bytes granted to a single compilation unit in a `v5` scoped plan.
pub const SCOPED_UNIT_BYTES: usize = 32 << 20;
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
const SCOPED_UNIT_SETTINGS: usize = 192;
const MAX_MACROS_PER_UNIT: usize = 8;
const MAX_TOTAL_MACROS: usize = 32;
pub const MAX_MACRO_REQUEST_BYTES: usize = 512 * 1024;
pub const MAX_MACRO_REPLY_BYTES: usize = 4000 * 1024;
/// Maximum byte size of one isolated Ring-3 build-script ELF stored in a `v5` volume.
pub const MAX_BUILD_SCRIPT_BYTES: usize = 16 << 20;
/// Maximum number of distinct isolated build-script ELFs stored in a `v5` volume.
pub const SCOPED_BUILD_SCRIPTS: usize = 32;
/// Maximum combined byte size of isolated build-script ELFs stored in a `v5` volume.
pub const SCOPED_BUILD_SCRIPTS_TOTAL: usize = 64 << 20;
/// Maximum stdout bytes accepted from one isolated Ring-3 build script.
pub const MAX_BUILD_SCRIPT_STDOUT: usize = 32 * 1024;
/// Maximum combined bytes harvested from one build script's `/out` directory.
pub const MAX_BUILD_SCRIPT_OUT_BYTES: usize = 16 << 20;
const PLAN: &str = "plan";
const LOCK: &str = "cranos/Cargo.lock";

/// Isolated Ring-3 build-script source or pre-built ELF attached to a `v5` compilation unit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BuildScriptKind {
    /// Pre-verified Ring-3 build-script ELF stored under `scripts/*.elf` in the `CRANSRC1` volume.
    Elf(String),
    /// Rust source (`build.rs`) inside the unit's scoped inputs to be compiled and run natively.
    Source { edition: String, path: String },
}

/// Verified build-script execution specification attached to a `v5` compilation unit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuildScriptSpec {
    pub kind: BuildScriptKind,
    pub expected_stdout_sha256: Option<Id>,
}

/// Validated `rustc` flags and environment variables emitted by an isolated Ring-3 build script.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BuildScriptDelta {
    pub flags: Vec<String>,
    pub env: Vec<(String, String)>,
    pub directives_applied: usize,
}

/// Metadata for one read-only file harvested from an isolated build script's `/out` directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HarvestedOutput {
    pub path: String,
    pub sha256: Id,
    pub bytes: usize,
}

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
    pub build_scripts: usize,
    pub build_script_elf_bytes: usize,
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

/// Reusable scratch storage for [`Volume::verify_closure_with_scratch`] and
/// [`Volume::grant_unit_with_scratch`].
#[derive(Clone, Debug, Default)]
pub struct FrozenScratch {
    path_indices: Vec<usize>,
    gen_indices: Vec<usize>,
    seen_gen_words: Vec<u64>,
    seen_gen_touched: Vec<usize>,
    grant_scratch: GrantScratch,
}

impl FrozenScratch {
    /// Creates empty reusable frozen closure/grant scratch buffers.
    pub const fn new() -> Self {
        Self {
            path_indices: Vec::new(),
            gen_indices: Vec::new(),
            seen_gen_words: Vec::new(),
            seen_gen_touched: Vec::new(),
            grant_scratch: GrantScratch::new(),
        }
    }

    fn reset_seen_gen(&mut self, file_count: usize) {
        for &w in &self.seen_gen_touched {
            if let Some(slot) = self.seen_gen_words.get_mut(w) {
                *slot = 0;
            }
        }
        self.seen_gen_touched.clear();
        let words = file_count.div_ceil(64);
        if self.seen_gen_words.len() < words {
            self.seen_gen_words.resize(words, 0);
        }
    }

    #[inline]
    fn mark_seen_gen(&mut self, file_idx: usize) -> bool {
        let word = file_idx >> 6;
        let bit = 1u64 << (file_idx & 63);
        let cur = self.seen_gen_words[word];
        if (cur & bit) != 0 {
            return false;
        }
        if cur == 0 {
            self.seen_gen_touched.push(word);
        }
        self.seen_gen_words[word] = cur | bit;
        true
    }
}

#[inline]
fn format_inputs_key(i: usize, buf: &mut [u8; 32]) -> &str {
    const PREFIX: &[u8] = b"inputs/";
    buf[..PREFIX.len()].copy_from_slice(PREFIX);
    if i == 0 {
        buf[PREFIX.len()] = b'0';
        return core::str::from_utf8(&buf[..PREFIX.len() + 1]).unwrap_or("");
    }
    let mut tmp = [0u8; 20];
    let mut len = 0usize;
    let mut n = i;
    while n > 0 {
        tmp[len] = b'0' + (n % 10) as u8;
        len += 1;
        n /= 10;
    }
    for k in 0..len {
        buf[PREFIX.len() + k] = tmp[len - 1 - k];
    }
    core::str::from_utf8(&buf[..PREFIX.len() + len]).unwrap_or("")
}

#[inline]
fn is_canonical_decimal(s: &str) -> bool {
    s == "0" || (!s.is_empty() && !s.starts_with('0') && s.bytes().all(|b| b.is_ascii_digit()))
}

#[inline]
fn split2_space(s: &str) -> Option<(&str, &str)> {
    let (a, b) = s.split_once(' ')?;
    if b.contains(' ') { None } else { Some((a, b)) }
}

#[inline]
fn split3_space(s: &str) -> Option<(&str, &str, &str)> {
    let (a, rest) = s.split_once(' ')?;
    let (b, c) = split2_space(rest)?;
    Some((a, b, c))
}

#[inline]
fn push_prefixed_slash(left: &str, right: &str) -> String {
    let mut out = String::with_capacity(1 + left.len() + right.len());
    out.push('/');
    out.push_str(left);
    out.push_str(right);
    out
}

fn collect_dir_non_exec(
    index: &Index,
    rel_dir: &str,
    exec_err: &'static str,
    out: &mut Vec<usize>,
) -> Result<usize> {
    let files = index.dir_files_joined(rel_dir, "/");
    if files.is_empty() {
        return Ok(0);
    }
    let Some(base_idx) = index.find_index(files[0].path()) else {
        return Ok(0);
    };
    for (offset, file) in files.iter().enumerate() {
        if file.executable() {
            return Err(exec_err);
        }
        out.push(base_idx + offset);
    }
    Ok(files.len())
}

pub struct Volume {
    index: Index,
    offsets: Vec<(Id, usize, usize)>,
    lists: usize,
}

struct Payloads<'a, S> {
    disk: &'a mut S,
    offsets: &'a [(Id, usize, usize)],
}
impl<S: Source + Send> Objects for Payloads<'_, S> {
    async fn read(&mut self, id: Id, limit: usize) -> Result<Vec<u8>> {
        let pos = self
            .offsets
            .binary_search_by_key(&id, |&(k, _, _)| k)
            .map_err(|_| "missing frozen object")?;
        let (_, offset, size) = self.offsets[pos];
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
        let mut offsets: Vec<(Id, usize, usize)> = Vec::with_capacity(index.files().len());
        let mut source_bytes = 0usize;
        let mut macro_workers = 0usize;
        let mut macro_bytes = 0usize;
        let mut build_scripts = 0usize;
        let mut build_script_bytes = 0usize;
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
                    || !is_canonical_decimal(suffix)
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
            } else if scoped
                && is_safe_scoped_path(&file.path, "scripts/", ".elf")
                && file.executable()
            {
                build_scripts += 1;
                if build_scripts > SCOPED_BUILD_SCRIPTS
                    || file.size == 0
                    || file.size > MAX_BUILD_SCRIPT_BYTES
                {
                    return Err("invalid frozen build script");
                }
                build_script_bytes = build_script_bytes
                    .checked_add(file.size)
                    .ok_or("invalid frozen build script")?;
                if build_script_bytes > SCOPED_BUILD_SCRIPTS_TOTAL {
                    return Err("invalid frozen build script");
                }
            } else {
                return Err("unexpected frozen source path");
            }
            // Temporarily stash encounter order `n` in slot `.1`; replaced with byte offset below.
            offsets.push((file.id, n, file.size));
        }
        // Group identical IDs preserving first encounter index, reject size conflicts, and dedup.
        offsets.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut unique_len = 0usize;
        for i in 0..offsets.len() {
            let cur = offsets[i];
            if unique_len > 0 && offsets[unique_len - 1].0 == cur.0 {
                if offsets[unique_len - 1].2 != cur.2 {
                    return Err("conflicting frozen source lengths");
                }
                continue;
            }
            offsets[unique_len] = cur;
            unique_len += 1;
        }
        offsets.truncate(unique_len);
        // Assign page-aligned payload offsets in exact first-encounter file order.
        offsets.sort_unstable_by_key(|entry| entry.1);
        for entry in &mut offsets {
            entry.1 = offset;
            offset += entry.2.next_multiple_of(PAGE);
        }
        if offset != disk.size() {
            return Err("frozen volume length mismatch");
        }
        offsets.sort_unstable_by_key(|a| a.0);
        Ok(Some(Self {
            index,
            offsets,
            lists,
        }))
    }

    pub fn is_scoped(&self) -> bool {
        self.lists != 0
    }

    /// Returns the verified read-only source index for this frozen volume.
    pub fn index(&self) -> &Index {
        &self.index
    }

    /// Loads and SHA-256-verifies one isolated Ring-3 build-script executable (`scripts/*.elf`).
    pub async fn load_build_script(
        &self,
        disk: &mut (impl Source + Send),
        path: &str,
    ) -> Result<Vec<u8>> {
        if !is_safe_scoped_path(path, "scripts/", ".elf") {
            return Err("invalid frozen build script");
        }
        let file = self
            .index
            .find(path)
            .filter(|f| f.executable())
            .ok_or("missing frozen build script")?;
        let mut store = Payloads {
            disk,
            offsets: &self.offsets,
        };
        file.load(&mut store, MAX_BUILD_SCRIPT_BYTES).await
    }

    /// Loads and SHA-256-verifies one isolated Ring-3 proc-macro worker (`macros/*.elf`).
    pub async fn load_macro_worker(
        &self,
        disk: &mut (impl Source + Send),
        path: &str,
    ) -> Result<Vec<u8>> {
        if !is_safe_scoped_path(path, "macros/", ".elf") {
            return Err("invalid frozen macro worker");
        }
        let file = self
            .index
            .find(path)
            .filter(|f| f.executable())
            .ok_or("missing frozen macro worker")?;
        let mut store = Payloads {
            disk,
            offsets: &self.offsets,
        };
        file.load(&mut store, MAX_MACRO_WORKER_BYTES).await
    }

    /// Builds an isolated read-only workspace containing only unit `i`'s pinned `inputs/i`
    /// package files for executing its sandboxed Ring-3 build script (no sibling crates,
    /// no macro workers, no compiler sysroot, and no ambient files).
    pub async fn grant_build_script_workspace(
        &self,
        disk: &mut (impl Source + Send),
        plan: &Plan,
        i: usize,
    ) -> Result<Workspace> {
        if !self.is_scoped() {
            return Err("sandboxed build scripts require scoped v5 volume");
        }
        let mut scratch = FrozenScratch::new();
        let mut store = Payloads {
            disk,
            offsets: &self.offsets,
        };
        let mut ws = Workspace::default();
        ws.raise_limits(
            MAX_UNIT_INPUT_FILES + SCOPED_UNIT_GENERATED + 64,
            SCOPED_UNIT_BYTES + MAX_BUILD_SCRIPT_OUT_BYTES,
        );
        let max_files = ws.remaining_files().min(MAX_UNIT_INPUT_FILES);
        let _ = self
            .parse_unit_input_list_into(&mut store, plan, i, max_files, &mut scratch)
            .await?;
        let mut ws = self
            .index
            .grant_indices_with_scratch(
                &mut store,
                ws,
                &scratch.path_indices,
                &mut scratch.grant_scratch,
            )
            .await?;
        let _ = ws.mkdir("out");
        Ok(ws)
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
            let mut key_buf = [0u8; 32];
            if self.lists != plan.units.len()
                || (0..self.lists).any(|i| {
                    self.index
                        .find(format_inputs_key(i, &mut key_buf))
                        .is_none()
                })
            {
                return Err("frozen input lists do not match plan");
            }
            return Ok(LoadedFrozen {
                workspace: Workspace::default(),
                plan,
                macro_workers: BTreeMap::new(),
            });
        }
        let mut paths = Vec::with_capacity(self.index.files().len());
        for f in self.index.files() {
            let p = f.path();
            if p != PLAN && !p.starts_with("macros/") {
                paths.push(p);
            }
        }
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
        plan.visit_inline_workers(i, |worker| {
            let file = self
                .index
                .find(worker)
                .filter(|f| f.executable())
                .ok_or("missing frozen macro worker")?;
            total = total
                .checked_add(file.size)
                .ok_or("frozen unit macro workers exceed budget")?;
            Ok(())
        })?;
        Ok(total)
    }

    fn collect_unit_generated_indices_into(
        &self,
        unit: &Unit,
        scoped: bool,
        out: &mut Vec<usize>,
    ) -> Result<()> {
        out.clear();
        if let Some(out_dir) = &unit.out_dir
            && collect_dir_non_exec(
                &self.index,
                out_dir.trim_start_matches('/'),
                "executable file in generated OUT_DIR",
                out,
            )? == 0
        {
            return Err("missing generated OUT_DIR input");
        }
        if let Some(isle_dir) = unit.isle_dir() {
            let found = collect_dir_non_exec(
                &self.index,
                isle_dir.trim_start_matches('/'),
                "executable file in generated ISLE_DIR",
                out,
            )?;
            if scoped && found == 0 {
                return Err("missing generated ISLE_DIR input");
            }
        }
        for (path, expected_id) in &unit.generated {
            let idx = self
                .index
                .find_index(path)
                .ok_or("missing verified generated input")?;
            let file = &self.index.files()[idx];
            if file.executable() || file.id() != *expected_id {
                return Err("generated input integrity mismatch");
            }
            out.push(idx);
        }
        if out.len() > 1 {
            out.sort_unstable();
            out.dedup();
        }
        Ok(())
    }

    async fn parse_unit_input_list_into(
        &self,
        store: &mut impl Objects,
        plan: &Plan,
        i: usize,
        max_files: usize,
        scratch: &mut FrozenScratch,
    ) -> Result<usize> {
        let unit = plan.units.get(i).ok_or("unknown frozen unit")?;
        let mut key_buf = [0u8; 32];
        let data = self
            .index
            .find(format_inputs_key(i, &mut key_buf))
            .ok_or("missing frozen input list")?
            .load(store, INPUT_LIST)
            .await?;
        let list = core::str::from_utf8(&data)
            .ok()
            .and_then(|s| s.strip_suffix('\n'))
            .ok_or("invalid frozen input list")?;
        let mut remaining = SCOPED_UNIT_BYTES;
        let mut source_bytes = 0usize;
        scratch.path_indices.clear();
        for (n, raw_path) in list.split('\n').enumerate() {
            if n > 0 && n % super::BATCH_FILES == 0 {
                crate::checkpoint().await;
            }
            if !source_path(raw_path)
                || scratch
                    .path_indices
                    .last()
                    .is_some_and(|&prev| self.index.files()[prev].path() >= raw_path)
                || scratch.path_indices.len() >= max_files
            {
                return Err("invalid frozen unit input");
            }
            let file_idx = self
                .index
                .find_index(raw_path)
                .ok_or("unknown frozen unit input")?;
            let file_size = self.index.files()[file_idx].size();
            remaining = remaining
                .checked_sub(file_size)
                .ok_or("frozen unit sources too large")?;
            source_bytes += file_size;
            scratch.path_indices.push(file_idx);
        }
        let unit_entry_idx = self
            .index
            .find_index(unit.path.as_str())
            .ok_or("missing frozen unit entry")?;
        if scratch.path_indices.binary_search(&unit_entry_idx).is_err() {
            return Err("missing frozen unit entry");
        }
        if let Some(BuildScriptSpec {
            kind: BuildScriptKind::Source { path: bs_path, .. },
            ..
        }) = &unit.build_script
        {
            let bs_idx = self
                .index
                .find_index(bs_path.as_str())
                .ok_or("missing frozen build script source")?;
            if scratch.path_indices.binary_search(&bs_idx).is_err() {
                return Err("missing frozen build script source in unit selection");
            }
        }
        self.collect_unit_generated_indices_into(unit, true, &mut scratch.gen_indices)?;
        for &gen_idx in &scratch.gen_indices {
            if scratch.path_indices.binary_search(&gen_idx).is_err() {
                return Err("missing verified generated input in unit selection");
            }
        }
        Ok(source_bytes)
    }

    /// Pre-flight verifies the complete build closure across all compilation units using
    /// caller-reusable `scratch` storage across all units.
    pub async fn verify_closure_with_scratch(
        &self,
        disk: &mut (impl Source + Send),
        plan: &Plan,
        scratch: &mut FrozenScratch,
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
        let mut build_script_elf_bytes = 0usize;
        for file in self.index.files() {
            let p = file.path();
            if source_path(p) {
                total_source_files += 1;
                total_source_bytes += file.size();
            } else if p.starts_with("macros/") {
                distinct_macro_workers += 1;
                total_macro_worker_bytes += file.size();
            } else if p.starts_with("scripts/") {
                build_script_elf_bytes += file.size();
                // Verify on-disk SHA-256 payload of every build-script ELF up front.
                let _ = file.load(&mut store, MAX_BUILD_SCRIPT_BYTES).await?;
            }
        }
        let build_scripts = plan
            .units
            .iter()
            .filter(|u| u.build_script.is_some())
            .count();

        scratch.reset_seen_gen(self.index.files().len());
        let mut max_unit_files = 0usize;
        let mut max_unit_source_bytes = 0usize;
        let mut peak_live_macro_workers = 0usize;
        let mut peak_live_macro_bytes = 0usize;
        let mut generated_files = 0usize;
        let mut generated_bytes = 0usize;

        for (i, unit) in plan.units.iter().enumerate() {
            if i > 0 && i % super::BATCH_FILES == 0 {
                crate::checkpoint().await;
            }
            let mut live_workers = 0usize;
            let mut live_macro_bytes = 0usize;
            plan.visit_inline_workers(i, |worker| {
                let file = self
                    .index
                    .find(worker)
                    .filter(|f| f.executable())
                    .ok_or("missing frozen macro worker")?;
                live_workers += 1;
                live_macro_bytes = live_macro_bytes
                    .checked_add(file.size())
                    .ok_or("frozen unit macro workers exceed budget")?;
                Ok(())
            })?;
            if live_macro_bytes > live_macro_budget_bytes {
                return Err("frozen unit macro workers exceed budget");
            }
            peak_live_macro_workers = peak_live_macro_workers.max(live_workers);
            peak_live_macro_bytes = peak_live_macro_bytes.max(live_macro_bytes);

            if self.is_scoped() {
                let source_bytes = self
                    .parse_unit_input_list_into(&mut store, plan, i, MAX_UNIT_INPUT_FILES, scratch)
                    .await?;
                max_unit_files = max_unit_files.max(scratch.path_indices.len());
                max_unit_source_bytes = max_unit_source_bytes.max(source_bytes);
            } else {
                max_unit_files = total_source_files;
                max_unit_source_bytes = total_source_bytes;
                self.collect_unit_generated_indices_into(unit, false, &mut scratch.gen_indices)?;
            }

            // Verify actual on-disk payload SHA-256 of every distinct generated input up front.
            for k in 0..scratch.gen_indices.len() {
                let gen_idx = scratch.gen_indices[k];
                if scratch.mark_seen_gen(gen_idx) {
                    let file = &self.index.files()[gen_idx];
                    let _ = file.load(&mut store, file.size()).await?;
                    generated_files += 1;
                    generated_bytes += file.size();
                }
            }
        }

        Ok(ClosureReport {
            units: plan.units.len(),
            total_source_files,
            total_source_bytes,
            max_unit_files,
            max_unit_source_bytes,
            generated_files,
            generated_bytes,
            distinct_macro_workers,
            total_macro_worker_bytes,
            peak_live_macro_workers,
            peak_live_macro_bytes,
            live_macro_budget_bytes,
            build_scripts,
            build_script_elf_bytes,
        })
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
        let mut scratch = FrozenScratch::new();
        self.verify_closure_with_scratch(disk, plan, &mut scratch)
            .await
    }

    /// Grants one pinned file list and live macro workers using caller-reusable `scratch` storage.
    pub async fn grant_unit_with_scratch(
        &self,
        disk: &mut (impl Source + Send),
        plan: &Plan,
        i: usize,
        mut workspace: Workspace,
        scratch: &mut FrozenScratch,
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
        self.parse_unit_input_list_into(&mut store, plan, i, max_files, scratch)
            .await?;
        plan.visit_inline_workers(i, |worker| {
            let idx = self
                .index
                .find_index(worker)
                .ok_or("missing frozen macro worker")?;
            scratch.path_indices.push(idx);
            Ok(())
        })?;
        let n = scratch.path_indices.len();
        if n <= 128 {
            let mut stack_paths = [""; 128];
            for (dst, &idx) in stack_paths[..n].iter_mut().zip(&scratch.path_indices) {
                *dst = self.index.files()[idx].path();
            }
            workspace
                .scope_inputs(&stack_paths[..n])
                .map_err(|_| "overlapping frozen units")?;
        } else {
            let files = self.index.files();
            let mut paths = Vec::with_capacity(n);
            for &idx in &scratch.path_indices {
                paths.push(files[idx].path());
            }
            workspace
                .scope_inputs(&paths)
                .map_err(|_| "overlapping frozen units")?;
        }
        self.index
            .grant_indices_with_scratch(
                &mut store,
                workspace,
                &scratch.path_indices,
                &mut scratch.grant_scratch,
            )
            .await
    }

    /// Grant exactly one pinned file list and the macro workers needed to
    /// read this unit's dependencies, enforcing generated-input coverage and
    /// per-stage live macro-worker memory budgets. Sealing the output revokes both.
    pub async fn grant_unit(
        &self,
        disk: &mut (impl Source + Send),
        plan: &Plan,
        i: usize,
        workspace: Workspace,
    ) -> Result<Workspace> {
        let mut scratch = FrozenScratch::new();
        self.grant_unit_with_scratch(disk, plan, i, workspace, &mut scratch)
            .await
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
    inline_worker_table: Vec<String>,
    core_unit_idx: Option<usize>,
    builtins_unit_idx: Option<usize>,
    has_self_hosted_runtime: bool,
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
    build_script: Option<BuildScriptSpec>,
    pub_worker_bits: u64,
    all_worker_bits: u64,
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
            if index.find_joined(cursor, "/Cargo.toml").is_some() {
                return push_prefixed_slash(cursor, "");
            }
            cursor = cursor.rsplit_once('/').map_or("", |(dir, _)| dir);
        }
    }
    if parent.is_empty() {
        String::from("/")
    } else {
        push_prefixed_slash(parent, "")
    }
}

fn resolve_out_dir(manifest_dir: &str, index: &Index) -> Result<Option<String>> {
    let rel = manifest_dir.trim_start_matches('/');
    if rel.is_empty() {
        return Ok(None);
    }
    let out_files = index.dir_files_joined(rel, "/out/");
    if out_files.iter().any(File::executable) {
        return Err("executable file in generated OUT_DIR");
    }
    Ok((!out_files.is_empty()).then(|| push_prefixed_slash(rel, "/out")))
}

// Only compiler inputs from the pinned plan can reach the invocation.
// An environment value is always a single value, never an argument string.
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
            | "CRANPOSE_SOURCE_REF"
    )
}

fn is_valid_cfg_name(name: &str) -> bool {
    ident(name)
        && name.as_bytes()[0].is_ascii_lowercase()
        && !matches!(name, "test" | "debug_assertions" | "feature" | "proc_macro")
}

fn is_valid_check_cfg_name(name: &str, allow_feature: bool) -> bool {
    ident(name)
        && (name.as_bytes()[0].is_ascii_lowercase() || name.as_bytes()[0] == b'_')
        && !matches!(name, "test" | "debug_assertions" | "proc_macro")
        && (allow_feature || name != "feature")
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
                let mut s = String::with_capacity(9 + name.len() + val.len());
                s.push_str("--cfg=");
                s.push_str(name);
                s.push_str("=\"");
                s.push_str(val);
                s.push('"');
                s
            } else {
                if !is_valid_cfg_name(raw) {
                    return Err("invalid frozen cfg name");
                }
                let mut s = String::with_capacity(6 + raw.len());
                s.push_str("--cfg=");
                s.push_str(raw);
                s
            }
        } else if let Some(inner) = field
            .strip_prefix("rustc-check-cfg=cfg(")
            .and_then(|s| s.strip_suffix(')'))
        {
            if let Some((name_raw, rest)) = inner.split_once(',') {
                let rest_trimmed = rest.trim();
                if let Some(values_inner) = rest_trimmed
                    .strip_prefix("values(")
                    .and_then(|s| s.strip_suffix(')'))
                {
                    let name = name_raw.trim();
                    if !is_valid_check_cfg_name(name, true) {
                        return Err("invalid frozen cfg name");
                    }
                    let mut vals = [(false, ""); 32];
                    let mut count = 0usize;
                    let mut extra_bytes = 0usize;
                    for item in values_inner.split(',') {
                        let trimmed = item.trim();
                        if count >= 32 {
                            return Err("too many frozen check-cfg values");
                        }
                        if trimmed == "none()" {
                            vals[count] = (false, "none()");
                            extra_bytes += 6;
                        } else if let Some(val) = parse_quoted_cfg_value(trimmed) {
                            vals[count] = (true, val);
                            extra_bytes += val.len() + 2;
                        } else {
                            return Err("invalid frozen cfg value");
                        }
                        count += 1;
                    }
                    if count == 0 {
                        return Err("invalid frozen cfg value");
                    }
                    let mut s =
                        String::with_capacity(26 + name.len() + extra_bytes + (count - 1) * 2);
                    s.push_str("--check-cfg=cfg(");
                    s.push_str(name);
                    s.push_str(", values(");
                    for (idx, &(quoted, val)) in vals[..count].iter().enumerate() {
                        if idx > 0 {
                            s.push_str(", ");
                        }
                        if quoted {
                            s.push('"');
                            s.push_str(val);
                            s.push('"');
                        } else {
                            s.push_str(val);
                        }
                    }
                    s.push_str("))");
                    s
                } else {
                    let mut names = [""; 64];
                    let mut count = 0usize;
                    let mut names_bytes = 0usize;
                    for item in inner.split(',') {
                        let name = item.trim();
                        if count >= 64
                            || !is_valid_check_cfg_name(name, false)
                            || names[..count].contains(&name)
                        {
                            return Err("invalid frozen cfg name");
                        }
                        names[count] = name;
                        count += 1;
                        names_bytes += name.len();
                    }
                    if count == 0 {
                        return Err("invalid frozen cfg name");
                    }
                    let mut s = String::with_capacity(17 + names_bytes + (count - 1) * 2);
                    s.push_str("--check-cfg=cfg(");
                    for (idx, &name) in names[..count].iter().enumerate() {
                        if idx > 0 {
                            s.push_str(", ");
                        }
                        s.push_str(name);
                    }
                    s.push(')');
                    s
                }
            } else {
                if !is_valid_check_cfg_name(inner, false) {
                    return Err("invalid frozen cfg name");
                }
                let mut s = String::with_capacity(17 + inner.len());
                s.push_str("--check-cfg=cfg(");
                s.push_str(inner);
                s.push(')');
                s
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

fn push_unique_str<'a, const N: usize>(
    inline: &mut [&'a str; N],
    len: &mut usize,
    spill: &mut Vec<&'a str>,
    s: &'a str,
) {
    if spill.is_empty() {
        if inline[..*len].contains(&s) {
            return;
        }
        if *len < N {
            inline[*len] = s;
            *len += 1;
        } else {
            spill.reserve(*len + 8);
            spill.extend_from_slice(&inline[..*len]);
            spill.push(s);
        }
    } else if !spill.contains(&s) {
        spill.push(s);
    }
}

impl Plan {
    fn parse(bytes: &[u8], index: &Index, compiler: Id, scoped: bool) -> Result<Self> {
        let mut rows = core::str::from_utf8(bytes)
            .map_err(|_| "invalid frozen plan encoding")?
            .lines();
        let Some((version, toolchain, snapshot)) = split3_space(rows.next().unwrap_or_default())
        else {
            return Err("invalid frozen plan header");
        };
        if !matches!(version, "v1" | "v2" | "v3" | "v4" | "v5") {
            return Err("invalid frozen plan header");
        }
        if scoped != (version == "v5") {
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
        let mut macro_outputs = [""; MAX_TOTAL_MACROS];
        let mut macro_outputs_len = 0usize;
        let mut ref_workers_inline = [""; 64];
        let mut ref_workers_len = 0usize;
        let mut ref_workers_spill: Vec<&str> = Vec::new();
        let mut ref_scripts_inline = [""; SCOPED_BUILD_SCRIPTS];
        let mut ref_scripts_len = 0usize;
        let mut ref_scripts_spill: Vec<&str> = Vec::new();
        let mut aliases = [""; SCOPED_UNIT_ARGS];
        let mut total_macros = 0usize;
        for row in rows {
            if version == "v5"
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
            if version != "v1"
                && let Some(field) = row.strip_prefix("cargo:")
            {
                let unit = units
                    .last_mut()
                    .ok_or("compiler setting before first unit")?;
                unit.settings.record(field, max_unit_settings)?;
                continue;
            }
            if matches!(version, "v3" | "v4")
                && let Some(rest) = row.strip_prefix("macro:")
            {
                let unit = units
                    .last_mut()
                    .ok_or("macro expansion before first unit")?;
                if unit.macros.len() >= MAX_MACROS_PER_UNIT || total_macros >= MAX_TOTAL_MACROS {
                    return Err("too many frozen macro expansions");
                }
                let Some((worker, request, output)) = split3_space(rest) else {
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
                let collides = macro_outputs[..macro_outputs_len].iter().any(|&existing| {
                    existing == output
                        || existing
                            .strip_prefix(output)
                            .is_some_and(|rest| rest.starts_with('/'))
                        || output
                            .strip_prefix(existing)
                            .is_some_and(|rest| rest.starts_with('/'))
                });
                if !is_safe_scoped_path(output, "gen/", ".rs")
                    || index.find(output).is_some()
                    || collides
                {
                    return Err("invalid or duplicate frozen macro output");
                }
                macro_outputs[macro_outputs_len] = output;
                macro_outputs_len += 1;
                push_unique_str(
                    &mut ref_workers_inline,
                    &mut ref_workers_len,
                    &mut ref_workers_spill,
                    worker,
                );
                unit.macros.push(MacroExpansion {
                    worker: worker.into(),
                    request: request.into(),
                    output: output.into(),
                });
                total_macros += 1;
                continue;
            }
            if matches!(version, "v4" | "v5")
                && let Some(rest) = row.strip_prefix("generated:")
            {
                let unit = units
                    .last_mut()
                    .ok_or("generated input before first unit")?;
                if unit.generated.len() >= max_unit_generated {
                    return Err("too many frozen generated inputs");
                }
                let Some((gen_path, expected_hex)) = split2_space(rest) else {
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
                unit.generated.push((gen_path.into(), expected_id));
                continue;
            }
            if version == "v5"
                && let Some(rest) = row.strip_prefix("build-script:")
            {
                let unit = units.last_mut().ok_or("build script before first unit")?;
                if unit.build_script.is_some() {
                    return Err("duplicate frozen build script");
                }
                if let Some(elf_rest) = rest.strip_prefix("elf ") {
                    let (script_path, expected_sha) = if let Some((p, hex)) = split2_space(elf_rest)
                    {
                        if hex.bytes().any(|b| b.is_ascii_uppercase()) {
                            return Err("invalid frozen build script digest");
                        }
                        (p, Some(digest(hex)?))
                    } else if !elf_rest.contains(' ') {
                        (elf_rest, None)
                    } else {
                        return Err("invalid frozen build script directive");
                    };
                    if !is_safe_scoped_path(script_path, "scripts/", ".elf")
                        || index.find(script_path).is_none_or(|f| !f.executable())
                    {
                        return Err("invalid frozen build script");
                    }
                    push_unique_str(
                        &mut ref_scripts_inline,
                        &mut ref_scripts_len,
                        &mut ref_scripts_spill,
                        script_path,
                    );
                    unit.build_script = Some(BuildScriptSpec {
                        kind: BuildScriptKind::Elf(script_path.into()),
                        expected_stdout_sha256: expected_sha,
                    });
                } else if let Some(src_rest) = rest.strip_prefix("src ") {
                    let mut sp = src_rest.split(' ');
                    let edition = sp.next().unwrap_or_default();
                    let src_path = sp.next().unwrap_or_default();
                    let expected_sha = match (sp.next(), sp.next()) {
                        (None, _) => None,
                        (Some(hex), None) => {
                            if hex.bytes().any(|b| b.is_ascii_uppercase()) {
                                return Err("invalid frozen build script digest");
                            }
                            Some(digest(hex)?)
                        }
                        (Some(_), Some(_)) => return Err("invalid frozen build script directive"),
                    };
                    if !matches!(edition, "2015" | "2018" | "2021" | "2024")
                        || !src_path.ends_with(".rs")
                        || !source_path(src_path)
                        || index.find(src_path).is_none_or(File::executable)
                    {
                        return Err("invalid frozen build script source");
                    }
                    unit.build_script = Some(BuildScriptSpec {
                        kind: BuildScriptKind::Source {
                            edition: edition.into(),
                            path: src_path.into(),
                        },
                        expected_stdout_sha256: expected_sha,
                    });
                } else {
                    return Err("invalid frozen build script directive");
                }
                continue;
            }
            if matches!(version, "v4" | "v5")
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
                let Some((spec, worker)) = split2_space(rest) else {
                    return Err("invalid frozen proc-macro dependency");
                };
                let (vis, alias) = if let Some(rest) = spec.strip_prefix("priv:") {
                    (ProcMacroVis::Private, rest)
                } else {
                    (ProcMacroVis::Public, spec)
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
                push_unique_str(
                    &mut ref_workers_inline,
                    &mut ref_workers_len,
                    &mut ref_workers_spill,
                    worker,
                );
                unit.proc_macros.push((vis, alias.into(), worker.into()));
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
            let mut aliases_len = 0usize;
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
                        || aliases[..aliases_len].contains(&alias)
                        || dep >= units.len()
                        || (alias == "cranos_hosted" && units[dep].name != "cranos_hosted")
                    {
                        return Err("invalid frozen dependency edge");
                    }
                    if aliases_len >= max_unit_args {
                        return Err("too many frozen compiler arguments");
                    }
                    aliases[aliases_len] = alias;
                    aliases_len += 1;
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
                build_script: None,
                pub_worker_bits: 0,
                all_worker_bits: 0,
            });
        }
        for unit in &units {
            if let Some(isle_dir) = unit.isle_dir()
                && index
                    .dir_files_joined(isle_dir.trim_start_matches('/'), "/")
                    .iter()
                    .any(File::executable)
            {
                return Err("executable file in generated ISLE_DIR");
            }
        }
        // Every macro worker in the volume must be reachable from the plan.
        for file in index.dir_files("macros/") {
            let p = file.path();
            let referenced = if ref_workers_spill.is_empty() {
                ref_workers_inline[..ref_workers_len].contains(&p)
            } else {
                ref_workers_spill.contains(&p)
            };
            if !referenced {
                return Err("unreferenced frozen macro worker");
            }
        }
        // Every build script ELF in the volume must be reachable from the plan.
        for file in index.dir_files("scripts/") {
            let p = file.path();
            let referenced = if ref_scripts_spill.is_empty() {
                ref_scripts_inline[..ref_scripts_len].contains(&p)
            } else {
                ref_scripts_spill.contains(&p)
            };
            if !referenced {
                return Err("unreferenced frozen build script");
            }
        }
        if units.is_empty() {
            return Err("empty frozen plan");
        }
        let mut used_bits = [0u64; 4];
        let last_idx = units.len() - 1;
        used_bits[last_idx >> 6] |= 1u64 << (last_idx & 63);
        for (i, unit) in units.iter().enumerate().rev() {
            if (used_bits[i >> 6] & (1u64 << (i & 63))) == 0 {
                return Err("unreachable frozen crate");
            }
            for &(_, _, dep) in &unit.deps {
                used_bits[dep >> 6] |= 1u64 << (dep & 63);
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
                "cranos_hosted" if i == last || hosted_idx.replace(i).is_some() => {
                    return Err("invalid self-hosted cranos_hosted unit");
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
                if !units[b].deps.iter().any(|(_, a, d)| a == "core" && *d == c) {
                    return Err("self-hosted compiler_builtins must depend on core");
                }
            }
            _ => return Err("incomplete self-hosted sysroot"),
        }
        let target_spec = target_spec.unwrap_or(TargetSpec::Hosted);
        if target_spec == TargetSpec::CompilerHost && core_idx.is_none() {
            return Err("compiler target requires self-hosted sysroot");
        }
        let mut inline_worker_table: Vec<String> = Vec::new();
        if units.iter().any(|u| !u.proc_macros.is_empty()) {
            let mut uniq_inline = [""; 64];
            let mut uniq_len = 0usize;
            let mut uniq_spill: Vec<&str> = Vec::new();
            for u in &units {
                for (_, _, worker) in &u.proc_macros {
                    push_unique_str(
                        &mut uniq_inline,
                        &mut uniq_len,
                        &mut uniq_spill,
                        worker.as_str(),
                    );
                }
            }
            if uniq_spill.is_empty() {
                let slice = &mut uniq_inline[..uniq_len];
                slice.sort_unstable();
                inline_worker_table.reserve_exact(slice.len());
                for &w in slice.iter() {
                    inline_worker_table.push(String::from(w));
                }
            } else {
                uniq_spill.sort_unstable();
                inline_worker_table.reserve_exact(uniq_spill.len());
                for w in uniq_spill {
                    inline_worker_table.push(String::from(w));
                }
            }
            if inline_worker_table.len() <= 64 {
                for i in 0..units.len() {
                    let mut dep_pub = 0u64;
                    for &(_, _, dep) in &units[i].deps {
                        dep_pub |= units[dep].pub_worker_bits;
                    }
                    let mut own_pub = 0u64;
                    let mut own_all = 0u64;
                    for (vis, _, worker) in &units[i].proc_macros {
                        if let Ok(bit_idx) = inline_worker_table
                            .binary_search_by(|s| s.as_str().cmp(worker.as_str()))
                        {
                            let bit = 1u64 << bit_idx;
                            own_all |= bit;
                            if *vis == ProcMacroVis::Public {
                                own_pub |= bit;
                            }
                        }
                    }
                    units[i].pub_worker_bits = dep_pub | own_pub;
                    units[i].all_worker_bits = dep_pub | own_all;
                }
            }
        }
        Ok(Self {
            snapshot,
            target_spec,
            units,
            inline_worker_table,
            core_unit_idx: core_idx,
            builtins_unit_idx: builtins_idx,
            has_self_hosted_runtime: hosted_idx.is_some(),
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

    /// Returns `true` when the plan compiles its own `core` and `compiler_builtins` from source
    /// without allocating archive path strings.
    pub const fn has_self_hosted_core(&self) -> bool {
        self.core_unit_idx.is_some() && self.builtins_unit_idx.is_some()
    }

    /// Returns `(core_rlib, compiler_builtins_rlib)` workspace paths when the plan
    /// compiles its own `core` and `compiler_builtins` from source instead of mounting
    /// prebuilt target libraries from `CRANBLD1`.
    pub fn self_hosted_core_archives(&self) -> Option<(String, String)> {
        Some((
            self.archive(self.core_unit_idx?),
            self.archive(self.builtins_unit_idx?),
        ))
    }

    /// Returns `true` when the plan compiles `cranos_hosted` from source instead of
    /// linking against `CRANBLD1`'s prebuilt `libcranos_hosted` archive.
    pub const fn has_self_hosted_runtime(&self) -> bool {
        self.has_self_hosted_runtime
    }

    fn write_archive_name(&self, i: usize, out: &mut String) {
        out.push_str("tmp/lib");
        out.push_str(&self.units[i].name);
        out.push('-');
        push_u64_dec(out, i as u64);
        out.push_str(".rlib");
    }

    fn archive(&self, i: usize) -> String {
        let mut out = String::with_capacity(self.units[i].name.len() + 16);
        self.write_archive_name(i, &mut out);
        out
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
        let mut out = BTreeSet::new();
        for u in &self.units {
            for m in &u.macros {
                out.insert(m.worker.as_str());
            }
            for (_, _, w) in &u.proc_macros {
                out.insert(w.as_str());
            }
        }
        out
    }

    pub fn inline_macro_workers(&self) -> BTreeSet<&str> {
        let mut out = BTreeSet::new();
        for u in &self.units {
            for (_, _, w) in &u.proc_macros {
                out.insert(w.as_str());
            }
        }
        out
    }

    fn unit_has_inline_workers(&self, i: usize) -> bool {
        if i >= self.units.len() {
            return false;
        }
        if self.inline_worker_table.len() <= 64 {
            return self.units[i].all_worker_bits != 0;
        }
        if self.units.len() <= SCOPED_UNITS {
            let mut seen_bits = [0u64; 4];
            let mut stack = [0usize; SCOPED_UNITS];
            let mut sp = 1usize;
            stack[0] = i;
            seen_bits[i >> 6] |= 1u64 << (i & 63);
            while sp > 0 {
                sp -= 1;
                let idx = stack[sp];
                let unit = &self.units[idx];
                if unit
                    .proc_macros
                    .iter()
                    .any(|(vis, _, _)| idx == i || *vis == ProcMacroVis::Public)
                {
                    return true;
                }
                for &(_, _, dep) in &unit.deps {
                    let bit = 1u64 << (dep & 63);
                    if (seen_bits[dep >> 6] & bit) == 0 {
                        seen_bits[dep >> 6] |= bit;
                        stack[sp] = dep;
                        sp += 1;
                    }
                }
            }
            return false;
        }
        let mut seen = vec![false; self.units.len()];
        let mut stack = vec![i];
        while let Some(idx) = stack.pop() {
            if seen[idx] {
                continue;
            }
            seen[idx] = true;
            let unit = &self.units[idx];
            if unit
                .proc_macros
                .iter()
                .any(|(vis, _, _)| idx == i || *vis == ProcMacroVis::Public)
            {
                return true;
            }
            for &(_, _, dep) in &unit.deps {
                stack.push(dep);
            }
        }
        false
    }

    fn visit_inline_workers<'a>(
        &'a self,
        i: usize,
        mut f: impl FnMut(&'a str) -> Result<()>,
    ) -> Result<()> {
        if i >= self.units.len() {
            return Ok(());
        }
        if self.inline_worker_table.len() <= 64 {
            let mut bits = self.units[i].all_worker_bits;
            while bits != 0 {
                let idx = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                f(self.inline_worker_table[idx].as_str())?;
            }
            return Ok(());
        }

        let mut seen_workers: Vec<&'a str> = Vec::new();
        if self.units.len() <= SCOPED_UNITS {
            let mut seen_bits = [0u64; 4];
            let mut stack = [0usize; SCOPED_UNITS];
            let mut sp = 1usize;
            stack[0] = i;
            seen_bits[i >> 6] |= 1u64 << (i & 63);
            while sp > 0 {
                sp -= 1;
                let idx = stack[sp];
                let unit = &self.units[idx];
                for (vis, _, worker) in &unit.proc_macros {
                    let w = worker.as_str();
                    if (idx == i || *vis == ProcMacroVis::Public)
                        && let Err(pos) = seen_workers.binary_search(&w)
                    {
                        seen_workers.insert(pos, w);
                        f(w)?;
                    }
                }
                for &(_, _, dep) in &unit.deps {
                    let bit = 1u64 << (dep & 63);
                    if (seen_bits[dep >> 6] & bit) == 0 {
                        seen_bits[dep >> 6] |= bit;
                        stack[sp] = dep;
                        sp += 1;
                    }
                }
            }
            return Ok(());
        }
        let mut seen_bits = vec![0u64; self.units.len().div_ceil(64)];
        let mut stack = vec![i];
        seen_bits[i >> 6] |= 1u64 << (i & 63);
        while let Some(idx) = stack.pop() {
            let unit = &self.units[idx];
            for (vis, _, worker) in &unit.proc_macros {
                let w = worker.as_str();
                if (idx == i || *vis == ProcMacroVis::Public)
                    && let Err(pos) = seen_workers.binary_search(&w)
                {
                    seen_workers.insert(pos, w);
                    f(w)?;
                }
            }
            for &(_, _, dep) in &unit.deps {
                let bit = 1u64 << (dep & 63);
                if (seen_bits[dep >> 6] & bit) == 0 {
                    seen_bits[dep >> 6] |= bit;
                    stack.push(dep);
                }
            }
        }
        Ok(())
    }

    /// Writes the exact set of inline macro workers live when compiling unit `i` into `out` with
    /// zero heap allocations once `out` has capacity.
    pub fn unit_inline_workers_into<'a>(&'a self, i: usize, out: &mut Vec<&'a str>) {
        out.clear();
        let _ = self.visit_inline_workers(i, |w| {
            out.push(w);
            Ok(())
        });
        if self.inline_worker_table.len() > 64 {
            out.sort_unstable();
        }
    }

    /// Returns the exact set of inline macro workers live when compiling unit `i`:
    /// all proc-macros declared directly on unit `i` plus any public (re-exported)
    /// proc-macros declared on its transitive dependencies. Private (`priv:`) proc-macros
    /// on earlier dependencies are reclaimed at their stage boundary and excluded here.
    pub fn unit_inline_workers(&self, i: usize) -> BTreeSet<&str> {
        let mut workers = BTreeSet::new();
        let _ = self.visit_inline_workers(i, |w| {
            workers.insert(w);
            Ok(())
        });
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
                build_script: None,
                pub_worker_bits: 0,
                all_worker_bits: 0,
            }],
            inline_worker_table: Vec::new(),
            core_unit_idx: None,
            builtins_unit_idx: None,
            has_self_hosted_runtime: false,
        }
    }

    /// Returns the sandboxed build-script specification for unit `i`, if any.
    pub fn unit_build_script(&self, i: usize) -> Option<&BuildScriptSpec> {
        self.units.get(i).and_then(|u| u.build_script.as_ref())
    }

    /// Returns the virtual `CARGO_MANIFEST_DIR` path (with leading `/`) for unit `i`.
    pub fn unit_manifest_dir(&self, i: usize) -> Option<&str> {
        self.units.get(i).map(|u| u.manifest_dir.as_str())
    }

    /// Returns the virtual `OUT_DIR` path (with leading `/`) for unit `i`, deriving
    /// `<manifest_dir>/out` when the unit declares a sandboxed build script.
    pub fn unit_out_dir_path(&self, i: usize) -> Option<String> {
        let unit = self.units.get(i)?;
        if let Some(dir) = &unit.out_dir {
            return Some(dir.clone());
        }
        let rel = unit.manifest_dir.trim_start_matches('/');
        if rel.is_empty() {
            return Some(String::from("/out"));
        }
        Some(push_prefixed_slash(rel, "/out"))
    }

    /// Constructs the strictly scoped deterministic environment for running unit `i`'s
    /// sandboxed Ring-3 build script (no ambient host environment variables).
    pub fn build_script_env(&self, i: usize, out_dir_virt: &str) -> Result<Vec<(String, String)>> {
        let unit = self.units.get(i).ok_or("unknown frozen unit")?;
        if !out_dir_virt.starts_with('/') || out_dir_virt.contains("..") {
            return Err("invalid build script OUT_DIR");
        }
        let mut env = Vec::with_capacity(10 + unit.features.len());
        env.push((String::from("OUT_DIR"), String::from(out_dir_virt)));
        env.push((
            String::from("CARGO_MANIFEST_DIR"),
            unit.manifest_dir.clone(),
        ));
        env.push((String::from("CARGO_PKG_NAME"), unit.name.clone()));
        env.push((
            String::from("CARGO_CFG_TARGET_ARCH"),
            String::from("x86_64"),
        ));
        env.push((
            String::from("CARGO_CFG_TARGET_OS"),
            String::from(match self.target_spec {
                TargetSpec::Hosted => "zkvm",
                TargetSpec::CompilerHost => "cranos",
            }),
        ));
        env.push((
            String::from("CARGO_CFG_TARGET_POINTER_WIDTH"),
            String::from("64"),
        ));
        env.push((
            String::from("CARGO_CFG_TARGET_ENDIAN"),
            String::from("little"),
        ));
        env.push((String::from("CARGO_CFG_TARGET_ENV"), String::new()));
        env.push((String::from("OPT_LEVEL"), String::from("2")));
        env.push((String::from("PROFILE"), String::from("release")));
        for feat in &unit.features {
            let mut key = String::with_capacity(14 + feat.len());
            key.push_str("CARGO_FEATURE_");
            for b in feat.bytes() {
                if b == b'-' || b == b'.' || b == b'+' {
                    key.push('_');
                } else {
                    key.push(b.to_ascii_uppercase() as char);
                }
            }
            env.push((key, String::from("1")));
        }
        Ok(env)
    }

    /// Constructs the native `rustc` invocation for compiling unit `i`'s `build-script:src`
    /// into a standalone Ring-3 staticlib (`tmp/libbuild_script.a`) linked with `cranos_hosted`.
    pub fn build_script_compile_invocation(&self, i: usize) -> Result<Invocation> {
        let unit = self.units.get(i).ok_or("unknown frozen unit")?;
        let Some(BuildScriptSpec {
            kind: BuildScriptKind::Source { edition, path },
            ..
        }) = &unit.build_script
        else {
            return Err("unit has no source build script");
        };
        let mut args = Vec::with_capacity(14);
        args.push(String::from("/bin/rustc"));
        let mut ed = String::with_capacity(10 + edition.len());
        ed.push_str("--edition=");
        ed.push_str(edition);
        args.push(ed);
        args.push(String::from("--crate-type=staticlib"));
        args.push(String::from("--crate-name=build_script_build"));
        args.push(String::from("--target=/x86_64-unknown-cranos.json"));
        args.push(String::from("-Zunstable-options"));
        args.push(String::from("-Cpanic=abort"));
        args.push(String::from("-Copt-level=2"));
        args.push(String::from("--sysroot=/"));
        args.push(String::from("-Lall=/lib/rustlib/x86_64-unknown-cranos/lib"));
        args.push(String::from("--extern=cranos_hosted"));
        args.push(String::from("-o"));
        args.push(String::from("/tmp/libbuild_script.a"));
        args.push(push_prefixed_slash(path, ""));
        let env = vec![
            (
                String::from("CARGO_MANIFEST_DIR"),
                unit.manifest_dir.clone(),
            ),
            (String::from("CARGO_PKG_NAME"), unit.name.clone()),
            (String::from("RUSTC_BOOTSTRAP"), String::from("1")),
        ];
        Ok(Invocation {
            args,
            env,
            output: String::from("tmp/libbuild_script.a"),
        })
    }

    /// Applies validated directives and `OUT_DIR` from a sandboxed Ring-3 build script to one
    /// unit's compiler invocation without mutating any other unit.
    pub fn apply_build_script_delta_to_invocation(
        inv: &mut Invocation,
        delta: &BuildScriptDelta,
        out_dir_virt: Option<&str>,
    ) -> Result<()> {
        if let Some(dir) = out_dir_virt
            && !inv.env.iter().any(|(k, _)| k == "OUT_DIR")
        {
            inv.env.push((String::from("OUT_DIR"), String::from(dir)));
        }
        for (k, v) in &delta.env {
            if inv.env.iter().any(|(ek, _)| ek == k) {
                return Err("duplicate frozen environment key from build script");
            }
            inv.env.push((k.clone(), v.clone()));
        }
        // Insert validated cfg/check-cfg flags directly before `-o` so canonical ordering holds.
        let insert_pos = inv
            .args
            .iter()
            .position(|a| a == "-o")
            .unwrap_or(inv.args.len());
        for (offset, flag) in delta.flags.iter().enumerate() {
            if inv.args.iter().any(|existing| existing == flag) {
                return Err("duplicate frozen cfg from build script");
            }
            inv.args.insert(insert_pos + offset, flag.clone());
        }
        Ok(())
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

    /// Populates `out` with the exact `rustc` invocation for unit `i`, reusing `out`'s existing
    /// `String` element buffers in place to eliminate per-unit argument and environment churn.
    pub fn invocation_into(&self, i: usize, layout: NativeLayout, out: &mut Invocation) {
        self.build_invocation_into(i, layout, out, None);
    }

    /// Populates `out` with the exact `rustc` invocation for unit `i`, recycling overflow
    /// argument and environment `String`s through `scratch` for zero steady-state allocations
    /// across units of varying sizes.
    pub fn invocation_into_with_scratch(
        &self,
        i: usize,
        layout: NativeLayout,
        out: &mut Invocation,
        scratch: &mut InvocationScratch,
    ) {
        self.build_invocation_into(i, layout, out, Some(scratch));
    }

    fn build_invocation_into(
        &self,
        i: usize,
        layout: NativeLayout,
        out: &mut Invocation,
        mut scratch: Option<&mut InvocationScratch>,
    ) {
        let root = i + 1 == self.units.len();
        let unit = &self.units[i];
        out.output.clear();
        if !root {
            self.write_archive_name(i, &mut out.output);
        } else {
            out.output.push_str(Self::output(layout));
        }

        let extra_args = unit.deps.len()
            + unit.proc_macros.len()
            + unit.features.len()
            + unit.settings.flags.len()
            + 18;
        if out.args.capacity() < extra_args {
            out.args.reserve(extra_args - out.args.len());
        }

        let mut arg_idx = 0usize;
        let next_arg = |args: &mut Vec<String>,
                        idx: &mut usize,
                        scratch: &mut Option<&mut InvocationScratch>|
         -> usize {
            let pos = *idx;
            *idx += 1;
            if pos < args.len() {
                args[pos].clear();
            } else {
                let s = scratch
                    .as_deref_mut()
                    .and_then(|sc| sc.arg_pool.pop())
                    .unwrap_or_default();
                args.push(s);
            }
            pos
        };
        let push_arg = |args: &mut Vec<String>,
                        idx: &mut usize,
                        scratch: &mut Option<&mut InvocationScratch>,
                        s: &str| {
            let pos = next_arg(args, idx, scratch);
            args[pos].push_str(s);
        };
        let push_prefixed = |args: &mut Vec<String>,
                             idx: &mut usize,
                             scratch: &mut Option<&mut InvocationScratch>,
                             a: &str,
                             b: &str| {
            let pos = next_arg(args, idx, scratch);
            let slot = &mut args[pos];
            slot.reserve(a.len() + b.len());
            slot.push_str(a);
            slot.push_str(b);
        };

        push_arg(&mut out.args, &mut arg_idx, &mut scratch, "/bin/rustc");
        push_prefixed(
            &mut out.args,
            &mut arg_idx,
            &mut scratch,
            "--edition=",
            &unit.edition,
        );
        push_arg(
            &mut out.args,
            &mut arg_idx,
            &mut scratch,
            if root && layout != NativeLayout::Sandbox {
                "--crate-type=staticlib"
            } else {
                "--crate-type=rlib"
            },
        );
        push_prefixed(
            &mut out.args,
            &mut arg_idx,
            &mut scratch,
            "--crate-name=",
            &unit.name,
        );
        push_prefixed(
            &mut out.args,
            &mut arg_idx,
            &mut scratch,
            "--target=/",
            self.target_spec.spec_filename(),
        );
        push_arg(
            &mut out.args,
            &mut arg_idx,
            &mut scratch,
            "-Zunstable-options",
        );
        push_arg(&mut out.args, &mut arg_idx, &mut scratch, "-Cpanic=abort");
        push_arg(&mut out.args, &mut arg_idx, &mut scratch, "-Copt-level=2");
        push_arg(&mut out.args, &mut arg_idx, &mut scratch, "--sysroot=/");
        if layout == NativeLayout::Kernel {
            push_arg(
                &mut out.args,
                &mut arg_idx,
                &mut scratch,
                "-Cno-redzone=yes",
            );
        }
        let has_self_hosted_core = self.has_self_hosted_core();
        let std_sysroot_unit = has_self_hosted_core && is_std_sysroot_unit(unit);
        if !has_self_hosted_core {
            push_arg(
                &mut out.args,
                &mut arg_idx,
                &mut scratch,
                "-Lall=/lib/rustlib/x86_64-unknown-cranos/lib",
            );
        } else if std_sysroot_unit {
            push_arg(
                &mut out.args,
                &mut arg_idx,
                &mut scratch,
                "-Zforce-unstable-if-unmarked",
            );
            push_arg(
                &mut out.args,
                &mut arg_idx,
                &mut scratch,
                "--cap-lints=allow",
            );
        }
        if unit.path.starts_with("vendor/") && !std_sysroot_unit {
            push_arg(
                &mut out.args,
                &mut arg_idx,
                &mut scratch,
                "--cap-lints=allow",
            );
        }
        if !root {
            let pos = next_arg(&mut out.args, &mut arg_idx, &mut scratch);
            let s = &mut out.args[pos];
            s.reserve(16);
            s.push_str("-Cmetadata=unit");
            push_u64_dec(s, i as u64);
        }
        if root
            && layout == NativeLayout::Standalone
            && !has_self_hosted_core
            && !self.has_self_hosted_runtime()
        {
            push_arg(
                &mut out.args,
                &mut arg_idx,
                &mut scratch,
                "--extern=cranos_hosted",
            );
        }
        if !unit.deps.is_empty() {
            push_arg(
                &mut out.args,
                &mut arg_idx,
                &mut scratch,
                "-Ldependency=/tmp",
            );
        }
        if self.unit_has_inline_workers(i) {
            push_arg(
                &mut out.args,
                &mut arg_idx,
                &mut scratch,
                "-Ldependency=/macros",
            );
        }
        for (kind, alias, dep) in &unit.deps {
            let prefix = match kind {
                DepKind::Public => "",
                DepKind::Private => "priv:",
                DepKind::NoPrelude => "noprelude:",
            };
            let pos = next_arg(&mut out.args, &mut arg_idx, &mut scratch);
            let s = &mut out.args[pos];
            s.reserve(10 + prefix.len() + alias.len() + self.units[*dep].name.len() + 16);
            s.push_str("--extern=");
            s.push_str(prefix);
            s.push_str(alias);
            s.push_str("=/");
            self.write_archive_name(*dep, s);
        }
        for (_, alias, worker) in &unit.proc_macros {
            let pos = next_arg(&mut out.args, &mut arg_idx, &mut scratch);
            let s = &mut out.args[pos];
            s.reserve(11 + alias.len() + worker.len());
            s.push_str("--extern=");
            s.push_str(alias);
            s.push_str("=/");
            s.push_str(worker);
        }
        for feature in &unit.features {
            let pos = next_arg(&mut out.args, &mut arg_idx, &mut scratch);
            let s = &mut out.args[pos];
            s.reserve(16 + feature.len());
            s.push_str("--cfg=feature=\"");
            s.push_str(feature);
            s.push('"');
        }
        for flag in &unit.settings.flags {
            push_arg(&mut out.args, &mut arg_idx, &mut scratch, flag);
        }
        push_arg(&mut out.args, &mut arg_idx, &mut scratch, "-o");
        push_prefixed(&mut out.args, &mut arg_idx, &mut scratch, "/", &out.output);
        push_prefixed(&mut out.args, &mut arg_idx, &mut scratch, "/", &unit.path);

        while out.args.len() > arg_idx {
            if let Some(mut extra) = out.args.pop()
                && let Some(sc) = scratch.as_deref_mut()
            {
                extra.clear();
                sc.arg_pool.push(extra);
            }
        }

        let needed_env = unit.settings.env.len() + 3;
        if out.env.capacity() < needed_env {
            out.env.reserve(needed_env - out.env.len());
        }
        let mut env_idx = 0usize;
        let push_env = |env: &mut Vec<(String, String)>,
                        idx: &mut usize,
                        scratch: &mut Option<&mut InvocationScratch>,
                        k: &str,
                        v: &str| {
            let pos = *idx;
            *idx += 1;
            if pos < env.len() {
                env[pos].0.clear();
                env[pos].0.push_str(k);
                env[pos].1.clear();
                env[pos].1.push_str(v);
            } else {
                let (mut ks, mut vs) = scratch
                    .as_deref_mut()
                    .and_then(|sc| sc.env_pool.pop())
                    .unwrap_or_default();
                ks.clear();
                ks.push_str(k);
                vs.clear();
                vs.push_str(v);
                env.push((ks, vs));
            }
        };
        push_env(
            &mut out.env,
            &mut env_idx,
            &mut scratch,
            "CARGO_MANIFEST_DIR",
            &unit.manifest_dir,
        );
        push_env(
            &mut out.env,
            &mut env_idx,
            &mut scratch,
            "CARGO_PKG_NAME",
            &unit.name,
        );
        if let Some(out_dir) = &unit.out_dir {
            push_env(&mut out.env, &mut env_idx, &mut scratch, "OUT_DIR", out_dir);
        }
        for (k, v) in &unit.settings.env {
            push_env(&mut out.env, &mut env_idx, &mut scratch, k, v);
        }
        while out.env.len() > env_idx {
            if let Some((mut k, mut v)) = out.env.pop()
                && let Some(sc) = scratch.as_deref_mut()
            {
                k.clear();
                v.clear();
                sc.env_pool.push((k, v));
            }
        }
    }

    fn invocation(&self, i: usize, layout: NativeLayout) -> Invocation {
        let unit = &self.units[i];
        let mut inv = Invocation {
            args: Vec::with_capacity(
                unit.deps.len()
                    + unit.proc_macros.len()
                    + unit.features.len()
                    + unit.settings.flags.len()
                    + 18,
            ),
            env: Vec::with_capacity(unit.settings.env.len() + 3),
            output: String::with_capacity(unit.name.len() + 16),
        };
        self.invocation_into(i, layout, &mut inv);
        inv
    }
}

/// Validates and parses stdout emitted by an isolated Ring-3 build script into typed
/// compiler settings (`rustc-cfg`, `rustc-check-cfg`, `rustc-env`).
///
/// Rejects raw compiler/linker flags, forbidden cfg names (`feature`, `test`,
/// `debug_assertions`, `proc_macro`), `RUSTC_BOOTSTRAP`, missing or escaped
/// `cargo:rerun-if-changed` paths, non-ASCII bytes, missing trailing newlines,
/// oversized output (`> 32 KiB`), and SHA-256 pin mismatches.
pub fn parse_build_script_stdout(
    stdout: &[u8],
    expected_sha256: Option<Id>,
    unit_manifest_dir: &str,
    index: &Index,
    scoped: bool,
) -> Result<BuildScriptDelta> {
    if stdout.len() > MAX_BUILD_SCRIPT_STDOUT {
        return Err("build script stdout exceeds limit");
    }
    if let Some(expected) = expected_sha256 {
        let actual: Id = Sha256::digest(stdout).into();
        if actual != expected {
            return Err("build script stdout digest mismatch");
        }
    }
    if stdout.is_empty() {
        return Ok(BuildScriptDelta::default());
    }
    if !stdout.ends_with(b"\n") {
        return Err("incomplete build script line");
    }
    if !stdout.is_ascii() {
        return Err("non-ASCII build script output");
    }
    let text = core::str::from_utf8(stdout).map_err(|_| "invalid build script UTF-8")?;
    let max_settings = if scoped {
        SCOPED_UNIT_SETTINGS
    } else {
        MAX_UNIT_SETTINGS
    };
    let manifest_rel = unit_manifest_dir.trim_start_matches('/');
    let mut settings = Settings::default();
    let mut directives_applied = 0usize;
    for raw_line in text[..text.len() - 1].split('\n') {
        let field = if let Some(rest) = raw_line.strip_prefix("cargo::") {
            rest
        } else if let Some(rest) = raw_line.strip_prefix("cargo:") {
            rest
        } else {
            return Err("unsupported build script output");
        };
        if let Some(tracked) = field.strip_prefix("rerun-if-changed=") {
            if tracked.is_empty()
                || tracked.len() > 128
                || !is_valid_rel_path(tracked)
                || !tracked
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._-/".contains(&b))
            {
                return Err("invalid tracked build script path");
            }
            let exists = if manifest_rel.is_empty() {
                index.find(tracked).is_some()
                    || (scoped && !index.dir_files_joined(tracked, "/").is_empty())
            } else {
                let mut full = String::with_capacity(manifest_rel.len() + 1 + tracked.len());
                full.push_str(manifest_rel);
                full.push('/');
                full.push_str(tracked);
                index.find(&full).is_some()
                    || (scoped && !index.dir_files_joined(&full, "/").is_empty())
            };
            if !exists {
                return Err("missing tracked file in frozen package");
            }
            directives_applied += 1;
            continue;
        }
        if let Some(env_name) = field.strip_prefix("rerun-if-env-changed=") {
            if env_name.is_empty()
                || env_name.len() > 128
                || !(env_name.as_bytes()[0].is_ascii_alphabetic() || env_name.as_bytes()[0] == b'_')
                || !env_name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_')
            {
                return Err("invalid tracked env var");
            }
            directives_applied += 1;
            continue;
        }
        settings.record(field, max_settings)?;
        directives_applied += 1;
    }
    Ok(BuildScriptDelta {
        flags: settings.flags,
        env: settings.env,
        directives_applied,
    })
}

/// Harvests regular generated files written under `out/` inside a completed build-script
/// workspace, computing their SHA-256 digests and optionally mounting them as scoped
/// read-only inputs under `dest_out_dir_rel` inside the compiler workspace.
pub fn harvest_build_script_outputs(
    script_ws: &Workspace,
    dest_out_dir_rel: &str,
    mut dest_ws: Option<&mut Workspace>,
) -> Result<Vec<HarvestedOutput>> {
    let dest_rel = dest_out_dir_rel
        .trim_start_matches('/')
        .trim_end_matches('/');
    if !dest_rel.is_empty() && !is_valid_rel_path(dest_rel) {
        return Err("invalid destination OUT_DIR");
    }
    let mut harvested = Vec::new();
    let mut total_bytes = 0usize;
    for (path, data) in script_ws.iter() {
        let Some(sub) = path.strip_prefix("out/") else {
            continue;
        };
        if sub.is_empty() || !is_valid_rel_path(sub) {
            return Err("invalid build script output path");
        }
        if harvested.len() >= SCOPED_UNIT_GENERATED {
            return Err("too many build script generated files");
        }
        total_bytes = total_bytes
            .checked_add(data.len())
            .ok_or("build script generated files exceed limit")?;
        if total_bytes > MAX_BUILD_SCRIPT_OUT_BYTES {
            return Err("build script generated files exceed limit");
        }
        let target_path = if dest_rel.is_empty() {
            String::from(path)
        } else {
            let mut full = String::with_capacity(dest_rel.len() + 1 + sub.len());
            full.push_str(dest_rel);
            full.push('/');
            full.push_str(sub);
            full
        };
        let digest_bytes: Id = Sha256::digest(data).into();
        if let Some(ws) = dest_ws.as_deref_mut() {
            ws.insert_scoped_input(&target_path, data.to_vec())
                .map_err(|_| "failed to mount harvested build script output")?;
        }
        harvested.push(HarvestedOutput {
            path: target_path,
            sha256: digest_bytes,
            bytes: data.len(),
        });
    }
    Ok(harvested)
}

/// Reusable `String` pool for zero-allocation [`Plan::invocation_into_with_scratch`] sweeps across
/// compilation units with varying argument and environment counts.
#[derive(Debug, Default)]
pub struct InvocationScratch {
    arg_pool: Vec<String>,
    env_pool: Vec<(String, String)>,
}

impl InvocationScratch {
    /// Creates an empty scratch pool with zero initial heap allocations.
    pub const fn new() -> Self {
        Self {
            arg_pool: Vec::new(),
            env_pool: Vec::new(),
        }
    }
}
