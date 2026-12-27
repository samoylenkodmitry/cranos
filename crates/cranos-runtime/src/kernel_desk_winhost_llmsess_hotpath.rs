#![forbid(unsafe_code)]
//! Pure-safe, `#![no_std]`, zero-allocation hot-path helpers, fixed stack buffers, lookup tables,
//! and planners shared by CranOS's core live kernel subsystems (`desktop`, `win_agent_host`,
//! `llm_session`, `nvgpu_ui`, `warm_handoff`, and `svm_smp/pool`).

use alloc::string::String;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt::Write as _;

use cranos_boot_info::{MemoryKind, MemoryRegion};

use crate::focus_contract::HostWindowId;
use crate::mp_table::MAX_VM_VCPUS;
use crate::openai_sse::push_u64_dec;
use crate::vcpu_sched::InitialVcpuState;
use crate::vram_layout::push_utf8_stream_into;
use crate::warm_handoff::WarmHandoffError;

// ============================================================================
// Stack-Backed Copy Buffer & Shared vCPU Pool Helpers (`svm_smp/pool.rs`)
// ============================================================================

/// Fixed-capacity stack buffer for `Copy` items (`usize`, `u32`, `ApHandle`, callbacks) eliminating
/// transient heap `Vec` allocations inside hot scheduler locks and IPI loops.
#[derive(Clone, Copy)]
pub struct InlineCopyBuf<T: Copy, const N: usize> {
    data: [T; N],
    len: usize,
}

impl<T: Copy, const N: usize> InlineCopyBuf<T, N> {
    /// Creates an empty stack buffer initialized with placeholder `fill` (never read until pushed).
    #[inline]
    pub const fn new(fill: T) -> Self {
        Self {
            data: [fill; N],
            len: 0,
        }
    }

    /// Returns the number of populated items.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when zero items have been pushed.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Clears populated count to zero without touching backing capacity.
    #[inline]
    pub const fn clear(&mut self) {
        self.len = 0;
    }

    /// Appends `val`, returning `false` without panicking if capacity `N` is exhausted.
    #[inline]
    pub fn try_push(&mut self, val: T) -> bool {
        if self.len >= N {
            return false;
        }
        self.data[self.len] = val;
        self.len += 1;
        true
    }

    /// Appends up to remaining capacity from `items`, returning the count pushed.
    #[inline]
    pub fn extend_from_slice_capped(&mut self, items: &[T]) -> usize {
        let take = items.len().min(N.saturating_sub(self.len));
        self.data[self.len..self.len + take].copy_from_slice(&items[..take]);
        self.len += take;
        take
    }

    /// Borrows the populated slice.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        &self.data[..self.len]
    }
}

/// Projects `vcpu_count` into `&[InitialVcpuState]` (with vCPU 0 [`InitialVcpuState::Runnable`]
/// and secondaries [`InitialVcpuState::WaitingSipi`]) on the stack for `0..=MAX_VM_VCPUS`,
/// spilling to the heap only if a caller requests more than [`MAX_VM_VCPUS`] so validation
/// behavior stays bit-exact.
pub fn with_initial_vcpu_states<R>(
    vcpu_count: usize,
    f: impl FnOnce(&[InitialVcpuState]) -> R,
) -> R {
    if vcpu_count <= MAX_VM_VCPUS {
        let mut stack = [InitialVcpuState::WaitingSipi; MAX_VM_VCPUS];
        if vcpu_count > 0 {
            stack[0] = InitialVcpuState::Runnable;
        }
        return f(&stack[..vcpu_count]);
    }
    let mut spill = Vec::with_capacity(vcpu_count);
    spill.push(InitialVcpuState::Runnable);
    spill.resize(vcpu_count, InitialVcpuState::WaitingSipi);
    f(&spill)
}

/// Snapshot of shared AP vCPU pool telemetry for `/vm/status`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VcpuPoolStatsJsonView {
    /// Active non-draining pool workers.
    pub active_workers: usize,
    /// Pool workers currently executing a guest vCPU slice.
    pub busy_workers: usize,
    /// Active non-draining workers currently idle.
    pub idle_workers: usize,
    /// Active registered pooled VMs.
    pub pooled_vms: usize,
    /// Guest vCPUs currently runnable in the queue.
    pub runnable_vcpus: usize,
    /// Total preemptive slice yields recorded.
    pub preemptions: u64,
    /// Total vCPU wakeups processed.
    pub wakeups: u64,
    /// Total cross-AP migrations recorded.
    pub migrations: u64,
    /// Total microseconds pool APs spent running guest vCPUs.
    pub guest_us: u64,
    /// Total microseconds pool APs spent awake between slices.
    pub look_us: u64,
    /// Total times an idle pool worker slept after empty queue lookup.
    pub empty_looks: u64,
}

/// Appends `/vm/status` `vcpu_pool` JSON directly onto `out` without clearing existing bytes.
pub fn append_vcpu_pool_stats_json_into(out: &mut String, s: &VcpuPoolStatsJsonView) {
    out.reserve(256);
    out.push_str("{\"active_workers\":");
    push_u64_dec(out, s.active_workers as u64);
    out.push_str(",\"busy_workers\":");
    push_u64_dec(out, s.busy_workers as u64);
    out.push_str(",\"idle_workers\":");
    push_u64_dec(out, s.idle_workers as u64);
    out.push_str(",\"pooled_vms\":");
    push_u64_dec(out, s.pooled_vms as u64);
    out.push_str(",\"runnable_vcpus\":");
    push_u64_dec(out, s.runnable_vcpus as u64);
    out.push_str(",\"preemptions\":");
    push_u64_dec(out, s.preemptions);
    out.push_str(",\"wakeups\":");
    push_u64_dec(out, s.wakeups);
    out.push_str(",\"migrations\":");
    push_u64_dec(out, s.migrations);
    out.push_str(",\"guest_us\":");
    push_u64_dec(out, s.guest_us);
    out.push_str(",\"look_us\":");
    push_u64_dec(out, s.look_us);
    out.push_str(",\"empty_looks\":");
    push_u64_dec(out, s.empty_looks);
    out.push('}');
}

/// Replaces `out` with `/vm/status` `vcpu_pool` JSON without `core::fmt`.
#[inline]
pub fn write_vcpu_pool_stats_json_into(out: &mut String, s: &VcpuPoolStatsJsonView) {
    out.clear();
    append_vcpu_pool_stats_json_into(out, s);
}

// ============================================================================
// Windows Agent Window Link Table (O(1) MRU + O(log N) Sorted Index)
// ============================================================================

/// Bidirectional link between a Windows agent `local_win_id` and compositor `HostWindowId`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WinLinkEntry {
    /// Guest-assigned local window identifier.
    pub local_win_id: u32,
    /// Host compositor window identifier.
    pub host_id: HostWindowId,
    /// Cryptographic window binding token validated on every event.
    pub host_token: u64,
}

/// Sorted window link table providing zero-allocation contiguous scanning for small desktop
/// window counts (`<= 16`) and `O(log N)` binary search at larger counts (`> 16`).
#[derive(Clone, Debug, Default)]
pub struct WinLinkTable {
    entries: Vec<WinLinkEntry>,
}

impl WinLinkTable {
    /// Creates an empty window link table.
    #[inline]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Returns the number of mapped windows.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no windows are mapped.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Borrows all mapped links sorted by `local_win_id`.
    #[inline]
    pub fn as_slice(&self) -> &[WinLinkEntry] {
        &self.entries
    }

    /// Clears all entries while preserving backing capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Drains all entries out of the table while preserving backing capacity.
    #[inline]
    pub fn drain_all(&mut self) -> alloc::vec::Drain<'_, WinLinkEntry> {
        self.entries.drain(..)
    }

    /// Resolves `(local_win_id, host_token)` to [`HostWindowId`] using single-array contiguous
    /// scan for `<= 16` windows and `O(log N)` binary search above 16 windows.
    #[inline]
    pub fn lookup_host_id(&self, local_win_id: u32, host_token: u64) -> Option<HostWindowId> {
        let entry = if self.entries.len() <= 16 {
            self.entries
                .iter()
                .find(|e| e.local_win_id == local_win_id)?
        } else {
            let idx = self
                .entries
                .binary_search_by_key(&local_win_id, |e| e.local_win_id)
                .ok()?;
            &self.entries[idx]
        };
        (entry.host_token == host_token).then_some(entry.host_id)
    }

    /// Inserts `entry` or updates the existing entry matching `entry.local_win_id`.
    pub fn insert_or_replace(&mut self, entry: WinLinkEntry) {
        match self
            .entries
            .binary_search_by_key(&entry.local_win_id, |e| e.local_win_id)
        {
            Ok(idx) => self.entries[idx] = entry,
            Err(idx) => self.entries.insert(idx, entry),
        }
    }

    /// Finds the link matching `host_id` by scanning the compact sorted entries.
    #[inline]
    pub fn find_by_host(&self, host_id: HostWindowId) -> Option<WinLinkEntry> {
        self.entries.iter().find(|e| e.host_id == host_id).copied()
    }

    /// Removes the first entry matching `host_id`, preserving sorted order and returning it.
    pub fn remove_first_by_host(&mut self, host_id: HostWindowId) -> Option<WinLinkEntry> {
        let idx = self.entries.iter().position(|e| e.host_id == host_id)?;
        Some(self.entries.remove(idx))
    }

    /// Removes every entry matching `host_id` while preserving sorted order.
    pub fn remove_all_by_host(&mut self, host_id: HostWindowId) {
        self.entries.retain(|e| e.host_id != host_id);
    }
}

// ============================================================================
// Desktop Helpers: Dir Comparator, In-Place String Ops & Terminal Line Ring
// ============================================================================

#[inline]
fn cmp_ascii_case_insensitive_bytes(a: &[u8], b: &[u8]) -> Ordering {
    let min_len = a.len().min(b.len());
    let mut i = 0usize;
    while i + 8 <= min_len {
        let aw = &a[i..i + 8];
        let bw = &b[i..i + 8];
        if aw == bw {
            i += 8;
            continue;
        }
        for k in 0..8 {
            let ca = aw[k].to_ascii_lowercase();
            let cb = bw[k].to_ascii_lowercase();
            if ca != cb {
                return ca.cmp(&cb);
            }
        }
        i += 8;
    }
    while i < min_len {
        if a[i] != b[i] {
            let ca = a[i].to_ascii_lowercase();
            let cb = b[i].to_ascii_lowercase();
            if ca != cb {
                return ca.cmp(&cb);
            }
        }
        i += 1;
    }
    a.len().cmp(&b.len())
}

/// Orders directory entries cleanly (directories first, non-dotfiles before dotfiles, ASCII
/// case-insensitive alphabetical order, exact byte tie-break) with zero iterator adapter churn.
#[inline]
pub fn cmp_dir_entry_meta(a_is_dir: bool, a_name: &str, b_is_dir: bool, b_name: &str) -> Ordering {
    b_is_dir
        .cmp(&a_is_dir)
        .then_with(|| a_name.starts_with('.').cmp(&b_name.starts_with('.')))
        .then_with(|| cmp_ascii_case_insensitive_bytes(a_name.as_bytes(), b_name.as_bytes()))
        .then_with(|| a_name.cmp(b_name))
}

/// Strips zero or more leading occurrences of `pat` from `s` in place without allocating a new
/// `String` (matching `String::from(s.trim_start_matches(pat))`).
#[inline]
pub fn strip_prefix_repeated_in_place(s: &mut String, pat: &str) -> usize {
    if pat.is_empty() {
        return 0;
    }
    let trimmed_len = s.trim_start_matches(pat).len();
    let strip_bytes = s.len() - trimmed_len;
    if strip_bytes > 0 {
        s.drain(..strip_bytes);
    }
    strip_bytes
}

/// Prepends `prefix` to an owned `String` in place, avoiding duplicate allocation+free churn.
#[inline]
pub fn prepend_str_in_place(s: &mut String, prefix: &str) {
    if !prefix.is_empty() {
        s.insert_str(0, prefix);
    }
}

/// Trims leading and trailing Unicode whitespace from `s` in place with zero heap allocations.
#[inline]
pub fn trim_string_in_place(s: &mut String) {
    let end = s.trim_end().len();
    if end == 0 {
        s.clear();
        return;
    }
    s.truncate(end);
    let start = s.len() - s.trim_start().len();
    if start > 0 {
        s.drain(..start);
    }
}

/// Formats CranScript run completion directly onto `output` without cloning or copying `output`.
pub fn append_cranscript_result_into(output: &mut String, return_val: &str, elapsed_us: u64) {
    output.reserve(return_val.len() + 32);
    if !output.is_empty() && !output.ends_with('\n') {
        output.push('\n');
    }
    output.push_str("=> ");
    output.push_str(return_val);
    output.push_str(" (");
    push_u64_dec(output, elapsed_us);
    output.push_str(" us)");
}

#[inline]
fn push_one_bounded_line<T>(
    lines: &mut Vec<T>,
    cap: usize,
    kind: u8,
    text: String,
    text_mut: &impl Fn(&mut T) -> &mut String,
    kind_mut: &impl Fn(&mut T) -> &mut u8,
    new_item: &impl Fn(String, u8) -> T,
) {
    if cap == 0 {
        lines.clear();
        return;
    }
    if lines.len() < cap {
        lines.push(new_item(text, kind));
        return;
    }
    if lines.len() > cap {
        let drop_n = lines.len() - cap;
        lines.drain(..drop_n);
    }
    lines.rotate_left(1);
    let slot = &mut lines[cap - 1];
    *kind_mut(slot) = kind;
    let dst = text_mut(slot);
    if text.capacity() > dst.capacity() {
        *dst = text;
    } else {
        dst.clear();
        dst.push_str(&text);
    }
}

#[inline]
fn push_one_bounded_str<T>(
    lines: &mut Vec<T>,
    cap: usize,
    kind: u8,
    text: &str,
    text_mut: &impl Fn(&mut T) -> &mut String,
    kind_mut: &impl Fn(&mut T) -> &mut u8,
    new_item: &impl Fn(String, u8) -> T,
) {
    if cap == 0 {
        lines.clear();
        return;
    }
    if lines.len() < cap {
        lines.push(new_item(String::from(text), kind));
        return;
    }
    if lines.len() > cap {
        let drop_n = lines.len() - cap;
        lines.drain(..drop_n);
    }
    lines.rotate_left(1);
    let slot = &mut lines[cap - 1];
    *kind_mut(slot) = kind;
    let dst = text_mut(slot);
    dst.clear();
    dst.push_str(text);
}

/// Appends single-line or `\r`/`\n`-split terminal output into `lines` capped at `cap` entries,
/// recycling oldest `String` allocations in-place once full instead of reallocating and draining.
pub fn push_bounded_lines<T>(
    lines: &mut Vec<T>,
    cap: usize,
    kind: u8,
    text: String,
    text_mut: impl Fn(&mut T) -> &mut String,
    kind_mut: impl Fn(&mut T) -> &mut u8,
    new_item: impl Fn(String, u8) -> T,
) {
    if !text.is_empty() && !text.as_bytes().iter().any(|&b| b == b'\n' || b == b'\r') {
        push_one_bounded_line(lines, cap, kind, text, &text_mut, &kind_mut, &new_item);
    } else {
        for ln in text.lines() {
            push_one_bounded_str(lines, cap, kind, ln, &text_mut, &kind_mut, &new_item);
        }
    }
}

// ============================================================================
// LLM Session Helpers: Lazy-Reserve UTF-8 Stream, DFlash2 Hysteresis, KV Plan
// ============================================================================

/// Appends decoded token bytes into `out` via [`push_utf8_stream_into`], pre-reserving at least
/// `min_reserve` bytes ONLY when `out` will receive visible UTF-8 output (allocating 0 bytes
/// while incomplete multi-byte sequences stay buffered in `pending`).
pub fn push_utf8_stream_with_min_reserve_into(
    pending: &mut Vec<u8>,
    bytes: &[u8],
    out: &mut String,
    min_reserve: usize,
) {
    if pending.is_empty() {
        if bytes.is_empty() {
            return;
        }
        match core::str::from_utf8(bytes) {
            Ok(valid) => {
                if valid.is_empty() {
                    return;
                }
                if out.capacity() - out.len() < bytes.len()
                    && out.capacity() < out.len().saturating_add(min_reserve)
                {
                    out.reserve(bytes.len().max(min_reserve));
                }
                out.push_str(valid);
                return;
            }
            Err(e) => {
                let emits = e.valid_up_to() > 0 || e.error_len().is_some();
                if !emits {
                    pending.extend_from_slice(bytes);
                    return;
                }
                if out.capacity() < out.len().saturating_add(min_reserve) {
                    out.reserve(bytes.len().max(min_reserve));
                }
            }
        }
    } else if !bytes.is_empty() && out.capacity() < out.len().saturating_add(min_reserve) {
        out.reserve(bytes.len().saturating_add(pending.len()).max(min_reserve));
    }
    push_utf8_stream_into(pending, bytes, out);
}

/// Hysteresis state tracking DFlash2 speculative block-diffusion acceptance windows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DflashAdaptiveState {
    /// Draft tokens accumulated in the current measurement window.
    pub win_drafted: u32,
    /// Draft tokens accepted in the current measurement window.
    pub win_accepted: u32,
    /// Remaining verify steps to pause drafting after severe collapse.
    pub cooldown: u8,
    /// Active adaptive draft cap (`0` means full hardware default cap).
    pub dyn_draft: u8,
}

impl DflashAdaptiveState {
    /// Clears all counters and cooldowns cleanly between chat turns.
    #[inline]
    pub const fn reset(&mut self) {
        self.win_drafted = 0;
        self.win_accepted = 0;
        self.cooldown = 0;
        self.dyn_draft = 0;
    }

    /// Updates DFlash2 adaptive draft depth and cooldown windows after verifying `draft_len`
    /// proposed tokens with `accepted` matches.
    #[inline]
    pub fn record_batch(&mut self, adaptive: bool, draft_len: usize, accepted: usize) {
        self.win_drafted += draft_len as u32;
        self.win_accepted += accepted as u32;
        if adaptive {
            if self.win_drafted >= 20 {
                let acc = self.win_accepted;
                let dft = self.win_drafted;
                if acc * 5 < dft {
                    self.cooldown = 12;
                    self.dyn_draft = 4;
                } else if acc * 100 < dft * 35 {
                    self.dyn_draft = 4;
                } else if acc * 100 >= dft * 45 {
                    self.dyn_draft = 0;
                }
                self.win_drafted = 0;
                self.win_accepted = 0;
            }
        } else if self.win_drafted >= 28 {
            if self.win_accepted * 4 < self.win_drafted {
                self.cooldown = 16;
            }
            self.win_drafted = 0;
            self.win_accepted = 0;
        }
    }

    /// Consumes one cooldown tick if cooling down, otherwise computes the effective max draft
    /// length bounded by remaining tokens and context headroom.
    #[inline]
    pub fn next_max_draft(
        &mut self,
        adaptive: bool,
        hw_cap: usize,
        remaining: usize,
        max_ctx_left: usize,
    ) -> usize {
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return 0;
        }
        let eff_cap = if adaptive && self.dyn_draft > 0 {
            hw_cap.min(self.dyn_draft as usize)
        } else {
            hw_cap
        };
        remaining.min(max_ctx_left).min(eff_cap)
    }
}

/// Action chosen for OpenAI multi-turn KV cache prefix management.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvPrefixPlan {
    /// Append strictly after `lcp` matched tokens without mutating existing KV entries.
    ExactExtend { lcp: usize },
    /// Rewind CPU attention-only cache back to `lcp` and prefill only suffix tokens.
    CpuRewind { lcp: usize },
    /// Reset KV cache and keep at most `keep_tokens` trailing prompt tokens within `max_ctx - 1`.
    ResetAndKeep { keep_tokens: usize },
}

/// Selects the optimal fail-closed KV cache reuse strategy for an OpenAI chat prompt.
#[inline]
pub fn plan_kv_prefix_reuse(
    kv_len: usize,
    state_pos: usize,
    full_len: usize,
    max_ctx: usize,
    lcp: usize,
    same_loopcd: bool,
    cpu_rewind_supported: bool,
) -> KvPrefixPlan {
    if kv_len > 0 && kv_len == state_pos && full_len < max_ctx {
        if same_loopcd && lcp == kv_len {
            return KvPrefixPlan::ExactExtend { lcp };
        }
        if cpu_rewind_supported && lcp > 0 && lcp < kv_len {
            return KvPrefixPlan::CpuRewind { lcp };
        }
    }
    KvPrefixPlan::ResetAndKeep {
        keep_tokens: full_len.min(max_ctx.saturating_sub(1)),
    }
}

// ============================================================================
// GPU UI Present Clipping, Scratch Budgeting & Benchmark Rate Math (`nvgpu_ui`)
// ============================================================================

/// Clipped VRAM->GOP rectangle transfer geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramRectPlan {
    /// Clipped destination X offset in GOP pixels.
    pub dst_x: u32,
    /// Clipped destination Y offset in GOP pixels.
    pub dst_y: u32,
    /// Clipped copy width in pixels (`> 0`).
    pub cw: u32,
    /// Clipped copy height in pixels (`> 0`).
    pub ch: u32,
}

/// Validates and clips a VRAM-to-GOP rectangle blit against live framebuffer dimensions.
#[inline]
pub fn plan_vram_rect_extent(
    dst_x: u32,
    dst_y: u32,
    width: u32,
    height: u32,
    fb_w: u32,
    fb_h: u32,
) -> Result<VramRectPlan, &'static str> {
    if dst_x >= fb_w || dst_y >= fb_h {
        return Err("present rectangle outside GOP display bounds");
    }
    let cw = width.min(fb_w - dst_x);
    let ch = height.min(fb_h - dst_y);
    if cw == 0 || ch == 0 {
        return Err("empty present rectangle");
    }
    Ok(VramRectPlan {
        dst_x,
        dst_y,
        cw,
        ch,
    })
}

/// Pre-validated intermediate GOP scratch plan for separable UI frost passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrostScratchPlan {
    /// Top inclusive Y coordinate expanded by blur radius and clamped to `bound_y0`.
    pub hy0: u32,
    /// Total height in pixels processed by the horizontal frost pass (`> 0`).
    pub hh: u32,
    /// Scratch bytes required (`vw * hh * 4`).
    pub scratch_need: u64,
}

/// Plans horizontal scratch band geometry for `frost_vram_rect`, returning `Ok(None)` for empty
/// bands and `Err((scratch_need, scratch_bytes))` when `scratch_bytes` is exceeded.
#[inline]
pub fn plan_frost_scratch(
    dst_y: u32,
    vh: u32,
    bound_y0: u32,
    bound_y1: u32,
    vw: u32,
    radius: u8,
    scratch_bytes: u64,
) -> Result<Option<FrostScratchPlan>, (u64, u64)> {
    let r = u32::from(radius);
    let hy0 = dst_y.saturating_sub(r).max(bound_y0);
    let hy1 = dst_y.saturating_add(vh).saturating_add(r).min(bound_y1);
    let hh = hy1.saturating_sub(hy0);
    if hh == 0 {
        return Ok(None);
    }
    let scratch_need = (vw as u64).saturating_mul(hh as u64).saturating_mul(4);
    if scratch_need > scratch_bytes {
        return Err((scratch_need, scratch_bytes));
    }
    Ok(Some(FrostScratchPlan {
        hy0,
        hh,
        scratch_need,
    }))
}

/// Pre-validated rectangle span for separable UI glass blur passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlassBlurPlan {
    /// Clipped rectangle width (`> 0`).
    pub rw: u32,
    /// Clipped rectangle height (`> 0`).
    pub rh: u32,
    /// Required scratch buffer bytes (`rw * rh * 4`).
    pub need: u64,
}

/// Validation failure returned by [`plan_glass_blur_rect`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GlassBlurPlanError {
    /// Rectangle origin is outside display bounds or extent is zero.
    OutOfBounds,
    /// Clipped region exceeds available GOP scratch memory.
    ScratchTooSmall {
        rw: u32,
        rh: u32,
        need: u64,
        cap: u64,
    },
}

/// Clips and validates glass blur extent against framebuffer dimensions and GOP scratch capacity.
#[inline]
pub fn plan_glass_blur_rect(
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    fb_w: u32,
    fb_h: u32,
    scratch_bytes: u64,
) -> Result<GlassBlurPlan, GlassBlurPlanError> {
    if x >= fb_w || y >= fb_h || w == 0 || h == 0 {
        return Err(GlassBlurPlanError::OutOfBounds);
    }
    let rw = w.min(fb_w - x);
    let rh = h.min(fb_h - y);
    let need = (rw as u64).saturating_mul(rh as u64).saturating_mul(4);
    if need > scratch_bytes {
        return Err(GlassBlurPlanError::ScratchTooSmall {
            rw,
            rh,
            need,
            cap: scratch_bytes,
        });
    }
    Ok(GlassBlurPlan { rw, rh, need })
}

/// Computed CPU present benchmark bandwidth & speedup metrics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UiBenchCpuRates {
    /// Scalar BAR1 throughput in MB/s (`10^6 B/s` relative to microseconds).
    pub scalar_mbs: u64,
    /// AVX2 write-combining throughput in MB/s.
    pub avx2_mbs: u64,
    /// Fixed-point tenths speedup (`scalar_us * 10 / avx2_us`).
    pub speedup_avx2_x10: u64,
}

/// Computes overflow-safe integer CPU UI present throughput metrics for `/gpu/ui_bench`.
#[inline]
pub fn compute_ui_bench_cpu_rates(bytes: u64, scalar_us: u64, avx2_us: u64) -> UiBenchCpuRates {
    let to_mbs = |us: u64| ((bytes as u128) / (us.max(1) as u128)) as u64;
    UiBenchCpuRates {
        scalar_mbs: to_mbs(scalar_us),
        avx2_mbs: to_mbs(avx2_us),
        speedup_avx2_x10: (scalar_us.saturating_mul(10)) / avx2_us.max(1),
    }
}

/// Computed GPU DMA and shader throughput metrics for `/gpu/ui_bench`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UiBenchGpuRates {
    /// Mean DMA copy duration in microseconds (`>= 1`).
    pub dma_us: u64,
    /// DMA throughput in MB/s.
    pub dma_mbs: u64,
    /// Fixed-point tenths speedup over CPU scalar (`scalar_us * 10 / dma_us`).
    pub speedup_dma_x10: u64,
    /// Mean shader render duration in microseconds (`>= 1`).
    pub aurora_us: u64,
    /// Shader frame rate in FPS.
    pub aurora_fps: u64,
    /// Shader bandwidth in fixed-point tenths of GB/s.
    pub aurora_gbs_x10: u64,
}

/// Computes overflow-safe integer GPU DMA and aurora shader metrics for `/gpu/ui_bench`.
#[inline]
pub fn compute_ui_bench_gpu_rates(
    bytes: u64,
    scalar_us: u64,
    iters_dma: u64,
    dt_dma_ns: u64,
    iters_aurora: u64,
    dt_aurora_ns: u64,
) -> UiBenchGpuRates {
    let d_ns = dt_dma_ns.max(1) as u128;
    let a_ns = dt_aurora_ns.max(1) as u128;
    let dma_n = iters_dma.max(1) as u128;
    let aur_n = iters_aurora.max(1) as u128;
    let dma_us = (dt_dma_ns / (iters_dma.max(1) * 1000)).max(1);
    let dma_mbs = ((bytes as u128) * dma_n * 1000 / d_ns) as u64;
    let speedup_dma_x10 = (scalar_us.saturating_mul(10)) / dma_us.max(1);
    let aurora_us = (dt_aurora_ns / (iters_aurora.max(1) * 1000)).max(1);
    let aurora_fps = (aur_n * 1_000_000_000 / a_ns) as u64;
    let aurora_gbs_x10 = ((bytes as u128) * aur_n * 10 / a_ns) as u64;
    UiBenchGpuRates {
        dma_us,
        dma_mbs,
        speedup_dma_x10,
        aurora_us,
        aurora_fps,
        aurora_gbs_x10,
    }
}

// ============================================================================
// Warm Handoff Error Formatting & Memory Map Geometry Helpers (`warm_handoff`)
// ============================================================================

/// Appends the formatted [`WarmHandoffError`] message directly onto `out` without allocating
/// an intermediate `ToString` buffer.
#[inline]
pub fn append_warm_handoff_error_string_into(out: &mut String, err: &WarmHandoffError) {
    out.reserve(96);
    let _ = write!(out, "{err}");
}

/// Formats [`WarmHandoffError`] into a single pre-sized `String` without `ToString`.
#[inline]
pub fn format_warm_handoff_error_string(err: &WarmHandoffError) -> String {
    let mut out = String::with_capacity(96);
    append_warm_handoff_error_string_into(&mut out, err);
    out
}

/// Computes `(usable_ram_bytes, max_phys_addr)` across `regions` and `[fb_start, fb_start + fb_size)`
/// in a single linear pass.
#[inline]
pub fn usable_ram_bytes_and_max_phys(
    regions: &[MemoryRegion],
    fb_start: u64,
    fb_size: u64,
) -> (u64, u64) {
    let mut usable = 0u64;
    let mut max_phys = fb_start.saturating_add(fb_size);
    for r in regions {
        if r.kind == MemoryKind::Usable && r.note == 0 {
            usable = usable.saturating_add(r.len);
        }
        max_phys = max_phys.max(r.start.saturating_add(r.len));
    }
    (usable, max_phys)
}

/// Computes the Slot B trial watchdog duration preserved across a warm handoff.
#[inline]
pub fn effective_trial_watchdog_secs(
    prev_trial_watchdog_tagged: u32,
    trial_boot: u8,
    default_secs: u32,
) -> u32 {
    if trial_boot == 0 {
        return 0;
    }
    let prev = cranos_boot_info::watchdog::decode_trial_watchdog_word(prev_trial_watchdog_tagged);
    if prev > 0 { prev } else { default_secs }
}
