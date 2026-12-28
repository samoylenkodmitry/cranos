//! Pure-safe (`#![forbid(unsafe_code)]`), `#![no_std]` zero-allocation hot-path helpers shared
//! across `cranos-kernel` (`wgpu_custom`, `vulkan_host`, `gpu_bridge`, `live_window`) and host
//! differential/benchmark suites.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::{self, Write as _};

use crate::focus_contract::{HostWindowId, ModalScope, RunId, WindowKind, is_v2_focus_eligible};
use crate::live_surface_batch::SmallCopyBatch;
use crate::wgpu_batch::semantic_entry_key_into;
use crate::wgsl_pipeline::json_escape_into;

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";
const INLINE_NODE_SCRATCH: usize = 64;

/// Copy-only Wire ABI v2 focus-graph node carrying zero heap `String` fields so pointer clicks,
/// modal redirection, minimize/restore grouping, and 60 Hz frame sync execute with zero allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct V2FocusNode {
    pub host_id: HostWindowId,
    pub session_id: u64,
    pub run_id: RunId,
    pub parent_host_id: Option<HostWindowId>,
    pub kind: WindowKind,
    pub modal_scope: ModalScope,
    pub hidden: bool,
}

impl V2FocusNode {
    /// Empty sentinel node for zero-cost stack array initialization.
    pub const EMPTY: Self = Self {
        host_id: HostWindowId(0),
        session_id: 0,
        run_id: RunId(0),
        parent_host_id: None,
        kind: WindowKind::Normal,
        modal_scope: ModalScope::None,
        hidden: true,
    };
}

/// Returns `true` when `node` represents an ordinary top-level Dock task window.
#[inline]
pub const fn is_dock_eligible_node(node: &V2FocusNode) -> bool {
    matches!(node.kind, WindowKind::Normal)
        || (matches!(node.kind, WindowKind::Dialog)
            && node.parent_host_id.is_none()
            && matches!(node.modal_scope, ModalScope::None))
}

#[inline]
const fn direct_owner_of_node(win: &V2FocusNode) -> Option<HostWindowId> {
    match win.modal_scope {
        ModalScope::Window(owner) if owner.0 != win.host_id.0 => Some(owner),
        _ => match win.parent_host_id {
            Some(p) if p.0 != win.host_id.0 => Some(p),
            _ => None,
        },
    }
}

#[inline]
fn node_visible(w: &V2FocusNode, exclude_hidden_all: bool, skip_session: Option<u64>) -> bool {
    (!exclude_hidden_all || !w.hidden) && skip_session.is_none_or(|sid| w.session_id != sid)
}

#[inline]
fn find_node(
    windows: &[V2FocusNode],
    id: HostWindowId,
    exclude_hidden_all: bool,
    skip_session: Option<u64>,
) -> Option<(usize, &V2FocusNode)> {
    windows
        .iter()
        .enumerate()
        .find(|(_, w)| w.host_id == id && node_visible(w, exclude_hidden_all, skip_session))
}

struct SmallNodeIdBuf {
    inline: [HostWindowId; INLINE_NODE_SCRATCH],
    inline_len: usize,
    spill: Vec<HostWindowId>,
}

impl SmallNodeIdBuf {
    const fn new() -> Self {
        Self {
            inline: [HostWindowId(0); INLINE_NODE_SCRATCH],
            inline_len: 0,
            spill: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.inline_len = 0;
        self.spill.clear();
    }

    fn push(&mut self, id: HostWindowId) {
        if self.inline_len < INLINE_NODE_SCRATCH {
            self.inline[self.inline_len] = id;
            self.inline_len += 1;
        } else {
            self.spill.push(id);
        }
    }

    fn contains(&self, id: HostWindowId) -> bool {
        self.inline[..self.inline_len].contains(&id) || self.spill.contains(&id)
    }

    fn last(&self) -> Option<HostWindowId> {
        if !self.spill.is_empty() {
            self.spill.last().copied()
        } else if self.inline_len > 0 {
            Some(self.inline[self.inline_len - 1])
        } else {
            None
        }
    }

    fn iter(&self) -> impl Iterator<Item = HostWindowId> + '_ {
        self.inline[..self.inline_len]
            .iter()
            .copied()
            .chain(self.spill.iter().copied())
    }

    fn copy_to_vec(&self, out: &mut Vec<HostWindowId>) {
        out.clear();
        out.extend_from_slice(&self.inline[..self.inline_len]);
        out.extend_from_slice(&self.spill);
    }
}

fn collect_node_owner_chain(
    windows: &[V2FocusNode],
    focused: Option<HostWindowId>,
    exclude_hidden_all: bool,
    skip_session: Option<u64>,
    visited: &mut SmallNodeIdBuf,
    chain: &mut SmallNodeIdBuf,
) {
    visited.clear();
    chain.clear();
    let Some(mut cur) = focused else {
        return;
    };
    visited.push(cur);
    for _ in 0..windows.len() {
        let Some((_, win)) = find_node(windows, cur, exclude_hidden_all, skip_session) else {
            break;
        };
        let Some(owner) = direct_owner_of_node(win) else {
            break;
        };
        if visited.contains(owner) {
            break;
        }
        visited.push(owner);
        chain.push(owner);
        cur = owner;
    }
}

/// Captures the ordered owner chain of `focused` into `out` without cloning `String` metadata.
#[inline]
pub fn capture_focused_owner_chain_nodes_into(
    windows: &[V2FocusNode],
    focused: Option<HostWindowId>,
    out: &mut Vec<HostWindowId>,
) {
    let mut visited = SmallNodeIdBuf::new();
    let mut chain = SmallNodeIdBuf::new();
    collect_node_owner_chain(windows, focused, false, None, &mut visited, &mut chain);
    chain.copy_to_vec(out);
}

fn top_owner_of_node(
    windows: &[V2FocusNode],
    id: HostWindowId,
    visited: &mut SmallNodeIdBuf,
    chain: &mut SmallNodeIdBuf,
) -> HostWindowId {
    collect_node_owner_chain(windows, Some(id), false, None, visited, chain);
    chain.last().unwrap_or(id)
}

/// Collects the connected minimize/restore group for `target` into a stack-first [`SmallCopyBatch`].
#[inline]
pub fn window_group_nodes_small<const N: usize>(
    windows: &[V2FocusNode],
    target: HostWindowId,
) -> SmallCopyBatch<HostWindowId, N> {
    let mut out = SmallCopyBatch::new();
    let Some(target) = windows.iter().find(|w| w.host_id == target) else {
        return out;
    };
    let mut visited = SmallNodeIdBuf::new();
    let mut chain = SmallNodeIdBuf::new();
    let same_program =
        |w: &V2FocusNode| w.session_id == target.session_id && w.run_id == target.run_id;
    let blocked = windows
        .iter()
        .any(|w| same_program(w) && w.modal_scope == ModalScope::Run(target.run_id));
    let owner = top_owner_of_node(windows, target.host_id, &mut visited, &mut chain);
    for w in windows {
        if (blocked && same_program(w))
            || top_owner_of_node(windows, w.host_id, &mut visited, &mut chain) == owner
        {
            out.push(w.host_id);
        }
    }
    out
}

fn resolve_blocking_modal_nodes_filtered(
    windows: &[V2FocusNode],
    target: HostWindowId,
    exclude_hidden_all: bool,
    skip_session: Option<u64>,
) -> HostWindowId {
    let mut cur = target;
    let mut visited = SmallNodeIdBuf::new();
    let mut chain_visited = SmallNodeIdBuf::new();
    let mut cur_chain = SmallNodeIdBuf::new();
    visited.push(cur);

    for _ in 0..windows.len() {
        let Some((_, cur_win)) = find_node(windows, cur, exclude_hidden_all, skip_session) else {
            break;
        };
        collect_node_owner_chain(
            windows,
            Some(cur),
            exclude_hidden_all,
            skip_session,
            &mut chain_visited,
            &mut cur_chain,
        );

        let active_run_modal_idx = core::iter::once(cur)
            .chain(cur_chain.iter())
            .filter_map(|id| {
                windows.iter().enumerate().find_map(|(idx, w)| {
                    (w.host_id == id
                        && node_visible(w, exclude_hidden_all, skip_session)
                        && w.session_id == cur_win.session_id
                        && w.modal_scope == ModalScope::Run(cur_win.run_id))
                    .then_some(idx)
                })
            })
            .max();

        let next = windows
            .iter()
            .enumerate()
            .rev()
            .find(|&(cand_idx, cand)| {
                if cand.hidden
                    || !node_visible(cand, exclude_hidden_all, skip_session)
                    || visited.contains(cand.host_id)
                {
                    return false;
                }
                match cand.modal_scope {
                    ModalScope::None => false,
                    ModalScope::Window(owner) => owner == cur,
                    ModalScope::Run(run) => {
                        if cand.session_id != cur_win.session_id || run != cur_win.run_id {
                            return false;
                        }
                        if cur_chain.contains(cand.host_id) {
                            return false;
                        }
                        match active_run_modal_idx {
                            Some(run_idx) => cand_idx > run_idx,
                            None => true,
                        }
                    }
                }
            })
            .map(|(_, cand)| cand.host_id);
        let Some(modal_id) = next else {
            break;
        };
        visited.push(modal_id);
        cur = modal_id;
    }
    cur
}

/// Resolves the topmost active modal blocking `target` over compact `Copy` [`V2FocusNode`]s.
#[inline]
pub fn resolve_blocking_modal_nodes(windows: &[V2FocusNode], target: HostWindowId) -> HostWindowId {
    resolve_blocking_modal_nodes_filtered(windows, target, false, None)
}

fn topmost_v2_window_nodes_impl(
    windows: &[V2FocusNode],
    skip_session: Option<u64>,
) -> Option<HostWindowId> {
    let top = windows
        .iter()
        .rev()
        .find(|w| node_visible(w, true, skip_session) && is_v2_focus_eligible(w.kind))?;
    Some(resolve_blocking_modal_nodes_filtered(
        windows,
        top.host_id,
        true,
        skip_session,
    ))
}

/// Returns the highest visible focus-eligible window or its blocking modal over compact nodes.
#[inline]
pub fn topmost_v2_window_nodes(windows: &[V2FocusNode]) -> Option<HostWindowId> {
    topmost_v2_window_nodes_impl(windows, None)
}

fn resolve_v2_focus_after_sync_nodes_impl(
    windows: &[V2FocusNode],
    skip_session: Option<u64>,
    prev_focused: Option<HostWindowId>,
    prev_owner_chain: &[HostWindowId],
    newly_mapped: &[HostWindowId],
) -> Option<HostWindowId> {
    let prev_survives = prev_focused.is_some_and(|prev| {
        find_node(windows, prev, true, skip_session)
            .is_some_and(|(_, w)| is_v2_focus_eligible(w.kind))
    });

    if let Some(&new_id) = newly_mapped.iter().rev().find(|&&id| {
        let Some((_, w)) = find_node(windows, id, true, skip_session) else {
            return false;
        };
        match w.kind {
            WindowKind::Normal => true,
            WindowKind::Dialog => match w.modal_scope {
                ModalScope::Window(owner) if owner != w.host_id => {
                    prev_focused == Some(owner) || prev_owner_chain.contains(&owner)
                }
                ModalScope::Run(run) => {
                    let owner_matches = w.parent_host_id.is_some_and(|owner| {
                        prev_focused == Some(owner) || prev_owner_chain.contains(&owner)
                    });
                    let run_matches = prev_focused
                        .into_iter()
                        .chain(prev_owner_chain.iter().copied())
                        .any(|anc| {
                            find_node(windows, anc, true, skip_session).is_some_and(|(_, aw)| {
                                aw.session_id == w.session_id && aw.run_id == run
                            })
                        });
                    owner_matches || run_matches
                }
                _ => match w.parent_host_id.filter(|&p| p != w.host_id) {
                    None => true,
                    Some(owner) => prev_focused == Some(owner) || prev_owner_chain.contains(&owner),
                },
            },
            WindowKind::Popup | WindowKind::Tooltip => false,
        }
    }) {
        return Some(resolve_blocking_modal_nodes_filtered(
            windows,
            new_id,
            true,
            skip_session,
        ));
    }

    let prev = prev_focused?;
    if prev_survives {
        return Some(resolve_blocking_modal_nodes_filtered(
            windows,
            prev,
            true,
            skip_session,
        ));
    }

    for &owner in prev_owner_chain {
        if find_node(windows, owner, true, skip_session)
            .is_some_and(|(_, w)| is_v2_focus_eligible(w.kind))
        {
            return Some(resolve_blocking_modal_nodes_filtered(
                windows,
                owner,
                true,
                skip_session,
            ));
        }
    }

    topmost_v2_window_nodes_impl(windows, skip_session)
}

/// Resolves the next focused v2 window after sync using compact `Copy` [`V2FocusNode`]s.
#[inline]
pub fn resolve_v2_focus_after_sync_nodes(
    windows: &[V2FocusNode],
    prev_focused: Option<HostWindowId>,
    prev_owner_chain: &[HostWindowId],
    newly_mapped: &[HostWindowId],
) -> Option<HostWindowId> {
    resolve_v2_focus_after_sync_nodes_impl(
        windows,
        None,
        prev_focused,
        prev_owner_chain,
        newly_mapped,
    )
}

/// Returns the highest visible (or docked fallback) focus-eligible window for `session_id`.
#[inline]
pub fn window_of_session_nodes(windows: &[V2FocusNode], session_id: u64) -> Option<HostWindowId> {
    let mut first_hidden = None;
    for w in windows.iter().rev() {
        if w.session_id == session_id && is_v2_focus_eligible(w.kind) {
            if !w.hidden {
                return Some(w.host_id);
            }
            if first_hidden.is_none() {
                first_hidden = Some(w.host_id);
            }
        }
    }
    first_hidden
}

/// Returns `true` when `host_id` is the sole ordinary unowned `Normal` window of its session.
#[inline]
pub fn is_last_window_nodes(windows: &[V2FocusNode], host_id: HostWindowId) -> bool {
    let is_ordinary =
        |w: &&V2FocusNode| matches!(w.kind, WindowKind::Normal) && w.parent_host_id.is_none();
    let Some(own) = windows
        .iter()
        .filter(is_ordinary)
        .find(|w| w.host_id == host_id)
    else {
        return false;
    };
    windows
        .iter()
        .filter(is_ordinary)
        .all(|w| w.host_id == host_id || w.session_id != own.session_id)
}

/// Collects removed IDs into a stack-first [`SmallCopyBatch`] and resolves surviving focus when
/// purging `departing_session_id` without cloning any window strings.
#[inline]
pub fn purge_v2_session_windows_nodes<const N: usize>(
    windows: &[V2FocusNode],
    prev_focused: Option<HostWindowId>,
    departing_session_id: u64,
) -> (SmallCopyBatch<HostWindowId, N>, Option<HostWindowId>) {
    let mut removed = SmallCopyBatch::new();
    let mut visited = SmallNodeIdBuf::new();
    let mut chain = SmallNodeIdBuf::new();
    collect_node_owner_chain(windows, prev_focused, false, None, &mut visited, &mut chain);
    for entry in windows {
        if entry.session_id == departing_session_id {
            removed.push(entry.host_id);
        }
    }
    let next_focused = if chain.spill.is_empty() {
        resolve_v2_focus_after_sync_nodes_impl(
            windows,
            Some(departing_session_id),
            prev_focused,
            &chain.inline[..chain.inline_len],
            &[],
        )
    } else {
        let mut tmp = Vec::with_capacity(chain.inline_len + chain.spill.len());
        chain.copy_to_vec(&mut tmp);
        resolve_v2_focus_after_sync_nodes_impl(
            windows,
            Some(departing_session_id),
            prev_focused,
            &tmp,
            &[],
        )
    };
    (removed, next_focused)
}

/// Bounded free-list pool of reusable `Vec<u8>` buffers for staging writes and readbacks.
pub struct ByteBufferPool<const MAX_SLOTS: usize, const MAX_BUF_BYTES: usize> {
    slots: [Option<Vec<u8>>; MAX_SLOTS],
}

impl<const MAX_SLOTS: usize, const MAX_BUF_BYTES: usize> Default
    for ByteBufferPool<MAX_SLOTS, MAX_BUF_BYTES>
{
    fn default() -> Self {
        Self::new()
    }
}

impl<const MAX_SLOTS: usize, const MAX_BUF_BYTES: usize> ByteBufferPool<MAX_SLOTS, MAX_BUF_BYTES> {
    /// Creates an empty byte buffer pool.
    #[inline]
    pub const fn new() -> Self {
        Self {
            slots: [const { None }; MAX_SLOTS],
        }
    }

    /// Takes a buffer resized to `len`, reusing an existing slot when one has capacity `>= len`
    /// or taking the largest available slot.
    ///
    /// When `zero` is `true`, `[..len]` is guaranteed to be zeroed (at most once). When `zero` is
    /// `false`, retained bytes within previously initialized length may contain prior buffer data
    /// and the caller is expected to overwrite them.
    pub fn take(&mut self, len: usize, zero: bool) -> Vec<u8> {
        let mut best_fit: Option<(usize, usize)> = None;
        let mut largest: Option<(usize, usize)> = None;
        for (i, slot) in self.slots.iter().enumerate() {
            let Some(buf) = slot.as_ref() else {
                continue;
            };
            let cap = buf.capacity();
            if cap >= len && best_fit.is_none_or(|(_, best_cap)| cap < best_cap) {
                best_fit = Some((i, cap));
            }
            if largest.is_none_or(|(_, max_cap)| cap > max_cap) {
                largest = Some((i, cap));
            }
        }
        let chosen = best_fit.or(largest).map(|(i, _)| i);
        if let Some(idx) = chosen
            && let Some(mut buf) = self.slots[idx].take()
        {
            if zero {
                let prefix = buf.len().min(len);
                buf[..prefix].fill(0);
            }
            buf.resize(len, 0);
            return buf;
        }
        vec![0u8; len]
    }

    /// Returns a buffer to the pool if its capacity does not exceed `MAX_BUF_BYTES` and a slot is
    /// free.
    pub fn put(&mut self, buf: Vec<u8>) {
        if buf.capacity() == 0 || buf.capacity() > MAX_BUF_BYTES {
            return;
        }
        if let Some(slot) = self.slots.iter_mut().find(|s| s.is_none()) {
            *slot = Some(buf);
        }
    }
}

/// Copies a rectangular sub-region between strided buffers (`src` with `src_bpr` into `dst` with
/// `dst_pitch` at `dst_x` offset).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn copy_strided_rows(
    dst: &mut [u8],
    dst_pitch: usize,
    dst_x: usize,
    src: &[u8],
    src_base: usize,
    src_bpr: usize,
    copy_w: usize,
    rows: usize,
) {
    for y in 0..rows {
        let so = src_base.saturating_add(y.saturating_mul(src_bpr));
        let doff = y.saturating_mul(dst_pitch).saturating_add(dst_x);
        let n = copy_w
            .min(src.len().saturating_sub(so))
            .min(dst.len().saturating_sub(doff));
        if n > 0 {
            dst[doff..doff + n].copy_from_slice(&src[so..so + n]);
        }
    }
}

/// Copies tightly packed `row_bytes` per row out of a pitched `raw` image buffer into `dst`.
#[inline]
pub fn strip_row_padding(
    dst: &mut [u8],
    row_bytes: usize,
    raw: &[u8],
    pitch_bytes: usize,
    rows: usize,
) {
    for y in 0..rows {
        let s = y * pitch_bytes;
        let d = y * row_bytes;
        let n = row_bytes
            .min(raw.len().saturating_sub(s))
            .min(dst.len().saturating_sub(d));
        if n > 0 {
            dst[d..d + n].copy_from_slice(&raw[s..s + n]);
        }
    }
}

/// Clears `dst` and pushes `src`, preserving heap allocation across updates.
#[inline]
pub fn assign_str_reuse(dst: &mut String, src: &str) {
    dst.clear();
    dst.push_str(src);
}

/// Updates slot `idx` in `buf` with `src` in place, reusing existing `String` heap capacity.
#[inline]
pub fn push_str_slot(buf: &mut Vec<String>, idx: usize, src: &str) {
    if let Some(slot) = buf.get_mut(idx) {
        slot.clear();
        slot.push_str(src);
    } else {
        buf.push(String::from(src));
    }
}

/// Writes `v` in base-10 ASCII into `out` with zero temporary allocations.
#[inline]
pub fn write_u64_dec_into(out: &mut String, mut v: u64) {
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

#[inline]
pub(crate) fn push_hex_u64_0x16(out: &mut String, mut v: u64) {
    let mut buf = [b'0'; 18];
    buf[0] = b'0';
    buf[1] = b'x';
    let mut i = buf.len();
    while i > 2 {
        i -= 1;
        buf[i] = HEX_LOWER[(v & 0xF) as usize];
        v >>= 4;
    }
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

/// Writes `"{label}:{semantic_entry_key}"` into `out` with zero temporary `String` allocations
/// even when specialization `constants` are non-empty.
#[inline]
pub fn write_stage_tag_into(out: &mut String, label: &str, entry: &str, constants: &[(&str, f64)]) {
    if constants.is_empty() || entry == "fullscreen_vs" {
        out.clear();
        out.reserve(label.len() + entry.len() + 1);
        out.push_str(label);
        out.push(':');
        out.push_str(entry);
        return;
    }
    semantic_entry_key_into(entry, constants, out);
    let prefix_len = label.len() + 1;
    out.reserve(prefix_len);
    let mut stack = [0u8; 128];
    if prefix_len <= stack.len() {
        stack[..label.len()].copy_from_slice(label.as_bytes());
        stack[label.len()] = b':';
        if let Ok(prefix) = core::str::from_utf8(&stack[..prefix_len]) {
            out.insert_str(0, prefix);
            return;
        }
    }
    out.insert(0, ':');
    out.insert_str(0, label);
}

/// Formats `"3D SLM alloc ({max_slm} B/lane): {err}"` into `out`.
#[inline]
pub fn write_slm_alloc_err_into(out: &mut String, max_slm: u32, err: &str) {
    out.clear();
    out.reserve(36 + err.len());
    out.push_str("3D SLM alloc (");
    write_u64_dec_into(out, u64::from(max_slm));
    out.push_str(" B/lane): ");
    out.push_str(err);
}

/// Formats the `cranos-nak-compile` invocation shell script into `out` without `format!`.
#[inline]
pub fn write_nak_compile_script_into(
    out: &mut String,
    target_sm: u32,
    stage_arg: &str,
    entry: &str,
) {
    out.clear();
    out.reserve(96 + stage_arg.len() + entry.len());
    out.push_str(
        "#!/usr/bin/bash\nset -euo pipefail\nmkdir -p /work/out\nexec cranos-nak-compile --sm ",
    );
    write_u64_dec_into(out, u64::from(target_sm));
    out.push_str(" --stage ");
    out.push_str(stage_arg);
    out.push_str(" --entry ");
    out.push_str(entry);
    out.push_str(" --crnv /work/out/stage.crnv /work/stage.spv\n");
}

/// Borrowed view for `wgpu_custom::compile_wgsl_http_request` HTTP 200 JSON formatting.
#[derive(Clone, Copy, Debug)]
pub struct WgslHttpResponseView<'a> {
    pub pack_id: u64,
    pub surface_id: u64,
    pub sm: u32,
    pub stage_arg: &'a str,
    pub entry: &'a str,
    pub policy_str: &'a str,
    pub wgsl_hash: u64,
    pub naga_hash: u64,
    pub compiler_id: u64,
    pub spirv_bytes: usize,
    pub crnv_bytes: usize,
}

/// Appends the `POST /gpu/compile_wgsl` HTTP 200 JSON line onto `out` without clearing.
pub fn append_wgsl_http_response_into(out: &mut String, v: &WgslHttpResponseView<'_>) {
    out.reserve(280 + v.stage_arg.len() + v.entry.len() + v.policy_str.len());
    out.push_str("{\"ok\":true,\"pack_id\":");
    write_u64_dec_into(out, v.pack_id);
    out.push_str(",\"surface_id\":");
    write_u64_dec_into(out, v.surface_id);
    out.push_str(",\"handle_bound\":true,\"sm\":");
    write_u64_dec_into(out, u64::from(v.sm));
    out.push_str(",\"stage\":\"");
    out.push_str(v.stage_arg);
    out.push_str("\",\"entry\":\"");
    json_escape_into(v.entry, out);
    out.push_str("\",\"policy\":\"");
    out.push_str(v.policy_str);
    out.push_str("\",\"wgsl_hash\":\"");
    push_hex_u64_0x16(out, v.wgsl_hash);
    out.push_str("\",\"naga_hash\":\"");
    push_hex_u64_0x16(out, v.naga_hash);
    out.push_str("\",\"compiler_id\":\"");
    push_hex_u64_0x16(out, v.compiler_id);
    out.push_str("\",\"spirv_bytes\":");
    write_u64_dec_into(out, v.spirv_bytes as u64);
    out.push_str(",\"crnv_bytes\":");
    write_u64_dec_into(out, v.crnv_bytes as u64);
    out.push_str("}\n");
}

/// Writes the `POST /gpu/compile_wgsl` HTTP 200 JSON line into `out` with bit-exact parity.
pub fn write_wgsl_http_response_into(out: &mut String, v: &WgslHttpResponseView<'_>) {
    out.clear();
    append_wgsl_http_response_into(out, v);
}

/// Borrowed view for `POST /gpu/compile_wgsl` session shader compilation including opaque handle,
/// standalone Ring-3 / builder backend proof, zero-leak memory accounting, and `CRNV`/`CRNP` hashes.
#[derive(Clone, Copy, Debug)]
pub struct WgslSessionCompileResponseView<'a> {
    pub base: WgslHttpResponseView<'a>,
    pub handle_id: u64,
    pub guest_backend: &'a str,
    pub guest_reclaimed: bool,
    pub guest_arena_before: u64,
    pub guest_arena_after: u64,
    pub active_builders_after: usize,
    pub linux_guest_boots: u64,
    pub ring3_bytes_before: u64,
    pub ring3_bytes_after: u64,
    pub crnv_fnv1a64: u64,
    pub crnp_fnv1a64: u64,
}

/// Appends the extended `POST /gpu/compile_wgsl` HTTP 200 JSON line onto `out`.
pub fn append_wgsl_session_response_into(out: &mut String, v: &WgslSessionCompileResponseView<'_>) {
    let b = &v.base;
    out.reserve(
        560 + b.stage_arg.len() + b.entry.len() + b.policy_str.len() + v.guest_backend.len(),
    );
    out.push_str("{\"ok\":true,\"pack_id\":");
    write_u64_dec_into(out, b.pack_id);
    out.push_str(",\"handle_id\":");
    write_u64_dec_into(out, v.handle_id);
    out.push_str(",\"surface_id\":");
    write_u64_dec_into(out, b.surface_id);
    out.push_str(",\"handle_bound\":true,\"sm\":");
    write_u64_dec_into(out, u64::from(b.sm));
    out.push_str(",\"stage\":\"");
    out.push_str(b.stage_arg);
    out.push_str("\",\"entry\":\"");
    json_escape_into(b.entry, out);
    out.push_str("\",\"policy\":\"");
    out.push_str(b.policy_str);
    out.push_str("\",\"wgsl_hash\":\"");
    push_hex_u64_0x16(out, b.wgsl_hash);
    out.push_str("\",\"naga_hash\":\"");
    push_hex_u64_0x16(out, b.naga_hash);
    out.push_str("\",\"compiler_id\":\"");
    push_hex_u64_0x16(out, b.compiler_id);
    out.push_str("\",\"spirv_bytes\":");
    write_u64_dec_into(out, b.spirv_bytes as u64);
    out.push_str(",\"crnv_bytes\":");
    write_u64_dec_into(out, b.crnv_bytes as u64);
    out.push_str(",\"crnv_fnv1a64\":\"");
    push_hex_u64_0x16(out, v.crnv_fnv1a64);
    out.push_str("\",\"crnp_fnv1a64\":\"");
    push_hex_u64_0x16(out, v.crnp_fnv1a64);
    out.push_str("\",\"guest_backend\":\"");
    out.push_str(v.guest_backend);
    out.push_str("\",\"guest_reclaimed\":");
    push_bool(out, v.guest_reclaimed);
    out.push_str(",\"guest_arena_before\":");
    write_u64_dec_into(out, v.guest_arena_before);
    out.push_str(",\"guest_arena_after\":");
    write_u64_dec_into(out, v.guest_arena_after);
    out.push_str(",\"active_builders_after\":");
    write_u64_dec_into(out, v.active_builders_after as u64);
    out.push_str(",\"linux_guest_boots\":");
    write_u64_dec_into(out, v.linux_guest_boots);
    out.push_str(",\"ring3_bytes_before\":");
    write_u64_dec_into(out, v.ring3_bytes_before);
    out.push_str(",\"ring3_bytes_after\":");
    write_u64_dec_into(out, v.ring3_bytes_after);
    out.push_str("}\n");
}

/// Writes the extended `POST /gpu/compile_wgsl` HTTP 200 JSON line into `out`.
pub fn write_wgsl_session_response_into(out: &mut String, v: &WgslSessionCompileResponseView<'_>) {
    out.clear();
    append_wgsl_session_response_into(out, v);
}

/// Borrowed view for `POST /compose/shader/render` JSON response.
#[derive(Clone, Copy, Debug)]
pub struct SessionShaderRenderJsonView<'a> {
    pub app: &'a str,
    pub instance_id: u64,
    pub surface_id: u64,
    pub handle_id: u64,
    pub compiler_id: u64,
    pub sm: u32,
    pub crnv_bytes: usize,
    pub width: u32,
    pub height: u32,
    pub non_blank_px: usize,
    pub unique_colors: usize,
    pub corner: [u8; 4],
    pub center: [u8; 4],
    pub frame_fnv1a64: u64,
    pub hw_0xc597: bool,
    pub render_passes: u64,
    pub draws: u64,
    pub shader_nodes: usize,
}

/// Writes the `POST /compose/shader/render` HTTP 200 JSON line into `out`.
pub fn write_session_shader_render_json_into(
    out: &mut String,
    v: &SessionShaderRenderJsonView<'_>,
) {
    out.clear();
    out.reserve(384 + v.app.len());
    out.push_str("{\"ok\":true,\"app\":\"");
    json_escape_into(v.app, out);
    out.push_str("\",\"instance_id\":");
    write_u64_dec_into(out, v.instance_id);
    out.push_str(",\"surface_id\":");
    write_u64_dec_into(out, v.surface_id);
    out.push_str(",\"handle_id\":");
    write_u64_dec_into(out, v.handle_id);
    out.push_str(",\"compiler_id\":\"");
    push_hex_u64_0x16(out, v.compiler_id);
    out.push_str("\",\"sm\":");
    write_u64_dec_into(out, u64::from(v.sm));
    out.push_str(",\"crnv_bytes\":");
    write_u64_dec_into(out, v.crnv_bytes as u64);
    out.push_str(",\"width\":");
    write_u64_dec_into(out, u64::from(v.width));
    out.push_str(",\"height\":");
    write_u64_dec_into(out, u64::from(v.height));
    out.push_str(",\"non_blank_px\":");
    write_u64_dec_into(out, v.non_blank_px as u64);
    out.push_str(",\"unique_colors\":");
    write_u64_dec_into(out, v.unique_colors as u64);
    out.push_str(",\"corner\":");
    push_rgba_u8_array(out, v.corner);
    out.push_str(",\"center\":");
    push_rgba_u8_array(out, v.center);
    out.push_str(",\"frame_fnv1a64\":\"");
    push_hex_u64_0x16(out, v.frame_fnv1a64);
    out.push_str("\",\"hw_0xc597\":");
    push_bool(out, v.hw_0xc597);
    out.push_str(",\"render_passes\":");
    write_u64_dec_into(out, v.render_passes);
    out.push_str(",\"draws\":");
    write_u64_dec_into(out, v.draws);
    out.push_str(",\"shader_nodes\":");
    write_u64_dec_into(out, v.shader_nodes as u64);
    out.push_str("}\n");
}

/// Writes the `POST /gpu/revoke_surface` HTTP 200 JSON line into `out`.
pub fn write_surface_revoke_json_into(
    out: &mut String,
    surface_id: u64,
    handles_revoked: usize,
    active_handles_after: usize,
) {
    out.clear();
    out.reserve(128);
    out.push_str("{\"ok\":true,\"surface_id\":");
    write_u64_dec_into(out, surface_id);
    out.push_str(",\"handles_revoked\":");
    write_u64_dec_into(out, handles_revoked as u64);
    out.push_str(",\"active_handles_after\":");
    write_u64_dec_into(out, active_handles_after as u64);
    out.push_str("}\n");
}

#[inline]
fn push_rgba_u8_array(out: &mut String, px: [u8; 4]) {
    out.push('[');
    write_u64_dec_into(out, u64::from(px[0]));
    out.push(',');
    write_u64_dec_into(out, u64::from(px[1]));
    out.push(',');
    write_u64_dec_into(out, u64::from(px[2]));
    out.push(',');
    write_u64_dec_into(out, u64::from(px[3]));
    out.push(']');
}

#[inline]
pub(crate) fn push_bool(out: &mut String, v: bool) {
    out.push_str(if v { "true" } else { "false" });
}

/// Snapshot for `wgpu_custom::run_3d_probe` JSON output.
#[derive(Clone, Copy, Debug)]
pub struct WgpuProbeJsonView {
    pub ok: bool,
    pub hw_0xc597: bool,
    pub shaded_px: usize,
    pub corner: [u8; 4],
    pub center: [u8; 4],
    pub render_passes: u64,
    pub draws: u64,
}

/// Appends `wgpu_custom::run_3d_probe` JSON line onto `out` without clearing.
pub fn append_wgpu_probe_json_into(out: &mut String, v: &WgpuProbeJsonView) {
    out.reserve(160);
    out.push_str("{\"ok\":");
    push_bool(out, v.ok);
    out.push_str(",\"hw_0xc597\":");
    push_bool(out, v.hw_0xc597);
    out.push_str(",\"shaded_px\":");
    write_u64_dec_into(out, v.shaded_px as u64);
    out.push_str(",\"corner\":");
    push_rgba_u8_array(out, v.corner);
    out.push_str(",\"center\":");
    push_rgba_u8_array(out, v.center);
    out.push_str(",\"render_passes\":");
    write_u64_dec_into(out, v.render_passes);
    out.push_str(",\"draws\":");
    write_u64_dec_into(out, v.draws);
    out.push_str("}\n");
}

/// Formats `wgpu_custom::run_3d_probe` JSON line into `out`.
pub fn write_wgpu_probe_json_into(out: &mut String, v: &WgpuProbeJsonView) {
    out.clear();
    append_wgpu_probe_json_into(out, v);
}

/// Snapshot for `wgpu_custom::run_ext_3d_probe` JSON output.
#[derive(Clone, Copy, Debug)]
pub struct WgpuExtProbeJsonView<'a> {
    pub ok: bool,
    pub hw_0xc597: bool,
    pub crnp_entries: usize,
    pub pack_hits: u64,
    pub nd_center: [u8; 4],
    pub nd_err: &'a str,
    pub green_px: usize,
    pub red_px: usize,
    pub corner: [u8; 4],
    pub outer: [u8; 4],
    pub center: [u8; 4],
    pub err: &'a str,
}

/// Appends `wgpu_custom::run_ext_3d_probe` JSON line onto `out` without clearing.
pub fn append_wgpu_ext_probe_json_into(out: &mut String, v: &WgpuExtProbeJsonView<'_>) {
    out.reserve(280 + v.nd_err.len() + v.err.len());
    out.push_str("{\"ok\":");
    push_bool(out, v.ok);
    out.push_str(",\"hw_0xc597\":");
    push_bool(out, v.hw_0xc597);
    out.push_str(",\"crnp_entries\":");
    write_u64_dec_into(out, v.crnp_entries as u64);
    out.push_str(",\"pack_hits\":");
    write_u64_dec_into(out, v.pack_hits);
    out.push_str(",\"ssbo_cbuf15\":true,\"instanced\":true,\"depth_zf32\":true,\"nd_center\":");
    push_rgba_u8_array(out, v.nd_center);
    out.push_str(",\"nd_err\":\"");
    out.push_str(v.nd_err);
    out.push_str("\",\"green_px\":");
    write_u64_dec_into(out, v.green_px as u64);
    out.push_str(",\"red_px\":");
    write_u64_dec_into(out, v.red_px as u64);
    out.push_str(",\"corner\":");
    push_rgba_u8_array(out, v.corner);
    out.push_str(",\"outer\":");
    push_rgba_u8_array(out, v.outer);
    out.push_str(",\"center\":");
    push_rgba_u8_array(out, v.center);
    out.push_str(",\"err\":\"");
    out.push_str(v.err);
    out.push_str("\"}\n");
}

/// Formats `wgpu_custom::run_ext_3d_probe` JSON line into `out`.
pub fn write_wgpu_ext_probe_json_into(out: &mut String, v: &WgpuExtProbeJsonView<'_>) {
    out.clear();
    append_wgpu_ext_probe_json_into(out, v);
}

/// Appends a prefixed `Debug` error directly onto `out` without clearing.
#[inline]
pub fn append_debug_err_into<E: fmt::Debug>(out: &mut String, prefix: &str, err: &E) {
    out.reserve(prefix.len() + 24);
    out.push_str(prefix);
    let _ = out.write_fmt(format_args!("{err:?}"));
}

/// Formats a prefixed `Debug` error string directly into `String`.
#[inline]
pub fn format_debug_err<E: fmt::Debug>(prefix: &str, err: &E) -> String {
    let mut out = String::with_capacity(prefix.len() + 24);
    append_debug_err_into(&mut out, prefix, err);
    out
}

/// Appends a prefixed `Display` error directly onto `out` without clearing.
#[inline]
pub fn append_display_err_into<E: fmt::Display>(out: &mut String, prefix: &str, err: &E) {
    out.reserve(prefix.len() + 32);
    out.push_str(prefix);
    let _ = out.write_fmt(format_args!("{err}"));
}

/// Formats a prefixed `Display` error string directly into `String`.
#[inline]
pub fn format_display_err<E: fmt::Display>(prefix: &str, err: &E) -> String {
    let mut out = String::with_capacity(prefix.len() + 32);
    append_display_err_into(&mut out, prefix, err);
    out
}

/// Returns `true` when `target` is contained in `batch` without allocating.
#[inline]
pub fn small_batch_contains<T: Copy + PartialEq, const N: usize>(
    batch: &SmallCopyBatch<T, N>,
    target: &T,
) -> bool {
    let mut found = false;
    batch.for_each(|item| {
        if item == *target {
            found = true;
        }
    });
    found
}

/// Joins `&str` items with `", "` directly into `out` in a single capacity reserve without
/// allocating an intermediate `Vec<String>`.
#[inline]
pub fn join_comma_strs_into<'a, I>(out: &mut String, items: I)
where
    I: Iterator<Item = &'a str> + Clone,
{
    out.clear();
    let mut total = 0usize;
    let mut count = 0usize;
    for s in items.clone() {
        total += s.len();
        count += 1;
    }
    if count == 0 {
        return;
    }
    out.reserve(total + count.saturating_sub(1) * 2);
    for (idx, s) in items.enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        out.push_str(s);
    }
}
