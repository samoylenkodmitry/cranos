#![forbid(unsafe_code)]
//! Zero-allocation bare-metal hot-path builders, parsers, range visitors, and scanners for
//! LLM sessions, native and guest documents, Ring-3 sandbox diagnostics, guest volumes,
//! and lock-screen views.

use alloc::string::String;
use alloc::vec::Vec;

use crate::block_volume::{self, Id, VolumeBacking};
use crate::document::HIDDEN;
use crate::openai_sse::{push_json_escape_loose, push_u64_dec};
use crate::vfs_bridge::HostVfsTarget;
use crate::vram_layout::push_json_escaped;

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

const PASSWORD_DOT_BLOCK: &str = "••••••••••••••••••••••••••••••••";
const PASSWORD_DOT_COUNT: usize = 32;

/// Ring-3 sandbox base virtual address (`PML4[1]`).
pub const SANDBOX_BASE_VA: u64 = 0x0000_0080_0000_0000;
/// Ring-3 sandbox exit stub virtual address (`+0x1000`).
pub const SANDBOX_EXIT_STUB_VA: u64 = SANDBOX_BASE_VA + 0x1000;
/// Ring-3 sandbox code mapping size in bytes (`64 KiB`).
pub const SANDBOX_CODE_SIZE: usize = 16 * 4096;
/// Ring-3 sandbox data/scratch mapping virtual address (`+0x12000`).
pub const SANDBOX_DATA_VA: u64 = SANDBOX_BASE_VA + 0x12000;
/// Ring-3 sandbox data/scratch mapping size in bytes (`64 KiB`).
pub const SANDBOX_DATA_SIZE: usize = 16 * 4096;
/// Ring-3 sandbox user stack size in bytes (`32 KiB`).
pub const SANDBOX_STACK_SIZE: usize = 8 * 4096;
/// Ring-3 sandbox user stack top virtual address (`+0x2B000`).
pub const SANDBOX_STACK_TOP_VA: u64 = SANDBOX_BASE_VA + 0x2B000;

#[inline]
fn ensure_spare(out: &mut String, additional: usize) {
    if out.capacity() - out.len() < additional {
        out.reserve(additional);
    }
}

#[inline]
fn push_hex_u64_018(out: &mut String, mut val: u64) {
    let mut buf = [0u8; 18];
    buf[0] = b'0';
    buf[1] = b'x';
    for slot in buf[2..].iter_mut().rev() {
        *slot = HEX_LOWER[(val & 0x0F) as usize];
        val >>= 4;
    }
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

#[inline]
fn push_hex_u64_prefixed(out: &mut String, mut val: u64) {
    if val == 0 {
        out.push_str("0x0");
        return;
    }
    let mut buf = [0u8; 18];
    let mut i = buf.len();
    while val > 0 {
        i -= 1;
        buf[i] = HEX_LOWER[(val & 0x0F) as usize];
        val >>= 4;
    }
    i -= 1;
    buf[i] = b'x';
    i -= 1;
    buf[i] = b'0';
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

#[inline]
fn push_bool(out: &mut String, value: bool) {
    out.push_str(if value { "true" } else { "false" });
}

#[inline]
fn fnv1a_64_bytes(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// Parses a MiniCPM5 / ZeroApp-2B XML function call body into caller-owned `name_out` and
/// `json_out` buffers, unwrapping `<![CDATA[...]]>` payloads and reusing buffer capacity.
///
/// Returns `true` when a non-empty tool name was parsed; returns `false` with both output
/// buffers cleared otherwise.
pub fn parse_xml_function_call_into(
    raw: &str,
    name_out: &mut String,
    json_out: &mut String,
) -> bool {
    name_out.clear();
    json_out.clear();
    const NAME_MARKER: &str = "name=\"";
    let Some(marker_pos) = raw.find(NAME_MARKER) else {
        return false;
    };
    let n_pos = marker_pos + NAME_MARKER.len();
    let Some(n_rel_end) = raw[n_pos..].find('"') else {
        return false;
    };
    let n_end = n_pos + n_rel_end;
    let tool_name = raw[n_pos..n_end].trim();
    if tool_name.is_empty() {
        return false;
    }

    ensure_spare(name_out, tool_name.len());
    name_out.push_str(tool_name);

    let rest_all = &raw[n_end..];
    ensure_spare(json_out, rest_all.len().min(512).saturating_add(16));
    json_out.push('{');
    let mut rest = rest_all;
    let mut first = true;
    while let Some(p_idx) = rest.find("<param") {
        let after_tag = &rest[p_idx + 6..];
        let Some(gt) = after_tag.find('>') else {
            break;
        };
        let attrs = &after_tag[..gt];
        let body_start = &after_tag[gt + 1..];
        let Some(close_idx) = body_start.find("</param>") else {
            break;
        };
        let mut val = &body_start[..close_idx];
        if let Some(stripped) = val
            .trim()
            .strip_prefix("<![CDATA[")
            .and_then(|s| s.strip_suffix("]]>"))
        {
            val = stripped;
        }
        if let Some(pn_off) = attrs.find(NAME_MARKER) {
            let pn_s = pn_off + NAME_MARKER.len();
            if let Some(pn_e) = attrs[pn_s..].find('"') {
                let pname = attrs[pn_s..pn_s + pn_e].trim();
                if !pname.is_empty() {
                    if !first {
                        json_out.push(',');
                    }
                    first = false;
                    json_out.push('"');
                    push_json_escaped(json_out, pname);
                    json_out.push_str("\":\"");
                    push_json_escaped(json_out, val);
                    json_out.push('"');
                }
            }
        }
        rest = &body_start[close_idx + 8..];
    }
    json_out.push('}');
    true
}

/// Computes the exact longest common token-ID prefix between `cached` and `next`, leaving at
/// least one token in `next` to produce logits.
pub fn token_prefix_lcp(cached: &[u32], next: &[u32]) -> usize {
    let max_lcp = cached.len().min(next.len().saturating_sub(1));
    let a = &cached[..max_lcp];
    let b = &next[..max_lcp];
    let (a_chunks, a_rem) = a.as_chunks::<8>();
    let (b_chunks, b_rem) = b.as_chunks::<8>();
    let mut matched = 0usize;
    for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
        if ac == bc {
            matched += 8;
        } else {
            for (&x, &y) in ac.iter().zip(bc.iter()) {
                if x != y {
                    return matched;
                }
                matched += 1;
            }
            return matched;
        }
    }
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        if x != y {
            break;
        }
        matched += 1;
    }
    matched
}

/// Formats an OpenAI emitted tool call identifier (`"call_{seq}_{idx}"`) into `out`.
pub fn format_tool_call_id_into(seq: u64, idx: usize, out: &mut String) {
    out.clear();
    ensure_spare(out, 6 + 20 + 20);
    out.push_str("call_");
    push_u64_dec(out, seq);
    out.push('_');
    push_u64_dec(out, idx as u64);
}

/// Appends the context-full tool completion notice directly into `out`.
pub fn push_tool_context_full_notice(out: &mut String, handle_id: u64) {
    const PREFIX: &str = "[Tool completed. Context full. Result stored as #";
    const SUFFIX: &str = ". Turn ended.]\n";
    ensure_spare(out, PREFIX.len() + 20 + SUFFIX.len());
    out.push_str(PREFIX);
    push_u64_dec(out, handle_id);
    out.push_str(SUFFIX);
}

/// Formats a forced-tool system instruction (`"You must call the function `{name}`."`) into `out`.
pub fn format_forced_tool_prompt_into(function_name: &str, out: &mut String) {
    const PREFIX: &str = "You must call the function `";
    const SUFFIX: &str = "`.";
    out.clear();
    ensure_spare(out, PREFIX.len() + function_name.len() + SUFFIX.len());
    out.push_str(PREFIX);
    out.push_str(function_name);
    out.push_str(SUFFIX);
}

/// Formats `"{prefix}{detail}"` into `out` with exact pre-reservation.
pub fn format_prefixed_text_into(prefix: &str, detail: &str, out: &mut String) {
    out.clear();
    ensure_spare(out, prefix.len() + detail.len());
    out.push_str(prefix);
    out.push_str(detail);
}

/// Formats `"{a} {b}"` into `out` with exact pre-reservation.
pub fn format_space_joined_into(a: &str, b: &str, out: &mut String) {
    out.clear();
    ensure_spare(out, a.len() + 1 + b.len());
    out.push_str(a);
    out.push(' ');
    out.push_str(b);
}

/// Formats a native document backup/restore verification status line into `out`.
pub fn format_native_doc_verified_into(backup: bool, bytes: usize, out: &mut String) {
    let lead = if backup {
        "Restore verified ("
    } else {
        "Backup verified ("
    };
    const TAIL: &str = " bytes)";
    out.clear();
    ensure_spare(out, lead.len() + 20 + TAIL.len());
    out.push_str(lead);
    push_u64_dec(out, bytes as u64);
    out.push_str(TAIL);
}

/// Formats a native document share/revoke status line into `out`.
pub fn format_native_doc_access_into(revoked: bool, file: &str, out: &mut String) {
    let lead = if revoked {
        "Access revoked for "
    } else {
        "Read access granted to "
    };
    out.clear();
    ensure_spare(out, lead.len() + file.len());
    out.push_str(lead);
    out.push_str(file);
}

/// Formats a native document share/revoke action button label into `out`.
pub fn format_native_doc_target_into(revoke_key: Option<&str>, file: &str, out: &mut String) {
    out.clear();
    if let Some(key) = revoke_key {
        ensure_spare(out, 7 + key.len() + 6 + file.len());
        out.push_str("Revoke ");
        out.push_str(key);
        out.push_str(" from ");
        out.push_str(file);
    } else {
        ensure_spare(out, 6 + file.len() + 18);
        out.push_str("Allow ");
        out.push_str(file);
        out.push_str(" to read this file");
    }
}

/// Formats a native document picker title (`"{Backup|Current} files   /   {file}"`) into `out`.
pub fn format_native_doc_title_into(backup: bool, file: &str, out: &mut String) {
    let lead = if backup {
        "Backup files   /   "
    } else {
        "Current files   /   "
    };
    out.clear();
    ensure_spare(out, lead.len() + file.len());
    out.push_str(lead);
    out.push_str(file);
}

/// Formats a native document choice line (`"{one_based_index} of {total}     {key}"`) into `out`.
pub fn format_native_doc_choice_into(
    one_based_index: usize,
    total: usize,
    key: &str,
    out: &mut String,
) {
    out.clear();
    ensure_spare(out, 20 + 4 + 20 + 5 + key.len());
    push_u64_dec(out, one_based_index as u64);
    out.push_str(" of ");
    push_u64_dec(out, total as u64);
    out.push_str("     ");
    out.push_str(key);
}

/// Extracts borrowed `(vol_name, rel_tail)` from a [`HostVfsTarget`] without allocating,
/// matching [`HostVfsTarget::service_path`] (`rel_path == "/{rel_tail}"`).
pub fn host_vfs_service_parts(target: &HostVfsTarget) -> Option<(&str, &str)> {
    match target {
        HostVfsTarget::Ext4 { path, .. } => {
            let (vol, rest) = path.split_once(':')?;
            let tail = if rest.is_empty() || rest == "/" {
                ""
            } else if let Some(s) = rest.strip_prefix('/') {
                s
            } else {
                rest
            };
            Some((vol, tail))
        }
        HostVfsTarget::Ntfs { path, .. }
        | HostVfsTarget::Btrfs { path, .. }
        | HostVfsTarget::Xfs { path, .. }
        | HostVfsTarget::Vfat { path, .. }
        | HostVfsTarget::F2fs { path, .. }
        | HostVfsTarget::Exfat { path, .. }
        | HostVfsTarget::Iso { path, .. }
        | HostVfsTarget::Usb { path, .. } => {
            let trimmed = path.trim_start_matches('/');
            let (vol, rest) = trimmed.split_once('/').unwrap_or((trimmed, ""));
            if vol.is_empty() {
                return None;
            }
            Some((vol, rest))
        }
        HostVfsTarget::VirtualRoot
        | HostVfsTarget::Esp { .. }
        | HostVfsTarget::Data { .. }
        | HostVfsTarget::Ram { .. } => None,
    }
}

/// Formats `"/{tail}"` into `out` without intermediate allocations.
pub fn format_service_rel_path_into(tail: &str, out: &mut String) {
    out.clear();
    ensure_spare(out, 1 + tail.len());
    out.push('/');
    out.push_str(tail);
}

/// Splits a service-backed [`HostVfsTarget`] into `(vol, file_name)` while formatting the
/// service folder path (`"/{vol}{folder}"`) into `folder_out` with zero intermediate allocations.
pub fn split_service_document_place<'a>(
    target: &'a HostVfsTarget,
    folder_out: &mut String,
) -> Option<(&'a str, &'a str)> {
    let (vol, tail) = host_vfs_service_parts(target)?;
    let (sub_folder, name) = match tail.rsplit_once('/') {
        Some((sub, name)) => (Some(sub), name),
        None => (None, tail),
    };
    if name.is_empty() {
        return None;
    }
    folder_out.clear();
    let extra = sub_folder.map_or(0, |s| 1 + s.len());
    ensure_spare(folder_out, 1 + vol.len() + extra);
    folder_out.push('/');
    folder_out.push_str(vol);
    if let Some(sub) = sub_folder {
        folder_out.push('/');
        folder_out.push_str(sub);
    }
    Some((vol, name))
}

/// Formats the guest document access status banner into `out`, matching `documents::status`
/// byte-for-byte without intermediate `format!` or `.trim_end().into()` allocations.
pub fn format_document_status_into(
    path: &str,
    program: &str,
    read_only_why: Option<&str>,
    out: &mut String,
) {
    let name = path.rsplit(['/', ':']).next().unwrap_or(path);
    out.clear();
    match read_only_why {
        Some(why) => {
            let trimmed_why = why.trim_end();
            const MID: &str = " opened ";
            const RO: &str = ". The file is read-only there.";
            let extra = if trimmed_why.is_empty() {
                0
            } else {
                1 + trimmed_why.len()
            };
            ensure_spare(
                out,
                program.len() + MID.len() + name.len() + RO.len() + extra,
            );
            out.push_str(program);
            out.push_str(MID);
            out.push_str(name);
            out.push_str(RO);
            if !trimmed_why.is_empty() {
                out.push(' ');
                out.push_str(trimmed_why);
            }
        }
        None => {
            const MID: &str = " opened ";
            const RW: &str = ". It can change this file until its session ends.";
            ensure_spare(out, program.len() + MID.len() + name.len() + RW.len());
            out.push_str(program);
            out.push_str(MID);
            out.push_str(name);
            out.push_str(RW);
        }
    }
}

/// Formats `"{label} can change it now."` into `out`.
pub fn format_document_taken_into(label: &str, out: &mut String) {
    const SUFFIX: &str = " can change it now.";
    out.clear();
    ensure_spare(out, label.len() + SUFFIX.len());
    out.push_str(label);
    out.push_str(SUFFIX);
}

/// Formats `"{label} can only read the file. {notice}"` into `out`.
pub fn format_document_old_bridge_toast_into(label: &str, notice: &str, out: &mut String) {
    const MID: &str = " can only read the file. ";
    out.clear();
    ensure_spare(out, label.len() + MID.len() + notice.len());
    out.push_str(label);
    out.push_str(MID);
    out.push_str(notice);
}

/// Formats `"{folder}/{child}"` UTF-8 bytes directly into `out`.
pub fn join_folder_child_bytes_into(folder: &str, child: &str, out: &mut Vec<u8>) {
    out.clear();
    let want = folder.len() + 1 + child.len();
    if out.capacity() < want {
        out.reserve(want - out.len());
    }
    out.extend_from_slice(folder.as_bytes());
    out.push(b'/');
    out.extend_from_slice(child.as_bytes());
}

/// Validates and scans a packed `VFS2` readdir page for `document` and any unused hidden draft
/// files (`".cran-save-<fnv1a>-*"`) with zero heap allocations.
///
/// Fails closed (returns `false` without updating `seen` or invoking callbacks) if any entry in
/// `payload` is truncated or contains invalid UTF-8, matching `unpack_readdir_page`.
pub fn scan_readdir_page_hidden<F, G>(
    payload: &[u8],
    document: &str,
    mut is_in_use: F,
    seen: &mut bool,
    mut on_unused_hidden: G,
) -> bool
where
    F: FnMut(&str) -> bool,
    G: FnMut(&str),
{
    let mut check = payload;
    while !check.is_empty() {
        if check.len() < 12 {
            return false;
        }
        let name_len = u16::from_le_bytes([check[2], check[3]]) as usize;
        if check.len() < 12 + name_len {
            return false;
        }
        if core::str::from_utf8(&check[12..12 + name_len]).is_err() {
            return false;
        }
        check = &check[12 + name_len..];
    }

    let mut prefix_buf = [0u8; 28];
    let hidden_bytes = HIDDEN.as_bytes();
    debug_assert_eq!(hidden_bytes.len(), 11);
    prefix_buf[..11].copy_from_slice(hidden_bytes);
    let mut hash = fnv1a_64_bytes(document.as_bytes());
    for slot in prefix_buf[11..27].iter_mut().rev() {
        *slot = HEX_LOWER[(hash & 0x0F) as usize];
        hash >>= 4;
    }
    prefix_buf[27] = b'-';
    let Ok(prefix) = core::str::from_utf8(&prefix_buf) else {
        return false;
    };

    let mut cur = payload;
    while !cur.is_empty() {
        let is_dir = cur[0] != 0;
        let name_len = u16::from_le_bytes([cur[2], cur[3]]) as usize;
        if !is_dir && let Ok(name) = core::str::from_utf8(&cur[12..12 + name_len]) {
            *seen |= name == document;
            if name.starts_with(prefix) && !is_in_use(name) {
                on_unused_hidden(name);
            }
        }
        cur = &cur[12 + name_len..];
    }
    true
}

/// Strips `;` comment text from multi-line assembly and joins non-empty statements with `"; "`
/// directly into `out` without intermediate `Vec<&str>` allocations.
pub fn clean_asm_source_into(src: &str, out: &mut String) {
    out.clear();
    ensure_spare(out, src.len());
    let mut first = true;
    for line in src.lines() {
        let stmt = line.split(';').next().unwrap_or("").trim();
        if stmt.is_empty() {
            continue;
        }
        if !first {
            out.push_str("; ");
        }
        first = false;
        out.push_str(stmt);
    }
}

/// Formats the Ring-3 sandbox telemetry summary line directly into `out`.
pub fn format_sandbox_summary_into(
    ready: bool,
    nx_enabled: bool,
    preempt_ready: bool,
    runs: u64,
    faults: u64,
    out: &mut String,
) {
    out.clear();
    if !ready {
        out.push_str("unavailable");
        return;
    }
    ensure_spare(out, 96);
    out.push_str("Ring-3 W^X+NX=");
    push_bool(out, nx_enabled);
    out.push_str(" guard=4x4K preempt=");
    push_bool(out, preempt_ready);
    out.push_str(" runs=");
    push_u64_dec(out, runs);
    out.push_str(" faults=");
    push_u64_dec(out, faults);
}

/// Encodes `bytes` as space-separated lowercase two-digit hex directly into `out`.
pub fn format_bytes_hex_spaced_into(bytes: &[u8], out: &mut String) {
    out.clear();
    if bytes.is_empty() {
        return;
    }
    ensure_spare(out, bytes.len() * 3 - 1);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        let pair = [HEX_LOWER[(b >> 4) as usize], HEX_LOWER[(b & 0x0F) as usize]];
        if let Ok(s) = core::str::from_utf8(&pair) {
            out.push_str(s);
        }
    }
}

/// Decodes an x86_64 Ring-3 sandbox page-fault error code and `CR2` address into `out` without
/// intermediate flag vectors or `join` allocations.
pub fn decode_sandbox_pf_error_into(err: u64, cr2: u64, out: &mut String) {
    out.clear();
    ensure_spare(out, 64);
    out.push_str(if (err & 1) != 0 {
        "PROTECTION"
    } else {
        "NOT_PRESENT"
    });
    if (err & (1 << 1)) != 0 {
        out.push_str("|WRITE");
    } else if (err & (1 << 4)) != 0 {
        out.push_str("|IFETCH");
    } else {
        out.push_str("|READ");
    }
    if (err & (1 << 2)) != 0 {
        out.push_str("|USER");
    }
    if (err & (1 << 3)) != 0 {
        out.push_str("|RSVD");
    }
    let region = if cr2 >= SANDBOX_EXIT_STUB_VA
        && cr2 < SANDBOX_EXIT_STUB_VA + SANDBOX_CODE_SIZE as u64
    {
        "CODE_RX_WX"
    } else if cr2 >= SANDBOX_DATA_VA && cr2 < SANDBOX_DATA_VA + SANDBOX_DATA_SIZE as u64 {
        "DATA_RW_NX"
    } else if cr2 >= SANDBOX_STACK_TOP_VA - SANDBOX_STACK_SIZE as u64 && cr2 < SANDBOX_STACK_TOP_VA
    {
        "STACK_RW_NX"
    } else if cr2 == SANDBOX_BASE_VA
        || cr2 == SANDBOX_EXIT_STUB_VA + SANDBOX_CODE_SIZE as u64
        || cr2 == SANDBOX_DATA_VA + SANDBOX_DATA_SIZE as u64
        || cr2 == SANDBOX_STACK_TOP_VA
    {
        "GUARD_PAGE"
    } else if !(SANDBOX_BASE_VA..0xFFFF_8000_0000_0000).contains(&cr2) {
        "KERNEL_SUPERVISOR"
    } else {
        "UNMAPPED"
    };
    out.push_str(" @ ");
    out.push_str(region);
}

/// Returns the deterministic static patch hint for a Ring-3 sandbox fault.
pub fn sandbox_patch_hint(vector: u64, error_code: u64, pf_reason: &str) -> &'static str {
    match vector {
        0 => "Division by zero or quotient overflow: guard divisor != 0 before div/idiv.",
        6 => "Invalid opcode (#UD): replace unsupported instruction or verify byte encoding.",
        13 => {
            "Privileged instruction or invalid segment/int (#GP): Ring-3 code cannot run cli/sti/hlt/rdmsr/wrmsr/in/out; use scratch RAM at r8."
        }
        14 => {
            if pf_reason.contains("CODE_RX_WX") && (error_code & 2) != 0 {
                "Hardware W^X violation: code pages are read-only; write mutable data to scratch buffer [r8] instead."
            } else if (pf_reason.contains("DATA_RW_NX") || pf_reason.contains("STACK_RW_NX"))
                && (error_code & (1 << 4)) != 0
            {
                "Hardware NX violation: data and stack pages are non-executable; jump only within assembled code."
            } else if pf_reason.contains("GUARD_PAGE") {
                "Guard page hit: stack overflow/underflow or out-of-bounds scratch access."
            } else if pf_reason.contains("KERNEL_SUPERVISOR") {
                "Supervisor memory isolation (#PF): Ring-3 sandbox cannot access kernel/physical addresses; operate within [r8..r8+r9] and stack."
            } else {
                "Unmapped page access (#PF): dereference only valid pointers in [r8..r8+65536] or the Ring-3 stack."
            }
        }
        0x40 => {
            "Preemptive time-slice timeout: add a loop termination condition or raise timeout_ms (max 2000 ms)."
        }
        _ => "Inspect faulting RIP/offset and registers, patch offending instruction, and re-run.",
    }
}

/// Borrowed view of a successful Ring-3 sandbox execution for JSON formatting.
#[derive(Clone, Copy, Debug)]
pub struct SandboxRunView<'a> {
    /// Whether hardware NX enforcement is active.
    pub nx_enabled: bool,
    /// Returned `RAX` register value.
    pub rax: u64,
    /// Execution duration in nanoseconds.
    pub elapsed_ns: u64,
    /// Assembled code length in bytes.
    pub code_bytes: usize,
    /// Entry code virtual address.
    pub code_va: u64,
    /// Scratch/data base virtual address.
    pub scratch_va: u64,
    /// Up to 8 non-zero `(byte_offset, qword_value)` scratch observations.
    pub scratch_nonzero_qwords: &'a [(usize, u64)],
}

/// Borrowed view of a Ring-3 sandbox fault for JSON formatting.
#[derive(Clone, Copy, Debug)]
pub struct SandboxFaultView<'a> {
    /// CPU exception vector.
    pub vector: u64,
    /// Static human-readable vector name.
    pub vector_name: &'a str,
    /// Architectural CPU error code.
    pub error_code: u64,
    /// Decoded page-fault reason string (empty for non-`#PF` faults).
    pub pf_reason: &'a str,
    /// Faulting instruction pointer.
    pub rip: u64,
    /// Optional offset within assembled code.
    pub code_offset: Option<usize>,
    /// Space-separated hex bytes at `RIP`.
    pub faulting_bytes_hex: &'a str,
    /// Faulting linear address (`CR2`).
    pub cr2: u64,
    /// Faulting stack pointer (`RSP`).
    pub rsp: u64,
    /// `RAX` register snapshot.
    pub rax: u64,
    /// `RBX` register snapshot.
    pub rbx: u64,
    /// `RCX` register snapshot.
    pub rcx: u64,
    /// `RDX` register snapshot.
    pub rdx: u64,
    /// `RSI` register snapshot.
    pub rsi: u64,
    /// `RDI` register snapshot.
    pub rdi: u64,
    /// Elapsed nanoseconds before fault.
    pub elapsed_ns: u64,
    /// Assembled code size in bytes.
    pub code_bytes: usize,
    /// Patch guidance hint.
    pub patch_hint: &'a str,
}

/// Borrowed Ring-3 sandbox result variant for zero-allocation JSON serialization.
#[derive(Clone, Copy, Debug)]
pub enum SandboxResultView<'a> {
    /// Successful Ring-3 run.
    Ok(SandboxRunView<'a>),
    /// Sandbox initialization or busy error.
    NotReady(&'a str),
    /// Assembly validation error.
    Assemble(&'a str),
    /// Hardware or preemptive runtime fault.
    Fault(SandboxFaultView<'a>),
}

/// Serializes a [`SandboxResultView`] into structured newline-terminated JSON directly into `out`,
/// matching `sandbox::format_result_json` byte-for-byte with zero intermediate allocations.
pub fn format_sandbox_result_json_into(res: &SandboxResultView<'_>, out: &mut String) {
    out.clear();
    match res {
        SandboxResultView::Ok(r) => {
            ensure_spare(out, 224 + r.scratch_nonzero_qwords.len() * 72);
            out.push_str("{\"ok\":true,\"ring\":3,\"wx\":true,\"nx\":");
            push_bool(out, r.nx_enabled);
            out.push_str(",\"rax\":");
            push_u64_dec(out, r.rax);
            out.push_str(",\"rax_hex\":\"");
            push_hex_u64_018(out, r.rax);
            out.push_str("\",\"elapsed_ns\":");
            push_u64_dec(out, r.elapsed_ns);
            out.push_str(",\"code_bytes\":");
            push_u64_dec(out, r.code_bytes as u64);
            out.push_str(",\"code_va\":\"");
            push_hex_u64_018(out, r.code_va);
            out.push_str("\",\"scratch_va\":\"");
            push_hex_u64_018(out, r.scratch_va);
            out.push_str("\",\"scratch\":[");
            for (i, &(off, val)) in r.scratch_nonzero_qwords.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str("{\"offset\":");
                push_u64_dec(out, off as u64);
                out.push_str(",\"value\":");
                push_u64_dec(out, val);
                out.push_str(",\"hex\":\"");
                push_hex_u64_018(out, val);
                out.push_str("\"}");
            }
            out.push_str("]}\n");
        }
        SandboxResultView::NotReady(msg) => {
            ensure_spare(out, 44 + msg.len());
            out.push_str("{\"ok\":false,\"stage\":\"init\",\"error\":\"");
            push_json_escape_loose(out, msg);
            out.push_str("\"}\n");
        }
        SandboxResultView::Assemble(msg) => {
            ensure_spare(out, 48 + msg.len());
            out.push_str("{\"ok\":false,\"stage\":\"assemble\",\"error\":\"");
            push_json_escape_loose(out, msg);
            out.push_str("\"}\n");
        }
        SandboxResultView::Fault(f) => {
            ensure_spare(
                out,
                480 + f.vector_name.len()
                    + f.pf_reason.len()
                    + f.faulting_bytes_hex.len()
                    + f.patch_hint.len(),
            );
            out.push_str("{\"ok\":false,\"stage\":\"runtime\",\"ring\":3,\"fault\":{\"vector\":");
            push_u64_dec(out, f.vector);
            out.push_str(",\"name\":\"");
            push_json_escape_loose(out, f.vector_name);
            out.push_str("\",\"error_code\":");
            push_u64_dec(out, f.error_code);
            out.push_str(",\"error_hex\":\"");
            push_hex_u64_prefixed(out, f.error_code);
            out.push_str("\",\"pf_reason\":\"");
            push_json_escape_loose(out, f.pf_reason);
            out.push_str("\",\"rip\":\"");
            push_hex_u64_018(out, f.rip);
            out.push_str("\",\"code_offset\":");
            match f.code_offset {
                Some(o) => push_u64_dec(out, o as u64),
                None => out.push_str("null"),
            }
            out.push_str(",\"faulting_bytes\":\"");
            push_json_escape_loose(out, f.faulting_bytes_hex);
            out.push_str("\",\"cr2\":\"");
            push_hex_u64_018(out, f.cr2);
            out.push_str("\",\"rsp\":\"");
            push_hex_u64_018(out, f.rsp);
            out.push_str("\",\"rax\":\"");
            push_hex_u64_018(out, f.rax);
            out.push_str("\",\"rbx\":\"");
            push_hex_u64_018(out, f.rbx);
            out.push_str("\",\"rcx\":\"");
            push_hex_u64_018(out, f.rcx);
            out.push_str("\",\"rdx\":\"");
            push_hex_u64_018(out, f.rdx);
            out.push_str("\",\"rsi\":\"");
            push_hex_u64_018(out, f.rsi);
            out.push_str("\",\"rdi\":\"");
            push_hex_u64_018(out, f.rdi);
            out.push_str("\"},\"elapsed_ns\":");
            push_u64_dec(out, f.elapsed_ns);
            out.push_str(",\"code_bytes\":");
            push_u64_dec(out, f.code_bytes as u64);
            out.push_str(",\"patch_hint\":\"");
            push_json_escape_loose(out, f.patch_hint);
            out.push_str("\"}\n");
        }
    }
}

/// Translates `[offset, offset + len)` over a [`VolumeBacking`] and invokes `on_slice(phys, len)`
/// for each physical extent slice with zero heap allocations.
///
/// Validates full range coverage before invoking `on_slice` (fail-closed, returning `None` if
/// any slice would fall outside verified extents). Returns `Some(true)` if all slices succeeded
/// or `Some(false)` if `on_slice` returned `false` to short-circuit.
pub fn visit_volume_backing_ranges<F>(
    backing: &VolumeBacking,
    offset: u64,
    len: usize,
    mut on_slice: F,
) -> Option<bool>
where
    F: FnMut(u64, usize) -> bool,
{
    match backing {
        VolumeBacking::Range(range) => {
            let phys = range.translate(offset, len)?;
            Some(on_slice(phys, len))
        }
        VolumeBacking::Extents(map) => {
            let start_rel = block_volume::translate(map.len, offset, len)?;
            if len == 0 {
                return Some(true);
            }
            let extents = map.extents();
            let start_idx = match extents.binary_search_by_key(&start_rel, |e| e.log_start) {
                Ok(i) => i,
                Err(i) => i.checked_sub(1)?,
            };

            let mut rel = start_rel;
            let mut rem = len;
            let mut idx = start_idx;
            while rem > 0 {
                let ext = *extents.get(idx)?;
                let ext_end = ext.log_start.checked_add(ext.len)?;
                if rel < ext.log_start || rel >= ext_end {
                    return None;
                }
                let inner = rel - ext.log_start;
                let take = ((ext_end - rel) as usize).min(rem);
                ext.phys_start.checked_add(inner)?;
                rel = rel.checked_add(take as u64)?;
                rem -= take;
                idx += 1;
            }

            let mut rel = start_rel;
            let mut rem = len;
            let mut idx = start_idx;
            while rem > 0 {
                let ext = extents[idx];
                let ext_end = ext.log_start + ext.len;
                let inner = rel - ext.log_start;
                let take = ((ext_end - rel) as usize).min(rem);
                let phys = ext.phys_start + inner;
                if !on_slice(phys, take) {
                    return Some(false);
                }
                rel += take as u64;
                rem -= take;
                idx += 1;
            }
            Some(true)
        }
    }
}

/// Borrowed descriptor of a guest home volume's physical origin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HomeLocationView<'a> {
    /// Whole raw NVMe namespace.
    Raw {
        /// NVMe disk index.
        disk: usize,
    },
    /// GPT partition on an NVMe namespace.
    Gpt {
        /// NVMe disk index.
        disk: usize,
        /// 1-based GPT partition index.
        part: usize,
    },
    /// Extent-mapped `CRANVOL1` image file on a host ext4 volume.
    File {
        /// Volume path (e.g. `"vol0:/cranos/homes/chrome.img"`).
        path: &'a str,
    },
}

/// Formats a guest home volume's display location (`"nvme0 (raw)"`, `"nvme0p2 (GPT)"`, or
/// `"{path} (file)"`) directly into `out`.
pub fn format_home_display_location_into(loc: HomeLocationView<'_>, out: &mut String) {
    out.clear();
    match loc {
        HomeLocationView::Raw { disk } => {
            ensure_spare(out, 32);
            out.push_str("nvme");
            push_u64_dec(out, disk as u64);
            out.push_str(" (raw)");
        }
        HomeLocationView::Gpt { disk, part } => {
            ensure_spare(out, 52);
            out.push_str("nvme");
            push_u64_dec(out, disk as u64);
            out.push('p');
            push_u64_dec(out, part as u64);
            out.push_str(" (GPT)");
        }
        HomeLocationView::File { path } => {
            ensure_spare(out, path.len() + 7);
            out.push_str(path);
            out.push_str(" (file)");
        }
    }
}

/// Formats a guest home volume's short display name directly into `out`.
pub fn format_home_short_name_into(loc: HomeLocationView<'_>, out: &mut String) {
    out.clear();
    match loc {
        HomeLocationView::Raw { disk } => {
            ensure_spare(out, 24);
            out.push_str("nvme");
            push_u64_dec(out, disk as u64);
        }
        HomeLocationView::Gpt { disk, part } => {
            ensure_spare(out, 45);
            out.push_str("nvme");
            push_u64_dec(out, disk as u64);
            out.push('p');
            push_u64_dec(out, part as u64);
        }
        HomeLocationView::File { path } => {
            let short = path
                .rsplit('/')
                .next()
                .unwrap_or(path)
                .strip_suffix(".img")
                .unwrap_or(path);
            ensure_spare(out, short.len());
            out.push_str(short);
        }
    }
}

/// Formats `"vol{vol_idx}:/cranos/homes"` into `out`.
pub fn format_home_dir_into(vol_idx: usize, out: &mut String) {
    out.clear();
    ensure_spare(out, 38);
    out.push_str("vol");
    push_u64_dec(out, vol_idx as u64);
    out.push_str(":/cranos/homes");
}

/// Formats `"{dir}/{name}"` into `out`.
pub fn format_home_file_path_into(dir: &str, name: &str, out: &mut String) {
    out.clear();
    ensure_spare(out, dir.len() + 1 + name.len());
    out.push_str(dir);
    out.push('/');
    out.push_str(name);
}

/// Marks items whose [`Id`] appears more than once in `items`.
///
/// Uses a zero-allocation pairwise scan for up to 32 items and an O(N log N) sorted-key pass
/// for larger sets.
pub fn mark_duplicate_home_ids_in<T>(
    items: &mut [T],
    id_of: impl Fn(&T) -> Id,
    set_duplicate: impl Fn(&mut T),
) {
    let n = items.len();
    if n <= 1 {
        return;
    }
    if n <= 32 {
        for i in 0..n {
            let id_i = id_of(&items[i]);
            for j in (i + 1)..n {
                if id_i == id_of(&items[j]) {
                    set_duplicate(&mut items[i]);
                    set_duplicate(&mut items[j]);
                }
            }
        }
        return;
    }
    let mut keys: Vec<([u8; 16], usize)> = Vec::with_capacity(n);
    for (idx, item) in items.iter().enumerate() {
        let hdr = id_of(item).header(64 << 20);
        let mut raw = [0u8; 16];
        raw.copy_from_slice(&hdr[8..24]);
        keys.push((raw, idx));
    }
    keys.sort_unstable_by_key(|&(raw, _)| raw);
    let mut i = 0;
    while i + 1 < n {
        if keys[i].0 == keys[i + 1].0 {
            let target = keys[i].0;
            while i < n && keys[i].0 == target {
                set_duplicate(&mut items[keys[i].1]);
                i += 1;
            }
        } else {
            i += 1;
        }
    }
}

/// Writes `letters` UTF-8 bullet characters (`'•'`) into `out` using 32-bullet block copies.
pub fn format_password_dots_into(letters: usize, out: &mut String) {
    out.clear();
    if letters == 0 {
        return;
    }
    let total_bytes = letters.saturating_mul(3);
    ensure_spare(out, total_bytes);
    let mut remaining = letters;
    while remaining >= PASSWORD_DOT_COUNT {
        out.push_str(PASSWORD_DOT_BLOCK);
        remaining -= PASSWORD_DOT_COUNT;
    }
    if remaining > 0 {
        out.push_str(&PASSWORD_DOT_BLOCK[..remaining * 3]);
    }
}

/// Formats `"Keyboard: {layout_name}"` into `out`.
pub fn format_lock_keyboard_label_into(layout_name: &str, out: &mut String) {
    const PREFIX: &str = "Keyboard: ";
    out.clear();
    ensure_spare(out, PREFIX.len() + layout_name.len());
    out.push_str(PREFIX);
    out.push_str(layout_name);
}

/// Formats the lock-screen session-end summary line (`"{title}."` or
/// `"{title}. {n} program(s) is/are still open."`) directly into `out` without intermediate
/// allocations.
pub fn format_lock_end_line_into(title: &str, open_programs: usize, out: &mut String) {
    out.clear();
    if open_programs == 0 {
        ensure_spare(out, title.len() + 1);
        out.push_str(title);
        out.push('.');
        return;
    }
    let noun = if open_programs == 1 {
        " program is still open."
    } else {
        " programs are still open."
    };
    ensure_spare(out, title.len() + 2 + 20 + noun.len());
    out.push_str(title);
    out.push_str(". ");
    push_u64_dec(out, open_programs as u64);
    out.push_str(noun);
}
