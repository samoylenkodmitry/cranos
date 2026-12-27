#![forbid(unsafe_code)]

//! Pure-safe, zero-allocation hot-path helpers shared by bare-metal `adb`, `ui`, `openai`,
//! `file_ops`, `vm_snapshot_store`, `virtio_gpu`, `tools_look`, `gpu_hal`, `remote_window`,
//! and `cow_snapshot_pool`.

use alloc::string::String;
use alloc::vec::Vec;

use crate::cow_snapshot_pool::{
    COW_POOL_VERSION, CowPoolError, CowPoolSelftestReport, MAX_CONTAINER_FORKS,
    MAX_HOT_WORKING_SET, MAX_POOL_CAPACITY_FRAMES, MAX_SNAPSHOT_BASES, PAGE_SIZE_2M, PAGE_SIZE_4K,
};
use crate::gpu_hal_arch::HalError;
use crate::openai_sse::push_u64_dec;

#[inline]
fn push_hex_lower_u64(out: &mut String, value: u64) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push_str("0x");
    if value == 0 {
        out.push('0');
        return;
    }
    let mut tmp = [0u8; 16];
    let mut n = 0usize;
    let mut v = value;
    while v > 0 {
        tmp[n] = HEX[(v & 0xF) as usize];
        v >>= 4;
        n += 1;
    }
    for i in (0..n).rev() {
        out.push(char::from(tmp[i]));
    }
}

#[inline]
fn push_hex2_lower(out: &mut String, value: u8) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push(char::from(HEX[(value >> 4) as usize]));
    out.push(char::from(HEX[(value & 0xF) as usize]));
}

/// Computes remaining timeout milliseconds before `deadline_ns`, returning `None` if expired.
#[inline]
pub const fn remaining_timeout_ms(deadline_ns: u64, now_ns: u64, min_ms: u64) -> Option<u64> {
    if now_ns >= deadline_ns {
        return None;
    }
    let rem = (deadline_ns - now_ns) / 1_000_000;
    Some(if rem < min_ms { min_ms } else { rem })
}

// ============================================================================
// Domain 1: adb.rs (Bare-metal USB ADB transport & sync)
// ============================================================================

/// Inline-first buffer for ADB `sync:` status replies (`OKAY`/`FAIL`), keeping <= 128 B
/// completely on the stack with zero heap allocations.
pub struct AdbSyncStatusBuf {
    inline: [u8; 128],
    inline_len: usize,
    spill: Vec<u8>,
}

impl Default for AdbSyncStatusBuf {
    fn default() -> Self {
        Self::new()
    }
}

impl AdbSyncStatusBuf {
    /// Creates an empty stack-resident status buffer.
    #[inline]
    pub const fn new() -> Self {
        Self {
            inline: [0u8; 128],
            inline_len: 0,
            spill: Vec::new(),
        }
    }

    /// Clears stored bytes without releasing spill capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.inline_len = 0;
        self.spill.clear();
    }

    /// Returns total accumulated bytes.
    #[inline]
    pub fn len(&self) -> usize {
        if !self.spill.is_empty() {
            self.spill.len()
        } else {
            self.inline_len
        }
    }

    /// Returns `true` when empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Appends `bytes` without heap allocation while total length stays `<= 128`.
    #[inline]
    pub fn extend_from_slice(&mut self, bytes: &[u8]) {
        if !self.spill.is_empty() {
            self.spill.extend_from_slice(bytes);
            return;
        }
        let next = self.inline_len.saturating_add(bytes.len());
        if next <= self.inline.len() {
            self.inline[self.inline_len..next].copy_from_slice(bytes);
            self.inline_len = next;
        } else {
            self.spill.reserve(next);
            self.spill
                .extend_from_slice(&self.inline[..self.inline_len]);
            self.spill.extend_from_slice(bytes);
            self.inline_len = 0;
        }
    }

    /// Borrows accumulated status bytes.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if !self.spill.is_empty() {
            &self.spill
        } else {
            &self.inline[..self.inline_len]
        }
    }

    /// Returns `true` when the buffer has not spilled to the heap.
    #[inline]
    pub fn is_inline(&self) -> bool {
        self.spill.is_empty()
    }
}

/// Converts a `Vec<u8>` into a lossy `String` with zero copy when already valid UTF-8.
#[inline]
pub fn utf8_vec_to_string_lossy(bytes: Vec<u8>) -> String {
    match String::from_utf8(bytes) {
        Ok(s) => s,
        Err(err) => {
            let raw = err.into_bytes();
            let mut out = String::with_capacity(raw.len());
            write_utf8_lossy_into(&raw, &mut out);
            out
        }
    }
}

/// Writes lossy UTF-8 bytes directly into `out`, preserving capacity on reuse.
#[inline]
pub fn write_utf8_lossy_into(bytes: &[u8], out: &mut String) {
    out.clear();
    let mut rest = bytes;
    while !rest.is_empty() {
        match core::str::from_utf8(rest) {
            Ok(valid) => {
                out.push_str(valid);
                break;
            }
            Err(err) => {
                let valid_len = err.valid_up_to();
                if valid_len > 0
                    && let Ok(prefix) = core::str::from_utf8(&rest[..valid_len])
                {
                    out.push_str(prefix);
                }
                out.push('\u{FFFD}');
                let step = err.error_len().unwrap_or(rest.len() - valid_len);
                rest = &rest[valid_len + step..];
            }
        }
    }
}

/// Writes an ADB CNXN banner into `out` (lossy UTF-8 with leading/trailing NUL bytes trimmed).
#[inline]
pub fn write_adb_banner_lossy_into(raw: &[u8], out: &mut String) {
    let mut start = 0usize;
    let mut end = raw.len();
    while start < end && raw[start] == 0 {
        start += 1;
    }
    while end > start && raw[end - 1] == 0 {
        end -= 1;
    }
    write_utf8_lossy_into(&raw[start..end], out);
}

/// Advances the ADB local stream identifier while skipping `0`.
#[inline]
pub const fn adb_next_stream_id(cur: u32) -> u32 {
    let next = cur.wrapping_add(1);
    if next == 0 { 1 } else { next }
}

/// Computes bounded `sync:` DATA chunk payload bytes from negotiated `max_data`.
#[inline]
pub const fn adb_sync_chunk_cap(max_data: u32, sync_data_max: usize) -> usize {
    let avail = (max_data as usize).saturating_sub(8);
    let floored = if avail < 4096 { 4096 } else { avail };
    if floored < sync_data_max {
        floored
    } else {
        sync_data_max
    }
}

/// Decodes up to 4 little-endian RSA public exponent bytes into `u32`.
#[inline]
pub fn adb_rsa_pub_exponent_le(e_le: &[u8]) -> u32 {
    let mut buf = [0u8; 4];
    let n = e_le.len().min(4);
    buf[..n].copy_from_slice(&e_le[..n]);
    u32::from_le_bytes(buf)
}

// ============================================================================
// Domain 2: ui.rs (60 Hz Root Desktop State & Window Loop)
// ============================================================================

/// Returns the CranVR window subtitle without heap allocation.
#[inline]
pub const fn ui_cranvr_subtitle(connected: bool) -> &'static str {
    if connected {
        "Headset connected"
    } else {
        "Waits for a headset"
    }
}

/// Returns `true` when a scroll delta exceeded the 0.1 dp movement threshold.
#[inline]
pub fn ui_scroll_moved(applied_delta: f32) -> bool {
    applied_delta.is_finite() && applied_delta.abs() > 0.1
}

/// Returns `true` when chat scroll position stays pinned within 36 dp of the bottom.
#[inline]
pub fn ui_chat_pinned_to_bottom(val: f32, max: f32) -> bool {
    val.is_finite() && max.is_finite() && (max - val) <= 36.0
}

/// Returns `true` when scrolling to an end position moves more than 0.5 dp.
#[inline]
pub fn ui_scroll_needs_advance(cur: f32, target: f32) -> bool {
    cur.is_finite() && target.is_finite() && (target - cur).abs() > 0.5
}

/// Computes pre-allocated label capacity for a discovered container entry.
#[inline]
pub const fn ui_discovered_label_capacity(program_len: usize, image_len: usize) -> usize {
    if program_len == 0 {
        image_len
    } else {
        program_len
    }
}

// ============================================================================
// Domain 3: openai.rs (Chat Completions Wire Parser & SSE Framing)
// ============================================================================

/// Scans raw LLM output for `<tool_call>...</tool_call>` blocks in a single forward pass with
/// zero heap allocations, invoking `on_visible` for visible slices and `on_tool_call` for each
/// closed inner block.
#[inline]
pub fn scan_inline_tool_calls<'a>(
    text: &'a str,
    mut on_visible: impl FnMut(&'a str),
    mut on_tool_call: impl FnMut(&'a str),
) -> usize {
    let mut rest = text;
    let mut found = 0usize;
    while let Some(open) = rest.find("<tool_call>") {
        if open > 0 {
            on_visible(&rest[..open]);
        }
        let after = &rest[open + 11..];
        let Some(close) = after.find("</tool_call>") else {
            on_visible(&rest[open..]);
            return found;
        };
        on_tool_call(&after[..close]);
        found += 1;
        rest = &after[close + 12..];
    }
    if !rest.is_empty() {
        on_visible(rest);
    }
    found
}

/// Computes pre-reserved output capacity for an SSE role chunk.
#[inline]
pub const fn openai_sse_role_cap(req_id_len: usize, model_len: usize) -> usize {
    196usize
        .saturating_add(req_id_len)
        .saturating_add(model_len)
}

/// Computes pre-reserved output capacity for an SSE incremental content chunk.
#[inline]
pub const fn openai_sse_content_cap(req_id_len: usize, model_len: usize, text_len: usize) -> usize {
    176usize
        .saturating_add(req_id_len)
        .saturating_add(model_len)
        .saturating_add(text_len)
        .saturating_add(text_len / 4)
}

/// Computes pre-reserved output capacity for an SSE tool-call chunk.
#[inline]
pub const fn openai_sse_tool_call_cap(
    req_id_len: usize,
    model_len: usize,
    id_len: usize,
    name_len: usize,
    args_len: usize,
) -> usize {
    256usize
        .saturating_add(req_id_len)
        .saturating_add(model_len)
        .saturating_add(id_len)
        .saturating_add(name_len)
        .saturating_add(args_len)
        .saturating_add(args_len / 4)
}

/// Computes pre-reserved output capacity for the terminal SSE `[DONE]` sequence.
#[inline]
pub const fn openai_sse_done_cap(req_id_len: usize, model_len: usize, with_usage: bool) -> usize {
    let base = 192usize
        .saturating_add(req_id_len)
        .saturating_add(model_len);
    if with_usage {
        base.saturating_add(280)
            .saturating_add(req_id_len)
            .saturating_add(model_len)
    } else {
        base
    }
}

/// Computes pre-reserved output capacity for a non-streaming `chat.completion` JSON response.
#[inline]
pub const fn openai_completion_json_cap(
    req_id_len: usize,
    model_len: usize,
    content_len: usize,
    tool_call_count: usize,
    token_id_count: usize,
) -> usize {
    340usize
        .saturating_add(req_id_len)
        .saturating_add(model_len)
        .saturating_add(content_len)
        .saturating_add(content_len / 4)
        .saturating_add(tool_call_count.saturating_mul(192))
        .saturating_add(token_id_count.saturating_mul(8))
}

// ============================================================================
// Domain 4: file_ops.rs (Storage-Service File Change Queue & Claims)
// ============================================================================

/// Writes `/{vol}{path}` directly into `out` without `core::fmt`.
#[inline]
pub fn write_file_ops_vol_path_into(out: &mut String, vol: &str, path: &str) {
    out.clear();
    out.push('/');
    out.push_str(vol);
    out.push_str(path);
}

/// Writes `"The file service did not start: {why}"` into `out`.
#[inline]
pub fn write_file_ops_service_start_err_into(out: &mut String, why: &str) {
    out.clear();
    out.push_str("The file service did not start: ");
    out.push_str(why);
}

/// Writes `"CranOS does not know the change {id}"` into `out`.
#[inline]
pub fn write_file_ops_unknown_change_err_into(out: &mut String, id: u64) {
    out.clear();
    out.push_str("CranOS does not know the change ");
    push_u64_dec(out, id);
}

// ============================================================================
// Domain 5: vm_snapshot_store.rs (Persistent NVMe Snapshot Store)
// ============================================================================

/// First mismatching field between an expected guest configuration and a persisted slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapshotFieldMismatch {
    /// Static field name (`"image_size"`, `"home_write_seq"`, `"mem_mib"`, `"vcpus"`).
    pub name: &'static str,
    /// Value recorded in the persisted snapshot slot.
    pub saved: u64,
    /// Value expected by the launching guest.
    pub now: u64,
}

/// Comparable guest configuration fields stored in a snapshot slot or expected at load time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapshotGuestShape {
    /// Guest disk image byte size (`0` means wildcard on expected).
    pub image_size: u64,
    /// Home volume write sequence (`0` means wildcard on expected).
    pub home_write_seq: u64,
    /// Configured guest RAM in MiB (`0` means wildcard on expected).
    pub mem_mib: u64,
    /// Configured virtual CPU count (`0` means wildcard on expected).
    pub vcpus: u64,
}

/// Finds the first non-zero expected guest parameter that disagrees with the persisted slot.
#[inline]
pub const fn find_snapshot_expected_mismatch(
    slot: SnapshotGuestShape,
    expected: SnapshotGuestShape,
) -> Option<SnapshotFieldMismatch> {
    if expected.image_size != 0 && slot.image_size != expected.image_size {
        return Some(SnapshotFieldMismatch {
            name: "image_size",
            saved: slot.image_size,
            now: expected.image_size,
        });
    }
    if expected.home_write_seq != 0 && slot.home_write_seq != expected.home_write_seq {
        return Some(SnapshotFieldMismatch {
            name: "home_write_seq",
            saved: slot.home_write_seq,
            now: expected.home_write_seq,
        });
    }
    if expected.mem_mib != 0 && slot.mem_mib != expected.mem_mib {
        return Some(SnapshotFieldMismatch {
            name: "mem_mib",
            saved: slot.mem_mib,
            now: expected.mem_mib,
        });
    }
    if expected.vcpus != 0 && slot.vcpus != expected.vcpus {
        return Some(SnapshotFieldMismatch {
            name: "vcpus",
            saved: slot.vcpus,
            now: expected.vcpus,
        });
    }
    None
}

/// Writes `"{name} {saved} != {now}"` directly into `out`.
#[inline]
pub fn write_snapshot_field_mismatch_into(out: &mut String, m: SnapshotFieldMismatch) {
    out.clear();
    out.push_str(m.name);
    out.push(' ');
    push_u64_dec(out, m.saved);
    out.push_str(" != ");
    push_u64_dec(out, m.now);
}

/// Returns the alternating index bank byte offset (`0` for even `seq`, `index_bytes` for odd).
#[inline]
pub const fn snapshot_store_index_bank_offset(seq: u64, index_bytes: u64) -> u64 {
    if (seq & 1) == 0 { 0 } else { index_bytes }
}

/// Computes 5%-quantized snapshot load progress, returning `None` when idle or total is zero.
#[inline]
pub const fn snapshot_load_percent_step5(
    active_loads: usize,
    done_mib: u64,
    total_mib: u64,
) -> Option<u64> {
    if active_loads == 0 || total_mib == 0 {
        return None;
    }
    let clamped = if done_mib > total_mib {
        total_mib
    } else {
        done_mib
    };
    Some((clamped.saturating_mul(20) / total_mib).saturating_mul(5))
}

/// Computes remaining prefetch RAM headroom (`(used + free_ram) / 2 - used`, saturating).
#[inline]
pub const fn snapshot_prefetch_room_bytes(used_bytes: u64, free_guest_ram: u64) -> u64 {
    let half = used_bytes.saturating_add(free_guest_ram) / 2;
    half.saturating_sub(used_bytes)
}

/// Aligns a backing store file size down to `slot_align` and enforces `min_bytes`.
#[inline]
pub const fn align_down_snapshot_store_cap(
    file_size: u64,
    slot_align: u64,
    min_bytes: u64,
) -> Option<u64> {
    if slot_align == 0 || !slot_align.is_power_of_two() {
        return None;
    }
    let cap = file_size & !(slot_align - 1);
    if cap < min_bytes { None } else { Some(cap) }
}

/// Appends every previously-indexed slot offset absent from `cur_named` into `out_left`.
#[inline]
pub fn collect_removed_snapshot_offsets(
    prev_named: &[u64],
    cur_named: &[u64],
    out_left: &mut Vec<u64>,
) {
    for &place in prev_named {
        if !cur_named.contains(&place) {
            out_left.push(place);
        }
    }
}

// ============================================================================
// Domain 6: virtio_gpu.rs (VirtIO 1.0 2D GPU controlq codecs & errors)
// ============================================================================

const VIRTIO_GPU_CMD_GET_DISPLAY_INFO: u32 = 0x0100;
const VIRTIO_GPU_CMD_RESOURCE_CREATE_2D: u32 = 0x0101;
const VIRTIO_GPU_CMD_RESOURCE_UNREF: u32 = 0x0102;
const VIRTIO_GPU_CMD_SET_SCANOUT: u32 = 0x0103;
const VIRTIO_GPU_CMD_RESOURCE_FLUSH: u32 = 0x0104;
const VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D: u32 = 0x0105;
const VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING: u32 = 0x0106;
const VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM: u32 = 1;
const VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM: u32 = 67;

/// Packs PCI `(bus, dev, func)` into a non-zero `AtomicU32` sentinel value.
#[inline]
pub const fn virtio_gpu_pack_bdf(bus: u8, dev: u8, func: u8) -> u32 {
    (((bus as u32) << 8) | (((dev & 0x1F) as u32) << 3) | ((func & 0x7) as u32)) + 1
}

/// Unpacks a stored BDF sentinel back into `Some((bus, dev, func))` or `None` when `0`.
#[inline]
pub const fn virtio_gpu_unpack_bdf(packed: u32) -> Option<(u8, u8, u8)> {
    if packed == 0 {
        return None;
    }
    let raw = packed - 1;
    Some((
        ((raw >> 8) & 0xFF) as u8,
        ((raw >> 3) & 0x1F) as u8,
        (raw & 0x7) as u8,
    ))
}

/// Computes `(byte_len, page_aligned_alloc_bytes)` for a 32-bpp 2D VirtIO-GPU resource.
#[inline]
pub const fn virtio_gpu_backing_size(width: u32, height: u32) -> Option<(usize, usize)> {
    let Some(pixels) = (width as usize).checked_mul(height as usize) else {
        return None;
    };
    let Some(need) = pixels.checked_mul(4) else {
        return None;
    };
    if need == 0 {
        return None;
    }
    let Some(aligned_sum) = need.checked_add(0xFFF) else {
        return None;
    };
    Some((need, aligned_sum & !0xFFF))
}

/// Encodes a 24-byte `VIRTIO_GPU_CMD_GET_DISPLAY_INFO` request on the stack.
#[inline]
pub fn virtio_gpu_encode_get_display_info() -> [u8; 24] {
    let mut req = [0u8; 24];
    req[0..4].copy_from_slice(&VIRTIO_GPU_CMD_GET_DISPLAY_INFO.to_le_bytes());
    req
}

/// Extracts the first enabled scanout `(width, height)` from a `GET_DISPLAY_INFO` reply.
#[inline]
pub fn virtio_gpu_parse_display_info(resp: &[u8; 24 + 16 * 24]) -> (u32, u32) {
    let rd = |o: usize| u32::from_le_bytes([resp[o], resp[o + 1], resp[o + 2], resp[o + 3]]);
    for i in 0..16 {
        let base = 24 + i * 24;
        let enabled = rd(base + 16);
        let w = rd(base + 8);
        let h = rd(base + 12);
        if enabled != 0 && w > 0 && h > 0 {
            return (w, h);
        }
    }
    (0, 0)
}

/// Encodes a 32-byte `VIRTIO_GPU_CMD_RESOURCE_UNREF` command on the stack.
#[inline]
pub fn virtio_gpu_encode_resource_unref(res_id: u32) -> [u8; 32] {
    let mut req = [0u8; 32];
    req[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_UNREF.to_le_bytes());
    req[24..28].copy_from_slice(&res_id.to_le_bytes());
    req
}

/// Encodes a 40-byte `VIRTIO_GPU_CMD_RESOURCE_CREATE_2D` command on the stack.
#[inline]
pub fn virtio_gpu_encode_resource_create_2d(
    res_id: u32,
    width: u32,
    height: u32,
    bgra: bool,
) -> [u8; 40] {
    let fmt = if bgra {
        VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM
    } else {
        VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM
    };
    let mut req = [0u8; 40];
    req[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_CREATE_2D.to_le_bytes());
    req[24..28].copy_from_slice(&res_id.to_le_bytes());
    req[28..32].copy_from_slice(&fmt.to_le_bytes());
    req[32..36].copy_from_slice(&width.to_le_bytes());
    req[36..40].copy_from_slice(&height.to_le_bytes());
    req
}

/// Encodes a 48-byte `VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING` command on the stack.
#[inline]
pub fn virtio_gpu_encode_resource_attach_backing(
    res_id: u32,
    backing_pa: u64,
    byte_len: u32,
) -> [u8; 48] {
    let mut req = [0u8; 48];
    req[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING.to_le_bytes());
    req[24..28].copy_from_slice(&res_id.to_le_bytes());
    req[28..32].copy_from_slice(&1u32.to_le_bytes());
    req[32..40].copy_from_slice(&backing_pa.to_le_bytes());
    req[40..44].copy_from_slice(&byte_len.to_le_bytes());
    req
}

/// Encodes a 48-byte `VIRTIO_GPU_CMD_SET_SCANOUT` command on the stack.
#[inline]
pub fn virtio_gpu_encode_set_scanout(res_id: u32, width: u32, height: u32) -> [u8; 48] {
    let mut req = [0u8; 48];
    req[0..4].copy_from_slice(&VIRTIO_GPU_CMD_SET_SCANOUT.to_le_bytes());
    req[32..36].copy_from_slice(&width.to_le_bytes());
    req[36..40].copy_from_slice(&height.to_le_bytes());
    req[40..44].copy_from_slice(&0u32.to_le_bytes());
    req[44..48].copy_from_slice(&res_id.to_le_bytes());
    req
}

/// Encodes a 56-byte `VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D` command on the stack.
#[inline]
pub fn virtio_gpu_encode_transfer_to_host_2d(res_id: u32, width: u32, height: u32) -> [u8; 56] {
    let mut req = [0u8; 56];
    req[0..4].copy_from_slice(&VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D.to_le_bytes());
    req[32..36].copy_from_slice(&width.to_le_bytes());
    req[36..40].copy_from_slice(&height.to_le_bytes());
    req[48..52].copy_from_slice(&res_id.to_le_bytes());
    req
}

/// Encodes a 48-byte `VIRTIO_GPU_CMD_RESOURCE_FLUSH` command on the stack.
#[inline]
pub fn virtio_gpu_encode_resource_flush(res_id: u32, width: u32, height: u32) -> [u8; 48] {
    let mut req = [0u8; 48];
    req[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_FLUSH.to_le_bytes());
    req[32..36].copy_from_slice(&width.to_le_bytes());
    req[36..40].copy_from_slice(&height.to_le_bytes());
    req[40..44].copy_from_slice(&res_id.to_le_bytes());
    req
}

/// Writes `"virtio-gpu {label} failed: resp={ty:#x}"` into `out`.
#[inline]
pub fn write_virtio_gpu_cmd_failed_err_into(out: &mut String, label: &str, ty: u32) {
    out.clear();
    out.push_str("virtio-gpu ");
    out.push_str(label);
    out.push_str(" failed: resp=");
    push_hex_lower_u64(out, u64::from(ty));
}

/// Writes `"virtio-gpu-pci {:02x}:{:02x}.{} is reserved or quarantined by Ring-3 driver"` into `out`.
#[inline]
pub fn write_virtio_gpu_reserved_bdf_err_into(out: &mut String, bus: u8, dev: u8, func: u8) {
    out.clear();
    out.push_str("virtio-gpu-pci ");
    push_hex2_lower(out, bus);
    out.push(':');
    push_hex2_lower(out, dev);
    out.push('.');
    push_u64_dec(out, u64::from(func));
    out.push_str(" is reserved or quarantined by Ring-3 driver");
}

/// Writes `"virtio-gpu controlq too small ({max_q})"` into `out`.
#[inline]
pub fn write_virtio_gpu_controlq_small_err_into(out: &mut String, max_q: u16) {
    out.clear();
    out.push_str("virtio-gpu controlq too small (");
    push_u64_dec(out, u64::from(max_q));
    out.push(')');
}

// ============================================================================
// Domain 7: tools_look.rs (Kiwix / File Search / Terminal Status Writers)
// ============================================================================

/// Writes `"Indexing {path}..."` directly into `out`.
#[inline]
pub fn write_tools_indexing_status_into(out: &mut String, path: &str) {
    out.clear();
    out.push_str("Indexing ");
    out.push_str(path);
    out.push_str("...");
}

/// Writes `"Found {count} archive"` / `"Found {count} archives"` directly into `out`.
#[inline]
pub fn write_tools_found_archives_into(out: &mut String, count: usize) {
    out.clear();
    out.push_str("Found ");
    push_u64_dec(out, count as u64);
    out.push_str(if count == 1 { " archive" } else { " archives" });
}

/// Writes `"{prefix}{msg}"` directly into `out` reusing existing capacity.
#[inline]
pub fn write_tools_prefixed_status_into(out: &mut String, prefix: &str, msg: &str) {
    out.clear();
    out.push_str(prefix);
    out.push_str(msg);
}

// ============================================================================
// Domain 8: gpu_hal.rs (PCI Helpers & Zero-Alloc HalError Formatter)
// ============================================================================

/// Extracts `(vendor_id, device_id)` from PCI config offset `0x00`.
#[inline]
pub const fn gpu_hal_pci_vendor_device(id_reg: u32) -> (u16, u16) {
    ((id_reg & 0xFFFF) as u16, ((id_reg >> 16) & 0xFFFF) as u16)
}

/// Returns `true` when PCI class/revision register `0x08` indicates a display controller (`0x03`).
#[inline]
pub const fn gpu_hal_pci_is_display_class(class_reg: u32) -> bool {
    ((class_reg >> 24) & 0xFF) == 0x03
}

/// Returns `8` for multi-function PCI devices (header type bit 7 set), else `1`.
#[inline]
pub const fn gpu_hal_pci_max_functions(hdr_reg: u32) -> u8 {
    if (((hdr_reg >> 16) & 0xFF) & 0x80) != 0 {
        8
    } else {
        1
    }
}

/// Writes the exact `Display` representation of [`HalError`] into `out` with zero `core::fmt`.
#[inline]
pub fn write_gpu_hal_error_into(out: &mut String, err: HalError) {
    out.clear();
    match err {
        HalError::UnsupportedArch(arch) => {
            out.push_str("unsupported GPU architecture ");
            out.push_str(arch.name());
        }
        HalError::IncompatibleQmdArch {
            arch,
            expected_qmd_major,
        } => {
            out.push_str("architecture ");
            out.push_str(arch.name());
            out.push_str(" does not use QMD major version ");
            push_u64_dec(out, u64::from(expected_qmd_major));
        }
        HalError::BinarySmMismatch {
            device_sm,
            binary_sm,
        } => {
            out.push_str("cross-SM binary mismatch: device is sm_");
            push_u64_dec(out, u64::from(device_sm));
            out.push_str(" but binary targets sm_");
            push_u64_dec(out, u64::from(binary_sm));
        }
        HalError::UnalignedAddress { field, addr, align } => {
            out.push_str(field);
            out.push_str(" address ");
            push_hex_lower_u64(out, addr);
            out.push_str(" must be non-zero and ");
            push_u64_dec(out, align);
            out.push_str("-byte aligned");
        }
        HalError::AddressOverflow {
            field,
            addr,
            max_bits,
        } => {
            out.push_str(field);
            out.push_str(" address ");
            push_hex_lower_u64(out, addr);
            out.push_str(" exceeds ");
            push_u64_dec(out, u64::from(max_bits));
            out.push_str("-bit GPU VA limit");
        }
        HalError::ZeroDimension { field } => {
            out.push_str(field);
            out.push_str(" must be non-zero");
        }
        HalError::GridExceedsLimit { axis, value, max } => {
            out.push_str("grid.");
            out.push_str(axis);
            out.push('=');
            push_u64_dec(out, u64::from(value));
            out.push_str(" exceeds limit ");
            push_u64_dec(out, u64::from(max));
        }
        HalError::BlockExceedsLimit {
            dims,
            threads_per_cta,
            max_threads,
        } => {
            out.push_str("block [");
            push_u64_dec(out, u64::from(dims[0]));
            out.push_str(", ");
            push_u64_dec(out, u64::from(dims[1]));
            out.push_str(", ");
            push_u64_dec(out, u64::from(dims[2]));
            out.push_str("] (");
            push_u64_dec(out, u64::from(threads_per_cta));
            out.push_str(" threads/CTA) exceeds limit ");
            push_u64_dec(out, u64::from(max_threads));
        }
        HalError::SharedMemoryExceedsLimit { bytes, max_bytes } => {
            out.push_str("shared memory ");
            push_u64_dec(out, u64::from(bytes));
            out.push_str(" B exceeds ceiling ");
            push_u64_dec(out, u64::from(max_bytes));
            out.push_str(" B");
        }
        HalError::RegisterCountExceedsLimit { regs, max_regs } => {
            out.push_str("register count ");
            push_u64_dec(out, u64::from(regs));
            out.push_str(" exceeds ceiling ");
            push_u64_dec(out, u64::from(max_regs));
        }
        HalError::InvalidConstantBufferSize {
            bank,
            bytes,
            max_bytes,
        } => {
            out.push_str("constant buffer bank ");
            push_u64_dec(out, u64::from(bank));
            out.push_str(" size ");
            push_u64_dec(out, u64::from(bytes));
            out.push_str(" B must be non-zero, 16-byte aligned, <= ");
            push_u64_dec(out, u64::from(max_bytes));
            out.push_str(" B");
        }
        HalError::InvalidSubchannel { subchannel } => {
            out.push_str("subchannel ");
            push_u64_dec(out, u64::from(subchannel));
            out.push_str(" out of hardware range 0..=7");
        }
        HalError::InvalidDmaRange { reason } => {
            out.push_str("invalid DMA range: ");
            out.push_str(reason);
        }
        HalError::PushbufOverflow {
            needed_dwords,
            remaining_dwords,
        } => {
            out.push_str("pushbuffer overflow: need ");
            push_u64_dec(out, needed_dwords as u64);
            out.push_str(" dwords, only ");
            push_u64_dec(out, remaining_dwords as u64);
            out.push_str(" left");
        }
        HalError::MalformedCommand { reason } => {
            out.push_str("malformed command: ");
            out.push_str(reason);
        }
    }
}

// ============================================================================
// Domain 9: remote_window.rs (CRNW/CRNF Framing & Pixel Sampling)
// ============================================================================

/// Parses a remote input kind opcode or alias (`2`/`move`, `3`/`button`, `4`/`key`).
#[inline]
pub fn remote_window_parse_input_kind(raw: &str) -> Option<u8> {
    match raw {
        "2" | "move" | "pointer_move" => Some(2),
        "3" | "button" | "pointer_button" => Some(3),
        "4" | "key" | "key_event" => Some(4),
        _ => None,
    }
}

/// Samples top-left corner and center RGBA pixels safely with bounds clamping.
#[inline]
pub fn remote_window_sample_corner_center(
    frame_rgba: &[u8],
    width: u32,
    height: u32,
) -> ([u8; 4], [u8; 4]) {
    let corner = match frame_rgba.get(0..4) {
        Some(sl) => [sl[0], sl[1], sl[2], sl[3]],
        None => [0; 4],
    };
    let center = (height as usize / 2)
        .checked_mul(width as usize)
        .and_then(|row| row.checked_add(width as usize / 2))
        .and_then(|px| px.checked_mul(4))
        .and_then(|off| frame_rgba.get(off..off.checked_add(4)?))
        .map_or([0; 4], |sl| [sl[0], sl[1], sl[2], sl[3]]);
    (corner, center)
}

/// Checks whether `buf_len` holds a complete non-empty `width * height * 4` RGBA frame.
#[inline]
pub const fn remote_window_has_complete_frame(width: u32, height: u32, buf_len: usize) -> bool {
    if width == 0 || height == 0 {
        return false;
    }
    let Some(pixels) = (width as usize).checked_mul(height as usize) else {
        return false;
    };
    let Some(bytes) = pixels.checked_mul(4) else {
        return false;
    };
    buf_len >= bytes
}

/// Writes `"unsupported remote pixel format {fmt}"` into `out`.
#[inline]
pub fn write_remote_unsupported_fmt_err_into(out: &mut String, fmt: u32) {
    out.clear();
    out.push_str("unsupported remote pixel format ");
    push_u64_dec(out, u64::from(fmt));
}

/// Writes `"remote frame dimensions out of range ({width}x{height})"` into `out`.
#[inline]
pub fn write_remote_dims_err_into(out: &mut String, width: u32, height: u32) {
    out.clear();
    out.push_str("remote frame dimensions out of range (");
    push_u64_dec(out, u64::from(width));
    out.push('x');
    push_u64_dec(out, u64::from(height));
    out.push(')');
}

/// Writes `"remote frame length mismatch (got {wire_len}, expected {payload_len})"` into `out`.
#[inline]
pub fn write_remote_len_mismatch_err_into(out: &mut String, wire_len: usize, payload_len: usize) {
    out.clear();
    out.push_str("remote frame length mismatch (got ");
    push_u64_dec(out, wire_len as u64);
    out.push_str(", expected ");
    push_u64_dec(out, payload_len as u64);
    out.push(')');
}

// ============================================================================
// Domain 10: cow_snapshot_pool.rs (Zero-DOM JSON & CowPoolError Writers)
// ============================================================================

#[inline]
fn push_cow_report_json(out: &mut String, r: CowPoolSelftestReport) {
    out.push_str("{\"blocked_invalid_probes\":");
    push_u64_dec(out, r.blocked_invalid_probes);
    out.push_str(",\"capacity_frames\":");
    push_u64_dec(out, r.capacity_frames as u64);
    out.push_str(",\"clean_base_evictions\":");
    push_u64_dec(out, r.clean_base_evictions);
    out.push_str(",\"conservation_verified\":");
    out.push_str(if r.conservation_verified {
        "true"
    } else {
        "false"
    });
    out.push_str(",\"cow_copies\":");
    push_u64_dec(out, r.cow_copies);
    out.push_str(",\"cow_splits\":");
    push_u64_dec(out, r.cow_splits);
    out.push_str(",\"leaked_frames\":");
    push_u64_dec(out, r.leaked_frames as u64);
    out.push_str(",\"linux_forks_tested\":");
    push_u64_dec(out, r.linux_forks_tested as u64);
    out.push_str(",\"nvme_demand_loads\":");
    push_u64_dec(out, r.nvme_demand_loads);
    out.push_str(",\"peak_dedup_ratio_x100\":");
    push_u64_dec(out, u64::from(r.peak_dedup_ratio_x100));
    out.push_str(",\"peak_dedup_savings_bps\":");
    push_u64_dec(out, u64::from(r.peak_dedup_savings_bps));
    out.push_str(",\"windows_forks_tested\":");
    push_u64_dec(out, r.windows_forks_tested as u64);
    out.push('}');
}

/// Writes `/vm/cow-pool/status` JSON (exact alphabetical key order + trailing newline) directly
/// into `out` with zero `serde_json::Value` allocations.
#[inline]
pub fn write_cow_pool_status_json_into(
    out: &mut String,
    runs: u64,
    last: Option<CowPoolSelftestReport>,
) {
    out.clear();
    out.push_str("{\"bounds\":{\"max_container_forks\":");
    push_u64_dec(out, MAX_CONTAINER_FORKS as u64);
    out.push_str(",\"max_hot_working_set\":");
    push_u64_dec(out, MAX_HOT_WORKING_SET as u64);
    out.push_str(",\"max_pool_capacity_frames\":");
    push_u64_dec(out, MAX_POOL_CAPACITY_FRAMES as u64);
    out.push_str(",\"max_snapshot_bases\":");
    push_u64_dec(out, MAX_SNAPSHOT_BASES as u64);
    out.push_str(",\"page_size_2m\":");
    push_u64_dec(out, PAGE_SIZE_2M as u64);
    out.push_str(",\"page_size_4k\":");
    push_u64_dec(out, PAGE_SIZE_4K as u64);
    out.push_str("},\"ok\":true,\"selftest\":{\"last\":");
    match last {
        Some(r) => push_cow_report_json(out, r),
        None => out.push_str("null"),
    }
    out.push_str(",\"runs\":");
    push_u64_dec(out, runs);
    out.push_str("},\"version\":");
    push_u64_dec(out, u64::from(COW_POOL_VERSION));
    out.push_str("}\n");
}

/// Writes `/vm/cow-pool/selftest` JSON (exact alphabetical key order + trailing newline) directly
/// into `out` with zero `serde_json::Value` allocations.
#[inline]
pub fn write_cow_pool_selftest_json_into(
    out: &mut String,
    runs: u64,
    report: CowPoolSelftestReport,
) {
    out.clear();
    out.push_str("{\"ok\":true,\"report\":");
    push_cow_report_json(out, report);
    out.push_str(",\"selftest_runs\":");
    push_u64_dec(out, runs);
    out.push_str(",\"version\":");
    push_u64_dec(out, u64::from(COW_POOL_VERSION));
    out.push_str("}\n");
}

/// Writes `"cow snapshot pool selftest failed conservation: leaked_frames={leaked}"` into `out`.
#[inline]
pub fn write_cow_pool_conservation_err_into(out: &mut String, leaked_frames: usize) {
    out.clear();
    out.push_str("cow snapshot pool selftest failed conservation: leaked_frames=");
    push_u64_dec(out, leaked_frames as u64);
}

/// Writes the exact `Display` representation of [`CowPoolError`] into `out` without `core::fmt`.
#[inline]
pub fn write_cow_pool_error_into(out: &mut String, err: &CowPoolError) {
    out.clear();
    match err {
        CowPoolError::InvalidCapacity => {
            out.push_str("pool capacity must be in 1..=");
            push_u64_dec(out, MAX_POOL_CAPACITY_FRAMES as u64);
            out.push_str(" frames");
        }
        CowPoolError::InvalidDescriptor(msg) => {
            out.push_str("invalid snapshot descriptor: ");
            out.push_str(msg);
        }
        CowPoolError::DuplicateBase(id) => {
            out.push_str("snapshot base ");
            push_u64_dec(out, id.0);
            out.push_str(" is already registered");
        }
        CowPoolError::BaseLimitExceeded => {
            out.push_str("snapshot base limit (");
            push_u64_dec(out, MAX_SNAPSHOT_BASES as u64);
            out.push_str(") reached");
        }
        CowPoolError::BaseNotFound(id) => {
            out.push_str("snapshot base ");
            push_u64_dec(out, id.0);
            out.push_str(" not found");
        }
        CowPoolError::BaseStillReferenced {
            base_id,
            active_forks,
        } => {
            out.push_str("cannot unregister snapshot base ");
            push_u64_dec(out, base_id.0);
            out.push_str(": ");
            push_u64_dec(out, *active_forks as u64);
            out.push_str(" active fork(s) still attached");
        }
        CowPoolError::ForkLimitExceeded => {
            out.push_str("container fork limit (");
            push_u64_dec(out, MAX_CONTAINER_FORKS as u64);
            out.push_str(") reached");
        }
        CowPoolError::ForkNotFound(id) => {
            out.push_str("container fork ");
            push_u64_dec(out, id.0);
            out.push_str(" not found or destroyed");
        }
        CowPoolError::GfnOutOfRange { gfn, total_gfns } => {
            out.push_str("GFN ");
            push_u64_dec(out, gfn.0);
            out.push_str(" out of range (total_gfns=");
            push_u64_dec(out, *total_gfns);
            out.push(')');
        }
        CowPoolError::PoolExhausted {
            needed,
            free,
            evictable,
        } => {
            out.push_str("physical frame pool exhausted: needed=");
            push_u64_dec(out, *needed as u64);
            out.push_str(", free=");
            push_u64_dec(out, *free as u64);
            out.push_str(", evictable=");
            push_u64_dec(out, *evictable as u64);
        }
        CowPoolError::BackingStoreError(msg) => {
            out.push_str("NVMe backing store error: ");
            out.push_str(msg);
        }
        CowPoolError::PageSliceOutOfBounds { offset, len } => {
            out.push_str("page slice [");
            push_u64_dec(out, *offset as u64);
            out.push_str("..+");
            push_u64_dec(out, *len as u64);
            out.push_str(") exceeds ");
            push_u64_dec(out, PAGE_SIZE_4K as u64);
            out.push_str("-byte page");
        }
        CowPoolError::AccessModeDenied { gfn, mode } => {
            out.push_str(mode.as_str());
            out.push_str(" access denied on shared read-only GFN ");
            push_u64_dec(out, gfn.0);
        }
        CowPoolError::ConservationViolation(msg) => {
            out.push_str("frame conservation violation: ");
            out.push_str(msg);
        }
    }
}
