#![forbid(unsafe_code)]

//! Pure-safe, zero-allocation hot-path codecs, stack-inline containers, parsers, and formatters
//! shared by bare-metal `wifi/ax200`, `xhci`, `ext4`, `ntfs`, `hda`, `hda/stream`,
//! `svm_uefi/stored`, `svm_uefi/settings`, and `wgpu_host`.

use alloc::string::String;
use alloc::vec::Vec;

use crate::audio::mixer::{ActiveSource, Source};
use crate::compositor::{PixelRect, union_opt_rect};
use crate::fs_hotpath::NtfsDataRun;
use crate::openai_sse::push_u64_dec;
use crate::win_snapshot::WinSnapshotError;

const EMPTY_NTFS_RUN: NtfsDataRun = NtfsDataRun {
    lcn: None,
    clusters: 0,
};

// ============================================================================
// Domain 1: wifi/ax200.rs (Wi-Fi 6 RX/TX Datapath Helpers)
// ============================================================================

/// Computes combined antenna RX RSSI in dBm (`-127..=0`) from AX200 descriptor energies.
#[inline]
pub const fn ax200_rx_rssi_dbm(energy_a: u8, energy_b: u8) -> i8 {
    let rssi_a = if energy_a != 0 {
        -(energy_a as i16)
    } else {
        -127
    };
    let rssi_b = if energy_b != 0 {
        -(energy_b as i16)
    } else {
        -127
    };
    let best = if rssi_a >= rssi_b { rssi_a } else { rssi_b };
    let clamped = if best < -127 {
        -127
    } else if best > 0 {
        0
    } else {
        best
    };
    clamped as i8
}

/// Decodes the big-endian EtherType from a decapsulated 802.11 payload slice.
#[inline]
pub const fn ax200_rx_eth_type(type_and_payload: &[u8]) -> Option<u16> {
    if type_and_payload.len() < 2 {
        return None;
    }
    Some(u16::from_be_bytes([
        type_and_payload[0],
        type_and_payload[1],
    ]))
}

/// Writes an Ethernet II frame (`dst_mac || src_mac || type_and_payload`) into `out`,
/// reusing `out`'s existing heap buffer capacity.
#[inline]
pub fn ax200_build_eth_frame_into(
    dst_mac: [u8; 6],
    src_mac: [u8; 6],
    type_and_payload: &[u8],
    out: &mut Vec<u8>,
) {
    out.clear();
    let total = 12usize.saturating_add(type_and_payload.len());
    out.reserve(total);
    out.extend_from_slice(&dst_mac);
    out.extend_from_slice(&src_mac);
    out.extend_from_slice(type_and_payload);
}

/// Advances the 12-bit 802.11 TX sequence number modulo `4096`.
#[inline]
pub const fn ax200_next_tx_seq(seq: u16) -> u16 {
    seq.wrapping_add(1) & 0x0FFF
}

/// Returns `true` when an AX200 `CSR_INT` read represents a live, non-disconnected interrupt mask.
#[inline]
pub const fn ax200_csr_int_valid(csr_int: u32) -> bool {
    csr_int != 0 && csr_int != 0xFFFF_FFFF && (csr_int & 0xFFFF_FFF0) != 0xA5A5_A5A0
}

// ============================================================================
// Domain 2: xhci.rs (Stack-Inline DMA Page Lists & USB Protocol Helpers)
// ============================================================================

/// Inline-first list of physical DMA page addresses for mediated USB device attach/unplug.
/// Holds up to 64 DMA pages completely on the stack (covering 31 endpoints + EP0) with zero
/// heap allocations, spilling lazily only for unusually large composite devices.
pub struct XhciDmaPageList {
    inline: [u64; 64],
    inline_len: usize,
    spill: Vec<u64>,
}

impl Default for XhciDmaPageList {
    fn default() -> Self {
        Self::new()
    }
}

impl XhciDmaPageList {
    /// Creates an empty stack-resident DMA page list.
    #[inline]
    pub const fn new() -> Self {
        Self {
            inline: [0u64; 64],
            inline_len: 0,
            spill: Vec::new(),
        }
    }

    /// Clears stored page addresses while retaining spill capacity if already spilled.
    #[inline]
    pub fn clear(&mut self) {
        self.inline_len = 0;
        self.spill.clear();
    }

    /// Pushes a physical DMA page address without heap allocation while count `<= 64`.
    #[inline]
    pub fn push(&mut self, phys: u64) {
        if !self.spill.is_empty() {
            self.spill.push(phys);
            return;
        }
        if self.inline_len < self.inline.len() {
            self.inline[self.inline_len] = phys;
            self.inline_len += 1;
        } else {
            self.spill.reserve(self.inline.len() + 16);
            self.spill.extend_from_slice(&self.inline);
            self.spill.push(phys);
            self.inline_len = 0;
        }
    }

    /// Borrows all recorded physical DMA page addresses.
    #[inline]
    pub fn as_slice(&self) -> &[u64] {
        if !self.spill.is_empty() {
            &self.spill
        } else {
            &self.inline[..self.inline_len]
        }
    }

    /// Returns total recorded page count.
    #[inline]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    /// Returns `true` when no pages are recorded.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` when storage remains completely on the stack.
    #[inline]
    pub fn is_inline(&self) -> bool {
        self.spill.is_empty()
    }
}

/// Converts a USB descriptor `bInterval` and xHCI port speed code into an xHCI endpoint
/// context `Interval` exponent (`0..=15`).
#[inline]
pub const fn xhci_intr_interval(speed: u32, raw_interval: u8) -> u32 {
    match speed {
        1 | 2 => {
            let ms = if raw_interval == 0 {
                1u32
            } else {
                raw_interval as u32
            };
            let mut p = 0u32;
            while (1u32 << p) < ms && p < 8 {
                p += 1;
            }
            let v = p + 3;
            if v < 3 {
                3
            } else if v > 10 {
                10
            } else {
                v
            }
        }
        _ => {
            let v = (raw_interval as u32).saturating_sub(1);
            if v > 15 { 15 } else { v }
        }
    }
}

/// Converts a USB endpoint address (`bEndpointAddress`) into a validated xHCI Device Context
/// Index (`2..32`), returning `None` for EP0 or out-of-range indices.
#[inline]
pub const fn xhci_ep_dci(ep_addr: u8) -> Option<u8> {
    let is_in = (ep_addr & 0x80) != 0;
    let ep_num = ep_addr & 0x0F;
    let dci = if is_in { ep_num * 2 + 1 } else { ep_num * 2 };
    if dci >= 2 && dci < 32 {
        Some(dci)
    } else {
        None
    }
}

/// Tests whether bit `port_index` is set in a USB hub interrupt status-change bitmap.
#[inline]
pub fn xhci_hub_port_changed(bits: &[u8], port_index: usize) -> bool {
    bits.get(port_index / 8)
        .is_some_and(|byte| (byte & (1u8 << (port_index % 8))) != 0)
}

/// Decodes set port numbers from a 64-bit xHCI connected-port bitmask into `out`.
#[inline]
pub fn xhci_collect_connected_ports(mut mask: u64, out: &mut Vec<u8>) {
    out.clear();
    out.reserve(mask.count_ones() as usize);
    while mask != 0 {
        let port = mask.trailing_zeros() as u8;
        mask &= mask - 1;
        out.push(port);
    }
}

// ============================================================================
// Domain 3: ext4.rs (Zero-Alloc Directory Search, Grep & Container Helpers)
// ============================================================================

/// Returns `true` when `name` has an ASCII case-insensitive `.gguf` suffix with a non-empty stem.
#[inline]
pub fn ext4_is_gguf_filename(name: &str) -> bool {
    let nb = name.as_bytes();
    nb.len() > 5 && nb[nb.len() - 5..].eq_ignore_ascii_case(b".gguf")
}

/// Returns `true` for hidden entries or build directories skipped during `search_files`/`grep_dir`.
#[inline]
pub fn ext4_is_skipped_search_dir(name: &str) -> bool {
    name.starts_with('.') || name == "target" || name == "node_modules"
}

/// Validates a container image or entrypoint identifier (`1..=48` ASCII alnum/`_`/`-`, leading alnum).
#[inline]
pub fn ext4_is_valid_container_ident(s: &str) -> bool {
    let bytes = s.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= 48
        && bytes[0].is_ascii_alphanumeric()
        && bytes
            .iter()
            .all(|&c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))
}

/// Extracts the trimmed UTF-8 volume label slice from a 1024-byte ext4 superblock without allocation.
#[inline]
pub fn ext4_parse_label_str(sb: &[u8; 1024]) -> &str {
    let raw = &sb[0x78..0x88];
    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    core::str::from_utf8(&raw[..end]).unwrap_or("").trim()
}

/// Converts a `Vec<u8>` to a lossy `String` with zero extra allocation or copy when already valid UTF-8.
#[inline]
pub fn ext4_bytes_to_string_lossy_zero_copy(bytes: Vec<u8>) -> String {
    match String::from_utf8(bytes) {
        Ok(s) => s,
        Err(err) => {
            let raw = err.into_bytes();
            let mut out = String::with_capacity(raw.len());
            let mut rest = raw.as_slice();
            while !rest.is_empty() {
                match core::str::from_utf8(rest) {
                    Ok(valid) => {
                        out.push_str(valid);
                        break;
                    }
                    Err(e) => {
                        let valid_len = e.valid_up_to();
                        if valid_len > 0
                            && let Ok(prefix) = core::str::from_utf8(&rest[..valid_len])
                        {
                            out.push_str(prefix);
                        }
                        out.push('\u{FFFD}');
                        let step = e.error_len().unwrap_or(rest.len() - valid_len);
                        rest = &rest[valid_len + step..];
                    }
                }
            }
            out
        }
    }
}

/// Truncates `s` to at most `max_bytes` bytes at a valid UTF-8 character boundary.
#[inline]
pub fn ext4_truncate_utf8_at_max(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut cut = max_bytes;
    while cut > 0 && !s.is_char_boundary(cut) {
        cut -= 1;
    }
    &s[..cut]
}

/// Writes `{cur_path}/{name}` (omitting duplicate leading `/` when `cur_path == "/"`) and optional
/// trailing `/` into `out`.
#[inline]
pub fn ext4_write_joined_path_into(
    cur_path: &str,
    name: &str,
    trailing_slash: bool,
    out: &mut String,
) {
    out.clear();
    let cap = (if cur_path == "/" {
        1
    } else {
        cur_path.len() + 1
    })
    .saturating_add(name.len())
    .saturating_add(usize::from(trailing_slash));
    out.reserve(cap);
    if cur_path != "/" {
        out.push_str(cur_path);
    }
    out.push('/');
    out.push_str(name);
    if trailing_slash {
        out.push('/');
    }
}

/// Joins normalized path components with leading `/` (`"/"` when empty) directly into `out`.
#[inline]
pub fn ext4_write_joined_components_into(names: &[String], out: &mut String) {
    out.clear();
    let total_len: usize = names.iter().map(|n| 1 + n.len()).sum::<usize>().max(1);
    out.reserve(total_len);
    if names.is_empty() {
        out.push('/');
    } else {
        for name in names {
            out.push('/');
            out.push_str(name);
        }
    }
}

/// Appends one `grep_dir` hit line (`{cur_path}/{name}:{line_num}: {snippet}\n`) without `core::fmt`.
#[inline]
pub fn write_ext4_grep_hit_line_into(
    out: &mut String,
    cur_path: &str,
    name: &str,
    line_num: usize,
    snippet: &str,
) {
    if cur_path != "/" {
        out.push_str(cur_path);
    }
    out.push('/');
    out.push_str(name);
    out.push(':');
    push_u64_dec(out, line_num as u64);
    out.push_str(": ");
    out.push_str(snippet);
    out.push('\n');
}

/// Appends the zero-match `grep_dir` footer directly into `out` without `core::fmt`.
#[inline]
pub fn write_ext4_grep_zero_summary_into(
    out: &mut String,
    pattern: &str,
    dir: &str,
    files_scanned: usize,
) {
    out.push_str("0 matches for '");
    out.push_str(pattern);
    out.push_str("' under ");
    out.push_str(dir);
    out.push_str(" (scanned ");
    push_u64_dec(out, files_scanned as u64);
    out.push_str(" files)");
}

/// Appends the non-zero `grep_dir` hit summary footer directly into `out` without `core::fmt`.
#[inline]
pub fn write_ext4_grep_hits_summary_into(out: &mut String, hits: usize, files_scanned: usize) {
    out.push('(');
    push_u64_dec(out, hits as u64);
    out.push_str(" match(es) across ");
    push_u64_dec(out, files_scanned as u64);
    out.push_str(" scanned files)");
}

// ============================================================================
// Domain 4: ntfs.rs (Stack-Inline Data Run Lists & VBR Geometry Parser)
// ============================================================================

/// Inline-first NTFS data run list keeping up to 32 runs completely on the stack (eliminating
/// per-lookup and per-read `Vec<NtfsDataRun>` heap allocations on normal files and directories).
pub struct NtfsDataRunList {
    inline: [NtfsDataRun; 32],
    inline_len: usize,
    spill: Vec<NtfsDataRun>,
}

impl Default for NtfsDataRunList {
    fn default() -> Self {
        Self::new()
    }
}

impl NtfsDataRunList {
    /// Creates an empty stack-resident NTFS data run list.
    #[inline]
    pub const fn new() -> Self {
        Self {
            inline: [EMPTY_NTFS_RUN; 32],
            inline_len: 0,
            spill: Vec::new(),
        }
    }

    /// Clears stored runs while preserving spill capacity if already spilled.
    #[inline]
    pub fn clear(&mut self) {
        self.inline_len = 0;
        self.spill.clear();
    }

    /// Appends one decoded data run without heap allocation while count `<= 32`.
    #[inline]
    pub fn push(&mut self, run: NtfsDataRun) {
        if !self.spill.is_empty() {
            self.spill.push(run);
            return;
        }
        if self.inline_len < self.inline.len() {
            self.inline[self.inline_len] = run;
            self.inline_len += 1;
        } else {
            self.spill.reserve(self.inline.len() + 16);
            self.spill.extend_from_slice(&self.inline);
            self.spill.push(run);
            self.inline_len = 0;
        }
    }

    /// Borrows all decoded data runs.
    #[inline]
    pub fn as_slice(&self) -> &[NtfsDataRun] {
        if !self.spill.is_empty() {
            &self.spill
        } else {
            &self.inline[..self.inline_len]
        }
    }

    /// Returns total decoded run count.
    #[inline]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    /// Returns `true` when empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` when storage has not spilled to the heap.
    #[inline]
    pub fn is_inline(&self) -> bool {
        self.spill.is_empty()
    }
}

/// Decodes NTFS non-resident data runs directly into a stack-inline [`NtfsDataRunList`] in a
/// single tight loop without cross-function iterator overhead or heap allocations (`<= 32` runs).
#[inline]
pub fn decode_ntfs_data_runs_inline(raw: &[u8], out: &mut NtfsDataRunList) {
    let mut pos = 0usize;
    let mut cur_lcn = 0i64;
    let len = raw.len();
    while pos < len {
        let hdr = raw[pos];
        pos += 1;
        if hdr == 0 {
            break;
        }
        let len_sz = (hdr & 0x0F) as usize;
        let off_sz = ((hdr >> 4) & 0x0F) as usize;
        let span = len_sz + off_sz;
        if len_sz == 0 || len_sz > 8 || off_sz > 8 || pos.saturating_add(span) > len {
            break;
        }
        let mut clusters = 0u64;
        for i in 0..len_sz {
            clusters |= u64::from(raw[pos + i]) << (i * 8);
        }
        pos += len_sz;
        let lcn = if off_sz == 0 {
            None
        } else {
            let mut delta = 0i64;
            for i in 0..off_sz {
                delta |= i64::from(raw[pos + i]) << (i * 8);
            }
            let sign_bit = 1i64 << (off_sz * 8 - 1);
            if off_sz < 8 && (delta & sign_bit) != 0 {
                delta |= !((1i64 << (off_sz * 8)) - 1);
            }
            pos += off_sz;
            cur_lcn = cur_lcn.wrapping_add(delta);
            if cur_lcn >= 0 {
                Some(cur_lcn as u64)
            } else {
                None
            }
        };
        if clusters > 0 {
            out.push(NtfsDataRun { lcn, clusters });
        }
    }
}

/// Validated NTFS VBR/BPB geometry fields parsed from sector 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NtfsVbrGeometry {
    /// Bytes per cluster (`bytes_per_sector * sectors_per_cluster`).
    pub cluster_size: usize,
    /// Starting logical cluster number of `$MFT`.
    pub mft_lcn: u64,
    /// Size of each MFT record in bytes (`512..=16384`).
    pub mft_record_size: usize,
    /// Size of each `$INDEX_ALLOCATION` INDX block in bytes (`512..=65536`).
    pub index_block_size: usize,
}

/// Parses and validates an NTFS Volume Boot Record (`512` bytes) fail-closed.
#[inline]
pub fn ntfs_parse_vbr_geometry(vbr: &[u8; 512]) -> Option<NtfsVbrGeometry> {
    if &vbr[3..11] != b"NTFS    " {
        return None;
    }
    let bytes_per_sec = u16::from_le_bytes([vbr[11], vbr[12]]) as usize;
    let secs_per_clus = vbr[13] as usize;
    if !(512..=4096).contains(&bytes_per_sec)
        || !bytes_per_sec.is_power_of_two()
        || secs_per_clus == 0
        || !secs_per_clus.is_power_of_two()
    {
        return None;
    }
    let cluster_size = bytes_per_sec.checked_mul(secs_per_clus)?;
    let mft_lcn = u64::from_le_bytes([
        vbr[48], vbr[49], vbr[50], vbr[51], vbr[52], vbr[53], vbr[54], vbr[55],
    ]);
    if mft_lcn == 0 {
        return None;
    }
    let raw_mft_sz = vbr[64] as i8;
    let mft_record_size = if raw_mft_sz > 0 {
        (raw_mft_sz as usize).checked_mul(cluster_size)?
    } else if (-16..0).contains(&raw_mft_sz) {
        1usize << ((-raw_mft_sz) as u32)
    } else {
        1024
    };
    let raw_idx_sz = vbr[68] as i8;
    let index_block_size = if raw_idx_sz > 0 {
        (raw_idx_sz as usize).checked_mul(cluster_size)?
    } else if (-16..0).contains(&raw_idx_sz) {
        1usize << ((-raw_idx_sz) as u32)
    } else {
        4096
    };
    if !(512..=16384).contains(&mft_record_size) || !(512..=65536).contains(&index_block_size) {
        return None;
    }
    Some(NtfsVbrGeometry {
        cluster_size,
        mft_lcn,
        mft_record_size,
        index_block_size,
    })
}

/// Computes the bounded number of `$INDEX_ALLOCATION` blocks covered by `runs`.
#[inline]
pub fn ntfs_index_block_count(
    runs: &[NtfsDataRun],
    cluster_size: usize,
    alloc_size: u64,
    index_block_size: usize,
    max_cap: usize,
) -> usize {
    if index_block_size == 0 || cluster_size == 0 {
        return 0;
    }
    let mut total_run_bytes = 0u64;
    for r in runs {
        total_run_bytes =
            total_run_bytes.saturating_add(r.clusters.saturating_mul(cluster_size as u64));
    }
    let eff_bytes = if alloc_size > 0 {
        alloc_size.min(total_run_bytes)
    } else {
        total_run_bytes
    };
    let blocks = eff_bytes / (index_block_size as u64);
    let capped = blocks.min(max_cap as u64);
    capped as usize
}

// ============================================================================
// Domain 5: hda.rs & hda/stream.rs (Audio Synth, PCI Selection & Mixer Slots)
// ============================================================================

/// Synthesized audio voice token classification used by `hda::parse_voice`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HdaSynthVoiceKind {
    /// Rest / silent token (`""`, `"R"`, `"REST"`, `"-"`).
    Rest,
    /// Kick drum (`"K"`, `"KICK"`, `"BD"`).
    Kick,
    /// Snare drum (`"S"`, `"SNARE"`, `"SD"`).
    Snare,
    /// Hi-hat (`"H"`, `"HIHAT"`, `"HH"`, `"HAT"`).
    HiHat,
    /// Hand clap (`"P"`, `"CLAP"`, `"CP"`).
    Clap,
    /// Tom drum (`"T"`, `"TOM"`).
    Tom,
    /// Pitch note token to be resolved via `note_name_to_hz`.
    Note,
}

/// Classifies a single synth step voice token without heap allocation.
#[inline]
pub fn hda_classify_voice_token(token: &str) -> HdaSynthVoiceKind {
    let t = token.trim();
    if t.is_empty() || t.eq_ignore_ascii_case("R") || t.eq_ignore_ascii_case("REST") || t == "-" {
        HdaSynthVoiceKind::Rest
    } else if t.eq_ignore_ascii_case("K")
        || t.eq_ignore_ascii_case("KICK")
        || t.eq_ignore_ascii_case("BD")
    {
        HdaSynthVoiceKind::Kick
    } else if t.eq_ignore_ascii_case("S")
        || t.eq_ignore_ascii_case("SNARE")
        || t.eq_ignore_ascii_case("SD")
    {
        HdaSynthVoiceKind::Snare
    } else if t.eq_ignore_ascii_case("H")
        || t.eq_ignore_ascii_case("HIHAT")
        || t.eq_ignore_ascii_case("HH")
        || t.eq_ignore_ascii_case("HAT")
    {
        HdaSynthVoiceKind::HiHat
    } else if t.eq_ignore_ascii_case("P")
        || t.eq_ignore_ascii_case("CLAP")
        || t.eq_ignore_ascii_case("CP")
    {
        HdaSynthVoiceKind::Clap
    } else if t.eq_ignore_ascii_case("T") || t.eq_ignore_ascii_case("TOM") {
        HdaSynthVoiceKind::Tom
    } else {
        HdaSynthVoiceKind::Note
    }
}

/// Applies gentle soft-saturation shaping and scales to a clamped signed 16-bit PCM sample.
#[inline]
pub fn hda_soft_clip_s16le(scaled: f64, master_amp: f64) -> i16 {
    if !scaled.is_finite() || !master_amp.is_finite() {
        return 0;
    }
    let shaped = if scaled > 1.0 {
        1.0 - 0.15 / scaled
    } else if scaled < -1.0 {
        -1.0 - 0.15 / scaled
    } else {
        scaled
    };
    ((shaped * master_amp) as i32).clamp(-30000, 30000) as i16
}

/// Returns the static HDA controller state label (`"none"`, `"lost"`, `"playing"`, or `"idle"`).
#[inline]
pub const fn hda_state_label(ready: bool, usable: bool, playing: bool) -> &'static str {
    if !ready {
        "none"
    } else if !usable {
        "lost"
    } else if playing {
        "playing"
    } else {
        "idle"
    }
}

/// Decodes the stored HDA controller PCI `(bus, dev, func)` when ready and claimed.
#[inline]
pub const fn hda_decode_pci_bdf(ready: bool, packed: u32) -> Option<(u8, u8, u8)> {
    let [none, bus, dev, func] = packed.to_be_bytes();
    if ready && none == 0 {
        Some((bus, dev, func))
    } else {
        None
    }
}

/// Stable-sorts PCI HDA controller candidate indices on the stack so non-NVIDIA motherboard analog
/// controllers are probed before GPU HDMI controllers (zero heap allocation).
#[inline]
pub fn hda_sort_pci_indices_analog_first(is_nvidia: &[bool], indices: &mut [usize]) {
    let n = indices.len();
    for i in 1..n {
        let key = indices[i];
        let key_nv = is_nvidia.get(key).copied().unwrap_or(false);
        let mut j = i;
        while j > 0 {
            let prev = indices[j - 1];
            let prev_nv = is_nvidia.get(prev).copied().unwrap_or(false);
            if prev_nv && !key_nv {
                indices[j] = prev;
                j -= 1;
            } else {
                break;
            }
        }
        indices[j] = key;
    }
}

/// Validates that a PCM buffer length is non-empty and frame-aligned.
#[inline]
pub const fn hda_stream_valid_pcm_len(len: usize, frame_bytes: usize) -> bool {
    len != 0 && frame_bytes != 0 && len.is_multiple_of(frame_bytes)
}

/// Stack-inline collection of mixer [`Source`] handles belonging to one container surface.
/// Holds up to 16 streams on the stack with zero heap allocations.
pub struct HdaContainerSourceSlots {
    inline: [Option<Source>; 16],
    inline_len: usize,
    overflow: Vec<Source>,
}

impl Default for HdaContainerSourceSlots {
    fn default() -> Self {
        Self::new()
    }
}

impl HdaContainerSourceSlots {
    /// Creates an empty stack-resident container source list.
    #[inline]
    pub const fn new() -> Self {
        Self {
            inline: [None; 16],
            inline_len: 0,
            overflow: Vec::new(),
        }
    }

    /// Collects all [`Source::Guest`] entries matching `surface` from `sources`.
    #[inline]
    pub fn collect_for_surface(&mut self, sources: &[ActiveSource], surface: u64) -> usize {
        self.inline_len = 0;
        self.overflow.clear();
        for s in sources {
            if let Source::Guest(b) = s.owner
                && b.surface == surface
            {
                if self.inline_len < self.inline.len() {
                    self.inline[self.inline_len] = Some(s.owner);
                    self.inline_len += 1;
                } else {
                    self.overflow.push(s.owner);
                }
            }
        }
        self.len()
    }

    /// Returns total matched guest audio streams.
    #[inline]
    pub fn len(&self) -> usize {
        self.inline_len + self.overflow.len()
    }

    /// Returns `true` when no streams matched.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inline_len == 0 && self.overflow.is_empty()
    }

    /// Invokes `f` for each matched source handle in deterministic discovery order.
    #[inline]
    pub fn for_each(&self, mut f: impl FnMut(Source)) {
        for owner in self.inline[..self.inline_len].iter().flatten().copied() {
            f(owner);
        }
        for &owner in &self.overflow {
            f(owner);
        }
    }
}

// ============================================================================
// Domain 6: svm_uefi/stored.rs (Zero-fmt WinSnapshotError & Stored Guest Helpers)
// ============================================================================

/// Writes `"the stored one has another number of processors: {count}"` into `out` without `to_string()`.
#[inline]
pub fn write_stored_guest_proc_mismatch_err_into(out: &mut String, count: usize) {
    out.clear();
    out.push_str("the stored one has another number of processors: ");
    push_u64_dec(out, count as u64);
}

/// Writes `"the disk {path} has no stamp: {err}"` into `out`.
#[inline]
pub fn write_disk_no_stamp_err_into(out: &mut String, path: &str, err: &str) {
    out.clear();
    out.push_str("the disk ");
    out.push_str(path);
    out.push_str(" has no stamp: ");
    out.push_str(err);
}

/// Writes the exact `Display` string of [`WinSnapshotError`] into `out` without `core::fmt`.
#[inline]
pub fn write_win_snapshot_error_into(out: &mut String, err: &WinSnapshotError) {
    out.clear();
    match err {
        WinSnapshotError::Codec(msg) => {
            out.push_str("Windows snapshot codec error: ");
            out.push_str(msg);
        }
        WinSnapshotError::FirmwareMismatch => {
            out.push_str("Windows snapshot firmware hash does not match OVMF.fd");
        }
        WinSnapshotError::DiskRevisionMismatch => {
            out.push_str("Windows snapshot disk revision does not match source image");
        }
        WinSnapshotError::DiskSizeMismatch => {
            out.push_str("Windows snapshot sector count does not match source image");
        }
        WinSnapshotError::MemorySizeMismatch => {
            out.push_str("Windows snapshot RAM size does not match requested VM");
        }
        WinSnapshotError::LayoutVersionMismatch => {
            out.push_str("Windows snapshot virtual hardware layout version mismatch");
        }
        WinSnapshotError::OriginPolicyRejected => {
            out.push_str("Windows snapshot provenance does not match requested origin");
        }
        WinSnapshotError::NotShareableTemplate => {
            out.push_str(
                "personal Windows session snapshot cannot be used as a shared public template",
            );
        }
        WinSnapshotError::EncryptionRequired => {
            out.push_str("personal Windows snapshot requires an encrypted store at rest");
        }
        WinSnapshotError::ChecksumMismatch(part) => {
            out.push_str("Windows snapshot SHA-256 mismatch in ");
            out.push_str(part);
        }
        WinSnapshotError::NoValidSnapshot => {
            out.push_str("no valid Windows base snapshot found in store");
        }
        WinSnapshotError::InsufficientStoreSpace => {
            out.push_str("Windows snapshot store lacks space for staging");
        }
        WinSnapshotError::BlockIo(msg) => {
            out.push_str("Windows snapshot store I/O error: ");
            out.push_str(msg);
        }
        WinSnapshotError::Cancelled => {
            out.push_str("Windows snapshot write cancelled");
        }
    }
}

/// Computes exact byte capacity for `StoredGuest::hash`'s concatenated SHA-256 buffer.
#[inline]
pub const fn stored_guest_hash_buf_cap(
    ram_chunks: usize,
    picture_chunks: usize,
    changed_pages: usize,
) -> usize {
    ram_chunks
        .saturating_add(picture_chunks)
        .saturating_mul(32)
        .saturating_add(changed_pages.saturating_mul(40))
}

// ============================================================================
// Domain 7: svm_uefi/settings.rs (Zero-Alloc Sector Span & Error Formatting)
// ============================================================================

/// Computes `(first_sector, byte_skip_in_first_sector, total_aligned_bytes)` covering `[at, at + len)`.
/// Returns `None` on invalid sector size (`0`) or arithmetic overflow.
#[inline]
pub const fn uefi_sector_span(
    at: u64,
    len: usize,
    sector_bytes: u64,
) -> Option<(u64, usize, usize)> {
    if sector_bytes == 0 {
        return None;
    }
    let first = at / sector_bytes;
    let skip = (at % sector_bytes) as usize;
    let Some(sum) = skip.checked_add(len) else {
        return None;
    };
    let sb = sector_bytes as usize;
    let Some(aligned) = sum.checked_next_multiple_of(sb) else {
        return None;
    };
    Some((first, skip, aligned))
}

/// Returns `true` when `[at, at + len)` stays within `total_size` without overflow.
#[inline]
pub const fn uefi_file_range_fits(at: u64, len: usize, total_size: u64) -> bool {
    match at.checked_add(len as u64) {
        Some(end) => end <= total_size,
        None => false,
    }
}

/// Writes `"Windows was not shut down completely. {why}"` into `out` without `format!`.
#[inline]
pub fn write_win_not_closed_err_into(out: &mut String, why: &str) {
    out.clear();
    out.push_str("Windows was not shut down completely. ");
    out.push_str(why);
}

// ============================================================================
// Domain 8: wgpu_host.rs (Surface Clamping, Damage Union & Zero-fmt Errors)
// ============================================================================

/// Clamps WGPU host surface pixel dimensions into `1..=4096`.
#[inline]
pub const fn wgpu_host_clamp_surface_dims(width_px: u32, height_px: u32) -> (u32, u32) {
    let w = if width_px < 1 {
        1
    } else if width_px > 4096 {
        4096
    } else {
        width_px
    };
    let h = if height_px < 1 {
        1
    } else if height_px > 4096 {
        4096
    } else {
        height_px
    };
    (w, h)
}

/// Computes the next swapchain backbuffer slot index from total completed `flips`.
#[inline]
pub const fn wgpu_host_back_slot(flips: u64, slots: usize) -> usize {
    if slots == 0 {
        return 0;
    }
    (flips.wrapping_add(1) % (slots as u64)) as usize
}

/// Unions signed-clipped WGPU damage rectangles `[x, y, w, h]` into a single bounding [`PixelRect`].
#[inline]
pub fn wgpu_host_union_damage_rects(
    rects: &[[u32; 4]],
    width: u32,
    height: u32,
) -> Option<PixelRect> {
    let mut acc = None;
    for &[x, y, w, h] in rects {
        let clipped = PixelRect::clip_signed(
            x as i32,
            y as i32,
            x.saturating_add(w) as i32,
            y.saturating_add(h) as i32,
            width,
            height,
        );
        acc = union_opt_rect(acc, clipped);
    }
    acc
}

/// Writes `"WgpuRenderer::render failed: Wgpu({inner:?})"` directly into `out` without `format!`,
/// matching Rust's `Debug` string escaping character-for-character.
#[inline]
pub fn write_wgpu_render_failed_err_into(out: &mut String, inner: &str) {
    out.clear();
    out.push_str("WgpuRenderer::render failed: Wgpu(\"");
    for ch in inner.chars() {
        if ch == '\'' {
            out.push('\'');
        } else {
            for esc in ch.escape_debug() {
                out.push(esc);
            }
        }
    }
    out.push_str("\")");
}
