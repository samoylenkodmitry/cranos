#![forbid(unsafe_code)]

//! Pure-safe, zero-allocation hot-path helpers for bare-metal CranOS kernel
//! VM MMIO traps, VirtIO-Blk/Venus descriptor chains, VM snapshot saving &
//! closing, stored UEFI status, VR menu labels, display topology JSON scanning,
//! TLS 1.3 handshake framing/host buffering, and Ring-3 ELF64 segment planning.

use alloc::string::String;
use alloc::vec::Vec;

use crate::pci_passthrough::AccessWidth;
use crate::virtio_blk::Descriptor;

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

/// Inline stack capacity for `virtio-blk` descriptor chains (`SEG_MAX (62) + hdr + status`).
pub const BLK_DESC_INLINE_CAP: usize = 64;

/// Maximum inline byte length for a `virtio-blk` null-terminated serial ID.
pub const BLK_ID_INLINE_CAP: usize = 32;

/// Inline stack capacity for `virtio-gpu` Venus response descriptor tuples.
pub const VENUS_RESP_DESC_INLINE_CAP: usize = 4;

/// Inline stack capacity for TLS SNI hostnames (covers all standard DNS names <= 253 bytes).
pub const TLS_HOST_INLINE_CAP: usize = 256;

fn push_u64(out: &mut String, mut val: u64) {
    let mut buf = [0u8; 20];
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (val % 10) as u8;
        val /= 10;
        if val == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

fn push_usize(out: &mut String, val: usize) {
    push_u64(out, val as u64);
}

fn push_bool(out: &mut String, val: bool) {
    out.push_str(if val { "true" } else { "false" });
}

fn push_hex_u8_2(out: &mut String, byte: u8) {
    let buf = [
        HEX_LOWER[(byte >> 4) as usize],
        HEX_LOWER[(byte & 0xF) as usize],
    ];
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

fn push_hex_u64_prefixed(out: &mut String, mut val: u64) {
    out.push_str("0x");
    if val == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 16];
    let mut pos = buf.len();
    while val != 0 {
        pos -= 1;
        buf[pos] = HEX_LOWER[(val & 0xF) as usize];
        val >>= 4;
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

fn push_json_escaped(out: &mut String, s: &str) {
    let bytes = s.as_bytes();
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let esc = match b {
            b'"' => Some("\\\""),
            b'\\' => Some("\\\\"),
            b'\n' => Some("\\n"),
            b'\r' => Some("\\r"),
            b'\t' => Some("\\t"),
            0x08 => Some("\\b"),
            0x0C => Some("\\f"),
            0x00..=0x1F => None,
            _ => continue,
        };
        if start < i {
            out.push_str(&s[start..i]);
        }
        if let Some(seq) = esc {
            out.push_str(seq);
        } else {
            out.push_str("\\u00");
            push_hex_u8_2(out, b);
        }
        start = i + 1;
    }
    if start < bytes.len() {
        out.push_str(&s[start..]);
    }
}

/// Writes `"{prefix}{err}"` directly into `out` without `core::fmt`.
#[inline]
pub fn write_prefixed_err_into(out: &mut String, prefix: &str, err: &str) {
    out.clear();
    out.reserve(prefix.len() + err.len());
    out.push_str(prefix);
    out.push_str(err);
}

// ============================================================================
// 1. svm_mmio: x86-64 MMIO Instruction Decode, Subword Ops, Balloon PFN & Paths
// ============================================================================

/// Decoded trapped guest x86-64 MMIO load/store operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MmioInsnKind {
    /// Load `access_width` bytes and write `gpr_width` bytes into GPR `reg`.
    Load {
        /// Destination GPR index (`0..=15`).
        reg: u8,
        /// MMIO read access width.
        access_width: AccessWidth,
        /// Destination GPR write width (`1`, `2`, or `4`).
        gpr_width: u8,
    },
    /// 64-bit `REX.W` load split into two 32-bit MMIO reads into GPR `reg`.
    LoadQword {
        /// Destination GPR index (`0..=15`).
        reg: u8,
    },
    /// Store `width` bytes from GPR `reg`.
    StoreReg {
        /// Source GPR index (`0..=15`).
        reg: u8,
        /// MMIO write access width.
        width: AccessWidth,
    },
    /// 64-bit `REX.W` store from GPR `reg` split into two 32-bit MMIO writes.
    StoreRegQword {
        /// Source GPR index (`0..=15`).
        reg: u8,
    },
    /// Store immediate value of `width` bytes.
    StoreImm {
        /// MMIO write access width.
        width: AccessWidth,
        /// Immediate payload.
        val: u32,
    },
    /// 64-bit `REX.W` sign-extended 32-bit immediate store split into two 32-bit writes.
    StoreImmQword {
        /// Sign-extended 64-bit immediate payload.
        val: u64,
    },
}

/// Decoded trapped x86-64 MMIO instruction and its total encoded byte length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodedMmioInsn {
    /// Decoded memory operation kind.
    pub kind: MmioInsnKind,
    /// Total x86-64 instruction length in bytes (`<= 15`).
    pub len: u8,
}

#[inline]
fn decode_modrm_len(code: &[u8], pos: usize) -> Option<(u8, usize)> {
    let m = *code.get(pos)?;
    let md = m >> 6;
    let reg = (m >> 3) & 7;
    let rm = m & 7;
    let mut len = 1usize;
    if md != 3 && rm == 4 {
        let sib = *code.get(pos + 1)?;
        len += 1;
        if md == 0 && (sib & 7) == 5 {
            len += 4;
        }
    } else if md == 0 && rm == 5 {
        len += 4;
    }
    len += match md {
        1 => 1,
        2 => 4,
        _ => 0,
    };
    (pos + len <= code.len()).then_some((reg, len))
}

/// Decodes a trapped 64-bit guest MMIO instruction (`mov`, `movzx`, immediate
/// stores, and `REX.W` 64-bit loads/stores) with zero allocations.
#[inline]
pub fn decode_mmio_insn(code: &[u8]) -> Option<DecodedMmioInsn> {
    let mut pos = 0usize;
    let mut op16 = false;
    let mut rex = 0u8;
    let prefix_limit = code.len().min(4);
    while pos < prefix_limit {
        match code[pos] {
            0x66 => {
                op16 = true;
                pos += 1;
            }
            0x2E | 0x3E | 0x64 | 0x65 => pos += 1,
            b @ 0x40..=0x4F => {
                rex = b;
                pos += 1;
                break;
            }
            _ => break,
        }
    }
    let rex_r = (rex & 0x04) << 1;
    let rex_w = (rex & 0x08) != 0;
    let op = *code.get(pos)?;
    pos += 1;
    let (kind, total_len) = match op {
        0x8A => {
            let (reg, ml) = decode_modrm_len(code, pos)?;
            (
                MmioInsnKind::Load {
                    reg: reg | rex_r,
                    access_width: AccessWidth::Byte,
                    gpr_width: 1,
                },
                pos + ml,
            )
        }
        0x8B => {
            let (reg, ml) = decode_modrm_len(code, pos)?;
            let kind = if rex_w {
                MmioInsnKind::LoadQword { reg: reg | rex_r }
            } else if op16 {
                MmioInsnKind::Load {
                    reg: reg | rex_r,
                    access_width: AccessWidth::Word,
                    gpr_width: 2,
                }
            } else {
                MmioInsnKind::Load {
                    reg: reg | rex_r,
                    access_width: AccessWidth::Dword,
                    gpr_width: 4,
                }
            };
            (kind, pos + ml)
        }
        0x88 => {
            let (reg, ml) = decode_modrm_len(code, pos)?;
            (
                MmioInsnKind::StoreReg {
                    reg: reg | rex_r,
                    width: AccessWidth::Byte,
                },
                pos + ml,
            )
        }
        0x89 => {
            let (reg, ml) = decode_modrm_len(code, pos)?;
            let kind = if rex_w {
                MmioInsnKind::StoreRegQword { reg: reg | rex_r }
            } else if op16 {
                MmioInsnKind::StoreReg {
                    reg: reg | rex_r,
                    width: AccessWidth::Word,
                }
            } else {
                MmioInsnKind::StoreReg {
                    reg: reg | rex_r,
                    width: AccessWidth::Dword,
                }
            };
            (kind, pos + ml)
        }
        0xC6 => {
            let (_, ml) = decode_modrm_len(code, pos)?;
            let val = u32::from(*code.get(pos + ml)?);
            (
                MmioInsnKind::StoreImm {
                    width: AccessWidth::Byte,
                    val,
                },
                pos + ml + 1,
            )
        }
        0xC7 => {
            let (_, ml) = decode_modrm_len(code, pos)?;
            let imm_sz = if op16 { 2 } else { 4 };
            let imm_slice = code.get(pos + ml..pos + ml + imm_sz)?;
            let kind = if imm_sz == 2 {
                let val = u32::from(u16::from_le_bytes([imm_slice[0], imm_slice[1]]));
                MmioInsnKind::StoreImm {
                    width: AccessWidth::Word,
                    val,
                }
            } else {
                let val =
                    u32::from_le_bytes([imm_slice[0], imm_slice[1], imm_slice[2], imm_slice[3]]);
                if rex_w {
                    MmioInsnKind::StoreImmQword {
                        val: (val as i32 as i64) as u64,
                    }
                } else {
                    MmioInsnKind::StoreImm {
                        width: AccessWidth::Dword,
                        val,
                    }
                }
            };
            (kind, pos + ml + imm_sz)
        }
        0x0F => {
            let op2 = *code.get(pos)?;
            pos += 1;
            let (reg, ml) = decode_modrm_len(code, pos)?;
            let access_width = match op2 {
                0xB6 => AccessWidth::Byte,
                0xB7 => AccessWidth::Word,
                _ => return None,
            };
            (
                MmioInsnKind::Load {
                    reg: reg | rex_r,
                    access_width,
                    gpr_width: 4,
                },
                pos + ml,
            )
        }
        _ => return None,
    };
    Some(DecodedMmioInsn {
        kind,
        len: total_len as u8,
    })
}

/// Extracts a sub-dword MMIO read value from an aligned 32-bit register read.
#[inline]
pub const fn mmio_extract_subword(raw32: u32, addr: u64, width: AccessWidth) -> u32 {
    let shift = ((addr & 3) * 8) as u32;
    let raw = raw32 >> shift;
    match width {
        AccessWidth::Byte => raw & 0xFF,
        AccessWidth::Word => raw & 0xFFFF,
        AccessWidth::Dword => raw,
    }
}

/// Shifts a sub-dword MMIO write value into its aligned 32-bit register lane.
#[inline]
pub const fn mmio_shift_subword(val: u32, addr: u64, width: AccessWidth) -> u32 {
    let shift = ((addr & 3) * 8) as u32;
    match width {
        AccessWidth::Byte => (val & 0xFF) << shift,
        AccessWidth::Word => (val & 0xFFFF) << shift,
        AccessWidth::Dword => val,
    }
}

/// Decodes packed little-endian `u32` PFNs from `src` into `dst` without
/// per-element bounds checks, returning the number of `u32` entries written.
#[inline]
pub fn decode_le_u32_batch(src: &[u8], dst: &mut [u32]) -> usize {
    let (chunks, _) = src.as_chunks::<4>();
    let count = chunks.len().min(dst.len());
    for (out, &bytes) in dst[..count].iter_mut().zip(&chunks[..count]) {
        *out = u32::from_le_bytes(bytes);
    }
    count
}

/// Extracts a safe `.img` stem from a container image path, rejecting empty or
/// path-traversal names.
#[inline]
pub fn extract_valid_img_name(path: &str) -> Option<&str> {
    let stem = path.rsplit('/').next()?.strip_suffix(".img")?;
    if stem.is_empty() || stem.contains('/') || stem.contains("..") {
        None
    } else {
        Some(stem)
    }
}

/// Formats `"/{vol}/cranos/images/{img_name}.img"` directly into `out`.
#[inline]
pub fn write_storage_image_path_into(out: &mut String, vol: &str, img_name: &str) {
    out.clear();
    out.reserve(1 + vol.len() + 15 + img_name.len() + 4);
    out.push('/');
    out.push_str(vol);
    out.push_str("/cranos/images/");
    out.push_str(img_name);
    out.push_str(".img");
}

/// Formats `"{vol}:/cranos/images/{name}"` directly into `out`.
#[inline]
pub fn write_ext4_image_path_into(out: &mut String, vol: &str, name: &str) {
    out.clear();
    out.reserve(vol.len() + 16 + name.len());
    out.push_str(vol);
    out.push_str(":/cranos/images/");
    out.push_str(name);
}

// ============================================================================
// 2. svm_mmio/blk: Inline VirtIO-Blk Descriptor Chain & Null-Terminated ID
// ============================================================================

/// Inline-first `virtio-blk` descriptor chain buffer that eliminates per-I/O
/// heap allocations for every standard request (`<= 64` descriptors =
/// `SEG_MAX (62) + header + status`) and spills to `Vec` only beyond 64.
pub struct InlineBlkDescChain {
    inline: [Descriptor; BLK_DESC_INLINE_CAP],
    inline_len: usize,
    spill: Option<Vec<Descriptor>>,
}

impl Default for InlineBlkDescChain {
    fn default() -> Self {
        Self::new()
    }
}

impl InlineBlkDescChain {
    /// Creates an empty inline descriptor chain with zero heap allocations.
    #[inline]
    pub const fn new() -> Self {
        Self {
            inline: [Descriptor {
                addr: 0,
                len: 0,
                writable: false,
            }; BLK_DESC_INLINE_CAP],
            inline_len: 0,
            spill: None,
        }
    }

    #[cold]
    #[inline(never)]
    fn push_spill(&mut self, desc: Descriptor) {
        if let Some(vec) = &mut self.spill {
            vec.push(desc);
            return;
        }
        let mut vec = Vec::with_capacity(BLK_DESC_INLINE_CAP * 2);
        vec.extend_from_slice(&self.inline);
        vec.push(desc);
        self.spill = Some(vec);
    }

    /// Appends one VirtIO descriptor without allocating while `len < 64`.
    #[inline]
    pub fn push(&mut self, desc: Descriptor) {
        if self.spill.is_some() {
            self.push_spill(desc);
            return;
        }
        let len = self.inline_len;
        if let Some(slot) = self.inline.get_mut(len) {
            *slot = desc;
            self.inline_len = len + 1;
        } else {
            self.push_spill(desc);
        }
    }

    /// Returns the number of descriptors currently stored.
    #[inline]
    pub fn len(&self) -> usize {
        match &self.spill {
            Some(vec) => vec.len(),
            None => self.inline_len,
        }
    }

    /// Returns `true` when the chain is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns all descriptors as a contiguous slice.
    #[inline]
    pub fn as_slice(&self) -> &[Descriptor] {
        match &self.spill {
            Some(vec) => vec.as_slice(),
            None => &self.inline[..self.inline_len],
        }
    }

    /// Resets the chain to empty without allocating.
    #[inline]
    pub fn clear(&mut self) {
        self.inline_len = 0;
        if let Some(vec) = &mut self.spill {
            vec.clear();
            self.spill = None;
        }
    }
}

/// Fixed-capacity null-terminated `virtio-blk` device identifier buffer (zero
/// heap allocation for standard `<= 31`-byte IDs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InlineBlkId {
    buf: [u8; BLK_ID_INLINE_CAP],
    len: u8,
}

impl InlineBlkId {
    /// Encodes `id` followed by a trailing `0` byte, truncating to `31` bytes
    /// plus NUL if longer.
    #[inline]
    pub fn new(id: &str) -> Self {
        let mut buf = [0u8; BLK_ID_INLINE_CAP];
        let src = id.as_bytes();
        let copy_len = src.len().min(BLK_ID_INLINE_CAP - 1);
        buf[..copy_len].copy_from_slice(&src[..copy_len]);
        buf[copy_len] = 0;
        Self {
            buf,
            len: (copy_len + 1) as u8,
        }
    }

    /// Returns the null-terminated identifier bytes bounded by `max_len`.
    #[inline]
    pub fn as_slice_bounded(&self, max_len: usize) -> &[u8] {
        let n = usize::from(self.len).min(max_len);
        &self.buf[..n]
    }
}

// ============================================================================
// 3. svm_mmio/venus_queue: Inline Response Descriptor List & Reply Helpers
// ============================================================================

/// Inline-first VirtIO-GPU Venus response descriptor list (`<= 4` write
/// descriptors on stack with zero heap allocations, spilling cleanly for larger
/// scatter chains).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VenusRespDescs {
    inline: [(u64, usize); VENUS_RESP_DESC_INLINE_CAP],
    inline_len: u8,
    spill: Option<Vec<(u64, usize)>>,
}

impl Default for VenusRespDescs {
    fn default() -> Self {
        Self::new()
    }
}

impl VenusRespDescs {
    /// Creates an empty inline Venus response descriptor list.
    #[inline]
    pub const fn new() -> Self {
        Self {
            inline: [(0, 0); VENUS_RESP_DESC_INLINE_CAP],
            inline_len: 0,
            spill: None,
        }
    }

    #[cold]
    #[inline(never)]
    fn push_spill(&mut self, entry: (u64, usize)) {
        if let Some(vec) = &mut self.spill {
            vec.push(entry);
            return;
        }
        let mut vec = Vec::with_capacity(VENUS_RESP_DESC_INLINE_CAP * 2);
        vec.extend_from_slice(&self.inline);
        vec.push(entry);
        self.spill = Some(vec);
    }

    /// Appends one `(gpa, byte_len)` writable response descriptor.
    #[inline]
    pub fn push(&mut self, addr: u64, len: usize) {
        if self.spill.is_some() {
            self.push_spill((addr, len));
            return;
        }
        let idx = usize::from(self.inline_len);
        if let Some(slot) = self.inline.get_mut(idx) {
            *slot = (addr, len);
            self.inline_len = (idx + 1) as u8;
        } else {
            self.push_spill((addr, len));
        }
    }

    /// Returns all recorded response descriptors as a contiguous slice.
    #[inline]
    pub fn as_slice(&self) -> &[(u64, usize)] {
        match &self.spill {
            Some(vec) => vec.as_slice(),
            None => &self.inline[..usize::from(self.inline_len)],
        }
    }

    /// Returns the number of descriptors currently recorded.
    #[inline]
    pub fn len(&self) -> usize {
        match &self.spill {
            Some(vec) => vec.len(),
            None => usize::from(self.inline_len),
        }
    }

    /// Returns `true` when no descriptors are recorded.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Validates minimum request and response capacities for a VirtIO-GPU Venus
/// control chain.
#[inline]
pub const fn venus_chain_sizes_valid(
    req_len: usize,
    resp_cap: usize,
    ctrl_hdr_bytes: usize,
) -> bool {
    req_len >= ctrl_hdr_bytes && resp_cap >= ctrl_hdr_bytes
}

/// Computes the byte length of a VirtIO split used ring for `queue_num` entries.
#[inline]
pub const fn venus_used_ring_bytes(queue_num: u16) -> usize {
    6usize + (queue_num as usize) * 8
}

/// Computes how many reply bytes fit into a response descriptor of `desc_len`
/// starting from byte offset `off`.
#[inline]
pub const fn venus_reply_chunk_len(reply_len: usize, off: usize, desc_len: usize) -> usize {
    let rem = reply_len.saturating_sub(off);
    if rem < desc_len { rem } else { desc_len }
}

// ============================================================================
// 4. vm_snapshot_store/save: Remaining-Time Estimator, Align & Error Writers
// ============================================================================

/// Estimates remaining nanoseconds for a snapshot save queue given `done_mib`,
/// `total_mib`, elapsed nanoseconds, and fallback `default_ns_per_mib`.
#[inline]
pub const fn estimate_snapshot_save_remaining_ns(
    done_mib: u64,
    total_mib: u64,
    elapsed_ns: u64,
    default_ns_per_mib: u64,
) -> u64 {
    let rate = if done_mib < 64 {
        default_ns_per_mib
    } else {
        elapsed_ns / done_mib
    };
    total_mib.saturating_sub(done_mib).saturating_mul(rate)
}

/// Advances a snapshot store chunk byte offset by `len` rounded up to `align`
/// (fast bitwise path for power-of-two alignments).
#[inline]
pub const fn next_snapshot_chunk_offset(at: u64, len: u32, align: u64) -> u64 {
    if align == 0 {
        return at.saturating_add(len as u64);
    }
    let step = if align.is_power_of_two() {
        let mask = align - 1;
        ((len as u64).saturating_add(mask)) & !mask
    } else {
        (len as u64).next_multiple_of(align)
    };
    at.saturating_add(step)
}

/// Writes `"{prefix}{mib} MiB"` directly into `out` without `core::fmt`.
#[inline]
pub fn write_snapshot_mib_err_into(out: &mut String, prefix: &str, byte_len: u64) {
    out.clear();
    out.reserve(prefix.len() + 24);
    out.push_str(prefix);
    push_u64(out, byte_len >> 20);
    out.push_str(" MiB");
}

// ============================================================================
// 5. vm_snapshot_store/close: Zero-Fmt Mark, Progress Message & Due Predicate
// ============================================================================

/// Returns `true` when `vm_snapshot_store::close` already examined the current
/// store revision and key.
#[inline]
pub const fn close_work_is_known(
    looked_number: u64,
    looked_key_eq: bool,
    looked_open_empty: bool,
    looked_changes: u64,
    store_number: u64,
    store_changes: u64,
) -> bool {
    looked_number == store_number
        && looked_key_eq
        && (looked_open_empty || looked_changes == store_changes)
}

/// Writes `"closed with [k0, k1, ...] but not [(off0, gen0), ...]"` directly
/// into `out` matching Rust `{:02x?}` and `{:?}` formatting byte-for-byte with
/// zero temporary `Vec` allocations.
pub fn write_close_mark_text_into(
    out: &mut String,
    key: &[u8],
    open_slots: impl Iterator<Item = (u64, u64)>,
) {
    out.clear();
    out.push_str("closed with [");
    for (i, &b) in key.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        push_hex_u8_2(out, b);
    }
    out.push_str("] but not [");
    for (i, (offset, generation)) in open_slots.enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push('(');
        push_u64(out, offset);
        out.push_str(", ");
        push_u64(out, generation);
        out.push(')');
    }
    out.push(']');
}

/// Writes the Settings progress string for remaining unencrypted copies into `out`.
#[inline]
pub fn write_close_open_copies_msg_into(out: &mut String, open: usize) {
    const PREFIX: &str = "Programs with memory that is not encrypted: ";
    const SUFFIX: &str = ". CranOS has no free place for a new copy, or it cannot read the old one. Start and close such a program, or quit it.";
    out.clear();
    out.reserve(PREFIX.len() + 20 + SUFFIX.len());
    out.push_str(PREFIX);
    push_usize(out, open);
    out.push_str(SUFFIX);
}

// ============================================================================
// 6. svm_uefi/stored: Stack Hex, Own-Disk Tags, Describe & Status JSON
// ============================================================================

/// Encodes 16 bytes into 32 lowercase ASCII hex bytes on the stack.
#[inline]
pub fn encode_hex_16_stack(bytes: &[u8; 16]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, &b) in bytes.iter().enumerate() {
        out[i * 2] = HEX_LOWER[(b >> 4) as usize];
        out[i * 2 + 1] = HEX_LOWER[(b & 0xF) as usize];
    }
    out
}

/// Encodes a 32-byte SHA-256 digest into 64 lowercase ASCII hex bytes on the stack.
#[inline]
pub fn encode_sha256_hex_stack(bytes: &[u8; 32]) -> [u8; 64] {
    let mut out = [0u8; 64];
    for (i, &b) in bytes.iter().enumerate() {
        out[i * 2] = HEX_LOWER[(b >> 4) as usize];
        out[i * 2 + 1] = HEX_LOWER[(b & 0xF) as usize];
    }
    out
}

/// Appends `"{name} {first_8_bytes_hex_16} "` directly onto `out` without `core::fmt`.
#[inline]
pub fn push_own_disk_tag_into(out: &mut String, name: &str, sha256: &[u8; 32]) {
    out.reserve(name.len() + 18);
    out.push_str(name);
    out.push(' ');
    for &b in &sha256[..8] {
        push_hex_u8_2(out, b);
    }
    out.push(' ');
}

/// Writes `"{own_disks}{path} {stamp}"` directly into `out`.
#[inline]
pub fn write_disk_rev_tag_into(out: &mut String, own_disks: &str, path: &str, stamp: &str) {
    out.clear();
    out.reserve(own_disks.len() + path.len() + 1 + stamp.len());
    out.push_str(own_disks);
    out.push_str(path);
    out.push(' ');
    out.push_str(stamp);
}

/// Extracts the borrowed path prefix before the final space of `disk_rev_tag`.
#[inline]
pub fn disk_rev_tag_path(disk_rev_tag: &str) -> Option<&str> {
    disk_rev_tag.rsplit_once(' ').map(|(path, _)| path)
}

/// Writes `"{procs} processors, {ram_mib} MiB of {total_ram_mib} MiB RAM, {disk_mib} MiB changed on the disk {tag}"`
/// directly into `out` without `core::fmt`.
pub fn write_stored_guest_describe_into(
    out: &mut String,
    processors: usize,
    ram_chunks_2m: usize,
    total_mem_mib: u32,
    changed_pages_4k: usize,
    disk_rev_tag: &str,
) {
    out.clear();
    out.reserve(80 + disk_rev_tag.len());
    push_usize(out, processors);
    out.push_str(" processors, ");
    push_usize(out, ram_chunks_2m.saturating_mul(2));
    out.push_str(" MiB of ");
    push_u64(out, u64::from(total_mem_mib));
    out.push_str(" MiB RAM, ");
    push_usize(out, changed_pages_4k / 256);
    out.push_str(" MiB changed on the disk ");
    out.push_str(disk_rev_tag);
}

/// Borrowed view for streaming `svm_uefi::stored::status_json` with zero
/// `serde_json::Value` DOM allocations.
#[derive(Clone, Copy, Debug)]
pub struct StoredGuestStatusView<'a> {
    /// Human-readable description produced by [`write_stored_guest_describe_into`].
    pub about: &'a str,
    /// Number of vCPUs in the stored guest.
    pub processors: usize,
    /// Total resident guest RAM bytes.
    pub ram_bytes: u64,
    /// Total COW-changed disk bytes.
    pub disk_bytes: u64,
    /// Whether Windows settled to idle before capture.
    pub quiet: bool,
    /// Disk persistence state label (`"saving"`, `"saved"`, `"older copy"`, `"no copy"`).
    pub disk: &'a str,
    /// Number of learned container start pages.
    pub start_pages: usize,
    /// Cumulative container starts from this stored guest.
    pub starts: u64,
    /// Optional 32-byte SHA-256 copy digest when `with_hash` is requested.
    pub hash: Option<[u8; 32]>,
}

/// Streams `svm_uefi::stored::status_json` directly into `out` matching
/// `serde_json::json!` key order (alphabetical) and escaping byte-for-byte.
pub fn write_stored_guest_status_json_into(
    out: &mut String,
    view: Option<&StoredGuestStatusView<'_>>,
) {
    out.clear();
    let Some(v) = view else {
        out.push_str("{\"ok\":true,\"present\":false}\n");
        return;
    };
    out.push_str("{\"about\":\"");
    push_json_escaped(out, v.about);
    out.push_str("\",\"disk\":\"");
    push_json_escaped(out, v.disk);
    out.push_str("\",\"disk_bytes\":");
    push_u64(out, v.disk_bytes);
    if let Some(digest) = &v.hash {
        let hex = encode_sha256_hex_stack(digest);
        out.push_str(",\"hash\":\"");
        if let Ok(s) = core::str::from_utf8(&hex) {
            out.push_str(s);
        }
        out.push('"');
    }
    out.push_str(",\"ok\":true,\"present\":true,\"processors\":");
    push_usize(out, v.processors);
    out.push_str(",\"quiet\":");
    push_bool(out, v.quiet);
    out.push_str(",\"ram_bytes\":");
    push_u64(out, v.ram_bytes);
    out.push_str(",\"start_pages\":");
    push_usize(out, v.start_pages);
    out.push_str(",\"starts\":");
    push_u64(out, v.starts);
    out.push_str("}\n");
}

// ============================================================================
// 7. vr_menu: Zero-Fmt Label Formatters & Stream Preference Conversions
// ============================================================================

/// Converts `floor_offset_mm` into clamped VR floor height in centimeters (`120..=220`).
#[inline]
pub const fn vr_floor_height_cm_from_offset_mm(offset_mm: i16) -> i16 {
    let raw = 175i16.saturating_add(offset_mm / 10);
    if raw < 120 {
        120
    } else if raw > 220 {
        220
    } else {
        raw
    }
}

/// Converts floating-point `game_scale` (`0.0..=2.55`) to rounded integer percentage.
#[inline]
pub fn vr_scale_pct_from_f32(game_scale: f32) -> u8 {
    if !game_scale.is_finite() {
        return 0;
    }
    (game_scale * 100.0 + 0.5).clamp(0.0, 255.0) as u8
}

/// Writes `"Quest Headset ({prefix8})"` directly into `out` without `core::fmt`.
#[inline]
pub fn write_vr_quest_headset_label_into(out: &mut String, hex: &str) {
    let prefix = &hex[..hex.len().min(8)];
    out.clear();
    out.reserve(16 + prefix.len());
    out.push_str("Quest Headset (");
    out.push_str(prefix);
    out.push(')');
}

/// Writes `"Saves to {root}/Pictures/Screenshots & Videos/Recordings"` into `out`.
#[inline]
pub fn write_vr_storage_detail_into(out: &mut String, root: &str) {
    const SUFFIX: &str = "/Pictures/Screenshots & Videos/Recordings";
    out.clear();
    out.reserve(9 + root.len() + SUFFIX.len());
    out.push_str("Saves to ");
    out.push_str(root);
    out.push_str(SUFFIX);
}

/// Writes `"Bare-metal CranOS desktop ({w}x{h})"` directly into `out`.
#[inline]
pub fn write_vr_desktop_label_into(out: &mut String, disp_w: u32, disp_h: u32) {
    out.clear();
    out.reserve(48);
    out.push_str("Bare-metal CranOS desktop (");
    push_u64(out, u64::from(disp_w));
    out.push('x');
    push_u64(out, u64::from(disp_h));
    out.push(')');
}

/// Writes `"Primary desktop: {w}x{h} px"` directly into `out`.
#[inline]
pub fn write_vr_primary_display_label_into(out: &mut String, disp_w: u32, disp_h: u32) {
    out.clear();
    out.reserve(44);
    out.push_str("Primary desktop: ");
    push_u64(out, u64::from(disp_w));
    out.push('x');
    push_u64(out, u64::from(disp_h));
    out.push_str(" px");
}

/// Writes `"Ethernet / LAN: a.b.c.d:{port}"` directly into `out`.
#[inline]
pub fn write_vr_lan_label_into(out: &mut String, octets: [u8; 4], port: u16) {
    out.clear();
    out.reserve(40);
    out.push_str("Ethernet / LAN: ");
    push_u64(out, u64::from(octets[0]));
    out.push('.');
    push_u64(out, u64::from(octets[1]));
    out.push('.');
    push_u64(out, u64::from(octets[2]));
    out.push('.');
    push_u64(out, u64::from(octets[3]));
    out.push(':');
    push_u64(out, u64::from(port));
}

/// Writes `"{headset_name} · Code {code}"` directly into `out`.
#[inline]
pub fn write_vr_pairing_title_into(out: &mut String, headset_name: &str, code: &str) {
    out.clear();
    out.reserve(headset_name.len() + 10 + code.len());
    out.push_str(headset_name);
    out.push_str(" · Code ");
    out.push_str(code);
}

// ============================================================================
// 8. display_topology: Zero-Alloc Monitors Array Scanner & Patch Helpers
// ============================================================================

/// Locates the slice immediately following `"monitors":[` in a JSON payload.
#[inline]
pub fn find_monitors_array_body(json: &str) -> Option<&str> {
    let pos = json.find("\"monitors\"")?;
    let rest = &json[pos + "\"monitors\"".len()..];
    let open = rest.find('[')?;
    Some(&rest[open + 1..])
}

/// Extracts the next `{...}` object slice and remaining tail from a `"monitors"`
/// array body with zero allocations.
#[inline]
pub fn next_json_monitor_object(slice: &str) -> Option<(&str, &str)> {
    let obj_start = slice.find('{')?;
    if let Some(arr_end) = slice.find(']')
        && arr_end < obj_start
    {
        return None;
    }
    let body = &slice[obj_start..];
    let obj_end = body.find('}')?;
    Some((&body[..=obj_end], &body[obj_end + 1..]))
}

/// Converts whole refresh rate in Hz to millihertz with saturation.
#[inline]
pub const fn hz_to_refresh_mhz(hz: u32) -> u32 {
    hz.saturating_mul(1000)
}

/// Clamps a `u32` scale percentage into `u16`.
#[inline]
pub const fn clamp_scale_pct_u16(v: u32) -> u16 {
    if v > u16::MAX as u32 {
        u16::MAX
    } else {
        v as u16
    }
}

/// Writes `"invalid display arrangement '{arr_raw}'"` directly into `out`.
#[inline]
pub fn write_invalid_arrangement_err_into(out: &mut String, arr_raw: &str) {
    out.clear();
    out.reserve(30 + arr_raw.len());
    out.push_str("invalid display arrangement '");
    out.push_str(arr_raw);
    out.push('\'');
}

// ============================================================================
// 9. tls: Inline SNI Hostname Buffer, Deadline Arithmetic & Connect Error
// ============================================================================

/// Inline-first hostname buffer holding up to 256 bytes on the stack with zero
/// heap allocations for all standard DNS hostnames and clean `String` fallback
/// beyond 256 bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TlsHostBuf {
    buf: [u8; TLS_HOST_INLINE_CAP],
    len: u16,
    overflow: Option<String>,
}

impl Default for TlsHostBuf {
    fn default() -> Self {
        Self::new()
    }
}

impl TlsHostBuf {
    /// Creates an empty TLS hostname buffer.
    #[inline]
    pub const fn new() -> Self {
        Self {
            buf: [0u8; TLS_HOST_INLINE_CAP],
            len: 0,
            overflow: None,
        }
    }

    /// Stores `hostname` inline when `<= 256` bytes, else spills to `String`.
    #[inline]
    pub fn set(&mut self, hostname: &str) {
        let bytes = hostname.as_bytes();
        if bytes.len() <= self.buf.len() {
            self.buf[..bytes.len()].copy_from_slice(bytes);
            self.len = bytes.len() as u16;
            self.overflow = None;
        } else {
            self.len = 0;
            self.overflow = Some(String::from(hostname));
        }
    }

    /// Returns the stored hostname slice, or `None` when empty.
    #[inline]
    pub fn as_str(&self) -> Option<&str> {
        if let Some(ref s) = self.overflow {
            Some(s.as_str())
        } else if self.len > 0 {
            core::str::from_utf8(&self.buf[..usize::from(self.len)]).ok()
        } else {
            None
        }
    }
}

/// Computes a saturating TLS response read deadline in nanoseconds from `now_ns`
/// and `timeout_ms` (`2 * timeout_ms` ms).
#[inline]
pub const fn tls_read_deadline_ns(now_ns: u64, timeout_ms: u64) -> u64 {
    let span = timeout_ms.saturating_mul(2).saturating_mul(1_000_000);
    now_ns.saturating_add(span)
}

/// Computes the byte count to append from a TLS chunk without exceeding `max_bytes`.
#[inline]
pub const fn tls_next_read_take(read_n: usize, out_len: usize, max_bytes: usize) -> usize {
    let rem = max_bytes.saturating_sub(out_len);
    if read_n < rem { read_n } else { rem }
}

/// Writes `"TLS 1.3 TCP connect failed for {host}"` directly into `out`.
#[inline]
pub fn write_tls_connect_err_into(out: &mut String, host: &str) {
    const PREFIX: &str = "TLS 1.3 TCP connect failed for ";
    out.clear();
    out.reserve(PREFIX.len() + host.len());
    out.push_str(PREFIX);
    out.push_str(host);
}

// ============================================================================
// 10. elf_loader: Ring-3 ELF64 Segment Validation & Zero-Fmt Error Writers
// ============================================================================

/// Ring-3 sandbox virtual address window bounds for ELF64 segment validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ring3ElfBounds {
    /// Base VA of the Ring-3 exit stub (`SANDBOX_EXIT_STUB_VA`).
    pub exit_stub_va: u64,
    /// First allowed VA for Ring-3 executable code (`SANDBOX_CODE_ENTRY_VA`).
    pub code_entry_va: u64,
    /// Total Ring-3 code region size in bytes (`SANDBOX_CODE_SIZE`).
    pub code_size: usize,
    /// Base VA of the Ring-3 NX data region (`SANDBOX_DATA_VA`).
    pub data_va: u64,
    /// Total Ring-3 NX data region size in bytes (`SANDBOX_DATA_SIZE`).
    pub data_size: usize,
}

/// Validated placement of one `PT_LOAD` segment inside the Ring-3 sandbox.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ring3MappedSegment {
    /// Destination byte offset relative to the code stub or data region base.
    pub dst_off: usize,
    /// Relocated entry VA if `raw_entry` fell inside this executable segment.
    pub resolved_entry_va: Option<u64>,
}

/// Structured bounds error returned by [`plan_ring3_elf_segment`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ring3ElfBoundsError {
    /// Program header index `i`.
    pub index: usize,
    /// Whether this was an executable (`true`) or NX data (`false`) segment.
    pub executable: bool,
    /// Relocated virtual address that failed bounds checking.
    pub mapped_va: u64,
    /// Segment memory size `p_memsz`.
    pub mem_sz: usize,
    /// Region lower bound VA.
    pub region_start: u64,
    /// Region exclusive upper bound VA.
    pub region_end: u64,
}

/// Validates and relocates one ELF64 `PT_LOAD` segment against Ring-3 sandbox
/// `W^X` region limits with zero heap allocations.
#[inline]
pub const fn plan_ring3_elf_segment(
    index: usize,
    executable: bool,
    dynamic: bool,
    p_vaddr: u64,
    p_memsz: usize,
    raw_entry: u64,
    bounds: &Ring3ElfBounds,
) -> Result<Ring3MappedSegment, Ring3ElfBoundsError> {
    if executable {
        let code_limit = bounds.exit_stub_va.saturating_add(bounds.code_size as u64);
        let mapped_va = if dynamic && p_vaddr < (bounds.code_size as u64) {
            bounds.code_entry_va.saturating_add(p_vaddr)
        } else {
            p_vaddr
        };
        if mapped_va < bounds.code_entry_va || mapped_va.saturating_add(p_memsz as u64) > code_limit
        {
            return Err(Ring3ElfBoundsError {
                index,
                executable: true,
                mapped_va,
                mem_sz: p_memsz,
                region_start: bounds.code_entry_va,
                region_end: code_limit,
            });
        }
        let dst_off = (mapped_va - bounds.exit_stub_va) as usize;
        let resolved_entry_va =
            if raw_entry >= p_vaddr && raw_entry < p_vaddr.saturating_add(p_memsz as u64) {
                Some(mapped_va + (raw_entry - p_vaddr))
            } else {
                None
            };
        Ok(Ring3MappedSegment {
            dst_off,
            resolved_entry_va,
        })
    } else {
        let data_limit = bounds.data_va.saturating_add(bounds.data_size as u64);
        let mapped_va = if dynamic && p_vaddr < (bounds.data_size as u64) {
            bounds.data_va.saturating_add(p_vaddr)
        } else {
            p_vaddr
        };
        if mapped_va < bounds.data_va || mapped_va.saturating_add(p_memsz as u64) > data_limit {
            return Err(Ring3ElfBoundsError {
                index,
                executable: false,
                mapped_va,
                mem_sz: p_memsz,
                region_start: bounds.data_va,
                region_end: data_limit,
            });
        }
        let dst_off = (mapped_va - bounds.data_va) as usize;
        Ok(Ring3MappedSegment {
            dst_off,
            resolved_entry_va: None,
        })
    }
}

/// Formats a [`Ring3ElfBoundsError`] directly into `out`, matching `elf_loader.rs`
/// error strings byte-for-byte without `core::fmt`.
pub fn write_ring3_elf_bounds_err_into(out: &mut String, err: &Ring3ElfBoundsError) {
    out.clear();
    out.reserve(112);
    out.push_str("PT_LOAD[");
    push_usize(out, err.index);
    if err.executable {
        out.push_str("] exec ");
    } else {
        out.push_str("] data ");
    }
    push_hex_u64_prefixed(out, err.mapped_va);
    out.push('+');
    push_usize(out, err.mem_sz);
    if err.executable {
        out.push_str(" outside Ring-3 code region [");
    } else {
        out.push_str(" outside Ring-3 NX data region [");
    }
    push_hex_u64_prefixed(out, err.region_start);
    out.push_str("..");
    push_hex_u64_prefixed(out, err.region_end);
    out.push(')');
}

/// Formats `"ELF64 e_entry {raw_entry:#x} is outside executable PT_LOAD segments"`
/// directly into `out` without `core::fmt`.
#[inline]
pub fn write_elf_entry_err_into(out: &mut String, raw_entry: u64) {
    out.clear();
    out.reserve(72);
    out.push_str("ELF64 e_entry ");
    push_hex_u64_prefixed(out, raw_entry);
    out.push_str(" is outside executable PT_LOAD segments");
}

/// Formats `"invalid hex byte '{byte:#x}'"` directly into `out` without `core::fmt`.
#[inline]
pub fn write_invalid_hex_byte_err_into(out: &mut String, byte: u8) {
    out.clear();
    out.reserve(28);
    out.push_str("invalid hex byte '");
    push_hex_u64_prefixed(out, u64::from(byte));
    out.push('\'');
}
