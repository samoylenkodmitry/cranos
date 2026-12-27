//! Host-testable `CRNP` v2 unified shader keys, canonical `ShaderSource` hashing,
//! compiler-ID pinning, and non-forgeable surface-scoped opaque shader handles.
//!
//! Pure `#![no_std]` + `alloc` implementation with zero memory-unsafety escape hatches so it
//! is shared directly between `cranos-kernel` (`x86_64-cranos`) and host integration tests.

#![forbid(unsafe_code)]

use alloc::vec::Vec;
use core::fmt;
use core::num::NonZeroU64;

/// 4-byte little-endian magic identifying a `CRNP` packed shader archive (`"CRNP"`).
pub const CRNP_MAGIC: u32 = 0x504E_5243;

/// 4-byte little-endian magic identifying a `CRNV` v1 compiled shader blob (`"CRNV"`).
pub const CRNV_MAGIC: u32 = 0x564E_5243;

/// Domain separation prefix mixed into canonical structural Naga IR module hashes.
pub const NAGA_HASH_DOMAIN: &[u8] = b"CRNP_NAGA_V1\0";

/// Domain separation prefix for repo-pinned Mesa NAK compiler provenance digests.
pub const NAK_COMPILER_PIN_DOMAIN: &[u8] = b"CRANOS_MESA_NAK_PIN_V1\0";

const FNV1A_OFFSET_BASIS: u64 = 0xCBF2_9CE4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01B3;
const HANDLE_MIX_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

/// Computes the 64-bit FNV-1a digest matching `scripts/compile_cranpose_shaders.py`
/// and `cranpose_ui_graphics::runtime_shader_source_hash`.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = FNV1A_OFFSET_BASIS;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(FNV1A_PRIME);
    }
    h
}

/// Extracts the pinned `MESA_VER` string from `scripts/build_nak_compiler.sh` (e.g. `"26.0.1"`).
pub fn parse_pinned_mesa_version(build_nak_script: &str) -> Option<&str> {
    for line in build_nak_script.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("MESA_VER=") {
            let unquoted = rest.trim_matches('"').trim_matches('\'');
            let ver = if let Some(after_default) = unquoted.split_once(":-") {
                after_default.1.trim_end_matches('}')
            } else {
                unquoted
            };
            let ver = ver.trim();
            if !ver.is_empty() {
                return Some(ver);
            }
        }
    }
    None
}

/// Computes the deterministic non-zero pinned Mesa NAK compiler ID from the repository's
/// pinned `MESA_VER` and `scripts/cranos_nak_compile.c` source bytes.
///
/// Matches `crates/cranos-kernel/build.rs::pinned_compiler_id` and
/// `scripts/compile_cranpose_shaders.py::resolve_compiler_id` bit-for-bit when no external
/// `CRANOS_NAK_COMPILE` executable path is supplied.
pub fn pinned_nak_provenance_compiler_id(mesa_ver: &str, compiler_c_src: &[u8]) -> u64 {
    let mut h = FNV1A_OFFSET_BASIS;
    for chunk in [
        NAK_COMPILER_PIN_DOMAIN,
        mesa_ver.trim().as_bytes(),
        b"\0",
        compiler_c_src,
    ] {
        for &b in chunk {
            h ^= b as u64;
            h = h.wrapping_mul(FNV1A_PRIME);
        }
    }
    if h == 0 { 1 } else { h }
}

/// Computes the canonical digest for a WGSL shader source string.
pub fn wgsl_source_hash(wgsl: &str) -> u64 {
    fnv1a64(wgsl.as_bytes())
}

/// Returns `true` when `sm` names an NVIDIA SM generation handled by `scripts/cranos_nak_compile.c`.
pub const fn is_supported_sm(sm: u32) -> bool {
    matches!(sm, 75 | 80 | 86 | 89 | 90 | 100 | 120)
}

#[inline]
fn hash_override_slice(sorted: &[(&str, f64)]) -> u64 {
    let mut hash: u64 = FNV1A_OFFSET_BASIS;
    for &(name, value) in sorted {
        for &byte in name.as_bytes() {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(FNV1A_PRIME);
        }
        hash = hash.wrapping_mul(FNV1A_PRIME);
        for byte in value.to_bits().to_le_bytes() {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(FNV1A_PRIME);
        }
    }
    hash
}

/// Computes the canonical sorted FNV-1a-64 override hash matching
/// `cranpose_ui_graphics::canonical_shader_overrides_hash` (`0` when empty).
pub fn canonical_overrides_hash(constants: &[(&str, f64)]) -> u64 {
    if constants.is_empty() {
        return 0;
    }
    if constants.len() == 1 {
        return hash_override_slice(constants);
    }
    const STACK_CAP: usize = 16;
    let mut stack: [(&str, f64); STACK_CAP] = [("", 0.0); STACK_CAP];
    let mut stack_len = 0usize;
    let mut heap: Option<Vec<(&str, f64)>> = None;

    for &(name, value) in constants {
        if let Some(vec) = &mut heap {
            match vec.binary_search_by_key(&name, |&(existing, _)| existing) {
                Ok(idx) => vec[idx].1 = value,
                Err(idx) => vec.insert(idx, (name, value)),
            }
        } else {
            let active = &mut stack[..stack_len];
            match active.binary_search_by_key(&name, |&(existing, _)| existing) {
                Ok(idx) => active[idx].1 = value,
                Err(idx) if stack_len < STACK_CAP => {
                    stack.copy_within(idx..stack_len, idx + 1);
                    stack[idx] = (name, value);
                    stack_len += 1;
                }
                Err(idx) => {
                    let mut vec = Vec::with_capacity(constants.len());
                    vec.extend_from_slice(&stack[..idx]);
                    vec.push((name, value));
                    vec.extend_from_slice(&stack[idx..stack_len]);
                    heap = Some(vec);
                }
            }
        }
    }

    match &heap {
        Some(vec) => hash_override_slice(vec),
        None => hash_override_slice(&stack[..stack_len]),
    }
}

/// Domain-separated, length-framed streaming canonical hasher for structured shader IR
/// (such as `wgpu::naga::Module`), ignoring source spans and documentation comments.
#[derive(Clone, Debug)]
pub struct CanonicalHasher {
    state: u64,
}

impl CanonicalHasher {
    /// Creates a canonical hasher initialized with a domain separation prefix.
    pub fn new(domain: &[u8]) -> Self {
        let mut h = Self {
            state: FNV1A_OFFSET_BASIS,
        };
        h.write_len_bytes(domain);
        h
    }

    /// Creates a canonical hasher seeded for `CRNP_NAGA_V1` structural module hashing.
    pub fn naga() -> Self {
        Self::new(NAGA_HASH_DOMAIN)
    }

    #[inline]
    fn push_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.state ^= b as u64;
            self.state = self.state.wrapping_mul(FNV1A_PRIME);
        }
    }

    /// Mixes a single variant or structural tag byte into the digest.
    #[inline]
    pub fn write_tag(&mut self, tag: u8) {
        self.push_bytes(&[tag]);
    }

    /// Mixes an unsigned 8-bit integer into the digest.
    #[inline]
    pub fn write_u8(&mut self, val: u8) {
        self.push_bytes(&[val]);
    }

    /// Mixes a boolean as `0u8` or `1u8`.
    #[inline]
    pub fn write_bool(&mut self, val: bool) {
        self.write_u8(u8::from(val));
    }

    /// Mixes an unsigned 16-bit integer in little-endian byte order.
    #[inline]
    pub fn write_u16(&mut self, val: u16) {
        self.push_bytes(&val.to_le_bytes());
    }

    /// Mixes an unsigned 32-bit integer in little-endian byte order.
    #[inline]
    pub fn write_u32(&mut self, val: u32) {
        self.push_bytes(&val.to_le_bytes());
    }

    /// Mixes an unsigned 64-bit integer in little-endian byte order.
    #[inline]
    pub fn write_u64(&mut self, val: u64) {
        self.push_bytes(&val.to_le_bytes());
    }

    /// Mixes a signed 16-bit integer in little-endian byte order.
    #[inline]
    pub fn write_i16(&mut self, val: i16) {
        self.push_bytes(&val.to_le_bytes());
    }

    /// Mixes a signed 32-bit integer in little-endian byte order.
    #[inline]
    pub fn write_i32(&mut self, val: i32) {
        self.push_bytes(&val.to_le_bytes());
    }

    /// Mixes a signed 64-bit integer in little-endian byte order.
    #[inline]
    pub fn write_i64(&mut self, val: i64) {
        self.push_bytes(&val.to_le_bytes());
    }

    /// Mixes an IEEE `f32` value (canonicalizing all NaN encodings to quiet NaN `0x7fc0_0000`
    /// while preserving signed-zero bit representation for `bitcast` fidelity).
    #[inline]
    pub fn write_f32(&mut self, val: f32) {
        let bits = if val.is_nan() {
            0x7FC0_0000u32
        } else {
            val.to_bits()
        };
        self.write_u32(bits);
    }

    /// Mixes an IEEE `f64` value (canonicalizing all NaN encodings to quiet NaN
    /// while preserving signed-zero bit representation for `bitcast` fidelity).
    #[inline]
    pub fn write_f64(&mut self, val: f64) {
        let bits = if val.is_nan() {
            0x7FF8_0000_0000_0000u64
        } else {
            val.to_bits()
        };
        self.write_u64(bits);
    }

    /// Mixes a container length as `u64` little-endian bytes.
    #[inline]
    pub fn write_len(&mut self, len: usize) {
        self.write_u64(len as u64);
    }

    /// Mixes a length-prefixed byte slice so concatenation boundaries cannot collide.
    #[inline]
    pub fn write_len_bytes(&mut self, bytes: &[u8]) {
        self.write_len(bytes.len());
        self.push_bytes(bytes);
    }

    /// Mixes a length-prefixed UTF-8 string.
    #[inline]
    pub fn write_str(&mut self, s: &str) {
        self.write_len_bytes(s.as_bytes());
    }

    /// Mixes an optional string (`0` when `None`, `1` + length-prefixed UTF-8 when `Some`).
    #[inline]
    pub fn write_opt_str(&mut self, s: Option<&str>) {
        match s {
            Some(text) => {
                self.write_u8(1);
                self.write_str(text);
            }
            None => self.write_u8(0),
        }
    }

    /// Mixes a dense arena index.
    #[inline]
    pub fn write_handle(&mut self, index: usize) {
        self.write_u64(index as u64);
    }

    /// Mixes an optional dense arena index.
    #[inline]
    pub fn write_opt_handle(&mut self, index: Option<usize>) {
        match index {
            Some(idx) => {
                self.write_u8(1);
                self.write_handle(idx);
            }
            None => self.write_u8(0),
        }
    }

    /// Finalizes and returns the 64-bit canonical digest.
    #[inline]
    pub const fn finish(self) -> u64 {
        self.state
    }
}

/// Shader representation backing a module key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum ShaderSourceKind {
    Wgsl = 1,
    Naga = 2,
}

/// Precedence layer for a registered `CRNP` shader archive (higher overrides lower).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum ShaderPackScope {
    Base = 0,
    App = 1,
    Session = 2,
}

/// Non-zero requester surface identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SurfaceId(NonZeroU64);

impl SurfaceId {
    /// Wraps a non-zero kernel surface identifier (`0` returns `None`).
    pub const fn new(raw: u64) -> Option<Self> {
        match NonZeroU64::new(raw) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }

    /// Returns the raw non-zero `u64` surface identifier.
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

/// Ownership scope for compiled shader packs and opaque handles.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SurfaceScope {
    /// Global precompiled read-only base/app asset visible across surfaces.
    Global,
    /// Strictly restricted to the single owning requester surface.
    Surface(SurfaceId),
}

/// Revocable handle for a registered `CRNP` shader archive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ShaderPackId(u64);

impl ShaderPackId {
    /// Returns the numeric pack identifier for status/HTTP reporting.
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// Validated `CRNP` v1 or v2 packed shader archive header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrnpHeader {
    pub version: u32,
    pub sm: u32,
    pub compiler_id: u64,
    pub entry_count: usize,
}

/// Unified lookup key for one compiled shader stage inside a `CRNP` archive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CrnpStageKey {
    pub source_hash: u64,
    pub overrides_hash: u64,
    pub entry_hash: u64,
}

/// Complete 5-axis unified key binding source kind, content hash, canonical overrides,
/// entry point, compiler identity, and NVIDIA SM target.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct UnifiedShaderKey {
    pub source_kind: ShaderSourceKind,
    pub source_hash: u64,
    pub overrides_hash: u64,
    pub entry_hash: u64,
    pub compiler_id: u64,
    pub target_sm: u32,
}

impl UnifiedShaderKey {
    /// Builds a unified key for a WGSL source string, pipeline overrides, entry point,
    /// compiler identity, and target SM generation.
    pub fn from_wgsl(
        wgsl: &str,
        constants: &[(&str, f64)],
        entry: &str,
        compiler_id: u64,
        target_sm: u32,
    ) -> Self {
        Self {
            source_kind: ShaderSourceKind::Wgsl,
            source_hash: wgsl_source_hash(wgsl),
            overrides_hash: canonical_overrides_hash(constants),
            entry_hash: fnv1a64(entry.as_bytes()),
            compiler_id,
            target_sm,
        }
    }

    /// Builds a unified key from an already-computed canonical `ShaderSource::Naga` digest,
    /// pipeline overrides, entry point, compiler identity, and target SM generation.
    pub fn from_naga_hash(
        naga_hash: u64,
        constants: &[(&str, f64)],
        entry: &str,
        compiler_id: u64,
        target_sm: u32,
    ) -> Self {
        Self {
            source_kind: ShaderSourceKind::Naga,
            source_hash: naga_hash,
            overrides_hash: canonical_overrides_hash(constants),
            entry_hash: fnv1a64(entry.as_bytes()),
            compiler_id,
            target_sm,
        }
    }

    /// Converts this key to its on-archive `CRNP` v2 entry key.
    pub const fn crnp_stage_key(&self) -> CrnpStageKey {
        CrnpStageKey {
            source_hash: self.source_hash,
            overrides_hash: self.overrides_hash,
            entry_hash: self.entry_hash,
        }
    }
}

/// Validates a packed `CRNP` v1 or v2 shader archive header.
pub fn crnp_header(pack: &[u8]) -> Option<CrnpHeader> {
    if pack.len() < 16 {
        return None;
    }
    let rd32 = |o: usize| u32::from_le_bytes([pack[o], pack[o + 1], pack[o + 2], pack[o + 3]]);
    if rd32(0) != CRNP_MAGIC {
        return None;
    }
    let version = rd32(4);
    let sm = rd32(8);
    if !is_supported_sm(sm) {
        return None;
    }
    let entry_count = rd32(12) as usize;
    let (header_bytes, entry_bytes, compiler_id) = match version {
        1 => (16usize, 24usize, 0u64),
        2 => {
            let cid_slice: [u8; 8] = pack.get(16..24)?.try_into().ok()?;
            (24usize, 32usize, u64::from_le_bytes(cid_slice))
        }
        _ => return None,
    };
    let table_end = header_bytes.checked_add(entry_count.checked_mul(entry_bytes)?)?;
    (pack.len() >= table_end).then_some(CrnpHeader {
        version,
        sm,
        compiler_id,
        entry_count,
    })
}

/// Validates a packed `CRNP` shader archive header and returns its entry count.
pub fn crnp_entry_count(pack: &[u8]) -> Option<usize> {
    crnp_header(pack).map(|hdr| hdr.entry_count)
}

/// Looks up one raw `CRNV` v1 blob inside a `CRNP` v1 or v2 archive by stage key.
pub fn lookup_crnp_key(pack: &[u8], key: CrnpStageKey) -> Option<&[u8]> {
    let hdr = crnp_header(pack)?;
    lookup_crnp_key_parsed(pack, hdr, key)
}

fn lookup_crnp_key_parsed(pack: &[u8], hdr: CrnpHeader, key: CrnpStageKey) -> Option<&[u8]> {
    if hdr.version == 1 {
        if key.overrides_hash != 0 {
            return None;
        }
        let table_end = 16usize.checked_add(hdr.entry_count.checked_mul(24)?)?;
        let table = pack.get(16..table_end)?;
        for entry in table.as_chunks::<24>().0 {
            let wh = u64::from_le_bytes(entry[0..8].try_into().ok()?);
            let eh = u64::from_le_bytes(entry[8..16].try_into().ok()?);
            if wh == key.source_hash && eh == key.entry_hash {
                let off = u32::from_le_bytes(entry[16..20].try_into().ok()?) as usize;
                let len = u32::from_le_bytes(entry[20..24].try_into().ok()?) as usize;
                if off < table_end {
                    return None;
                }
                let end = off.checked_add(len)?;
                return pack.get(off..end);
            }
        }
        return None;
    }
    let table_end = 24usize.checked_add(hdr.entry_count.checked_mul(32)?)?;
    let table = pack.get(24..table_end)?;
    for entry in table.as_chunks::<32>().0 {
        let sh = u64::from_le_bytes(entry[0..8].try_into().ok()?);
        let oh = u64::from_le_bytes(entry[8..16].try_into().ok()?);
        let eh = u64::from_le_bytes(entry[16..24].try_into().ok()?);
        if sh == key.source_hash && oh == key.overrides_hash && eh == key.entry_hash {
            let off = u32::from_le_bytes(entry[24..28].try_into().ok()?) as usize;
            let len = u32::from_le_bytes(entry[28..32].try_into().ok()?) as usize;
            if off < table_end {
                return None;
            }
            let end = off.checked_add(len)?;
            return pack.get(off..end);
        }
    }
    None
}

/// Encodes `(CrnpStageKey, crnv_bytes)` entries into a `CRNP` v2 archive bound to `sm` and `compiler_id`.
pub fn encode_crnp_v2_pack(
    sm: u32,
    compiler_id: u64,
    entries: &[(CrnpStageKey, &[u8])],
) -> Vec<u8> {
    let header_size = 24 + entries.len() * 32;
    let mut payload_len = 0usize;
    for &(_, blob) in entries {
        payload_len = (payload_len + 3) & !3;
        payload_len += blob.len();
    }
    let mut out = Vec::with_capacity(header_size + payload_len);
    for w in [CRNP_MAGIC, 2u32, sm, entries.len() as u32] {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out.extend_from_slice(&compiler_id.to_le_bytes());
    let mut cursor = header_size;
    for &(key, blob) in entries {
        cursor = (cursor + 3) & !3;
        out.extend_from_slice(&key.source_hash.to_le_bytes());
        out.extend_from_slice(&key.overrides_hash.to_le_bytes());
        out.extend_from_slice(&key.entry_hash.to_le_bytes());
        out.extend_from_slice(&(cursor as u32).to_le_bytes());
        out.extend_from_slice(&(blob.len() as u32).to_le_bytes());
        cursor += blob.len();
    }
    for &(_, blob) in entries {
        let pad = (4 - (out.len() & 3)) & 3;
        if pad > 0 {
            out.extend_from_slice(&[0u8; 3][..pad]);
        }
        out.extend_from_slice(blob);
    }
    out
}

/// Encodes legacy `(source_hash, entry_hash, crnv_bytes)` entries into a `CRNP` v1 archive.
pub fn encode_crnp_v1_pack(sm: u32, entries: &[(u64, u64, &[u8])]) -> Vec<u8> {
    let header_size = 16 + entries.len() * 24;
    let mut payload_len = 0usize;
    for &(_, _, blob) in entries {
        payload_len = (payload_len + 3) & !3;
        payload_len += blob.len();
    }
    let mut out = Vec::with_capacity(header_size + payload_len);
    for w in [CRNP_MAGIC, 1u32, sm, entries.len() as u32] {
        out.extend_from_slice(&w.to_le_bytes());
    }
    let mut cursor = header_size;
    for &(source_hash, entry_hash, blob) in entries {
        cursor = (cursor + 3) & !3;
        out.extend_from_slice(&source_hash.to_le_bytes());
        out.extend_from_slice(&entry_hash.to_le_bytes());
        out.extend_from_slice(&(cursor as u32).to_le_bytes());
        out.extend_from_slice(&(blob.len() as u32).to_le_bytes());
        cursor += blob.len();
    }
    for &(_, _, blob) in entries {
        let pad = (4 - (out.len() & 3)) & 3;
        if pad > 0 {
            out.extend_from_slice(&[0u8; 3][..pad]);
        }
        out.extend_from_slice(blob);
    }
    out
}

/// Parsed `CRNV` v1 offline shader binary produced by `scripts/cranos_nak_compile.c --crnv`.
#[derive(Clone, Copy, Debug)]
pub struct CrnvBlob<'a> {
    pub sm: u32,
    pub stage: u32,
    pub num_gprs: u32,
    pub slm_size: u32,
    pub hdr: [u32; 32],
    pub code: &'a [u8],
    pub const_data: &'a [u8],
}

/// Decodes a `CRNV` v1 graphics shader payload (40-byte header + 128-byte SPH v4 + SASS).
pub fn parse_crnv(bytes: &[u8]) -> Option<CrnvBlob<'_>> {
    if bytes.len() < 40 {
        return None;
    }
    let rd = |off: usize| {
        u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
    };
    if rd(0) != CRNV_MAGIC || rd(4) != 1 {
        return None;
    }
    let sm = rd(8);
    let stage = rd(12);
    let num_gprs = rd(16);
    let slm_size = rd(20);
    let hdr_bytes = rd(24) as usize;
    let code_bytes = rd(28) as usize;
    let const_bytes = rd(32) as usize;
    if hdr_bytes != 128 || code_bytes == 0 || !code_bytes.is_multiple_of(16) {
        return None;
    }
    let code_off = 40 + hdr_bytes;
    let const_off = code_off.checked_add(code_bytes)?;
    let end = const_off.checked_add(const_bytes)?;
    if bytes.len() < end {
        return None;
    }
    let mut hdr = [0u32; 32];
    for (i, slot) in hdr.iter_mut().enumerate() {
        *slot = rd(40 + i * 4);
    }
    Some(CrnvBlob {
        sm,
        stage,
        num_gprs,
        slm_size,
        hdr,
        code: &bytes[code_off..const_off],
        const_data: &bytes[const_off..end],
    })
}

/// Encodes a SM SPH v4 header and SASS slice into `u32` words suitable for
/// internal kernel passthrough tests (`wgpu::ShaderModuleDescriptorPassthrough::spirv`).
pub fn encode_crnv_words_for_sm(
    sm: u32,
    stage: u32,
    num_gprs: u32,
    hdr: &[u32; 32],
    code: &[u8],
) -> Vec<u32> {
    let mut words = Vec::with_capacity(10 + 32 + code.len().div_ceil(4));
    words.extend_from_slice(&[
        CRNV_MAGIC,
        1,
        sm,
        stage,
        num_gprs,
        0,
        128,
        code.len() as u32,
        0,
        0,
    ]);
    words.extend_from_slice(hdr);
    for chunk in code.chunks(4) {
        let mut b = [0u8; 4];
        b[..chunk.len()].copy_from_slice(chunk);
        words.push(u32::from_le_bytes(b));
    }
    words
}

/// Encodes a Turing `sm_75` SPH v4 header and SASS slice into `u32` words.
pub fn encode_crnv_words(stage: u32, num_gprs: u32, hdr: &[u32; 32], code: &[u8]) -> Vec<u32> {
    encode_crnv_words_for_sm(75, stage, num_gprs, hdr, code)
}

/// Encodes a `CRNV` v1 binary byte payload for `sm`, `stage`, SPH v4 header, and SASS bytes.
pub fn encode_crnv_bytes_for_sm(
    sm: u32,
    stage: u32,
    num_gprs: u32,
    hdr: &[u32; 32],
    code: &[u8],
) -> Vec<u8> {
    let words = encode_crnv_words_for_sm(sm, stage, num_gprs, hdr, code);
    let mut out = Vec::with_capacity(words.len() * 4);
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

/// Provenance of a trusted GPU shader handle minted inside CranOS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrustedShaderOrigin {
    VerifiedCrnpPack,
    TrustedBuilderCompiler,
    InternalKernelProbe,
}

/// Opaque, non-forgeable shader handle minted exclusively by [`ShaderHandleRegistry`].
///
/// External callers cannot fabricate handles from raw integers; every use checks both the
/// secret per-handle nonce and live attribution inside the registry.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct OpaqueShaderHandle {
    id: u64,
    nonce: u64,
}

impl OpaqueShaderHandle {
    /// Returns the non-zero numeric handle ID without exposing the internal anti-forgery nonce.
    pub const fn id(self) -> u64 {
        self.id
    }
}

impl fmt::Debug for OpaqueShaderHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "OpaqueShaderHandle({})", self.id)
    }
}

/// Immutable security attribution recorded for every minted [`OpaqueShaderHandle`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShaderHandleAttribution {
    pub scope: ShaderPackScope,
    pub owner_surface: SurfaceScope,
    pub compiler_id: u64,
    pub source_kind: ShaderSourceKind,
    pub source_hash: u64,
    pub overrides_hash: u64,
    pub entry_hash: u64,
    pub target_sm: u32,
    pub pack_id: Option<ShaderPackId>,
    pub origin: TrustedShaderOrigin,
}

/// Fail-closed validation and authorization errors returned by [`ShaderHandleRegistry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShaderRegistryError {
    InvalidCrnpHeader,
    UnsupportedSm(u32),
    SmMismatch {
        expected: u32,
        got: u32,
    },
    CompilerIdMismatch {
        expected: u64,
        got: u64,
    },
    V1PackRejectedWhenCompilerPinned {
        expected: u64,
    },
    SessionRequiresSurfaceOwner,
    InvalidCrnvBlob,
    CrnvSmMismatch {
        expected: u32,
        got: u32,
    },
    StageNotFound,
    InvalidOrRevokedHandle,
    CrossSurfaceAccessDenied {
        owner: SurfaceScope,
        requester: SurfaceScope,
    },
}

impl fmt::Display for ShaderRegistryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidCrnpHeader => f.write_str("invalid CRNP header or unsupported SM"),
            Self::UnsupportedSm(sm) => write!(f, "unsupported NVIDIA SM target sm_{sm}"),
            Self::SmMismatch { expected, got } => {
                write!(
                    f,
                    "CRNP SM target sm_{got} does not match active GPU sm_{expected}"
                )
            }
            Self::CompilerIdMismatch { expected, got } => write!(
                f,
                "CRNP compiler_id {got:#018x} does not match expected compiler {expected:#018x}"
            ),
            Self::V1PackRejectedWhenCompilerPinned { expected } => write!(
                f,
                "CRNP v1 wildcard pack rejected because compiler_id {expected:#018x} is pinned"
            ),
            Self::SessionRequiresSurfaceOwner => {
                f.write_str("session shader pack/handle requires a valid non-zero owner surface")
            }
            Self::InvalidCrnvBlob => f.write_str("corrupt or invalid CRNV shader binary"),
            Self::CrnvSmMismatch { expected, got } => {
                write!(
                    f,
                    "CRNV SM target sm_{got} does not match expected sm_{expected}"
                )
            }
            Self::StageNotFound => f.write_str("shader stage not found in verified CRNP packs"),
            Self::InvalidOrRevokedHandle => {
                f.write_str("invalid, unverified, or revoked shader handle")
            }
            Self::CrossSurfaceAccessDenied { owner, requester } => write!(
                f,
                "cross-surface shader access denied (owner={owner:?}, requester={requester:?})"
            ),
        }
    }
}

/// Result returned when resolving and compiling/uploading a packed shader stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolveStageError<E> {
    Registry(ShaderRegistryError),
    Backend(E),
}

/// Result of checking pack/cache state without holding registry locks across GPU I/O.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StageLookupResult {
    Cached { handle: OpaqueShaderHandle },
    Uncached { crnv_bytes: Vec<u8> },
}

/// Report produced when a closing surface revokes its session packs and shader handles.
#[derive(Debug, Default)]
pub struct RevokeReport<P> {
    pub packs_removed: usize,
    pub handles_revoked: usize,
    pub reclaimed: Vec<(ShaderHandleAttribution, P)>,
}

struct StoredShaderPack {
    id: ShaderPackId,
    scope: ShaderPackScope,
    owner: SurfaceScope,
    version: u32,
    sm: u32,
    compiler_id: u64,
    entry_count: usize,
    bytes: Vec<u8>,
}

struct StoredHandle<P> {
    handle: OpaqueShaderHandle,
    attr: ShaderHandleAttribution,
    payload: P,
}

const NO_FREE_SLOT: u32 = u32::MAX;
const SLOT_INDEX_MASK: u64 = 0x00FF_FFFF;

enum HandleSlot<P> {
    Free(u32),
    Occupied(StoredHandle<P>),
}

#[derive(Clone, Copy)]
struct StageCacheSlot {
    hash: u64,
    key: UnifiedShaderKey,
    owner: SurfaceScope,
    handle: OpaqueShaderHandle,
}

impl StageCacheSlot {
    const fn empty() -> Self {
        Self {
            hash: 0,
            key: UnifiedShaderKey {
                source_kind: ShaderSourceKind::Wgsl,
                source_hash: 0,
                overrides_hash: 0,
                entry_hash: 0,
                compiler_id: 0,
                target_sm: 0,
            },
            owner: SurfaceScope::Global,
            handle: OpaqueShaderHandle { id: 0, nonce: 0 },
        }
    }
}

#[inline]
fn hash_stage_key(key: &UnifiedShaderKey, owner: SurfaceScope) -> u64 {
    let owner_bits = match owner {
        SurfaceScope::Global => 0,
        SurfaceScope::Surface(s) => s.get(),
    };
    let mut h = mix64(
        key.source_hash ^ key.overrides_hash.rotate_left(17) ^ key.entry_hash.rotate_left(33),
    );
    h ^= mix64(
        key.compiler_id
            ^ (u64::from(key.target_sm) << 8)
            ^ (key.source_kind as u64)
            ^ owner_bits.rotate_left(7),
    );
    h
}

struct StageCache {
    slots: Vec<StageCacheSlot>,
    len: usize,
}

impl StageCache {
    const fn new() -> Self {
        Self {
            slots: Vec::new(),
            len: 0,
        }
    }

    #[inline]
    fn get(&self, key: &UnifiedShaderKey, owner: SurfaceScope) -> Option<OpaqueShaderHandle> {
        if self.slots.is_empty() {
            return None;
        }
        let hash = hash_stage_key(key, owner);
        let mask = self.slots.len() - 1;
        let mut pos = (hash as usize) & mask;
        loop {
            let slot = &self.slots[pos];
            if slot.handle.id == 0 {
                return None;
            }
            if slot.hash == hash && slot.owner == owner && slot.key == *key {
                return Some(slot.handle);
            }
            pos = (pos + 1) & mask;
        }
    }

    fn insert(&mut self, key: UnifiedShaderKey, owner: SurfaceScope, handle: OpaqueShaderHandle) {
        if self.slots.is_empty() || (self.len + 1) * 10 >= self.slots.len() * 7 {
            let new_cap = (self.slots.len() * 2).max(16);
            self.rehash(new_cap);
        }
        let hash = hash_stage_key(&key, owner);
        let mask = self.slots.len() - 1;
        let mut pos = (hash as usize) & mask;
        loop {
            let slot = &mut self.slots[pos];
            if slot.handle.id == 0 {
                *slot = StageCacheSlot {
                    hash,
                    key,
                    owner,
                    handle,
                };
                self.len += 1;
                return;
            }
            if slot.hash == hash && slot.owner == owner && slot.key == key {
                slot.handle = handle;
                return;
            }
            pos = (pos + 1) & mask;
        }
    }

    fn rehash(&mut self, new_cap: usize) {
        let mut next = alloc::vec![StageCacheSlot::empty(); new_cap];
        let mask = new_cap - 1;
        for slot in &self.slots {
            if slot.handle.id == 0 {
                continue;
            }
            let mut pos = (slot.hash as usize) & mask;
            while next[pos].handle.id != 0 {
                pos = (pos + 1) & mask;
            }
            next[pos] = *slot;
        }
        self.slots = next;
    }

    fn erase_at(&mut self, bucket: usize) {
        let mask = self.slots.len() - 1;
        let mut hole = bucket;
        let mut scan = (hole + 1) & mask;
        while self.slots[scan].handle.id != 0 {
            let home = (self.slots[scan].hash as usize) & mask;
            if (hole.wrapping_sub(home) & mask) < (scan.wrapping_sub(home) & mask) {
                self.slots[hole] = self.slots[scan];
                hole = scan;
            }
            scan = (scan + 1) & mask;
        }
        self.slots[hole] = StageCacheSlot::empty();
        self.len = self.len.saturating_sub(1);
    }

    fn retain(
        &mut self,
        mut keep: impl FnMut(&UnifiedShaderKey, SurfaceScope, OpaqueShaderHandle) -> bool,
    ) {
        let n = self.slots.len();
        let mut i = 0usize;
        while i < n {
            let s = self.slots[i];
            if s.handle.id != 0 && !keep(&s.key, s.owner, s.handle) {
                self.erase_at(i);
            } else {
                i += 1;
            }
        }
    }
}

fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

struct LocatedPackStage<'a> {
    key: UnifiedShaderKey,
    pack_id: ShaderPackId,
    pack_scope: ShaderPackScope,
    pack_owner: SurfaceScope,
    pack_compiler_id: u64,
    raw: &'a [u8],
    blob: CrnvBlob<'a>,
}

/// Reclaimed `(attribution, payload)` pairs returned when cached shader handles are revoked.
pub type ReclaimedHandles<P> = Vec<(ShaderHandleAttribution, P)>;

/// Result of calling [`ShaderHandleRegistry::register_pack`].
pub type RegisterPackResult<P> = (ShaderPackId, usize, ReclaimedHandles<P>);

/// Trusted registry managing verified `CRNP` packs, compiler-ID pinning, canonical stage lookup,
/// surface-scoped opaque handle minting, cross-surface authorization, and surface close teardown.
pub struct ShaderHandleRegistry<P> {
    active_sm: Option<u32>,
    expected_compiler_id: u64,
    compiler_id_pinned: bool,
    nonce_epoch: u64,
    next_pack_id: u64,
    next_handle_seq: u64,
    packs: Vec<StoredShaderPack>,
    handles: Vec<HandleSlot<P>>,
    free_head: u32,
    live_handles: usize,
    stage_cache: StageCache,
}

fn slot_get_handle<P>(
    handles: &[HandleSlot<P>],
    handle: OpaqueShaderHandle,
) -> Option<&StoredHandle<P>> {
    let slot_idx = (handle.id & SLOT_INDEX_MASK) as usize;
    match handles.get(slot_idx) {
        Some(HandleSlot::Occupied(entry)) if entry.handle == handle => Some(entry),
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct StageLookupQuery<'a> {
    requester: SurfaceScope,
    source_kind: ShaderSourceKind,
    source_hash: u64,
    constants: &'a [(&'a str, f64)],
    entry: &'a str,
    semantic_v1_entry: &'a str,
    target_sm: u32,
}

impl<P> ShaderHandleRegistry<P> {
    /// Creates a new registry configured with an optional active GPU SM target and optional
    /// pinned compiler ID (`0` allows initial pinning from an embedded/base `CRNP` v2 pack).
    pub fn new(active_sm: Option<u32>, pinned_compiler_id: u64) -> Self {
        Self {
            active_sm,
            expected_compiler_id: pinned_compiler_id,
            compiler_id_pinned: pinned_compiler_id != 0,
            nonce_epoch: mix64(HANDLE_MIX_SEED ^ pinned_compiler_id),
            next_pack_id: 1,
            next_handle_seq: 1,
            packs: Vec::new(),
            handles: Vec::new(),
            free_head: NO_FREE_SLOT,
            live_handles: 0,
            stage_cache: StageCache::new(),
        }
    }

    #[inline]
    fn get_handle(&self, handle: OpaqueShaderHandle) -> Option<&StoredHandle<P>> {
        slot_get_handle(&self.handles, handle)
    }

    fn take_handle_if(
        &mut self,
        mut pred: impl FnMut(&StoredHandle<P>) -> bool,
        out: &mut Vec<(ShaderHandleAttribution, P)>,
    ) -> usize {
        let mut count = 0usize;
        for idx in 0..self.handles.len() {
            let matches = matches!(&self.handles[idx], HandleSlot::Occupied(entry) if pred(entry));
            if matches {
                let prev =
                    core::mem::replace(&mut self.handles[idx], HandleSlot::Free(self.free_head));
                self.free_head = idx as u32;
                self.live_handles = self.live_handles.saturating_sub(1);
                if let HandleSlot::Occupied(entry) = prev {
                    out.push((entry.attr, entry.payload));
                    count += 1;
                }
            }
        }
        count
    }

    /// Returns the currently enforced active NVIDIA SM target, if known.
    pub const fn active_sm(&self) -> Option<u32> {
        self.active_sm
    }

    /// Updates the active NVIDIA SM target (and drops cached entries whose SM no longer matches).
    pub fn set_active_sm(&mut self, active_sm: Option<u32>) -> Vec<(ShaderHandleAttribution, P)> {
        self.active_sm = active_sm;
        let mut reclaimed = Vec::new();
        if let Some(sm) = active_sm {
            self.stage_cache.retain(|k, _, _| k.target_sm == sm);
            self.take_handle_if(|entry| entry.attr.target_sm != sm, &mut reclaimed);
        }
        reclaimed
    }

    /// Returns the pinned/expected compiler ID (`0` when unpinned).
    pub const fn expected_compiler_id(&self) -> u64 {
        self.expected_compiler_id
    }

    /// Returns `true` when `expected_compiler_id` is non-zero and enforced fail-closed.
    pub const fn is_compiler_id_pinned(&self) -> bool {
        self.compiler_id_pinned
    }

    /// Returns the total number of registered packs and total indexed entries across all scopes.
    pub fn pack_stats(&self) -> (usize, usize) {
        (
            self.packs.len(),
            self.packs.iter().map(|p| p.entry_count).sum(),
        )
    }

    /// Returns the number of live minted opaque shader handles across all scopes.
    pub const fn handle_count(&self) -> usize {
        self.live_handles
    }

    /// Returns the number of live handles currently attributed to `surface_id`.
    pub fn surface_handle_count(&self, surface_id: SurfaceId) -> usize {
        let owner = SurfaceScope::Surface(surface_id);
        let mut count = 0usize;
        for slot in &self.handles {
            if let HandleSlot::Occupied(entry) = slot
                && entry.attr.owner_surface == owner
            {
                count += 1;
            }
        }
        count
    }

    /// Returns immutable attribution metadata for a valid handle without exposing its payload.
    pub fn attribution(&self, handle: OpaqueShaderHandle) -> Option<&ShaderHandleAttribution> {
        self.get_handle(handle).map(|entry| &entry.attr)
    }

    fn validate_header_for_scope(
        &self,
        scope: ShaderPackScope,
        owner: SurfaceScope,
        bytes: &[u8],
    ) -> Result<CrnpHeader, ShaderRegistryError> {
        match scope {
            ShaderPackScope::Session => {
                if !matches!(owner, SurfaceScope::Surface(_)) {
                    return Err(ShaderRegistryError::SessionRequiresSurfaceOwner);
                }
            }
            ShaderPackScope::Base => {
                if owner != SurfaceScope::Global {
                    return Err(ShaderRegistryError::SessionRequiresSurfaceOwner);
                }
            }
            ShaderPackScope::App => {}
        }
        let header = crnp_header(bytes).ok_or(ShaderRegistryError::InvalidCrnpHeader)?;
        if let Some(active_sm) = self.active_sm
            && header.sm != active_sm
        {
            return Err(ShaderRegistryError::SmMismatch {
                expected: active_sm,
                got: header.sm,
            });
        }
        if self.expected_compiler_id != 0 {
            if header.version == 1 {
                return Err(ShaderRegistryError::V1PackRejectedWhenCompilerPinned {
                    expected: self.expected_compiler_id,
                });
            }
            if header.compiler_id != self.expected_compiler_id {
                return Err(ShaderRegistryError::CompilerIdMismatch {
                    expected: self.expected_compiler_id,
                    got: header.compiler_id,
                });
            }
        } else if scope != ShaderPackScope::Base && header.version == 2 && header.compiler_id != 0 {
            return Err(ShaderRegistryError::CompilerIdMismatch {
                expected: 0,
                got: header.compiler_id,
            });
        }
        Ok(header)
    }

    fn mint_handle_inner(
        &mut self,
        attr: ShaderHandleAttribution,
        payload: P,
    ) -> OpaqueShaderHandle {
        let slot_idx = if self.free_head != NO_FREE_SLOT {
            let idx = self.free_head as usize;
            if let HandleSlot::Free(next) = self.handles[idx] {
                self.free_head = next;
            }
            idx
        } else {
            let idx = self.handles.len();
            assert!(
                (idx as u64) <= SLOT_INDEX_MASK,
                "shader handle table overflow"
            );
            idx
        };

        let seq = self.next_handle_seq;
        self.next_handle_seq = self.next_handle_seq.wrapping_add(1).max(1);
        let masked_seq = (seq & ((1u64 << 40) - 1)).max(1);
        let id = (masked_seq << 24) | ((slot_idx as u64) & SLOT_INDEX_MASK);

        self.nonce_epoch = mix64(
            self.nonce_epoch ^ id ^ attr.compiler_id ^ attr.source_hash ^ (attr.target_sm as u64),
        );
        let owner_bits = match attr.owner_surface {
            SurfaceScope::Global => 0,
            SurfaceScope::Surface(s) => s.get(),
        };
        let nonce = mix64(
            self.nonce_epoch ^ owner_bits.rotate_left(17) ^ attr.overrides_hash ^ attr.entry_hash,
        )
        .max(1);
        let handle = OpaqueShaderHandle { id, nonce };
        let stored = HandleSlot::Occupied(StoredHandle {
            handle,
            attr,
            payload,
        });
        if slot_idx < self.handles.len() {
            self.handles[slot_idx] = stored;
        } else {
            self.handles.push(stored);
        }
        self.live_handles += 1;
        handle
    }

    fn invalidate_global_cache(&mut self) -> Vec<(ShaderHandleAttribution, P)> {
        self.invalidate_scope_owner_handles(ShaderPackScope::Base, SurfaceScope::Global)
    }

    fn invalidate_scope_owner_handles(
        &mut self,
        scope: ShaderPackScope,
        owner: SurfaceScope,
    ) -> Vec<(ShaderHandleAttribution, P)> {
        let mut reclaimed = Vec::new();
        self.take_handle_if(
            |entry| entry.attr.scope == scope && entry.attr.owner_surface == owner,
            &mut reclaimed,
        );
        let handles = &self.handles;
        self.stage_cache.retain(|_, cache_owner, h| {
            cache_owner != owner && slot_get_handle(handles, h).is_some()
        });
        reclaimed
    }

    fn invalidate_shadowed_handles(
        &mut self,
        scope: ShaderPackScope,
        owner: SurfaceScope,
        bytes: &[u8],
        header: CrnpHeader,
    ) -> Vec<(ShaderHandleAttribution, P)> {
        let is_shadowed =
            |attr_scope: ShaderPackScope, attr_owner: SurfaceScope, key: CrnpStageKey| -> bool {
                let owner_matches = match owner {
                    SurfaceScope::Global => true,
                    SurfaceScope::Surface(_) => attr_owner == owner,
                };
                if !owner_matches || (attr_scope as u8) > (scope as u8) {
                    return false;
                }
                if header.version == 1 {
                    return true;
                }
                lookup_crnp_key_parsed(bytes, header, key).is_some()
            };
        let mut reclaimed = Vec::new();
        self.take_handle_if(
            |entry| {
                is_shadowed(
                    entry.attr.scope,
                    entry.attr.owner_surface,
                    CrnpStageKey {
                        source_hash: entry.attr.source_hash,
                        overrides_hash: entry.attr.overrides_hash,
                        entry_hash: entry.attr.entry_hash,
                    },
                )
            },
            &mut reclaimed,
        );
        let handles = &self.handles;
        self.stage_cache.retain(|k, cache_owner, h| {
            let Some(entry) = slot_get_handle(handles, h) else {
                return false;
            };
            !is_shadowed(entry.attr.scope, cache_owner, k.crnp_stage_key())
        });
        reclaimed
    }

    /// Replaces the `Base` scope shader pack, populating `expected_compiler_id` from a pinned
    /// `CRNP` v2 pack when not yet pinned, or rejecting mismatched packs fail-closed once pinned.
    pub fn load_base_pack(
        &mut self,
        bytes: &[u8],
    ) -> Result<(usize, Vec<(ShaderHandleAttribution, P)>), ShaderRegistryError> {
        let header =
            self.validate_header_for_scope(ShaderPackScope::Base, SurfaceScope::Global, bytes)?;
        if self.expected_compiler_id == 0 && header.version == 2 && header.compiler_id != 0 {
            self.expected_compiler_id = header.compiler_id;
            self.compiler_id_pinned = true;
        }
        let id = ShaderPackId(self.next_pack_id);
        self.next_pack_id += 1;
        self.packs
            .retain(|pack| pack.scope != ShaderPackScope::Base);
        self.packs.push(StoredShaderPack {
            id,
            scope: ShaderPackScope::Base,
            owner: SurfaceScope::Global,
            version: header.version,
            sm: header.sm,
            compiler_id: header.compiler_id,
            entry_count: header.entry_count,
            bytes: bytes.to_vec(),
        });
        let mut reclaimed = self.invalidate_global_cache();
        // If loading the Base pack just established a non-zero compiler pin, purge any older
        // unpinned packs/handles that no longer satisfy the active pin.
        if self.compiler_id_pinned {
            let expected = self.expected_compiler_id;
            self.packs
                .retain(|p| p.version == 2 && p.compiler_id == expected);
            self.take_handle_if(|entry| entry.attr.compiler_id != expected, &mut reclaimed);
            let handles = &self.handles;
            self.stage_cache.retain(|k, _, h| {
                k.compiler_id == expected && slot_get_handle(handles, h).is_some()
            });
        }
        Ok((header.entry_count, reclaimed))
    }

    /// Registers a `CRNP` shader archive under `scope` and `owner`, preserving unrelated scopes/surfaces.
    pub fn register_pack(
        &mut self,
        scope: ShaderPackScope,
        owner: SurfaceScope,
        bytes: &[u8],
    ) -> Result<RegisterPackResult<P>, ShaderRegistryError> {
        let header = self.validate_header_for_scope(scope, owner, bytes)?;
        if scope == ShaderPackScope::Base
            && self.expected_compiler_id == 0
            && header.version == 2
            && header.compiler_id != 0
        {
            self.expected_compiler_id = header.compiler_id;
            self.compiler_id_pinned = true;
        }
        let id = ShaderPackId(self.next_pack_id);
        self.next_pack_id += 1;
        self.packs.push(StoredShaderPack {
            id,
            scope,
            owner,
            version: header.version,
            sm: header.sm,
            compiler_id: header.compiler_id,
            entry_count: header.entry_count,
            bytes: bytes.to_vec(),
        });
        let reclaimed = self.invalidate_shadowed_handles(scope, owner, bytes, header);
        Ok((id, header.entry_count, reclaimed))
    }

    /// Removes one previously registered `CRNP` archive and revokes handles minted from it.
    pub fn unregister_pack(
        &mut self,
        id: ShaderPackId,
    ) -> (bool, Vec<(ShaderHandleAttribution, P)>) {
        let before = self.packs.len();
        self.packs.retain(|pack| pack.id != id);
        if self.packs.len() == before {
            return (false, Vec::new());
        }
        let mut reclaimed = Vec::new();
        self.take_handle_if(|entry| entry.attr.pack_id == Some(id), &mut reclaimed);
        if !reclaimed.is_empty() {
            let handles = &self.handles;
            self.stage_cache
                .retain(|_, _, h| slot_get_handle(handles, h).is_some());
        }
        (true, reclaimed)
    }

    /// Clears cached compiled handle mappings without dropping registered `CRNP` packs.
    pub fn clear_stage_cache(&mut self) -> Vec<(ShaderHandleAttribution, P)> {
        let mut reclaimed = Vec::with_capacity(self.stage_cache.len);
        for slot in &mut self.stage_cache.slots {
            let h = slot.handle;
            if h.id == 0 {
                continue;
            }
            slot.handle.id = 0;
            let slot_idx = (h.id & SLOT_INDEX_MASK) as usize;
            if matches!(self.handles.get(slot_idx), Some(HandleSlot::Occupied(e)) if e.handle == h)
            {
                let prev = core::mem::replace(
                    &mut self.handles[slot_idx],
                    HandleSlot::Free(self.free_head),
                );
                self.free_head = slot_idx as u32;
                self.live_handles = self.live_handles.saturating_sub(1);
                if let HandleSlot::Occupied(entry) = prev {
                    reclaimed.push((entry.attr, entry.payload));
                }
            }
        }
        self.stage_cache.len = 0;
        reclaimed
    }

    fn locate_pack_stage(
        &self,
        query: StageLookupQuery<'_>,
    ) -> Result<LocatedPackStage<'_>, ShaderRegistryError> {
        let StageLookupQuery {
            requester,
            source_kind,
            source_hash,
            constants,
            entry,
            semantic_v1_entry,
            target_sm,
        } = query;
        if !is_supported_sm(target_sm) {
            return Err(ShaderRegistryError::UnsupportedSm(target_sm));
        }
        if let Some(active_sm) = self.active_sm
            && target_sm != active_sm
        {
            return Err(ShaderRegistryError::SmMismatch {
                expected: active_sm,
                got: target_sm,
            });
        }
        let overrides_hash = canonical_overrides_hash(constants);
        let entry_hash = fnv1a64(entry.as_bytes());
        let key = UnifiedShaderKey {
            source_kind,
            source_hash,
            overrides_hash,
            entry_hash,
            compiler_id: self.expected_compiler_id,
            target_sm,
        };
        let v2_key = key.crnp_stage_key();
        let v1_key = CrnpStageKey {
            source_hash,
            overrides_hash: 0,
            entry_hash: fnv1a64(semantic_v1_entry.as_bytes()),
        };

        let search_order: [(ShaderPackScope, SurfaceScope); 4] = match requester {
            SurfaceScope::Surface(_) => [
                (ShaderPackScope::Session, requester),
                (ShaderPackScope::App, requester),
                (ShaderPackScope::App, SurfaceScope::Global),
                (ShaderPackScope::Base, SurfaceScope::Global),
            ],
            SurfaceScope::Global => [
                (ShaderPackScope::App, SurfaceScope::Global),
                (ShaderPackScope::Base, SurfaceScope::Global),
                (ShaderPackScope::Base, SurfaceScope::Global),
                (ShaderPackScope::Base, SurfaceScope::Global),
            ],
        };

        let expected_compiler = self.expected_compiler_id;
        let scope_len = if matches!(requester, SurfaceScope::Surface(_)) {
            4
        } else {
            2
        };
        for &(scope, owner) in search_order.iter().take(scope_len) {
            for pack in self.packs.iter().rev() {
                if pack.scope != scope
                    || pack.owner != owner
                    || pack.sm != target_sm
                    || (expected_compiler != 0
                        && (pack.version != 2 || pack.compiler_id != expected_compiler))
                    || (expected_compiler == 0 && pack.version == 2 && pack.compiler_id != 0)
                {
                    continue;
                }
                let lookup_key = if pack.version == 2 {
                    v2_key
                } else if source_kind == ShaderSourceKind::Wgsl {
                    v1_key
                } else {
                    continue;
                };
                let hdr = CrnpHeader {
                    version: pack.version,
                    sm: pack.sm,
                    compiler_id: pack.compiler_id,
                    entry_count: pack.entry_count,
                };
                if let Some(raw) = lookup_crnp_key_parsed(&pack.bytes, hdr, lookup_key) {
                    let blob = parse_crnv(raw).ok_or(ShaderRegistryError::InvalidCrnvBlob)?;
                    if blob.sm != target_sm {
                        return Err(ShaderRegistryError::CrnvSmMismatch {
                            expected: target_sm,
                            got: blob.sm,
                        });
                    }
                    return Ok(LocatedPackStage {
                        key,
                        pack_id: pack.id,
                        pack_scope: pack.scope,
                        pack_owner: pack.owner,
                        pack_compiler_id: pack.compiler_id,
                        raw,
                        blob,
                    });
                }
            }
        }
        Err(ShaderRegistryError::StageNotFound)
    }

    /// Probes pack visibility and handle cache for `requester`, returning raw validated `CRNV`
    /// bytes only on a cache miss so GPU upload can execute without holding registry locks.
    #[expect(
        clippy::too_many_arguments,
        reason = "public shader lookup API preserves flat stage query parameters"
    )]
    pub fn resolve_cached_stage(
        &self,
        requester: SurfaceScope,
        source_kind: ShaderSourceKind,
        source_hash: u64,
        constants: &[(&str, f64)],
        entry: &str,
        semantic_v1_entry: &str,
        target_sm: u32,
    ) -> Result<StageLookupResult, ShaderRegistryError> {
        let located = self.locate_pack_stage(StageLookupQuery {
            requester,
            source_kind,
            source_hash,
            constants,
            entry,
            semantic_v1_entry,
            target_sm,
        })?;
        if let Some(cached) = self.stage_cache.get(&located.key, located.pack_owner)
            && let Some(stored) = self.get_handle(cached)
            && stored.attr.pack_id == Some(located.pack_id)
            && self.authorize_entry(stored, requester).is_ok()
        {
            return Ok(StageLookupResult::Cached { handle: cached });
        }
        Ok(StageLookupResult::Uncached {
            crnv_bytes: located.raw.to_vec(),
        })
    }

    /// Resolves a shader stage from verified packs visible to `requester`, validates `CRNV` SM/format,
    /// invokes `build_payload`, and returns a cached or newly minted opaque handle attributed to the
    /// pack's `(owner, compiler_id, source_hash, target_sm)`.
    #[expect(
        clippy::too_many_arguments,
        reason = "public shader resolution API preserves flat stage query parameters"
    )]
    pub fn resolve_and_mint<F, E>(
        &mut self,
        requester: SurfaceScope,
        source_kind: ShaderSourceKind,
        source_hash: u64,
        constants: &[(&str, f64)],
        entry: &str,
        semantic_v1_entry: &str,
        target_sm: u32,
        mut build_payload: F,
    ) -> Result<(OpaqueShaderHandle, bool), ResolveStageError<E>>
    where
        F: FnMut(&CrnvBlob<'_>) -> Result<P, E>,
    {
        let located = self
            .locate_pack_stage(StageLookupQuery {
                requester,
                source_kind,
                source_hash,
                constants,
                entry,
                semantic_v1_entry,
                target_sm,
            })
            .map_err(ResolveStageError::Registry)?;

        if let Some(cached) = self.stage_cache.get(&located.key, located.pack_owner)
            && let Some(stored) = self.get_handle(cached)
            && stored.attr.pack_id == Some(located.pack_id)
            && self.authorize_entry(stored, requester).is_ok()
        {
            return Ok((cached, true));
        }

        let payload = build_payload(&located.blob).map_err(ResolveStageError::Backend)?;
        let key = located.key;
        let pack_owner = located.pack_owner;
        let attr = ShaderHandleAttribution {
            scope: located.pack_scope,
            owner_surface: pack_owner,
            compiler_id: located.pack_compiler_id,
            source_kind,
            source_hash,
            overrides_hash: key.overrides_hash,
            entry_hash: key.entry_hash,
            target_sm,
            pack_id: Some(located.pack_id),
            origin: TrustedShaderOrigin::VerifiedCrnpPack,
        };
        let handle = self.mint_handle_inner(attr, payload);
        self.stage_cache.insert(key, pack_owner, handle);
        Ok((handle, false))
    }

    /// Mints a non-forgeable opaque shader handle directly from trusted compiler output
    /// or the internal kernel probe, bound strictly to `(owner, compiler_id, source_hash, target_sm)`.
    pub fn mint_from_trusted_blob(
        &mut self,
        scope: ShaderPackScope,
        owner: SurfaceScope,
        origin: TrustedShaderOrigin,
        crnv_bytes: &[u8],
        key: UnifiedShaderKey,
        payload: P,
    ) -> Result<OpaqueShaderHandle, ShaderRegistryError> {
        if scope == ShaderPackScope::Session && !matches!(owner, SurfaceScope::Surface(_)) {
            return Err(ShaderRegistryError::SessionRequiresSurfaceOwner);
        }
        if origin != TrustedShaderOrigin::InternalKernelProbe
            && !matches!(owner, SurfaceScope::Surface(_))
            && scope != ShaderPackScope::Base
            && scope != ShaderPackScope::App
        {
            return Err(ShaderRegistryError::SessionRequiresSurfaceOwner);
        }
        if !is_supported_sm(key.target_sm) {
            return Err(ShaderRegistryError::UnsupportedSm(key.target_sm));
        }
        if let Some(active_sm) = self.active_sm
            && key.target_sm != active_sm
        {
            return Err(ShaderRegistryError::SmMismatch {
                expected: active_sm,
                got: key.target_sm,
            });
        }
        if self.expected_compiler_id != 0 && key.compiler_id != self.expected_compiler_id {
            return Err(ShaderRegistryError::CompilerIdMismatch {
                expected: self.expected_compiler_id,
                got: key.compiler_id,
            });
        }
        let blob = parse_crnv(crnv_bytes).ok_or(ShaderRegistryError::InvalidCrnvBlob)?;
        if blob.sm != key.target_sm {
            return Err(ShaderRegistryError::CrnvSmMismatch {
                expected: key.target_sm,
                got: blob.sm,
            });
        }
        let attr = ShaderHandleAttribution {
            scope,
            owner_surface: owner,
            compiler_id: key.compiler_id,
            source_kind: key.source_kind,
            source_hash: key.source_hash,
            overrides_hash: key.overrides_hash,
            entry_hash: key.entry_hash,
            target_sm: key.target_sm,
            pack_id: None,
            origin,
        };
        Ok(self.mint_handle_inner(attr, payload))
    }

    #[inline]
    fn authorize_entry<'a>(
        &self,
        entry: &'a StoredHandle<P>,
        requester: SurfaceScope,
    ) -> Result<(&'a ShaderHandleAttribution, &'a P), ShaderRegistryError> {
        if let Some(active_sm) = self.active_sm
            && entry.attr.target_sm != active_sm
        {
            return Err(ShaderRegistryError::SmMismatch {
                expected: active_sm,
                got: entry.attr.target_sm,
            });
        }
        if self.expected_compiler_id != 0 && entry.attr.compiler_id != self.expected_compiler_id {
            return Err(ShaderRegistryError::CompilerIdMismatch {
                expected: self.expected_compiler_id,
                got: entry.attr.compiler_id,
            });
        }
        match entry.attr.owner_surface {
            SurfaceScope::Global => {
                if entry.attr.scope == ShaderPackScope::Session {
                    return Err(ShaderRegistryError::CrossSurfaceAccessDenied {
                        owner: entry.attr.owner_surface,
                        requester,
                    });
                }
            }
            SurfaceScope::Surface(owner_id) => {
                if requester != SurfaceScope::Surface(owner_id) {
                    return Err(ShaderRegistryError::CrossSurfaceAccessDenied {
                        owner: entry.attr.owner_surface,
                        requester,
                    });
                }
            }
        }
        Ok((&entry.attr, &entry.payload))
    }

    /// Verifies that `handle` is authentic, active, matches active SM and compiler pin,
    /// and is authorized for `requester`.
    #[inline]
    pub fn authorize(
        &self,
        handle: OpaqueShaderHandle,
        requester: SurfaceScope,
    ) -> Result<(&ShaderHandleAttribution, &P), ShaderRegistryError> {
        let entry = self
            .get_handle(handle)
            .ok_or(ShaderRegistryError::InvalidOrRevokedHandle)?;
        self.authorize_entry(entry, requester)
    }

    /// Resolves a numeric handle ID minted for `requester` in O(1) into its unforgeable
    /// [`OpaqueShaderHandle`], enforcing surface ownership, active SM, and pinned compiler ID.
    #[inline]
    pub fn lookup_owned_handle(
        &self,
        handle_id: u64,
        requester: SurfaceScope,
    ) -> Result<(OpaqueShaderHandle, &ShaderHandleAttribution, &P), ShaderRegistryError> {
        if handle_id == 0 {
            return Err(ShaderRegistryError::InvalidOrRevokedHandle);
        }
        let slot_idx = (handle_id & SLOT_INDEX_MASK) as usize;
        let entry = match self.handles.get(slot_idx) {
            Some(HandleSlot::Occupied(entry)) if entry.handle.id == handle_id => entry,
            _ => return Err(ShaderRegistryError::InvalidOrRevokedHandle),
        };
        let (attr, payload) = self.authorize_entry(entry, requester)?;
        Ok((entry.handle, attr, payload))
    }

    /// Revokes every session pack, cache mapping, and minted shader handle belonging to
    /// `surface_id`, appending reclaimed payloads into `reclaimed_out` without clearing it
    /// and returning `(packs_removed, handles_revoked)`.
    pub fn revoke_surface_into(
        &mut self,
        surface_id: SurfaceId,
        reclaimed_out: &mut Vec<(ShaderHandleAttribution, P)>,
    ) -> (usize, usize) {
        let target_owner = SurfaceScope::Surface(surface_id);
        let before_packs = self.packs.len();
        self.packs.retain(|pack| pack.owner != target_owner);
        let packs_removed = before_packs.saturating_sub(self.packs.len());

        let handles_revoked = self.take_handle_if(
            |entry| entry.attr.owner_surface == target_owner,
            reclaimed_out,
        );
        let handles = &self.handles;
        self.stage_cache
            .retain(|_, owner, h| owner != target_owner && slot_get_handle(handles, h).is_some());
        (packs_removed, handles_revoked)
    }

    /// Revokes every session pack, cache mapping, and minted shader handle belonging to
    /// `surface_id`, returning reclaimed payloads cleanly on surface close.
    pub fn revoke_surface(&mut self, surface_id: SurfaceId) -> RevokeReport<P> {
        let mut reclaimed = Vec::new();
        let (packs_removed, handles_revoked) = self.revoke_surface_into(surface_id, &mut reclaimed);
        RevokeReport {
            packs_removed,
            handles_revoked,
            reclaimed,
        }
    }
}
