//! Pure-Rust, deterministic `no_std + alloc` static ELF64 (`x86_64`) linker with Unix `ar` /
//! `.rlib` demand extraction, `COMDAT` deduplication, `--gc-sections`, and `W^X` segment emission
//! (Track F Stage 2b).
//!
//! Produces static `ET_EXEC` images matching both CranOS loaders:
//! - [`LinkLayout::Sandbox`]: executable `.text`/`.rodata` at `0x80_0000_1010` and `NX` writable
//!   data/GOT/BSS at `0x80_0001_2000` (matching `cranos-kernel::elf_loader`).
//! - [`LinkLayout::Standalone`]: page-separated `RX` `.text` at `0x80_0020_0000`, `R` (`NX`)
//!   `.rodata`, and `RW` (`NX`) `.got`/`.init_array`/`.data`/`.bss` (matching `process::image` and
//!   `worker::worker_image`).
//! - [`LinkLayout::Kernel`]: higher-half page-separated `RX` `.text` at `0xFFFF_FFFF_8000_0000`,
//!   `R` (`NX`) `.rodata`, and `RW` (`NX`) `.got`/`.init_array`/`.data`/`.bss` with `__bss_start`
//!   and `__bss_end` (matching `crates/cranos-kernel/linker.ld`, `cranos-boot`, and
//!   `kernel_guest::plan_candidate_kernel`).

#![forbid(unsafe_code)]

use crate::elf_archive::{ARCHIVE_MAGIC, Archive, ArchiveError, MemberKind, THIN_ARCHIVE_MAGIC};
use alloc::{collections::VecDeque, string::String, vec, vec::Vec};
use core::cmp::Ordering;
use sha2::{Digest, Sha256};

const ELF_MAGIC: [u8; 4] = [0x7F, b'E', b'L', b'F'];

const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const EV_CURRENT: u8 = 1;
const ET_REL: u16 = 1;
const ET_EXEC: u16 = 2;
const EM_X86_64: u16 = 62;

const PT_LOAD: u32 = 1;
const PF_X: u32 = 1;
const PF_W: u32 = 2;
const PF_R: u32 = 4;

const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_RELA: u32 = 4;
const SHT_NOBITS: u32 = 8;
const SHT_INIT_ARRAY: u32 = 14;
const SHT_FINI_ARRAY: u32 = 15;
const SHT_PREINIT_ARRAY: u32 = 16;
const SHT_GROUP: u32 = 17;
const SHT_SYMTAB_SHNDX: u32 = 18;

const SHF_WRITE: u64 = 0x1;
const SHF_ALLOC: u64 = 0x2;
const SHF_EXECINSTR: u64 = 0x4;
const SHF_TLS: u64 = 0x400;

const GRP_COMDAT: u32 = 1;

const STB_LOCAL: u8 = 0;
const STB_GLOBAL: u8 = 1;
const STB_WEAK: u8 = 2;

const SHN_UNDEF: u32 = 0;
const SHN_ABS: u32 = 0xfff1;
const SHN_COMMON: u32 = 0xfff2;
const SHN_XINDEX: u32 = 0xffff;

const R_X86_64_NONE: u32 = 0;
const R_X86_64_64: u32 = 1;
const R_X86_64_PC32: u32 = 2;
const R_X86_64_GOT32: u32 = 3;
const R_X86_64_PLT32: u32 = 4;
const R_X86_64_GOTPCREL: u32 = 9;
const R_X86_64_32: u32 = 10;
const R_X86_64_32S: u32 = 11;
const R_X86_64_16: u32 = 12;
const R_X86_64_PC16: u32 = 13;
const R_X86_64_8: u32 = 14;
const R_X86_64_PC8: u32 = 15;
const R_X86_64_TPOFF32: u32 = 23;
const R_X86_64_PC64: u32 = 24;
const R_X86_64_GOTOFF64: u32 = 25;
const R_X86_64_GOTPC32: u32 = 26;
const R_X86_64_GOT64: u32 = 27;
const R_X86_64_GOTPCREL64: u32 = 28;
const R_X86_64_GOTPC64: u32 = 29;
const R_X86_64_PLTOFF64: u32 = 31;
const R_X86_64_GOTPCRELX: u32 = 41;
const R_X86_64_REX_GOTPCRELX: u32 = 42;

const PAGE_SIZE: u64 = 4096;
const HUGE_2MIB: u64 = 2 << 20;
const SANDBOX_CODE_VA: u64 = 0x80_0000_1010;
const SANDBOX_CODE_LIMIT: u64 = 0x80_0001_1000;
const SANDBOX_DATA_VA: u64 = 0x80_0001_2000;
const SANDBOX_DATA_LIMIT: u64 = 0x80_0002_2000;
const STANDALONE_CODE_VA: u64 = 0x80_0020_0000;
const STANDALONE_IMAGE_END: u64 = 0x80_2000_0000;
const KERNEL_CODE_VA: u64 = cranos_boot_info::KERNEL_VIRT_BASE;
const KERNEL_IMAGE_END: u64 =
    cranos_boot_info::KERNEL_VIRT_BASE + cranos_boot_info::slots::MAX_IMAGE as u64;

const UNMAPPED_SEC: u32 = u32::MAX;
const NO_CHAIN: u32 = u32::MAX;

/// Target memory layout for the emitted static ELF64 executable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkLayout {
    /// Ring-3 sandbox image (`0x80_0000_1010` code+rodata, `0x80_0001_2000` RW NX data).
    Sandbox,
    /// Standalone Ring-3 process/worker image (`0x80_0020_0000` RX, separate R and RW NX pages).
    Standalone,
    /// Higher-half CranOS kernel image (`0xFFFF_FFFF_8000_0000` RX, separate R and RW NX pages).
    Kernel,
}

/// Static link configuration.
#[derive(Clone, Debug)]
pub struct LinkConfig {
    /// Target memory layout for the emitted static ELF64 executable.
    pub layout: LinkLayout,
    /// Name of the entry-point symbol.
    pub entry: String,
    /// Enable section-level reachability garbage collection (`--gc-sections`).
    pub gc_sections: bool,
}

impl Default for LinkConfig {
    fn default() -> Self {
        Self {
            layout: LinkLayout::Standalone,
            entry: String::from("_start"),
            gc_sections: true,
        }
    }
}

/// One relocatable ELF64 object (`.o`) or Unix `ar` archive (`.a` / `.rlib`).
#[derive(Clone, Copy, Debug)]
pub struct LinkInput<'a> {
    /// Display name of the input file or archive for diagnostics.
    pub name: &'a str,
    /// Raw ELF64 or `ar` archive bytes.
    pub bytes: &'a [u8],
}

/// Summary metrics reported by [`link`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkStats {
    /// Count of directly supplied ELF64 object inputs.
    pub input_objects: usize,
    /// Count of archive members extracted on demand.
    pub archive_members_loaded: usize,
    /// Total byte length of all input archives.
    pub input_archive_bytes: usize,
    /// Total bytes of archive members extracted into the link.
    pub loaded_member_bytes: usize,
    /// Total bytes of archive members skipped because no live symbol referenced them.
    pub skipped_member_bytes: usize,
    /// Count of live allocatable sections emitted into the output image.
    pub sections_kept: usize,
    /// Count of allocatable sections discarded by COMDAT deduplication or GC.
    pub sections_discarded: usize,
    /// Count of synthesized Global Offset Table slots.
    pub got_entries: usize,
    /// Resolved virtual address of the entry symbol.
    pub entry_va: u64,
    /// Executable `.text` payload size in bytes.
    pub code_bytes: usize,
    /// Read-only `.rodata` payload size in bytes.
    pub rodata_bytes: usize,
    /// File-backed writable segment payload size in bytes.
    pub data_bytes: usize,
    /// Zero-initialized `.bss`/COMMON tail size in bytes.
    pub bss_bytes: usize,
    /// Total emitted ELF64 output file size in bytes.
    pub output_bytes: usize,
    /// SHA-256 digest of the emitted ELF64 output bytes.
    pub output_sha256: [u8; 32],
}

/// Linked static ELF64 image and diagnostic statistics.
#[derive(Clone, Debug)]
pub struct LinkOutput {
    /// Emitted static ELF64 image bytes.
    pub elf: Vec<u8>,
    /// Link summary statistics and digest.
    pub stats: LinkStats,
}

impl LinkOutput {
    /// Deterministic SHA-256 digest of the emitted static ELF64 image bytes.
    pub const fn sha256(&self) -> [u8; 32] {
        self.stats.output_sha256
    }

    /// Appends the lowercase 64-character hexadecimal SHA-256 digest into `out` without clearing
    /// `out`.
    pub fn append_sha256_hex_into(&self, out: &mut String) {
        let arr = crate::dev_loop::hex_encode_32_to_array(&self.stats.output_sha256);
        out.push_str(core::str::from_utf8(&arr).unwrap_or(""));
    }

    /// Appends the lowercase 64-character hexadecimal SHA-256 digest into `out`.
    pub fn write_sha256_hex_into(&self, out: &mut String) {
        self.append_sha256_hex_into(out);
    }

    /// Lowercase 64-character hexadecimal SHA-256 digest of the emitted ELF64 image.
    pub fn sha256_hex(&self) -> String {
        let mut out = String::with_capacity(64);
        self.append_sha256_hex_into(&mut out);
        out
    }
}

#[inline]
fn rd_u16(b: &[u8], off: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(off..off + 2)?.try_into().ok()?))
}
#[inline]
fn rd_u32(b: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(off..off + 4)?.try_into().ok()?))
}
#[inline]
fn rd_u64(b: &[u8], off: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(off..off + 8)?.try_into().ok()?))
}
#[inline]
fn rd_i64(b: &[u8], off: usize) -> Option<i64> {
    Some(i64::from_le_bytes(b.get(off..off + 8)?.try_into().ok()?))
}

#[inline]
fn read_cstr_bytes(tab: &[u8], off: usize) -> &[u8] {
    let Some(tail) = tab.get(off..) else {
        return &[];
    };
    let end = tail.iter().position(|&c| c == 0).unwrap_or(tail.len());
    &tail[..end]
}

#[inline]
fn read_cstr(tab: &[u8], off: usize) -> &str {
    core::str::from_utf8(read_cstr_bytes(tab, off)).unwrap_or("")
}

#[inline]
fn align_up(val: u64, align: u64) -> Option<u64> {
    let align = align.max(1);
    let mask = align.checked_sub(1)?;
    if align.is_power_of_two() {
        val.checked_add(mask).map(|v| v & !mask)
    } else {
        let rem = val % align;
        if rem == 0 {
            Some(val)
        } else {
            val.checked_add(align - rem)
        }
    }
}

#[inline]
fn hash_bytes(bytes: &[u8]) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let mut h = (bytes.len() as u64).wrapping_mul(K) ^ 0x9e37_79b9_7f4a_7c15;
    let (chunks, rem) = bytes.as_chunks::<8>();
    for chunk in chunks {
        let word = u64::from_le_bytes(*chunk);
        h = (h.rotate_left(5) ^ word).wrapping_mul(K);
    }
    let mut tail = 0u64;
    for (i, &b) in rem.iter().enumerate() {
        tail |= u64::from(b) << (i * 8);
    }
    h = (h.rotate_left(5) ^ tail).wrapping_mul(K);
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h | 1
}

// Lifetime-free span indexing into `inputs[input_idx].bytes[off..off+len]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ByteSpan {
    input_idx: u32,
    off: u32,
    len: u32,
}

impl ByteSpan {
    const EMPTY: Self = Self {
        input_idx: u32::MAX,
        off: 0,
        len: 0,
    };

    #[inline]
    const fn is_empty(self) -> bool {
        self.len == 0
    }

    #[inline]
    fn from_bounds(input_idx: u32, off: usize, len: usize) -> Option<Self> {
        if len == 0 {
            return Some(Self::EMPTY);
        }
        Some(Self {
            input_idx,
            off: u32::try_from(off).ok()?,
            len: u32::try_from(len).ok()?,
        })
    }

    #[inline]
    fn from_subslice(input_idx: u32, parent: &[u8], child: &[u8]) -> Option<Self> {
        if child.is_empty() {
            return Some(Self::EMPTY);
        }
        let p0 = parent.as_ptr().addr();
        let c0 = child.as_ptr().addr();
        let off = c0.checked_sub(p0)?;
        let end = off.checked_add(child.len())?;
        if end <= parent.len() {
            Self::from_bounds(input_idx, off, child.len())
        } else {
            None
        }
    }

    #[inline]
    fn bytes<'a>(self, inputs: &[LinkInput<'a>]) -> &'a [u8] {
        if self.len == 0 {
            return &[];
        }
        let start = self.off as usize;
        &inputs[self.input_idx as usize].bytes[start..start + self.len as usize]
    }

    #[inline]
    fn as_str<'a>(self, inputs: &[LinkInput<'a>]) -> &'a str {
        core::str::from_utf8(self.bytes(inputs)).unwrap_or("")
    }
}

#[derive(Clone, Copy)]
struct SpanSlot<V: Copy> {
    hash: u64,
    span: ByteSpan,
    val: V,
}

// Open-addressed flat hash table storing lifetime-free `ByteSpan` keys.
struct FlatSpanMap<V: Copy + Default> {
    slots: Vec<SpanSlot<V>>,
    len: usize,
}

impl<V: Copy + Default> FlatSpanMap<V> {
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            len: 0,
        }
    }

    fn reset_with_capacity(&mut self, expected: usize) {
        let was_non_empty = self.len != 0;
        self.len = 0;
        let needed = (expected.saturating_mul(10) / 7 + 1)
            .next_power_of_two()
            .max(64);
        if self.slots.len() < needed {
            let cap = needed;
            self.slots.clear();
            self.slots.resize(
                cap,
                SpanSlot {
                    hash: 0,
                    span: ByteSpan::EMPTY,
                    val: V::default(),
                },
            );
        } else if was_non_empty {
            self.slots.fill(SpanSlot {
                hash: 0,
                span: ByteSpan::EMPTY,
                val: V::default(),
            });
        }
    }

    fn grow_to(&mut self, new_cap: usize) {
        let mask = new_cap - 1;
        let mut next = vec![
            SpanSlot {
                hash: 0,
                span: ByteSpan::EMPTY,
                val: V::default(),
            };
            new_cap
        ];
        for slot in &self.slots {
            if slot.hash == 0 {
                continue;
            }
            let mut idx = (slot.hash as usize) & mask;
            while next[idx].hash != 0 {
                idx = (idx + 1) & mask;
            }
            next[idx] = *slot;
        }
        self.slots = next;
    }

    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(64);
        self.grow_to(new_cap);
    }

    fn ensure_capacity(&mut self, additional: usize) {
        let target_len = self.len.saturating_add(additional);
        if target_len.saturating_mul(10) < self.slots.len().saturating_mul(7) {
            return;
        }
        let needed = (target_len.saturating_mul(10) / 7 + 1)
            .next_power_of_two()
            .max(64);
        if needed > self.slots.len() {
            self.grow_to(needed);
        }
    }

    #[inline]
    fn get_with_hash(&self, inputs: &[LinkInput<'_>], key: &[u8], h: u64) -> Option<&V> {
        if self.slots.is_empty() {
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut idx = (h as usize) & mask;
        loop {
            let slot = &self.slots[idx];
            if slot.hash == 0 {
                return None;
            }
            if slot.hash == h
                && slot.span.len as usize == key.len()
                && slot.span.bytes(inputs) == key
            {
                return Some(&slot.val);
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    fn get_mut_with_hash(
        &mut self,
        inputs: &[LinkInput<'_>],
        key: &[u8],
        h: u64,
    ) -> Option<&mut V> {
        if self.slots.is_empty() {
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut idx = (h as usize) & mask;
        loop {
            let slot_hash = self.slots[idx].hash;
            if slot_hash == 0 {
                return None;
            }
            if slot_hash == h
                && self.slots[idx].span.len as usize == key.len()
                && self.slots[idx].span.bytes(inputs) == key
            {
                return Some(&mut self.slots[idx].val);
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    fn contains_with_hash(&self, inputs: &[LinkInput<'_>], key: &[u8], h: u64) -> bool {
        self.get_with_hash(inputs, key, h).is_some()
    }

    #[inline]
    fn insert_with_hash(
        &mut self,
        inputs: &[LinkInput<'_>],
        span: ByteSpan,
        h: u64,
        val: V,
    ) -> Option<V> {
        if (self.len + 1) * 10 >= self.slots.len() * 7 {
            self.grow();
        }
        let key = span.bytes(inputs);
        let mask = self.slots.len() - 1;
        let mut idx = (h as usize) & mask;
        loop {
            let slot = &mut self.slots[idx];
            if slot.hash == 0 {
                *slot = SpanSlot { hash: h, span, val };
                self.len += 1;
                return None;
            }
            if slot.hash == h
                && slot.span.len as usize == key.len()
                && slot.span.bytes(inputs) == key
            {
                let old = slot.val;
                slot.val = val;
                return Some(old);
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    fn entry_or_insert_with_hash(
        &mut self,
        inputs: &[LinkInput<'_>],
        span: ByteSpan,
        h: u64,
        default: V,
    ) -> (&mut V, bool) {
        if (self.len + 1) * 10 >= self.slots.len() * 7 {
            self.grow();
        }
        let key = span.bytes(inputs);
        let mask = self.slots.len() - 1;
        let mut idx = (h as usize) & mask;
        loop {
            let slot_hash = self.slots[idx].hash;
            if slot_hash == 0 {
                self.slots[idx] = SpanSlot {
                    hash: h,
                    span,
                    val: default,
                };
                self.len += 1;
                return (&mut self.slots[idx].val, true);
            }
            if slot_hash == h
                && self.slots[idx].span.len as usize == key.len()
                && self.slots[idx].span.bytes(inputs) == key
            {
                return (&mut self.slots[idx].val, false);
            }
            idx = (idx + 1) & mask;
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum GotKey {
    Global { span: ByteSpan, hash: u64 },
    Local { obj: usize, sym: usize },
}

#[inline]
fn hash_got_key(key: GotKey) -> u64 {
    match key {
        GotKey::Global { hash, .. } => hash,
        GotKey::Local { obj, sym } => {
            let mut h = ((obj as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                ^ ((sym as u64).wrapping_mul(0x517c_c1b7_2722_0a95));
            h ^= h >> 33;
            h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
            h ^= h >> 33;
            h | 1
        }
    }
}

#[inline]
fn got_key_eq(inputs: &[LinkInput<'_>], a: GotKey, b: GotKey) -> bool {
    match (a, b) {
        (GotKey::Global { span: sa, hash: ha }, GotKey::Global { span: sb, hash: hb }) => {
            ha == hb && sa.len == sb.len && (sa == sb || sa.bytes(inputs) == sb.bytes(inputs))
        }
        (GotKey::Local { obj: o1, sym: s1 }, GotKey::Local { obj: o2, sym: s2 }) => {
            o1 == o2 && s1 == s2
        }
        _ => false,
    }
}

#[inline]
fn cmp_got_key(inputs: &[LinkInput<'_>], a: GotKey, b: GotKey) -> Ordering {
    match (a, b) {
        (GotKey::Global { span: sa, .. }, GotKey::Global { span: sb, .. }) => {
            sa.bytes(inputs).cmp(sb.bytes(inputs))
        }
        (GotKey::Global { .. }, GotKey::Local { .. }) => Ordering::Less,
        (GotKey::Local { .. }, GotKey::Global { .. }) => Ordering::Greater,
        (GotKey::Local { obj: o1, sym: s1 }, GotKey::Local { obj: o2, sym: s2 }) => {
            (o1, s1).cmp(&(o2, s2))
        }
    }
}

#[derive(Clone, Copy)]
struct GotSlot {
    hash: u64,
    key: GotKey,
    va: u64,
}

struct FlatGotMap {
    slots: Vec<GotSlot>,
    len: usize,
}

impl FlatGotMap {
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            len: 0,
        }
    }

    fn clear(&mut self) {
        if self.len != 0 {
            self.len = 0;
            self.slots.fill(GotSlot {
                hash: 0,
                key: GotKey::Local { obj: 0, sym: 0 },
                va: 0,
            });
        }
    }

    fn grow(&mut self, min_cap: usize) {
        let new_cap = (self.slots.len() * 2)
            .max(min_cap.next_power_of_two())
            .max(64);
        let mask = new_cap - 1;
        let mut next = vec![
            GotSlot {
                hash: 0,
                key: GotKey::Local { obj: 0, sym: 0 },
                va: 0,
            };
            new_cap
        ];
        for slot in &self.slots {
            if slot.hash == 0 {
                continue;
            }
            let mut idx = (slot.hash as usize) & mask;
            while next[idx].hash != 0 {
                idx = (idx + 1) & mask;
            }
            next[idx] = *slot;
        }
        self.slots = next;
    }

    #[inline]
    fn insert_if_absent(&mut self, inputs: &[LinkInput<'_>], key: GotKey, h: u64) -> bool {
        if self.slots.is_empty() || (self.len + 1) * 10 >= self.slots.len() * 7 {
            self.grow(if inputs.len() > 2 { 128 } else { 64 });
        }
        let mask = self.slots.len() - 1;
        let mut idx = (h as usize) & mask;
        loop {
            let slot = &mut self.slots[idx];
            if slot.hash == 0 {
                *slot = GotSlot {
                    hash: h,
                    key,
                    va: 0,
                };
                self.len += 1;
                return true;
            }
            if slot.hash == h && got_key_eq(inputs, slot.key, key) {
                return false;
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    fn set_va(&mut self, inputs: &[LinkInput<'_>], key: GotKey, va: u64) {
        let h = hash_got_key(key);
        let mask = self.slots.len() - 1;
        let mut idx = (h as usize) & mask;
        loop {
            let slot = &mut self.slots[idx];
            if slot.hash == h && got_key_eq(inputs, slot.key, key) {
                slot.va = va;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    fn get_with_hash(&self, inputs: &[LinkInput<'_>], key: GotKey, h: u64) -> Option<u64> {
        if self.slots.is_empty() {
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut idx = (h as usize) & mask;
        loop {
            let slot = &self.slots[idx];
            if slot.hash == 0 {
                return None;
            }
            if slot.hash == h && got_key_eq(inputs, slot.key, key) {
                return Some(slot.va);
            }
            idx = (idx + 1) & mask;
        }
    }
}

fn is_discarded_section_name(name: &str) -> bool {
    name.starts_with(".eh_frame")
        || name.starts_with(".note")
        || name.starts_with(".comment")
        || name.starts_with(".debug")
        || name.starts_with(".rustc")
        || name.starts_with(".llvmbc")
        || name.starts_with(".gcc_except_table")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum SecKind {
    BootText = 0,
    Text = 1,
    Rodata = 2,
    InitArray = 3,
    Data = 4,
    Bss = 5,
    Tdata = 6,
    Tbss = 7,
}

#[derive(Clone, Copy, Debug)]
struct InputSection {
    kind: SecKind,
    discarded_comdat: bool,
    live: bool,
    placed: bool,
    seg_idx: u8,
    rela_entsize: u16,
    align: u64,
    size: u64,
    data: ByteSpan,
    rela: ByteSpan,
    va: u64,
    file_off: usize,
}

#[derive(Clone, Copy, Debug)]
struct InputSym {
    name: ByteSpan,
    name_hash: u64,
    name_off: u32,
    shndx: u32,
    value: u64,
    size: u64,
    bind: u8,
    sym_state: u8,
    resolved_va: u64,
    resolved_got_va: u64,
}

#[derive(Clone, Copy)]
struct ObjectMeta {
    input_idx: u32,
    archive_name_present: bool,
    member_name: ByteSpan,
    strtab: ByteSpan,
    sec_start: u32,
    sec_len: u32,
    shndx_start: u32,
    shndx_len: u32,
    sym_start: u32,
    sym_len: u32,
    extra_start: u32,
    extra_len: u32,
}

impl ObjectMeta {
    fn write_display_name(&self, inputs: &[LinkInput<'_>], out: &mut String) {
        if self.archive_name_present {
            out.push_str(inputs[self.input_idx as usize].name);
            out.push('(');
            out.push_str(self.member_name.as_str(inputs));
            out.push(')');
        } else {
            out.push_str(inputs[self.input_idx as usize].name);
        }
    }

    #[inline]
    fn sym_display_name<'a>(&self, inputs: &[LinkInput<'a>], sym: &InputSym) -> &'a str {
        if sym.bind == STB_LOCAL {
            read_cstr(self.strtab.bytes(inputs), sym.name_off as usize)
        } else {
            sym.name.as_str(inputs)
        }
    }

    #[inline]
    fn dense_sec(&self, shndx_to_dense: &[u32], shndx: usize) -> Option<usize> {
        if shndx >= self.shndx_len as usize {
            return None;
        }
        let d = shndx_to_dense[self.shndx_start as usize + shndx];
        if d == UNMAPPED_SEC {
            None
        } else {
            Some(d as usize)
        }
    }
}

#[derive(Clone, Copy)]
struct ArchiveMember {
    input_idx: u32,
    member_name: ByteSpan,
    obj_span: ByteSpan,
    header_offset: u64,
    loaded: bool,
}

#[derive(Clone, Copy)]
struct ArchiveHead {
    first: u32,
    extra_head: u32,
    extra_tail: u32,
}

impl Default for ArchiveHead {
    fn default() -> Self {
        Self {
            first: 0,
            extra_head: NO_CHAIN,
            extra_tail: NO_CHAIN,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum GlobalDef {
    Defined {
        obj: u32,
        dense_sec: u32,
        offset: u64,
        weak: bool,
    },
    Abs {
        value: u64,
        weak: bool,
    },
    Common {
        size: u64,
        align: u64,
        used: bool,
        va: u64,
    },
}

impl Default for GlobalDef {
    fn default() -> Self {
        Self::Abs {
            value: 0,
            weak: true,
        }
    }
}

#[derive(Clone, Copy)]
struct SegSpec {
    flags: u32,
    vaddr: u64,
    filesz: usize,
    memsz: u64,
    file_off: usize,
}

/// Reusable lifetime-free scratch workspace for zero-allocation steady-state [`link_into`]
/// invocations.
pub struct LinkScratch {
    objects: Vec<ObjectMeta>,
    sections: Vec<InputSection>,
    shndx_to_dense: Vec<u32>,
    symbols: Vec<InputSym>,
    extra_relas: Vec<(u32, ByteSpan, u16)>,
    archives: Vec<ArchiveMember>,
    archive_index: FlatSpanMap<ArchiveHead>,
    archive_extra: Vec<(u32, u32)>,
    seen_comdat: FlatSpanMap<()>,
    globals: FlatSpanMap<GlobalDef>,
    got_map: FlatGotMap,
    got_keys: Vec<GotKey>,
    used_commons: Vec<(ByteSpan, u64)>,
    queue: VecDeque<(u32, u32)>,
    buckets_flat: Vec<(u32, u32)>,
}

impl Default for LinkScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl LinkScratch {
    /// Creates an empty reusable linker scratch workspace.
    pub fn new() -> Self {
        Self {
            objects: Vec::new(),
            sections: Vec::new(),
            shndx_to_dense: Vec::new(),
            symbols: Vec::new(),
            extra_relas: Vec::new(),
            archives: Vec::new(),
            archive_index: FlatSpanMap::new(),
            archive_extra: Vec::new(),
            seen_comdat: FlatSpanMap::new(),
            globals: FlatSpanMap::new(),
            got_map: FlatGotMap::new(),
            got_keys: Vec::new(),
            used_commons: Vec::new(),
            queue: VecDeque::new(),
            buckets_flat: Vec::new(),
        }
    }

    fn reset_for_inputs(&mut self, inputs: &[LinkInput<'_>]) {
        self.objects.clear();
        self.sections.clear();
        self.shndx_to_dense.clear();
        self.symbols.clear();
        self.extra_relas.clear();
        self.archives.clear();
        self.archive_extra.clear();
        self.got_map.clear();
        self.got_keys.clear();
        self.used_commons.clear();
        self.queue.clear();
        self.buckets_flat.clear();

        let mut direct_bytes = 0usize;
        let mut archive_bytes = 0usize;
        for input in inputs {
            if input.bytes.starts_with(ARCHIVE_MAGIC) || input.bytes.starts_with(THIN_ARCHIVE_MAGIC)
            {
                archive_bytes = archive_bytes.saturating_add(input.bytes.len());
            } else {
                direct_bytes = direct_bytes.saturating_add(input.bytes.len());
            }
        }
        let est_work_bytes = direct_bytes.saturating_add(archive_bytes / 2);
        let est_objects = inputs.len().saturating_add(archive_bytes / 1800).max(8);
        let est_globals = (direct_bytes / 192)
            .saturating_add(archive_bytes / 480)
            .clamp(512, 16384);
        let est_archive_syms = if archive_bytes > 0 {
            (archive_bytes / 180).clamp(256, 8192)
        } else {
            0
        };
        if self.objects.capacity() < est_objects {
            self.objects.reserve(est_objects);
        }
        let est_secs = (direct_bytes / 160)
            .saturating_add(archive_bytes / 400)
            .clamp(64, 8192);
        if self.sections.capacity() < est_secs {
            self.sections.reserve(est_secs);
        }
        let est_shndx = est_secs.saturating_add(est_secs / 2);
        if self.shndx_to_dense.capacity() < est_shndx {
            self.shndx_to_dense.reserve(est_shndx);
        }
        let est_syms = (direct_bytes / 128)
            .saturating_add(archive_bytes / 320)
            .clamp(128, 16384);
        if self.symbols.capacity() < est_syms {
            self.symbols.reserve(est_syms);
        }
        let est_queue = (est_secs / 2).max(256);
        if self.queue.capacity() < est_queue {
            self.queue.reserve(est_queue);
        }
        if est_work_bytes > 16 * 1024 {
            if self.got_keys.capacity() < 64 {
                self.got_keys.reserve(64);
            }
            if self.used_commons.capacity() < 16 {
                self.used_commons.reserve(16);
            }
        }
        if archive_bytes > 0 {
            let est_ar_members = (archive_bytes / 1200).max(16);
            if self.archives.capacity() < est_ar_members {
                self.archives.reserve(est_ar_members);
            }
        }
        self.seen_comdat.reset_with_capacity(64);
        self.globals.reset_with_capacity(est_globals);
        if est_archive_syms > 0 {
            self.archive_index.reset_with_capacity(est_archive_syms);
        } else if self.archive_index.len != 0 {
            self.archive_index.len = 0;
            self.archive_index.slots.fill(SpanSlot {
                hash: 0,
                span: ByteSpan::EMPTY,
                val: ArchiveHead::default(),
            });
        }
    }
}

fn classify_section(name: &str, sh_type: u32, flags: u64) -> Option<SecKind> {
    if (flags & SHF_ALLOC) == 0 || is_discarded_section_name(name) {
        return None;
    }
    if (flags & SHF_TLS) != 0 {
        return Some(if sh_type == SHT_NOBITS {
            SecKind::Tbss
        } else {
            SecKind::Tdata
        });
    }
    if sh_type == SHT_NOBITS {
        return Some(SecKind::Bss);
    }
    if matches!(sh_type, SHT_INIT_ARRAY | SHT_PREINIT_ARRAY | SHT_FINI_ARRAY)
        || name.starts_with(".init_array")
    {
        return Some(SecKind::InitArray);
    }
    if (flags & SHF_EXECINSTR) != 0 {
        if name == ".text.boot" {
            return Some(SecKind::BootText);
        }
        return Some(SecKind::Text);
    }
    if (flags & SHF_WRITE) != 0 {
        return Some(SecKind::Data);
    }
    if sh_type == SHT_PROGBITS || sh_type == 0 {
        return Some(SecKind::Rodata);
    }
    None
}

fn push_obj_name(out: &mut String, archive_name: Option<&str>, member_name: &str) {
    match archive_name {
        Some(ar) => {
            out.push_str(ar);
            out.push('(');
            out.push_str(member_name);
            out.push(')');
        }
        None => out.push_str(member_name),
    }
}

#[inline]
fn obj_name_len(archive_name: Option<&str>, member_name: &str) -> usize {
    match archive_name {
        Some(ar) => ar.len() + member_name.len() + 2,
        None => member_name.len(),
    }
}

#[cold]
#[inline(never)]
fn err_obj_msg(archive_name: Option<&str>, member_name: &str, suffix: &str) -> String {
    let mut s = String::with_capacity(obj_name_len(archive_name, member_name) + suffix.len());
    push_obj_name(&mut s, archive_name, member_name);
    s.push_str(suffix);
    s
}

#[cold]
#[inline(never)]
fn err_obj_u64(archive_name: Option<&str>, member_name: &str, mid: &str, val: u64) -> String {
    let mut s = String::with_capacity(obj_name_len(archive_name, member_name) + mid.len() + 20);
    push_obj_name(&mut s, archive_name, member_name);
    s.push_str(mid);
    crate::notices::push_u64_dec(&mut s, val);
    s
}

#[cold]
#[inline(never)]
fn err_obj_quoted(
    archive_name: Option<&str>,
    member_name: &str,
    mid: &str,
    quoted: &str,
) -> String {
    let mut s = String::with_capacity(
        obj_name_len(archive_name, member_name) + mid.len() + quoted.len() + 1,
    );
    push_obj_name(&mut s, archive_name, member_name);
    s.push_str(mid);
    s.push_str(quoted);
    s.push('\'');
    s
}

#[cold]
#[inline(never)]
fn err_dup_symbol(sym_name: &str, archive_name: Option<&str>, member_name: &str) -> String {
    let mut s =
        String::with_capacity(24 + sym_name.len() + obj_name_len(archive_name, member_name));
    s.push_str("duplicate symbol '");
    s.push_str(sym_name);
    s.push_str("' (in ");
    push_obj_name(&mut s, archive_name, member_name);
    s.push(')');
    s
}

fn push_hex_u128_prefixed(out: &mut String, mut val: u128) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push_str("0x");
    if val == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 32];
    let mut pos = 32usize;
    while val > 0 {
        pos -= 1;
        buf[pos] = HEX[(val & 0xF) as usize];
        val >>= 4;
    }
    out.push_str(core::str::from_utf8(&buf[pos..]).unwrap_or("0"));
}

#[inline]
fn push_hex_u64_prefixed(out: &mut String, val: u64) {
    push_hex_u128_prefixed(out, u128::from(val));
}

#[cold]
#[inline(never)]
fn err_sym_quoted(prefix: &str, sym: &str, suffix: &str) -> String {
    let mut s = String::with_capacity(prefix.len() + sym.len() + suffix.len());
    s.push_str(prefix);
    s.push_str(sym);
    s.push_str(suffix);
    s
}

#[cold]
#[inline(never)]
fn err_reloc_overflow_hex(prefix: &str, sym: &str, label: &str, val: i128) -> String {
    let mut s = String::with_capacity(prefix.len() + sym.len() + label.len() + 36);
    s.push_str(prefix);
    s.push_str(sym);
    s.push_str(label);
    push_hex_u128_prefixed(&mut s, val as u128);
    s.push(')');
    s
}

#[cold]
#[inline(never)]
fn err_seg_limit(label: &str, kind: &str, end: u64, limit: u64) -> String {
    let mut s = String::with_capacity(label.len() + kind.len() + 64);
    s.push_str(label);
    s.push_str(kind);
    push_hex_u64_prefixed(&mut s, end);
    s.push_str(" exceeds image limit ");
    push_hex_u64_prefixed(&mut s, limit);
    s
}

#[cold]
#[inline(never)]
fn err_sandbox_limit(seg: &str, bytes: u64) -> String {
    let mut s = String::with_capacity(seg.len() + 48);
    s.push_str(seg);
    crate::notices::push_u64_dec(&mut s, bytes);
    s.push_str(" bytes) exceeds 64 KiB limit");
    s
}

#[cold]
#[inline(never)]
fn err_invalid_sym_idx(sym_idx: usize) -> String {
    let mut s = String::with_capacity(36);
    s.push_str("invalid symbol index ");
    crate::notices::push_u64_dec(&mut s, sym_idx as u64);
    s
}

#[cold]
#[inline(never)]
fn err_reloc_sym_idx_in_obj(meta: &ObjectMeta, inputs: &[LinkInput<'_>], sym_idx: usize) -> String {
    let mut s = String::with_capacity(64);
    meta.write_display_name(inputs, &mut s);
    s.push_str(": relocation references invalid symbol index ");
    crate::notices::push_u64_dec(&mut s, sym_idx as u64);
    s
}

#[cold]
#[inline(never)]
fn err_undef_sym_in_obj(sym: &str, meta: &ObjectMeta, inputs: &[LinkInput<'_>]) -> String {
    let mut s = String::with_capacity(48 + sym.len());
    s.push_str("undefined symbol '");
    s.push_str(sym);
    s.push_str("' referenced from ");
    meta.write_display_name(inputs, &mut s);
    s
}

#[cold]
#[inline(never)]
fn err_local_sym_unplaced(
    meta: &ObjectMeta,
    inputs: &[LinkInput<'_>],
    sym: &InputSym,
    shndx: u32,
) -> String {
    let sym_name = meta.sym_display_name(inputs, sym);
    let mut s = String::with_capacity(64 + sym_name.len());
    meta.write_display_name(inputs, &mut s);
    s.push_str(": local symbol '");
    s.push_str(sym_name);
    s.push_str("' in unplaced section ");
    crate::notices::push_u64_dec(&mut s, u64::from(shndx));
    s
}

#[cold]
#[inline(never)]
fn err_unsupported_reloc(
    other: u32,
    meta: &ObjectMeta,
    inputs: &[LinkInput<'_>],
    sym: &InputSym,
) -> String {
    let sym_name = meta.sym_display_name(inputs, sym);
    let mut s = String::with_capacity(80 + sym_name.len());
    s.push_str("unsupported x86_64 relocation type ");
    crate::notices::push_u64_dec(&mut s, u64::from(other));
    s.push_str(" for '");
    s.push_str(sym_name);
    s.push_str("' in ");
    meta.write_display_name(inputs, &mut s);
    s
}

struct ObjectSource<'a> {
    obj_idx: usize,
    input_idx: u32,
    obj_base_off: u32,
    archive_name: Option<&'a str>,
    member_name: &'a str,
    member_span: ByteSpan,
}

fn parse_and_register_object(
    src: ObjectSource<'_>,
    inputs: &[LinkInput<'_>],
    scratch: &mut LinkScratch,
) -> Result<(), String> {
    let ObjectSource {
        obj_idx,
        input_idx,
        obj_base_off,
        archive_name,
        member_name,
        member_span,
    } = src;
    let bytes = if obj_base_off == 0 && archive_name.is_none() {
        inputs[input_idx as usize].bytes
    } else {
        member_span.bytes(inputs)
    };
    if bytes.len() < 64 || bytes[0..4] != ELF_MAGIC {
        return Err(err_obj_msg(
            archive_name,
            member_name,
            ": invalid ELF64 header",
        ));
    }
    if bytes[4] != ELFCLASS64 || bytes[5] != ELFDATA2LSB {
        return Err(err_obj_msg(
            archive_name,
            member_name,
            ": expected 64-bit little-endian ELF",
        ));
    }
    let e_type = rd_u16(bytes, 16).ok_or("truncated e_type")?;
    if e_type != ET_REL {
        return Err(err_obj_u64(
            archive_name,
            member_name,
            ": expected ET_REL object, got e_type=",
            u64::from(e_type),
        ));
    }
    let e_machine = rd_u16(bytes, 18).ok_or("truncated e_machine")?;
    if e_machine != EM_X86_64 {
        return Err(err_obj_u64(
            archive_name,
            member_name,
            ": expected EM_X86_64, got ",
            u64::from(e_machine),
        ));
    }
    let e_shoff = rd_u64(bytes, 40).ok_or("truncated e_shoff")? as usize;
    let e_shentsize = rd_u16(bytes, 58).ok_or("truncated e_shentsize")? as usize;
    let raw_shnum = rd_u16(bytes, 60).ok_or("truncated e_shnum")? as usize;
    let raw_shstrndx = rd_u16(bytes, 62).ok_or("truncated e_shstrndx")? as usize;
    if e_shentsize < 64 || e_shoff == 0 {
        return Err(err_obj_msg(
            archive_name,
            member_name,
            ": missing section headers",
        ));
    }
    let shnum = if raw_shnum == 0 {
        rd_u64(bytes, e_shoff + 32).ok_or("truncated shdr[0].sh_size")? as usize
    } else {
        raw_shnum
    };
    let shstrndx = if raw_shstrndx == SHN_XINDEX as usize {
        rd_u32(bytes, e_shoff + 40).ok_or("truncated shdr[0].sh_link")? as usize
    } else {
        raw_shstrndx
    };
    let sh_table_end = e_shoff
        .checked_add(
            shnum
                .checked_mul(e_shentsize)
                .ok_or("section table overflow")?,
        )
        .ok_or("section table overflow")?;
    if sh_table_end > bytes.len() || shstrndx >= shnum {
        return Err(err_obj_msg(
            archive_name,
            member_name,
            ": truncated section header table",
        ));
    }

    let sh_base = |i: usize| e_shoff + i * e_shentsize;
    let sh_str_base = sh_base(shstrndx);
    let shstr_off = rd_u64(bytes, sh_str_base + 24).ok_or("sh_offset")? as usize;
    let shstr_size = rd_u64(bytes, sh_str_base + 32).ok_or("sh_size")? as usize;
    let shstr = bytes
        .get(shstr_off..shstr_off.saturating_add(shstr_size))
        .ok_or_else(|| err_obj_msg(archive_name, member_name, ": truncated .shstrtab"))?;

    // Single pass locating symtab, first SHT_SYMTAB_SHNDX, groups, relas, and alloc count.
    let mut symtab_idx: Option<usize> = None;
    let mut shndx_sec_cand: Option<(usize, usize, u32)> = None;
    let mut has_groups = false;
    let mut has_relas = false;
    let mut alloc_count = 0usize;
    for i in 0..shnum {
        let base = sh_base(i);
        let sh_type = rd_u32(bytes, base + 4).ok_or("sh_type")?;
        let flags = rd_u64(bytes, base + 8).ok_or("sh_flags")?;
        if (flags & SHF_ALLOC) != 0 {
            alloc_count += 1;
        }
        if sh_type == SHT_SYMTAB && symtab_idx.is_none() {
            symtab_idx = Some(i);
        } else if sh_type == SHT_SYMTAB_SHNDX && shndx_sec_cand.is_none() {
            let link = rd_u32(bytes, base + 40).ok_or("sh_link")?;
            let off = rd_u64(bytes, base + 24).ok_or("sh_offset")? as usize;
            let sz = rd_u64(bytes, base + 32).ok_or("sh_size")? as usize;
            shndx_sec_cand = Some((off, sz, link));
        } else if sh_type == SHT_GROUP {
            has_groups = true;
        } else if sh_type == SHT_RELA {
            has_relas = true;
        }
    }

    let symtab_shndx_data: Option<&[u8]> = if let Some(st_idx) = symtab_idx {
        match shndx_sec_cand {
            Some((off, sz, link)) if link == st_idx as u32 => {
                bytes.get(off..off.saturating_add(sz))
            }
            Some(_) => {
                let mut found = None;
                for i in 0..shnum {
                    let base = sh_base(i);
                    if rd_u32(bytes, base + 4) == Some(SHT_SYMTAB_SHNDX)
                        && rd_u32(bytes, base + 40) == Some(st_idx as u32)
                    {
                        let off = rd_u64(bytes, base + 24).ok_or("sh_offset")? as usize;
                        let sz = rd_u64(bytes, base + 32).ok_or("sh_size")? as usize;
                        found = bytes.get(off..off.saturating_add(sz));
                        break;
                    }
                }
                found
            }
            None => None,
        }
    } else {
        None
    };

    let sym_start = scratch.symbols.len();
    let mut strtab_span = ByteSpan::EMPTY;
    let mut strtab: &[u8] = &[];
    let mut str_abs_base = 0usize;
    if let Some(st_idx) = symtab_idx {
        let st_base = sh_base(st_idx);
        let st_off = rd_u64(bytes, st_base + 24).ok_or("sh_offset")? as usize;
        let st_size = rd_u64(bytes, st_base + 32).ok_or("sh_size")? as usize;
        let strtab_idx = rd_u32(bytes, st_base + 40).ok_or("sh_link")? as usize;
        let ent = (rd_u64(bytes, st_base + 56).ok_or("sh_entsize")? as usize).max(24);
        if strtab_idx >= shnum {
            return Err(err_obj_msg(
                archive_name,
                member_name,
                ": invalid symtab strtab link",
            ));
        }
        let str_base = sh_base(strtab_idx);
        let str_off = rd_u64(bytes, str_base + 24).ok_or("sh_offset")? as usize;
        let str_size = rd_u64(bytes, str_base + 32).ok_or("sh_size")? as usize;
        strtab = bytes
            .get(str_off..str_off.saturating_add(str_size))
            .ok_or_else(|| err_obj_msg(archive_name, member_name, ": truncated .strtab"))?;
        str_abs_base = obj_base_off as usize + str_off;
        strtab_span = ByteSpan::from_bounds(input_idx, str_abs_base, str_size)
            .ok_or("strtab span overflow")?;
        let sym_bytes = bytes
            .get(st_off..st_off.saturating_add(st_size))
            .ok_or_else(|| err_obj_msg(archive_name, member_name, ": truncated .symtab"))?;
        let count = st_size / ent;
        scratch.symbols.reserve(count);
        let mut push_sym = |i: usize,
                            st_name: u32,
                            bind: u8,
                            raw_shndx: u32,
                            value: u64,
                            size: u64|
         -> Result<(), String> {
            let shndx = if raw_shndx == SHN_XINDEX {
                symtab_shndx_data
                    .and_then(|d| rd_u32(d, i * 4))
                    .ok_or_else(|| {
                        err_obj_u64(
                            archive_name,
                            member_name,
                            ": missing SHT_SYMTAB_SHNDX entry ",
                            i as u64,
                        )
                    })?
            } else {
                raw_shndx
            };
            let (name_span, name_hash) = if bind == STB_LOCAL || st_name == 0 {
                (ByteSpan::EMPTY, 0)
            } else {
                let s_bytes = read_cstr_bytes(strtab, st_name as usize);
                if s_bytes.is_empty() {
                    (ByteSpan::EMPTY, 0)
                } else {
                    let span = ByteSpan::from_bounds(
                        input_idx,
                        str_abs_base + st_name as usize,
                        s_bytes.len(),
                    )
                    .ok_or("symbol name span overflow")?;
                    (span, hash_bytes(s_bytes))
                }
            };
            scratch.symbols.push(InputSym {
                name: name_span,
                name_hash,
                name_off: st_name,
                shndx,
                value,
                size,
                bind,
                sym_state: 0,
                resolved_va: 0,
                resolved_got_va: 0,
            });
            Ok(())
        };
        if ent == 24 {
            for (i, chunk) in sym_bytes.as_chunks::<24>().0.iter().enumerate() {
                let st_name = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let bind = chunk[4] >> 4;
                let raw_shndx = u16::from_le_bytes([chunk[6], chunk[7]]) as u32;
                let value = u64::from_le_bytes([
                    chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14],
                    chunk[15],
                ]);
                let size = u64::from_le_bytes([
                    chunk[16], chunk[17], chunk[18], chunk[19], chunk[20], chunk[21], chunk[22],
                    chunk[23],
                ]);
                push_sym(i, st_name, bind, raw_shndx, value, size)?;
            }
        } else {
            for i in 0..count {
                let off = i * ent;
                let st_name = rd_u32(sym_bytes, off).ok_or("st_name")?;
                let bind = sym_bytes[off + 4] >> 4;
                let raw_shndx = rd_u16(sym_bytes, off + 6).ok_or("st_shndx")? as u32;
                let value = rd_u64(sym_bytes, off + 8).ok_or("st_value")?;
                let size = rd_u64(sym_bytes, off + 16).ok_or("st_size")?;
                push_sym(i, st_name, bind, raw_shndx, value, size)?;
            }
        }
    }
    let sym_len = scratch.symbols.len() - sym_start;

    let sec_start = scratch.sections.len();
    scratch.sections.reserve(alloc_count);
    let shndx_start = scratch.shndx_to_dense.len();
    scratch
        .shndx_to_dense
        .resize(shndx_start + shnum, UNMAPPED_SEC);

    for i in 0..shnum {
        let base = sh_base(i);
        let flags = rd_u64(bytes, base + 8).ok_or("sh_flags")?;
        if (flags & SHF_ALLOC) == 0 {
            continue;
        }
        let name_off = rd_u32(bytes, base).ok_or("sh_name")? as usize;
        let sh_type = rd_u32(bytes, base + 4).ok_or("sh_type")?;
        let sec_name = read_cstr(shstr, name_off);
        let Some(kind) = classify_section(sec_name, sh_type, flags) else {
            continue;
        };
        let off = rd_u64(bytes, base + 24).ok_or("sh_offset")? as usize;
        let size = rd_u64(bytes, base + 32).ok_or("sh_size")? as usize;
        let align = rd_u64(bytes, base + 48).ok_or("sh_addralign")?.max(1);
        let data_span = if sh_type == SHT_NOBITS || size == 0 {
            if sh_type != SHT_NOBITS && off.checked_add(size).is_none_or(|e| e > bytes.len()) {
                return Err(err_obj_quoted(
                    archive_name,
                    member_name,
                    ": truncated section '",
                    sec_name,
                ));
            }
            ByteSpan::EMPTY
        } else {
            if off.checked_add(size).is_none_or(|e| e > bytes.len()) {
                return Err(err_obj_quoted(
                    archive_name,
                    member_name,
                    ": truncated section '",
                    sec_name,
                ));
            }
            ByteSpan::from_bounds(input_idx, obj_base_off as usize + off, size)
                .ok_or("section span overflow")?
        };
        let dense_idx = (scratch.sections.len() - sec_start) as u32;
        scratch.shndx_to_dense[shndx_start + i] = dense_idx;
        scratch.sections.push(InputSection {
            kind,
            discarded_comdat: false,
            live: false,
            placed: false,
            seg_idx: 0,
            rela_entsize: 24,
            align,
            size: size as u64,
            data: data_span,
            rela: ByteSpan::EMPTY,
            va: 0,
            file_off: 0,
        });
    }
    let sec_len = scratch.sections.len() - sec_start;

    let extra_start = scratch.extra_relas.len();
    if has_relas || has_groups {
        for i in 0..shnum {
            let base = sh_base(i);
            let sh_type = rd_u32(bytes, base + 4).unwrap_or(0);
            if sh_type == SHT_RELA {
                let target_idx = rd_u32(bytes, base + 44).ok_or("sh_info")? as usize;
                if target_idx >= shnum {
                    continue;
                }
                let dense = scratch.shndx_to_dense[shndx_start + target_idx];
                if dense == UNMAPPED_SEC {
                    continue;
                }
                let off = rd_u64(bytes, base + 24).ok_or("sh_offset")? as usize;
                let size = rd_u64(bytes, base + 32).ok_or("sh_size")? as usize;
                let ent = (rd_u64(bytes, base + 56).ok_or("sh_entsize")? as usize).max(24);
                if off.checked_add(size).is_none_or(|e| e > bytes.len()) {
                    return Err(err_obj_msg(
                        archive_name,
                        member_name,
                        ": truncated SHT_RELA",
                    ));
                }
                let rela_span = ByteSpan::from_bounds(input_idx, obj_base_off as usize + off, size)
                    .ok_or("rela span overflow")?;
                let ent_u16 =
                    u16::try_from(ent).map_err(|_| String::from("invalid SHT_RELA entsize"))?;
                let target = &mut scratch.sections[sec_start + dense as usize];
                if target.rela.is_empty() {
                    target.rela = rela_span;
                    target.rela_entsize = ent_u16;
                } else {
                    scratch.extra_relas.push((dense, rela_span, ent_u16));
                }
            } else if sh_type == SHT_GROUP {
                let off = rd_u64(bytes, base + 24).ok_or("sh_offset")? as usize;
                let size = rd_u64(bytes, base + 32).ok_or("sh_size")? as usize;
                if bytes.get(off..off.saturating_add(size)).is_none() {
                    return Err(err_obj_msg(
                        archive_name,
                        member_name,
                        ": truncated SHT_GROUP",
                    ));
                }
            }
        }
    }
    let extra_len = scratch.extra_relas.len() - extra_start;

    if has_groups {
        for i in 0..shnum {
            let base = sh_base(i);
            if rd_u32(bytes, base + 4) != Some(SHT_GROUP) {
                continue;
            }
            let off = rd_u64(bytes, base + 24).unwrap_or(0) as usize;
            let size = rd_u64(bytes, base + 32).unwrap_or(0) as usize;
            let info = rd_u32(bytes, base + 44).unwrap_or(0) as usize;
            let gbytes = &bytes[off..off + size];
            if gbytes.len() < 4 || (rd_u32(gbytes, 0).unwrap_or(0) & GRP_COMDAT) == 0 {
                continue;
            }
            if info >= sym_len {
                continue;
            }
            let sig_sym = scratch.symbols[sym_start + info];
            let (sig_span, sig_hash) = if sig_sym.bind == STB_LOCAL {
                let s_bytes = read_cstr_bytes(strtab, sig_sym.name_off as usize);
                if s_bytes.is_empty() {
                    continue;
                }
                let span = ByteSpan::from_bounds(
                    input_idx,
                    str_abs_base + sig_sym.name_off as usize,
                    s_bytes.len(),
                )
                .ok_or("comdat span overflow")?;
                (span, hash_bytes(s_bytes))
            } else {
                if sig_sym.name.is_empty() {
                    continue;
                }
                (sig_sym.name, sig_sym.name_hash)
            };
            if scratch
                .seen_comdat
                .insert_with_hash(inputs, sig_span, sig_hash, ())
                .is_some()
            {
                let mut pos = 4;
                while pos + 4 <= gbytes.len() {
                    if let Some(sec_id) = rd_u32(gbytes, pos)
                        && (sec_id as usize) < shnum
                    {
                        let dense = scratch.shndx_to_dense[shndx_start + sec_id as usize];
                        if dense != UNMAPPED_SEC {
                            scratch.sections[sec_start + dense as usize].discarded_comdat = true;
                        }
                    }
                    pos += 4;
                }
            }
        }
    }

    for i in 0..sym_len {
        let sym = scratch.symbols[sym_start + i];
        if sym.bind == STB_LOCAL || sym.shndx == SHN_UNDEF || sym.name.is_empty() {
            continue;
        }
        let weak = sym.bind == STB_WEAK;
        let new_def = if sym.shndx == SHN_ABS {
            GlobalDef::Abs {
                value: sym.value,
                weak,
            }
        } else if sym.shndx == SHN_COMMON {
            GlobalDef::Common {
                size: sym.size,
                align: sym.value.max(1),
                used: false,
                va: 0,
            }
        } else {
            if (sym.shndx as usize) >= shnum {
                continue;
            }
            let dense = scratch.shndx_to_dense[shndx_start + sym.shndx as usize];
            if dense == UNMAPPED_SEC
                || scratch.sections[sec_start + dense as usize].discarded_comdat
            {
                continue;
            }
            GlobalDef::Defined {
                obj: obj_idx as u32,
                dense_sec: dense,
                offset: sym.value,
                weak,
            }
        };

        let (slot_val, inserted) =
            scratch
                .globals
                .entry_or_insert_with_hash(inputs, sym.name, sym.name_hash, new_def);
        if !inserted {
            match (*slot_val, new_def) {
                (
                    GlobalDef::Defined { weak: false, .. },
                    GlobalDef::Defined { weak: false, .. },
                )
                | (GlobalDef::Abs { weak: false, .. }, GlobalDef::Abs { weak: false, .. })
                | (GlobalDef::Defined { weak: false, .. }, GlobalDef::Abs { weak: false, .. })
                | (GlobalDef::Abs { weak: false, .. }, GlobalDef::Defined { weak: false, .. }) => {
                    return Err(err_dup_symbol(
                        sym.name.as_str(inputs),
                        archive_name,
                        member_name,
                    ));
                }
                (GlobalDef::Defined { weak: false, .. }, _)
                | (GlobalDef::Abs { weak: false, .. }, _) => {}
                (
                    GlobalDef::Common {
                        size: s0,
                        align: a0,
                        used,
                        va,
                    },
                    GlobalDef::Common {
                        size: s1,
                        align: a1,
                        ..
                    },
                ) => {
                    *slot_val = GlobalDef::Common {
                        size: s0.max(s1),
                        align: a0.max(a1),
                        used,
                        va,
                    };
                }
                (_, GlobalDef::Defined { weak: false, .. })
                | (_, GlobalDef::Abs { weak: false, .. }) => {
                    *slot_val = new_def;
                }
                (GlobalDef::Common { .. }, GlobalDef::Defined { weak: true, .. })
                | (GlobalDef::Common { .. }, GlobalDef::Abs { weak: true, .. }) => {}
                _ => {}
            }
        }
    }

    scratch.objects.push(ObjectMeta {
        input_idx,
        archive_name_present: archive_name.is_some(),
        member_name: if archive_name.is_some() {
            ByteSpan::from_subslice(
                input_idx,
                inputs[input_idx as usize].bytes,
                member_name.as_bytes(),
            )
            .unwrap_or(ByteSpan::EMPTY)
        } else {
            ByteSpan::EMPTY
        },
        strtab: strtab_span,
        sec_start: sec_start as u32,
        sec_len: sec_len as u32,
        shndx_start: shndx_start as u32,
        shndx_len: shnum as u32,
        sym_start: sym_start as u32,
        sym_len: sym_len as u32,
        extra_start: extra_start as u32,
        extra_len: extra_len as u32,
    });
    Ok(())
}

#[cold]
#[inline(never)]
fn format_archive_error(archive_name: &str, err: ArchiveError) -> String {
    let mut s = String::with_capacity(archive_name.len() + 64);
    s.push_str(archive_name);
    s.push_str(": ");
    match err {
        ArchiveError::TooShort => s.push_str("archive shorter than 8-byte magic"),
        ArchiveError::BadMagic => s.push_str("invalid archive magic (expected !<arch>\\n)"),
        ArchiveError::UnsupportedThinArchive => {
            s.push_str("thin archives (!<thin>\\n) are unsupported");
        }
        ArchiveError::TruncatedHeader { offset } => {
            s.push_str("truncated 60-byte member header at offset ");
            crate::notices::push_u64_dec(&mut s, offset);
        }
        ArchiveError::BadHeaderTrailer { offset } => {
            s.push_str("malformed ar member header at ");
            crate::notices::push_u64_dec(&mut s, offset);
        }
        ArchiveError::InvalidHeaderField { offset, field } => {
            s.push_str("invalid header field '");
            s.push_str(field);
            s.push_str("' at offset ");
            crate::notices::push_u64_dec(&mut s, offset);
        }
        ArchiveError::MemberOutOfBounds { offset, size } => {
            s.push_str("member at offset ");
            crate::notices::push_u64_dec(&mut s, offset);
            s.push_str(" with size ");
            crate::notices::push_u64_dec(&mut s, size);
            s.push_str(" exceeds archive bounds");
        }
        ArchiveError::ArithmeticOverflow => {
            s.push_str("archive offset or size arithmetic overflow");
        }
        ArchiveError::MissingLongNameTable { offset } => {
            s.push_str("member at offset ");
            crate::notices::push_u64_dec(&mut s, offset);
            s.push_str(" references GNU // table before it appeared");
        }
        ArchiveError::InvalidLongNameOffset {
            offset,
            name_offset,
        } => {
            s.push_str("invalid GNU long name offset ");
            crate::notices::push_u64_dec(&mut s, name_offset as u64);
            s.push_str(" in member at offset ");
            crate::notices::push_u64_dec(&mut s, offset);
        }
        ArchiveError::InvalidBsdExtendedName { offset } => {
            s.push_str("invalid BSD #1/<len> extended name at offset ");
            crate::notices::push_u64_dec(&mut s, offset);
        }
        ArchiveError::InvalidUtf8Name { offset } => {
            s.push_str("non-UTF-8 name at offset ");
            crate::notices::push_u64_dec(&mut s, offset);
        }
        ArchiveError::DuplicateSymbolTable => {
            s.push_str("archive contains multiple symbol tables");
        }
        ArchiveError::DuplicateLongNameTable => {
            s.push_str("archive contains multiple GNU // long filename tables");
        }
        ArchiveError::MalformedSymbolTable(msg) => {
            s.push_str("malformed archive symbol table: ");
            s.push_str(msg);
        }
        ArchiveError::DanglingSymbolOffset {
            symbol_index,
            target_offset,
        } => {
            s.push_str("symbol #");
            crate::notices::push_u64_dec(&mut s, symbol_index as u64);
            s.push_str(" points to invalid member offset ");
            crate::notices::push_u64_dec(&mut s, target_offset);
        }
        ArchiveError::SymbolCountTooLarge(n) => {
            s.push_str("symbol count ");
            crate::notices::push_u64_dec(&mut s, n);
            s.push_str(" exceeds safety ceiling");
        }
        ArchiveError::MemberCountTooLarge(n) => {
            s.push_str("member count ");
            crate::notices::push_u64_dec(&mut s, n as u64);
            s.push_str(" exceeds safety ceiling");
        }
        ArchiveError::InvalidWriterInput(msg) => {
            s.push_str("invalid archive writer input: ");
            s.push_str(msg);
        }
    }
    s
}

fn insert_archive_symbol(
    inputs: &[LinkInput<'_>],
    sym_span: ByteSpan,
    sym_hash: u64,
    member_idx: u32,
    scratch: &mut LinkScratch,
) {
    if sym_span.is_empty() {
        return;
    }
    let (head, inserted) = scratch.archive_index.entry_or_insert_with_hash(
        inputs,
        sym_span,
        sym_hash,
        ArchiveHead {
            first: member_idx,
            extra_head: NO_CHAIN,
            extra_tail: NO_CHAIN,
        },
    );
    if inserted || head.first == member_idx {
        return;
    }
    if member_idx < head.first {
        let displaced = head.first;
        head.first = member_idx;
        let node_idx = scratch.archive_extra.len() as u32;
        let old_head = head.extra_head;
        scratch.archive_extra.push((displaced, old_head));
        head.extra_head = node_idx;
        if head.extra_tail == NO_CHAIN {
            head.extra_tail = node_idx;
        }
        return;
    }
    if head.extra_head == NO_CHAIN {
        let node_idx = scratch.archive_extra.len() as u32;
        scratch.archive_extra.push((member_idx, NO_CHAIN));
        head.extra_head = node_idx;
        head.extra_tail = node_idx;
        return;
    }
    let tail_idx = head.extra_tail as usize;
    let tail_member = scratch.archive_extra[tail_idx].0;
    if member_idx == tail_member {
        return;
    }
    if member_idx > tail_member {
        let node_idx = scratch.archive_extra.len() as u32;
        scratch.archive_extra.push((member_idx, NO_CHAIN));
        scratch.archive_extra[tail_idx].1 = node_idx;
        head.extra_tail = node_idx;
        return;
    }
    let mut prev = NO_CHAIN;
    let mut cur = head.extra_head;
    while cur != NO_CHAIN {
        let (m, next) = scratch.archive_extra[cur as usize];
        if m == member_idx {
            return;
        }
        if member_idx < m {
            let node_idx = scratch.archive_extra.len() as u32;
            scratch.archive_extra.push((member_idx, cur));
            if prev == NO_CHAIN {
                head.extra_head = node_idx;
            } else {
                scratch.archive_extra[prev as usize].1 = node_idx;
            }
            return;
        }
        prev = cur;
        cur = next;
    }
}

fn parse_archive_into(
    input_idx: u32,
    inputs: &[LinkInput<'_>],
    scratch: &mut LinkScratch,
) -> Result<(), String> {
    let archive_name = inputs[input_idx as usize].name;
    let bytes = inputs[input_idx as usize].bytes;
    let archive = Archive::parse(bytes).map_err(|err| format_archive_error(archive_name, err))?;
    let base_idx = scratch.archives.len();
    let use_embedded_symtab = archive.symbol_count() > 0;
    scratch.archives.reserve(archive.member_count());

    for member in archive.iter_members() {
        if member.kind != MemberKind::Elf64X86_64Object
            || member.data.len() < 64
            || rd_u16(member.data, 16) != Some(ET_REL)
        {
            continue;
        }
        let m_idx = scratch.archives.len() as u32;
        let obj_span = ByteSpan::from_subslice(input_idx, bytes, member.data).ok_or_else(|| {
            err_sym_quoted("", archive_name, ": archive member span out of bounds")
        })?;
        let member_name = ByteSpan::from_subslice(input_idx, bytes, member.name.as_bytes())
            .unwrap_or(ByteSpan::EMPTY);
        if !use_embedded_symtab {
            scan_elf_defined_globals_into(inputs, input_idx, obj_span, m_idx, scratch)?;
        }
        scratch.archives.push(ArchiveMember {
            input_idx,
            member_name,
            obj_span,
            header_offset: member.header_offset,
            loaded: false,
        });
    }

    if use_embedded_symtab {
        scratch
            .archive_index
            .ensure_capacity(archive.symbol_count());
        let mut last_lookup: Option<(u64, Option<u32>)> = None;
        for (sym_name, target_offset) in archive.iter_symbols() {
            if sym_name.is_empty() {
                continue;
            }
            let m_idx_opt = match last_lookup {
                Some((cached_off, cached_idx)) if cached_off == target_offset => cached_idx,
                _ => {
                    let resolved = scratch.archives[base_idx..]
                        .binary_search_by_key(&target_offset, |m| m.header_offset)
                        .ok()
                        .map(|rel| (base_idx + rel) as u32);
                    last_lookup = Some((target_offset, resolved));
                    resolved
                }
            };
            if let Some(m_idx) = m_idx_opt
                && let Some(span) = ByteSpan::from_subslice(input_idx, bytes, sym_name.as_bytes())
            {
                let h = hash_bytes(sym_name.as_bytes());
                insert_archive_symbol(inputs, span, h, m_idx, scratch);
            }
        }
    }

    Ok(())
}

fn scan_elf_defined_globals_into(
    inputs: &[LinkInput<'_>],
    input_idx: u32,
    obj_span: ByteSpan,
    member_idx: u32,
    scratch: &mut LinkScratch,
) -> Result<(), String> {
    let bytes = obj_span.bytes(inputs);
    if bytes.len() < 64
        || bytes[0..4] != ELF_MAGIC
        || bytes[4] != ELFCLASS64
        || bytes[5] != ELFDATA2LSB
    {
        return Ok(());
    }
    let e_shoff = rd_u64(bytes, 40).ok_or("shoff")? as usize;
    let e_shentsize = rd_u16(bytes, 58).ok_or("shentsize")? as usize;
    let raw_shnum = rd_u16(bytes, 60).ok_or("shnum")? as usize;
    if e_shentsize < 64 || e_shoff == 0 {
        return Ok(());
    }
    let shnum = if raw_shnum == 0 {
        rd_u64(bytes, e_shoff + 32).ok_or("shdr0")? as usize
    } else {
        raw_shnum
    };
    if e_shoff.saturating_add(shnum.saturating_mul(e_shentsize)) > bytes.len() {
        return Err(String::from("truncated archive member section headers"));
    }
    let mut symtab = None;
    for i in 0..shnum {
        let base = e_shoff + i * e_shentsize;
        if rd_u32(bytes, base + 4) == Some(SHT_SYMTAB) {
            let offset = rd_u64(bytes, base + 24).ok_or("symoff")? as usize;
            let size = rd_u64(bytes, base + 32).ok_or("symsize")? as usize;
            let link = rd_u32(bytes, base + 40).ok_or("symlink")? as usize;
            let entsize = (rd_u64(bytes, base + 56).ok_or("syment")? as usize).max(24);
            symtab = Some((offset, size, link, entsize));
            break;
        }
    }
    let Some((st_off, st_size, str_idx, entsize)) = symtab else {
        return Ok(());
    };
    if str_idx >= shnum {
        return Ok(());
    }
    let str_base = e_shoff + str_idx * e_shentsize;
    let str_off = rd_u64(bytes, str_base + 24).ok_or("stroff")? as usize;
    let str_size = rd_u64(bytes, str_base + 32).ok_or("strsize")? as usize;
    let Some(strtab) = bytes.get(str_off..str_off.saturating_add(str_size)) else {
        return Ok(());
    };
    let Some(st_bytes) = bytes.get(st_off..st_off.saturating_add(st_size)) else {
        return Ok(());
    };
    let str_abs = obj_span.off as usize + str_off;
    let mut record_global = |name_off: usize, bind: u8, shndx: u32| {
        if (bind != STB_GLOBAL && bind != STB_WEAK) || shndx == SHN_UNDEF {
            return;
        }
        let sym_bytes = read_cstr_bytes(strtab, name_off);
        if let Some(span) = ByteSpan::from_bounds(input_idx, str_abs + name_off, sym_bytes.len())
            && !span.is_empty()
        {
            let h = hash_bytes(sym_bytes);
            insert_archive_symbol(inputs, span, h, member_idx, scratch);
        }
    };
    if entsize == 24 {
        for chunk in st_bytes.as_chunks::<24>().0 {
            let bind = chunk[4] >> 4;
            let shndx = u16::from_le_bytes([chunk[6], chunk[7]]) as u32;
            let name_off = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
            record_global(name_off, bind, shndx);
        }
    } else {
        for i in 0..(st_size / entsize) {
            let off = i * entsize;
            let bind = st_bytes[off + 4] >> 4;
            let shndx = rd_u16(st_bytes, off + 6).unwrap_or(0) as u32;
            let name_off = rd_u32(st_bytes, off).unwrap_or(0) as usize;
            record_global(name_off, bind, shndx);
        }
    }
    Ok(())
}

#[inline]
fn is_linker_synthesized(name: &[u8]) -> bool {
    matches!(
        name,
        b"_GLOBAL_OFFSET_TABLE_"
            | b"__init_array_start"
            | b"__init_array_end"
            | b"__ehdr_start"
            | b"__bss_start"
            | b"__bss_end"
            | b"_edata"
            | b"_end"
            | b"__dso_handle"
    )
}

#[inline]
fn for_each_rela_in_slice(
    rbytes: &[u8],
    entsize: usize,
    mut f: impl FnMut(u64, usize, u32, i64) -> Result<(), String>,
) -> Result<(), String> {
    if entsize == 24 {
        for chunk in rbytes.as_chunks::<24>().0 {
            let r_offset = u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            let r_info = u64::from_le_bytes([
                chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14],
                chunk[15],
            ]);
            let r_addend = i64::from_le_bytes([
                chunk[16], chunk[17], chunk[18], chunk[19], chunk[20], chunk[21], chunk[22],
                chunk[23],
            ]);
            f(
                r_offset,
                (r_info >> 32) as usize,
                (r_info & 0xffff_ffff) as u32,
                r_addend,
            )?;
        }
        return Ok(());
    }
    let count = rbytes.len() / entsize;
    for i in 0..count {
        let off = i * entsize;
        let r_offset = rd_u64(rbytes, off).ok_or("r_offset")?;
        let r_info = rd_u64(rbytes, off + 8).ok_or("r_info")?;
        let r_addend = rd_i64(rbytes, off + 16).ok_or("r_addend")?;
        f(
            r_offset,
            (r_info >> 32) as usize,
            (r_info & 0xffff_ffff) as u32,
            r_addend,
        )?;
    }
    Ok(())
}

fn load_archive_for_symbol(
    sym_bytes: &[u8],
    sym_hash: u64,
    inputs: &[LinkInput<'_>],
    scratch: &mut LinkScratch,
    archive_members_loaded: &mut usize,
) -> Result<(), String> {
    let Some(&head) = scratch
        .archive_index
        .get_with_hash(inputs, sym_bytes, sym_hash)
    else {
        return Ok(());
    };
    let mut cur_member = Some(head.first);
    let mut next_extra = head.extra_head;
    while let Some(m_idx_u32) = cur_member {
        let m_idx = m_idx_u32 as usize;
        let member = scratch.archives[m_idx];
        if !member.loaded {
            scratch.archives[m_idx].loaded = true;
            let obj_idx = scratch.objects.len();
            let member_name = member.member_name.as_str(inputs);
            parse_and_register_object(
                ObjectSource {
                    obj_idx,
                    input_idx: member.input_idx,
                    obj_base_off: member.obj_span.off,
                    archive_name: Some(inputs[member.input_idx as usize].name),
                    member_name,
                    member_span: member.obj_span,
                },
                inputs,
                scratch,
            )?;
            *archive_members_loaded += 1;
            if scratch
                .globals
                .contains_with_hash(inputs, sym_bytes, sym_hash)
            {
                break;
            }
        }
        if next_extra == NO_CHAIN {
            cur_member = None;
        } else {
            let (m, nxt) = scratch.archive_extra[next_extra as usize];
            cur_member = Some(m);
            next_extra = nxt;
        }
    }
    Ok(())
}

// Validates emitted static ELF64 image headers and segments with zero heap allocations.
fn verify_emitted_elf_noalloc(
    elf: &[u8],
    segs: &[SegSpec],
    entry_va: u64,
    layout: LinkLayout,
) -> Result<(), String> {
    if elf.len() < 64 || elf[0..4] != ELF_MAGIC || elf[4] != ELFCLASS64 || elf[5] != ELFDATA2LSB {
        return Err(String::from("emitted ELF header invalid"));
    }
    let e_phnum = rd_u16(elf, 56).unwrap_or(0) as usize;
    if e_phnum == 0 || e_phnum != segs.len() || e_phnum > 16 {
        return Err(String::from("emitted program header count mismatch"));
    }
    if 64 + e_phnum * 56 > elf.len() {
        return Err(String::from("emitted program header table truncated"));
    }
    match layout {
        LinkLayout::Standalone => {
            let mut next = crate::worker::WORKER_IMAGE_START;
            let mut found_entry = false;
            for seg in segs {
                let executable = (seg.flags & PF_X) != 0;
                let writable = (seg.flags & PF_W) != 0;
                if writable && executable {
                    return Err(String::from("worker segment violates W^X"));
                }
                let end = seg
                    .vaddr
                    .checked_add(seg.memsz)
                    .ok_or("worker address overflow")?;
                if !seg.vaddr.is_multiple_of(crate::worker::WORKER_PAGE as u64)
                    || seg.vaddr < next
                    || end > crate::worker::WORKER_IMAGE_END
                {
                    return Err(String::from(
                        "overlapping, unaligned or out-of-range worker segment",
                    ));
                }
                if seg.filesz as u64 > seg.memsz
                    || seg
                        .file_off
                        .checked_add(seg.filesz)
                        .is_none_or(|e| e > elf.len())
                {
                    return Err(String::from("worker segment exceeds ELF image length"));
                }
                if executable && (seg.vaddr..seg.vaddr + seg.filesz as u64).contains(&entry_va) {
                    found_entry = true;
                }
                next = end.next_multiple_of(crate::worker::WORKER_PAGE as u64);
            }
            if !found_entry {
                return Err(String::from(
                    "worker entry must point into executable file bytes",
                ));
            }
        }
        LinkLayout::Kernel => {
            let mut min_va = u64::MAX;
            let mut max_va = 0u64;
            let mut entry_exec = false;
            for (i, seg) in segs.iter().enumerate() {
                if (seg.flags & PF_W) != 0 && (seg.flags & PF_X) != 0 {
                    return Err(String::from("kernel segment violates W^X"));
                }
                let end = seg
                    .vaddr
                    .checked_add(seg.memsz)
                    .ok_or("ELF segment virtual address overflow")?;
                if seg.filesz as u64 > seg.memsz
                    || seg
                        .file_off
                        .checked_add(seg.filesz)
                        .is_none_or(|e| e > elf.len())
                {
                    return Err(String::from("kernel segment extends past end of file"));
                }
                if seg.vaddr < cranos_boot_info::KERNEL_VIRT_BASE
                    || end > crate::kernel_guest::KERNEL_VIRT_LIMIT
                {
                    return Err(String::from(
                        "candidate kernel segment outside higher-half kernel range",
                    ));
                }
                if (seg.flags & PF_X) != 0 && (seg.vaddr..end).contains(&entry_va) {
                    entry_exec = true;
                }
                for other in &segs[i + 1..] {
                    let o_end = other.vaddr + other.memsz;
                    if seg.vaddr < o_end && other.vaddr < end {
                        return Err(String::from(
                            "overlapping PT_LOAD segments in candidate kernel ELF",
                        ));
                    }
                }
                min_va = min_va.min(seg.vaddr);
                max_va = max_va.max(end);
            }
            if !entry_exec {
                return Err(String::from(
                    "candidate kernel entry point is outside executable PT_LOAD segments",
                ));
            }
            let virt_base = min_va & !(PAGE_SIZE - 1);
            let virt_end = align_up(max_va, PAGE_SIZE).ok_or("kernel image alignment overflow")?;
            let image_size_u64 = virt_end - virt_base;
            if image_size_u64 == 0 || image_size_u64 > cranos_boot_info::slots::MAX_IMAGE as u64 {
                return Err(String::from(
                    "candidate kernel virtual span exceeds 128 MiB limit",
                ));
            }
            let kernel_end_gpa = crate::kernel_guest::KERNEL_PHYS_GPA
                .checked_add(image_size_u64)
                .ok_or("kernel physical end overflow")?;
            let usable_start_gpa = (kernel_end_gpa + HUGE_2MIB - 1) & !(HUGE_2MIB - 1);
            let required_bytes = usable_start_gpa
                .checked_add(crate::kernel_guest::MIN_USABLE_RAM_BYTES)
                .ok_or("guest RAM size overflow")?;
            let required_mib = usize::try_from(required_bytes.div_ceil(1 << 20))
                .map_err(|_| String::from("guest RAM MiB overflow"))?;
            let mem_mib = required_mib
                .max(crate::kernel_guest::MIN_GUEST_MEM_MIB)
                .next_multiple_of(2);
            if mem_mib > crate::kernel_guest::MAX_GUEST_MEM_MIB {
                return Err(String::from(
                    "candidate kernel exceeds disposable test guest RAM budget",
                ));
            }
        }
        LinkLayout::Sandbox => {
            let mut found_entry = false;
            for seg in segs {
                if (seg.flags & PF_W) != 0 && (seg.flags & PF_X) != 0 {
                    return Err(String::from("sandbox segment violates W^X"));
                }
                if (seg.flags & PF_X) != 0 && (seg.vaddr..seg.vaddr + seg.memsz).contains(&entry_va)
                {
                    found_entry = true;
                }
            }
            if !found_entry {
                return Err(String::from(
                    "sandbox entry point outside executable segments",
                ));
            }
        }
    }
    Ok(())
}

/// Links one or more ELF64 relocatable objects and `.rlib`/`.a` archives into a static W^X ELF64
/// image ready for CranOS Ring-3 execution.
pub fn link<'a>(inputs: &[LinkInput<'a>], config: &LinkConfig) -> Result<LinkOutput, String> {
    let default_limit = match config.layout {
        LinkLayout::Standalone => crate::worker::WORKER_IMAGE_LIMIT,
        LinkLayout::Kernel => cranos_boot_info::slots::MAX_IMAGE,
        LinkLayout::Sandbox => 128 * 1024,
    };
    link_within_budget(inputs, config, default_limit)
}

/// Links one or more ELF64 relocatable objects and `.rlib`/`.a` archives into a static W^X ELF64
/// image while enforcing `max_output_bytes` before allocating the final ELF buffer.
pub fn link_within_budget<'a>(
    inputs: &[LinkInput<'a>],
    config: &LinkConfig,
    max_output_bytes: usize,
) -> Result<LinkOutput, String> {
    let mut scratch = LinkScratch::new();
    let mut elf = Vec::new();
    let stats = link_into(inputs, config, max_output_bytes, &mut scratch, &mut elf)?;
    Ok(LinkOutput { elf, stats })
}

/// Links into a caller-owned reusable [`LinkScratch`] and `out_elf` buffer, performing zero heap
/// allocations in steady state when capacities are warmed up.
pub fn link_into<'a>(
    inputs: &[LinkInput<'a>],
    config: &LinkConfig,
    max_output_bytes: usize,
    scratch: &mut LinkScratch,
    out_elf: &mut Vec<u8>,
) -> Result<LinkStats, String> {
    if inputs.is_empty() {
        return Err(String::from("no linker inputs provided"));
    }

    scratch.reset_for_inputs(inputs);
    let mut archive_members_loaded = 0usize;
    let mut input_archive_bytes = 0usize;

    for (input_idx_usize, input) in inputs.iter().enumerate() {
        let input_idx =
            u32::try_from(input_idx_usize).map_err(|_| String::from("too many inputs"))?;
        if input.bytes.starts_with(ARCHIVE_MAGIC) || input.bytes.starts_with(THIN_ARCHIVE_MAGIC) {
            input_archive_bytes = input_archive_bytes.saturating_add(input.bytes.len());
            parse_archive_into(input_idx, inputs, scratch)?;
        } else {
            let obj_idx = scratch.objects.len();
            parse_and_register_object(
                ObjectSource {
                    obj_idx,
                    input_idx,
                    obj_base_off: 0,
                    archive_name: None,
                    member_name: input.name,
                    member_span: ByteSpan::EMPTY,
                },
                inputs,
                scratch,
            )?;
        }
    }

    let direct_obj_count = scratch.objects.len();

    let entry_bytes = config.entry.as_bytes();
    let entry_hash = hash_bytes(entry_bytes);
    if !scratch
        .globals
        .contains_with_hash(inputs, entry_bytes, entry_hash)
    {
        load_archive_for_symbol(
            entry_bytes,
            entry_hash,
            inputs,
            scratch,
            &mut archive_members_loaded,
        )?;
    }

    let entry_def = *scratch
        .globals
        .get_with_hash(inputs, entry_bytes, entry_hash)
        .ok_or_else(|| err_sym_quoted("entry symbol '", &config.entry, "' not defined"))?;

    let mut sections_kept = 0usize;
    let mut kind_counts = [0usize; 8];

    #[inline]
    fn enqueue_dense(
        o_idx: usize,
        d_idx: usize,
        scratch: &mut LinkScratch,
        kept: &mut usize,
        kind_counts: &mut [usize; 8],
    ) {
        if o_idx < scratch.objects.len() {
            let meta = scratch.objects[o_idx];
            if d_idx < meta.sec_len as usize {
                let sec = &mut scratch.sections[meta.sec_start as usize + d_idx];
                if !sec.discarded_comdat && !sec.live {
                    sec.live = true;
                    *kept += 1;
                    kind_counts[sec.kind as usize] += 1;
                    scratch.queue.push_back((o_idx as u32, d_idx as u32));
                }
            }
        }
    }

    if let GlobalDef::Defined { obj, dense_sec, .. } = entry_def {
        enqueue_dense(
            obj as usize,
            dense_sec as usize,
            scratch,
            &mut sections_kept,
            &mut kind_counts,
        );
    }
    for o_idx in 0..direct_obj_count {
        let meta = scratch.objects[o_idx];
        for d_idx in 0..meta.sec_len as usize {
            let kind = scratch.sections[meta.sec_start as usize + d_idx].kind;
            if !config.gc_sections || matches!(kind, SecKind::BootText | SecKind::InitArray) {
                enqueue_dense(o_idx, d_idx, scratch, &mut sections_kept, &mut kind_counts);
            }
        }
    }

    while let Some((o_idx_u32, d_idx_u32)) = scratch.queue.pop_front() {
        let o_idx = o_idx_u32 as usize;
        let d_idx = d_idx_u32 as usize;
        let obj_meta = scratch.objects[o_idx];
        let sec = scratch.sections[obj_meta.sec_start as usize + d_idx];
        let primary_rela = sec.rela;
        let primary_ent = sec.rela_entsize as usize;

        let process_rela_span = |rela_span: ByteSpan,
                                 entsize: usize,
                                 scratch: &mut LinkScratch,
                                 archive_members_loaded: &mut usize,
                                 sections_kept: &mut usize,
                                 kind_counts: &mut [usize; 8]|
         -> Result<(), String> {
            let rbytes = rela_span.bytes(inputs);
            for_each_rela_in_slice(rbytes, entsize, |_off, sym_idx, r_type, _addend| {
                if sym_idx >= obj_meta.sym_len as usize {
                    return Err(err_reloc_sym_idx_in_obj(&obj_meta, inputs, sym_idx));
                }
                let sym = scratch.symbols[obj_meta.sym_start as usize + sym_idx];
                if matches!(
                    r_type,
                    R_X86_64_GOTPCREL
                        | R_X86_64_GOTPCRELX
                        | R_X86_64_REX_GOTPCRELX
                        | R_X86_64_GOT32
                        | R_X86_64_GOT64
                        | R_X86_64_GOTPCREL64
                ) {
                    let (key, h) = if sym.bind == STB_LOCAL {
                        let k = GotKey::Local {
                            obj: o_idx,
                            sym: sym_idx,
                        };
                        (k, hash_got_key(k))
                    } else {
                        let h = if sym.name_hash != 0 {
                            sym.name_hash
                        } else {
                            hash_bytes(sym.name.bytes(inputs))
                        };
                        (
                            GotKey::Global {
                                span: sym.name,
                                hash: h,
                            },
                            h,
                        )
                    };
                    if scratch.got_map.insert_if_absent(inputs, key, h) {
                        scratch.got_keys.push(key);
                    }
                }
                if sym.bind == STB_LOCAL {
                    if sym.shndx != SHN_UNDEF
                        && sym.shndx != SHN_ABS
                        && sym.shndx != SHN_COMMON
                        && let Some(target_dense) =
                            obj_meta.dense_sec(&scratch.shndx_to_dense, sym.shndx as usize)
                    {
                        enqueue_dense(o_idx, target_dense, scratch, sections_kept, kind_counts);
                    }
                    return Ok(());
                }
                if sym.name.is_empty() {
                    return Ok(());
                }
                let sym_bytes = sym.name.bytes(inputs);
                if is_linker_synthesized(sym_bytes) {
                    return Ok(());
                }
                let mut def = scratch
                    .globals
                    .get_mut_with_hash(inputs, sym_bytes, sym.name_hash);
                if def.is_none() {
                    load_archive_for_symbol(
                        sym_bytes,
                        sym.name_hash,
                        inputs,
                        scratch,
                        archive_members_loaded,
                    )?;
                    def = scratch
                        .globals
                        .get_mut_with_hash(inputs, sym_bytes, sym.name_hash);
                }
                match def {
                    Some(GlobalDef::Defined { obj, dense_sec, .. }) => {
                        let target_o = *obj as usize;
                        let target_d = *dense_sec as usize;
                        enqueue_dense(target_o, target_d, scratch, sections_kept, kind_counts);
                    }
                    Some(GlobalDef::Common { used, .. }) => {
                        if !*used {
                            *used = true;
                            scratch.used_commons.push((sym.name, sym.name_hash));
                        }
                    }
                    Some(GlobalDef::Abs { .. }) => {}
                    None if sym.bind == STB_WEAK => {}
                    None => {
                        return Err(err_undef_sym_in_obj(
                            sym.name.as_str(inputs),
                            &obj_meta,
                            inputs,
                        ));
                    }
                }
                Ok(())
            })
        };

        if !primary_rela.is_empty() {
            process_rela_span(
                primary_rela,
                primary_ent,
                scratch,
                &mut archive_members_loaded,
                &mut sections_kept,
                &mut kind_counts,
            )?;
        }
        for e_idx in 0..obj_meta.extra_len as usize {
            let (target_d, rela_span, ent) =
                scratch.extra_relas[obj_meta.extra_start as usize + e_idx];
            if target_d == d_idx_u32 {
                process_rela_span(
                    rela_span,
                    ent as usize,
                    scratch,
                    &mut archive_members_loaded,
                    &mut sections_kept,
                    &mut kind_counts,
                )?;
            }
        }
    }

    let total_sections = scratch.sections.len();
    let sections_discarded = total_sections.saturating_sub(sections_kept);

    let mut starts = [0usize; 8];
    let mut bucket_total = 0usize;
    for (k, &cnt) in kind_counts.iter().enumerate() {
        starts[k] = bucket_total;
        bucket_total += cnt;
    }
    scratch.buckets_flat.clear();
    scratch.buckets_flat.resize(bucket_total, (0, 0));
    let mut cursors = starts;

    let obj_count = scratch.objects.len();
    for o_idx in 0..obj_count {
        let obj_meta = scratch.objects[o_idx];
        let sec_base = obj_meta.sec_start as usize;
        for d_idx in 0..obj_meta.sec_len as usize {
            let sec = scratch.sections[sec_base + d_idx];
            if !sec.live {
                continue;
            }
            let k = sec.kind as usize;
            scratch.buckets_flat[cursors[k]] = (o_idx as u32, d_idx as u32);
            cursors[k] += 1;
        }
    }

    scratch
        .got_keys
        .sort_unstable_by(|a, b| cmp_got_key(inputs, *a, *b));
    scratch
        .used_commons
        .sort_unstable_by(|(a, _), (b, _)| a.bytes(inputs).cmp(b.bytes(inputs)));

    fn place_meta(
        list: &[(u32, u32)],
        mut cur_va: u64,
        seg_idx: u8,
        objects: &[ObjectMeta],
        sections: &mut [InputSection],
    ) -> Result<u64, String> {
        for &(o_u32, d_u32) in list {
            let meta = objects[o_u32 as usize];
            let sec = &mut sections[meta.sec_start as usize + d_u32 as usize];
            let aligned = align_up(cur_va, sec.align).ok_or("section alignment overflow")?;
            sec.va = aligned;
            sec.placed = true;
            sec.seg_idx = seg_idx;
            cur_va = aligned + sec.data.len as u64;
        }
        Ok(cur_va)
    }

    let mut segs = [SegSpec {
        flags: 0,
        vaddr: 0,
        filesz: 0,
        memsz: 0,
        file_off: 0,
    }; 3];
    let mut phnum = 0usize;

    let code_bytes: usize;
    let mut rodata_bytes = 0usize;
    let mut data_bytes = 0usize;
    let mut bss_bytes = 0usize;
    let got_base_va: u64;
    let init_array_start: u64;
    let init_array_end: u64;
    let bss_start_va: u64;
    let edata_va: u64;
    let end_va: u64;
    let mut tls_base_va = 0u64;
    let mut tls_total_size = 0u64;
    let mut got_seg_idx: Option<usize> = None;

    let boot_text = &scratch.buckets_flat[starts[0]..starts[0] + kind_counts[0]];
    let text = &scratch.buckets_flat[starts[1]..starts[1] + kind_counts[1]];
    let rodata = &scratch.buckets_flat[starts[2]..starts[2] + kind_counts[2]];
    let init_array = &scratch.buckets_flat[starts[3]..starts[3] + kind_counts[3]];
    let data = &scratch.buckets_flat[starts[4]..starts[4] + kind_counts[4]];
    let bss = &scratch.buckets_flat[starts[5]..starts[5] + kind_counts[5]];
    let tdata = &scratch.buckets_flat[starts[6]..starts[6] + kind_counts[6]];
    let tbss = &scratch.buckets_flat[starts[7]..starts[7] + kind_counts[7]];

    match config.layout {
        LinkLayout::Sandbox => {
            let rx_seg_idx = phnum as u8;
            let cur = place_meta(
                boot_text,
                SANDBOX_CODE_VA,
                rx_seg_idx,
                &scratch.objects,
                &mut scratch.sections,
            )?;
            let text_end = place_meta(
                text,
                cur,
                rx_seg_idx,
                &scratch.objects,
                &mut scratch.sections,
            )?;
            code_bytes = (text_end - SANDBOX_CODE_VA) as usize;
            let rx_end = place_meta(
                rodata,
                text_end,
                rx_seg_idx,
                &scratch.objects,
                &mut scratch.sections,
            )?;
            rodata_bytes = (rx_end - text_end) as usize;
            if rx_end > SANDBOX_CODE_LIMIT {
                return Err(err_sandbox_limit(
                    "sandbox code segment (",
                    rx_end - SANDBOX_CODE_VA,
                ));
            }
            let rx_len = (rx_end - SANDBOX_CODE_VA) as usize;
            if rx_len > 0 {
                segs[phnum] = SegSpec {
                    flags: PF_R | PF_X,
                    vaddr: SANDBOX_CODE_VA,
                    filesz: rx_len,
                    memsz: rx_len as u64,
                    file_off: 0,
                };
                phnum += 1;
            }

            let has_rw = !scratch.got_keys.is_empty()
                || !init_array.is_empty()
                || !tdata.is_empty()
                || !data.is_empty()
                || !bss.is_empty()
                || !tbss.is_empty()
                || !scratch.used_commons.is_empty();
            if has_rw {
                let rw_seg_idx = phnum;
                got_seg_idx = Some(rw_seg_idx);
                got_base_va = SANDBOX_DATA_VA;
                let mut cur = SANDBOX_DATA_VA;
                for &key in &scratch.got_keys {
                    scratch.got_map.set_va(inputs, key, cur);
                    cur += 8;
                }
                let ia_start = align_up(cur, 8).ok_or("overflow")?;
                init_array_start = ia_start;
                init_array_end = place_meta(
                    init_array,
                    ia_start,
                    rw_seg_idx as u8,
                    &scratch.objects,
                    &mut scratch.sections,
                )?;
                let tls_start = align_up(init_array_end, 8).ok_or("overflow")?;
                tls_base_va = tls_start;
                let tdata_end = place_meta(
                    tdata,
                    tls_start,
                    rw_seg_idx as u8,
                    &scratch.objects,
                    &mut scratch.sections,
                )?;
                let data_end = place_meta(
                    data,
                    tdata_end,
                    rw_seg_idx as u8,
                    &scratch.objects,
                    &mut scratch.sections,
                )?;
                edata_va = data_end;
                data_bytes = (edata_va - SANDBOX_DATA_VA) as usize;
                bss_start_va = edata_va;
                let mut bss_cur = edata_va;
                for &(o_u32, d_u32) in tbss {
                    let meta = scratch.objects[o_u32 as usize];
                    let sec = &mut scratch.sections[meta.sec_start as usize + d_u32 as usize];
                    bss_cur = align_up(bss_cur, sec.align).ok_or("tbss overflow")?;
                    sec.va = bss_cur;
                    sec.placed = true;
                    sec.seg_idx = rw_seg_idx as u8;
                    bss_cur = bss_cur.checked_add(sec.size).ok_or("tbss overflow")?;
                }
                if !tdata.is_empty() || !tbss.is_empty() {
                    let tls_end = if tbss.is_empty() { tdata_end } else { bss_cur };
                    tls_total_size =
                        align_up(tls_end.saturating_sub(tls_base_va), 8).ok_or("tls overflow")?;
                }
                for &(o_u32, d_u32) in bss {
                    let meta = scratch.objects[o_u32 as usize];
                    let sec = &mut scratch.sections[meta.sec_start as usize + d_u32 as usize];
                    bss_cur = align_up(bss_cur, sec.align).ok_or("bss overflow")?;
                    sec.va = bss_cur;
                    sec.placed = true;
                    sec.seg_idx = rw_seg_idx as u8;
                    bss_cur = bss_cur.checked_add(sec.size).ok_or("bss overflow")?;
                }
                for &(span, sym_hash) in &scratch.used_commons {
                    let name = span.bytes(inputs);
                    if let Some(GlobalDef::Common {
                        size, align, va, ..
                    }) = scratch.globals.get_mut_with_hash(inputs, name, sym_hash)
                    {
                        bss_cur = align_up(bss_cur, *align).ok_or("common overflow")?;
                        *va = bss_cur;
                        bss_cur = bss_cur.checked_add(*size).ok_or("common overflow")?;
                    }
                }
                if bss_cur > SANDBOX_DATA_LIMIT {
                    return Err(err_sandbox_limit(
                        "sandbox data segment (",
                        bss_cur - SANDBOX_DATA_VA,
                    ));
                }
                bss_bytes = (bss_cur - edata_va) as usize;
                end_va = bss_cur;
                segs[phnum] = SegSpec {
                    flags: PF_R | PF_W,
                    vaddr: SANDBOX_DATA_VA,
                    filesz: data_bytes,
                    memsz: bss_cur - SANDBOX_DATA_VA,
                    file_off: 0,
                };
                phnum += 1;
            } else {
                end_va = rx_end;
                edata_va = rx_end;
                bss_start_va = rx_end;
                got_base_va = rx_end;
                init_array_start = rx_end;
                init_array_end = rx_end;
            }
        }
        LinkLayout::Standalone | LinkLayout::Kernel => {
            let (code_base, image_limit, label) = match config.layout {
                LinkLayout::Standalone => (STANDALONE_CODE_VA, STANDALONE_IMAGE_END, "standalone"),
                LinkLayout::Kernel => (KERNEL_CODE_VA, KERNEL_IMAGE_END, "kernel"),
                LinkLayout::Sandbox => unreachable!(),
            };
            let rx_seg_idx = phnum as u8;
            let cur = place_meta(
                boot_text,
                code_base,
                rx_seg_idx,
                &scratch.objects,
                &mut scratch.sections,
            )?;
            let rx_end = place_meta(
                text,
                cur,
                rx_seg_idx,
                &scratch.objects,
                &mut scratch.sections,
            )?;
            code_bytes = (rx_end - code_base) as usize;
            if code_bytes == 0 {
                return Err(String::from("linked executable has no executable code"));
            }
            if rx_end > image_limit {
                return Err(err_seg_limit(
                    label,
                    " code segment end ",
                    rx_end,
                    image_limit,
                ));
            }
            segs[phnum] = SegSpec {
                flags: PF_R | PF_X,
                vaddr: code_base,
                filesz: code_bytes,
                memsz: code_bytes as u64,
                file_off: 0,
            };
            phnum += 1;

            let mut next_va = align_up(rx_end, PAGE_SIZE).ok_or("page overflow")?;

            if !rodata.is_empty() {
                let ro_seg_idx = phnum as u8;
                let ro_end = place_meta(
                    rodata,
                    next_va,
                    ro_seg_idx,
                    &scratch.objects,
                    &mut scratch.sections,
                )?;
                rodata_bytes = (ro_end - next_va) as usize;
                if ro_end > image_limit {
                    return Err(err_seg_limit(
                        label,
                        " rodata segment end ",
                        ro_end,
                        image_limit,
                    ));
                }
                segs[phnum] = SegSpec {
                    flags: PF_R,
                    vaddr: next_va,
                    filesz: rodata_bytes,
                    memsz: rodata_bytes as u64,
                    file_off: 0,
                };
                phnum += 1;
                next_va = align_up(ro_end, PAGE_SIZE).ok_or("page overflow")?;
            }

            let has_rw = !scratch.got_keys.is_empty()
                || !init_array.is_empty()
                || !tdata.is_empty()
                || !data.is_empty()
                || !bss.is_empty()
                || !tbss.is_empty()
                || !scratch.used_commons.is_empty();
            if has_rw {
                let rw_base = next_va;
                let rw_seg_idx = phnum;
                got_seg_idx = Some(rw_seg_idx);
                got_base_va = rw_base;
                let mut cur = rw_base;
                for &key in &scratch.got_keys {
                    scratch.got_map.set_va(inputs, key, cur);
                    cur += 8;
                }
                let ia_start = align_up(cur, 8).ok_or("overflow")?;
                init_array_start = ia_start;
                init_array_end = place_meta(
                    init_array,
                    ia_start,
                    rw_seg_idx as u8,
                    &scratch.objects,
                    &mut scratch.sections,
                )?;
                let tls_start = align_up(init_array_end, 8).ok_or("overflow")?;
                tls_base_va = tls_start;
                let tdata_end = place_meta(
                    tdata,
                    tls_start,
                    rw_seg_idx as u8,
                    &scratch.objects,
                    &mut scratch.sections,
                )?;
                let data_end = place_meta(
                    data,
                    tdata_end,
                    rw_seg_idx as u8,
                    &scratch.objects,
                    &mut scratch.sections,
                )?;
                edata_va = data_end;
                data_bytes = (edata_va - rw_base) as usize;
                bss_start_va = edata_va;
                let mut bss_cur = edata_va;
                for &(o_u32, d_u32) in tbss {
                    let meta = scratch.objects[o_u32 as usize];
                    let sec = &mut scratch.sections[meta.sec_start as usize + d_u32 as usize];
                    bss_cur = align_up(bss_cur, sec.align).ok_or("tbss overflow")?;
                    sec.va = bss_cur;
                    sec.placed = true;
                    sec.seg_idx = rw_seg_idx as u8;
                    bss_cur = bss_cur.checked_add(sec.size).ok_or("tbss overflow")?;
                }
                if !tdata.is_empty() || !tbss.is_empty() {
                    let tls_end = if tbss.is_empty() { tdata_end } else { bss_cur };
                    tls_total_size =
                        align_up(tls_end.saturating_sub(tls_base_va), 8).ok_or("tls overflow")?;
                }
                for &(o_u32, d_u32) in bss {
                    let meta = scratch.objects[o_u32 as usize];
                    let sec = &mut scratch.sections[meta.sec_start as usize + d_u32 as usize];
                    bss_cur = align_up(bss_cur, sec.align).ok_or("bss overflow")?;
                    sec.va = bss_cur;
                    sec.placed = true;
                    sec.seg_idx = rw_seg_idx as u8;
                    bss_cur = bss_cur.checked_add(sec.size).ok_or("bss overflow")?;
                }
                for &(span, sym_hash) in &scratch.used_commons {
                    let name = span.bytes(inputs);
                    if let Some(GlobalDef::Common {
                        size, align, va, ..
                    }) = scratch.globals.get_mut_with_hash(inputs, name, sym_hash)
                    {
                        bss_cur = align_up(bss_cur, *align).ok_or("common overflow")?;
                        *va = bss_cur;
                        bss_cur = bss_cur.checked_add(*size).ok_or("common overflow")?;
                    }
                }
                if bss_cur > image_limit {
                    return Err(err_seg_limit(label, " image end ", bss_cur, image_limit));
                }
                bss_bytes = (bss_cur - edata_va) as usize;
                end_va = bss_cur;
                segs[phnum] = SegSpec {
                    flags: PF_R | PF_W,
                    vaddr: rw_base,
                    filesz: data_bytes,
                    memsz: bss_cur - rw_base,
                    file_off: 0,
                };
                phnum += 1;
            } else {
                end_va = next_va;
                edata_va = next_va;
                bss_start_va = next_va;
                got_base_va = next_va;
                init_array_start = next_va;
                init_array_end = next_va;
            }
        }
    }

    let mut cur_file_off = PAGE_SIZE as usize;
    for seg in &mut segs[..phnum] {
        let va_rem = (seg.vaddr % PAGE_SIZE) as usize;
        let cur_rem = cur_file_off % (PAGE_SIZE as usize);
        let delta = (va_rem + PAGE_SIZE as usize - cur_rem) % (PAGE_SIZE as usize);
        cur_file_off += delta;
        seg.file_off = cur_file_off;
        cur_file_off = align_up((cur_file_off + seg.filesz) as u64, PAGE_SIZE)
            .ok_or("file offset overflow")? as usize;
    }

    let total_file_len = if phnum > 0 {
        let last = segs[phnum - 1];
        last.file_off + last.filesz
    } else {
        PAGE_SIZE as usize
    };
    let layout_limit = match config.layout {
        LinkLayout::Standalone => crate::worker::WORKER_IMAGE_LIMIT,
        LinkLayout::Kernel => cranos_boot_info::slots::MAX_IMAGE,
        LinkLayout::Sandbox => 128 * 1024,
    };
    let effective_limit = max_output_bytes.min(layout_limit);
    if total_file_len > effective_limit {
        let mut s = String::with_capacity(80);
        s.push_str("linked ELF (");
        crate::notices::push_u64_dec(&mut s, total_file_len as u64);
        s.push_str(" bytes) exceeds output budget (");
        crate::notices::push_u64_dec(&mut s, effective_limit as u64);
        s.push_str(" bytes)");
        return Err(s);
    }

    out_elf.clear();
    out_elf.resize(total_file_len, 0);

    for kind in [0usize, 1, 2, 3, 4, 6] {
        let range = starts[kind]..starts[kind] + kind_counts[kind];
        for b_idx in range {
            let (o_u32, d_u32) = scratch.buckets_flat[b_idx];
            let meta = scratch.objects[o_u32 as usize];
            let sec = &mut scratch.sections[meta.sec_start as usize + d_u32 as usize];
            if !sec.placed {
                continue;
            }
            let seg = segs[sec.seg_idx as usize];
            let file_off = seg.file_off + (sec.va - seg.vaddr) as usize;
            sec.file_off = file_off;
            if !sec.data.is_empty() {
                let src = sec.data.bytes(inputs);
                out_elf[file_off..file_off + src.len()].copy_from_slice(src);
            }
        }
    }

    let ehdr_va = if phnum > 0 { segs[0].vaddr } else { 0 };
    let resolve_global = |name_bytes: &[u8],
                          name_hash: u64,
                          allow_undef_weak: bool,
                          scratch: &LinkScratch|
     -> Result<u64, String> {
        if name_bytes.first() == Some(&b'_') {
            match name_bytes {
                b"_GLOBAL_OFFSET_TABLE_" => return Ok(got_base_va),
                b"__init_array_start" => return Ok(init_array_start),
                b"__init_array_end" => return Ok(init_array_end),
                b"__ehdr_start" => return Ok(ehdr_va),
                b"__bss_start" => return Ok(bss_start_va),
                b"__bss_end" => return Ok(end_va),
                b"_edata" => return Ok(edata_va),
                b"_end" => return Ok(end_va),
                b"__dso_handle" => return Ok(0),
                _ => {}
            }
        }
        let h = if name_hash != 0 {
            name_hash
        } else {
            hash_bytes(name_bytes)
        };
        match scratch.globals.get_with_hash(inputs, name_bytes, h) {
            Some(GlobalDef::Defined {
                obj,
                dense_sec,
                offset,
                ..
            }) => {
                let meta = scratch.objects[*obj as usize];
                let sec = &scratch.sections[meta.sec_start as usize + *dense_sec as usize];
                if !sec.placed {
                    return Err(err_sym_quoted(
                        "symbol '",
                        core::str::from_utf8(name_bytes).unwrap_or(""),
                        "' lives in unplaced section",
                    ));
                }
                Ok(sec.va.wrapping_add(*offset))
            }
            Some(GlobalDef::Abs { value, .. }) => Ok(*value),
            Some(GlobalDef::Common { used, va, .. }) => {
                if !*used {
                    return Err(err_sym_quoted(
                        "common symbol '",
                        core::str::from_utf8(name_bytes).unwrap_or(""),
                        "' was not placed",
                    ));
                }
                Ok(*va)
            }
            None if allow_undef_weak => Ok(0),
            None => Err(err_sym_quoted(
                "undefined symbol '",
                core::str::from_utf8(name_bytes).unwrap_or(""),
                "'",
            )),
        }
    };

    let resolve_sym_uncached =
        |o_idx: usize, sym_idx: usize, scratch: &LinkScratch| -> Result<u64, String> {
            let meta = scratch.objects[o_idx];
            if sym_idx >= meta.sym_len as usize {
                return Err(err_invalid_sym_idx(sym_idx));
            }
            let sym = scratch.symbols[meta.sym_start as usize + sym_idx];
            if sym.bind == STB_LOCAL {
                match sym.shndx {
                    SHN_UNDEF => Ok(0),
                    SHN_ABS => Ok(sym.value),
                    shndx => {
                        let sec = meta
                            .dense_sec(&scratch.shndx_to_dense, shndx as usize)
                            .map(|d| &scratch.sections[meta.sec_start as usize + d])
                            .filter(|s| s.placed)
                            .ok_or_else(|| err_local_sym_unplaced(&meta, inputs, &sym, shndx))?;
                        Ok(sec.va.wrapping_add(sym.value))
                    }
                }
            } else {
                resolve_global(
                    sym.name.bytes(inputs),
                    sym.name_hash,
                    sym.bind == STB_WEAK,
                    scratch,
                )
            }
        };

    if let Some(rw_idx) = got_seg_idx {
        let rw_seg = segs[rw_idx];
        for &key in &scratch.got_keys {
            let slot_va = scratch
                .got_map
                .get_with_hash(inputs, key, hash_got_key(key))
                .ok_or("missing GOT slot")?;
            let target_va = match key {
                GotKey::Global { span, hash } => {
                    resolve_global(span.bytes(inputs), hash, true, scratch)?
                }
                GotKey::Local { obj, sym } => resolve_sym_uncached(obj, sym, scratch)?,
            };
            let off = rw_seg.file_off + (slot_va - rw_seg.vaddr) as usize;
            out_elf[off..off + 8].copy_from_slice(&target_va.to_le_bytes());
        }
    }

    for kind in [0usize, 1, 2, 3, 4, 6] {
        let range = starts[kind]..starts[kind] + kind_counts[kind];
        for b_idx in range {
            let (o_u32, d_u32) = scratch.buckets_flat[b_idx];
            let o_idx = o_u32 as usize;
            let d_idx = d_u32 as usize;
            let obj_meta = scratch.objects[o_idx];
            let has_extra = obj_meta.extra_len > 0;
            let sec = scratch.sections[obj_meta.sec_start as usize + d_idx];
            if !sec.placed {
                continue;
            }
            if sec.rela.is_empty() && !has_extra {
                continue;
            }
            let seg = segs[sec.seg_idx as usize];
            let seg_va_end = seg.vaddr + seg.filesz as u64;
            let sec_va = sec.va;
            let sec_file_off = sec.file_off;

            let apply_span = |rela_span: ByteSpan,
                              entsize: usize,
                              scratch: &mut LinkScratch,
                              out_elf: &mut [u8]|
             -> Result<(), String> {
                let rbytes = rela_span.bytes(inputs);
                for_each_rela_in_slice(rbytes, entsize, |r_offset, sym_idx, r_type, addend| {
                    if r_type == R_X86_64_NONE {
                        return Ok(());
                    }
                    let p_va = sec_va
                        .checked_add(r_offset)
                        .ok_or("reloc offset overflow")?;
                    if sym_idx >= obj_meta.sym_len as usize {
                        return Err(err_invalid_sym_idx(sym_idx));
                    }
                    let abs_sym = obj_meta.sym_start as usize + sym_idx;
                    let mut sym = scratch.symbols[abs_sym];
                    let s_va = if sym.sym_state != 0 {
                        sym.resolved_va
                    } else {
                        let va = resolve_sym_uncached(o_idx, sym_idx, scratch)?;
                        sym.resolved_va = va;
                        sym.sym_state = 1;
                        scratch.symbols[abs_sym].resolved_va = va;
                        scratch.symbols[abs_sym].sym_state = 1;
                        va
                    };
                    let a = addend as i128;
                    let s = s_va as i128;
                    let p = p_va as i128;

                    let patch_in_place = |out: &mut [u8], data: &[u8]| -> Result<(), String> {
                        if p_va >= seg.vaddr
                            && p_va
                                .checked_add(data.len() as u64)
                                .is_some_and(|e| e <= seg_va_end)
                        {
                            let off = sec_file_off + r_offset as usize;
                            out[off..off + data.len()].copy_from_slice(data);
                            Ok(())
                        } else {
                            let mut err = String::with_capacity(64);
                            err.push_str("relocation target ");
                            push_hex_u64_prefixed(&mut err, p_va);
                            err.push_str(" outside file-backed segments");
                            Err(err)
                        }
                    };

                    let mut got_lookup = || -> Result<i128, String> {
                        if scratch.symbols[abs_sym].sym_state == 2 {
                            return Ok(scratch.symbols[abs_sym].resolved_got_va as i128);
                        }
                        let (key, h) = if sym.bind == STB_LOCAL {
                            let k = GotKey::Local {
                                obj: o_idx,
                                sym: sym_idx,
                            };
                            (k, hash_got_key(k))
                        } else {
                            let h = if sym.name_hash != 0 {
                                sym.name_hash
                            } else {
                                hash_bytes(sym.name.bytes(inputs))
                            };
                            (
                                GotKey::Global {
                                    span: sym.name,
                                    hash: h,
                                },
                                h,
                            )
                        };
                        let g_va =
                            scratch
                                .got_map
                                .get_with_hash(inputs, key, h)
                                .ok_or_else(|| {
                                    err_sym_quoted(
                                        "missing GOT slot for '",
                                        obj_meta.sym_display_name(inputs, &sym),
                                        "'",
                                    )
                                })?;
                        scratch.symbols[abs_sym].resolved_got_va = g_va;
                        scratch.symbols[abs_sym].sym_state = 2;
                        Ok(g_va as i128)
                    };

                    match r_type {
                        R_X86_64_64 => {
                            let v = s_va.wrapping_add(addend as u64);
                            patch_in_place(out_elf, &v.to_le_bytes())?;
                        }
                        R_X86_64_PC32 | R_X86_64_PLT32 => {
                            let d = s + a - p;
                            let v = i32::try_from(d).map_err(|_| {
                                err_reloc_overflow_hex(
                                    "PC32/PLT32 relocation overflow for '",
                                    obj_meta.sym_display_name(inputs, &sym),
                                    "' (delta=",
                                    d,
                                )
                            })?;
                            patch_in_place(out_elf, &v.to_le_bytes())?;
                        }
                        R_X86_64_GOTPCREL | R_X86_64_GOTPCRELX | R_X86_64_REX_GOTPCRELX => {
                            let g = got_lookup()?;
                            let d = g + a - p;
                            let v = i32::try_from(d).map_err(|_| {
                                err_reloc_overflow_hex(
                                    "GOTPCREL relocation overflow for '",
                                    obj_meta.sym_display_name(inputs, &sym),
                                    "' (delta=",
                                    d,
                                )
                            })?;
                            patch_in_place(out_elf, &v.to_le_bytes())?;
                        }
                        R_X86_64_GOT32 => {
                            let g = got_lookup()? - got_base_va as i128 + a;
                            let v = i32::try_from(g).map_err(|_| {
                                err_sym_quoted(
                                    "GOT32 relocation overflow for '",
                                    obj_meta.sym_display_name(inputs, &sym),
                                    "'",
                                )
                            })?;
                            patch_in_place(out_elf, &v.to_le_bytes())?;
                        }
                        R_X86_64_32 => {
                            let v = u32::try_from(s + a).map_err(|_| {
                                err_reloc_overflow_hex(
                                    "R_X86_64_32 overflow for '",
                                    obj_meta.sym_display_name(inputs, &sym),
                                    "' (val=",
                                    s + a,
                                )
                            })?;
                            patch_in_place(out_elf, &v.to_le_bytes())?;
                        }
                        R_X86_64_32S => {
                            let val = (s_va as i64 as i128) + a;
                            let v = i32::try_from(val).map_err(|_| {
                                err_reloc_overflow_hex(
                                    "R_X86_64_32S overflow for '",
                                    obj_meta.sym_display_name(inputs, &sym),
                                    "' (val=",
                                    val,
                                )
                            })?;
                            patch_in_place(out_elf, &v.to_le_bytes())?;
                        }
                        R_X86_64_16 => {
                            let v = u16::try_from(s + a).map_err(|_| {
                                err_sym_quoted(
                                    "R_X86_64_16 overflow for '",
                                    obj_meta.sym_display_name(inputs, &sym),
                                    "'",
                                )
                            })?;
                            patch_in_place(out_elf, &v.to_le_bytes())?;
                        }
                        R_X86_64_PC16 => {
                            let v = i16::try_from(s + a - p).map_err(|_| {
                                err_sym_quoted(
                                    "R_X86_64_PC16 overflow for '",
                                    obj_meta.sym_display_name(inputs, &sym),
                                    "'",
                                )
                            })?;
                            patch_in_place(out_elf, &v.to_le_bytes())?;
                        }
                        R_X86_64_8 => {
                            let v = u8::try_from(s + a).map_err(|_| {
                                err_sym_quoted(
                                    "R_X86_64_8 overflow for '",
                                    obj_meta.sym_display_name(inputs, &sym),
                                    "'",
                                )
                            })?;
                            patch_in_place(out_elf, &[v])?;
                        }
                        R_X86_64_PC8 => {
                            let v = i8::try_from(s + a - p).map_err(|_| {
                                err_sym_quoted(
                                    "R_X86_64_PC8 overflow for '",
                                    obj_meta.sym_display_name(inputs, &sym),
                                    "'",
                                )
                            })?;
                            patch_in_place(out_elf, &[v as u8])?;
                        }
                        R_X86_64_PC64 => {
                            let v = s_va.wrapping_add(addend as u64).wrapping_sub(p_va);
                            patch_in_place(out_elf, &v.to_le_bytes())?;
                        }
                        R_X86_64_GOTOFF64 | R_X86_64_PLTOFF64 => {
                            let v = s_va.wrapping_add(addend as u64).wrapping_sub(got_base_va);
                            patch_in_place(out_elf, &v.to_le_bytes())?;
                        }
                        R_X86_64_GOTPC32 => {
                            let d = got_base_va as i128 + a - p;
                            let v =
                                i32::try_from(d).map_err(|_| String::from("GOTPC32 overflow"))?;
                            patch_in_place(out_elf, &v.to_le_bytes())?;
                        }
                        R_X86_64_GOTPC64 => {
                            let v = got_base_va.wrapping_add(addend as u64).wrapping_sub(p_va);
                            patch_in_place(out_elf, &v.to_le_bytes())?;
                        }
                        R_X86_64_GOT64 => {
                            let g = got_lookup()? - got_base_va as i128 + a;
                            let v = g as i64;
                            patch_in_place(out_elf, &v.to_le_bytes())?;
                        }
                        R_X86_64_GOTPCREL64 => {
                            let g = got_lookup()?;
                            let v = (g + a - p) as i64;
                            patch_in_place(out_elf, &v.to_le_bytes())?;
                        }
                        R_X86_64_TPOFF32 => {
                            let tpoff = (s - tls_base_va as i128) - tls_total_size as i128 + a;
                            let v = i32::try_from(tpoff).map_err(|_| {
                                err_sym_quoted(
                                    "TPOFF32 overflow for '",
                                    obj_meta.sym_display_name(inputs, &sym),
                                    "'",
                                )
                            })?;
                            patch_in_place(out_elf, &v.to_le_bytes())?;
                        }
                        other => {
                            return Err(err_unsupported_reloc(other, &obj_meta, inputs, &sym));
                        }
                    }
                    Ok(())
                })
            };

            if !sec.rela.is_empty() {
                apply_span(sec.rela, sec.rela_entsize as usize, scratch, out_elf)?;
            }
            if has_extra {
                for e_idx in 0..obj_meta.extra_len as usize {
                    let (target_d, rela_span, ent) =
                        scratch.extra_relas[obj_meta.extra_start as usize + e_idx];
                    if target_d == d_idx as u32 {
                        apply_span(rela_span, ent as usize, scratch, out_elf)?;
                    }
                }
            }
        }
    }

    let entry_va = resolve_global(entry_bytes, entry_hash, false, scratch)?;

    out_elf[0..4].copy_from_slice(&ELF_MAGIC);
    out_elf[4] = ELFCLASS64;
    out_elf[5] = ELFDATA2LSB;
    out_elf[6] = EV_CURRENT;
    out_elf[16..18].copy_from_slice(&ET_EXEC.to_le_bytes());
    out_elf[18..20].copy_from_slice(&EM_X86_64.to_le_bytes());
    out_elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    out_elf[24..32].copy_from_slice(&entry_va.to_le_bytes());
    out_elf[32..40].copy_from_slice(&64u64.to_le_bytes());
    out_elf[52..54].copy_from_slice(&64u16.to_le_bytes());
    out_elf[54..56].copy_from_slice(&56u16.to_le_bytes());
    out_elf[56..58].copy_from_slice(&(phnum as u16).to_le_bytes());

    for (i, seg) in segs[..phnum].iter().enumerate() {
        let ph = 64 + i * 56;
        out_elf[ph..ph + 4].copy_from_slice(&PT_LOAD.to_le_bytes());
        out_elf[ph + 4..ph + 8].copy_from_slice(&seg.flags.to_le_bytes());
        out_elf[ph + 8..ph + 16].copy_from_slice(&(seg.file_off as u64).to_le_bytes());
        out_elf[ph + 16..ph + 24].copy_from_slice(&seg.vaddr.to_le_bytes());
        out_elf[ph + 24..ph + 32].copy_from_slice(&seg.vaddr.to_le_bytes());
        out_elf[ph + 32..ph + 40].copy_from_slice(&(seg.filesz as u64).to_le_bytes());
        out_elf[ph + 40..ph + 48].copy_from_slice(&seg.memsz.to_le_bytes());
        out_elf[ph + 48..ph + 56].copy_from_slice(&PAGE_SIZE.to_le_bytes());
    }

    verify_emitted_elf_noalloc(out_elf, &segs[..phnum], entry_va, config.layout)?;

    let mut loaded_member_bytes = 0usize;
    let mut skipped_member_bytes = 0usize;
    for member in &scratch.archives {
        let m_len = member.obj_span.len as usize;
        if member.loaded {
            loaded_member_bytes = loaded_member_bytes.saturating_add(m_len);
        } else {
            skipped_member_bytes = skipped_member_bytes.saturating_add(m_len);
        }
    }
    let output_sha256: [u8; 32] = Sha256::digest(out_elf.as_slice()).into();
    let output_bytes = out_elf.len();

    Ok(LinkStats {
        input_objects: direct_obj_count,
        archive_members_loaded,
        input_archive_bytes,
        loaded_member_bytes,
        skipped_member_bytes,
        sections_kept,
        sections_discarded,
        got_entries: scratch.got_keys.len(),
        entry_va,
        code_bytes,
        rodata_bytes,
        data_bytes,
        bss_bytes,
        output_bytes,
        output_sha256,
    })
}
