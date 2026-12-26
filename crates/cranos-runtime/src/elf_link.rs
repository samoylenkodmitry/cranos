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
use alloc::{collections::VecDeque, format, string::String, vec, vec::Vec};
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

    /// Lowercase 64-character hexadecimal SHA-256 digest of the emitted ELF64 image.
    pub fn sha256_hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut buf = [0u8; 64];
        for (i, &byte) in self.stats.output_sha256.iter().enumerate() {
            buf[i * 2] = HEX[(byte >> 4) as usize];
            buf[i * 2 + 1] = HEX[(byte & 0x0f) as usize];
        }
        String::from(core::str::from_utf8(&buf).unwrap_or(""))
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
fn read_cstr(tab: &[u8], off: usize) -> &str {
    let Some(tail) = tab.get(off..) else {
        return "";
    };
    let end = tail.iter().position(|&c| c == 0).unwrap_or(tail.len());
    core::str::from_utf8(&tail[..end]).unwrap_or("")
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

// Fast, deterministic, safe 64-bit string hash (always non-zero so 0 serves as empty slot sentinel).
#[inline]
fn hash_str(s: &str) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let bytes = s.as_bytes();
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

#[inline]
fn hash_got_key(key: &GotKey<'_>) -> u64 {
    match *key {
        GotKey::Global(name) => hash_str(name),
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

#[derive(Clone, Copy)]
struct StrSlot<'a, V: Copy> {
    hash: u64,
    key: &'a str,
    val: V,
}

// Open-addressed flat hash table for `&'a str` keys with zero B-tree node allocations.
struct FlatStrMap<'a, V: Copy + Default> {
    slots: Vec<StrSlot<'a, V>>,
    len: usize,
}

impl<'a, V: Copy + Default> FlatStrMap<'a, V> {
    fn with_capacity(expected: usize) -> Self {
        let cap = (expected.saturating_mul(2)).next_power_of_two().max(64);
        Self {
            slots: vec![
                StrSlot {
                    hash: 0,
                    key: "",
                    val: V::default(),
                };
                cap
            ],
            len: 0,
        }
    }

    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(64);
        let mask = new_cap - 1;
        let mut next = vec![
            StrSlot {
                hash: 0,
                key: "",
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

    #[inline]
    fn get_with_hash(&self, key: &str, h: u64) -> Option<&V> {
        let mask = self.slots.len() - 1;
        let mut idx = (h as usize) & mask;
        loop {
            let slot = &self.slots[idx];
            if slot.hash == 0 {
                return None;
            }
            if slot.hash == h
                && slot.key.len() == key.len()
                && slot.key.as_bytes() == key.as_bytes()
            {
                return Some(&slot.val);
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    fn get_mut_with_hash(&mut self, key: &str, h: u64) -> Option<&mut V> {
        let mask = self.slots.len() - 1;
        let mut idx = (h as usize) & mask;
        loop {
            let slot_hash = self.slots[idx].hash;
            if slot_hash == 0 {
                return None;
            }
            if slot_hash == h
                && self.slots[idx].key.len() == key.len()
                && self.slots[idx].key.as_bytes() == key.as_bytes()
            {
                return Some(&mut self.slots[idx].val);
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    fn contains_with_hash(&self, key: &str, h: u64) -> bool {
        self.get_with_hash(key, h).is_some()
    }

    #[inline]
    fn insert_with_hash(&mut self, key: &'a str, h: u64, val: V) -> Option<V> {
        if (self.len + 1) * 10 >= self.slots.len() * 7 {
            self.grow();
        }
        let mask = self.slots.len() - 1;
        let mut idx = (h as usize) & mask;
        loop {
            let slot = &mut self.slots[idx];
            if slot.hash == 0 {
                *slot = StrSlot { hash: h, key, val };
                self.len += 1;
                return None;
            }
            if slot.hash == h
                && slot.key.len() == key.len()
                && slot.key.as_bytes() == key.as_bytes()
            {
                let old = slot.val;
                slot.val = val;
                return Some(old);
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    fn entry_or_insert_with_hash(&mut self, key: &'a str, h: u64, default: V) -> (&mut V, bool) {
        if (self.len + 1) * 10 >= self.slots.len() * 7 {
            self.grow();
        }
        let mask = self.slots.len() - 1;
        let mut idx = (h as usize) & mask;
        loop {
            let slot_hash = self.slots[idx].hash;
            if slot_hash == 0 {
                self.slots[idx] = StrSlot {
                    hash: h,
                    key,
                    val: default,
                };
                self.len += 1;
                return (&mut self.slots[idx].val, true);
            }
            if slot_hash == h
                && self.slots[idx].key.len() == key.len()
                && self.slots[idx].key.as_bytes() == key.as_bytes()
            {
                return (&mut self.slots[idx].val, false);
            }
            idx = (idx + 1) & mask;
        }
    }
}

#[derive(Clone, Copy)]
struct GotSlot<'a> {
    hash: u64,
    key: GotKey<'a>,
    va: u64,
}

struct FlatGotMap<'a> {
    slots: Vec<GotSlot<'a>>,
    len: usize,
}

impl<'a> FlatGotMap<'a> {
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            len: 0,
        }
    }

    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(64);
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
    fn insert_if_absent(&mut self, key: GotKey<'a>, h: u64) -> bool {
        if self.slots.is_empty() || (self.len + 1) * 10 >= self.slots.len() * 7 {
            self.grow();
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
            if slot.hash == h && slot.key == key {
                return false;
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    fn set_va(&mut self, key: GotKey<'a>, va: u64) {
        let h = hash_got_key(&key);
        let mask = self.slots.len() - 1;
        let mut idx = (h as usize) & mask;
        loop {
            let slot = &mut self.slots[idx];
            if slot.hash == h && slot.key == key {
                slot.va = va;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    fn get_with_hash(&self, key: GotKey<'a>, h: u64) -> Option<u64> {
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
            if slot.hash == h && slot.key == key {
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
enum SecKind {
    BootText,
    Text,
    Rodata,
    InitArray,
    Data,
    Bss,
    Tdata,
    Tbss,
}

#[derive(Clone, Copy, Debug)]
struct InputSection<'a> {
    kind: SecKind,
    discarded_comdat: bool,
    live: bool,
    placed: bool,
    seg_idx: u8,
    rela_entsize: u16,
    align: u64,
    size: u64,
    data: &'a [u8],
    rela_bytes: &'a [u8],
    va: u64,
    file_off: usize,
}

#[derive(Clone, Copy, Debug)]
struct InputSym<'a> {
    // Populated for non-local symbols; empty for `STB_LOCAL` (avoids UTF-8/cstr scans on locals).
    name: &'a str,
    name_hash: u64,
    name_off: u32,
    shndx: u32,
    value: u64,
    size: u64,
    bind: u8,
}

struct ParsedObject<'a> {
    archive_name: Option<&'a str>,
    member_name: &'a str,
    strtab: &'a [u8],
    sections: Vec<InputSection<'a>>,
    shndx_to_dense: Vec<u32>,
    symbols: Vec<InputSym<'a>>,
    // Only populated in the rare case an ELF object attaches multiple SHT_RELA sections to one target.
    extra_relas: Vec<(u32, &'a [u8], u16)>,
}

impl<'a> ParsedObject<'a> {
    fn display_name(&self) -> String {
        match self.archive_name {
            Some(ar) => format!("{ar}({})", self.member_name),
            None => String::from(self.member_name),
        }
    }

    #[inline]
    fn sym_display_name(&self, sym: &InputSym<'a>) -> &'a str {
        if sym.bind == STB_LOCAL {
            read_cstr(self.strtab, sym.name_off as usize)
        } else {
            sym.name
        }
    }

    #[inline]
    fn dense_sec(&self, shndx: usize) -> Option<usize> {
        let d = *self.shndx_to_dense.get(shndx)?;
        if d == UNMAPPED_SEC {
            None
        } else {
            Some(d as usize)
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

fn fmt_obj_name(archive_name: Option<&str>, member_name: &str) -> String {
    match archive_name {
        Some(ar) => format!("{ar}({member_name})"),
        None => String::from(member_name),
    }
}

fn parse_and_register_object<'a>(
    obj_idx: usize,
    archive_name: Option<&'a str>,
    member_name: &'a str,
    bytes: &'a [u8],
    seen_comdat: &mut FlatStrMap<'a, ()>,
    globals: &mut FlatStrMap<'a, GlobalDef>,
) -> Result<ParsedObject<'a>, String> {
    let err_name = || fmt_obj_name(archive_name, member_name);
    if bytes.len() < 64 || bytes[0..4] != ELF_MAGIC {
        return Err(format!("{}: invalid ELF64 header", err_name()));
    }
    if bytes[4] != ELFCLASS64 || bytes[5] != ELFDATA2LSB {
        return Err(format!("{}: expected 64-bit little-endian ELF", err_name()));
    }
    let e_type = rd_u16(bytes, 16).ok_or("truncated e_type")?;
    if e_type != ET_REL {
        return Err(format!(
            "{}: expected ET_REL object, got e_type={e_type}",
            err_name()
        ));
    }
    let e_machine = rd_u16(bytes, 18).ok_or("truncated e_machine")?;
    if e_machine != EM_X86_64 {
        return Err(format!(
            "{}: expected EM_X86_64, got {e_machine}",
            err_name()
        ));
    }
    let e_shoff = rd_u64(bytes, 40).ok_or("truncated e_shoff")? as usize;
    let e_shentsize = rd_u16(bytes, 58).ok_or("truncated e_shentsize")? as usize;
    let raw_shnum = rd_u16(bytes, 60).ok_or("truncated e_shnum")? as usize;
    let raw_shstrndx = rd_u16(bytes, 62).ok_or("truncated e_shstrndx")? as usize;
    if e_shentsize < 64 || e_shoff == 0 {
        return Err(format!("{}: missing section headers", err_name()));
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
        return Err(format!("{}: truncated section header table", err_name()));
    }

    let sh_base = |i: usize| e_shoff + i * e_shentsize;
    let sh_str_base = sh_base(shstrndx);
    let shstr_off = rd_u64(bytes, sh_str_base + 24).ok_or("sh_offset")? as usize;
    let shstr_size = rd_u64(bytes, sh_str_base + 32).ok_or("sh_size")? as usize;
    let shstr = bytes
        .get(shstr_off..shstr_off.saturating_add(shstr_size))
        .ok_or_else(|| format!("{}: truncated .shstrtab", err_name()))?;

    // Locate SHT_SYMTAB, optional SHT_SYMTAB_SHNDX, and count allocatable/group/rela headers in one pass.
    let mut symtab_idx: Option<usize> = None;
    let mut alloc_count = 0usize;
    let mut has_groups = false;
    let mut has_relas = false;
    for i in 0..shnum {
        let base = sh_base(i);
        let sh_type = rd_u32(bytes, base + 4).ok_or("sh_type")?;
        let flags = rd_u64(bytes, base + 8).ok_or("sh_flags")?;
        if sh_type == SHT_SYMTAB && symtab_idx.is_none() {
            symtab_idx = Some(i);
        } else if sh_type == SHT_GROUP {
            has_groups = true;
        } else if sh_type == SHT_RELA {
            has_relas = true;
        }
        if (flags & SHF_ALLOC) != 0 {
            alloc_count += 1;
        }
    }

    let mut symtab_shndx_data: Option<&'a [u8]> = None;
    if let Some(st_idx) = symtab_idx {
        for i in 0..shnum {
            let base = sh_base(i);
            if rd_u32(bytes, base + 4) == Some(SHT_SYMTAB_SHNDX)
                && rd_u32(bytes, base + 40) == Some(st_idx as u32)
            {
                let off = rd_u64(bytes, base + 24).ok_or("sh_offset")? as usize;
                let sz = rd_u64(bytes, base + 32).ok_or("sh_size")? as usize;
                symtab_shndx_data = bytes.get(off..off.saturating_add(sz));
                break;
            }
        }
    }

    let mut strtab: &'a [u8] = &[];
    let mut symbols = Vec::new();
    if let Some(st_idx) = symtab_idx {
        let st_base = sh_base(st_idx);
        let st_off = rd_u64(bytes, st_base + 24).ok_or("sh_offset")? as usize;
        let st_size = rd_u64(bytes, st_base + 32).ok_or("sh_size")? as usize;
        let strtab_idx = rd_u32(bytes, st_base + 40).ok_or("sh_link")? as usize;
        let ent = (rd_u64(bytes, st_base + 56).ok_or("sh_entsize")? as usize).max(24);
        if strtab_idx >= shnum {
            return Err(format!("{}: invalid symtab strtab link", err_name()));
        }
        let str_base = sh_base(strtab_idx);
        let str_off = rd_u64(bytes, str_base + 24).ok_or("sh_offset")? as usize;
        let str_size = rd_u64(bytes, str_base + 32).ok_or("sh_size")? as usize;
        strtab = bytes
            .get(str_off..str_off.saturating_add(str_size))
            .ok_or_else(|| format!("{}: truncated .strtab", err_name()))?;
        let sym_bytes = bytes
            .get(st_off..st_off.saturating_add(st_size))
            .ok_or_else(|| format!("{}: truncated .symtab", err_name()))?;
        let count = st_size / ent;
        symbols.reserve(count);
        for i in 0..count {
            let off = i * ent;
            let st_name = rd_u32(sym_bytes, off).ok_or("st_name")?;
            let bind = sym_bytes[off + 4] >> 4;
            let raw_shndx = rd_u16(sym_bytes, off + 6).ok_or("st_shndx")? as u32;
            let shndx = if raw_shndx == SHN_XINDEX {
                symtab_shndx_data
                    .and_then(|d| rd_u32(d, i * 4))
                    .ok_or_else(|| format!("{}: missing SHT_SYMTAB_SHNDX entry {i}", err_name()))?
            } else {
                raw_shndx
            };
            let value = rd_u64(sym_bytes, off + 8).ok_or("st_value")?;
            let size = rd_u64(sym_bytes, off + 16).ok_or("st_size")?;
            let (name, name_hash) = if bind == STB_LOCAL || st_name == 0 {
                ("", 0)
            } else {
                let s = read_cstr(strtab, st_name as usize);
                let h = if s.is_empty() { 0 } else { hash_str(s) };
                (s, h)
            };
            symbols.push(InputSym {
                name,
                name_hash,
                name_off: st_name,
                shndx,
                value,
                size,
                bind,
            });
        }
    }

    // Parse allocatable sections into a dense flat Vec + shndx->dense map.
    let mut sections = Vec::with_capacity(alloc_count);
    let mut shndx_to_dense = vec![UNMAPPED_SEC; shnum];
    for (i, dense_slot) in shndx_to_dense.iter_mut().enumerate() {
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
        let data: &'a [u8] = if sh_type == SHT_NOBITS {
            &[]
        } else {
            bytes
                .get(off..off.saturating_add(size))
                .ok_or_else(|| format!("{}: truncated section '{sec_name}'", err_name()))?
        };
        let dense_idx = sections.len() as u32;
        *dense_slot = dense_idx;
        sections.push(InputSection {
            kind,
            discarded_comdat: false,
            live: false,
            placed: false,
            seg_idx: 0,
            rela_entsize: 24,
            align,
            size: size as u64,
            data,
            rela_bytes: &[],
            va: 0,
            file_off: 0,
        });
    }

    // Attach zero-copy SHT_RELA byte slices to target allocatable sections (validating bounds).
    let mut extra_relas: Vec<(u32, &'a [u8], u16)> = Vec::new();
    if has_relas {
        for i in 0..shnum {
            let base = sh_base(i);
            if rd_u32(bytes, base + 4) != Some(SHT_RELA) {
                continue;
            }
            let target_idx = rd_u32(bytes, base + 44).ok_or("sh_info")? as usize;
            let Some(&dense) = shndx_to_dense.get(target_idx) else {
                continue;
            };
            if dense == UNMAPPED_SEC {
                continue;
            }
            let off = rd_u64(bytes, base + 24).ok_or("sh_offset")? as usize;
            let size = rd_u64(bytes, base + 32).ok_or("sh_size")? as usize;
            let ent = (rd_u64(bytes, base + 56).ok_or("sh_entsize")? as usize).max(24);
            let rbytes = bytes
                .get(off..off.saturating_add(size))
                .ok_or_else(|| format!("{}: truncated SHT_RELA", err_name()))?;
            let ent_u16 =
                u16::try_from(ent).map_err(|_| String::from("invalid SHT_RELA entsize"))?;
            let target = &mut sections[dense as usize];
            if target.rela_bytes.is_empty() {
                target.rela_bytes = rbytes;
                target.rela_entsize = ent_u16;
            } else {
                extra_relas.push((dense, rbytes, ent_u16));
            }
        }
    }

    // Validate SHT_GROUP bounds before mutating shared COMDAT/global tables.
    if has_groups {
        for i in 0..shnum {
            let base = sh_base(i);
            if rd_u32(bytes, base + 4) != Some(SHT_GROUP) {
                continue;
            }
            let off = rd_u64(bytes, base + 24).ok_or("sh_offset")? as usize;
            let size = rd_u64(bytes, base + 32).ok_or("sh_size")? as usize;
            if bytes.get(off..off.saturating_add(size)).is_none() {
                return Err(format!("{}: truncated SHT_GROUP", err_name()));
            }
        }
    }

    // Object is fully validated — now deduplicate COMDAT groups directly on dense sections.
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
            let Some(sig_sym) = symbols.get(info) else {
                continue;
            };
            let sig_name = if sig_sym.bind == STB_LOCAL {
                read_cstr(strtab, sig_sym.name_off as usize)
            } else {
                sig_sym.name
            };
            if sig_name.is_empty() {
                continue;
            }
            let sig_hash = if sig_sym.name_hash != 0 {
                sig_sym.name_hash
            } else {
                hash_str(sig_name)
            };
            if seen_comdat
                .insert_with_hash(sig_name, sig_hash, ())
                .is_some()
            {
                let mut pos = 4;
                while pos + 4 <= gbytes.len() {
                    if let Some(sec_id) = rd_u32(gbytes, pos)
                        && let Some(&dense) = shndx_to_dense.get(sec_id as usize)
                        && dense != UNMAPPED_SEC
                    {
                        sections[dense as usize].discarded_comdat = true;
                    }
                    pos += 4;
                }
            }
        }
    }

    // Register global and weak symbols directly into the flat global symbol table.
    for sym in &symbols {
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
            let Some(&dense) = shndx_to_dense.get(sym.shndx as usize) else {
                continue;
            };
            if dense == UNMAPPED_SEC || sections[dense as usize].discarded_comdat {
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
            globals.entry_or_insert_with_hash(sym.name, sym.name_hash, new_def);
        if !inserted {
            match (*slot_val, new_def) {
                (
                    GlobalDef::Defined { weak: false, .. },
                    GlobalDef::Defined { weak: false, .. },
                )
                | (GlobalDef::Abs { weak: false, .. }, GlobalDef::Abs { weak: false, .. })
                | (GlobalDef::Defined { weak: false, .. }, GlobalDef::Abs { weak: false, .. })
                | (GlobalDef::Abs { weak: false, .. }, GlobalDef::Defined { weak: false, .. }) => {
                    return Err(format!(
                        "duplicate symbol '{}' (in {})",
                        sym.name,
                        err_name()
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

    Ok(ParsedObject {
        archive_name,
        member_name,
        strtab,
        sections,
        shndx_to_dense,
        symbols,
        extra_relas,
    })
}

struct ArchiveMember<'a> {
    archive_name: &'a str,
    member_name: &'a str,
    header_offset: u64,
    bytes: &'a [u8],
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

fn format_archive_error(archive_name: &str, err: ArchiveError) -> String {
    match err {
        ArchiveError::BadHeaderTrailer { offset } => {
            format!("{archive_name}: malformed ar member header at {offset}")
        }
        other => format!("{archive_name}: {other}"),
    }
}

// Inserts `(sym_name, member_idx)` into the flat archive index, deduplicating repeat entries for
// the same member and preserving strictly ascending `member_idx` order so sorted symbol tables
// (e.g. BSD `__.SYMDEF SORTED`) match standard first-member-in-archive precedence.
fn insert_archive_symbol<'a>(
    sym_name: &'a str,
    member_idx: u32,
    archive_index: &mut FlatStrMap<'a, ArchiveHead>,
    archive_extra: &mut Vec<(u32, u32)>,
) {
    if sym_name.is_empty() {
        return;
    }
    let h = hash_str(sym_name);
    let (head, inserted) = archive_index.entry_or_insert_with_hash(
        sym_name,
        h,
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
        let node_idx = archive_extra.len() as u32;
        let old_head = head.extra_head;
        archive_extra.push((displaced, old_head));
        head.extra_head = node_idx;
        if head.extra_tail == NO_CHAIN {
            head.extra_tail = node_idx;
        }
        return;
    }
    if head.extra_head == NO_CHAIN {
        let node_idx = archive_extra.len() as u32;
        archive_extra.push((member_idx, NO_CHAIN));
        head.extra_head = node_idx;
        head.extra_tail = node_idx;
        return;
    }
    let tail_idx = head.extra_tail as usize;
    let tail_member = archive_extra[tail_idx].0;
    if member_idx == tail_member {
        return;
    }
    if member_idx > tail_member {
        let node_idx = archive_extra.len() as u32;
        archive_extra.push((member_idx, NO_CHAIN));
        archive_extra[tail_idx].1 = node_idx;
        head.extra_tail = node_idx;
        return;
    }
    let mut prev = NO_CHAIN;
    let mut cur = head.extra_head;
    while cur != NO_CHAIN {
        let (m, next) = archive_extra[cur as usize];
        if m == member_idx {
            return;
        }
        if member_idx < m {
            let node_idx = archive_extra.len() as u32;
            archive_extra.push((member_idx, cur));
            if prev == NO_CHAIN {
                head.extra_head = node_idx;
            } else {
                archive_extra[prev as usize].1 = node_idx;
            }
            return;
        }
        prev = cur;
        cur = next;
    }
}

fn parse_archive_into<'a>(
    archive_name: &'a str,
    bytes: &'a [u8],
    archives: &mut Vec<ArchiveMember<'a>>,
    archive_index: &mut FlatStrMap<'a, ArchiveHead>,
    archive_extra: &mut Vec<(u32, u32)>,
) -> Result<(), String> {
    let archive = Archive::parse(bytes).map_err(|err| format_archive_error(archive_name, err))?;
    let base_idx = archives.len();
    let use_embedded_symtab = archive.symbol_count() > 0;
    archives.reserve(archive.member_count());

    for member in archive.iter_members() {
        // Skip Rust crate metadata (`lib.rmeta`), non-ELF entries, and non-x86-64 objects.
        if member.kind != MemberKind::Elf64X86_64Object
            || member.data.len() < 64
            || rd_u16(member.data, 16) != Some(ET_REL)
        {
            continue;
        }
        let m_idx = archives.len() as u32;
        if !use_embedded_symtab {
            scan_elf_defined_globals_into(member.data, m_idx, archive_index, archive_extra)?;
        }
        archives.push(ArchiveMember {
            archive_name,
            member_name: member.name,
            header_offset: member.header_offset,
            bytes: member.data,
            loaded: false,
        });
    }

    if use_embedded_symtab {
        let added = &archives[base_idx..];
        let mut last_lookup: Option<(u64, Option<u32>)> = None;
        for (sym_name, target_offset) in archive.iter_symbols() {
            if sym_name.is_empty() {
                continue;
            }
            let m_idx_opt = match last_lookup {
                Some((cached_off, cached_idx)) if cached_off == target_offset => cached_idx,
                _ => {
                    let resolved = added
                        .binary_search_by_key(&target_offset, |m| m.header_offset)
                        .ok()
                        .map(|rel| (base_idx + rel) as u32);
                    last_lookup = Some((target_offset, resolved));
                    resolved
                }
            };
            if let Some(m_idx) = m_idx_opt {
                insert_archive_symbol(sym_name, m_idx, archive_index, archive_extra);
            }
        }
    }

    Ok(())
}

// Streams defined global/weak symbols directly into the flat archive index with zero intermediate Vec.
fn scan_elf_defined_globals_into<'a>(
    bytes: &'a [u8],
    member_idx: u32,
    archive_index: &mut FlatStrMap<'a, ArchiveHead>,
    archive_extra: &mut Vec<(u32, u32)>,
) -> Result<(), String> {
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
    for i in 0..(st_size / entsize) {
        let off = i * entsize;
        let bind = st_bytes[off + 4] >> 4;
        if bind != STB_GLOBAL && bind != STB_WEAK {
            continue;
        }
        let shndx = rd_u16(st_bytes, off + 6).unwrap_or(0) as u32;
        if shndx == SHN_UNDEF {
            continue;
        }
        let name_off = rd_u32(st_bytes, off).unwrap_or(0) as usize;
        let sym_name = read_cstr(strtab, name_off);
        insert_archive_symbol(sym_name, member_idx, archive_index, archive_extra);
    }
    Ok(())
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GotKey<'a> {
    Global(&'a str),
    Local { obj: usize, sym: usize },
}

impl Ord for GotKey<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        match (*self, *other) {
            (Self::Global(a), Self::Global(b)) => a.cmp(b),
            (Self::Global(_), Self::Local { .. }) => Ordering::Less,
            (Self::Local { .. }, Self::Global(_)) => Ordering::Greater,
            (Self::Local { obj: o1, sym: s1 }, Self::Local { obj: o2, sym: s2 }) => {
                (o1, s1).cmp(&(o2, s2))
            }
        }
    }
}

impl PartialOrd for GotKey<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[inline]
fn is_linker_synthesized(name: &str) -> bool {
    matches!(
        name,
        "_GLOBAL_OFFSET_TABLE_"
            | "__init_array_start"
            | "__init_array_end"
            | "__ehdr_start"
            | "__bss_start"
            | "__bss_end"
            | "_edata"
            | "_end"
            | "__dso_handle"
    )
}

#[inline]
fn for_each_rela_in_slice(
    rbytes: &[u8],
    entsize: usize,
    mut f: impl FnMut(u64, usize, u32, i64) -> Result<(), String>,
) -> Result<(), String> {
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

struct ArchiveResolver<'a> {
    archives: Vec<ArchiveMember<'a>>,
    archive_index: FlatStrMap<'a, ArchiveHead>,
    archive_extra: Vec<(u32, u32)>,
    archive_members_loaded: usize,
}

impl<'a> ArchiveResolver<'a> {
    fn new() -> Self {
        Self {
            archives: Vec::new(),
            archive_index: FlatStrMap::with_capacity(256),
            archive_extra: Vec::new(),
            archive_members_loaded: 0,
        }
    }

    fn load_for_symbol(
        &mut self,
        sym_name: &str,
        sym_hash: u64,
        objects: &mut Vec<ParsedObject<'a>>,
        seen_comdat: &mut FlatStrMap<'a, ()>,
        globals: &mut FlatStrMap<'a, GlobalDef>,
    ) -> Result<(), String> {
        let Some(&head) = self.archive_index.get_with_hash(sym_name, sym_hash) else {
            return Ok(());
        };
        let mut cur_member = Some(head.first);
        let mut next_extra = head.extra_head;
        while let Some(m_idx_u32) = cur_member {
            let m_idx = m_idx_u32 as usize;
            if !self.archives[m_idx].loaded {
                self.archives[m_idx].loaded = true;
                let obj_idx = objects.len();
                let obj = parse_and_register_object(
                    obj_idx,
                    Some(self.archives[m_idx].archive_name),
                    self.archives[m_idx].member_name,
                    self.archives[m_idx].bytes,
                    seen_comdat,
                    globals,
                )?;
                objects.push(obj);
                self.archive_members_loaded += 1;
                if globals.contains_with_hash(sym_name, sym_hash) {
                    break;
                }
            }
            if next_extra == NO_CHAIN {
                cur_member = None;
            } else {
                let (m, nxt) = self.archive_extra[next_extra as usize];
                cur_member = Some(m);
                next_extra = nxt;
            }
        }
        Ok(())
    }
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
    if inputs.is_empty() {
        return Err(String::from("no linker inputs provided"));
    }

    let mut objects: Vec<ParsedObject<'a>> = Vec::with_capacity(inputs.len());
    let mut archive_resolver = ArchiveResolver::new();
    let mut seen_comdat: FlatStrMap<'a, ()> = FlatStrMap::with_capacity(64);
    let mut globals: FlatStrMap<'a, GlobalDef> = FlatStrMap::with_capacity(512);
    let mut input_archive_bytes = 0usize;

    for input in inputs {
        if input.bytes.starts_with(ARCHIVE_MAGIC) || input.bytes.starts_with(THIN_ARCHIVE_MAGIC) {
            input_archive_bytes = input_archive_bytes.saturating_add(input.bytes.len());
            parse_archive_into(
                input.name,
                input.bytes,
                &mut archive_resolver.archives,
                &mut archive_resolver.archive_index,
                &mut archive_resolver.archive_extra,
            )?;
        } else {
            let obj_idx = objects.len();
            let obj = parse_and_register_object(
                obj_idx,
                None,
                input.name,
                input.bytes,
                &mut seen_comdat,
                &mut globals,
            )?;
            objects.push(obj);
        }
    }

    let direct_obj_count = objects.len();

    // Pull in archive member providing entry symbol if not already defined.
    let entry_hash = hash_str(config.entry.as_str());
    if !globals.contains_with_hash(config.entry.as_str(), entry_hash) {
        archive_resolver.load_for_symbol(
            config.entry.as_str(),
            entry_hash,
            &mut objects,
            &mut seen_comdat,
            &mut globals,
        )?;
    }

    let entry_def = *globals
        .get_with_hash(config.entry.as_str(), entry_hash)
        .ok_or_else(|| format!("entry symbol '{}' not defined", config.entry))?;

    // Reachability + on-demand archive extraction fixed-point BFS using dense section flags.
    let mut queue: VecDeque<(u32, u32)> = VecDeque::with_capacity(128);
    let mut used_commons: Vec<&'a str> = Vec::new();
    let mut sections_kept = 0usize;

    let enqueue_dense = |o_idx: usize,
                         d_idx: usize,
                         objects: &mut [ParsedObject<'a>],
                         queue: &mut VecDeque<(u32, u32)>,
                         kept: &mut usize| {
        if let Some(sec) = objects
            .get_mut(o_idx)
            .and_then(|o| o.sections.get_mut(d_idx))
            && !sec.discarded_comdat
            && !sec.live
        {
            sec.live = true;
            *kept += 1;
            queue.push_back((o_idx as u32, d_idx as u32));
        }
    };

    if let GlobalDef::Defined { obj, dense_sec, .. } = entry_def {
        enqueue_dense(
            obj as usize,
            dense_sec as usize,
            &mut objects,
            &mut queue,
            &mut sections_kept,
        );
    }
    for o_idx in 0..direct_obj_count {
        let sec_len = objects[o_idx].sections.len();
        for d_idx in 0..sec_len {
            let kind = objects[o_idx].sections[d_idx].kind;
            if !config.gc_sections || matches!(kind, SecKind::BootText | SecKind::InitArray) {
                enqueue_dense(o_idx, d_idx, &mut objects, &mut queue, &mut sections_kept);
            }
        }
    }

    while let Some((o_idx_u32, d_idx_u32)) = queue.pop_front() {
        let o_idx = o_idx_u32 as usize;
        let d_idx = d_idx_u32 as usize;
        let primary_rela = objects[o_idx].sections[d_idx].rela_bytes;
        let primary_ent = objects[o_idx].sections[d_idx].rela_entsize as usize;
        let extra_len = objects[o_idx].extra_relas.len();

        let mut process_rela_slice = |objects: &mut Vec<ParsedObject<'a>>,
                                      rbytes: &'a [u8],
                                      entsize: usize|
         -> Result<(), String> {
            for_each_rela_in_slice(rbytes, entsize, |_off, sym_idx, _r_type, _addend| {
                let Some(&sym) = objects[o_idx].symbols.get(sym_idx) else {
                    return Err(format!(
                        "{}: relocation references invalid symbol index {}",
                        objects[o_idx].display_name(),
                        sym_idx
                    ));
                };
                if sym.bind == STB_LOCAL {
                    if sym.shndx != SHN_UNDEF
                        && sym.shndx != SHN_ABS
                        && sym.shndx != SHN_COMMON
                        && let Some(target_dense) = objects[o_idx].dense_sec(sym.shndx as usize)
                    {
                        enqueue_dense(o_idx, target_dense, objects, &mut queue, &mut sections_kept);
                    }
                    return Ok(());
                }
                if sym.name.is_empty() || is_linker_synthesized(sym.name) {
                    return Ok(());
                }
                if !globals.contains_with_hash(sym.name, sym.name_hash) {
                    archive_resolver.load_for_symbol(
                        sym.name,
                        sym.name_hash,
                        objects,
                        &mut seen_comdat,
                        &mut globals,
                    )?;
                }
                match globals.get_mut_with_hash(sym.name, sym.name_hash) {
                    Some(GlobalDef::Defined { obj, dense_sec, .. }) => {
                        let target_o = *obj as usize;
                        let target_d = *dense_sec as usize;
                        enqueue_dense(target_o, target_d, objects, &mut queue, &mut sections_kept);
                    }
                    Some(GlobalDef::Common { used, .. }) => {
                        if !*used {
                            *used = true;
                            used_commons.push(sym.name);
                        }
                    }
                    Some(GlobalDef::Abs { .. }) => {}
                    None if sym.bind == STB_WEAK => {}
                    None => {
                        return Err(format!(
                            "undefined symbol '{}' referenced from {}",
                            sym.name,
                            objects[o_idx].display_name()
                        ));
                    }
                }
                Ok(())
            })
        };

        if !primary_rela.is_empty() {
            process_rela_slice(&mut objects, primary_rela, primary_ent)?;
        }
        for e_idx in 0..extra_len {
            let (target_d, rbytes, ent) = objects[o_idx].extra_relas[e_idx];
            if target_d == d_idx_u32 {
                process_rela_slice(&mut objects, rbytes, ent as usize)?;
            }
        }
    }

    let total_sections: usize = objects.iter().map(|o| o.sections.len()).sum();
    let sections_discarded = total_sections.saturating_sub(sections_kept);

    // Collect required GOT entries and group live sections in exact deterministic `(obj, shndx)` order.
    let mut got_map: FlatGotMap<'a> = FlatGotMap::new();
    let mut got_keys: Vec<GotKey<'a>> = Vec::new();
    let mut boot_text: Vec<(u32, u32)> = Vec::new();
    let mut text: Vec<(u32, u32)> = Vec::with_capacity(sections_kept);
    let mut rodata: Vec<(u32, u32)> = Vec::new();
    let mut init_array: Vec<(u32, u32)> = Vec::new();
    let mut data: Vec<(u32, u32)> = Vec::new();
    let mut bss: Vec<(u32, u32)> = Vec::new();
    let mut tdata: Vec<(u32, u32)> = Vec::new();
    let mut tbss: Vec<(u32, u32)> = Vec::new();

    for (o_idx, obj) in objects.iter().enumerate() {
        let has_extra = !obj.extra_relas.is_empty();
        for (d_idx, sec) in obj.sections.iter().enumerate() {
            if !sec.live {
                continue;
            }
            let pair = (o_idx as u32, d_idx as u32);
            match sec.kind {
                SecKind::BootText => boot_text.push(pair),
                SecKind::Text => text.push(pair),
                SecKind::Rodata => rodata.push(pair),
                SecKind::InitArray => init_array.push(pair),
                SecKind::Data => data.push(pair),
                SecKind::Bss => bss.push(pair),
                SecKind::Tdata => tdata.push(pair),
                SecKind::Tbss => tbss.push(pair),
            }

            let mut scan_got = |rbytes: &[u8], entsize: usize| -> Result<(), String> {
                for_each_rela_in_slice(rbytes, entsize, |_off, sym_idx, r_type, _addend| {
                    if matches!(
                        r_type,
                        R_X86_64_GOTPCREL
                            | R_X86_64_GOTPCRELX
                            | R_X86_64_REX_GOTPCRELX
                            | R_X86_64_GOT32
                            | R_X86_64_GOT64
                            | R_X86_64_GOTPCREL64
                    ) {
                        let sym = &obj.symbols[sym_idx];
                        let (key, h) = if sym.bind == STB_LOCAL {
                            let k = GotKey::Local {
                                obj: o_idx,
                                sym: sym_idx,
                            };
                            (k, hash_got_key(&k))
                        } else {
                            let k = GotKey::Global(sym.name);
                            let h = if sym.name_hash != 0 {
                                sym.name_hash
                            } else {
                                hash_str(sym.name)
                            };
                            (k, h)
                        };
                        if got_map.insert_if_absent(key, h) {
                            got_keys.push(key);
                        }
                    }
                    Ok(())
                })
            };

            if !sec.rela_bytes.is_empty() {
                scan_got(sec.rela_bytes, sec.rela_entsize as usize)?;
            }
            if has_extra {
                for &(target_d, rbytes, ent) in &obj.extra_relas {
                    if target_d == d_idx as u32 {
                        scan_got(rbytes, ent as usize)?;
                    }
                }
            }
        }
    }

    got_keys.sort_unstable();
    used_commons.sort_unstable();

    // Metadata-only layout pass: assigns exact virtual addresses and segment sizes with ZERO byte copies.
    #[derive(Clone, Copy)]
    struct SegSpec {
        flags: u32,
        vaddr: u64,
        filesz: usize,
        memsz: u64,
        file_off: usize,
    }

    let place_meta = |list: &[(u32, u32)],
                      mut cur_va: u64,
                      seg_idx: u8,
                      objects: &mut [ParsedObject<'a>]|
     -> Result<u64, String> {
        for &(o_u32, d_u32) in list {
            let sec = &mut objects[o_u32 as usize].sections[d_u32 as usize];
            let aligned = align_up(cur_va, sec.align).ok_or("section alignment overflow")?;
            sec.va = aligned;
            sec.placed = true;
            sec.seg_idx = seg_idx;
            cur_va = aligned + sec.data.len() as u64;
        }
        Ok(cur_va)
    };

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

    match config.layout {
        LinkLayout::Sandbox => {
            let rx_seg_idx = phnum as u8;
            let cur = place_meta(&boot_text, SANDBOX_CODE_VA, rx_seg_idx, &mut objects)?;
            let text_end = place_meta(&text, cur, rx_seg_idx, &mut objects)?;
            code_bytes = (text_end - SANDBOX_CODE_VA) as usize;
            let rx_end = place_meta(&rodata, text_end, rx_seg_idx, &mut objects)?;
            rodata_bytes = (rx_end - text_end) as usize;
            if rx_end > SANDBOX_CODE_LIMIT {
                return Err(format!(
                    "sandbox code segment ({} bytes) exceeds 64 KiB limit",
                    rx_end - SANDBOX_CODE_VA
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

            let has_rw = !got_keys.is_empty()
                || !init_array.is_empty()
                || !tdata.is_empty()
                || !data.is_empty()
                || !bss.is_empty()
                || !tbss.is_empty()
                || !used_commons.is_empty();
            if has_rw {
                let rw_seg_idx = phnum;
                got_seg_idx = Some(rw_seg_idx);
                got_base_va = SANDBOX_DATA_VA;
                let mut cur = SANDBOX_DATA_VA;
                for &key in &got_keys {
                    got_map.set_va(key, cur);
                    cur += 8;
                }
                let ia_start = align_up(cur, 8).ok_or("overflow")?;
                init_array_start = ia_start;
                init_array_end = place_meta(&init_array, ia_start, rw_seg_idx as u8, &mut objects)?;
                let tls_start = align_up(init_array_end, 8).ok_or("overflow")?;
                tls_base_va = tls_start;
                let tdata_end = place_meta(&tdata, tls_start, rw_seg_idx as u8, &mut objects)?;
                let data_end = place_meta(&data, tdata_end, rw_seg_idx as u8, &mut objects)?;
                edata_va = data_end;
                data_bytes = (edata_va - SANDBOX_DATA_VA) as usize;
                bss_start_va = edata_va;
                let mut bss_cur = edata_va;
                for &(o_u32, d_u32) in &tbss {
                    let sec = &mut objects[o_u32 as usize].sections[d_u32 as usize];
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
                for &(o_u32, d_u32) in &bss {
                    let sec = &mut objects[o_u32 as usize].sections[d_u32 as usize];
                    bss_cur = align_up(bss_cur, sec.align).ok_or("bss overflow")?;
                    sec.va = bss_cur;
                    sec.placed = true;
                    sec.seg_idx = rw_seg_idx as u8;
                    bss_cur = bss_cur.checked_add(sec.size).ok_or("bss overflow")?;
                }
                for &name in &used_commons {
                    if let Some(GlobalDef::Common {
                        size, align, va, ..
                    }) = globals.get_mut_with_hash(name, hash_str(name))
                    {
                        bss_cur = align_up(bss_cur, *align).ok_or("common overflow")?;
                        *va = bss_cur;
                        bss_cur = bss_cur.checked_add(*size).ok_or("common overflow")?;
                    }
                }
                if bss_cur > SANDBOX_DATA_LIMIT {
                    return Err(format!(
                        "sandbox data segment ({} bytes) exceeds 64 KiB limit",
                        bss_cur - SANDBOX_DATA_VA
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
            let cur = place_meta(&boot_text, code_base, rx_seg_idx, &mut objects)?;
            let rx_end = place_meta(&text, cur, rx_seg_idx, &mut objects)?;
            code_bytes = (rx_end - code_base) as usize;
            if code_bytes == 0 {
                return Err(String::from("linked executable has no executable code"));
            }
            if rx_end > image_limit {
                return Err(format!(
                    "{label} code segment end {rx_end:#x} exceeds image limit {image_limit:#x}"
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
                let ro_end = place_meta(&rodata, next_va, ro_seg_idx, &mut objects)?;
                rodata_bytes = (ro_end - next_va) as usize;
                if ro_end > image_limit {
                    return Err(format!(
                        "{label} rodata segment end {ro_end:#x} exceeds image limit {image_limit:#x}"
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

            let has_rw = !got_keys.is_empty()
                || !init_array.is_empty()
                || !tdata.is_empty()
                || !data.is_empty()
                || !bss.is_empty()
                || !tbss.is_empty()
                || !used_commons.is_empty();
            if has_rw {
                let rw_base = next_va;
                let rw_seg_idx = phnum;
                got_seg_idx = Some(rw_seg_idx);
                got_base_va = rw_base;
                let mut cur = rw_base;
                for &key in &got_keys {
                    got_map.set_va(key, cur);
                    cur += 8;
                }
                let ia_start = align_up(cur, 8).ok_or("overflow")?;
                init_array_start = ia_start;
                init_array_end = place_meta(&init_array, ia_start, rw_seg_idx as u8, &mut objects)?;
                let tls_start = align_up(init_array_end, 8).ok_or("overflow")?;
                tls_base_va = tls_start;
                let tdata_end = place_meta(&tdata, tls_start, rw_seg_idx as u8, &mut objects)?;
                let data_end = place_meta(&data, tdata_end, rw_seg_idx as u8, &mut objects)?;
                edata_va = data_end;
                data_bytes = (edata_va - rw_base) as usize;
                bss_start_va = edata_va;
                let mut bss_cur = edata_va;
                for &(o_u32, d_u32) in &tbss {
                    let sec = &mut objects[o_u32 as usize].sections[d_u32 as usize];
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
                for &(o_u32, d_u32) in &bss {
                    let sec = &mut objects[o_u32 as usize].sections[d_u32 as usize];
                    bss_cur = align_up(bss_cur, sec.align).ok_or("bss overflow")?;
                    sec.va = bss_cur;
                    sec.placed = true;
                    sec.seg_idx = rw_seg_idx as u8;
                    bss_cur = bss_cur.checked_add(sec.size).ok_or("bss overflow")?;
                }
                for &name in &used_commons {
                    if let Some(GlobalDef::Common {
                        size, align, va, ..
                    }) = globals.get_mut_with_hash(name, hash_str(name))
                    {
                        bss_cur = align_up(bss_cur, *align).ok_or("common overflow")?;
                        *va = bss_cur;
                        bss_cur = bss_cur.checked_add(*size).ok_or("common overflow")?;
                    }
                }
                if bss_cur > image_limit {
                    return Err(format!(
                        "{label} image end {bss_cur:#x} exceeds image limit {image_limit:#x}"
                    ));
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

    // Compute exact page-aligned file offsets and enforce budget BEFORE allocating output ELF.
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
        return Err(format!(
            "linked ELF ({total_file_len} bytes) exceeds output budget ({effective_limit} bytes)"
        ));
    }

    // Single allocation for the final ELF64 image — copy live sections directly into place.
    let mut elf = vec![0u8; total_file_len];

    for obj in &mut objects {
        for sec in &mut obj.sections {
            if !sec.live || !sec.placed || matches!(sec.kind, SecKind::Bss | SecKind::Tbss) {
                continue;
            }
            let seg = segs[sec.seg_idx as usize];
            let file_off = seg.file_off + (sec.va - seg.vaddr) as usize;
            sec.file_off = file_off;
            if !sec.data.is_empty() {
                elf[file_off..file_off + sec.data.len()].copy_from_slice(sec.data);
            }
        }
    }

    let ehdr_va = if phnum > 0 { segs[0].vaddr } else { 0 };
    let resolve_global =
        |name: &str, name_hash: u64, allow_undef_weak: bool| -> Result<u64, String> {
            match name {
                "_GLOBAL_OFFSET_TABLE_" => return Ok(got_base_va),
                "__init_array_start" => return Ok(init_array_start),
                "__init_array_end" => return Ok(init_array_end),
                "__ehdr_start" => return Ok(ehdr_va),
                "__bss_start" => return Ok(bss_start_va),
                "__bss_end" => return Ok(end_va),
                "_edata" => return Ok(edata_va),
                "_end" => return Ok(end_va),
                "__dso_handle" => return Ok(0),
                _ => {}
            }
            let h = if name_hash != 0 {
                name_hash
            } else {
                hash_str(name)
            };
            match globals.get_with_hash(name, h) {
                Some(GlobalDef::Defined {
                    obj,
                    dense_sec,
                    offset,
                    ..
                }) => {
                    let sec = &objects[*obj as usize].sections[*dense_sec as usize];
                    if !sec.placed {
                        return Err(format!("symbol '{name}' lives in unplaced section"));
                    }
                    Ok(sec.va.wrapping_add(*offset))
                }
                Some(GlobalDef::Abs { value, .. }) => Ok(*value),
                Some(GlobalDef::Common { used, va, .. }) => {
                    if !*used {
                        return Err(format!("common symbol '{name}' was not placed"));
                    }
                    Ok(*va)
                }
                None if allow_undef_weak => Ok(0),
                None => Err(format!("undefined symbol '{name}'")),
            }
        };

    let resolve_sym = |o_idx: usize, sym_idx: usize| -> Result<(u64, &InputSym<'a>), String> {
        let obj = &objects[o_idx];
        let sym = obj
            .symbols
            .get(sym_idx)
            .ok_or_else(|| format!("invalid symbol index {sym_idx}"))?;
        if sym.bind == STB_LOCAL {
            let val = match sym.shndx {
                SHN_UNDEF => 0,
                SHN_ABS => sym.value,
                shndx => {
                    let sec = obj
                        .dense_sec(shndx as usize)
                        .map(|d| &obj.sections[d])
                        .filter(|s| s.placed)
                        .ok_or_else(|| {
                            format!(
                                "{}: local symbol '{}' in unplaced section {}",
                                obj.display_name(),
                                obj.sym_display_name(sym),
                                shndx
                            )
                        })?;
                    sec.va.wrapping_add(sym.value)
                }
            };
            Ok((val, sym))
        } else {
            let val = resolve_global(sym.name, sym.name_hash, sym.bind == STB_WEAK)?;
            Ok((val, sym))
        }
    };

    // Populate GOT entries directly into the output ELF image.
    if let Some(rw_idx) = got_seg_idx {
        let rw_seg = segs[rw_idx];
        for &key in &got_keys {
            let slot_va = got_map
                .get_with_hash(key, hash_got_key(&key))
                .ok_or("missing GOT slot")?;
            let target_va = match key {
                GotKey::Global(name) => resolve_global(name, 0, true)?,
                GotKey::Local { obj, sym } => resolve_sym(obj, sym)?.0,
            };
            let off = rw_seg.file_off + (slot_va - rw_seg.vaddr) as usize;
            elf[off..off + 8].copy_from_slice(&target_va.to_le_bytes());
        }
    }

    // Apply all x86_64 relocations directly in-place inside `elf` (O(1) per relocation).
    for (o_idx, obj) in objects.iter().enumerate() {
        let has_extra = !obj.extra_relas.is_empty();
        for (d_idx, sec) in obj.sections.iter().enumerate() {
            if !sec.live || !sec.placed || matches!(sec.kind, SecKind::Bss | SecKind::Tbss) {
                continue;
            }
            if sec.rela_bytes.is_empty() && !has_extra {
                continue;
            }
            let seg = segs[sec.seg_idx as usize];
            let seg_va_end = seg.vaddr + seg.filesz as u64;
            let sec_va = sec.va;
            let sec_file_off = sec.file_off;

            let mut apply_slice = |rbytes: &[u8], entsize: usize| -> Result<(), String> {
                for_each_rela_in_slice(rbytes, entsize, |r_offset, sym_idx, r_type, addend| {
                    if r_type == R_X86_64_NONE {
                        return Ok(());
                    }
                    let p_va = sec_va
                        .checked_add(r_offset)
                        .ok_or("reloc offset overflow")?;
                    let (s_va, sym) = resolve_sym(o_idx, sym_idx)?;
                    let a = addend as i128;
                    let s = s_va as i128;
                    let p = p_va as i128;

                    let patch_in_place = |elf: &mut [u8], data: &[u8]| -> Result<(), String> {
                        if p_va >= seg.vaddr
                            && p_va
                                .checked_add(data.len() as u64)
                                .is_some_and(|e| e <= seg_va_end)
                        {
                            let off = sec_file_off + r_offset as usize;
                            elf[off..off + data.len()].copy_from_slice(data);
                            Ok(())
                        } else {
                            Err(format!(
                                "relocation target {p_va:#x} outside file-backed segments"
                            ))
                        }
                    };

                    let got_lookup = || -> Result<i128, String> {
                        let (key, h) = if sym.bind == STB_LOCAL {
                            let k = GotKey::Local {
                                obj: o_idx,
                                sym: sym_idx,
                            };
                            (k, hash_got_key(&k))
                        } else {
                            let k = GotKey::Global(sym.name);
                            let h = if sym.name_hash != 0 {
                                sym.name_hash
                            } else {
                                hash_str(sym.name)
                            };
                            (k, h)
                        };
                        got_map
                            .get_with_hash(key, h)
                            .map(|v| v as i128)
                            .ok_or_else(|| {
                                format!("missing GOT slot for '{}'", obj.sym_display_name(sym))
                            })
                    };

                    match r_type {
                        R_X86_64_64 => {
                            let v = (s + a) as u64;
                            patch_in_place(&mut elf, &v.to_le_bytes())?;
                        }
                        R_X86_64_PC32 | R_X86_64_PLT32 => {
                            let d = s + a - p;
                            let v = i32::try_from(d).map_err(|_| {
                                format!(
                                    "PC32/PLT32 relocation overflow for '{}' (delta={d:#x})",
                                    obj.sym_display_name(sym)
                                )
                            })?;
                            patch_in_place(&mut elf, &v.to_le_bytes())?;
                        }
                        R_X86_64_GOTPCREL | R_X86_64_GOTPCRELX | R_X86_64_REX_GOTPCRELX => {
                            let g = got_lookup()?;
                            let d = g + a - p;
                            let v = i32::try_from(d).map_err(|_| {
                                format!(
                                    "GOTPCREL relocation overflow for '{}' (delta={d:#x})",
                                    obj.sym_display_name(sym)
                                )
                            })?;
                            patch_in_place(&mut elf, &v.to_le_bytes())?;
                        }
                        R_X86_64_GOT32 => {
                            let g = got_lookup()? - got_base_va as i128 + a;
                            let v = i32::try_from(g).map_err(|_| {
                                format!(
                                    "GOT32 relocation overflow for '{}'",
                                    obj.sym_display_name(sym)
                                )
                            })?;
                            patch_in_place(&mut elf, &v.to_le_bytes())?;
                        }
                        R_X86_64_32 => {
                            let v = u32::try_from(s + a).map_err(|_| {
                                format!(
                                    "R_X86_64_32 overflow for '{}' (val={:#x})",
                                    obj.sym_display_name(sym),
                                    s + a
                                )
                            })?;
                            patch_in_place(&mut elf, &v.to_le_bytes())?;
                        }
                        R_X86_64_32S => {
                            let val = (s_va as i64 as i128) + a;
                            let v = i32::try_from(val).map_err(|_| {
                                format!(
                                    "R_X86_64_32S overflow for '{}' (val={val:#x})",
                                    obj.sym_display_name(sym)
                                )
                            })?;
                            patch_in_place(&mut elf, &v.to_le_bytes())?;
                        }
                        R_X86_64_16 => {
                            let v = u16::try_from(s + a).map_err(|_| {
                                format!("R_X86_64_16 overflow for '{}'", obj.sym_display_name(sym))
                            })?;
                            patch_in_place(&mut elf, &v.to_le_bytes())?;
                        }
                        R_X86_64_PC16 => {
                            let v = i16::try_from(s + a - p).map_err(|_| {
                                format!(
                                    "R_X86_64_PC16 overflow for '{}'",
                                    obj.sym_display_name(sym)
                                )
                            })?;
                            patch_in_place(&mut elf, &v.to_le_bytes())?;
                        }
                        R_X86_64_8 => {
                            let v = u8::try_from(s + a).map_err(|_| {
                                format!("R_X86_64_8 overflow for '{}'", obj.sym_display_name(sym))
                            })?;
                            patch_in_place(&mut elf, &[v])?;
                        }
                        R_X86_64_PC8 => {
                            let v = i8::try_from(s + a - p).map_err(|_| {
                                format!("R_X86_64_PC8 overflow for '{}'", obj.sym_display_name(sym))
                            })?;
                            patch_in_place(&mut elf, &[v as u8])?;
                        }
                        R_X86_64_PC64 => {
                            let v = (s + a - p) as i64;
                            patch_in_place(&mut elf, &v.to_le_bytes())?;
                        }
                        R_X86_64_GOTOFF64 | R_X86_64_PLTOFF64 => {
                            let v = (s + a - got_base_va as i128) as i64;
                            patch_in_place(&mut elf, &v.to_le_bytes())?;
                        }
                        R_X86_64_GOTPC32 => {
                            let d = got_base_va as i128 + a - p;
                            let v =
                                i32::try_from(d).map_err(|_| String::from("GOTPC32 overflow"))?;
                            patch_in_place(&mut elf, &v.to_le_bytes())?;
                        }
                        R_X86_64_GOTPC64 => {
                            let v = (got_base_va as i128 + a - p) as i64;
                            patch_in_place(&mut elf, &v.to_le_bytes())?;
                        }
                        R_X86_64_GOT64 => {
                            let g = got_lookup()? - got_base_va as i128 + a;
                            let v = g as i64;
                            patch_in_place(&mut elf, &v.to_le_bytes())?;
                        }
                        R_X86_64_GOTPCREL64 => {
                            let g = got_lookup()?;
                            let v = (g + a - p) as i64;
                            patch_in_place(&mut elf, &v.to_le_bytes())?;
                        }
                        R_X86_64_TPOFF32 => {
                            let tpoff = (s - tls_base_va as i128) - tls_total_size as i128 + a;
                            let v = i32::try_from(tpoff).map_err(|_| {
                                format!("TPOFF32 overflow for '{}'", obj.sym_display_name(sym))
                            })?;
                            patch_in_place(&mut elf, &v.to_le_bytes())?;
                        }
                        other => {
                            return Err(format!(
                                "unsupported x86_64 relocation type {other} for '{}' in {}",
                                obj.sym_display_name(sym),
                                obj.display_name()
                            ));
                        }
                    }
                    Ok(())
                })
            };

            if !sec.rela_bytes.is_empty() {
                apply_slice(sec.rela_bytes, sec.rela_entsize as usize)?;
            }
            if has_extra {
                for &(target_d, rbytes, ent) in &obj.extra_relas {
                    if target_d == d_idx as u32 {
                        apply_slice(rbytes, ent as usize)?;
                    }
                }
            }
        }
    }

    let entry_va = resolve_global(config.entry.as_str(), entry_hash, false)?;

    // Write ELF64 header (64 bytes).
    elf[0..4].copy_from_slice(&ELF_MAGIC);
    elf[4] = ELFCLASS64;
    elf[5] = ELFDATA2LSB;
    elf[6] = EV_CURRENT;
    elf[16..18].copy_from_slice(&ET_EXEC.to_le_bytes());
    elf[18..20].copy_from_slice(&EM_X86_64.to_le_bytes());
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[24..32].copy_from_slice(&entry_va.to_le_bytes());
    elf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    elf[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    elf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    elf[56..58].copy_from_slice(&(phnum as u16).to_le_bytes());

    // Write program headers.
    for (i, seg) in segs[..phnum].iter().enumerate() {
        let ph = 64 + i * 56;
        elf[ph..ph + 4].copy_from_slice(&PT_LOAD.to_le_bytes());
        elf[ph + 4..ph + 8].copy_from_slice(&seg.flags.to_le_bytes());
        elf[ph + 8..ph + 16].copy_from_slice(&(seg.file_off as u64).to_le_bytes());
        elf[ph + 16..ph + 24].copy_from_slice(&seg.vaddr.to_le_bytes());
        elf[ph + 24..ph + 32].copy_from_slice(&seg.vaddr.to_le_bytes());
        elf[ph + 32..ph + 40].copy_from_slice(&(seg.filesz as u64).to_le_bytes());
        elf[ph + 40..ph + 48].copy_from_slice(&seg.memsz.to_le_bytes());
        elf[ph + 48..ph + 56].copy_from_slice(&PAGE_SIZE.to_le_bytes());
    }

    // Validate output through CranOS's own ELF parser before returning.
    let _ = crate::elf::parse(&elf)?;
    match config.layout {
        LinkLayout::Standalone => {
            let _ = crate::worker::worker_image(&elf)?;
        }
        LinkLayout::Kernel => {
            let _ = crate::kernel_guest::plan_candidate_kernel(&elf)?;
        }
        LinkLayout::Sandbox => {}
    }

    let mut loaded_member_bytes = 0usize;
    let mut skipped_member_bytes = 0usize;
    for member in &archive_resolver.archives {
        if member.loaded {
            loaded_member_bytes = loaded_member_bytes.saturating_add(member.bytes.len());
        } else {
            skipped_member_bytes = skipped_member_bytes.saturating_add(member.bytes.len());
        }
    }
    let output_sha256: [u8; 32] = Sha256::digest(&elf).into();
    let output_bytes = elf.len();

    Ok(LinkOutput {
        elf,
        stats: LinkStats {
            input_objects: direct_obj_count,
            archive_members_loaded: archive_resolver.archive_members_loaded,
            input_archive_bytes,
            loaded_member_bytes,
            skipped_member_bytes,
            sections_kept,
            sections_discarded,
            got_entries: got_keys.len(),
            entry_va,
            code_bytes,
            rodata_bytes,
            data_bytes,
            bss_bytes,
            output_bytes,
            output_sha256,
        },
    })
}
