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

use alloc::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    format,
    string::{String, ToString},
    vec,
    vec::Vec,
};
use sha2::{Digest, Sha256};

const ELF_MAGIC: [u8; 4] = [0x7F, b'E', b'L', b'F'];
const AR_MAGIC: &[u8; 8] = b"!<arch>\n";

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
    pub layout: LinkLayout,
    pub entry: String,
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
    pub name: &'a str,
    pub bytes: &'a [u8],
}

/// Summary metrics reported by [`link`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkStats {
    pub input_objects: usize,
    pub archive_members_loaded: usize,
    pub input_archive_bytes: usize,
    pub loaded_member_bytes: usize,
    pub skipped_member_bytes: usize,
    pub sections_kept: usize,
    pub sections_discarded: usize,
    pub got_entries: usize,
    pub entry_va: u64,
    pub code_bytes: usize,
    pub rodata_bytes: usize,
    pub data_bytes: usize,
    pub bss_bytes: usize,
    pub output_bytes: usize,
    pub output_sha256: [u8; 32],
}

/// Linked static ELF64 image and diagnostic statistics.
#[derive(Clone, Debug)]
pub struct LinkOutput {
    pub elf: Vec<u8>,
    pub stats: LinkStats,
}

impl LinkOutput {
    /// Deterministic SHA-256 digest of the emitted static ELF64 image bytes.
    pub const fn sha256(&self) -> [u8; 32] {
        self.stats.output_sha256
    }

    /// Lowercase 64-character hexadecimal SHA-256 digest of the emitted ELF64 image.
    pub fn sha256_hex(&self) -> String {
        let mut out = String::with_capacity(64);
        for byte in self.stats.output_sha256 {
            out.push_str(&format!("{byte:02x}"));
        }
        out
    }
}

fn rd_u16(b: &[u8], off: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(off..off + 2)?.try_into().ok()?))
}
fn rd_u32(b: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(off..off + 4)?.try_into().ok()?))
}
fn rd_u64(b: &[u8], off: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(off..off + 8)?.try_into().ok()?))
}
fn rd_i64(b: &[u8], off: usize) -> Option<i64> {
    Some(i64::from_le_bytes(b.get(off..off + 8)?.try_into().ok()?))
}

fn read_cstr(tab: &[u8], off: usize) -> &str {
    let Some(tail) = tab.get(off..) else {
        return "";
    };
    let end = tail.iter().position(|&c| c == 0).unwrap_or(tail.len());
    core::str::from_utf8(&tail[..end]).unwrap_or("")
}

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

#[derive(Clone, Debug)]
struct Rela {
    offset: u64,
    sym_idx: usize,
    r_type: u32,
    addend: i64,
}

#[derive(Clone, Debug)]
struct InputSection<'a> {
    kind: SecKind,
    align: u64,
    size: u64,
    data: &'a [u8],
    relas: Vec<Rela>,
    discarded_comdat: bool,
}

#[derive(Clone, Copy, Debug)]
struct InputSym<'a> {
    name: &'a str,
    bind: u8,
    shndx: u32,
    value: u64,
    size: u64,
}

#[derive(Clone, Debug)]
struct ParsedObject<'a> {
    name: String,
    sections: BTreeMap<usize, InputSection<'a>>,
    symbols: Vec<InputSym<'a>>,
    comdat_groups: Vec<(&'a str, Vec<usize>)>,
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

fn parse_object<'a>(name: &str, bytes: &'a [u8]) -> Result<ParsedObject<'a>, String> {
    if bytes.len() < 64 || bytes[0..4] != ELF_MAGIC {
        return Err(format!("{name}: invalid ELF64 header"));
    }
    if bytes[4] != ELFCLASS64 || bytes[5] != ELFDATA2LSB {
        return Err(format!("{name}: expected 64-bit little-endian ELF"));
    }
    let e_type = rd_u16(bytes, 16).ok_or("truncated e_type")?;
    if e_type != ET_REL {
        return Err(format!("{name}: expected ET_REL object, got e_type={e_type}"));
    }
    let e_machine = rd_u16(bytes, 18).ok_or("truncated e_machine")?;
    if e_machine != EM_X86_64 {
        return Err(format!("{name}: expected EM_X86_64, got {e_machine}"));
    }
    let e_shoff = rd_u64(bytes, 40).ok_or("truncated e_shoff")? as usize;
    let e_shentsize = rd_u16(bytes, 58).ok_or("truncated e_shentsize")? as usize;
    let raw_shnum = rd_u16(bytes, 60).ok_or("truncated e_shnum")? as usize;
    let raw_shstrndx = rd_u16(bytes, 62).ok_or("truncated e_shstrndx")? as usize;
    if e_shentsize < 64 || e_shoff == 0 {
        return Err(format!("{name}: missing section headers"));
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
        .checked_add(shnum.checked_mul(e_shentsize).ok_or("section table overflow")?)
        .ok_or("section table overflow")?;
    if sh_table_end > bytes.len() || shstrndx >= shnum {
        return Err(format!("{name}: truncated section header table"));
    }

    struct RawSec {
        name_off: u32,
        sh_type: u32,
        flags: u64,
        offset: usize,
        size: usize,
        link: u32,
        info: u32,
        align: u64,
        entsize: usize,
    }

    let mut raw_secs = Vec::with_capacity(shnum);
    for i in 0..shnum {
        let base = e_shoff + i * e_shentsize;
        raw_secs.push(RawSec {
            name_off: rd_u32(bytes, base).ok_or("sh_name")?,
            sh_type: rd_u32(bytes, base + 4).ok_or("sh_type")?,
            flags: rd_u64(bytes, base + 8).ok_or("sh_flags")?,
            offset: rd_u64(bytes, base + 24).ok_or("sh_offset")? as usize,
            size: rd_u64(bytes, base + 32).ok_or("sh_size")? as usize,
            link: rd_u32(bytes, base + 40).ok_or("sh_link")?,
            info: rd_u32(bytes, base + 44).ok_or("sh_info")?,
            align: rd_u64(bytes, base + 48).ok_or("sh_addralign")?,
            entsize: rd_u64(bytes, base + 56).ok_or("sh_entsize")? as usize,
        });
    }

    let shstr = bytes
        .get(raw_secs[shstrndx].offset..raw_secs[shstrndx].offset + raw_secs[shstrndx].size)
        .ok_or_else(|| format!("{name}: truncated .shstrtab"))?;

    // Find SHT_SYMTAB and optional SHT_SYMTAB_SHNDX.
    let symtab_idx = raw_secs.iter().position(|s| s.sh_type == SHT_SYMTAB);
    let mut symtab_shndx_data: Option<&[u8]> = None;
    if let Some(st_idx) = symtab_idx {
        for s in &raw_secs {
            if s.sh_type == SHT_SYMTAB_SHNDX && s.link as usize == st_idx {
                symtab_shndx_data = bytes.get(s.offset..s.offset + s.size);
                break;
            }
        }
    }

    let mut symbols = Vec::new();
    if let Some(st_idx) = symtab_idx {
        let st = &raw_secs[st_idx];
        let strtab_idx = st.link as usize;
        if strtab_idx >= shnum {
            return Err(format!("{name}: invalid symtab strtab link"));
        }
        let strtab = bytes
            .get(raw_secs[strtab_idx].offset..raw_secs[strtab_idx].offset + raw_secs[strtab_idx].size)
            .ok_or_else(|| format!("{name}: truncated .strtab"))?;
        let sym_bytes = bytes
            .get(st.offset..st.offset + st.size)
            .ok_or_else(|| format!("{name}: truncated .symtab"))?;
        let ent = st.entsize.max(24);
        let count = st.size / ent;
        symbols.reserve(count);
        for i in 0..count {
            let off = i * ent;
            let st_name = rd_u32(sym_bytes, off).ok_or("st_name")? as usize;
            let st_info = sym_bytes[off + 4];
            let raw_shndx = rd_u16(sym_bytes, off + 6).ok_or("st_shndx")? as u32;
            let shndx = if raw_shndx == SHN_XINDEX {
                let x = symtab_shndx_data
                    .and_then(|d| rd_u32(d, i * 4))
                    .ok_or_else(|| format!("{name}: missing SHT_SYMTAB_SHNDX entry {i}"))?;
                x
            } else {
                raw_shndx
            };
            let value = rd_u64(sym_bytes, off + 8).ok_or("st_value")?;
            let size = rd_u64(sym_bytes, off + 16).ok_or("st_size")?;
            symbols.push(InputSym {
                name: read_cstr(strtab, st_name),
                bind: st_info >> 4,
                shndx,
                value,
                size,
            });
        }
    }

    // Parse SHT_GROUP COMDAT groups.
    let mut comdat_groups = Vec::new();
    for s in &raw_secs {
        if s.sh_type != SHT_GROUP {
            continue;
        }
        let Some(gbytes) = bytes.get(s.offset..s.offset + s.size) else {
            return Err(format!("{name}: truncated SHT_GROUP"));
        };
        if gbytes.len() < 4 {
            continue;
        }
        let flags = rd_u32(gbytes, 0).unwrap_or(0);
        if (flags & GRP_COMDAT) == 0 {
            continue;
        }
        let sig_name = symbols
            .get(s.info as usize)
            .map(|sym| sym.name)
            .unwrap_or_default();
        if sig_name.is_empty() {
            continue;
        }
        let mut members = Vec::new();
        let mut pos = 4;
        while pos + 4 <= gbytes.len() {
            if let Some(sec_id) = rd_u32(gbytes, pos) {
                members.push(sec_id as usize);
            }
            pos += 4;
        }
        comdat_groups.push((sig_name, members));
    }

    // Parse allocatable sections.
    let mut sections = BTreeMap::new();
    for (idx, s) in raw_secs.iter().enumerate() {
        let sec_name = read_cstr(shstr, s.name_off as usize);
        let Some(kind) = classify_section(sec_name, s.sh_type, s.flags) else {
            continue;
        };
        let data: &'a [u8] = if s.sh_type == SHT_NOBITS {
            &[]
        } else {
            bytes
                .get(s.offset..s.offset + s.size)
                .ok_or_else(|| format!("{name}: truncated section '{sec_name}'"))?
        };
        sections.insert(
            idx,
            InputSection {
                kind,
                align: s.align.max(1),
                size: s.size as u64,
                data,
                relas: Vec::new(),
                discarded_comdat: false,
            },
        );
    }

    // Attach SHT_RELA entries to target allocatable sections.
    for s in &raw_secs {
        if s.sh_type != SHT_RELA {
            continue;
        }
        let target_idx = s.info as usize;
        let Some(target) = sections.get_mut(&target_idx) else {
            continue;
        };
        let rbytes = bytes
            .get(s.offset..s.offset + s.size)
            .ok_or_else(|| format!("{name}: truncated SHT_RELA"))?;
        let ent = s.entsize.max(24);
        let count = s.size / ent;
        target.relas.reserve(count);
        for i in 0..count {
            let off = i * ent;
            let r_offset = rd_u64(rbytes, off).ok_or("r_offset")?;
            let r_info = rd_u64(rbytes, off + 8).ok_or("r_info")?;
            let r_addend = rd_i64(rbytes, off + 16).ok_or("r_addend")?;
            target.relas.push(Rela {
                offset: r_offset,
                sym_idx: (r_info >> 32) as usize,
                r_type: (r_info & 0xffff_ffff) as u32,
                addend: r_addend,
            });
        }
    }

    Ok(ParsedObject {
        name: name.to_string(),
        sections,
        symbols,
        comdat_groups,
    })
}

struct ArchiveMember<'a> {
    name: String,
    bytes: &'a [u8],
    defined_globals: Vec<&'a str>,
    loaded: bool,
}

fn parse_archive<'a>(archive_name: &str, bytes: &'a [u8]) -> Result<Vec<ArchiveMember<'a>>, String> {
    if bytes.len() < 8 || &bytes[0..8] != AR_MAGIC {
        return Err(format!("{archive_name}: invalid ar archive magic"));
    }
    let mut pos = 8usize;
    let mut long_names: Option<&'a [u8]> = None;
    let mut members = Vec::new();
    while pos + 60 <= bytes.len() {
        let hdr = &bytes[pos..pos + 60];
        if &hdr[58..60] != b"`\n" {
            return Err(format!("{archive_name}: malformed ar member header at {pos}"));
        }
        let raw_name = core::str::from_utf8(&hdr[0..16])
            .unwrap_or("")
            .trim_end();
        let size_str = core::str::from_utf8(&hdr[48..58])
            .map_err(|_| format!("{archive_name}: non-UTF8 member size"))?
            .trim();
        let size: usize = size_str
            .parse()
            .map_err(|_| format!("{archive_name}: invalid member size '{size_str}'"))?;
        let data_start = pos + 60;
        let data_end = data_start
            .checked_add(size)
            .ok_or_else(|| format!("{archive_name}: member size overflow"))?;
        if data_end > bytes.len() {
            return Err(format!("{archive_name}: truncated member '{raw_name}'"));
        }
        let mut payload = &bytes[data_start..data_end];
        let next_pos = data_end + (size & 1);

        let member_name = if raw_name == "/" || raw_name == "/SYM64/" || raw_name == "__.SYMDEF" || raw_name == "__.SYMDEF SORTED" {
            pos = next_pos;
            continue;
        } else if raw_name == "//" {
            long_names = Some(payload);
            pos = next_pos;
            continue;
        } else if let Some(rest) = raw_name.strip_prefix("#1/") {
            let name_len: usize = rest.trim().parse().unwrap_or(0);
            if name_len > payload.len() {
                return Err(format!("{archive_name}: truncated BSD extended member name"));
            }
            let n = core::str::from_utf8(&payload[..name_len])
                .unwrap_or("")
                .trim_end_matches('\0')
                .to_string();
            payload = &payload[name_len..];
            n
        } else if let Some(off_str) = raw_name.strip_prefix('/') {
            let off: usize = off_str.trim().parse().unwrap_or(0);
            if let Some(table) = long_names.and_then(|t| t.get(off..)) {
                let end = table
                    .iter()
                    .position(|&b| b == b'/' || b == b'\n' || b == 0)
                    .unwrap_or(table.len());
                core::str::from_utf8(&table[..end]).unwrap_or("").to_string()
            } else {
                raw_name.to_string()
            }
        } else {
            raw_name.trim_end_matches('/').to_string()
        };

        // Skip rlib metadata members (`lib.rmeta`, etc.) and non-ELF entries.
        if payload.len() >= 64 && payload[0..4] == ELF_MAGIC && rd_u16(payload, 16) == Some(ET_REL) {
            let defined_globals = scan_elf_defined_globals(payload)?;
            members.push(ArchiveMember {
                name: format!("{archive_name}({member_name})"),
                bytes: payload,
                defined_globals,
                loaded: false,
            });
        }
        pos = next_pos;
    }
    Ok(members)
}

/// Fast symbol-table scan for archive indexing without copying section payloads.
fn scan_elf_defined_globals<'a>(bytes: &'a [u8]) -> Result<Vec<&'a str>, String> {
    if bytes.len() < 64 || bytes[0..4] != ELF_MAGIC || bytes[4] != ELFCLASS64 || bytes[5] != ELFDATA2LSB {
        return Ok(Vec::new());
    }
    let e_shoff = rd_u64(bytes, 40).ok_or("shoff")? as usize;
    let e_shentsize = rd_u16(bytes, 58).ok_or("shentsize")? as usize;
    let raw_shnum = rd_u16(bytes, 60).ok_or("shnum")? as usize;
    if e_shentsize < 64 || e_shoff == 0 {
        return Ok(Vec::new());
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
        return Ok(Vec::new());
    };
    if str_idx >= shnum {
        return Ok(Vec::new());
    }
    let str_base = e_shoff + str_idx * e_shentsize;
    let str_off = rd_u64(bytes, str_base + 24).ok_or("stroff")? as usize;
    let str_size = rd_u64(bytes, str_base + 32).ok_or("strsize")? as usize;
    let Some(strtab) = bytes.get(str_off..str_off + str_size) else {
        return Ok(Vec::new());
    };
    let Some(st_bytes) = bytes.get(st_off..st_off + st_size) else {
        return Ok(Vec::new());
    };
    let mut defs = Vec::new();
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
        if !sym_name.is_empty() {
            defs.push(sym_name);
        }
    }
    Ok(defs)
}

#[derive(Clone, Debug)]
enum GlobalDef {
    Defined {
        obj: usize,
        sec: usize,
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
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum GotKey<'a> {
    Global(&'a str),
    Local { obj: usize, sym: usize },
}

fn register_object_symbols<'a>(
    obj_idx: usize,
    obj: &mut ParsedObject<'a>,
    seen_comdat: &mut BTreeSet<&'a str>,
    globals: &mut BTreeMap<&'a str, GlobalDef>,
) -> Result<(), String> {
    let mut discarded_secs = BTreeSet::new();
    for (sig, members) in &obj.comdat_groups {
        if !seen_comdat.insert(*sig) {
            for &sec_idx in members {
                discarded_secs.insert(sec_idx);
            }
        }
    }
    for &sec_idx in &discarded_secs {
        if let Some(sec) = obj.sections.get_mut(&sec_idx) {
            sec.discarded_comdat = true;
        }
    }
    for sym in &obj.symbols {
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
            }
        } else {
            let sec_idx = sym.shndx as usize;
            if discarded_secs.contains(&sec_idx) || !obj.sections.contains_key(&sec_idx) {
                continue;
            }
            GlobalDef::Defined {
                obj: obj_idx,
                sec: sec_idx,
                offset: sym.value,
                weak,
            }
        };

        match globals.get(sym.name) {
            None => {
                globals.insert(sym.name, new_def);
            }
            Some(existing) => match (existing, &new_def) {
                (GlobalDef::Defined { weak: false, .. }, GlobalDef::Defined { weak: false, .. })
                | (GlobalDef::Abs { weak: false, .. }, GlobalDef::Abs { weak: false, .. })
                | (GlobalDef::Defined { weak: false, .. }, GlobalDef::Abs { weak: false, .. })
                | (GlobalDef::Abs { weak: false, .. }, GlobalDef::Defined { weak: false, .. }) => {
                    return Err(format!("duplicate symbol '{}' (in {})", sym.name, obj.name));
                }
                (GlobalDef::Defined { weak: false, .. }, _)
                | (GlobalDef::Abs { weak: false, .. }, _) => {}
                (GlobalDef::Common { size: s0, align: a0 }, GlobalDef::Common { size: s1, align: a1 }) => {
                    let merged = GlobalDef::Common {
                        size: (*s0).max(*s1),
                        align: (*a0).max(*a1),
                    };
                    globals.insert(sym.name, merged);
                }
                (_, GlobalDef::Defined { weak: false, .. })
                | (_, GlobalDef::Abs { weak: false, .. }) => {
                    globals.insert(sym.name, new_def);
                }
                (GlobalDef::Common { .. }, GlobalDef::Defined { weak: true, .. })
                | (GlobalDef::Common { .. }, GlobalDef::Abs { weak: true, .. }) => {}
                _ => {}
            },
        }
    }
    Ok(())
}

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

    let mut objects: Vec<ParsedObject<'a>> = Vec::new();
    let mut archives: Vec<ArchiveMember<'a>> = Vec::new();
    let mut archive_index: BTreeMap<&'a str, Vec<usize>> = BTreeMap::new();
    let mut seen_comdat: BTreeSet<&'a str> = BTreeSet::new();
    let mut globals: BTreeMap<&'a str, GlobalDef> = BTreeMap::new();
    let mut input_archive_bytes = 0usize;

    for input in inputs {
        if input.bytes.len() >= 8 && &input.bytes[0..8] == AR_MAGIC {
            input_archive_bytes = input_archive_bytes.saturating_add(input.bytes.len());
            let members = parse_archive(input.name, input.bytes)?;
            for m in members {
                let m_idx = archives.len();
                for &sym in &m.defined_globals {
                    archive_index.entry(sym).or_default().push(m_idx);
                }
                archives.push(m);
            }
        } else {
            let mut obj = parse_object(input.name, input.bytes)?;
            let obj_idx = objects.len();
            register_object_symbols(obj_idx, &mut obj, &mut seen_comdat, &mut globals)?;
            objects.push(obj);
        }
    }

    let direct_obj_count = objects.len();
    let mut archive_members_loaded = 0usize;

    // Pull in archive member providing entry symbol if not already defined.
    if !globals.contains_key(config.entry.as_str())
        && let Some(candidates) = archive_index.get(config.entry.as_str())
    {
        for &m_idx in candidates {
            if !archives[m_idx].loaded {
                archives[m_idx].loaded = true;
                let mut obj = parse_object(&archives[m_idx].name, archives[m_idx].bytes)?;
                let obj_idx = objects.len();
                register_object_symbols(obj_idx, &mut obj, &mut seen_comdat, &mut globals)?;
                objects.push(obj);
                archive_members_loaded += 1;
                if globals.contains_key(config.entry.as_str()) {
                    break;
                }
            }
        }
    }

    let entry_def = globals
        .get(config.entry.as_str())
        .cloned()
        .ok_or_else(|| format!("entry symbol '{}' not defined", config.entry))?;

    // Reachability + on-demand archive extraction fixed-point BFS.
    let mut live: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut queue: VecDeque<(usize, usize)> = VecDeque::new();
    let mut used_commons: BTreeSet<&'a str> = BTreeSet::new();

    let enqueue = |pair: (usize, usize),
                   objects: &[ParsedObject<'a>],
                   live: &mut BTreeSet<(usize, usize)>,
                   queue: &mut VecDeque<(usize, usize)>| {
        if let Some(sec) = objects.get(pair.0).and_then(|o| o.sections.get(&pair.1))
            && !sec.discarded_comdat
            && live.insert(pair)
        {
            queue.push_back(pair);
        }
    };

    if let GlobalDef::Defined { obj, sec, .. } = entry_def {
        enqueue((obj, sec), &objects, &mut live, &mut queue);
    }
    for (o_idx, obj) in objects.iter().enumerate().take(direct_obj_count) {
        for (&s_idx, sec) in &obj.sections {
            if !config.gc_sections || matches!(sec.kind, SecKind::BootText | SecKind::InitArray) {
                enqueue((o_idx, s_idx), &objects, &mut live, &mut queue);
            }
        }
    }

    while let Some((o_idx, s_idx)) = queue.pop_front() {
        let rela_count = objects[o_idx].sections[&s_idx].relas.len();
        for r_idx in 0..rela_count {
            let sym_idx = objects[o_idx].sections[&s_idx].relas[r_idx].sym_idx;
            let Some(&sym) = objects[o_idx].symbols.get(sym_idx) else {
                return Err(format!(
                    "{}: relocation references invalid symbol index {}",
                    objects[o_idx].name, sym_idx
                ));
            };
            if sym.bind == STB_LOCAL {
                if sym.shndx != SHN_UNDEF && sym.shndx != SHN_ABS && sym.shndx != SHN_COMMON {
                    enqueue((o_idx, sym.shndx as usize), &objects, &mut live, &mut queue);
                }
                continue;
            }
            if sym.name.is_empty() || is_linker_synthesized(sym.name) {
                continue;
            }
            // Demand-load archive member if symbol is not yet defined.
            if !globals.contains_key(sym.name)
                && let Some(candidates) = archive_index.get(sym.name)
            {
                for &m_idx in candidates {
                    if !archives[m_idx].loaded {
                        archives[m_idx].loaded = true;
                        let mut new_obj = parse_object(&archives[m_idx].name, archives[m_idx].bytes)?;
                        let new_idx = objects.len();
                        register_object_symbols(new_idx, &mut new_obj, &mut seen_comdat, &mut globals)?;
                        objects.push(new_obj);
                        archive_members_loaded += 1;
                        if globals.contains_key(sym.name) {
                            break;
                        }
                    }
                }
            }
            match globals.get(sym.name) {
                Some(GlobalDef::Defined { obj, sec, .. }) => {
                    enqueue((*obj, *sec), &objects, &mut live, &mut queue);
                }
                Some(GlobalDef::Common { .. }) => {
                    used_commons.insert(sym.name);
                }
                Some(GlobalDef::Abs { .. }) => {}
                None if sym.bind == STB_WEAK => {}
                None => {
                    return Err(format!(
                        "undefined symbol '{}' referenced from {}",
                        sym.name, objects[o_idx].name
                    ));
                }
            }
        }
    }

    let total_sections: usize = objects.iter().map(|o| o.sections.len()).sum();
    let sections_kept = live.len();
    let sections_discarded = total_sections.saturating_sub(sections_kept);

    // Collect required GOT entries deterministically.
    let mut got_keys: BTreeSet<GotKey<'a>> = BTreeSet::new();
    for &(o_idx, s_idx) in &live {
        for rela in &objects[o_idx].sections[&s_idx].relas {
            if matches!(
                rela.r_type,
                R_X86_64_GOTPCREL
                    | R_X86_64_GOTPCRELX
                    | R_X86_64_REX_GOTPCRELX
                    | R_X86_64_GOT32
                    | R_X86_64_GOT64
                    | R_X86_64_GOTPCREL64
            ) {
                let sym = &objects[o_idx].symbols[rela.sym_idx];
                if sym.bind == STB_LOCAL {
                    got_keys.insert(GotKey::Local {
                        obj: o_idx,
                        sym: rela.sym_idx,
                    });
                } else {
                    got_keys.insert(GotKey::Global(sym.name));
                }
            }
        }
    }

    // Group live sections by kind in deterministic order.
    let mut boot_text = Vec::new();
    let mut text = Vec::new();
    let mut rodata = Vec::new();
    let mut init_array = Vec::new();
    let mut data = Vec::new();
    let mut bss = Vec::new();
    let mut tdata = Vec::new();
    let mut tbss = Vec::new();

    for &(o_idx, s_idx) in &live {
        match objects[o_idx].sections[&s_idx].kind {
            SecKind::BootText => boot_text.push((o_idx, s_idx)),
            SecKind::Text => text.push((o_idx, s_idx)),
            SecKind::Rodata => rodata.push((o_idx, s_idx)),
            SecKind::InitArray => init_array.push((o_idx, s_idx)),
            SecKind::Data => data.push((o_idx, s_idx)),
            SecKind::Bss => bss.push((o_idx, s_idx)),
            SecKind::Tdata => tdata.push((o_idx, s_idx)),
            SecKind::Tbss => tbss.push((o_idx, s_idx)),
        }
    }

    // Place sections into W^X segments.
    let mut sec_vas: BTreeMap<(usize, usize), u64> = BTreeMap::new();
    let mut common_vas: BTreeMap<&'a str, u64> = BTreeMap::new();
    let mut got_vas: BTreeMap<GotKey<'a>, u64> = BTreeMap::new();

    struct OutSeg {
        flags: u32,
        vaddr: u64,
        bytes: Vec<u8>,
        memsz: u64,
    }

    let place_list = |list: &[(usize, usize)],
                      base_va: u64,
                      bytes: &mut Vec<u8>,
                      objects: &[ParsedObject<'a>],
                      sec_vas: &mut BTreeMap<(usize, usize), u64>|
     -> Result<u64, String> {
        let mut cur = base_va + bytes.len() as u64;
        for &(o_idx, s_idx) in list {
            let sec = &objects[o_idx].sections[&s_idx];
            let aligned = align_up(cur, sec.align).ok_or("section alignment overflow")?;
            let pad = (aligned - cur) as usize;
            bytes.resize(bytes.len() + pad, 0);
            sec_vas.insert((o_idx, s_idx), aligned);
            bytes.extend_from_slice(sec.data);
            cur = aligned + sec.data.len() as u64;
        }
        Ok(cur)
    };

    let mut out_segs: Vec<OutSeg> = Vec::new();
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

    match config.layout {
        LinkLayout::Sandbox => {
            // Segment 0 (RX): .text.boot + .text + .rodata at SANDBOX_CODE_VA.
            let mut rx_bytes = Vec::new();
            place_list(&boot_text, SANDBOX_CODE_VA, &mut rx_bytes, &objects, &mut sec_vas)?;
            let text_end = place_list(&text, SANDBOX_CODE_VA, &mut rx_bytes, &objects, &mut sec_vas)?;
            code_bytes = (text_end - SANDBOX_CODE_VA) as usize;
            let ro_start = rx_bytes.len();
            let rx_end = place_list(&rodata, SANDBOX_CODE_VA, &mut rx_bytes, &objects, &mut sec_vas)?;
            rodata_bytes = rx_bytes.len() - ro_start;
            if rx_end > SANDBOX_CODE_LIMIT {
                return Err(format!(
                    "sandbox code segment ({} bytes) exceeds 64 KiB limit",
                    rx_end - SANDBOX_CODE_VA
                ));
            }
            if !rx_bytes.is_empty() {
                let memsz = rx_bytes.len() as u64;
                out_segs.push(OutSeg {
                    flags: PF_R | PF_X,
                    vaddr: SANDBOX_CODE_VA,
                    bytes: rx_bytes,
                    memsz,
                });
            }

            // Segment 1 (RW NX): .got + .init_array + .tdata + .data + .bss + COMMON at SANDBOX_DATA_VA.
            let mut rw_bytes = Vec::new();
            let has_rw = !got_keys.is_empty()
                || !init_array.is_empty()
                || !tdata.is_empty()
                || !data.is_empty()
                || !bss.is_empty()
                || !tbss.is_empty()
                || !used_commons.is_empty();
            if has_rw {
                got_base_va = SANDBOX_DATA_VA;
                for key in &got_keys {
                    let va = SANDBOX_DATA_VA + rw_bytes.len() as u64;
                    got_vas.insert(key.clone(), va);
                    rw_bytes.extend_from_slice(&0u64.to_le_bytes());
                }
                let ia_start = align_up(SANDBOX_DATA_VA + rw_bytes.len() as u64, 8).ok_or("overflow")?;
                rw_bytes.resize((ia_start - SANDBOX_DATA_VA) as usize, 0);
                init_array_start = ia_start;
                init_array_end = place_list(&init_array, SANDBOX_DATA_VA, &mut rw_bytes, &objects, &mut sec_vas)?;
                let tls_start = align_up(SANDBOX_DATA_VA + rw_bytes.len() as u64, 8).ok_or("overflow")?;
                rw_bytes.resize((tls_start - SANDBOX_DATA_VA) as usize, 0);
                tls_base_va = tls_start;
                let tdata_end = place_list(&tdata, SANDBOX_DATA_VA, &mut rw_bytes, &objects, &mut sec_vas)?;
                place_list(&data, SANDBOX_DATA_VA, &mut rw_bytes, &objects, &mut sec_vas)?;
                edata_va = SANDBOX_DATA_VA + rw_bytes.len() as u64;
                data_bytes = rw_bytes.len();
                bss_start_va = edata_va;
                let mut cur = edata_va;
                for &(o_idx, s_idx) in &tbss {
                    let sec = &objects[o_idx].sections[&s_idx];
                    cur = align_up(cur, sec.align).ok_or("tbss overflow")?;
                    sec_vas.insert((o_idx, s_idx), cur);
                    cur = cur.checked_add(sec.size).ok_or("tbss overflow")?;
                }
                if !tdata.is_empty() || !tbss.is_empty() {
                    let tls_end = if tbss.is_empty() { tdata_end } else { cur };
                    tls_total_size = align_up(tls_end.saturating_sub(tls_base_va), 8).ok_or("tls overflow")?;
                }
                for &(o_idx, s_idx) in &bss {
                    let sec = &objects[o_idx].sections[&s_idx];
                    cur = align_up(cur, sec.align).ok_or("bss overflow")?;
                    sec_vas.insert((o_idx, s_idx), cur);
                    cur = cur.checked_add(sec.size).ok_or("bss overflow")?;
                }
                for &name in &used_commons {
                    if let Some(GlobalDef::Common { size, align }) = globals.get(name) {
                        cur = align_up(cur, *align).ok_or("common overflow")?;
                        common_vas.insert(name, cur);
                        cur = cur.checked_add(*size).ok_or("common overflow")?;
                    }
                }
                if cur > SANDBOX_DATA_LIMIT {
                    return Err(format!(
                        "sandbox data segment ({} bytes) exceeds 64 KiB limit",
                        cur - SANDBOX_DATA_VA
                    ));
                }
                bss_bytes = (cur - edata_va) as usize;
                end_va = cur;
                out_segs.push(OutSeg {
                    flags: PF_R | PF_W,
                    vaddr: SANDBOX_DATA_VA,
                    bytes: rw_bytes,
                    memsz: cur - SANDBOX_DATA_VA,
                });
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
            // Segment 0 (RX): .text.boot + .text at code_base.
            let mut rx_bytes = Vec::new();
            place_list(&boot_text, code_base, &mut rx_bytes, &objects, &mut sec_vas)?;
            let rx_end = place_list(&text, code_base, &mut rx_bytes, &objects, &mut sec_vas)?;
            code_bytes = rx_bytes.len();
            if rx_bytes.is_empty() {
                return Err(String::from("linked executable has no executable code"));
            }
            if rx_end > image_limit {
                return Err(format!(
                    "{label} code segment end {rx_end:#x} exceeds image limit {image_limit:#x}"
                ));
            }
            out_segs.push(OutSeg {
                flags: PF_R | PF_X,
                vaddr: code_base,
                bytes: rx_bytes,
                memsz: code_bytes as u64,
            });

            let mut next_va = align_up(rx_end, PAGE_SIZE).ok_or("page overflow")?;

            // Segment 1 (R, NX): .rodata at next 4 KiB page boundary.
            if !rodata.is_empty() {
                let mut ro_bytes = Vec::new();
                let ro_end = place_list(&rodata, next_va, &mut ro_bytes, &objects, &mut sec_vas)?;
                rodata_bytes = ro_bytes.len();
                if ro_end > image_limit {
                    return Err(format!(
                        "{label} rodata segment end {ro_end:#x} exceeds image limit {image_limit:#x}"
                    ));
                }
                out_segs.push(OutSeg {
                    flags: PF_R,
                    vaddr: next_va,
                    bytes: ro_bytes,
                    memsz: rodata_bytes as u64,
                });
                next_va = align_up(ro_end, PAGE_SIZE).ok_or("page overflow")?;
            }

            // Segment 2 (RW, NX): .got + .init_array + .tdata + .data + .bss + COMMON.
            let has_rw = !got_keys.is_empty()
                || !init_array.is_empty()
                || !tdata.is_empty()
                || !data.is_empty()
                || !bss.is_empty()
                || !tbss.is_empty()
                || !used_commons.is_empty();
            if has_rw {
                let rw_base = next_va;
                let mut rw_bytes = Vec::new();
                got_base_va = rw_base;
                for key in &got_keys {
                    let va = rw_base + rw_bytes.len() as u64;
                    got_vas.insert(key.clone(), va);
                    rw_bytes.extend_from_slice(&0u64.to_le_bytes());
                }
                let ia_start = align_up(rw_base + rw_bytes.len() as u64, 8).ok_or("overflow")?;
                rw_bytes.resize((ia_start - rw_base) as usize, 0);
                init_array_start = ia_start;
                init_array_end = place_list(&init_array, rw_base, &mut rw_bytes, &objects, &mut sec_vas)?;
                let tls_start = align_up(rw_base + rw_bytes.len() as u64, 8).ok_or("overflow")?;
                rw_bytes.resize((tls_start - rw_base) as usize, 0);
                tls_base_va = tls_start;
                let tdata_end = place_list(&tdata, rw_base, &mut rw_bytes, &objects, &mut sec_vas)?;
                place_list(&data, rw_base, &mut rw_bytes, &objects, &mut sec_vas)?;
                edata_va = rw_base + rw_bytes.len() as u64;
                data_bytes = rw_bytes.len();
                bss_start_va = edata_va;
                let mut cur = edata_va;
                for &(o_idx, s_idx) in &tbss {
                    let sec = &objects[o_idx].sections[&s_idx];
                    cur = align_up(cur, sec.align).ok_or("tbss overflow")?;
                    sec_vas.insert((o_idx, s_idx), cur);
                    cur = cur.checked_add(sec.size).ok_or("tbss overflow")?;
                }
                if !tdata.is_empty() || !tbss.is_empty() {
                    let tls_end = if tbss.is_empty() { tdata_end } else { cur };
                    tls_total_size = align_up(tls_end.saturating_sub(tls_base_va), 8).ok_or("tls overflow")?;
                }
                for &(o_idx, s_idx) in &bss {
                    let sec = &objects[o_idx].sections[&s_idx];
                    cur = align_up(cur, sec.align).ok_or("bss overflow")?;
                    sec_vas.insert((o_idx, s_idx), cur);
                    cur = cur.checked_add(sec.size).ok_or("bss overflow")?;
                }
                for &name in &used_commons {
                    if let Some(GlobalDef::Common { size, align }) = globals.get(name) {
                        cur = align_up(cur, *align).ok_or("common overflow")?;
                        common_vas.insert(name, cur);
                        cur = cur.checked_add(*size).ok_or("common overflow")?;
                    }
                }
                if cur > image_limit {
                    return Err(format!(
                        "{label} image end {cur:#x} exceeds image limit {image_limit:#x}"
                    ));
                }
                bss_bytes = (cur - edata_va) as usize;
                end_va = cur;
                out_segs.push(OutSeg {
                    flags: PF_R | PF_W,
                    vaddr: rw_base,
                    bytes: rw_bytes,
                    memsz: cur - rw_base,
                });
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

    let ehdr_va = out_segs[0].vaddr;
    let resolve_global = |name: &str, allow_undef_weak: bool| -> Result<u64, String> {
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
        match globals.get(name) {
            Some(GlobalDef::Defined { obj, sec, offset, .. }) => {
                let base = *sec_vas
                    .get(&(*obj, *sec))
                    .ok_or_else(|| format!("symbol '{name}' lives in unplaced section"))?;
                Ok(base.wrapping_add(*offset))
            }
            Some(GlobalDef::Abs { value, .. }) => Ok(*value),
            Some(GlobalDef::Common { .. }) => common_vas
                .get(name)
                .copied()
                .ok_or_else(|| format!("common symbol '{name}' was not placed")),
            None if allow_undef_weak => Ok(0),
            None => Err(format!("undefined symbol '{name}'")),
        }
    };

    let resolve_sym = |o_idx: usize, sym_idx: usize| -> Result<(u64, &'a str), String> {
        let sym = objects[o_idx]
            .symbols
            .get(sym_idx)
            .ok_or_else(|| format!("invalid symbol index {sym_idx}"))?;
        if sym.bind == STB_LOCAL {
            let val = match sym.shndx {
                SHN_UNDEF => 0,
                SHN_ABS => sym.value,
                shndx => {
                    let base = *sec_vas
                        .get(&(o_idx, shndx as usize))
                        .ok_or_else(|| format!("{}: local symbol '{}' in unplaced section {}", objects[o_idx].name, sym.name, shndx))?;
                    base.wrapping_add(sym.value)
                }
            };
            Ok((val, sym.name))
        } else {
            let val = resolve_global(sym.name, sym.bind == STB_WEAK)?;
            Ok((val, sym.name))
        }
    };

    // Helper to patch bytes inside the matching output segment.
    let patch_seg = |segs: &mut [OutSeg], va: u64, data: &[u8]| -> Result<(), String> {
        for seg in segs.iter_mut() {
            let end = seg.vaddr + seg.bytes.len() as u64;
            if va >= seg.vaddr && va + data.len() as u64 <= end {
                let off = (va - seg.vaddr) as usize;
                seg.bytes[off..off + data.len()].copy_from_slice(data);
                return Ok(());
            }
        }
        Err(format!("relocation target {va:#x} outside file-backed segments"))
    };

    // Populate GOT entries.
    for (key, &slot_va) in &got_vas {
        let target_va = match key {
            GotKey::Global(name) => resolve_global(name, true)?,
            GotKey::Local { obj, sym } => resolve_sym(*obj, *sym)?.0,
        };
        patch_seg(&mut out_segs, slot_va, &target_va.to_le_bytes())?;
    }

    // Apply all x86_64 relocations across live sections.
    for &(o_idx, s_idx) in &live {
        let Some(&sec_va) = sec_vas.get(&(o_idx, s_idx)) else {
            continue;
        };
        let sec = &objects[o_idx].sections[&s_idx];
        if matches!(sec.kind, SecKind::Bss | SecKind::Tbss) {
            continue;
        }
        for rela in &sec.relas {
            if rela.r_type == R_X86_64_NONE {
                continue;
            }
            let p_va = sec_va.checked_add(rela.offset).ok_or("reloc offset overflow")?;
            let (s_va, sym_name) = resolve_sym(o_idx, rela.sym_idx)?;
            let a = rela.addend as i128;
            let s = s_va as i128;
            let p = p_va as i128;
            let got_lookup = || -> Result<i128, String> {
                let sym = &objects[o_idx].symbols[rela.sym_idx];
                let key = if sym.bind == STB_LOCAL {
                    GotKey::Local {
                        obj: o_idx,
                        sym: rela.sym_idx,
                    }
                } else {
                    GotKey::Global(sym.name)
                };
                got_vas
                    .get(&key)
                    .map(|&v| v as i128)
                    .ok_or_else(|| format!("missing GOT slot for '{sym_name}'"))
            };

            match rela.r_type {
                R_X86_64_64 => {
                    let v = (s + a) as u64;
                    patch_seg(&mut out_segs, p_va, &v.to_le_bytes())?;
                }
                R_X86_64_PC32 | R_X86_64_PLT32 => {
                    let d = s + a - p;
                    let v = i32::try_from(d).map_err(|_| {
                        format!("PC32/PLT32 relocation overflow for '{sym_name}' (delta={d:#x})")
                    })?;
                    patch_seg(&mut out_segs, p_va, &v.to_le_bytes())?;
                }
                R_X86_64_GOTPCREL | R_X86_64_GOTPCRELX | R_X86_64_REX_GOTPCRELX => {
                    let g = got_lookup()?;
                    let d = g + a - p;
                    let v = i32::try_from(d).map_err(|_| {
                        format!("GOTPCREL relocation overflow for '{sym_name}' (delta={d:#x})")
                    })?;
                    patch_seg(&mut out_segs, p_va, &v.to_le_bytes())?;
                }
                R_X86_64_GOT32 => {
                    let g = got_lookup()? - got_base_va as i128 + a;
                    let v = i32::try_from(g).map_err(|_| {
                        format!("GOT32 relocation overflow for '{sym_name}'")
                    })?;
                    patch_seg(&mut out_segs, p_va, &v.to_le_bytes())?;
                }
                R_X86_64_32 => {
                    let v = u32::try_from(s + a).map_err(|_| {
                        format!("R_X86_64_32 overflow for '{sym_name}' (val={:#x})", s + a)
                    })?;
                    patch_seg(&mut out_segs, p_va, &v.to_le_bytes())?;
                }
                R_X86_64_32S => {
                    let val = (s_va as i64 as i128) + a;
                    let v = i32::try_from(val).map_err(|_| {
                        format!("R_X86_64_32S overflow for '{sym_name}' (val={val:#x})")
                    })?;
                    patch_seg(&mut out_segs, p_va, &v.to_le_bytes())?;
                }
                R_X86_64_16 => {
                    let v = u16::try_from(s + a).map_err(|_| format!("R_X86_64_16 overflow for '{sym_name}'"))?;
                    patch_seg(&mut out_segs, p_va, &v.to_le_bytes())?;
                }
                R_X86_64_PC16 => {
                    let v = i16::try_from(s + a - p).map_err(|_| format!("R_X86_64_PC16 overflow for '{sym_name}'"))?;
                    patch_seg(&mut out_segs, p_va, &v.to_le_bytes())?;
                }
                R_X86_64_8 => {
                    let v = u8::try_from(s + a).map_err(|_| format!("R_X86_64_8 overflow for '{sym_name}'"))?;
                    patch_seg(&mut out_segs, p_va, &[v])?;
                }
                R_X86_64_PC8 => {
                    let v = i8::try_from(s + a - p).map_err(|_| format!("R_X86_64_PC8 overflow for '{sym_name}'"))?;
                    patch_seg(&mut out_segs, p_va, &[v as u8])?;
                }
                R_X86_64_PC64 => {
                    let v = (s + a - p) as i64;
                    patch_seg(&mut out_segs, p_va, &v.to_le_bytes())?;
                }
                R_X86_64_GOTOFF64 | R_X86_64_PLTOFF64 => {
                    let v = (s + a - got_base_va as i128) as i64;
                    patch_seg(&mut out_segs, p_va, &v.to_le_bytes())?;
                }
                R_X86_64_GOTPC32 => {
                    let d = got_base_va as i128 + a - p;
                    let v = i32::try_from(d).map_err(|_| "GOTPC32 overflow".to_string())?;
                    patch_seg(&mut out_segs, p_va, &v.to_le_bytes())?;
                }
                R_X86_64_GOTPC64 => {
                    let v = (got_base_va as i128 + a - p) as i64;
                    patch_seg(&mut out_segs, p_va, &v.to_le_bytes())?;
                }
                R_X86_64_GOT64 => {
                    let g = got_lookup()? - got_base_va as i128 + a;
                    let v = g as i64;
                    patch_seg(&mut out_segs, p_va, &v.to_le_bytes())?;
                }
                R_X86_64_GOTPCREL64 => {
                    let g = got_lookup()?;
                    let v = (g + a - p) as i64;
                    patch_seg(&mut out_segs, p_va, &v.to_le_bytes())?;
                }
                R_X86_64_TPOFF32 => {
                    let tpoff = (s - tls_base_va as i128) - tls_total_size as i128 + a;
                    let v = i32::try_from(tpoff).map_err(|_| {
                        format!("TPOFF32 overflow for '{sym_name}'")
                    })?;
                    patch_seg(&mut out_segs, p_va, &v.to_le_bytes())?;
                }
                other => {
                    return Err(format!(
                        "unsupported x86_64 relocation type {other} for '{sym_name}' in {}",
                        objects[o_idx].name
                    ));
                }
            }
        }
    }

    let entry_va = resolve_global(&config.entry, false)?;

    // Emit static ET_EXEC ELF64 image with page-aligned file offsets matching vaddr % 4096.
    let phnum = out_segs.len();
    let mut seg_offsets = Vec::with_capacity(phnum);
    let mut cur_file_off = PAGE_SIZE as usize;
    for seg in &out_segs {
        let va_rem = (seg.vaddr % PAGE_SIZE) as usize;
        let cur_rem = cur_file_off % (PAGE_SIZE as usize);
        let delta = (va_rem + PAGE_SIZE as usize - cur_rem) % (PAGE_SIZE as usize);
        cur_file_off += delta;
        seg_offsets.push(cur_file_off);
        cur_file_off = align_up((cur_file_off + seg.bytes.len()) as u64, PAGE_SIZE)
            .ok_or("file offset overflow")? as usize;
    }

    let total_file_len = seg_offsets
        .last()
        .zip(out_segs.last())
        .map_or(PAGE_SIZE as usize, |(&off, s)| off + s.bytes.len());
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
    let mut elf = vec![0u8; total_file_len];

    // ELF64 header (64 bytes).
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

    // Program headers + segment payloads.
    for (i, (seg, &file_off)) in out_segs.iter().zip(seg_offsets.iter()).enumerate() {
        let ph = 64 + i * 56;
        elf[ph..ph + 4].copy_from_slice(&PT_LOAD.to_le_bytes());
        elf[ph + 4..ph + 8].copy_from_slice(&seg.flags.to_le_bytes());
        elf[ph + 8..ph + 16].copy_from_slice(&(file_off as u64).to_le_bytes());
        elf[ph + 16..ph + 24].copy_from_slice(&seg.vaddr.to_le_bytes());
        elf[ph + 24..ph + 32].copy_from_slice(&seg.vaddr.to_le_bytes());
        elf[ph + 32..ph + 40].copy_from_slice(&(seg.bytes.len() as u64).to_le_bytes());
        elf[ph + 40..ph + 48].copy_from_slice(&seg.memsz.to_le_bytes());
        elf[ph + 48..ph + 56].copy_from_slice(&PAGE_SIZE.to_le_bytes());
        elf[file_off..file_off + seg.bytes.len()].copy_from_slice(&seg.bytes);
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
    for member in &archives {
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
            archive_members_loaded,
            input_archive_bytes,
            loaded_member_bytes,
            skipped_member_bytes,
            sections_kept,
            sections_discarded,
            got_entries: got_vas.len(),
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
