//! Minimal static ELF64 (`x86_64`) user-mode program loader for CranOS Ring-3 (`CPL=3`).
//!
//! Enforces strict hardware `W^X` isolation inside the `PML4[1]` sandbox:
//! - Rejects any `PT_LOAD` segment carrying both `PF_W` and `PF_X`.
//! - Loads executable (`PF_X`, non-writable) segments into `[SANDBOX_CODE_ENTRY_VA .. +64 KiB)`
//!   (read+execute only in page tables, exit stub `int 0x80; ud2` preserved at `+0x000`).
//! - Loads writable data/BSS (`PF_W`, non-executable) segments into
//!   `[SANDBOX_DATA_VA .. +64 KiB)` (`NX` in page tables), zero-filling `p_memsz - p_filesz`.
//! - Validates `e_entry` falls inside a loaded executable segment before entering Ring 3.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::sandbox::{
    SANDBOX_CODE_ENTRY_VA, SANDBOX_CODE_SIZE, SANDBOX_DATA_SIZE, SANDBOX_DATA_VA,
    SANDBOX_EXIT_STUB_VA, SandboxError, SandboxRun,
};

const ELF_MAGIC: [u8; 4] = [0x7F, b'E', b'L', b'F'];
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const ET_EXEC: u16 = 2;
const ET_DYN: u16 = 3;
const EM_X86_64: u16 = 62;
const PT_LOAD: u32 = 1;
const PF_X: u32 = 1;
const PF_W: u32 = 2;

#[derive(Clone, Debug)]
pub struct LoadedElfPlan {
    pub entry_va: u64,
    pub code_segs: Vec<(usize, usize, usize, usize)>, // (file_off, file_sz, dst_off, mem_sz)
    pub data_segs: Vec<(usize, usize, usize, usize)>,
    pub total_code_bytes: usize,
    pub total_data_bytes: usize,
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

/// Parses and validates an ELF64 `x86_64` image without touching Ring-3 backing memory.
pub fn parse_and_validate(elf: &[u8]) -> Result<LoadedElfPlan, String> {
    if elf.len() < 64 {
        return Err(String::from("ELF64 image shorter than 64-byte header"));
    }
    if elf[0..4] != ELF_MAGIC {
        return Err(String::from("invalid ELF magic"));
    }
    if elf[4] != ELFCLASS64 || elf[5] != ELFDATA2LSB {
        return Err(String::from("only 64-bit little-endian ELF is supported"));
    }
    let e_type = rd_u16(elf, 16).ok_or("truncated e_type")?;
    if e_type != ET_EXEC && e_type != ET_DYN {
        return Err(format!("unsupported ELF e_type={} (want ET_EXEC/ET_DYN)", e_type));
    }
    let e_machine = rd_u16(elf, 18).ok_or("truncated e_machine")?;
    if e_machine != EM_X86_64 {
        return Err(format!("unsupported ELF e_machine={} (want EM_X86_64)", e_machine));
    }
    let raw_entry = rd_u64(elf, 24).ok_or("truncated e_entry")?;
    let e_phoff = rd_u64(elf, 32).ok_or("truncated e_phoff")? as usize;
    let e_phentsize = rd_u16(elf, 54).ok_or("truncated e_phentsize")? as usize;
    let e_phnum = rd_u16(elf, 56).ok_or("truncated e_phnum")? as usize;
    if e_phnum == 0 || e_phnum > 16 || e_phentsize < 56 {
        return Err(format!("invalid program header table (phnum={} phentsize={})", e_phnum, e_phentsize));
    }
    let table_end = e_phoff
        .checked_add(e_phnum.saturating_mul(e_phentsize))
        .ok_or("program header offset overflow")?;
    if table_end > elf.len() {
        return Err(String::from("program header table extends past EOF"));
    }

    let mut code_segs = Vec::new();
    let mut data_segs = Vec::new();
    let mut total_code_bytes = 0usize;
    let mut total_data_bytes = 0usize;
    let mut entry_va: Option<u64> = None;
    let pie_code_base = SANDBOX_CODE_ENTRY_VA;
    let code_limit = SANDBOX_EXIT_STUB_VA + (SANDBOX_CODE_SIZE as u64);
    let data_limit = SANDBOX_DATA_VA + (SANDBOX_DATA_SIZE as u64);

    for i in 0..e_phnum {
        let ph = e_phoff + i * e_phentsize;
        let p_type = rd_u32(elf, ph).ok_or("truncated p_type")?;
        if p_type != PT_LOAD {
            continue;
        }
        let p_flags = rd_u32(elf, ph + 4).ok_or("truncated p_flags")?;
        let p_offset = rd_u64(elf, ph + 8).ok_or("truncated p_offset")? as usize;
        let p_vaddr = rd_u64(elf, ph + 16).ok_or("truncated p_vaddr")?;
        let p_filesz = rd_u64(elf, ph + 32).ok_or("truncated p_filesz")? as usize;
        let p_memsz = rd_u64(elf, ph + 40).ok_or("truncated p_memsz")? as usize;

        if p_filesz > p_memsz {
            return Err(format!("PT_LOAD[{}] p_filesz > p_memsz", i));
        }
        if p_offset.checked_add(p_filesz).is_none_or(|end| end > elf.len()) {
            return Err(format!("PT_LOAD[{}] exceeds ELF image length", i));
        }
        if (p_flags & PF_W) != 0 && (p_flags & PF_X) != 0 {
            return Err(format!("PT_LOAD[{}] violates W^X (both PF_W and PF_X set)", i));
        }
        if p_memsz == 0 {
            continue;
        }

        if (p_flags & PF_X) != 0 {
            let mapped_va = if e_type == ET_DYN && p_vaddr < (SANDBOX_CODE_SIZE as u64) {
                pie_code_base.saturating_add(p_vaddr)
            } else {
                p_vaddr
            };
            if mapped_va < SANDBOX_CODE_ENTRY_VA
                || mapped_va.saturating_add(p_memsz as u64) > code_limit
            {
                return Err(format!(
                    "PT_LOAD[{}] exec {:#x}+{} outside Ring-3 code region [{:#x}..{:#x})",
                    i, mapped_va, p_memsz, SANDBOX_CODE_ENTRY_VA, code_limit
                ));
            }
            let dst_off = (mapped_va - SANDBOX_EXIT_STUB_VA) as usize;
            code_segs.push((p_offset, p_filesz, dst_off, p_memsz));
            total_code_bytes = total_code_bytes.saturating_add(p_memsz);
            if raw_entry >= p_vaddr && raw_entry < p_vaddr.saturating_add(p_memsz as u64) {
                entry_va = Some(mapped_va + (raw_entry - p_vaddr));
            }
        } else {
            let mapped_va = if e_type == ET_DYN && p_vaddr < (SANDBOX_DATA_SIZE as u64) {
                SANDBOX_DATA_VA.saturating_add(p_vaddr)
            } else {
                p_vaddr
            };
            if mapped_va < SANDBOX_DATA_VA
                || mapped_va.saturating_add(p_memsz as u64) > data_limit
            {
                return Err(format!(
                    "PT_LOAD[{}] data {:#x}+{} outside Ring-3 NX data region [{:#x}..{:#x})",
                    i, mapped_va, p_memsz, SANDBOX_DATA_VA, data_limit
                ));
            }
            let dst_off = (mapped_va - SANDBOX_DATA_VA) as usize;
            data_segs.push((p_offset, p_filesz, dst_off, p_memsz));
            total_data_bytes = total_data_bytes.saturating_add(p_memsz);
        }
    }

    if code_segs.is_empty() {
        return Err(String::from("ELF64 has no executable PT_LOAD segment"));
    }
    let entry_va = entry_va.ok_or_else(|| {
        format!("ELF64 e_entry {:#x} is outside executable PT_LOAD segments", raw_entry)
    })?;
    Ok(LoadedElfPlan {
        entry_va,
        code_segs,
        data_segs,
        total_code_bytes,
        total_data_bytes,
    })
}

/// Validates and executes a static ELF64 `x86_64` image inside the Ring-3 `W^X+NX` sandbox.
pub fn exec_elf64(
    elf: &[u8],
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    timeout_ms: u64,
) -> Result<SandboxRun, SandboxError> {
    let plan = parse_and_validate(elf).map_err(SandboxError::Assemble)?;
    crate::sandbox::exec_loaded_elf_ring3(elf, &plan, a0, a1, a2, a3, timeout_ms)
}

/// Decodes a hex string (ignoring whitespace) into raw bytes for `POST /elf/exec`.
pub fn decode_hex(hex: &str) -> Result<Vec<u8>, String> {
    let clean: Vec<u8> = hex
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if clean.len() % 2 != 0 {
        return Err(String::from("odd hex length"));
    }
    let val = |c: u8| -> Result<u8, String> {
        match c {
            b'0'..=b'9' => Ok(c - b'0'),
            b'a'..=b'f' => Ok(c - b'a' + 10),
            b'A'..=b'F' => Ok(c - b'A' + 10),
            _ => Err(format!("invalid hex byte '{:#x}'", c)),
        }
    };
    let mut out = Vec::with_capacity(clean.len() / 2);
    for pair in clean.chunks_exact(2) {
        out.push((val(pair[0])? << 4) | val(pair[1])?);
    }
    Ok(out)
}
