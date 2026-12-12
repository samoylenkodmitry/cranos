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

#[derive(Clone, Debug)]
pub struct LoadedElfPlan {
    pub entry_va: u64,
    pub code_segs: Vec<(usize, usize, usize, usize)>, // (file_off, file_sz, dst_off, mem_sz)
    pub data_segs: Vec<(usize, usize, usize, usize)>,
    pub total_code_bytes: usize,
    pub total_data_bytes: usize,
}

/// Parses and validates an ELF64 `x86_64` image without touching Ring-3 backing memory.
pub fn parse_and_validate(elf: &[u8]) -> Result<LoadedElfPlan, String> {
    let image = cranos_runtime::elf::parse(elf)?;
    let raw_entry = image.entry;
    let mut code_segs = Vec::new();
    let mut data_segs = Vec::new();
    let mut total_code_bytes = 0usize;
    let mut total_data_bytes = 0usize;
    let mut entry_va: Option<u64> = None;
    let pie_code_base = SANDBOX_CODE_ENTRY_VA;
    let code_limit = SANDBOX_EXIT_STUB_VA + (SANDBOX_CODE_SIZE as u64);
    let data_limit = SANDBOX_DATA_VA + (SANDBOX_DATA_SIZE as u64);

    for segment in image.segments {
        let i = segment.index;
        let p_offset = segment.file;
        let p_filesz = segment.file_len;
        let p_vaddr = segment.start;
        let p_memsz = segment.len;
        if segment.executable {
            let mapped_va = if image.dynamic && p_vaddr < (SANDBOX_CODE_SIZE as u64) {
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
            let mapped_va = if image.dynamic && p_vaddr < (SANDBOX_DATA_SIZE as u64) {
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
