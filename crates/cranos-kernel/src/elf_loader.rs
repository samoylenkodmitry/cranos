//! Minimal static ELF64 (`x86_64`) user-mode program loader for CranOS Ring-3 (`CPL=3`).
//!
//! Enforces strict hardware `W^X` isolation inside the `PML4[1]` sandbox:
//! - Rejects any `PT_LOAD` segment carrying both `PF_W` and `PF_X`.
//! - Loads executable (`PF_X`, non-writable) segments into `[SANDBOX_CODE_ENTRY_VA .. +64 KiB)`
//!   (read+execute only in page tables, exit stub `int 0x80; ud2` preserved at `+0x000`).
//! - Loads writable data/BSS (`PF_W`, non-executable) segments into
//!   `[SANDBOX_DATA_VA .. +64 KiB)` (`NX` in page tables), zero-filling `p_memsz - p_filesz`.
//! - Validates `e_entry` falls inside a loaded executable segment before entering Ring 3.

use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_mmio_snap_tls_hotpath::{
    Ring3ElfBounds, plan_ring3_elf_segment, write_elf_entry_err_into,
    write_invalid_hex_byte_err_into, write_ring3_elf_bounds_err_into,
};
use cranos_runtime::kernel_policy_tail_hotpath::{DecodeHexError, decode_hex_into};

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
}

/// Parses and validates an ELF64 `x86_64` image without touching Ring-3 backing memory.
pub fn parse_and_validate(elf: &[u8]) -> Result<LoadedElfPlan, String> {
    let image = cranos_runtime::elf::parse(elf)?;
    let raw_entry = image.entry;
    let seg_cap = image.segments.len().min(4);
    let mut code_segs = Vec::with_capacity(seg_cap);
    let mut data_segs = Vec::with_capacity(seg_cap);
    let mut total_code_bytes = 0usize;
    let mut entry_va: Option<u64> = None;
    let bounds = Ring3ElfBounds {
        exit_stub_va: SANDBOX_EXIT_STUB_VA,
        code_entry_va: SANDBOX_CODE_ENTRY_VA,
        code_size: SANDBOX_CODE_SIZE,
        data_va: SANDBOX_DATA_VA,
        data_size: SANDBOX_DATA_SIZE,
    };

    for segment in image.segments {
        let mapped = plan_ring3_elf_segment(
            segment.index,
            segment.executable,
            image.dynamic,
            segment.start,
            segment.len,
            raw_entry,
            &bounds,
        )
        .map_err(|err| {
            let mut msg = String::with_capacity(80);
            write_ring3_elf_bounds_err_into(&mut msg, &err);
            msg
        })?;
        if segment.executable {
            code_segs.push((segment.file, segment.file_len, mapped.dst_off, segment.len));
            total_code_bytes = total_code_bytes.saturating_add(segment.len);
            if let Some(resolved) = mapped.resolved_entry_va {
                entry_va = Some(resolved);
            }
        } else {
            data_segs.push((segment.file, segment.file_len, mapped.dst_off, segment.len));
        }
    }

    if code_segs.is_empty() {
        return Err(String::from("ELF64 has no executable PT_LOAD segment"));
    }
    let entry_va = entry_va.ok_or_else(|| {
        let mut msg = String::with_capacity(64);
        write_elf_entry_err_into(&mut msg, raw_entry);
        msg
    })?;
    Ok(LoadedElfPlan {
        entry_va,
        code_segs,
        data_segs,
        total_code_bytes,
    })
}

/// Validates and executes a static ELF64 `x86_64` image inside the Ring-3 `W^X+NX` sandbox.
#[allow(clippy::result_large_err)]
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
    let mut out = Vec::with_capacity(hex.len() / 2);
    decode_hex_into(hex, &mut out).map_err(|err| match err {
        DecodeHexError::OddLength => String::from("odd hex length"),
        DecodeHexError::InvalidByte(c) => {
            let mut msg = String::with_capacity(40);
            write_invalid_hex_byte_err_into(&mut msg, c);
            msg
        }
    })?;
    Ok(out)
}
