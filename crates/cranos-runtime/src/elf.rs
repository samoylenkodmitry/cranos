#![forbid(unsafe_code)]
//! Common ELF64 validation. The loader for each address space selects the
//! allowed ranges and decides whether to accept a relocatable image.
use alloc::{format, string::String, vec::Vec};

const ELF_MAGIC: [u8; 4] = [0x7F, b'E', b'L', b'F'];
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const ET_EXEC: u16 = 2;
const ET_DYN: u16 = 3;
const EM_X86_64: u16 = 62;
const PT_LOAD: u32 = 1;
const PF_X: u32 = 1;
const PF_W: u32 = 2;

fn rd_u16(b: &[u8], off: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(off..off + 2)?.try_into().ok()?))
}
fn rd_u32(b: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(off..off + 4)?.try_into().ok()?))
}
fn rd_u64(b: &[u8], off: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(off..off + 8)?.try_into().ok()?))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment {
    pub index: usize,
    pub file: usize,
    pub start: u64,
    pub file_len: usize,
    pub len: usize,
    pub executable: bool,
    pub writable: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Image {
    pub entry: u64,
    pub dynamic: bool,
    pub segments: Vec<Segment>,
}

/// Validates an ELF64 executable or relocatable image and populates `out`, reusing `out.segments`
/// capacity with zero steady-state allocations.
pub fn parse_into(elf: &[u8], out: &mut Image) -> Result<(), String> {
    out.segments.clear();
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
        return Err(format!(
            "unsupported ELF e_type={} (want ET_EXEC/ET_DYN)",
            e_type
        ));
    }
    let e_machine = rd_u16(elf, 18).ok_or("truncated e_machine")?;
    if e_machine != EM_X86_64 {
        return Err(format!(
            "unsupported ELF e_machine={} (want EM_X86_64)",
            e_machine
        ));
    }
    let raw_entry = rd_u64(elf, 24).ok_or("truncated e_entry")?;
    let e_phoff = rd_u64(elf, 32).ok_or("truncated e_phoff")? as usize;
    let e_phentsize = rd_u16(elf, 54).ok_or("truncated e_phentsize")? as usize;
    let e_phnum = rd_u16(elf, 56).ok_or("truncated e_phnum")? as usize;
    if e_phnum == 0 || e_phnum > 16 || e_phentsize < 56 {
        return Err(format!(
            "invalid program header table (phnum={} phentsize={})",
            e_phnum, e_phentsize
        ));
    }
    let table_end = e_phoff
        .checked_add(e_phnum.saturating_mul(e_phentsize))
        .ok_or("program header offset overflow")?;
    if table_end > elf.len() {
        return Err(String::from("program header table extends past EOF"));
    }

    if out.segments.capacity() < e_phnum {
        out.segments.reserve(e_phnum - out.segments.len());
    }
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
            out.segments.clear();
            return Err(format!("PT_LOAD[{}] p_filesz > p_memsz", i));
        }
        if p_offset
            .checked_add(p_filesz)
            .is_none_or(|end| end > elf.len())
        {
            out.segments.clear();
            return Err(format!("PT_LOAD[{}] exceeds ELF image length", i));
        }
        if (p_flags & PF_W) != 0 && (p_flags & PF_X) != 0 {
            out.segments.clear();
            return Err(format!(
                "PT_LOAD[{}] violates W^X (both PF_W and PF_X set)",
                i
            ));
        }
        if p_memsz == 0 {
            continue;
        }

        out.segments.push(Segment {
            index: i,
            file: p_offset,
            start: p_vaddr,
            file_len: p_filesz,
            len: p_memsz,
            executable: p_flags & PF_X != 0,
            writable: p_flags & PF_W != 0,
        });
    }
    out.entry = raw_entry;
    out.dynamic = e_type == ET_DYN;
    Ok(())
}

/// Validates an ELF64 executable or relocatable image and returns its parsed load segments.
pub fn parse(elf: &[u8]) -> Result<Image, String> {
    let mut out = Image::default();
    parse_into(elf, &mut out)?;
    Ok(out)
}
