#![forbid(unsafe_code)]
//! Common ELF64 validation. The loader for each address space selects the
//! allowed ranges and decides whether to accept a relocatable image.
use alloc::{string::String, vec::Vec};

const ELF_MAGIC: [u8; 4] = [0x7F, b'E', b'L', b'F'];
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const ET_EXEC: u16 = 2;
const ET_DYN: u16 = 3;
const EM_X86_64: u16 = 62;
const PT_LOAD: u32 = 1;
const PF_X: u32 = 1;
const PF_W: u32 = 2;

const DEC_DIGITS_2: &[u8; 200] = b"\
0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";

#[inline]
fn push_u64_dec(out: &mut String, mut v: u64) {
    if v < 10 {
        out.push((b'0' + v as u8) as char);
        return;
    }
    let mut buf = [0u8; 20];
    let mut pos = 20usize;
    while v >= 100 {
        let rem = ((v % 100) as usize) * 2;
        v /= 100;
        pos -= 2;
        buf[pos] = DEC_DIGITS_2[rem];
        buf[pos + 1] = DEC_DIGITS_2[rem + 1];
    }
    if v >= 10 {
        let rem = (v as usize) * 2;
        pos -= 2;
        buf[pos] = DEC_DIGITS_2[rem];
        buf[pos + 1] = DEC_DIGITS_2[rem + 1];
    } else {
        pos -= 1;
        buf[pos] = b'0' + v as u8;
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

fn fmt_u64_err(prefix: &str, value: u64, suffix: &str) -> String {
    let mut out = String::with_capacity(prefix.len() + suffix.len() + 20);
    out.push_str(prefix);
    push_u64_dec(&mut out, value);
    out.push_str(suffix);
    out
}

fn fmt_phdr_table_err(phnum: usize, phentsize: usize) -> String {
    let mut out = String::with_capacity(72);
    out.push_str("invalid program header table (phnum=");
    push_u64_dec(&mut out, phnum as u64);
    out.push_str(" phentsize=");
    push_u64_dec(&mut out, phentsize as u64);
    out.push(')');
    out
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

/// Validated loadable ELF64 `PT_LOAD` segment descriptor.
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

/// Stack-only validated ELF64 summary produced without heap allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageSummary {
    pub entry: u64,
    pub dynamic: bool,
    pub load_segment_count: usize,
}

/// Validated ELF64 image header and loadable segment table.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Image {
    pub entry: u64,
    pub dynamic: bool,
    pub segments: Vec<Segment>,
}

fn validate_core(
    elf: &[u8],
    mut out_segments: Option<&mut Vec<Segment>>,
) -> Result<ImageSummary, String> {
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
        return Err(fmt_u64_err(
            "unsupported ELF e_type=",
            u64::from(e_type),
            " (want ET_EXEC/ET_DYN)",
        ));
    }
    let e_machine = rd_u16(elf, 18).ok_or("truncated e_machine")?;
    if e_machine != EM_X86_64 {
        return Err(fmt_u64_err(
            "unsupported ELF e_machine=",
            u64::from(e_machine),
            " (want EM_X86_64)",
        ));
    }
    let raw_entry = rd_u64(elf, 24).ok_or("truncated e_entry")?;
    let e_phoff = rd_u64(elf, 32).ok_or("truncated e_phoff")? as usize;
    let e_phentsize = rd_u16(elf, 54).ok_or("truncated e_phentsize")? as usize;
    let e_phnum = rd_u16(elf, 56).ok_or("truncated e_phnum")? as usize;
    if e_phnum == 0 || e_phnum > 16 || e_phentsize < 56 {
        return Err(fmt_phdr_table_err(e_phnum, e_phentsize));
    }
    let table_end = e_phoff
        .checked_add(e_phnum.saturating_mul(e_phentsize))
        .ok_or("program header offset overflow")?;
    if table_end > elf.len() {
        return Err(String::from("program header table extends past EOF"));
    }

    if let Some(segs) = out_segments.as_deref_mut()
        && segs.capacity() < e_phnum
    {
        segs.reserve(e_phnum - segs.len());
    }
    let mut load_segment_count = 0usize;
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
            return Err(fmt_u64_err("PT_LOAD[", i as u64, "] p_filesz > p_memsz"));
        }
        if p_offset
            .checked_add(p_filesz)
            .is_none_or(|end| end > elf.len())
        {
            return Err(fmt_u64_err(
                "PT_LOAD[",
                i as u64,
                "] exceeds ELF image length",
            ));
        }
        if (p_flags & PF_W) != 0 && (p_flags & PF_X) != 0 {
            return Err(fmt_u64_err(
                "PT_LOAD[",
                i as u64,
                "] violates W^X (both PF_W and PF_X set)",
            ));
        }
        if p_memsz == 0 {
            continue;
        }

        load_segment_count += 1;
        if let Some(segs) = out_segments.as_deref_mut() {
            segs.push(Segment {
                index: i,
                file: p_offset,
                start: p_vaddr,
                file_len: p_filesz,
                len: p_memsz,
                executable: p_flags & PF_X != 0,
                writable: p_flags & PF_W != 0,
            });
        }
    }
    Ok(ImageSummary {
        entry: raw_entry,
        dynamic: e_type == ET_DYN,
        load_segment_count,
    })
}

/// Validates an ELF64 executable or relocatable image and returns its summary without allocating
/// a segment vector on success.
pub fn validate_summary(elf: &[u8]) -> Result<ImageSummary, String> {
    validate_core(elf, None)
}

/// Validates an ELF64 executable or relocatable image and populates `out`, reusing `out.segments`
/// capacity with zero steady-state allocations.
pub fn parse_into(elf: &[u8], out: &mut Image) -> Result<(), String> {
    out.segments.clear();
    match validate_core(elf, Some(&mut out.segments)) {
        Ok(summary) => {
            out.entry = summary.entry;
            out.dynamic = summary.dynamic;
            Ok(())
        }
        Err(err) => {
            out.segments.clear();
            Err(err)
        }
    }
}

/// Validates an ELF64 executable or relocatable image and returns its parsed load segments.
pub fn parse(elf: &[u8]) -> Result<Image, String> {
    let mut out = Image::default();
    parse_into(elf, &mut out)?;
    Ok(out)
}
