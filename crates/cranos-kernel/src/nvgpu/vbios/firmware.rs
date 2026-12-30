use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::ext4;

use super::super::mmio::{rd_u16_le, rd_u32_le, rd_u64_le};
use super::super::types::HsBooterImage;

pub(in super::super) fn read_ext4_file_all(path: &str) -> Result<Vec<u8>, String> {
    let (first, total) = ext4::read_file_range(path, 0, 4 * 1024 * 1024)
        .map_err(|e| format!("ext4 read '{}' failed: {}", path, e))?;
    let total_usize = total as usize;
    if first.len() >= total_usize {
        return Ok(first);
    }
    let mut out = Vec::with_capacity(total_usize);
    out.extend_from_slice(&first);
    while out.len() < total_usize {
        let off = out.len() as u64;
        let (chunk, _) = ext4::read_file_range(path, off, 4 * 1024 * 1024)
            .map_err(|e| format!("ext4 read '{}' @ {:#x} failed: {}", path, off, e))?;
        if chunk.is_empty() {
            return Err(format!(
                "short read on '{}': got {} / {} bytes",
                path,
                out.len(),
                total_usize
            ));
        }
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}

pub(in super::super) fn find_elf64_section<'a>(
    elf: &'a [u8],
    name: &str,
) -> Result<&'a [u8], String> {
    if elf.len() < 64 || &elf[0..4] != b"\x7FELF" || elf[4] != 2 || elf[5] != 1 {
        return Err(String::from("invalid ELF64 header"));
    }
    let e_shoff = rd_u64_le(elf, 40)? as usize;
    let e_shentsize = rd_u16_le(elf, 58)? as usize;
    let e_shnum = rd_u16_le(elf, 60)? as usize;
    let e_shstrndx = rd_u16_le(elf, 62)? as usize;
    if e_shstrndx >= e_shnum || e_shentsize < 64 {
        return Err(String::from("invalid ELF64 section header table"));
    }
    let shstr_hdr = e_shoff + e_shstrndx * e_shentsize;
    let shstr_off = rd_u64_le(elf, shstr_hdr + 24)? as usize;
    let shstr_sz = rd_u64_le(elf, shstr_hdr + 32)? as usize;
    let shstr = elf
        .get(shstr_off..shstr_off + shstr_sz)
        .ok_or_else(|| String::from("ELF64 shstrtab out of bounds"))?;
    let target = name.as_bytes();
    for i in 0..e_shnum {
        let hdr = e_shoff + i * e_shentsize;
        let sh_name = rd_u32_le(elf, hdr)? as usize;
        if sh_name >= shstr.len() {
            continue;
        }
        let end = shstr[sh_name..]
            .iter()
            .position(|&b| b == 0)
            .map(|p| sh_name + p)
            .unwrap_or(shstr.len());
        if &shstr[sh_name..end] == target {
            let off = rd_u64_le(elf, hdr + 24)? as usize;
            let sz = rd_u64_le(elf, hdr + 32)? as usize;
            return elf
                .get(off..off + sz)
                .ok_or_else(|| format!("ELF64 section '{}' out of bounds", name));
        }
    }
    Err(format!("ELF64 section '{}' not found", name))
}

pub(in super::super) fn parse_acr_bl(blob: &[u8]) -> Result<(Vec<u8>, u32), String> {
    let magic = rd_u32_le(blob, 0)?;
    if magic != 0x10DE {
        return Err(format!("bad acr_bl magic {:#x}", magic));
    }
    let hdr_off = rd_u32_le(blob, 12)? as usize;
    let data_off = rd_u32_le(blob, 16)? as usize;
    let start_tag = rd_u32_le(blob, hdr_off)?;
    let code_off = rd_u32_le(blob, hdr_off + 8)? as usize;
    let code_size = rd_u32_le(blob, hdr_off + 12)? as usize;
    let code = blob
        .get(data_off + code_off..data_off + code_off + code_size)
        .ok_or_else(|| String::from("acr_bl code slice out of bounds"))?;
    Ok((code.to_vec(), start_tag << 8))
}

pub(in super::super) fn parse_hs_booter(name: &str, blob: &[u8]) -> Result<HsBooterImage, String> {
    let magic = rd_u32_le(blob, 0)?;
    if magic != 0x10DE {
        return Err(format!("bad {} magic {:#x}", name, magic));
    }
    let hdr_off = rd_u32_le(blob, 12)? as usize;
    let data_off = rd_u32_le(blob, 16)? as usize;
    let data_sz = rd_u32_le(blob, 20)? as usize;

    let sig_prod_off = rd_u32_le(blob, hdr_off)? as usize;
    let sig_prod_sz = rd_u32_le(blob, hdr_off + 4)? as usize;
    let patch_loc_ptr = rd_u32_le(blob, hdr_off + 8)? as usize;
    let patch_sig_ptr = rd_u32_le(blob, hdr_off + 12)? as usize;
    let num_sig_ptr = rd_u32_le(blob, hdr_off + 24)? as usize;
    let lhdr_off = rd_u32_le(blob, hdr_off + 28)? as usize;

    let loc = rd_u32_le(blob, patch_loc_ptr)? as usize;
    let sig_idx_off = rd_u32_le(blob, patch_sig_ptr)? as usize;
    let cnt = rd_u32_le(blob, num_sig_ptr)? as usize;
    if cnt == 0 || sig_prod_sz == 0 {
        return Err(format!("{} invalid sig count/size", name));
    }
    let sig_len = sig_prod_sz / cnt;
    let sig_src = sig_prod_off + sig_idx_off;

    let mut patched = blob
        .get(data_off..data_off + data_sz)
        .ok_or_else(|| format!("{} data slice out of bounds", name))?
        .to_vec();
    let sig_bytes = blob
        .get(sig_src..sig_src + sig_len)
        .ok_or_else(|| format!("{} sig slice out of bounds", name))?;
    if loc + sig_len > patched.len() {
        return Err(format!(
            "{} sig patch loc {:#x}+{} > {:#x}",
            name,
            loc,
            sig_len,
            patched.len()
        ));
    }
    patched[loc..loc + sig_len].copy_from_slice(sig_bytes);

    let os_code_off = rd_u32_le(blob, lhdr_off)?;
    let os_code_sz = rd_u32_le(blob, lhdr_off + 4)?;
    let os_data_off = rd_u32_le(blob, lhdr_off + 8)?;
    let os_data_sz = rd_u32_le(blob, lhdr_off + 12)?;
    let app0_off = rd_u32_le(blob, lhdr_off + 20)?;
    let app0_sz = rd_u32_le(blob, lhdr_off + 24)?;

    Ok(HsBooterImage {
        nmem_base: os_code_off,
        nmem_size: os_code_sz,
        imem_base_img: os_code_sz,
        imem_base: app0_off,
        imem_size: app0_sz,
        dmem_base_img: os_data_off,
        dmem_size: os_data_sz,
        boot_addr: os_code_off,
        patched,
    })
}
