use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::Write as _;

use crate::ext4;
use crate::kprintln;
use crate::mem;

use super::mmio::*;
use super::types::*;

pub(super) fn read_ext4_file_all(path: &str) -> Result<Vec<u8>, String> {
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

pub(super) fn find_elf64_section<'a>(elf: &'a [u8], name: &str) -> Result<&'a [u8], String> {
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

pub(super) fn parse_vbios_from_prom(bar0: u64) -> Result<VbiosImage, String> {
    // Temporarily disable PCI ROM shadow so BAR0+0x300000 exposes raw SPI PROM.
    let saved_rom_ctrl = rd32(bar0, NV_XVE_ROM_CTRL);
    wr32(bar0, NV_XVE_ROM_CTRL, saved_rom_ctrl & !1u32);
    let _ = rd32(bar0, NV_XVE_ROM_CTRL);

    let res = parse_vbios_from_prom_inner(bar0);

    wr32(bar0, NV_XVE_ROM_CTRL, saved_rom_ctrl | 1u32);
    let _ = rd32(bar0, NV_XVE_ROM_CTRL);
    res
}

pub(super) fn prom_rd8(bar0: u64, off: u32) -> u8 {
    let w = rd32(bar0, NV_PROM_DATA + (off & !3));
    ((w >> ((off & 3) * 8)) & 0xFF) as u8
}

pub(super) fn prom_rd16(bar0: u64, off: u32) -> u16 {
    (prom_rd8(bar0, off) as u16) | ((prom_rd8(bar0, off + 1) as u16) << 8)
}

pub(super) fn prom_rd32(bar0: u64, off: u32) -> u32 {
    if (off & 3) == 0 {
        rd32(bar0, NV_PROM_DATA + off)
    } else {
        (prom_rd16(bar0, off) as u32) | ((prom_rd16(bar0, off + 2) as u32) << 16)
    }
}

pub(super) fn parse_vbios_from_prom_inner(bar0: u64) -> Result<VbiosImage, String> {
    let fixed0 = rd32(bar0, NV_PROM_DATA);
    let pci_rom_offset: u32 = if fixed0 == 0x4947_564E {
        // "NVGI" IFR header before PCI expansion ROM.
        let fixed1 = rd32(bar0, NV_PROM_DATA + 4);
        let ver = (fixed1 >> 8) & 0xFF;
        match ver {
            1 | 2 => {
                let data_size = (fixed1 >> 16) & 0x7FFF;
                prom_rd32(bar0, data_size + 4)
            }
            3 => {
                let fixed2 = rd32(bar0, NV_PROM_DATA + 8);
                let data_size = fixed2 & 0x000F_FFFF;
                let dir_off = prom_rd32(bar0, data_size) + 4096;
                let dir_sig = prom_rd32(bar0, dir_off);
                if dir_sig != 0x4452_4652 {
                    return Err(format!(
                        "bad IFR v3 ROM dir sig {:#010x} @ {:#x}",
                        dir_sig, dir_off
                    ));
                }
                prom_rd32(bar0, dir_off + 8)
            }
            _ => return Err(format!("unsupported IFR version {}", ver)),
        }
    } else {
        0
    };

    if (pci_rom_offset as usize) >= NV_PROM_SIZE {
        return Err(format!("pci_rom_offset {:#x} >= 1 MiB", pci_rom_offset));
    }
    let rom_sig = prom_rd16(bar0, pci_rom_offset);
    if rom_sig != 0xAA55 {
        return Err(format!(
            "missing 0xAA55 PCI ROM sig at PROM+{:#x} (got {:#06x}, fixed0={:#010x})",
            pci_rom_offset, rom_sig, fixed0
        ));
    }

    // Walk PCI ROM images following nouveau nvbios_image / nvbios_pcirTp / nvbios_npdeTp.
    let max_len = NV_PROM_SIZE - pci_rom_offset as usize;
    let mut off = 0usize;
    let mut base_len = 0usize;
    let mut ext_off = 0usize;
    let mut total_rom_len = 0usize;
    let mut img_log = String::with_capacity(256);

    for idx in 0..16 {
        if off + 0x20 > max_len {
            break;
        }
        let base = pci_rom_offset + off as u32;
        let sig = prom_rd16(bar0, base);
        if !matches!(sig, 0xAA55 | 0xBB77 | 0x4E56) {
            let _ = write!(img_log, "[stop@{off:#x}:sig={sig:#06x}]");
            break;
        }
        let pcir_rel = prom_rd16(bar0, base + 0x18) as usize;
        if pcir_rel == 0 || off + pcir_rel + 0x18 > max_len {
            let _ = write!(img_log, "[stop@{off:#x}:pcir_rel={pcir_rel:#x}]");
            break;
        }
        let pcir = base + pcir_rel as u32;
        let pcir_sig = prom_rd32(bar0, pcir);
        if !matches!(pcir_sig, 0x5249_4350 | 0x5349_4752 | 0x5344_504E) {
            let _ = write!(img_log, "[stop@{off:#x}:pcir={pcir_sig:#010x}]");
            break;
        }
        let pcir_hdr = prom_rd16(bar0, pcir + 0x0A) as usize;
        let mut img_len = (prom_rd16(bar0, pcir + 0x10) as usize) * 512;
        let code_type = prom_rd8(bar0, pcir + 0x14);
        let mut is_last = (prom_rd8(bar0, pcir + 0x15) & 0x80) != 0;

        if code_type == 0x70 {
            is_last = true;
        } else {
            let npde = ((pcir as usize + pcir_hdr + 0x0F) & !0x0F) as u32;
            if (npde - pci_rom_offset) as usize + 0x0C <= max_len
                && prom_rd32(bar0, npde) == 0x4544_504E
            {
                let nlen = (prom_rd16(bar0, npde + 0x08) as usize) * 512;
                if nlen > 0 {
                    img_len = nlen;
                }
                is_last = (prom_rd8(bar0, npde + 0x0A) & 0x80) != 0;
            }
        }
        let _ = write!(
            img_log,
            "#{idx}:{off:#x}+{img_len:#x}(sig={sig:#x},t={code_type:#x},last={}) ",
            is_last as u8
        );
        if img_len == 0 || off + img_len > max_len {
            break;
        }
        if code_type == 0x00 && base_len == 0 {
            base_len = img_len;
        } else if code_type == 0xE0 && ext_off == 0 {
            ext_off = off;
        }
        off += img_len;
        total_rom_len = off;
        if is_last {
            break;
        }
    }
    if total_rom_len == 0 {
        total_rom_len = max_len.min(0x8_0000);
    }
    let mut raw = vec![0u8; total_rom_len];
    for i in (0..total_rom_len).step_by(4) {
        let w = prom_rd32(bar0, pci_rom_offset + i as u32);
        let rem = (total_rom_len - i).min(4);
        raw[i..i + rem].copy_from_slice(&w.to_le_bytes()[..rem]);
    }

    // Locate "\xff\xb8BIT\x00" header inside the base image.
    let bit_sig = b"\xFF\xB8BIT\x00";
    let bit_offset = raw
        .windows(bit_sig.len())
        .position(|w| w == bit_sig)
        .ok_or_else(|| String::from("BIT header signature not found in VBIOS"))?;

    let bit_hdr_size = raw[bit_offset + 8] as usize;
    let bit_tok_size = raw[bit_offset + 9] as usize;
    let bit_tok_cnt = raw[bit_offset + 10] as usize;

    let mut falcon_table_ptr: Option<u32> = None;
    for i in 0..bit_tok_cnt {
        let e = bit_offset + bit_hdr_size + i * bit_tok_size;
        if e + 6 > raw.len() {
            break;
        }
        let tok_id = raw[e];
        let tok_ver = raw[e + 1];
        let tok_len = rd_u16_le(&raw, e + 2)?;
        let tok_ptr = rd_u16_le(&raw, e + 4)? as usize;
        if tok_id == 0x70 && tok_ver == 2 && tok_len >= 4 {
            falcon_table_ptr = Some(rd_u32_le(&raw, tok_ptr)?);
            break;
        }
    }
    let table_ptr = falcon_table_ptr
        .ok_or_else(|| String::from("BIT token 0x70 (FALCON_DATA v2) not found"))?
        as usize;

    // Candidate shift: when GOP (codeType 0x03) sits between base (0x00) and ext (0xE0),
    // expansion_rom_off = ext_off - base_len adjusts pointers referencing the concatenated image.
    let mut shifts = [0usize; 3];
    let mut nshifts = 0usize;
    if ext_off >= base_len && base_len > 0 {
        shifts[nshifts] = ext_off - base_len;
        nshifts += 1;
    }
    if nshifts == 0 || shifts[0] != 0 {
        shifts[nshifts] = 0;
        nshifts += 1;
    }
    if ext_off > 0 && shifts[..nshifts].iter().all(|&s| s != ext_off) {
        shifts[nshifts] = ext_off;
        nshifts += 1;
    }

    for &shift in &shifts[..nshifts] {
        let tbl = match table_ptr.checked_add(shift) {
            Some(v) if v + 4 <= raw.len() => v,
            _ => continue,
        };
        let t_ver = raw[tbl];
        let t_hdr = raw[tbl + 1] as usize;
        let t_len = raw[tbl + 2] as usize;
        let t_cnt = raw[tbl + 3] as usize;
        if t_ver != 1 || t_hdr < 4 || t_len < 6 || t_cnt == 0 || t_cnt > 64 {
            continue;
        }
        for j in 0..t_cnt {
            let ent = tbl + t_hdr + j * t_len;
            if ent + 6 > raw.len() {
                break;
            }
            let app_id = raw[ent];
            let desc_ptr = rd_u32_le(&raw, ent + 2)? as usize;
            if app_id != FWSEC_APPID_PROD {
                continue;
            }
            let doff = match desc_ptr.checked_add(shift) {
                Some(v) if v + 60 <= raw.len() => v,
                _ => continue,
            };
            let hdr = rd_u32_le(&raw, doff)?;
            if (hdr & 1) == 0 {
                continue;
            }
            let version = ((hdr >> 8) & 0xFF) as u8;
            let hdr_size = ((hdr >> 16) & 0xFFFF) as u16;
            if version != 2 || hdr_size < 52 || doff + hdr_size as usize > raw.len() {
                return Err(format!(
                    "FWSEC desc unexpected version={} hdr_size={} (hdr={:#010x}) @ {:#x}",
                    version, hdr_size, hdr, doff
                ));
            }
            let fwsec = FwsecDescV2 {
                hdr,
                hdr_size,
                version,
                stored_size: rd_u32_le(&raw, doff + 0x04)?,
                interface_offset: rd_u32_le(&raw, doff + 0x10)?,
                imem_phys_base: rd_u32_le(&raw, doff + 0x14)?,
                imem_load_size: rd_u32_le(&raw, doff + 0x18)?,
                imem_sec_base: rd_u32_le(&raw, doff + 0x20)?,
                imem_sec_size: rd_u32_le(&raw, doff + 0x24)?,
                dmem_offset: rd_u32_le(&raw, doff + 0x28)?,
                dmem_phys_base: rd_u32_le(&raw, doff + 0x2C)?,
                dmem_load_size: rd_u32_le(&raw, doff + 0x30)?,
                payload_offset: doff + hdr_size as usize,
            };
            let img_len = (fwsec.imem_load_size as usize + fwsec.dmem_load_size as usize)
                .max(fwsec.dmem_offset as usize + fwsec.dmem_load_size as usize);
            if fwsec.payload_offset + img_len > raw.len() {
                return Err(format!(
                    "FWSEC payload truncated: off={:#x} len={:#x} rom={:#x}",
                    fwsec.payload_offset,
                    img_len,
                    raw.len()
                ));
            }
            return Ok(VbiosImage {
                pci_rom_offset,
                base_len,
                ext_off,
                bit_offset,
                pmu_table_off: tbl,
                pmu_entries: t_cnt as u8,
                desc_offset: doff,
                fwsec,
                raw,
            });
        }
    }

    Err(format!(
        "FWSEC_PROD (0x85) not found in VBIOS (rom_off={:#x} rom_len={:#x} base_len={:#x} ext_off={:#x} bit={:#x} tbl_ptr={:#x} imgs={})",
        pci_rom_offset,
        raw.len(),
        base_len,
        ext_off,
        bit_offset,
        table_ptr,
        img_log
    ))
}

pub(super) fn build_patched_fwsec_dma(
    vbios: &VbiosImage,
    init_cmd: u32,
    frts_addr: u64,
    frts_size: u64,
) -> Result<u64, String> {
    let d = &vbios.fwsec;
    let raw_len = (d.imem_load_size as usize + d.dmem_load_size as usize)
        .max(d.dmem_offset as usize + d.dmem_load_size as usize);
    let dma_len = align_up_usize(raw_len, GSP_PAGE_SIZE);
    let phys = mem::alloc_dma_zeroed(dma_len, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("failed to alloc DMA for FWSEC image"))?;
    let dst = unsafe { core::slice::from_raw_parts_mut(phys as *mut u8, dma_len) };
    dst[..raw_len].copy_from_slice(&vbios.raw[d.payload_offset..d.payload_offset + raw_len]);

    let dmem_base = d.dmem_offset as usize;
    let if_off = dmem_base + d.interface_offset as usize;
    if if_off + 4 > raw_len {
        return Err(format!("FWSEC appif out of range: {:#x}", if_off));
    }
    let ver = dst[if_off];
    let hdr_sz = dst[if_off + 1] as usize;
    let ent_len = dst[if_off + 2] as usize;
    let ent_cnt = dst[if_off + 3] as usize;
    if ver != 1 {
        return Err(format!("FWSEC appif version {} != 1", ver));
    }

    let mut patched = false;
    for i in 0..ent_cnt {
        let e = if_off + hdr_sz + i * ent_len;
        let id = rd_u32_le(dst, e)?;
        if id != FWSEC_APPIF_DMEMMAPPER {
            continue;
        }
        let mapper_dmem = rd_u32_le(dst, e + 4)? as usize;
        let m = dmem_base + mapper_dmem;
        if m + 0x38 > raw_len {
            return Err(format!("FWSEC dmemmapper out of range: {:#x}", m));
        }
        let sig = rd_u32_le(dst, m)?;
        let cmd_in_off = rd_u32_le(dst, m + 0x08)? as usize;
        kprintln!(
            "[nvgpu] fwsec dmemmapper sig={:#010x} @ {:#x} cmd_in={:#x} cmd={:#x}",
            sig,
            mapper_dmem,
            cmd_in_off,
            init_cmd
        );
        // Patch init_cmd at offset 0x2C inside nvfw_falcon_appif_dmemmapper.v3.
        wr_u32_le(dst, m + 0x2C, init_cmd);

        let c = dmem_base + cmd_in_off;
        if c + 44 > raw_len {
            return Err(format!("FWSEC cmd_in_buffer out of range: {:#x}", c));
        }
        // read_vbios (24 bytes): ver=1, hdr=24, addr=0, size=0, flags=2
        wr_u32_le(dst, c, 1);
        wr_u32_le(dst, c + 4, 24);
        wr_u64_le(dst, c + 8, 0);
        wr_u32_le(dst, c + 16, 0);
        wr_u32_le(dst, c + 20, 2);
        if init_cmd == FWSEC_CMD_FRTS {
            // frts_region (20 bytes): ver=1, hdr=20, addr=frts>>12, size=size>>12, type=2 (FB)
            wr_u32_le(dst, c + 24, 1);
            wr_u32_le(dst, c + 28, 20);
            wr_u32_le(dst, c + 32, (frts_addr >> 12) as u32);
            wr_u32_le(dst, c + 36, (frts_size >> 12) as u32);
            wr_u32_le(dst, c + 40, 2);
        }
        patched = true;
        break;
    }
    if !patched {
        return Err(String::from("FWSEC DMEMMAPPER app interface not found"));
    }
    flush_dma_range(phys, dma_len);
    Ok(phys)
}

pub(super) fn parse_acr_bl(blob: &[u8]) -> Result<(Vec<u8>, u32), String> {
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

pub(super) fn parse_hs_booter(name: &str, blob: &[u8]) -> Result<HsBooterImage, String> {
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
