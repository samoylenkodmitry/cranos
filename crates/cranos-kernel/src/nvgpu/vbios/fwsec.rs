use alloc::format;
use alloc::string::String;

use crate::{kprintln, mem};

use super::super::mmio::{
    align_up_usize, flush_dma_range, rd_u16_le, rd_u32_le, wr_u32_le, wr_u64_le,
};
use super::super::types::{
    FWSEC_APPID_PROD, FWSEC_APPIF_DMEMMAPPER, FWSEC_CMD_FRTS, FwsecDescV2, GSP_PAGE_SIZE,
    VbiosImage,
};
use super::prom::PromRomImage;

pub(super) fn parse_bit_fwsec(rom: PromRomImage) -> Result<VbiosImage, String> {
    let PromRomImage {
        pci_rom_offset,
        base_len,
        ext_off,
        img_log,
        raw,
    } = rom;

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

pub(in super::super) fn build_patched_fwsec_dma(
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
