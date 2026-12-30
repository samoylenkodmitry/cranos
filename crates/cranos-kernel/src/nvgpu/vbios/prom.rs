use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::Write as _;

use super::super::mmio::{rd32, wr32};
use super::super::types::{NV_PROM_DATA, NV_PROM_SIZE, NV_XVE_ROM_CTRL, VbiosImage};
use super::fwsec::parse_bit_fwsec;

pub(super) struct PromRomImage {
    pub(super) pci_rom_offset: u32,
    pub(super) base_len: usize,
    pub(super) ext_off: usize,
    pub(super) img_log: String,
    pub(super) raw: Vec<u8>,
}

pub(in super::super) fn parse_vbios_from_prom(bar0: u64) -> Result<VbiosImage, String> {
    // Temporarily disable PCI ROM shadow so BAR0+0x300000 exposes raw SPI PROM.
    let saved_rom_ctrl = rd32(bar0, NV_XVE_ROM_CTRL);
    wr32(bar0, NV_XVE_ROM_CTRL, saved_rom_ctrl & !1u32);
    let _ = rd32(bar0, NV_XVE_ROM_CTRL);

    let res = read_prom_rom(bar0).and_then(parse_bit_fwsec);

    wr32(bar0, NV_XVE_ROM_CTRL, saved_rom_ctrl | 1u32);
    let _ = rd32(bar0, NV_XVE_ROM_CTRL);
    res
}

fn prom_rd8(bar0: u64, off: u32) -> u8 {
    let w = rd32(bar0, NV_PROM_DATA + (off & !3));
    ((w >> ((off & 3) * 8)) & 0xFF) as u8
}

fn prom_rd16(bar0: u64, off: u32) -> u16 {
    (prom_rd8(bar0, off) as u16) | ((prom_rd8(bar0, off + 1) as u16) << 8)
}

fn prom_rd32(bar0: u64, off: u32) -> u32 {
    if (off & 3) == 0 {
        rd32(bar0, NV_PROM_DATA + off)
    } else {
        (prom_rd16(bar0, off) as u32) | ((prom_rd16(bar0, off + 2) as u32) << 16)
    }
}

fn read_prom_rom(bar0: u64) -> Result<PromRomImage, String> {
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
    Ok(PromRomImage {
        pci_rom_offset,
        base_len,
        ext_off,
        img_log,
        raw,
    })
}
