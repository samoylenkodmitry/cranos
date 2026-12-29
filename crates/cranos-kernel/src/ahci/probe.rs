use alloc::string::String;

use cranos_runtime::disk_look::{SataPort, sata_port};
use cranos_runtime::kernel_io_drivers_hotpath::decode_ata_identify_string_into;

use super::dma::issue_fis_read;
use super::port::AhciPort;
use super::regs::{
    ATA_CMD_IDENTIFY, BOUNCE_BYTES, PORT_CLB, PORT_CLBU, PORT_CMD, PORT_CMD_ALPE, PORT_CMD_ASP,
    PORT_CMD_CR, PORT_CMD_FR, PORT_CMD_FRE, PORT_CMD_ICC, PORT_CMD_ICC_ACTIVE, PORT_CMD_POD,
    PORT_CMD_ST, PORT_CMD_SUD, PORT_FB, PORT_FBU, PORT_IE, PORT_IS, PORT_SERR, PORT_SIG, PORT_SSTS,
    PORT_TFD, rd32, wait_mask, wr32,
};
use crate::kprintln;
use crate::mem;

fn ata_swap_string(words: &[u16]) -> String {
    let mut out = String::new();
    decode_ata_identify_string_into(words, &mut out);
    out
}

pub(super) fn probe_port(
    pci_loc: (u8, u8, u8),
    abar: u64,
    port_num: u8,
    s64a: bool,
) -> Result<Option<AhciPort>, &'static str> {
    let pb = abar + 0x100 + (port_num as u64) * 0x80;
    let device = || sata_port(rd32(pb + PORT_SSTS), rd32(pb + PORT_SIG));
    if device() == SataPort::Asleep {
        // The port keeps the connection awake from now on.
        let cmd = rd32(pb + PORT_CMD) & !(PORT_CMD_ICC | PORT_CMD_ALPE | PORT_CMD_ASP);
        wr32(
            pb + PORT_CMD,
            cmd | PORT_CMD_ICC_ACTIVE | PORT_CMD_SUD | PORT_CMD_POD,
        );
        let _ = wait_mask(pb + PORT_SSTS, 0xF00, 0x100, 100);
    }
    if device() == SataPort::NoDisk {
        return Ok(None);
    }

    // Stop any running UEFI command engine cleanly before replacing DMA tables.
    let mut cmd = rd32(pb + PORT_CMD);
    if (cmd & (PORT_CMD_ST | PORT_CMD_CR)) != 0 {
        cmd &= !PORT_CMD_ST;
        wr32(pb + PORT_CMD, cmd);
        if !wait_mask(pb + PORT_CMD, PORT_CMD_CR, 0, 500) {
            return Err("the port does not stop its commands");
        }
    }
    if (cmd & (PORT_CMD_FRE | PORT_CMD_FR)) != 0 {
        cmd &= !PORT_CMD_FRE;
        wr32(pb + PORT_CMD, cmd);
        if !wait_mask(pb + PORT_CMD, PORT_CMD_FR, 0, 500) {
            return Err("the port does not stop its answers");
        }
    }

    let memory = |bytes| mem::alloc_dma_zeroed(bytes, 4096).ok_or("CranOS has no memory for it");
    let clb_phys = memory(4096)?;
    let fb_phys = memory(4096)?;
    let ctba_phys = memory(4096)?;
    let bounce_phys = memory(BOUNCE_BYTES)?;
    if !s64a
        && (clb_phys >= 0x1_0000_0000
            || fb_phys >= 0x1_0000_0000
            || ctba_phys >= 0x1_0000_0000
            || bounce_phys >= 0x1_0000_0000)
    {
        return Err("the controller cannot use this memory");
    }

    wr32(pb + PORT_CLB, clb_phys as u32);
    wr32(pb + PORT_CLBU, (clb_phys >> 32) as u32);
    wr32(pb + PORT_FB, fb_phys as u32);
    wr32(pb + PORT_FBU, (fb_phys >> 32) as u32);
    wr32(pb + PORT_IE, 0);
    wr32(pb + PORT_SERR, 0xFFFF_FFFF);
    wr32(pb + PORT_IS, 0xFFFF_FFFF);

    let mut start_cmd = rd32(pb + PORT_CMD) | PORT_CMD_FRE | PORT_CMD_SUD | PORT_CMD_POD;
    wr32(pb + PORT_CMD, start_cmd);
    let _ = wait_mask(pb + PORT_CMD, PORT_CMD_FR, PORT_CMD_FR, 200);
    let is_free = wait_mask(pb + PORT_TFD, 0x88, 0, 500);
    // The signature of a device that the firmware did not use arrives here.
    match device() {
        // The device can let its connection sleep again. The next command wakes it.
        SataPort::Disk | SataPort::Asleep if is_free => {}
        SataPort::NoDisk => return Ok(None),
        _ => return Err("the port has no working device"),
    }
    start_cmd |= PORT_CMD_ST;
    wr32(pb + PORT_CMD, start_cmd);

    let mut id_fis = [0u8; 20];
    id_fis[0] = 0x27;
    id_fis[1] = 0x80;
    id_fis[2] = ATA_CMD_IDENTIFY;
    issue_fis_read(pb, clb_phys, ctba_phys, &id_fis, bounce_phys, 512, 2000)?;

    let mut words = [0u16; 256];
    unsafe {
        let raw = core::slice::from_raw_parts(bounce_phys as *const u8, 512);
        for i in 0..256 {
            words[i] = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
        }
    }
    let serial = ata_swap_string(&words[10..=19]);
    let model = ata_swap_string(&words[27..=46]);
    let firmware = ata_swap_string(&words[23..=26]);
    let lba48 = (words[83] & (1 << 10)) != 0;
    let total_sectors = if lba48 {
        (words[100] as u64)
            | ((words[101] as u64) << 16)
            | ((words[102] as u64) << 32)
            | ((words[103] as u64) << 48)
    } else {
        (words[60] as u64) | ((words[61] as u64) << 16)
    };
    if total_sectors == 0 {
        return Err("the disk has no sectors");
    }
    let sector_size = if (words[106] & 0xC000) == 0x4000 && (words[106] & (1 << 12)) != 0 {
        let wps = ((words[117] as u32) | ((words[118] as u32) << 16)) as usize;
        let bytes = wps.saturating_mul(2);
        if bytes.is_power_of_two() && (512..=4096).contains(&bytes) {
            bytes
        } else {
            512
        }
    } else {
        512
    };
    let is_ssd = words[217] == 1;
    let smart_enabled = (words[82] & 1) != 0 && (words[85] & 1) != 0;

    let gib = total_sectors.saturating_mul(sector_size as u64) / (1024 * 1024 * 1024);
    kprintln!(
        "[ahci] {:02x}:{:02x}.{} port{} '{}' ({} GiB, {}B sec, lba48={}, {})",
        pci_loc.0,
        pci_loc.1,
        pci_loc.2,
        port_num,
        model,
        gib,
        sector_size,
        lba48,
        if is_ssd { "SSD" } else { "HDD" }
    );

    Ok(Some(AhciPort {
        pci_loc,
        port_num,
        port_base: pb,
        s64a,
        lba48,
        smart_enabled,
        is_ssd,
        serial,
        model,
        firmware,
        sector_size,
        total_sectors,
        clb_phys,
        ctba_phys,
        bounce_phys,
    }))
}
