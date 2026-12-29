use crate::cpu;

pub(super) const BOUNCE_BYTES: usize = 128 * 1024;
pub(super) const MAX_PRDT_ENTRIES: usize = 128;

// HBA Generic Host Control offsets (BAR5 / ABAR)
pub(super) const HBA_CAP: u64 = 0x00;
pub(super) const HBA_GHC: u64 = 0x04;
pub(super) const HBA_PI: u64 = 0x0C;
pub(super) const HBA_VS: u64 = 0x10;
pub(super) const HBA_CAP2: u64 = 0x24;
pub(super) const HBA_BOHC: u64 = 0x28;

// Port register offsets (base = ABAR + 0x100 + port * 0x80)
pub(super) const PORT_CLB: u64 = 0x00;
pub(super) const PORT_CLBU: u64 = 0x04;
pub(super) const PORT_FB: u64 = 0x08;
pub(super) const PORT_FBU: u64 = 0x0C;
pub(super) const PORT_IS: u64 = 0x10;
pub(super) const PORT_IE: u64 = 0x14;
pub(super) const PORT_CMD: u64 = 0x18;
pub(super) const PORT_TFD: u64 = 0x20;
pub(super) const PORT_SIG: u64 = 0x24;
pub(super) const PORT_SSTS: u64 = 0x28;
pub(super) const PORT_SERR: u64 = 0x30;
pub(super) const PORT_CI: u64 = 0x38;

pub(super) const PORT_CMD_ST: u32 = 1 << 0;
pub(super) const PORT_CMD_SUD: u32 = 1 << 1;
pub(super) const PORT_CMD_POD: u32 = 1 << 2;
pub(super) const PORT_CMD_FRE: u32 = 1 << 4;
pub(super) const PORT_CMD_FR: u32 = 1 << 14;
pub(super) const PORT_CMD_CR: u32 = 1 << 15;
pub(super) const PORT_CMD_ALPE: u32 = 1 << 26;
pub(super) const PORT_CMD_ASP: u32 = 1 << 27;
pub(super) const PORT_CMD_ICC: u32 = 0xF << 28;
pub(super) const PORT_CMD_ICC_ACTIVE: u32 = 1 << 28;
pub(super) const PORT_IS_TFES: u32 = 1 << 30;

pub(super) const ATA_CMD_IDENTIFY: u8 = 0xEC;
pub(super) const ATA_CMD_READ_DMA: u8 = 0xC8;
pub(super) const ATA_CMD_READ_DMA_EXT: u8 = 0x25;
pub(super) const ATA_CMD_SMART: u8 = 0xB0;
pub(super) const ATA_SMART_READ_DATA: u8 = 0xD0;

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct HbaCmdHeader {
    pub(super) flags_prdtl: u32, // bits 0..4 CFL, 6 W, 16..31 PRDTL
    pub(super) prdbc: u32,
    pub(super) ctba: u32,
    pub(super) ctbau: u32,
    pub(super) rsvd: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct HbaPrdtEntry {
    pub(super) dba: u32,
    pub(super) dbau: u32,
    pub(super) rsvd: u32,
    pub(super) dbc: u32, // byte count - 1 (bit 0 must be 1 -> even byte count)
}

#[inline]
pub(super) fn rd32(addr: u64) -> u32 {
    unsafe { (addr as *const u32).read_volatile() }
}

#[inline]
pub(super) fn wr32(addr: u64, val: u32) {
    unsafe { (addr as *mut u32).write_volatile(val) };
}

pub(super) fn wait_mask(addr: u64, mask: u32, want: u32, timeout_ms: u64) -> bool {
    let dl = cpu::now_nanos() + timeout_ms * 1_000_000;
    while cpu::now_nanos() < dl {
        if (rd32(addr) & mask) == want {
            return true;
        }
        core::hint::spin_loop();
    }
    (rd32(addr) & mask) == want
}
