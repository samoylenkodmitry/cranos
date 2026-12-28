use crate::cpu;

use super::mmio::{r8, r32, w32};

pub(super) fn rtl_phy_read(mmio: u64, reg: u8) -> Option<u16> {
    w32(mmio, 0x60, ((reg as u32) & 0x1F) << 16);
    let dl = cpu::now_nanos() + 5_000_000;
    while cpu::now_nanos() < dl {
        let v = r32(mmio, 0x60);
        if (v & 0x8000_0000) != 0 {
            return Some((v & 0xFFFF) as u16);
        }
        core::hint::spin_loop();
    }
    None
}

pub(super) fn rtl_phy_write(mmio: u64, reg: u8, val: u16) {
    w32(
        mmio,
        0x60,
        0x8000_0000 | (((reg as u32) & 0x1F) << 16) | (val as u32),
    );
    let dl = cpu::now_nanos() + 5_000_000;
    while cpu::now_nanos() < dl {
        if (r32(mmio, 0x60) & 0x8000_0000) == 0 {
            break;
        }
        core::hint::spin_loop();
    }
}

pub(super) fn rtl_gphy_ocp_read(mmio: u64, reg: u32) -> Option<u16> {
    w32(mmio, 0xB8, reg << 15);
    let dl = cpu::now_nanos() + 5_000_000;
    while cpu::now_nanos() < dl {
        let v = r32(mmio, 0xB8);
        if (v & 0x8000_0000) != 0 {
            return Some((v & 0xFFFF) as u16);
        }
        core::hint::spin_loop();
    }
    None
}

pub(super) fn rtl_gphy_ocp_write(mmio: u64, reg: u32, data: u16) {
    w32(mmio, 0xB8, 0x8000_0000 | (reg << 15) | (data as u32));
    let dl = cpu::now_nanos() + 5_000_000;
    while cpu::now_nanos() < dl {
        if (r32(mmio, 0xB8) & 0x8000_0000) == 0 {
            break;
        }
        core::hint::spin_loop();
    }
}

fn rtl_mac_ocp_read(mmio: u64, reg: u32) -> u16 {
    w32(mmio, 0xB0, reg << 15);
    (r32(mmio, 0xB0) & 0xFFFF) as u16
}

fn rtl_mac_ocp_write(mmio: u64, reg: u32, data: u16) {
    w32(mmio, 0xB0, 0x8000_0000 | (reg << 15) | (data as u32));
}

pub(super) fn rtl_mac_ocp_modify(mmio: u64, reg: u32, clear: u16, set: u16) {
    let cur = rtl_mac_ocp_read(mmio, reg);
    rtl_mac_ocp_write(mmio, reg, (cur & !clear) | set);
}

pub(super) fn rtl_eri_read(mmio: u64, addr: u32) -> u32 {
    w32(mmio, 0x74, (0xF << 12) | (addr & 0x0FFF));
    let dl = cpu::now_nanos() + 5_000_000;
    while cpu::now_nanos() < dl {
        if (r32(mmio, 0x74) & 0x8000_0000) != 0 {
            return r32(mmio, 0x70);
        }
        core::hint::spin_loop();
    }
    0
}

pub(super) fn rtl_eri_write(mmio: u64, addr: u32, byte_mask: u32, val: u32) {
    w32(mmio, 0x70, val);
    w32(
        mmio,
        0x74,
        0x8000_0000 | ((byte_mask & 0xF) << 12) | (addr & 0x0FFF),
    );
    let dl = cpu::now_nanos() + 5_000_000;
    while cpu::now_nanos() < dl {
        if (r32(mmio, 0x74) & 0x8000_0000) == 0 {
            break;
        }
        core::hint::spin_loop();
    }
}

pub(super) fn rtl_wait_ll_share_fifo_ready(mmio: u64) {
    let dl = cpu::now_nanos() + 10_000_000;
    while cpu::now_nanos() < dl {
        if (r8(mmio, 0xD3) & 0x02) != 0 {
            break;
        }
        cpu::busy_wait_us(100);
    }
}

pub(super) fn rtl_ephy_read(mmio: u64, reg: u8) -> u16 {
    w32(mmio, 0x80, ((reg as u32) & 0x1F) << 16);
    let dl = cpu::now_nanos() + 5_000_000;
    while cpu::now_nanos() < dl {
        let v = r32(mmio, 0x80);
        if (v & 0x8000_0000) != 0 {
            return (v & 0xFFFF) as u16;
        }
        core::hint::spin_loop();
    }
    0xFFFF
}

pub(super) fn rtl_ephy_write(mmio: u64, reg: u8, val: u16) {
    w32(
        mmio,
        0x80,
        0x8000_0000 | (((reg as u32) & 0x1F) << 16) | (val as u32),
    );
    let dl = cpu::now_nanos() + 5_000_000;
    while cpu::now_nanos() < dl {
        if (r32(mmio, 0x80) & 0x8000_0000) == 0 {
            break;
        }
        core::hint::spin_loop();
    }
    cpu::busy_wait_us(10);
}

pub(super) fn rtl8411b_fix_phy_down(mmio: u64) {
    const FIX_DATA: &[u16] = &[
        0xe008, 0xe00a, 0xe00c, 0xe00e, 0xe027, 0xe04f, 0xe05e, 0xe065, 0xc602, 0xbe00, 0x0000,
        0xc502, 0xbd00, 0x074c, 0xc302, 0xbb00, 0x080a, 0x6420, 0x48c2, 0x8c20, 0xc516, 0x64a4,
        0x49c0, 0xf009, 0x74a2, 0x8ca5, 0x74a0, 0xc50e, 0x9ca2, 0x1c11, 0x9ca0, 0xe006, 0x74f8,
        0x48c4, 0x8cf8, 0xc404, 0xbc00, 0xc403, 0xbc00, 0x0bf2, 0x0c0a, 0xe434, 0xd3c0, 0x49d9,
        0xf01f, 0xc526, 0x64a5, 0x1400, 0xf007, 0x0c01, 0x8ca5, 0x1c15, 0xc51b, 0x9ca0, 0xe013,
        0xc519, 0x74a0, 0x48c4, 0x8ca0, 0xc516, 0x74a4, 0x48c8, 0x48ca, 0x9ca4, 0xc512, 0x1b00,
        0x9ba0, 0x1b1c, 0x483f, 0x9ba2, 0x1b04, 0xc508, 0x9ba0, 0xc505, 0xbd00, 0xc502, 0xbd00,
        0x0300, 0x051e, 0xe434, 0xe018, 0xe092, 0xde20, 0xd3c0, 0xc50f, 0x76a4, 0x49e3, 0xf007,
        0x49c0, 0xf103, 0xc607, 0xbe00, 0xc606, 0xbe00, 0xc602, 0xbe00, 0x0c4c, 0x0c28, 0x0c2c,
        0xdc00, 0xc707, 0x1d00, 0x8de2, 0x48c1, 0xc502, 0xbd00, 0x00aa, 0xe0c0, 0xc502, 0xbd00,
        0x0132,
    ];
    for reg in (0xFC28u32..=0xFC36).step_by(2) {
        rtl_mac_ocp_write(mmio, reg, 0x0000);
    }
    cpu::busy_wait_us(3_000);
    rtl_mac_ocp_write(mmio, 0xFC26, 0x0000);
    for (i, &w) in FIX_DATA.iter().enumerate() {
        rtl_mac_ocp_write(mmio, 0xF800 + (i as u32) * 2, w);
    }
    rtl_mac_ocp_write(mmio, 0xFC26, 0x8000);
    rtl_mac_ocp_write(mmio, 0xFC2A, 0x0743);
    rtl_mac_ocp_write(mmio, 0xFC2C, 0x0801);
    rtl_mac_ocp_write(mmio, 0xFC2E, 0x0BE9);
    rtl_mac_ocp_write(mmio, 0xFC30, 0x02FD);
    rtl_mac_ocp_write(mmio, 0xFC32, 0x0C25);
    rtl_mac_ocp_write(mmio, 0xFC34, 0x00A9);
    rtl_mac_ocp_write(mmio, 0xFC36, 0x012D);
}
