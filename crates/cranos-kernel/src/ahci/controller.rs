use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_io_drivers_hotpath::{
    write_ahci_smart_report_into, write_ahci_summary_line_into,
};
use cranos_runtime::sleeping_linux::Place;

use super::port::{AhciDiskInfo, AhciPort};
use super::probe::probe_port;
use super::regs::{
    HBA_BOHC, HBA_CAP, HBA_CAP2, HBA_GHC, HBA_PI, HBA_VS, PORT_CMD, PORT_CMD_CR, PORT_CMD_FR,
    PORT_CMD_FRE, PORT_CMD_ST, PORT_IE, PORT_IS, rd32, wait_mask, wr32,
};
use crate::block;
use crate::cpu;
use crate::kprintln;
use crate::pci;
use crate::sync::SpinMutex;

struct AhciState {
    ports: Vec<AhciPort>,
    ctrls: Vec<((u8, u8, u8), u64)>,
}

static AHCI_STATE: SpinMutex<AhciState> = SpinMutex::new(AhciState {
    ports: Vec::new(),
    ctrls: Vec::new(),
});

/// Scans all PCI SATA AHCI controllers (`01:06:01`) and attaches active SATA drives read-only.
pub fn init(pml4_phys: u64) -> usize {
    let devs = pci::devices();
    let mut ports = Vec::new();
    let mut ctrls = Vec::new();
    let mut ctrl_count = 0usize;

    for d in devs {
        if d.class != 0x01 || d.subclass != 0x06 || d.prog_if != 0x01 {
            continue;
        }
        let bar5_raw = pci::pci_read32(d.bus, d.dev, d.func, 0x24);
        let abar = (bar5_raw & !0x0Fu32) as u64;
        if abar == 0 || abar == 0xFFFF_FFF0 {
            continue;
        }
        let cmd = pci::pci_read32(d.bus, d.dev, d.func, 0x04);
        pci::pci_write32(d.bus, d.dev, d.func, 0x04, cmd | 0x0406);
        cpu::set_identity_range_cache_attr(pml4_phys, abar, 8192, cpu::PAT_UC_BITS);

        let cap = rd32(abar + HBA_CAP);
        let pci = (d.bus, d.dev, d.func);
        if cap == 0 || cap == u32::MAX {
            block::did_not_start(
                Place {
                    pci,
                    sata_port: None,
                },
                "its registers do not answer",
            );
            continue;
        }
        // Enable AHCI mode without triggering HBA reset.
        let ghc = rd32(abar + HBA_GHC);
        if (ghc & (1 << 31)) == 0 {
            wr32(abar + HBA_GHC, ghc | (1 << 31));
        }
        // Perform BIOS/OS ownership handoff if controller advertises CAP2.BOH.
        let vs = rd32(abar + HBA_VS);
        if vs >= 0x0001_0200 {
            let cap2 = rd32(abar + HBA_CAP2);
            if (cap2 & 1) != 0 {
                let bohc = rd32(abar + HBA_BOHC);
                if (bohc & 1) != 0 {
                    wr32(abar + HBA_BOHC, bohc | (1 << 1));
                    let _ = wait_mask(abar + HBA_BOHC, 1, 0, 25);
                    if (rd32(abar + HBA_BOHC) & (1 << 4)) != 0 {
                        let _ = wait_mask(abar + HBA_BOHC, 1, 0, 150);
                    }
                }
            }
        }
        ctrl_count += 1;
        ctrls.push((pci, abar));
        let s64a = (cap & (1 << 31)) != 0;
        let pi = rd32(abar + HBA_PI);
        for p in 0..32u8 {
            if (pi & (1u32 << p)) != 0 {
                match probe_port(pci, abar, p, s64a) {
                    Ok(port) => ports.extend(port),
                    Err(why) => block::did_not_start(
                        Place {
                            pci,
                            sata_port: Some(p),
                        },
                        why,
                    ),
                }
            }
        }
    }

    let n = ports.len();
    if ctrl_count > 0 {
        kprintln!(
            "[ahci] Ready: {} controller(s), {} SATA drive(s)",
            ctrl_count,
            n
        );
    }
    *AHCI_STATE.lock() = AhciState { ports, ctrls };
    n
}

/// Stops all active AHCI command/FIS DMA engines and clears PCI bus-mastering across
/// every initialized SATA controller before platform reset.
pub fn shutdown() {
    let state = AHCI_STATE.lock();
    for p in &state.ports {
        let pb = p.port_base;
        wr32(pb + PORT_IE, 0);
        let cmd = rd32(pb + PORT_CMD);
        if (cmd & PORT_CMD_ST) != 0 {
            wr32(pb + PORT_CMD, cmd & !PORT_CMD_ST);
            let _ = wait_mask(pb + PORT_CMD, PORT_CMD_CR, 0, 100);
        }
        let cmd2 = rd32(pb + PORT_CMD);
        if (cmd2 & PORT_CMD_FRE) != 0 {
            wr32(pb + PORT_CMD, cmd2 & !PORT_CMD_FRE);
            let _ = wait_mask(pb + PORT_CMD, PORT_CMD_FR, 0, 100);
        }
        wr32(pb + PORT_IS, u32::MAX);
    }
    for &((bus, dev, func), abar) in &state.ctrls {
        let ghc = rd32(abar + HBA_GHC);
        wr32(abar + HBA_GHC, ghc & !(1 << 1)); // clear GHC.IE
        pci::pci_disable_bus_master(bus, dev, func);
    }
}

/// Re-initializes SATA AHCI controllers after ACPI S3 resume if any were active before sleep.
pub fn resume_after_s3(pml4_phys: u64) -> usize {
    let had_ctrls = !AHCI_STATE.lock().ctrls.is_empty();
    if !had_ctrls {
        return 0;
    }
    init(pml4_phys)
}

pub fn disk_count() -> usize {
    AHCI_STATE.lock().ports.len()
}

/// Returns PCI `(bus, dev, func)` coordinates for every kernel-claimed SATA AHCI controller.
pub fn claimed_pci_bdfs() -> Vec<(u8, u8, u8)> {
    let state = AHCI_STATE.lock();
    let mut out = Vec::with_capacity(state.ctrls.len());
    for &(loc, _) in &state.ctrls {
        out.push(loc);
    }
    out
}

pub fn disk_info(sata_idx: usize) -> Option<AhciDiskInfo> {
    let state = AHCI_STATE.lock();
    let p = state.ports.get(sata_idx)?;
    Some(AhciDiskInfo {
        pci_loc: p.pci_loc,
        port_num: p.port_num,
        serial: p.serial.clone(),
        sector_size: p.sector_size,
        total_sectors: p.total_sectors,
    })
}

pub fn read_bytes_phys(
    sata_idx: usize,
    byte_off: u64,
    dst_phys: u64,
    len: usize,
) -> Result<(), &'static str> {
    let state = AHCI_STATE.lock();
    let p = state.ports.get(sata_idx).ok_or("invalid SATA disk index")?;
    p.read_bytes_phys(byte_off, dst_phys, len)
}

pub fn read_bytes(sata_idx: usize, byte_off: u64, dst: &mut [u8]) -> Result<(), &'static str> {
    if dst.is_empty() {
        return Ok(());
    }
    read_bytes_phys(sata_idx, byte_off, dst.as_mut_ptr() as u64, dst.len())
}

pub fn smart_report() -> String {
    let state = AHCI_STATE.lock();
    let ports = &state.ports;
    if ports.is_empty() {
        return String::from("SATA AHCI: none\n");
    }
    let mut out = String::with_capacity(ports.len() * 144);
    let _ = write_ahci_smart_report_into(
        &mut out,
        ports.iter().enumerate().map(|(i, p)| p.report_view(i)),
    );
    out
}

pub fn summary_line() -> String {
    let state = AHCI_STATE.lock();
    let ports = &state.ports;
    if ports.is_empty() {
        return String::from("none");
    }
    let mut out = String::with_capacity(24 + ports.len() * 56);
    let _ = write_ahci_summary_line_into(
        &mut out,
        ports.len(),
        ports.iter().enumerate().map(|(i, p)| p.report_view(i)),
    );
    out
}
