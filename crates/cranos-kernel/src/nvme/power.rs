use cranos_runtime::nvme_recovery::{Controller, READY, Setup, shutdown_controllers_concurrent};

use crate::pci::pci_disable_bus_master;
use crate::{cpu, kprintln};

use super::state::{nvme_ctrls, nvme_ctrls_mut, nvme_starting, rd32, wr32};

/// Sends NVMe normal shutdown notification (`CC.SHN = 0b01`) to every active controller
/// simultaneously without heap allocation (safe on fault/reboot paths), waits bounded for
/// all to report `CSTS.SHST == 0b10`, and disables PCI bus-master DMA before reboot.
pub fn shutdown() {
    let ctrls = nvme_ctrls();
    shutdown_controllers_concurrent(
        ctrls,
        |c| rd32(c.bar0 + 0x14),
        |c, val| wr32(c.bar0 + 0x14, val),
        |c| rd32(c.bar0 + 0x1C),
        |c| pci_disable_bus_master(c.pci_loc.0, c.pci_loc.1, c.pci_loc.2),
        cpu::now_nanos,
        250_000_000,
    );
    let starting = nvme_starting();
    for (p, _) in starting.controllers.iter().skip(starting.added) {
        pci_disable_bus_master(p.pci_loc.0, p.pci_loc.1, p.pci_loc.2);
    }
}

/// Restores PCI configuration and re-enables every NVMe controller after ACPI S3 resume,
/// reusing existing queue DMA memory and namespace indices so mounted filesystems remain valid.
pub fn resume_after_s3() -> usize {
    let mut resumed = 0usize;
    let ctrls = nvme_ctrls_mut();
    for ctrl in ctrls.iter_mut() {
        let (bus, dev, func) = ctrl.pci_loc;
        if !ctrl.restore() {
            kprintln!(
                "[nvme] {:02x}:{:02x}.{} PCI restore failed after S3",
                bus,
                dev,
                func
            );
            continue;
        }
        ctrl.disable();
        let disable_dl = cpu::now_nanos().saturating_add(1_500_000_000);
        while (rd32(ctrl.bar0 + 0x1C) & READY) != 0 && cpu::now_nanos() < disable_dl {
            cpu::busy_wait_us(100);
        }
        ctrl.enable();
        let ready_dl = cpu::now_nanos().saturating_add(2_000_000_000);
        let mut ready = false;
        while cpu::now_nanos() < ready_dl {
            let csts = rd32(ctrl.bar0 + 0x1C);
            if (csts & READY) != 0 && csts != u32::MAX {
                ready = true;
                break;
            }
            cpu::busy_wait_us(100);
        }
        if !ready {
            kprintln!(
                "[nvme] {:02x}:{:02x}.{} failed to become ready after S3",
                bus,
                dev,
                func
            );
            continue;
        }
        let setup_dl = cpu::now_nanos().saturating_add(3_000_000_000);
        let mut ok = false;
        while cpu::now_nanos() < setup_dl {
            match ctrl.setup() {
                Setup::Done => {
                    ok = true;
                    break;
                }
                Setup::Pending => cpu::busy_wait_us(50),
                Setup::Refused(why) => {
                    kprintln!(
                        "[nvme] {:02x}:{:02x}.{} S3 resume setup refused: {}",
                        bus,
                        dev,
                        func,
                        why
                    );
                    break;
                }
            }
        }
        if ok {
            let limit_ms = ctrl.ready_limit_ms();
            ctrl.mark_resumed(limit_ms);
            resumed += 1;
        } else {
            kprintln!(
                "[nvme] {:02x}:{:02x}.{} S3 resume setup timed out",
                bus,
                dev,
                func
            );
        }
    }
    resumed
}
