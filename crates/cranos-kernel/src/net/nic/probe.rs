use alloc::boxed::Box;

use cranos_net::device::NetDevice;
use cranos_net::nic_regs::{is_e1000_pci_id, is_rtl8168_pci_id};

use crate::pci;

use super::e1000::init_e1000;
use super::rtl8168::init_rtl8168;

pub(in crate::net) fn probe_pci_nic(pml4_phys: u64, d: &pci::Device) -> Option<Box<dyn NetDevice>> {
    if is_rtl8168_pci_id(d.vendor, d.device) {
        init_rtl8168(pml4_phys, d).map(|n| Box::new(n) as Box<dyn NetDevice>)
    } else if is_e1000_pci_id(d.vendor, d.device) {
        init_e1000(pml4_phys, d).map(|n| Box::new(n) as Box<dyn NetDevice>)
    } else {
        None
    }
}
