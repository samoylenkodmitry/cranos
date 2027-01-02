use crate::sync::SpinMutex;
use cranos_x86::pci::pci_class_name;

use super::config::pci_read32;
use super::scan::{self, Device};

impl Device {
    pub fn class_name(&self) -> &'static str {
        pci_class_name(self.class, self.subclass, self.prog_if)
    }
}

pub(crate) fn devices() -> &'static [Device] {
    discover(None).0
}

pub(crate) fn discover(roots: Option<[u8; 8]>) -> (&'static [Device], usize) {
    type Inventory = (&'static [Device], usize);
    static INVENTORY: SpinMutex<Option<Inventory>> = SpinMutex::new(None);
    *INVENTORY.lock().get_or_insert_with(|| {
        let (devices, buses) = scan::enumerate(roots, pci_read32);
        (devices.leak(), buses)
    })
}
