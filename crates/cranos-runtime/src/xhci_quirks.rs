//! PCI quirk predicates for xHCI host controllers.

/// Intel PCI vendor ID.
pub const PCI_VENDOR_INTEL: u16 = 0x8086;
/// Sony PCI subsystem vendor ID for the VAIO quirk exclusion (`104d:90a8`).
pub const PCI_SUBSYS_VENDOR_SONY: u16 = 0x104D;
/// Sony VAIO subsystem device ID excluded from Intel xHCI port switching (`104d:90a8`).
pub const PCI_SUBSYS_DEVICE_SONY_VAIO_EXCLUSION: u16 = 0x90A8;

/// PCI identity fields of an xHCI host controller used for quirk checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XhciPciId {
    pub vendor: u16,
    pub device: u16,
    pub subsystem_vendor: u16,
    pub subsystem_device: u16,
}

/// Returns `true` when an Intel 7/8/9-series PCH xHCI controller should have its
/// switchable USB2/USB3 ports routed away from a companion Intel EHCI controller.
///
/// Mirrors Linux `usb_is_intel_switchable_xhci` / `usb_enable_intel_xhci_ports`
/// (`drivers/usb/host/pci-quirks.c`):
/// - Matches Panther Point (`0x1E31`), Lynx Point (`0x8C31`, `0x8CB1`), and
///   Lynx/Wildcat Point-LP (`0x9C31`, `0x9CB1`) under Intel vendor `0x8086`.
/// - Requires an Intel EHCI companion controller (`8086`, class `0C:03:20`) on the bus.
/// - Excludes Sony VAIO subsystem `104d:90a8`, where switching breaks EHCI-routed devices.
pub fn should_route_intel_xhci_ports(id: XhciPciId, has_intel_ehci_companion: bool) -> bool {
    if !has_intel_ehci_companion || id.vendor != PCI_VENDOR_INTEL {
        return false;
    }
    if id.subsystem_vendor == PCI_SUBSYS_VENDOR_SONY
        && id.subsystem_device == PCI_SUBSYS_DEVICE_SONY_VAIO_EXCLUSION
    {
        return false;
    }
    matches!(id.device, 0x1E31 | 0x8C31 | 0x8CB1 | 0x9C31 | 0x9CB1)
}
