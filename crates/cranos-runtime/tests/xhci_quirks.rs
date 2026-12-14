use cranos_runtime::xhci_quirks::{
    should_route_intel_xhci_ports, XhciPciId, PCI_SUBSYS_DEVICE_SONY_VAIO_EXCLUSION,
    PCI_SUBSYS_VENDOR_SONY, PCI_VENDOR_INTEL,
};

#[test]
fn intel_switchable_pch_ids_route_only_with_ehci_companion() {
    for device in [0x1E31, 0x8C31, 0x8CB1, 0x9C31, 0x9CB1] {
        let id = XhciPciId {
            vendor: PCI_VENDOR_INTEL,
            device,
            subsystem_vendor: PCI_VENDOR_INTEL,
            subsystem_device: 0x7270,
        };
        assert!(
            should_route_intel_xhci_ports(id, true),
            "expected Intel PCH 8086:{device:04x} with EHCI companion to route"
        );
        assert!(
            !should_route_intel_xhci_ports(id, false),
            "expected Intel PCH 8086:{device:04x} without EHCI companion to skip routing"
        );
    }
}

#[test]
fn sony_vaio_subsystem_104d_90a8_is_excluded() {
    let excluded = XhciPciId {
        vendor: PCI_VENDOR_INTEL,
        device: 0x1E31,
        subsystem_vendor: PCI_SUBSYS_VENDOR_SONY,
        subsystem_device: PCI_SUBSYS_DEVICE_SONY_VAIO_EXCLUSION,
    };
    assert!(!should_route_intel_xhci_ports(excluded, true));

    let other_sony = XhciPciId {
        subsystem_device: 0x90A9,
        ..excluded
    };
    assert!(should_route_intel_xhci_ports(other_sony, true));
}

#[test]
fn non_intel_and_modern_intel_controllers_never_route() {
    let cases = [
        XhciPciId {
            vendor: 0x1022, // AMD Matisse xHCI
            device: 0x149C,
            subsystem_vendor: 0x1022,
            subsystem_device: 0x149C,
        },
        XhciPciId {
            vendor: 0x1B21, // ASMedia
            device: 0x1242,
            subsystem_vendor: 0x1B21,
            subsystem_device: 0x1242,
        },
        XhciPciId {
            vendor: 0x10DE, // non-Intel with matching device number
            device: 0x1E31,
            subsystem_vendor: 0x10DE,
            subsystem_device: 0x1E31,
        },
        XhciPciId {
            vendor: PCI_VENDOR_INTEL,
            device: 0xA36D, // Cannon Point (no EHCI port switch registers)
            subsystem_vendor: PCI_VENDOR_INTEL,
            subsystem_device: 0x7270,
        },
    ];
    for id in cases {
        assert!(!should_route_intel_xhci_ports(id, true));
        assert!(!should_route_intel_xhci_ports(id, false));
    }
}
