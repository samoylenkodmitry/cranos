mod controller;
mod generic;
mod hid;
mod pci_ring;
mod usb_net;

pub(super) use controller::{
    HUB_CHANGES_AT, Hub, HubChanges, HubTarget, MAX_HUB_DEPTH, MAX_PORTS_TRACKED, ProbeOutcome,
    UsbDeviceBindCtx, UsbDeviceMeta, UsbRoute, XhciController,
};
pub use controller::{UsbDeviceInfo, format_port};
pub(super) use generic::{
    GenericUsbDevice, GenericUsbEp, GenericUsbIface, complete_generic_in_on_ifaces,
    trb_to_xfer_event, xfer_event_to_trb,
};
pub use generic::{GenericUsbSummary, GenericUvcCameraSummary};
pub(super) use hid::{HID_IN_SLOTS, HidDevice, HidKind, Lights};
pub(super) use pci_ring::{
    EVENT_RING_LEN, ErstEntry, PciXhci, RING_LEN, TRB_TYPE_ADDRESS_DEVICE, TRB_TYPE_CMD_COMPLETION,
    TRB_TYPE_CONFIGURE_EP, TRB_TYPE_DATA, TRB_TYPE_DISABLE_SLOT, TRB_TYPE_ENABLE_SLOT,
    TRB_TYPE_EVALUATE_CONTEXT, TRB_TYPE_NORMAL, TRB_TYPE_RESET_EP, TRB_TYPE_SET_TR_DEQ,
    TRB_TYPE_SETUP, TRB_TYPE_STATUS, TRB_TYPE_STOP_EP, TRB_TYPE_TRANSFER_EVENT, TrbRing,
    find_all_xhci_pci, make_setup, route_intel_xhci_ports,
};
pub use usb_net::AdbDeviceInfo;
pub(super) use usb_net::{
    ADB_BOUNCE_BYTES, ADB_IN_XFER_BYTES, ADB_OUT_DMA_OFFSET, AdbDevice, NCM_RX_SLOTS,
    NCM_SLOT_BYTES, NCM_TX_SLOTS, NcmDevice,
};
