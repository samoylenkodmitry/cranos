//! Pure PCI device ID classification and link-status register decoders for bare-metal
//! Realtek RTL8168/8125 and Intel e1000 Ethernet controllers.

/// Realtek PCI vendor identifier.
pub const PCI_VENDOR_REALTEK: u16 = 0x10EC;
/// Intel PCI vendor identifier.
pub const PCI_VENDOR_INTEL: u16 = 0x8086;
/// Number of descriptors in each NIC RX and TX DMA ring.
pub const RING_SIZE: usize = 256;
/// Stride in bytes between RTL8168 RX DMA buffers.
pub const RTL_RX_BUF_STRIDE: usize = 16384;
/// RTL8168 RX buffer size limit matching Linux `r8169` (`SZ_16K - 1`).
pub const RTL_RX_BUF_LIMIT: u32 = 0x3FFF;
/// Maximum queued TX descriptors before ringing the hardware doorbell.
pub const TX_DOORBELL_BATCH: usize = 16;

/// Realtek RTL8168/8125 hardware DMA descriptor layout.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RtlDesc {
    /// Control flags (`OWN`, `EOR`, `FS`, `LS`) and frame length.
    pub opts1: u32,
    /// VLAN / checksum offload control flags.
    pub opts2: u32,
    /// 64-bit physical DMA buffer address.
    pub addr: u64,
}

/// Intel e1000 legacy hardware RX DMA descriptor layout.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct E1000RxDesc {
    /// 64-bit physical RX buffer address.
    pub addr: u64,
    /// Received packet length in bytes.
    pub length: u16,
    /// Hardware packet checksum.
    pub checksum: u16,
    /// Descriptor status bits (`DD`, `EOP`, ...).
    pub status: u8,
    /// Hardware error flags.
    pub errors: u8,
    /// VLAN tag field.
    pub special: u16,
}

/// Intel e1000 legacy hardware TX DMA descriptor layout.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct E1000TxDesc {
    /// 64-bit physical TX buffer address.
    pub addr: u64,
    /// Packet length in bytes.
    pub length: u16,
    /// Checksum offset.
    pub cso: u8,
    /// Command bits (`EOP`, `IFCS`, `RS`, ...).
    pub cmd: u8,
    /// Completion status bits (`DD`).
    pub status: u8,
    /// Checksum start.
    pub css: u8,
    /// Special VLAN field.
    pub special: u16,
}

/// Returns `true` when `(vendor, device)` identifies a supported Realtek RTL8168/8169/8136/8125 NIC.
pub const fn is_rtl8168_pci_id(vendor: u16, device: u16) -> bool {
    vendor == PCI_VENDOR_REALTEK
        && matches!(
            device,
            0x8168 | 0x8169 | 0x8161 | 0x8162 | 0x8136 | 0x8125 | 0x8126
        )
}

/// Returns `true` when `(vendor, device)` identifies a supported Intel e1000/e1000e NIC.
pub const fn is_e1000_pci_id(vendor: u16, device: u16) -> bool {
    vendor == PCI_VENDOR_INTEL
        && matches!(device, 0x100E | 0x100F | 0x1004 | 0x100C | 0x10D3 | 0x10EA)
}

/// Decodes Realtek RTL8168 PHY status register (`0x6C`) into `(link_up, speed_mbps, full_duplex)`.
pub const fn decode_rtl8168_link_status(phy_status: u8) -> (bool, u32, bool) {
    let up = (phy_status & 0x02) != 0;
    let mbps = if (phy_status & 0x10) != 0 {
        1000
    } else if (phy_status & 0x08) != 0 {
        100
    } else if (phy_status & 0x04) != 0 {
        10
    } else {
        0
    };
    let full = (phy_status & 0x01) != 0;
    (up, mbps, full)
}

/// Decodes Intel e1000 `STATUS` register (`0x0008`) into `(link_up, speed_mbps, full_duplex)`.
pub const fn decode_e1000_link_status(status_reg: u32) -> (bool, u32, bool) {
    let up = (status_reg & 0x02) != 0;
    let mbps = match (status_reg >> 6) & 0x3 {
        2 | 3 => 1000,
        1 => 100,
        _ => 10,
    };
    let full = (status_reg & 0x01) != 0;
    (up, mbps, full)
}
