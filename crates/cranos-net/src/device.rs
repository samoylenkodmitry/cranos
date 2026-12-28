//! Hardware-agnostic network device trait, deferred cross-core RX ring, lock-free PCI BDF
//! registry, UI link summaries, and an in-memory simulated NIC for host integration tests.

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

pub use cranos_runtime::net_iface::{
    EgressRoute, IfaceId, Ipv4Lease, LinkKind, NetRouter, UdpDatagram, UdpSubId,
};
pub use cranos_runtime::net_irq::{ArmOutcome, IrqMode, NicIrqStats};

/// Standard Ethernet receive/transmit frame buffer capacity in bytes.
pub const BUF_SIZE: usize = 2048;
/// Default bare-metal HTTP/1.1 management and OpenAI-compatible API port.
pub const API_PORT: u16 = 8080;
/// Default RFB/VNC remote framebuffer port.
pub const VNC_PORT: u16 = 5900;
/// Default CranVR TCP control channel port.
pub const CRANVR_PORT: u16 = 9950;
/// Default CranVR UDP media transport port.
pub const CRANVR_MEDIA_PORT: u16 = 9951;
/// Standard IPv4 Ethernet TCP maximum segment size.
pub const TCP_MSS: usize = 1460;
/// Maximum concurrent inbound API/VNC/CranVR TCP connections.
pub const MAX_TCP_CONNS: usize = 24;
/// Maximum queued CranVR TCP control events before backpressure drops.
pub const MAX_VR_EVENTS: usize = 1024;
/// Maximum queued datagrams per UDP subscription.
pub const MAX_UDP_SUB_QUEUE: usize = 512;
/// Maximum buffered outbound TCP bytes per CranVR control connection.
pub const VR_TCP_MAX_TX_BUF: usize = 4 * 1024 * 1024;
/// Fixed capacity of the cross-core AP-to-BSP deferred RX ring.
pub const DEFERRED_HOST_RX_CAP: usize = 64;

/// Narrow hardware-independent network interface contract implemented by bare-metal Ethernet/Wi-Fi
/// drivers and simulated host test devices.
pub trait NetDevice: Send {
    /// Human-readable driver identifier (for logs, status JSON, and diagnostics).
    fn driver_name(&self) -> &'static str;
    /// Physical medium kind (`Ethernet` or `Wifi`).
    fn link_kind(&self) -> LinkKind;
    /// PCI `(bus, device, function)` location, or `(0, 0, 0)` for non-PCI devices.
    fn pci_loc(&self) -> (u8, u8, u8);
    /// PCI `(vendor_id, device_id)`, or `(0, 0)` for non-PCI devices.
    fn pci_ids(&self) -> (u16, u16);
    /// Primary MMIO BAR physical/virtual base address, or `0` for non-MMIO devices.
    fn mmio_base(&self) -> u64;
    /// 6-byte IEEE 802 MAC address.
    fn mac(&self) -> [u8; 6];
    /// Returns `(link_up, speed_mbps, full_duplex)`.
    fn link_status(&self) -> (bool, u32, bool);
    /// Monotonic counter incremented when the link re-associates or changes network identity.
    fn link_epoch(&self) -> u64 {
        0
    }
    /// Enables or disables promiscuous L2 receive filtering.
    fn set_promisc(&self, enable: bool);
    /// Transmits one raw Ethernet frame immediately.
    fn send_frame(&mut self, frame: &[u8]) -> bool;
    /// Queues one raw Ethernet frame for batched doorbell flush via [`Self::flush_tx`].
    fn send_frame_queued(&mut self, frame: &[u8]) -> bool {
        self.send_frame(frame)
    }
    /// Flushes any batched outbound frames queued via [`Self::send_frame_queued`].
    fn flush_tx(&mut self) {}
    /// Receives the next pending Ethernet frame into `out`, returning its length.
    fn recv_frame(&mut self, out: &mut [u8]) -> Option<usize>;
    /// Returns cumulative `(tx_packets, rx_packets)` counters.
    fn counters(&self) -> (u64, u64);
    /// Returns NIC RX interrupt mode and wakeup telemetry.
    fn irq_stats(&self) -> NicIrqStats {
        NicIrqStats::default()
    }
    /// Arms RX interrupts prior to CPU idle sleep; returns `RxAlreadyPending` if a frame is ready.
    fn arm_rx_irq_for_idle(&mut self) -> ArmOutcome {
        ArmOutcome::NotCapable
    }
    /// Disarms RX interrupts upon CPU wakeup, returning `true` if this NIC caused the wake.
    fn disarm_rx_irq_on_wake(&mut self, _irq_fired: bool) -> bool {
        false
    }
    /// Masks RX interrupts prior to system suspend.
    fn suspend_rx_irq(&mut self) {}
    /// Quiesces DMA rings and clears bus-mastering prior to suspend or reboot.
    fn shutdown_dma(&self);
    /// Re-initializes DMA rings after ACPI S3 resume using the preserved ring memory.
    fn resume_dma(&mut self, _pml4_phys: u64) -> bool {
        false
    }
}

/// Interface-bound IPv4 TCP 6-tuple with resolved peer MAC address.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TcpTuple {
    /// Interface carrying this connection.
    pub iface: IfaceId,
    /// Local IPv4 address.
    pub local_ip: [u8; 4],
    /// Local TCP port.
    pub local_port: u16,
    /// Peer Ethernet MAC address (or next-hop gateway MAC).
    pub peer_mac: [u8; 6],
    /// Remote peer IPv4 address.
    pub peer_ip: [u8; 4],
    /// Remote peer TCP port.
    pub peer_port: u16,
}

/// Inbound IPv4 TCP control events delivered to the CranVR host.
#[allow(clippy::enum_variant_names)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VrNetEvent {
    /// A new CranVR TCP control connection was accepted.
    TcpAccepted {
        /// Interface on which the peer connected.
        iface: IfaceId,
        /// Physical medium kind of `iface`.
        link_kind: LinkKind,
        /// Monotonic connection identifier.
        conn_id: u32,
        /// Peer IPv4 address.
        peer_ip: [u8; 4],
        /// Peer Ethernet MAC address.
        peer_mac: [u8; 6],
    },
    /// Payload bytes received on an established CranVR TCP connection.
    TcpData {
        /// Connection identifier.
        conn_id: u32,
        /// Received stream bytes.
        data: Vec<u8>,
    },
    /// An established CranVR TCP connection closed or reset.
    TcpClosed {
        /// Connection identifier.
        conn_id: u32,
    },
}

/// Human-readable interface status snapshot for the desktop system UI.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InterfaceUiSummary {
    /// Logical interface name (`eth0`, `wlan0`, ...).
    pub name: String,
    /// Driver identifier string.
    pub driver: String,
    /// Physical medium name (`ethernet` or `wifi`).
    pub kind: &'static str,
    /// Whether the physical link is up.
    pub link_up: bool,
    /// Link speed in Mbps.
    pub speed_mbps: u32,
    /// Formatted IPv4 address.
    pub ip: String,
    /// Formatted default gateway IPv4 address.
    pub gw: String,
    /// Formatted colon-separated MAC address.
    pub mac: String,
}

/// Primary desktop network link state shown in the shell status bar.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DesktopLink {
    /// `true` when the active primary interface is wireless.
    pub wireless: bool,
    /// `true` when the primary interface physical link is up.
    pub up: bool,
    /// Configured routable IPv4 address, if any.
    pub address: Option<[u8; 4]>,
}

/// Bounded fixed-frame FIFO buffer holding frames received on an AP for later BSP dispatch.
pub struct DeferredRxQueue {
    frames: Box<[[u8; BUF_SIZE]]>,
    lens: [u16; DEFERRED_HOST_RX_CAP],
    ifaces: [IfaceId; DEFERRED_HOST_RX_CAP],
    head: usize,
    tail: usize,
    count: usize,
}

impl Default for DeferredRxQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl DeferredRxQueue {
    /// Allocates an empty deferred RX queue with fixed capacity [`DEFERRED_HOST_RX_CAP`].
    pub fn new() -> Self {
        Self {
            frames: vec![[0u8; BUF_SIZE]; DEFERRED_HOST_RX_CAP].into_boxed_slice(),
            lens: [0; DEFERRED_HOST_RX_CAP],
            ifaces: [IfaceId(0); DEFERRED_HOST_RX_CAP],
            head: 0,
            tail: 0,
            count: 0,
        }
    }

    /// Returns the number of queued frames.
    pub fn len(&self) -> usize {
        self.count
    }

    /// Returns `true` when no frames are queued.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Returns `true` when the queue has reached capacity.
    pub fn is_full(&self) -> bool {
        self.count >= DEFERRED_HOST_RX_CAP
    }

    /// Appends one frame tagged with `iface`; returns `false` if full or oversized.
    pub fn push(&mut self, iface: IfaceId, frame: &[u8]) -> bool {
        if self.count >= DEFERRED_HOST_RX_CAP || frame.len() > BUF_SIZE {
            return false;
        }
        self.frames[self.tail][..frame.len()].copy_from_slice(frame);
        self.lens[self.tail] = frame.len() as u16;
        self.ifaces[self.tail] = iface;
        self.tail = (self.tail + 1) % DEFERRED_HOST_RX_CAP;
        self.count += 1;
        true
    }

    /// Pops the oldest queued frame into `out`, returning `(iface, copied_len)`.
    pub fn pop_into(&mut self, out: &mut [u8]) -> Option<(IfaceId, usize)> {
        if self.count == 0 {
            return None;
        }
        let iface = self.ifaces[self.head];
        let len = (self.lens[self.head] as usize).min(out.len());
        out[..len].copy_from_slice(&self.frames[self.head][..len]);
        self.head = (self.head + 1) % DEFERRED_HOST_RX_CAP;
        self.count -= 1;
        Some((iface, len))
    }
}

/// Lock-free fixed-capacity registry of PCI `(bus, dev, func)` locations claimed by active NICs.
pub struct BdfRegistry {
    slots: [AtomicU32; 8],
}

impl Default for BdfRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl BdfRegistry {
    /// Creates an empty lock-free BDF registry suitable for `static` storage.
    pub const fn new() -> Self {
        Self {
            slots: [const { AtomicU32::new(0) }; 8],
        }
    }

    /// Records a non-zero PCI `(bus, dev, func)` tuple if not already present.
    pub fn record(&self, loc: (u8, u8, u8)) {
        if loc == (0, 0, 0) {
            return;
        }
        let encoded = 0x8000_0000u32
            | (u32::from(loc.0) << 8)
            | (u32::from(loc.1 & 0x1F) << 3)
            | u32::from(loc.2 & 0x07);
        for slot in &self.slots {
            let cur = slot.load(Ordering::Acquire);
            if cur == encoded {
                return;
            }
            if cur == 0
                && slot
                    .compare_exchange(0, encoded, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            {
                return;
            }
        }
    }

    /// Returns a deduplicated list of all recorded PCI `(bus, dev, func)` locations.
    pub fn list(&self) -> Vec<(u8, u8, u8)> {
        let mut out = Vec::with_capacity(self.slots.len());
        for slot in &self.slots {
            let raw = slot.load(Ordering::Acquire);
            if (raw & 0x8000_0000) != 0 {
                let loc = (
                    ((raw >> 8) & 0xFF) as u8,
                    ((raw >> 3) & 0x1F) as u8,
                    (raw & 0x07) as u8,
                );
                if !out.contains(&loc) {
                    out.push(loc);
                }
            }
        }
        out
    }
}

/// Pure in-memory simulated [`NetDevice`] for deterministic host testing of L2/L3/L4 flows.
pub struct MemNetDevice {
    driver: &'static str,
    kind: LinkKind,
    mac: [u8; 6],
    pci_loc: (u8, u8, u8),
    pci_ids: (u16, u16),
    link_up: bool,
    speed_mbps: u32,
    full_duplex: bool,
    epoch: u64,
    promisc: AtomicBool,
    rx_queue: VecDeque<Vec<u8>>,
    tx_queue: VecDeque<Vec<u8>>,
    tx_packets: u64,
    rx_packets: u64,
    flushes: u64,
}

impl MemNetDevice {
    /// Creates an in-memory Ethernet device with `mac` and link up at `1000` Mbps full duplex.
    pub fn new(driver: &'static str, kind: LinkKind, mac: [u8; 6]) -> Self {
        Self {
            driver,
            kind,
            mac,
            pci_loc: (0, 3, 0),
            pci_ids: (0x8086, 0x100E),
            link_up: true,
            speed_mbps: 1000,
            full_duplex: true,
            epoch: 0,
            promisc: AtomicBool::new(false),
            rx_queue: VecDeque::new(),
            tx_queue: VecDeque::new(),
            tx_packets: 0,
            rx_packets: 0,
            flushes: 0,
        }
    }

    /// Injects an inbound raw Ethernet frame into the device's RX queue.
    pub fn push_rx(&mut self, frame: Vec<u8>) {
        self.rx_queue.push_back(frame);
    }

    /// Pops the oldest transmitted raw Ethernet frame captured from the device's TX queue.
    pub fn pop_tx(&mut self) -> Option<Vec<u8>> {
        self.tx_queue.pop_front()
    }

    /// Returns the number of captured TX frames waiting in the queue.
    pub fn tx_len(&self) -> usize {
        self.tx_queue.len()
    }

    /// Returns `true` if promiscuous mode is currently enabled.
    pub fn is_promisc(&self) -> bool {
        self.promisc.load(Ordering::Acquire)
    }

    /// Updates simulated link state and increments `link_epoch` when `bump_epoch` is set.
    pub fn set_link(&mut self, up: bool, speed_mbps: u32, full_duplex: bool, bump_epoch: bool) {
        self.link_up = up;
        self.speed_mbps = speed_mbps;
        self.full_duplex = full_duplex;
        if bump_epoch {
            self.epoch = self.epoch.wrapping_add(1);
        }
    }

    /// Returns the number of explicit `flush_tx` calls observed.
    pub fn flush_count(&self) -> u64 {
        self.flushes
    }
}

impl NetDevice for MemNetDevice {
    fn driver_name(&self) -> &'static str {
        self.driver
    }

    fn link_kind(&self) -> LinkKind {
        self.kind
    }

    fn pci_loc(&self) -> (u8, u8, u8) {
        self.pci_loc
    }

    fn pci_ids(&self) -> (u16, u16) {
        self.pci_ids
    }

    fn mmio_base(&self) -> u64 {
        0
    }

    fn mac(&self) -> [u8; 6] {
        self.mac
    }

    fn link_status(&self) -> (bool, u32, bool) {
        (self.link_up, self.speed_mbps, self.full_duplex)
    }

    fn link_epoch(&self) -> u64 {
        self.epoch
    }

    fn set_promisc(&self, enable: bool) {
        self.promisc.store(enable, Ordering::Release);
    }

    fn send_frame(&mut self, frame: &[u8]) -> bool {
        if frame.len() > BUF_SIZE {
            return false;
        }
        self.tx_queue.push_back(frame.to_vec());
        self.tx_packets += 1;
        true
    }

    fn flush_tx(&mut self) {
        self.flushes += 1;
    }

    fn recv_frame(&mut self, out: &mut [u8]) -> Option<usize> {
        let frame = self.rx_queue.pop_front()?;
        let n = frame.len().min(out.len());
        out[..n].copy_from_slice(&frame[..n]);
        self.rx_packets += 1;
        Some(n)
    }

    fn counters(&self) -> (u64, u64) {
        (self.tx_packets, self.rx_packets)
    }

    fn shutdown_dma(&self) {}
}
