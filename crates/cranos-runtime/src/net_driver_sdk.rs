#![forbid(unsafe_code)]
//! Mediated Ring-3 PCI/IOMMU network adapter driver SDK (`Track F Stage 4` Priority #4, #173 / #2).
//!
//! Pure `#![no_std]` + `alloc` zero-`unsafe` capability and descriptor mediation layer:
//! - Mandatory IOMMU gate: PCI NIC DMA ring allocation and packet transfers fail closed unless an
//!   active [`IommuDomainToken`] is bound to the exact target PCI `(bus, dev, func)`. Drivers never
//!   receive raw physical addresses—only page-aligned, non-overlapping [`RxRingLease`] and
//!   [`TxRingLease`] IOVA apertures within `<= MAX_DRIVER_DMA_BYTES`.
//! - Bounded NAPI-style poll and IRQ coalescing budgets (`<= MAX_NAPI_POLL_BUDGET = 64` packets per
//!   poll) so a noisy NIC or hostile driver cannot starve desktop frames or lock interrupts.
//! - Strict MAC/MTU/offload/IOVA descriptor validation rejecting invalid frames, out-of-range
//!   IOVAs, overlapping TX/RX descriptors, and forged/foreign handles without corrupting ring state.
//! - Deterministic recorded-traffic and fault-injection harness supporting TX hang/watchdog expiry,
//!   IOMMU fault/quarantine, link loss, detach, and clean restart with zero leaked DMA pages.

use alloc::{collections::VecDeque, string::String, vec, vec::Vec};

use crate::driver_sdk::{
    DeviceMatch, DriverCapability, DriverLaunchMode, DriverManifest, DriverPolicyError,
    DriverRegistry, GrantHandle, GrantTable, IrqGrantTarget, MAX_DRIVER_DMA_BYTES, PciMmioReq,
};
use crate::driver_service::{RestartDecision, ServiceRestartPolicy, ServiceRunState};
use crate::iommu_domain::{DRIVER_DMA_IOVA_BASE, DRIVER_PCI_DOMID, PAGE_SIZE_4K};
use crate::openai_sse::push_u64_dec;
use crate::worker::{EACCES, EAGAIN, EINVAL, ENODEV, ENOSPC};

/// Contract revision exported in kernel status and capability summaries.
pub const NET_DRIVER_SDK_VERSION: u32 = 1;
/// Ethernet L2 header length (DMAC + SMAC + EtherType, excluding FCS).
pub const ETH_HEADER_LEN: usize = 14;
/// Minimum valid Ethernet frame length on mediated TX/RX rings (excluding FCS).
pub const MIN_ETH_FRAME_BYTES: usize = 60;
/// Maximum valid Ethernet frame length (14-byte header + 9000-byte jumbo MTU).
pub const MAX_ETH_FRAME_BYTES: usize = 9014;
/// Minimum RFC-valid IPv4 MTU configurable on mediated network interfaces.
pub const MIN_MTU: u16 = 68;
/// Standard IEEE 802.3 Ethernet MTU.
pub const DEFAULT_MTU: u16 = 1500;
/// Maximum supported jumbo-frame MTU.
pub const MAX_MTU: u16 = 9000;
/// Minimum power-of-2 descriptor count per TX or RX ring.
pub const MIN_RING_DESCRIPTORS: usize = 8;
/// Maximum power-of-2 descriptor count per TX or RX ring.
pub const MAX_RING_DESCRIPTORS: usize = 1024;
/// Hardware descriptor slot size in bytes.
pub const DESCRIPTOR_BYTES: usize = 16;
/// Required alignment of packet buffer slot IOVAs inside the page-aligned data pool.
pub const BUFFER_ALIGN_BYTES: usize = 64;
/// Default packet batch processed per mediated NAPI poll invocation.
pub const DEFAULT_NAPI_POLL_BUDGET: usize = 64;
/// Hard ceiling on packets processed per NAPI poll tick so a noisy NIC cannot starve the desktop.
pub const MAX_NAPI_POLL_BUDGET: usize = 64;
/// Maximum uncoalesced interrupts delivered per 1 ms tick before hardware masking kicks in.
pub const MAX_IRQS_PER_TICK: u32 = 16;
/// Maximum buffered loopback/recorded packets held in the host wire queue.
pub const MAX_WIRE_RX_QUEUE: usize = 256;
/// Default TX descriptor retirement timeout (500 ms).
pub const DEFAULT_TX_TIMEOUT_NS: u64 = 500_000_000;
/// Default overall driver heartbeat/poll watchdog window (1 s).
pub const DEFAULT_WATCHDOG_TIMEOUT_NS: u64 = 1_000_000_000;

/// Supported TX offload capability bits validated on descriptors and link configuration.
pub const TX_OFFLOAD_IPV4_CSUM: u16 = 1 << 0;
pub const TX_OFFLOAD_TCP_CSUM: u16 = 1 << 1;
pub const TX_OFFLOAD_UDP_CSUM: u16 = 1 << 2;
pub const TX_OFFLOAD_VLAN_TAG: u16 = 1 << 3;
pub const TX_OFFLOAD_SUPPORTED_MASK: u16 =
    TX_OFFLOAD_IPV4_CSUM | TX_OFFLOAD_TCP_CSUM | TX_OFFLOAD_UDP_CSUM | TX_OFFLOAD_VLAN_TAG;

/// RX completion status flags written to completed descriptors.
pub const RX_STATUS_DD: u16 = 1 << 0;
pub const RX_STATUS_EOP: u16 = 1 << 1;
pub const RX_STATUS_CSUM_IPV4_OK: u16 = 1 << 2;
pub const RX_STATUS_CSUM_L4_OK: u16 = 1 << 3;
pub const RX_STATUS_CSUM_ERR: u16 = 1 << 4;

const CTRL_OFFSET_STATUS: u32 = 0x0000;
const CTRL_OFFSET_MTU: u32 = 0x0004;
const CTRL_OFFSET_MAC_LO: u32 = 0x0008;
const CTRL_OFFSET_MAC_HI: u32 = 0x000C;

/// Typed errors returned by the mediated network adapter driver SDK.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NetDriverError {
    IommuRequired,
    IommuFaulted(u64),
    PolicyRejected(DriverPolicyError),
    Unauthorized,
    InvalidArgument(&'static str),
    OutOfBoundsIova { iova: u64, len: usize },
    UnalignedAddress { addr: u64, required_align: usize },
    OverlappingDescriptorIova { iova: u64 },
    DmaBudgetExceeded { requested: usize, budget: usize },
    RingFull,
    Empty,
    InvalidFrameSize { len: usize, min: usize, max: usize },
    InvalidMac([u8; 6]),
    InvalidMtu(u16),
    InvalidOffloadFlags(u16),
    LinkDown,
    TxTimeout,
    WatchdogExpired,
    DeviceDisconnected,
    Quarantined,
}

impl NetDriverError {
    /// Maps the SDK error onto a stable CranOS worker errno code.
    pub const fn as_errno(&self) -> i64 {
        match self {
            Self::IommuRequired
            | Self::IommuFaulted(_)
            | Self::Unauthorized
            | Self::OutOfBoundsIova { .. }
            | Self::OverlappingDescriptorIova { .. }
            | Self::Quarantined => EACCES,
            Self::DmaBudgetExceeded { .. } => ENOSPC,
            Self::RingFull | Self::Empty | Self::TxTimeout | Self::WatchdogExpired => EAGAIN,
            Self::LinkDown | Self::DeviceDisconnected => ENODEV,
            Self::PolicyRejected(_)
            | Self::InvalidArgument(_)
            | Self::UnalignedAddress { .. }
            | Self::InvalidFrameSize { .. }
            | Self::InvalidMac(_)
            | Self::InvalidMtu(_)
            | Self::InvalidOffloadFlags(_) => EINVAL,
        }
    }

    pub const fn is_fatal(&self) -> bool {
        matches!(
            self,
            Self::IommuFaulted(_)
                | Self::TxTimeout
                | Self::WatchdogExpired
                | Self::DeviceDisconnected
                | Self::Quarantined
        )
    }
}

impl From<DriverPolicyError> for NetDriverError {
    fn from(value: DriverPolicyError) -> Self {
        Self::PolicyRejected(value)
    }
}

/// Validated IEEE 802.3 MAC address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MacAddr(pub [u8; 6]);

impl MacAddr {
    pub const fn is_zero(self) -> bool {
        matches!(self.0, [0, 0, 0, 0, 0, 0])
    }

    pub const fn is_broadcast(self) -> bool {
        matches!(self.0, [0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF])
    }

    pub const fn is_multicast(self) -> bool {
        (self.0[0] & 0x01) != 0
    }

    pub const fn is_valid_unicast(self) -> bool {
        !self.is_zero() && !self.is_multicast()
    }
}

/// Validates a station or source MAC address, rejecting zero, broadcast, and multicast addresses.
pub const fn validate_unicast_mac(raw: [u8; 6]) -> Result<MacAddr, NetDriverError> {
    let mac = MacAddr(raw);
    if !mac.is_valid_unicast() {
        return Err(NetDriverError::InvalidMac(raw));
    }
    Ok(mac)
}

/// Validates an interface MTU strictly against `[MIN_MTU, MAX_MTU]`.
pub const fn validate_mtu(mtu: u16) -> Result<u16, NetDriverError> {
    if mtu < MIN_MTU || mtu > MAX_MTU {
        return Err(NetDriverError::InvalidMtu(mtu));
    }
    Ok(mtu)
}

/// Validates TX checksum/VLAN offload flags and ensures sufficient header bytes exist in `frame_len`.
pub const fn validate_tx_offloads(flags: u16, frame_len: usize) -> Result<u16, NetDriverError> {
    if (flags & !TX_OFFLOAD_SUPPORTED_MASK) != 0 {
        return Err(NetDriverError::InvalidOffloadFlags(flags));
    }
    // TCP and UDP checksums cannot be requested together on the same packet descriptor.
    if (flags & TX_OFFLOAD_TCP_CSUM) != 0 && (flags & TX_OFFLOAD_UDP_CSUM) != 0 {
        return Err(NetDriverError::InvalidOffloadFlags(flags));
    }
    let l2 = ETH_HEADER_LEN
        + if (flags & TX_OFFLOAD_VLAN_TAG) != 0 {
            4
        } else {
            0
        };
    let min_needed = if (flags & TX_OFFLOAD_TCP_CSUM) != 0 {
        l2 + 20 + 20
    } else if (flags & TX_OFFLOAD_UDP_CSUM) != 0 {
        l2 + 20 + 8
    } else if (flags & TX_OFFLOAD_IPV4_CSUM) != 0 {
        l2 + 20
    } else {
        l2
    };
    if frame_len < min_needed {
        return Err(NetDriverError::InvalidFrameSize {
            len: frame_len,
            min: min_needed,
            max: MAX_ETH_FRAME_BYTES,
        });
    }
    Ok(flags)
}

/// Active kernel IOMMU isolation domain proof required before PCI NIC DMA allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IommuDomainToken {
    domain_id: u16,
    bus: u8,
    dev: u8,
    func: u8,
    iova_base: u64,
    mapped_bytes: usize,
    active: bool,
    faulted: bool,
}

impl IommuDomainToken {
    /// Creates an active, fault-free IOMMU domain token covering `[iova_base, iova_base + mapped_bytes)`.
    pub fn bind_active(
        domain_id: u16,
        bus: u8,
        dev: u8,
        func: u8,
        iova_base: u64,
        mapped_bytes: usize,
    ) -> Result<Self, NetDriverError> {
        if domain_id == 0 || dev >= 32 || func >= 8 {
            return Err(NetDriverError::InvalidArgument(
                "invalid IOMMU domain target",
            ));
        }
        if iova_base < DRIVER_DMA_IOVA_BASE || !iova_base.is_multiple_of(PAGE_SIZE_4K as u64) {
            return Err(NetDriverError::UnalignedAddress {
                addr: iova_base,
                required_align: PAGE_SIZE_4K,
            });
        }
        if !(PAGE_SIZE_4K..=MAX_DRIVER_DMA_BYTES).contains(&mapped_bytes)
            || !mapped_bytes.is_multiple_of(PAGE_SIZE_4K)
        {
            return Err(NetDriverError::DmaBudgetExceeded {
                requested: mapped_bytes,
                budget: MAX_DRIVER_DMA_BYTES,
            });
        }
        if iova_base.checked_add(mapped_bytes as u64).is_none() {
            return Err(NetDriverError::OutOfBoundsIova {
                iova: iova_base,
                len: mapped_bytes,
            });
        }
        Ok(Self {
            domain_id,
            bus,
            dev,
            func,
            iova_base,
            mapped_bytes,
            active: true,
            faulted: false,
        })
    }

    /// Creates an explicit inactive IOMMU token (used to verify fail-closed denial when IOMMU is off).
    pub const fn inactive(domain_id: u16, bus: u8, dev: u8, func: u8) -> Self {
        Self {
            domain_id,
            bus,
            dev,
            func,
            iova_base: 0,
            mapped_bytes: 0,
            active: false,
            faulted: false,
        }
    }

    pub const fn domain_id(&self) -> u16 {
        self.domain_id
    }

    pub const fn bdf(&self) -> (u8, u8, u8) {
        (self.bus, self.dev, self.func)
    }

    pub const fn iova_base(&self) -> u64 {
        self.iova_base
    }

    pub const fn mapped_bytes(&self) -> usize {
        self.mapped_bytes
    }

    pub const fn is_active(&self) -> bool {
        self.active
    }

    pub const fn is_faulted(&self) -> bool {
        self.faulted
    }

    pub const fn is_ready_for(&self, bus: u8, dev: u8, func: u8) -> bool {
        self.active && !self.faulted && self.bus == bus && self.dev == dev && self.func == func
    }

    pub fn mark_faulted(&mut self) {
        self.faulted = true;
    }

    pub fn deactivate(&mut self) {
        self.active = false;
    }
}

/// Ring direction selector preventing RX leases from being submitted as TX leases or vice versa.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RingKind {
    Rx,
    Tx,
}

/// Non-zero opaque ring lease handle bound to one `(driver_id, dma_grant, ring_kind)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RingLeaseId(pub u64);

/// Common bounded IOVA aperture metadata exposed to a Ring-3 NIC driver for one ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DmaRingLeaseInfo {
    pub lease_id: RingLeaseId,
    pub driver_id: u64,
    pub dma_grant: GrantHandle,
    pub kind: RingKind,
    pub ring_iova: u64,
    pub ring_bytes: usize,
    pub buf_iova_start: u64,
    pub buf_iova_end: u64,
    pub desc_count: usize,
    pub buf_stride: usize,
    pub total_dma_bytes: usize,
}

impl DmaRingLeaseInfo {
    /// Computes the IOVA of descriptor buffer slot `index < desc_count`.
    pub const fn slot_iova(&self, index: usize) -> Option<u64> {
        if index >= self.desc_count {
            return None;
        }
        let off = index.saturating_mul(self.buf_stride) as u64;
        let iova = self.buf_iova_start.saturating_add(off);
        if iova.saturating_add(self.buf_stride as u64) <= self.buf_iova_end {
            Some(iova)
        } else {
            None
        }
    }
}

/// Bounded IOVA lease authorizing one Ring-3 RX descriptor ring and its disjoint packet pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RxRingLease {
    info: DmaRingLeaseInfo,
}

impl RxRingLease {
    pub const fn id(&self) -> RingLeaseId {
        self.info.lease_id
    }

    pub const fn info(&self) -> &DmaRingLeaseInfo {
        &self.info
    }

    pub const fn slot_iova(&self, index: usize) -> Option<u64> {
        self.info.slot_iova(index)
    }
}

/// Bounded IOVA lease authorizing one Ring-3 TX descriptor ring and its disjoint packet pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TxRingLease {
    info: DmaRingLeaseInfo,
}

impl TxRingLease {
    pub const fn id(&self) -> RingLeaseId {
        self.info.lease_id
    }

    pub const fn info(&self) -> &DmaRingLeaseInfo {
        &self.info
    }

    pub const fn slot_iova(&self, index: usize) -> Option<u64> {
        self.info.slot_iova(index)
    }
}

/// Ring-3 DMA descriptor submitted across the mediated NIC boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NetDescriptor {
    pub buf_iova: u64,
    pub len: u16,
    pub offload_flags: u16,
    pub status_flags: u16,
}

/// Validated link parameters enforced by hardware/MMIO mediation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NetLinkConfig {
    pub mac: MacAddr,
    pub mtu: u16,
    pub offload_mask: u16,
    pub link_up: bool,
}

/// One completed RX packet delivered from a bounded NAPI poll batch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReceivedPacket {
    pub desc_index: usize,
    pub status_flags: u16,
    pub bytes: Vec<u8>,
}

/// Bounded outcome of one mediated NAPI poll invocation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NapiPollOutcome {
    pub rx_packets: Vec<ReceivedPacket>,
    pub tx_completed: usize,
    pub irq_acknowledged: bool,
    pub irq_masked: bool,
    pub work_remaining: bool,
}

/// Zero-allocation summary returned by [`MediatedNicHost::poll_napi_with`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NapiPollSummary {
    pub rx_completed: usize,
    pub tx_completed: usize,
    pub irq_acknowledged: bool,
    pub irq_masked: bool,
    pub work_remaining: bool,
}

/// Deterministic fault injection modes for Ring-3 NIC harness validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum NetFaultMode {
    #[default]
    None,
    TxHang,
    WatchdogTimeout,
    IommuFault {
        bad_iova: u64,
    },
    LinkDown,
    DeviceDisconnected,
}

/// Telemetry counters verifying throughput, poll capping, isolation, and zero leaks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NicHostTelemetry {
    pub active_grants: usize,
    pub active_ring_leases: usize,
    pub allocated_dma_bytes: usize,
    pub allocated_dma_pages: usize,
    pub iommu_active: bool,
    pub iommu_faulted: bool,
    pub quarantined: bool,
    pub tx_packets: u64,
    pub tx_bytes: u64,
    pub rx_packets: u64,
    pub rx_bytes: u64,
    pub dropped_tx: u64,
    pub dropped_rx: u64,
    pub irqs_delivered: u64,
    pub irqs_coalesced: u64,
    pub napi_polls: u64,
    pub blocked_invalid_requests: u64,
    pub unauthorized_memory_accesses: u64,
    pub unauthorized_device_accesses: u64,
    pub resets: u64,
}

impl NicHostTelemetry {
    /// Appends telemetry counters as compact JSON directly into `out` without clearing existing
    /// content, enabling zero-allocation embedding inside larger JSON payloads.
    pub fn append_json_into(&self, out: &mut String) {
        out.push_str("{\"active_grants\":");
        push_u64_dec(out, self.active_grants as u64);
        out.push_str(",\"active_ring_leases\":");
        push_u64_dec(out, self.active_ring_leases as u64);
        out.push_str(",\"allocated_dma_bytes\":");
        push_u64_dec(out, self.allocated_dma_bytes as u64);
        out.push_str(",\"allocated_dma_pages\":");
        push_u64_dec(out, self.allocated_dma_pages as u64);
        out.push_str(",\"iommu_active\":");
        out.push_str(if self.iommu_active { "true" } else { "false" });
        out.push_str(",\"iommu_faulted\":");
        out.push_str(if self.iommu_faulted { "true" } else { "false" });
        out.push_str(",\"quarantined\":");
        out.push_str(if self.quarantined { "true" } else { "false" });
        out.push_str(",\"tx_packets\":");
        push_u64_dec(out, self.tx_packets);
        out.push_str(",\"tx_bytes\":");
        push_u64_dec(out, self.tx_bytes);
        out.push_str(",\"rx_packets\":");
        push_u64_dec(out, self.rx_packets);
        out.push_str(",\"rx_bytes\":");
        push_u64_dec(out, self.rx_bytes);
        out.push_str(",\"dropped_tx\":");
        push_u64_dec(out, self.dropped_tx);
        out.push_str(",\"dropped_rx\":");
        push_u64_dec(out, self.dropped_rx);
        out.push_str(",\"irqs_delivered\":");
        push_u64_dec(out, self.irqs_delivered);
        out.push_str(",\"irqs_coalesced\":");
        push_u64_dec(out, self.irqs_coalesced);
        out.push_str(",\"napi_polls\":");
        push_u64_dec(out, self.napi_polls);
        out.push_str(",\"blocked_invalid_requests\":");
        push_u64_dec(out, self.blocked_invalid_requests);
        out.push_str(",\"unauthorized_memory_accesses\":");
        push_u64_dec(out, self.unauthorized_memory_accesses);
        out.push_str(",\"unauthorized_device_accesses\":");
        push_u64_dec(out, self.unauthorized_device_accesses);
        out.push_str(",\"resets\":");
        push_u64_dec(out, self.resets);
        out.push('}');
    }

    /// Clears `out` and formats telemetry counters as compact JSON with zero heap allocations once
    /// `out` has capacity.
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        self.append_json_into(out);
    }

    /// Formats telemetry counters as compact JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(512);
        self.append_json_into(&mut out);
        out
    }
}

#[derive(Clone, Debug)]
struct PostedRxSlot {
    desc_index: usize,
    buf_iova: u64,
    capacity: usize,
}

#[derive(Clone, Debug)]
struct PendingTxSlot {
    desc_index: usize,
    buf_iova: u64,
    len: usize,
    offload_flags: u16,
    submitted_ns: u64,
}

struct RingRuntime<T> {
    info: DmaRingLeaseInfo,
    head: usize,
    tail: usize,
    inflight: VecDeque<T>,
    slot_refcnt: Vec<u16>,
}

impl<T> RingRuntime<T> {
    fn new(info: DmaRingLeaseInfo) -> Self {
        Self {
            info,
            head: 0,
            tail: 0,
            inflight: VecDeque::with_capacity(info.desc_count),
            slot_refcnt: vec![0u16; info.desc_count],
        }
    }

    fn is_full(&self) -> bool {
        self.inflight.len() >= self.info.desc_count
    }

    fn advance_tail(&mut self) -> usize {
        let idx = self.tail;
        self.tail = (self.tail + 1) & (self.info.desc_count - 1);
        idx
    }

    fn advance_head(&mut self) {
        self.head = (self.head + 1) & (self.info.desc_count - 1);
    }

    #[inline]
    fn slot_range(&self, iova: u64, len: usize) -> Option<(usize, usize)> {
        if len == 0 || self.info.buf_stride == 0 {
            return None;
        }
        let off = usize::try_from(iova.checked_sub(self.info.buf_iova_start)?).ok()?;
        let start = off / self.info.buf_stride;
        let end = (off + len - 1) / self.info.buf_stride;
        if end < self.slot_refcnt.len() {
            Some((start, end))
        } else {
            None
        }
    }

    #[inline]
    fn any_slot_occupied(&self, iova: u64, len: usize) -> bool {
        let Some((start, end)) = self.slot_range(iova, len) else {
            return true;
        };
        if start == end {
            return self.slot_refcnt[start] != 0;
        }
        self.slot_refcnt[start..=end].iter().any(|&c| c != 0)
    }

    #[inline]
    fn mark_occupied(&mut self, iova: u64, len: usize) {
        if let Some((start, end)) = self.slot_range(iova, len) {
            for c in &mut self.slot_refcnt[start..=end] {
                *c = c.saturating_add(1);
            }
        }
    }

    #[inline]
    fn unmark_occupied(&mut self, iova: u64, len: usize) {
        if let Some((start, end)) = self.slot_range(iova, len) {
            for c in &mut self.slot_refcnt[start..=end] {
                *c = c.saturating_sub(1);
            }
        }
    }
}

/// Attached PCI NIC capabilities minted for one isolated driver session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NicGrantBundle {
    pub driver_id: u64,
    pub mmio_handle: GrantHandle,
    pub dma_handle: GrantHandle,
    pub irq_handle: GrantHandle,
    pub domain_id: u16,
    pub dma_budget_bytes: usize,
}

/// Capability-scoped, IOMMU-isolated Ring-3 PCI NIC mediator and deterministic replay host.
pub struct MediatedNicHost {
    bus: u8,
    dev: u8,
    func: u8,
    vendor_id: u16,
    device_id: u16,
    driver_id: Option<u64>,
    grants: GrantTable,
    bundle: Option<NicGrantBundle>,
    iommu: Option<IommuDomainToken>,
    next_lease_id: u64,
    dma_backing: Vec<u8>,
    dma_iova_base: u64,
    allocated_dma_bytes: usize,
    rx_ring: Option<RingRuntime<PostedRxSlot>>,
    tx_ring: Option<RingRuntime<PendingTxSlot>>,
    link: NetLinkConfig,
    loopback: bool,
    wire_rx_queue: VecDeque<Vec<u8>>,
    wire_rx_pool: Vec<Vec<u8>>,
    irq_pending: bool,
    irq_masked: bool,
    irqs_this_tick: u32,
    irq_tick_ns: u64,
    tx_timeout_ns: u64,
    watchdog_timeout_ns: u64,
    last_watchdog_kick_ns: u64,
    fault_mode: NetFaultMode,
    quarantined: bool,
    tx_packets: u64,
    tx_bytes: u64,
    rx_packets: u64,
    rx_bytes: u64,
    dropped_tx: u64,
    dropped_rx: u64,
    irqs_delivered: u64,
    irqs_coalesced: u64,
    napi_polls: u64,
    blocked_invalid_requests: u64,
    unauthorized_memory_accesses: u64,
    unauthorized_device_accesses: u64,
    resets: u64,
}

impl MediatedNicHost {
    /// Creates a detached host NIC mediator bound to hardware location `(bus, dev, func)`.
    pub fn new(
        bus: u8,
        dev: u8,
        func: u8,
        vendor_id: u16,
        device_id: u16,
        initial_mac: [u8; 6],
    ) -> Result<Self, NetDriverError> {
        if dev >= 32 || func >= 8 || vendor_id == 0 || device_id == 0 {
            return Err(NetDriverError::InvalidArgument(
                "invalid PCI device identity",
            ));
        }
        let mac = validate_unicast_mac(initial_mac)?;
        Ok(Self {
            bus,
            dev,
            func,
            vendor_id,
            device_id,
            driver_id: None,
            grants: GrantTable::default(),
            bundle: None,
            iommu: None,
            next_lease_id: 1,
            dma_backing: Vec::new(),
            dma_iova_base: 0,
            allocated_dma_bytes: 0,
            rx_ring: None,
            tx_ring: None,
            link: NetLinkConfig {
                mac,
                mtu: DEFAULT_MTU,
                offload_mask: TX_OFFLOAD_IPV4_CSUM | TX_OFFLOAD_TCP_CSUM | TX_OFFLOAD_UDP_CSUM,
                link_up: true,
            },
            loopback: true,
            wire_rx_queue: VecDeque::new(),
            wire_rx_pool: Vec::new(),
            irq_pending: false,
            irq_masked: false,
            irqs_this_tick: 0,
            irq_tick_ns: 0,
            tx_timeout_ns: DEFAULT_TX_TIMEOUT_NS,
            watchdog_timeout_ns: DEFAULT_WATCHDOG_TIMEOUT_NS,
            last_watchdog_kick_ns: 0,
            fault_mode: NetFaultMode::None,
            quarantined: false,
            tx_packets: 0,
            tx_bytes: 0,
            rx_packets: 0,
            rx_bytes: 0,
            dropped_tx: 0,
            dropped_rx: 0,
            irqs_delivered: 0,
            irqs_coalesced: 0,
            napi_polls: 0,
            blocked_invalid_requests: 0,
            unauthorized_memory_accesses: 0,
            unauthorized_device_accesses: 0,
            resets: 0,
        })
    }

    pub const fn bdf(&self) -> (u8, u8, u8) {
        (self.bus, self.dev, self.func)
    }

    pub const fn vendor_device(&self) -> (u16, u16) {
        (self.vendor_id, self.device_id)
    }

    pub const fn link_config(&self) -> NetLinkConfig {
        self.link
    }

    pub fn set_loopback(&mut self, enabled: bool) {
        self.loopback = enabled;
    }

    pub fn set_timeouts(&mut self, tx_timeout_ns: u64, watchdog_timeout_ns: u64) {
        self.tx_timeout_ns = tx_timeout_ns.max(1);
        self.watchdog_timeout_ns = watchdog_timeout_ns.max(1);
    }

    /// Validates `manifest` and attaches an isolated driver session strictly when `iommu` is
    /// actively isolating `(self.bus, self.dev, self.func)`.
    pub fn attach_driver(
        &mut self,
        driver_id: u64,
        manifest: &DriverManifest,
        iommu: IommuDomainToken,
        now_ns: u64,
    ) -> Result<NicGrantBundle, NetDriverError> {
        if driver_id == 0 {
            return Err(NetDriverError::InvalidArgument(
                "driver_id must be non-zero",
            ));
        }
        if self.quarantined {
            return Err(NetDriverError::Quarantined);
        }
        if self.driver_id.is_some() {
            return Err(NetDriverError::Unauthorized);
        }
        if self.fault_mode == NetFaultMode::DeviceDisconnected {
            return Err(NetDriverError::DeviceDisconnected);
        }
        if !iommu.is_ready_for(self.bus, self.dev, self.func) {
            return Err(NetDriverError::IommuRequired);
        }
        manifest.validate(true)?;

        let expected_match = DeviceMatch::Pci {
            vendor_id: self.vendor_id,
            device_id: self.device_id,
        };
        if manifest.device != expected_match {
            return Err(NetDriverError::PolicyRejected(
                DriverPolicyError::CapabilityDeviceMismatch,
            ));
        }

        // Validate NIC capability layout directly from the manifest without allocating a temporary
        // GrantTable or encoding/decoding grant wire entries.
        let expected_bdf = self.bdf();
        let mut dma_budget_bytes: Option<usize> = None;
        let mut has_mmio = false;
        let mut has_irq = false;
        for &cap in &manifest.capabilities {
            match cap {
                DriverCapability::PciMmio { bus, dev, func, .. } => {
                    if (bus, dev, func) != expected_bdf {
                        return Err(NetDriverError::PolicyRejected(
                            DriverPolicyError::CapabilityDeviceMismatch,
                        ));
                    }
                    has_mmio = true;
                }
                DriverCapability::PciDma {
                    bus,
                    dev,
                    func,
                    max_dma_bytes,
                    ..
                } => {
                    if (bus, dev, func) != expected_bdf {
                        return Err(NetDriverError::PolicyRejected(
                            DriverPolicyError::CapabilityDeviceMismatch,
                        ));
                    }
                    dma_budget_bytes = Some(max_dma_bytes);
                }
                DriverCapability::PciIrq { bus, dev, func } => {
                    if (bus, dev, func) != expected_bdf {
                        return Err(NetDriverError::PolicyRejected(
                            DriverPolicyError::CapabilityDeviceMismatch,
                        ));
                    }
                    has_irq = true;
                }
                _ => {
                    return Err(NetDriverError::PolicyRejected(
                        DriverPolicyError::CapabilityDeviceMismatch,
                    ));
                }
            }
        }
        let Some(dma_budget_bytes) = dma_budget_bytes else {
            return Err(NetDriverError::IommuRequired);
        };
        if dma_budget_bytes > iommu.mapped_bytes() || !has_irq || !has_mmio {
            return Err(NetDriverError::PolicyRejected(
                DriverPolicyError::CapabilityDeviceMismatch,
            ));
        }

        // Keep persistent grant table across restarts so revoked handles NEVER regenerate the same
        // slot/gen; capture minted MMIO/DMA/IRQ handles directly during grant insertion.
        let _ = self.grants.revoke_all();
        let mut mmio_handle = None;
        let mut dma_handle = None;
        let mut irq_handle = None;
        for &cap in &manifest.capabilities {
            let Ok(handle) = self.grants.grant(cap) else {
                let _ = self.grants.revoke_all();
                return Err(NetDriverError::PolicyRejected(
                    DriverPolicyError::TooManyCapabilities,
                ));
            };
            match cap {
                DriverCapability::PciMmio { .. } if mmio_handle.is_none() => {
                    mmio_handle = Some(handle);
                }
                DriverCapability::PciDma { .. } if dma_handle.is_none() => {
                    dma_handle = Some(handle);
                }
                DriverCapability::PciIrq { .. } if irq_handle.is_none() => {
                    irq_handle = Some(handle);
                }
                _ => {}
            }
        }

        let (Some(mmio_handle), Some(dma_handle), Some(irq_handle)) =
            (mmio_handle, dma_handle, irq_handle)
        else {
            let _ = self.grants.revoke_all();
            return Err(NetDriverError::Unauthorized);
        };

        self.driver_id = Some(driver_id);
        self.iommu = Some(iommu);
        self.last_watchdog_kick_ns = now_ns;
        let bundle = NicGrantBundle {
            driver_id,
            mmio_handle,
            dma_handle,
            irq_handle,
            domain_id: iommu.domain_id(),
            dma_budget_bytes,
        };
        self.bundle = Some(bundle);
        Ok(bundle)
    }

    /// Allocates disjoint, page-aligned IOMMU-backed RX and TX descriptor rings + packet pools.
    pub fn allocate_ring_leases(
        &mut self,
        driver_id: u64,
        dma_grant: GrantHandle,
        desc_count: usize,
        max_mtu: u16,
    ) -> Result<(RxRingLease, TxRingLease), NetDriverError> {
        let mut iommu_ok = false;
        let mut iova_base = 0u64;
        let mut mapped_bytes = 0usize;
        if let Some(tok) = self.iommu {
            if tok.is_faulted() {
                self.blocked_invalid_requests += 1;
                return Err(NetDriverError::IommuFaulted(tok.iova_base()));
            }
            if tok.is_ready_for(self.bus, self.dev, self.func) {
                iommu_ok = true;
                iova_base = tok.iova_base();
                mapped_bytes = tok.mapped_bytes();
            }
        }
        if !iommu_ok {
            self.blocked_invalid_requests += 1;
            return Err(NetDriverError::IommuRequired);
        }

        if self.driver_id != Some(driver_id) {
            self.blocked_invalid_requests += 1;
            return Err(NetDriverError::Unauthorized);
        }
        let active_bdf = Some(self.bdf());
        let (_, _, _, grant_max_dma) = self
            .grants
            .check_pci_dma_info(dma_grant, active_bdf)
            .map_err(|_| {
                self.blocked_invalid_requests += 1;
                NetDriverError::Unauthorized
            })?;

        if !(MIN_RING_DESCRIPTORS..=MAX_RING_DESCRIPTORS).contains(&desc_count)
            || !desc_count.is_power_of_two()
        {
            self.blocked_invalid_requests += 1;
            return Err(NetDriverError::InvalidArgument(
                "descriptor count must be a power of two in 8..=1024",
            ));
        }
        let max_mtu = validate_mtu(max_mtu).inspect_err(|_| {
            self.blocked_invalid_requests += 1;
        })?;
        if self.rx_ring.is_some() || self.tx_ring.is_some() {
            self.blocked_invalid_requests += 1;
            return Err(NetDriverError::InvalidArgument("rings already allocated"));
        }

        let max_frame = ETH_HEADER_LEN + usize::from(max_mtu);
        let buf_stride = max_frame.next_multiple_of(BUFFER_ALIGN_BYTES);
        let ring_bytes = desc_count
            .checked_mul(DESCRIPTOR_BYTES)
            .and_then(|n| n.checked_next_multiple_of(PAGE_SIZE_4K))
            .ok_or(NetDriverError::DmaBudgetExceeded {
                requested: usize::MAX,
                budget: grant_max_dma,
            })?;
        let pool_bytes = desc_count
            .checked_mul(buf_stride)
            .and_then(|n| n.checked_next_multiple_of(PAGE_SIZE_4K))
            .ok_or(NetDriverError::DmaBudgetExceeded {
                requested: usize::MAX,
                budget: grant_max_dma,
            })?;
        let per_ring_bytes =
            ring_bytes
                .checked_add(pool_bytes)
                .ok_or(NetDriverError::DmaBudgetExceeded {
                    requested: usize::MAX,
                    budget: grant_max_dma,
                })?;
        let total_dma_bytes =
            per_ring_bytes
                .checked_mul(2)
                .ok_or(NetDriverError::DmaBudgetExceeded {
                    requested: usize::MAX,
                    budget: grant_max_dma,
                })?;
        let effective_budget = grant_max_dma.min(mapped_bytes).min(MAX_DRIVER_DMA_BYTES);
        if total_dma_bytes > effective_budget {
            self.blocked_invalid_requests += 1;
            return Err(NetDriverError::DmaBudgetExceeded {
                requested: total_dma_bytes,
                budget: effective_budget,
            });
        }

        let rx_ring_iova = iova_base;
        let rx_buf_start = rx_ring_iova + ring_bytes as u64;
        let rx_buf_end = rx_buf_start + pool_bytes as u64;
        let tx_ring_iova = iova_base + per_ring_bytes as u64;
        let tx_buf_start = tx_ring_iova + ring_bytes as u64;
        let tx_buf_end = tx_buf_start + pool_bytes as u64;

        let rx_lease_id = self.alloc_lease_id()?;
        let tx_lease_id = self.alloc_lease_id()?;

        let rx_info = DmaRingLeaseInfo {
            lease_id: rx_lease_id,
            driver_id,
            dma_grant,
            kind: RingKind::Rx,
            ring_iova: rx_ring_iova,
            ring_bytes,
            buf_iova_start: rx_buf_start,
            buf_iova_end: rx_buf_end,
            desc_count,
            buf_stride,
            total_dma_bytes: per_ring_bytes,
        };
        let tx_info = DmaRingLeaseInfo {
            lease_id: tx_lease_id,
            driver_id,
            dma_grant,
            kind: RingKind::Tx,
            ring_iova: tx_ring_iova,
            ring_bytes,
            buf_iova_start: tx_buf_start,
            buf_iova_end: tx_buf_end,
            desc_count,
            buf_stride,
            total_dma_bytes: per_ring_bytes,
        };

        self.dma_backing = vec![0u8; total_dma_bytes];
        self.dma_iova_base = iova_base;
        self.allocated_dma_bytes = total_dma_bytes;
        self.wire_rx_queue
            .reserve(desc_count.min(MAX_WIRE_RX_QUEUE));
        self.wire_rx_pool.reserve(desc_count.min(MAX_WIRE_RX_QUEUE));
        self.rx_ring = Some(RingRuntime::new(rx_info));
        self.tx_ring = Some(RingRuntime::new(tx_info));
        self.grants.record_granted();

        Ok((RxRingLease { info: rx_info }, TxRingLease { info: tx_info }))
    }

    fn alloc_lease_id(&mut self) -> Result<RingLeaseId, NetDriverError> {
        let id = self.next_lease_id;
        self.next_lease_id = self
            .next_lease_id
            .checked_add(1)
            .ok_or(NetDriverError::InvalidArgument("lease id space exhausted"))?;
        Ok(RingLeaseId(id))
    }

    /// Mediates BAR0 register-style link configuration (`MAC`, `MTU`, offloads, `link_up`).
    pub fn configure_link(
        &mut self,
        driver_id: u64,
        mmio_grant: GrantHandle,
        mac: [u8; 6],
        mtu: u16,
        offload_mask: u16,
        link_up: bool,
    ) -> Result<NetLinkConfig, NetDriverError> {
        self.require_active_session(driver_id)?;
        let req = PciMmioReq {
            offset: CTRL_OFFSET_MTU,
            width: 4,
            value: u64::from(mtu),
        };
        self.grants
            .check_pci_mmio_write(mmio_grant, req)
            .map_err(|_| {
                self.blocked_invalid_requests += 1;
                NetDriverError::Unauthorized
            })?;
        // Validate additional control registers stay in granted BAR span too.
        for off in [CTRL_OFFSET_STATUS, CTRL_OFFSET_MAC_LO, CTRL_OFFSET_MAC_HI] {
            let r = PciMmioReq {
                offset: off,
                width: 4,
                value: 0,
            };
            self.grants
                .check_pci_mmio_read(mmio_grant, r)
                .map_err(|_| {
                    self.blocked_invalid_requests += 1;
                    NetDriverError::Unauthorized
                })?;
        }

        let valid_mac = validate_unicast_mac(mac).inspect_err(|_| {
            self.blocked_invalid_requests += 1;
        })?;
        let valid_mtu = validate_mtu(mtu).inspect_err(|_| {
            self.blocked_invalid_requests += 1;
        })?;
        if (offload_mask & !TX_OFFLOAD_SUPPORTED_MASK) != 0 {
            self.blocked_invalid_requests += 1;
            return Err(NetDriverError::InvalidOffloadFlags(offload_mask));
        }

        self.link = NetLinkConfig {
            mac: valid_mac,
            mtu: valid_mtu,
            offload_mask,
            link_up: link_up && self.fault_mode != NetFaultMode::LinkDown,
        };
        self.grants.record_granted();
        Ok(self.link)
    }

    /// Posts one empty RX buffer descriptor into the mediated RX ring.
    pub fn post_rx_descriptor(
        &mut self,
        driver_id: u64,
        dma_grant: GrantHandle,
        rx_lease_id: RingLeaseId,
        desc: NetDescriptor,
    ) -> Result<usize, NetDriverError> {
        self.require_dma_ready(driver_id, dma_grant)?;
        let Some(rx) = self.rx_ring.as_ref() else {
            self.blocked_invalid_requests += 1;
            return Err(NetDriverError::Unauthorized);
        };
        if rx.info.lease_id != rx_lease_id
            || rx.info.driver_id != driver_id
            || rx.info.dma_grant != dma_grant
        {
            self.blocked_invalid_requests += 1;
            return Err(NetDriverError::Unauthorized);
        }
        let max_len = ETH_HEADER_LEN + usize::from(self.link.mtu);
        let len = usize::from(desc.len);
        if len < max_len || len > rx.info.buf_stride {
            self.blocked_invalid_requests += 1;
            return Err(NetDriverError::InvalidFrameSize {
                len,
                min: max_len,
                max: rx.info.buf_stride,
            });
        }
        validate_buffer_span(&rx.info, desc.buf_iova, len).inspect_err(|_| {
            self.blocked_invalid_requests += 1;
        })?;
        if (rx.any_slot_occupied(desc.buf_iova, len)
            && desc_overlaps_active_rx(&rx.inflight, desc.buf_iova, len))
            || self.tx_overlaps_span(desc.buf_iova, len)
        {
            self.blocked_invalid_requests += 1;
            return Err(NetDriverError::OverlappingDescriptorIova {
                iova: desc.buf_iova,
            });
        }
        if rx.is_full() {
            return Err(NetDriverError::RingFull);
        }
        let rx = self.rx_ring.as_mut().expect("checked Some");
        let desc_index = rx.advance_tail();
        rx.mark_occupied(desc.buf_iova, len);
        rx.inflight.push_back(PostedRxSlot {
            desc_index,
            buf_iova: desc.buf_iova,
            capacity: len,
        });
        self.grants.record_granted();
        Ok(desc_index)
    }

    /// Submits one validated Ethernet frame through a TX descriptor lease.
    pub fn submit_tx_descriptor(
        &mut self,
        driver_id: u64,
        dma_grant: GrantHandle,
        tx_lease_id: RingLeaseId,
        desc: NetDescriptor,
        frame_bytes: &[u8],
        now_ns: u64,
    ) -> Result<usize, NetDriverError> {
        self.require_dma_ready(driver_id, dma_grant)?;
        let Some(tx) = self.tx_ring.as_ref() else {
            self.blocked_invalid_requests += 1;
            return Err(NetDriverError::Unauthorized);
        };
        if tx.info.lease_id != tx_lease_id
            || tx.info.driver_id != driver_id
            || tx.info.dma_grant != dma_grant
        {
            self.blocked_invalid_requests += 1;
            return Err(NetDriverError::Unauthorized);
        }

        let max_len = ETH_HEADER_LEN + usize::from(self.link.mtu);
        if frame_bytes.len() != usize::from(desc.len) {
            self.blocked_invalid_requests += 1;
            return Err(NetDriverError::InvalidArgument(
                "TX descriptor length does not match frame payload",
            ));
        }
        if !(MIN_ETH_FRAME_BYTES..=max_len).contains(&frame_bytes.len()) {
            self.blocked_invalid_requests += 1;
            return Err(NetDriverError::InvalidFrameSize {
                len: frame_bytes.len(),
                min: MIN_ETH_FRAME_BYTES,
                max: max_len,
            });
        }
        let mut src_mac = [0u8; 6];
        src_mac.copy_from_slice(&frame_bytes[6..12]);
        validate_unicast_mac(src_mac).inspect_err(|_| {
            self.blocked_invalid_requests += 1;
        })?;
        validate_tx_offloads(desc.offload_flags, frame_bytes.len()).inspect_err(|_| {
            self.blocked_invalid_requests += 1;
        })?;
        if (desc.offload_flags & !self.link.offload_mask) != 0 {
            self.blocked_invalid_requests += 1;
            return Err(NetDriverError::InvalidOffloadFlags(desc.offload_flags));
        }

        validate_buffer_span(&tx.info, desc.buf_iova, frame_bytes.len()).inspect_err(|_| {
            self.blocked_invalid_requests += 1;
        })?;
        if (tx.any_slot_occupied(desc.buf_iova, frame_bytes.len())
            && desc_overlaps_active_tx(&tx.inflight, desc.buf_iova, frame_bytes.len()))
            || self.rx_overlaps_span(desc.buf_iova, frame_bytes.len())
        {
            self.blocked_invalid_requests += 1;
            return Err(NetDriverError::OverlappingDescriptorIova {
                iova: desc.buf_iova,
            });
        }
        if self.fault_mode == NetFaultMode::LinkDown || !self.link.link_up {
            self.dropped_tx = self.dropped_tx.saturating_add(1);
            return Err(NetDriverError::LinkDown);
        }
        if tx.is_full() {
            return Err(NetDriverError::RingFull);
        }

        let rel =
            usize::try_from(desc.buf_iova.saturating_sub(self.dma_iova_base)).map_err(|_| {
                NetDriverError::OutOfBoundsIova {
                    iova: desc.buf_iova,
                    len: frame_bytes.len(),
                }
            })?;
        let end = rel
            .checked_add(frame_bytes.len())
            .filter(|&e| e <= self.dma_backing.len())
            .ok_or(NetDriverError::OutOfBoundsIova {
                iova: desc.buf_iova,
                len: frame_bytes.len(),
            })?;
        self.dma_backing[rel..end].copy_from_slice(frame_bytes);

        let tx = self.tx_ring.as_mut().expect("checked Some");
        let desc_index = tx.advance_tail();
        tx.mark_occupied(desc.buf_iova, frame_bytes.len());
        tx.inflight.push_back(PendingTxSlot {
            desc_index,
            buf_iova: desc.buf_iova,
            len: frame_bytes.len(),
            offload_flags: desc.offload_flags,
            submitted_ns: now_ns,
        });
        self.grants.record_granted();
        Ok(desc_index)
    }

    fn alloc_wire_buf(&mut self, src: &[u8]) -> Vec<u8> {
        let mut buf = self.wire_rx_pool.pop().unwrap_or_default();
        buf.clear();
        buf.extend_from_slice(src);
        buf
    }

    fn recycle_wire_buf(&mut self, mut buf: Vec<u8>) {
        if self.wire_rx_pool.len() < MAX_WIRE_RX_QUEUE {
            buf.clear();
            self.wire_rx_pool.push(buf);
        }
    }

    /// Injects an incoming packet slice into the wire RX queue, reusing pooled packet buffers
    /// with zero steady-state heap allocations.
    pub fn enqueue_wire_rx_slice(
        &mut self,
        frame: &[u8],
        now_ns: u64,
    ) -> Result<(), NetDriverError> {
        let max_len = ETH_HEADER_LEN + usize::from(self.link.mtu);
        if !(MIN_ETH_FRAME_BYTES..=max_len).contains(&frame.len()) {
            self.dropped_rx = self.dropped_rx.saturating_add(1);
            return Err(NetDriverError::InvalidFrameSize {
                len: frame.len(),
                min: MIN_ETH_FRAME_BYTES,
                max: max_len,
            });
        }
        if self.fault_mode == NetFaultMode::DeviceDisconnected {
            return Err(NetDriverError::DeviceDisconnected);
        }
        if !self.link.link_up || self.fault_mode == NetFaultMode::LinkDown {
            self.dropped_rx = self.dropped_rx.saturating_add(1);
            return Err(NetDriverError::LinkDown);
        }
        if self.wire_rx_queue.len() >= MAX_WIRE_RX_QUEUE {
            self.dropped_rx = self.dropped_rx.saturating_add(1);
            return Err(NetDriverError::RingFull);
        }
        let buf = self.alloc_wire_buf(frame);
        self.wire_rx_queue.push_back(buf);
        self.raise_irq(now_ns);
        Ok(())
    }

    /// Injects an incoming packet from the external/loopback wire queue (clamping to `MAX_WIRE_RX_QUEUE`).
    pub fn enqueue_wire_rx(&mut self, frame: Vec<u8>, now_ns: u64) -> Result<(), NetDriverError> {
        let max_len = ETH_HEADER_LEN + usize::from(self.link.mtu);
        if !(MIN_ETH_FRAME_BYTES..=max_len).contains(&frame.len()) {
            self.dropped_rx = self.dropped_rx.saturating_add(1);
            return Err(NetDriverError::InvalidFrameSize {
                len: frame.len(),
                min: MIN_ETH_FRAME_BYTES,
                max: max_len,
            });
        }
        if self.fault_mode == NetFaultMode::DeviceDisconnected {
            return Err(NetDriverError::DeviceDisconnected);
        }
        if !self.link.link_up || self.fault_mode == NetFaultMode::LinkDown {
            self.dropped_rx = self.dropped_rx.saturating_add(1);
            return Err(NetDriverError::LinkDown);
        }
        if self.wire_rx_queue.len() >= MAX_WIRE_RX_QUEUE {
            self.dropped_rx = self.dropped_rx.saturating_add(1);
            return Err(NetDriverError::RingFull);
        }
        self.wire_rx_queue.push_back(frame);
        self.raise_irq(now_ns);
        Ok(())
    }

    fn poll_napi_prepare_and_retire_tx(
        &mut self,
        driver_id: u64,
        irq_grant: GrantHandle,
        rx_lease_id: RingLeaseId,
        tx_lease_id: RingLeaseId,
        budget: usize,
        now_ns: u64,
    ) -> Result<usize, NetDriverError> {
        if budget == 0 || budget > MAX_NAPI_POLL_BUDGET {
            self.blocked_invalid_requests += 1;
            return Err(NetDriverError::InvalidArgument(
                "NAPI poll budget must be in 1..=64",
            ));
        }
        self.require_active_session(driver_id)?;
        let expected_bdf = self.bdf();
        match self.grants.authorize_irq_target(irq_grant) {
            Ok(IrqGrantTarget::Pci { bus, dev, func }) if (bus, dev, func) == expected_bdf => {}
            _ => {
                self.blocked_invalid_requests += 1;
                return Err(NetDriverError::Unauthorized);
            }
        }
        if let NetFaultMode::IommuFault { bad_iova } = self.fault_mode {
            if let Some(tok) = self.iommu.as_mut() {
                tok.mark_faulted();
            }
            self.quarantined = true;
            return Err(NetDriverError::IommuFaulted(bad_iova));
        }
        if !self
            .iommu
            .is_some_and(|tok| tok.is_ready_for(self.bus, self.dev, self.func))
        {
            if let Some(tok) = self.iommu
                && tok.is_faulted()
            {
                self.quarantined = true;
                return Err(NetDriverError::IommuFaulted(tok.iova_base()));
            }
            return Err(NetDriverError::IommuRequired);
        }
        let Some(rx_info) = self.rx_ring.as_ref().map(|r| r.info) else {
            self.blocked_invalid_requests += 1;
            return Err(NetDriverError::Unauthorized);
        };
        let Some(tx_info) = self.tx_ring.as_ref().map(|t| t.info) else {
            self.blocked_invalid_requests += 1;
            return Err(NetDriverError::Unauthorized);
        };
        if rx_info.lease_id != rx_lease_id
            || rx_info.driver_id != driver_id
            || tx_info.lease_id != tx_lease_id
            || tx_info.driver_id != driver_id
        {
            self.blocked_invalid_requests += 1;
            return Err(NetDriverError::Unauthorized);
        }

        match self.fault_mode {
            NetFaultMode::DeviceDisconnected => return Err(NetDriverError::DeviceDisconnected),
            NetFaultMode::IommuFault { bad_iova } => {
                if let Some(tok) = self.iommu.as_mut() {
                    tok.mark_faulted();
                }
                self.quarantined = true;
                return Err(NetDriverError::IommuFaulted(bad_iova));
            }
            NetFaultMode::WatchdogTimeout => {
                if now_ns.saturating_sub(self.last_watchdog_kick_ns) >= self.watchdog_timeout_ns {
                    return Err(NetDriverError::WatchdogExpired);
                }
            }
            NetFaultMode::TxHang => {
                if let Some(oldest) = self.tx_ring.as_ref().and_then(|t| t.inflight.front())
                    && now_ns.saturating_sub(oldest.submitted_ns) >= self.tx_timeout_ns
                {
                    return Err(NetDriverError::TxTimeout);
                }
            }
            NetFaultMode::LinkDown => return Err(NetDriverError::LinkDown),
            NetFaultMode::None => {}
        }

        self.last_watchdog_kick_ns = now_ns;
        self.napi_polls = self.napi_polls.saturating_add(1);

        let mut tx_completed = 0usize;
        if self.fault_mode == NetFaultMode::None {
            let mut raise_for_rx = false;
            if let Some(tx) = self.tx_ring.as_mut() {
                while tx_completed < budget
                    && let Some(slot) = tx.inflight.pop_front()
                {
                    tx.unmark_occupied(slot.buf_iova, slot.len);
                    let rel = usize::try_from(slot.buf_iova.saturating_sub(self.dma_iova_base))
                        .unwrap_or(0);
                    let end = rel + slot.len;
                    if self.loopback && end <= self.dma_backing.len() {
                        if self.wire_rx_queue.len() < MAX_WIRE_RX_QUEUE {
                            let mut buf = self.wire_rx_pool.pop().unwrap_or_default();
                            buf.clear();
                            buf.extend_from_slice(&self.dma_backing[rel..end]);
                            self.wire_rx_queue.push_back(buf);
                        } else {
                            self.dropped_rx = self.dropped_rx.saturating_add(1);
                        }
                    }
                    let _ = (slot.desc_index, slot.offload_flags);
                    tx.advance_head();
                    tx_completed += 1;
                    self.tx_packets = self.tx_packets.saturating_add(1);
                    self.tx_bytes = self.tx_bytes.saturating_add(slot.len as u64);
                    raise_for_rx = true;
                }
            }
            if raise_for_rx {
                self.raise_irq(now_ns);
            }
        }
        Ok(tx_completed)
    }

    fn finish_napi_irq(&mut self) -> (bool, bool, bool) {
        let work_remaining = (!self.wire_rx_queue.is_empty()
            && self
                .rx_ring
                .as_ref()
                .is_some_and(|r| !r.inflight.is_empty()))
            || self
                .tx_ring
                .as_ref()
                .is_some_and(|t| !t.inflight.is_empty() && self.fault_mode == NetFaultMode::None);
        let irq_acknowledged = self.irq_pending;
        if !work_remaining {
            self.irq_pending = false;
            self.irq_masked = false;
        }
        (irq_acknowledged, self.irq_masked, work_remaining)
    }

    fn pop_rx_slot_into_dma(&mut self) -> Result<RxSlotDelivery, NetDriverError> {
        let Some(rx_cap) = self
            .rx_ring
            .as_ref()
            .and_then(|r| r.inflight.front())
            .map(|s| s.capacity)
        else {
            return Ok(RxSlotDelivery::NoPostedRx);
        };
        let pkt = self.wire_rx_queue.pop_front().expect("checked non-empty");
        if pkt.len() > rx_cap {
            self.dropped_rx = self.dropped_rx.saturating_add(1);
            self.recycle_wire_buf(pkt);
            return Ok(RxSlotDelivery::DroppedOversized);
        }
        let rx = self.rx_ring.as_mut().expect("checked");
        let slot = rx.inflight.pop_front().expect("checked front");
        rx.unmark_occupied(slot.buf_iova, slot.capacity);
        let rel = match usize::try_from(slot.buf_iova.saturating_sub(self.dma_iova_base)) {
            Ok(r) => r,
            Err(_) => {
                let len = pkt.len();
                self.recycle_wire_buf(pkt);
                return Err(NetDriverError::OutOfBoundsIova {
                    iova: slot.buf_iova,
                    len,
                });
            }
        };
        let Some(end) = rel
            .checked_add(pkt.len())
            .filter(|&e| e <= self.dma_backing.len())
        else {
            let len = pkt.len();
            self.recycle_wire_buf(pkt);
            return Err(NetDriverError::OutOfBoundsIova {
                iova: slot.buf_iova,
                len,
            });
        };
        self.dma_backing[rel..end].copy_from_slice(&pkt);
        rx.advance_head();
        self.rx_packets = self.rx_packets.saturating_add(1);
        self.rx_bytes = self.rx_bytes.saturating_add(pkt.len() as u64);
        Ok(RxSlotDelivery::Delivered {
            desc_index: slot.desc_index,
            status_flags: RX_STATUS_DD
                | RX_STATUS_EOP
                | RX_STATUS_CSUM_IPV4_OK
                | RX_STATUS_CSUM_L4_OK,
            bytes: pkt,
        })
    }

    /// Runs up to `budget <= MAX_NAPI_POLL_BUDGET (64)` packets of mediated TX retirement and RX
    /// delivery, streaming each RX packet to `on_rx(desc_index, status_flags, frame_bytes)` and
    /// recycling wire buffers for zero steady-state heap allocations.
    #[expect(
        clippy::too_many_arguments,
        reason = "public NAPI poll callback API preserves explicit capability and ring lease handles"
    )]
    pub fn poll_napi_with<F>(
        &mut self,
        driver_id: u64,
        irq_grant: GrantHandle,
        rx_lease_id: RingLeaseId,
        tx_lease_id: RingLeaseId,
        budget: usize,
        now_ns: u64,
        mut on_rx: F,
    ) -> Result<NapiPollSummary, NetDriverError>
    where
        F: FnMut(usize, u16, &[u8]),
    {
        let tx_completed = self.poll_napi_prepare_and_retire_tx(
            driver_id,
            irq_grant,
            rx_lease_id,
            tx_lease_id,
            budget,
            now_ns,
        )?;
        let mut rx_completed = 0usize;
        while rx_completed < budget && !self.wire_rx_queue.is_empty() {
            match self.pop_rx_slot_into_dma()? {
                RxSlotDelivery::NoPostedRx => break,
                RxSlotDelivery::DroppedOversized => continue,
                RxSlotDelivery::Delivered {
                    desc_index,
                    status_flags,
                    bytes,
                } => {
                    on_rx(desc_index, status_flags, &bytes);
                    self.recycle_wire_buf(bytes);
                    rx_completed += 1;
                }
            }
        }
        let (irq_acknowledged, irq_masked, work_remaining) = self.finish_napi_irq();
        Ok(NapiPollSummary {
            rx_completed,
            tx_completed,
            irq_acknowledged,
            irq_masked,
            work_remaining,
        })
    }

    /// Buffer-reusing variant of [`Self::poll_napi`] writing RX packets into `out` and recycling
    /// prior `out.rx_packets` buffers back into the wire RX pool for zero steady-state heap
    /// allocations.
    #[expect(
        clippy::too_many_arguments,
        reason = "public NAPI poll API preserves explicit capability and ring lease handles"
    )]
    pub fn poll_napi_into(
        &mut self,
        driver_id: u64,
        irq_grant: GrantHandle,
        rx_lease_id: RingLeaseId,
        tx_lease_id: RingLeaseId,
        budget: usize,
        now_ns: u64,
        out: &mut NapiPollOutcome,
    ) -> Result<(), NetDriverError> {
        for prev in out.rx_packets.drain(..) {
            self.recycle_wire_buf(prev.bytes);
        }
        let tx_completed = self.poll_napi_prepare_and_retire_tx(
            driver_id,
            irq_grant,
            rx_lease_id,
            tx_lease_id,
            budget,
            now_ns,
        )?;
        while out.rx_packets.len() < budget && !self.wire_rx_queue.is_empty() {
            match self.pop_rx_slot_into_dma()? {
                RxSlotDelivery::NoPostedRx => break,
                RxSlotDelivery::DroppedOversized => continue,
                RxSlotDelivery::Delivered {
                    desc_index,
                    status_flags,
                    bytes,
                } => {
                    out.rx_packets.push(ReceivedPacket {
                        desc_index,
                        status_flags,
                        bytes,
                    });
                }
            }
        }
        let (irq_acknowledged, irq_masked, work_remaining) = self.finish_napi_irq();
        out.tx_completed = tx_completed;
        out.irq_acknowledged = irq_acknowledged;
        out.irq_masked = irq_masked;
        out.work_remaining = work_remaining;
        Ok(())
    }

    /// Runs up to `budget <= MAX_NAPI_POLL_BUDGET (64)` packets of mediated TX retirement and RX delivery.
    pub fn poll_napi(
        &mut self,
        driver_id: u64,
        irq_grant: GrantHandle,
        rx_lease_id: RingLeaseId,
        tx_lease_id: RingLeaseId,
        budget: usize,
        now_ns: u64,
    ) -> Result<NapiPollOutcome, NetDriverError> {
        let mut out = NapiPollOutcome::default();
        self.poll_napi_into(
            driver_id,
            irq_grant,
            rx_lease_id,
            tx_lease_id,
            budget,
            now_ns,
            &mut out,
        )?;
        Ok(out)
    }

    fn raise_irq(&mut self, now_ns: u64) {
        if now_ns.saturating_sub(self.irq_tick_ns) >= 1_000_000 {
            self.irq_tick_ns = now_ns;
            self.irqs_this_tick = 0;
            self.irq_masked = false;
        }
        if self.irq_masked || self.irqs_this_tick >= MAX_IRQS_PER_TICK {
            self.irq_masked = true;
            self.irq_pending = true;
            self.irqs_coalesced = self.irqs_coalesced.saturating_add(1);
            return;
        }
        self.irqs_this_tick = self.irqs_this_tick.saturating_add(1);
        self.irq_pending = true;
        self.irqs_delivered = self.irqs_delivered.saturating_add(1);
    }

    /// Injects a deterministic fault mode for recovery verification.
    pub fn inject_fault(&mut self, mode: NetFaultMode) {
        self.fault_mode = mode;
        match mode {
            NetFaultMode::None => {}
            NetFaultMode::LinkDown => {
                self.link.link_up = false;
            }
            NetFaultMode::IommuFault { .. } => {
                if let Some(tok) = self.iommu.as_mut() {
                    tok.mark_faulted();
                }
            }
            NetFaultMode::TxHang
            | NetFaultMode::WatchdogTimeout
            | NetFaultMode::DeviceDisconnected => {}
        }
    }

    /// Reads an allowed PCI BAR0 status/MTU register via a valid `PciMmio` handle (or denies forged).
    pub fn mmio_read_u32(
        &mut self,
        driver_id: u64,
        mmio_grant: GrantHandle,
        offset: u32,
    ) -> Result<u32, NetDriverError> {
        self.require_active_session(driver_id)?;
        let req = PciMmioReq {
            offset,
            width: 4,
            value: 0,
        };
        self.grants
            .check_pci_mmio_read(mmio_grant, req)
            .map_err(|_| {
                self.blocked_invalid_requests += 1;
                NetDriverError::Unauthorized
            })?;
        self.grants.record_granted();
        let val = match offset {
            CTRL_OFFSET_STATUS => u32::from(self.link.link_up),
            CTRL_OFFSET_MTU => u32::from(self.link.mtu),
            CTRL_OFFSET_MAC_LO => u32::from_le_bytes([
                self.link.mac.0[0],
                self.link.mac.0[1],
                self.link.mac.0[2],
                self.link.mac.0[3],
            ]),
            CTRL_OFFSET_MAC_HI => {
                u32::from_le_bytes([self.link.mac.0[4], self.link.mac.0[5], 0, 0])
            }
            _ => 0,
        };
        Ok(val)
    }

    /// Detaches any active driver session, revokes all `GrantTable` handles, releases RX/TX ring
    /// leases and DMA backing pages, and unbinds the IOMMU domain token.
    pub fn detach_and_revoke(&mut self) -> (usize, usize, usize) {
        let revoked_grants = self.grants.revoke_all();
        let mut revoked_leases = 0usize;
        if self.rx_ring.take().is_some() {
            revoked_leases += 1;
        }
        if self.tx_ring.take().is_some() {
            revoked_leases += 1;
        }
        let freed_bytes = core::mem::take(&mut self.dma_backing).len();
        self.allocated_dma_bytes = 0;
        self.dma_iova_base = 0;
        self.driver_id = None;
        self.bundle = None;
        if let Some(mut tok) = self.iommu.take() {
            tok.deactivate();
        }
        self.wire_rx_queue.clear();
        self.wire_rx_pool.clear();
        self.irq_pending = false;
        self.irq_masked = false;
        self.irqs_this_tick = 0;
        (revoked_grants, revoked_leases, freed_bytes)
    }

    /// Resets device state after fault recovery and clears quarantine for clean restart.
    pub fn reset_device(&mut self) {
        let _ = self.detach_and_revoke();
        self.fault_mode = NetFaultMode::None;
        self.quarantined = false;
        self.link.link_up = true;
        self.resets = self.resets.saturating_add(1);
    }

    /// Returns a live telemetry & leak-audit snapshot.
    pub fn telemetry(&self) -> NicHostTelemetry {
        let mut active_ring_leases = 0usize;
        if self.rx_ring.is_some() {
            active_ring_leases += 1;
        }
        if self.tx_ring.is_some() {
            active_ring_leases += 1;
        }
        NicHostTelemetry {
            active_grants: self.grants.active_count(),
            active_ring_leases,
            allocated_dma_bytes: self.allocated_dma_bytes,
            allocated_dma_pages: self.allocated_dma_bytes / PAGE_SIZE_4K,
            iommu_active: self.iommu.is_some_and(|t| t.is_active()),
            iommu_faulted: self.iommu.is_some_and(|t| t.is_faulted()),
            quarantined: self.quarantined,
            tx_packets: self.tx_packets,
            tx_bytes: self.tx_bytes,
            rx_packets: self.rx_packets,
            rx_bytes: self.rx_bytes,
            dropped_tx: self.dropped_tx,
            dropped_rx: self.dropped_rx,
            irqs_delivered: self.irqs_delivered,
            irqs_coalesced: self.irqs_coalesced,
            napi_polls: self.napi_polls,
            blocked_invalid_requests: self.blocked_invalid_requests,
            unauthorized_memory_accesses: self.unauthorized_memory_accesses,
            unauthorized_device_accesses: self.unauthorized_device_accesses,
            resets: self.resets,
        }
    }

    fn require_active_session(&mut self, driver_id: u64) -> Result<(), NetDriverError> {
        if self.quarantined {
            self.blocked_invalid_requests += 1;
            return Err(NetDriverError::Quarantined);
        }
        if self.fault_mode == NetFaultMode::DeviceDisconnected {
            return Err(NetDriverError::DeviceDisconnected);
        }
        if driver_id == 0 || self.driver_id != Some(driver_id) {
            self.blocked_invalid_requests += 1;
            return Err(NetDriverError::Unauthorized);
        }
        Ok(())
    }

    fn require_dma_ready(
        &mut self,
        driver_id: u64,
        dma_grant: GrantHandle,
    ) -> Result<(), NetDriverError> {
        self.require_active_session(driver_id)?;
        let Some(tok) = self.iommu else {
            self.blocked_invalid_requests += 1;
            return Err(NetDriverError::IommuRequired);
        };
        if let NetFaultMode::IommuFault { bad_iova } = self.fault_mode {
            self.quarantined = true;
            self.blocked_invalid_requests += 1;
            return Err(NetDriverError::IommuFaulted(bad_iova));
        }
        if tok.is_faulted() {
            self.quarantined = true;
            self.blocked_invalid_requests += 1;
            return Err(NetDriverError::IommuFaulted(tok.iova_base()));
        }
        if !tok.is_ready_for(self.bus, self.dev, self.func) {
            self.blocked_invalid_requests += 1;
            return Err(NetDriverError::IommuRequired);
        }
        self.grants
            .authorize_dma_for_bdf(dma_grant, 4096, Some(self.bdf()))
            .map_err(|_| {
                self.blocked_invalid_requests += 1;
                NetDriverError::Unauthorized
            })?;
        Ok(())
    }

    #[inline]
    fn tx_overlaps_span(&self, iova: u64, len: usize) -> bool {
        let Some(tx) = self.tx_ring.as_ref() else {
            return false;
        };
        let end = iova.saturating_add(len as u64);
        iova < tx.info.buf_iova_end && end > tx.info.ring_iova
    }

    #[inline]
    fn rx_overlaps_span(&self, iova: u64, len: usize) -> bool {
        let Some(rx) = self.rx_ring.as_ref() else {
            return false;
        };
        let end = iova.saturating_add(len as u64);
        iova < rx.info.buf_iova_end && end > rx.info.ring_iova
    }
}

/// Fault-recovery decision returned by [`NicDriverSupervisor::recover_from_fault`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NicRecoveryReport {
    pub revoked_grants: usize,
    pub revoked_leases: usize,
    pub freed_dma_bytes: usize,
    pub rolled_back_to: Option<u32>,
    pub restart_decision: RestartDecision,
}

/// Supervisor pairing `DriverRegistry` rollback and `ServiceRestartPolicy` backoff with
/// unconditional IOMMU/ring-lease teardown on NIC faults.
#[derive(Clone, Debug)]
pub struct NicDriverSupervisor {
    pub driver_name: String,
    pub registry: DriverRegistry,
    pub policy: ServiceRestartPolicy,
    pub clean_recoveries: u64,
    pub rollbacks: u64,
}

impl NicDriverSupervisor {
    pub fn new(driver_name: &str, max_restarts: u32) -> Self {
        Self {
            driver_name: String::from(driver_name),
            registry: DriverRegistry::default(),
            policy: ServiceRestartPolicy::new(max_restarts),
            clean_recoveries: 0,
            rollbacks: 0,
        }
    }

    /// Handles a fault/timeout/IOMMU abort with unconditional grant & lease reclamation and reset.
    pub fn recover_from_fault(
        &mut self,
        now_ns: u64,
        rollback_on_fault: bool,
        host: &mut MediatedNicHost,
    ) -> NicRecoveryReport {
        let (revoked_grants, revoked_leases, freed_dma_bytes) = host.detach_and_revoke();
        host.reset_device();
        let rolled_back_to = if rollback_on_fault {
            match self.registry.rollback(&self.driver_name) {
                Ok(rev) => {
                    self.rollbacks = self.rollbacks.saturating_add(1);
                    Some(rev)
                }
                Err(_) => None,
            }
        } else {
            None
        };
        let restart_decision = self.policy.on_unexpected_exit(now_ns, false);
        NicRecoveryReport {
            revoked_grants,
            revoked_leases,
            freed_dma_bytes,
            rolled_back_to,
            restart_decision,
        }
    }

    /// Restarts an isolated NIC driver instance against a freshly bound [`IommuDomainToken`].
    pub fn restart_driver(
        &mut self,
        now_ns: u64,
        driver_id: u64,
        manifest: &DriverManifest,
        iommu: IommuDomainToken,
        host: &mut MediatedNicHost,
    ) -> Result<NicGrantBundle, NetDriverError> {
        if self.policy.state == ServiceRunState::Backoff && self.policy.restart_due(now_ns) {
            self.policy.on_restart_launched();
        } else {
            self.policy
                .on_manual_start()
                .map_err(|_| NetDriverError::Unauthorized)?;
        }
        let bundle = host.attach_driver(driver_id, manifest, iommu, now_ns)?;
        self.clean_recoveries = self.clean_recoveries.saturating_add(1);
        Ok(bundle)
    }
}

/// Zero-allocation variant of [`build_test_ethernet_frame`] writing the frame directly into
/// caller-owned `out`.
pub fn build_test_ethernet_frame_into(
    dst_mac: [u8; 6],
    src_mac: [u8; 6],
    ethertype: u16,
    payload: &[u8],
    out: &mut Vec<u8>,
) -> Result<(), NetDriverError> {
    let _ = validate_unicast_mac(src_mac)?;
    let frame_len = ETH_HEADER_LEN
        .saturating_add(payload.len())
        .max(MIN_ETH_FRAME_BYTES);
    if frame_len > MAX_ETH_FRAME_BYTES {
        return Err(NetDriverError::InvalidFrameSize {
            len: frame_len,
            min: MIN_ETH_FRAME_BYTES,
            max: MAX_ETH_FRAME_BYTES,
        });
    }
    out.clear();
    out.resize(frame_len, 0);
    out[0..6].copy_from_slice(&dst_mac);
    out[6..12].copy_from_slice(&src_mac);
    out[12..14].copy_from_slice(&ethertype.to_be_bytes());
    out[ETH_HEADER_LEN..ETH_HEADER_LEN + payload.len()].copy_from_slice(payload);
    Ok(())
}

/// Builds a standard IEEE 802.3 loopback/test Ethernet frame (`>= 60` bytes) with deterministic bytes.
pub fn build_test_ethernet_frame(
    dst_mac: [u8; 6],
    src_mac: [u8; 6],
    ethertype: u16,
    payload: &[u8],
) -> Result<Vec<u8>, NetDriverError> {
    let mut out = Vec::new();
    build_test_ethernet_frame_into(dst_mac, src_mac, ethertype, payload, &mut out)?;
    Ok(out)
}

/// Hardware identity and PCI location of one mediated network adapter target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NetPciTarget {
    pub vendor_id: u16,
    pub device_id: u16,
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
}

/// Constructs a canonical capability-scoped PCI network adapter [`DriverManifest`].
pub fn build_net_driver_manifest(
    name: &str,
    revision: u32,
    target: NetPciTarget,
    dma_budget_bytes: usize,
) -> DriverManifest {
    let NetPciTarget {
        vendor_id,
        device_id,
        bus,
        dev,
        func,
    } = target;
    let hash_seed = (revision as u8).wrapping_add(0x41);
    DriverManifest {
        name: String::from(name),
        abi_version: crate::driver_sdk::DRIVER_ABI_VERSION,
        revision,
        rollback_revision: (revision > 1).then_some(revision - 1),
        source_sha256: Some([hash_seed; 32]),
        elf_sha256: [hash_seed.wrapping_add(1); 32],
        device: DeviceMatch::Pci {
            vendor_id,
            device_id,
        },
        capabilities: vec![
            DriverCapability::PciMmio {
                bus,
                dev,
                func,
                bar_index: 0,
                max_bytes: 4096,
                allow_write: true,
            },
            DriverCapability::PciDma {
                bus,
                dev,
                func,
                max_dma_bytes: dma_budget_bytes,
                iommu_required: true,
            },
            DriverCapability::PciIrq { bus, dev, func },
        ],
        dma_budget_bytes,
        launch_mode: DriverLaunchMode::Service,
    }
}

/// Summary produced by [`run_kernel_selftest`] for `POST /drivers/net/selftest`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NetDriverSelftestSummary {
    pub tx_packets: u64,
    pub rx_packets: u64,
    pub blocked_invalid_requests: u64,
    pub fault_recovery_cycles: u64,
    pub leaked_dma_bytes: usize,
    pub active_grants_after: usize,
    pub active_leases_after: usize,
}

fn fmt_net_driver_err(prefix: &str, err: &NetDriverError) -> String {
    let mut out = String::with_capacity(prefix.len() + 64);
    out.push_str(prefix);
    match err {
        NetDriverError::IommuRequired => out.push_str("IommuRequired"),
        NetDriverError::IommuFaulted(addr) => {
            out.push_str("IommuFaulted(");
            push_u64_dec(&mut out, *addr);
            out.push(')');
        }
        NetDriverError::PolicyRejected(p) => {
            out.push_str("PolicyRejected(");
            match p {
                DriverPolicyError::InvalidName => out.push_str("InvalidName"),
                DriverPolicyError::UnsupportedAbi(v) => {
                    out.push_str("UnsupportedAbi(");
                    push_u64_dec(&mut out, *v);
                    out.push(')');
                }
                DriverPolicyError::MissingHash => out.push_str("MissingHash"),
                DriverPolicyError::InvalidRollbackRevision => {
                    out.push_str("InvalidRollbackRevision")
                }
                DriverPolicyError::NoCapabilities => out.push_str("NoCapabilities"),
                DriverPolicyError::TooManyCapabilities => out.push_str("TooManyCapabilities"),
                DriverPolicyError::DuplicateCapability => out.push_str("DuplicateCapability"),
                DriverPolicyError::CapabilityDeviceMismatch => {
                    out.push_str("CapabilityDeviceMismatch")
                }
                DriverPolicyError::InvalidRegisterBounds => out.push_str("InvalidRegisterBounds"),
                DriverPolicyError::IommuRequiredForDma => out.push_str("IommuRequiredForDma"),
                DriverPolicyError::DmaBudgetExceeded => out.push_str("DmaBudgetExceeded"),
                DriverPolicyError::DmaBudgetMismatch => out.push_str("DmaBudgetMismatch"),
            }
            out.push(')');
        }
        NetDriverError::Unauthorized => out.push_str("Unauthorized"),
        NetDriverError::InvalidArgument(msg) => {
            out.push_str("InvalidArgument(\"");
            out.push_str(msg);
            out.push_str("\")");
        }
        NetDriverError::OutOfBoundsIova { iova, len } => {
            out.push_str("OutOfBoundsIova { iova: ");
            push_u64_dec(&mut out, *iova);
            out.push_str(", len: ");
            push_u64_dec(&mut out, *len as u64);
            out.push_str(" }");
        }
        NetDriverError::UnalignedAddress {
            addr,
            required_align,
        } => {
            out.push_str("UnalignedAddress { addr: ");
            push_u64_dec(&mut out, *addr);
            out.push_str(", required_align: ");
            push_u64_dec(&mut out, *required_align as u64);
            out.push_str(" }");
        }
        NetDriverError::OverlappingDescriptorIova { iova } => {
            out.push_str("OverlappingDescriptorIova { iova: ");
            push_u64_dec(&mut out, *iova);
            out.push_str(" }");
        }
        NetDriverError::DmaBudgetExceeded { requested, budget } => {
            out.push_str("DmaBudgetExceeded { requested: ");
            push_u64_dec(&mut out, *requested as u64);
            out.push_str(", budget: ");
            push_u64_dec(&mut out, *budget as u64);
            out.push_str(" }");
        }
        NetDriverError::RingFull => out.push_str("RingFull"),
        NetDriverError::Empty => out.push_str("Empty"),
        NetDriverError::InvalidFrameSize { len, min, max } => {
            out.push_str("InvalidFrameSize { len: ");
            push_u64_dec(&mut out, *len as u64);
            out.push_str(", min: ");
            push_u64_dec(&mut out, *min as u64);
            out.push_str(", max: ");
            push_u64_dec(&mut out, *max as u64);
            out.push_str(" }");
        }
        NetDriverError::InvalidMac(mac) => {
            out.push_str("InvalidMac([");
            for (i, &b) in mac.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                push_u64_dec(&mut out, u64::from(b));
            }
            out.push_str("])");
        }
        NetDriverError::InvalidMtu(mtu) => {
            out.push_str("InvalidMtu(");
            push_u64_dec(&mut out, u64::from(*mtu));
            out.push(')');
        }
        NetDriverError::InvalidOffloadFlags(flags) => {
            out.push_str("InvalidOffloadFlags(");
            push_u64_dec(&mut out, u64::from(*flags));
            out.push(')');
        }
        NetDriverError::LinkDown => out.push_str("LinkDown"),
        NetDriverError::TxTimeout => out.push_str("TxTimeout"),
        NetDriverError::WatchdogExpired => out.push_str("WatchdogExpired"),
        NetDriverError::DeviceDisconnected => out.push_str("DeviceDisconnected"),
        NetDriverError::Quarantined => out.push_str("Quarantined"),
    }
    out
}

fn fmt_leaked_state_err(cycle: u64, t: &NicHostTelemetry) -> String {
    let mut msg = String::with_capacity(128);
    msg.push_str("leaked state after fault cycle ");
    push_u64_dec(&mut msg, cycle);
    msg.push_str(": grants=");
    push_u64_dec(&mut msg, t.active_grants as u64);
    msg.push_str(" leases=");
    push_u64_dec(&mut msg, t.active_ring_leases as u64);
    msg.push_str(" dma_bytes=");
    push_u64_dec(&mut msg, t.allocated_dma_bytes as u64);
    msg
}

impl NetDriverSelftestSummary {
    /// Appends the selftest summary as compact JSON directly into `out` without clearing existing
    /// content, enabling zero-allocation embedding inside larger JSON payloads.
    pub fn append_json_into(&self, out: &mut String) {
        out.push_str("{\"tx_packets\":");
        push_u64_dec(out, self.tx_packets);
        out.push_str(",\"rx_packets\":");
        push_u64_dec(out, self.rx_packets);
        out.push_str(",\"blocked_invalid_requests\":");
        push_u64_dec(out, self.blocked_invalid_requests);
        out.push_str(",\"fault_recovery_cycles\":");
        push_u64_dec(out, self.fault_recovery_cycles);
        out.push_str(",\"leaked_dma_bytes\":");
        push_u64_dec(out, self.leaked_dma_bytes as u64);
        out.push_str(",\"active_grants_after\":");
        push_u64_dec(out, self.active_grants_after as u64);
        out.push_str(",\"active_leases_after\":");
        push_u64_dec(out, self.active_leases_after as u64);
        out.push('}');
    }

    /// Clears `out` and formats the selftest summary as compact JSON with zero heap allocations
    /// once `out` has capacity.
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        self.append_json_into(out);
    }

    /// Formats the selftest summary as compact JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(224);
        self.append_json_into(&mut out);
        out
    }
}

/// Runs a deterministic in-kernel verification of mandatory IOMMU denial, bounded RX/TX ring
/// loopback, adversarial request blocking, and multi-cycle fault recovery with zero leaks.
pub fn run_kernel_selftest() -> Result<NetDriverSelftestSummary, String> {
    let (bus, dev, func) = (0u8, 4u8, 0u8);
    let (vid, did) = (0x8086u16, 0x10C9u16);
    let mac = [0x02, 0x43, 0x52, 0x4E, 0x04, 0x01];
    let budget = 256 * 1024;
    let target = NetPciTarget {
        vendor_id: vid,
        device_id: did,
        bus,
        dev,
        func,
    };
    let manifest = build_net_driver_manifest("net-selftest", 1, target, budget);

    let mut host = MediatedNicHost::new(bus, dev, func, vid, did, mac)
        .map_err(|e| fmt_net_driver_err("init failed: ", &e))?;

    // 1. Mandatory IOMMU gate MUST deny inactive IOMMU domain.
    let inactive = IommuDomainToken::inactive(DRIVER_PCI_DOMID, bus, dev, func);
    if host.attach_driver(1, &manifest, inactive, 1_000).is_ok() {
        return Err(String::from(
            "inactive IOMMU token was unexpectedly accepted",
        ));
    }

    // 2. Bind active IOMMU domain + allocate bounded ring leases + exchange 128 packets.
    let mut now = 1_000_000u64;
    let tok = IommuDomainToken::bind_active(
        DRIVER_PCI_DOMID,
        bus,
        dev,
        func,
        DRIVER_DMA_IOVA_BASE,
        budget,
    )
    .map_err(|e| fmt_net_driver_err("bind IOMMU failed: ", &e))?;
    let bundle = host
        .attach_driver(1, &manifest, tok, now)
        .map_err(|e| fmt_net_driver_err("attach failed: ", &e))?;
    let (rx_lease, tx_lease) = host
        .allocate_ring_leases(1, bundle.dma_handle, 16, DEFAULT_MTU)
        .map_err(|e| fmt_net_driver_err("ring alloc failed: ", &e))?;
    host.configure_link(
        1,
        bundle.mmio_handle,
        mac,
        DEFAULT_MTU,
        TX_OFFLOAD_IPV4_CSUM | TX_OFFLOAD_TCP_CSUM,
        true,
    )
    .map_err(|e| fmt_net_driver_err("configure link failed: ", &e))?;

    let mut pkt = Vec::with_capacity(MIN_ETH_FRAME_BYTES);
    let mut poll = NapiPollOutcome::default();
    for i in 0..128usize {
        let rx_slot = i % rx_lease.info().desc_count;
        let tx_slot = i % tx_lease.info().desc_count;
        let rx_iova = rx_lease.slot_iova(rx_slot).ok_or("bad rx slot")?;
        let tx_iova = tx_lease.slot_iova(tx_slot).ok_or("bad tx slot")?;
        host.post_rx_descriptor(
            1,
            bundle.dma_handle,
            rx_lease.id(),
            NetDescriptor {
                buf_iova: rx_iova,
                len: (ETH_HEADER_LEN + DEFAULT_MTU as usize) as u16,
                offload_flags: 0,
                status_flags: 0,
            },
        )
        .map_err(|e| fmt_net_driver_err("post_rx failed: ", &e))?;
        build_test_ethernet_frame_into(mac, mac, 0x0800, &[i as u8; 46], &mut pkt)
            .map_err(|e| fmt_net_driver_err("frame build failed: ", &e))?;
        host.submit_tx_descriptor(
            1,
            bundle.dma_handle,
            tx_lease.id(),
            NetDescriptor {
                buf_iova: tx_iova,
                len: pkt.len() as u16,
                offload_flags: 0,
                status_flags: 0,
            },
            &pkt,
            now,
        )
        .map_err(|e| fmt_net_driver_err("submit_tx failed: ", &e))?;
        now += 1_000;
        host.poll_napi_into(
            1,
            bundle.irq_handle,
            rx_lease.id(),
            tx_lease.id(),
            64,
            now,
            &mut poll,
        )
        .map_err(|e| fmt_net_driver_err("poll_napi failed: ", &e))?;
        if poll.tx_completed != 1 || poll.rx_packets.len() != 1 || poll.rx_packets[0].bytes != pkt {
            return Err(String::from("loopback RX/TX parity mismatch"));
        }
    }

    // 3. Adversarial boundary checks (forged handle, OOB IOVA, invalid MAC/MTU, swapped rings).
    build_test_ethernet_frame_into(mac, mac, 0x0800, &[0xAA; 46], &mut pkt)
        .map_err(|e| fmt_net_driver_err("frame build failed: ", &e))?;
    let bad_checks = [
        host.submit_tx_descriptor(
            1,
            GrantHandle(0),
            tx_lease.id(),
            NetDescriptor {
                buf_iova: tx_lease.slot_iova(0).unwrap(),
                len: pkt.len() as u16,
                offload_flags: 0,
                status_flags: 0,
            },
            &pkt,
            now,
        )
        .is_err(),
        host.submit_tx_descriptor(
            1,
            bundle.dma_handle,
            rx_lease.id(),
            NetDescriptor {
                buf_iova: rx_lease.slot_iova(0).unwrap(),
                len: pkt.len() as u16,
                offload_flags: 0,
                status_flags: 0,
            },
            &pkt,
            now,
        )
        .is_err(),
        host.submit_tx_descriptor(
            1,
            bundle.dma_handle,
            tx_lease.id(),
            NetDescriptor {
                buf_iova: 0x1000,
                len: pkt.len() as u16,
                offload_flags: 0,
                status_flags: 0,
            },
            &pkt,
            now,
        )
        .is_err(),
        host.configure_link(1, bundle.mmio_handle, [0x01, 0, 0, 0, 0, 1], 1500, 0, true)
            .is_err(),
        host.configure_link(1, bundle.mmio_handle, mac, 9001, 0, true)
            .is_err(),
    ];
    if bad_checks.iter().any(|ok| !*ok) {
        return Err(String::from(
            "adversarial request unexpectedly bypassed mediation",
        ));
    }

    // 4. Multi-cycle fault recovery verifying zero leaks.
    let mut supervisor = NicDriverSupervisor::new("net-selftest", 32);
    supervisor.policy.on_manual_start().map_err(String::from)?;
    let total_tx = host.telemetry().tx_packets;
    let total_rx = host.telemetry().rx_packets;
    let blocked = host.telemetry().blocked_invalid_requests;

    for cycle in 0u64..10 {
        let fault = match cycle % 4 {
            0 => NetFaultMode::TxHang,
            1 => NetFaultMode::WatchdogTimeout,
            2 => NetFaultMode::IommuFault {
                bad_iova: 0xDEAD_0000,
            },
            _ => NetFaultMode::LinkDown,
        };
        host.inject_fault(fault);
        now += DEFAULT_WATCHDOG_TIMEOUT_NS;
        let _ = supervisor.recover_from_fault(now, false, &mut host);
        let t = host.telemetry();
        if t.active_grants != 0 || t.active_ring_leases != 0 || t.allocated_dma_bytes != 0 {
            return Err(fmt_leaked_state_err(cycle, &t));
        }
        now += 1_000_000_000;
        let fresh_tok = IommuDomainToken::bind_active(
            DRIVER_PCI_DOMID,
            bus,
            dev,
            func,
            DRIVER_DMA_IOVA_BASE,
            budget,
        )
        .map_err(|e| fmt_net_driver_err("rebind failed: ", &e))?;
        let re_bundle = supervisor
            .restart_driver(now, 10 + cycle, &manifest, fresh_tok, &mut host)
            .map_err(|e| fmt_net_driver_err("restart failed: ", &e))?;
        let _ = host
            .allocate_ring_leases(10 + cycle, re_bundle.dma_handle, 16, DEFAULT_MTU)
            .map_err(|e| fmt_net_driver_err("reallocate rings failed: ", &e))?;
    }
    let _ = host.detach_and_revoke();
    let end = host.telemetry();
    if end.unauthorized_memory_accesses != 0 || end.unauthorized_device_accesses != 0 {
        return Err(String::from("unauthorized hardware/memory access detected"));
    }

    Ok(NetDriverSelftestSummary {
        tx_packets: total_tx,
        rx_packets: total_rx,
        blocked_invalid_requests: blocked,
        fault_recovery_cycles: 10,
        leaked_dma_bytes: end.allocated_dma_bytes,
        active_grants_after: end.active_grants,
        active_leases_after: end.active_ring_leases,
    })
}

enum RxSlotDelivery {
    NoPostedRx,
    DroppedOversized,
    Delivered {
        desc_index: usize,
        status_flags: u16,
        bytes: Vec<u8>,
    },
}

fn validate_buffer_span(
    info: &DmaRingLeaseInfo,
    buf_iova: u64,
    len: usize,
) -> Result<(), NetDriverError> {
    if !buf_iova.is_multiple_of(BUFFER_ALIGN_BYTES as u64) {
        return Err(NetDriverError::UnalignedAddress {
            addr: buf_iova,
            required_align: BUFFER_ALIGN_BYTES,
        });
    }
    let Some(end) = buf_iova.checked_add(len as u64) else {
        return Err(NetDriverError::OutOfBoundsIova {
            iova: buf_iova,
            len,
        });
    };
    if buf_iova < info.buf_iova_start || end > info.buf_iova_end {
        return Err(NetDriverError::OutOfBoundsIova {
            iova: buf_iova,
            len,
        });
    }
    Ok(())
}

fn spans_overlap(a_start: u64, a_len: usize, b_start: u64, b_len: usize) -> bool {
    let a_end = a_start.saturating_add(a_len as u64);
    let b_end = b_start.saturating_add(b_len as u64);
    a_start < b_end && b_start < a_end
}

fn desc_overlaps_active_rx(active: &VecDeque<PostedRxSlot>, iova: u64, len: usize) -> bool {
    active
        .iter()
        .any(|slot| spans_overlap(slot.buf_iova, slot.capacity, iova, len))
}

fn desc_overlaps_active_tx(active: &VecDeque<PendingTxSlot>, iova: u64, len: usize) -> bool {
    active
        .iter()
        .any(|slot| spans_overlap(slot.buf_iova, slot.len, iova, len))
}
