//! Pure `no_std` USB CDC-NCM 1.0 descriptor parser, NTB16 framer/deframer, and scoped L2 Ethernet
//! bridge state for wired USB VR headset networking (for example Meta Quest 3 `2833:5018`).

#![forbid(unsafe_code)]

use crate::surface::Binding;
use alloc::{collections::VecDeque, vec::Vec};

/// Minimum valid Ethernet II header length (6 dst + 6 src + 2 ethertype).
pub const MIN_ETH_FRAME: usize = 14;
/// Maximum standard Ethernet frame length including optional 802.1Q tag (14 + 4 + 1500).
pub const MAX_ETH_FRAME: usize = 1518;
/// Default USB CDC-NCM NTB buffer capacity (16 KiB — divides 64 KiB cleanly for xHCI TRBs).
pub const DEFAULT_NTB_SIZE: usize = 16 * 1024;
/// Maximum inbound (RX) frames buffered from the headset before tail-dropping.
/// Kept tight so tracking/input packets from the headset stay low-latency.
pub const MAX_QUEUED_FRAMES: usize = 128;
/// Maximum outbound (TX) frames buffered toward USB Bulk-OUT before tail-dropping.
/// Sized for 80+ Mbps 120 Hz VR HEVC IDR keyframe bursts (~512 x 1.5 KiB <= 768 KiB)
/// without dropping packets during brief concurrent Venus desktop blits.
pub const MAX_TX_QUEUED_FRAMES: usize = 512;

const NTH16_SIG: [u8; 4] = *b"NCMH";
const NDP16_NO_CRC_SIG: [u8; 4] = *b"NCM0";
const NDP16_CRC_SIG: [u8; 4] = *b"NCM1";
const NTH16_LEN: usize = 12;
const NDP16_MIN_LEN: usize = 16;
const MAX_NDP_CHAIN: usize = 16;

/// Parsed USB CDC-NCM interface and endpoint topology from a USB configuration descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NcmConfig {
    pub comm_iface: u8,
    pub data_iface: u8,
    pub data_alt: u8,
    pub bulk_in_ep: u8,
    pub bulk_in_mps: u16,
    pub bulk_in_burst: u8,
    pub bulk_out_ep: u8,
    pub bulk_out_mps: u16,
    pub bulk_out_burst: u8,
    pub mac_string_idx: u8,
    pub max_segment_size: u16,
}

/// Device-reported NTB16 framing parameters from USB CDC-NCM `GET_NTB_PARAMETERS` (28 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NtbParams {
    pub supports_ntb32: bool,
    pub in_max_size: u32,
    pub out_max_size: u32,
    pub out_divisor: u16,
    pub out_payload_remainder: u16,
    pub out_ndp_alignment: u16,
    pub out_max_datagrams: u16,
}

impl Default for NtbParams {
    fn default() -> Self {
        Self {
            supports_ntb32: false,
            in_max_size: DEFAULT_NTB_SIZE as u32,
            out_max_size: DEFAULT_NTB_SIZE as u32,
            out_divisor: 4,
            out_payload_remainder: 0,
            out_ndp_alignment: 4,
            out_max_datagrams: 16,
        }
    }
}

impl NtbParams {
    /// Parses a 28-byte USB CDC-NCM `GET_NTB_PARAMETERS` response. Returns `None` if NTB16 is
    /// unsupported or if sizes/alignments are invalid.
    pub fn parse(raw: &[u8]) -> Option<Self> {
        if raw.len() < 28 {
            return None;
        }
        let w_length = u16::from_le_bytes([raw[0], raw[1]]);
        let formats = u16::from_le_bytes([raw[2], raw[3]]);
        if w_length < 28 || (formats & 0x0001) == 0 {
            return None;
        }
        let in_max_size = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
        let out_max_size = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]);
        let out_divisor = u16::from_le_bytes([raw[20], raw[21]]).max(1);
        let out_payload_remainder = u16::from_le_bytes([raw[22], raw[23]]);
        let out_ndp_alignment = u16::from_le_bytes([raw[24], raw[25]]).max(4);
        let out_max_datagrams = u16::from_le_bytes([raw[26], raw[27]]);
        if in_max_size < 2048 || out_max_size < 2048 {
            return None;
        }
        Some(Self {
            supports_ntb32: (formats & 0x0002) != 0,
            in_max_size,
            out_max_size,
            out_divisor,
            out_payload_remainder,
            out_ndp_alignment,
            out_max_datagrams,
        })
    }

    /// Negotiated `SET_NTB_INPUT_SIZE` value clamped to both our host DMA slot and device max.
    pub fn negotiated_in_size(&self, host_cap: usize) -> u32 {
        self.in_max_size.min(host_cap as u32).max(2048)
    }
}

/// Scans a raw USB configuration descriptor for a CDC-NCM (`0x02/0x0D`) control interface and its
/// paired CDC Data (`0x0A`) alternate setting carrying Bulk-IN and Bulk-OUT endpoints.
pub fn parse_ncm_config(cfg: &[u8]) -> Option<NcmConfig> {
    let mut comm_iface: Option<u8> = None;
    let mut union_data_iface: Option<u8> = None;
    let mut mac_string_idx = 0u8;
    let mut max_segment_size = 1514u16;

    // Pass 1: locate CDC-NCM communication interface and its CDC functional descriptors.
    let mut in_ncm_comm = false;
    let mut pos = 0usize;
    while pos + 2 <= cfg.len() {
        let len = cfg[pos] as usize;
        let dtype = cfg[pos + 1];
        if len < 2 || pos + len > cfg.len() {
            break;
        }
        if dtype == 4 && len >= 9 {
            let iface_num = cfg[pos + 2];
            let alt = cfg[pos + 3];
            let cls = cfg[pos + 5];
            let sub = cfg[pos + 6];
            in_ncm_comm = comm_iface.is_none() && alt == 0 && cls == 0x02 && sub == 0x0D;
            if in_ncm_comm {
                comm_iface = Some(iface_num);
            }
        } else if in_ncm_comm && dtype == 0x24 && len >= 3 {
            match cfg[pos + 2] {
                0x06 if len >= 5 => {
                    // CDC Union Functional Descriptor: [len, 0x24, 0x06, master, slave0]
                    union_data_iface = Some(cfg[pos + 4]);
                }
                0x0F if len >= 13 => {
                    // CDC Ethernet Networking Functional Descriptor
                    mac_string_idx = cfg[pos + 3];
                    max_segment_size = u16::from_le_bytes([cfg[pos + 8], cfg[pos + 9]]);
                }
                _ => {}
            }
        }
        pos += len;
    }

    let comm_iface = comm_iface?;

    // Pass 2: locate the matching CDC Data (0x0A) alternate setting with Bulk-IN + Bulk-OUT.
    #[derive(Clone, Copy)]
    struct Candidate {
        iface: u8,
        alt: u8,
        in_ep: u8,
        in_mps: u16,
        in_burst: u8,
        out_ep: u8,
        out_mps: u16,
        out_burst: u8,
    }

    let mut cur: Option<Candidate> = None;
    let mut last_dir = 0u8; // 1 = IN, 2 = OUT
    let mut best: Option<Candidate> = None;

    let mut pos = 0usize;
    while pos + 2 <= cfg.len() {
        let len = cfg[pos] as usize;
        let dtype = cfg[pos + 1];
        if len < 2 || pos + len > cfg.len() {
            break;
        }
        if dtype == 4 && len >= 9 {
            if let Some(c) = cur.take()
                && c.in_ep != 0
                && c.out_ep != 0
                && best.is_none()
            {
                best = Some(c);
            }
            last_dir = 0;
            let iface = cfg[pos + 2];
            let alt = cfg[pos + 3];
            let cls = cfg[pos + 5];
            let matches_data = cls == 0x0A
                && match union_data_iface {
                    Some(target) => iface == target,
                    None => iface != comm_iface,
                };
            if matches_data {
                cur = Some(Candidate {
                    iface,
                    alt,
                    in_ep: 0,
                    in_mps: 0,
                    in_burst: 0,
                    out_ep: 0,
                    out_mps: 0,
                    out_burst: 0,
                });
            }
        } else if dtype == 5 && len >= 7 {
            last_dir = 0;
            if let Some(ref mut c) = cur {
                let ep = cfg[pos + 2];
                let attrs = cfg[pos + 3];
                let mps =
                    (u16::from_le_bytes([cfg[pos + 4], cfg[pos + 5]]) & 0x7FF).clamp(64, 1024);
                if (attrs & 0x03) == 2 {
                    if (ep & 0x80) != 0 && c.in_ep == 0 {
                        c.in_ep = ep;
                        c.in_mps = mps;
                        last_dir = 1;
                    } else if (ep & 0x80) == 0 && c.out_ep == 0 {
                        c.out_ep = ep;
                        c.out_mps = mps;
                        last_dir = 2;
                    }
                }
            }
        } else if dtype == 0x30 && len >= 6 && last_dir != 0 {
            let burst = cfg[pos + 2].min(15);
            if let Some(ref mut c) = cur {
                if last_dir == 1 {
                    c.in_burst = burst;
                } else if last_dir == 2 {
                    c.out_burst = burst;
                }
            }
            last_dir = 0;
        }
        pos += len;
    }
    if let Some(c) = cur.take()
        && c.in_ep != 0
        && c.out_ep != 0
        && best.is_none()
    {
        best = Some(c);
    }

    let c = best?;
    Some(NcmConfig {
        comm_iface,
        data_iface: c.iface,
        data_alt: c.alt,
        bulk_in_ep: c.in_ep,
        bulk_in_mps: c.in_mps,
        bulk_in_burst: c.in_burst,
        bulk_out_ep: c.out_ep,
        bulk_out_mps: c.out_mps,
        bulk_out_burst: c.out_burst,
        mac_string_idx,
        max_segment_size: max_segment_size.clamp(1514, 9000),
    })
}

/// Parses a USB UTF-16LE string descriptor containing 12 hex digits into a 6-byte Ethernet MAC.
pub fn parse_mac_utf16le(desc: &[u8]) -> Option<[u8; 6]> {
    if desc.len() < 2 + 24 || desc[1] != 3 {
        return None;
    }
    let hex_val = |c: u16| -> Option<u8> {
        match c {
            0x30..=0x39 => Some((c - 0x30) as u8),
            0x41..=0x46 => Some((c - 0x41 + 10) as u8),
            0x61..=0x66 => Some((c - 0x61 + 10) as u8),
            _ => None,
        }
    };
    let mut mac = [0u8; 6];
    for (i, byte) in mac.iter_mut().enumerate() {
        let off = 2 + i * 4;
        let hi = hex_val(u16::from_le_bytes([desc[off], desc[off + 1]]))?;
        let lo = hex_val(u16::from_le_bytes([desc[off + 2], desc[off + 3]]))?;
        *byte = (hi << 4) | lo;
    }
    Some(mac)
}

/// Error returned when validating an inbound USB CDC-NCM NTB16 transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NcmError {
    Truncated,
    BadNthSignature,
    BadHeaderLength,
    BadBlockLength,
    BadNdpOffset,
    BadNdpSignature,
    BadNdpLength,
    NdpChainTooDeep,
    DatagramOutOfBounds,
}

fn align_up(pos: usize, align: usize) -> Option<usize> {
    let a = align.max(1);
    let rem = pos % a;
    if rem == 0 {
        Some(pos)
    } else {
        pos.checked_add(a - rem)
    }
}

fn align_payload(pos: usize, divisor: u16, remainder: u16) -> Option<usize> {
    let d = usize::from(divisor.max(1));
    let r = usize::from(remainder) % d;
    let cur = pos % d;
    let pad = if cur <= r { r - cur } else { d - cur + r };
    pos.checked_add(pad)
}

/// Encodes one or more L2 Ethernet frames into a USB CDC-NCM 1.0 NTB16 block inside `dst`.
///
/// Honors `params` alignment/divisor/remainder constraints and pads exact multiples of `out_mps`
/// (when strictly smaller than the negotiated NTB max size) by 4 bytes so Bulk-OUT transfers always
/// terminate cleanly with a short packet.
pub fn encode_ntb16(
    frames: &[&[u8]],
    seq: u16,
    params: &NtbParams,
    out_mps: u16,
    dst: &mut [u8],
) -> Option<usize> {
    if frames.is_empty() {
        return None;
    }
    let max_dgs = usize::from(params.out_max_datagrams);
    if max_dgs > 0 && frames.len() > max_dgs {
        return None;
    }
    let max_len = dst
        .len()
        .min(params.out_max_size as usize)
        .min(usize::from(u16::MAX));
    let ndp_idx = align_up(NTH16_LEN, usize::from(params.out_ndp_alignment.max(4)))?;
    let ndp_len = 8usize.checked_add(frames.len().checked_add(1)?.checked_mul(4)?)?;
    let ndp_end = ndp_idx.checked_add(ndp_len)?;
    if ndp_end > max_len {
        return None;
    }

    if ndp_idx > NTH16_LEN {
        dst[NTH16_LEN..ndp_idx].fill(0);
    }
    dst[ndp_end - 4..ndp_end].fill(0);

    let mut cursor = ndp_end;
    for (i, frame) in frames.iter().enumerate() {
        if frame.len() < MIN_ETH_FRAME || frame.len() > MAX_ETH_FRAME {
            return None;
        }
        let start = align_payload(cursor, params.out_divisor, params.out_payload_remainder)?;
        let end = start.checked_add(frame.len())?;
        if end > max_len {
            return None;
        }
        if start > cursor {
            dst[cursor..start].fill(0);
        }
        dst[start..end].copy_from_slice(frame);
        let entry_off = ndp_idx + 8 + i * 4;
        dst[entry_off..entry_off + 2].copy_from_slice(&(start as u16).to_le_bytes());
        dst[entry_off + 2..entry_off + 4].copy_from_slice(&(frame.len() as u16).to_le_bytes());
        cursor = end;
    }

    let mut block_len = cursor;
    let mps = usize::from(out_mps);
    if mps > 0 && block_len.is_multiple_of(mps) && block_len < max_len {
        let pad = 4usize.min(max_len - block_len);
        dst[block_len..block_len + pad].fill(0);
        block_len += pad;
    }

    // Write NTH16 header
    dst[0..4].copy_from_slice(&NTH16_SIG);
    dst[4..6].copy_from_slice(&(NTH16_LEN as u16).to_le_bytes());
    dst[6..8].copy_from_slice(&seq.to_le_bytes());
    dst[8..10].copy_from_slice(&(block_len as u16).to_le_bytes());
    dst[10..12].copy_from_slice(&(ndp_idx as u16).to_le_bytes());

    // Write NDP16 header (terminator entry after last datagram is already zeroed)
    dst[ndp_idx..ndp_idx + 4].copy_from_slice(&NDP16_NO_CRC_SIG);
    dst[ndp_idx + 4..ndp_idx + 6].copy_from_slice(&(ndp_len as u16).to_le_bytes());
    dst[ndp_idx + 6..ndp_idx + 8].copy_from_slice(&0u16.to_le_bytes());

    Some(block_len)
}

/// Validates and decodes an inbound USB CDC-NCM 1.0 NTB16 block, invoking `on_frame` for each
/// extracted Ethernet II frame and returning the number of yielded frames.
pub fn decode_ntb16<'a>(
    ntb: &'a [u8],
    mut on_frame: impl FnMut(&'a [u8]),
) -> Result<usize, NcmError> {
    if ntb.len() < NTH16_LEN {
        return Err(NcmError::Truncated);
    }
    if ntb[0..4] != NTH16_SIG {
        return Err(NcmError::BadNthSignature);
    }
    let hdr_len = u16::from_le_bytes([ntb[4], ntb[5]]) as usize;
    if hdr_len != NTH16_LEN {
        return Err(NcmError::BadHeaderLength);
    }
    let raw_block_len = u16::from_le_bytes([ntb[8], ntb[9]]) as usize;
    let block_len = if raw_block_len == 0 {
        ntb.len()
    } else if raw_block_len < NTH16_LEN || raw_block_len > ntb.len() {
        return Err(NcmError::BadBlockLength);
    } else {
        raw_block_len
    };

    let mut ndp_idx = u16::from_le_bytes([ntb[10], ntb[11]]) as usize;
    let mut yielded = 0usize;
    let mut depth = 0usize;

    while ndp_idx != 0 {
        depth += 1;
        if depth > MAX_NDP_CHAIN {
            return Err(NcmError::NdpChainTooDeep);
        }
        if ndp_idx < NTH16_LEN || ndp_idx + NDP16_MIN_LEN > block_len {
            return Err(NcmError::BadNdpOffset);
        }
        let sig = &ntb[ndp_idx..ndp_idx + 4];
        let has_crc = if sig == NDP16_NO_CRC_SIG {
            false
        } else if sig == NDP16_CRC_SIG {
            true
        } else {
            return Err(NcmError::BadNdpSignature);
        };
        let ndp_len = u16::from_le_bytes([ntb[ndp_idx + 4], ntb[ndp_idx + 5]]) as usize;
        if ndp_len < NDP16_MIN_LEN || !ndp_len.is_multiple_of(4) || ndp_idx + ndp_len > block_len {
            return Err(NcmError::BadNdpLength);
        }
        let next_ndp = u16::from_le_bytes([ntb[ndp_idx + 6], ntb[ndp_idx + 7]]) as usize;

        let mut off = ndp_idx + 8;
        let end = ndp_idx + ndp_len;
        while off + 4 <= end {
            let dg_idx = u16::from_le_bytes([ntb[off], ntb[off + 1]]) as usize;
            let dg_len = u16::from_le_bytes([ntb[off + 2], ntb[off + 3]]) as usize;
            off += 4;
            if dg_idx == 0 && dg_len == 0 {
                break;
            }
            if dg_idx < NTH16_LEN || dg_idx + dg_len > block_len {
                return Err(NcmError::DatagramOutOfBounds);
            }
            let frame_len = if has_crc {
                dg_len.checked_sub(4).ok_or(NcmError::DatagramOutOfBounds)?
            } else {
                dg_len
            };
            if (MIN_ETH_FRAME..=MAX_ETH_FRAME).contains(&frame_len) {
                on_frame(&ntb[dg_idx..dg_idx + frame_len]);
                yielded += 1;
            }
        }
        ndp_idx = next_ndp;
    }

    Ok(yielded)
}

/// Snapshot of the scoped USB CDC-NCM bridge status for diagnostics and `/gpu/service/status`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UsbNetStats {
    pub link_up: bool,
    pub vendor: u16,
    pub product: u16,
    pub mac: [u8; 6],
    pub leased: bool,
    pub rx_frames: u64,
    pub tx_frames: u64,
    pub rx_dropped: u64,
    pub tx_dropped: u64,
    pub tx_queue_drops: u64,
    pub tx_peak_queued: usize,
    pub rx_errors: u64,
}

const MAX_RECYCLED_BUFS: usize = 64;

/// Single-owner L2 Ethernet frame bridge between the host xHCI USB CDC-NCM driver and one scoped
/// VR guest (`usb0` TAP interface).
#[derive(Default)]
pub struct UsbNetBridge {
    owner: Option<Binding>,
    host_active: bool,
    link_up: bool,
    vendor: u16,
    product: u16,
    mac: [u8; 6],
    rx_queue: VecDeque<Vec<u8>>,
    tx_queue: VecDeque<Vec<u8>>,
    free_bufs: Vec<Vec<u8>>,
    rx_frames: u64,
    tx_frames: u64,
    rx_dropped: u64,
    tx_dropped: u64,
    tx_queue_drops: u64,
    tx_peak_queued: usize,
    rx_errors: u64,
}

impl UsbNetBridge {
    pub const fn new() -> Self {
        Self {
            owner: None,
            host_active: false,
            link_up: false,
            vendor: 0,
            product: 0,
            mac: [0; 6],
            rx_queue: VecDeque::new(),
            tx_queue: VecDeque::new(),
            free_bufs: Vec::new(),
            rx_frames: 0,
            tx_frames: 0,
            rx_dropped: 0,
            tx_dropped: 0,
            tx_queue_drops: 0,
            tx_peak_queued: 0,
            rx_errors: 0,
        }
    }

    fn alloc_frame_buf(&mut self, frame: &[u8]) -> Vec<u8> {
        let mut buf = self
            .free_bufs
            .pop()
            .unwrap_or_else(|| Vec::with_capacity(MAX_ETH_FRAME));
        buf.clear();
        buf.extend_from_slice(frame);
        buf
    }

    fn recycle_buf(&mut self, mut buf: Vec<u8>) {
        if self.free_bufs.len() < MAX_RECYCLED_BUFS && buf.capacity() >= MAX_ETH_FRAME {
            buf.clear();
            self.free_bufs.push(buf);
        }
    }

    fn drain_queues(&mut self) {
        while let Some(buf) = self.rx_queue.pop_front() {
            self.recycle_buf(buf);
        }
        while let Some(buf) = self.tx_queue.pop_front() {
            self.recycle_buf(buf);
        }
    }

    /// Marks the physical USB CDC-NCM link up after xHCI binding completes.
    pub fn attach_device(&mut self, vendor: u16, product: u16, mac: [u8; 6]) {
        self.link_up = true;
        self.vendor = vendor;
        self.product = product;
        self.mac = mac;
        self.drain_queues();
    }

    /// Marks the physical USB CDC-NCM link down after xHCI hotplug detach.
    pub fn detach_device(&mut self) {
        self.link_up = false;
        self.vendor = 0;
        self.product = 0;
        self.mac = [0; 6];
        self.drain_queues();
    }

    /// Grants exclusive USB CDC-NCM bridge ownership to `owner`. Returns `false` if already leased.
    pub fn open_lease(&mut self, owner: Binding) -> bool {
        if self.owner.is_some() {
            return false;
        }
        self.owner = Some(owner);
        self.drain_queues();
        self.tx_peak_queued = 0;
        true
    }

    /// Releases USB CDC-NCM bridge ownership if held by `owner`.
    pub fn release_lease(&mut self, owner: Binding) {
        if self.owner == Some(owner) {
            self.owner = None;
            self.drain_queues();
        }
    }

    /// Reports whether the physical USB CDC-NCM link is currently attached.
    pub fn is_attached(&self) -> bool {
        self.link_up
    }

    /// Reports whether `id` owns the active USB CDC-NCM lease.
    pub fn is_owner(&self, id: Binding) -> bool {
        self.owner == Some(id)
    }

    /// Reports whether at least one outbound frame is queued for USB Bulk-OUT.
    pub fn has_tx_pending(&self) -> bool {
        self.link_up && !self.tx_queue.is_empty()
    }

    /// Reports whether `id` has at least one inbound Ethernet frame waiting to be delivered.
    pub fn guest_readable(&self, id: Binding) -> bool {
        self.owner == Some(id) && !self.rx_queue.is_empty()
    }

    /// Enables or disables direct bare-metal host L2 frame delivery when no guest holds a lease.
    pub fn set_host_active(&mut self, active: bool) {
        self.host_active = active;
        if !active && self.owner.is_none() {
            self.drain_queues();
        }
    }

    /// Returns the attached USB gadget MAC address (or all zeroes when detached).
    pub const fn device_mac(&self) -> [u8; 6] {
        self.mac
    }

    /// Pops one inbound USB CDC-NCM Ethernet frame into caller-owned `dst` for the bare-metal
    /// host when unleased (`Some(0)` when empty or oversized, `None` when leased/inactive).
    pub fn host_recv_into(&mut self, dst: &mut [u8]) -> Option<usize> {
        if self.owner.is_some() || !self.host_active {
            return None;
        }
        let Some(frame) = self.rx_queue.pop_front() else {
            return Some(0);
        };
        let len = if frame.len() <= dst.len() {
            dst[..frame.len()].copy_from_slice(&frame);
            frame.len()
        } else {
            self.rx_dropped = self.rx_dropped.saturating_add(1);
            0
        };
        self.recycle_buf(frame);
        Some(len)
    }

    /// Pops one inbound USB CDC-NCM Ethernet frame for the bare-metal host when no guest lease is held.
    pub fn host_recv(&mut self) -> Option<Vec<u8>> {
        if self.owner.is_some() || !self.host_active {
            return None;
        }
        self.rx_queue.pop_front()
    }

    // Transfer frames from the IPv6 stack without copying their payloads.
    // Backpressure leaves unsent frames with the stack for its next poll.
    pub(crate) fn accept_host_frames(&mut self, frames: &mut VecDeque<Vec<u8>>) {
        if self.owner.is_some() || !self.host_active || !self.link_up {
            return;
        }
        let count = frames.len().min(MAX_TX_QUEUED_FRAMES - self.tx_queue.len());
        self.tx_queue.extend(frames.drain(..count));
        self.tx_peak_queued = self.tx_peak_queued.max(self.tx_queue.len());
        self.tx_frames = self.tx_frames.saturating_add(count as u64);
    }

    /// Enqueues one outbound bare-metal host Ethernet frame toward USB Bulk-OUT when unleased.
    pub fn host_send(&mut self, frame: &[u8]) -> bool {
        if self.owner.is_some()
            || !self.host_active
            || !self.link_up
            || frame.len() < MIN_ETH_FRAME
            || frame.len() > MAX_ETH_FRAME
        {
            self.tx_dropped = self.tx_dropped.saturating_add(1);
            return false;
        }
        if self.tx_queue.len() >= MAX_TX_QUEUED_FRAMES {
            self.tx_dropped = self.tx_dropped.saturating_add(1);
            self.tx_queue_drops = self.tx_queue_drops.saturating_add(1);
            return false;
        }
        let buf = self.alloc_frame_buf(frame);
        self.tx_queue.push_back(buf);
        if self.tx_queue.len() > self.tx_peak_queued {
            self.tx_peak_queued = self.tx_queue.len();
        }
        self.tx_frames = self.tx_frames.saturating_add(1);
        true
    }

    /// Enqueues an inbound Ethernet frame decoded from USB CDC-NCM for the active VR guest or host.
    pub fn push_from_usb(&mut self, frame: &[u8]) {
        if (self.owner.is_none() && !self.host_active)
            || frame.len() < MIN_ETH_FRAME
            || frame.len() > MAX_ETH_FRAME
        {
            return;
        }
        if self.rx_queue.len() >= MAX_QUEUED_FRAMES {
            self.rx_dropped = self.rx_dropped.saturating_add(1);
            return;
        }
        let buf = self.alloc_frame_buf(frame);
        self.rx_queue.push_back(buf);
        self.rx_frames = self.rx_frames.saturating_add(1);
    }

    /// Records a malformed inbound NTB16 transfer error from the xHCI Bulk-IN path.
    pub fn note_rx_error(&mut self) {
        self.rx_errors = self.rx_errors.saturating_add(1);
    }

    /// Pops one inbound Ethernet frame into `dst` for `id`. Returns `None` if `id` is not leased,
    /// `Some(0)` if no frame is queued, or `Some(len)` on delivery.
    pub fn guest_recv(&mut self, id: Binding, dst: &mut [u8]) -> Option<usize> {
        if self.owner != Some(id) {
            return None;
        }
        let Some(frame) = self.rx_queue.pop_front() else {
            return Some(0);
        };
        let out = if frame.len() > dst.len() {
            self.rx_dropped = self.rx_dropped.saturating_add(1);
            0
        } else {
            dst[..frame.len()].copy_from_slice(&frame);
            frame.len()
        };
        self.recycle_buf(frame);
        Some(out)
    }

    /// Enqueues an outbound Ethernet frame from VR guest `id` toward USB CDC-NCM Bulk-OUT.
    /// Returns `None` if `id` is not leased, `Some(0)` if link is down or queue full/invalid.
    pub fn guest_send(&mut self, id: Binding, frame: &[u8]) -> Option<usize> {
        if self.owner != Some(id) {
            return None;
        }
        if !self.link_up || frame.len() < MIN_ETH_FRAME || frame.len() > MAX_ETH_FRAME {
            self.tx_dropped = self.tx_dropped.saturating_add(1);
            return Some(0);
        }
        if self.tx_queue.len() >= MAX_TX_QUEUED_FRAMES {
            self.tx_dropped = self.tx_dropped.saturating_add(1);
            self.tx_queue_drops = self.tx_queue_drops.saturating_add(1);
            return Some(0);
        }
        let buf = self.alloc_frame_buf(frame);
        self.tx_queue.push_back(buf);
        if self.tx_queue.len() > self.tx_peak_queued {
            self.tx_peak_queued = self.tx_queue.len();
        }
        self.tx_frames = self.tx_frames.saturating_add(1);
        Some(frame.len())
    }

    /// Pops the next outbound Ethernet frame into `dst` and recycles the internal frame buffer.
    pub fn pop_for_usb_into(&mut self, dst: &mut [u8]) -> Option<usize> {
        if !self.link_up {
            while let Some(buf) = self.tx_queue.pop_front() {
                self.recycle_buf(buf);
            }
            return None;
        }
        let frame = self.tx_queue.pop_front()?;
        let len = if frame.len() <= dst.len() {
            dst[..frame.len()].copy_from_slice(&frame);
            frame.len()
        } else {
            self.tx_dropped = self.tx_dropped.saturating_add(1);
            0
        };
        self.recycle_buf(frame);
        (len > 0).then_some(len)
    }

    /// Pops the next outbound Ethernet frame for the host xHCI Bulk-OUT pump.
    pub fn pop_for_usb(&mut self) -> Option<Vec<u8>> {
        if !self.link_up {
            while let Some(buf) = self.tx_queue.pop_front() {
                self.recycle_buf(buf);
            }
            return None;
        }
        self.tx_queue.pop_front()
    }

    /// Encodes as many queued outbound Ethernet frames as fit into one NTB16 block directly into
    /// `dst`, removing the encoded frames from the queue on success.
    pub fn encode_next_ntb16(
        &mut self,
        seq: u16,
        params: &NtbParams,
        out_mps: u16,
        dst: &mut [u8],
    ) -> Option<usize> {
        if !self.link_up {
            while let Some(buf) = self.tx_queue.pop_front() {
                self.recycle_buf(buf);
            }
            return None;
        }
        if self.tx_queue.is_empty() {
            return None;
        }
        const MAX_BATCH: usize = 16;
        let max_len = dst
            .len()
            .min(params.out_max_size as usize)
            .min(usize::from(u16::MAX));
        let max_dgs = if params.out_max_datagrams == 0 {
            MAX_BATCH
        } else {
            usize::from(params.out_max_datagrams).min(MAX_BATCH)
        };
        let ndp_idx = align_up(NTH16_LEN, usize::from(params.out_ndp_alignment.max(4)))?;

        // Linear upper-bound pass on frame count before checking exact padding alignment.
        let limit = self.tx_queue.len().min(max_dgs);
        let mut upper_k = 0usize;
        let mut raw_sum = 0usize;
        for (i, frame) in self.tx_queue.iter().take(limit).enumerate() {
            let flen = frame.len();
            if !(MIN_ETH_FRAME..=MAX_ETH_FRAME).contains(&flen) {
                break;
            }
            let Some(ndp_len) = 8usize.checked_add((i + 2) * 4) else {
                break;
            };
            let Some(sum) = raw_sum.checked_add(flen) else {
                break;
            };
            if ndp_idx.checked_add(ndp_len)?.checked_add(sum)? > max_len {
                break;
            }
            raw_sum = sum;
            upper_k = i + 1;
        }

        let mut best_k = 0usize;
        for k in (1..=upper_k).rev() {
            let ndp_len = 8 + (k + 1) * 4;
            let mut cursor = ndp_idx + ndp_len;
            let mut fits = cursor <= max_len;
            if fits {
                for frame in self.tx_queue.iter().take(k) {
                    let Some(start) =
                        align_payload(cursor, params.out_divisor, params.out_payload_remainder)
                    else {
                        fits = false;
                        break;
                    };
                    let Some(end) = start.checked_add(frame.len()) else {
                        fits = false;
                        break;
                    };
                    if end > max_len {
                        fits = false;
                        break;
                    }
                    cursor = end;
                }
            }
            if fits {
                best_k = k;
                break;
            }
        }

        if best_k == 0 {
            if let Some(bad) = self.tx_queue.pop_front() {
                self.recycle_buf(bad);
            }
            self.tx_dropped = self.tx_dropped.saturating_add(1);
            return None;
        }

        let mut refs: [&[u8]; MAX_BATCH] = [&[]; MAX_BATCH];
        for (slot, frame) in refs.iter_mut().zip(self.tx_queue.iter().take(best_k)) {
            *slot = frame.as_slice();
        }
        let len = encode_ntb16(&refs[..best_k], seq, params, out_mps, dst)?;
        for _ in 0..best_k {
            if let Some(buf) = self.tx_queue.pop_front() {
                self.recycle_buf(buf);
            }
        }
        Some(len)
    }

    /// Returns a point-in-time snapshot of link state and packet counters.
    pub fn stats(&self) -> UsbNetStats {
        UsbNetStats {
            link_up: self.link_up,
            vendor: self.vendor,
            product: self.product,
            mac: self.mac,
            leased: self.owner.is_some(),
            rx_frames: self.rx_frames,
            tx_frames: self.tx_frames,
            rx_dropped: self.rx_dropped,
            tx_dropped: self.tx_dropped,
            tx_queue_drops: self.tx_queue_drops,
            tx_peak_queued: self.tx_peak_queued,
            rx_errors: self.rx_errors,
        }
    }
}
