//! Mediated generic USB interface binding policy, bounded DMA page pool, and transfer/recovery
//! state machine shared between the kernel xHCI host and deterministic host tests (Track F Stage 4b).

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use crate::driver_sdk::{USB_MAX_BULK_LEN, USB_MAX_IFACE_EPS, UsbEndpointDesc};
use crate::worker::{EAGAIN, EINVAL, EIO};
use crate::{usb_adb, usb_ncm};

pub const MAX_GENERIC_USB_DEVICES: usize = 8;
pub const GENERIC_USB_DMA_BYTES: usize = 4096;
pub const GENERIC_USB_MAX_RX_BUF: usize = 16 * 1024;
pub const GENERIC_USB_MAX_CONFIG_BYTES: usize = 2048;
pub const GENERIC_USB_MAX_POLL_EVENTS: usize = 64;
pub const GENERIC_USB_CMD_TIMEOUT_MS: u64 = 10;
pub const GENERIC_USB_MAX_DMA_POOL_PAGES: usize =
    MAX_GENERIC_USB_DEVICES * (1 + 2 * USB_MAX_IFACE_EPS);

/// One alt-setting 0 interface parsed from a complete nonessential USB configuration descriptor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedGenericIface {
    pub iface_num: u8,
    pub class: u8,
    pub subclass: u8,
    pub protocol: u8,
    pub endpoints: Vec<UsbEndpointDesc>,
}

/// Zero-allocation summary of one interface from [`validate_generic_usb_config`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GenericUsbIfaceSummary {
    pub iface_num: u8,
    pub class: u8,
    pub subclass: u8,
    pub protocol: u8,
    pub bulk_eps: u8,
}

/// Zero-allocation stack summary produced by [`validate_generic_usb_config`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GenericUsbConfigSummary {
    pub total_interfaces: u8,
    pub total_bulk_eps: u8,
    pub iface_count: usize,
    pub ifaces: [GenericUsbIfaceSummary; 8],
}

/// Complete, validated nonessential USB device descriptor eligible for generic Ring-3 mediation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParsedGenericUsb {
    pub total_interfaces: u8,
    pub interfaces: Vec<ParsedGenericIface>,
}

impl ParsedGenericUsb {
    /// Creates an empty reusable container for [`parse_generic_usb_config_into`].
    pub const fn empty() -> Self {
        Self {
            total_interfaces: 0,
            interfaces: Vec::new(),
        }
    }

    /// Formats parsed descriptor metadata as compact JSON directly into `out`.
    pub fn write_status_json_into(&self, out: &mut String) {
        out.clear();
        let bulk_eps: usize = self.interfaces.iter().map(|i| i.endpoints.len()).sum();
        let _ = write!(
            out,
            "{{\"total_interfaces\":{},\"parsed_interfaces\":{},\"bulk_eps\":{}}}",
            self.total_interfaces,
            self.interfaces.len(),
            bulk_eps
        );
    }
}

/// Returns `true` when `(cls, sub, proto)` belongs to a kernel-reserved USB class
/// (HID, Mass Storage, Hub, CDC-NCM, or ADB).
pub fn is_reserved_usb_interface(cls: u8, sub: u8, proto: u8) -> bool {
    // Reserve HID (class 3), ALL Mass Storage (class 8: BOT, UAS, CBI), Hubs (class 9),
    // CDC-NCM (02/0D), and ADB (FF/42/01) unconditionally, independent of kernel slot capacity.
    matches!(cls, 3 | 8 | 9)
        || (cls == 0x02 && sub == 0x0D)
        || (cls == 0xFF && sub == 0x42 && proto == 0x01)
}

fn parse_generic_usb_config_inner(
    cfg: &[u8],
    expected_total_len: usize,
    dev_class: u8,
    vendor_id: u16,
    product_id: u16,
    mut out: Option<&mut ParsedGenericUsb>,
) -> Option<GenericUsbConfigSummary> {
    if vendor_id == 0 || product_id == 0 || matches!(dev_class, 3 | 8 | 9) {
        return None;
    }
    if !(9..=GENERIC_USB_MAX_CONFIG_BYTES).contains(&expected_total_len)
        || cfg.len() != expected_total_len
    {
        return None;
    }
    if cfg[0] != 9 || cfg[1] != 2 {
        return None;
    }
    let declared_len = usize::from(u16::from_le_bytes([cfg[2], cfg[3]]));
    if declared_len != expected_total_len {
        return None;
    }
    let b_num_interfaces = cfg[4];
    if b_num_interfaces == 0 || b_num_interfaces > 8 {
        return None;
    }
    if usb_ncm::parse_ncm_config(cfg).is_some() || usb_adb::parse_adb_config(cfg).is_some() {
        return None;
    }

    let mut summary = GenericUsbConfigSummary {
        total_interfaces: b_num_interfaces,
        total_bulk_eps: 0,
        iface_count: 0,
        ifaces: [GenericUsbIfaceSummary::default(); 8],
    };
    let mut cur_iface: Option<usize> = None;
    let mut last_ep: Option<(usize, usize)> = None;
    let mut seen_dcis: u32 = 0;
    let mut total_bulk_eps = 0usize;

    let mut pos = 0usize;
    while pos < cfg.len() {
        if pos + 2 > cfg.len() {
            return None;
        }
        let len = usize::from(cfg[pos]);
        let dtype = cfg[pos + 1];
        if len < 2 || pos + len > cfg.len() {
            return None;
        }
        match dtype {
            4 => {
                if len < 9 {
                    return None;
                }
                let iface_num = cfg[pos + 2];
                let alt_setting = cfg[pos + 3];
                let cls = cfg[pos + 5];
                let sub = cfg[pos + 6];
                let proto = cfg[pos + 7];
                if is_reserved_usb_interface(cls, sub, proto) {
                    return None;
                }
                cur_iface = None;
                last_ep = None;
                if alt_setting == 0 {
                    if summary.ifaces[..summary.iface_count]
                        .iter()
                        .any(|i| i.iface_num == iface_num)
                        || summary.iface_count >= 8
                    {
                        return None;
                    }
                    let ii = summary.iface_count;
                    summary.ifaces[ii] = GenericUsbIfaceSummary {
                        iface_num,
                        class: cls,
                        subclass: sub,
                        protocol: proto,
                        bulk_eps: 0,
                    };
                    summary.iface_count = ii + 1;
                    if let Some(target) = out.as_deref_mut() {
                        if ii < target.interfaces.len() {
                            let slot = &mut target.interfaces[ii];
                            slot.iface_num = iface_num;
                            slot.class = cls;
                            slot.subclass = sub;
                            slot.protocol = proto;
                            slot.endpoints.clear();
                        } else {
                            target.interfaces.push(ParsedGenericIface {
                                iface_num,
                                class: cls,
                                subclass: sub,
                                protocol: proto,
                                endpoints: Vec::new(),
                            });
                        }
                    }
                    cur_iface = Some(ii);
                }
            }
            5 => {
                if len < 7 {
                    return None;
                }
                last_ep = None;
                let ep_addr = cfg[pos + 2];
                let attrs = cfg[pos + 3];
                let mps_raw = u16::from_le_bytes([cfg[pos + 4], cfg[pos + 5]]) & 0x7FF;
                let interval = cfg[pos + 6];
                if let Some(ii) = cur_iface
                    && (attrs & 0x03) == 2
                {
                    if total_bulk_eps >= USB_MAX_IFACE_EPS {
                        return None;
                    }
                    let ep_num = ep_addr & 0x0F;
                    let dci = if (ep_addr & 0x80) != 0 {
                        ep_num * 2 + 1
                    } else {
                        ep_num * 2
                    };
                    if !(2..32).contains(&dci) || (seen_dcis & (1u32 << dci)) != 0 {
                        return None;
                    }
                    seen_dcis |= 1u32 << dci;
                    total_bulk_eps += 1;
                    summary.ifaces[ii].bulk_eps += 1;
                    if let Some(target) = out.as_deref_mut() {
                        let eps = &mut target.interfaces[ii].endpoints;
                        eps.push(UsbEndpointDesc {
                            ep_addr,
                            attrs,
                            mps: mps_raw.clamp(8, 1024),
                            burst: 0,
                            interval,
                        });
                        last_ep = Some((ii, eps.len() - 1));
                    } else {
                        last_ep = Some((ii, usize::from(summary.ifaces[ii].bulk_eps - 1)));
                    }
                }
            }
            0x30 => {
                if len < 6 {
                    return None;
                }
                if let Some((ii, ei)) = last_ep.take()
                    && let Some(target) = out.as_deref_mut()
                {
                    target.interfaces[ii].endpoints[ei].burst = cfg[pos + 2].min(15);
                }
            }
            _ => {
                last_ep = None;
            }
        }
        pos += len;
    }

    if summary.iface_count != usize::from(b_num_interfaces) || total_bulk_eps == 0 {
        return None;
    }
    summary.total_bulk_eps = total_bulk_eps as u8;
    if let Some(target) = out {
        target.total_interfaces = b_num_interfaces;
        target.interfaces.truncate(summary.iface_count);
    }
    Some(summary)
}

/// Validates a complete USB configuration descriptor on the stack with zero heap allocations.
pub fn validate_generic_usb_config(
    cfg: &[u8],
    expected_total_len: usize,
    dev_class: u8,
    vendor_id: u16,
    product_id: u16,
) -> Option<GenericUsbConfigSummary> {
    parse_generic_usb_config_inner(
        cfg,
        expected_total_len,
        dev_class,
        vendor_id,
        product_id,
        None,
    )
}

/// Validates and parses a USB configuration descriptor into `out`, reusing existing interface
/// and endpoint `Vec` allocations for zero steady-state heap churn.
pub fn parse_generic_usb_config_into(
    cfg: &[u8],
    expected_total_len: usize,
    dev_class: u8,
    vendor_id: u16,
    product_id: u16,
    out: &mut ParsedGenericUsb,
) -> Option<()> {
    parse_generic_usb_config_inner(
        cfg,
        expected_total_len,
        dev_class,
        vendor_id,
        product_id,
        Some(out),
    )?;
    Some(())
}

/// Validates a complete USB configuration descriptor for generic Ring-3 mediation.
///
/// Rejects truncated or malformed descriptors, `wTotalLength` / `bNumInterfaces` mismatches,
/// hubs, HID, all class-8 mass storage transports, CDC-NCM, and ADB independently of whether
/// kernel driver slots are currently occupied.
pub fn parse_generic_usb_config(
    cfg: &[u8],
    expected_total_len: usize,
    dev_class: u8,
    vendor_id: u16,
    product_id: u16,
) -> Option<ParsedGenericUsb> {
    let mut parsed = ParsedGenericUsb::empty();
    parse_generic_usb_config_into(
        cfg,
        expected_total_len,
        dev_class,
        vendor_id,
        product_id,
        &mut parsed,
    )?;
    Some(parsed)
}

/// Resolves live matching USB device instance IDs for a manifest grant.
///
/// Returns `Ok(None)` when absent, `Ok(Some(id))` when uniquely identified, and fails closed
/// with an error when multiple identical matching devices are attached.
pub fn resolve_unique_usb_instance(
    matches: impl IntoIterator<Item = u64>,
) -> Result<Option<u64>, &'static str> {
    let mut found: Option<u64> = None;
    for id in matches {
        if id == 0 {
            continue;
        }
        if found.is_some() {
            return Err("ambiguous USB interface: multiple matching devices attached");
        }
        found = Some(id);
    }
    Ok(found)
}

/// Bounded reusable pool of 4 KiB DMA/TRB pages for generic USB endpoints.
///
/// Pages are recycled ONLY after confirmed hardware slot stop; if `DISABLE_SLOT` fails or times
/// out, pages are permanently quarantined rather than handed back out.
#[derive(Clone, Debug)]
pub struct GenericDmaPool {
    free_pages: Vec<u64>,
    capacity: usize,
    total_allocated: usize,
    pub quarantined_pages: usize,
}

impl Default for GenericDmaPool {
    fn default() -> Self {
        Self::new(GENERIC_USB_MAX_DMA_POOL_PAGES)
    }
}

impl GenericDmaPool {
    pub fn new(capacity: usize) -> Self {
        Self {
            free_pages: Vec::new(),
            capacity,
            total_allocated: 0,
            quarantined_pages: 0,
        }
    }

    pub fn free_len(&self) -> usize {
        self.free_pages.len()
    }

    pub fn total_allocated(&self) -> usize {
        self.total_allocated
    }

    pub fn alloc_with(
        &mut self,
        mut alloc_fresh: impl FnMut() -> Option<u64>,
        mut zero_page: impl FnMut(u64),
    ) -> Option<u64> {
        if let Some(pa) = self.free_pages.pop() {
            zero_page(pa);
            return Some(pa);
        }
        if self.total_allocated >= self.capacity {
            return None;
        }
        let pa = alloc_fresh()?;
        if pa == 0 {
            return None;
        }
        self.total_allocated += 1;
        Some(pa)
    }

    pub fn release(&mut self, pages: &[u64], hw_stopped: bool) {
        if !hw_stopped {
            self.quarantined_pages = self
                .quarantined_pages
                .saturating_add(pages.iter().filter(|&&p| p != 0).count());
            return;
        }
        for &pa in pages {
            if pa != 0 && self.free_pages.len() < self.capacity && !self.free_pages.contains(&pa) {
                self.free_pages.push(pa);
            }
        }
    }

    /// Pre-reserves `self.capacity` slots in the internal free-page vector so release cycles avoid
    /// heap growth.
    pub fn reserve_pool(&mut self) {
        let missing = self.capacity.saturating_sub(self.free_pages.capacity());
        if missing > 0 {
            self.free_pages.reserve(missing);
        }
    }

    /// Formats DMA pool utilization as compact JSON directly into `out`.
    pub fn write_status_json_into(&self, out: &mut String) {
        out.clear();
        let _ = write!(
            out,
            "{{\"free\":{},\"capacity\":{},\"allocated\":{},\"quarantined\":{}}}",
            self.free_pages.len(),
            self.capacity,
            self.total_allocated,
            self.quarantined_pages
        );
    }
}

/// Decoded xHCI transfer event consumed by the generic USB endpoint state machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XferEvent {
    pub slot_id: u8,
    pub dci: u8,
    pub trb_addr: u64,
    pub cc: u8,
    pub residual: usize,
}

/// Hardware-independent state for one mediated Bulk USB endpoint.
#[derive(Clone, Debug)]
pub struct GenericUsbEpState {
    pub ep_addr: u8,
    pub dci: u8,
    pub mps: u16,
    pub active_in_trb: Option<u64>,
    pub in_req_len: usize,
    pub in_zlp_seen: bool,
    pub halted: bool,
    pub unusable: bool,
    pub last_err: u32,
    pub rx_buf: Vec<u8>,
    pub rx_pos: usize,
}

impl GenericUsbEpState {
    pub fn new(ep_addr: u8, dci: u8, mps: u16) -> Self {
        Self {
            ep_addr,
            dci,
            mps,
            active_in_trb: None,
            in_req_len: 0,
            in_zlp_seen: false,
            halted: false,
            unusable: false,
            last_err: 0,
            rx_buf: Vec::new(),
            rx_pos: 0,
        }
    }

    pub const fn is_in(&self) -> bool {
        (self.ep_addr & 0x80) != 0
    }

    pub fn take_buffered(&mut self, dst: &mut [u8]) -> usize {
        if self.rx_pos >= self.rx_buf.len() || dst.is_empty() {
            return 0;
        }
        let avail = self.rx_buf.len() - self.rx_pos;
        let n = avail.min(dst.len());
        dst[..n].copy_from_slice(&self.rx_buf[self.rx_pos..self.rx_pos + n]);
        self.rx_pos += n;
        if self.rx_pos == self.rx_buf.len() {
            self.rx_buf.clear();
            self.rx_pos = 0;
        }
        n
    }

    /// Computes an MPS-aligned Bulk IN transfer length <= `GENERIC_USB_DMA_BYTES` to prevent Babble.
    pub fn aligned_in_len(&self, requested: usize) -> usize {
        let mps = usize::from(self.mps).max(8);
        let max_aligned = (GENERIC_USB_DMA_BYTES / mps).max(1) * mps;
        requested
            .max(mps)
            .div_ceil(mps)
            .saturating_mul(mps)
            .min(max_aligned)
    }

    /// Consumes a Bulk IN transfer completion ONLY when an active IN TRB is armed and its TRB
    /// pointer matches `ev.trb_addr` (rejecting stale/late completions after quiesce or reset).
    pub fn complete_in_event(
        &mut self,
        ev: XferEvent,
        copy_dma: impl FnOnce(usize, &mut Vec<u8>),
    ) -> bool {
        let Some(expected_trb) = self.active_in_trb else {
            return false;
        };
        if expected_trb == 0 || ev.trb_addr != expected_trb {
            return false;
        }
        self.active_in_trb = None;
        let cc = u32::from(ev.cc);
        if cc == 1 || cc == 13 {
            let got = self.in_req_len.saturating_sub(ev.residual);
            if got > 0 {
                if self.rx_pos > 0
                    && (self.rx_pos == self.rx_buf.len()
                        || self.rx_buf.len().saturating_add(got) > GENERIC_USB_MAX_RX_BUF)
                {
                    let rem = self.rx_buf.len().saturating_sub(self.rx_pos);
                    if rem > 0 {
                        self.rx_buf.copy_within(self.rx_pos.., 0);
                    }
                    self.rx_buf.truncate(rem);
                    self.rx_pos = 0;
                }
                let room = GENERIC_USB_MAX_RX_BUF.saturating_sub(self.rx_buf.len());
                let keep = got.min(room);
                if keep > 0 {
                    copy_dma(keep, &mut self.rx_buf);
                }
            } else {
                self.in_zlp_seen = true;
            }
        } else if !matches!(cc, 26..=28) {
            self.last_err = cc;
            if matches!(cc, 3 | 4 | 6) {
                self.halted = true;
            }
        }
        true
    }

    /// Formats live Bulk endpoint state as compact JSON directly into `out`.
    pub fn write_status_json_into(&self, out: &mut String) {
        out.clear();
        let buffered = self.rx_buf.len().saturating_sub(self.rx_pos);
        let _ = write!(
            out,
            "{{\"ep\":{},\"dci\":{},\"mps\":{},\"armed\":{},\"halted\":{},\"unusable\":{},\"buffered\":{}}}",
            self.ep_addr,
            self.dci,
            self.mps,
            self.active_in_trb.is_some(),
            self.halted,
            self.unusable,
            buffered
        );
    }
}

/// Abstract xHCI transport operations required by the shared generic USB transfer/recovery engine.
pub trait GenericUsbTransport {
    fn now_nanos(&self) -> u64;
    /// Pops the next event. Returns `Some(Ok(xfer))` for a transfer event, `Some(Err(()))` for a
    /// non-transfer event already handled/stashed, or `None` when the event ring is empty.
    fn pop_event(&mut self) -> Option<Result<XferEvent, ()>>;
    fn idle_spin(&mut self);
    fn dispatch_other_transfer(&mut self, ev: XferEvent);
    fn arm_in_trb(&mut self, len: usize) -> u64;
    fn arm_out_trb(&mut self, data: &[u8]) -> u64;
    fn copy_in_dma(&self, len: usize, dst: &mut Vec<u8>);
    /// Runs bounded (`timeout_ms`) `STOP_EP` + drain + `SET_TR_DEQ` (or `RESET_EP` fallback) while
    /// forwarding sibling endpoint completions via `dispatch_other_transfer`.
    fn stop_and_reset_ring(&mut self, timeout_ms: u64) -> bool;
    /// Runs bounded (`timeout_ms`) `RESET_EP` + `SET_TR_DEQ` (or `STOP_EP` fallback if not halted)
    /// while forwarding sibling endpoint completions.
    fn reset_halted_ring(&mut self, timeout_ms: u64) -> bool;
    /// Runs bounded (`timeout_ms`) `CLEAR_FEATURE(ENDPOINT_HALT)` over EP0 while forwarding
    /// sibling endpoint completions.
    fn clear_feature_halt(&mut self, timeout_ms: u64) -> bool;
}

/// Executes a strictly bounded Bulk IN poll/transfer against `ep`.
///
/// Enforces BOTH wall deadline and `GENERIC_USB_MAX_POLL_EVENTS` on every loop iteration
/// (including `timeout_ms == 0`), refuses unusable endpoints fail-closed until verified recovery,
/// and validates exact active TRB matching.
pub fn run_bulk_in(
    slot_id: u8,
    ep: &mut GenericUsbEpState,
    dst: &mut [u8],
    timeout_ms: u64,
    io: &mut impl GenericUsbTransport,
) -> Result<usize, i64> {
    if dst.is_empty() || dst.len() > USB_MAX_BULK_LEN || !ep.is_in() {
        return Err(EINVAL);
    }
    if ep.unusable {
        return Err(EIO);
    }
    let buffered = ep.take_buffered(dst);
    if buffered > 0 {
        return Ok(buffered);
    }
    if ep.in_zlp_seen {
        ep.in_zlp_seen = false;
        return Ok(0);
    }
    if ep.last_err != 0 {
        ep.last_err = 0;
        return Err(EIO);
    }
    if ep.halted {
        return Err(EIO);
    }
    if ep.active_in_trb.is_none() {
        let xfer_len = ep.aligned_in_len(dst.len());
        let trb_addr = io.arm_in_trb(xfer_len);
        ep.active_in_trb = Some(trb_addr);
        ep.in_req_len = xfer_len;
    }

    let deadline = io
        .now_nanos()
        .saturating_add(timeout_ms.saturating_mul(1_000_000));
    let mut events_seen = 0usize;
    let time_expired = |now: u64| {
        if timeout_ms == 0 {
            now > deadline
        } else {
            now >= deadline
        }
    };
    loop {
        if events_seen >= GENERIC_USB_MAX_POLL_EVENTS {
            return Err(EAGAIN);
        }
        if let Some(item) = io.pop_event() {
            events_seen += 1;
            if let Ok(ev) = item {
                if ev.slot_id == slot_id && ev.dci == ep.dci {
                    let matched = ep.complete_in_event(ev, |n, buf| io.copy_in_dma(n, buf));
                    if !matched {
                        if time_expired(io.now_nanos()) {
                            return Err(EAGAIN);
                        }
                        continue;
                    }
                    if ep.halted {
                        ep.unusable = true;
                        ep.last_err = 0;
                        return Err(EIO);
                    }
                    if ep.last_err != 0 {
                        ep.last_err = 0;
                        return Err(EIO);
                    }
                    let got = ep.take_buffered(dst);
                    if got > 0 {
                        return Ok(got);
                    }
                    if ep.in_zlp_seen {
                        ep.in_zlp_seen = false;
                        return Ok(0);
                    }
                    if !time_expired(io.now_nanos()) && events_seen < GENERIC_USB_MAX_POLL_EVENTS {
                        let xfer_len = ep.aligned_in_len(dst.len());
                        let trb_addr = io.arm_in_trb(xfer_len);
                        ep.active_in_trb = Some(trb_addr);
                        ep.in_req_len = xfer_len;
                        continue;
                    }
                    return Err(EAGAIN);
                }
                io.dispatch_other_transfer(ev);
            }
            if time_expired(io.now_nanos()) {
                return Err(EAGAIN);
            }
        } else {
            if io.now_nanos() >= deadline {
                return Err(EAGAIN);
            }
            io.idle_spin();
        }
    }
}

/// Executes a strictly bounded Bulk OUT transfer against `ep`, verifying the exact posted OUT TRB
/// address and marking the endpoint unusable if timeout/error ring recovery fails.
pub fn run_bulk_out(
    slot_id: u8,
    ep: &mut GenericUsbEpState,
    data: &[u8],
    timeout_ms: u64,
    io: &mut impl GenericUsbTransport,
) -> Result<usize, i64> {
    if data.len() > USB_MAX_BULK_LEN || ep.is_in() {
        return Err(EINVAL);
    }
    if ep.unusable || ep.halted {
        return Err(EIO);
    }
    let out_trb = io.arm_out_trb(data);
    let deadline = io
        .now_nanos()
        .saturating_add(timeout_ms.saturating_mul(1_000_000));
    let mut events_seen = 0usize;
    loop {
        if events_seen >= GENERIC_USB_MAX_POLL_EVENTS {
            break;
        }
        if let Some(item) = io.pop_event() {
            events_seen += 1;
            if let Ok(ev) = item {
                if ev.slot_id == slot_id && ev.dci == ep.dci {
                    if out_trb == 0 || ev.trb_addr != out_trb {
                        // Ignore stale or zero-address completion that does not match posted OUT TRB.
                        if io.now_nanos() >= deadline {
                            break;
                        }
                        continue;
                    }
                    if ev.cc == 1 || ev.cc == 13 {
                        return Ok(data.len().saturating_sub(ev.residual));
                    }
                    if matches!(ev.cc, 3 | 4 | 6) {
                        ep.halted = true;
                        ep.unusable = true;
                    }
                    return Err(EIO);
                }
                io.dispatch_other_transfer(ev);
            }
            if io.now_nanos() >= deadline {
                break;
            }
        } else {
            if io.now_nanos() >= deadline {
                break;
            }
            io.idle_spin();
        }
    }
    if !io.stop_and_reset_ring(GENERIC_USB_CMD_TIMEOUT_MS) {
        ep.unusable = true;
    }
    Err(EAGAIN)
}

/// Resets `ep` with bounded command waits; requires BOTH verified xHCI ring reset AND verified
/// `CLEAR_FEATURE(ENDPOINT_HALT)` before marking the endpoint usable again.
pub fn run_reset_ep(
    ep: &mut GenericUsbEpState,
    io: &mut impl GenericUsbTransport,
) -> Result<(), i64> {
    let was_halted = ep.halted || ep.unusable;
    ep.active_in_trb = None;
    ep.in_zlp_seen = false;
    ep.last_err = 0;
    ep.rx_buf.clear();
    ep.rx_pos = 0;

    let ring_ok = if was_halted {
        io.reset_halted_ring(GENERIC_USB_CMD_TIMEOUT_MS)
    } else {
        io.stop_and_reset_ring(GENERIC_USB_CMD_TIMEOUT_MS)
    };
    let clear_ok = ring_ok && io.clear_feature_halt(GENERIC_USB_CMD_TIMEOUT_MS);
    if ring_ok && clear_ok {
        ep.halted = false;
        ep.unusable = false;
        Ok(())
    } else {
        ep.halted = true;
        ep.unusable = true;
        Err(EIO)
    }
}

/// Stops any active Bulk IN TRB on `ep` and clears buffered RX data on driver teardown.
/// If hardware stop/reset cannot be confirmed, marks `ep.unusable = true` so subsequent drivers
/// fail closed until an explicit verified reset succeeds.
pub fn run_quiesce_ep(ep: &mut GenericUsbEpState, io: &mut impl GenericUsbTransport) {
    let had_active_in = ep.active_in_trb.take().is_some();
    ep.in_zlp_seen = false;
    ep.last_err = 0;
    ep.rx_buf.clear();
    ep.rx_pos = 0;
    if had_active_in && !io.stop_and_reset_ring(GENERIC_USB_CMD_TIMEOUT_MS) {
        ep.unusable = true;
    }
}

/// Outcome of one mediated EP0 control transfer, preserving whether EP0 ring recovery succeeded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ep0TransferOutcome {
    Completed(usize),
    Stall { recovered: bool },
    Timeout { recovered: bool },
    Error { recovered: bool },
}

/// Hardware-independent EP0 usability state for a mediated generic USB device.
///
/// Whenever EP0 timeout stop/dequeue or stall reset/dequeue recovery cannot be confirmed by the
/// xHCI controller, `unusable` stays `true` so subsequent control transfers refuse to touch
/// `ep0_dma_phys` or push new TRBs until verified recovery succeeds or the device detaches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GenericEp0State {
    pub unusable: bool,
}

/// Executes a mediated EP0 control transfer guarded by [`GenericEp0State`].
///
/// `execute` (which populates `ep0_dma_phys` and pushes Setup/Data/Status TRBs) is ONLY invoked
/// when EP0 is usable or after `recover(ctx)` confirms hardware EP0 stop/reset + `SET_TR_DEQ`.
pub fn run_ep0_control<C>(
    ep0: &mut GenericEp0State,
    ctx: &mut C,
    recover: impl FnOnce(&mut C) -> bool,
    execute: impl FnOnce(&mut C) -> Ep0TransferOutcome,
) -> Result<usize, i64> {
    if ep0.unusable {
        if !recover(ctx) {
            return Err(EIO);
        }
        ep0.unusable = false;
    }
    match execute(ctx) {
        Ep0TransferOutcome::Completed(n) => Ok(n),
        Ep0TransferOutcome::Stall { recovered }
        | Ep0TransferOutcome::Timeout { recovered }
        | Ep0TransferOutcome::Error { recovered } => {
            if !recovered {
                ep0.unusable = true;
            }
            Err(EIO)
        }
    }
}
