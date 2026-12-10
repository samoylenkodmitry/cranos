use alloc::vec::Vec;
use core::arch::asm;
use core::sync::atomic::{Ordering, fence};

use crate::cpu;
use crate::input::{self, InputEvent};
use crate::kprintln;
use crate::mem;

const PCI_CONFIG_ADDR: u16 = 0xCF8;
const PCI_CONFIG_DATA: u16 = 0xCFC;

#[inline]
unsafe fn outl(port: u16, val: u32) {
    unsafe { asm!("out dx, eax", in("dx") port, in("eax") val, options(nomem, nostack, preserves_flags)) };
}

#[inline]
unsafe fn inl(port: u16) -> u32 {
    let val: u32;
    unsafe { asm!("in eax, dx", in("dx") port, out("eax") val, options(nomem, nostack, preserves_flags)) };
    val
}

fn pci_read32(bus: u8, dev: u8, func: u8, offset: u8) -> u32 {
    let addr = 0x8000_0000u32
        | ((bus as u32) << 16)
        | ((dev as u32) << 11)
        | ((func as u32) << 8)
        | ((offset as u32) & 0xFC);
    unsafe {
        outl(PCI_CONFIG_ADDR, addr);
        inl(PCI_CONFIG_DATA)
    }
}

fn pci_write32(bus: u8, dev: u8, func: u8, offset: u8, val: u32) {
    let addr = 0x8000_0000u32
        | ((bus as u32) << 16)
        | ((dev as u32) << 11)
        | ((func as u32) << 8)
        | ((offset as u32) & 0xFC);
    unsafe {
        outl(PCI_CONFIG_ADDR, addr);
        outl(PCI_CONFIG_DATA, val);
    }
}

#[derive(Clone, Copy)]
struct PciXhci {
    bus: u8,
    dev: u8,
    func: u8,
    vendor: u16,
    device: u16,
    bar0: u64,
}

fn find_all_xhci_pci() -> Vec<PciXhci> {
    let mut found = Vec::new();
    for bus in 0..=255u8 {
        for dev in 0..32u8 {
            for func in 0..8u8 {
                let id = pci_read32(bus, dev, func, 0x00);
                if id == 0xFFFF_FFFF || id == 0 {
                    if func == 0 {
                        break;
                    }
                    continue;
                }
                let class_reg = pci_read32(bus, dev, func, 0x08);
                let class = (class_reg >> 24) as u8;
                let subclass = ((class_reg >> 16) & 0xFF) as u8;
                let prog_if = ((class_reg >> 8) & 0xFF) as u8;
                if class == 0x0C && subclass == 0x03 && prog_if == 0x30 {
                    // Enable Memory Space + Bus Master
                    let cmd = pci_read32(bus, dev, func, 0x04);
                    pci_write32(bus, dev, func, 0x04, cmd | 0x06);

                    let bar0_lo = pci_read32(bus, dev, func, 0x10);
                    let is_64 = ((bar0_lo >> 1) & 0x3) == 2;
                    let bar0_hi = if is_64 {
                        pci_read32(bus, dev, func, 0x14)
                    } else {
                        0
                    };
                    let bar0 = ((bar0_hi as u64) << 32) | ((bar0_lo & !0xF) as u64);
                    if bar0 != 0 {
                        found.push(PciXhci {
                            bus,
                            dev,
                            func,
                            vendor: (id & 0xFFFF) as u16,
                            device: (id >> 16) as u16,
                            bar0,
                        });
                    }
                }
                if func == 0 {
                    let hdr = (pci_read32(bus, dev, 0, 0x0C) >> 16) as u8;
                    if (hdr & 0x80) == 0 {
                        break;
                    }
                }
            }
        }
    }
    found
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Trb {
    param: u64,
    status: u32,
    control: u32,
}

impl Trb {
    const ZERO: Self = Self {
        param: 0,
        status: 0,
        control: 0,
    };
}

#[repr(C, align(64))]
struct ErstEntry {
    base: u64,
    size: u32,
    reserved: u32,
}

const TRB_TYPE_NORMAL: u32 = 1;
const TRB_TYPE_SETUP: u32 = 2;
const TRB_TYPE_DATA: u32 = 3;
const TRB_TYPE_STATUS: u32 = 4;
const TRB_TYPE_LINK: u32 = 6;
const TRB_TYPE_ENABLE_SLOT: u32 = 9;
const TRB_TYPE_DISABLE_SLOT: u32 = 10;
const TRB_TYPE_ADDRESS_DEVICE: u32 = 11;
const TRB_TYPE_CONFIGURE_EP: u32 = 12;
const TRB_TYPE_RESET_EP: u32 = 14;
const TRB_TYPE_SET_TR_DEQ: u32 = 16;
const TRB_TYPE_TRANSFER_EVENT: u32 = 32;
const TRB_TYPE_CMD_COMPLETION: u32 = 33;
const TRB_TYPE_PORT_STATUS_CHANGE: u32 = 34;

const MAX_PORTS_TRACKED: usize = 64;

const RING_LEN: usize = 64;
const EVENT_RING_LEN: usize = 256;

struct TrbRing {
    phys: u64,
    enq: usize,
    cycle: bool,
}

impl TrbRing {
    fn new() -> Option<Self> {
        let phys = mem::alloc_dma_zeroed(RING_LEN * 16, 4096)?;
        Some(Self {
            phys,
            enq: 0,
            cycle: true,
        })
    }

    fn push(&mut self, param: u64, status: u32, control_no_cycle: u32) -> u64 {
        let idx = self.enq;
        let ptr = unsafe { (self.phys as *mut Trb).add(idx) };
        let trb_addr = ptr as u64;
        let cyc = u32::from(self.cycle);
        unsafe {
            ptr.write_volatile(Trb {
                param,
                status,
                control: (control_no_cycle & !1) | cyc,
            });
        }
        self.enq += 1;
        if self.enq == RING_LEN - 1 {
            // Write Link TRB with Toggle Cycle bit (bit 1) wrapping to ring start.
            let link_ptr = unsafe { (self.phys as *mut Trb).add(RING_LEN - 1) };
            unsafe {
                link_ptr.write_volatile(Trb {
                    param: self.phys,
                    status: 0,
                    control: (TRB_TYPE_LINK << 10) | (1 << 1) | cyc,
                });
            }
            self.enq = 0;
            self.cycle = !self.cycle;
        }
        fence(Ordering::SeqCst);
        trb_addr
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HidKind {
    Keyboard,
    Mouse,
    AbsMouse,
}

const HID_IN_SLOTS: usize = 16;

struct HidDevice {
    port: u8,
    slot_id: u8,
    dci: u8,
    kind: HidKind,
    mps: u16,
    report_len: u16,
    ring: TrbRing,
    buf_phys: u64,
    rx_head: usize,
    rx_tail: usize,
    prev_keys: [u8; 6],
    prev_mouse_btns: u8,
    events: u64,
    errors: u32,
    halted: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ProbeOutcome {
    Bound(u8),   // bound slot_id
    NonHid,      // enumerated successfully, not a HID keyboard/mouse
    Retryable,   // transient USB/power-up failure; retry after debounce
    Empty,       // port disconnected
}

/// Descriptor summary captured for any USB device connected to an xHCI root port.
#[derive(Clone, Debug)]
pub struct UsbDeviceInfo {
    pub controller_pci: (u8, u8, u8),
    pub port: u8,
    pub speed: u8,
    pub vendor: u16,
    pub product: u16,
    pub bcd_usb: u16,
    pub dev_class: u8,
    pub dev_subclass: u8,
    pub dev_proto: u8,
    pub interfaces: Vec<(u8, u8, u8, u8)>,
    pub endpoints: Vec<(u8, u8, u16, u8)>,
}

struct XhciController {
    pci_loc: (u8, u8, u8),
    cap_base: u64,
    op_base: u64,
    db_base: u64,
    rt_base: u64,
    ctx_size: usize, // 32 or 64
    max_ports: u8,
    dcbaa: u64,
    cmd_ring: TrbRing,
    evt_ring_phys: u64,
    evt_deq: usize,
    evt_cycle: bool,
    hid_devices: Vec<HidDevice>,
    usb_devices: Vec<UsbDeviceInfo>,
    port_bound_slot: [u8; MAX_PORTS_TRACKED],
    port_probe_attempts: [u8; MAX_PORTS_TRACKED],
    port_next_retry_ns: [u64; MAX_PORTS_TRACKED],
    last_port_scan_ns: u64,
    pending_hotplug: Vec<u8>,
    raw_dev_ctx: u64,
    raw_in_ctx: u64,
    raw_ep0_phys: u64,
    raw_buf: u64,
}

fn make_setup(bm_req: u8, b_req: u8, w_val: u16, w_idx: u16, w_len: u16) -> u64 {
    (bm_req as u64)
        | ((b_req as u64) << 8)
        | ((w_val as u64) << 16)
        | ((w_idx as u64) << 32)
        | ((w_len as u64) << 48)
}

impl XhciController {
    #[inline]
    fn rd32(&self, addr: u64) -> u32 {
        unsafe { (addr as *const u32).read_volatile() }
    }

    #[inline]
    fn wr32(&self, addr: u64, val: u32) {
        unsafe { (addr as *mut u32).write_volatile(val) };
    }

    #[inline]
    fn wr64(&self, addr: u64, val: u64) {
        unsafe {
            (addr as *mut u32).write_volatile(val as u32);
            ((addr + 4) as *mut u32).write_volatile((val >> 32) as u32);
        }
    }

    #[inline]
    fn ring_doorbell(&self, slot: u8, target: u32) {
        fence(Ordering::SeqCst);
        self.wr32(self.db_base + (slot as u64) * 4, target);
    }

    fn portsc_addr(&self, port: u8) -> u64 {
        self.op_base + 0x400 + ((port as u64 - 1) * 0x10)
    }

    fn bios_handoff(&self, xecp_dwords: u32) {
        if xecp_dwords == 0 {
            return;
        }
        let mut off = (xecp_dwords as u64) * 4;
        for _ in 0..32 {
            let reg = self.rd32(self.cap_base + off);
            if reg == 0xFFFF_FFFF || reg == 0 {
                break;
            }
            let cap_id = (reg & 0xFF) as u8;
            if cap_id == 1 {
                // USBLEGSUP: claim OS ownership (bit 24) and wait for BIOS (bit 16) to clear.
                self.wr32(self.cap_base + off, reg | (1 << 24));
                let deadline = cpu::now_nanos() + 500_000_000;
                while cpu::now_nanos() < deadline {
                    let cur = self.rd32(self.cap_base + off);
                    if (cur & (1 << 16)) == 0 {
                        break;
                    }
                    cpu::busy_wait_us(1000);
                }
                // Clear legacy SMI enables in USBLEGCTLSTS (offset + 4).
                let ctl = self.rd32(self.cap_base + off + 4);
                self.wr32(self.cap_base + off + 4, (ctl & 0x000E_0000) | 0xE000_0000);
                return;
            }
            let next = ((reg >> 8) & 0xFF) as u64;
            if next == 0 {
                break;
            }
            off += next * 4;
        }
    }

    fn pop_event(&mut self) -> Option<Trb> {
        let ptr = unsafe { (self.evt_ring_phys as *const Trb).add(self.evt_deq) };
        let trb = unsafe { ptr.read_volatile() };
        let cyc = (trb.control & 1) != 0;
        if cyc != self.evt_cycle {
            return None;
        }
        self.evt_deq += 1;
        if self.evt_deq == EVENT_RING_LEN {
            self.evt_deq = 0;
            self.evt_cycle = !self.evt_cycle;
        }
        let next_erdp = self.evt_ring_phys + (self.evt_deq as u64) * 16;
        // Write ERDP with EHB (bit 3) cleared/acked
        self.wr64(self.rt_base + 0x20 + 0x18, next_erdp | (1 << 3));
        Some(trb)
    }

    fn stash_hotplug_event(&mut self, ev: Trb) {
        let port = ((ev.param >> 24) & 0xFF) as u8;
        if port >= 1 && port <= self.max_ports && !self.pending_hotplug.contains(&port) {
            self.pending_hotplug.push(port);
        }
    }

    fn dispatch_transfer_event(&mut self, ev: Trb) {
        let slot_id = ((ev.control >> 24) & 0xFF) as u8;
        let dci = ((ev.control >> 16) & 0x1F) as u8;
        let cc = (ev.status >> 24) & 0xFF;
        let residual = (ev.status & 0x00FF_FFFF) as usize;

        let mut requeue: Option<(u8, u8)> = None;
        for dev in &mut self.hid_devices {
            if dev.slot_id != slot_id || dev.dci != dci {
                continue;
            }
            if dev.halted {
                return;
            }
            let cur_buf = dev.buf_phys + (dev.rx_head as u64) * 64;
            dev.rx_head = (dev.rx_head + 1) % HID_IN_SLOTS;
            if cc == 1 || cc == 13 {
                dev.events = dev.events.saturating_add(1);
                let got_len = (dev.report_len as usize).saturating_sub(residual);
                let data = unsafe { core::slice::from_raw_parts(cur_buf as *const u8, got_len) };
                match dev.kind {
                    HidKind::Keyboard if data.len() >= 8 => {
                        let mods = data[0];
                        let shift = (mods & 0x22) != 0;
                        let ctrl = (mods & 0x11) != 0;
                        let alt = (mods & 0x44) != 0;
                        let keys = &data[2..8];

                        for &old in &dev.prev_keys {
                            if old >= 4 && !keys.contains(&old) {
                                if let Some(kc) = input::hid_usage_to_keycode(old, shift) {
                                    input::push(InputEvent::KeyUp { key: kc });
                                }
                            }
                        }
                        for &k in keys {
                            if k >= 4 && !dev.prev_keys.contains(&k) {
                                if let Some(kc) = input::hid_usage_to_keycode(k, shift) {
                                    input::push(InputEvent::KeyDown {
                                        key: kc,
                                        shift,
                                        ctrl,
                                        alt,
                                    });
                                }
                            }
                        }
                        dev.prev_keys.copy_from_slice(keys);
                    }
                    HidKind::Mouse if data.len() >= 3 => {
                        let btns = data[0] & 0x07;
                        let dx = data[1] as i8 as i32;
                        let dy = data[2] as i8 as i32;
                        let wheel = if data.len() >= 4 { data[3] as i8 } else { 0 };
                        if dx != 0 || dy != 0 {
                            input::push(InputEvent::MouseMove { dx, dy });
                        }
                        let changed = btns ^ dev.prev_mouse_btns;
                        for bit in 0..3u8 {
                            if (changed & (1 << bit)) != 0 {
                                input::push(InputEvent::MouseButton {
                                    button: bit,
                                    pressed: (btns & (1 << bit)) != 0,
                                });
                            }
                        }
                        dev.prev_mouse_btns = btns;
                        if wheel != 0 {
                            input::push(InputEvent::MouseWheel { delta: wheel });
                        }
                    }
                    HidKind::AbsMouse if data.len() >= 5 => {
                        let btns = data[0] & 0x07;
                        let x = u16::from_le_bytes([data[1], data[2]]).min(32767);
                        let y = u16::from_le_bytes([data[3], data[4]]).min(32767);
                        input::push(InputEvent::MouseAbs { x, y });
                        let changed = btns ^ dev.prev_mouse_btns;
                        for bit in 0..3u8 {
                            if (changed & (1 << bit)) != 0 {
                                input::push(InputEvent::MouseButton {
                                    button: bit,
                                    pressed: (btns & (1 << bit)) != 0,
                                });
                            }
                        }
                        dev.prev_mouse_btns = btns;
                    }
                    _ => {}
                }
            } else if !matches!(cc, 26..=28) {
                dev.errors = dev.errors.saturating_add(1);
                if dev.errors <= 8 {
                    kprintln!(
                        "[xhci] HID port={} slot={} dci={} err cc={}",
                        dev.port,
                        dev.slot_id,
                        dev.dci,
                        cc
                    );
                }
                if matches!(cc, 3 | 4 | 6) {
                    dev.halted = true;
                    return;
                }
            }

            let next_buf = dev.buf_phys + (dev.rx_tail as u64) * 64;
            dev.rx_tail = (dev.rx_tail + 1) % HID_IN_SLOTS;
            dev.ring.push(
                next_buf,
                dev.report_len as u32,
                (TRB_TYPE_NORMAL << 10) | (1 << 5) | (1 << 2),
            );
            requeue = Some((dev.slot_id, dev.dci));
            break;
        }
        if let Some((s, d)) = requeue {
            self.ring_doorbell(s, d as u32);
        }
    }

    fn wait_us_draining(&mut self, us: u64) {
        let deadline = cpu::now_nanos().saturating_add(us.saturating_mul(1000));
        while cpu::now_nanos() < deadline {
            if let Some(ev) = self.pop_event() {
                match (ev.control >> 10) & 0x3F {
                    TRB_TYPE_TRANSFER_EVENT => self.dispatch_transfer_event(ev),
                    TRB_TYPE_PORT_STATUS_CHANGE => self.stash_hotplug_event(ev),
                    _ => {}
                }
            } else {
                core::hint::spin_loop();
            }
        }
    }

    fn recover_halted_hid(&mut self) {
        let targets: Vec<(usize, u8, u8)> = self
            .hid_devices
            .iter()
            .enumerate()
            .filter(|(_, d)| d.halted)
            .map(|(i, d)| (i, d.slot_id, d.dci))
            .collect();
        for (idx, slot_id, dci) in targets {
            let ep_ctrl = ((dci as u32) << 16) | ((slot_id as u32) << 24);
            if self.send_command(0, (TRB_TYPE_RESET_EP << 10) | ep_ctrl).is_none() {
                continue;
            }
            let Some(deq_ptr) = self.hid_devices.get(idx).map(|d| {
                (d.ring.phys + (d.ring.enq as u64) * 16) | u64::from(d.ring.cycle)
            }) else {
                continue;
            };
            let _ = self.send_command(deq_ptr, (TRB_TYPE_SET_TR_DEQ << 10) | ep_ctrl);
            if let Some(dev) = self.hid_devices.get_mut(idx) {
                if dev.slot_id != slot_id || dev.dci != dci {
                    continue;
                }
                dev.halted = false;
                dev.rx_head = 0;
                dev.rx_tail = 0;
                for slot_idx in 0..HID_IN_SLOTS {
                    let slot_buf = dev.buf_phys + (slot_idx as u64) * 64;
                    dev.ring.push(
                        slot_buf,
                        dev.report_len as u32,
                        (TRB_TYPE_NORMAL << 10) | (1 << 5) | (1 << 2),
                    );
                }
            }
            self.ring_doorbell(slot_id, dci as u32);
        }
    }

    fn wait_event(&mut self, want_type: u32, timeout_ms: u64) -> Option<Trb> {
        let deadline = cpu::now_nanos() + timeout_ms * 1_000_000;
        while cpu::now_nanos() < deadline {
            if let Some(ev) = self.pop_event() {
                let ty = (ev.control >> 10) & 0x3F;
                if ty == want_type {
                    return Some(ev);
                }
                if ty == TRB_TYPE_TRANSFER_EVENT {
                    self.dispatch_transfer_event(ev);
                } else if ty == TRB_TYPE_PORT_STATUS_CHANGE {
                    self.stash_hotplug_event(ev);
                }
            }
            core::hint::spin_loop();
        }
        None
    }

    fn send_command(&mut self, param: u64, control: u32) -> Option<Trb> {
        let _ = self.cmd_ring.push(param, 0, control);
        self.ring_doorbell(0, 0);
        let ev = self.wait_event(TRB_TYPE_CMD_COMPLETION, 500)?;
        let cc = (ev.status >> 24) & 0xFF;
        if cc == 1 { Some(ev) } else { None }
    }

    fn control_transfer_len(
        &mut self,
        slot_id: u8,
        ep0_ring: &mut TrbRing,
        setup_packet: u64,
        data_buf: Option<(u64, u16, bool)>,
    ) -> Option<usize> {
        let trt = match data_buf {
            None => 0u32,
            Some((_, _, true)) => 3u32,
            Some((_, _, false)) => 2u32,
        };
        ep0_ring.push(
            setup_packet,
            8,
            (TRB_TYPE_SETUP << 10) | (1 << 6) | (trt << 16),
        );
        let data_trb = data_buf.map(|(buf, len, dir_in)| {
            let flags = if dir_in { (1u32 << 16) | (1u32 << 2) } else { 0 };
            let addr = ep0_ring.push(buf, len as u32, (TRB_TYPE_DATA << 10) | flags);
            (addr, len as usize)
        });
        let status_dir = match data_buf {
            Some((_, _, true)) => 0u32,
            _ => 1u32 << 16,
        };
        ep0_ring.push(0, 0, (TRB_TYPE_STATUS << 10) | (1 << 5) | status_dir);
        self.ring_doorbell(slot_id, 1);

        let mut data_got = data_buf.map_or(0, |(_, l, _)| l as usize);
        let deadline = cpu::now_nanos() + 500_000_000;
        while cpu::now_nanos() < deadline {
            if let Some(ev) = self.pop_event() {
                let ty = (ev.control >> 10) & 0x3F;
                if ty == TRB_TYPE_TRANSFER_EVENT {
                    let ev_slot = ((ev.control >> 24) & 0xFF) as u8;
                    let ev_dci = ((ev.control >> 16) & 0x1F) as u8;
                    if ev_slot == slot_id && ev_dci == 1 {
                        let cc = (ev.status >> 24) & 0xFF;
                        if let Some((d_addr, d_len)) = data_trb
                            && ev.param == d_addr
                        {
                            if cc == 1 || cc == 13 {
                                let residual = (ev.status & 0x00FF_FFFF) as usize;
                                data_got = d_len.saturating_sub(residual);
                                continue;
                            }
                            return None;
                        }
                        return if cc == 1 || cc == 13 { Some(data_got) } else { None };
                    }
                    self.dispatch_transfer_event(ev);
                } else if ty == TRB_TYPE_PORT_STATUS_CHANGE {
                    self.stash_hotplug_event(ev);
                }
            }
            core::hint::spin_loop();
        }
        None
    }

    fn control_transfer(
        &mut self,
        slot_id: u8,
        ep0_ring: &mut TrbRing,
        setup_packet: u64,
        data_buf: Option<(u64, u16, bool)>,
    ) -> bool {
        self.control_transfer_len(slot_id, ep0_ring, setup_packet, data_buf)
            .is_some()
    }

    fn ctx_ptr(&self, base: u64, index: usize) -> *mut u32 {
        (base + (index * self.ctx_size) as u64) as *mut u32
    }

    fn disable_slot(&mut self, slot_id: u8) {
        if slot_id == 0 {
            return;
        }
        let _ = self.send_command(
            0,
            (TRB_TYPE_DISABLE_SLOT << 10) | ((slot_id as u32) << 24),
        );
        unsafe {
            ((self.dcbaa + (slot_id as u64) * 8) as *mut u64).write_volatile(0);
        }
    }

    fn detach_port(&mut self, port: u8) {
        let idx = (port as usize).min(MAX_PORTS_TRACKED - 1);
        let prev_count = self.hid_devices.len();
        self.hid_devices.retain(|d| d.port != port);
        self.usb_devices.retain(|d| d.port != port);
        let slot = self.port_bound_slot[idx];
        if slot != 0 {
            self.disable_slot(slot);
            self.port_bound_slot[idx] = 0;
        }
        if self.hid_devices.len() != prev_count {
            kprintln!("[xhci] Unplugged USB HID device(s) on port {}", port);
        }
    }

    fn setup_port_ep0(
        &mut self,
        port: u8,
        force_reset: bool,
        dev_ctx: u64,
        in_ctx: u64,
        ep0_phys: u64,
    ) -> Result<(u8, u32, TrbRing), (ProbeOutcome, &'static str, u32)> {
        let paddr = self.portsc_addr(port);
        let sc = self.rd32(paddr);
        if (sc & 1) == 0 {
            return Err((ProbeOutcome::Empty, "disconnected", sc));
        }
        if force_reset || (sc & (1 << 1)) == 0 {
            let reset_val = (sc & 0x0E00_C200) | (1 << 4) | (1 << 21);
            self.wr32(paddr, reset_val);
            if force_reset {
                self.wait_us_draining(15_000);
            }
            let deadline = cpu::now_nanos() + 300_000_000;
            while cpu::now_nanos() < deadline {
                let cur = self.rd32(paddr);
                let pr_done = (cur & (1 << 4)) == 0 && (cur & (1 << 1)) != 0;
                let prc_seen = !force_reset || (cur & (1 << 21)) != 0;
                if pr_done && prc_seen {
                    break;
                }
                self.wait_us_draining(1000);
            }
        }
        let sc = self.rd32(paddr);
        if (sc & 1) == 0 {
            return Err((ProbeOutcome::Empty, "disconnected_post_reset", sc));
        }
        if (sc & (1 << 1)) == 0 {
            return Err((ProbeOutcome::Retryable, "not_enabled", sc));
        }
        self.wr32(paddr, (sc & 0x0E00_C200) | (sc & 0x00FE_0000));
        self.wait_us_draining(if force_reset { 50_000 } else { 20_000 });

        let speed = (sc >> 10) & 0xF;
        let ep0_mps: u32 = match speed {
            1 | 2 => 8,
            3 => 64,
            4..=6 => 512,
            _ => 64,
        };

        let Some(ev) = self.send_command(0, TRB_TYPE_ENABLE_SLOT << 10) else {
            return Err((ProbeOutcome::Retryable, "enable_slot", sc));
        };
        let slot_id = ((ev.control >> 24) & 0xFF) as u8;
        if slot_id == 0 {
            return Err((ProbeOutcome::Retryable, "slot_zero", sc));
        }

        let ep0_ring = TrbRing {
            phys: ep0_phys,
            enq: 0,
            cycle: true,
        };
        unsafe {
            core::ptr::write_bytes(dev_ctx as *mut u8, 0, 32 * self.ctx_size);
            core::ptr::write_bytes(in_ctx as *mut u8, 0, 33 * self.ctx_size);
            core::ptr::write_bytes(ep0_phys as *mut u8, 0, RING_LEN * 16);
            ((self.dcbaa + (slot_id as u64) * 8) as *mut u64).write_volatile(dev_ctx);
            let icc = self.ctx_ptr(in_ctx, 0);
            icc.add(1).write_volatile(0x3);
            let slot_c = self.ctx_ptr(in_ctx, 1);
            slot_c.add(0).write_volatile((1 << 27) | (speed << 20));
            slot_c.add(1).write_volatile((port as u32) << 16);
            let ep0_c = self.ctx_ptr(in_ctx, 2);
            ep0_c
                .add(1)
                .write_volatile((3 << 1) | (4 << 3) | (ep0_mps << 16));
            let deq = ep0_ring.phys | 1;
            ep0_c.add(2).write_volatile(deq as u32);
            ep0_c.add(3).write_volatile((deq >> 32) as u32);
            ep0_c.add(4).write_volatile(8);
        }

        let _ = self.cmd_ring.push(
            in_ctx,
            0,
            (TRB_TYPE_ADDRESS_DEVICE << 10) | ((slot_id as u32) << 24),
        );
        self.ring_doorbell(0, 0);
        let addr_cc = self
            .wait_event(TRB_TYPE_CMD_COMPLETION, 500)
            .map(|e| (e.status >> 24) & 0xFF)
            .unwrap_or(0xFF);
        if addr_cc != 1 {
            self.disable_slot(slot_id);
            return Err((ProbeOutcome::Retryable, "address_device", addr_cc));
        }
        self.wait_us_draining(15_000);
        Ok((slot_id, speed, ep0_ring))
    }

    fn ensure_raw_buffers(&mut self) -> Result<(), String> {
        if self.raw_dev_ctx == 0 {
            self.raw_dev_ctx = mem::alloc_dma_zeroed(32 * self.ctx_size, 4096)
                .ok_or_else(|| String::from("xHCI DMA alloc failed (dev_ctx)"))?;
        }
        if self.raw_in_ctx == 0 {
            self.raw_in_ctx = mem::alloc_dma_zeroed(33 * self.ctx_size, 4096)
                .ok_or_else(|| String::from("xHCI DMA alloc failed (in_ctx)"))?;
        }
        if self.raw_ep0_phys == 0 {
            self.raw_ep0_phys = mem::alloc_dma_zeroed(RING_LEN * 16, 4096)
                .ok_or_else(|| String::from("xHCI DMA alloc failed (ep0_ring)"))?;
        }
        if self.raw_buf == 0 {
            self.raw_buf = mem::alloc_dma_zeroed(4096, 4096)
                .ok_or_else(|| String::from("xHCI DMA alloc failed (data_buf)"))?;
        }
        Ok(())
    }

    fn probe_port(&mut self, port: u8) -> ProbeOutcome {
        let sc = self.rd32(self.portsc_addr(port));
        if (sc & 1) == 0 {
            return ProbeOutcome::Empty;
        }
        let Some(dev_ctx) = mem::alloc_dma_zeroed(32 * self.ctx_size, 4096) else {
            return ProbeOutcome::Retryable;
        };
        let Some(in_ctx) = mem::alloc_dma_zeroed(33 * self.ctx_size, 4096) else {
            return ProbeOutcome::Retryable;
        };
        let Some(ep0_phys) = mem::alloc_dma_zeroed(RING_LEN * 16, 4096) else {
            return ProbeOutcome::Retryable;
        };
        let (slot_id, speed, mut ep0_ring) =
            match self.setup_port_ep0(port, false, dev_ctx, in_ctx, ep0_phys) {
                Ok(v) => v,
                Err((outcome, _, _)) => return outcome,
            };

        let Some(desc_buf) = mem::alloc_dma_zeroed(4096, 4096) else {
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        };

        // Best-effort GET_DESCRIPTOR(Device=1, index=0), 18 bytes for generic bus inventory.
        let mut usb_info = UsbDeviceInfo {
            controller_pci: self.pci_loc,
            port,
            speed: speed as u8,
            vendor: 0,
            product: 0,
            bcd_usb: 0,
            dev_class: 0,
            dev_subclass: 0,
            dev_proto: 0,
            interfaces: Vec::new(),
            endpoints: Vec::new(),
        };
        if self.control_transfer(
            slot_id,
            &mut ep0_ring,
            make_setup(0x80, 6, 0x0100, 0, 18),
            Some((desc_buf, 18, true)),
        ) {
            let dd = unsafe { core::slice::from_raw_parts(desc_buf as *const u8, 18) };
            if dd[0] >= 14 && dd[1] == 1 {
                usb_info.bcd_usb = u16::from_le_bytes([dd[2], dd[3]]);
                usb_info.dev_class = dd[4];
                usb_info.dev_subclass = dd[5];
                usb_info.dev_proto = dd[6];
                usb_info.vendor = u16::from_le_bytes([dd[8], dd[9]]);
                usb_info.product = u16::from_le_bytes([dd[10], dd[11]]);
            }
        }

        // GET_DESCRIPTOR(Configuration=2, index=0), 9 bytes
        if !self.control_transfer(
            slot_id,
            &mut ep0_ring,
            make_setup(0x80, 6, 0x0200, 0, 9),
            Some((desc_buf, 9, true)),
        ) {
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        }
        let cfg_hdr = unsafe { core::slice::from_raw_parts(desc_buf as *const u8, 9) };
        let total_len = u16::from_le_bytes([cfg_hdr[2], cfg_hdr[3]]).min(1024);
        let cfg_val = cfg_hdr[5];
        if total_len < 9 {
            self.disable_slot(slot_id);
            return ProbeOutcome::NonHid;
        }
        if !self.control_transfer(
            slot_id,
            &mut ep0_ring,
            make_setup(0x80, 6, 0x0200, 0, total_len),
            Some((desc_buf, total_len, true)),
        ) {
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        }

        let cfg = unsafe { core::slice::from_raw_parts(desc_buf as *const u8, total_len as usize) };
        struct FoundHid {
            kind: HidKind,
            iface_num: u8,
            boot_proto: bool,
            ep_addr: u8,
            mps: u16,
            interval: u8,
        }
        let mut found: Vec<FoundHid> = Vec::new();
        let mut cur_hid: Option<(HidKind, u8, bool)> = None;
        let mut is_hub = false;
        let mut pos = 0usize;
        while pos + 2 <= cfg.len() {
            let len = cfg[pos] as usize;
            let dtype = cfg[pos + 1];
            if len < 2 || pos + len > cfg.len() {
                break;
            }
            if dtype == 4 && len >= 9 {
                // Interface Descriptor
                let iface_num = cfg[pos + 2];
                let cls = cfg[pos + 5];
                let sub = cfg[pos + 6];
                let proto = cfg[pos + 7];
                if usb_info.interfaces.len() < 16 {
                    usb_info.interfaces.push((iface_num, cls, sub, proto));
                }
                if cls == 9 {
                    is_hub = true;
                    cur_hid = None;
                } else if cls == 3 && sub == 1 && proto == 1 {
                    cur_hid = Some((HidKind::Keyboard, iface_num, true));
                } else if cls == 3 && (sub == 1 || sub == 0) && proto == 2 {
                    cur_hid = Some((HidKind::Mouse, iface_num, sub == 1));
                } else {
                    cur_hid = None;
                }
            } else if dtype == 5 && len >= 7 {
                // Endpoint Descriptor
                let ep_addr_raw = cfg[pos + 2];
                let attrs_raw = cfg[pos + 3];
                let mps_raw = u16::from_le_bytes([cfg[pos + 4], cfg[pos + 5]]) & 0x7FF;
                let interval_raw = cfg[pos + 6];
                if usb_info.endpoints.len() < 24 {
                    usb_info.endpoints.push((ep_addr_raw, attrs_raw, mps_raw, interval_raw));
                }
                if let Some((kind, iface_num, boot_proto)) = cur_hid {
                    let ep_addr = cfg[pos + 2];
                    let attrs = cfg[pos + 3];
                    let mps = u16::from_le_bytes([cfg[pos + 4], cfg[pos + 5]]) & 0x7FF;
                    let interval = cfg[pos + 6];
                    // Interrupt IN endpoint
                    if (ep_addr & 0x80) != 0 && (attrs & 0x3) == 3 {
                        // A 5-byte Mouse HID interface (e.g. DMXT KVM gadget) carries
                        // [buttons, abs_x(u16 LE), abs_y(u16 LE)] in 0..=32767.
                        let resolved_kind = if kind == HidKind::Mouse && mps == 5 {
                            HidKind::AbsMouse
                        } else {
                            kind
                        };
                        found.push(FoundHid {
                            kind: resolved_kind,
                            iface_num,
                            boot_proto,
                            ep_addr,
                            mps: mps.max(4),
                            interval,
                        });
                        cur_hid = None;
                    }
                }
            }
            pos += len;
        }

        self.usb_devices.retain(|d| d.port != port);
        if usb_info.vendor != 0 || !usb_info.interfaces.is_empty() {
            self.usb_devices.push(usb_info);
        }

        if found.is_empty() {
            if is_hub {
                kprintln!(
                    "[xhci] External USB hub on port {} (plug mouse/keyboard into a direct port)",
                    port
                );
            }
            self.disable_slot(slot_id);
            return ProbeOutcome::NonHid;
        }

        // 5. SET_CONFIGURATION
        if !self.control_transfer(
            slot_id,
            &mut ep0_ring,
            make_setup(0x00, 9, cfg_val as u16, 0, 0),
            None,
        ) {
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        }

        // 6. Configure ALL HID Interrupt IN endpoints of this (possibly composite)
        // device in a single xHCI Configure Endpoint command.
        struct PendingEp {
            kind: HidKind,
            dci: u8,
            mps: u16,
            report_len: u16,
            ring: TrbRing,
            buf_phys: u64,
            xhci_interval: u32,
        }
        let mut pending: Vec<PendingEp> = Vec::new();

        for hid in found {
            // Switch Boot Keyboard / Relative Mouse to Boot Protocol (0), but keep
            // 5-byte Absolute Pointer or non-boot HID mice on their native Report Protocol.
            if hid.kind != HidKind::AbsMouse && hid.boot_proto {
                let _ = self.control_transfer(
                    slot_id,
                    &mut ep0_ring,
                    make_setup(0x21, 0x0B, 0, hid.iface_num as u16, 0),
                    None,
                );
            }
            let _ = self.control_transfer(
                slot_id,
                &mut ep0_ring,
                make_setup(0x21, 0x0A, 0, hid.iface_num as u16, 0),
                None,
            );

            let ep_num = hid.ep_addr & 0x0F;
            let dci = ep_num * 2 + 1; // IN endpoint DCI
            if dci < 2 || dci >= 32 {
                continue;
            }
            let Some(ep_ring) = TrbRing::new() else {
                continue;
            };
            let Some(report_buf) = mem::alloc_dma_zeroed(4096, 4096) else {
                continue;
            };
            let xhci_interval: u32 = match speed {
                1 | 2 => {
                    let ms = (hid.interval as u32).clamp(1, 255);
                    let mut p = 0u32;
                    while (1u32 << p) < ms && p < 8 {
                        p += 1;
                    }
                    (p + 3).clamp(3, 10)
                }
                _ => (hid.interval as u32).saturating_sub(1).clamp(0, 15),
            };
            // Request the full endpoint MPS (up to the 64-byte DMA slot) so devices sending
            // extra trailing report bytes complete cleanly instead of halting with Babble (cc=3).
            let report_len = hid.mps.clamp(4, 64);
            pending.push(PendingEp {
                kind: hid.kind,
                dci,
                mps: hid.mps,
                report_len,
                ring: ep_ring,
                buf_phys: report_buf,
                xhci_interval,
            });
        }

        if pending.is_empty() {
            self.disable_slot(slot_id);
            return ProbeOutcome::NonHid;
        }

        unsafe {
            core::ptr::write_bytes(in_ctx as *mut u8, 0, 33 * self.ctx_size);
            core::ptr::copy_nonoverlapping(
                dev_ctx as *const u8,
                (in_ctx + self.ctx_size as u64) as *mut u8,
                self.ctx_size,
            );
            let mut add_flags = 1u32; // Slot Context
            let mut max_entries = 1u32;
            for ep in &pending {
                add_flags |= 1u32 << ep.dci;
                max_entries = max_entries.max(ep.dci as u32);
                let ep_c = self.ctx_ptr(in_ctx, ep.dci as usize + 1);
                ep_c.add(0).write_volatile(ep.xhci_interval << 16);
                // CErr=3, EPType=7 (Interrupt IN), MaxPacketSize
                ep_c.add(1)
                    .write_volatile((3 << 1) | (7 << 3) | ((ep.mps as u32) << 16));
                let deq = ep.ring.phys | 1;
                ep_c.add(2).write_volatile(deq as u32);
                ep_c.add(3).write_volatile((deq >> 32) as u32);
                // Avg TRB len + Max ESIT Payload Lo
                ep_c.add(4)
                    .write_volatile((ep.mps as u32) | ((ep.mps as u32) << 16));
            }
            let icc = self.ctx_ptr(in_ctx, 0);
            icc.add(1).write_volatile(add_flags);

            let slot_c = self.ctx_ptr(in_ctx, 1);
            let cur_d0 = slot_c.add(0).read_volatile();
            let cur_entries = (cur_d0 >> 27) & 0x1F;
            let new_entries = cur_entries.max(max_entries);
            slot_c
                .add(0)
                .write_volatile((cur_d0 & !(0x1F << 27)) | (new_entries << 27));
        }

        if self
            .send_command(
                in_ctx,
                (TRB_TYPE_CONFIGURE_EP << 10) | ((slot_id as u32) << 24),
            )
            .is_none()
        {
            self.disable_slot(slot_id);
            return ProbeOutcome::Retryable;
        }

        for mut ep in pending {
            // Pipeline HID_IN_SLOTS Interrupt IN Normal TRBs (IOC | ISP) using 64-byte slots
            // in the 4 KiB DMA buffer so rapid mouse movement never drops packets between polls.
            for slot_idx in 0..HID_IN_SLOTS {
                let slot_buf = ep.buf_phys + (slot_idx as u64) * 64;
                ep.ring.push(
                    slot_buf,
                    ep.report_len as u32,
                    (TRB_TYPE_NORMAL << 10) | (1 << 5) | (1 << 2),
                );
            }
            self.ring_doorbell(slot_id, ep.dci as u32);

            let label = match ep.kind {
                HidKind::Keyboard => "USB HID Keyboard",
                HidKind::Mouse => "USB HID Mouse",
                HidKind::AbsMouse => "USB HID AbsPointer",
            };
            kprintln!(
                "[xhci] Bound {} on port {} (slot={} dci={} speed={} mps={})",
                label,
                port,
                slot_id,
                ep.dci,
                speed,
                ep.mps
            );

            self.hid_devices.push(HidDevice {
                port,
                slot_id,
                dci: ep.dci,
                kind: ep.kind,
                mps: ep.mps,
                report_len: ep.report_len,
                ring: ep.ring,
                buf_phys: ep.buf_phys,
                rx_head: 0,
                rx_tail: 0,
                prev_keys: [0; 6],
                prev_mouse_btns: 0,
                events: 0,
                errors: 0,
                halted: false,
            });
        }

        let idx = (port as usize).min(MAX_PORTS_TRACKED - 1);
        self.port_bound_slot[idx] = slot_id;
        self.port_probe_attempts[idx] = 0;
        self.port_next_retry_ns[idx] = 0;
        ProbeOutcome::Bound(slot_id)
    }

    fn scan_hotplug_ports(&mut self, now_ns: u64, force_ports: &[u8]) {
        let do_full_scan = now_ns.saturating_sub(self.last_port_scan_ns) >= 250_000_000;
        if !do_full_scan && force_ports.is_empty() {
            return;
        }
        if do_full_scan {
            self.last_port_scan_ns = now_ns;
        }
        let max_p = self.max_ports.min((MAX_PORTS_TRACKED - 1) as u8);
        for port in 1..=max_p {
            if !do_full_scan && !force_ports.contains(&port) {
                continue;
            }
            let idx = port as usize;
            let paddr = self.portsc_addr(port);
            let sc = self.rd32(paddr);
            let connected = (sc & 1) != 0;
            let csc = (sc & (1 << 17)) != 0;

            if !connected {
                if csc {
                    self.wr32(paddr, (sc & 0x0E01_C3E0) | (sc & 0x00FE_0000));
                }
                if self.port_bound_slot[idx] != 0
                    || self.hid_devices.iter().any(|d| d.port == port)
                {
                    self.detach_port(port);
                }
                self.port_probe_attempts[idx] = 0;
                self.port_next_retry_ns[idx] = 0;
                continue;
            }

            // Connected: if CSC fired on an already-bound port, detach stale device first.
            if csc {
                self.wr32(paddr, (sc & 0x0E01_C3E0) | (sc & 0x00FE_0000));
                if self.port_bound_slot[idx] != 0 {
                    self.detach_port(port);
                    self.port_probe_attempts[idx] = 0;
                    self.port_next_retry_ns[idx] = now_ns + 150_000_000;
                    continue;
                }
            }

            if self.port_bound_slot[idx] != 0 {
                continue;
            }
            let attempts = self.port_probe_attempts[idx];
            if attempts == 255 || attempts >= 4 {
                continue;
            }
            if attempts == 0 {
                // Non-blocking 150ms physical contact debounce on newly inserted device.
                self.port_probe_attempts[idx] = 1;
                self.port_next_retry_ns[idx] = now_ns + 150_000_000;
                continue;
            }
            if now_ns < self.port_next_retry_ns[idx] {
                continue;
            }

            match self.probe_port(port) {
                ProbeOutcome::Bound(_) => {}
                ProbeOutcome::NonHid => {
                    self.port_probe_attempts[idx] = 255;
                }
                ProbeOutcome::Retryable => {
                    self.port_probe_attempts[idx] = attempts.saturating_add(1);
                    self.port_next_retry_ns[idx] = now_ns + 350_000_000;
                }
                ProbeOutcome::Empty => {
                    self.port_probe_attempts[idx] = 0;
                    self.port_next_retry_ns[idx] = 0;
                }
            }
        }
    }

    fn poll_events_inner(&mut self, scan_hotplug: bool) {
        for _ in 0..64 {
            let Some(ev) = self.pop_event() else {
                break;
            };
            match (ev.control >> 10) & 0x3F {
                TRB_TYPE_PORT_STATUS_CHANGE => self.stash_hotplug_event(ev),
                TRB_TYPE_TRANSFER_EVENT => self.dispatch_transfer_event(ev),
                _ => {}
            }
        }
        if scan_hotplug {
            self.recover_halted_hid();
            let hotplug_ports = core::mem::take(&mut self.pending_hotplug);
            self.scan_hotplug_ports(cpu::now_nanos(), &hotplug_ports);
        }
    }

    fn poll(&mut self) {
        self.poll_events_inner(true);
    }

    fn poll_transfers_only(&mut self) {
        self.poll_events_inner(false);
    }
}

static mut XHCI_CONTROLLERS: Vec<XhciController> = Vec::new();

fn init_one(pci: PciXhci, pml4_phys: u64) -> Option<XhciController> {
    kprintln!(
        "[xhci] PCI {:02x}:{:02x}.{} [{:04x}:{:04x}] BAR0={:#x}",
        pci.bus,
        pci.dev,
        pci.func,
        pci.vendor,
        pci.device,
        pci.bar0
    );

    // Map 1 MiB of BAR0 as Uncacheable (PAT UC) before touching MMIO registers
    // (AMD Matisse xHCI uses a 1 MiB BAR0 region).
    cpu::set_identity_range_cache_attr(pml4_phys, pci.bar0, 0x10_0000, cpu::PAT_UC_BITS);

    let cap_base = pci.bar0;
    let cap_len = unsafe { (cap_base as *const u8).read_volatile() } as u64;
    let hcsparams1 = unsafe { ((cap_base + 0x04) as *const u32).read_volatile() };
    if cap_len < 0x20 || cap_len == 0xFF || hcsparams1 == 0xFFFF_FFFF || hcsparams1 == 0 {
        kprintln!(
            "[xhci] Skipping PCI {:02x}:{:02x}.{} (unresponsive/D3: cap_len={:#x})",
            pci.bus,
            pci.dev,
            pci.func,
            cap_len
        );
        return None;
    }
    let hcsparams2 = unsafe { ((cap_base + 0x08) as *const u32).read_volatile() };
    let hccparams1 = unsafe { ((cap_base + 0x10) as *const u32).read_volatile() };
    let dboff = unsafe { ((cap_base + 0x14) as *const u32).read_volatile() } & !0x3;
    let rtsoff = unsafe { ((cap_base + 0x18) as *const u32).read_volatile() } & !0x1F;
    if dboff == 0 || rtsoff == 0 || dboff >= 0x10_0000 || rtsoff >= 0x10_0000 {
        kprintln!(
            "[xhci] Skipping PCI {:02x}:{:02x}.{} (invalid offsets db={:#x} rt={:#x})",
            pci.bus,
            pci.dev,
            pci.func,
            dboff,
            rtsoff
        );
        return None;
    }

    let max_slots = (hcsparams1 & 0xFF).min(64) as u8;
    let max_ports = ((hcsparams1 >> 24) & 0xFF) as u8;
    if max_slots == 0 || max_ports == 0 {
        return None;
    }
    let max_scratch_hi = (hcsparams2 >> 21) & 0x1F;
    let max_scratch_lo = (hcsparams2 >> 27) & 0x1F;
    let max_scratchpads = ((max_scratch_hi << 5) | max_scratch_lo) as usize;
    let ctx_size = if (hccparams1 & (1 << 2)) != 0 { 64 } else { 32 };
    let xecp = (hccparams1 >> 16) & 0xFFFF;

    let op_base = cap_base + cap_len;
    let db_base = cap_base + dboff as u64;
    let rt_base = cap_base + rtsoff as u64;

    let dcbaa = mem::alloc_dma_zeroed(4096, 4096)?;
    let cmd_ring = TrbRing::new()?;
    let evt_ring_phys = mem::alloc_dma_zeroed(EVENT_RING_LEN * 16, 4096)?;
    let erst_phys = mem::alloc_dma_zeroed(4096, 4096)?;

    let mut ctrl = XhciController {
        pci_loc: (pci.bus, pci.dev, pci.func),
        cap_base,
        op_base,
        db_base,
        rt_base,
        ctx_size,
        max_ports,
        dcbaa,
        cmd_ring,
        evt_ring_phys,
        evt_deq: 0,
        evt_cycle: true,
        hid_devices: Vec::new(),
        usb_devices: Vec::new(),
        port_bound_slot: [0; MAX_PORTS_TRACKED],
        port_probe_attempts: [0; MAX_PORTS_TRACKED],
        port_next_retry_ns: [0; MAX_PORTS_TRACKED],
        last_port_scan_ns: cpu::now_nanos(),
        pending_hotplug: Vec::new(),
        raw_dev_ctx: 0,
        raw_in_ctx: 0,
        raw_ep0_phys: 0,
        raw_buf: 0,
    };

    ctrl.bios_handoff(xecp);

    // Halt controller
    let cmd = ctrl.rd32(op_base);
    ctrl.wr32(op_base, cmd & !1);
    let mut halted = false;
    for _ in 0..100 {
        if (ctrl.rd32(op_base + 0x04) & 1) != 0 {
            halted = true;
            break;
        }
        cpu::busy_wait_us(1000);
    }
    if !halted {
        kprintln!(
            "[xhci] Skipping PCI {:02x}:{:02x}.{} (halt timeout)",
            pci.bus,
            pci.dev,
            pci.func
        );
        return None;
    }

    // Reset controller (HCRST)
    ctrl.wr32(op_base, 1 << 1);
    let mut reset_ok = false;
    for _ in 0..500 {
        let c = ctrl.rd32(op_base);
        let s = ctrl.rd32(op_base + 0x04);
        if (c & (1 << 1)) == 0 && (s & (1 << 11)) == 0 {
            reset_ok = true;
            break;
        }
        cpu::busy_wait_us(1000);
    }
    if !reset_ok {
        kprintln!(
            "[xhci] Skipping PCI {:02x}:{:02x}.{} (reset timeout)",
            pci.bus,
            pci.dev,
            pci.func
        );
        return None;
    }

    // MaxSlotsEn
    ctrl.wr32(op_base + 0x38, max_slots as u32);

    // Scratchpad buffers (required on Intel 600-series and AMD xHCI)
    if max_scratchpads > 0 {
        if let Some(sp_arr) = mem::alloc_dma_zeroed((max_scratchpads * 8).max(4096), 4096) {
            for i in 0..max_scratchpads {
                if let Some(page) = mem::alloc_dma_zeroed(4096, 4096) {
                    unsafe {
                        ((sp_arr + (i as u64) * 8) as *mut u64).write_volatile(page);
                    }
                }
            }
            unsafe {
                (dcbaa as *mut u64).write_volatile(sp_arr);
            }
        }
    }

    // DCBAAP + CRCR
    ctrl.wr64(op_base + 0x30, dcbaa);
    ctrl.wr64(op_base + 0x18, ctrl.cmd_ring.phys | 1);

    // Event Ring Segment Table + Interrupter 0
    unsafe {
        (erst_phys as *mut ErstEntry).write_volatile(ErstEntry {
            base: evt_ring_phys,
            size: EVENT_RING_LEN as u32,
            reserved: 0,
        });
    }
    let ir0 = rt_base + 0x20;
    ctrl.wr32(ir0 + 0x08, 1); // ERSTSZ = 1
    ctrl.wr64(ir0 + 0x18, evt_ring_phys); // ERDP
    ctrl.wr64(ir0 + 0x10, erst_phys); // ERSTBA
    ctrl.wr32(ir0 + 0x00, 0); // IMAN polling mode

    // Run controller (RS = 1)
    ctrl.wr32(op_base, 1);
    let mut running = false;
    for _ in 0..200 {
        if (ctrl.rd32(op_base + 0x04) & 1) == 0 {
            running = true;
            break;
        }
        cpu::busy_wait_us(1000);
    }
    if !running {
        kprintln!(
            "[xhci] Skipping PCI {:02x}:{:02x}.{} (run timeout)",
            pci.bus,
            pci.dev,
            pci.func
        );
        return None;
    }

    kprintln!(
        "[xhci] Running {:02x}:{:02x}.{} (ports={}, slots={}, ctx={}B, scratch={})",
        pci.bus,
        pci.dev,
        pci.func,
        max_ports,
        max_slots,
        ctx_size,
        max_scratchpads
    );

    // Give connected root hub devices a short settle window, then probe all ports.
    cpu::busy_wait_us(30_000);
    for port in 1..=max_ports.min((MAX_PORTS_TRACKED - 1) as u8) {
        if ctrl.probe_port(port) == ProbeOutcome::NonHid {
            ctrl.port_probe_attempts[port as usize] = 255;
        }
    }
    kprintln!(
        "[xhci] {:02x}:{:02x}.{} bound {} HID device(s)",
        pci.bus,
        pci.dev,
        pci.func,
        ctrl.hid_devices.len()
    );
    Some(ctrl)
}

pub fn init(pml4_phys: u64) -> (usize, usize) {
    let controllers = find_all_xhci_pci();
    if controllers.is_empty() {
        kprintln!("[xhci] No xHCI controller found on PCI");
        return (0, 0);
    }
    let mut ready = Vec::new();
    for pci in controllers {
        if let Some(ctrl) = init_one(pci, pml4_phys) {
            ready.push(ctrl);
        }
    }
    let active = ready.len();
    let total_hid: usize = ready.iter().map(|c| c.hid_devices.len()).sum();
    kprintln!(
        "[xhci] {} active controller(s), {} total HID device(s)",
        active,
        total_hid
    );
    unsafe {
        XHCI_CONTROLLERS = ready;
    }
    (active, total_hid)
}

pub fn poll() {
    unsafe {
        for ctrl in &mut *(&raw mut XHCI_CONTROLLERS) {
            ctrl.poll();
        }
    }
}

/// Halts every initialized xHCI USB controller (`USBCMD.RS = 0`, wait for `HCH`)
/// and disables PCI bus-master DMA before platform reset.
pub fn shutdown() {
    unsafe {
        for ctrl in &*(&raw const XHCI_CONTROLLERS) {
            let cmd = ctrl.rd32(ctrl.op_base);
            ctrl.wr32(ctrl.op_base, cmd & !0x05); // clear RS (bit 0) and INTE (bit 2)
            let dl = cpu::now_nanos().saturating_add(50_000_000);
            while cpu::now_nanos() < dl {
                if (ctrl.rd32(ctrl.op_base + 0x04) & 1) != 0 {
                    break;
                }
                core::hint::spin_loop();
            }
            crate::nvme::pci_disable_bus_master(ctrl.pci_loc.0, ctrl.pci_loc.1, ctrl.pci_loc.2);
        }
    }
}

/// Fast mid-inference poll that drains HID mouse/keyboard transfer events without
/// performing port hot-plug resets or delays (< 2 microseconds).
pub fn poll_transfers_only() {
    unsafe {
        for ctrl in &mut *(&raw mut XHCI_CONTROLLERS) {
            ctrl.poll_transfers_only();
        }
    }
}

pub fn controller_count() -> usize {
    unsafe { (*(&raw const XHCI_CONTROLLERS)).len() }
}

pub fn hid_device_count() -> usize {
    unsafe {
        (*(&raw const XHCI_CONTROLLERS))
            .iter()
            .map(|c| c.hid_devices.len())
            .sum()
    }
}

/// Returns descriptor summaries for all USB devices enumerated across active xHCI root ports.
pub fn list_devices() -> Vec<UsbDeviceInfo> {
    let mut out = Vec::new();
    unsafe {
        for ctrl in &*(&raw const XHCI_CONTROLLERS) {
            out.extend(ctrl.usb_devices.iter().cloned());
        }
    }
    out
}

/// Returns `(bus, dev, func, cap_base, max_ports, connected_ports)` for each initialized xHCI controller.
pub fn controllers_info() -> Vec<(u8, u8, u8, u64, u8, Vec<u8>)> {
    let mut out = Vec::new();
    unsafe {
        for ctrl in &*(&raw const XHCI_CONTROLLERS) {
            let mut connected = Vec::new();
            let limit = ctrl.max_ports.min((MAX_PORTS_TRACKED - 1) as u8);
            for port in 1..=limit {
                if (ctrl.rd32(ctrl.portsc_addr(port)) & 1) != 0 {
                    connected.push(port);
                }
            }
            out.push((
                ctrl.pci_loc.0,
                ctrl.pci_loc.1,
                ctrl.pci_loc.2,
                ctrl.cap_base,
                ctrl.max_ports,
                connected,
            ));
        }
    }
    out
}

/// Executes a raw USB EP0 control transfer against an unbound connected root port.
pub fn raw_control_transfer(
    ctrl_idx: usize,
    port: u8,
    bm_req: u8,
    b_req: u8,
    w_val: u16,
    w_idx: u16,
    data_out: &[u8],
    in_len: u16,
) -> Result<Vec<u8>, String> {
    let dir_in = (bm_req & 0x80) != 0;
    if !dir_in && !crate::ring0::is_write_unlocked() {
        return Err(String::from(
            "USB OUT control transfer locked (press F8 to unlock Ring-0 writes)",
        ));
    }
    let xfer_len = if dir_in {
        in_len as usize
    } else {
        data_out.len()
    };
    if xfer_len > 1024 {
        return Err(String::from("USB control transfer exceeds 1024 bytes"));
    }
    let ctrl = unsafe {
        (&mut *(&raw mut XHCI_CONTROLLERS))
            .get_mut(ctrl_idx)
            .ok_or_else(|| alloc::format!("invalid xHCI controller index {ctrl_idx}"))?
    };
    let limit = ctrl.max_ports.min((MAX_PORTS_TRACKED - 1) as u8);
    if port == 0 || port > limit {
        return Err(alloc::format!("invalid root port {port} (max {limit})"));
    }
    if ctrl.port_bound_slot[port as usize] != 0 {
        return Err(alloc::format!(
            "port {port} is bound to an active HID device; refusing raw EP0 reset"
        ));
    }
    ctrl.ensure_raw_buffers()?;
    let (dev_ctx, in_ctx, ep0_phys, raw_buf) =
        (ctrl.raw_dev_ctx, ctrl.raw_in_ctx, ctrl.raw_ep0_phys, ctrl.raw_buf);
    let (slot_id, _speed, mut ep0_ring) = ctrl
        .setup_port_ep0(port, true, dev_ctx, in_ctx, ep0_phys)
        .map_err(|(_, step, detail)| {
            alloc::format!("port {port} xHCI setup failed at {step} (info={detail:#x})")
        })?;
    if xfer_len > 0 {
        unsafe {
            if dir_in {
                core::ptr::write_bytes(raw_buf as *mut u8, 0, xfer_len);
            } else {
                core::ptr::copy_nonoverlapping(data_out.as_ptr(), raw_buf as *mut u8, xfer_len);
            }
        }
    }
    let data_arg = if xfer_len > 0 {
        Some((raw_buf, xfer_len as u16, dir_in))
    } else {
        None
    };
    let setup = make_setup(bm_req, b_req, w_val, w_idx, xfer_len as u16);
    let res = ctrl.control_transfer_len(slot_id, &mut ep0_ring, setup, data_arg);
    let out = if let Some(got) = res {
        if dir_in {
            let n = got.min(xfer_len);
            Ok(unsafe { core::slice::from_raw_parts(raw_buf as *const u8, n) }.to_vec())
        } else {
            Ok(Vec::new())
        }
    } else {
        Err(alloc::format!(
            "USB control transfer failed on ctrl={ctrl_idx} port={port}"
        ))
    };
    ctrl.disable_slot(slot_id);
    out
}

/// Returns live Interrupt IN ring diagnostics for every bound USB HID endpoint.
pub fn hid_status_lines() -> Vec<String> {
    let mut out = Vec::new();
    unsafe {
        for ctrl in &*(&raw const XHCI_CONTROLLERS) {
            for dev in &ctrl.hid_devices {
                let kind = match dev.kind {
                    HidKind::Keyboard => "keyboard",
                    HidKind::Mouse => "mouse",
                    HidKind::AbsMouse => "abs_mouse",
                };
                out.push(alloc::format!(
                    "  xhci {:02x}:{:02x}.{} port={} slot={} dci={} {} mps={} report_len={} events={} errors={} halted={}",
                    ctrl.pci_loc.0,
                    ctrl.pci_loc.1,
                    ctrl.pci_loc.2,
                    dev.port,
                    dev.slot_id,
                    dev.dci,
                    kind,
                    dev.mps,
                    dev.report_len,
                    dev.events,
                    dev.errors,
                    dev.halted,
                ));
            }
        }
    }
    out
}
