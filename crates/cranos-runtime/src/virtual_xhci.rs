//! Minimal xHCI 1.0 USB 3.0/2.0 Host Controller (`00:04.0`, `1B36:000D`) with an attached
//! inbox-driver USB HID Absolute Tablet (`0627:0001`) for bare-metal Windows 11 AMD SVM guests.
//!
//! Designed for stock Windows 11 (`usbxhci.sys` + `usbhub3.sys` + `hidusb.sys` + `mouhid.sys`)
//! with zero third-party drivers and zero idle polling:
//! - Capability + Operational + 2 Root Ports (Port 1: USB 2.0 Full-Speed HID Absolute Tablet,
//!   Port 2: USB 3.0 empty) + USB 2.0/3.0 Supported Protocol Extended Capabilities (`CapID = 2`)
//! - Runtime Interrupter 0 (`IMAN`/`IMOD`/`ERSTSZ`/`ERSTBA`/`ERDP`) with multi-segment ERST
//! - Doorbell 0 (Command Ring) and Doorbell 1 (Slot 1 EP0 Control + EP1 IN Interrupt)
//! - Event-driven 6-byte HID absolute report (`buttons`, `x: 0..=32767`, `y: 0..=32767`, `wheel`)
//!   that latches the pointer route across idle gaps between EP1 IN buffers.

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::virtual_nvme::NvmeGuestMem;
use crate::win_platform::map_guest_to_hid_abs;
use crate::win_snapshot::bin::{BinReader, BinWriter};

/// Default 64-bit MMIO BAR0 base for `00:04.0` Virtual xHCI (inside `PCI0._CRS` 32-bit window,
/// disjoint from Bochs MMIO `0xC100_0000`, NVMe `0xC101_0000`, and ECAM `0xE000_0000`).
pub const VIRTUAL_XHCI_BAR0_GPA: u64 = 0xC102_0000;
/// 16 KiB MMIO aperture covering Capability, Operational, Port, Runtime, and Doorbell blocks.
pub const VIRTUAL_XHCI_BAR0_SIZE: u64 = 0x4000;

const CAPLENGTH: u32 = 0x40;
const HCIVERSION: u32 = 0x0100;
const MAX_SLOTS: u8 = 1;
const MAX_PORTS: u8 = 2;
const MAX_ERST_SEGMENTS: usize = 16;
const MAX_TRBS_PER_RING_STEP: usize = 64;
const MAX_PENDING_TABLET_BUTTONS: usize = 64;

// Operational register offsets (relative to BAR0 = CAPLENGTH + op_off)
const REG_USBCMD: u64 = 0x0040;
const REG_USBSTS: u64 = 0x0044;
const REG_PAGESIZE: u64 = 0x0048;
const REG_DNCTRL: u64 = 0x0054;
const REG_CRCR_LO: u64 = 0x0058;
const REG_CRCR_HI: u64 = 0x005C;
const REG_DCBAAP_LO: u64 = 0x0070;
const REG_DCBAAP_HI: u64 = 0x0074;
const REG_CONFIG: u64 = 0x0078;

// Port register offsets (`CAPLENGTH + 0x400 + (port - 1) * 0x10`)
const REG_PORT1_SC: u64 = 0x0440;
const REG_PORT2_SC: u64 = 0x0450;

// Runtime register offsets (`RTSOFF = 0x1000`)
const REG_MFINDEX: u64 = 0x1000;
const REG_IMAN0: u64 = 0x1020;
const REG_IMOD0: u64 = 0x1024;
const REG_ERSTSZ0: u64 = 0x1028;
const REG_ERSTBA0_LO: u64 = 0x1030;
const REG_ERSTBA0_HI: u64 = 0x1034;
const REG_ERDP0_LO: u64 = 0x1038;
const REG_ERDP0_HI: u64 = 0x103C;

// Doorbell array (`DBOFF = 0x2000`)
const REG_DB_BASE: u64 = 0x2000;

// USBCMD bits
const USBCMD_RS: u32 = 1 << 0;
const USBCMD_HCRST: u32 = 1 << 1;
const USBCMD_INTE: u32 = 1 << 2;

// USBSTS bits
const USBSTS_HCH: u32 = 1 << 0;
const USBSTS_EINT: u32 = 1 << 3;
const USBSTS_PCD: u32 = 1 << 4;

// PORTSC bits
const PORTSC_CCS: u32 = 1 << 0;
const PORTSC_PED: u32 = 1 << 1;
const PORTSC_PR: u32 = 1 << 4;
const PORTSC_PLS_MASK: u32 = 0xF << 5;
const PORTSC_PP: u32 = 1 << 9;
const PORTSC_SPEED_FS: u32 = 1 << 10;
const PORTSC_LWS: u32 = 1 << 16;
const PORTSC_CSC: u32 = 1 << 17;
const PORTSC_PRC: u32 = 1 << 21;
const PORTSC_RW1C_MASK: u32 =
    PORTSC_PED | (1 << 17) | (1 << 18) | (1 << 19) | (1 << 20) | (1 << 21) | (1 << 22) | (1 << 23);

// TRB types (xHCI 1.0 Table 131)
const TRB_NORMAL: u32 = 1;
const TRB_SETUP_STAGE: u32 = 2;
const TRB_DATA_STAGE: u32 = 3;
const TRB_STATUS_STAGE: u32 = 4;
const TRB_LINK: u32 = 6;
const TRB_EVENT_DATA: u32 = 7;
const TRB_NOOP: u32 = 8;
const TRB_ENABLE_SLOT: u32 = 9;
const TRB_DISABLE_SLOT: u32 = 10;
const TRB_ADDRESS_DEVICE: u32 = 11;
const TRB_CONFIGURE_ENDPOINT: u32 = 12;
const TRB_EVALUATE_CONTEXT: u32 = 13;
const TRB_RESET_ENDPOINT: u32 = 14;
const TRB_STOP_ENDPOINT: u32 = 15;
const TRB_SET_TR_DEQUEUE: u32 = 16;
const TRB_RESET_DEVICE: u32 = 17;
const TRB_NOOP_CMD: u32 = 23;
const TRB_TRANSFER_EVENT: u32 = 32;
const TRB_COMMAND_COMPLETION: u32 = 33;
const TRB_PORT_STATUS_CHANGE: u32 = 34;

// TRB completion codes (xHCI 1.0 Table 130)
const CC_SUCCESS: u32 = 1;
const CC_STALL_ERROR: u32 = 6;
const CC_NO_SLOTS_ERROR: u32 = 9;
const CC_SLOT_NOT_ENABLED: u32 = 11;
const CC_SHORT_PACKET: u32 = 13;
const CC_CONTEXT_STATE_ERROR: u32 = 19;
const CC_COMMAND_RING_STOPPED: u32 = 24;

// TRB control flags
const TRB_C: u32 = 1 << 0;
const TRB_TC: u32 = 1 << 1;
const TRB_ISP: u32 = 1 << 2;
const TRB_IOC: u32 = 1 << 5;
const TRB_IDT: u32 = 1 << 6;
const TRB_BSR_OR_DC: u32 = 1 << 9;

// Standard QEMU `usb-tablet` USB 2.0 descriptors (100% inbox on Windows 11 `hidusb.sys` + `mouhid.sys`)
const TABLET_DEVICE_DESC: [u8; 18] = [
    18,   // bLength
    0x01, // bDescriptorType (Device)
    0x00, 0x02, // bcdUSB 2.00
    0x00, // bDeviceClass (defined per interface)
    0x00, // bDeviceSubClass
    0x00, // bDeviceProtocol
    64,   // bMaxPacketSize0
    0x27, 0x06, // idVendor 0x0627 (QEMU/Adomax)
    0x01, 0x00, // idProduct 0x0001 (USB HID Tablet)
    0x00, 0x00, // bcdDevice 0.00
    1,    // iManufacturer
    2,    // iProduct
    3,    // iSerialNumber
    1,    // bNumConfigurations
];

const TABLET_HID_REPORT_DESC: [u8; 74] = [
    0x05, 0x01, // Usage Page (Generic Desktop)
    0x09, 0x02, // Usage (Mouse)
    0xA1, 0x01, // Collection (Application)
    0x09, 0x01, //   Usage (Pointer)
    0xA1, 0x00, //   Collection (Physical)
    0x05, 0x09, //     Usage Page (Button)
    0x19, 0x01, //     Usage Minimum (Button 1)
    0x29, 0x03, //     Usage Maximum (Button 3)
    0x15, 0x00, //     Logical Minimum (0)
    0x25, 0x01, //     Logical Maximum (1)
    0x95, 0x03, //     Report Count (3)
    0x75, 0x01, //     Report Size (1)
    0x81, 0x02, //     Input (Data, Variable, Absolute)
    0x95, 0x01, //     Report Count (1)
    0x75, 0x05, //     Report Size (5)
    0x81, 0x01, //     Input (Constant) - 5-bit padding
    0x05, 0x01, //     Usage Page (Generic Desktop)
    0x09, 0x30, //     Usage (X)
    0x09, 0x31, //     Usage (Y)
    0x15, 0x00, //     Logical Minimum (0)
    0x26, 0xFF, 0x7F, // Logical Maximum (32767)
    0x35, 0x00, //     Physical Minimum (0)
    0x46, 0xFF, 0x7F, // Physical Maximum (32767)
    0x75, 0x10, //     Report Size (16)
    0x95, 0x02, //     Report Count (2)
    0x81, 0x02, //     Input (Data, Variable, Absolute)
    0x05, 0x01, //     Usage Page (Generic Desktop)
    0x09, 0x38, //     Usage (Wheel)
    0x15, 0x81, //     Logical Minimum (-127)
    0x25, 0x7F, //     Logical Maximum (127)
    0x35, 0x00, //     Physical Minimum (0)
    0x45, 0x00, //     Physical Maximum (0)
    0x75, 0x08, //     Report Size (8)
    0x95, 0x01, //     Report Count (1)
    0x81, 0x06, //     Input (Data, Variable, Relative)
    0xC0, //         End Collection (Physical)
    0xC0, //       End Collection (Application)
];

const TABLET_HID_DESC: [u8; 9] = [
    9,    // bLength
    0x21, // bDescriptorType (HID)
    0x11,
    0x01, // bcdHID 1.11
    0x00, // bCountryCode
    0x01, // bNumDescriptors
    0x22, // bDescriptorType (Report)
    TABLET_HID_REPORT_DESC.len() as u8,
    0x00, // wDescriptorLength = 74
];

const TABLET_CONFIG_DESC: [u8; 34] = [
    // Configuration Descriptor (9 bytes)
    9,    // bLength
    0x02, // bDescriptorType (Configuration)
    34,
    0x00, // wTotalLength
    1,    // bNumInterfaces
    1,    // bConfigurationValue
    0,    // iConfiguration
    0xA0, // bmAttributes (Bus powered | Remote wakeup)
    50,   // bMaxPower (100 mA)
    // Interface Descriptor (9 bytes)
    9,    // bLength
    0x04, // bDescriptorType (Interface)
    0,    // bInterfaceNumber
    0,    // bAlternateSetting
    1,    // bNumEndpoints
    0x03, // bInterfaceClass (HID)
    0x00, // bInterfaceSubClass (None - absolute tablet, not boot mouse)
    0x00, // bInterfaceProtocol (None)
    0,    // iInterface
    // HID Descriptor (9 bytes)
    9,
    0x21,
    0x11,
    0x01,
    0x00,
    0x01,
    0x22,
    TABLET_HID_REPORT_DESC.len() as u8,
    0x00,
    // Endpoint Descriptor: EP1 IN Interrupt (7 bytes)
    7,    // bLength
    0x05, // bDescriptorType (Endpoint)
    0x81, // bEndpointAddress (EP1 IN)
    0x03, // bmAttributes (Interrupt)
    8,
    0x00, // wMaxPacketSize (8 bytes)
    4,    // bInterval (4 ms)
];

struct ControlInData {
    buf: [u8; 80],
    len: usize,
}

impl ControlInData {
    fn from_slice(src: &[u8]) -> Self {
        let mut buf = [0u8; 80];
        let len = src.len().min(buf.len());
        buf[..len].copy_from_slice(&src[..len]);
        Self { buf, len }
    }

    fn from_usb_string(s: &str) -> Self {
        let mut buf = [0u8; 80];
        buf[1] = 0x03;
        let mut pos = 2;
        for ch in s.encode_utf16() {
            if pos + 2 > buf.len() {
                break;
            }
            buf[pos..pos + 2].copy_from_slice(&ch.to_le_bytes());
            pos += 2;
        }
        buf[0] = pos as u8;
        Self { buf, len: pos }
    }

    fn truncate(&mut self, max_len: usize) {
        self.len = self.len.min(max_len);
    }

    fn as_slice(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Trb {
    param: u64,
    status: u32,
    control: u32,
}

impl Trb {
    fn from_bytes(b: &[u8; 16]) -> Self {
        Self {
            param: u64::from_le_bytes(b[0..8].try_into().unwrap()),
            status: u32::from_le_bytes(b[8..12].try_into().unwrap()),
            control: u32::from_le_bytes(b[12..16].try_into().unwrap()),
        }
    }

    fn to_bytes(self) -> [u8; 16] {
        let mut b = [0u8; 16];
        b[0..8].copy_from_slice(&self.param.to_le_bytes());
        b[8..12].copy_from_slice(&self.status.to_le_bytes());
        b[12..16].copy_from_slice(&self.control.to_le_bytes());
        b
    }

    const fn cycle(self) -> bool {
        (self.control & TRB_C) != 0
    }

    const fn kind(self) -> u32 {
        (self.control >> 10) & 0x3F
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct ErstSegment {
    base: u64,
    size: u32,
}

#[derive(Clone, Copy, Debug)]
struct ErstTable {
    entries: [ErstSegment; MAX_ERST_SEGMENTS],
    len: usize,
}

impl Default for ErstTable {
    fn default() -> Self {
        Self {
            entries: [ErstSegment::default(); MAX_ERST_SEGMENTS],
            len: 0,
        }
    }
}

impl ErstTable {
    fn clear(&mut self) {
        self.len = 0;
    }

    const fn is_empty(&self) -> bool {
        self.len == 0
    }

    const fn len(&self) -> usize {
        self.len
    }

    fn get(&self, idx: usize) -> Option<&ErstSegment> {
        (idx < self.len).then(|| &self.entries[idx])
    }

    fn as_slice(&self) -> &[ErstSegment] {
        &self.entries[..self.len]
    }

    fn push(&mut self, seg: ErstSegment) {
        if self.len < MAX_ERST_SEGMENTS {
            self.entries[self.len] = seg;
            self.len += 1;
        }
    }
}

#[derive(Clone, Debug)]
struct ButtonEdgeRing {
    entries: [(u8, u16, u16); MAX_PENDING_TABLET_BUTTONS],
    head: usize,
    len: usize,
}

impl Default for ButtonEdgeRing {
    fn default() -> Self {
        Self {
            entries: [(0, 0, 0); MAX_PENDING_TABLET_BUTTONS],
            head: 0,
            len: 0,
        }
    }
}

impl ButtonEdgeRing {
    fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    const fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn back(&self) -> Option<(u8, u16, u16)> {
        (self.len > 0)
            .then(|| self.entries[(self.head + self.len - 1) % MAX_PENDING_TABLET_BUTTONS])
    }

    fn push_or_overwrite_back(&mut self, edge: (u8, u16, u16)) {
        if self.len >= MAX_PENDING_TABLET_BUTTONS {
            let back_idx = (self.head + self.len - 1) % MAX_PENDING_TABLET_BUTTONS;
            self.entries[back_idx] = edge;
        } else {
            let tail = (self.head + self.len) % MAX_PENDING_TABLET_BUTTONS;
            self.entries[tail] = edge;
            self.len += 1;
        }
    }

    fn pop_front(&mut self) -> Option<(u8, u16, u16)> {
        if self.len == 0 {
            return None;
        }
        let item = self.entries[self.head];
        self.head = (self.head + 1) % MAX_PENDING_TABLET_BUTTONS;
        self.len -= 1;
        Some(item)
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct TrbRing {
    ptr: u64,
    ccs: bool,
}

impl TrbRing {
    fn read_trb<M: NvmeGuestMem>(&self, mem: &M) -> Option<Trb> {
        if self.ptr == 0 {
            return None;
        }
        let mut raw = [0u8; 16];
        if !mem.read_gpa(self.ptr, &mut raw) {
            return None;
        }
        Some(Trb::from_bytes(&raw))
    }

    /// Consumes the next non-Link TRB matching `self.ccs`, returning `(trb_gpa, trb)`.
    fn pop<M: NvmeGuestMem>(&mut self, mem: &M) -> Option<(u64, Trb)> {
        for _ in 0..MAX_TRBS_PER_RING_STEP {
            let gpa = self.ptr;
            let trb = self.read_trb(mem)?;
            if trb.cycle() != self.ccs {
                return None;
            }
            if trb.kind() == TRB_LINK {
                self.ptr = trb.param & !0xF;
                if (trb.control & TRB_TC) != 0 {
                    self.ccs = !self.ccs;
                }
                continue;
            }
            self.ptr = self.ptr.wrapping_add(16);
            return Some((gpa, trb));
        }
        None
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct SlotState {
    enabled: bool,
    addressed: bool,
    configured: bool,
    ep0: TrbRing,
    ep1_in: TrbRing,
    ep1_in_configured: bool,
    ep1_in_running: bool,
    usb_config_val: u8,
}

/// Event-driven virtual xHCI 1.0 USB controller with a built-in USB HID Absolute Tablet on Port 1.
#[derive(Clone, Debug)]
pub struct VirtualXhci {
    usbcmd: u32,
    usbsts: u32,
    dnctrl: u32,
    crcr_lo_pending: u32,
    cmd_ring: TrbRing,
    dcbaap: u64,
    config: u32,
    portsc: [u32; MAX_PORTS as usize],
    iman: u32,
    imod: u32,
    erstsz: u32,
    erstba: u64,
    erdp: u64,
    erst: ErstTable,
    er_seg: usize,
    er_idx: u32,
    er_pcs: bool,
    slot1: SlotState,
    // Absolute HID tablet input state (0..=32767 X/Y, 3 buttons, relative vertical wheel)
    abs_x: u16,
    abs_y: u16,
    wire_x: u16,
    wire_y: u16,
    buttons: u8,
    wire_buttons: u8,
    pending_buttons: ButtonEdgeRing,
    pending_wheel: i32,
    motion_dirty: bool,
    position_sent: bool,
    // Diagnostics & interrupt-edge counters
    interrupting_events: u64,
    total_reports: u64,
    total_commands: u64,
    total_ep0_transfers: u64,
    port_reset_count: u32,
}

impl VirtualXhci {
    /// Creates a freshly reset Virtual xHCI 1.0 controller with the USB HID Absolute Tablet
    /// attached to Root Port 1 (Full-Speed) and an empty USB 3.0 Root Port 2.
    pub fn new() -> Self {
        let mut s = Self {
            usbcmd: 0,
            usbsts: USBSTS_HCH,
            dnctrl: 0,
            crcr_lo_pending: 0,
            cmd_ring: TrbRing::default(),
            dcbaap: 0,
            config: 0,
            portsc: [0; MAX_PORTS as usize],
            iman: 0,
            imod: 0,
            erstsz: 0,
            erstba: 0,
            erdp: 0,
            erst: ErstTable::default(),
            er_seg: 0,
            er_idx: 0,
            er_pcs: true,
            slot1: SlotState::default(),
            abs_x: 16384,
            abs_y: 16384,
            wire_x: 16384,
            wire_y: 16384,
            buttons: 0,
            wire_buttons: 0,
            pending_buttons: ButtonEdgeRing::default(),
            pending_wheel: 0,
            motion_dirty: false,
            position_sent: false,
            interrupting_events: 0,
            total_reports: 0,
            total_commands: 0,
            total_ep0_transfers: 0,
            port_reset_count: 0,
        };
        s.reset_controller_state();
        s
    }

    fn reset_controller_state(&mut self) {
        self.usbcmd = 0;
        self.usbsts = USBSTS_HCH;
        self.dnctrl = 0;
        self.crcr_lo_pending = 0;
        self.cmd_ring = TrbRing::default();
        self.dcbaap = 0;
        self.config = 0;
        // Port 1 (USB 2.0): Full-Speed HID Absolute Tablet attached, powered, Polling (PLS=7), CSC=1.
        self.portsc[0] = PORTSC_CCS | PORTSC_PP | PORTSC_SPEED_FS | (7 << 5) | PORTSC_CSC;
        // Port 2 (USB 3.0): empty, powered, RxDetect (PLS=5).
        self.portsc[1] = PORTSC_PP | (5 << 5);
        self.iman = 0;
        self.imod = 0;
        self.erstsz = 0;
        self.erstba = 0;
        self.erdp = 0;
        self.erst.clear();
        self.er_seg = 0;
        self.er_idx = 0;
        self.er_pcs = true;
        self.slot1 = SlotState::default();
        self.clear_pending_reports();
    }

    fn clear_pending_reports(&mut self) {
        self.buttons = 0;
        self.wire_buttons = 0;
        self.pending_buttons.clear();
        self.pending_wheel = 0;
        self.motion_dirty = false;
        self.position_sent = false;
    }

    /// Returns `true` once the guest OS has configured and started the USB HID Tablet interrupt-IN
    /// endpoint (`EP1 IN`).
    ///
    /// Stays latched `true` across idle gaps while `hidusb.sys` is between two EP1 IN transfer
    /// buffers so pointer input never flaps back to relative PS/2 mid-session; clears only when
    /// the controller stops/resets or the tablet endpoint/slot is disabled/deconfigured.
    pub const fn tablet_active(&self) -> bool {
        (self.usbcmd & USBCMD_RS) != 0
            && self.slot1.enabled
            && self.slot1.configured
            && self.slot1.ep1_in_configured
    }

    /// Returns `true` when Interrupter 0 has a pending interrupt and interrupts are enabled.
    pub const fn irq_asserted(&self) -> bool {
        (self.usbcmd & USBCMD_INTE) != 0 && (self.iman & 0x03) == 0x03
    }

    /// Monotonic counter incremented every time an event TRB is posted while interrupts are enabled,
    /// used by `VirtualPciBus` to trigger single-vector MSI edges cleanly.
    pub const fn interrupting_event_posts(&self) -> u64 {
        self.interrupting_events
    }

    /// Total 6-byte HID absolute pointer reports DMA-delivered to the guest.
    pub const fn total_reports(&self) -> u64 {
        self.total_reports
    }

    /// Total xHCI commands executed on the Command Ring.
    pub const fn total_commands(&self) -> u64 {
        self.total_commands
    }

    /// Total EP0 control transfers handled for the USB HID Tablet.
    pub const fn total_ep0_transfers(&self) -> u64 {
        self.total_ep0_transfers
    }

    /// Total Port 1 resets issued by the guest.
    pub const fn port_reset_count(&self) -> u32 {
        self.port_reset_count
    }

    /// Current latched absolute HID coordinate `(0..=32767, 0..=32767)` and 3-bit button mask.
    pub const fn current_pointer_state(&self) -> (u16, u16, u8) {
        (self.abs_x, self.abs_y, self.buttons)
    }

    /// Updates absolute pointer position from guest framebuffer coordinates `(x, y)` within
    /// `frame_w x frame_h`. Coalesces repeated motion events until EP1 IN drains them.
    pub fn push_abs_motion(&mut self, x: u32, y: u32, frame_w: u32, frame_h: u32) {
        let (hx, hy) = map_guest_to_hid_abs(x, y, frame_w, frame_h);
        self.abs_x = hx;
        self.abs_y = hy;
        if !self.position_sent || hx != self.wire_x || hy != self.wire_y {
            self.motion_dirty = true;
        }
    }

    /// Records a Linux evdev mouse button event (`272`=left, `273`=right, `274`=middle).
    /// Discrete button edges capture the current `(abs_x, abs_y)` snapshot so batched drags and
    /// delayed clicks always land on their original target before later motion is delivered.
    pub fn push_button(&mut self, evdev_code: u32, pressed: bool) {
        let bit = match evdev_code {
            272 => 1u8 << 0,
            273 => 1u8 << 1,
            274 => 1u8 << 2,
            _ => return,
        };
        let next = if pressed {
            self.buttons | bit
        } else {
            self.buttons & !bit
        };
        if next == self.buttons {
            return;
        }
        self.buttons = next;
        let edge = (next, self.abs_x, self.abs_y);
        self.pending_buttons.push_or_overwrite_back(edge);
    }

    /// Records an X11 vertical wheel event (`4`=scroll up -> `+count`, `5`=scroll down -> `-count`).
    pub fn push_wheel(&mut self, x11_code: u32, count: u32) {
        if count == 0 {
            return;
        }
        let mag = count.min(127) as i32;
        let dz = match x11_code {
            4 => mag,  // USB HID Wheel positive = scroll up (away from user)
            5 => -mag, // USB HID Wheel negative = scroll down (toward user)
            _ => return,
        };
        self.pending_wheel = self.pending_wheel.saturating_add(dz).clamp(-1024, 1024);
    }

    /// Handles host window focus changes (`FOCUS(0)` releases all held tablet buttons immediately).
    pub fn on_focus_change(&mut self, focused: bool) {
        if focused {
            return;
        }
        self.release_all_buttons();
    }

    /// Releases every currently held tablet button cleanly without altering the pointer coordinate.
    pub fn release_all_buttons(&mut self) {
        if self.buttons == 0 && self.wire_buttons == 0 && self.pending_buttons.is_empty() {
            return;
        }
        self.buttons = 0;
        let edge = (0u8, self.abs_x, self.abs_y);
        let last_nonzero = self.pending_buttons.back().is_some_and(|(b, _, _)| b != 0);
        if last_nonzero || (self.pending_buttons.is_empty() && self.wire_buttons != 0) {
            self.pending_buttons.push_or_overwrite_back(edge);
        }
    }

    fn has_pending_report(&self) -> bool {
        self.motion_dirty || !self.pending_buttons.is_empty() || self.pending_wheel != 0
    }

    fn next_hid_report(&mut self) -> [u8; 6] {
        let (rx, ry) = if let Some((b, bx, by)) = self.pending_buttons.pop_front() {
            self.wire_buttons = b;
            (bx, by)
        } else {
            (self.abs_x, self.abs_y)
        };
        self.wire_x = rx;
        self.wire_y = ry;
        self.position_sent = true;
        self.motion_dirty = self.abs_x != self.wire_x || self.abs_y != self.wire_y;
        let wheel = self.pending_wheel.clamp(-127, 127) as i8;
        self.pending_wheel -= i32::from(wheel);
        let xb = rx.to_le_bytes();
        let yb = ry.to_le_bytes();
        [
            self.wire_buttons & 0x07,
            xb[0],
            xb[1],
            yb[0],
            yb[1],
            wheel as u8,
        ]
    }

    fn current_hid_report(&self) -> [u8; 6] {
        let xb = self.abs_x.to_le_bytes();
        let yb = self.abs_y.to_le_bytes();
        [self.buttons & 0x07, xb[0], xb[1], yb[0], yb[1], 0]
    }

    /// Delivers any queued HID absolute pointer reports into waiting EP1 IN `NORMAL` TRBs.
    pub fn flush_pending_reports<M: NvmeGuestMem>(&mut self, mem: &mut M) {
        if !self.tablet_active() || !self.slot1.ep1_in_running || !self.has_pending_report() {
            return;
        }
        self.drain_ep1_in(mem);
    }

    /// 32-bit MMIO read relative to BAR0 (`0..VIRTUAL_XHCI_BAR0_SIZE`).
    pub fn read32(&self, off: u64, now_ns: u64) -> u32 {
        match off & !3 {
            // Capability registers (`0x0000..0x001F`)
            0x0000 => (HCIVERSION << 16) | CAPLENGTH,
            0x0004 => (u32::from(MAX_PORTS) << 24) | (1 << 8) | u32::from(MAX_SLOTS),
            0x0008 => (4 << 4) | 0x01, // ERSTMax = 4 (up to 16 segments), IST = 1, 0 scratchpads
            0x000C => 0,               // HCSPARAMS3
            0x0010 => (0x0008 << 16) | (1 << 3) | 1, // xECP = 0x20, PPC = 1, AC64 = 1, CSZ = 0
            0x0014 => REG_DB_BASE as u32,
            0x0018 => REG_MFINDEX as u32,
            0x001C => 0, // HCCPARAMS2

            // Extended Capability #1 (`0x0020..0x002F`): Supported Protocol USB 2.0 (Port 1)
            0x0020 => (0x0200 << 16) | (4 << 8) | 0x02, // CapID=2, Next=+4 dwords (0x30), USB 2.00
            0x0024 => 0x2042_5355,                      // "USB "
            0x0028 => (1 << 8) | 1,                     // PortOffset=1, PortCount=1
            0x002C => 0,

            // Extended Capability #2 (`0x0030..0x003F`): Supported Protocol USB 3.0 (Port 2)
            0x0030 => (0x0300 << 16) | 0x02, // CapID=2, Next=0, USB 3.00
            0x0034 => 0x2042_5355,           // "USB "
            0x0038 => (1 << 8) | 2,          // PortOffset=2, PortCount=1
            0x003C => 0,

            // Operational registers (`0x0040..0x007F`)
            REG_USBCMD => self.usbcmd,
            REG_USBSTS => self.usbsts,
            REG_PAGESIZE => 0x0000_0001, // 4 KiB
            REG_DNCTRL => self.dnctrl,
            // xHCI §5.4.5: CRCR reads return CRR (bit 3) only; pointer bits always read 0.
            REG_CRCR_LO => {
                if (self.usbcmd & USBCMD_RS) != 0 {
                    1 << 3
                } else {
                    0
                }
            }
            REG_CRCR_HI => 0,
            REG_DCBAAP_LO => self.dcbaap as u32,
            REG_DCBAAP_HI => (self.dcbaap >> 32) as u32,
            REG_CONFIG => self.config,

            // Root Hub Port registers (`0x0440..0x045F`)
            REG_PORT1_SC => self.portsc[0],
            REG_PORT2_SC => self.portsc[1],
            0x0444 | 0x0448 | 0x044C | 0x0454 | 0x0458 | 0x045C => 0,

            // Runtime registers (`0x1000..0x103F`)
            REG_MFINDEX => ((now_ns / 125_000) & 0x3FFF) as u32,
            REG_IMAN0 => self.iman,
            REG_IMOD0 => self.imod,
            REG_ERSTSZ0 => self.erstsz,
            REG_ERSTBA0_LO => self.erstba as u32,
            REG_ERSTBA0_HI => (self.erstba >> 32) as u32,
            REG_ERDP0_LO => self.erdp as u32,
            REG_ERDP0_HI => (self.erdp >> 32) as u32,

            _ => 0,
        }
    }

    /// 64-bit atomic MMIO write relative to BAR0 (`0..VIRTUAL_XHCI_BAR0_SIZE`), ensuring 64-bit
    /// register updates (`CRCR`, `DCBAAP`, `ERSTBA`, `ERDP`) never observe torn 32-bit halves.
    pub fn write64<M: NvmeGuestMem>(&mut self, off: u64, val: u64, mem: &mut M) {
        match off & !7 {
            REG_CRCR_LO => {
                let running = (self.usbcmd & USBCMD_RS) != 0;
                if running && (val & ((1 << 1) | (1 << 2))) != 0 {
                    self.post_event(
                        Trb {
                            param: self.cmd_ring.ptr,
                            status: CC_COMMAND_RING_STOPPED << 24,
                            control: TRB_COMMAND_COMPLETION << 10,
                        },
                        mem,
                    );
                } else if !running {
                    self.crcr_lo_pending = val as u32;
                    self.cmd_ring.ptr = val & !0x3F;
                    self.cmd_ring.ccs = (val & 1) != 0;
                }
            }
            REG_DCBAAP_LO => self.dcbaap = val & !0x3F,
            REG_ERSTBA0_LO => {
                self.erstba = val & !0x3F;
                self.reload_erst(mem);
            }
            REG_ERDP0_LO => self.write_erdp64(val),
            _ => {
                self.write32(off, val as u32, mem);
                self.write32(off + 4, (val >> 32) as u32, mem);
            }
        }
    }

    fn event_ring_enqueue_pa(&self) -> Option<u64> {
        let seg = self.erst.get(self.er_seg)?;
        Some(seg.base.wrapping_add(u64::from(self.er_idx) * 16))
    }

    fn write_erdp64(&mut self, val: u64) {
        let cleared_ehb = (val & (1 << 3)) != 0;
        let prev_ehb = self.erdp & (1 << 3);
        let next_ehb = if cleared_ehb { 0 } else { prev_ehb };
        self.erdp = (val & !(1 << 3)) | next_ehb;
        // xHCI §4.17.2: when software clears EHB while unread events remain in the Event Ring
        // (`ERDP_ptr != enqueue_ptr`), immediately re-assert EHB + IMAN.IP and fire a fresh IRQ.
        if cleared_ehb
            && let Some(enq) = self.event_ring_enqueue_pa()
            && (self.erdp & !0xF) != enq
        {
            self.erdp |= 1 << 3;
            self.usbsts |= USBSTS_EINT;
            self.iman |= 1;
            if (self.usbcmd & USBCMD_INTE) != 0 && (self.iman & 2) != 0 {
                self.interrupting_events = self.interrupting_events.saturating_add(1);
            }
        }
    }

    /// 32-bit MMIO write relative to BAR0 (`0..VIRTUAL_XHCI_BAR0_SIZE`).
    pub fn write32<M: NvmeGuestMem>(&mut self, off: u64, val: u32, mem: &mut M) {
        match off & !3 {
            REG_USBCMD => {
                if (val & USBCMD_HCRST) != 0 {
                    self.reset_controller_state();
                    return;
                }
                let was_running = (self.usbcmd & USBCMD_RS) != 0;
                self.usbcmd = val & !USBCMD_HCRST;
                let now_running = (self.usbcmd & USBCMD_RS) != 0;
                if now_running {
                    self.usbsts &= !USBSTS_HCH;
                    if !was_running && (self.portsc[0] & PORTSC_CSC) != 0 {
                        self.usbsts |= USBSTS_PCD;
                        self.post_port_status_change(1, mem);
                    }
                } else {
                    self.usbsts |= USBSTS_HCH;
                }
            }
            REG_USBSTS => {
                // EINT (bit 3) and PCD (bit 4) are RW1C; HCH/CNR are read-only.
                self.usbsts &= !(val & (USBSTS_EINT | USBSTS_PCD | (1 << 2) | (1 << 10)));
            }
            REG_DNCTRL => self.dnctrl = val & 0xFFFF,
            REG_CRCR_LO => {
                let running = (self.usbcmd & USBCMD_RS) != 0;
                if running && (val & ((1 << 1) | (1 << 2))) != 0 {
                    // Command Stop / Command Abort while running -> post Command Ring Stopped event.
                    self.post_event(
                        Trb {
                            param: self.cmd_ring.ptr,
                            status: CC_COMMAND_RING_STOPPED << 24,
                            control: TRB_COMMAND_COMPLETION << 10,
                        },
                        mem,
                    );
                } else if !running {
                    self.crcr_lo_pending = val;
                    self.cmd_ring.ptr =
                        (self.cmd_ring.ptr & 0xFFFF_FFFF_0000_0000) | u64::from(val & !0x3F);
                    self.cmd_ring.ccs = (val & 1) != 0;
                }
            }
            REG_CRCR_HI => {
                if (self.usbcmd & USBCMD_RS) == 0 {
                    self.cmd_ring.ptr =
                        (u64::from(val) << 32) | u64::from(self.crcr_lo_pending & !0x3F);
                }
            }
            REG_DCBAAP_LO => {
                self.dcbaap = (self.dcbaap & 0xFFFF_FFFF_0000_0000) | u64::from(val & !0x3F);
            }
            REG_DCBAAP_HI => {
                self.dcbaap = (u64::from(val) << 32) | (self.dcbaap & 0xFFFF_FFFF);
            }
            REG_CONFIG => {
                self.config = val.min(u32::from(MAX_SLOTS));
            }
            REG_PORT1_SC => self.write_portsc(0, val, mem),
            REG_PORT2_SC => self.write_portsc(1, val, mem),
            REG_IMAN0 => {
                // Bit 0 (IP) is RW1C; Bit 1 (IE) is R/W.
                let ip = (self.iman & 1) & !(val & 1);
                let ie = val & 2;
                self.iman = ie | ip;
            }
            REG_IMOD0 => self.imod = val,
            REG_ERSTSZ0 => self.erstsz = val & 0xFFFF,
            REG_ERSTBA0_LO => {
                self.erstba = (self.erstba & 0xFFFF_FFFF_0000_0000) | u64::from(val & !0x3F);
                // Also support 32-bit drivers writing only ERSTBA_LO when upper dword is 0.
                if (self.erstba >> 32) == 0 && self.erstba != 0 {
                    self.reload_erst(mem);
                }
            }
            REG_ERSTBA0_HI => {
                self.erstba = (u64::from(val) << 32) | (self.erstba & 0xFFFF_FFFF);
                self.reload_erst(mem);
            }
            REG_ERDP0_LO => {
                let cleared_ehb = (val & (1 << 3)) != 0;
                let prev_ehb = self.erdp & (1 << 3);
                let next_ehb = if cleared_ehb { 0 } else { prev_ehb };
                self.erdp =
                    (self.erdp & 0xFFFF_FFFF_0000_0000) | u64::from(val & !(1 << 3)) | next_ehb;
                if cleared_ehb && (self.erdp >> 32) == 0 {
                    self.rearm_if_events_pending();
                }
            }
            REG_ERDP0_HI => {
                let was_cleared = (self.erdp & (1 << 3)) == 0;
                self.erdp = (u64::from(val) << 32) | (self.erdp & 0xFFFF_FFFF);
                if was_cleared {
                    self.rearm_if_events_pending();
                }
            }
            a if a >= REG_DB_BASE && a < REG_DB_BASE + u64::from(MAX_SLOTS + 1) * 4 => {
                let db_slot = ((a - REG_DB_BASE) / 4) as u8;
                let target = (val & 0xFF) as u8;
                self.ring_doorbell(db_slot, target, mem);
            }
            _ => {}
        }
    }

    fn write_portsc<M: NvmeGuestMem>(&mut self, idx: usize, val: u32, mem: &mut M) {
        let mut sc = self.portsc[idx];
        // Clear RW1C bits written as 1 (note PED bit 1 disables port when written 1).
        sc &= !(val & PORTSC_RW1C_MASK);

        let was_pp = (sc & PORTSC_PP) != 0;
        let new_pp = (val & PORTSC_PP) != 0;
        if new_pp {
            sc |= PORTSC_PP;
        } else {
            sc &= !(PORTSC_PP | PORTSC_PED | PORTSC_PLS_MASK);
            sc |= 5 << 5; // RxDetect
        }

        if idx == 0 {
            if !was_pp && new_pp {
                sc = PORTSC_CCS | PORTSC_PP | PORTSC_SPEED_FS | (7 << 5) | PORTSC_CSC;
            }
            if (val & PORTSC_LWS) != 0 && new_pp {
                let req_pls = (val & PORTSC_PLS_MASK) >> 5;
                sc = (sc & !PORTSC_PLS_MASK) | ((req_pls & 0xF) << 5);
            }
            if (val & PORTSC_PR) != 0 && new_pp && (sc & PORTSC_CCS) != 0 {
                // Immediate USB Port Reset completion: enable port, transition to U0, assert PRC.
                sc &= !(PORTSC_PR | PORTSC_PLS_MASK);
                sc |= PORTSC_PED | PORTSC_SPEED_FS | PORTSC_PRC;
                self.port_reset_count = self.port_reset_count.saturating_add(1);
                self.portsc[0] = sc;
                if (self.usbcmd & USBCMD_RS) != 0 {
                    self.usbsts |= USBSTS_PCD;
                    self.post_port_status_change(1, mem);
                }
                return;
            }
        }
        self.portsc[idx] = sc;
    }

    fn reload_erst<M: NvmeGuestMem>(&mut self, mem: &M) {
        self.erst.clear();
        self.er_seg = 0;
        self.er_idx = 0;
        self.er_pcs = true;
        let count = (self.erstsz as usize).min(MAX_ERST_SEGMENTS);
        if count == 0 || self.erstba == 0 {
            return;
        }
        for i in 0..count {
            let mut raw = [0u8; 16];
            if !mem.read_gpa(self.erstba.wrapping_add((i as u64) * 16), &mut raw) {
                break;
            }
            let base = u64::from_le_bytes(raw[0..8].try_into().unwrap()) & !0x3F;
            let size = u32::from_le_bytes(raw[8..12].try_into().unwrap()) & 0xFFFF;
            if base != 0 && size >= 1 {
                self.erst.push(ErstSegment { base, size });
            }
        }
    }

    fn rearm_if_events_pending(&mut self) {
        if (self.erdp & (1 << 3)) == 0
            && let Some(enq) = self.event_ring_enqueue_pa()
            && (self.erdp & !0xF) != enq
        {
            self.erdp |= 1 << 3;
            self.usbsts |= USBSTS_EINT;
            self.iman |= 1;
            if (self.usbcmd & USBCMD_INTE) != 0 && (self.iman & 2) != 0 {
                self.interrupting_events = self.interrupting_events.saturating_add(1);
            }
        }
    }

    fn post_event<M: NvmeGuestMem>(&mut self, mut trb: Trb, mem: &mut M) {
        let Some(&seg) = self.erst.get(self.er_seg) else {
            return;
        };
        if seg.size == 0 {
            return;
        }
        if self.er_pcs {
            trb.control |= TRB_C;
        } else {
            trb.control &= !TRB_C;
        }
        let dst = seg.base.wrapping_add(u64::from(self.er_idx) * 16);
        let _ = mem.write_gpa(dst, &trb.to_bytes());
        self.er_idx += 1;
        if self.er_idx >= seg.size {
            self.er_idx = 0;
            self.er_seg += 1;
            if self.er_seg >= self.erst.len() {
                self.er_seg = 0;
                self.er_pcs = !self.er_pcs;
            }
        }
        self.usbsts |= USBSTS_EINT;
        // xHCI §4.17.2: while Event Handler Busy (ERDP.EHB == 1), queue the TRB without raising
        // a redundant interrupt; clearing EHB on ERDP will re-arm if ERDP_ptr != enqueue_ptr.
        if (self.erdp & (1 << 3)) == 0 {
            self.erdp |= 1 << 3;
            self.iman |= 1; // IP = 1
            if (self.usbcmd & USBCMD_INTE) != 0 && (self.iman & 2) != 0 {
                self.interrupting_events = self.interrupting_events.saturating_add(1);
            }
        }
    }

    fn post_port_status_change<M: NvmeGuestMem>(&mut self, port_id: u8, mem: &mut M) {
        self.post_event(
            Trb {
                param: u64::from(port_id) << 24,
                status: CC_SUCCESS << 24,
                control: TRB_PORT_STATUS_CHANGE << 10,
            },
            mem,
        );
    }

    fn post_cmd_completion<M: NvmeGuestMem>(
        &mut self,
        cmd_gpa: u64,
        cc: u32,
        slot_id: u8,
        mem: &mut M,
    ) {
        self.post_event(
            Trb {
                param: cmd_gpa,
                status: cc << 24,
                control: (u32::from(slot_id) << 24) | (TRB_COMMAND_COMPLETION << 10),
            },
            mem,
        );
    }

    fn post_transfer_event<M: NvmeGuestMem>(
        &mut self,
        trb_gpa: u64,
        cc: u32,
        residual: u32,
        slot_id: u8,
        ep_id: u8,
        mem: &mut M,
    ) {
        self.post_event(
            Trb {
                param: trb_gpa,
                status: (cc << 24) | (residual & 0x00FF_FFFF),
                control: (u32::from(slot_id) << 24)
                    | (u32::from(ep_id & 0x1F) << 16)
                    | (TRB_TRANSFER_EVENT << 10),
            },
            mem,
        );
    }

    fn read_dc_base<M: NvmeGuestMem>(&self, slot_id: u8, mem: &M) -> Option<u64> {
        if self.dcbaap == 0 || slot_id == 0 {
            return None;
        }
        let mut raw = [0u8; 8];
        if !mem.read_gpa(self.dcbaap.wrapping_add(u64::from(slot_id) * 8), &mut raw) {
            return None;
        }
        let pa = u64::from_le_bytes(raw) & !0x3F;
        (pa != 0).then_some(pa)
    }

    fn ring_doorbell<M: NvmeGuestMem>(&mut self, db_slot: u8, target: u8, mem: &mut M) {
        if (self.usbcmd & USBCMD_RS) == 0 {
            return;
        }
        if db_slot == 0 && target == 0 {
            self.process_command_ring(mem);
        } else if db_slot == 1 && self.slot1.enabled {
            match target {
                1 => self.process_ep0(mem),
                3 if self.slot1.ep1_in_configured => {
                    if !self.slot1.ep1_in_running {
                        self.slot1.ep1_in_running = true;
                        self.set_output_ep_state(1, 3, 1, None, mem);
                    }
                    self.drain_ep1_in(mem);
                }
                _ => {}
            }
        }
    }

    fn process_command_ring<M: NvmeGuestMem>(&mut self, mem: &mut M) {
        for _ in 0..MAX_TRBS_PER_RING_STEP {
            let Some((cmd_gpa, trb)) = self.cmd_ring.pop(mem) else {
                break;
            };
            self.total_commands = self.total_commands.saturating_add(1);
            let slot_id = ((trb.control >> 24) & 0xFF) as u8;
            let ep_id = ((trb.control >> 16) & 0x1F) as u8;
            match trb.kind() {
                TRB_NOOP_CMD => self.post_cmd_completion(cmd_gpa, CC_SUCCESS, 0, mem),
                TRB_ENABLE_SLOT => {
                    if !self.slot1.enabled && self.config >= 1 {
                        self.slot1 = SlotState {
                            enabled: true,
                            ..SlotState::default()
                        };
                        self.post_cmd_completion(cmd_gpa, CC_SUCCESS, 1, mem);
                    } else {
                        self.post_cmd_completion(cmd_gpa, CC_NO_SLOTS_ERROR, 0, mem);
                    }
                }
                TRB_DISABLE_SLOT => {
                    if slot_id == 1 && self.slot1.enabled {
                        self.slot1 = SlotState::default();
                        self.clear_pending_reports();
                        self.post_cmd_completion(cmd_gpa, CC_SUCCESS, 1, mem);
                    } else {
                        self.post_cmd_completion(cmd_gpa, CC_SLOT_NOT_ENABLED, slot_id, mem);
                    }
                }
                TRB_ADDRESS_DEVICE => self.cmd_address_device(cmd_gpa, trb, slot_id, mem),
                TRB_CONFIGURE_ENDPOINT => self.cmd_configure_endpoint(cmd_gpa, trb, slot_id, mem),
                TRB_EVALUATE_CONTEXT => self.cmd_evaluate_context(cmd_gpa, trb, slot_id, mem),
                TRB_RESET_ENDPOINT => {
                    if slot_id == 1 && self.slot1.enabled {
                        self.set_output_ep_state(1, ep_id, 3, None, mem); // Stopped
                        if ep_id == 3 {
                            self.slot1.ep1_in_running = false;
                        }
                        self.post_cmd_completion(cmd_gpa, CC_SUCCESS, 1, mem);
                    } else {
                        self.post_cmd_completion(cmd_gpa, CC_SLOT_NOT_ENABLED, slot_id, mem);
                    }
                }
                TRB_STOP_ENDPOINT => {
                    if slot_id == 1 && self.slot1.enabled {
                        let deq = match ep_id {
                            1 => Some(self.slot1.ep0),
                            3 => {
                                self.slot1.ep1_in_running = false;
                                Some(self.slot1.ep1_in)
                            }
                            _ => None,
                        };
                        self.set_output_ep_state(1, ep_id, 3, deq, mem); // Stopped
                        self.post_cmd_completion(cmd_gpa, CC_SUCCESS, 1, mem);
                    } else {
                        self.post_cmd_completion(cmd_gpa, CC_SLOT_NOT_ENABLED, slot_id, mem);
                    }
                }
                TRB_SET_TR_DEQUEUE => {
                    if slot_id == 1 && self.slot1.enabled {
                        let next = TrbRing {
                            ptr: trb.param & !0xF,
                            ccs: (trb.param & 1) != 0,
                        };
                        match ep_id {
                            1 => self.slot1.ep0 = next,
                            3 => self.slot1.ep1_in = next,
                            _ => {}
                        }
                        self.set_output_ep_state(1, ep_id, 3, Some(next), mem);
                        self.post_cmd_completion(cmd_gpa, CC_SUCCESS, 1, mem);
                    } else {
                        self.post_cmd_completion(cmd_gpa, CC_SLOT_NOT_ENABLED, slot_id, mem);
                    }
                }
                TRB_RESET_DEVICE => {
                    if slot_id == 1 && self.slot1.enabled {
                        self.slot1.addressed = false;
                        self.slot1.configured = false;
                        self.slot1.ep1_in_configured = false;
                        self.slot1.ep1_in_running = false;
                        self.slot1.usb_config_val = 0;
                        self.clear_pending_reports();
                        if let Some(dc) = self.read_dc_base(1, mem) {
                            let mut slot_ctx = [0u8; 32];
                            if mem.read_gpa(dc, &mut slot_ctx) {
                                let mut dw3 =
                                    u32::from_le_bytes(slot_ctx[12..16].try_into().unwrap());
                                dw3 = (dw3 & !(0x1F << 27) & !0xFF) | (1 << 27); // Default state
                                slot_ctx[12..16].copy_from_slice(&dw3.to_le_bytes());
                                let _ = mem.write_gpa(dc, &slot_ctx);
                            }
                        }
                        self.set_output_ep_state(1, 3, 0, None, mem);
                        self.post_cmd_completion(cmd_gpa, CC_SUCCESS, 1, mem);
                    } else {
                        self.post_cmd_completion(cmd_gpa, CC_SLOT_NOT_ENABLED, slot_id, mem);
                    }
                }
                _ => self.post_cmd_completion(cmd_gpa, CC_SUCCESS, slot_id, mem),
            }
        }
    }

    fn set_output_ep_state<M: NvmeGuestMem>(
        &self,
        slot_id: u8,
        ep_id: u8,
        ep_state: u32,
        ring: Option<TrbRing>,
        mem: &mut M,
    ) {
        if ep_id == 0 || ep_id > 31 {
            return;
        }
        let Some(dc) = self.read_dc_base(slot_id, mem) else {
            return;
        };
        let off = dc.wrapping_add(u64::from(ep_id) * 32);
        let mut ctx = [0u8; 32];
        if !mem.read_gpa(off, &mut ctx) {
            return;
        }
        let dw0 = (u32::from_le_bytes(ctx[0..4].try_into().unwrap()) & !0x7) | (ep_state & 0x7);
        ctx[0..4].copy_from_slice(&dw0.to_le_bytes());
        if let Some(r) = ring {
            let deq = (r.ptr & !0xF) | u64::from(r.ccs);
            ctx[8..16].copy_from_slice(&deq.to_le_bytes());
        }
        let _ = mem.write_gpa(off, &ctx);
    }

    fn cmd_address_device<M: NvmeGuestMem>(
        &mut self,
        cmd_gpa: u64,
        trb: Trb,
        slot_id: u8,
        mem: &mut M,
    ) {
        if slot_id != 1 || !self.slot1.enabled {
            self.post_cmd_completion(cmd_gpa, CC_SLOT_NOT_ENABLED, slot_id, mem);
            return;
        }
        let Some(dc) = self.read_dc_base(1, mem) else {
            self.post_cmd_completion(cmd_gpa, CC_CONTEXT_STATE_ERROR, 1, mem);
            return;
        };
        let input_ctx = trb.param & !0xF;
        let bsr = (trb.control & TRB_BSR_OR_DC) != 0;

        let mut icc = [0u8; 32];
        let mut in_slot = [0u8; 32];
        let mut in_ep0 = [0u8; 32];
        if !mem.read_gpa(input_ctx, &mut icc)
            || !mem.read_gpa(input_ctx.wrapping_add(32), &mut in_slot)
            || !mem.read_gpa(input_ctx.wrapping_add(64), &mut in_ep0)
        {
            self.post_cmd_completion(cmd_gpa, CC_CONTEXT_STATE_ERROR, 1, mem);
            return;
        }
        let add_flags = u32::from_le_bytes(icc[4..8].try_into().unwrap());

        // Write Output Slot Context (Slot State = Default(1) if BSR else Addressed(2), Addr = 1).
        let mut dw3 = u32::from_le_bytes(in_slot[12..16].try_into().unwrap());
        let state_code = if bsr { 1u32 } else { 2u32 };
        let dev_addr = if bsr { 0u32 } else { 1u32 };
        dw3 = (dw3 & !(0x1F << 27) & !0xFF) | (state_code << 27) | dev_addr;
        in_slot[12..16].copy_from_slice(&dw3.to_le_bytes());
        let _ = mem.write_gpa(dc, &in_slot);

        // Record EP0 Transfer Ring & write Output EP0 Context (EP State = Running(1)).
        // On a second AddressDevice(BSR=0) after BSR=1, preserve live EP0 ring if AddFlags[1]==0.
        let ep0_deq = u64::from_le_bytes(in_ep0[8..16].try_into().unwrap());
        if (add_flags & (1 << 1)) != 0 && (ep0_deq & !0xF) != 0 {
            self.slot1.ep0 = TrbRing {
                ptr: ep0_deq & !0xF,
                ccs: (ep0_deq & 1) != 0,
            };
            let dw0 = (u32::from_le_bytes(in_ep0[0..4].try_into().unwrap()) & !0x7) | 1;
            in_ep0[0..4].copy_from_slice(&dw0.to_le_bytes());
            let _ = mem.write_gpa(dc.wrapping_add(32), &in_ep0);
        } else {
            self.set_output_ep_state(1, 1, 1, Some(self.slot1.ep0), mem);
        }

        self.slot1.addressed = !bsr;
        self.post_cmd_completion(cmd_gpa, CC_SUCCESS, 1, mem);
    }

    fn cmd_configure_endpoint<M: NvmeGuestMem>(
        &mut self,
        cmd_gpa: u64,
        trb: Trb,
        slot_id: u8,
        mem: &mut M,
    ) {
        if slot_id != 1 || !self.slot1.enabled {
            self.post_cmd_completion(cmd_gpa, CC_SLOT_NOT_ENABLED, slot_id, mem);
            return;
        }
        let Some(dc) = self.read_dc_base(1, mem) else {
            self.post_cmd_completion(cmd_gpa, CC_CONTEXT_STATE_ERROR, 1, mem);
            return;
        };
        let deconfigure = (trb.control & TRB_BSR_OR_DC) != 0;
        if deconfigure {
            self.slot1.configured = false;
            self.slot1.ep1_in_configured = false;
            self.slot1.ep1_in_running = false;
            self.clear_pending_reports();
            let mut out_slot = [0u8; 32];
            if mem.read_gpa(dc, &mut out_slot) {
                let mut dw3 = u32::from_le_bytes(out_slot[12..16].try_into().unwrap());
                dw3 = (dw3 & !(0x1F << 27)) | (2 << 27); // Addressed
                out_slot[12..16].copy_from_slice(&dw3.to_le_bytes());
                let _ = mem.write_gpa(dc, &out_slot);
            }
            self.set_output_ep_state(1, 3, 0, None, mem);
            self.post_cmd_completion(cmd_gpa, CC_SUCCESS, 1, mem);
            return;
        }

        let input_ctx = trb.param & !0xF;
        let mut icc = [0u8; 32];
        let mut in_slot = [0u8; 32];
        if !mem.read_gpa(input_ctx, &mut icc)
            || !mem.read_gpa(input_ctx.wrapping_add(32), &mut in_slot)
        {
            self.post_cmd_completion(cmd_gpa, CC_CONTEXT_STATE_ERROR, 1, mem);
            return;
        }
        let drop_flags = u32::from_le_bytes(icc[0..4].try_into().unwrap());
        let add_flags = u32::from_le_bytes(icc[4..8].try_into().unwrap());

        // Update Output Slot Context -> Configured (3), preserving USB Device Address = 1.
        let mut dw3 = u32::from_le_bytes(in_slot[12..16].try_into().unwrap());
        dw3 = (dw3 & !(0x1F << 27) & !0xFF) | (3 << 27) | 1;
        in_slot[12..16].copy_from_slice(&dw3.to_le_bytes());
        let _ = mem.write_gpa(dc, &in_slot);

        // DCI 3 = EP1 IN (offset (3 + 1) * 32 = 128 in Input Context, 3 * 32 = 96 in Output Context).
        if (drop_flags & (1 << 3)) != 0 && (add_flags & (1 << 3)) == 0 {
            self.slot1.ep1_in_configured = false;
            self.slot1.ep1_in_running = false;
            self.clear_pending_reports();
            self.set_output_ep_state(1, 3, 0, None, mem);
        }
        if (add_flags & (1 << 3)) != 0 {
            let mut in_ep1 = [0u8; 32];
            if mem.read_gpa(input_ctx.wrapping_add(128), &mut in_ep1) {
                let deq = u64::from_le_bytes(in_ep1[8..16].try_into().unwrap());
                self.slot1.ep1_in = TrbRing {
                    ptr: deq & !0xF,
                    ccs: (deq & 1) != 0,
                };
                self.slot1.ep1_in_configured = true;
                self.slot1.ep1_in_running = true;
                self.clear_pending_reports();
                let dw0 = (u32::from_le_bytes(in_ep1[0..4].try_into().unwrap()) & !0x7) | 1;
                in_ep1[0..4].copy_from_slice(&dw0.to_le_bytes());
                let _ = mem.write_gpa(dc.wrapping_add(96), &in_ep1);
            }
        }
        self.slot1.configured = true;
        self.post_cmd_completion(cmd_gpa, CC_SUCCESS, 1, mem);
    }

    fn cmd_evaluate_context<M: NvmeGuestMem>(
        &mut self,
        cmd_gpa: u64,
        trb: Trb,
        slot_id: u8,
        mem: &mut M,
    ) {
        if slot_id != 1 || !self.slot1.enabled {
            self.post_cmd_completion(cmd_gpa, CC_SLOT_NOT_ENABLED, slot_id, mem);
            return;
        }
        let Some(dc) = self.read_dc_base(1, mem) else {
            self.post_cmd_completion(cmd_gpa, CC_CONTEXT_STATE_ERROR, 1, mem);
            return;
        };
        let input_ctx = trb.param & !0xF;
        let mut icc = [0u8; 32];
        if mem.read_gpa(input_ctx, &mut icc) {
            let add_flags = u32::from_le_bytes(icc[4..8].try_into().unwrap());
            if (add_flags & (1 << 0)) != 0 {
                let mut in_slot = [0u8; 32];
                let mut out_slot = [0u8; 32];
                if mem.read_gpa(input_ctx.wrapping_add(32), &mut in_slot)
                    && mem.read_gpa(dc, &mut out_slot)
                {
                    // Copy Max Exit Latency (dw1[15:0]) & Interrupter Target (dw2[31:22]).
                    out_slot[4..6].copy_from_slice(&in_slot[4..6]);
                    let in_dw2 = u32::from_le_bytes(in_slot[8..12].try_into().unwrap());
                    let out_dw2 = u32::from_le_bytes(out_slot[8..12].try_into().unwrap());
                    let merged = (out_dw2 & !(0x3FF << 22)) | (in_dw2 & (0x3FF << 22));
                    out_slot[8..12].copy_from_slice(&merged.to_le_bytes());
                    let _ = mem.write_gpa(dc, &out_slot);
                }
            }
            if (add_flags & (1 << 1)) != 0 {
                let mut in_ep0 = [0u8; 32];
                let mut out_ep0 = [0u8; 32];
                if mem.read_gpa(input_ctx.wrapping_add(64), &mut in_ep0)
                    && mem.read_gpa(dc.wrapping_add(32), &mut out_ep0)
                {
                    // Copy Max Packet Size (dw1[31:16]).
                    out_ep0[6..8].copy_from_slice(&in_ep0[6..8]);
                    let _ = mem.write_gpa(dc.wrapping_add(32), &out_ep0);
                }
            }
        }
        self.post_cmd_completion(cmd_gpa, CC_SUCCESS, 1, mem);
    }

    fn process_ep0<M: NvmeGuestMem>(&mut self, mem: &mut M) {
        let mut active_setup: Option<[u8; 8]> = None;
        let mut stalled = false;
        let mut last_short = false;
        let mut last_transferred: u32 = 0;

        for _ in 0..MAX_TRBS_PER_RING_STEP {
            let Some((gpa, trb)) = self.slot1.ep0.pop(mem) else {
                break;
            };
            match trb.kind() {
                TRB_NOOP => {
                    if (trb.control & TRB_IOC) != 0 {
                        self.post_transfer_event(gpa, CC_SUCCESS, 0, 1, 1, mem);
                    }
                }
                TRB_SETUP_STAGE => {
                    self.set_output_ep_state(1, 1, 1, None, mem); // Running
                    active_setup = Some(trb.param.to_le_bytes());
                    stalled = false;
                    last_short = false;
                    last_transferred = 0;
                    self.total_ep0_transfers = self.total_ep0_transfers.saturating_add(1);
                    if (trb.control & TRB_IOC) != 0 {
                        self.post_transfer_event(gpa, CC_SUCCESS, 0, 1, 1, mem);
                    }
                }
                TRB_DATA_STAGE => {
                    let Some(setup) = active_setup else {
                        continue;
                    };
                    let dir_in = (trb.control & (1 << 16)) != 0;
                    let trb_len = trb.status & 0x1FFFF;
                    if dir_in {
                        if let Some(payload) = self.handle_control_in(setup) {
                            let bytes = payload.as_slice();
                            let take = bytes.len().min(trb_len as usize);
                            if take > 0 && (trb.control & TRB_IDT) == 0 {
                                let _ = mem.write_gpa(trb.param, &bytes[..take]);
                            }
                            let residual = trb_len.saturating_sub(take as u32);
                            last_transferred = take as u32;
                            last_short = residual != 0;
                            let cc = if last_short {
                                CC_SHORT_PACKET
                            } else {
                                CC_SUCCESS
                            };
                            if (trb.control & TRB_IOC) != 0
                                || (last_short && (trb.control & TRB_ISP) != 0)
                            {
                                self.post_transfer_event(gpa, cc, residual, 1, 1, mem);
                            }
                        } else {
                            stalled = true;
                            self.set_output_ep_state(1, 1, 2, Some(self.slot1.ep0), mem); // Halted
                            self.post_transfer_event(gpa, CC_STALL_ERROR, trb_len, 1, 1, mem);
                        }
                    } else {
                        // Control OUT data stage (e.g. SET_REPORT) — accept cleanly.
                        let _ = self.handle_control_out(setup);
                        last_transferred = trb_len;
                        last_short = false;
                        if (trb.control & TRB_IOC) != 0 {
                            self.post_transfer_event(gpa, CC_SUCCESS, 0, 1, 1, mem);
                        }
                    }
                }
                TRB_STATUS_STAGE => {
                    if let Some(setup) = active_setup.take() {
                        if !stalled {
                            let w_len = u16::from_le_bytes([setup[6], setup[7]]);
                            if w_len == 0 && !self.handle_control_out(setup) {
                                stalled = true;
                                self.set_output_ep_state(1, 1, 2, Some(self.slot1.ep0), mem);
                                self.post_transfer_event(gpa, CC_STALL_ERROR, 0, 1, 1, mem);
                            } else {
                                last_short = false;
                                if (trb.control & TRB_IOC) != 0 {
                                    self.post_transfer_event(gpa, CC_SUCCESS, 0, 1, 1, mem);
                                }
                            }
                        }
                    } else if (trb.control & TRB_IOC) != 0 {
                        self.post_transfer_event(gpa, CC_SUCCESS, 0, 1, 1, mem);
                    }
                }
                TRB_EVENT_DATA if !stalled && (trb.control & TRB_IOC) != 0 => {
                    let cc = if last_short {
                        CC_SHORT_PACKET
                    } else {
                        CC_SUCCESS
                    };
                    self.post_event(
                        Trb {
                            param: trb.param,
                            status: (cc << 24) | (last_transferred & 0x00FF_FFFF),
                            control: (1u32 << 24)
                                | (1u32 << 16)
                                | (1u32 << 2) // Event Data (ED=1)
                                | (TRB_TRANSFER_EVENT << 10),
                        },
                        mem,
                    );
                }
                _ => {}
            }
        }
    }

    fn handle_control_in(&self, setup: [u8; 8]) -> Option<ControlInData> {
        let bm_req = setup[0];
        let b_req = setup[1];
        let w_val = u16::from_le_bytes([setup[2], setup[3]]);
        let _w_idx = u16::from_le_bytes([setup[4], setup[5]]);
        let w_len = usize::from(u16::from_le_bytes([setup[6], setup[7]]));

        let mut data = match (bm_req, b_req) {
            // Standard GET_STATUS (Device / Interface / Endpoint)
            (0x80..=0x82, 0x00) => ControlInData::from_slice(&[0x00, 0x00]),
            // Standard GET_DESCRIPTOR (Device or Interface/HID)
            (0x80 | 0x81, 0x06) => {
                let desc_type = (w_val >> 8) as u8;
                let desc_idx = (w_val & 0xFF) as u8;
                match desc_type {
                    0x01 => ControlInData::from_slice(&TABLET_DEVICE_DESC),
                    0x02 => ControlInData::from_slice(&TABLET_CONFIG_DESC),
                    0x03 => match desc_idx {
                        0 => ControlInData::from_slice(&[4, 0x03, 0x09, 0x04]), // English (US)
                        1 => ControlInData::from_usb_string("CranOS"),
                        2 => ControlInData::from_usb_string("CranOS USB HID Tablet"),
                        3 => ControlInData::from_usb_string("0001"),
                        _ => return None,
                    },
                    0x21 => ControlInData::from_slice(&TABLET_HID_DESC),
                    0x22 => ControlInData::from_slice(&TABLET_HID_REPORT_DESC),
                    _ => return None, // STALL BOS (0x0F), Device Qualifier (0x06), etc.
                }
            }
            // Standard GET_CONFIGURATION
            (0x80, 0x08) => ControlInData::from_slice(&[self.slot1.usb_config_val]),
            // Standard GET_INTERFACE
            (0x81, 0x0A) => ControlInData::from_slice(&[0x00]),
            // HID Class GET_REPORT
            (0xA1, 0x01) => ControlInData::from_slice(&self.current_hid_report()),
            // HID Class GET_PROTOCOL
            (0xA1, 0x03) => ControlInData::from_slice(&[0x01]), // Report Protocol
            _ => return None,
        };
        data.truncate(w_len);
        Some(data)
    }

    fn handle_control_out(&mut self, setup: [u8; 8]) -> bool {
        let bm_req = setup[0];
        let b_req = setup[1];
        let w_val = u16::from_le_bytes([setup[2], setup[3]]);
        match (bm_req, b_req) {
            // Standard CLEAR_FEATURE / SET_FEATURE / SET_ADDRESS / SET_CONFIGURATION / SET_INTERFACE
            (0x00..=0x02, 0x01 | 0x03 | 0x05 | 0x0B) => true,
            (0x00, 0x09) => {
                self.slot1.usb_config_val = (w_val & 0xFF) as u8;
                true
            }
            // HID Class SET_REPORT / SET_IDLE / SET_PROTOCOL
            (0x21, 0x09..=0x0B) => true,
            _ => false,
        }
    }

    fn drain_ep1_in<M: NvmeGuestMem>(&mut self, mem: &mut M) {
        for _ in 0..MAX_TRBS_PER_RING_STEP {
            // Peek without consuming if no pointer report is pending yet!
            let Some(peek) = self.slot1.ep1_in.read_trb(mem) else {
                break;
            };
            if peek.cycle() != self.slot1.ep1_in.ccs {
                break;
            }
            if peek.kind() == TRB_LINK {
                self.slot1.ep1_in.ptr = peek.param & !0xF;
                if (peek.control & TRB_TC) != 0 {
                    self.slot1.ep1_in.ccs = !self.slot1.ep1_in.ccs;
                }
                continue;
            }
            if peek.kind() == TRB_NOOP {
                let gpa = self.slot1.ep1_in.ptr;
                self.slot1.ep1_in.ptr = gpa.wrapping_add(16);
                if (peek.control & TRB_IOC) != 0 {
                    self.post_transfer_event(gpa, CC_SUCCESS, 0, 1, 3, mem);
                }
                continue;
            }
            if peek.kind() == TRB_NORMAL {
                if !self.has_pending_report() {
                    break;
                }
                let gpa = self.slot1.ep1_in.ptr;
                self.slot1.ep1_in.ptr = gpa.wrapping_add(16);
                let report = self.next_hid_report();
                let trb_len = peek.status & 0x1FFFF;
                let take = report.len().min(trb_len as usize);
                if take > 0 {
                    let _ = mem.write_gpa(peek.param, &report[..take]);
                }
                self.total_reports = self.total_reports.saturating_add(1);
                let residual = trb_len.saturating_sub(take as u32);
                let short = residual != 0;
                let cc = if short { CC_SHORT_PACKET } else { CC_SUCCESS };
                if (peek.control & TRB_IOC) != 0 || (short && (peek.control & TRB_ISP) != 0) {
                    self.post_transfer_event(gpa, cc, residual, 1, 3, mem);
                }
                continue;
            }
            if peek.kind() == TRB_EVENT_DATA {
                let gpa = self.slot1.ep1_in.ptr;
                self.slot1.ep1_in.ptr = gpa.wrapping_add(16);
                if (peek.control & TRB_IOC) != 0 {
                    self.post_event(
                        Trb {
                            param: peek.param,
                            status: (CC_SUCCESS << 24) | 6,
                            control: (1u32 << 24)
                                | (3u32 << 16)
                                | (1u32 << 2)
                                | (TRB_TRANSFER_EVENT << 10),
                        },
                        mem,
                    );
                }
                continue;
            }
            break;
        }
    }

    /// Serializes xHCI controller registers, command/event/endpoint rings, and slot state.
    /// Transient held mouse buttons and queued clicks are cleared so clones resume cleanly.
    pub fn encode_snapshot(&self) -> Vec<u8> {
        let mut w = BinWriter::with_capacity(256);
        w.put_u32(self.usbcmd);
        w.put_u32(self.usbsts);
        w.put_u32(self.dnctrl);
        w.put_u32(self.crcr_lo_pending);
        w.put_u64(self.cmd_ring.ptr);
        w.put_bool(self.cmd_ring.ccs);
        w.put_u64(self.dcbaap);
        w.put_u32(self.config);
        for &p in &self.portsc {
            w.put_u32(p);
        }
        w.put_u32(self.iman);
        w.put_u32(self.imod);
        w.put_u32(self.erstsz);
        w.put_u64(self.erstba);
        w.put_u64(self.erdp);
        w.put_u32(self.erst.len() as u32);
        for seg in self.erst.as_slice() {
            w.put_u64(seg.base);
            w.put_u32(seg.size);
        }
        w.put_u32(self.er_seg as u32);
        w.put_u32(self.er_idx);
        w.put_bool(self.er_pcs);
        w.put_bool(self.slot1.enabled);
        w.put_bool(self.slot1.addressed);
        w.put_bool(self.slot1.configured);
        w.put_u64(self.slot1.ep0.ptr);
        w.put_bool(self.slot1.ep0.ccs);
        w.put_u64(self.slot1.ep1_in.ptr);
        w.put_bool(self.slot1.ep1_in.ccs);
        w.put_bool(self.slot1.ep1_in_configured);
        w.put_bool(self.slot1.ep1_in_running);
        w.put_u8(self.slot1.usb_config_val);
        w.put_u16(self.abs_x);
        w.put_u16(self.abs_y);
        w.put_bool(self.position_sent);
        w.put_u64(self.interrupting_events);
        w.put_u64(self.total_reports);
        w.put_u64(self.total_commands);
        w.put_u64(self.total_ep0_transfers);
        w.put_u32(self.port_reset_count);
        w.into_vec()
    }

    /// Restores a [`VirtualXhci`] controller from bytes produced by [`Self::encode_snapshot`].
    pub fn decode_snapshot(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinReader::new(bytes);
        let usbcmd = r.take_u32()?;
        let usbsts = r.take_u32()?;
        let dnctrl = r.take_u32()?;
        let crcr_lo_pending = r.take_u32()?;
        let cmd_ring = TrbRing {
            ptr: r.take_u64()?,
            ccs: r.take_bool()?,
        };
        let dcbaap = r.take_u64()?;
        let config = r.take_u32()?;
        let mut portsc = [0u32; MAX_PORTS as usize];
        for p in &mut portsc {
            *p = r.take_u32()?;
        }
        let iman = r.take_u32()?;
        let imod = r.take_u32()?;
        let erstsz = r.take_u32()?;
        let erstba = r.take_u64()?;
        let erdp = r.take_u64()?;
        let erst_len = r.take_u32()? as usize;
        if erst_len > 64 {
            return Err("invalid xHCI ERST count in snapshot");
        }
        let mut erst = ErstTable::default();
        for _ in 0..erst_len {
            erst.push(ErstSegment {
                base: r.take_u64()?,
                size: r.take_u32()?,
            });
        }
        let er_seg = r.take_u32()? as usize;
        if (erst.is_empty() && er_seg != 0) || (!erst.is_empty() && er_seg >= erst.len()) {
            return Err("invalid xHCI er_seg index in snapshot");
        }
        let er_idx = r.take_u32()?;
        let er_pcs = r.take_bool()?;
        let slot1 = SlotState {
            enabled: r.take_bool()?,
            addressed: r.take_bool()?,
            configured: r.take_bool()?,
            ep0: TrbRing {
                ptr: r.take_u64()?,
                ccs: r.take_bool()?,
            },
            ep1_in: TrbRing {
                ptr: r.take_u64()?,
                ccs: r.take_bool()?,
            },
            ep1_in_configured: r.take_bool()?,
            ep1_in_running: r.take_bool()?,
            usb_config_val: r.take_u8()?,
        };
        let abs_x = r.take_u16()?;
        let abs_y = r.take_u16()?;
        let position_sent = r.take_bool()?;
        let interrupting_events = r.take_u64()?;
        let total_reports = r.take_u64()?;
        let total_commands = r.take_u64()?;
        let total_ep0_transfers = r.take_u64()?;
        let port_reset_count = r.take_u32()?;
        r.finish()?;
        Ok(Self {
            usbcmd,
            usbsts,
            dnctrl,
            crcr_lo_pending,
            cmd_ring,
            dcbaap,
            config,
            portsc,
            iman,
            imod,
            erstsz,
            erstba,
            erdp,
            erst,
            er_seg,
            er_idx,
            er_pcs,
            slot1,
            abs_x,
            abs_y,
            wire_x: abs_x,
            wire_y: abs_y,
            buttons: 0,
            wire_buttons: 0,
            pending_buttons: ButtonEdgeRing::default(),
            pending_wheel: 0,
            motion_dirty: false,
            position_sent,
            interrupting_events,
            total_reports,
            total_commands,
            total_ep0_transfers,
            port_reset_count,
        })
    }
}

impl Default for VirtualXhci {
    fn default() -> Self {
        Self::new()
    }
}
