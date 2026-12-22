use cranos_runtime::virtual_nvme::NvmeGuestMem;
use cranos_runtime::virtual_pci::VirtualPciBus;
use cranos_runtime::virtual_xhci::VirtualXhci;
use cranos_runtime::win_platform::{
    Ps2Controller, WinPointerRouter, map_guest_to_hid_abs, map_viewport_to_guest,
};

// xHCI register offsets
const REG_CAPLENGTH: u64 = 0x0000;
const REG_HCSPARAMS1: u64 = 0x0004;
const REG_HCSPARAMS2: u64 = 0x0008;
const REG_HCCPARAMS1: u64 = 0x0010;
const REG_DBOFF: u64 = 0x0014;
const REG_RTSOFF: u64 = 0x0018;
const REG_USBCMD: u64 = 0x0040;
const REG_USBSTS: u64 = 0x0044;
const REG_CRCR_LO: u64 = 0x0058;
const REG_DCBAAP_LO: u64 = 0x0070;
const REG_CONFIG: u64 = 0x0078;
const REG_PORT1_SC: u64 = 0x0440;
const REG_PORT2_SC: u64 = 0x0450;
const REG_IMAN0: u64 = 0x1020;
const REG_ERSTSZ0: u64 = 0x1028;
const REG_ERSTBA0_LO: u64 = 0x1030;
const REG_ERDP0_LO: u64 = 0x1038;
const REG_ERDP0_HI: u64 = 0x103C;
const REG_DB0: u64 = 0x2000;
const REG_DB1: u64 = 0x2004;

// TRB types & completion codes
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
const TRB_SET_TR_DEQUEUE: u32 = 16;
const TRB_RESET_DEVICE: u32 = 17;
const TRB_NOOP_CMD: u32 = 23;
const TRB_TRANSFER_EVENT: u32 = 32;
const TRB_COMMAND_COMPLETION: u32 = 33;
const TRB_PORT_STATUS_CHANGE: u32 = 34;

const CC_SUCCESS: u32 = 1;
const CC_STALL_ERROR: u32 = 6;
const CC_NO_SLOTS_ERROR: u32 = 9;
const CC_SHORT_PACKET: u32 = 13;

struct GuestRam {
    base: u64,
    bytes: Vec<u8>,
}

impl GuestRam {
    fn with_base(base: u64, size: usize) -> Self {
        Self {
            base,
            bytes: vec![0u8; size],
        }
    }

    fn write_u32(&mut self, gpa: u64, val: u32) {
        assert!(self.write_gpa(gpa, &val.to_le_bytes()));
    }

    fn write_u64(&mut self, gpa: u64, val: u64) {
        assert!(self.write_gpa(gpa, &val.to_le_bytes()));
    }

    fn read_u32(&self, gpa: u64) -> u32 {
        let mut b = [0u8; 4];
        assert!(self.read_gpa(gpa, &mut b));
        u32::from_le_bytes(b)
    }

    fn read_u64(&self, gpa: u64) -> u64 {
        let mut b = [0u8; 8];
        assert!(self.read_gpa(gpa, &mut b));
        u64::from_le_bytes(b)
    }

    fn write_trb(&mut self, gpa: u64, param: u64, status: u32, control: u32) {
        self.write_u64(gpa, param);
        self.write_u32(gpa + 8, status);
        self.write_u32(gpa + 12, control);
    }

    fn read_trb(&self, gpa: u64) -> (u64, u32, u32) {
        (
            self.read_u64(gpa),
            self.read_u32(gpa + 8),
            self.read_u32(gpa + 12),
        )
    }
}

impl NvmeGuestMem for GuestRam {
    fn read_gpa(&self, gpa: u64, dst: &mut [u8]) -> bool {
        let Some(rel) = gpa.checked_sub(self.base) else {
            return false;
        };
        let s = rel as usize;
        if s.checked_add(dst.len()).is_none_or(|e| e > self.bytes.len()) {
            return false;
        }
        dst.copy_from_slice(&self.bytes[s..s + dst.len()]);
        true
    }

    fn write_gpa(&mut self, gpa: u64, src: &[u8]) -> bool {
        let Some(rel) = gpa.checked_sub(self.base) else {
            return false;
        };
        let s = rel as usize;
        if s.checked_add(src.len()).is_none_or(|e| e > self.bytes.len()) {
            return false;
        }
        self.bytes[s..s + src.len()].copy_from_slice(src);
        true
    }
}

struct TestRig {
    xhci: VirtualXhci,
    pci: VirtualPciBus,
    mem: GuestRam,
    base: u64,
    cmd_ring: u64,
    cmd_idx: u64,
    cmd_pcs: bool,
    ep0_ring: u64,
    ep0_idx: u64,
    ep0_pcs: bool,
    ep1_ring: u64,
    ep1_idx: u64,
    ep1_pcs: bool,
    er_segs: Vec<(u64, u32)>,
    er_seg_idx: usize,
    er_trb_idx: u32,
    er_ccs: bool,
}

impl TestRig {
    fn new_with_base(base: u64, two_er_segments: bool) -> Self {
        let mut rig = Self {
            xhci: VirtualXhci::new(),
            pci: VirtualPciBus::new(),
            mem: GuestRam::with_base(base, 256 << 10),
            base,
            cmd_ring: base + 0x1000,
            cmd_idx: 0,
            cmd_pcs: true,
            ep0_ring: base + 0x5000,
            ep0_idx: 0,
            ep0_pcs: true,
            ep1_ring: base + 0x6000,
            ep1_idx: 0,
            ep1_pcs: true,
            er_segs: if two_er_segments {
                vec![(base + 0x2000, 4), (base + 0x2400, 4)]
            } else {
                vec![(base + 0x2000, 32)]
            },
            er_seg_idx: 0,
            er_trb_idx: 0,
            er_ccs: true,
        };
        // Enable single-vector MSI on 00:04.0 (vector 0x72, unmasked, APIC 0).
        let ecam4 = 4u64 << 15;
        rig.pci.write_ecam(ecam4 | 0x44, 4, 0xFEE0_0000);
        rig.pci.write_ecam(ecam4 | 0x48, 4, 0);
        rig.pci.write_ecam(ecam4 | 0x4C, 2, 0x0072);
        rig.pci.write_ecam(ecam4 | 0x50, 4, 0);
        rig.pci.write_ecam(ecam4 | 0x42, 2, 1);
        rig
    }

    fn r32(&self, off: u64) -> u32 {
        self.xhci.read32(off, 0)
    }

    fn r64(&self, off: u64) -> u64 {
        u64::from(self.xhci.read32(off, 0)) | (u64::from(self.xhci.read32(off + 4, 0)) << 32)
    }

    fn init_controller(&mut self) {
        let dcbaa = self.base + 0x0400;
        let erst = self.base + 0x0800;
        let out_dc = self.base + 0x3000;

        // HCRST
        self.xhci.write32(REG_USBCMD, 1 << 1, &mut self.mem);
        assert_eq!(self.r32(REG_USBCMD) & (1 << 1), 0);
        assert_eq!(self.r32(REG_USBSTS) & 1, 1); // HCH=1

        // DCBAA[1] -> Output Device Context
        self.mem.write_u64(dcbaa + 8, out_dc);
        self.xhci.write32(REG_CONFIG, 1, &mut self.mem);
        self.xhci.write64(REG_DCBAAP_LO, dcbaa, &mut self.mem);
        self.xhci
            .write64(REG_CRCR_LO, self.cmd_ring | 1, &mut self.mem);

        // Program ERST segments
        for (i, &(seg_base, seg_size)) in self.er_segs.iter().enumerate() {
            let entry = erst + (i as u64) * 16;
            self.mem.write_u64(entry, seg_base);
            self.mem.write_u32(entry + 8, seg_size);
            self.mem.write_u32(entry + 12, 0);
        }
        self.xhci
            .write32(REG_ERSTSZ0, self.er_segs.len() as u32, &mut self.mem);
        self.xhci.write64(REG_ERDP0_LO, self.er_segs[0].0, &mut self.mem);
        self.xhci.write64(REG_ERSTBA0_LO, erst, &mut self.mem);

        // Enable Interrupter 0 and Run controller (RS | INTE).
        self.xhci.write32(REG_IMAN0, 0x02, &mut self.mem);
        let u = self
            .pci
            .xhci_mmio_write32(&mut self.xhci, REG_USBCMD, 0x05, &mut self.mem);
        // Port 1 has CSC=1 on reset so starting RS | INTE emits a Port Status Change Event!
        assert_eq!(u.msi.map(|m| m.vector), Some(0x72));
    }

    fn current_er_gpa(&self) -> u64 {
        let (seg_base, _) = self.er_segs[self.er_seg_idx];
        seg_base + u64::from(self.er_trb_idx) * 16
    }

    fn pop_event(&mut self) -> Option<(u64, u32, u32)> {
        let gpa = self.current_er_gpa();
        let (param, status, ctrl) = self.mem.read_trb(gpa);
        if ((ctrl & 1) != 0) != self.er_ccs {
            return None;
        }
        let (_, seg_size) = self.er_segs[self.er_seg_idx];
        self.er_trb_idx += 1;
        if self.er_trb_idx >= seg_size {
            self.er_trb_idx = 0;
            self.er_seg_idx += 1;
            if self.er_seg_idx >= self.er_segs.len() {
                self.er_seg_idx = 0;
                self.er_ccs = !self.er_ccs;
            }
        }
        Some((param, status, ctrl))
    }

    fn ack_events_64(&mut self) -> Option<u8> {
        // Clear IMAN.IP (W1C bit 0) while preserving IE (bit 1), then write ERDP with EHB=1.
        self.xhci.write32(REG_IMAN0, 0x03, &mut self.mem);
        let erdp_val = (self.current_er_gpa() & !0xF) | (1 << 3);
        self.pci
            .xhci_mmio_write64(&mut self.xhci, REG_ERDP0_LO, erdp_val, &mut self.mem)
            .msi
            .map(|m| m.vector)
    }

    fn enqueue_cmd(&mut self, param: u64, status: u32, trb_type: u32, extra_ctrl: u32) -> u64 {
        let gpa = self.cmd_ring + self.cmd_idx * 16;
        let ctrl = (trb_type << 10) | extra_ctrl | u32::from(self.cmd_pcs);
        self.mem.write_trb(gpa, param, status, ctrl);
        self.cmd_idx += 1;
        gpa
    }

    fn ring_cmd_db(&mut self) -> Option<u8> {
        self.pci
            .xhci_mmio_write32(&mut self.xhci, REG_DB0, 0, &mut self.mem)
            .msi
            .map(|m| m.vector)
    }

    fn enqueue_ep0(&mut self, param: u64, status: u32, trb_type: u32, extra_ctrl: u32) -> u64 {
        let gpa = self.ep0_ring + self.ep0_idx * 16;
        let ctrl = (trb_type << 10) | extra_ctrl | u32::from(self.ep0_pcs);
        self.mem.write_trb(gpa, param, status, ctrl);
        self.ep0_idx += 1;
        gpa
    }

    fn control_in(&mut self, setup: [u8; 8], data_gpa: u64, len: u32) -> (u32, u32) {
        let setup_u64 = u64::from_le_bytes(setup);
        // Setup Stage (IDT=1, TRT=3 IN Data Stage)
        self.enqueue_ep0(setup_u64, 8, TRB_SETUP_STAGE, (1 << 6) | (3 << 16));
        if len > 0 {
            // Data Stage (DIR=IN bit 16, ISP=1 bit 2 for xHCI short-packet reporting)
            self.enqueue_ep0(data_gpa, len, TRB_DATA_STAGE, (1 << 16) | (1 << 2));
            // Status Stage (DIR=OUT bit 16 = 0, IOC=1)
            self.enqueue_ep0(0, 0, TRB_STATUS_STAGE, 1 << 5);
        } else {
            // Status Stage (DIR=IN bit 16 = 1, IOC=1)
            self.enqueue_ep0(0, 0, TRB_STATUS_STAGE, (1 << 16) | (1 << 5));
        }
        let _ = self
            .pci
            .xhci_mmio_write32(&mut self.xhci, REG_DB1, 1, &mut self.mem);
        let (_, status, ctrl) = self.pop_event().expect("missing EP0 transfer event");
        assert_eq!((ctrl >> 10) & 0x3F, TRB_TRANSFER_EVENT);
        assert_eq!((ctrl >> 16) & 0x1F, 1); // DCI 1 = EP0
        let cc = status >> 24;
        let rem = status & 0x00FF_FFFF;
        // On a short packet with ISP=1, xHCI emits Data Stage SHORT_PACKET followed by Status Stage SUCCESS.
        if cc == CC_SHORT_PACKET {
            let (_, st2, _) = self.pop_event().expect("Status Stage event after short Data Stage");
            assert_eq!(st2 >> 24, CC_SUCCESS);
        }
        let _ = self.ack_events_64();
        (cc, rem)
    }

    fn enqueue_ep1_normal(&mut self, buf_gpa: u64, len: u32, ioc: bool) -> u64 {
        let gpa = self.ep1_ring + self.ep1_idx * 16;
        let ctrl = (TRB_NORMAL << 10) | if ioc { 1 << 5 } else { 0 } | u32::from(self.ep1_pcs);
        self.mem.write_trb(gpa, buf_gpa, len, ctrl);
        self.ep1_idx += 1;
        gpa
    }

    fn bring_up_tablet(&mut self) {
        self.init_controller();
        // Consume initial Port 1 CSC event.
        let (p, s, c) = self.pop_event().expect("initial Port 1 PSC event");
        assert_eq!((c >> 10) & 0x3F, TRB_PORT_STATUS_CHANGE);
        assert_eq!((p >> 24) & 0xFF, 1);
        assert_eq!(s >> 24, CC_SUCCESS);
        assert_eq!(self.ack_events_64(), None);

        // Reset Port 1 (PR=1, clear CSC W1C).
        let _ = self.pci.xhci_mmio_write32(
            &mut self.xhci,
            REG_PORT1_SC,
            (1 << 9) | (1 << 4) | (1 << 17),
            &mut self.mem,
        );
        let psc = self.r32(REG_PORT1_SC);
        assert_ne!(psc & (1 << 1), 0, "Port 1 must be enabled (PED=1) after reset");
        assert_ne!(psc & (1 << 21), 0, "Port 1 PRC must latch");
        assert_eq!((psc >> 5) & 0xF, 0, "Port 1 must enter U0");
        let (_, _, c_rst) = self.pop_event().expect("Port 1 reset PSC event");
        assert_eq!((c_rst >> 10) & 0x3F, TRB_PORT_STATUS_CHANGE);
        assert_eq!(self.ack_events_64(), None);

        // ENABLE_SLOT -> Slot 1
        self.enqueue_cmd(0, 0, TRB_ENABLE_SLOT, 0);
        let _ = self.ring_cmd_db();
        let (_, st, ctrl) = self.pop_event().expect("ENABLE_SLOT event");
        assert_eq!((ctrl >> 10) & 0x3F, TRB_COMMAND_COMPLETION);
        assert_eq!(st >> 24, CC_SUCCESS);
        assert_eq!((ctrl >> 24) & 0xFF, 1);
        assert_eq!(self.ack_events_64(), None);

        // ADDRESS_DEVICE (BSR=0) with Slot + EP0 ring
        let in_ctx = self.base + 0x4000;
        self.mem.write_u32(in_ctx, 0); // Drop = 0
        self.mem.write_u32(in_ctx + 4, 0x03); // Add Slot + EP0
        self.mem.write_u32(in_ctx + 32, (1 << 27) | (1 << 20)); // ContextEntries=1, FS
        self.mem.write_u32(in_ctx + 36, 1 << 16); // RootHubPort=1
        self.mem.write_u32(in_ctx + 68, (64 << 16) | (4 << 3)); // EP0 Control, MPS=64
        self.mem.write_u64(in_ctx + 72, self.ep0_ring | 1);
        self.enqueue_cmd(in_ctx, 0, TRB_ADDRESS_DEVICE, 1 << 24);
        let _ = self.ring_cmd_db();
        let (_, st, _) = self.pop_event().expect("ADDRESS_DEVICE event");
        assert_eq!(st >> 24, CC_SUCCESS);
        assert_eq!(self.ack_events_64(), None);

        // SET_CONFIGURATION(1)
        let (cc, _) = self.control_in([0x00, 0x09, 1, 0, 0, 0, 0, 0], 0, 0);
        assert_eq!(cc, CC_SUCCESS);

        // CONFIGURE_ENDPOINT adding EP1 IN (DCI 3)
        let cfg_ctx = self.base + 0x4400;
        self.mem.write_u32(cfg_ctx, 0); // Drop = 0
        self.mem.write_u32(cfg_ctx + 4, (1 << 0) | (1 << 3)); // Add Slot + EP1 IN (DCI 3)
        self.mem.write_u32(cfg_ctx + 32, (3 << 27) | (1 << 20)); // ContextEntries=3
        self.mem.write_u32(cfg_ctx + 36, 1 << 16); // RootHubPort=1
        // EP1 IN sits at offset (3 + 1) * 32 = 128 in Input Context
        self.mem.write_u32(cfg_ctx + 128 + 4, (8 << 16) | (7 << 3)); // Interrupt IN, MPS=8
        self.mem.write_u64(cfg_ctx + 128 + 8, self.ep1_ring | 1);
        self.enqueue_cmd(cfg_ctx, 0, TRB_CONFIGURE_ENDPOINT, 1 << 24);
        let _ = self.ring_cmd_db();
        let (_, st, _) = self.pop_event().expect("CONFIGURE_ENDPOINT event");
        assert_eq!(st >> 24, CC_SUCCESS);
        assert_eq!(self.ack_events_64(), None);
        assert!(self.xhci.tablet_active());
    }
}

#[test]
fn xhci_full_windows_two_phase_enumeration_multi_segment_erst_and_descriptors() {
    // Use 2-segment ERST (4 TRBs per segment) to force multi-segment wrap & cycle flip!
    let mut rig = TestRig::new_with_base(0, true);

    // 1. Capability registers & USB 2.0 / USB 3.0 Supported Protocol Extended Capabilities.
    let cap_ver = rig.r32(REG_CAPLENGTH);
    assert_eq!(cap_ver & 0xFF, 0x40);
    assert_eq!(cap_ver >> 16, 0x0100);
    let hcs1 = rig.r32(REG_HCSPARAMS1);
    assert_eq!(hcs1 & 0xFF, 1, "MaxSlots must be 1");
    assert_eq!((hcs1 >> 24) & 0xFF, 2, "MaxPorts must be 2");
    let hcs2 = rig.r32(REG_HCSPARAMS2);
    assert_eq!((hcs2 >> 4) & 0xF, 4, "ERSTMax must be 4 (up to 16 segments)");
    assert_eq!(rig.r32(REG_DBOFF), 0x2000);
    assert_eq!(rig.r32(REG_RTSOFF), 0x1000);

    // Walk xECP linked list: USB 2.0 (Port 1) -> USB 3.0 (Port 2) -> end.
    let xecp = (u64::from(rig.r32(REG_HCCPARAMS1)) >> 16) * 4;
    assert_eq!(xecp, 0x0020);
    let cap0_dw0 = rig.r32(xecp);
    assert_eq!(cap0_dw0 & 0xFF, 2, "CapID must be Supported Protocol (2)");
    assert_eq!((cap0_dw0 >> 24) & 0xFF, 2, "USB 2.0 Major rev");
    assert_eq!(rig.r32(xecp + 4), u32::from_le_bytes(*b"USB "));
    assert_eq!(rig.r32(xecp + 8) & 0xFFFF, 0x0101); // Port 1, count 1
    let next = ((cap0_dw0 >> 8) & 0xFF) as u64 * 4;
    assert_ne!(next, 0);
    let cap1_dw0 = rig.r32(xecp + next);
    assert_eq!(cap1_dw0 & 0xFF, 2);
    assert_eq!((cap1_dw0 >> 24) & 0xFF, 3, "USB 3.0 Major rev");
    assert_eq!((cap1_dw0 >> 8) & 0xFF, 0, "end of xECP list");
    assert_eq!(rig.r32(xecp + next + 8) & 0xFFFF, 0x0102); // Port 2, count 1

    // Port 1 starts connected (Full-Speed), Port 2 empty.
    assert_ne!(rig.r32(REG_PORT1_SC) & 1, 0);
    assert_eq!(rig.r32(REG_PORT2_SC) & 1, 0);

    rig.init_controller();
    // Initial PSC event
    let (p, _, c) = rig.pop_event().expect("initial PSC");
    assert_eq!((c >> 10) & 0x3F, TRB_PORT_STATUS_CHANGE);
    assert_eq!((p >> 24) & 0xFF, 1);
    let _ = rig.ack_events_64();

    // Reset Port 1
    let _ = rig
        .pci
        .xhci_mmio_write32(&mut rig.xhci, REG_PORT1_SC, (1 << 9) | (1 << 4) | (1 << 17), &mut rig.mem);
    let _ = rig.pop_event().expect("port reset PSC");
    let _ = rig.ack_events_64();

    // 2. ENABLE_SLOT -> Slot 1; second ENABLE_SLOT -> CC_NO_SLOTS_ERROR (9)!
    rig.enqueue_cmd(0, 0, TRB_ENABLE_SLOT, 0);
    rig.enqueue_cmd(0, 0, TRB_ENABLE_SLOT, 0);
    let _ = rig.ring_cmd_db();
    let (_, st1, c1) = rig.pop_event().expect("first ENABLE_SLOT");
    assert_eq!(st1 >> 24, CC_SUCCESS);
    assert_eq!((c1 >> 24) & 0xFF, 1);
    let (_, st2, c2) = rig.pop_event().expect("second ENABLE_SLOT");
    assert_eq!(st2 >> 24, CC_NO_SLOTS_ERROR);
    assert_eq!((c2 >> 24) & 0xFF, 0);
    let _ = rig.ack_events_64();

    // 3. Windows 11 two-phase ADDRESS_DEVICE:
    //    Phase 1: BSR=1 (Default state, addr=0) -> 8-byte Device Descriptor -> EVALUATE_CONTEXT ->
    //    Phase 2: BSR=0 with AddFlags=0x01 (Slot only; MUST preserve live EP0 ring!).
    let in_ctx = 0x4000;
    let out_dc = 0x3000;
    rig.mem.write_u32(in_ctx, 0);
    rig.mem.write_u32(in_ctx + 4, 0x03); // Slot + EP0
    rig.mem.write_u32(in_ctx + 32, (1 << 27) | (1 << 20));
    rig.mem.write_u32(in_ctx + 36, 1 << 16);
    rig.mem.write_u32(in_ctx + 68, (8 << 16) | (4 << 3)); // initial MPS=8
    rig.mem.write_u64(in_ctx + 72, rig.ep0_ring | 1);
    rig.enqueue_cmd(in_ctx, 0, TRB_ADDRESS_DEVICE, (1 << 24) | (1 << 9)); // BSR=1
    let _ = rig.ring_cmd_db();
    let (_, st, _) = rig.pop_event().expect("ADDRESS_DEVICE BSR=1");
    assert_eq!(st >> 24, CC_SUCCESS);
    let _ = rig.ack_events_64();
    let out_dw3 = rig.mem.read_u32(out_dc + 12);
    assert_eq!(out_dw3 >> 27, 1, "BSR=1 must place Slot 1 in Default state (1)");
    assert_eq!(out_dw3 & 0xFF, 0, "BSR=1 must leave USB Device Address 0");

    // Read first 8 bytes of Device Descriptor while in Default state (advances live EP0 ring!).
    let buf = 0x8000;
    let (cc, rem) = rig.control_in([0x80, 0x06, 0x00, 0x01, 0, 0, 8, 0], buf, 8);
    assert_eq!((cc, rem), (CC_SUCCESS, 0));
    let mut dev8 = [0u8; 8];
    assert!(rig.mem.read_gpa(buf, &mut dev8));
    assert_eq!(dev8[0], 18);
    assert_eq!(dev8[7], 64, "bMaxPacketSize0 must be 64");

    // EVALUATE_CONTEXT updating EP0 MaxPacketSize from 8 -> 64.
    let eval_ctx = 0x4200;
    rig.mem.write_u32(eval_ctx + 4, 0x03); // Slot + EP0
    rig.mem.write_u32(eval_ctx + 68, (64 << 16) | (4 << 3));
    rig.enqueue_cmd(eval_ctx, 0, TRB_EVALUATE_CONTEXT, 1 << 24);
    let _ = rig.ring_cmd_db();
    let (_, st, _) = rig.pop_event().expect("EVALUATE_CONTEXT");
    assert_eq!(st >> 24, CC_SUCCESS);
    let _ = rig.ack_events_64();
    assert_eq!((rig.mem.read_u32(out_dc + 36) >> 16) & 0xFFFF, 64);

    // Phase 2: ADDRESS_DEVICE (BSR=0) with AddFlags = 0x01 (Slot only — EP0 bit CLEAR!).
    // Must transition Slot 1 to Addressed (state=2, addr=1) WITHOUT rewinding EP0 ring!
    rig.mem.write_u32(in_ctx + 4, 0x01); // Only Slot bit set
    rig.mem.write_u64(in_ctx + 72, 0xDEAD_BEE0); // Junk EP0 ptr that MUST be ignored!
    rig.enqueue_cmd(in_ctx, 0, TRB_ADDRESS_DEVICE, 1 << 24); // BSR=0
    let _ = rig.ring_cmd_db();
    let (_, st, _) = rig.pop_event().expect("ADDRESS_DEVICE BSR=0");
    assert_eq!(st >> 24, CC_SUCCESS);
    let _ = rig.ack_events_64();
    let out_dw3 = rig.mem.read_u32(out_dc + 12);
    assert_eq!(out_dw3 >> 27, 2, "BSR=0 must place Slot 1 in Addressed state (2)");
    assert_eq!(out_dw3 & 0xFF, 1, "BSR=0 must assign USB Device Address 1");

    // 4. Subsequent EP0 descriptor reads prove live EP0 ring survived BSR=1 -> EVAL -> BSR=0!
    // Full 18-byte Device Descriptor (`0627:0001`)
    let (cc, rem) = rig.control_in([0x80, 0x06, 0x00, 0x01, 0, 0, 18, 0], buf, 18);
    assert_eq!((cc, rem), (CC_SUCCESS, 0));
    let mut dev = [0u8; 18];
    assert!(rig.mem.read_gpa(buf, &mut dev));
    assert_eq!(u16::from_le_bytes([dev[8], dev[9]]), 0x0627);
    assert_eq!(u16::from_le_bytes([dev[10], dev[11]]), 0x0001);

    // BOS descriptor (0x0F) on USB 2.00 device MUST return CC_STALL_ERROR (6), mark EP0 Halted (2),
    // and recover cleanly via Windows `RESET_ENDPOINT` -> `SET_TR_DEQUEUE`!
    let (cc_bos, _) = rig.control_in([0x80, 0x06, 0x00, 0x0F, 0, 0, 5, 0], buf, 5);
    assert_eq!(cc_bos, CC_STALL_ERROR);
    assert_eq!(rig.mem.read_u32(out_dc + 32) & 7, 2, "EP0 must report Halted(2) after STALL");
    rig.enqueue_cmd(0, 0, TRB_RESET_ENDPOINT, (1 << 24) | (1 << 16));
    let next_ep0 = rig.ep0_ring + rig.ep0_idx * 16;
    rig.enqueue_cmd(next_ep0 | u64::from(rig.ep0_pcs), 0, TRB_SET_TR_DEQUEUE, (1 << 24) | (1 << 16));
    let _ = rig.ring_cmd_db();
    assert_eq!(rig.pop_event().unwrap().1 >> 24, CC_SUCCESS);
    assert_eq!(rig.pop_event().unwrap().1 >> 24, CC_SUCCESS);
    assert_eq!(rig.ack_events_64(), None);
    assert_eq!(rig.mem.read_u32(out_dc + 32) & 7, 3, "EP0 must enter Stopped(3) after reset");

    // Configuration Descriptor (34 bytes total: Config + Interface + HID + EP1 IN 0x81)
    let (cc, rem) = rig.control_in([0x80, 0x06, 0x00, 0x02, 0, 0, 64, 0], buf, 64);
    assert_eq!(cc, CC_SHORT_PACKET);
    assert_eq!(rem, 64 - 34);
    let mut cfg = [0u8; 34];
    assert!(rig.mem.read_gpa(buf, &mut cfg));
    assert_eq!(cfg[27 + 2], 0x81, "EP1 IN bEndpointAddress must be 0x81");

    // HID Report Descriptor (74 bytes)
    let (cc, rem) = rig.control_in([0x81, 0x06, 0x00, 0x22, 0, 0, 74, 0], buf, 74);
    assert_eq!((cc, rem), (CC_SUCCESS, 0));
    let mut rpt = [0u8; 74];
    assert!(rig.mem.read_gpa(buf, &mut rpt));
    assert_eq!(&rpt[0..4], &[0x05, 0x01, 0x09, 0x02]); // Generic Desktop / Mouse

    // String Descriptor 2 ("CranOS USB HID Tablet")
    let (cc, _) = rig.control_in([0x80, 0x06, 0x02, 0x03, 0x09, 0x04, 64, 0], buf, 64);
    assert_eq!(cc, CC_SHORT_PACKET);

    // SET_IDLE, SET_PROTOCOL, SET_CONFIGURATION(1)
    assert_eq!(rig.control_in([0x21, 0x0A, 0, 0, 0, 0, 0, 0], 0, 0).0, CC_SUCCESS);
    assert_eq!(rig.control_in([0x21, 0x0B, 1, 0, 0, 0, 0, 0], 0, 0).0, CC_SUCCESS);
    assert_eq!(rig.control_in([0x00, 0x09, 1, 0, 0, 0, 0, 0], 0, 0).0, CC_SUCCESS);

    // CONFIGURE_ENDPOINT (EP1 IN DCI 3) -> tablet becomes active!
    assert!(!rig.xhci.tablet_active());
    let cfg_ctx = 0x4400;
    rig.mem.write_u32(cfg_ctx + 4, (1 << 0) | (1 << 3));
    rig.mem.write_u32(cfg_ctx + 32, (3 << 27) | (1 << 20));
    rig.mem.write_u32(cfg_ctx + 36, 1 << 16);
    rig.mem.write_u32(cfg_ctx + 128 + 4, (8 << 16) | (7 << 3));
    rig.mem.write_u64(cfg_ctx + 128 + 8, rig.ep1_ring | 1);
    rig.enqueue_cmd(cfg_ctx, 0, TRB_CONFIGURE_ENDPOINT, 1 << 24);
    let _ = rig.ring_cmd_db();
    let (_, st, _) = rig.pop_event().expect("CONFIGURE_ENDPOINT");
    assert_eq!(st >> 24, CC_SUCCESS);
    let _ = rig.ack_events_64();

    assert!(rig.xhci.tablet_active());
    assert_eq!(rig.mem.read_u32(out_dc + 12) >> 27, 3, "Slot Configured (3)");
    assert_eq!(rig.mem.read_u32(out_dc + 96) & 7, 1, "EP1 IN Running (1)");
    // Verify we wrapped cleanly across the 2-segment ERST (at least 13 events > 8 total slots).
    assert!(rig.xhci.total_commands() >= 6);
    assert!(rig.xhci.total_ep0_transfers() >= 8);
}

#[test]
fn xhci_erdp_ehb_busy_suppress_and_rearm_across_64bit_and_split_32bit_paths() {
    // Part A: 64-bit atomic ERDP write below 4 GiB.
    {
        let mut rig = TestRig::new_with_base(0, false);
        rig.init_controller();
        let _ = rig.pop_event().unwrap(); // initial PSC
        assert_eq!(rig.ack_events_64(), None);
        assert_eq!(rig.r64(REG_ERDP0_LO) & (1 << 3), 0, "EHB clear when drained");

        let posts0 = rig.xhci.interrupting_event_posts();
        // Post Event #1 -> EHB=1, IMAN.IP=1, MSI fires ONCE.
        rig.enqueue_cmd(0, 0, TRB_NOOP_CMD, 0);
        assert_eq!(rig.ring_cmd_db(), Some(0x72));
        assert_eq!(rig.xhci.interrupting_event_posts(), posts0 + 1);
        assert_ne!(rig.r64(REG_ERDP0_LO) & (1 << 3), 0, "EHB latched");
        assert_eq!(rig.r32(REG_IMAN0) & 3, 3);

        // Post Event #2 WHILE EHB=1 -> MUST NOT fire duplicate MSI!
        rig.enqueue_cmd(0, 0, TRB_NOOP_CMD, 0);
        assert_eq!(
            rig.ring_cmd_db(),
            None,
            "second event while ERDP.EHB=1 must not emit a duplicate interrupt"
        );
        assert_eq!(rig.xhci.interrupting_event_posts(), posts0 + 1);

        // Guest pops ONLY Event #1, clears IMAN.IP, and writes ERDP (EHB=1) pointing to Event #2.
        let _ = rig.pop_event().unwrap();
        let rearm = rig.ack_events_64();
        assert_eq!(
            rearm,
            Some(0x72),
            "clearing EHB with ERDP != enqueue must immediately re-arm and emit fresh MSI"
        );
        assert_eq!(rig.xhci.interrupting_event_posts(), posts0 + 2);
        assert_ne!(rig.r64(REG_ERDP0_LO) & (1 << 3), 0, "EHB re-latched");
        assert_eq!(rig.r32(REG_IMAN0) & 3, 3, "IMAN.IP re-latched");

        // Guest pops Event #2 and advances ERDP to enqueue -> stays completely idle!
        let _ = rig.pop_event().unwrap();
        assert_eq!(rig.ack_events_64(), None);
        assert_eq!(rig.r64(REG_ERDP0_LO) & (1 << 3), 0);
        assert_eq!(rig.r32(REG_IMAN0) & 1, 0);
    }

    // Part B: Split 32-bit LO + HI ERDP writes for BOTH <4 GiB and >4 GiB Event Rings!
    for base in [0u64, 0x1_0000_0000u64] {
        let mut rig = TestRig::new_with_base(base, false);
        rig.init_controller();
        let _ = rig.pop_event().unwrap();
        assert_eq!(rig.ack_events_64(), None);

        // Post two NOOP completions in one doorbell so Event #2 is pending behind Event #1.
        let posts0 = rig.xhci.interrupting_event_posts();
        rig.enqueue_cmd(0, 0, TRB_NOOP_CMD, 0);
        rig.enqueue_cmd(0, 0, TRB_NOOP_CMD, 0);
        assert_eq!(rig.ring_cmd_db(), Some(0x72));
        assert_eq!(rig.xhci.interrupting_event_posts(), posts0 + 1);

        // Pop only Event #1, clear IMAN.IP, then write ERDP_LO (EHB=1) followed by ERDP_HI.
        let _ = rig.pop_event().unwrap();
        rig.xhci.write32(REG_IMAN0, 0x03, &mut rig.mem);
        let erdp_partial = (rig.current_er_gpa() & !0xF) | (1 << 3);
        let u_lo =
            rig.pci
                .xhci_mmio_write32(&mut rig.xhci, REG_ERDP0_LO, erdp_partial as u32, &mut rig.mem);
        let u_hi = rig.pci.xhci_mmio_write32(
            &mut rig.xhci,
            REG_ERDP0_HI,
            (erdp_partial >> 32) as u32,
            &mut rig.mem,
        );
        // Exactly ONE of (LO, HI) re-arms and fires MSI 0x72 — NEVER zero, NEVER twice!
        let msi_count = usize::from(u_lo.msi.is_some()) + usize::from(u_hi.msi.is_some());
        assert_eq!(msi_count, 1, "split 32-bit ERDP partial ack (base={base:#x}) must fire once");
        assert_eq!(rig.xhci.interrupting_event_posts(), posts0 + 2);

        // Pop Event #2 and ack to enqueue via split 32-bit LO + HI -> 0 MSIs, EHB=0.
        let _ = rig.pop_event().unwrap();
        rig.xhci.write32(REG_IMAN0, 0x03, &mut rig.mem);
        let erdp_done = (rig.current_er_gpa() & !0xF) | (1 << 3);
        let u_lo2 =
            rig.pci
                .xhci_mmio_write32(&mut rig.xhci, REG_ERDP0_LO, erdp_done as u32, &mut rig.mem);
        let u_hi2 = rig.pci.xhci_mmio_write32(
            &mut rig.xhci,
            REG_ERDP0_HI,
            (erdp_done >> 32) as u32,
            &mut rig.mem,
        );
        assert!(u_lo2.msi.is_none() && u_hi2.msi.is_none());
        assert_eq!(rig.r64(REG_ERDP0_LO) & (1 << 3), 0);
    }
}

#[test]
fn xhci_ep1_abs_reports_corners_center_buttons_wheel_ring_wrap_and_idle_latch() {
    let mut rig = TestRig::new_with_base(0, false);
    rig.bring_up_tablet();

    // Even with ZERO EP1 IN TRBs posted, tablet_active() MUST remain latched true!
    assert!(rig.xhci.tablet_active());

    let buf = 0x9000;
    let corners_and_center = [
        (0u32, 0u32, 0u16, 0u16),
        (1279, 0, 32767, 0),
        (0, 799, 0, 32767),
        (1279, 799, 32767, 32767),
        (640, 400, map_guest_to_hid_abs(640, 400, 1280, 800).0, map_guest_to_hid_abs(640, 400, 1280, 800).1),
    ];

    for (gx, gy, ex, ey) in corners_and_center {
        let trb_gpa = rig.enqueue_ep1_normal(buf, 6, true);
        let _ = rig
            .pci
            .xhci_mmio_write32(&mut rig.xhci, REG_DB1, 3, &mut rig.mem);
        // No input yet -> EP1 IN TRB waits silently without completing.
        assert!(rig.pop_event().is_none());

        rig.xhci.push_abs_motion(gx, gy, 1280, 800);
        let u = rig.pci.xhci_flush_reports(&mut rig.xhci, &mut rig.mem);
        assert_eq!(u.msi.map(|m| m.vector), Some(0x72));
        let (ev_p, ev_s, ev_c) = rig.pop_event().expect("EP1 IN transfer event");
        assert_eq!(ev_p, trb_gpa);
        assert_eq!(ev_s >> 24, CC_SUCCESS);
        assert_eq!(ev_s & 0x00FF_FFFF, 0);
        assert_eq!((ev_c >> 16) & 0x1F, 3, "DCI 3 = EP1 IN");
        assert_eq!(rig.ack_events_64(), None);

        let mut rpt = [0u8; 6];
        assert!(rig.mem.read_gpa(buf, &mut rpt));
        assert_eq!(rpt[0], 0);
        assert_eq!(u16::from_le_bytes([rpt[1], rpt[2]]), ex);
        assert_eq!(u16::from_le_bytes([rpt[3], rpt[4]]), ey);
        assert_eq!(rpt[5] as i8, 0);

        // Between two EP1 IN buffers (idle gap), tablet_active() MUST stay latched true!
        assert!(rig.xhci.tablet_active());
    }

    // Rapid left click down+up + right press + wheel queued BEFORE EP1 IN drains:
    // Discrete button edges MUST NOT coalesce away!
    rig.xhci.push_button(272, true);
    rig.xhci.push_button(272, false);
    rig.xhci.push_button(273, true);
    rig.xhci.push_wheel(4, 3);
    rig.xhci.push_wheel(5, 1); // net +2 scroll up

    // Queue NOOP + 3 Normal TRBs + EVENT_DATA + LINK TRB wrapping to ring start with TC=1!
    let noop_gpa = rig.ep1_ring + rig.ep1_idx * 16;
    rig.mem
        .write_trb(noop_gpa, 0, 0, (TRB_NOOP << 10) | u32::from(rig.ep1_pcs));
    rig.ep1_idx += 1;

    let b1 = buf + 0x10;
    let b2 = buf + 0x20;
    let b3 = buf + 0x30;
    let _ = rig.enqueue_ep1_normal(b1, 6, true);
    let _ = rig.enqueue_ep1_normal(b2, 6, true);
    let _ = rig.enqueue_ep1_normal(b3, 6, false);
    // EVENT_DATA following b3 (IOC=1, custom cookie 0xCAFE_BABE)
    let ev_data_gpa = rig.ep1_ring + rig.ep1_idx * 16;
    rig.mem.write_trb(
        ev_data_gpa,
        0xCAFE_BABE,
        0,
        (TRB_EVENT_DATA << 10) | (1 << 5) | u32::from(rig.ep1_pcs),
    );
    rig.ep1_idx += 1;
    // LINK TRB back to ep1_ring with Toggle Cycle (TC=1)
    let link_gpa = rig.ep1_ring + rig.ep1_idx * 16;
    rig.mem.write_trb(
        link_gpa,
        rig.ep1_ring,
        0,
        (TRB_LINK << 10) | (1 << 1) | u32::from(rig.ep1_pcs),
    );
    rig.ep1_idx = 0;
    rig.ep1_pcs = !rig.ep1_pcs;

    // Ring EP1 IN doorbell -> drains all 3 button edges + wheel + EVENT_DATA!
    let _ = rig
        .pci
        .xhci_mmio_write32(&mut rig.xhci, REG_DB1, 3, &mut rig.mem);
    let mut r1 = [0u8; 6];
    let mut r2 = [0u8; 6];
    let mut r3 = [0u8; 6];
    assert!(rig.mem.read_gpa(b1, &mut r1));
    assert!(rig.mem.read_gpa(b2, &mut r2));
    assert!(rig.mem.read_gpa(b3, &mut r3));
    assert_eq!(r1[0], 1, "edge 1: left down");
    assert_eq!(r1[5] as i8, 2, "net wheel +2");
    assert_eq!(r2[0], 0, "edge 2: left up");
    assert_eq!(r3[0], 2, "edge 3: right down");

    // Verify 3 events: b1, b2, and EVENT_DATA cookie (with ED bit 2 set).
    let _ = rig.pop_event().expect("b1 event");
    let _ = rig.pop_event().expect("b2 event");
    let (ed_p, _, ed_c) = rig.pop_event().expect("EVENT_DATA event");
    assert_eq!(ed_p, 0xCAFE_BABE);
    assert_ne!(ed_c & (1 << 2), 0, "ED bit must be set on EVENT_DATA transfer event");
    assert_eq!(rig.ack_events_64(), None);

    // Post wrapped TRB at index 0 (flipped cycle bit!) and verify right-button release delivers!
    let b4 = buf + 0x40;
    let _ = rig.enqueue_ep1_normal(b4, 6, true);
    rig.xhci.push_button(273, false);
    let _ = rig
        .pci
        .xhci_mmio_write32(&mut rig.xhci, REG_DB1, 3, &mut rig.mem);
    let mut r4 = [0u8; 6];
    assert!(rig.mem.read_gpa(b4, &mut r4));
    assert_eq!(r4[0], 0, "wrapped TRB must deliver right-button release");
    let _ = rig.pop_event().expect("wrapped b4 event");
    assert_eq!(rig.ack_events_64(), None);
}

#[test]
fn xhci_ep1_button_edges_preserve_origin_coordinates_across_batched_drags_and_delayed_clicks() {
    // Case A (batched drag before EP1 arms): move(0,0) -> down(272) -> move(1279,799) -> up(272)
    // Report 1 MUST start the drag at (0,0) and Report 2 MUST release at (1279,799)!
    let mut rig = TestRig::new_with_base(0, false);
    rig.bring_up_tablet();

    rig.xhci.push_abs_motion(0, 0, 1280, 800);
    rig.xhci.push_button(272, true);
    rig.xhci.push_abs_motion(1279, 799, 1280, 800);
    rig.xhci.push_button(272, false);

    let b1 = 0x9000;
    let b2 = 0x9010;
    let b3 = 0x9020;
    rig.mem.write_gpa(b3, &[0xCC; 6]);
    let _ = rig.enqueue_ep1_normal(b1, 6, true);
    let _ = rig.enqueue_ep1_normal(b2, 6, true);
    let _ = rig.enqueue_ep1_normal(b3, 6, true);
    let _ = rig
        .pci
        .xhci_mmio_write32(&mut rig.xhci, REG_DB1, 3, &mut rig.mem);

    let mut r1 = [0u8; 6];
    let mut r2 = [0u8; 6];
    let mut r3 = [0u8; 6];
    assert!(rig.mem.read_gpa(b1, &mut r1));
    assert!(rig.mem.read_gpa(b2, &mut r2));
    assert!(rig.mem.read_gpa(b3, &mut r3));
    assert_eq!(r1, [1, 0, 0, 0, 0, 0], "drag press must land at (0,0)");
    assert_eq!(r2, [0, 255, 127, 255, 127, 0], "drag release must land at (1279,799)");
    assert_eq!(r3, [0xCC; 6], "no redundant third report when cursor ended at release point");
    let _ = rig.pop_event().expect("drag press event");
    let _ = rig.pop_event().expect("drag release event");
    assert!(rig.pop_event().is_none());
    assert_eq!(rig.ack_events_64(), None);

    // Case B (delayed click + trailing motion before EP1 drains):
    // move(0,0) -> down(272) -> up(272) -> move(1279,799)
    // Reports MUST be: [down@(0,0)], [up@(0,0)], AND trailing [move@(1279,799)]!
    let mut rig2 = TestRig::new_with_base(0, false);
    rig2.bring_up_tablet();

    rig2.xhci.push_abs_motion(0, 0, 1280, 800);
    rig2.xhci.push_button(272, true);
    rig2.xhci.push_button(272, false);
    rig2.xhci.push_abs_motion(1279, 799, 1280, 800);

    let c1 = 0x9100;
    let c2 = 0x9110;
    let c3 = 0x9120;
    let c4 = 0x9130;
    rig2.mem.write_gpa(c4, &[0xDD; 6]);
    let _ = rig2.enqueue_ep1_normal(c1, 6, true);
    let _ = rig2.enqueue_ep1_normal(c2, 6, true);
    let _ = rig2.enqueue_ep1_normal(c3, 6, true);
    let _ = rig2.enqueue_ep1_normal(c4, 6, true);
    let _ = rig2
        .pci
        .xhci_mmio_write32(&mut rig2.xhci, REG_DB1, 3, &mut rig2.mem);

    let mut d1 = [0u8; 6];
    let mut d2 = [0u8; 6];
    let mut d3 = [0u8; 6];
    let mut d4 = [0u8; 6];
    assert!(rig2.mem.read_gpa(c1, &mut d1));
    assert!(rig2.mem.read_gpa(c2, &mut d2));
    assert!(rig2.mem.read_gpa(c3, &mut d3));
    assert!(rig2.mem.read_gpa(c4, &mut d4));
    assert_eq!(d1, [1, 0, 0, 0, 0, 0], "delayed click press must land at (0,0)");
    assert_eq!(d2, [0, 0, 0, 0, 0, 0], "delayed click release must land at (0,0)");
    assert_eq!(d3, [0, 255, 127, 255, 127, 0], "trailing motion to (1279,799) must still deliver");
    assert_eq!(d4, [0xDD; 6], "idle after trailing motion");
    let _ = rig2.pop_event().expect("click press event");
    let _ = rig2.pop_event().expect("click release event");
    let _ = rig2.pop_event().expect("trailing move event");
    assert!(rig2.pop_event().is_none());
    assert_eq!(rig2.ack_events_64(), None);

    // Case C (drag + return to origin before EP1 drains):
    // move(0,0) -> down(272) -> move(1279,799) -> up(272) -> move(0,0)
    // Final return motion to (0,0) must STILL deliver after release at (1279,799)!
    rig2.xhci.push_abs_motion(0, 0, 1280, 800);
    let _ = rig2.pci.xhci_flush_reports(&mut rig2.xhci, &mut rig2.mem);
    let _ = rig2.pop_event().expect("reset to (0,0)");
    let _ = rig2.ack_events_64();

    rig2.xhci.push_button(272, true);
    rig2.xhci.push_abs_motion(1279, 799, 1280, 800);
    rig2.xhci.push_button(272, false);
    rig2.xhci.push_abs_motion(0, 0, 1280, 800);

    let e1 = 0x9200;
    let e2 = 0x9210;
    let e3 = 0x9220;
    let _ = rig2.enqueue_ep1_normal(e1, 6, true);
    let _ = rig2.enqueue_ep1_normal(e2, 6, true);
    let _ = rig2.enqueue_ep1_normal(e3, 6, true);
    let _ = rig2
        .pci
        .xhci_mmio_write32(&mut rig2.xhci, REG_DB1, 3, &mut rig2.mem);

    let mut f1 = [0u8; 6];
    let mut f2 = [0u8; 6];
    let mut f3 = [0u8; 6];
    assert!(rig2.mem.read_gpa(e1, &mut f1));
    assert!(rig2.mem.read_gpa(e2, &mut f2));
    assert!(rig2.mem.read_gpa(e3, &mut f3));
    assert_eq!(f1, [1, 0, 0, 0, 0, 0]);
    assert_eq!(f2, [0, 255, 127, 255, 127, 0]);
    assert_eq!(f3, [0, 0, 0, 0, 0, 0], "return motion to (0,0) after drag must deliver");
}

fn drain_ps2(ps2: &mut Ps2Controller) -> (Vec<u8>, Vec<u8>) {
    let mut kbd = Vec::new();
    let mut aux = Vec::new();
    while (ps2.read_status() & 0x01) != 0 {
        let is_aux = (ps2.read_status() & 0x20) != 0;
        let b = ps2.read_data();
        if is_aux {
            aux.push(b);
        } else {
            kbd.push(b);
        }
    }
    (kbd, aux)
}

#[test]
fn win_pointer_router_handoff_preserves_keyboard_and_focus_loss_clears_all_routes() {
    let mut rig = TestRig::new_with_base(0, false);
    let mut ps2_q = Ps2Controller::new();
    for &b in &[0xF3u8, 200, 0xF3, 100, 0xF3, 80, 0xF4] {
        ps2_q.write_cmd(0xD4);
        ps2_q.write_data(b);
    }
    let _ = drain_ps2(&mut ps2_q);
    let mut router_q = WinPointerRouter::new();

    // 1. Before tablet bring-up (PS/2 active): hold LCtrl (evdev 29), hold Left button (272),
    //    and queue a wheel scroll (x11 4) while PS/2 aux clock is temporarily paused (0xA7)
    //    so wheel stays queued in pending_aux at handoff!
    ps2_q.push_evdev_key(29, true); // LCtrl held
    router_q.push_button(272, true, &mut ps2_q, &mut rig.xhci);
    let (k_pre, a_pre) = drain_ps2(&mut ps2_q);
    assert_eq!(k_pre, vec![0x1D]);
    assert_eq!(a_pre, vec![0x09, 0x00, 0x00, 0x00]);
    ps2_q.write_cmd(0xA7); // hold aux clock so wheel stays queued
    router_q.push_wheel(4, 3, &mut ps2_q, &mut rig.xhci);

    // 2. Bring up xHCI tablet -> sync_route hands off ONCE!
    rig.bring_up_tablet();
    assert!(router_q.sync_route(&mut ps2_q, &mut rig.xhci));
    ps2_q.write_cmd(0xA8); // re-enable aux clock to observe queued release packet
    let (k_handoff, a_handoff) = drain_ps2(&mut ps2_q);
    assert!(
        k_handoff.is_empty(),
        "tablet handoff must NEVER release held PS/2 keyboard keys (got {k_handoff:02X?})"
    );
    assert_eq!(
        a_handoff,
        vec![0x08, 0x00, 0x00, 0x00],
        "tablet handoff must release PS/2 mouse buttons ONCE and drop unsent queued wheel"
    );

    // Repeated sync_route + motion/button/wheel on tablet emits ZERO PS/2 packets!
    assert!(router_q.sync_route(&mut ps2_q, &mut rig.xhci));
    router_q.push_motion(320, 200, 1280, 800, &mut ps2_q, &mut rig.xhci);
    router_q.push_button(273, true, &mut ps2_q, &mut rig.xhci); // secondary/right drag held
    router_q.push_wheel(5, 2, &mut ps2_q, &mut rig.xhci);
    let (k_tab, a_tab) = drain_ps2(&mut ps2_q);
    assert!(k_tab.is_empty() && a_tab.is_empty());

    // Prove LCtrl is STILL held on PS/2 by releasing it explicitly and checking break scancode 0x9D.
    ps2_q.push_evdev_key(29, false);
    let (k_rel, _) = drain_ps2(&mut ps2_q);
    assert_eq!(k_rel, vec![0x9D], "LCtrl must remain tracked across mouse handoff");

    // 3. Focus loss (FOCUS(0)) while holding keyboard key 'A' (30) AND tablet right button (273):
    //    must release held keyboard key on PS/2 AND release right button on tablet!
    ps2_q.push_evdev_key(30, true);
    let _ = drain_ps2(&mut ps2_q);
    // Deliver right-down first so wire_buttons == 2.
    let buf = 0x9200;
    let _ = rig.enqueue_ep1_normal(buf, 6, true);
    let _ = rig
        .pci
        .xhci_mmio_write32(&mut rig.xhci, REG_DB1, 3, &mut rig.mem);
    let _ = rig.pop_event().unwrap();
    let _ = rig.ack_events_64();
    let mut r_down = [0u8; 6];
    assert!(rig.mem.read_gpa(buf, &mut r_down));
    assert_eq!(r_down[0], 2, "right drag active on wire");

    // Lose focus!
    router_q.on_focus_change(false, &mut ps2_q, &mut rig.xhci);
    let (k_unfocus, a_unfocus) = drain_ps2(&mut ps2_q);
    assert_eq!(k_unfocus, vec![0x9E], "FOCUS(0) must release held PS/2 key 'A'");
    assert!(a_unfocus.is_empty(), "FOCUS(0) must not emit spurious PS/2 mouse packets");
    assert_eq!(rig.xhci.current_pointer_state().2, 0, "tablet buttons cleared");

    // Next EP1 IN buffer receives exact right-button release report (`buttons == 0`).
    let _ = rig.enqueue_ep1_normal(buf + 0x10, 6, true);
    let _ = rig
        .pci
        .xhci_mmio_write32(&mut rig.xhci, REG_DB1, 3, &mut rig.mem);
    let _ = rig.pop_event().expect("focus-loss button-up report");
    let _ = rig.ack_events_64();
    let mut r_up = [0u8; 6];
    assert!(rig.mem.read_gpa(buf + 0x10, &mut r_up));
    assert_eq!(r_up[0], 0, "FOCUS(0) must release held secondary/right tablet button");
}

#[test]
fn xhci_hcrst_and_deconfigure_discard_stale_buffers_and_fallback_to_ps2() {
    let mut rig = TestRig::new_with_base(0, false);
    let mut ps2 = Ps2Controller::new();
    let mut router = WinPointerRouter::new();
    rig.bring_up_tablet();
    assert!(router.sync_route(&mut ps2, &mut rig.xhci));

    // Arm an EP1 IN buffer and queue pending button + wheel before HCRST.
    let stale_buf = 0x9400;
    rig.mem.write_gpa(stale_buf, &[0xAA; 6]);
    let _ = rig.enqueue_ep1_normal(stale_buf, 6, true);
    let _ = rig
        .pci
        .xhci_mmio_write32(&mut rig.xhci, REG_DB1, 3, &mut rig.mem);
    router.push_button(272, true, &mut ps2, &mut rig.xhci);
    router.push_wheel(4, 5, &mut ps2, &mut rig.xhci);

    // Issue HCRST WITHOUT flushing -> must drop tablet_active, clear queued input, and never touch stale_buf!
    rig.xhci.write32(REG_USBCMD, 1 << 1, &mut rig.mem);
    assert!(!rig.xhci.tablet_active());
    assert_eq!(rig.xhci.current_pointer_state().2, 0);
    // Attempting to flush after HCRST must NEVER touch stale_buf!
    rig.xhci.flush_pending_reports(&mut rig.mem);
    let mut check = [0u8; 6];
    assert!(rig.mem.read_gpa(stale_buf, &mut check));
    assert_eq!(check, [0xAA; 6], "HCRST must discard stale EP1 IN buffer references");

    // Router cleanly falls back to PS/2 when tablet drops!
    assert!(!router.sync_route(&mut ps2, &mut rig.xhci));

    // Also test CONFIGURE_ENDPOINT(DC=1), RESET_DEVICE, and DISABLE_SLOT discard all unsent
    // reports (motion, buttons, wheel) so reconfiguring EP1 never replays pre-teardown input!
    let mut rig2 = TestRig::new_with_base(0, false);
    rig2.bring_up_tablet();
    rig2.xhci.push_abs_motion(100, 120, 1280, 800);
    rig2.xhci.push_button(272, true);
    rig2.xhci.push_wheel(4, 3);
    assert!(rig2.xhci.tablet_active());

    // 1. Deconfigure (DC=1) then immediately re-add EP1 IN using cfg_ctx 0x4400.
    rig2.enqueue_cmd(0, 0, TRB_CONFIGURE_ENDPOINT, (1 << 24) | (1 << 9)); // DC=1
    let _ = rig2.ring_cmd_db();
    let (_, st, _) = rig2.pop_event().expect("deconfigure event");
    assert_eq!(st >> 24, CC_SUCCESS);
    assert_eq!(rig2.ack_events_64(), None);
    assert!(!rig2.xhci.tablet_active());
    assert_eq!(rig2.xhci.current_pointer_state().2, 0);

    // Re-add EP1 IN with fresh ring dequeue at ep1_ring + ep1_idx*16 and ring EP1 with fresh buffer.
    let cfg_ctx = rig2.base + 0x4400;
    let fresh_deq = rig2.ep1_ring + rig2.ep1_idx * 16;
    rig2.mem
        .write_u64(cfg_ctx + 128 + 8, fresh_deq | u64::from(rig2.ep1_pcs));
    rig2.enqueue_cmd(cfg_ctx, 0, TRB_CONFIGURE_ENDPOINT, 1 << 24);
    let _ = rig2.ring_cmd_db();
    assert_eq!(rig2.pop_event().expect("reconfigure event").1 >> 24, CC_SUCCESS);
    assert_eq!(rig2.ack_events_64(), None);
    assert!(rig2.xhci.tablet_active());

    let fresh_buf = 0x9500;
    rig2.mem.write_gpa(fresh_buf, &[0xEE; 6]);
    let _ = rig2.enqueue_ep1_normal(fresh_buf, 6, true);
    let _ = rig2
        .pci
        .xhci_mmio_write32(&mut rig2.xhci, REG_DB1, 3, &mut rig2.mem);
    assert!(
        rig2.pop_event().is_none(),
        "reconfigured EP1 must not replay pre-deconfigure motion, buttons, or wheel"
    );
    let mut untouched = [0u8; 6];
    assert!(rig2.mem.read_gpa(fresh_buf, &mut untouched));
    assert_eq!(untouched, [0xEE; 6]);

    // 2. RESET_DEVICE discards unsent motion, buttons, and wheel before re-address + re-configure.
    rig2.xhci.push_abs_motion(200, 220, 1280, 800);
    rig2.xhci.push_button(273, true);
    rig2.xhci.push_wheel(5, 4);
    rig2.enqueue_cmd(0, 0, TRB_RESET_DEVICE, 1 << 24);
    let _ = rig2.ring_cmd_db();
    assert_eq!(rig2.pop_event().expect("RESET_DEVICE event").1 >> 24, CC_SUCCESS);
    assert_eq!(rig2.ack_events_64(), None);
    assert!(!rig2.xhci.tablet_active());
    assert_eq!(rig2.xhci.current_pointer_state().2, 0);

    // Re-add EP1 IN after RESET_DEVICE -> fresh buffer MUST stay untouched.
    let fresh_deq2 = rig2.ep1_ring + rig2.ep1_idx * 16;
    rig2.mem
        .write_u64(cfg_ctx + 128 + 8, fresh_deq2 | u64::from(rig2.ep1_pcs));
    rig2.enqueue_cmd(cfg_ctx, 0, TRB_CONFIGURE_ENDPOINT, 1 << 24);
    let _ = rig2.ring_cmd_db();
    assert_eq!(rig2.pop_event().expect("reconfigure after RESET_DEVICE").1 >> 24, CC_SUCCESS);
    assert_eq!(rig2.ack_events_64(), None);
    let fresh_buf2 = 0x9520;
    rig2.mem.write_gpa(fresh_buf2, &[0xEF; 6]);
    let _ = rig2.enqueue_ep1_normal(fresh_buf2, 6, true);
    let _ = rig2
        .pci
        .xhci_mmio_write32(&mut rig2.xhci, REG_DB1, 3, &mut rig2.mem);
    assert!(rig2.pop_event().is_none(), "RESET_DEVICE must discard unsent reports");
    assert!(rig2.mem.read_gpa(fresh_buf2, &mut untouched));
    assert_eq!(untouched, [0xEF; 6]);

    // 3. DISABLE_SLOT discards unsent motion, buttons, and wheel before re-enable + re-configure.
    rig2.xhci.push_abs_motion(300, 320, 1280, 800);
    rig2.xhci.push_button(274, true);
    rig2.xhci.push_wheel(4, 2);
    rig2.enqueue_cmd(0, 0, TRB_DISABLE_SLOT, 1 << 24);
    let _ = rig2.ring_cmd_db();
    assert_eq!(rig2.pop_event().expect("DISABLE_SLOT event").1 >> 24, CC_SUCCESS);
    assert_eq!(rig2.ack_events_64(), None);
    assert!(!rig2.xhci.tablet_active());
    assert_eq!(rig2.xhci.current_pointer_state().2, 0);

    // Re-enable slot 1 + configure EP1 IN -> fresh buffer MUST stay untouched.
    rig2.enqueue_cmd(0, 0, TRB_ENABLE_SLOT, 0);
    let _ = rig2.ring_cmd_db();
    assert_eq!(rig2.pop_event().expect("re-ENABLE_SLOT").1 >> 24, CC_SUCCESS);
    let fresh_deq3 = rig2.ep1_ring + rig2.ep1_idx * 16;
    rig2.mem
        .write_u64(cfg_ctx + 128 + 8, fresh_deq3 | u64::from(rig2.ep1_pcs));
    rig2.enqueue_cmd(cfg_ctx, 0, TRB_CONFIGURE_ENDPOINT, 1 << 24);
    let _ = rig2.ring_cmd_db();
    assert_eq!(rig2.pop_event().expect("re-CONFIGURE after DISABLE_SLOT").1 >> 24, CC_SUCCESS);
    assert_eq!(rig2.ack_events_64(), None);
    let fresh_buf3 = 0x9540;
    rig2.mem.write_gpa(fresh_buf3, &[0xF0; 6]);
    let _ = rig2.enqueue_ep1_normal(fresh_buf3, 6, true);
    let _ = rig2
        .pci
        .xhci_mmio_write32(&mut rig2.xhci, REG_DB1, 3, &mut rig2.mem);
    assert!(rig2.pop_event().is_none(), "DISABLE_SLOT must discard unsent reports");
    assert!(rig2.mem.read_gpa(fresh_buf3, &mut untouched));
    assert_eq!(untouched, [0xF0; 6]);
}

#[test]
fn viewport_and_hid_mapping_handle_tiny_axes_resizes_and_exact_win32k_roundtrip() {
    // 1. Zero-sized viewport or frame returns None (never divides by zero).
    assert_eq!(map_viewport_to_guest(0.0, 0.0, 0, 800, 1280, 800), None);
    assert_eq!(map_viewport_to_guest(0.0, 0.0, 1280, 0, 1280, 800), None);
    assert_eq!(map_viewport_to_guest(0.0, 0.0, 1280, 800, 0, 800), None);
    assert_eq!(map_viewport_to_guest(0.0, 0.0, 1280, 800, 1280, 0), None);

    // 2. 1-pixel viewport or frame maps cleanly without division by zero.
    assert_eq!(map_viewport_to_guest(0.0, 0.0, 1, 1, 1280, 800), Some((0, 0)));
    assert_eq!(map_viewport_to_guest(0.0, 799.0, 1, 800, 1280, 800), Some((0, 799)));
    assert_eq!(map_viewport_to_guest(1279.0, 0.0, 1280, 1, 1280, 800), Some((1279, 0)));
    assert_eq!(map_viewport_to_guest(f32::NAN, f32::INFINITY, 1280, 800, 1280, 800), Some((0, 0)));
    assert_eq!(map_guest_to_hid_abs(0, 0, 0, 0), (0, 0));
    assert_eq!(map_guest_to_hid_abs(0, 0, 1, 1), (0, 0));

    // 3. Exact corners & center across 1:1 (1280x800), shrunk (800x500), and maximized (1920x976).
    for (vw, vh) in [(1280u32, 800u32), (800, 500), (1920, 976)] {
        assert_eq!(map_viewport_to_guest(-10.0, -5.0, vw, vh, 1280, 800), Some((0, 0)));
        assert_eq!(map_viewport_to_guest(0.0, 0.0, vw, vh, 1280, 800), Some((0, 0)));
        assert_eq!(
            map_viewport_to_guest((vw - 1) as f32, 0.0, vw, vh, 1280, 800),
            Some((1279, 0))
        );
        assert_eq!(
            map_viewport_to_guest(0.0, (vh - 1) as f32, vw, vh, 1280, 800),
            Some((0, 799))
        );
        assert_eq!(
            map_viewport_to_guest((vw - 1) as f32, (vh - 1) as f32, vw, vh, 1280, 800),
            Some((1279, 799))
        );
        assert_eq!(
            map_viewport_to_guest((vw + 50) as f32, (vh + 50) as f32, vw, vh, 1280, 800),
            Some((1279, 799))
        );
        // Center aligns within <= 1 guest pixel of exact center (640, 400).
        let (cx, cy) =
            map_viewport_to_guest((vw - 1) as f32 * 0.5, (vh - 1) as f32 * 0.5, vw, vh, 1280, 800)
                .unwrap();
        assert!(cx.abs_diff(640) <= 1 && cy.abs_diff(400) <= 1, "center ({cx},{cy})");
    }

    // 4. Exhaustive Windows `win32k` `MOUSE_MOVE_ABSOLUTE` round-trip verification:
    //    ZERO pixel error across every pixel of common desktop widths!
    for dim in [640u32, 800, 1024, 1280, 1920] {
        assert_eq!(map_guest_to_hid_abs(0, 0, dim, dim), (0, 0));
        assert_eq!(map_guest_to_hid_abs(dim - 1, dim - 1, dim, dim), (32767, 32767));
        for px in 0..dim {
            let (hx, _) = map_guest_to_hid_abs(px, 0, dim, dim);
            let win_norm = (u64::from(hx) * 65535 + 16383) / 32767;
            let win_px = (win_norm * u64::from(dim)) / 65536;
            assert_eq!(
                win_px,
                u64::from(px),
                "win32k round-trip mismatch for dim={dim} px={px} hx={hx}"
            );
        }
    }
}
