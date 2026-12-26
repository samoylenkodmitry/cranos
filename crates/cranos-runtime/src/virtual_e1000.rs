//! Minimal Intel 82540EM Gigabit Ethernet Controller (`00:05.0`, `8086:100E`, Rev `03`,
//! Subsys `8086:001E`) for inbox-driver Windows 11 (`E1G6032E.sys`) AMD SVM guests.
//!
//! Hardware contract (Intel 8254x SDM Table 4-2 32-bit PCI layout):
//! - BAR0 (`0x10`): 128 KiB 32-bit non-prefetchable MMIO register aperture (`0xC104_0000`)
//! - BAR1 (`0x14`): Flash slot (unimplemented, reads `0`)
//! - BAR2 (`0x18`): 8-byte I/O window (`IOADDR` at `+0`, `IODATA` at `+4`, size probe `0xFFFF_FFF9`)
//! - Legacy PCI INTA# routed through ACPI `_PRT` -> IOAPIC GSI 16
//! - 64-word Microwire 93C46 EEPROM accessible via both `EERD` (`0x0014`) and bit-banged `EECD`
//!   (`0x0010`), carrying `BAR32=1`, `IOSup=1`, `8086:100E`/`8086:001E`, MAC, and `0xBABA` checksum
//! - Marvell 88E1011S MII PHY (`MDIC`, PHY addr 1, IDs `0x0141`/`0x0C20`) tracking active host link
//! - Legacy TX + Extended Context/Data TX with IPv4/TCP/UDP checksum offload and TCP Segmentation
//!   Offload (TSO), plus Legacy RX with `RCTL.BSIZE/BSEX/SECRC` and `RXCSUM` offload reporting.

#![forbid(unsafe_code)]

use alloc::collections::VecDeque;
use alloc::vec::Vec;

use crate::virtual_nvme::NvmeGuestMem;
use crate::win_snapshot::bin::BinReader;

/// Default 32-bit MMIO BAR0 base for `00:05.0` Intel 82540EM (inside `PCI0._CRS` 32-bit window,
/// disjoint from Bochs `0xC100_0000`, NVMe `0xC101_0000`, xHCI `0xC102_0000`, ECAM `0xE000_0000`).
pub const VIRTUAL_E1000_BAR0_GPA: u64 = 0xC104_0000;
/// 128 KiB MMIO aperture per Intel 8254x SDM Table 4-2.
pub const VIRTUAL_E1000_BAR0_SIZE: u64 = 0x2_0000;
/// Default 8-byte I/O BAR2 base (`IOADDR` at `+0`, `IODATA` at `+4`) per Intel 8254x SDM Table 4-2.
pub const VIRTUAL_E1000_IO_BAR: u16 = 0xC040;
/// 8-byte I/O BAR size (`0xFFFF_FFF9` size probe).
pub const VIRTUAL_E1000_IO_SIZE: u16 = 8;
/// Dedicated level-triggered IOAPIC GSI for `00:05.0` PCI INTA#.
pub const VIRTUAL_E1000_GSI: u8 = 16;

pub const E1000_VENDOR_ID: u16 = 0x8086;
pub const E1000_DEVICE_ID: u16 = 0x100E;
pub const E1000_SUBSYS_VENDOR_ID: u16 = 0x8086;
pub const E1000_SUBSYS_DEVICE_ID: u16 = 0x001E;
pub const E1000_REVISION_ID: u8 = 0x03;

/// EEPROM checksum target defined by Intel 8254x SDM §5.6.
pub const E1000_EEPROM_CHECKSUM: u16 = 0xBABA;

use crate::guest_eth::GUEST_MAC;
const REG_CTRL: u64 = 0x0000;
const REG_CTRL_DUP: u64 = 0x0004;
const REG_STATUS: u64 = 0x0008;
const REG_EECD: u64 = 0x0010;
const REG_EERD: u64 = 0x0014;
const REG_CTRL_EXT: u64 = 0x0018;
const REG_FLA: u64 = 0x001C;
const REG_MDIC: u64 = 0x0020;
const REG_FCAL: u64 = 0x0028;
const REG_FCAH: u64 = 0x002C;
const REG_FCT: u64 = 0x0030;
const REG_VET: u64 = 0x0038;
const REG_ICR: u64 = 0x00C0;
const REG_ITR: u64 = 0x00C4;
const REG_ICS: u64 = 0x00C8;
const REG_IMS: u64 = 0x00D0;
const REG_IMC: u64 = 0x00D8;
const REG_RCTL: u64 = 0x0100;
const REG_FCTTV: u64 = 0x0170;
const REG_TCTL: u64 = 0x0400;
const REG_TIPG: u64 = 0x0410;
const REG_LEDCTL: u64 = 0x0E00;
const REG_PBA: u64 = 0x1000;
const REG_FCRTL: u64 = 0x2160;
const REG_FCRTH: u64 = 0x2168;
const REG_RDBAL: u64 = 0x2800;
const REG_RDBAH: u64 = 0x2804;
const REG_RDLEN: u64 = 0x2808;
const REG_RDH: u64 = 0x2810;
const REG_RDT: u64 = 0x2818;
const REG_RDTR: u64 = 0x2820;
const REG_RXDCTL: u64 = 0x2828;
const REG_RADV: u64 = 0x282C;
const REG_RSRPD: u64 = 0x2C00;
const REG_TDBAL: u64 = 0x3800;
const REG_TDBAH: u64 = 0x3804;
const REG_TDLEN: u64 = 0x3808;
const REG_TDH: u64 = 0x3810;
const REG_TDT: u64 = 0x3818;
const REG_TIDV: u64 = 0x3820;
const REG_TXDCTL: u64 = 0x3828;
const REG_TADV: u64 = 0x382C;
const REG_STATS_START: u64 = 0x4000;
const REG_STATS_END: u64 = 0x40FC;
const REG_RXCSUM: u64 = 0x5000;
const REG_MTA_START: u64 = 0x5200;
const REG_MTA_END: u64 = 0x53FC;
const REG_RA_START: u64 = 0x5400;
const REG_RA_END: u64 = 0x547C;
const REG_VFTA_START: u64 = 0x5600;
const REG_VFTA_END: u64 = 0x57FC;
const REG_WUC: u64 = 0x5800;
const REG_WUFC: u64 = 0x5808;
const REG_WUS: u64 = 0x5810;
const REG_MANC: u64 = 0x5820;
const REG_SWSM: u64 = 0x5B00;

// CTRL bits
const CTRL_FD: u32 = 1 << 0;
const CTRL_SLU: u32 = 1 << 6;
const CTRL_SPEED_1000: u32 = 2 << 8;
const CTRL_RST: u32 = 1 << 26;
const CTRL_PHY_RST: u32 = 1 << 31;

// STATUS bits
const STATUS_FD: u32 = 1 << 0;
const STATUS_LU: u32 = 1 << 1;
const STATUS_SPEED_1000: u32 = 2 << 6;
const STATUS_ASDV_1000: u32 = 2 << 8;

// EECD / EERD bits
const EECD_SK: u32 = 1 << 0;
const EECD_CS: u32 = 1 << 1;
const EECD_DI: u32 = 1 << 2;
const EECD_DO: u32 = 1 << 3;
const EECD_REQ: u32 = 1 << 6;
const EECD_GNT: u32 = 1 << 7;
const EECD_PRES: u32 = 1 << 8;
const EERD_START: u32 = 1 << 0;
const EERD_DONE: u32 = 1 << 4;

// MDIC bits
const MDIC_OP_WRITE: u32 = 1;
const MDIC_OP_READ: u32 = 2;
const MDIC_READY: u32 = 1 << 28;
const MDIC_INT_EN: u32 = 1 << 29;
const MDIC_ERROR: u32 = 1 << 30;
const PHY_ADDR: u32 = 1;

// PHY register indices & bits
const PHY_BMCR: usize = 0;
const PHY_BMSR: usize = 1;
const PHY_ID1: usize = 2;
const PHY_ID2: usize = 3;
const PHY_AUTONEG_ADV: usize = 4;
const PHY_LP_ABILITY: usize = 5;
const PHY_AUTONEG_EXP: usize = 6;
const PHY_1000T_CTRL: usize = 9;
const PHY_1000T_STATUS: usize = 10;
const PHY_EXT_STATUS: usize = 15;
const PHY_SPEC_CTRL: usize = 16;
const PHY_SPEC_STATUS: usize = 17;
const PHY_INT_STATUS: usize = 19;
const PHY_EXT_SPEC_CTRL: usize = 20;

const BMCR_RESET: u16 = 1 << 15;
const BMCR_LOOPBACK: u16 = 1 << 14;
const BMCR_RESTART_AN: u16 = 1 << 9;
const BMSR_LINK_STATUS: u16 = 1 << 2;
const BMSR_AN_COMPLETE: u16 = 1 << 5;

// Interrupt Cause / Mask bits
pub const ICR_TXDW: u32 = 1 << 0;
pub const ICR_TXQE: u32 = 1 << 1;
pub const ICR_LSC: u32 = 1 << 2;
pub const ICR_RXDMT0: u32 = 1 << 4;
pub const ICR_RXO: u32 = 1 << 6;
pub const ICR_RXT0: u32 = 1 << 7;
pub const ICR_MDAC: u32 = 1 << 9;
pub const ICR_INT_ASSERTED: u32 = 1 << 31;
const ICR_VALID_MASK: u32 = 0x0001_FFFF;
// The shortest time between two interrupts, also with `ITR` = 0. The 82540EM gives at most 7813 of
// them each second. `ITR` and this number count in steps of 256 ns.
const ITR_LEAST: u32 = 500;
const ITR_STEP_NS: u64 = 256;

// RCTL bits
const RCTL_EN: u32 = 1 << 1;
const RCTL_UPE: u32 = 1 << 3;
const RCTL_MPE: u32 = 1 << 4;
const RCTL_LPE: u32 = 1 << 5;
const RCTL_BAM: u32 = 1 << 15;
const RCTL_BSEX: u32 = 1 << 25;
const RCTL_SECRC: u32 = 1 << 26;

// RX descriptor status bits
const RXD_STAT_DD: u8 = 1 << 0;
const RXD_STAT_EOP: u8 = 1 << 1;
const RXD_STAT_IXSM: u8 = 1 << 2;
const RXD_STAT_TCPCS: u8 = 1 << 5;
const RXD_STAT_IPCS: u8 = 1 << 6;

// RXCSUM bits
const RXCSUM_IPOFLD: u32 = 1 << 8;
const RXCSUM_TUOFLD: u32 = 1 << 9;

// TCTL bits
const TCTL_EN: u32 = 1 << 1;
const TCTL_PSP: u32 = 1 << 3;

// TX descriptor bits
const TXD_CMD_EOP: u8 = 1 << 0;
const TXD_CMD_IC: u8 = 1 << 2;
const TXD_CMD_TSE: u8 = 1 << 2;
const TXD_CMD_RS: u8 = 1 << 3;
const TXD_CMD_RPS: u8 = 1 << 4;
const TXD_CMD_DEXT: u8 = 1 << 5;
const TXD_CMD_VLE: u8 = 1 << 6;
const TXD_STAT_DD: u8 = 1 << 0;
const TXD_POPTS_IXSM: u8 = 1 << 0;
const TXD_POPTS_TXSM: u8 = 1 << 1;
const TXD_CTX_TCP: u8 = 1 << 0;
const TXD_CTX_IP: u8 = 1 << 1;
const TXD_CTX_TSE: u8 = 1 << 2;

const MAX_TX_PACKET_BYTES: usize = 65_536 + 128;
const MAX_RX_PACKET_BYTES: usize = 16_384;
const MAX_TX_DESCS_PER_KICK: usize = 1024;
const MAX_LOOPBACK_FRAMES: usize = 32;

// Statistics register indices (`(off - 0x4000) / 4`)
const STAT_GPRC: usize = (0x4074 - 0x4000) / 4;
const STAT_BPRC: usize = (0x4078 - 0x4000) / 4;
const STAT_MPRC: usize = (0x407C - 0x4000) / 4;
const STAT_GPTC: usize = (0x4080 - 0x4000) / 4;
const STAT_GORCL: usize = (0x4088 - 0x4000) / 4;
const STAT_GORCH: usize = (0x408C - 0x4000) / 4;
const STAT_GOTCL: usize = (0x4090 - 0x4000) / 4;
const STAT_GOTCH: usize = (0x4094 - 0x4000) / 4;
const STAT_TORL: usize = (0x40C0 - 0x4000) / 4;
const STAT_TORH: usize = (0x40C4 - 0x4000) / 4;
const STAT_TOTL: usize = (0x40C8 - 0x4000) / 4;
const STAT_TOTH: usize = (0x40CC - 0x4000) / 4;
const STAT_TPR: usize = (0x40D0 - 0x4000) / 4;
const STAT_TPT: usize = (0x40D4 - 0x4000) / 4;
const STAT_MPTC: usize = (0x40F0 - 0x4000) / 4;
const STAT_BPTC: usize = (0x40F4 - 0x4000) / 4;
const STAT_TSCTC: usize = (0x40F8 - 0x4000) / 4;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum EecdPhase {
    #[default]
    Idle,
    Cmd {
        bits: u8,
        val: u16,
    },
    ReadOut {
        word: u16,
        bit_idx: u8,
    },
}

#[derive(Clone, Copy, Debug, Default)]
struct TxOffloadCtx {
    ipcss: usize,
    ipcso: usize,
    ipcse: usize,
    tucss: usize,
    tucso: usize,
    tucse: usize,
    paylen: usize,
    hdrlen: usize,
    mss: usize,
    ip: bool,
    tcp: bool,
    tse: bool,
}

#[derive(Debug, Default)]
struct TxAssembler {
    buf: Vec<u8>,
    buf_len: usize,
    seg_buf: Vec<u8>,
    emit_buf: Vec<u8>,
    ctx: TxOffloadCtx,
    tso_ctx: TxOffloadCtx,
    use_tso: bool,
    popts: u8,
    vlan_needed: bool,
    vlan_tag: u16,
    legacy_ic: bool,
    legacy_css: usize,
    legacy_cso: usize,
}

impl Clone for TxAssembler {
    fn clone(&self) -> Self {
        let mut buf = Vec::new();
        if self.buf_len > 0 {
            buf.extend_from_slice(&self.buf[..self.buf_len]);
        }
        Self {
            buf,
            buf_len: self.buf_len,
            seg_buf: Vec::new(),
            emit_buf: Vec::new(),
            ctx: self.ctx,
            tso_ctx: self.tso_ctx,
            use_tso: self.use_tso,
            popts: self.popts,
            vlan_needed: self.vlan_needed,
            vlan_tag: self.vlan_tag,
            legacy_ic: self.legacy_ic,
            legacy_css: self.legacy_css,
            legacy_cso: self.legacy_cso,
        }
    }
}

impl TxAssembler {
    fn reset_packet(&mut self) {
        self.buf_len = 0;
        self.use_tso = false;
        self.popts = 0;
        self.vlan_needed = false;
        self.vlan_tag = 0;
        self.legacy_ic = false;
        self.legacy_css = 0;
        self.legacy_cso = 0;
    }

    fn reset_all(&mut self) {
        self.buf.fill(0);
        self.seg_buf.fill(0);
        self.emit_buf.fill(0);
        self.reset_packet();
        self.ctx = TxOffloadCtx::default();
        self.tso_ctx = TxOffloadCtx::default();
    }

    fn append_dma<M: NvmeGuestMem>(&mut self, mem: &M, addr: u64, len: usize) {
        if len == 0 || self.buf_len >= MAX_TX_PACKET_BYTES {
            return;
        }
        let take = len.min(MAX_TX_PACKET_BYTES - self.buf_len);
        let old = self.buf_len;
        let new_end = old + take;
        ensure_scratch_len(&mut self.buf, new_end);
        if mem.read_gpa(addr, &mut self.buf[old..new_end]) {
            self.buf_len = new_end;
        }
    }
}

fn ensure_scratch_len(buf: &mut Vec<u8>, len: usize) {
    let min_cap = len.max(2048);
    if buf.capacity() < min_cap {
        buf.reserve_exact(min_cap - buf.len());
    }
    if buf.len() < len {
        buf.resize(len, 0);
    }
}

fn ensure_scratch_cap(buf: &mut Vec<u8>, cap: usize) {
    let min_cap = cap.max(2048);
    if buf.capacity() < min_cap {
        buf.reserve_exact(min_cap - buf.len());
    }
}

/// Emulated Intel 82540EM (`8086:100E`) NIC state.
#[derive(Clone, Debug)]
pub struct VirtualE1000 {
    mac: [u8; 6],
    eeprom: [u16; 64],
    link_up: bool,
    bus_master_enabled: bool,
    ioaddr: u32,

    ctrl: u32,
    ctrl_ext: u32,
    eecd: u32,
    eecd_phase: EecdPhase,
    eecd_do: bool,
    eerd: u32,
    mdic: u32,
    phy: [u16; 32],
    fcal: u32,
    fcah: u32,
    fct: u32,
    fcttv: u32,
    vet: u32,
    fcrtl: u32,
    fcrth: u32,
    ledctl: u32,
    pba: u32,
    wuc: u32,
    wufc: u32,
    wus: u32,
    manc: u32,
    swsm: u32,

    icr: u32,
    itr: u32,
    ims: u32,

    rctl: u32,
    rdbal: u32,
    rdbah: u32,
    rdlen: u32,
    rdh: u32,
    rdt: u32,
    rdtr: u32,
    rxdctl: u32,
    radv: u32,
    rsrpd: u32,
    rxcsum: u32,

    tctl: u32,
    tipg: u32,
    tdbal: u32,
    tdbah: u32,
    tdlen: u32,
    tdh: u32,
    tdt: u32,
    tidv: u32,
    txdctl: u32,
    tadv: u32,

    ral: [u32; 16],
    rah: [u32; 16],
    ra_valid_mask: u16,
    mta: [u32; 128],
    vfta: [u32; 128],
    stats: [u32; 64],

    tx: TxAssembler,
    loopback_rx: VecDeque<Vec<u8>>,
    loopback_pool: Vec<Vec<u8>>,
    total_tx_frames: u64,
    total_rx_frames: u64,
    rx_refilled: bool,
    // The interrupt line, see [`Self::irq_line`]. A stored card starts with a free line.
    line: bool,
    line_free_ns: u64,
    total_irqs: u64,
}

impl VirtualE1000 {
    /// Creates a new Intel 82540EM controller with default MAC `52:54:00:12:34:56` and `link_up`.
    pub fn new(link_up: bool) -> Self {
        Self::with_mac(GUEST_MAC, link_up)
    }

    /// Creates a new Intel 82540EM controller with custom `mac` and initial `link_up` state.
    pub fn with_mac(mac: [u8; 6], link_up: bool) -> Self {
        let eeprom = build_eeprom(mac);
        let mut dev = Self {
            mac,
            eeprom,
            link_up,
            bus_master_enabled: true,
            ioaddr: 0,
            ctrl: 0,
            ctrl_ext: 0,
            eecd: EECD_PRES,
            eecd_phase: EecdPhase::Idle,
            eecd_do: false,
            eerd: 0,
            mdic: MDIC_READY,
            phy: [0; 32],
            fcal: 0,
            fcah: 0,
            fct: 0,
            fcttv: 0,
            vet: 0x8100,
            fcrtl: 0,
            fcrth: 0,
            ledctl: 0x0706_1309,
            pba: 0x0010_0030,
            wuc: 0,
            wufc: 0,
            wus: 0,
            manc: 0,
            swsm: 0,
            icr: 0,
            itr: 0,
            ims: 0,
            rctl: 0,
            rdbal: 0,
            rdbah: 0,
            rdlen: 0,
            rdh: 0,
            rdt: 0,
            rdtr: 0,
            rxdctl: 0x0001_0000,
            radv: 0,
            rsrpd: 0,
            rxcsum: 0,
            tctl: 0,
            tipg: 0x0060_200A,
            tdbal: 0,
            tdbah: 0,
            tdlen: 0,
            tdh: 0,
            tdt: 0,
            tidv: 0,
            txdctl: 0x0001_0000,
            tadv: 0,
            ral: [0; 16],
            rah: [0; 16],
            ra_valid_mask: 0,
            mta: [0; 128],
            vfta: [0; 128],
            stats: [0; 64],
            tx: TxAssembler::default(),
            loopback_rx: VecDeque::new(),
            loopback_pool: Vec::new(),
            total_tx_frames: 0,
            total_rx_frames: 0,
            rx_refilled: false,
            line: false,
            line_free_ns: 0,
            total_irqs: 0,
        };
        dev.reset_mac_and_phy();
        dev
    }

    /// Returns the permanent MAC address burned into the EEPROM.
    pub const fn mac(&self) -> [u8; 6] {
        self.mac
    }

    /// Returns a read-only view of the 64-word EEPROM contents.
    pub const fn eeprom(&self) -> &[u16; 64] {
        &self.eeprom
    }

    /// Returns `true` when host link is currently up.
    pub const fn link_up(&self) -> bool {
        self.link_up
    }

    /// Updates virtual PHY/MAC link status; raises `ICR_LSC` on transitions.
    pub fn set_link_up(&mut self, up: bool) {
        if self.link_up != up {
            self.link_up = up;
            self.sync_phy_link();
            self.raise_icr(ICR_LSC);
        }
    }

    /// Returns `true` when PCI Bus Master Enable (DMA) is currently active on this NIC.
    pub const fn bus_master_enabled(&self) -> bool {
        self.bus_master_enabled
    }

    /// Synchronizes PCI Command bit 2 (Bus Master Enable).
    ///
    /// MMIO and I/O register accesses remain independent of bus mastering, while TX/RX descriptor
    /// DMA is gated off while disabled. Transitioning `false -> true` immediately processes any
    /// TX descriptors already posted to `TDT` and marks RX ready for refill without requiring
    /// another tail write.
    pub fn set_bus_master<M: NvmeGuestMem, F: FnMut(&[u8])>(
        &mut self,
        enabled: bool,
        mem: &mut M,
        mut on_tx: F,
    ) {
        let was_enabled = self.bus_master_enabled;
        self.bus_master_enabled = enabled;
        if enabled && !was_enabled {
            if (self.rctl & RCTL_EN) != 0 && self.rx_available_descs() > 0 {
                self.rx_refilled = true;
            }
            self.process_tx_ring(mem, &mut on_tx);
        }
    }

    /// Returns `true` when any unmasked interrupt cause is currently asserted.
    pub const fn irq_asserted(&self) -> bool {
        (self.icr & self.ims) != 0
    }

    /// The level of the interrupt line at `now_ns`. After the guest took an interrupt the line stays
    /// low for the time of `ITR`, at least for 128 us.
    ///
    /// Windows needs this time. A paused driver leaves a received frame in the ring and asks for the
    /// next interrupt with `ICS` at once. Without a time between them the one processor of Windows
    /// never comes back to the thread that ends the pause.
    pub fn irq_line(&mut self, now_ns: u64) -> bool {
        if !self.irq_asserted() {
            if self.line {
                self.line = false;
                self.line_free_ns =
                    now_ns.saturating_add(u64::from(self.itr.max(ITR_LEAST)) * ITR_STEP_NS);
            }
        } else if !self.line && now_ns >= self.line_free_ns {
            self.line = true;
            self.total_irqs += 1;
        }
        self.line
    }

    /// The time of an interrupt that waits for its turn. The line needs a call of [`Self::irq_line`] then.
    pub fn irq_due_ns(&self) -> Option<u64> {
        (self.irq_asserted() && !self.line).then_some(self.line_free_ns)
    }

    /// Returns the number of interrupts since the start of this card.
    pub const fn total_irqs(&self) -> u64 {
        self.total_irqs
    }

    /// Returns cumulative transmitted Ethernet frames (post-TSO segmentation).
    pub const fn total_tx_frames(&self) -> u64 {
        self.total_tx_frames
    }

    /// Returns cumulative received Ethernet frames delivered into guest RX descriptors.
    pub const fn total_rx_frames(&self) -> u64 {
        self.total_rx_frames
    }

    /// Returns and clears the flag indicating the guest updated `RDT` or `RCTL`.
    pub fn take_rx_refilled(&mut self) -> bool {
        core::mem::replace(&mut self.rx_refilled, false)
    }

    /// Pops the next PHY-loopback frame queued during `BMCR.LOOPBACK` TX.
    pub fn pop_loopback_rx(&mut self) -> Option<Vec<u8>> {
        self.loopback_rx.pop_front()
    }

    /// Pops the next PHY-loopback frame directly into caller buffer `out` via zero-copy swap and
    /// recycles the caller's previous buffer back into the pool for zero steady-state allocations.
    pub fn pop_loopback_rx_into(&mut self, out: &mut Vec<u8>) -> bool {
        let Some(mut frame) = self.loopback_rx.pop_front() else {
            return false;
        };
        core::mem::swap(out, &mut frame);
        frame.clear();
        if frame.capacity() > 0 && self.loopback_pool.len() < MAX_LOOPBACK_FRAMES {
            self.loopback_pool.push(frame);
        }
        true
    }

    /// Returns the currently selected I/O BAR2 target MMIO register offset (`IOADDR`).
    pub const fn ioaddr(&self) -> u32 {
        self.ioaddr
    }

    /// Reads 32 bits from BAR2 I/O space (`off == 0`: `IOADDR`, `off == 4`: `IODATA`).
    pub fn io_read32(&mut self, off: u16) -> u32 {
        match off & !3 {
            0 => self.ioaddr,
            4 => self.read32(u64::from(self.ioaddr & 0x1_FFFC)),
            _ => 0xFFFF_FFFF,
        }
    }

    /// Writes 32 bits to BAR2 I/O space (`off == 0`: `IOADDR`, `off == 4`: `IODATA`).
    pub fn io_write32<M: NvmeGuestMem, F: FnMut(&[u8])>(
        &mut self,
        off: u16,
        val: u32,
        mem: &mut M,
        on_tx: F,
    ) {
        match off & !3 {
            0 => self.ioaddr = val & 0x1_FFFC,
            4 => self.write32(u64::from(self.ioaddr & 0x1_FFFC), val, mem, on_tx),
            _ => {}
        }
    }

    fn reset_mac_and_phy(&mut self) {
        self.ctrl = CTRL_FD | CTRL_SLU | CTRL_SPEED_1000;
        self.ctrl_ext = 0;
        self.eecd = EECD_PRES;
        self.eecd_phase = EecdPhase::Idle;
        self.eecd_do = false;
        self.eerd = 0;
        self.mdic = MDIC_READY;
        self.fcal = 0;
        self.fcah = 0;
        self.fct = 0;
        self.fcttv = 0;
        self.vet = 0x8100;
        self.fcrtl = 0;
        self.fcrth = 0;
        self.icr = 0;
        self.itr = 0;
        self.ims = 0;
        self.rctl = 0;
        self.rdbal = 0;
        self.rdbah = 0;
        self.rdlen = 0;
        self.rdh = 0;
        self.rdt = 0;
        self.rdtr = 0;
        self.rxdctl = 0x0001_0000;
        self.radv = 0;
        self.rsrpd = 0;
        self.rxcsum = 0;
        self.tctl = 0;
        self.tipg = 0x0060_200A;
        self.tdbal = 0;
        self.tdbah = 0;
        self.tdlen = 0;
        self.tdh = 0;
        self.tdt = 0;
        self.tidv = 0;
        self.txdctl = 0x0001_0000;
        self.tadv = 0;
        self.ral = [0; 16];
        self.rah = [0; 16];
        self.ra_valid_mask = 0;
        self.mta = [0; 128];
        self.vfta = [0; 128];
        self.stats = [0; 64];
        self.tx.reset_all();
        while let Some(mut buf) = self.loopback_rx.pop_front() {
            buf.clear();
            if self.loopback_pool.len() < MAX_LOOPBACK_FRAMES {
                self.loopback_pool.push(buf);
            }
        }
        self.load_mac_from_eeprom();
        self.reset_phy();
    }

    fn load_mac_from_eeprom(&mut self) {
        let w0 = self.eeprom[0];
        let w1 = self.eeprom[1];
        let w2 = self.eeprom[2];
        self.ral[0] = u32::from(w0) | (u32::from(w1) << 16);
        self.rah[0] = u32::from(w2) | (1 << 31); // Address Valid (AV)
        self.ra_valid_mask |= 1;
    }

    fn reset_phy(&mut self) {
        self.phy = [0; 32];
        self.phy[PHY_BMCR] = 0x1140; // Auto-Neg En | Full Duplex | 1000 Mbps
        self.phy[PHY_ID1] = 0x0141; // Marvell OUI
        self.phy[PHY_ID2] = 0x0C20; // Marvell 88E1011S rev 0
        self.phy[PHY_AUTONEG_ADV] = 0x0DE1;
        self.phy[PHY_LP_ABILITY] = 0x45E1;
        self.phy[PHY_AUTONEG_EXP] = 0x0007;
        self.phy[PHY_1000T_CTRL] = 0x0200;
        self.phy[PHY_EXT_STATUS] = 0x3000;
        self.phy[PHY_SPEC_CTRL] = 0x0808;
        self.phy[PHY_EXT_SPEC_CTRL] = 0x0D60;
        self.sync_phy_link();
    }

    fn sync_phy_link(&mut self) {
        if self.link_up {
            self.phy[PHY_BMSR] = 0x796D; // AN complete + Link Up
            self.phy[PHY_1000T_STATUS] = 0x3C00;
            self.phy[PHY_SPEC_STATUS] = 0xAC00; // 1000 Mbps | FD | Resolved | Link Up
        } else {
            self.phy[PHY_BMSR] = 0x7949; // Link Down
            self.phy[PHY_1000T_STATUS] = 0x0000;
            self.phy[PHY_SPEC_STATUS] = 0x0000;
        }
    }

    fn raise_icr(&mut self, bits: u32) {
        self.icr |= bits & ICR_VALID_MASK;
    }

    fn status_reg(&self) -> u32 {
        if self.link_up {
            STATUS_FD | STATUS_LU | STATUS_SPEED_1000 | STATUS_ASDV_1000
        } else {
            STATUS_FD
        }
    }

    /// Reads one 32-bit BAR0 MMIO register at `off` (4-byte aligned).
    /// Note: reading `ICR` (`0x00C0`) clears pending interrupt causes per Intel 8254x SDM!
    pub fn read32(&mut self, off: u64) -> u32 {
        let off = off & 0x1_FFFC;
        match off {
            REG_CTRL | REG_CTRL_DUP => self.ctrl,
            REG_STATUS => self.status_reg(),
            REG_EECD => (self.eecd & !EECD_DO) | if self.eecd_do { EECD_DO } else { 0 } | EECD_PRES,
            REG_EERD => self.eerd,
            REG_CTRL_EXT => self.ctrl_ext,
            REG_FLA => 0,
            REG_MDIC => self.mdic,
            REG_FCAL => self.fcal,
            REG_FCAH => self.fcah,
            REG_FCT => self.fct,
            REG_VET => self.vet,
            REG_ICR => {
                let mut val = self.icr;
                if (self.icr & self.ims) != 0 {
                    val |= ICR_INT_ASSERTED;
                }
                self.icr = 0;
                val
            }
            REG_ITR => self.itr,
            REG_ICS => 0,
            REG_IMS => self.ims,
            REG_IMC => 0,
            REG_RCTL => self.rctl,
            REG_FCTTV => self.fcttv,
            REG_TCTL => self.tctl,
            REG_TIPG => self.tipg,
            REG_LEDCTL => self.ledctl,
            REG_PBA => self.pba,
            REG_FCRTL => self.fcrtl,
            REG_FCRTH => self.fcrth,
            REG_RDBAL => self.rdbal,
            REG_RDBAH => self.rdbah,
            REG_RDLEN => self.rdlen,
            REG_RDH => self.rdh,
            REG_RDT => self.rdt,
            REG_RDTR => self.rdtr,
            REG_RXDCTL => self.rxdctl,
            REG_RADV => self.radv,
            REG_RSRPD => self.rsrpd,
            REG_TDBAL => self.tdbal,
            REG_TDBAH => self.tdbah,
            REG_TDLEN => self.tdlen,
            REG_TDH => self.tdh,
            REG_TDT => self.tdt,
            REG_TIDV => self.tidv,
            REG_TXDCTL => self.txdctl,
            REG_TADV => self.tadv,
            REG_STATS_START..=REG_STATS_END => {
                let idx = ((off - REG_STATS_START) / 4) as usize;
                core::mem::take(&mut self.stats[idx])
            }
            REG_RXCSUM => self.rxcsum,
            REG_MTA_START..=REG_MTA_END => self.mta[((off - REG_MTA_START) / 4) as usize],
            REG_RA_START..=REG_RA_END => {
                let idx = ((off - REG_RA_START) / 8) as usize;
                if ((off - REG_RA_START) & 4) == 0 {
                    self.ral[idx]
                } else {
                    self.rah[idx]
                }
            }
            REG_VFTA_START..=REG_VFTA_END => self.vfta[((off - REG_VFTA_START) / 4) as usize],
            REG_WUC => self.wuc,
            REG_WUFC => self.wufc,
            REG_WUS => self.wus,
            REG_MANC => self.manc,
            REG_SWSM => self.swsm,
            _ => 0,
        }
    }

    /// Writes one 32-bit BAR0 MMIO register at `off` (4-byte aligned).
    pub fn write32<M: NvmeGuestMem, F: FnMut(&[u8])>(
        &mut self,
        off: u64,
        val: u32,
        mem: &mut M,
        mut on_tx: F,
    ) {
        let off = off & 0x1_FFFC;
        match off {
            REG_CTRL | REG_CTRL_DUP => {
                if (val & CTRL_RST) != 0 {
                    self.reset_mac_and_phy();
                    return;
                }
                if (val & CTRL_PHY_RST) != 0 {
                    self.reset_phy();
                    if self.link_up {
                        self.raise_icr(ICR_LSC);
                    }
                }
                self.ctrl = val & !(CTRL_RST | CTRL_PHY_RST);
            }
            REG_EECD => self.write_eecd(val),
            REG_EERD => {
                if (val & EERD_START) != 0 {
                    let addr = ((val >> 8) & 0x3F) as usize;
                    let word = self.eeprom[addr];
                    self.eerd = (u32::from(word) << 16) | ((addr as u32) << 8) | EERD_DONE;
                } else {
                    self.eerd = val & !EERD_START;
                }
            }
            REG_CTRL_EXT => {
                if (val & (1 << 13)) != 0 {
                    self.load_mac_from_eeprom();
                }
                self.ctrl_ext = val & !(1 << 13);
            }
            REG_MDIC => self.write_mdic(val),
            REG_FCAL => self.fcal = val,
            REG_FCAH => self.fcah = val,
            REG_FCT => self.fct = val,
            REG_VET => self.vet = val,
            REG_ICR => {
                self.icr &= !val;
            }
            REG_ITR => self.itr = val & 0xFFFF,
            REG_ICS => self.raise_icr(val),
            REG_IMS => {
                self.ims |= val & ICR_VALID_MASK;
            }
            REG_IMC => {
                self.ims &= !val;
            }
            REG_RCTL => {
                self.rctl = val;
                if (val & RCTL_EN) != 0 {
                    self.rx_refilled = true;
                }
            }
            REG_FCTTV => self.fcttv = val,
            REG_TCTL => {
                self.tctl = val;
                if (val & TCTL_EN) != 0 {
                    self.process_tx_ring(mem, &mut on_tx);
                }
            }
            REG_TIPG => self.tipg = val,
            REG_LEDCTL => self.ledctl = val,
            REG_PBA => self.pba = val,
            REG_FCRTL => self.fcrtl = val,
            REG_FCRTH => self.fcrth = val,
            REG_RDBAL => self.rdbal = val & !0x0F,
            REG_RDBAH => self.rdbah = val,
            REG_RDLEN => self.rdlen = val & 0x000F_FF80,
            REG_RDH => self.rdh = val & 0xFFFF,
            REG_RDT => {
                self.rdt = val & 0xFFFF;
                self.rx_refilled = true;
            }
            REG_RDTR => self.rdtr = val,
            REG_RXDCTL => self.rxdctl = val,
            REG_RADV => self.radv = val,
            REG_RSRPD => self.rsrpd = val,
            REG_TDBAL => self.tdbal = val & !0x0F,
            REG_TDBAH => self.tdbah = val,
            REG_TDLEN => self.tdlen = val & 0x000F_FF80,
            REG_TDH => self.tdh = val & 0xFFFF,
            REG_TDT => {
                self.tdt = val & 0xFFFF;
                self.process_tx_ring(mem, &mut on_tx);
            }
            REG_TIDV => self.tidv = val,
            REG_TXDCTL => self.txdctl = val,
            REG_TADV => self.tadv = val,
            REG_RXCSUM => self.rxcsum = val,
            REG_MTA_START..=REG_MTA_END => {
                self.mta[((off - REG_MTA_START) / 4) as usize] = val;
            }
            REG_RA_START..=REG_RA_END => {
                let idx = ((off - REG_RA_START) / 8) as usize;
                if ((off - REG_RA_START) & 4) == 0 {
                    self.ral[idx] = val;
                } else {
                    self.rah[idx] = val;
                    if (val & (1 << 31)) != 0 {
                        self.ra_valid_mask |= 1u16 << idx;
                    } else {
                        self.ra_valid_mask &= !(1u16 << idx);
                    }
                }
            }
            REG_VFTA_START..=REG_VFTA_END => {
                self.vfta[((off - REG_VFTA_START) / 4) as usize] = val;
            }
            REG_WUC => self.wuc = val,
            REG_WUFC => self.wufc = val,
            REG_WUS => self.wus &= !val,
            REG_MANC => self.manc = val,
            REG_SWSM => self.swsm = val,
            _ => {}
        }
    }

    fn write_eecd(&mut self, val: u32) {
        let prev_sk = (self.eecd & EECD_SK) != 0;
        let new_sk = (val & EECD_SK) != 0;
        let cs = (val & EECD_CS) != 0;
        let di = (val & EECD_DI) != 0;
        let req = (val & EECD_REQ) != 0;

        self.eecd = (val & (EECD_SK | EECD_CS | EECD_DI | EECD_REQ | 0x30))
            | if req { EECD_GNT } else { 0 }
            | EECD_PRES;

        if !cs {
            self.eecd_phase = EecdPhase::Idle;
            self.eecd_do = false;
            return;
        }
        if !prev_sk && new_sk {
            match self.eecd_phase {
                EecdPhase::Idle => {
                    if di {
                        self.eecd_phase = EecdPhase::Cmd { bits: 0, val: 0 };
                    }
                }
                EecdPhase::Cmd { mut bits, mut val } => {
                    val = (val << 1) | u16::from(di);
                    bits += 1;
                    if bits == 8 {
                        let opcode = (val >> 6) & 0x03;
                        let addr = (val & 0x3F) as usize;
                        if opcode == 0b10 {
                            self.eecd_do = false; // 93C46 dummy 0 bit
                            self.eecd_phase = EecdPhase::ReadOut {
                                word: self.eeprom[addr],
                                bit_idx: 16,
                            };
                        } else {
                            self.eecd_phase = EecdPhase::Idle;
                        }
                    } else {
                        self.eecd_phase = EecdPhase::Cmd { bits, val };
                    }
                }
                EecdPhase::ReadOut { word, mut bit_idx } => {
                    if bit_idx > 0 {
                        bit_idx -= 1;
                        self.eecd_do = ((word >> bit_idx) & 1) != 0;
                        self.eecd_phase = EecdPhase::ReadOut { word, bit_idx };
                    } else {
                        self.eecd_do = false;
                        self.eecd_phase = EecdPhase::Idle;
                    }
                }
            }
        }
    }

    fn write_mdic(&mut self, val: u32) {
        let op = (val >> 26) & 0x03;
        let phy = (val >> 21) & 0x1F;
        let reg = ((val >> 16) & 0x1F) as usize;
        let data = (val & 0xFFFF) as u16;
        if phy != PHY_ADDR {
            self.mdic = (val & !0xFFFF) | MDIC_READY | MDIC_ERROR;
            if (val & MDIC_INT_EN) != 0 {
                self.raise_icr(ICR_MDAC);
            }
            return;
        }
        match op {
            MDIC_OP_READ => {
                let rval = match reg {
                    PHY_BMSR => {
                        let base = self.phy[PHY_BMSR];
                        if self.link_up {
                            base | BMSR_LINK_STATUS | BMSR_AN_COMPLETE
                        } else {
                            base & !(BMSR_LINK_STATUS | BMSR_AN_COMPLETE)
                        }
                    }
                    PHY_INT_STATUS => core::mem::take(&mut self.phy[PHY_INT_STATUS]),
                    _ => self.phy[reg],
                };
                self.mdic = (val & !0xFFFF) | u32::from(rval) | MDIC_READY;
            }
            MDIC_OP_WRITE => {
                match reg {
                    PHY_BMCR => {
                        if (data & BMCR_RESET) != 0 {
                            self.reset_phy();
                        } else {
                            self.phy[PHY_BMCR] = data & !(BMCR_RESET | BMCR_RESTART_AN);
                            if (data & BMCR_RESTART_AN) != 0 {
                                self.sync_phy_link();
                            }
                        }
                    }
                    PHY_BMSR | PHY_ID1 | PHY_ID2 | PHY_LP_ABILITY | PHY_1000T_STATUS
                    | PHY_EXT_STATUS | PHY_SPEC_STATUS => {}
                    _ => self.phy[reg] = data,
                }
                self.mdic = val | MDIC_READY;
            }
            _ => {
                self.mdic = val | MDIC_READY | MDIC_ERROR;
            }
        }
        if (val & MDIC_INT_EN) != 0 {
            self.raise_icr(ICR_MDAC);
        }
    }

    /// Returns `true` when PCI bus mastering and RX are enabled and at least one RX descriptor is
    /// available in the ring.
    pub fn can_receive_frame(&self) -> bool {
        self.bus_master_enabled && self.rx_available_descs() > 0
    }

    fn rx_desc_count(&self) -> u32 {
        self.rdlen / 16
    }

    fn rx_available_descs(&self) -> u32 {
        if (self.rctl & RCTL_EN) == 0 {
            return 0;
        }
        let count = self.rx_desc_count();
        if count == 0 || self.rdh >= count || self.rdt >= count {
            return 0;
        }
        if self.rdt >= self.rdh {
            self.rdt - self.rdh
        } else {
            count - self.rdh + self.rdt
        }
    }

    fn rx_buf_size(&self) -> usize {
        let bsize = (self.rctl >> 16) & 0x03;
        let bsex = (self.rctl & RCTL_BSEX) != 0;
        match (bsex, bsize) {
            (false, 0) => 2048,
            (false, 1) => 1024,
            (false, 2) => 512,
            (false, 3) => 256,
            (true, 1) => 16384,
            (true, 2) => 8192,
            (true, 3) => 4096,
            _ => 2048,
        }
    }

    fn accepts_rx_mac(&self, dst: &[u8; 6]) -> bool {
        let is_bcast = *dst == [0xFF; 6];
        if is_bcast {
            return (self.rctl & (RCTL_BAM | RCTL_UPE | RCTL_MPE)) != 0;
        }
        let is_mcast = (dst[0] & 1) != 0;
        if is_mcast {
            if (self.rctl & RCTL_MPE) != 0 {
                return true;
            }
            let mo = (self.rctl >> 12) & 0x03;
            let hash = match mo {
                0 => ((u16::from(dst[5]) << 4) | (u16::from(dst[4]) >> 4)) & 0x0FFF,
                1 => ((u16::from(dst[5]) << 5) | (u16::from(dst[4]) >> 3)) & 0x0FFF,
                2 => ((u16::from(dst[5]) << 6) | (u16::from(dst[4]) >> 2)) & 0x0FFF,
                _ => ((u16::from(dst[5]) << 8) | u16::from(dst[4])) & 0x0FFF,
            };
            let word = (hash >> 5) as usize;
            let bit = hash & 0x1F;
            return (self.mta[word & 0x7F] & (1u32 << bit)) != 0;
        }
        if (self.rctl & RCTL_UPE) != 0 {
            return true;
        }
        let mut mask = self.ra_valid_mask;
        while mask != 0 {
            let i = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let ral = self.ral[i].to_le_bytes();
            let rah = self.rah[i].to_le_bytes();
            let ra = [ral[0], ral[1], ral[2], ral[3], rah[0], rah[1]];
            if ra == *dst {
                return true;
            }
        }
        false
    }

    /// Delivers one Ethernet II frame (without 4-byte FCS) into the guest RX ring via DMA.
    ///
    /// Returns `true` when the frame was accepted (either DMA-written into guest descriptors or
    /// dropped by MAC filter), and `false` when the RX ring is disabled or temporarily full so
    /// the caller should retain the frame for a later refill.
    pub fn receive_frame<M: NvmeGuestMem>(&mut self, frame: &[u8], mem: &mut M) -> bool {
        if frame.len() < 14 || frame.len() > MAX_RX_PACKET_BYTES {
            return true;
        }
        if (self.rctl & RCTL_EN) == 0 || !self.bus_master_enabled {
            return false;
        }
        let max_len = if (self.rctl & RCTL_LPE) != 0 {
            MAX_RX_PACKET_BYTES
        } else {
            1522
        };
        if frame.len() > max_len {
            return true;
        }
        let dst: [u8; 6] = [frame[0], frame[1], frame[2], frame[3], frame[4], frame[5]];
        if !self.accepts_rx_mac(&dst) {
            return true;
        }

        let strip_crc = (self.rctl & RCTL_SECRC) != 0;
        let wire_len = if strip_crc {
            frame.len()
        } else {
            frame.len() + 4
        };
        let buf_sz = self.rx_buf_size();
        let shift = buf_sz.trailing_zeros();
        let needed = ((wire_len + buf_sz - 1) >> shift) as u32;
        let count = self.rx_desc_count();
        let avail = self.rx_available_descs();
        if count == 0 || avail < needed {
            if count > 0 {
                self.raise_icr(ICR_RXO);
            }
            return false;
        }

        let fcs = if strip_crc {
            None
        } else {
            Some(ethernet_crc32(frame).to_le_bytes())
        };
        let rx_csum_flags = self.rx_checksum_status(frame);
        let ring_base = (u64::from(self.rdbah) << 32) | u64::from(self.rdbal);

        let mut offset = 0usize;
        let mut idx = self.rdh;
        for step in 0..needed {
            let desc_gpa = ring_base.wrapping_add(u64::from(idx) * 16);
            let mut desc = [0u8; 16];
            if !mem.read_gpa(desc_gpa, &mut desc) {
                return false;
            }
            let buf_gpa = u64::from_le_bytes(desc[0..8].try_into().unwrap());
            let chunk_len = (wire_len - offset).min(buf_sz);
            let mut wrote = 0usize;
            if offset < frame.len() {
                let take = (frame.len() - offset).min(chunk_len);
                if !mem.write_gpa(buf_gpa, &frame[offset..offset + take]) {
                    return false;
                }
                wrote += take;
            }
            if wrote < chunk_len
                && let Some(crc) = fcs
            {
                let crc_off = (offset + wrote) - frame.len();
                let take = (4 - crc_off).min(chunk_len - wrote);
                if !mem.write_gpa(
                    buf_gpa.wrapping_add(wrote as u64),
                    &crc[crc_off..crc_off + take],
                ) {
                    return false;
                }
            }
            offset += chunk_len;

            let is_last = step + 1 == needed;
            let status = RXD_STAT_DD
                | if is_last {
                    RXD_STAT_EOP | rx_csum_flags
                } else {
                    0
                };
            desc[8..10].copy_from_slice(&(chunk_len as u16).to_le_bytes());
            desc[10..12].copy_from_slice(&0u16.to_le_bytes());
            desc[12] = status;
            desc[13] = 0; // errors
            desc[14..16].copy_from_slice(&0u16.to_le_bytes());
            if !mem.write_gpa(desc_gpa, &desc) {
                return false;
            }
            idx += 1;
            if idx == count {
                idx = 0;
            }
        }

        self.rdh = idx;
        self.total_rx_frames = self.total_rx_frames.saturating_add(1);
        self.record_rx_stats(&dst, frame.len() + 4);

        let mut cause = ICR_RXT0;
        let rem = self.rx_available_descs();
        let rdmts = (self.rctl >> 8) & 0x03;
        let thresh = match rdmts {
            0 => count / 2,
            1 => count / 4,
            2 => count / 8,
            _ => 0,
        };
        if thresh > 0 && rem <= thresh {
            cause |= ICR_RXDMT0;
        }
        self.raise_icr(cause);
        true
    }

    fn rx_checksum_status(&self, frame: &[u8]) -> u8 {
        if (self.rxcsum & (RXCSUM_IPOFLD | RXCSUM_TUOFLD)) == 0 {
            return RXD_STAT_IXSM;
        }
        if frame.len() < 14 + 20 || u16::from_be_bytes([frame[12], frame[13]]) != 0x0800 {
            return RXD_STAT_IXSM;
        }
        let ip = &frame[14..];
        if (ip[0] >> 4) != 4 {
            return RXD_STAT_IXSM;
        }
        let ihl = usize::from(ip[0] & 0x0F) * 4;
        let total_len = usize::from(u16::from_be_bytes([ip[2], ip[3]]));
        if ihl < 20 || total_len < ihl || total_len > ip.len() {
            return RXD_STAT_IXSM;
        }
        let mut flags = 0u8;
        if (self.rxcsum & RXCSUM_IPOFLD) != 0
            && fold_ones_complement(ones_complement_sum(&ip[..ihl])) == 0
        {
            flags |= RXD_STAT_IPCS;
        }
        let frag = u16::from_be_bytes([ip[6], ip[7]]) & 0x3FFF;
        if (self.rxcsum & RXCSUM_TUOFLD) != 0 && frag == 0 {
            let proto = ip[9];
            let payload = &ip[ihl..total_len];
            let valid = match proto {
                6 if payload.len() >= 20 => ipv4_pseudo_transport_checksum(ip, 6, payload) == 0,
                17 if payload.len() >= 8 => {
                    let udp_ck = u16::from_be_bytes([payload[6], payload[7]]);
                    udp_ck == 0 || ipv4_pseudo_transport_checksum(ip, 17, payload) == 0
                }
                _ => false,
            };
            if valid {
                flags |= RXD_STAT_TCPCS;
            }
        }
        if flags == 0 { RXD_STAT_IXSM } else { flags }
    }

    fn process_tx_ring<M: NvmeGuestMem, F: FnMut(&[u8])>(&mut self, mem: &mut M, on_tx: &mut F) {
        if (self.tctl & TCTL_EN) == 0 || !self.bus_master_enabled {
            return;
        }
        let count = self.tdlen / 16;
        if count == 0 || self.tdh >= count || self.tdt >= count {
            return;
        }
        let ring_base = (u64::from(self.tdbah) << 32) | u64::from(self.tdbal);
        let mut cause = 0u32;
        let mut steps = 0usize;

        while self.tdh != self.tdt && steps < MAX_TX_DESCS_PER_KICK {
            steps += 1;
            let desc_gpa = ring_base.wrapping_add(u64::from(self.tdh) * 16);
            let mut desc = [0u8; 16];
            if !mem.read_gpa(desc_gpa, &mut desc) {
                break;
            }
            let cmd = desc[11];
            let is_ext = (cmd & TXD_CMD_DEXT) != 0;
            let dtyp = (desc[10] >> 4) & 0x0F;

            if is_ext && dtyp == 0 {
                // Extended Context Descriptor
                let ctx = TxOffloadCtx {
                    ipcss: usize::from(desc[0]),
                    ipcso: usize::from(desc[1]),
                    ipcse: usize::from(u16::from_le_bytes([desc[2], desc[3]])),
                    tucss: usize::from(desc[4]),
                    tucso: usize::from(desc[5]),
                    tucse: usize::from(u16::from_le_bytes([desc[6], desc[7]])),
                    paylen: u32::from_le_bytes([desc[8], desc[9], desc[10] & 0x0F, 0]) as usize,
                    hdrlen: usize::from(desc[13]),
                    mss: usize::from(u16::from_le_bytes([desc[14], desc[15]])),
                    tcp: (cmd & TXD_CTX_TCP) != 0,
                    ip: (cmd & TXD_CTX_IP) != 0,
                    tse: (cmd & TXD_CTX_TSE) != 0,
                };
                if ctx.tse {
                    self.tx.tso_ctx = ctx;
                } else {
                    self.tx.ctx = ctx;
                }
            } else if is_ext && dtyp == 1 {
                // Extended Data Descriptor
                let addr = u64::from_le_bytes(desc[0..8].try_into().unwrap());
                let dtalen = u32::from_le_bytes([desc[8], desc[9], desc[10] & 0x0F, 0]) as usize;
                let popts = desc[13];
                if (cmd & TXD_CMD_TSE) != 0 {
                    self.tx.use_tso = true;
                }
                if (cmd & TXD_CMD_VLE) != 0 {
                    self.tx.vlan_needed = true;
                    self.tx.vlan_tag = u16::from_le_bytes([desc[14], desc[15]]);
                }
                self.tx.popts |= popts;
                self.append_tx_dma(mem, addr, dtalen);
                if (cmd & TXD_CMD_EOP) != 0 {
                    self.flush_tx_packet(on_tx);
                }
            } else {
                // Legacy TX Descriptor (`DEXT == 0`)
                let addr = u64::from_le_bytes(desc[0..8].try_into().unwrap());
                let len = usize::from(u16::from_le_bytes([desc[8], desc[9]]));
                if (cmd & TXD_CMD_IC) != 0 {
                    self.tx.legacy_ic = true;
                    self.tx.legacy_cso = usize::from(desc[10]);
                    self.tx.legacy_css = usize::from(desc[13]);
                }
                if (cmd & TXD_CMD_VLE) != 0 {
                    self.tx.vlan_needed = true;
                    self.tx.vlan_tag = u16::from_le_bytes([desc[14], desc[15]]);
                }
                self.append_tx_dma(mem, addr, len);
                if (cmd & TXD_CMD_EOP) != 0 {
                    self.flush_tx_packet(on_tx);
                }
            }

            if (cmd & (TXD_CMD_RS | TXD_CMD_RPS)) != 0 {
                desc[12] = (desc[12] | TXD_STAT_DD) & !0x0E;
                let _ = mem.write_gpa(desc_gpa + 12, &desc[12..13]);
                cause |= ICR_TXDW;
            }
            self.tdh += 1;
            if self.tdh == count {
                self.tdh = 0;
            }
        }

        if steps > 0 && self.tdh == self.tdt {
            cause |= ICR_TXQE;
        }
        if cause != 0 {
            self.raise_icr(cause);
        }
    }

    fn append_tx_dma<M: NvmeGuestMem>(&mut self, mem: &mut M, addr: u64, len: usize) {
        self.tx.append_dma(mem, addr, len);
    }

    fn flush_tx_packet<F: FnMut(&[u8])>(&mut self, on_tx: &mut F) {
        let raw_len = self.tx.buf_len;
        let use_tso = self.tx.use_tso;
        let popts = self.tx.popts;
        let vlan_needed = self.tx.vlan_needed;
        let vlan_tag = self.tx.vlan_tag;
        let legacy_ic = self.tx.legacy_ic;
        let legacy_css = self.tx.legacy_css;
        let legacy_cso = self.tx.legacy_cso;
        let ctx = self.tx.ctx;
        let tso_ctx = self.tx.tso_ctx;
        let Self {
            tx,
            tctl,
            vet,
            phy,
            stats,
            total_tx_frames,
            loopback_rx,
            loopback_pool,
            ..
        } = self;

        if raw_len < 14 {
            tx.reset_packet();
            return;
        }

        let psp = (*tctl & TCTL_PSP) != 0;
        let loopback = (phy[PHY_BMCR] & BMCR_LOOPBACK) != 0;
        let vet_u16 = *vet as u16;

        if use_tso
            && tso_ctx.tse
            && tso_ctx.mss > 0
            && tso_ctx.hdrlen >= 34
            && raw_len >= tso_ctx.hdrlen
        {
            let hdrlen = tso_ctx.hdrlen;
            let avail_payload = raw_len - hdrlen;
            let total_payload = if tso_ctx.paylen > 0 && tso_ctx.paylen <= avail_payload {
                tso_ctx.paylen
            } else {
                avail_payload
            };
            let mss = tso_ctx.mss.max(1);
            let mut offset = 0usize;
            let mut seg_idx = 0usize;
            ensure_scratch_cap(&mut tx.seg_buf, hdrlen + mss + 4);
            let raw = &tx.buf[..raw_len];
            while offset < total_payload || (total_payload == 0 && seg_idx == 0) {
                let chunk_len = (total_payload - offset).min(mss);
                let is_last = offset + chunk_len >= total_payload;
                tx.seg_buf.clear();
                tx.seg_buf.extend_from_slice(&raw[..hdrlen]);
                tx.seg_buf
                    .extend_from_slice(&raw[hdrlen + offset..hdrlen + offset + chunk_len]);

                let seg = &mut tx.seg_buf;
                if tso_ctx.ip && tso_ctx.ipcss + 20 <= seg.len() {
                    let ip_len = (seg.len() - tso_ctx.ipcss) as u16;
                    seg[tso_ctx.ipcss + 2..tso_ctx.ipcss + 4]
                        .copy_from_slice(&ip_len.to_be_bytes());
                    let id = u16::from_be_bytes([seg[tso_ctx.ipcss + 4], seg[tso_ctx.ipcss + 5]])
                        .wrapping_add(seg_idx as u16);
                    seg[tso_ctx.ipcss + 4..tso_ctx.ipcss + 6].copy_from_slice(&id.to_be_bytes());
                } else if !tso_ctx.ip && tso_ctx.ipcss + 40 <= seg.len() {
                    let pay_len = (seg.len() - tso_ctx.ipcss - 40) as u16;
                    seg[tso_ctx.ipcss + 4..tso_ctx.ipcss + 6]
                        .copy_from_slice(&pay_len.to_be_bytes());
                }

                let l4_len = seg.len().saturating_sub(tso_ctx.tucss) as u16;
                if tso_ctx.tcp && tso_ctx.tucss + 20 <= seg.len() {
                    let seq = u32::from_be_bytes([
                        seg[tso_ctx.tucss + 4],
                        seg[tso_ctx.tucss + 5],
                        seg[tso_ctx.tucss + 6],
                        seg[tso_ctx.tucss + 7],
                    ])
                    .wrapping_add(offset as u32);
                    seg[tso_ctx.tucss + 4..tso_ctx.tucss + 8].copy_from_slice(&seq.to_be_bytes());
                    if !is_last {
                        seg[tso_ctx.tucss + 13] &= !0x09; // Clear FIN & PSH on non-final segments
                    }
                    if seg_idx > 0 {
                        seg[tso_ctx.tucss + 13] &= !0x80; // Clear CWR after first segment
                    }
                } else if !tso_ctx.tcp && tso_ctx.tucss + 8 <= seg.len() {
                    seg[tso_ctx.tucss + 4..tso_ctx.tucss + 6]
                        .copy_from_slice(&l4_len.to_be_bytes());
                }

                if (popts & TXD_POPTS_TXSM) != 0 && tso_ctx.tucso + 2 <= seg.len() {
                    let mut ph = u32::from(u16::from_be_bytes([
                        seg[tso_ctx.tucso],
                        seg[tso_ctx.tucso + 1],
                    ])) + u32::from(l4_len);
                    while ph > 0xFFFF {
                        ph = (ph & 0xFFFF) + (ph >> 16);
                    }
                    seg[tso_ctx.tucso..tso_ctx.tucso + 2]
                        .copy_from_slice(&(ph as u16).to_be_bytes());
                    put_checksum(seg, tso_ctx.tucso, tso_ctx.tucss, tso_ctx.tucse);
                }
                if (popts & TXD_POPTS_IXSM) != 0 {
                    put_checksum(seg, tso_ctx.ipcso, tso_ctx.ipcss, tso_ctx.ipcse);
                }

                let frame_slice = if vlan_needed {
                    build_vlan_frame(&mut tx.emit_buf, seg, vet_u16, vlan_tag, psp)
                } else {
                    if psp && seg.len() < 60 {
                        seg.resize(60, 0);
                    }
                    seg.as_slice()
                };
                emit_tx_slice(
                    frame_slice,
                    stats,
                    total_tx_frames,
                    loopback,
                    loopback_rx,
                    loopback_pool,
                    on_tx,
                );
                offset += chunk_len;
                seg_idx += 1;
                if total_payload == 0 {
                    break;
                }
            }
            if seg_idx > 1 {
                stats[STAT_TSCTC] = stats[STAT_TSCTC].saturating_add(1);
            }
            tx.reset_packet();
            return;
        }

        let pkt_len = {
            let pkt = &mut tx.buf[..raw_len];
            if legacy_ic {
                put_checksum(pkt, legacy_cso, legacy_css, 0);
            } else {
                if (popts & TXD_POPTS_TXSM) != 0 {
                    put_checksum(pkt, ctx.tucso, ctx.tucss, ctx.tucse);
                }
                if (popts & TXD_POPTS_IXSM) != 0 {
                    put_checksum(pkt, ctx.ipcso, ctx.ipcss, ctx.ipcse);
                }
            }
            raw_len
        };
        let frame_slice = if vlan_needed {
            build_vlan_frame(&mut tx.emit_buf, &tx.buf[..pkt_len], vet_u16, vlan_tag, psp)
        } else if psp && pkt_len < 60 {
            ensure_scratch_len(&mut tx.buf, 60);
            tx.buf[pkt_len..60].fill(0);
            &tx.buf[..60]
        } else {
            &tx.buf[..pkt_len]
        };
        emit_tx_slice(
            frame_slice,
            stats,
            total_tx_frames,
            loopback,
            loopback_rx,
            loopback_pool,
            on_tx,
        );
        tx.reset_packet();
    }

    fn record_rx_stats(&mut self, dst: &[u8; 6], wire_bytes: usize) {
        self.stats[STAT_TPR] = self.stats[STAT_TPR].saturating_add(1);
        self.stats[STAT_GPRC] = self.stats[STAT_GPRC].saturating_add(1);
        let b = wire_bytes as u64;
        add_stat64(&mut self.stats, STAT_TORL, STAT_TORH, b);
        add_stat64(&mut self.stats, STAT_GORCL, STAT_GORCH, b);
        if *dst == [0xFF; 6] {
            self.stats[STAT_BPRC] = self.stats[STAT_BPRC].saturating_add(1);
        } else if (dst[0] & 1) != 0 {
            self.stats[STAT_MPRC] = self.stats[STAT_MPRC].saturating_add(1);
        }
    }
}

fn build_vlan_frame<'a>(
    emit_buf: &'a mut Vec<u8>,
    pkt: &[u8],
    vet: u16,
    vlan_tag: u16,
    psp: bool,
) -> &'a [u8] {
    let target_len = (pkt.len() + 4).max(if psp { 60 } else { 0 });
    ensure_scratch_cap(emit_buf, target_len);
    emit_buf.clear();
    emit_buf.extend_from_slice(&pkt[..12]);
    emit_buf.extend_from_slice(&vet.to_be_bytes());
    emit_buf.extend_from_slice(&vlan_tag.to_be_bytes());
    emit_buf.extend_from_slice(&pkt[12..]);
    if psp && emit_buf.len() < 60 {
        emit_buf.resize(60, 0);
    }
    emit_buf.as_slice()
}

fn emit_tx_slice<F: FnMut(&[u8])>(
    frame: &[u8],
    stats: &mut [u32; 64],
    total_tx_frames: &mut u64,
    loopback: bool,
    loopback_rx: &mut VecDeque<Vec<u8>>,
    loopback_pool: &mut Vec<Vec<u8>>,
    on_tx: &mut F,
) {
    *total_tx_frames = total_tx_frames.saturating_add(1);
    record_tx_stats(stats, frame);
    if loopback {
        let mut owned = if loopback_rx.len() >= MAX_LOOPBACK_FRAMES {
            loopback_rx.pop_front().unwrap_or_default()
        } else {
            loopback_pool.pop().unwrap_or_default()
        };
        owned.clear();
        owned.extend_from_slice(frame);
        loopback_rx.push_back(owned);
    } else {
        on_tx(frame);
    }
}

fn add_stat64(stats: &mut [u32; 64], lo_idx: usize, hi_idx: usize, add: u64) {
    let cur = u64::from(stats[lo_idx]) | (u64::from(stats[hi_idx]) << 32);
    let next = cur.saturating_add(add);
    stats[lo_idx] = next as u32;
    stats[hi_idx] = (next >> 32) as u32;
}

fn record_tx_stats(stats: &mut [u32; 64], frame: &[u8]) {
    stats[STAT_TPT] = stats[STAT_TPT].saturating_add(1);
    stats[STAT_GPTC] = stats[STAT_GPTC].saturating_add(1);
    let wire_bytes = (frame.len() + 4) as u64;
    add_stat64(stats, STAT_TOTL, STAT_TOTH, wire_bytes);
    add_stat64(stats, STAT_GOTCL, STAT_GOTCH, wire_bytes);
    if frame.len() >= 6 {
        if frame[..6] == [0xFF; 6] {
            stats[STAT_BPTC] = stats[STAT_BPTC].saturating_add(1);
        } else if (frame[0] & 1) != 0 {
            stats[STAT_MPTC] = stats[STAT_MPTC].saturating_add(1);
        }
    }
}

fn ones_complement_sum(data: &[u8]) -> u64 {
    let mut sum = 0u128;
    let (chunks, rem) = data.as_chunks::<8>();
    for c in chunks {
        sum += u128::from(u64::from_be_bytes(*c));
    }
    let (pairs, tail) = rem.as_chunks::<2>();
    for p in pairs {
        sum += u128::from(u16::from_be_bytes(*p));
    }
    if let [b] = tail {
        sum += u128::from(u16::from_be_bytes([*b, 0]));
    }
    while sum > 0xFFFF_FFFF_FFFF_FFFF {
        sum = (sum & 0xFFFF_FFFF_FFFF_FFFF) + (sum >> 64);
    }
    sum as u64
}

fn fold_ones_complement(mut sum: u64) -> u16 {
    while sum > 0xFFFF {
        sum = (sum & 0xFFFF) + (sum >> 16);
    }
    !(sum as u16)
}

fn ipv4_pseudo_transport_checksum(ip: &[u8], proto: u8, payload: &[u8]) -> u16 {
    let mut sum = ones_complement_sum(payload);
    sum += u64::from(u16::from_be_bytes([ip[12], ip[13]]));
    sum += u64::from(u16::from_be_bytes([ip[14], ip[15]]));
    sum += u64::from(u16::from_be_bytes([ip[16], ip[17]]));
    sum += u64::from(u16::from_be_bytes([ip[18], ip[19]]));
    sum += u64::from(proto);
    sum += payload.len() as u64;
    fold_ones_complement(sum)
}

// Computes the Intel 8254x hardware checksum insertion over `data[css..end]` (inclusive of `cse`
// when `cse != 0`) and stores the inverted non-zero 16-bit result at `data[cso..cso + 2]`.
fn put_checksum(data: &mut [u8], cso: usize, css: usize, cse: usize) {
    let end = if cse != 0 && cse < data.len() {
        cse + 1
    } else {
        data.len()
    };
    if css >= end || cso + 2 > end {
        return;
    }
    let mut ck = fold_ones_complement(ones_complement_sum(&data[css..end]));
    if ck == 0 {
        ck = 0xFFFF;
    }
    data[cso..cso + 2].copy_from_slice(&ck.to_be_bytes());
}

// Builds a 64-word Intel 82540EM EEPROM image consistent with 32-bit PCI BARs (`BAR32=1`,
// `IOSup=1`), Subsys `8086:001E`, Device `8086:100E`, `mac`, and exact `0xBABA` checksum.
fn build_eeprom(mac: [u8; 6]) -> [u16; 64] {
    let mut e = [
        0x0000,
        0x0000,
        0x0000,
        0x0000,
        0xFFFF,
        0x0000,
        0x0000,
        0x0000,
        0x3000,
        0x1000,
        0x6403,
        E1000_SUBSYS_DEVICE_ID,
        E1000_SUBSYS_VENDOR_ID,
        E1000_DEVICE_ID,
        E1000_VENDOR_ID,
        0x3040,
        0x0008,
        0x2000,
        0x7E14,
        0x0048,
        0x1000,
        0x00D8,
        0x0000,
        0x2700,
        0x6CC9,
        0x3150,
        0x0722,
        0x040B,
        0x0984,
        0x0000,
        0xC000,
        0x0706,
        0x1008,
        0x0000,
        0x0F04,
        0x7FFF,
        0x4D01,
        0xFFFF,
        0xFFFF,
        0xFFFF,
        0xFFFF,
        0xFFFF,
        0xFFFF,
        0xFFFF,
        0xFFFF,
        0xFFFF,
        0xFFFF,
        0xFFFF,
        0x0100,
        0x4000,
        0x121C,
        0xFFFF,
        0xFFFF,
        0xFFFF,
        0xFFFF,
        0xFFFF,
        0xFFFF,
        0xFFFF,
        0xFFFF,
        0xFFFF,
        0xFFFF,
        0xFFFF,
        0xFFFF,
        0x0000,
    ];
    e[0] = u16::from_le_bytes([mac[0], mac[1]]);
    e[1] = u16::from_le_bytes([mac[2], mac[3]]);
    e[2] = u16::from_le_bytes([mac[4], mac[5]]);
    let sum = e[..63].iter().fold(0u16, |acc, &w| acc.wrapping_add(w));
    e[63] = E1000_EEPROM_CHECKSUM.wrapping_sub(sum);
    e
}

/// Computes standard IEEE 802.3 Ethernet CRC-32 (FCS).
pub fn ethernet_crc32(data: &[u8]) -> u32 {
    crate::block_volume::crc32_ieee(data)
}

impl VirtualE1000 {
    /// Serializes Intel 82540EM register, EEPROM, PHY, filter, and RX/TX descriptor-ring state
    /// directly into caller buffer `out` with zero allocations once capacity fits.
    pub fn encode_snapshot_into(&self, out: &mut Vec<u8>) {
        out.clear();
        let needed = 2048usize;
        if out.capacity() < needed {
            out.reserve(needed - out.capacity());
        }
        let put_ctx = |buf: &mut Vec<u8>, c: &TxOffloadCtx| {
            buf.extend_from_slice(&(c.ipcss as u32).to_le_bytes());
            buf.extend_from_slice(&(c.ipcso as u32).to_le_bytes());
            buf.extend_from_slice(&(c.ipcse as u32).to_le_bytes());
            buf.extend_from_slice(&(c.tucss as u32).to_le_bytes());
            buf.extend_from_slice(&(c.tucso as u32).to_le_bytes());
            buf.extend_from_slice(&(c.tucse as u32).to_le_bytes());
            buf.extend_from_slice(&(c.paylen as u32).to_le_bytes());
            buf.extend_from_slice(&(c.hdrlen as u32).to_le_bytes());
            buf.extend_from_slice(&(c.mss as u32).to_le_bytes());
            buf.push(u8::from(c.ip));
            buf.push(u8::from(c.tcp));
            buf.push(u8::from(c.tse));
        };
        out.extend_from_slice(&self.mac);
        for &word in &self.eeprom {
            out.extend_from_slice(&word.to_le_bytes());
        }
        out.push(u8::from(self.link_up));
        out.push(u8::from(self.bus_master_enabled));
        out.extend_from_slice(&self.ioaddr.to_le_bytes());
        for &reg in &[
            self.ctrl,
            self.ctrl_ext,
            self.eecd,
            self.eerd,
            self.mdic,
            self.fcal,
            self.fcah,
            self.fct,
            self.fcttv,
            self.vet,
            self.fcrtl,
            self.fcrth,
            self.ledctl,
            self.pba,
            self.wuc,
            self.wufc,
            self.wus,
            self.manc,
            self.swsm,
            self.icr,
            self.itr,
            self.ims,
            self.rctl,
            self.rdbal,
            self.rdbah,
            self.rdlen,
            self.rdh,
            self.rdt,
            self.rdtr,
            self.rxdctl,
            self.radv,
            self.rsrpd,
            self.rxcsum,
            self.tctl,
            self.tipg,
            self.tdbal,
            self.tdbah,
            self.tdlen,
            self.tdh,
            self.tdt,
            self.tidv,
            self.txdctl,
            self.tadv,
        ] {
            out.extend_from_slice(&reg.to_le_bytes());
        }
        match self.eecd_phase {
            EecdPhase::Idle => out.push(0),
            EecdPhase::Cmd { bits, val } => {
                out.push(1);
                out.push(bits);
                out.extend_from_slice(&val.to_le_bytes());
            }
            EecdPhase::ReadOut { word, bit_idx } => {
                out.push(2);
                out.extend_from_slice(&word.to_le_bytes());
                out.push(bit_idx);
            }
        }
        out.push(u8::from(self.eecd_do));
        for &word in &self.phy {
            out.extend_from_slice(&word.to_le_bytes());
        }
        for &reg in &self.ral {
            out.extend_from_slice(&reg.to_le_bytes());
        }
        for &reg in &self.rah {
            out.extend_from_slice(&reg.to_le_bytes());
        }
        for &reg in &self.mta {
            out.extend_from_slice(&reg.to_le_bytes());
        }
        for &reg in &self.vfta {
            out.extend_from_slice(&reg.to_le_bytes());
        }
        for &reg in &self.stats {
            out.extend_from_slice(&reg.to_le_bytes());
        }
        put_ctx(out, &self.tx.ctx);
        put_ctx(out, &self.tx.tso_ctx);
        out.extend_from_slice(&self.total_tx_frames.to_le_bytes());
        out.extend_from_slice(&self.total_rx_frames.to_le_bytes());
    }

    /// Serializes Intel 82540EM register, EEPROM, PHY, filter, and RX/TX descriptor-ring state.
    pub fn encode_snapshot(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(2048);
        self.encode_snapshot_into(&mut out);
        out
    }

    /// Restores a [`VirtualE1000`] NIC from bytes produced by [`Self::encode_snapshot`].
    pub fn decode_snapshot(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = BinReader::new(bytes);
        let take_ctx = |r: &mut BinReader<'_>| -> Result<TxOffloadCtx, &'static str> {
            Ok(TxOffloadCtx {
                ipcss: r.take_u32()? as usize,
                ipcso: r.take_u32()? as usize,
                ipcse: r.take_u32()? as usize,
                tucss: r.take_u32()? as usize,
                tucso: r.take_u32()? as usize,
                tucse: r.take_u32()? as usize,
                paylen: r.take_u32()? as usize,
                hdrlen: r.take_u32()? as usize,
                mss: r.take_u32()? as usize,
                ip: r.take_bool()?,
                tcp: r.take_bool()?,
                tse: r.take_bool()?,
            })
        };
        let mac = r.take_array::<6>()?;
        let mut eeprom = [0u16; 64];
        for w in &mut eeprom {
            *w = r.take_u16()?;
        }
        let link_up = r.take_bool()?;
        let bus_master_enabled = r.take_bool()?;
        let ioaddr = r.take_u32()?;
        let ctrl = r.take_u32()?;
        let ctrl_ext = r.take_u32()?;
        let eecd = r.take_u32()?;
        let eerd = r.take_u32()?;
        let mdic = r.take_u32()?;
        let fcal = r.take_u32()?;
        let fcah = r.take_u32()?;
        let fct = r.take_u32()?;
        let fcttv = r.take_u32()?;
        let vet = r.take_u32()?;
        let fcrtl = r.take_u32()?;
        let fcrth = r.take_u32()?;
        let ledctl = r.take_u32()?;
        let pba = r.take_u32()?;
        let wuc = r.take_u32()?;
        let wufc = r.take_u32()?;
        let wus = r.take_u32()?;
        let manc = r.take_u32()?;
        let swsm = r.take_u32()?;
        let icr = r.take_u32()?;
        let itr = r.take_u32()?;
        let ims = r.take_u32()?;
        let rctl = r.take_u32()?;
        let rdbal = r.take_u32()?;
        let rdbah = r.take_u32()?;
        let rdlen = r.take_u32()?;
        let rdh = r.take_u32()?;
        let rdt = r.take_u32()?;
        let rdtr = r.take_u32()?;
        let rxdctl = r.take_u32()?;
        let radv = r.take_u32()?;
        let rsrpd = r.take_u32()?;
        let rxcsum = r.take_u32()?;
        let tctl = r.take_u32()?;
        let tipg = r.take_u32()?;
        let tdbal = r.take_u32()?;
        let tdbah = r.take_u32()?;
        let tdlen = r.take_u32()?;
        let tdh = r.take_u32()?;
        let tdt = r.take_u32()?;
        let tidv = r.take_u32()?;
        let txdctl = r.take_u32()?;
        let tadv = r.take_u32()?;
        let eecd_phase = match r.take_u8()? {
            0 => EecdPhase::Idle,
            1 => EecdPhase::Cmd {
                bits: r.take_u8()?,
                val: r.take_u16()?,
            },
            2 => EecdPhase::ReadOut {
                word: r.take_u16()?,
                bit_idx: r.take_u8()?,
            },
            _ => return Err("invalid e1000 eecd_phase in snapshot"),
        };
        let eecd_do = r.take_bool()?;
        let mut phy = [0u16; 32];
        for w in &mut phy {
            *w = r.take_u16()?;
        }
        let mut ral = [0u32; 16];
        for v in &mut ral {
            *v = r.take_u32()?;
        }
        let mut rah = [0u32; 16];
        let mut ra_valid_mask = 0u16;
        for (idx, v) in rah.iter_mut().enumerate() {
            let val = r.take_u32()?;
            *v = val;
            if (val & (1 << 31)) != 0 {
                ra_valid_mask |= 1u16 << idx;
            }
        }
        let mut mta = [0u32; 128];
        for v in &mut mta {
            *v = r.take_u32()?;
        }
        let mut vfta = [0u32; 128];
        for v in &mut vfta {
            *v = r.take_u32()?;
        }
        let mut stats = [0u32; 64];
        for v in &mut stats {
            *v = r.take_u32()?;
        }
        let tx = TxAssembler {
            ctx: take_ctx(&mut r)?,
            tso_ctx: take_ctx(&mut r)?,
            ..TxAssembler::default()
        };
        let total_tx_frames = r.take_u64()?;
        let total_rx_frames = r.take_u64()?;
        r.finish()?;
        Ok(Self {
            mac,
            eeprom,
            link_up,
            bus_master_enabled,
            ioaddr,
            ctrl,
            ctrl_ext,
            eecd,
            eecd_phase,
            eecd_do,
            eerd,
            mdic,
            phy,
            fcal,
            fcah,
            fct,
            fcttv,
            vet,
            fcrtl,
            fcrth,
            ledctl,
            pba,
            wuc,
            wufc,
            wus,
            manc,
            swsm,
            icr,
            itr,
            ims,
            rctl,
            rdbal,
            rdbah,
            rdlen,
            rdh,
            rdt,
            rdtr,
            rxdctl,
            radv,
            rsrpd,
            rxcsum,
            tctl,
            tipg,
            tdbal,
            tdbah,
            tdlen,
            tdh,
            tdt,
            tidv,
            txdctl,
            tadv,
            ral,
            rah,
            ra_valid_mask,
            mta,
            vfta,
            stats,
            tx,
            loopback_rx: VecDeque::new(),
            loopback_pool: Vec::new(),
            total_tx_frames,
            total_rx_frames,
            rx_refilled: false,
            line: false,
            line_free_ns: 0,
            total_irqs: 0,
        })
    }
}
