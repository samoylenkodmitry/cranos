//! Isolated Ring-3 Intel 82576 (`igb`, `8086:10C9`) PCIe Gigabit Ethernet NIC driver
//! (Track F Stage 4i, extends #2 and #173).
//!
//! Operates strictly inside Ring-3 using mediated `SYS_DRV_OP` capabilities (`PciMmio` BAR0,
//! 4 KiB-isolated `PciDma` IOVA space, and physical `PciIrq` MSI) with zero raw physical
//! addresses and zero Ring-0 assumptions.

use core::arch::asm;

use cranos_runtime::driver_sdk::{
    DRV_OP_IRQ_POLL, GrantInfoEntry, IGB_DESC_WIRE_LEN, IgbRxDesc, IgbRxVerdict, IgbTxDesc,
    PciDmaInfo,
};
use cranos_runtime::driver_service::{SVC_IPC_HDR_LEN, SVC_MAX_PAYLOAD_LEN};
use cranos_runtime::ld_userdrv_zygote_hotpath::{
    IgbInfoView, write_drv_rc_err_into, write_igb_info_into, write_mac_colon_hex_into,
};

use crate::virtio_pci::{dma_read_inline, dma_write_inline, svc_poll_into, svc_reply_inline};
use crate::{pci_dma_info, pci_mmio_read, pci_mmio_write, sys};

// Intel 82576 (igb) BAR0 MMIO register offsets.
const IGB_CTRL: u32 = 0x0000;
const IGB_STATUS: u32 = 0x0008;
const IGB_CTRL_EXT: u32 = 0x0018;
const IGB_MDIC: u32 = 0x0020;
const IGB_ICR: u32 = 0x00C0;
const IGB_IMS: u32 = 0x00D0;
const IGB_IMC: u32 = 0x00D8;
const IGB_RCTL: u32 = 0x0100;
const IGB_TCTL: u32 = 0x0400;
const IGB_GPIE: u32 = 0x1514;
const IGB_EIMS: u32 = 0x1524;
const IGB_EIMC: u32 = 0x1528;
const IGB_EICR: u32 = 0x1580;
const IGB_IVAR0: u32 = 0x1700;
const IGB_IVAR_MISC: u32 = 0x1740;

// Queue 0 RX/TX descriptor ring registers (legacy 0x2800 / 0x3800 block).
const IGB_RDBAL0: u32 = 0x2800;
const IGB_RDBAH0: u32 = 0x2804;
const IGB_RDLEN0: u32 = 0x2808;
const IGB_SRRCTL0: u32 = 0x280C;
const IGB_RDH0: u32 = 0x2810;
const IGB_RDT0: u32 = 0x2818;
const IGB_RXDCTL0: u32 = 0x2828;

const IGB_TDBAL0: u32 = 0x3800;
const IGB_TDBAH0: u32 = 0x3804;
const IGB_TDLEN0: u32 = 0x3808;
const IGB_TDH0: u32 = 0x3810;
const IGB_TDT0: u32 = 0x3818;
const IGB_TXDCTL0: u32 = 0x3828;

const IGB_RAL0: u32 = 0x5400;
const IGB_RAH0: u32 = 0x5404;

// Control/status bits.
const CTRL_SLU: u64 = 1 << 6;
const CTRL_RST: u64 = 1 << 26;
const STATUS_LU: u64 = 1 << 1;
const RCTL_EN: u64 = 1 << 1;
const RCTL_BAM: u64 = 1 << 15;
const RCTL_SECRC: u64 = 1 << 26;
const TCTL_EN: u64 = 1 << 1;
const TCTL_PSP: u64 = 1 << 3;
const TCTL_CT_DEFAULT: u64 = 0x0F << 4;
const TCTL_COLD_FULL_DUPLEX: u64 = 0x3F << 12;
const QDCTL_ENABLE: u64 = 1 << 25;
const IMS_TXDW: u64 = 1 << 0;
const IMS_RXT0: u64 = 1 << 7;
const SRRCTL_BSIZE_2K_ADV_ONEBUF: u64 = (1 << 25) | 2; // 2 KiB packet buffer, DESCTYPE=1 (82576 Advanced 1-buffer)

// Legacy TX command flags.
const TX_CMD_EOP_IFCS_RS: u8 = 0x01 | 0x02 | 0x08;

// 4 KiB-isolated 64 KiB DMA buffer layout (zero HPAs ever exposed to Ring-3).
const MIN_IGB_DMA_BYTES: u64 = 65_536;
const RING_LEN: usize = 8;
const DESC_BYTES: usize = IGB_DESC_WIRE_LEN;
const RING_BYTES: usize = RING_LEN * DESC_BYTES; // 128 B (128-byte aligned requirement)
const TX_RING_OFF: u32 = 0x0000;
const RX_RING_OFF: u32 = 0x1000;
const BUF_STRIDE: u32 = 2048;
const TX_BUFS_OFF: u32 = 0x2000;
const RX_BUFS_OFF: u32 = 0x6000;
const MAX_ETH_FRAME: usize = 1514;
const MIN_ETH_FRAME: usize = 14;
static ZERO_RING: [u8; RING_BYTES] = [0u8; RING_BYTES];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NicError {
    // Descriptor ring ownership is verified consistent (unchanged or fully rearmed); caller may
    // report the error to the IPC client and keep serving on the same daemon instance.
    Recoverable(i32),
    // Hardware or descriptor ring ownership is uncertain (e.g., TX DD timeout, missing MSI,
    // DMA/MMIO write failure, or unterminated RX fragment); caller must exit immediately so the
    // kernel supervisor tears down grants and resets hardware via PCIe FLR before restart.
    Fatal(i32),
}

impl NicError {
    const fn code(self) -> i32 {
        match self {
            Self::Recoverable(c) | Self::Fatal(c) => c,
        }
    }
}

struct IgbNic {
    mmio_h: u64,
    dma_h: u64,
    irq_h: u64,
    info: PciDmaInfo,
    mac: [u8; 6],
    tx_tail: usize,
    rx_next: usize,
    tx_frames: u64,
    rx_frames: u64,
    total_irqs: u64,
}

impl IgbNic {
    fn read_mac(mmio_h: u64) -> Result<[u8; 6], i32> {
        let ral = pci_mmio_read(mmio_h, IGB_RAL0, 4).map_err(|_| 170)? as u32;
        let rah = pci_mmio_read(mmio_h, IGB_RAH0, 4).map_err(|_| 171)? as u32;
        if (rah & 0x8000_0000) == 0 {
            eprintln!("igb RAH0 AV bit not set: ral={ral:#010x} rah={rah:#010x}");
            return Err(172);
        }
        let mac = [
            (ral & 0xFF) as u8,
            ((ral >> 8) & 0xFF) as u8,
            ((ral >> 16) & 0xFF) as u8,
            ((ral >> 24) & 0xFF) as u8,
            (rah & 0xFF) as u8,
            ((rah >> 8) & 0xFF) as u8,
        ];
        if mac == [0; 6] || mac == [0xFF; 6] {
            eprintln!("igb invalid MAC in RAL0/RAH0: {mac:02x?}");
            return Err(173);
        }
        Ok(mac)
    }

    fn init(mmio_h: u64, dma_h: u64, irq_h: u64) -> Result<Self, i32> {
        let info = pci_dma_info(dma_h).map_err(|e| {
            eprintln!("igb pci_dma_info failed: {e}");
            174
        })?;
        if info.mapped_bytes < MIN_IGB_DMA_BYTES
            || info.iova_base.checked_add(info.mapped_bytes).is_none()
        {
            eprintln!(
                "igb invalid DMA window iova={:#x} bytes={} (need >= {MIN_IGB_DMA_BYTES})",
                info.iova_base, info.mapped_bytes
            );
            return Err(175);
        }
        let mac_before = Self::read_mac(mmio_h)?;

        let st_initial = pci_mmio_read(mmio_h, IGB_STATUS, 4).unwrap_or(0);
        // Mask interrupts before MAC reset.
        if pci_mmio_write(mmio_h, IGB_IMC, 4, 0xFFFF_FFFF) != 0
            || pci_mmio_write(mmio_h, IGB_EIMC, 4, 0xFFFF_FFFF) != 0
        {
            return Err(176);
        }
        let _ = pci_mmio_read(mmio_h, IGB_ICR, 4);
        let _ = pci_mmio_write(mmio_h, IGB_EICR, 4, 0xFFFF_FFFF);
        let _ = sys::drv_op(irq_h, DRV_OP_IRQ_POLL, 0, 0);

        // Software reset MAC (leaves PCI config space + kernel-programmed MSI intact).
        // Fail closed before programming any DMA rings if CTRL.RST never clears.
        let ctrl = pci_mmio_read(mmio_h, IGB_CTRL, 4).map_err(|_| 177)?;
        if pci_mmio_write(mmio_h, IGB_CTRL, 4, ctrl | CTRL_RST) != 0 {
            return Err(178);
        }
        let mut rst_cleared = false;
        let rst_start = sys::clock_nanos();
        while sys::clock_nanos().saturating_sub(rst_start) < 100_000_000 {
            match pci_mmio_read(mmio_h, IGB_CTRL, 4) {
                Ok(cur) if (cur & CTRL_RST) == 0 => {
                    rst_cleared = true;
                    break;
                }
                Ok(_) => core::hint::spin_loop(),
                Err(_) => return Err(178),
            }
        }
        if !rst_cleared {
            eprintln!("igb CTRL.RST did not clear within 100 ms");
            return Err(178);
        }
        if pci_mmio_write(mmio_h, IGB_IMC, 4, 0xFFFF_FFFF) != 0
            || pci_mmio_write(mmio_h, IGB_EIMC, 4, 0xFFFF_FFFF) != 0
        {
            return Err(179);
        }
        // Assert DRV_LOAD in CTRL_EXT and SLU in CTRL, then restart copper PHY auto-negotiation
        // via MDIC (PHY 1, BMCR reg 0: ANENABLE | ANRESTART | FULLDUPLEX | 1000M = 0x1340).
        let ctrl_ext = pci_mmio_read(mmio_h, IGB_CTRL_EXT, 4).unwrap_or(0);
        let _ = pci_mmio_write(mmio_h, IGB_CTRL_EXT, 4, ctrl_ext | (1 << 28));
        let post_ctrl = pci_mmio_read(mmio_h, IGB_CTRL, 4).map_err(|_| 180)?;
        if pci_mmio_write(mmio_h, IGB_CTRL, 4, (post_ctrl & !CTRL_RST) | CTRL_SLU) != 0 {
            return Err(181);
        }
        let mdic_cmd: u64 = (1 << 26) | (1 << 21) | 0x1340;
        let _ = pci_mmio_write(mmio_h, IGB_MDIC, 4, mdic_cmd);
        let mdic_start = sys::clock_nanos();
        while sys::clock_nanos().saturating_sub(mdic_start) < 50_000_000 {
            if let Ok(m) = pci_mmio_read(mmio_h, IGB_MDIC, 4)
                && (m & (1 << 28)) != 0
            {
                break;
            }
            core::hint::spin_loop();
        }
        // Wait for PHY auto-negotiation / link-up (`STATUS.LU`) after reset/FLR before transmitting
        // so peer replies are never dropped while link training finishes.
        let link_start = sys::clock_nanos();
        while sys::clock_nanos().saturating_sub(link_start) < 2_000_000_000 {
            if let Ok(st) = pci_mmio_read(mmio_h, IGB_STATUS, 4)
                && (st & STATUS_LU) != 0
            {
                break;
            }
            core::hint::spin_loop();
        }
        let st_after = pci_mmio_read(mmio_h, IGB_STATUS, 4).unwrap_or(0);
        if (st_after & STATUS_LU) == 0 {
            eprintln!("igb link still down: st_init={st_initial:#x} st_after={st_after:#x}");
        }
        let mac = Self::read_mac(mmio_h).unwrap_or(mac_before);

        // Initialize 8-slot TX & RX descriptor rings inside the 4 KiB-isolated IOVA span.
        if dma_write_inline(dma_h, TX_RING_OFF, &ZERO_RING) != RING_BYTES as i64 {
            return Err(182);
        }
        let mut rx_ring = [0u8; RING_BYTES];
        for i in 0..RING_LEN {
            let buf_iova = info.iova_base + u64::from(RX_BUFS_OFF + (i as u32) * BUF_STRIDE);
            rx_ring[i * DESC_BYTES..i * DESC_BYTES + 8].copy_from_slice(&buf_iova.to_le_bytes());
        }
        if dma_write_inline(dma_h, RX_RING_OFF, &rx_ring) != RING_BYTES as i64 {
            return Err(183);
        }

        // Program RX queue 0 (82576 Advanced 1-buffer 16-byte descriptors, 2 KiB buffers, strip CRC).
        let rx_ring_iova = info.iova_base + u64::from(RX_RING_OFF);
        if pci_mmio_write(mmio_h, IGB_RCTL, 4, 0) != 0
            || pci_mmio_write(mmio_h, IGB_RDBAL0, 4, rx_ring_iova & 0xFFFF_FFFF) != 0
            || pci_mmio_write(mmio_h, IGB_RDBAH0, 4, rx_ring_iova >> 32) != 0
            || pci_mmio_write(mmio_h, IGB_RDLEN0, 4, RING_BYTES as u64) != 0
            || pci_mmio_write(mmio_h, IGB_SRRCTL0, 4, SRRCTL_BSIZE_2K_ADV_ONEBUF) != 0
            || pci_mmio_write(mmio_h, IGB_RDH0, 4, 0) != 0
            || pci_mmio_write(mmio_h, IGB_RDT0, 4, 0) != 0
            || pci_mmio_write(mmio_h, IGB_RXDCTL0, 4, QDCTL_ENABLE) != 0
        {
            return Err(184);
        }
        if !Self::wait_q_enabled(mmio_h, IGB_RXDCTL0) {
            eprintln!("igb RXDCTL0 ENABLE did not latch");
            return Err(185);
        }
        if pci_mmio_write(mmio_h, IGB_RCTL, 4, RCTL_EN | RCTL_BAM | RCTL_SECRC) != 0
            || pci_mmio_write(mmio_h, IGB_RDT0, 4, (RING_LEN - 1) as u64) != 0
        {
            return Err(186);
        }

        // Program TX queue 0 (legacy 16-byte descriptors, pad short packets).
        let tx_ring_iova = info.iova_base + u64::from(TX_RING_OFF);
        if pci_mmio_write(mmio_h, IGB_TCTL, 4, 0) != 0
            || pci_mmio_write(mmio_h, IGB_TDBAL0, 4, tx_ring_iova & 0xFFFF_FFFF) != 0
            || pci_mmio_write(mmio_h, IGB_TDBAH0, 4, tx_ring_iova >> 32) != 0
            || pci_mmio_write(mmio_h, IGB_TDLEN0, 4, RING_BYTES as u64) != 0
            || pci_mmio_write(mmio_h, IGB_TDH0, 4, 0) != 0
            || pci_mmio_write(mmio_h, IGB_TDT0, 4, 0) != 0
            || pci_mmio_write(mmio_h, IGB_TXDCTL0, 4, QDCTL_ENABLE) != 0
        {
            return Err(187);
        }
        if !Self::wait_q_enabled(mmio_h, IGB_TXDCTL0) {
            eprintln!("igb TXDCTL0 ENABLE did not latch");
            return Err(188);
        }
        if pci_mmio_write(
            mmio_h,
            IGB_TCTL,
            4,
            TCTL_EN | TCTL_PSP | TCTL_CT_DEFAULT | TCTL_COLD_FULL_DUPLEX,
        ) != 0
        {
            return Err(189);
        }

        // Route TX0 + RX0 interrupts to single-vector PCI MSI (GPIE.Multiple_MSIX = 0).
        if pci_mmio_write(mmio_h, IGB_GPIE, 4, 0) != 0
            || pci_mmio_write(mmio_h, IGB_IVAR0, 4, 0x0000_8080) != 0
            || pci_mmio_write(mmio_h, IGB_IVAR_MISC, 4, 0x0000_8080) != 0
            || pci_mmio_write(mmio_h, IGB_EIMS, 4, 0x8000_0001) != 0
            || pci_mmio_write(mmio_h, IGB_IMS, 4, IMS_TXDW | IMS_RXT0) != 0
        {
            return Err(190);
        }
        let _ = pci_mmio_read(mmio_h, IGB_ICR, 4);
        let _ = pci_mmio_write(mmio_h, IGB_EICR, 4, 0xFFFF_FFFF);
        let _ = sys::drv_op(irq_h, DRV_OP_IRQ_POLL, 0, 0);

        Ok(Self {
            mmio_h,
            dma_h,
            irq_h,
            info,
            mac,
            tx_tail: 0,
            rx_next: 0,
            tx_frames: 0,
            rx_frames: 0,
            total_irqs: 0,
        })
    }

    fn wait_q_enabled(mmio_h: u64, reg: u32) -> bool {
        let start = sys::clock_nanos();
        while sys::clock_nanos().saturating_sub(start) < 100_000_000 {
            if let Ok(val) = pci_mmio_read(mmio_h, reg, 4)
                && (val & QDCTL_ENABLE) != 0
            {
                return true;
            }
            core::hint::spin_loop();
        }
        false
    }

    fn link_up(&self) -> bool {
        pci_mmio_read(self.mmio_h, IGB_STATUS, 4).is_ok_and(|st| (st & STATUS_LU) != 0)
    }

    fn drain_msi_and_ack(&mut self) -> u32 {
        let rc = sys::drv_op(self.irq_h, DRV_OP_IRQ_POLL, 0, 0);
        let count = if rc > 0 { rc as u32 } else { 0 };
        if count > 0 {
            let _ = pci_mmio_read(self.mmio_h, IGB_ICR, 4);
            if let Ok(eicr) = pci_mmio_read(self.mmio_h, IGB_EICR, 4)
                && eicr != 0
            {
                let _ = pci_mmio_write(self.mmio_h, IGB_EICR, 4, eicr);
            }
            self.total_irqs = self.total_irqs.saturating_add(u64::from(count));
        }
        count
    }

    fn transmit_frame(&mut self, frame: &[u8]) -> Result<u32, NicError> {
        if frame.len() < MIN_ETH_FRAME || frame.len() > MAX_ETH_FRAME {
            return Err(NicError::Recoverable(191));
        }
        let slot = self.tx_tail;
        let buf_off = TX_BUFS_OFF + (slot as u32) * BUF_STRIDE;
        let buf_iova = self.info.iova_base + u64::from(buf_off);
        if dma_write_inline(self.dma_h, buf_off, frame) != frame.len() as i64 {
            return Err(NicError::Fatal(192));
        }
        let desc = IgbTxDesc::encode(buf_iova, frame.len() as u16, TX_CMD_EOP_IFCS_RS);
        let desc_off = TX_RING_OFF + (slot as u32) * (DESC_BYTES as u32);
        if dma_write_inline(self.dma_h, desc_off, &desc) != DESC_BYTES as i64 {
            return Err(NicError::Fatal(193));
        }
        // Advance software tail ONLY after the hardware doorbell (TDT0) write succeeds.
        let next_tail = (slot + 1) % RING_LEN;
        if pci_mmio_write(self.mmio_h, IGB_TDT0, 4, next_tail as u64) != 0 {
            return Err(NicError::Fatal(194));
        }
        self.tx_tail = next_tail;

        let start = sys::clock_nanos();
        let mut dd_seen = false;
        let mut irqs = 0u32;
        while sys::clock_nanos().saturating_sub(start) < 2_000_000_000 {
            irqs = irqs.saturating_add(self.drain_msi_and_ack());
            if !dd_seen {
                let mut cur = [0u8; DESC_BYTES];
                if dma_read_inline(self.dma_h, desc_off, &mut cur) != DESC_BYTES as i64 {
                    eprintln!("igb TX descriptor DMA read failed slot={slot}");
                    return Err(NicError::Fatal(195));
                }
                if IgbTxDesc::is_done(&cur) {
                    dd_seen = true;
                }
            }
            if dd_seen && irqs > 0 {
                self.tx_frames = self.tx_frames.saturating_add(1);
                return Ok(irqs);
            }
            core::hint::spin_loop();
        }
        if !dd_seen {
            eprintln!("igb TX DD timed out (slot={slot} irqs={irqs}); forcing FLR teardown");
            return Err(NicError::Fatal(195));
        }
        self.tx_frames = self.tx_frames.saturating_add(1);
        eprintln!("igb TX completed (DD=1) but MSI missing (slot={slot}); forcing FLR teardown");
        Err(NicError::Fatal(202))
    }

    fn rearm_rx_slot(&mut self, slot: usize) -> Result<(), NicError> {
        let desc_off = RX_RING_OFF + (slot as u32) * (DESC_BYTES as u32);
        let buf_off = RX_BUFS_OFF + (slot as u32) * BUF_STRIDE;
        let buf_iova = self.info.iova_base + u64::from(buf_off);
        let mut fresh = [0u8; DESC_BYTES];
        fresh[0..8].copy_from_slice(&buf_iova.to_le_bytes());
        if dma_write_inline(self.dma_h, desc_off, &fresh) != DESC_BYTES as i64 {
            return Err(NicError::Fatal(199));
        }
        if pci_mmio_write(self.mmio_h, IGB_RDT0, 4, slot as u64) != 0 {
            return Err(NicError::Fatal(200));
        }
        self.rx_next = (slot + 1) % RING_LEN;
        Ok(())
    }

    // Drains and re-arms continuation descriptors of a fragmented (`EOP == 0`) RX frame through
    // its terminal `EOP` descriptor. Escalates to `Fatal` if `EOP` does not arrive within the
    // ring bound / deadline or any DMA/MMIO re-arm step fails.
    fn drain_fragment_to_eop(&mut self, deadline_ns: u64) -> Result<(), NicError> {
        for _ in 0..RING_LEN {
            let slot = self.rx_next;
            let desc_off = RX_RING_OFF + (slot as u32) * (DESC_BYTES as u32);
            let mut desc_raw = [0u8; DESC_BYTES];
            loop {
                let _ = self.drain_msi_and_ack();
                if dma_read_inline(self.dma_h, desc_off, &mut desc_raw) != DESC_BYTES as i64 {
                    return Err(NicError::Fatal(198));
                }
                let Some(rx_desc) = IgbRxDesc::decode(&desc_raw) else {
                    return Err(NicError::Fatal(198));
                };
                if (rx_desc.status_err & IgbRxDesc::STAT_DD) != 0 {
                    self.rearm_rx_slot(slot)?;
                    if (rx_desc.status_err & IgbRxDesc::STAT_EOP) != 0 {
                        return Ok(());
                    }
                    break;
                }
                if sys::clock_nanos() >= deadline_ns {
                    eprintln!("igb fragmented RX did not reach EOP before deadline (slot={slot})");
                    return Err(NicError::Fatal(197));
                }
                core::hint::spin_loop();
            }
        }
        eprintln!("igb fragmented RX exceeded ring length without EOP");
        Err(NicError::Fatal(197))
    }

    fn receive_frame_into(
        &mut self,
        timeout_ms: u64,
        out: &mut [u8; MAX_ETH_FRAME],
    ) -> Result<(usize, u32), NicError> {
        let slot = self.rx_next;
        let desc_off = RX_RING_OFF + (slot as u32) * (DESC_BYTES as u32);
        let buf_off = RX_BUFS_OFF + (slot as u32) * BUF_STRIDE;

        let timeout_ns = timeout_ms.saturating_mul(1_000_000);
        let start = sys::clock_nanos();
        let deadline = start.saturating_add(timeout_ns);
        let mut irqs = 0u32;
        let mut desc_raw = [0u8; DESC_BYTES];
        let rx_desc = loop {
            irqs = irqs.saturating_add(self.drain_msi_and_ack());
            if dma_read_inline(self.dma_h, desc_off, &mut desc_raw) != DESC_BYTES as i64 {
                eprintln!("igb RX descriptor DMA read failed slot={slot}");
                return Err(NicError::Fatal(198));
            }
            let Some(parsed) = IgbRxDesc::decode(&desc_raw) else {
                return Err(NicError::Fatal(198));
            };
            if (parsed.status_err & IgbRxDesc::STAT_DD) != 0 {
                // Briefly poll for any trailing RX MSI delivery that raced the descriptor writeback.
                if irqs == 0 {
                    let irq_wait = sys::clock_nanos();
                    while irqs == 0 && sys::clock_nanos().saturating_sub(irq_wait) < 25_000_000 {
                        irqs = irqs.saturating_add(self.drain_msi_and_ack());
                        core::hint::spin_loop();
                    }
                }
                break parsed;
            }
            if sys::clock_nanos() >= deadline {
                let rctl = pci_mmio_read(self.mmio_h, IGB_RCTL, 4).unwrap_or(0);
                let rdh = pci_mmio_read(self.mmio_h, IGB_RDH0, 4).unwrap_or(0);
                let rdt = pci_mmio_read(self.mmio_h, IGB_RDT0, 4).unwrap_or(0);
                let rxdctl = pci_mmio_read(self.mmio_h, IGB_RXDCTL0, 4).unwrap_or(0);
                let srrctl = pci_mmio_read(self.mmio_h, IGB_SRRCTL0, 4).unwrap_or(0);
                let ral = pci_mmio_read(self.mmio_h, IGB_RAL0, 4).unwrap_or(0);
                let rah = pci_mmio_read(self.mmio_h, IGB_RAH0, 4).unwrap_or(0);
                let st = pci_mmio_read(self.mmio_h, IGB_STATUS, 4).unwrap_or(0);
                eprintln!(
                    "igb RX timed out slot={slot} rctl={rctl:#x} rdh={rdh} rdt={rdt} rxdctl={rxdctl:#x} srrctl={srrctl:#x} ral={ral:#x} rah={rah:#x} st={st:#x} desc={desc_raw:02x?}"
                );
                return Err(NicError::Recoverable(196));
            }
            core::hint::spin_loop();
        };

        let frame_len = match rx_desc.classify(MIN_ETH_FRAME, MAX_ETH_FRAME) {
            IgbRxVerdict::Ready(len) => len,
            IgbRxVerdict::Fragmented => {
                eprintln!(
                    "igb fragmented RX descriptor (EOP=0) slot={slot} status_err={:#010x}; draining",
                    rx_desc.status_err
                );
                self.rearm_rx_slot(slot)?;
                self.drain_fragment_to_eop(deadline)?;
                return Err(NicError::Recoverable(197));
            }
            IgbRxVerdict::ErrorOrBadLen | IgbRxVerdict::NotReady => {
                eprintln!(
                    "igb bad RX descriptor slot={slot}: status_err={:#010x} len={} desc={desc_raw:02x?}",
                    rx_desc.status_err, rx_desc.frame_len
                );
                self.rearm_rx_slot(slot)?;
                return Err(NicError::Recoverable(197));
            }
        };
        if dma_read_inline(self.dma_h, buf_off, &mut out[..frame_len]) != frame_len as i64 {
            let _ = self.rearm_rx_slot(slot);
            return Err(NicError::Fatal(198));
        }
        self.rearm_rx_slot(slot)?;
        self.rx_frames = self.rx_frames.saturating_add(1);
        Ok((frame_len, irqs))
    }

    fn trigger_oob_dma_and_spin(&mut self) -> ! {
        let slot = self.tx_tail;
        let desc_off = TX_RING_OFF + (slot as u32) * (DESC_BYTES as u32);
        let unmapped_iova = self.info.iova_base + self.info.mapped_bytes;
        let desc = IgbTxDesc::encode(unmapped_iova, 64, TX_CMD_EOP_IFCS_RS);
        let _ = dma_write_inline(self.dma_h, desc_off, &desc);
        self.tx_tail = (slot + 1) % RING_LEN;
        let _ = pci_mmio_write(self.mmio_h, IGB_TDT0, 4, self.tx_tail as u64);
        let mut acc = 0u64;
        loop {
            acc = acc.wrapping_add(1);
            core::hint::black_box(acc);
        }
    }

    fn shutdown(&self) {
        let _ = pci_mmio_write(self.mmio_h, IGB_RCTL, 4, 0);
        let _ = pci_mmio_write(self.mmio_h, IGB_TCTL, 4, 0);
        let _ = pci_mmio_write(self.mmio_h, IGB_IMC, 4, 0xFFFF_FFFF);
        let _ = pci_mmio_write(self.mmio_h, IGB_EIMC, 4, 0xFFFF_FFFF);
        let _ = pci_mmio_read(self.mmio_h, IGB_ICR, 4);
        let _ = pci_mmio_write(self.mmio_h, IGB_EICR, 4, 0xFFFF_FFFF);
    }
}

// One-shot trial probe for Intel 82576 (`igb`): checks capability bounds, reads MAC, performs
// one real Ethernet TX+RX frame exchange over 4 KiB hardware IOMMU + physical PCI MSI, and exits
// cleanly so the kernel verifies PCIe FLR teardown before installation.
pub(crate) fn run_pci_igb_probe(
    mmio: GrantInfoEntry,
    dma: GrantInfoEntry,
    irq: GrantInfoEntry,
) -> i32 {
    let mmio_h = mmio.handle.0;
    let dma_h = dma.handle.0;
    let irq_h = irq.handle.0;

    // Negative isolation checks: forged handle, wrong-capability handle, OOB BAR0 read, OOB DMA write.
    let Ok(info) = pci_dma_info(dma_h) else {
        eprintln!("igb probe pci_dma_info failed");
        return 174;
    };
    if pci_mmio_read(0, 0, 4) != Err(sys::EACCES)
        || pci_mmio_read(dma_h, 0, 4) != Err(sys::EACCES)
        || pci_mmio_read(mmio_h, mmio.param2 as u32, 4) != Err(sys::EACCES)
        || sys::drv_op(mmio_h, DRV_OP_IRQ_POLL, 0, 0) != sys::EACCES
        || sys::drv_op(dma_h, DRV_OP_IRQ_POLL, 0, 0) != sys::EACCES
        || dma_write_inline(dma_h, (info.mapped_bytes - 8) as u32, &[0u8; 16]) != sys::EACCES
    {
        eprintln!("igb negative capability guard failed");
        return 169;
    }

    let mut nic = match IgbNic::init(mmio_h, dma_h, irq_h) {
        Ok(n) => n,
        Err(rc) => return rc,
    };

    // Build a 64-byte IEEE 802.1 Local Experimental (0x88B5) probe frame with binary bytes.
    let mut tx = [0u8; 64];
    tx[0..6].copy_from_slice(&[0x02, 0x42, 0xAC, 0x11, 0x00, 0x99]); // peer dst MAC
    tx[6..12].copy_from_slice(&nic.mac); // our hardware MAC
    tx[12..14].copy_from_slice(&[0x88, 0xB5]); // EtherType 0x88B5
    tx[14..27].copy_from_slice(b"IGB-PROBE\x00\x80\xfe\xff");
    for (i, slot) in tx.iter_mut().enumerate().skip(27) {
        *slot = (i as u8).wrapping_mul(7);
    }

    let tx_irqs = match nic.transmit_frame(&tx) {
        Ok(c) => c,
        Err(err) => {
            nic.shutdown();
            return err.code();
        }
    };
    let mut rx_buf = [0u8; MAX_ETH_FRAME];
    let (rx_len, rx_irqs) = match nic.receive_frame_into(3_000, &mut rx_buf) {
        Ok(v) => v,
        Err(err) => {
            nic.shutdown();
            return err.code();
        }
    };
    let rx = &rx_buf[..rx_len];
    let total_irqs = tx_irqs.saturating_add(rx_irqs);
    if rx.len() < 18 || rx[0..6] != nic.mac || rx[12..14] != [0x88, 0xB5] || total_irqs == 0 {
        eprintln!(
            "igb probe reply check failed: rx_len={} irqs={total_irqs}",
            rx.len()
        );
        nic.shutdown();
        return 201;
    }
    let mut mac_str = String::with_capacity(17);
    write_mac_colon_hex_into(&mut mac_str, nic.mac);
    let link = u8::from(nic.link_up());
    nic.shutdown();
    println!(
        "DRV_PCI_IGB_OK mac={mac_str} link={link} devid={:#06x} iova={:#x} mapped={} tx_len={} rx_len={} irqs={total_irqs}",
        nic.info.bdf_devid,
        nic.info.iova_base,
        nic.info.mapped_bytes,
        tx.len(),
        rx.len()
    );
    0
}

fn handle_nic_err(reply_buf: &mut String, req_id: u64, err: NicError) -> Option<i32> {
    match err {
        NicError::Recoverable(rc) => {
            write_drv_rc_err_into(reply_buf, "IGB_XFER_ERR", rc);
            svc_reply_inline(req_id, -1, reply_buf.as_bytes()).err()
        }
        NicError::Fatal(rc) => {
            // Uncertain hardware/ring ownership: send error reply and exit immediately so
            // the kernel supervisor tears down grants and performs hardware PCIe FLR.
            write_drv_rc_err_into(reply_buf, "IGB_FATAL_ERR", rc);
            let _ = svc_reply_inline(req_id, -1, reply_buf.as_bytes());
            Some(rc)
        }
    }
}

// Persistent long-lived Ring-3 Intel 82576 (`igb`) NIC daemon serving lossless binary L2
// Ethernet frames over kernel-mediated IPC (`DRV_OP_SVC_POLL_REQ` / `DRV_OP_SVC_REPLY`).
pub(crate) fn run_service_igb(
    mmio: GrantInfoEntry,
    dma: GrantInfoEntry,
    irq: GrantInfoEntry,
) -> i32 {
    let mut nic = match IgbNic::init(mmio.handle.0, dma.handle.0, irq.handle.0) {
        Ok(n) => n,
        Err(rc) => return rc,
    };

    let mut buf = [0u8; SVC_IPC_HDR_LEN + SVC_MAX_PAYLOAD_LEN];
    let mut rx_buf = [0u8; MAX_ETH_FRAME];
    let mut reply_buf = String::with_capacity(192);
    loop {
        let (req_id, payload_len) = match svc_poll_into(&mut buf) {
            Ok(v) => v,
            Err(rc) => {
                nic.shutdown();
                return rc;
            }
        };
        let payload = &buf[SVC_IPC_HDR_LEN..SVC_IPC_HDR_LEN + payload_len];
        if payload == b"info" {
            let view = IgbInfoView {
                mac: nic.mac,
                link_up: nic.link_up(),
                bdf_devid: nic.info.bdf_devid,
                iova_base: nic.info.iova_base,
                mapped_bytes: nic.info.mapped_bytes,
                tx_frames: nic.tx_frames,
                rx_frames: nic.rx_frames,
                total_irqs: nic.total_irqs,
            };
            write_igb_info_into(&mut reply_buf, &view);
            if let Err(rc) = svc_reply_inline(req_id, 0, reply_buf.as_bytes()) {
                nic.shutdown();
                return rc;
            }
        } else if payload == b"crash" {
            unsafe {
                asm!("ud2", options(noreturn));
            }
        } else if payload == b"rx_wait" {
            // Wait up to 400 ms on an idle wire so caller can cancel + stop mid-op and verify
            // hardware PCIe FLR teardown without quarantining the NIC.
            let deadline = sys::clock_nanos().saturating_add(400_000_000);
            while sys::clock_nanos() < deadline {
                let _ = nic.drain_msi_and_ack();
                core::hint::spin_loop();
            }
            if let Err(rc) = svc_reply_inline(req_id, 0, b"IGB_RX_WAIT_DONE") {
                nic.shutdown();
                return rc;
            }
        } else if payload == b"oob" {
            nic.trigger_oob_dma_and_spin();
        } else if payload.len() >= MIN_ETH_FRAME && payload.len() <= MAX_ETH_FRAME {
            match nic.transmit_frame(payload).and_then(|tx_irqs| {
                nic.receive_frame_into(3_000, &mut rx_buf)
                    .map(|(rx_len, rx_irqs)| (rx_len, tx_irqs + rx_irqs))
            }) {
                Ok((rx_len, _irqs)) => {
                    if let Err(rc) = svc_reply_inline(req_id, 0, &rx_buf[..rx_len]) {
                        nic.shutdown();
                        return rc;
                    }
                }
                Err(err) => {
                    if let Some(rc) = handle_nic_err(&mut reply_buf, req_id, err) {
                        nic.shutdown();
                        return rc;
                    }
                }
            }
        } else if let Err(rc) = svc_reply_inline(req_id, -1, b"IGB_UNKNOWN_CMD") {
            nic.shutdown();
            return rc;
        }
    }
}
