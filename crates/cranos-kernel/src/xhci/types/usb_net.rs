use alloc::vec::Vec;

use cranos_runtime::hda_xhci_hotpath::adb_rx_prepare_append;

use crate::kprintln;

use super::super::trb::Trb;
use super::pci_ring::TrbRing;

pub(in crate::xhci) const ADB_BOUNCE_BYTES: usize = 65_536;
pub(in crate::xhci) const ADB_OUT_DMA_OFFSET: u64 = 32_768;
pub(in crate::xhci) const ADB_IN_XFER_BYTES: u32 = 4096;
const ADB_MAX_BUFFERED_RX: usize = 256 * 1024;
pub(in crate::xhci) const NCM_RX_SLOTS: usize = 8;
pub(in crate::xhci) const NCM_TX_SLOTS: usize = 8;
pub(in crate::xhci) const NCM_SLOT_BYTES: usize = cranos_runtime::usb_ncm::DEFAULT_NTB_SIZE;

/// Metadata for an attached USB Android Debug Bridge (ADB) interface.
#[derive(Clone, Debug)]
pub struct AdbDeviceInfo {
    pub controller_pci: (u8, u8, u8),
    pub port: u8,
    pub route: u32,
    pub vendor: u16,
    pub product: u16,
    pub serial: String,
    pub in_mps: u16,
    pub out_mps: u16,
    pub composite_ncm: bool,
}

pub(in crate::xhci) struct AdbDevice {
    pub(in crate::xhci) port: u8,
    pub(in crate::xhci) route: u32,
    pub(in crate::xhci) slot_id: u8,
    pub(in crate::xhci) vendor: u16,
    pub(in crate::xhci) product: u16,
    pub(in crate::xhci) serial: String,
    pub(in crate::xhci) in_ep: u8,
    pub(in crate::xhci) in_dci: u8,
    pub(in crate::xhci) in_mps: u16,
    pub(in crate::xhci) out_ep: u8,
    pub(in crate::xhci) out_dci: u8,
    pub(in crate::xhci) out_mps: u16,
    pub(in crate::xhci) ep0_ring: Option<TrbRing>,
    pub(in crate::xhci) in_ring: TrbRing,
    pub(in crate::xhci) out_ring: TrbRing,
    pub(in crate::xhci) in_dma_phys: u64,
    pub(in crate::xhci) out_dma_phys: u64,
    pub(in crate::xhci) in_pending: bool,
    pub(in crate::xhci) in_halted: bool,
    pub(in crate::xhci) in_last_err: u32,
    pub(in crate::xhci) in_zlp_seen: bool,
    pub(in crate::xhci) rx_buf: Vec<u8>,
    pub(in crate::xhci) rx_pos: usize,
    pub(in crate::xhci) composite_ncm: bool,
}

impl AdbDevice {
    pub(in crate::xhci) fn take_buffered(&mut self, dst: &mut [u8]) -> usize {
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

    pub(in crate::xhci) fn clear_rx(&mut self) {
        self.rx_buf.clear();
        self.rx_pos = 0;
        self.in_zlp_seen = false;
        self.in_last_err = 0;
    }

    pub(in crate::xhci) fn complete_in_event(&mut self, ev: Trb) {
        self.in_pending = false;
        let cc = (ev.status >> 24) & 0xFF;
        let residual = (ev.status & 0x00FF_FFFF) as usize;
        if cc == 1 || cc == 13 {
            let got = (ADB_IN_XFER_BYTES as usize).saturating_sub(residual);
            if got > 0 {
                let keep = adb_rx_prepare_append(
                    &mut self.rx_buf,
                    &mut self.rx_pos,
                    got,
                    ADB_MAX_BUFFERED_RX,
                );
                if keep > 0 {
                    let src =
                        unsafe { core::slice::from_raw_parts(self.in_dma_phys as *const u8, keep) };
                    self.rx_buf.extend_from_slice(src);
                }
            } else {
                self.in_zlp_seen = true;
            }
        } else if !matches!(cc, 26..=28) {
            kprintln!(
                "[xhci] ADB IN slot={} dci={} err cc={}",
                self.slot_id,
                self.in_dci,
                cc
            );
            self.in_last_err = cc;
            if matches!(cc, 3 | 4 | 6) {
                self.in_halted = true;
            }
        }
    }
}

pub(in crate::xhci) struct NcmDevice {
    pub(in crate::xhci) port: u8,
    pub(in crate::xhci) route: u32,
    pub(in crate::xhci) slot_id: u8,
    pub(in crate::xhci) in_ep: u8,
    pub(in crate::xhci) in_dci: u8,
    pub(in crate::xhci) out_ep: u8,
    pub(in crate::xhci) out_dci: u8,
    pub(in crate::xhci) out_mps: u16,
    pub(in crate::xhci) in_ntb_size: u32,
    pub(in crate::xhci) params: cranos_runtime::usb_ncm::NtbParams,
    pub(in crate::xhci) ep0_ring: TrbRing,
    pub(in crate::xhci) in_ring: TrbRing,
    pub(in crate::xhci) out_ring: TrbRing,
    pub(in crate::xhci) rx_buf_phys: u64,
    pub(in crate::xhci) tx_buf_phys: u64,
    pub(in crate::xhci) rx_head: usize,
    pub(in crate::xhci) rx_tail: usize,
    pub(in crate::xhci) tx_tail: usize,
    pub(in crate::xhci) tx_in_flight: usize,
    pub(in crate::xhci) tx_seq: u16,
    pub(in crate::xhci) rx_errors: u32,
    pub(in crate::xhci) tx_errors: u32,
    pub(in crate::xhci) in_halted: bool,
    pub(in crate::xhci) out_halted: bool,
}
