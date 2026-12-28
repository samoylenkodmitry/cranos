use core::sync::atomic::{Ordering, fence};

use cranos_net::device::BUF_SIZE;
use cranos_net::nic_regs::{
    E1000RxDesc, E1000TxDesc, RING_SIZE, RTL_RX_BUF_LIMIT, RtlDesc, TX_DOORBELL_BATCH,
};

use super::device::NicHw;
use super::mmio::{NicKind, r16, w8, w16, w32};

impl NicHw {
    pub(super) fn flush_tx(&mut self) {
        if self.tx_pending == 0 {
            return;
        }
        fence(Ordering::SeqCst);
        match self.kind {
            NicKind::Rtl8168 => w8(self.mmio, 0x38, 0x40), // NPQ TX doorbell
            NicKind::E1000 => w32(self.mmio, 0x3818, self.tx_cur as u32), // TDT
        }
        self.tx_pending = 0;
    }

    pub(super) fn send_frame_queued(&mut self, frame: &[u8]) -> bool {
        if frame.len() < 14 || frame.len() > 1518 {
            return false;
        }
        let send_len = frame.len().max(60);
        match self.kind {
            NicKind::Rtl8168 => {
                let desc = unsafe { (self.tx_ring as *mut RtlDesc).add(self.tx_cur) };
                if (unsafe { core::ptr::read_volatile(&(*desc).opts1) } & (1u32 << 31)) != 0 {
                    // Never spin-wait on Core 0 when the TX ring is full; flush pending frames
                    // and let `send_queued` resume on the next poll without stalling the desktop.
                    self.flush_tx();
                    return false;
                }
                let buf = (self.tx_bufs as usize + self.tx_cur * BUF_SIZE) as *mut u8;
                unsafe {
                    core::ptr::copy_nonoverlapping(frame.as_ptr(), buf, frame.len());
                    if send_len > frame.len() {
                        core::ptr::write_bytes(buf.add(frame.len()), 0, send_len - frame.len());
                    }
                    let eor = if self.tx_cur + 1 == RING_SIZE {
                        1u32 << 30
                    } else {
                        0
                    };
                    core::ptr::write_volatile(&mut (*desc).opts2, 0);
                    core::ptr::write_volatile(&mut (*desc).addr, buf as u64);
                    fence(Ordering::Release);
                    // OWN (31) | EOR (30) | FS (29) | LS (28) | len
                    core::ptr::write_volatile(
                        &mut (*desc).opts1,
                        (1u32 << 31) | eor | (1u32 << 29) | (1u32 << 28) | (send_len as u32),
                    );
                }
                self.tx_cur = (self.tx_cur + 1) % RING_SIZE;
                self.tx_packets += 1;
                self.tx_pending += 1;
                if self.tx_pending >= TX_DOORBELL_BATCH {
                    self.flush_tx();
                }
                true
            }
            NicKind::E1000 => {
                let next_cur = (self.tx_cur + 1) % RING_SIZE;
                let desc = unsafe { (self.tx_ring as *mut E1000TxDesc).add(self.tx_cur) };
                let next_desc = unsafe { (self.tx_ring as *mut E1000TxDesc).add(next_cur) };
                // Leave one sentinel descriptor free so TDT never wraps onto TDH.
                if (unsafe { core::ptr::read_volatile(&(*desc).status) } & 0x01) == 0
                    || (unsafe { core::ptr::read_volatile(&(*next_desc).status) } & 0x01) == 0
                {
                    self.flush_tx();
                    return false;
                }
                let buf = (self.tx_bufs as usize + self.tx_cur * BUF_SIZE) as *mut u8;
                unsafe {
                    core::ptr::copy_nonoverlapping(frame.as_ptr(), buf, frame.len());
                    if send_len > frame.len() {
                        core::ptr::write_bytes(buf.add(frame.len()), 0, send_len - frame.len());
                    }
                    desc.write_volatile(E1000TxDesc {
                        addr: buf as u64,
                        length: send_len as u16,
                        cso: 0,
                        cmd: 0x0B, // EOP | IFCS | RS
                        status: 0,
                        css: 0,
                        special: 0,
                    });
                }
                self.tx_cur = next_cur;
                self.tx_packets += 1;
                self.tx_pending += 1;
                if self.tx_pending >= TX_DOORBELL_BATCH {
                    self.flush_tx();
                }
                true
            }
        }
    }

    pub(super) fn send_frame(&mut self, frame: &[u8]) -> bool {
        if !self.send_frame_queued(frame) {
            return false;
        }
        self.flush_tx();
        true
    }

    pub(super) fn recv_frame(&mut self, out: &mut [u8]) -> Option<usize> {
        match self.kind {
            NicKind::Rtl8168 => {
                // Check descriptor ownership in host RAM first to avoid non-posted PCIe MMIO reads
                // on every idle RX poll.
                let desc = unsafe { (self.rx_ring as *mut RtlDesc).add(self.rx_cur) };
                let opts1 = unsafe { core::ptr::read_volatile(&(*desc).opts1) };
                if (opts1 & (1u32 << 31)) != 0 {
                    return None; // Still owned by NIC
                }
                let isr = r16(self.mmio, 0x3E);
                if isr != 0 {
                    w16(self.mmio, 0x3E, isr);
                }
                let has_err = (opts1 & (1u32 << 21)) != 0;
                let raw_len = (opts1 & 0x3FFF) as usize;
                let copy_len = if !has_err && raw_len >= 18 {
                    (raw_len - 4).min(out.len())
                } else {
                    0
                };
                if copy_len > 0 {
                    let buf =
                        (self.rx_bufs as usize + self.rx_cur * self.rx_buf_stride) as *const u8;
                    fence(Ordering::SeqCst);
                    unsafe { core::ptr::copy_nonoverlapping(buf, out.as_mut_ptr(), copy_len) };
                    self.rx_packets += 1;
                }
                let eor = if self.rx_cur + 1 == RING_SIZE {
                    1u32 << 30
                } else {
                    0
                };
                let buf_addr = self.rx_bufs + (self.rx_cur * self.rx_buf_stride) as u64;
                unsafe {
                    core::ptr::write_volatile(&mut (*desc).opts2, 0);
                    core::ptr::write_volatile(&mut (*desc).addr, buf_addr);
                    fence(Ordering::SeqCst);
                    core::ptr::write_volatile(
                        &mut (*desc).opts1,
                        (1u32 << 31) | eor | RTL_RX_BUF_LIMIT,
                    );
                }
                self.rx_cur = (self.rx_cur + 1) % RING_SIZE;
                if copy_len > 0 { Some(copy_len) } else { None }
            }
            NicKind::E1000 => {
                let desc = unsafe { (self.rx_ring as *mut E1000RxDesc).add(self.rx_cur) };
                let status = unsafe { core::ptr::read_volatile(&(*desc).status) };
                if (status & 0x01) == 0 {
                    return None;
                }
                let raw_len = unsafe { core::ptr::read_volatile(&(*desc).length) } as usize;
                let copy_len = if (14..=BUF_SIZE).contains(&raw_len) {
                    raw_len.min(out.len())
                } else {
                    0
                };
                if copy_len > 0 {
                    let buf = (self.rx_bufs as usize + self.rx_cur * BUF_SIZE) as *const u8;
                    fence(Ordering::SeqCst);
                    unsafe { core::ptr::copy_nonoverlapping(buf, out.as_mut_ptr(), copy_len) };
                    self.rx_packets += 1;
                }
                let old_cur = self.rx_cur;
                unsafe {
                    core::ptr::write_volatile(&mut (*desc).status, 0);
                }
                fence(Ordering::SeqCst);
                w32(self.mmio, 0x2818, old_cur as u32); // RDT
                self.rx_cur = (self.rx_cur + 1) % RING_SIZE;
                if copy_len > 0 { Some(copy_len) } else { None }
            }
        }
    }
}
