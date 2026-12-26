//! The ways from the devices of a UEFI guest to its interrupts, its network and its logs.

use super::*;

pub(super) fn push_trace(log: &mut Vec<String>, line: String) {
    if log.len() >= 32 {
        log.remove(0);
    }
    log.push(line);
}
pub(super) fn push_nvme_trace(log: &mut Vec<String>, line: String) {
    if log.len() >= 64 {
        log.remove(0);
    }
    log.push(line);
}
pub(super) fn apply_e1000_irq(
    pci: &mut VirtualPciBus,
    e1000: &mut VirtualE1000,
    ioapic: &mut VirtualIoapic,
    lapic_irr: &mut [u64; 4],
) {
    let level = pci.recompute_e1000_irq(e1000.irq_line(cpu::now_nanos()));
    if let Some(deliv) = ioapic.set_irq(VIRTUAL_E1000_GSI, level) {
        set_irr_bit(lapic_irr, deliv.vector);
    }
}
#[allow(clippy::too_many_arguments)]
pub(super) fn forward_e1000_tx_frame(
    frame: &[u8],
    eth_bridge: &mut GuestEthBridge,
    agent_host: &mut WinAgentHost,
    win_binding: Option<Binding>,
    net_lease: &mut Option<crate::net::guest::Lease>,
    net_recovery: &mut GuestNetRecovery,
    now_ns: u64,
) -> bool {
    let mut lease_lost = false;
    let tcp_ev = eth_bridge.handle_tx_frame_with_tcp(
        frame,
        agent_host.tcp_opt_mut(),
        now_ns,
        |ip_pkt| {
            let Some(lease) = net_lease.as_ref() else {
                return false;
            };
            match crate::net::guest::transfer(lease.binding(), ip_pkt, true) {
                Some(n) => n > 0,
                None => {
                    lease_lost = true;
                    false
                }
            }
        },
    );
    agent_host.on_tcp_event(tcp_ev, win_binding);
    if lease_lost {
        let _ = net_lease.take();
        net_recovery.note_lost(now_ns);
    }
    lease_lost && !agent_host.is_enabled()
}
pub(super) fn is_cfc_e1000_write(pci: &VirtualPciBus, port: u16) -> bool {
    if !(0x0CFC..=0x0CFF).contains(&port) {
        return false;
    }
    let cf8 = pci.read_cf8();
    (cf8 & 0x8000_0000) != 0
        && ((cf8 >> 16) & 0xFF) == 0
        && ((cf8 >> 11) & 0x1F) == 5
        && ((cf8 >> 8) & 0x07) == 0
}
#[allow(clippy::too_many_arguments)]
pub(super) fn sync_e1000_pci_write<M: NvmeGuestMem>(
    pci: &mut VirtualPciBus,
    e1000: &mut VirtualE1000,
    eth_bridge: &mut GuestEthBridge,
    agent_host: &mut WinAgentHost,
    win_binding: Option<Binding>,
    net_lease: &mut Option<crate::net::guest::Lease>,
    net_recovery: &mut GuestNetRecovery,
    now_ns: u64,
    mem: &mut M,
    ioapic: &mut VirtualIoapic,
    lapic_irr: &mut [u64; 4],
) {
    let bm = pci.e1000_bus_master();
    let mut drop_link = false;
    e1000.set_bus_master(bm, mem, |frame| {
        if forward_e1000_tx_frame(
            frame,
            eth_bridge,
            agent_host,
            win_binding,
            net_lease,
            net_recovery,
            now_ns,
        ) {
            drop_link = true;
        }
    });
    if drop_link {
        e1000.set_link_up(false);
    }
    apply_e1000_irq(pci, e1000, ioapic, lapic_irr);
}
#[allow(clippy::too_many_arguments)]
pub(super) fn pump_e1000_rx<M: NvmeGuestMem>(
    pci: &mut VirtualPciBus,
    e1000: &mut VirtualE1000,
    eth_bridge: &mut GuestEthBridge,
    agent_mode: bool,
    net_lease: &mut Option<crate::net::guest::Lease>,
    net_recovery: &mut GuestNetRecovery,
    now_ns: u64,
    rx_ip_scratch: &mut [u8; GUEST_NET_MTU],
    poll_host_net: bool,
    mem: &mut M,
    ioapic: &mut VirtualIoapic,
    lapic_irr: &mut [u64; 4],
) {
    while e1000.can_receive_frame() {
        let Some(frame) = e1000.pop_loopback_rx() else {
            break;
        };
        if !e1000.receive_frame(&frame, mem) {
            break;
        }
    }
    while e1000.can_receive_frame() {
        let delivered = match eth_bridge.peek_local_rx() {
            Some(frame) => e1000.receive_frame(frame, mem),
            None => break,
        };
        if delivered {
            let _ = eth_bridge.pop_local_rx();
        } else {
            break;
        }
    }
    if poll_host_net {
        let mut delivered_count = 0usize;
        while delivered_count < NET_RX_BURST_MAX && e1000.can_receive_frame() {
            let Some(binding) = net_lease.as_ref().map(crate::net::guest::Lease::binding)
            else {
                break;
            };
            match crate::net::guest::transfer(binding, rx_ip_scratch, false) {
                Some(0) => break,
                Some(n) => {
                    if let Some(frame) = eth_bridge.wrap_ipv4_rx(&rx_ip_scratch[..n])
                        && !e1000.receive_frame(&frame, mem)
                    {
                        eth_bridge.requeue_rx(frame);
                        break;
                    }
                    delivered_count += 1;
                }
                None => {
                    let _ = net_lease.take();
                    net_recovery.note_lost(now_ns);
                    if !agent_mode {
                        e1000.set_link_up(false);
                    }
                    break;
                }
            }
        }
    }
    apply_e1000_irq(pci, e1000, ioapic, lapic_irr);
}
pub(super) struct NvmeIrqCtx<'a> {
    pub(super) pci: &'a mut VirtualPciBus,
    pub(super) nvme: &'a mut VirtualNvme,
    pub(super) xhci: &'a mut VirtualXhci,
    pub(super) ioapic: &'a mut VirtualIoapic,
    pub(super) lapic: &'a VirtualLapic,
    pub(super) apic_base_msr: u64,
    pub(super) lapic_irr: &'a mut [u64; 4],
    pub(super) nvme_trace: &'a mut Vec<String>,
    pub(super) exits: u64,
}
impl NvmeIrqCtx<'_> {
    pub(super) fn apply_update_gsi(&mut self, gsi: u8, upd: cranos_runtime::virtual_pci::NvmeIrqUpdate) {
        if let Some(deliv) = self.ioapic.set_irq(gsi, upd.ioapic_level) {
            set_irr_bit(self.lapic_irr, deliv.vector);
            if gsi == 11 {
                push_nvme_trace(
                    self.nvme_trace,
                    format!(
                        "e={} irq_intx gsi={gsi} vec={:#x} lvl=1",
                        self.exits, deliv.vector
                    ),
                );
            }
        }
        if let Some(msi) = upd.msi {
            let dest = pci_msi_ipi_dest(
                msi.dest_apic_id,
                msi.dest_logical,
                (self.apic_base_msr & APIC_BASE_EXTD) != 0,
            );
            if self.lapic.matches_dest(dest, 0) {
                set_irr_bit(self.lapic_irr, msi.vector);
                if gsi == 11 {
                    push_nvme_trace(
                        self.nvme_trace,
                        format!(
                            "e={} irq_msi vec={:#x} dest={} log={}",
                            self.exits,
                            msi.vector,
                            msi.dest_apic_id,
                            u8::from(msi.dest_logical)
                        ),
                    );
                }
            }
        }
    }
    pub(super) fn apply_update(&mut self, upd: cranos_runtime::virtual_pci::NvmeIrqUpdate) {
        self.apply_update_gsi(11, upd);
    }
    pub(super) fn apply_xhci_update(&mut self, upd: cranos_runtime::virtual_pci::NvmeIrqUpdate) {
        self.apply_update_gsi(10, upd);
    }
    pub(super) fn write_nvme_dword<M: cranos_runtime::virtual_nvme::NvmeGuestMem, B: cranos_runtime::virtual_nvme::NvmeBackend>(
        &mut self,
        off: u64,
        val: u32,
        nvme_mem: &mut M,
        disk: &mut B,
    ) {
        let upd = self.pci.nvme_mmio_write32(self.nvme, off, val, nvme_mem, disk);
        trace_nvme_mmio_write(self.nvme_trace, self.exits, off, val, self.nvme);
        self.apply_update(upd);
    }
    pub(super) fn write_nvme_qword<M: cranos_runtime::virtual_nvme::NvmeGuestMem, B: cranos_runtime::virtual_nvme::NvmeBackend>(
        &mut self,
        off: u64,
        val: u64,
        nvme_mem: &mut M,
        disk: &mut B,
    ) {
        let [u0, u1] = self.pci.nvme_mmio_write64(self.nvme, off, val, nvme_mem, disk);
        trace_nvme_mmio_write(self.nvme_trace, self.exits, off, val as u32, self.nvme);
        self.apply_update(u0);
        trace_nvme_mmio_write(
            self.nvme_trace,
            self.exits,
            off + 4,
            (val >> 32) as u32,
            self.nvme,
        );
        self.apply_update(u1);
    }
    pub(super) fn write_xhci_dword<M: cranos_runtime::virtual_nvme::NvmeGuestMem>(
        &mut self,
        off: u64,
        val: u32,
        xhci_mem: &mut M,
    ) {
        let upd = self.pci.xhci_mmio_write32(self.xhci, off, val, xhci_mem);
        self.apply_xhci_update(upd);
    }
    pub(super) fn write_xhci_qword<M: cranos_runtime::virtual_nvme::NvmeGuestMem>(
        &mut self,
        off: u64,
        val: u64,
        xhci_mem: &mut M,
    ) {
        let upd = self.pci.xhci_mmio_write64(self.xhci, off, val, xhci_mem);
        self.apply_xhci_update(upd);
    }
    pub(super) fn flush_xhci_reports<M: cranos_runtime::virtual_nvme::NvmeGuestMem>(
        &mut self,
        xhci_mem: &mut M,
    ) {
        let upd = self.pci.xhci_flush_reports(self.xhci, xhci_mem);
        self.apply_xhci_update(upd);
    }
    pub(super) fn after_pci_write(&mut self, tag: &str, reg: u16, width: u8, val: u64) {
        push_nvme_trace(
            self.nvme_trace,
            format!("e={} {tag} reg={reg:#x} w={width} val={val:#x}", self.exits),
        );
        let upd = self.pci.recompute_nvme_irq(self.nvme.irq_asserted(), false);
        self.apply_update(upd);
    }
    pub(super) fn after_xhci_pci_write(&mut self) {
        let upd = self.pci.recompute_xhci_irq(self.xhci.irq_asserted(), false);
        self.apply_xhci_update(upd);
    }
    pub(super) fn after_cfc_write(&mut self, port: u16, width: u8, val: u32) {
        if !(0x0CFC..=0x0CFF).contains(&port) {
            return;
        }
        let cf8 = self.pci.read_cf8();
        if (cf8 & 0x8000_0000) == 0 || ((cf8 >> 16) & 0xFF) != 0 || ((cf8 >> 8) & 0x07) != 0 {
            return;
        }
        let dev = (cf8 >> 11) & 0x1F;
        if dev == 3 {
            let reg = ((cf8 & 0xFC) as u16) + (port - 0x0CFC);
            self.after_pci_write("cfc_nvme", reg, width, u64::from(val));
        } else if dev == 4 {
            self.after_xhci_pci_write();
        }
    }
}
pub(super) fn trace_nvme_mmio_write(
    nvme_trace: &mut Vec<String>,
    exits: u64,
    off: u64,
    val: u32,
    nvme: &VirtualNvme,
) {
    let tag = match off {
        0x0C => Some("intms"),
        0x10 => Some("intmc"),
        0x14 => Some("cc"),
        0x24 => Some("aqa"),
        0x1000..=0x1027 => Some(if ((off - 0x1000) & 4) == 0 {
            "sq_db"
        } else {
            "cq_db"
        }),
        _ => None,
    };
    if let Some(kind) = tag {
        push_nvme_trace(
            nvme_trace,
            format!(
                "e={exits} {kind} off={off:#x} val={val:#x} csts={:#x} intms={:#x} irqp={}",
                nvme.read32(0x1C),
                nvme.read32(0x0C),
                u8::from(nvme.irq_pending)
            ),
        );
    }
}
