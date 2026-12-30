use cranos_runtime::guest_apics::Apics;
use cranos_runtime::guest_eth::{GuestEthBridge, GuestNetRecovery};
use cranos_runtime::guest_net::MTU as GUEST_NET_MTU;
use cranos_runtime::ioapic::VirtualIoapic;
use cranos_runtime::surface::Binding;
use cranos_runtime::virtual_e1000::{VIRTUAL_E1000_GSI, VirtualE1000};
use cranos_runtime::virtual_nvme::NvmeGuestMem;
use cranos_runtime::virtual_pci::VirtualPciBus;

use super::super::api::NET_RX_BURST_MAX;
use crate::cpu;
use crate::win_agent_host::WinAgentHost;

pub(in crate::svm_uefi) fn apply_e1000_irq(
    pci: &mut VirtualPciBus,
    e1000: &mut VirtualE1000,
    ioapic: &mut VirtualIoapic,
    apics: &mut Apics,
) {
    let level = pci.recompute_e1000_irq(e1000.irq_line(cpu::now_nanos()));
    if let Some(deliv) = ioapic.set_irq(VIRTUAL_E1000_GSI, level) {
        apics.from_ioapic(deliv);
    }
}

#[allow(clippy::too_many_arguments)]
pub(in crate::svm_uefi) fn forward_e1000_tx_frame(
    frame: &[u8],
    eth_bridge: &mut GuestEthBridge,
    agent_host: &mut WinAgentHost,
    win_binding: Option<Binding>,
    net_lease: &mut Option<crate::net::guest::Lease>,
    net_recovery: &mut GuestNetRecovery,
    now_ns: u64,
) -> bool {
    let mut lease_lost = false;
    let tcp_ev =
        eth_bridge.handle_tx_frame_with_tcp(frame, agent_host.tcp_opt_mut(), now_ns, |ip_pkt| {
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
        });
    agent_host.on_tcp_event(tcp_ev, win_binding);
    if lease_lost {
        let _ = net_lease.take();
        net_recovery.note_lost(now_ns);
    }
    lease_lost && !agent_host.is_enabled()
}

pub(in crate::svm_uefi) fn is_cfc_e1000_write(pci: &VirtualPciBus, port: u16) -> bool {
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
pub(in crate::svm_uefi) fn sync_e1000_pci_write<M: NvmeGuestMem>(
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
    apics: &mut Apics,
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
    apply_e1000_irq(pci, e1000, ioapic, apics);
}

#[allow(clippy::too_many_arguments)]
pub(in crate::svm_uefi) fn pump_e1000_rx<M: NvmeGuestMem>(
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
    apics: &mut Apics,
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
            let Some(binding) = net_lease.as_ref().map(crate::net::guest::Lease::binding) else {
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
    apply_e1000_irq(pci, e1000, ioapic, apics);
}
