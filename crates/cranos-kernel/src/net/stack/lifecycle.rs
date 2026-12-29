use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_net::device::NetDevice;
use cranos_net::dhcp::DhcpLease;
use cranos_net::engine::NetEngine;
use cranos_runtime::net_iface::IfaceId;
use cranos_runtime::net_irq::IrqMode;

use crate::cpu;
use crate::kprintln;
use crate::pci;

use super::super::client;
use super::super::listener::{self, ApiConn};
use super::super::nic;
use super::state::{
    AIRGAP_MODE, NET_IRQ_CAPABLE, NET_READY, NET_STATE, NetStack, is_airgap, is_ready,
};

fn init_stack(boot_info: &cranos_boot_info::BootInfo) -> bool {
    if boot_info.airgap_mode != 0 {
        AIRGAP_MODE.store(true, Ordering::Release);
        NET_READY.store(false, Ordering::Release);
        *NET_STATE.lock() = None;
        kprintln!("[net] AIR-GAP MODE active (\\EFI\\cranos\\airgap) — network hardware disabled");
        return false;
    }

    AIRGAP_MODE.store(false, Ordering::Release);
    let mut guard = NET_STATE.lock();
    if guard.is_none() {
        let mut engine = NetEngine::new();
        engine.set_static_fallback(
            (boot_info.has_static_net != 0 && boot_info.static_ip != [0; 4]).then_some(DhcpLease {
                ip: boot_info.static_ip,
                mask: if boot_info.static_mask != [0; 4] {
                    boot_info.static_mask
                } else {
                    [255, 255, 255, 0]
                },
                gw: boot_info.static_gw,
                dns: boot_info.static_dns,
                ntp: [0; 4],
            }),
        );
        let auth_token = String::from(boot_info.auth_token_str());
        *guard = Some(NetStack {
            engine,
            auth_token,
            vnc_disabled: boot_info.vnc_disabled != 0,
            api_conns: core::array::from_fn(|_| ApiConn::new()),
            pending_api_prompt: None,
            pending_http_actions: Vec::new(),
            active_model_name: String::new(),
            inference: None,
            api_requests_served: 0,
            receive: listener::ReceiveStats::default(),
            pending_end: None,
            pending_sleep: None,
            client: client::ClientPool::new(),
            next_vr_conn_id: 1,
            vr_events: VecDeque::new(),
            api_req_scratch: String::new(),
            api_body_scratch: String::new(),
            api_json_scratch: String::new(),
            engine_events_scratch: Vec::new(),
        });
    }
    let ready = guard.as_ref().is_some_and(|st| st.engine.router.is_ready());
    NET_READY.store(ready, Ordering::Release);
    true
}

/// Initializes the network stack and probes PCIe Ethernet controllers (RTL8168 / Intel e1000).
pub fn init(pml4_phys: u64, boot_info: &cranos_boot_info::BootInfo) -> bool {
    if !init_stack(boot_info) {
        return false;
    }

    let mut count = 0usize;
    let mut matched = 0usize;
    for d in pci::devices()
        .iter()
        .filter(|d| d.class == 0x02 && d.subclass == 0x00)
    {
        count += 1;
        if let Some(dev) = nic::probe_pci_nic(pml4_phys, d)
            && register_device(dev).is_some()
        {
            matched += 1;
        }
    }

    if count == 0 {
        kprintln!("[net] No PCIe Ethernet NIC detected (stack initialized; awaiting interface)");
        return is_ready();
    }

    if matched == 0 {
        kprintln!(
            "[net] Found {} Ethernet NIC(s), none matched RTL8168/e1000 (stack initialized; awaiting interface)",
            count
        );
    }

    is_ready()
}

pub(crate) fn register_device(dev: Box<dyn NetDevice>) -> Option<IfaceId> {
    if is_airgap() {
        return None;
    }
    let mut guard = NET_STATE.lock();
    let st = guard.as_mut()?;
    let now = cpu::now_nanos();
    let id = st.register_device(dev, now)?;
    st.poll_interfaces(now);
    st.log_interface_ready(id);
    let irq_capable = st
        .engine
        .ifaces
        .iter()
        .any(|ki| ki.hw.irq_stats().mode == IrqMode::Msi);
    NET_IRQ_CAPABLE.store(irq_capable, Ordering::Release);
    NET_READY.store(st.engine.router.is_ready(), Ordering::Release);
    Some(id)
}

pub(crate) fn refresh_irq_capable() {
    if is_airgap() {
        return;
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return;
    };
    let now = cpu::now_nanos();
    st.poll_interfaces(now);
    let irq_capable = st
        .engine
        .ifaces
        .iter()
        .any(|ki| ki.hw.irq_stats().mode == IrqMode::Msi);
    NET_IRQ_CAPABLE.store(irq_capable, Ordering::Release);
    NET_READY.store(st.engine.router.is_ready(), Ordering::Release);
}
