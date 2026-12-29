use alloc::boxed::Box;
use core::sync::atomic::Ordering;

use cranos_net::device::{API_PORT, MAX_TCP_CONNS, NetDevice};
use cranos_net::engine::EngineEvent;
use cranos_net::wire::{format_ipv4_buf, format_mac_buf};
use cranos_runtime::net_iface::IfaceId;

use crate::kprintln;

use super::super::listener::ApiConnState;
use super::state::{CLAIMED_NIC_BDFS, NET_IFACE_REV, NetStack, PRIMARY_IPV4_BITS};

impl NetStack {
    pub(super) fn register_device(&mut self, hw: Box<dyn NetDevice>, now: u64) -> Option<IfaceId> {
        let (id, pci_loc) = self.engine.register_device(hw, now)?;
        CLAIMED_NIC_BDFS.record(pci_loc);
        NET_IFACE_REV.fetch_add(1, Ordering::Release);
        Some(id)
    }

    pub(super) fn log_interface_ready(&self, id: IfaceId) {
        let Some(ki) = self.engine.iface_by_id(id) else {
            return;
        };
        let Some(iface) = self.engine.router.interface(id) else {
            return;
        };
        let pci = ki.hw.pci_loc();
        let ip = iface.ip();
        let gw = iface.ipv4.map_or([0; 4], |l| l.gw);
        let mut mac_buf = [0u8; 17];
        format_mac_buf(iface.mac, &mut mac_buf);
        let mac_s = core::str::from_utf8(&mac_buf).unwrap_or("00:00:00:00:00:00");
        let mut ip_buf = [0u8; 15];
        let ip_s = if ip != [0; 4] {
            let n = format_ipv4_buf(ip, &mut ip_buf);
            core::str::from_utf8(&ip_buf[..n]).unwrap_or("unassigned")
        } else {
            "unassigned"
        };
        let mut gw_buf = [0u8; 15];
        let gw_s = if gw != [0; 4] {
            let n = format_ipv4_buf(gw, &mut gw_buf);
            core::str::from_utf8(&gw_buf[..n]).unwrap_or("-")
        } else {
            "-"
        };
        kprintln!(
            "[net] Ready {} ({}) {:02x}:{:02x}.{} MAC={} link={} ({}Mbps {}) IP={} GW={} auth={} API=:{}(http) VNC=:{}(rfb)",
            ki.hw.driver_name(),
            iface.name,
            pci.0,
            pci.1,
            pci.2,
            mac_s,
            if iface.link_up { "UP" } else { "DOWN" },
            iface.speed_mbps,
            if iface.full_duplex { "FD" } else { "HD" },
            ip_s,
            gw_s,
            if self.auth_token.is_empty() {
                "open"
            } else {
                "bearer"
            },
            API_PORT,
            self.vnc_port()
        );
    }

    pub(super) fn apply_engine_events(&mut self) {
        let mut events = core::mem::take(&mut self.engine_events_scratch);
        for ev in events.drain(..) {
            match ev {
                EngineEvent::LinkUp { .. } => {
                    crate::boot_trace::record_nic_link();
                    NET_IFACE_REV.fetch_add(1, Ordering::Release);
                }
                EngineEvent::LinkDown { iface } => {
                    PRIMARY_IPV4_BITS.store(self.engine.primary_ipv4_bits(), Ordering::Release);
                    NET_IFACE_REV.fetch_add(1, Ordering::Release);
                    let mut closed = 0usize;
                    for ci in 0..MAX_TCP_CONNS {
                        if self.api_conns[ci].state != ApiConnState::Free
                            && self.api_conns[ci].tuple.iface == iface
                        {
                            self.reset_api_conn(ci);
                            closed += 1;
                        }
                    }
                    if let Some(st) = self.engine.router.interface(iface) {
                        kprintln!(
                            "[net] Interface {} link DOWN (closed {} bound conn(s))",
                            st.name,
                            closed
                        );
                    }
                }
                EngineEvent::AddressBound {
                    iface,
                    lease,
                    effective_dns,
                    from_dhcp,
                } => {
                    PRIMARY_IPV4_BITS.store(self.engine.primary_ipv4_bits(), Ordering::Release);
                    crate::boot_trace::record_ipv4_ready();
                    if from_dhcp {
                        crate::boot_trace::record_dhcp_ready();
                    }
                    if effective_dns != [0; 4] {
                        crate::boot_trace::record_dns_configured();
                    }
                    NET_IFACE_REV.fetch_add(1, Ordering::Release);
                    let name = self
                        .engine
                        .router
                        .interface(iface)
                        .map(|i| i.name.as_str())
                        .unwrap_or("");
                    let mut ip_b = [0u8; 15];
                    let mut mask_b = [0u8; 15];
                    let mut gw_b = [0u8; 15];
                    let mut dns_b = [0u8; 15];
                    let ip_n = format_ipv4_buf(lease.ip, &mut ip_b);
                    let mask_n = format_ipv4_buf(lease.mask, &mut mask_b);
                    let gw_n = format_ipv4_buf(lease.gw, &mut gw_b);
                    let dns_n = format_ipv4_buf(effective_dns, &mut dns_b);
                    kprintln!(
                        "[net] {} IP={} Mask={} GW={} DNS={} ({})",
                        if from_dhcp {
                            "DHCP lease"
                        } else {
                            "Static IPv4 fallback active"
                        },
                        core::str::from_utf8(&ip_b[..ip_n]).unwrap_or("0.0.0.0"),
                        core::str::from_utf8(&mask_b[..mask_n]).unwrap_or("0.0.0.0"),
                        core::str::from_utf8(&gw_b[..gw_n]).unwrap_or("0.0.0.0"),
                        core::str::from_utf8(&dns_b[..dns_n]).unwrap_or("0.0.0.0"),
                        name
                    );
                }
            }
        }
        self.engine_events_scratch = events;
    }

    pub(in crate::net) fn begin_address(&mut self, idx: usize, now: u64, interval: u64) {
        self.engine_events_scratch.clear();
        self.engine
            .begin_dhcp(idx, now, interval, &mut self.engine_events_scratch);
        self.apply_engine_events();
    }

    pub(in crate::net) fn sync_interface_link(&mut self, idx: usize, now: u64) -> bool {
        self.engine_events_scratch.clear();
        let up = self
            .engine
            .sync_interface_link(idx, now, &mut self.engine_events_scratch);
        self.apply_engine_events();
        up
    }

    pub(super) fn poll_interfaces(&mut self, now: u64) {
        self.engine_events_scratch.clear();
        self.engine
            .poll_interfaces(now, &mut self.engine_events_scratch);
        self.apply_engine_events();
    }
}
