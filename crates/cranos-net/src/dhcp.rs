//! Pure RFC 2131 DHCPv4 client state machine and LAN DHCP server audit helpers.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

pub use cranos_runtime::kernel_net_process_hotpath::{
    DhcpReplySpec, parse_dhcp_reply_frame, write_dhcp_audit_line_into,
};

type Ip = [u8; 4];

/// IPv4 address lease learned from DHCP or static boot fallback.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DhcpLease {
    /// Assigned host IPv4 address.
    pub ip: Ip,
    /// Subnet mask.
    pub mask: Ip,
    /// Default router / gateway IPv4 address.
    pub gw: Ip,
    /// DNS server IPv4 address.
    pub dns: Ip,
    /// NTP server advertised via Option 42, or `[0; 4]` if absent.
    pub ntp: Ip,
}

/// Output transition requested by [`DhcpClient`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DhcpAction {
    /// Transmit a `DHCPDISCOVER` broadcast.
    Discover,
    /// Transmit a `DHCPREQUEST` broadcast selecting `(ip, server)`.
    Request {
        /// Offered IPv4 address.
        ip: Ip,
        /// Responding DHCP server identifier.
        server: Ip,
    },
    /// Commit the acknowledged lease to the interface.
    Bind(DhcpLease),
    /// Give up on the current acquisition attempt (timeout or NAK).
    Timeout,
}

/// Single-interface RFC 2131 DHCPv4 state machine.
pub struct DhcpClient {
    /// Transaction identifier echoed by the DHCP server.
    pub xid: u32,
    deadline: u64,
    interval: u64,
    retry: bool,
    offer: Option<(Ip, Ip)>,
}

impl DhcpClient {
    /// Starts a new DHCPv4 exchange with `now` timestamp, retry `interval`, and per-interface salt.
    pub fn start_for(now: u64, interval: u64, iface_salt: u32) -> Self {
        Self {
            xid: 0x4352_414Eu32 ^ (now as u32) ^ iface_salt.wrapping_mul(0x9E37_79B9),
            deadline: now.saturating_add(interval),
            interval,
            retry: true,
            offer: None,
        }
    }

    /// Advances timers and returns a retry or timeout action if `now` reached the deadline.
    pub fn tick(&mut self, now: u64) -> Option<DhcpAction> {
        if now < self.deadline {
            return None;
        }
        if self.retry && self.offer.is_none() {
            self.retry = false;
            self.deadline = now.saturating_add(self.interval);
            return Some(DhcpAction::Discover);
        }
        Some(DhcpAction::Timeout)
    }

    /// Processes a decoded DHCP reply (`kind`: `2` = OFFER, `5` = ACK, `6` = NAK).
    pub fn receive(
        &mut self,
        now: u64,
        kind: u8,
        server: Ip,
        lease: DhcpLease,
    ) -> Option<DhcpAction> {
        match (self.offer, kind) {
            (None, 2) if lease.ip != [0; 4] && server != [0; 4] => {
                self.offer = Some((lease.ip, server));
                self.deadline = now.saturating_add(self.interval);
                Some(DhcpAction::Request {
                    ip: lease.ip,
                    server,
                })
            }
            (Some((ip, selected)), 5) if lease.ip == ip && server == selected => {
                Some(DhcpAction::Bind(lease))
            }
            (Some((_, selected)), 6) if server == selected => Some(DhcpAction::Timeout),
            _ => None,
        }
    }

    /// Encodes a 300-byte BOOTP/DHCP DISCOVER (`request == None`) or REQUEST packet.
    pub fn packet(&self, mac: [u8; 6], request: Option<(Ip, Ip)>) -> [u8; 300] {
        let mut p = [0u8; 300];
        p[..3].copy_from_slice(&[1, 1, 6]);
        p[4..8].copy_from_slice(&self.xid.to_be_bytes());
        p[10] = 0x80;
        p[28..34].copy_from_slice(&mac);
        p[236..240].copy_from_slice(&[99, 130, 83, 99]);
        p[240..243].copy_from_slice(&[53, 1, if request.is_some() { 3 } else { 1 }]);
        let mut o = 243;
        if let Some((ip, server)) = request {
            for (code, value) in [(50, ip), (54, server)] {
                p[o..o + 2].copy_from_slice(&[code, 4]);
                p[o + 2..o + 6].copy_from_slice(&value);
                o += 6;
            }
        }
        p[o..o + 7].copy_from_slice(&[55, 4, 1, 3, 6, 42, 255]);
        p
    }
}

/// Parses a raw Ethernet frame carrying a DHCPv4 reply matching `xid` (and optional client MAC).
pub fn parse_dhcp_reply(
    frame: &[u8],
    xid: u32,
    expected_mac: Option<[u8; 6]>,
) -> Option<DhcpReplySpec> {
    parse_dhcp_reply_frame(frame, xid, expected_mac)
}

/// Builds a 300-byte RFC 2131 `DHCPINFORM` packet for zero-lease DHCP server discovery.
pub fn build_inform_packet(xid: u32, local_ip: Ip, local_mac: [u8; 6]) -> [u8; 300] {
    let mut inform = [0u8; 300];
    inform[0] = 1;
    inform[1] = 1;
    inform[2] = 6;
    inform[4..8].copy_from_slice(&xid.to_be_bytes());
    inform[10..12].copy_from_slice(&0x8000u16.to_be_bytes());
    inform[12..16].copy_from_slice(&local_ip);
    inform[28..34].copy_from_slice(&local_mac);
    inform[236..240].copy_from_slice(&[99, 130, 83, 99]);
    inform[240..249].copy_from_slice(&[53, 1, 8, 55, 3, 1, 3, 6, 255]);
    inform
}

/// Builds a 300-byte passive `DHCPDISCOVER` probe using a locally-administered probe MAC.
pub fn build_discover_probe_packet(xid: u32, probe_mac: [u8; 6]) -> [u8; 300] {
    let mut disc = [0u8; 300];
    disc[0] = 1;
    disc[1] = 1;
    disc[2] = 6;
    disc[4..8].copy_from_slice(&xid.to_be_bytes());
    disc[10..12].copy_from_slice(&0x8000u16.to_be_bytes());
    disc[28..34].copy_from_slice(&probe_mac);
    disc[236..240].copy_from_slice(&[99, 130, 83, 99]);
    disc[240..249].copy_from_slice(&[53, 1, 1, 55, 3, 1, 3, 6, 255]);
    disc
}

/// One responding DHCP server observed during a passive LAN audit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DhcpAuditEntry {
    /// Server IPv4 identifier.
    pub server_ip: Ip,
    /// Ethernet source MAC of the server reply.
    pub server_mac: [u8; 6],
    /// Offered client IPv4 address (`yiaddr`).
    pub yiaddr: Ip,
    /// Advertised router/gateway IPv4 address.
    pub router: Ip,
    /// Advertised DNS IPv4 address.
    pub dns: Ip,
    /// Reply classification (`"ACK/INFORM"` or `"OFFER"`).
    pub kind: &'static str,
}

/// Deduplicating collector for active and rogue LAN DHCP server audits.
pub struct DhcpAuditCollector {
    xid_inform: u32,
    xid_disc: u32,
    servers: Vec<DhcpAuditEntry>,
}

impl DhcpAuditCollector {
    /// Creates an audit collector matching `xid_inform` (`ACK`) and `xid_disc` (`OFFER`).
    pub fn new(xid_inform: u32, xid_disc: u32) -> Self {
        Self {
            xid_inform,
            xid_disc,
            servers: Vec::with_capacity(4),
        }
    }

    /// Inspects one Ethernet frame; returns `true` if it matched one of our audit probes.
    pub fn observe_frame(&mut self, frame: &[u8]) -> bool {
        if frame.len() < 14 {
            return false;
        }
        let hit = parse_dhcp_reply(frame, self.xid_inform, None)
            .filter(|r| r.msg_type == 5)
            .map(|r| (r, "ACK/INFORM"))
            .or_else(|| {
                parse_dhcp_reply(frame, self.xid_disc, None)
                    .filter(|r| r.msg_type == 2)
                    .map(|r| (r, "OFFER"))
            });
        let Some((r, kind)) = hit else {
            return false;
        };
        let mut smac = [0u8; 6];
        smac.copy_from_slice(&frame[6..12]);
        if !self
            .servers
            .iter()
            .any(|s| s.server_ip == r.server_ip && s.server_mac == smac)
        {
            self.servers.push(DhcpAuditEntry {
                server_ip: r.server_ip,
                server_mac: smac,
                yiaddr: r.yiaddr,
                router: r.router,
                dns: r.dns,
                kind,
            });
        }
        true
    }

    /// Returns all unique responding DHCP servers seen so far.
    pub fn servers(&self) -> &[DhcpAuditEntry] {
        &self.servers
    }

    /// Formats the human-readable DHCP audit report for `duration_ms`.
    pub fn format_report(&self, duration_ms: u64) -> String {
        let status = match self.servers.len() {
            0 => "NO DHCP SERVERS RESPONDED",
            1 => "OK (1 DHCP server)",
            _ => "ALERT: MULTIPLE / ROGUE DHCP SERVERS DETECTED!",
        };
        let mut out = String::with_capacity(64 + self.servers.len() * 112);
        let _ = writeln!(out, "DHCP Audit ({duration_ms}ms): {status}");
        for (i, s) in self.servers.iter().enumerate() {
            write_dhcp_audit_line_into(
                &mut out,
                i,
                s.kind,
                s.server_ip,
                s.server_mac,
                s.yiaddr,
                s.router,
                s.dns,
            );
        }
        out
    }
}
