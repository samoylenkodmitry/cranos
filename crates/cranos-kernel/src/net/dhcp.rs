//! One DHCP exchange. The driver owns the clock and the RX/TX rings. No step
//! polls a device or waits for a reply.
type Ip = [u8; 4];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Lease {
    pub ip: Ip,
    pub mask: Ip,
    pub gw: Ip,
    pub dns: Ip,
    pub ntp: Ip,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Action {
    Discover,
    Request { ip: Ip, server: Ip },
    Bind(Lease),
    Timeout,
}

pub struct Client {
    pub xid: u32,
    deadline: u64,
    interval: u64,
    retry: bool,
    offer: Option<(Ip, Ip)>,
}

impl Client {
    #[cfg(test)]
    pub fn start(now: u64, interval: u64) -> Self {
        Self::start_for(now, interval, 0)
    }

    pub fn start_for(now: u64, interval: u64, iface_salt: u32) -> Self {
        Self {
            xid: 0x4352_414Eu32 ^ (now as u32) ^ iface_salt.wrapping_mul(0x9E37_79B9),
            deadline: now.saturating_add(interval),
            interval,
            retry: true,
            offer: None,
        }
    }

    pub fn tick(&mut self, now: u64) -> Option<Action> {
        if now < self.deadline {
            return None;
        }
        if self.retry && self.offer.is_none() {
            self.retry = false;
            self.deadline = now.saturating_add(self.interval);
            return Some(Action::Discover);
        }
        Some(Action::Timeout)
    }

    pub fn receive(&mut self, now: u64, kind: u8, server: Ip, lease: Lease) -> Option<Action> {
        match (self.offer, kind) {
            (None, 2) if lease.ip != [0; 4] && server != [0; 4] => {
                self.offer = Some((lease.ip, server));
                self.deadline = now.saturating_add(self.interval);
                Some(Action::Request {
                    ip: lease.ip,
                    server,
                })
            }
            (Some((ip, selected)), 5) if lease.ip == ip && server == selected => {
                Some(Action::Bind(lease))
            }
            (Some((_, selected)), 6) if server == selected => Some(Action::Timeout),
            _ => None,
        }
    }

    pub fn packet(&self, mac: [u8; 6], request: Option<(Ip, Ip)>) -> [u8; 300] {
        let mut p = [0; 300];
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

#[cfg(test)]
mod tests {
    use super::*;
    const SERVER: Ip = [10, 0, 2, 2];
    const LEASE: Lease = Lease {
        ip: [10, 0, 2, 15],
        mask: [255, 255, 255, 0],
        gw: SERVER,
        dns: SERVER,
        ntp: [0; 4],
    };

    #[test]
    fn missing_server_costs_one_send_per_deadline() {
        let mut c = Client::start(10, 100);
        for now in 10..110 {
            assert_eq!(c.tick(now), None);
        }
        assert_eq!(c.tick(110), Some(Action::Discover));
        assert_eq!(c.tick(110), None);
        assert_eq!(c.tick(210), Some(Action::Timeout));
    }

    #[test]
    fn only_the_selected_server_can_confirm_an_offer() {
        let mut c = Client::start(10, 100);
        assert_eq!(c.receive(11, 5, SERVER, LEASE), None);
        let ip = LEASE.ip;
        assert_eq!(
            c.receive(12, 2, SERVER, LEASE),
            Some(Action::Request { ip, server: SERVER })
        );
        assert_eq!(c.receive(13, 5, [1; 4], LEASE), None);
        assert_eq!(
            c.receive(
                14,
                5,
                SERVER,
                Lease {
                    ip: [2; 4],
                    ..LEASE
                }
            ),
            None
        );
        assert_eq!(c.receive(15, 5, SERVER, LEASE), Some(Action::Bind(LEASE)));
        let discover = c.packet([3; 6], None);
        let request = c.packet([3; 6], Some((ip, SERVER)));
        assert_eq!(&discover[4..8], &request[4..8]);
        assert_eq!(discover[242], 1);
        assert_eq!(request[242], 3);
        assert_eq!(&request[245..249], &ip);
        assert_eq!(&request[251..255], &SERVER);
        assert_eq!(&discover[243..250], &[55, 4, 1, 3, 6, 42, 255]);
        assert_eq!(&request[255..262], &[55, 4, 1, 3, 6, 42, 255]);
    }

    #[test]
    fn a_lost_ack_or_rejection_never_assigns_an_unconfirmed_address() {
        for denied in [false, true] {
            let mut c = Client::start(10, 100);
            c.receive(109, 2, SERVER, LEASE);
            assert_eq!(c.tick(110), None);
            let result = if denied {
                c.receive(111, 6, SERVER, LEASE)
            } else {
                c.tick(209)
            };
            assert_eq!(result, Some(Action::Timeout));
        }
    }
}
