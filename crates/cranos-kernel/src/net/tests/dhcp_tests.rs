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
