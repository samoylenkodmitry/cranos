use cranos_runtime::gpu_protocol::{
    Frame, FrameDecoder, FrameHeader, Opcode, ServiceBackingRegions, WireStatus,
};
use cranos_runtime::gpu_service::{ClientGrant, ShmWindow, VIRTIO_GPU_CAPSET_VENUS};
use cranos_runtime::npt_plan::PAGE_4K;
use cranos_runtime::venus_bridge::{
    Attach, CardToken, GuestNptAction, VIRTIO_GPU_BLOB_MEM_HOST3D, VIRTIO_GPU_CMD_CTX_CREATE,
    VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB, VIRTIO_GPU_CMD_RESOURCE_MAP_BLOB,
    VIRTIO_GPU_CMD_RESOURCE_UNMAP_BLOB, VIRTIO_GPU_CMD_SUBMIT_3D, VIRTIO_GPU_FLAG_FENCE,
    VenusBridge,
};
use std::collections::{BTreeMap, HashMap};

const RAM: u64 = 0x2_0000_0000;
const WINDOW: u64 = 0x4_0000_0000;
const PAGES: u64 = 64;

#[derive(Default)]
struct Service {
    workers: HashMap<u32, HashMap<u32, u64>>,
    pages: BTreeMap<u64, (u32, u32, u64)>,
    pins: HashMap<u64, Vec<u64>>,
    failing_maps: usize,
    holds_fences: bool,
    dead: Option<u32>,
}

impl Service {
    fn bridge(&mut self, clients: usize) -> VenusBridge {
        let regions = ServiceBackingRegions {
            service_ram_hpa: RAM,
            service_ram_bytes: PAGES * PAGE_4K,
            gpu_bar1: None,
        };
        let mut bridge = VenusBridge::new(regions, clients).unwrap();
        self.run(&mut bridge);
        bridge
    }

    fn run(&mut self, bridge: &mut VenusBridge) {
        loop {
            let bytes = bridge.drain_service_tx(1 << 20);
            if bytes.is_empty() {
                return;
            }
            let mut decoder = FrameDecoder::new();
            decoder.push_bytes(&bytes).unwrap();
            while let Some(frame) = decoder.next_frame().unwrap() {
                if let Some((status, payload)) = self.answer(&frame) {
                    let header = FrameHeader {
                        status_or_flags: status as u32,
                        payload_len: payload.len() as u32,
                        ..frame.header
                    };
                    bridge
                        .push_service_rx(&Frame { header, payload }.encode().unwrap())
                        .unwrap();
                }
            }
        }
    }

    fn answer(&mut self, frame: &Frame) -> Option<(WireStatus, Vec<u8>)> {
        let worker = frame.header.client_generation;
        let word = |at: usize| u32::from_le_bytes(frame.payload[at..at + 4].try_into().unwrap());
        let long = |at: usize| u64::from_le_bytes(frame.payload[at..at + 8].try_into().unwrap());
        let words = |list: &[u32]| {
            list.iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        };
        if frame.header.opcode == Opcode::ConfirmRevocation {
            for page in self.pins.remove(&long(0)).expect("a pin ends one time") {
                self.pages.remove(&page);
            }
            return Some((WireStatus::Ok, Vec::new()));
        }
        if self.dead == Some(worker) && frame.header.opcode != Opcode::ClientClose {
            return Some((WireStatus::WorkerDead, Vec::new()));
        }
        let payload = match frame.header.opcode {
            Opcode::Hello => words(&[8, 0, 16, 1]),
            Opcode::ClientOpen => {
                assert!(self.workers.insert(worker, HashMap::new()).is_none());
                words(&[1000 + worker, 0, 16, 0])
            }
            Opcode::ClientClose => {
                self.workers
                    .remove(&worker)
                    .expect("a worker ends one time");
                Vec::new()
            }
            Opcode::CreateBlob => {
                self.workers
                    .get_mut(&worker)
                    .unwrap()
                    .insert(word(0), long(24) / PAGE_4K);
                words(&[1, 0])
            }
            Opcode::MapBlob if self.failing_maps > 0 => {
                self.failing_maps -= 1;
                return Some((WireStatus::Renderer, Vec::new()));
            }
            Opcode::MapBlob => {
                let (blob, pin) = (word(0), long(8));
                let count = self.workers[&worker][&blob];
                let free: Vec<u64> = (0..PAGES)
                    .filter(|page| !self.pages.contains_key(page))
                    .collect();
                let taken = free[..count as usize].to_vec();
                let mut payload = (count * PAGE_4K).to_le_bytes().to_vec();
                payload.extend(words(&[1, count as u32]));
                for (index, page) in taken.iter().enumerate() {
                    self.pages.insert(*page, (worker, blob, index as u64));
                    payload.extend(page.to_le_bytes());
                    payload.extend(1u64.to_le_bytes());
                }
                self.pins.insert(pin, taken);
                payload
            }
            Opcode::CreateFence | Opcode::SubmitFenced | Opcode::PollFences
                if self.holds_fences =>
            {
                return None;
            }
            _ => Vec::new(),
        };
        Some((WireStatus::Ok, payload))
    }
}

type View = Vec<(u64, (u32, u32, u64))>;

struct Guest {
    grant: ClientGrant,
    pages: BTreeMap<u64, u64>,
    answers: Vec<u16>,
}

impl Guest {
    fn open(bridge: &mut VenusBridge, service: &mut Service) -> Self {
        let window = ShmWindow::new(WINDOW, 16 << 20).unwrap();
        let grant = bridge.register_client(window, 8 << 20, 1280, 720).unwrap();
        service.run(bridge);
        let mut guest = Self::with(grant);
        let mut context = words(&[5, VIRTIO_GPU_CAPSET_VENUS]);
        context.extend([0; 64]);
        guest.command(bridge, service, VIRTIO_GPU_CMD_CTX_CREATE, 0, &context);
        guest
    }

    fn with(grant: ClientGrant) -> Self {
        Self {
            grant,
            pages: BTreeMap::new(),
            answers: Vec::new(),
        }
    }

    fn send(
        &self,
        bridge: &mut VenusBridge,
        command: u32,
        flags: u32,
        body: &[u8],
    ) -> Result<(), String> {
        let mut bytes = words(&[command, flags, 7, 0, 1, 0]);
        bytes.extend(body);
        bridge.submit_guest_cmd(self.grant, 1, &bytes, 64)
    }

    fn command(
        &mut self,
        bridge: &mut VenusBridge,
        service: &mut Service,
        command: u32,
        flags: u32,
        body: &[u8],
    ) {
        self.send(bridge, command, flags, body).unwrap();
        service.run(bridge);
        self.take_actions(bridge);
        service.run(bridge);
    }

    fn blob(
        &mut self,
        bridge: &mut VenusBridge,
        service: &mut Service,
        id: u32,
        page: u64,
        count: u64,
    ) {
        let mut create = words(&[id, VIRTIO_GPU_BLOB_MEM_HOST3D, 1, 0, 0, 0]);
        create.extend((count * PAGE_4K).to_le_bytes());
        self.command(
            bridge,
            service,
            VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB,
            0,
            &create,
        );
        let mut map = words(&[id, 0]);
        map.extend((page * PAGE_4K).to_le_bytes());
        self.command(bridge, service, VIRTIO_GPU_CMD_RESOURCE_MAP_BLOB, 0, &map);
    }

    fn apply(&mut self, bridge: &mut VenusBridge, action: GuestNptAction) {
        match action {
            GuestNptAction::Map(spans) => {
                for span in spans {
                    for at in (0..span.byte_len()).step_by(PAGE_4K as usize) {
                        let page = (span.host_hpa + at - RAM) / PAGE_4K;
                        assert!(self.pages.insert(span.guest_gpa + at, page).is_none());
                    }
                }
            }
            GuestNptAction::Unmap {
                revocation_id,
                guest_range,
            } => {
                self.pages.retain(|gpa, _| !guest_range.contains(gpa));
                bridge.confirm_guest_npt_unmapped(revocation_id).unwrap();
            }
        }
    }

    fn take_actions(&mut self, bridge: &mut VenusBridge) {
        while let Some(done) = bridge.pop_guest_completion(self.grant) {
            self.answers.push(done.token);
            if let Some(action) = done.npt_action {
                self.apply(bridge, action);
            }
        }
    }

    fn view(&self, service: &Service) -> View {
        self.pages
            .iter()
            .map(|(gpa, page)| (*gpa, service.pages[page]))
            .collect()
    }

    fn sees_only_itself(&self, service: &Service) {
        for (gpa, page) in &self.pages {
            let owner = service.pages.get(page).map(|owner| u64::from(owner.0));
            assert_eq!(
                owner,
                Some(self.grant.client_generation),
                "page {gpa:#x} belongs to another program"
            );
        }
    }

    fn park(mut self, bridge: &mut VenusBridge, token: CardToken, now: u64) {
        for action in bridge.park(self.grant, token, now).unwrap() {
            self.apply(bridge, action);
        }
        assert!(self.pages.is_empty(), "the old guest keeps no page");
    }
}

fn words(list: &[u32]) -> Vec<u8> {
    list.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn token(program: &str, copy: u64) -> CardToken {
    CardToken {
        program: program.into(),
        copy,
    }
}

fn wake(bridge: &mut VenusBridge, service: &mut Service, token: &CardToken) -> Guest {
    let grant = bridge.attach(token).unwrap();
    service.run(bridge);
    assert_eq!(bridge.attach_state(grant), Attach::Ready);
    let mut guest = Guest::with(grant);
    guest.take_actions(bridge);
    bridge.attached(grant);
    guest
}

#[test]
fn a_woken_program_finds_its_own_card_again() {
    let mut service = Service::default();
    let mut bridge = service.bridge(2);
    let mut first = Guest::open(&mut bridge, &mut service);
    first.blob(&mut bridge, &mut service, 1, 0, 3);
    first.blob(&mut bridge, &mut service, 2, 8, 2);
    let before = first.view(&service);
    first.park(&mut bridge, token("text", 5), 100);
    service.run(&mut bridge);
    assert!(service.pages.is_empty(), "the service has its pages back");
    assert!(
        !bridge.needs_service_poll(),
        "a parked program costs no time"
    );

    // Another program takes the pages.
    let mut second = Guest::open(&mut bridge, &mut service);
    second.blob(&mut bridge, &mut service, 1, 0, 4);
    let parked = bridge.parked();
    assert_eq!(
        (
            parked[0].program.as_str(),
            parked[0].since_ns,
            parked[0].blob_bytes
        ),
        ("text", 100, 5 * PAGE_4K)
    );

    let mut woken = wake(&mut bridge, &mut service, &token("text", 5));
    assert_eq!(woken.view(&service), before);
    woken.sees_only_itself(&service);
    second.sees_only_itself(&service);
    assert!(bridge.parked().is_empty());
    // It goes on: a new blob, and an old one goes.
    woken.blob(&mut bridge, &mut service, 3, 16, 1);
    woken.command(
        &mut bridge,
        &mut service,
        VIRTIO_GPU_CMD_RESOURCE_UNMAP_BLOB,
        0,
        &words(&[1, 0]),
    );
    assert_eq!(woken.pages.len(), 3);
}

#[test]
fn a_token_works_one_time_and_only_for_its_copy() {
    let mut service = Service::default();
    let mut bridge = service.bridge(2);
    let mut guest = Guest::open(&mut bridge, &mut service);
    guest.blob(&mut bridge, &mut service, 1, 0, 1);
    guest.park(&mut bridge, token("text", 5), 0);
    service.run(&mut bridge);
    for wrong in [token("text", 4), token("other", 5)] {
        assert!(bridge.attach(&wrong).is_err());
    }
    let woken = wake(&mut bridge, &mut service, &token("text", 5));
    assert!(bridge.attach(&token("text", 5)).is_err(), "a used token");
    woken.park(&mut bridge, token("text", 9), 0);
    service.run(&mut bridge);
    assert!(
        bridge.attach(&token("text", 5)).is_err(),
        "the token of the older copy"
    );

    assert!(bridge.holds(&token("text", 9)) && !bridge.holds(&token("text", 5)));
    assert!(bridge.end_parked("text").is_some());
    service.run(&mut bridge);
    assert!(service.workers.is_empty() && service.pages.is_empty());
    assert!(
        bridge.attach(&token("text", 9)).is_err(),
        "the container has ended"
    );
    assert!(bridge.end_parked("text").is_none() && !bridge.holds(&token("text", 9)));

    // A new service knows no old token.
    let guest = Guest::open(&mut bridge, &mut service);
    guest.park(&mut bridge, token("text", 9), 0);
    let mut bridge = Service::default().bridge(2);
    assert!(bridge.attach(&token("text", 9)).is_err());
}

#[test]
fn a_guest_with_open_work_is_not_parked() {
    let mut service = Service::default();
    let mut bridge = service.bridge(2);
    let mut guest = Guest::open(&mut bridge, &mut service);
    assert!(bridge.is_quiet(guest.grant));
    let mut map = words(&[1, 0]);
    map.extend(0u64.to_le_bytes());
    // An answer that the guest does not have yet.
    guest
        .send(&mut bridge, VIRTIO_GPU_CMD_RESOURCE_MAP_BLOB, 0, &map)
        .unwrap();
    assert!(!bridge.is_quiet(guest.grant));
    assert!(bridge.park(guest.grant, token("text", 1), 0).is_err());
    guest.take_actions(&mut bridge);
    assert!(bridge.is_quiet(guest.grant));
    // A command that the card still works on.
    service.holds_fences = true;
    guest
        .send(
            &mut bridge,
            VIRTIO_GPU_CMD_SUBMIT_3D,
            VIRTIO_GPU_FLAG_FENCE,
            &words(&[4, 0, 1]),
        )
        .unwrap();
    service.run(&mut bridge);
    guest.take_actions(&mut bridge);
    assert!(!bridge.is_quiet(guest.grant));
    assert!(bridge.park(guest.grant, token("text", 1), 0).is_err());
    assert!(bridge.parked().is_empty());
}

#[test]
fn a_new_guest_waits_until_the_old_one_has_no_page() {
    let mut service = Service::default();
    let mut bridge = service.bridge(2);
    let mut old = Guest::open(&mut bridge, &mut service);
    old.blob(&mut bridge, &mut service, 1, 0, 1);
    let actions = bridge.park(old.grant, token("text", 1), 0).unwrap();
    assert!(
        bridge.attach(&token("text", 1)).is_err(),
        "the old guest has a page"
    );
    assert!(
        old.send(
            &mut bridge,
            VIRTIO_GPU_CMD_RESOURCE_UNMAP_BLOB,
            0,
            &words(&[1, 0])
        )
        .is_err()
    );
    for action in actions {
        old.apply(&mut bridge, action);
    }
    wake(&mut bridge, &mut service, &token("text", 1)).sees_only_itself(&service);
}

#[test]
fn a_failed_attach_can_try_again() {
    let mut service = Service::default();
    let mut bridge = service.bridge(2);
    let mut guest = Guest::open(&mut bridge, &mut service);
    guest.blob(&mut bridge, &mut service, 1, 0, 2);
    guest.blob(&mut bridge, &mut service, 2, 4, 1);
    let before = guest.view(&service);
    guest.park(&mut bridge, token("text", 1), 0);
    service.failing_maps = 1;
    let grant = bridge.attach(&token("text", 1)).unwrap();
    assert_eq!(bridge.attach_state(grant), Attach::Waiting);
    service.run(&mut bridge);
    assert_eq!(bridge.attach_state(grant), Attach::Failed);
    bridge.attach_again(grant).unwrap();
    service.run(&mut bridge);
    assert_eq!(bridge.attach_state(grant), Attach::Ready);
    let mut woken = Guest::with(grant);
    woken.take_actions(&mut bridge);
    assert_eq!(
        woken.view(&service),
        before,
        "the guest has each page one time"
    );
    bridge.attached(grant);

    // No page stays behind when the second try fails too.
    woken.park(&mut bridge, token("text", 2), 0);
    service.failing_maps = 2;
    let grant = bridge.attach(&token("text", 2)).unwrap();
    service.run(&mut bridge);
    bridge.attach_again(grant).unwrap();
    service.failing_maps = 1;
    service.run(&mut bridge);
    assert_eq!(bridge.attach_state(grant), Attach::Failed);
    for action in bridge.close_client(grant).unwrap() {
        Guest::with(grant).apply(&mut bridge, action);
    }
    service.run(&mut bridge);
    assert!(service.workers.is_empty() && service.pages.is_empty());
}

#[test]
fn the_end_of_a_worker_ends_only_its_own_program() {
    let mut service = Service::default();
    let mut bridge = service.bridge(2);
    let mut guest = Guest::open(&mut bridge, &mut service);
    guest.blob(&mut bridge, &mut service, 1, 0, 1);
    let worker = guest.grant.client_generation as u32;
    guest.park(&mut bridge, token("text", 1), 0);
    service.run(&mut bridge);
    let mut other = Guest::open(&mut bridge, &mut service);
    other.blob(&mut bridge, &mut service, 1, 0, 1);
    service.dead = Some(worker);
    let grant = bridge.attach(&token("text", 1)).unwrap();
    service.run(&mut bridge);
    assert_eq!(bridge.attach_state(grant), Attach::Failed);
    assert!(bridge.close_client(grant).unwrap().is_empty());
    other.sees_only_itself(&service);

    let mut parked = Guest::open(&mut bridge, &mut service);
    parked.blob(&mut bridge, &mut service, 1, 0, 1);
    parked.park(&mut bridge, token("text", 2), 0);
    bridge.mark_service_dead();
    assert!(bridge.parked()[0].dead && !bridge.holds(&token("text", 2)));
    assert!(bridge.attach(&token("text", 2)).is_err());
}

#[test]
fn no_order_of_events_gives_a_page_to_another_program() {
    let mut random = 0x2545_F491_4F6C_DD1Du64;
    let mut next = |below: u64| {
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        random % below
    };
    let mut service = Service::default();
    let mut bridge = service.bridge(4);
    let mut running: Vec<(Guest, u32)> = Vec::new();
    let mut parked: Vec<(CardToken, View, u32)> = Vec::new();
    let mut wakes = 0;
    for copy in 0..20_000u64 {
        match next(5) {
            0 if running.len() + parked.len() < 4 => {
                running.push((Guest::open(&mut bridge, &mut service), 1));
            }
            1 if !running.is_empty() => {
                let index = next(running.len() as u64) as usize;
                let (guest, blob) = &mut running[index];
                if *blob <= 4 {
                    let count = 1 + next(3);
                    guest.blob(
                        &mut bridge,
                        &mut service,
                        *blob,
                        u64::from(*blob) * 8,
                        count,
                    );
                    *blob += 1;
                }
            }
            2 if !running.is_empty() => {
                let (guest, blob) = running.swap_remove(next(running.len() as u64) as usize);
                let token = token(&copy.to_string(), copy);
                let view = guest.view(&service);
                guest.park(&mut bridge, token.clone(), copy);
                parked.push((token, view, blob));
            }
            3 if !parked.is_empty() => {
                let (token, view, blob) = parked.swap_remove(next(parked.len() as u64) as usize);
                service.run(&mut bridge);
                let guest = wake(&mut bridge, &mut service, &token);
                assert_eq!(guest.view(&service), view);
                assert!(bridge.attach(&token).is_err());
                running.push((guest, blob));
                wakes += 1;
            }
            4 if next(4) == 0 && !running.is_empty() => {
                let (mut guest, _) = running.swap_remove(next(running.len() as u64) as usize);
                for action in bridge.close_client(guest.grant).unwrap() {
                    guest.apply(&mut bridge, action);
                }
            }
            _ if next(2) == 0 => service.run(&mut bridge),
            _ => {}
        }
        for (guest, _) in &running {
            guest.sees_only_itself(&service);
        }
    }
    assert!(wakes > 1000, "{wakes} wakes");
}
