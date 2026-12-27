use cranos_runtime::audio::{
    AudioConfig, FRAME_BYTES, OutputSink, PACKET_BYTES, PLAYBACK_BYTES, RATE,
    gaps::{Cause, Causes, Gap, GapSource, KEPT},
    mixer::{LEAD, LOW, Source},
    player::{Action, Frame, Player, Route, STALL_NS, position},
    spare_core::{Counts, SpareCore, TURN_NS},
};

const MS: u64 = 1_000_000;
const SOURCE: Source = Source::Process(1);
const OTHER: Source = Source::Process(2);
const PERIOD: usize = PACKET_BYTES / FRAME_BYTES;

struct Machine {
    player: Player,
    buffer: Vec<Frame>,
    route: Route,
    now: u64,
    position: Option<usize>,
    frozen: bool,
    next: usize,
    rejected: usize,
    speakers: Vec<usize>,
    gaps: u64,
    sounds: bool,
    silent: usize,
    pause: usize,
    headset: Vec<usize>,
}

fn frame(number: usize) -> Frame {
    [(number % 30_000 + 1) as i16, (number / 30_000 + 1) as i16]
}

fn number([low, high]: Frame) -> Option<usize> {
    (high != 0).then(|| (high as usize - 1) * 30_000 + low as usize - 1)
}

fn route(sink: OutputSink, muted: bool, headset: bool, device: bool) -> Route {
    let config = AudioConfig {
        volume_pct: 100,
        muted,
        output_sink: sink,
        ..AudioConfig::default()
    };
    Route::new(&config, headset, device)
}

impl Machine {
    fn new(route: Route) -> Self {
        let mut player = Player::new();
        assert!(player.open(SOURCE));
        Self {
            player,
            buffer: vec![[0; 2]; PLAYBACK_BYTES / FRAME_BYTES],
            route,
            now: 1_000 * MS,
            position: None,
            frozen: false,
            next: 0,
            rejected: 0,
            speakers: Vec::new(),
            gaps: 0,
            sounds: false,
            silent: 0,
            pause: 0,
            headset: Vec::new(),
        }
    }

    fn period(&mut self) {
        let pcm: Vec<u8> = (self.next..self.next + PERIOD)
            .flat_map(|n| frame(n).into_iter().flat_map(i16::to_le_bytes))
            .collect();
        self.next += PERIOD;
        self.rejected +=
            usize::from(self.player.mixer.write_or_drop(self.now, SOURCE, &pcm) == Some(0));
    }

    fn wait(&mut self, ns: u64) {
        let frames = |time: u64| (time as u128 * RATE as u128 / 1_000_000_000) as usize;
        let count = frames(self.now + ns) - frames(self.now);
        self.now += ns;
        if let (Some(at), false) = (&mut self.position, self.frozen) {
            for _ in 0..count {
                let heard = number(self.buffer[*at]);
                self.gaps += u64::from(self.sounds && heard.is_none());
                self.sounds = heard.is_some();
                if self.sounds {
                    self.silent += core::mem::take(&mut self.pause);
                } else if !self.speakers.is_empty() {
                    self.pause += 1;
                }
                self.speakers.extend(heard);
                *at = (*at + 1) % self.buffer.len();
            }
        }
    }

    fn step(&mut self) -> Action {
        let action = self
            .player
            .step(self.now, self.route, self.position, &mut self.buffer);
        let mixer = &self.player.mixer;
        assert_eq!(mixer.causes.total(), mixer.underruns);
        assert!(
            mixer
                .active_sources()
                .iter()
                .all(|s| s.causes.total() == s.underruns)
        );
        action
    }

    fn packet_step(&mut self) {
        if self.position.is_some() {
            assert_eq!(self.step(), Action::Keep);
        }
    }

    fn poll(&mut self) -> Action {
        let action = self.step();
        match action {
            Action::Keep => {}
            Action::Start => self.position = Some(0),
            Action::Stop | Action::Lost => self.position = None,
        }
        let mut packet = [0; PACKET_BYTES];
        loop {
            let bytes = self.player.headset_packet(&mut packet);
            if bytes == 0 {
                return action;
            }
            for &[a, b, c, d] in packet[..bytes].as_chunks::<FRAME_BYTES>().0 {
                self.headset.extend(number([
                    i16::from_le_bytes([a, b]),
                    i16::from_le_bytes([c, d]),
                ]));
            }
        }
    }

    fn run(&mut self, periods: usize, poll_ns: u64) {
        let end = self.now + periods as u64 * 5 * MS;
        let (mut write, mut poll) = (self.now, self.now);
        while self.now < end {
            if self.now >= write {
                self.period();
                write += 5 * MS;
            }
            if self.now >= poll {
                self.poll();
                poll += poll_ns;
            }
            self.wait(write.min(poll).min(end) - self.now);
        }
    }

    fn other(&mut self, periods: usize) {
        for _ in 0..periods {
            let written = self.player.mixer.write(self.now, OTHER, &[1; PACKET_BYTES]);
            assert_eq!(written, Some(PACKET_BYTES));
        }
    }

    fn pause(&mut self, ms: usize) {
        for _ in 0..ms {
            self.wait(MS);
            self.poll();
        }
    }
}

fn all(count: usize) -> Vec<usize> {
    (0..count).collect()
}

#[test]
fn each_route_plays_each_frame_once() {
    use OutputSink::*;
    for (sink, muted, headset, device, expected) in [
        (Auto, false, false, true, (true, false)),
        (Auto, false, true, true, (false, true)),
        (Speakers, false, true, true, (true, false)),
        (Headset, false, true, true, (false, true)),
        (Headset, false, false, true, (false, false)),
        (Both, false, true, true, (true, true)),
        (Both, false, false, true, (true, false)),
        (Both, false, true, false, (false, true)),
        (Speakers, false, true, false, (false, false)),
        (Both, true, true, true, (false, false)),
    ] {
        // The interval is no multiple of the period.
        let mut m = Machine::new(route(sink, muted, headset, device));
        m.run(700, 8_300_000);
        // The second lap of the buffer must not repeat the first one here.
        m.pause(150);
        m.run(100, 8_300_000);
        m.pause(300);
        let played = |on| if on { all(800 * PERIOD) } else { Vec::new() };
        assert!(m.speakers == played(expected.0), "{sink:?} speakers");
        assert!(m.headset == played(expected.1), "{sink:?} headset");
        assert_eq!(
            (m.rejected, m.player.mixer.underruns),
            (0, 2 * u64::from(expected.0))
        );
        assert_eq!(m.position, None);
    }
}

#[test]
fn a_route_change_never_repeats_a_frame() {
    use OutputSink::*;
    for sinks in [
        [Speakers, Headset, Speakers],
        [Headset, Both, Speakers],
        [Both, Headset, Both],
    ] {
        let mut m = Machine::new(route(sinks[0], false, true, true));
        for sink in sinks {
            m.route = route(sink, false, true, true);
            m.run(100, 8_300_000);
        }
        m.pause(300);
        for (name, heard) in [("speakers", &m.speakers), ("headset", &m.headset)] {
            assert!(heard.is_sorted_by(|a, b| a < b), "{sinks:?} {name}");
        }
        let both = m
            .speakers
            .iter()
            .filter(|n| m.headset.binary_search(n).is_ok())
            .count();
        let mirrored = sinks.iter().filter(|s| **s == Both).count() * 100 * PERIOD;
        // Up to 50 ms of mirrored frames leave the device buffer when it stops.
        assert!(
            (mirrored.saturating_sub(2 * 2400)..=mirrored + 2400).contains(&both),
            "{sinks:?} {both}"
        );
        assert_eq!(m.rejected, 0);
    }
}

#[test]
fn a_step_after_each_packet_covers_a_blocked_desktop() {
    for covered in [false, true] {
        let mut m = Machine::new(route(OutputSink::Speakers, false, false, true));
        m.run(100, 5 * MS);
        for _ in 0..180 / 5 {
            m.period();
            if covered {
                m.packet_step();
            }
            m.wait(5 * MS);
        }
        m.run(100, 5 * MS);
        m.pause(300);
        // The last underrun is the end of the source.
        let gaps = m.player.mixer.underruns - 1;
        assert_eq!(
            (gaps, m.rejected != 0),
            if covered { (0, false) } else { (1, true) }
        );
        assert_eq!(m.speakers == all(m.next), covered);
        assert_eq!(m.player.mixer.dropped_frames, (m.rejected * PERIOD) as u64);
    }
}

#[test]
fn bursty_guests_mix_without_gaps_and_end_alone() {
    let mut m = Machine::new(route(OutputSink::Speakers, false, false, true));
    assert!(m.player.open(OTHER));
    // Its samples take part in the mix without a change of the numbers.
    assert!(m.player.mixer.set_source_gain(OTHER, 100, true));
    let samples = [1; PACKET_BYTES];
    // Each guest timer delivers three or four periods after 16 ms. The desktop
    // polls until the other guest ends. Then it stands still for 200 ms.
    let (mut first, mut second) = (0, 0);
    for ms in 0..5_000u64 {
        if ms % 16 == 0 {
            // The guest loses the first 30 ms after the start of its output.
            while first < ms.saturating_sub(30) / 5 + 1 {
                m.period();
                first += 1;
            }
            m.packet_step();
        }
        if (1_000..4_000).contains(&ms) && ms % 16 == 9 {
            while second < (ms - 1_000) / 5 {
                assert_eq!(
                    m.player.mixer.write(m.now, OTHER, &samples),
                    Some(PACKET_BYTES)
                );
                second += 1;
            }
            m.packet_step();
        }
        if ms % 8 == 3 && !(4_000..4_200).contains(&ms) {
            m.poll();
        }
        m.wait(MS);
    }
    let sources = m.player.mixer.active_sources();
    assert_eq!(
        sources.iter().map(|s| s.underruns).collect::<Vec<_>>(),
        [0, 1]
    );
    assert_eq!(m.rejected, 0);
    assert!(m.speakers == all(m.speakers.len()));
}

#[test]
fn a_new_source_costs_a_late_one_at_most_one_gap() {
    for late in [0, 4, 8, 10, 12, 14] {
        let mut m = Machine::new(route(OutputSink::Speakers, false, false, true));
        assert!(m.player.open(OTHER));
        assert!(m.player.mixer.set_source_gain(OTHER, 100, true));
        let mut other = 0;
        for ms in 0..3_000usize {
            if ms % 16 == 0 {
                // The first burst comes early. The later ones have less lead.
                while m.next < PERIOD * (6 + ms.saturating_sub(late + 14) / 5) {
                    m.period();
                }
                m.packet_step();
            }
            if ms >= 1_000 && ms % 16 == 9 {
                // The new source starts with 25 ms of samples in its queue.
                while other < 5 + (ms - 1_000) / 5 {
                    assert_eq!(
                        m.player.mixer.write(m.now, OTHER, &[1; PACKET_BYTES]),
                        Some(PACKET_BYTES)
                    );
                    other += 1;
                }
                m.packet_step();
            }
            if ms % 8 == 3 {
                m.poll();
            }
            m.wait(MS);
            if ms == 999 {
                assert_eq!(
                    (m.gaps, m.player.mixer.underruns),
                    (0, 0),
                    "{late} ms alone"
                );
            }
        }
        let silent = m.silent * 1_000 / RATE;
        // One gap restores the whole lead. Shorter gaps would come again as clicks.
        assert!(
            m.gaps <= 1 && silent <= 40,
            "{late} ms late: {} gaps, {silent} ms",
            m.gaps
        );
        assert_eq!(m.player.mixer.underruns, m.gaps, "{late} ms late");
        assert!(m.speakers == all(m.speakers.len()));
    }
}

#[test]
fn an_interruption_makes_one_gap_and_one_underrun() {
    for lost in [10, 30, 42, 47, 60, 400] {
        let mut m = Machine::new(route(OutputSink::Speakers, false, false, true));
        m.run(100, 8_300_000);
        // The guest loses this time. It does not deliver the samples later.
        m.pause(lost);
        for ms in 0..3_000 {
            if ms % 16 == 0 {
                while m.next < (500 + ms) * RATE / 1_000 {
                    m.period();
                }
                m.packet_step();
            }
            if ms % 8 == 3 {
                m.poll();
            }
            m.wait(MS);
        }
        m.pause(300);
        let gaps = 1 + u64::from(lost > 10);
        assert_eq!(
            (m.gaps, m.player.mixer.underruns),
            (gaps, gaps),
            "{lost} ms"
        );
        assert!(m.speakers == all(m.next));
    }
}

#[test]
fn a_stopped_position_is_a_loss_and_the_client_goes_on() {
    let mut m = Machine::new(route(OutputSink::Speakers, false, false, true));
    m.run(100, 5 * MS);
    m.frozen = true;
    let start = m.now;
    while m.poll() != Action::Lost {
        assert!(m.now - start < 1_000 * MS, "no loss");
        m.wait(5 * MS);
    }
    assert!((STALL_NS..STALL_NS + 10 * MS).contains(&(m.now - start)));
    // The queues empty in real time while the device is away.
    m.route = route(OutputSink::Speakers, false, false, false);
    m.run(10, 5 * MS);
    let rejected = m.rejected;
    m.run(2_000, 8_300_000);
    assert_eq!(m.rejected, rejected);
    let lost = m.next;
    m.frozen = false;
    m.route = route(OutputSink::Speakers, false, false, true);
    m.run(100, 5 * MS);
    m.pause(300);
    let resumed = m
        .speakers
        .iter()
        .position(|n| *n + 32 * PERIOD >= lost)
        .unwrap();
    assert!(m.speakers[resumed..].is_sorted_by(|a, b| a + 1 == *b));
    assert_eq!(m.speakers.last(), Some(&(m.next - 1)));
}

#[test]
fn a_dead_device_has_no_position() {
    assert_eq!(position(2, 480), Some(120));
    assert_eq!(position(2, PLAYBACK_BYTES as u32), Some(0));
    for (control, bytes) in [(0, 480), (u32::MAX, 480), (2, u32::MAX)] {
        assert_eq!(position(control, bytes), None);
    }
}

#[test]
fn a_device_without_a_buffer_does_not_hold_the_client() {
    let mut m = Machine::new(route(OutputSink::Speakers, false, false, true));
    m.buffer.clear();
    m.run(400, 8_300_000);
    m.pause(300);
    assert_eq!((m.rejected, m.position), (0, None));
    assert_eq!(m.player.mixer.active_sources()[0].queued_frames, 0);
}

fn playing(sources: usize) -> Machine {
    let mut m = Machine::new(route(OutputSink::Speakers, false, false, true));
    if sources == 2 {
        assert!(m.player.open(OTHER));
        assert!(m.player.mixer.set_source_gain(OTHER, 100, true));
    }
    for period in 0..200 {
        for _ in 0..if period == 0 { 10 } else { 1 } {
            m.period();
            if sources == 2 {
                m.other(1);
            }
        }
        m.poll();
        m.wait(5 * MS);
    }
    m.poll();
    assert_eq!((m.gaps, m.player.mixer.causes), (0, Causes::default()));
    m
}

fn causes(late_alone: u64, late_in_mix: u64, device_empty: u64) -> Causes {
    Causes {
        late_alone,
        late_in_mix,
        device_empty,
    }
}

fn only_gap(m: &Machine, total: Causes, each: &[Causes]) -> Gap {
    let mixer = &m.player.mixer;
    assert_eq!((mixer.causes, mixer.underruns), (total, total.total()));
    let sources = mixer.active_sources();
    assert_eq!(sources.iter().map(|s| s.causes).collect::<Vec<_>>(), each);
    assert!(sources.iter().all(|s| s.underruns == s.causes.total()));
    let gaps: Vec<Gap> = mixer.gaps.iter().copied().collect();
    assert_eq!(
        (gaps.len(), gaps[0].number, gaps[0].moment.now),
        (1, 1, m.now)
    );
    gaps[0]
}

fn source(gap: &Gap, owner: Source) -> GapSource {
    *gap.sources
        .iter()
        .flatten()
        .find(|s| s.owner == owner)
        .unwrap()
}

#[test]
fn a_late_guest_alone_is_late_for_the_poll_and_for_its_own_packet() {
    // The desktop polls each five ms, or it is blocked until the packet comes.
    for blocked in [false, true] {
        let mut m = playing(1);
        let packet = m.now - 5 * MS;
        m.wait(2 * MS);
        m.poll();
        while !blocked && m.player.mixer.underruns == 0 {
            m.wait(5 * MS);
            m.poll();
        }
        if blocked {
            // The guest writes three periods at once. Each one moves the clock.
            m.wait(60 * MS);
            for _ in 0..3 {
                m.period();
                m.packet_step();
            }
        }
        let gap = only_gap(&m, causes(1, 0, 0), &[causes(1, 0, 0)]);
        let guest = source(&gap, SOURCE);
        assert_eq!(
            (guest.cause, gap.moment.device_ahead),
            (Some(Cause::LateAlone), Some(0))
        );
        if blocked {
            // The packet that found the gap is in the queue already.
            assert_eq!(
                (guest.queued_frames, guest.since_packet_ns),
                (PERIOD, Some(0))
            );
            assert_eq!(guest.pause_ns, Some(m.now - packet));
            assert_eq!(
                (gap.moment.lead, gap.moment.since_step_ns),
                (Some(0), Some(60 * MS))
            );
        } else {
            assert_eq!((guest.queued_frames, guest.pause_ns), (0, None));
            assert_eq!(guest.since_packet_ns, Some(m.now - packet));
            // 47 of the 50 ms are gone.
            assert_eq!(
                (gap.moment.lead, gap.moment.since_step_ns),
                (Some(144), Some(5 * MS))
            );
        }
    }
}

#[test]
fn a_late_guest_leaves_the_mix_of_another_one() {
    let mut m = playing(2);
    while m.player.mixer.underruns == 0 {
        m.wait(5 * MS);
        m.period();
        m.packet_step();
    }
    let gap = only_gap(&m, causes(0, 1, 0), &[causes(0, 0, 0), causes(0, 1, 0)]);
    let (first, late) = (source(&gap, SOURCE), source(&gap, OTHER));
    assert_eq!((first.cause, late.cause), (None, Some(Cause::LateInMix)));
    assert_eq!((first.since_packet_ns, late.queued_frames), (Some(0), 0));
    assert!(first.queued_frames >= PERIOD && late.since_packet_ns >= Some(30 * MS));
    // The mixer decided before the device was empty.
    assert!((1..LOW).contains(&gap.moment.lead.unwrap()));
    m.run(100, 5 * MS);
    assert_eq!(m.gaps, 0);
}

#[test]
fn a_source_in_time_without_a_step_shows_an_empty_device() {
    // The samples wait in the queue since the last step, or they come after it.
    for after in [false, true] {
        let mut m = playing(1);
        if after {
            m.wait(20 * MS);
        }
        for _ in 0..4 {
            m.period();
        }
        if !after {
            m.packet_step();
        }
        m.wait(80 * MS);
        // Its next packet is late, but the device was empty before.
        m.period();
        m.poll();
        let gap = only_gap(&m, causes(0, 0, 1), &[causes(0, 0, 1)]);
        let guest = source(&gap, SOURCE);
        assert_eq!(guest.cause, Some(Cause::DeviceEmpty));
        assert_eq!(
            (guest.queued_frames, guest.since_packet_ns),
            (5 * PERIOD, Some(0))
        );
        let wait = if after { 100 } else { 80 };
        assert_eq!(
            (gap.moment.lead, gap.moment.since_step_ns),
            (Some(0), Some(wait * MS))
        );
    }
}

#[test]
fn one_empty_device_can_have_a_late_source_and_one_in_time() {
    let mut m = playing(2);
    m.wait(20 * MS);
    m.other(4);
    m.wait(60 * MS);
    m.period();
    m.packet_step();
    let gap = only_gap(&m, causes(0, 1, 1), &[causes(0, 1, 0), causes(0, 0, 1)]);
    assert_eq!(source(&gap, SOURCE).cause, Some(Cause::LateInMix));
    assert_eq!(source(&gap, OTHER).cause, Some(Cause::DeviceEmpty));
}

#[test]
fn the_player_knows_the_frames_that_the_device_takes_at_its_start() {
    let mut m = Machine::new(route(OutputSink::Speakers, false, false, true));
    m.run(20, 5 * MS);
    // The device fills its own buffer with 10 ms of sound.
    let at = m.position.as_mut().unwrap();
    *at += RATE / 100;
    m.run(60, 5 * MS);
    assert_eq!(m.player.start_ahead, None);
    m.run(40, 5 * MS);
    assert_eq!(m.player.start_ahead, Some(RATE as i64 / 100));
    // The difference of the two clocks adds up later and does not belong to it.
    *m.position.as_mut().unwrap() += 48;
    m.run(100, 5 * MS);
    assert_eq!(m.player.start_ahead, Some(RATE as i64 / 100));
    // The next start has its own value. The old one stays until then.
    m.pause(400);
    assert_eq!(
        (m.position, m.player.start_ahead),
        (None, Some(RATE as i64 / 100))
    );
    m.run(120, 5 * MS);
    assert_eq!(m.player.start_ahead, Some(0));
}

#[test]
fn a_fast_device_shows_its_own_frames() {
    let mut m = playing(1);
    // The device takes 40 ms more. The next packet comes 15 ms after the last one.
    m.position = m
        .position
        .map(|at| (at + 40 * RATE / 1_000) % m.buffer.len());
    m.wait(10 * MS);
    m.period();
    m.packet_step();
    // At the nominal rate this packet would be in time.
    let gap = only_gap(&m, causes(1, 0, 0), &[causes(1, 0, 0)]);
    assert_eq!(gap.moment.device_ahead, Some(40 * RATE as i64 / 1_000));
    assert_eq!(source(&gap, SOURCE).pause_ns, Some(15 * MS));
}

#[test]
fn a_lost_lap_has_the_causes_of_its_sources() {
    // A lap is 2.73 s. No step comes for three seconds.
    for (periods, total) in [(0, causes(1, 0, 0)), (4, causes(0, 0, 1))] {
        let mut m = playing(1);
        for _ in 0..periods {
            m.period();
        }
        m.wait(3_000 * MS);
        for _ in 0..2 {
            // The driver can repeat the step until it stops the device.
            assert_eq!(m.step(), Action::Stop);
            let gap = only_gap(&m, total, &[total]);
            assert_eq!((gap.moment.lead, gap.moment.device_ahead), (Some(0), None));
        }
    }
}

#[test]
fn the_last_gaps_stay_in_order_and_keep_a_closed_source() {
    let mut m = playing(1);
    let mut last = 0;
    for gap in 1..=KEPT + 4 {
        while m.player.mixer.underruns < gap as u64 {
            m.wait(5 * MS);
            m.poll();
        }
        last = m.now;
        for _ in 0..LEAD / PERIOD {
            m.period();
        }
        m.poll();
    }
    m.player.close(SOURCE);
    let gaps: Vec<Gap> = m.player.mixer.gaps.iter().copied().collect();
    assert_eq!(
        gaps.iter().map(|g| g.number).collect::<Vec<_>>(),
        (5..=20).collect::<Vec<_>>()
    );
    assert!(gaps.is_sorted_by(|a, b| a.moment.now < b.moment.now));
    assert_eq!(gaps[KEPT - 1].moment.now, last);
    assert_eq!(
        source(&gaps[KEPT - 1], SOURCE).cause,
        Some(Cause::LateAlone)
    );
    // The counters of the output outlive the source.
    assert_eq!(m.player.mixer.causes, causes(20, 0, 0));
}

#[test]
fn a_route_without_speakers_counts_a_late_source_without_a_lead() {
    let mut m = Machine::new(route(OutputSink::Headset, false, true, true));
    assert!(m.player.open(OTHER));
    for period in 0..11 {
        m.wait(5 * MS);
        m.period();
        m.other(usize::from(period < 10));
        m.poll();
    }
    let gap = only_gap(&m, causes(0, 1, 0), &[causes(0, 0, 0), causes(0, 1, 0)]);
    assert_eq!((gap.moment.lead, gap.moment.since_step_ns), (None, None));
    assert_eq!(source(&gap, OTHER).since_packet_ns, Some(5 * MS));
}

#[test]
fn a_silent_source_leaves_without_a_gap_and_comes_back() {
    for sources in [1, 2] {
        let mut m = playing(sources);
        let sound = m.next;
        let mut stop = None;
        // The program ends. Its guest sends silence for two seconds and then nothing.
        for period in 0..500 {
            if period < 400 {
                let written = m
                    .player
                    .mixer
                    .write_or_drop(m.now, SOURCE, &[0; PACKET_BYTES]);
                assert_eq!(written, Some(PACKET_BYTES));
            }
            if sources == 2 {
                m.other(1);
            }
            if m.poll() == Action::Stop {
                stop.get_or_insert(period * 5);
            }
            m.wait(5 * MS);
        }
        assert_eq!(
            (m.player.mixer.causes, m.speakers.len()),
            (Causes::default(), sound)
        );
        // One second of silence, the lead and the time for short pauses.
        assert_eq!(stop.is_some(), sources == 1);
        assert!(
            stop.is_none_or(|ms| (1_200..1_400).contains(&ms)),
            "{stop:?}"
        );

        // The next sound plays from its first frame, without the delay of the time before.
        m.gaps = 0;
        for _ in 0..100 {
            m.period();
            if sources == 2 {
                m.other(1);
            }
            m.poll();
            m.wait(5 * MS);
        }
        assert_eq!((m.player.mixer.causes, m.gaps), (Causes::default(), 0));
        assert_eq!(
            m.speakers[sound..],
            (sound..m.speakers.len()).collect::<Vec<_>>()
        );
        assert!(
            m.next - m.speakers.len() <= LEAD + 2 * PERIOD,
            "{} frames wait",
            m.next - m.speakers.len()
        );
    }
}

#[test]
fn an_idle_core_plays_a_native_program_while_the_desktop_is_late() {
    for (covered, expected) in [
        (
            false,
            Counts {
                missed: 1,
                ..Counts::default()
            },
        ),
        (
            true,
            Counts {
                turns: 15,
                refills: 7,
                longest_ns: 3,
                ..Counts::default()
            },
        ),
    ] {
        let mut m = Machine::new(route(OutputSink::Speakers, false, false, true));
        let spare = SpareCore::new();
        // The desktop core steps each 5 ms. The program always has 100 ms of samples ready.
        for _ in 0..20 {
            m.period();
        }
        m.poll();
        spare.starts(m.now);
        for _ in 0..40 {
            m.wait(TURN_NS);
            m.period();
            m.poll();
            spare.steps(m.now);
        }
        assert_eq!((m.gaps, spare.counts()), (0, Counts::default()));
        for _ in 0..15 {
            m.wait(TURN_NS);
            if covered {
                spare.turn(m.now, || {
                    m.packet_step();
                    spare.steps(m.now);
                    Some(3)
                });
            }
        }
        m.poll();
        spare.steps(m.now);
        assert_eq!((m.gaps, spare.counts()), (u64::from(!covered), expected));
    }
}

#[test]
fn a_late_step_of_the_idle_core_counts_as_missed() {
    let spare = SpareCore::new();
    spare.starts(0);
    // The core works on one long piece of a job and looks after the sound at its end.
    for now in [20 * MS, 75 * MS] {
        spare.look(now, || {
            spare.steps(now);
            Some(3)
        });
    }
    assert_eq!(
        spare.counts(),
        Counts {
            refills: 2,
            missed: 1,
            longest_ns: 3,
            ..Counts::default()
        }
    );
}

#[test]
fn an_idle_core_tries_again_after_a_lock() {
    let spare = SpareCore::new();
    let now = 1_000 * MS;
    spare.starts(now);
    // Nobody is late yet.
    spare.turn(now + 9 * MS, || panic!("the desktop core had more time"));
    spare.turn(now + 14 * MS, || None);
    spare.look(now + 15 * MS, || None);
    spare.turn(now + 19 * MS, || Some(5));
    let expected = Counts {
        turns: 3,
        refills: 1,
        locked: 2,
        longest_ns: 5,
        ..Counts::default()
    };
    assert_eq!(spare.counts(), expected);
}

#[test]
fn a_step_moves_at_most_one_lead() {
    // The desktop core waits for one step of the idle core at most.
    let mut m = Machine::new(route(OutputSink::Speakers, false, false, true));
    for _ in 0..32 {
        m.period();
    }
    m.poll();
    for late in [5, 15, 60, 2_000] {
        m.wait(late * MS);
        while m.player.mixer.pending() < LEAD {
            m.period();
        }
        let before = m.player.mixer.pending();
        m.packet_step();
        assert!(before - m.player.mixer.pending() <= LEAD, "{late}");
    }
}

fn stereo_write(
    m: &mut cranos_runtime::audio::mixer::Mixer,
    now: u64,
    src: Source,
    l: i16,
    r: i16,
) {
    let mut pcm = Vec::with_capacity(PACKET_BYTES);
    for _ in 0..PERIOD {
        pcm.extend_from_slice(&l.to_le_bytes());
        pcm.extend_from_slice(&r.to_le_bytes());
    }
    assert_eq!(m.write(now, src, &pcm), Some(PACKET_BYTES));
}

fn feed_mixed_both(cfg: AudioConfig, l_a: i16, l_b: i16) -> (Vec<[i16; 2]>, Vec<[i16; 2]>) {
    let route = Route::new(&cfg, true, true);
    let mut player = Player::new();
    assert!(player.open(SOURCE) && player.open(OTHER));
    let mut buffer = vec![[0i16; 2]; PLAYBACK_BYTES / FRAME_BYTES];
    let mut now = 1_000 * MS;
    let mut position = None;
    let mut spk_heard = Vec::new();
    let mut vr_heard = Vec::new();
    let mut pkt = [0u8; PACKET_BYTES];

    for p in 0..40 {
        stereo_write(&mut player.mixer, now, SOURCE, l_a, -l_a);
        stereo_write(&mut player.mixer, now, OTHER, l_b, -l_b);
        let action = player.step(now, route, position, &mut buffer);
        match action {
            Action::Start => position = Some(0),
            Action::Stop | Action::Lost => position = None,
            Action::Keep => {}
        }
        loop {
            let bytes = player.headset_packet(&mut pkt);
            if bytes == 0 {
                break;
            }
            for f in pkt[..bytes].as_chunks::<FRAME_BYTES>().0 {
                let s = [
                    i16::from_le_bytes([f[0], f[1]]),
                    i16::from_le_bytes([f[2], f[3]]),
                ];
                if s != [0, 0] {
                    vr_heard.push(s);
                }
            }
        }
        now += 5 * MS;
        if let Some(pos) = &mut position {
            for _ in 0..PERIOD {
                if buffer[*pos] != [0, 0] {
                    spk_heard.push(buffer[*pos]);
                }
                buffer[*pos] = [0, 0];
                *pos = (*pos + 1) % buffer.len();
            }
        }
        if p == 39 {
            break;
        }
    }
    (spk_heard, vr_heard)
}

#[test]
fn both_route_fans_out_concurrent_sources_and_independent_sink_gains() {
    // 1. Both unmuted with independent speaker (50%) and headset (100%) levels.
    let cfg_both = AudioConfig {
        volume_pct: 100,
        muted: false,
        output_sink: OutputSink::Both,
        speakers_volume_pct: 50,
        speakers_muted: false,
        headset_volume_pct: 100,
        headset_muted: false,
        ..AudioConfig::default()
    };
    let (spk, vr) = feed_mixed_both(cfg_both, 4_000, 6_000);
    assert!(!spk.is_empty() && !vr.is_empty());
    assert!(
        spk.iter().any(|&[l, r]| l == 5_000 && r == -5_000),
        "{:?}",
        &spk[..4]
    );
    assert!(
        vr.iter().any(|&[l, r]| l == 10_000 && r == -10_000),
        "{:?}",
        &vr[..4]
    );

    // 2. Both mode with Speakers muted still delivers mixed PCM to Headset only.
    let cfg_vr_only = AudioConfig {
        speakers_muted: true,
        ..cfg_both
    };
    let (spk, vr) = feed_mixed_both(cfg_vr_only, 4_000, 6_000);
    assert!(spk.is_empty());
    assert!(vr.iter().any(|&[l, r]| l == 10_000 && r == -10_000));

    // 3. Both mode with Headset muted delivers PCM to Speakers only.
    let cfg_spk_only = AudioConfig {
        headset_muted: true,
        ..cfg_both
    };
    let (spk, vr) = feed_mixed_both(cfg_spk_only, 4_000, 6_000);
    assert!(spk.iter().any(|&[l, r]| l == 5_000 && r == -5_000));
    assert!(vr.is_empty());
}
