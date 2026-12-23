//! Play numbered frames through a model of the cyclic device buffer.
use cranos_runtime::audio::{
    AudioConfig, FRAME_BYTES, OutputSink, PACKET_BYTES, PLAYBACK_BYTES, RATE,
    mixer::Source,
    player::{Action, Frame, Player, Route, STALL_NS, position},
};

const MS: u64 = 1_000_000;
const SOURCE: Source = Source::Process(1);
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
    /// The ends of sound at the speakers.
    gaps: u64,
    sounds: bool,
    /// The silent frames between sounds, and those since the last sound.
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

    /// A guest writes one period. It cannot repeat a rejected one.
    fn period(&mut self) {
        let pcm: Vec<u8> = (self.next..self.next + PERIOD)
            .flat_map(|n| frame(n).into_iter().flat_map(i16::to_le_bytes))
            .collect();
        self.next += PERIOD;
        self.rejected += usize::from(self.player.mixer.write_or_drop(SOURCE, &pcm) == Some(0));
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
        self.player.step(self.now, self.route, self.position, &mut self.buffer)
    }

    /// Another core takes a packet. It cannot start the device.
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
            for frame in packet[..bytes].chunks_exact(FRAME_BYTES) {
                let [a, b, c, d] = frame.try_into().unwrap();
                self.headset
                    .extend(number([i16::from_le_bytes([a, b]), i16::from_le_bytes([c, d])]));
            }
        }
    }

    /// Write a period each five ms. Poll the desktop after each interval.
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
        assert_eq!((m.rejected, m.player.mixer.underruns), (0, 2 * u64::from(expected.0)));
        assert_eq!(m.position, None);
    }
}

#[test]
fn a_route_change_never_repeats_a_frame() {
    use OutputSink::*;
    for sinks in [[Speakers, Headset, Speakers], [Headset, Both, Speakers], [Both, Headset, Both]] {
        let mut m = Machine::new(route(sinks[0], false, true, true));
        for sink in sinks {
            m.route = route(sink, false, true, true);
            m.run(100, 8_300_000);
        }
        m.pause(300);
        for (name, heard) in [("speakers", &m.speakers), ("headset", &m.headset)] {
            assert!(heard.is_sorted_by(|a, b| a < b), "{sinks:?} {name}");
        }
        let both = m.speakers.iter().filter(|n| m.headset.binary_search(n).is_ok()).count();
        let mirrored = sinks.iter().filter(|s| **s == Both).count() * 100 * PERIOD;
        // Up to 50 ms of mirrored frames leave the device buffer when it stops.
        assert!((mirrored.saturating_sub(2 * 2400)..=mirrored + 2400).contains(&both), "{sinks:?} {both}");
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
        assert_eq!((gaps, m.rejected != 0), if covered { (0, false) } else { (1, true) });
        assert_eq!(m.speakers == all(m.next), covered);
        assert_eq!(m.player.mixer.dropped_frames, (m.rejected * PERIOD) as u64);
    }
}

#[test]
fn bursty_guests_mix_without_gaps_and_end_alone() {
    const OTHER: Source = Source::Process(2);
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
        if ms >= 1_000 && ms < 4_000 && ms % 16 == 9 {
            while second < (ms - 1_000) / 5 {
                assert_eq!(m.player.mixer.write(OTHER, &samples), Some(PACKET_BYTES));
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
    assert_eq!(sources.iter().map(|s| s.underruns).collect::<Vec<_>>(), [0, 1]);
    assert_eq!(m.rejected, 0);
    assert!(m.speakers == all(m.speakers.len()));
}

#[test]
fn a_new_source_costs_a_late_one_at_most_one_gap() {
    const OTHER: Source = Source::Process(2);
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
                    assert_eq!(m.player.mixer.write(OTHER, &[1; PACKET_BYTES]), Some(PACKET_BYTES));
                    other += 1;
                }
                m.packet_step();
            }
            if ms % 8 == 3 {
                m.poll();
            }
            m.wait(MS);
            if ms == 999 {
                assert_eq!((m.gaps, m.player.mixer.underruns), (0, 0), "{late} ms alone");
            }
        }
        let silent = m.silent * 1_000 / RATE;
        // One gap restores the whole lead. Shorter gaps would come again as clicks.
        assert!(m.gaps <= 1 && silent <= 40, "{late} ms late: {} gaps, {silent} ms", m.gaps);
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
        assert_eq!((m.gaps, m.player.mixer.underruns), (gaps, gaps), "{lost} ms");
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
    let resumed = m.speakers.iter().position(|n| *n + 32 * PERIOD >= lost).unwrap();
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
