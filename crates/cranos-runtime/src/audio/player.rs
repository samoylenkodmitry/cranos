#![forbid(unsafe_code)]
//! The playback clock of the mixer. The driver supplies the device position and the time.
//!
//! One render feeds both outputs. The headset receives a copy of the frames
//! that enter the speaker buffer.
use super::{
    AudioConfig, FRAME_BYTES, PACKET_BYTES, RATE,
    gaps::Moment,
    mixer::{CAPACITY, Cursor, GUARD, Mixer, RESERVE, Source},
};
use alloc::collections::VecDeque;

const PACKET_FRAMES: usize = PACKET_BYTES / FRAME_BYTES;
const PACKET_NS: u64 = PACKET_FRAMES as u64 * 1_000_000_000 / RATE as u64;
const QUEUE_FRAMES: usize = CAPACITY / FRAME_BYTES;
/// A device that stops the position for longer than this time is lost.
pub const STALL_NS: u64 = 250_000_000;
// The clock runs through short gaps of a client with bursty output.
const PARK_NS: u64 = 200_000_000;
// A device can fill its own buffer at its start. It has done so after this time.
const WARM_NS: u64 = 500_000_000;

pub type Frame = [i16; 2];

const fn nanos(frames: u64) -> u64 {
    frames * 1_000_000_000 / RATE as u64
}

const fn frames(nanos: u64) -> u64 {
    (nanos as u128 * RATE as u128 / 1_000_000_000) as u64
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Route {
    pub speakers: bool,
    pub headset: bool,
    pub speakers_volume_pct: u8,
    pub headset_volume_pct: u8,
}

impl Route {
    pub const fn new(config: &AudioConfig, headset_connected: bool, speakers_work: bool) -> Self {
        let (speakers, headset) = config.sink_route(headset_connected, speakers_work);
        Self {
            speakers,
            headset,
            speakers_volume_pct: config.effective_speakers_volume_pct(),
            headset_volume_pct: config.effective_headset_volume_pct(),
        }
    }
}

/// The work of the driver after a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Keep,
    Start,
    Stop,
    Lost,
}

/// Return the position of a running device in frames. A device that lost its
/// stream, its power or its bus address has no position.
pub fn position(control: u32, bytes: u32) -> Option<usize> {
    let running = control & 2 != 0 && control != u32::MAX;
    (running && bytes as usize <= super::PLAYBACK_BYTES)
        .then_some(bytes as usize / FRAME_BYTES % (super::PLAYBACK_BYTES / FRAME_BYTES))
}

pub struct Player {
    pub mixer: Mixer,
    pub peak: u16,
    cursor: Cursor,
    // The time of the last step with a device position.
    polled_ns: u64,
    // The time of the last step with a new device position.
    moved_ns: u64,
    // The start of the device and the frames that it took since then.
    started_ns: u64,
    played: u64,
    /// The frames that the device took beyond the nominal rate in the first half second after its last
    /// start. They are missing in the lead from then on. A later value would also contain the difference
    /// of the two clocks.
    pub start_ahead: Option<i64>,
    /// Cumulative zeroed/silent frames verified after the last active source exited.
    /// Resets to `0` as soon as a new source mixes audio.
    pub silence_frames_after_exit: u64,
    /// Number of deterministic post-exit DMA and headset flushes performed when the last
    /// source closed.
    pub exit_flushes: u64,
    /// True once the last source has closed and output buffers have been flushed to silence.
    pub post_exit_silent: bool,
    measured: bool,
    // The real time up to which a route without speakers consumed the queues.
    drained_ns: u64,
    idle_since: Option<u64>,
    flush: bool,
    headset: VecDeque<Frame>,
}

impl Player {
    pub const fn new() -> Self {
        Self {
            mixer: Mixer::new(),
            peak: 0,
            cursor: Cursor {
                position: 0,
                queued: 0,
            },
            polled_ns: 0,
            moved_ns: 0,
            started_ns: 0,
            played: 0,
            start_ahead: None,
            silence_frames_after_exit: 0,
            exit_flushes: 0,
            post_exit_silent: false,
            measured: false,
            drained_ns: 0,
            idle_since: None,
            flush: false,
            headset: VecDeque::new(),
        }
    }

    pub fn open(&mut self, owner: Source) -> bool {
        // A step on another core must not allocate.
        self.headset.reserve(QUEUE_FRAMES - self.headset.len());
        self.mixer.open(owner)
    }

    pub fn close(&mut self, owner: Source) {
        // Erase the frames in the device and headset buffers with the last source.
        if self.mixer.close(owner) && self.mixer.is_empty() {
            self.flush = true;
            self.peak = 0;
            self.headset.clear();
        }
    }

    /// Resets speaker DMA clock and cursor tracking after an output disconnect or hardware fault
    /// so the subsequent restart begins from a clean ring state with zero stale pointers.
    pub fn on_output_lost(&mut self) {
        self.cursor = Cursor::default();
        self.peak = 0;
        self.polled_ns = 0;
        self.moved_ns = 0;
        self.started_ns = 0;
        self.played = 0;
        self.start_ahead = None;
        self.measured = false;
        self.idle_since = None;
    }

    /// Move the clock and fill the cyclic device buffer.
    ///
    /// `position` is None while the device stands still. Only the owner of the
    /// device carries out the action. A repeated step returns the action again.
    ///
    /// A core that waits for the player waits for one step at most. With speakers a step mixes up to
    /// [`super::mixer::LEAD`] frames and clears up to one lap of the buffer. It allocates nothing and writes no log line.
    pub fn step(
        &mut self,
        now: u64,
        route: Route,
        position: Option<usize>,
        buffer: &mut [Frame],
    ) -> Action {
        // A device that failed its DMA test has no buffer.
        if !route.speakers || buffer.is_empty() {
            if position.is_some() {
                return Action::Stop;
            }
            if core::mem::take(&mut self.flush) {
                self.cursor.queued = 0;
                self.peak = 0;
                self.headset.clear();
                self.exit_flushes = self.exit_flushes.saturating_add(1);
                self.post_exit_silent = true;
                self.silence_frames_after_exit = 0;
            }
            self.drain(now, route);
            return Action::Keep;
        }
        let was_draining = self.drained_ns != 0;
        self.drained_ns = 0;
        let size = buffer.len();
        let mut played_now = 0usize;
        if let Some(position) = position {
            let elapsed = now.saturating_sub(self.polled_ns);
            // The device plays these frames before a refill comes too late.
            let spare = self.cursor.queued.saturating_sub(GUARD) as u64;
            let mut moment = Moment {
                now,
                since_step_ns: Some(elapsed),
                lead: Some(0),
                device_ahead: None,
            };
            if elapsed >= nanos(size as u64) {
                // The position is ambiguous after a whole lap.
                self.mixer.moment = moment;
                self.mixer.starved(self.polled_ns + nanos(spare));
                return Action::Stop;
            }
            let old = self.cursor.position;
            let played = self.cursor.advance(position, size);
            played_now = played;
            self.played += played as u64;
            moment.lead = Some(self.cursor.queued);
            let nominal = frames(now.saturating_sub(self.started_ns));
            moment.device_ahead = Some(self.played as i64 - nominal as i64);
            if !self.measured && now.saturating_sub(self.started_ns) >= WARM_NS {
                self.measured = true;
                self.start_ahead = moment.device_ahead;
            }
            self.mixer.moment = moment;
            if played != 0 {
                self.moved_ns = now;
            } else if now.saturating_sub(self.moved_ns) >= STALL_NS {
                return Action::Lost;
            }
            if self.cursor.queued < GUARD {
                // Restore the whole lead with one gap instead of many short ones.
                // The device can run faster than the clock, so use its own frames.
                let empty_ns = self.polled_ns + elapsed * spare / played.max(1) as u64;
                self.mixer.starved(empty_ns);
                self.cursor.queued = 0;
            }
            if played > 0 {
                let first = played.min(size - old);
                buffer[old..old + first].fill([0; 2]);
                if played > first {
                    buffer[..played - first].fill([0; 2]);
                }
            }
        }
        if position.is_none() {
            if was_draining {
                // Require the normal prebuffer reserve when resuming on a restored speaker device.
                self.mixer.reset_started();
            } else {
                // A source that ended on another route must not hold up this one.
                self.mixer.discard(0);
            }
        }
        self.mixer.admit(now, RESERVE);
        let pending = self.mixer.pending();
        let flushed = core::mem::take(&mut self.flush);
        if flushed {
            buffer.fill([0; 2]);
            self.cursor.queued = 0;
            self.peak = 0;
            self.headset.clear();
            self.exit_flushes = self.exit_flushes.saturating_add(1);
            self.post_exit_silent = true;
            self.silence_frames_after_exit = 0;
        }
        if position.is_none() {
            if pending == 0 {
                self.peak = 0;
                return Action::Keep;
            }
            buffer.fill([0; 2]);
            self.cursor = Cursor::default();
            self.mixer.moment = Moment::without_device(now);
            self.moved_ns = now;
            self.started_ns = now;
            self.played = 0;
            self.measured = false;
        }
        self.polled_ns = now;
        if pending == 0 && self.cursor.queued == 0 {
            self.peak = 0;
            if self.post_exit_silent && !flushed && self.mixer.is_empty() {
                self.silence_frames_after_exit = self
                    .silence_frames_after_exit
                    .saturating_add(played_now as u64);
            }
            let since = *self.idle_since.get_or_insert(now);
            return if now.saturating_sub(since) >= PARK_NS {
                buffer.fill([0; 2]);
                Action::Stop
            } else {
                Action::Keep
            };
        }
        self.idle_since = None;
        let mut level = Some(core::mem::take(&mut self.peak));
        loop {
            // A source that runs dry leaves the mix. The others can then fill the lead.
            let (offset, frames) =
                self.cursor
                    .refill(size, self.mixer.pending(), self.mixer.ready());
            if frames == 0 {
                break;
            }
            level = None;
            let first = frames.min(size - offset);
            self.render(&mut buffer[offset..offset + first], route);
            if frames > first {
                self.render(&mut buffer[..frames - first], route);
            }
        }
        // The peak describes the last rendered frames.
        self.peak = level.unwrap_or(self.peak);
        if position.is_none() {
            Action::Start
        } else {
            Action::Keep
        }
    }

    // Consume the queues in real time without a device clock.
    fn drain(&mut self, now: u64, route: Route) {
        self.peak = 0;
        self.mixer.moment = Moment::without_device(now);
        // The headset keeps its own reserve.
        self.mixer.admit(now, 0);
        if self.mixer.pending() == 0 {
            self.drained_ns = 0;
            return;
        }
        let longest = (QUEUE_FRAMES / PACKET_FRAMES) as u64 * PACKET_NS;
        if self.drained_ns == 0 || now.saturating_sub(self.drained_ns) > longest {
            self.drained_ns = now.saturating_sub(PACKET_NS);
        }
        let mut vr_buf = [[0; 2]; PACKET_FRAMES];
        while now.saturating_sub(self.drained_ns) >= PACKET_NS {
            self.drained_ns += PACKET_NS;
            let frames = self.mixer.pending().min(PACKET_FRAMES);
            if route.headset {
                self.render(&mut vr_buf[..frames], route);
            } else {
                self.mixer.discard(frames);
            }
        }
    }

    fn render(&mut self, frames: &mut [Frame], route: Route) {
        let mixed_before = self.mixer.frames_mixed;
        if route.speakers && route.headset {
            if route.speakers_volume_pct == route.headset_volume_pct {
                self.peak = self.peak.max(self.mixer.render_scaled(
                    frames,
                    route.speakers_volume_pct,
                    false,
                ));
                for chunk in frames.chunks(PACKET_FRAMES) {
                    self.push_headset_frames(chunk);
                }
            } else {
                let mut vr_buf = [[0; 2]; PACKET_FRAMES];
                for chunk in frames.chunks_mut(PACKET_FRAMES) {
                    let vr_slice = &mut vr_buf[..chunk.len()];
                    self.peak = self.peak.max(self.mixer.render_routes(
                        Some((chunk, route.speakers_volume_pct)),
                        Some((vr_slice, route.headset_volume_pct)),
                    ));
                    self.push_headset_frames(vr_slice);
                }
            }
        } else if route.speakers {
            self.peak = self.peak.max(self.mixer.render_scaled(
                frames,
                route.speakers_volume_pct,
                false,
            ));
        } else if route.headset {
            self.peak = self.peak.max(self.mixer.render_scaled(
                frames,
                route.headset_volume_pct,
                false,
            ));
            for chunk in frames.chunks(PACKET_FRAMES) {
                self.push_headset_frames(chunk);
            }
        }
        if self.mixer.frames_mixed > mixed_before {
            self.post_exit_silent = false;
            self.silence_frames_after_exit = 0;
        }
    }

    fn push_headset_frames(&mut self, frames: &[Frame]) {
        if self.headset.capacity() < QUEUE_FRAMES {
            self.headset.reserve(QUEUE_FRAMES - self.headset.len());
        }
        let frames = if frames.len() > QUEUE_FRAMES {
            &frames[frames.len() - QUEUE_FRAMES..]
        } else {
            frames
        };
        let extra = (self.headset.len() + frames.len()).saturating_sub(QUEUE_FRAMES);
        self.headset.drain(..extra.min(self.headset.len()));
        self.headset.extend(frames.iter());
    }

    /// Take the next packet for the headset.
    pub fn headset_packet(&mut self, packet: &mut [u8; PACKET_BYTES]) -> usize {
        let frames = self.headset.len().min(PACKET_FRAMES);
        if frames == 0 {
            return 0;
        }
        let (out_frames, _) = packet.as_chunks_mut::<FRAME_BYTES>();
        let (front, back) = self.headset.as_slices();
        let first = front.len().min(frames);
        encode_frames(&front[..first], &mut out_frames[..first]);
        if first < frames {
            encode_frames(&back[..frames - first], &mut out_frames[first..frames]);
        }
        self.headset.drain(..frames);
        frames * FRAME_BYTES
    }
}

#[inline]
fn encode_frames(src: &[Frame], dst: &mut [[u8; FRAME_BYTES]]) {
    for (out, &frame) in dst.iter_mut().zip(src) {
        let l = frame[0].to_le_bytes();
        let r = frame[1].to_le_bytes();
        *out = [l[0], l[1], r[0], r[1]];
    }
}

impl Default for Player {
    fn default() -> Self {
        Self::new()
    }
}
