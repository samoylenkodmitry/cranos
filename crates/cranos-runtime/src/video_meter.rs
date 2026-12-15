//! Host-side video packetization. A successful unit still needs network
//! delivery and decoding. Neither can be inferred from the send rate.

#[derive(Default)]
pub struct VideoMeter {
    pub frames: u64,
    pub failures: u64,
    pub fps: f32,
    pub input_fps: f32,
    pub mbps: f32,
    start_ns: u64,
    start_frames: u64,
    start_failures: u64,
    bytes: u64,
}

impl VideoMeter {
    /// Begin a new attachment without losing session totals.
    pub fn restart(&mut self, now_ns: u64) {
        self.fps = 0.0;
        self.input_fps = 0.0;
        self.mbps = 0.0;
        self.advance(now_ns);
    }

    fn advance(&mut self, now_ns: u64) {
        self.start_ns = now_ns;
        self.start_frames = self.frames;
        self.start_failures = self.failures;
        self.bytes = 0;
    }

    /// Record one complete frame. None means packetization failed.
    pub fn record(&mut self, packet_bytes: Option<usize>) {
        if let Some(bytes) = packet_bytes {
            self.frames = self.frames.saturating_add(1);
            self.bytes = self.bytes.saturating_add(bytes as u64);
        } else {
            self.failures = self.failures.saturating_add(1);
        }
    }

    pub fn sample(&mut self, now_ns: u64) {
        let elapsed = now_ns.saturating_sub(self.start_ns);
        // The menu can poll just after attachment. Keep the partial interval.
        if elapsed < 250_000_000 {
            return;
        }
        let seconds = elapsed as f32 / 1e9;
        let frames = (self.frames - self.start_frames) as f32;
        let failures = (self.failures - self.start_failures) as f32;
        self.fps = frames / seconds;
        self.input_fps = (frames + failures) / seconds;
        self.mbps = self.bytes as f32 * 8.0 / (seconds * 1e6);
        self.advance(now_ns);
    }
}
