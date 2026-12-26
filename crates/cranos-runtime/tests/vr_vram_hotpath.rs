use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::VecDeque;
use std::hint::black_box;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use cranos_runtime::gpu_service::ClientGrant;
use cranos_runtime::vr_bus::{
    AudioFormat, BusError, Codec, GameAttach, GuestEvent, HEADER_BYTES, MAX_PAYLOAD, Message,
    SessionState, VrBus, frame_len,
};
use cranos_runtime::vr_presentation::{
    CONTROLLER_MAX_HORIZON_S, DEFAULT_IDR_COOLDOWN_NS, EyeFrameQueue, FrameTimingStats,
    GameHorizon, GamePredictor, HEAD_MAX_HORIZON_S, IdrGate, MotionPose,
};
use cranos_runtime::vram_layout::{
    PartClass, UiVramPool, VRAM_PAGE_ALIGN, VramAllocError, VramAllocation, align_up_checked,
    divide_parts, divide_parts_into,
};

struct CountingAlloc;

thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
}
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);
static ALLOC_LOCK: Mutex<()> = Mutex::new(());

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK_THIS_THREAD.try_with(Cell::get).unwrap_or(false) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACK_THIS_THREAD.try_with(Cell::get).unwrap_or(false) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn measure_allocs<F: FnOnce() -> R, R>(f: F) -> (R, usize, usize) {
    let _guard = ALLOC_LOCK.lock().unwrap();
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    TRACK_THIS_THREAD.with(|t| t.set(true));
    let out = f();
    TRACK_THIS_THREAD.with(|t| t.set(false));
    let count = ALLOC_COUNT.load(Ordering::SeqCst);
    let bytes = ALLOC_BYTES.load(Ordering::SeqCst);
    (out, count, bytes)
}

#[derive(Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f32_range(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        lo + u * (hi - lo)
    }
}

// ---------------------------------------------------------------------------
// Pre-optimization baseline reference implementations for bit-exact oracle
// parity verification and paired ABAB --release benchmarking.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct BaseFreeSpan {
    start: u64,
    size: u64,
}

#[derive(Clone, Copy)]
struct BaseRetiredSpan {
    alloc: VramAllocation,
    retire_after_gpu_fence: u64,
    pinned_slot: Option<usize>,
}

struct BaselineUiVramPool {
    generation: u64,
    next_id: u64,
    free: Vec<BaseFreeSpan>,
    live: Vec<VramAllocation>,
    retired: Vec<BaseRetiredSpan>,
}

impl BaselineUiVramPool {
    fn new(base: u64, capacity: u64, generation: u64) -> Self {
        let mut free = Vec::new();
        if capacity > 0 {
            free.push(BaseFreeSpan {
                start: base,
                size: capacity,
            });
        }
        Self {
            generation,
            next_id: 1,
            free,
            live: Vec::new(),
            retired: Vec::new(),
        }
    }

    fn alloc(
        &mut self,
        size: u64,
        align: u64,
        backing_gen: u64,
    ) -> Result<VramAllocation, VramAllocError> {
        let align = align.max(VRAM_PAGE_ALIGN);
        if size == 0 || (align & (align - 1)) != 0 {
            return Err(VramAllocError::InvalidRequest);
        }
        let need = align_up_checked(size, VRAM_PAGE_ALIGN).ok_or(VramAllocError::InvalidRequest)?;
        for idx in 0..self.free.len() {
            let span = self.free[idx];
            let span_end = span.start.saturating_add(span.size);
            let Some(aligned_start) = align_up_checked(span.start, align) else {
                continue;
            };
            let Some(alloc_end) = aligned_start.checked_add(need) else {
                continue;
            };
            if alloc_end <= span_end {
                let prefix = aligned_start - span.start;
                let suffix = span_end - alloc_end;
                self.free.remove(idx);
                let mut insert_at = idx;
                if prefix > 0 {
                    self.free.insert(
                        insert_at,
                        BaseFreeSpan {
                            start: span.start,
                            size: prefix,
                        },
                    );
                    insert_at += 1;
                }
                if suffix > 0 {
                    self.free.insert(
                        insert_at,
                        BaseFreeSpan {
                            start: alloc_end,
                            size: suffix,
                        },
                    );
                }
                let alloc = VramAllocation {
                    id: self.next_id,
                    pool_gen: self.generation,
                    phys_offset: aligned_start,
                    size: need,
                    backing_gen,
                };
                self.next_id = self.next_id.wrapping_add(1).max(1);
                self.live.push(alloc);
                return Ok(alloc);
            }
        }
        Err(VramAllocError::OutOfSpace)
    }

    fn alloc_bundle(
        &mut self,
        requests: &[(u64, u64)],
        backing_gen: u64,
    ) -> Result<Vec<VramAllocation>, VramAllocError> {
        let mut acquired = Vec::with_capacity(requests.len());
        for &(size, align) in requests {
            match self.alloc(size, align, backing_gen) {
                Ok(a) => acquired.push(a),
                Err(e) => {
                    for rollback in acquired.drain(..) {
                        self.cancel_unsubmitted(rollback.id);
                    }
                    return Err(e);
                }
            }
        }
        Ok(acquired)
    }

    fn retire(
        &mut self,
        alloc_id: u64,
        retire_after_gpu_fence: u64,
        pinned_slot: Option<usize>,
    ) -> bool {
        let Some(pos) = self.live.iter().position(|a| a.id == alloc_id) else {
            return false;
        };
        let alloc = self.live.swap_remove(pos);
        self.retired.push(BaseRetiredSpan {
            alloc,
            retire_after_gpu_fence,
            pinned_slot,
        });
        true
    }

    fn cancel_unsubmitted(&mut self, alloc_id: u64) -> bool {
        let Some(pos) = self.live.iter().position(|a| a.id == alloc_id) else {
            return false;
        };
        let alloc = self.live.swap_remove(pos);
        self.return_span(alloc.phys_offset, alloc.size);
        true
    }

    fn reclaim(&mut self, gpu_completed_fence: u64, slot_capture_pins: &[u32]) -> usize {
        let mut reclaimed = 0usize;
        let mut i = 0;
        while i < self.retired.len() {
            let r = self.retired[i];
            let fence_done = gpu_completed_fence >= r.retire_after_gpu_fence;
            let unpinned = match r.pinned_slot {
                Some(slot) => slot_capture_pins.get(slot).is_some_and(|&pins| pins == 0),
                None => true,
            };
            if fence_done && unpinned {
                let removed = self.retired.swap_remove(i);
                self.return_span(removed.alloc.phys_offset, removed.alloc.size);
                reclaimed += 1;
            } else {
                i += 1;
            }
        }
        reclaimed
    }

    fn clamp_aborted_fence(&mut self, aborted_fence: u64, fallback_fence: u64) {
        for r in &mut self.retired {
            if r.retire_after_gpu_fence == aborted_fence {
                r.retire_after_gpu_fence = fallback_fence;
            }
        }
    }

    fn return_span(&mut self, start: u64, size: u64) {
        if size == 0 {
            return;
        }
        let pos = self.free.partition_point(|s| s.start < start);
        self.free.insert(pos, BaseFreeSpan { start, size });
        if pos + 1 < self.free.len()
            && self.free[pos].start + self.free[pos].size == self.free[pos + 1].start
        {
            self.free[pos].size += self.free[pos + 1].size;
            self.free.remove(pos + 1);
        }
        if pos > 0 && self.free[pos - 1].start + self.free[pos - 1].size == self.free[pos].start {
            self.free[pos - 1].size += self.free[pos].size;
            self.free.remove(pos);
        }
    }

    fn live_bytes(&self) -> u64 {
        self.live.iter().map(|a| a.size).sum()
    }

    fn pending_retire_bytes(&self) -> u64 {
        self.retired.iter().map(|r| r.alloc.size).sum()
    }

    fn free_bytes(&self) -> u64 {
        self.free.iter().map(|s| s.size).sum()
    }
}

struct BaselineFrameTimingStats {
    decode_us: [u32; 32],
    pose_to_decode_us: [u32; 32],
    pose_to_display_us: [u32; 32],
    write_idx: usize,
    filled: usize,
    samples: u64,
    last_pose_to_display_us: u32,
    min_pose_to_display_us: u32,
    max_pose_to_display_us: u32,
}

impl BaselineFrameTimingStats {
    fn new() -> Self {
        Self {
            decode_us: [0; 32],
            pose_to_decode_us: [0; 32],
            pose_to_display_us: [0; 32],
            write_idx: 0,
            filled: 0,
            samples: 0,
            last_pose_to_display_us: 0,
            min_pose_to_display_us: u32::MAX,
            max_pose_to_display_us: 0,
        }
    }

    fn record(
        &mut self,
        received_ns: u64,
        decode_end_ns: u64,
        display_time_ns: u64,
        tracking_sample_ns: u64,
    ) {
        if tracking_sample_ns == 0
            || received_ns < tracking_sample_ns
            || decode_end_ns < received_ns
            || display_time_ns < decode_end_ns
        {
            return;
        }
        let pose_to_display_ns = display_time_ns - tracking_sample_ns;
        if pose_to_display_ns > 500_000_000 {
            return;
        }
        let decode_us = ((decode_end_ns - received_ns) / 1000).min(u64::from(u32::MAX)) as u32;
        let pose_to_decode_us =
            ((decode_end_ns - tracking_sample_ns) / 1000).min(u64::from(u32::MAX)) as u32;
        let pose_to_display_us = (pose_to_display_ns / 1000).min(u64::from(u32::MAX)) as u32;
        let idx = self.write_idx;
        self.decode_us[idx] = decode_us;
        self.pose_to_decode_us[idx] = pose_to_decode_us;
        self.pose_to_display_us[idx] = pose_to_display_us;
        self.write_idx = (idx + 1) % 32;
        if self.filled < 32 {
            self.filled += 1;
        }
        self.samples = self.samples.saturating_add(1);
        self.last_pose_to_display_us = pose_to_display_us;
        self.min_pose_to_display_us = self.min_pose_to_display_us.min(pose_to_display_us);
        self.max_pose_to_display_us = self.max_pose_to_display_us.max(pose_to_display_us);
    }

    fn mean_ms(window: &[u32]) -> Option<f32> {
        if window.is_empty() {
            return None;
        }
        let sum: u64 = window.iter().map(|&us| u64::from(us)).sum();
        Some((sum as f64 / window.len() as f64 / 1000.0) as f32)
    }

    fn mean_decode_ms(&self) -> Option<f32> {
        Self::mean_ms(&self.decode_us[..self.filled])
    }

    fn mean_pose_to_decode_ms(&self) -> Option<f32> {
        Self::mean_ms(&self.pose_to_decode_us[..self.filled])
    }

    fn mean_pose_to_display_ms(&self) -> Option<f32> {
        Self::mean_ms(&self.pose_to_display_us[..self.filled])
    }
}

struct BaselineGameHorizon {
    sample_display_times: [(u64, u64); 64],
    sample_write: usize,
    in_flight: [(u64, u64); 32],
    in_flight_head: usize,
    in_flight_len: usize,
    samples_ns: [u64; 32],
    samples_write: usize,
    samples_len: usize,
}

impl BaselineGameHorizon {
    fn new() -> Self {
        Self {
            sample_display_times: [(0, 0); 64],
            sample_write: 0,
            in_flight: [(0, 0); 32],
            in_flight_head: 0,
            in_flight_len: 0,
            samples_ns: [0; 32],
            samples_write: 0,
            samples_len: 0,
        }
    }

    fn note_tracking_sample(&mut self, sample_time: u64, display_time: u64) {
        if sample_time == 0 || display_time == 0 {
            return;
        }
        self.sample_display_times[self.sample_write] = (sample_time, display_time);
        self.sample_write = (self.sample_write + 1) % 64;
    }

    fn note_eye_frame_sent(&mut self, sample_id: u64) {
        if sample_id == 0 {
            return;
        }
        let mut found = 0u64;
        for &(sid, dt) in &self.sample_display_times {
            if sid == sample_id && dt != 0 {
                found = dt;
                break;
            }
        }
        if found != 0 {
            self.note_sent(sample_id, found);
        }
    }

    fn note_sent(&mut self, sample_id: u64, sample_display_time: u64) {
        if sample_id == 0 || sample_display_time == 0 {
            return;
        }
        if self.in_flight_len == 32 {
            self.in_flight_head = (self.in_flight_head + 1) % 32;
            self.in_flight_len -= 1;
        }
        let tail = (self.in_flight_head + self.in_flight_len) % 32;
        self.in_flight[tail] = (sample_id, sample_display_time);
        self.in_flight_len += 1;
    }

    fn on_frame_shown(&mut self, sample_id: u64, shown_display_time: u64) {
        if sample_id == 0 || self.in_flight_len == 0 {
            return;
        }
        let mut matched_offset = None;
        let mut sample_display_time = 0u64;
        for offset in 0..self.in_flight_len {
            let idx = (self.in_flight_head + offset) % 32;
            let (id, dt) = self.in_flight[idx];
            if id == sample_id {
                matched_offset = Some(offset);
                sample_display_time = dt;
                break;
            }
        }
        let Some(offset) = matched_offset else {
            return;
        };
        let advance = offset + 1;
        self.in_flight_head = (self.in_flight_head + advance) % 32;
        self.in_flight_len -= advance;
        if shown_display_time < sample_display_time {
            return;
        }
        let horizon = shown_display_time - sample_display_time;
        if horizon > 150_000_000 {
            return;
        }
        self.samples_ns[self.samples_write] = horizon;
        self.samples_write = (self.samples_write + 1) % 32;
        if self.samples_len < 32 {
            self.samples_len += 1;
        }
    }

    fn reset_samples(&mut self) {
        self.samples_write = 0;
        self.samples_len = 0;
    }

    fn clear(&mut self) {
        self.in_flight_head = 0;
        self.in_flight_len = 0;
        self.samples_write = 0;
        self.samples_len = 0;
    }

    fn median_seconds(&self) -> Option<f32> {
        if self.samples_len == 0 {
            return None;
        }
        let mut buf = [0u64; 32];
        let n = self.samples_len.min(32);
        buf[..n].copy_from_slice(&self.samples_ns[..n]);
        buf[..n].sort_unstable();
        Some((buf[n / 2] as f64 / 1e9) as f32)
    }
}

// Baseline single-spare VrBus queue model replicating pre-optimization `vr_bus.rs` allocations
// and copies for paired ABAB benchmarking.
struct BaselineTxPeer {
    tx: VecDeque<(u16, Vec<u8>, usize)>,
    spare: Vec<u8>,
    rx: Vec<u8>,
}

impl BaselineTxPeer {
    fn new() -> Self {
        Self {
            tx: VecDeque::new(),
            spare: Vec::new(),
            rx: Vec::new(),
        }
    }

    fn queue(&mut self, kind: u16, msg: Message<'_>) {
        msg.encode(&mut self.spare).unwrap();
        let mut recycle = Vec::new();
        if matches!(kind, 0x103 | 0x104 | 0x105 | 0x108)
            && let Some(pos) = self.tx.iter().position(|p| p.2 == 0 && p.0 == kind)
        {
            recycle = self.tx.remove(pos).unwrap().1;
        }
        self.tx
            .push_back((kind, core::mem::replace(&mut self.spare, recycle), 0));
    }

    fn drain_into(&mut self, dst: &mut [u8]) -> usize {
        let mut used = 0;
        while used < dst.len() {
            let Some(p) = self.tx.front_mut() else { break };
            let n = (dst.len() - used).min(p.1.len() - p.2);
            dst[used..used + n].copy_from_slice(&p.1[p.2..p.2 + n]);
            p.2 += n;
            used += n;
            if p.2 == p.1.len() {
                self.spare = self.tx.pop_front().unwrap().1;
            }
        }
        used
    }

    fn push_rx_copy(&mut self, mut input: &[u8]) -> usize {
        let mut decoded = 0usize;
        while !input.is_empty() {
            let need = if self.rx.len() < HEADER_BYTES {
                HEADER_BYTES
            } else {
                frame_len(&self.rx).unwrap()
            };
            let n = (need - self.rx.len()).min(input.len());
            self.rx.extend_from_slice(&input[..n]);
            input = &input[n..];
            if self.rx.len() >= HEADER_BYTES && self.rx.len() == frame_len(&self.rx).unwrap() {
                decoded += self.rx.len();
                self.rx.clear();
            }
        }
        decoded
    }
}

// Baseline scalar GamePredictor matching the exact pre-optimization sqrtf call structure.
#[derive(Clone, Copy)]
struct RefV3(f32, f32, f32);
impl RefV3 {
    fn from(a: [f32; 3]) -> Self {
        Self(a[0], a[1], a[2])
    }
    fn to(self) -> [f32; 3] {
        [self.0, self.1, self.2]
    }
    fn add(self, o: Self) -> Self {
        Self(self.0 + o.0, self.1 + o.1, self.2 + o.2)
    }
    fn sub(self, o: Self) -> Self {
        Self(self.0 - o.0, self.1 - o.1, self.2 - o.2)
    }
    fn scale(self, s: f32) -> Self {
        Self(self.0 * s, self.1 * s, self.2 * s)
    }
    fn dot(self, o: Self) -> f32 {
        self.0 * o.0 + self.1 * o.1 + self.2 * o.2
    }
    fn cross(self, o: Self) -> Self {
        Self(
            self.1 * o.2 - self.2 * o.1,
            self.2 * o.0 - self.0 * o.2,
            self.0 * o.1 - self.1 * o.0,
        )
    }
    fn len_sq(self) -> f32 {
        self.dot(self)
    }
    fn len(self) -> f32 {
        libm::sqrtf(self.len_sq())
    }
    fn lerp(self, o: Self, t: f32) -> Self {
        self.add(o.sub(self).scale(t))
    }
    fn finite(self) -> bool {
        self.0.is_finite() && self.1.is_finite() && self.2.is_finite()
    }
}

#[derive(Clone, Copy)]
struct RefQ(f32, f32, f32, f32);
impl RefQ {
    fn from(a: [f32; 4]) -> Self {
        Self(a[0], a[1], a[2], a[3])
    }
    fn to(self) -> [f32; 4] {
        [self.0, self.1, self.2, self.3]
    }
    fn finite(self) -> bool {
        self.0.is_finite() && self.1.is_finite() && self.2.is_finite() && self.3.is_finite()
    }
    fn conj(self) -> Self {
        Self(-self.0, -self.1, -self.2, self.3)
    }
    fn norm(self) -> Self {
        let sq = self.0 * self.0 + self.1 * self.1 + self.2 * self.2 + self.3 * self.3;
        if sq <= 1e-12 || !sq.is_finite() {
            return Self(0.0, 0.0, 0.0, 1.0);
        }
        let inv = 1.0 / libm::sqrtf(sq);
        Self(self.0 * inv, self.1 * inv, self.2 * inv, self.3 * inv)
    }
    fn axis_angle(axis: RefV3, angle: f32) -> Self {
        let h = 0.5 * angle;
        let s = libm::sinf(h);
        let c = libm::cosf(h);
        Self(axis.0 * s, axis.1 * s, axis.2 * s, c)
    }
    fn mul(self, r: Self) -> Self {
        Self(
            self.3 * r.0 + self.0 * r.3 + self.1 * r.2 - self.2 * r.1,
            self.3 * r.1 - self.0 * r.2 + self.1 * r.3 + self.2 * r.0,
            self.3 * r.2 + self.0 * r.1 - self.1 * r.0 + self.2 * r.3,
            self.3 * r.3 - self.0 * r.0 - self.1 * r.1 - self.2 * r.2,
        )
    }
    fn rot(self, v: RefV3) -> RefV3 {
        let qv = RefV3(self.0, self.1, self.2);
        let t = qv.cross(v).scale(2.0);
        v.add(t.scale(self.3)).add(qv.cross(t))
    }
}

#[derive(Clone, Copy)]
struct RefHist {
    dt: u64,
    lv: RefV3,
    av: RefV3,
    la: Option<RefV3>,
    aa: Option<RefV3>,
}

struct BaselineGamePredictor {
    hands: [Option<RefHist>; 2],
}

impl BaselineGamePredictor {
    fn new() -> Self {
        Self {
            hands: [None, None],
        }
    }

    fn finite(m: &MotionPose) -> bool {
        RefQ::from(m.orientation).finite()
            && RefV3::from(m.position).finite()
            && RefV3::from(m.linear_velocity).finite()
            && RefV3::from(m.angular_velocity).finite()
    }

    fn predict_head(head: &MotionPose, horizon_s: f32) -> MotionPose {
        if !Self::finite(head) || !horizon_s.is_finite() {
            return *head;
        }
        let dt = horizon_s.clamp(0.0, HEAD_MAX_HORIZON_S);
        if dt <= 0.0 {
            return *head;
        }
        let q = RefQ::from(head.orientation).norm();
        let p = RefV3::from(head.position);
        let lv = RefV3::from(head.linear_velocity);
        let av = RefV3::from(head.angular_velocity);
        let pos = p.add(lv.scale(dt));
        let rot = av.scale(dt);
        let angle = rot.len();
        let ori = if angle < 1e-9 {
            q
        } else {
            RefQ::axis_angle(rot.scale(1.0 / angle), angle)
                .mul(q)
                .norm()
        };
        MotionPose {
            orientation: ori.to(),
            position: pos.to(),
            ..*head
        }
    }

    fn predict_controller(
        &mut self,
        hand: usize,
        display_time: u64,
        grip: &MotionPose,
        aim: Option<&MotionPose>,
        horizon_s: f32,
    ) -> (MotionPose, Option<MotionPose>) {
        if !Self::finite(grip) || !horizon_s.is_finite() {
            if let Some(s) = self.hands.get_mut(hand) {
                *s = None;
            }
            return (*grip, aim.copied());
        }
        let dt = horizon_s.clamp(0.0, CONTROLLER_MAX_HORIZON_S);
        let accel = self.update_hand(hand, display_time, grip);
        if dt <= 0.0 {
            return (*grip, aim.copied());
        }
        let gq = RefQ::from(grip.orientation).norm();
        let gp = RefV3::from(grip.position);
        let lv = RefV3::from(grip.linear_velocity);
        let av = RefV3::from(grip.angular_velocity);

        let (pq, pp) = if let Some((raw_lin, raw_ang, sm_lin, sm_ang)) = accel {
            let damp = |dt: f32, v: RefV3, ra: RefV3, sa: RefV3, min_s: f32| -> f32 {
                if dt <= 0.0 {
                    return 0.0;
                }
                let sp = v.len();
                if sp < min_s {
                    return dt;
                }
                let decel = (-ra.dot(v) / sp).max(-sa.dot(v) / sp);
                if decel <= 0.0 {
                    return dt;
                }
                let ts = sp / decel;
                let t = dt.min(ts);
                t * (1.0 - 0.5 * t / ts)
            };
            let t_lin = damp(dt, lv, raw_lin, sm_lin, 0.05);
            let mut disp = {
                let omega = av.len();
                if omega <= 0.25 || lv.len() <= 0.05 {
                    lv.scale(t_lin)
                } else {
                    let c = av.cross(lv);
                    let csq = c.len_sq();
                    if csq <= 1e-4 {
                        lv.scale(t_lin)
                    } else {
                        let blend = (sm_lin.dot(c) / csq).clamp(0.0, 1.0);
                        let rate = omega * blend;
                        let theta = rate * t_lin;
                        if theta <= 1e-5 {
                            lv.scale(t_lin)
                        } else {
                            let axis = av.scale(1.0 / omega);
                            let par = axis.scale(axis.dot(lv));
                            let perp = lv.sub(par);
                            par.scale(t_lin)
                                .add(perp.scale(libm::sinf(theta) / rate))
                                .add(axis.cross(perp).scale((1.0 - libm::cosf(theta)) / rate))
                        }
                    }
                }
            };
            let ll = sm_lin.len();
            let ls = if ll <= 3.0 { 0.0 } else { (ll - 3.0) / ll };
            if ls > 0.0 {
                let hd = 0.5 * dt * dt * ls * 0.6;
                let sp = lv.len();
                if sp >= 0.05 {
                    let along = sm_lin.dot(lv) / sp;
                    if along > 0.0 && raw_lin.dot(lv) >= 0.0 {
                        disp = disp.add(lv.scale((along * hd).min(0.06) / sp));
                    }
                } else {
                    disp = disp.add(sm_lin.scale((ll * hd).min(0.03) / ll));
                }
            }
            let t_rot = damp(dt, av, raw_ang, sm_ang, 0.25);
            let mut rot = av.scale(t_rot);
            let al = sm_ang.len();
            let as_ = if al <= 18.0 { 0.0 } else { (al - 18.0) / al };
            if as_ > 0.0 {
                let sp = av.len();
                let nb = if sp >= 0.25 {
                    let axis = av.scale(1.0 / sp);
                    let along = sm_ang.dot(axis);
                    let perp = sm_ang.sub(axis.scale(along));
                    let fwd = if raw_ang.dot(axis) >= 0.0 {
                        along.max(0.0)
                    } else {
                        0.0
                    };
                    axis.scale(fwd).add(perp)
                } else {
                    sm_ang
                };
                let mut step = nb.scale(0.5 * dt * dt * as_ * 0.7);
                let sl = step.len();
                if sl > 0.22 {
                    step = step.scale(0.22 / sl);
                }
                rot = rot.add(step);
            }
            let angle = rot.len();
            let ori = if angle < 1e-9 {
                gq
            } else {
                RefQ::axis_angle(rot.scale(1.0 / angle), angle)
                    .mul(gq)
                    .norm()
            };
            (ori, gp.add(disp))
        } else {
            let pos = gp.add(lv.scale(dt));
            let rot = av.scale(dt);
            let angle = rot.len();
            let ori = if angle < 1e-9 {
                gq
            } else {
                RefQ::axis_angle(rot.scale(1.0 / angle), angle)
                    .mul(gq)
                    .norm()
            };
            (ori, pos)
        };

        let grip_out = MotionPose {
            orientation: pq.to(),
            position: pp.to(),
            ..*grip
        };
        let aim_out = aim.map(|a| {
            if !Self::finite(a) {
                return *a;
            }
            let inv = gq.conj();
            let aq = RefQ::from(a.orientation).norm();
            let ap = RefV3::from(a.position);
            let rq = inv.mul(aq);
            let rp = inv.rot(ap.sub(gp));
            MotionPose {
                orientation: pq.mul(rq).norm().to(),
                position: pp.add(pq.rot(rp)).to(),
                ..*a
            }
        });
        (grip_out, aim_out)
    }

    fn update_hand(
        &mut self,
        hand: usize,
        display_time: u64,
        grip: &MotionPose,
    ) -> Option<(RefV3, RefV3, RefV3, RefV3)> {
        let slot = self.hands.get_mut(hand)?;
        let lv = RefV3::from(grip.linear_velocity);
        let av = RefV3::from(grip.angular_velocity);
        let Some(prev) = *slot else {
            *slot = Some(RefHist {
                dt: display_time,
                lv,
                av,
                la: None,
                aa: None,
            });
            return None;
        };
        if display_time <= prev.dt {
            return None;
        }
        let gap_s = (display_time - prev.dt) as f64 / 1e9;
        if !(f64::from(0.002f32)..=f64::from(0.050f32)).contains(&gap_s) {
            *slot = Some(RefHist {
                dt: display_time,
                lv,
                av,
                la: None,
                aa: None,
            });
            return None;
        }
        let gap = gap_s as f32;
        let rl = lv.sub(prev.lv).scale(1.0 / gap);
        let ra = av.sub(prev.av).scale(1.0 / gap);
        let alpha = 1.0 - libm::expf(-gap / 0.0075);
        let sl = prev.la.map_or(rl, |a| a.lerp(rl, alpha));
        let sa = prev.aa.map_or(ra, |a| a.lerp(ra, alpha));
        *slot = Some(RefHist {
            dt: display_time,
            lv,
            av,
            la: Some(sl),
            aa: Some(sa),
        });
        Some((rl, ra, sl, sa))
    }
}

fn assert_pose_bit_exact(a: MotionPose, b: MotionPose, ctx: &str) {
    for i in 0..4 {
        assert_eq!(
            a.orientation[i].to_bits(),
            b.orientation[i].to_bits(),
            "{ctx}: orientation[{i}] bit mismatch ({} vs {})",
            a.orientation[i],
            b.orientation[i]
        );
    }
    for i in 0..3 {
        assert_eq!(
            a.position[i].to_bits(),
            b.position[i].to_bits(),
            "{ctx}: position[{i}] bit mismatch ({} vs {})",
            a.position[i],
            b.position[i]
        );
    }
}

// ---------------------------------------------------------------------------
// 1. Bit-Exact Behavioral Parity Tests
// ---------------------------------------------------------------------------

#[test]
fn vram_pool_bit_exact_parity_against_baseline_under_heavy_fragmentation() {
    let base = 64u64 << 20;
    let cap = 256u64 << 20;
    let mut opt = UiVramPool::new(base, cap);
    let mut ref_pool = BaselineUiVramPool::new(base, cap, opt.generation());
    let mut rng = SplitMix64(0x1234_5678_9abc_def0);

    let aligns = [4096u64, 4096, 65536, 262_144, 2 << 20];
    let mut live_ids: Vec<u64> = Vec::new();
    let mut fence = 10u64;
    let mut bundle_out: Vec<VramAllocation> = Vec::new();

    for step in 0..1500u64 {
        let op = rng.next_u64() % 10;
        match op {
            0..=3 => {
                let pages = (rng.next_u64() % 512) + 1;
                let size = pages * 4096;
                let align = aligns[(rng.next_u64() as usize) % aligns.len()];
                let r_opt = opt.alloc(size, align, step);
                let r_ref = ref_pool.alloc(size, align, step);
                assert_eq!(r_opt, r_ref, "step {step} alloc mismatch");
                if let Ok(a) = r_opt {
                    assert_eq!(a.phys_offset % align, 0);
                    live_ids.push(a.id);
                }
            }
            4 => {
                // Multi-slice bundle (including occasional oversized OOM rollback).
                let huge = (step % 17) == 0;
                let reqs = if huge {
                    [(64 << 20, 65536), (128 << 20, 65536), (128 << 20, 65536)]
                } else {
                    [
                        (((rng.next_u64() % 64) + 1) * 4096, 4096),
                        (((rng.next_u64() % 64) + 1) * 65536, 65536),
                        (((rng.next_u64() % 32) + 1) * 4096, 4096),
                    ]
                };
                let r_opt = opt.alloc_bundle_into(&reqs, step, &mut bundle_out);
                let r_ref = ref_pool.alloc_bundle(&reqs, step);
                match (r_opt, r_ref) {
                    (Ok(()), Ok(ref_vec)) => {
                        assert_eq!(bundle_out, ref_vec, "step {step} bundle mismatch");
                        for a in &bundle_out {
                            live_ids.push(a.id);
                        }
                    }
                    (Err(e1), Err(e2)) => {
                        assert_eq!(e1, e2, "step {step} bundle err mismatch");
                        assert!(bundle_out.is_empty());
                    }
                    other => panic!("step {step} bundle outcome mismatch: {other:?}"),
                }
            }
            5..=6 if !live_ids.is_empty() => {
                let idx = (rng.next_u64() as usize) % live_ids.len();
                let id = live_ids.swap_remove(idx);
                fence += 1;
                let pin = match rng.next_u64() % 4 {
                    0 => Some(0),
                    1 => Some(1),
                    2 => Some(2),
                    _ => None,
                };
                let retire_fence = fence + (rng.next_u64() % 5);
                assert_eq!(
                    opt.retire(id, retire_fence, pin),
                    ref_pool.retire(id, retire_fence, pin)
                );
            }
            7 if !live_ids.is_empty() => {
                let idx = (rng.next_u64() as usize) % live_ids.len();
                let id = live_ids.swap_remove(idx);
                assert_eq!(opt.cancel_unsubmitted(id), ref_pool.cancel_unsubmitted(id));
            }
            8 => {
                let abort_f = fence + 3;
                opt.clamp_aborted_fence(abort_f, fence);
                ref_pool.clamp_aborted_fence(abort_f, fence);
            }
            _ => {
                let pins: &[u32] = match rng.next_u64() % 4 {
                    0 => &[0, 0, 0],
                    1 => &[0, 1, 0],
                    2 => &[0, 0],
                    _ => &[1, 0, 0],
                };
                fence += 1;
                let rec_opt = opt.reclaim(fence, pins);
                let rec_ref = ref_pool.reclaim(fence, pins);
                assert_eq!(rec_opt, rec_ref, "step {step} reclaim mismatch");
            }
        }

        // Verify O(1) counters & fragment counts match baseline every single step.
        assert_eq!(
            opt.live_bytes(),
            ref_pool.live_bytes(),
            "step {step} live_bytes"
        );
        assert_eq!(
            opt.pending_retire_bytes(),
            ref_pool.pending_retire_bytes(),
            "step {step} pending_retire_bytes"
        );
        assert_eq!(
            opt.free_bytes(),
            ref_pool.free_bytes(),
            "step {step} free_bytes"
        );
        assert_eq!(
            opt.live_count(),
            ref_pool.live.len(),
            "step {step} live_count"
        );
        assert_eq!(
            opt.pending_retire_count(),
            ref_pool.retired.len(),
            "step {step} pending_retire_count"
        );
        assert_eq!(
            opt.free_fragment_count(),
            ref_pool.free.len(),
            "step {step} free_fragment_count"
        );
        assert_eq!(
            opt.live_bytes() + opt.pending_retire_bytes() + opt.free_bytes(),
            cap
        );
    }

    // Drain everything and verify full single-span coalescing.
    for id in live_ids.drain(..) {
        assert!(opt.cancel_unsubmitted(id));
        assert!(ref_pool.cancel_unsubmitted(id));
    }
    fence += 100;
    assert_eq!(
        opt.reclaim(fence, &[0, 0, 0]),
        ref_pool.reclaim(fence, &[0, 0, 0])
    );
    assert_eq!(opt.live_bytes(), 0);
    assert_eq!(opt.pending_retire_bytes(), 0);
    assert_eq!(opt.free_bytes(), cap);
    assert_eq!(opt.free_fragment_count(), 1);

    // Invalid request parity.
    assert_eq!(opt.alloc(0, 4096, 1), Err(VramAllocError::InvalidRequest));
    assert_eq!(
        opt.alloc(4096, 4097, 1),
        Err(VramAllocError::InvalidRequest)
    );
    assert_eq!(
        opt.alloc(u64::MAX, 4096, 1),
        Err(VramAllocError::InvalidRequest)
    );

    // divide_parts_into exact parity.
    let classes = [
        PartClass {
            parts: 34 * 256,
            part_bytes: 1_100_000,
        },
        PartClass {
            parts: 6 * 256,
            part_bytes: 1_400_000,
        },
        PartClass {
            parts: 128,
            part_bytes: 512_000,
        },
    ];
    let mut out = Vec::new();
    for mib in [0u64, 1, 512, 2048, 5873, 16384] {
        let budget = mib << 20;
        divide_parts_into(budget, &classes, &mut out);
        assert_eq!(out, divide_parts(budget, &classes));
    }
}

#[test]
fn vr_presentation_bit_exact_parity_against_baseline_oracle() {
    let mut rng = SplitMix64(0xdead_beef_cafe_babe);

    // 1. FrameTimingStats bit-exact rolling mean parity over 500 frames.
    let mut opt_stats = FrameTimingStats::new();
    let mut ref_stats = BaselineFrameTimingStats::new();
    for frame in 0..500u64 {
        let t_track = (frame + 1) * 8_333_333;
        let rx_delta = ((rng.next_u64() % 18) + 2) * 1_000_000;
        let dec_delta = ((rng.next_u64() % 9) + 1) * 1_000_000;
        let disp_delta = ((rng.next_u64() % 25) + 4) * 1_000_000;
        let (rx, dec, disp, trk) = if frame % 29 == 0 {
            (t_track, t_track + 1000, t_track + 700_000_000, t_track)
        } else if frame % 37 == 0 {
            (
                t_track - 1,
                t_track + dec_delta,
                t_track + disp_delta,
                t_track,
            )
        } else {
            (
                t_track + rx_delta,
                t_track + rx_delta + dec_delta,
                t_track + rx_delta + dec_delta + disp_delta,
                t_track,
            )
        };
        opt_stats.record(rx, dec, disp, trk);
        ref_stats.record(rx, dec, disp, trk);
        assert_eq!(
            opt_stats.mean_decode_ms().map(f32::to_bits),
            ref_stats.mean_decode_ms().map(f32::to_bits),
            "frame {frame} mean_decode_ms"
        );
        assert_eq!(
            opt_stats.mean_pose_to_decode_ms().map(f32::to_bits),
            ref_stats.mean_pose_to_decode_ms().map(f32::to_bits),
            "frame {frame} mean_pose_to_decode_ms"
        );
        assert_eq!(
            opt_stats.mean_pose_to_display_ms().map(f32::to_bits),
            ref_stats.mean_pose_to_display_ms().map(f32::to_bits),
            "frame {frame} mean_pose_to_display_ms"
        );
    }

    // 2. GameHorizon exact median parity (duplicates, wrap, out-of-order drops, pause outliers, reset).
    let mut opt_h = GameHorizon::new();
    let mut ref_h = BaselineGameHorizon::new();
    let mut sample_id = 100u64;
    let mut base_dt = 10_000_000_000u64;
    for step in 0..600u64 {
        sample_id += 1;
        base_dt += 8_333_333;
        opt_h.note_tracking_sample(sample_id, base_dt);
        ref_h.note_tracking_sample(sample_id, base_dt);

        if step % 7 != 0 {
            opt_h.note_eye_frame_sent(sample_id);
            ref_h.note_eye_frame_sent(sample_id);
        }
        if step >= 3 && step % 5 != 0 {
            let shown_id = sample_id - 2;
            let horizon = match step % 13 {
                0 => 200_000_000,    // > 150 ms outlier
                1 | 2 => 28_000_000, // intentional duplicates
                3 => 28_000_000,
                _ => ((rng.next_u64() % 45) + 12) * 1_000_000,
            };
            let shown_dt = (base_dt - 2 * 8_333_333) + horizon;
            opt_h.on_frame_shown(shown_id, shown_dt);
            ref_h.on_frame_shown(shown_id, shown_dt);
        }
        if step == 250 {
            opt_h.reset_samples();
            ref_h.reset_samples();
        }
        if step == 420 {
            opt_h.clear();
            ref_h.clear();
        }
        assert_eq!(
            opt_h.median_seconds().map(f32::to_bits),
            ref_h.median_seconds().map(f32::to_bits),
            "step {step} median_seconds mismatch"
        );
    }

    // 3. GamePredictor 0-ULP bit-exact parity across 500 varied poses (head + both hands + aim).
    let mut opt_pred = GamePredictor::new();
    let mut ref_pred = BaselineGamePredictor::new();
    let mut t_ns = 1_000_000_000u64;
    for step in 0..500u64 {
        let dt_step = if step % 41 == 0 {
            80_000_000 // > 50 ms gap resets history
        } else {
            8_333_333
        };
        t_ns += dt_step;
        let horizon = rng.next_f32_range(-0.005, 0.080);

        let head = MotionPose {
            orientation: [
                rng.next_f32_range(-1.0, 1.0),
                rng.next_f32_range(-1.0, 1.0),
                rng.next_f32_range(-1.0, 1.0),
                rng.next_f32_range(0.1, 1.0),
            ],
            position: [
                rng.next_f32_range(-2.0, 2.0),
                rng.next_f32_range(0.5, 2.0),
                rng.next_f32_range(-2.0, 2.0),
            ],
            linear_velocity: [
                rng.next_f32_range(-3.0, 3.0),
                rng.next_f32_range(-3.0, 3.0),
                rng.next_f32_range(-3.0, 3.0),
            ],
            angular_velocity: if step % 5 == 0 {
                [0.0, 0.0, 0.0] // test stationary fast-path
            } else {
                [
                    rng.next_f32_range(-8.0, 8.0),
                    rng.next_f32_range(-8.0, 8.0),
                    rng.next_f32_range(-8.0, 8.0),
                ]
            },
        };
        assert_pose_bit_exact(
            GamePredictor::predict_head(&head, horizon),
            BaselineGamePredictor::predict_head(&head, horizon),
            "predict_head",
        );

        for hand in 0..2 {
            // Mix smooth motion (below accel deadband), fast curved swings, braking, and NaN.
            let scale = if step % 3 == 0 { 0.3 } else { 4.5 };
            let mut grip = MotionPose {
                orientation: [
                    rng.next_f32_range(-1.0, 1.0),
                    rng.next_f32_range(-1.0, 1.0),
                    rng.next_f32_range(-1.0, 1.0),
                    rng.next_f32_range(0.1, 1.0),
                ],
                position: [
                    rng.next_f32_range(-1.0, 1.0),
                    rng.next_f32_range(0.5, 1.8),
                    rng.next_f32_range(-1.0, 1.0),
                ],
                linear_velocity: [
                    rng.next_f32_range(-scale, scale),
                    rng.next_f32_range(-scale, scale),
                    rng.next_f32_range(-scale, scale),
                ],
                angular_velocity: if step % 6 == 0 {
                    [0.0, 0.0, 0.0]
                } else {
                    [
                        rng.next_f32_range(-scale * 4.0, scale * 4.0),
                        rng.next_f32_range(-scale * 4.0, scale * 4.0),
                        rng.next_f32_range(-scale * 4.0, scale * 4.0),
                    ]
                },
            };
            if step == 200 && hand == 1 {
                grip.position[0] = f32::NAN;
            }
            let aim = MotionPose {
                orientation: [0.1, 0.2, 0.3, 0.9],
                position: [grip.position[0], grip.position[1], grip.position[2] - 0.1],
                linear_velocity: [0.0; 3],
                angular_velocity: [0.0; 3],
            };
            let (og, oa) = opt_pred.predict_controller(hand, t_ns, &grip, Some(&aim), horizon);
            let (rg, ra) = ref_pred.predict_controller(hand, t_ns, &grip, Some(&aim), horizon);
            assert_pose_bit_exact(og, rg, "predict_controller grip");
            assert_pose_bit_exact(oa.unwrap(), ra.unwrap(), "predict_controller aim");
        }
    }

    // 4. EyeFrameQueue keyframe tracking & pop_front parity across cap=1, 2, 4, 8.
    for cap in [1usize, 2, 4, 8] {
        let mut q = EyeFrameQueue::with_preallocated_capacity(cap);
        let mut gate = IdrGate::new(DEFAULT_IDR_COOLDOWN_NS);
        let mut now = 1_000_000_000u64;
        for i in 0..100u32 {
            now += 8_333_333;
            let is_key = i % 11 == 0;
            let _ = q.push(is_key, i, now, &mut gate);
            if i % 7 == 0 {
                let _ = q.pop_front();
            }
            if i % 19 == 0 {
                let drained: Vec<u32> = q.drain().collect();
                assert!(drained.len() <= cap);
            }
        }
        assert!(q.len() <= cap);
    }
}

#[test]
fn vr_bus_wire_codec_and_adversarial_framing_parity() {
    let game = GameAttach {
        name: "BeatSaber".into(),
        eye_w: 1680,
        eye_h: 1796,
        fps: 120,
        codec: Codec::Hevc,
    };
    let state = SessionState {
        connected: true,
        eye_w: 1680,
        eye_h: 1796,
        fps: 120,
        codec: Codec::Hevc,
        focus: true,
        max_bitrate_mbps: 120,
    };
    let messages = [
        Message::Hello,
        Message::HelloAck,
        Message::SessionState(state),
        Message::Tracking(&[0x5a; 932]),
        Message::InputHold(&[0x3c; 16]),
        Message::Views(&[0x7e; 42]),
        Message::Recenter(&[0x11; 8]),
        Message::Floor(-1.62),
        Message::RequestIdr,
        Message::MicAudio(&[0x22; 960]),
        Message::GameAttach(&game),
        Message::GameDetach,
        Message::DecoderConfig(&[0, 0, 0, 1, 0x40]),
        Message::GameAudio {
            format: AudioFormat::Pcm16,
            sequence: 77,
            data: &[0x44; 960],
        },
        Message::GameAudio {
            format: AudioFormat::Opus,
            sequence: 78,
            data: &[0x55; 97],
        },
        Message::Haptic {
            hand: 1,
            duration_s: 0.25,
            freq: 160.0,
            amplitude: 0.85,
        },
        Message::GameScreen(&[0x99; 64]),
        Message::MicWanted(true),
        Message::TrackingWish(90),
    ];

    let mut vec_buf = Vec::new();
    let mut slice_buf = [0u8; MAX_PAYLOAD + HEADER_BYTES];
    for msg in messages {
        msg.encode(&mut vec_buf).unwrap();
        let expected_len = msg.encoded_len().unwrap();
        assert_eq!(vec_buf.len(), expected_len);
        let written = msg.encode_into_slice(&mut slice_buf).unwrap();
        assert_eq!(written, expected_len);
        assert_eq!(&slice_buf[..written], vec_buf.as_slice());

        // Short slice must fail with Capacity without panic.
        assert_eq!(
            msg.encode_into_slice(&mut slice_buf[..written - 1]),
            Err(BusError::Capacity)
        );
    }

    // Verify fast-path zero-copy `push_guest_rx` matches chunked delivery byte-for-byte.
    let grant = ClientGrant {
        service_generation: 1,
        client_generation: 10,
    };
    let mut bus_fast = VrBus::new();
    let mut bus_chunk = VrBus::new();
    bus_fast.register_client(grant).unwrap();
    bus_chunk.register_client(grant).unwrap();

    let mut stream = Vec::new();
    for m in [
        Message::Hello,
        Message::GameAttach(&game),
        Message::TrackingWish(120),
        Message::MicWanted(true),
        Message::Haptic {
            hand: 0,
            duration_s: 0.1,
            freq: 120.0,
            amplitude: 0.5,
        },
        Message::Haptic {
            hand: 1,
            duration_s: 0.2,
            freq: 200.0,
            amplitude: 0.75,
        },
    ] {
        let mut tmp = Vec::new();
        m.encode(&mut tmp).unwrap();
        stream.extend_from_slice(&tmp);
    }
    bus_fast.push_guest_rx(grant, &stream).unwrap();
    for chunk in stream.chunks(5) {
        bus_chunk.push_guest_rx(grant, chunk).unwrap();
    }
    while let Some(ev_fast) = bus_fast.pop_event(grant) {
        assert_eq!(bus_chunk.pop_event(grant), Some(ev_fast));
    }
    assert_eq!(bus_chunk.pop_event(grant), None);

    // Adversarial malformed frame probes must all fail closed.
    let mut bad_buf = [0u8; 32];
    let n = Message::Haptic {
        hand: 0,
        duration_s: 0.1,
        freq: 120.0,
        amplitude: 0.5,
    }
    .encode_into_slice(&mut bad_buf)
    .unwrap();
    for probe in 0..100usize {
        let mut b = VrBus::new();
        b.register_client(grant).unwrap();
        b.push_guest_rx(grant, &stream).unwrap();
        let mut mutated = bad_buf[..n].to_vec();
        match probe % 5 {
            0 => mutated[0] ^= 0xFF, // bad magic
            1 => mutated[4] = 99,    // bad version
            2 => mutated[8..12].copy_from_slice(&((MAX_PAYLOAD as u32) + 1).to_le_bytes()),
            3 => mutated[HEADER_BYTES] = 2, // invalid hand
            _ => {
                mutated[HEADER_BYTES + 1..HEADER_BYTES + 5].copy_from_slice(&f32::NAN.to_le_bytes())
            }
        }
        assert!(b.push_guest_rx(grant, &mutated).is_err());
        assert!(!b.is_attached(grant));
    }
}

// ---------------------------------------------------------------------------
// 2. Strict #[global_allocator] Zero Steady-State Heap Allocation Proofs
// ---------------------------------------------------------------------------

#[test]
fn vr_120hz_pipeline_performs_zero_steady_state_heap_allocations_over_10000_frames() {
    let grant = ClientGrant {
        service_generation: 1,
        client_generation: 2,
    };
    let mut bus = VrBus::new();
    bus.register_client(grant).unwrap();

    // Cold setup: Hello + GameAttach + drain HelloAck + 1 warm-up frame to populate spare_pool.
    let game = GameAttach {
        name: "CranVRBench".into(),
        eye_w: 1680,
        eye_h: 1796,
        fps: 120,
        codec: Codec::Hevc,
    };
    let mut setup_buf = [0u8; 256];
    let n = Message::Hello.encode_into_slice(&mut setup_buf).unwrap();
    bus.push_guest_rx(grant, &setup_buf[..n]).unwrap();
    let n = Message::GameAttach(&game)
        .encode_into_slice(&mut setup_buf)
        .unwrap();
    bus.push_guest_rx(grant, &setup_buf[..n]).unwrap();
    assert_eq!(bus.pop_event(grant), Some(GuestEvent::Hello));
    assert!(matches!(
        bus.pop_event(grant),
        Some(GuestEvent::GameAttach(_))
    ));
    let mut tx_wire = [0u8; 4096];
    let _ = bus.drain_guest_tx_into(grant, &mut tx_wire);

    let mut horizon = GameHorizon::new();
    let mut predictor = GamePredictor::new();
    let mut timing = FrameTimingStats::new();
    let mut gate = IdrGate::new(DEFAULT_IDR_COOLDOWN_NS);
    let mut eye_q: EyeFrameQueue<u64> = EyeFrameQueue::with_preallocated_capacity(4);

    let tracking_payload = [0xABu8; 932];
    let views_payload = [0xCDu8; 42];
    let input_payload = [0xEFu8; 16];
    let mic_payload = [0x12u8; 960];
    let mut rx_wire = [0u8; 128];

    let base_head = MotionPose {
        orientation: [0.0, 0.1, 0.0, 0.994_987_4],
        position: [0.0, 1.65, 0.0],
        linear_velocity: [0.4, -0.1, 0.2],
        angular_velocity: [0.3, 1.2, -0.2],
    };
    let base_grip = MotionPose {
        orientation: [0.1, 0.2, 0.0, 0.974_679_4],
        position: [0.25, 1.15, -0.35],
        linear_velocity: [1.4, -0.3, 0.6],
        angular_velocity: [0.8, 2.4, -0.5],
    };
    let base_aim = MotionPose {
        orientation: [0.1, 0.2, 0.0, 0.974_679_4],
        position: [0.25, 1.15, -0.45],
        linear_velocity: [0.0; 3],
        angular_velocity: [0.0; 3],
    };

    // Warm up spare_pool with one full multi-message frame so all 4 TX buffers are cached.
    bus.send(grant, Message::Tracking(&tracking_payload))
        .unwrap();
    bus.send(grant, Message::Views(&views_payload)).unwrap();
    bus.send(grant, Message::InputHold(&input_payload)).unwrap();
    bus.send(grant, Message::MicAudio(&mic_payload)).unwrap();
    let _ = bus.drain_guest_tx_into(grant, &mut tx_wire);

    let (checksum, allocs, bytes) = measure_allocs(|| {
        let mut acc = 0u64;
        for frame in 1..=10_000u64 {
            let t_ns = frame * 8_333_333;
            let disp_ns = t_ns + 16_000_000;
            horizon.note_tracking_sample(frame, disp_ns);
            let h_s = horizon.median_seconds().unwrap_or(0.025);

            let head_p = GamePredictor::predict_head(&base_head, h_s);
            let (lg, la) =
                predictor.predict_controller(0, disp_ns, &base_grip, Some(&base_aim), h_s);
            let (rg, ra) =
                predictor.predict_controller(1, disp_ns, &base_grip, Some(&base_aim), h_s);
            acc = acc
                .wrapping_add(head_p.position[0].to_bits() as u64)
                .wrapping_add(lg.position[1].to_bits() as u64)
                .wrapping_add(rg.position[2].to_bits() as u64)
                .wrapping_add(la.unwrap().position[0].to_bits() as u64)
                .wrapping_add(ra.unwrap().position[2].to_bits() as u64);

            // Host -> Guest: 4 concurrent frames queued & drained in one 120 Hz tick.
            bus.send(grant, Message::Tracking(&tracking_payload))
                .unwrap();
            bus.send(grant, Message::Views(&views_payload)).unwrap();
            bus.send(grant, Message::InputHold(&input_payload)).unwrap();
            bus.send(grant, Message::MicAudio(&mic_payload)).unwrap();
            let drained = bus.drain_guest_tx_into(grant, &mut tx_wire);
            let mut off = 0;
            while off < drained {
                let flen = frame_len(&tx_wire[off..drained]).unwrap();
                let decoded = Message::decode_host(&tx_wire[off..off + flen]).unwrap();
                acc = acc.wrapping_add(flen as u64);
                black_box(decoded);
                off += flen;
            }

            // Guest -> Host: Haptic + TrackingWish zero-copy fast path.
            let n1 = Message::Haptic {
                hand: (frame & 1) as u8,
                duration_s: 0.05,
                freq: 160.0,
                amplitude: 0.6,
            }
            .encode_into_slice(&mut rx_wire)
            .unwrap();
            let n2 = Message::TrackingWish(120)
                .encode_into_slice(&mut rx_wire[n1..])
                .unwrap();
            bus.push_guest_rx(grant, &rx_wire[..n1 + n2]).unwrap();
            while let Some(ev) = bus.pop_event(grant) {
                black_box(ev);
                acc = acc.wrapping_add(1);
            }

            // Eye queue + IDR gate + FrameTimingStats + GameHorizon completion.
            let is_key = frame % 120 == 1;
            let _ = eye_q.push(is_key, frame, t_ns, &mut gate);
            if let Some(sent_frame) = eye_q.pop_front() {
                gate.on_frame_sent(t_ns + 2_000_000, sent_frame as u32, is_key);
                horizon.note_eye_frame_sent(sent_frame);
            }
            if frame > 2 {
                let shown_id = frame - 2;
                let shown_disp =
                    (shown_id * 8_333_333) + 16_000_000 + 24_000_000 + (frame % 7) * 500_000;
                horizon.on_frame_shown(shown_id, shown_disp);
                gate.on_frame_confirmed(shown_id as u32);
                let trk = shown_id * 8_333_333;
                timing.record(
                    trk + 12_000_000,
                    trk + 17_000_000,
                    trk + 38_000_000 + (frame % 5) * 400_000,
                    trk,
                );
                if let Some(m) = timing.mean_pose_to_display_ms() {
                    acc = acc.wrapping_add(m.to_bits() as u64);
                }
            }
        }
        acc
    });

    assert_ne!(checksum, 0);
    assert_eq!(
        allocs, 0,
        "10,000 steady-state 120 Hz VR frames must do 0 heap allocations, got {allocs} ({bytes} B)"
    );
    assert_eq!(bytes, 0);
}

#[test]
fn vram_pool_performs_zero_steady_state_heap_allocations_over_10000_fragmented_cycles() {
    let base = 64u64 << 20;
    let cap = 256u64 << 20;
    let mut pool = UiVramPool::new(base, cap);
    pool.reserve_capacity(256, 256, 256);

    let mut live = Vec::with_capacity(256);
    let mut bundle_out = Vec::with_capacity(4);
    let classes = [
        PartClass {
            parts: 34 * 256,
            part_bytes: 1_100_000,
        },
        PartClass {
            parts: 6 * 256,
            part_bytes: 1_400_000,
        },
    ];
    let mut part_counts = Vec::with_capacity(classes.len());

    // Pre-seed 96 fragmented live buffers.
    for i in 0..96u64 {
        let a = pool.alloc(((i % 8) + 1) * 65536, 4096, i).unwrap();
        live.push(a.id);
    }

    let mut rng = SplitMix64(0xfeed_face_0102_0304);
    let (checksum, allocs, bytes) = measure_allocs(|| {
        let mut fence = 1u64;
        let mut acc = 0u64;
        for cycle in 0..10_000u64 {
            // Retire 2 random live buffers.
            for _ in 0..2 {
                let idx = (rng.next_u64() as usize) % live.len();
                let id = live.swap_remove(idx);
                fence += 1;
                assert!(pool.retire(id, fence + 1, None));
            }
            // Reclaim completed spans.
            acc += pool.reclaim(fence, &[0, 0, 0]) as u64;
            // Re-allocate 2 replacements with varying sizes/alignments.
            for k in 0..2 {
                let sz = ((rng.next_u64() % 16) + 1) * 32768;
                let align = if k == 0 { 4096 } else { 65536 };
                let a = pool.alloc(sz, align, cycle).unwrap();
                acc = acc.wrapping_add(a.phys_offset);
                live.push(a.id);
            }
            // Exercise zero-alloc bundle + O(1) stats + zero-alloc divide_parts_into.
            if cycle % 32 == 0 {
                pool.alloc_bundle_into(&[(65536, 4096), (65536, 65536)], cycle, &mut bundle_out)
                    .unwrap();
                for a in bundle_out.drain(..) {
                    assert!(pool.cancel_unsubmitted(a.id));
                }
                divide_parts_into(4096u64 << 20, &classes, &mut part_counts);
                acc = acc.wrapping_add(part_counts[0] as u64);
            }
            acc = acc
                .wrapping_add(pool.live_bytes())
                .wrapping_add(pool.free_bytes())
                .wrapping_add(pool.pending_retire_bytes());
        }
        acc
    });

    assert_ne!(checksum, 0);
    assert_eq!(
        allocs, 0,
        "10,000 steady-state VRAM alloc/retire/reclaim cycles must do 0 heap allocations, got {allocs} ({bytes} B)"
    );
    assert_eq!(bytes, 0);
}

// ---------------------------------------------------------------------------
// 3. Paired ABAB --release Benchmarks (run with `--release --include-ignored`)
// ---------------------------------------------------------------------------

fn run_vram_bench_baseline() -> (u64, u128) {
    let base = 64u64 << 20;
    let cap = 512u64 << 20;
    let mut pool = BaselineUiVramPool::new(base, cap, 1);
    let mut live = Vec::with_capacity(256);
    for i in 0..160u64 {
        let a = pool.alloc(((i % 8) + 1) * 65536, 4096, i).unwrap();
        live.push(a.id);
    }
    let mut rng = SplitMix64(0xaa55_cc33_1122_3344);
    let start = Instant::now();
    let mut fence = 1u64;
    let mut acc = 0u64;
    for cycle in 0..10_000u64 {
        let idx = (rng.next_u64() as usize) % live.len();
        let id = live.swap_remove(idx);
        fence += 1;
        pool.retire(id, fence + 2, None);
        acc = acc.wrapping_add(pool.reclaim(fence, &[0, 0, 0]) as u64);
        let sz = ((rng.next_u64() % 16) + 1) * 32768;
        let align = if cycle % 4 == 0 { 65536 } else { 4096 };
        let a = pool.alloc(sz, align, cycle).unwrap();
        acc = acc.wrapping_add(a.phys_offset);
        live.push(a.id);
        acc = acc
            .wrapping_add(pool.live_bytes())
            .wrapping_add(pool.free_bytes())
            .wrapping_add(pool.pending_retire_bytes());
    }
    let ns = start.elapsed().as_nanos();
    (black_box(acc), ns)
}

fn run_vram_bench_optimized() -> (u64, u128) {
    let base = 64u64 << 20;
    let cap = 512u64 << 20;
    let mut pool = UiVramPool::new(base, cap);
    pool.reserve_capacity(256, 256, 256);
    let mut live = Vec::with_capacity(256);
    for i in 0..160u64 {
        let a = pool.alloc(((i % 8) + 1) * 65536, 4096, i).unwrap();
        live.push(a.id);
    }
    let mut rng = SplitMix64(0xaa55_cc33_1122_3344);
    let start = Instant::now();
    let mut fence = 1u64;
    let mut acc = 0u64;
    for cycle in 0..10_000u64 {
        let idx = (rng.next_u64() as usize) % live.len();
        let id = live.swap_remove(idx);
        fence += 1;
        pool.retire(id, fence + 2, None);
        acc = acc.wrapping_add(pool.reclaim(fence, &[0, 0, 0]) as u64);
        let sz = ((rng.next_u64() % 16) + 1) * 32768;
        let align = if cycle % 4 == 0 { 65536 } else { 4096 };
        let a = pool.alloc(sz, align, cycle).unwrap();
        acc = acc.wrapping_add(a.phys_offset);
        live.push(a.id);
        acc = acc
            .wrapping_add(pool.live_bytes())
            .wrapping_add(pool.free_bytes())
            .wrapping_add(pool.pending_retire_bytes());
    }
    let ns = start.elapsed().as_nanos();
    (black_box(acc), ns)
}

fn run_vr_bench_baseline() -> (u64, u128, usize) {
    let mut peer = BaselineTxPeer::new();
    let mut horizon = BaselineGameHorizon::new();
    let mut predictor = BaselineGamePredictor::new();
    let mut timing = BaselineFrameTimingStats::new();

    let tracking = [0xABu8; 932];
    let views = [0xCDu8; 42];
    let input = [0xEFu8; 16];
    let mic = [0x12u8; 960];
    let mut tx_wire = [0u8; 4096];
    let mut rx_wire = [0u8; 128];

    let head = MotionPose {
        orientation: [0.0, 0.1, 0.0, 0.994_987_4],
        position: [0.0, 1.65, 0.0],
        linear_velocity: [0.4, -0.1, 0.2],
        angular_velocity: [0.3, 1.2, -0.2],
    };
    let grip = MotionPose {
        orientation: [0.1, 0.2, 0.0, 0.974_679_4],
        position: [0.25, 1.15, -0.35],
        linear_velocity: [1.4, -0.3, 0.6],
        angular_velocity: [0.8, 2.4, -0.5],
    };
    let aim = MotionPose {
        orientation: [0.1, 0.2, 0.0, 0.974_679_4],
        position: [0.25, 1.15, -0.45],
        linear_velocity: [0.0; 3],
        angular_velocity: [0.0; 3],
    };

    // Warm up 1 frame.
    peer.queue(0x103, Message::Tracking(&tracking));
    peer.queue(0x105, Message::Views(&views));
    peer.queue(0x104, Message::InputHold(&input));
    peer.queue(0x109, Message::MicAudio(&mic));
    let _ = peer.drain_into(&mut tx_wire);

    let ((acc, ns), allocs, _) = measure_allocs(|| {
        let start = Instant::now();
        let mut acc = 0u64;
        for frame in 1..=10_000u64 {
            let t_ns = frame * 8_333_333;
            let disp_ns = t_ns + 16_000_000;
            horizon.note_tracking_sample(frame, disp_ns);
            let h_s = horizon.median_seconds().unwrap_or(0.025);

            let hp = BaselineGamePredictor::predict_head(&head, h_s);
            let (lg, la) = predictor.predict_controller(0, disp_ns, &grip, Some(&aim), h_s);
            let (rg, ra) = predictor.predict_controller(1, disp_ns, &grip, Some(&aim), h_s);
            acc = acc
                .wrapping_add(hp.position[0].to_bits() as u64)
                .wrapping_add(lg.position[1].to_bits() as u64)
                .wrapping_add(rg.position[2].to_bits() as u64)
                .wrapping_add(la.unwrap().position[0].to_bits() as u64)
                .wrapping_add(ra.unwrap().position[2].to_bits() as u64);

            peer.queue(0x103, Message::Tracking(&tracking));
            peer.queue(0x105, Message::Views(&views));
            peer.queue(0x104, Message::InputHold(&input));
            peer.queue(0x109, Message::MicAudio(&mic));
            let drained = peer.drain_into(&mut tx_wire);
            let mut off = 0;
            while off < drained {
                let flen = frame_len(&tx_wire[off..drained]).unwrap();
                let decoded = Message::decode_host(&tx_wire[off..off + flen]).unwrap();
                black_box(decoded);
                acc = acc.wrapping_add(flen as u64);
                off += flen;
            }

            let n1 = Message::Haptic {
                hand: (frame & 1) as u8,
                duration_s: 0.05,
                freq: 160.0,
                amplitude: 0.6,
            }
            .encode_into_slice(&mut rx_wire)
            .unwrap();
            let n2 = Message::TrackingWish(120)
                .encode_into_slice(&mut rx_wire[n1..])
                .unwrap();
            acc = acc.wrapping_add(peer.push_rx_copy(&rx_wire[..n1 + n2]) as u64);

            horizon.note_eye_frame_sent(frame);
            if frame > 2 {
                let shown_id = frame - 2;
                let shown_disp =
                    (shown_id * 8_333_333) + 16_000_000 + 24_000_000 + (frame % 7) * 500_000;
                horizon.on_frame_shown(shown_id, shown_disp);
                let trk = shown_id * 8_333_333;
                timing.record(
                    trk + 12_000_000,
                    trk + 17_000_000,
                    trk + 38_000_000 + (frame % 5) * 400_000,
                    trk,
                );
                if let Some(m) = timing.mean_pose_to_display_ms() {
                    acc = acc.wrapping_add(m.to_bits() as u64);
                }
            }
        }
        (black_box(acc), start.elapsed().as_nanos())
    });
    (acc, ns, allocs)
}

fn run_vr_bench_optimized() -> (u64, u128, usize) {
    let grant = ClientGrant {
        service_generation: 1,
        client_generation: 2,
    };
    let mut bus = VrBus::new();
    bus.register_client(grant).unwrap();
    let game = GameAttach {
        name: "CranVRBench".into(),
        eye_w: 1680,
        eye_h: 1796,
        fps: 120,
        codec: Codec::Hevc,
    };
    let mut setup_buf = [0u8; 256];
    let n = Message::Hello.encode_into_slice(&mut setup_buf).unwrap();
    bus.push_guest_rx(grant, &setup_buf[..n]).unwrap();
    let n = Message::GameAttach(&game)
        .encode_into_slice(&mut setup_buf)
        .unwrap();
    bus.push_guest_rx(grant, &setup_buf[..n]).unwrap();
    let _ = bus.pop_event(grant);
    let _ = bus.pop_event(grant);
    let mut tx_wire = [0u8; 4096];
    let _ = bus.drain_guest_tx_into(grant, &mut tx_wire);

    let mut horizon = GameHorizon::new();
    let mut predictor = GamePredictor::new();
    let mut timing = FrameTimingStats::new();

    let tracking = [0xABu8; 932];
    let views = [0xCDu8; 42];
    let input = [0xEFu8; 16];
    let mic = [0x12u8; 960];
    let mut rx_wire = [0u8; 128];

    let head = MotionPose {
        orientation: [0.0, 0.1, 0.0, 0.994_987_4],
        position: [0.0, 1.65, 0.0],
        linear_velocity: [0.4, -0.1, 0.2],
        angular_velocity: [0.3, 1.2, -0.2],
    };
    let grip = MotionPose {
        orientation: [0.1, 0.2, 0.0, 0.974_679_4],
        position: [0.25, 1.15, -0.35],
        linear_velocity: [1.4, -0.3, 0.6],
        angular_velocity: [0.8, 2.4, -0.5],
    };
    let aim = MotionPose {
        orientation: [0.1, 0.2, 0.0, 0.974_679_4],
        position: [0.25, 1.15, -0.45],
        linear_velocity: [0.0; 3],
        angular_velocity: [0.0; 3],
    };

    // Warm up 1 frame.
    bus.send(grant, Message::Tracking(&tracking)).unwrap();
    bus.send(grant, Message::Views(&views)).unwrap();
    bus.send(grant, Message::InputHold(&input)).unwrap();
    bus.send(grant, Message::MicAudio(&mic)).unwrap();
    let _ = bus.drain_guest_tx_into(grant, &mut tx_wire);

    let ((acc, ns), allocs, _) = measure_allocs(|| {
        let start = Instant::now();
        let mut acc = 0u64;
        for frame in 1..=10_000u64 {
            let t_ns = frame * 8_333_333;
            let disp_ns = t_ns + 16_000_000;
            horizon.note_tracking_sample(frame, disp_ns);
            let h_s = horizon.median_seconds().unwrap_or(0.025);

            let hp = GamePredictor::predict_head(&head, h_s);
            let (lg, la) = predictor.predict_controller(0, disp_ns, &grip, Some(&aim), h_s);
            let (rg, ra) = predictor.predict_controller(1, disp_ns, &grip, Some(&aim), h_s);
            acc = acc
                .wrapping_add(hp.position[0].to_bits() as u64)
                .wrapping_add(lg.position[1].to_bits() as u64)
                .wrapping_add(rg.position[2].to_bits() as u64)
                .wrapping_add(la.unwrap().position[0].to_bits() as u64)
                .wrapping_add(ra.unwrap().position[2].to_bits() as u64);

            bus.send(grant, Message::Tracking(&tracking)).unwrap();
            bus.send(grant, Message::Views(&views)).unwrap();
            bus.send(grant, Message::InputHold(&input)).unwrap();
            bus.send(grant, Message::MicAudio(&mic)).unwrap();
            let drained = bus.drain_guest_tx_into(grant, &mut tx_wire);
            let mut off = 0;
            while off < drained {
                let flen = frame_len(&tx_wire[off..drained]).unwrap();
                let decoded = Message::decode_host(&tx_wire[off..off + flen]).unwrap();
                black_box(decoded);
                acc = acc.wrapping_add(flen as u64);
                off += flen;
            }

            let n1 = Message::Haptic {
                hand: (frame & 1) as u8,
                duration_s: 0.05,
                freq: 160.0,
                amplitude: 0.6,
            }
            .encode_into_slice(&mut rx_wire)
            .unwrap();
            let n2 = Message::TrackingWish(120)
                .encode_into_slice(&mut rx_wire[n1..])
                .unwrap();
            bus.push_guest_rx(grant, &rx_wire[..n1 + n2]).unwrap();
            while let Some(ev) = bus.pop_event(grant) {
                black_box(ev);
            }
            acc = acc.wrapping_add((n1 + n2) as u64);

            horizon.note_eye_frame_sent(frame);
            if frame > 2 {
                let shown_id = frame - 2;
                let shown_disp =
                    (shown_id * 8_333_333) + 16_000_000 + 24_000_000 + (frame % 7) * 500_000;
                horizon.on_frame_shown(shown_id, shown_disp);
                let trk = shown_id * 8_333_333;
                timing.record(
                    trk + 12_000_000,
                    trk + 17_000_000,
                    trk + 38_000_000 + (frame % 5) * 400_000,
                    trk,
                );
                if let Some(m) = timing.mean_pose_to_display_ms() {
                    acc = acc.wrapping_add(m.to_bits() as u64);
                }
            }
        }
        (black_box(acc), start.elapsed().as_nanos())
    });
    (acc, ns, allocs)
}

#[test]
#[ignore]
fn bench_vram_and_vr_hotpaths_abab() {
    // Paired ABAB run for 10,000 fragmented VRAM alloc/retire/reclaim/coalesce cycles.
    let mut vram_base = [0u128; 2];
    let mut vram_opt = [0u128; 2];
    for pair in 0..2 {
        let (acc_a, ns_a) = run_vram_bench_baseline();
        let (acc_b, ns_b) = run_vram_bench_optimized();
        assert_eq!(acc_a, acc_b, "VRAM ABAB pair {pair} checksum mismatch");
        vram_base[pair] = ns_a;
        vram_opt[pair] = ns_b;
    }
    let vb_avg = (vram_base[0] + vram_base[1]) as f64 / 2.0;
    let vo_avg = (vram_opt[0] + vram_opt[1]) as f64 / 2.0;
    println!(
        "VRAM 10k fragmented cycles ABAB: baseline=[{:.3}ms, {:.3}ms] avg={:.3}ms ({:.1}ns/op) | optimized=[{:.3}ms, {:.3}ms] avg={:.3}ms ({:.1}ns/op) | speedup={:.2}x",
        vram_base[0] as f64 / 1e6,
        vram_base[1] as f64 / 1e6,
        vb_avg / 1e6,
        vb_avg / 10_000.0,
        vram_opt[0] as f64 / 1e6,
        vram_opt[1] as f64 / 1e6,
        vo_avg / 1e6,
        vo_avg / 10_000.0,
        vb_avg / vo_avg,
    );

    // Paired ABAB run for 10,000 120 Hz VR presentation + VR bus stereo frames.
    let mut vr_base = [0u128; 2];
    let mut vr_opt = [0u128; 2];
    let mut base_allocs = 0usize;
    let mut opt_allocs = 0usize;
    for pair in 0..2 {
        let (acc_a, ns_a, alloc_a) = run_vr_bench_baseline();
        let (acc_b, ns_b, alloc_b) = run_vr_bench_optimized();
        assert_eq!(acc_a, acc_b, "VR ABAB pair {pair} checksum mismatch");
        vr_base[pair] = ns_a;
        vr_opt[pair] = ns_b;
        base_allocs = alloc_a;
        opt_allocs = alloc_b;
    }
    let rb_avg = (vr_base[0] + vr_base[1]) as f64 / 2.0;
    let ro_avg = (vr_opt[0] + vr_opt[1]) as f64 / 2.0;
    println!(
        "VR 10k 120Hz stereo+bus cycles ABAB: baseline=[{:.3}ms, {:.3}ms] avg={:.3}ms ({:.1}ns/frame, {} allocs) | optimized=[{:.3}ms, {:.3}ms] avg={:.3}ms ({:.1}ns/frame, {} allocs) | speedup={:.2}x",
        vr_base[0] as f64 / 1e6,
        vr_base[1] as f64 / 1e6,
        rb_avg / 1e6,
        rb_avg / 10_000.0,
        base_allocs,
        vr_opt[0] as f64 / 1e6,
        vr_opt[1] as f64 / 1e6,
        ro_avg / 1e6,
        ro_avg / 10_000.0,
        opt_allocs,
        rb_avg / ro_avg,
    );
}
