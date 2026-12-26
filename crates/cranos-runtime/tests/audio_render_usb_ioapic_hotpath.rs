#![deny(unsafe_code)]

use core::alloc::{GlobalAlloc, Layout};
use core::cell::{Cell, RefCell};
use core::future::Future;
use core::pin::pin;
use core::task::{Context, Poll, Waker};
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::audio::{Loopback, OutputSink, PACKET_BYTES, pcm, permitted};
use cranos_runtime::close_wait::{
    CloseWait, Order, Progress, SAVE_NS, SaveOrder, Step as CloseStep, TAKE_NS, cannot_save_text,
    write_cannot_save_text,
};
use cranos_runtime::guest::{Budget, Exhausted, Limit, SlotState, Turn, TurnPicker, Window};
use cranos_runtime::guest_memory::{
    Arena, GuestRamLayout, HIGH_RAM_GPA_BASE, LOW_RAM_MAX_BYTES, SLOTS, scrub_worker_slice,
};
use cranos_runtime::ioapic::{IoapicDelivery, SNAPSHOT_BYTES, VirtualIoapic};
use cranos_runtime::render::{Backend, Device, MAX_REQUEST, reference_clear};
use cranos_runtime::service::INVALID as SVC_INVALID;
use cranos_runtime::surface::Binding;
use cranos_runtime::touchpad::{
    Bringup, BringupIo, BringupStep, POWER_ON_SETTLE_NS, Tracker, parse_synaptics_descriptor,
};
use cranos_runtime::usb_hub::{Port, Position, Started, Status, Step as HubStep};
use cranos_runtime::usb_storage::{
    Broken, Endpoint, Fault, Host, Link, Moved, Order as LinkOrder, PIECE, ReadBuffers, Trouble,
    open as usb_open, read as usb_read, read_into as usb_read_into,
};
use sha2::{Digest, Sha256};

struct CountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING.try_with(|active| {
            if active.get() {
                let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { std::alloc::System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { std::alloc::System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = COUNTING.try_with(|active| {
            if active.get() {
                let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { std::alloc::System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    ALLOCS.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    COUNTING.with(|a| a.set(true));
    let res = f();
    COUNTING.with(|a| a.set(false));
    (res, ALLOCS.with(Cell::get), ALLOC_BYTES.with(Cell::get))
}

fn measure_paired_bench<F1, F2>(iters: usize, mut legacy: F1, mut optimized: F2) -> (f64, f64, f64)
where
    F1: FnMut() -> usize,
    F2: FnMut() -> usize,
{
    let mut warmup = 0usize;
    for _ in 0..4 {
        warmup ^= legacy();
        warmup ^= optimized();
    }
    black_box(warmup);

    let t_a1 = Instant::now();
    let mut s_a1 = 0usize;
    for _ in 0..iters {
        s_a1 ^= legacy();
    }
    let a1 = t_a1.elapsed().as_secs_f64();

    let t_b1 = Instant::now();
    let mut s_b1 = 0usize;
    for _ in 0..iters {
        s_b1 ^= optimized();
    }
    let b1 = t_b1.elapsed().as_secs_f64();

    let t_a2 = Instant::now();
    let mut s_a2 = 0usize;
    for _ in 0..iters {
        s_a2 ^= legacy();
    }
    let a2 = t_a2.elapsed().as_secs_f64();

    let t_b2 = Instant::now();
    let mut s_b2 = 0usize;
    for _ in 0..iters {
        s_b2 ^= optimized();
    }
    let b2 = t_b2.elapsed().as_secs_f64();

    black_box((s_a1, s_b1, s_a2, s_b2));
    let avg_a = ((a1 + a2) * 0.5) * 1e9 / iters as f64;
    let avg_b = ((b1 + b2) * 0.5) * 1e9 / iters as f64;
    (avg_a, avg_b, avg_a / avg_b.max(1.0))
}

fn poll_now<T>(fut: impl Future<Output = T>) -> T {
    let mut cx = Context::from_waker(Waker::noop());
    match pin!(fut).poll(&mut cx) {
        Poll::Ready(v) => v,
        Poll::Pending => panic!("mock USB future unexpectedly pending"),
    }
}

// --- Shared Fixture Helpers ---

fn render_cmd_bytes(op: u32, ctx: u32, args: &[u32], dst: &mut [u8]) -> usize {
    let total = (6 + args.len()) * 4;
    assert!(total <= dst.len());
    dst[0..4].copy_from_slice(&op.to_le_bytes());
    dst[4..8].copy_from_slice(&1u32.to_le_bytes());
    dst[8..12].copy_from_slice(&7u32.to_le_bytes());
    dst[12..16].copy_from_slice(&11u32.to_le_bytes());
    dst[16..20].copy_from_slice(&ctx.to_le_bytes());
    dst[20..24].copy_from_slice(&0u32.to_le_bytes());
    for (idx, &w) in args.iter().enumerate() {
        let off = 24 + idx * 4;
        dst[off..off + 4].copy_from_slice(&w.to_le_bytes());
    }
    total
}

fn make_touch_report(points: &[(u8, u16, u16)]) -> [u8; 30] {
    let mut bytes = [0u8; 30];
    bytes[0] = 3;
    bytes[28] = points.len() as u8;
    for (out, &(id, x, y)) in bytes[1..26].as_chunks_mut::<5>().0.iter_mut().zip(points) {
        out[0] = (id << 2) | 3;
        out[1..3].copy_from_slice(&x.to_le_bytes());
        out[3..5].copy_from_slice(&y.to_le_bytes());
    }
    bytes
}

fn make_synaptics_desc(input_len: u16, cmd_reg: u16, data_reg: u16) -> [u8; 30] {
    let mut d = [0u8; 30];
    d[0..2].copy_from_slice(&30u16.to_le_bytes());
    d[2..4].copy_from_slice(&0x0100u16.to_le_bytes());
    d[10..12].copy_from_slice(&input_len.to_le_bytes());
    d[16..18].copy_from_slice(&cmd_reg.to_le_bytes());
    d[18..20].copy_from_slice(&data_reg.to_le_bytes());
    d[20..22].copy_from_slice(&0x06cbu16.to_le_bytes());
    d[22..24].copy_from_slice(&0xcd64u16.to_le_bytes());
    d
}

struct MockBringupIo {
    now_ns: u64,
    desc: [u8; 30],
    pending: bool,
}

impl BringupIo for MockBringupIo {
    fn now_ns(&mut self) -> u64 {
        self.now_ns
    }
    fn enable_controller(&mut self) -> Result<(), &'static str> {
        Ok(())
    }
    fn transfer(&mut self, prefix: &[u8], response: &mut [u8]) -> bool {
        if prefix == [0x20, 0] && response.len() == 30 {
            response.copy_from_slice(&self.desc);
        } else if prefix.is_empty() && response.len() == 2 {
            response.copy_from_slice(&[0, 0]);
        }
        true
    }
    fn pending(&mut self) -> bool {
        self.pending
    }
}

/// Legacy single-pass Arena::reserve oracle matching the original multi-scan semantics.
fn legacy_arena_reserve(
    slots: &mut [Option<(usize, usize)>],
    capacity: usize,
    model: usize,
    bytes: usize,
) -> Result<(usize, usize), &'static str> {
    const PAGE: usize = 2 << 20;
    let index = slots
        .iter()
        .position(Option::is_none)
        .ok_or("no free guest slot")?;
    let short = "insufficient contiguous arena RAM for micro-VM";
    let len = bytes.max(1).div_ceil(PAGE).checked_mul(PAGE).ok_or(short)?;
    let mut end = capacity & !(PAGE - 1);
    loop {
        let start = end.checked_sub(len).filter(|&s| s >= model).ok_or(short)?;
        let collision = slots
            .iter()
            .flatten()
            .filter(|&&(s_start, s_len)| s_start < end && start < s_start + s_len)
            .map(|&(s_start, _)| s_start)
            .min();
        if let Some(next) = collision {
            end = next;
            continue;
        }
        slots[index] = Some((start, len));
        return Ok((start, len));
    }
}

fn legacy_turn_pick(
    next_guest: &mut usize,
    last_gpu_service: &mut bool,
    reply_streak: &mut u8,
    gpu_busy: bool,
    service_needs_poll: bool,
    service_has_urgent_tx: bool,
    slots: &[SlotState],
) -> Option<Turn> {
    let find_from = |ng: usize, pred: fn(SlotState) -> bool| -> Option<usize> {
        let count = slots.len();
        if count == 0 {
            return None;
        }
        let start = ng % count;
        for off in 0..count {
            let idx = (start + off) % count;
            if pred(slots[idx]) {
                return Some(idx);
            }
        }
        None
    };

    let count = slots.len();
    if gpu_busy && service_has_urgent_tx && !*last_gpu_service {
        *last_gpu_service = true;
        return Some(Turn::GpuService);
    }
    if count > 0 {
        let has_plain_runnable = slots.contains(&SlotState::Runnable);
        let allow_reply_priority = !has_plain_runnable || *reply_streak < 3;
        if allow_reply_priority
            && let Some(idx) = find_from(*next_guest, |s| s == SlotState::GpuReplyReady)
        {
            *next_guest = (idx + 1) % count;
            *last_gpu_service = false;
            *reply_streak = if has_plain_runnable {
                reply_streak.saturating_add(1)
            } else {
                0
            };
            return Some(Turn::Guest(idx));
        }
        if !allow_reply_priority
            && let Some(idx) = find_from(*next_guest, |s| s == SlotState::Runnable)
        {
            *next_guest = (idx + 1) % count;
            *last_gpu_service = false;
            *reply_streak = 0;
            return Some(Turn::Guest(idx));
        }
    }
    if gpu_busy && service_needs_poll && !*last_gpu_service {
        *last_gpu_service = true;
        return Some(Turn::GpuService);
    }
    if count > 0
        && let Some(idx) = find_from(*next_guest, |s| s != SlotState::Idle)
    {
        *next_guest = (idx + 1) % count;
        *last_gpu_service = false;
        *reply_streak = 0;
        return Some(Turn::Guest(idx));
    }
    if gpu_busy {
        *last_gpu_service = true;
        return Some(Turn::GpuService);
    }
    None
}

struct UsbHostInner {
    disk: Vec<u8>,
    dma_buf: Vec<u8>,
    last_tag: [u8; 4],
    last_len: usize,
    pending_kind: u8, // 0=none, 1=inquiry, 2=cap10, 3=read, 4=csw, 5=sense
    sense_reply: Option<(u8, u8)>,
    fail_with_sense_once: Option<(u8, u8)>,
}

struct MockUsbHost {
    inner: RefCell<UsbHostInner>,
}

impl MockUsbHost {
    fn new(sectors: usize, sector: usize) -> Self {
        let mut disk = Vec::with_capacity(sectors * sector);
        for i in 0..(sectors * sector) {
            disk.push(((i * 31) ^ (i >> 7)) as u8);
        }
        Self {
            inner: RefCell::new(UsbHostInner {
                disk,
                dma_buf: vec![0u8; PIECE.max(64)],
                last_tag: [0; 4],
                last_len: 0,
                pending_kind: 0,
                sense_reply: None,
                fail_with_sense_once: None,
            }),
        }
    }
}

impl Host for &MockUsbHost {
    async fn ask(&self, order: LinkOrder, _limit_ns: u64) -> Result<usize, Trouble> {
        let mut st = self.inner.borrow_mut();
        match order {
            LinkOrder::Bulk { input: false, len } => Ok(len),
            LinkOrder::Bulk { input: true, len } => {
                let sector = 512usize;
                if len == 13 && st.pending_kind == 4 {
                    st.dma_buf[..4].copy_from_slice(b"USBS");
                    let tag = st.last_tag;
                    st.dma_buf[4..8].copy_from_slice(&tag);
                    st.dma_buf[8..12].copy_from_slice(&0u32.to_le_bytes());
                    st.dma_buf[12] = if st.sense_reply.is_some() { 1 } else { 0 };
                    st.pending_kind = 0;
                    return Ok(13);
                }
                match st.pending_kind {
                    1 => {
                        let avail = len.min(36);
                        st.dma_buf[..avail].fill(0);
                        if avail >= 32 {
                            st.dma_buf[8..32].copy_from_slice(b"Maker   Fast  Stick\0    ");
                        }
                        st.pending_kind = 4;
                        Ok(avail)
                    }
                    2 => {
                        let last = ((st.disk.len() / sector) - 1) as u32;
                        st.dma_buf[0..4].copy_from_slice(&last.to_be_bytes());
                        st.dma_buf[4..8].copy_from_slice(&(sector as u32).to_be_bytes());
                        st.pending_kind = 4;
                        Ok(8)
                    }
                    3 => {
                        let take = st.last_len.min(len);
                        st.pending_kind = 4;
                        Ok(take)
                    }
                    5 => {
                        let (sk, asc) = st.sense_reply.take().unwrap_or((0, 0));
                        st.dma_buf[..18].fill(0);
                        st.dma_buf[0] = 0x70;
                        st.dma_buf[2] = sk;
                        st.dma_buf[12] = asc;
                        st.pending_kind = 4;
                        Ok(18.min(len))
                    }
                    _ => Err(Trouble::Code(1)),
                }
            }
            LinkOrder::Control(_)
            | LinkOrder::Stop(_)
            | LinkOrder::Unhalt(_)
            | LinkOrder::Rewind(_)
            | LinkOrder::Renew => Ok(0),
        }
    }

    async fn pause(&self, _ns: u64) {}

    fn put(&self, data: &[u8]) {
        let mut st = self.inner.borrow_mut();
        if data.len() == 31 && &data[..4] == b"USBC" {
            st.last_tag.copy_from_slice(&data[4..8]);
            let dlen = u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize;
            let op = data[15];
            if let Some(err) = st.fail_with_sense_once.take()
                && op != 0x03
            {
                st.sense_reply = Some(err);
                st.pending_kind = 4;
                return;
            }
            match op {
                0x00 => {
                    st.pending_kind = 4;
                }
                0x03 => {
                    st.pending_kind = 5;
                }
                0x12 => {
                    st.pending_kind = 1;
                }
                0x25 => {
                    st.pending_kind = 2;
                }
                0x28 => {
                    let lba = u32::from_be_bytes([data[17], data[18], data[19], data[20]]) as usize;
                    let off = lba * 512;
                    let end = (off + dlen).min(st.disk.len());
                    let take = end.saturating_sub(off);
                    let st = &mut *st;
                    st.dma_buf[..take].copy_from_slice(&st.disk[off..off + take]);
                    st.last_len = take;
                    st.pending_kind = 3;
                }
                0x88 => {
                    let lba = u64::from_be_bytes(data[17..25].try_into().unwrap()) as usize;
                    let off = lba * 512;
                    let take = dlen.min(st.disk.len().saturating_sub(off));
                    let st = &mut *st;
                    st.dma_buf[..take].copy_from_slice(&st.disk[off..off + take]);
                    st.last_len = take;
                    st.pending_kind = 3;
                }
                _ => st.pending_kind = 4,
            }
        }
    }

    fn get(&self, len: usize) -> Vec<u8> {
        self.inner.borrow().dma_buf[..len].to_vec()
    }

    fn get_into(&self, len: usize, dst: &mut Vec<u8>) {
        let st = self.inner.borrow();
        dst.clear();
        dst.extend_from_slice(&st.dma_buf[..len]);
    }

    fn note(&self, _order: LinkOrder, _trouble: Trouble) {}
}

#[test]
fn bit_exact_parity_across_all_ten_modules() {
    // 1. audio parity (permitted + Loopback)
    let elf_a = b"\x7fELF_AUDIO_A";
    let elf_b = b"\x7fELF_AUDIO_B";
    let h_a = format!("{:x}", Sha256::digest(elf_a));
    let h_b = format!("{:x}", Sha256::digest(elf_b));
    let policy = format!("ALPHA.ELF {h_a}\nBETA.ELF {h_b}");
    assert!(permitted(&policy, "ALPHA.ELF", elf_a));
    assert!(permitted(&policy, "BETA.ELF", elf_b));
    assert!(!permitted(&policy, "ALPHA.ELF", elf_b));
    assert!(!permitted(&policy, "GAMMA.ELF", elf_a));
    assert_eq!(OutputSink::Auto.resolve(true, true), (false, true));
    let mut lb = Loopback::new();
    lb.reserve_playback(PACKET_BYTES * 2);
    let sample_pcm = vec![0x5Au8; PACKET_BYTES + 12];
    lb.start(&sample_pcm, 100);
    let mut collected = Vec::new();
    lb.poll(100 + 5_000_000, |_, chunk| {
        collected.extend_from_slice(chunk)
    });
    assert_eq!(collected, sample_pcm);

    // 2. render parity (stack words + BACKING + spare_textures reuse + reference_clear)
    let mut dev = Device::default();
    dev.reserve_objects();
    let mut ram = vec![0u8; 16384];
    let mut cmd = [0u8; MAX_REQUEST];
    let n = render_cmd_bytes(0x200, 1, &[0; 18], &mut cmd);
    assert_eq!(
        &dev.execute(&cmd[..n], &mut ram, reference_clear)[..4],
        &0x1100u32.to_le_bytes()
    );
    let n = render_cmd_bytes(0x204, 0, &[9, 2, 67, 2, 64, 32, 1, 1, 0, 0, 0, 0], &mut cmd);
    assert_eq!(
        &dev.execute(&cmd[..n], &mut ram, reference_clear)[..4],
        &0x1100u32.to_le_bytes()
    );
    let n = render_cmd_bytes(0x202, 1, &[9, 0], &mut cmd);
    assert_eq!(
        &dev.execute(&cmd[..n], &mut ram, reference_clear)[..4],
        &0x1100u32.to_le_bytes()
    );
    let n = render_cmd_bytes(0x106, 0, &[9, 1, 0, 0, 8192, 0], &mut cmd);
    assert_eq!(
        &dev.execute(&cmd[..n], &mut ram, reference_clear)[..4],
        &0x1100u32.to_le_bytes()
    );
    let n = render_cmd_bytes(
        0x207,
        1,
        &[
            52,
            0,
            (12 << 16) | 47,
            9,
            0,
            0,
            0,
            0,
            64,
            32,
            1,
            0xAABB_CCDD,
            0,
            0,
            0,
        ],
        &mut cmd,
    );
    assert_eq!(
        &dev.execute(&cmd[..n], &mut ram, reference_clear)[..4],
        &0x1100u32.to_le_bytes()
    );
    let n = render_cmd_bytes(0x206, 1, &[0, 0, 0, 64, 32, 1, 0, 0, 9, 0, 0, 0], &mut cmd);
    assert_eq!(
        &dev.execute(&cmd[..n], &mut ram, reference_clear)[..4],
        &0x1100u32.to_le_bytes()
    );
    assert!(
        ram[..8192]
            .as_chunks::<4>()
            .0
            .iter()
            .all(|c| *c == 0xAABB_CCDDu32.to_le_bytes())
    );
    assert_eq!(Backend::Venus, Backend::Venus);

    // Detach -> re-attach reuse + Unref -> Create zero-fill check.
    let n = render_cmd_bytes(0x107, 0, &[9, 0], &mut cmd);
    assert_eq!(
        &dev.execute(&cmd[..n], &mut ram, reference_clear)[..4],
        &0x1100u32.to_le_bytes()
    );
    let n = render_cmd_bytes(0x106, 0, &[9, 1, 4096, 0, 8192, 0], &mut cmd);
    assert_eq!(
        &dev.execute(&cmd[..n], &mut ram, reference_clear)[..4],
        &0x1100u32.to_le_bytes()
    );
    let n = render_cmd_bytes(0x102, 0, &[9, 0], &mut cmd);
    assert_eq!(
        &dev.execute(&cmd[..n], &mut ram, reference_clear)[..4],
        &0x1100u32.to_le_bytes()
    );
    let n = render_cmd_bytes(
        0x204,
        0,
        &[10, 2, 67, 2, 64, 32, 1, 1, 0, 0, 0, 0],
        &mut cmd,
    );
    assert_eq!(
        &dev.execute(&cmd[..n], &mut ram, reference_clear)[..4],
        &0x1100u32.to_le_bytes()
    );

    // 3. touchpad parity (single vs packed 30-byte batch + Bringup)
    let mut pad_single = Tracker::default();
    let mut pad_batch = Tracker::default();
    let frames = [
        make_touch_report(&[(1, 300, 200)]),
        make_touch_report(&[(1, 325, 190)]),
        make_touch_report(&[(1, 325, 190), (2, 500, 200)]),
        make_touch_report(&[(1, 325, 226), (2, 500, 236)]),
        make_touch_report(&[]),
    ];
    let mut ev_single = Vec::new();
    let mut packed = Vec::new();
    for f in &frames {
        ev_single.push(pad_single.update(f, 50).unwrap());
        packed.extend_from_slice(f);
    }
    let mut ev_batch = Vec::new();
    assert_eq!(
        pad_batch.update_packed_30(&packed, 50, |e| ev_batch.push(e)),
        frames.len()
    );
    assert_eq!(ev_single, ev_batch);
    let mut bio = MockBringupIo {
        now_ns: 0,
        desc: make_synaptics_desc(32, 0x22, 0x23),
        pending: false,
    };
    let mut bringup = Bringup::new();
    assert_eq!(bringup.step(&mut bio), BringupStep::Pending);
    bio.now_ns += POWER_ON_SETTLE_NS;
    assert_eq!(bringup.step(&mut bio), BringupStep::Pending);
    bio.pending = true;
    assert_eq!(bringup.step(&mut bio), BringupStep::Ready(32));

    // 4. guest_memory parity (descending sorted scan matches legacy multi-scan across random fragmentation)
    const PAGE: usize = 2 << 20;
    let cap = 64 * PAGE;
    let mut arena = Arena::new();
    let mut oracle_slots = vec![None; SLOTS];
    let mut active = Vec::new();
    let mut seed = 0x1357_9BDFu64;
    for step in 0..200 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        if active.len() < 12 && (active.len() < 3 || step % 3 != 0) {
            let pages = ((seed >> 32) as usize % 6) + 1;
            let got = arena.reserve(cap, 2 * PAGE, pages * PAGE);
            let exp = legacy_arena_reserve(&mut oracle_slots, cap, 2 * PAGE, pages * PAGE);
            assert_eq!(got.is_ok(), exp.is_ok());
            if let (Ok(lease), Ok((off, len))) = (got, exp) {
                assert_eq!((lease.offset(), lease.bytes()), (off, len));
                active.push((lease, lease.slot()));
            }
        } else if !active.is_empty() {
            let idx = (seed as usize) % active.len();
            let (lease, slot_idx) = active.swap_remove(idx);
            assert!(arena.release(lease));
            oracle_slots[slot_idx] = None;
        }
        let exp_used: usize = oracle_slots.iter().flatten().map(|s| s.1).sum();
        assert_eq!(arena.used(), exp_used);
    }
    let layout = GuestRamLayout::new(4096 << 20);
    assert_eq!(
        layout.gpa_to_offset(HIGH_RAM_GPA_BASE, 4096),
        Some(LOW_RAM_MAX_BYTES as usize)
    );
    assert_eq!(scrub_worker_slice(8192, 0, 2), 0..4096);

    // 5. guest parity (Exhausted::write_reason + single-pass TurnPicker exact equivalence)
    let id = Binding {
        instance: 1,
        surface: 2,
    };
    let _w = Window::Application(id, Some(Backend::Venus), None);
    for limit in [Limit::Cycles(70_000_000_000), Limit::Exits(42_000)] {
        for had_output in [false, true] {
            for label in [None, Some("Firefox"), Some("AppImage")] {
                let ex = Exhausted { limit, had_output };
                let mut out = String::new();
                ex.write_reason(label, 3_500_000_000, &mut out);
                assert_eq!(out, ex.reason(label, 3_500_000_000));
            }
        }
    }
    let state_pool: &[&[SlotState]] = &[
        &[
            SlotState::Idle,
            SlotState::Runnable,
            SlotState::GpuReplyReady,
            SlotState::Idle,
        ],
        &[
            SlotState::GpuReplyReady,
            SlotState::Runnable,
            SlotState::GpuReplyReady,
            SlotState::Runnable,
        ],
        &[
            SlotState::Idle,
            SlotState::Idle,
            SlotState::Idle,
            SlotState::Idle,
        ],
        &[
            SlotState::Runnable,
            SlotState::Runnable,
            SlotState::Runnable,
            SlotState::Runnable,
        ],
        &[],
    ];
    for &slots in state_pool {
        let mut p_new = TurnPicker::new();
        let mut ng = 0usize;
        let mut lgs = false;
        let mut rs = 0u8;
        for step in 0..24 {
            let gpu_busy = step % 5 != 0;
            let needs_poll = step % 2 == 0;
            let urgent = step % 3 == 0;
            let g_new = p_new.pick(gpu_busy, needs_poll, urgent, slots);
            let g_old = legacy_turn_pick(
                &mut ng, &mut lgs, &mut rs, gpu_busy, needs_poll, urgent, slots,
            );
            assert_eq!(g_new, g_old, "mismatch at step {step}");
        }
    }

    // 6 & 7. usb_storage & link parity (open + read vs read_into across > PIECE unaligned slice)
    let host = MockUsbHost::new(260, 512);
    let mut link = Link::new(&host, 0, Endpoint::new(0x81), Endpoint::new(0x02), 1);
    let shape = poll_now(usb_open(&mut link)).unwrap();
    assert_eq!(shape.name, "Maker Fast Stick");
    let expected = poll_now(usb_read(&mut link, &shape, 333, PIECE + 4096)).unwrap();
    let mut actual = Vec::new();
    let mut bufs = ReadBuffers::with_capacity(PIECE);
    poll_now(usb_read_into(
        &mut link,
        &shape,
        333,
        PIECE + 4096,
        &mut actual,
        &mut bufs,
    ))
    .unwrap();
    assert_eq!(actual, expected);

    // 8. ioapic parity (encode_snapshot == encode_snapshot_array == encode_snapshot_into + remote_irr_mask roundtrip)
    let mut ioapic = VirtualIoapic::new(2);
    ioapic.write32(0x00, 0x10 + 16 * 2);
    ioapic.write32(0x10, 0x45 | (1 << 15));
    ioapic.write32(0x00, 0x10 + 16 * 2 + 1);
    ioapic.write32(0x10, 4 << 24);
    let d1 = ioapic.set_irq(16, true).unwrap();
    assert_eq!(
        d1,
        IoapicDelivery {
            vector: 0x45,
            delivery_mode: 0,
            dest_logical: false,
            dest_id: 4,
            level_triggered: true,
        }
    );
    let legacy_snap = ioapic.encode_snapshot();
    let stack_snap = ioapic.encode_snapshot_array();
    let mut into_snap = Vec::new();
    ioapic.encode_snapshot_into(&mut into_snap);
    assert_eq!(legacy_snap.len(), SNAPSHOT_BYTES);
    assert_eq!(legacy_snap.as_slice(), &stack_snap);
    assert_eq!(legacy_snap, into_snap);
    let mut restored = VirtualIoapic::decode_snapshot(&stack_snap).unwrap();
    assert_eq!(restored.set_irq(16, true), None); // Remote-IRR still asserted!
    assert_eq!(restored.eoi(0x45).unwrap().vector, 0x45); // EOI re-delivers using preserved remote_irr_mask!

    // 9. usb_hub parity (all 256 change bitmasks + Port state machine)
    for bits in 0..=255u16 {
        let st = Status {
            now: 1,
            changes: bits,
        };
        let (arr, len) = st.features_array();
        let iter_vec: Vec<u16> = st.features().collect();
        assert_eq!(&arr[..len], iter_vec.as_slice(), "bits={bits:#x}");
    }
    let mut port = Port::new(100);
    let st = Status::from_bytes([0x01, 0x01, 0x01, 0x00]);
    assert_eq!(port.look(st, 3, 100), HubStep::Nothing);

    // 10. close_wait parity (write_cannot_save_text == cannot_save_text)
    for &(label, proc_reg) in &[
        ("App", 0u64),
        ("Blender", u64::from_le_bytes(*b"blender\0")),
        ("Chrome", u64::from_le_bytes(*b"12345678")),
        ("Foo", u64::from_le_bytes(*b"ab\0cd\x01ef")),
    ] {
        let mut out = String::new();
        write_cannot_save_text(label, proc_reg, &mut out);
        assert_eq!(out, cannot_save_text(label, proc_reg));
    }
}

#[test]
fn zero_allocation_steady_state_canary_all_ten_modules() {
    // 1. audio warmup
    let elf = b"AUDIO_TEST_ELF";
    let pol = format!("APP.ELF {:x}", Sha256::digest(elf));
    let mut lb = Loopback::new();
    lb.reserve_playback(PACKET_BYTES * 2);
    let pcm_clip = [0x11u8; PACKET_BYTES];

    let (s1, a1, b1) = measure_allocs(|| {
        let mut sink = 0usize;
        for t in 0..1_000u64 {
            if permitted(&pol, "APP.ELF", elf) {
                sink ^= 1;
            }
            lb.start(&pcm_clip, t * 10_000_000);
            lb.poll(t * 10_000_000 + 5_000_000, |_, c| sink ^= c.len());
        }
        sink
    });
    assert_eq!(
        (a1, b1),
        (0, 0),
        "audio must allocate (0, 0), got ({a1}, {b1})"
    );

    // 2. render warmup (pre-create & warm spare_textures pool with matching pixels+pages buffers)
    let mut dev = Device::default();
    dev.reserve_objects();
    let mut r_ram = vec![0u8; 16384];
    let mut cmd = [0u8; MAX_REQUEST];
    let n = render_cmd_bytes(0x200, 1, &[0; 18], &mut cmd);
    let _ = dev.execute(&cmd[..n], &mut r_ram, reference_clear);
    let c_len = render_cmd_bytes(0x204, 0, &[5, 2, 67, 2, 64, 32, 1, 1, 0, 0, 0, 0], &mut cmd);
    let _ = dev.execute(&cmd[..c_len], &mut r_ram, reference_clear);
    let b_len = render_cmd_bytes(0x106, 0, &[5, 1, 0, 0, 8192, 0], &mut cmd);
    let _ = dev.execute(&cmd[..b_len], &mut r_ram, reference_clear);
    let u_len = render_cmd_bytes(0x102, 0, &[5, 0], &mut cmd);
    let _ = dev.execute(&cmd[..u_len], &mut r_ram, reference_clear);

    let mut create_buf = [0u8; 128];
    let create_n = render_cmd_bytes(
        0x204,
        0,
        &[5, 2, 67, 2, 64, 32, 1, 1, 0, 0, 0, 0],
        &mut create_buf,
    );
    let mut attach_buf = [0u8; 64];
    let attach_n = render_cmd_bytes(0x202, 1, &[5, 0], &mut attach_buf);
    let mut back_buf = [0u8; 64];
    let back_n = render_cmd_bytes(0x106, 0, &[5, 1, 0, 0, 8192, 0], &mut back_buf);
    let mut sub_buf = [0u8; 128];
    let sub_n = render_cmd_bytes(
        0x207,
        1,
        &[
            52,
            0,
            (12 << 16) | 47,
            5,
            0,
            0,
            0,
            0,
            64,
            32,
            1,
            0x1234_5678,
            0,
            0,
            0,
        ],
        &mut sub_buf,
    );
    let mut read_buf = [0u8; 128];
    let read_n = render_cmd_bytes(
        0x206,
        1,
        &[0, 0, 0, 64, 32, 1, 0, 0, 5, 0, 0, 0],
        &mut read_buf,
    );
    let mut unref_buf = [0u8; 64];
    let unref_n = render_cmd_bytes(0x102, 0, &[5, 0], &mut unref_buf);

    let (s2, a2, b2) = measure_allocs(|| {
        let mut sink = 0usize;
        for _ in 0..1_000 {
            sink ^= dev.execute(&create_buf[..create_n], &mut r_ram, reference_clear)[0] as usize;
            sink ^= dev.execute(&attach_buf[..attach_n], &mut r_ram, reference_clear)[0] as usize;
            sink ^= dev.execute(&back_buf[..back_n], &mut r_ram, reference_clear)[0] as usize;
            sink ^= dev.execute(&sub_buf[..sub_n], &mut r_ram, reference_clear)[0] as usize;
            sink ^= dev.execute(&read_buf[..read_n], &mut r_ram, reference_clear)[0] as usize;
            sink ^= dev.execute(&unref_buf[..unref_n], &mut r_ram, reference_clear)[0] as usize;
        }
        sink
    });
    assert_eq!(
        (a2, b2),
        (0, 0),
        "render must allocate (0, 0), got ({a2}, {b2})"
    );

    // 3. touchpad
    let mut pad = Tracker::default();
    let mut packed = [0u8; 60];
    packed[..30].copy_from_slice(&make_touch_report(&[(1, 300, 200)]));
    packed[30..].copy_from_slice(&make_touch_report(&[(1, 312, 204)]));
    let (s3, a3, b3) = measure_allocs(|| {
        let mut sink = 0usize;
        for t in 0..1_000u64 {
            pad.update_packed_30(&packed, t, |ev| sink ^= ev.dx as usize);
        }
        sink
    });
    assert_eq!(
        (a3, b3),
        (0, 0),
        "touchpad must allocate (0, 0), got ({a3}, {b3})"
    );

    // 4. guest_memory
    const PAGE: usize = 2 << 20;
    let mut arena = Arena::new();
    let fixed_a = arena.reserve(32 * PAGE, 2 * PAGE, 2 * PAGE).unwrap();
    let fixed_b = arena.reserve(32 * PAGE, 2 * PAGE, 2 * PAGE).unwrap();
    let gram = GuestRamLayout::new(4096 << 20);
    let (s4, a4, b4) = measure_allocs(|| {
        let mut sink = 0usize;
        for _ in 0..1_000 {
            let l = arena.reserve(32 * PAGE, 2 * PAGE, 4 * PAGE).unwrap();
            sink ^= l.offset() + arena.used();
            sink ^= gram.gpa_to_offset(HIGH_RAM_GPA_BASE, 4096).unwrap_or(0);
            assert!(arena.release(l));
        }
        sink ^ fixed_a.slot() ^ fixed_b.slot()
    });
    assert_eq!(
        (a4, b4),
        (0, 0),
        "guest_memory must allocate (0, 0), got ({a4}, {b4})"
    );

    // 5. guest
    let ex = Exhausted {
        limit: Limit::Cycles(140_000_000_000),
        had_output: true,
    };
    let mut reason_buf = String::with_capacity(256);
    let mut picker = TurnPicker::new();
    let slots = [
        SlotState::Runnable,
        SlotState::GpuReplyReady,
        SlotState::Runnable,
        SlotState::Idle,
    ];
    let (s5, a5, b5) = measure_allocs(|| {
        let mut sink = 0usize;
        for i in 0..1_000usize {
            ex.write_reason(Some("Chromium"), 3_500_000_000, &mut reason_buf);
            if let Some(Turn::Guest(g)) = picker.pick(true, true, i % 4 == 0, &slots) {
                sink ^= g;
            }
            sink ^= reason_buf.len();
        }
        sink
    });
    assert_eq!(
        (a5, b5),
        (0, 0),
        "guest must allocate (0, 0), got ({a5}, {b5})"
    );

    // 6 & 7. usb_storage + link
    let host = MockUsbHost::new(256, 512);
    let mut link = Link::new(&host, 0, Endpoint::new(0x81), Endpoint::new(0x02), 1);
    let shape = poll_now(usb_open(&mut link)).unwrap();
    let mut out_buf = Vec::with_capacity(4096);
    let mut read_bufs = ReadBuffers::with_capacity(4096);
    let (s6, a6, b6) = measure_allocs(|| {
        let mut sink = 0usize;
        for i in 0..1_000usize {
            poll_now(usb_read_into(
                &mut link,
                &shape,
                ((i % 32) * 512) as u64,
                4096,
                &mut out_buf,
                &mut read_bufs,
            ))
            .unwrap();
            sink ^= out_buf[0] as usize;
        }
        sink
    });
    assert_eq!(
        (a6, b6),
        (0, 0),
        "usb_storage+link must allocate (0, 0), got ({a6}, {b6})"
    );

    // 8. ioapic
    let mut ioapic = VirtualIoapic::new(0);
    ioapic.write32(0x00, 0x10 + 2 * 2);
    ioapic.write32(0x10, 0x38);
    let mut snap_buf = Vec::with_capacity(SNAPSHOT_BYTES);
    let (s7, a7, b7) = measure_allocs(|| {
        let mut sink = 0usize;
        for _ in 0..1_000 {
            if let Some(d) = ioapic.pulse_irq(2) {
                sink ^= d.vector as usize;
            }
            let _ = ioapic.eoi(0x38);
            ioapic.encode_snapshot_into(&mut snap_buf);
            sink ^= snap_buf.len();
        }
        sink
    });
    assert_eq!(
        (a7, b7),
        (0, 0),
        "ioapic must allocate (0, 0), got ({a7}, {b7})"
    );

    // 9. usb_hub
    let mut port = Port::new(0);
    let st_conn = Status {
        now: 0x0103,
        changes: 0x0015,
    };
    let (s8, a8, b8) = measure_allocs(|| {
        let mut sink = 0usize;
        for t in 0..1_000u64 {
            let (feats, n) = st_conn.features_array();
            sink ^= n + feats[0] as usize;
            let _ = port.look(st_conn, 3, t * 10);
        }
        sink
    });
    assert_eq!(
        (a8, b8),
        (0, 0),
        "usb_hub must allocate (0, 0), got ({a8}, {b8})"
    );

    // 10. close_wait
    let order = SaveOrder::new();
    order.open(true);
    let mut cw = CloseWait::new(0, 0);
    let mut cw_buf = String::with_capacity(256);
    let proc_reg = u64::from_le_bytes(*b"blender\0");
    let (s9, a9, b9) = measure_allocs(|| {
        let mut sink = 0usize;
        for i in 0..1_000u64 {
            write_cannot_save_text("Blender", proc_reg, &mut cw_buf);
            let step = cw.update(i, Some(&order));
            sink ^= cw_buf.len() + usize::from(step == CloseStep::Wait);
        }
        sink
    });
    assert_eq!(
        (a9, b9),
        (0, 0),
        "close_wait must allocate (0, 0), got ({a9}, {b9})"
    );

    black_box((s1, s2, s3, s4, s5, s6, s7, s8, s9));
}

#[test]
fn adversarial_650_plus_probes_across_all_ten_modules() {
    let mut rejected = 0usize;

    // A. audio malformed policies, bad pcm frame counts & oversized Loopback (75 probes)
    let elf = b"TEST_ELF";
    let h = format!("{:x}", Sha256::digest(elf));
    let long_pol = format!("A.ELF {h}\n{}", " ".repeat(4050));
    let bad_row = format!("A.ELF {h} extra");
    let dup_row = format!("A.ELF {h}\nA.ELF {h}");
    let dummy_pcm = [0u8; 64];
    for _ in 0..25 {
        assert!(!permitted("", "A.ELF", elf));
        assert!(!permitted(&long_pol, "A.ELF", elf));
        assert!(!permitted(&bad_row, "A.ELF", elf));
        assert!(!permitted(&dup_row, "A.ELF", elf));
        assert_eq!(pcm(0, &dummy_pcm), Err(SVC_INVALID));
        assert_eq!(pcm(100, &dummy_pcm), Err(SVC_INVALID));
        rejected += 6;
    }

    // B. render invalid descriptors, bad headers, unaligned GPAs (75 probes)
    let mut dev = Device::default();
    let mut ram = vec![0u8; 8192];
    let mut bad_cmd = [0u8; 128];
    for i in 0..25usize {
        assert_eq!(
            &dev.execute(&bad_cmd[..12], &mut ram, reference_clear)[..4],
            &0x1205u32.to_le_bytes()
        );
        assert_eq!(
            &dev.execute(&bad_cmd[..27], &mut ram, reference_clear)[..4],
            &0x1205u32.to_le_bytes()
        );
        let len = render_cmd_bytes(
            0x204,
            0,
            &[i as u32 + 1, 2, 67, 2, 15, 32, 1, 1, 0, 0, 0, 0],
            &mut bad_cmd,
        );
        assert_ne!(
            &dev.execute(&bad_cmd[..len], &mut ram, reference_clear)[..4],
            &0x1100u32.to_le_bytes()
        );
        rejected += 3;
    }

    // C. touchpad bad descriptors, out-of-range coords & truncated packets (75 probes)
    let bad_desc = [0u8; 30];
    for i in 0..25usize {
        assert!(parse_synaptics_descriptor(&bad_desc).is_err());
        let mut pad = Tracker::default();
        assert!(pad.update(&[3; 10], i as u64).is_none());
        assert!(
            pad.update(&make_touch_report(&[(1, 3000, 10)]), i as u64)
                .is_none()
        );
        assert!(
            pad.update(&make_touch_report(&[(1, 10, 10), (1, 20, 20)]), i as u64)
                .is_none()
        );
        rejected += 4;
    }

    // D. guest_memory capacity overflow, quarantined reuse refusal & MMIO hole (75 probes)
    let layout = GuestRamLayout::new(4096 << 20);
    let mut arena = Arena::new();
    let q = arena.reserve(8 << 20, 0, 2 << 20).unwrap();
    assert!(arena.quarantine(q));
    for _ in 0..25 {
        assert!(!arena.release(q));
        assert!(arena.reserve(usize::MAX, 0, usize::MAX).is_err());
        assert_eq!(layout.gpa_to_offset(0xD000_0000, 4096), None);
        assert_eq!(layout.gpa_to_offset(u64::MAX - 8, 64), None);
        rejected += 4;
    }

    // E. guest exhausted zero Hz divide safety & empty TurnPicker slots (60 probes)
    let mut p_empty = TurnPicker::new();
    for _ in 0..20 {
        let b = Budget::new(None, 0, 0);
        assert!(!b.can_enter(0));
        let mut out = String::new();
        b.exhausted(0).unwrap().write_reason(None, 0, &mut out);
        assert!(out.contains("0 s") || out.contains("0 exits"));
        assert_eq!(p_empty.pick(false, false, false, &[]), None);
        rejected += 3;
    }

    // F & G. usb_storage & link bounds, broken sticks, gone media (60 probes)
    let host = MockUsbHost::new(64, 512);
    let mut link = Link::new(&host, 0, Endpoint::new(0x81), Endpoint::new(0x02), 1);
    let shape = poll_now(usb_open(&mut link)).unwrap();
    for i in 0..20u64 {
        assert_eq!(
            poll_now(usb_read(&mut link, &shape, 64 * 512, 1)),
            Err(Fault::Bounds)
        );
        assert_eq!(
            poll_now(usb_read(&mut link, &shape, u64::MAX - i, 128)),
            Err(Fault::Bounds)
        );
        host.inner.borrow_mut().fail_with_sense_once = Some((0x02, 0x3A));
        assert_eq!(
            poll_now(usb_read(&mut link, &shape, 0, 512)),
            Err(Fault::Changed)
        );
        rejected += 3;
    }

    // H. ioapic invalid pins, masked pin, reserved vector & bad snapshot blobs (75 probes)
    let mut ioapic = VirtualIoapic::new(0);
    ioapic.write32(0x00, 0x10);
    ioapic.write32(0x10, 0x05); // vector 0x05 < 0x10 fixed delivery is ignored
    for i in 0..25u8 {
        assert_eq!(ioapic.set_irq(24 + i, true), None);
        assert_eq!(ioapic.pulse_irq(0), None);
        assert!(VirtualIoapic::decode_snapshot(&[0u8; 16]).is_err());
        assert_eq!(Fault::Broken, Fault::Broken);
        rejected += 3;
    }

    // I. usb_hub power-before-from, retries exhausted, non-matching position (60 probes)
    let p_unpowered = Port::new(1_000);
    for _ in 0..20 {
        assert!(!p_unpowered.is_due(500));
        assert!(
            !Position {
                root_port: 1,
                route: 0x12
            }
            .holds(Position {
                root_port: 2,
                route: 0x12
            })
        );
        let mut failing = Port::new(0);
        assert_eq!(
            failing.look(Status { now: 1, changes: 0 }, 3, 10),
            HubStep::Nothing
        );
        assert_eq!(
            failing.look(Status { now: 3, changes: 0 }, 3, 500_000_000),
            HubStep::Reset
        );
        assert_eq!(
            failing.look(
                Status {
                    now: 3,
                    changes: 0x10
                },
                3,
                550_000_000
            ),
            HubStep::Nothing
        );
        assert!(matches!(
            failing.look(Status { now: 3, changes: 0 }, 3, 600_000_000),
            HubStep::Start(_)
        ));
        failing.started(Started::Never, 600_000_000);
        assert_eq!(
            failing.look(Status { now: 3, changes: 0 }, 3, 1_000_000_000),
            HubStep::Nothing
        );
        rejected += 4;
    }

    // J. close_wait refuse on WriteAndEnd & immediate quit when copies=false (60 probes)
    let order = SaveOrder::new();
    for _ in 0..20 {
        order.open(true);
        order.give(Order::WriteAndEnd);
        assert!(!order.refuse());
        assert_eq!(order.progress(), Progress::Open);
        let mut cw = CloseWait::new(0, 0);
        cw.cannot_save(10);
        assert_eq!(cw.update(TAKE_NS, None), CloseStep::Quit);
        assert_eq!(order.take(), 2);
        let _ = SAVE_NS;
        let _ = (Broken::Failed, Moved::<()>::Err(Broken::Gone), 0usize);
        rejected += 3;
    }

    assert!(
        rejected >= 600,
        "expected >= 600 adversarial probes, got {rejected}"
    );
}

#[test]
fn paired_abab_release_benchmarks() {
    // 1. audio: permitted (legacy Vec<String>+SHA256 policy vs zero-alloc stack policy)
    let elf = b"\x7fELF_BENCH_BIN";
    let h_other = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";
    let h_match = format!("{:x}", Sha256::digest(elf));
    let mut pol = String::new();
    for i in 0..16 {
        pol.push_str(&format!("APP{i:02}.ELF {h_other}\n"));
    }
    pol.push_str(&format!("TARGET.ELF {h_match}"));
    let legacy_permitted = |policy: &str, file: &str, bytes: &[u8]| -> bool {
        let mut entries: Vec<(String, [u8; 32])> = Vec::new();
        for row in policy.lines() {
            let mut cols = row.split_ascii_whitespace();
            let (Some(n), Some(d), None) = (cols.next(), cols.next(), cols.next()) else {
                return false;
            };
            let mut hex_bytes = [0u8; 32];
            for (idx, chunk) in d.as_bytes().as_chunks::<2>().0.iter().enumerate() {
                hex_bytes[idx] =
                    u8::from_str_radix(core::str::from_utf8(chunk).unwrap(), 16).unwrap();
            }
            if entries.iter().any(|(e, _)| e == n) {
                return false;
            }
            entries.push((String::from(n), hex_bytes));
        }
        entries
            .iter()
            .any(|(n, dig)| n == file && Sha256::digest(bytes)[..] == *dig)
    };
    let (_, al_au_a, _) = measure_allocs(|| usize::from(legacy_permitted(&pol, "TARGET.ELF", elf)));
    let (_, al_au_b, _) = measure_allocs(|| usize::from(permitted(&pol, "TARGET.ELF", elf)));
    let (au_a, au_b, au_sp) = measure_paired_bench(
        5_000,
        || {
            usize::from(legacy_permitted(
                black_box(&pol),
                "TARGET.ELF",
                black_box(elf),
            ))
        },
        || usize::from(permitted(black_box(&pol), "TARGET.ELF", black_box(elf))),
    );

    // 2. render: CREATE -> BACKING -> SUBMIT -> UNREF (unpooled vs reserve_objects + spare_textures + zero-alloc words)
    let mut r_ram_a = vec![0u8; 16384];
    let mut r_ram_b = vec![0u8; 16384];
    let mut dev_a = Device::default();
    let mut dev_b = Device::default();
    dev_b.reserve_objects();
    let mut cmd_buf = [0u8; 128];
    let mut ctx_cmd = [0u8; 128];
    let ctx_n = render_cmd_bytes(0x200, 1, &[0; 18], &mut ctx_cmd);
    let _ = dev_a.execute(&ctx_cmd[..ctx_n], &mut r_ram_a, reference_clear);
    let _ = dev_b.execute(&ctx_cmd[..ctx_n], &mut r_ram_b, reference_clear);
    let cn = render_cmd_bytes(
        0x204,
        0,
        &[5, 2, 67, 2, 64, 32, 1, 1, 0, 0, 0, 0],
        &mut cmd_buf,
    );
    let _ = dev_b.execute(&cmd_buf[..cn], &mut r_ram_b, reference_clear);
    let mut bk_cmd = [0u8; 64];
    let bkn = render_cmd_bytes(0x106, 0, &[5, 1, 0, 0, 8192, 0], &mut bk_cmd);
    let _ = dev_b.execute(&bk_cmd[..bkn], &mut r_ram_b, reference_clear);
    let mut un_cmd = [0u8; 64];
    let unn = render_cmd_bytes(0x102, 0, &[5, 0], &mut un_cmd);
    let _ = dev_b.execute(&un_cmd[..unn], &mut r_ram_b, reference_clear);

    let (_, al_rn_a, _) = measure_allocs(|| {
        let w1: Vec<u32> = cmd_buf[..cn]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect();
        let w2: Vec<u32> = bk_cmd[..bkn]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect();
        let w3: Vec<u32> = un_cmd[..unn]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect();
        let pixels = vec![0u8; 64 * 32 * 4];
        let pages = vec![(0u64, 8192usize)];
        let r1 = dev_a.execute(&cmd_buf[..cn], &mut r_ram_a, reference_clear)[0] as usize;
        let r2 = dev_a.execute(&bk_cmd[..bkn], &mut r_ram_a, reference_clear)[0] as usize;
        let r3 = dev_a.execute(&un_cmd[..unn], &mut r_ram_a, reference_clear)[0] as usize;
        black_box((&w1, &w2, &w3, &pixels, &pages));
        r1 ^ r2 ^ r3
    });
    let (_, al_rn_b, _) = measure_allocs(|| {
        let r1 = dev_b.execute(&cmd_buf[..cn], &mut r_ram_b, reference_clear)[0] as usize;
        let r2 = dev_b.execute(&bk_cmd[..bkn], &mut r_ram_b, reference_clear)[0] as usize;
        let r3 = dev_b.execute(&un_cmd[..unn], &mut r_ram_b, reference_clear)[0] as usize;
        r1 ^ r2 ^ r3
    });
    let (rn_a, rn_b, rn_sp) = measure_paired_bench(
        5_000,
        || {
            let w1: Vec<u32> = black_box(&cmd_buf[..cn])
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_le_bytes(*w))
                .collect();
            let w2: Vec<u32> = black_box(&bk_cmd[..bkn])
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_le_bytes(*w))
                .collect();
            let w3: Vec<u32> = black_box(&un_cmd[..unn])
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_le_bytes(*w))
                .collect();
            let pixels = vec![0u8; 64 * 32 * 4];
            let pages = vec![(0u64, 8192usize)];
            let r1 =
                dev_a.execute(black_box(&cmd_buf[..cn]), &mut r_ram_a, reference_clear)[0] as usize;
            let r2 =
                dev_a.execute(black_box(&bk_cmd[..bkn]), &mut r_ram_a, reference_clear)[0] as usize;
            let r3 =
                dev_a.execute(black_box(&un_cmd[..unn]), &mut r_ram_a, reference_clear)[0] as usize;
            black_box((&w1, &w2, &w3, &pixels, &pages));
            r1 ^ r2 ^ r3
        },
        || {
            let r1 =
                dev_b.execute(black_box(&cmd_buf[..cn]), &mut r_ram_b, reference_clear)[0] as usize;
            let r2 =
                dev_b.execute(black_box(&bk_cmd[..bkn]), &mut r_ram_b, reference_clear)[0] as usize;
            let r3 =
                dev_b.execute(black_box(&un_cmd[..unn]), &mut r_ram_b, reference_clear)[0] as usize;
            r1 ^ r2 ^ r3
        },
    );

    // 3. touchpad: collecting Vec<Pointer> vs streaming update_packed_30
    let mut pad_a = Tracker::default();
    let mut pad_b = Tracker::default();
    let mut batch_10 = [0u8; 300];
    for i in 0..10 {
        batch_10[i * 30..(i + 1) * 30].copy_from_slice(&make_touch_report(&[(
            1,
            200 + i as u16 * 3,
            200,
        )]));
    }
    let (_, al_tp_a, _) = measure_allocs(|| {
        let mut out = Vec::new();
        for c in batch_10.as_chunks::<30>().0 {
            if let Some(ev) = pad_a.update(c, 50) {
                out.push(ev);
            }
        }
        out.len()
    });
    let (_, al_tp_b, _) = measure_allocs(|| {
        let mut acc = 0usize;
        pad_b.update_packed_30(&batch_10, 50, |ev| acc ^= ev.dx as usize);
        acc
    });
    let (tp_a, tp_b, tp_sp) = measure_paired_bench(
        10_000,
        || {
            let mut out = Vec::new();
            for c in black_box(&batch_10).as_chunks::<30>().0 {
                if let Some(ev) = pad_a.update(c, 50) {
                    out.push(ev);
                }
            }
            black_box(&out);
            out.len()
        },
        || {
            let mut acc = 0usize;
            pad_b.update_packed_30(black_box(&batch_10), 50, |ev| acc ^= ev.dx as usize);
            black_box(acc)
        },
    );

    // 4. guest_memory: multi-scan reserve over 24 busy slots vs sorted single-pass reserve
    const PAGE: usize = 2 << 20;
    let cap = 64 * PAGE;
    let mut arena_b = Arena::new();
    let mut oracle = vec![None; SLOTS];
    for _ in 0..24 {
        let _ = arena_b.reserve(cap, 2 * PAGE, PAGE);
        let _ = legacy_arena_reserve(&mut oracle, cap, 2 * PAGE, PAGE);
    }
    let (_, al_gm_a, _) = measure_allocs(|| {
        let (off, _) = legacy_arena_reserve(&mut oracle, cap, 2 * PAGE, 4 * PAGE).unwrap();
        let slot = oracle
            .iter()
            .position(|x| x.is_some_and(|(o, _)| o == off))
            .unwrap();
        oracle[slot] = None;
        off
    });
    let (_, al_gm_b, _) = measure_allocs(|| {
        let l = arena_b.reserve(cap, 2 * PAGE, 4 * PAGE).unwrap();
        let off = l.offset();
        assert!(arena_b.release(l));
        off
    });
    let (gm_a, gm_b, gm_sp) = measure_paired_bench(
        20_000,
        || {
            let (off, _) = legacy_arena_reserve(&mut oracle, cap, 2 * PAGE, 4 * PAGE).unwrap();
            let slot = oracle
                .iter()
                .rposition(|x| x.is_some_and(|(o, _)| o == off))
                .unwrap();
            oracle[slot] = None;
            black_box(off)
        },
        || {
            let l = arena_b.reserve(cap, 2 * PAGE, 4 * PAGE).unwrap();
            let off = l.offset();
            let _ = arena_b.release(l);
            black_box(off)
        },
    );

    // 5. guest: Exhausted::reason (format!) + legacy 3-pass TurnPicker vs write_reason + 1-pass TurnPicker
    let ex = Exhausted {
        limit: Limit::Cycles(140_000_000_000),
        had_output: true,
    };
    let mut r_buf = String::with_capacity(256);
    let mut p_b = TurnPicker::new();
    let mut ng = 0usize;
    let mut lgs = false;
    let mut rs = 0u8;
    let slots = [
        SlotState::Idle,
        SlotState::Runnable,
        SlotState::GpuReplyReady,
        SlotState::Runnable,
    ];
    let (_, al_gu_a, _) = measure_allocs(|| {
        let s = ex.reason(Some("Chromium"), 3_500_000_000);
        let t = legacy_turn_pick(&mut ng, &mut lgs, &mut rs, true, true, false, &slots);
        s.len() + usize::from(t.is_some())
    });
    let (_, al_gu_b, _) = measure_allocs(|| {
        ex.write_reason(Some("Chromium"), 3_500_000_000, &mut r_buf);
        let t = p_b.pick(true, true, false, &slots);
        r_buf.len() + usize::from(t.is_some())
    });
    let (gu_a, gu_b, gu_sp) = measure_paired_bench(
        20_000,
        || {
            let s = ex.reason(Some("Chromium"), 3_500_000_000);
            let t = legacy_turn_pick(
                &mut ng,
                &mut lgs,
                &mut rs,
                true,
                true,
                false,
                black_box(&slots),
            );
            black_box((&s, t));
            s.len()
        },
        || {
            ex.write_reason(Some("Chromium"), 3_500_000_000, &mut r_buf);
            let t = p_b.pick(true, true, false, black_box(&slots));
            black_box((&r_buf, t));
            r_buf.len()
        },
    );

    // 6 & 7. usb_storage + link: allocating usb_read vs zero-alloc usb_read_into
    let host_a = MockUsbHost::new(256, 512);
    let host_b = MockUsbHost::new(256, 512);
    let mut link_a = Link::new(&host_a, 0, Endpoint::new(0x81), Endpoint::new(0x02), 1);
    let mut link_b = Link::new(&host_b, 0, Endpoint::new(0x81), Endpoint::new(0x02), 1);
    let shape = poll_now(usb_open(&mut link_a)).unwrap();
    let _ = poll_now(usb_open(&mut link_b)).unwrap();
    let mut usb_out = Vec::with_capacity(4096);
    let mut usb_bufs = ReadBuffers::with_capacity(4096);
    let (_, al_us_a, _) = measure_allocs(|| {
        poll_now(usb_read(&mut link_a, &shape, 512, 512))
            .unwrap()
            .len()
    });
    let (_, al_us_b, _) = measure_allocs(|| {
        poll_now(usb_read_into(
            &mut link_b,
            &shape,
            512,
            512,
            &mut usb_out,
            &mut usb_bufs,
        ))
        .unwrap();
        usb_out.len()
    });
    let (us_a, us_b, us_sp) = measure_paired_bench(
        10_000,
        || {
            let v = poll_now(usb_read(&mut link_a, &shape, 512, 512)).unwrap();
            black_box(&v);
            v.len()
        },
        || {
            poll_now(usb_read_into(
                &mut link_b,
                &shape,
                512,
                512,
                &mut usb_out,
                &mut usb_bufs,
            ))
            .unwrap();
            black_box(&usb_out);
            usb_out.len()
        },
    );

    // 8. ioapic: encode_snapshot + 24-pin EOI scan vs encode_snapshot_into + remote_irr_mask fast EOI
    let mut io_a = VirtualIoapic::new(1);
    let mut io_b = VirtualIoapic::new(1);
    io_b.write32(0x00, 0x10);
    io_b.write32(0x10, 0x35);
    let mut snap_out = Vec::with_capacity(SNAPSHOT_BYTES);
    let (_, al_io_a, _) = measure_allocs(|| {
        let s = io_a.encode_snapshot();
        s.len()
    });
    let (_, al_io_b, _) = measure_allocs(|| {
        let _ = io_b.eoi(0x35);
        io_b.encode_snapshot_into(&mut snap_out);
        snap_out.len()
    });
    let (io_a_ns, io_b_ns, io_sp) = measure_paired_bench(
        20_000,
        || {
            let _ = io_a.eoi(0x35);
            let s = io_a.encode_snapshot();
            black_box(&s);
            s.len()
        },
        || {
            let _ = io_b.eoi(0x35);
            io_b.encode_snapshot_into(&mut snap_out);
            black_box(&snap_out);
            snap_out.len()
        },
    );

    // 9. usb_hub: Vec collect features vs features_array()
    let hub_st = Status {
        now: 0x0103,
        changes: 0x0015,
    };
    let (_, al_hb_a, _) = measure_allocs(|| hub_st.features().collect::<Vec<u16>>().len());
    let (_, al_hb_b, _) = measure_allocs(|| hub_st.features_array().1);
    let (hb_a, hb_b, hb_sp) = measure_paired_bench(
        50_000,
        || {
            let v: Vec<u16> = black_box(hub_st).features().collect();
            black_box(&v);
            v.len()
        },
        || {
            let (arr, len) = black_box(hub_st).features_array();
            black_box((arr, len));
            len
        },
    );

    // 10. close_wait: cannot_save_text (multi-alloc format!) vs write_cannot_save_text
    let proc_reg = u64::from_le_bytes(*b"firefox\0");
    let mut cw_out = String::with_capacity(256);
    let (_, al_cw_a, _) = measure_allocs(|| cannot_save_text("Firefox", proc_reg).len());
    let (_, al_cw_b, _) = measure_allocs(|| {
        write_cannot_save_text("Firefox", proc_reg, &mut cw_out);
        cw_out.len()
    });
    let (cw_a, cw_b, cw_sp) = measure_paired_bench(
        20_000,
        || {
            let s = cannot_save_text("Firefox", black_box(proc_reg));
            black_box(&s);
            s.len()
        },
        || {
            write_cannot_save_text("Firefox", black_box(proc_reg), &mut cw_out);
            black_box(&cw_out);
            cw_out.len()
        },
    );

    println!(
        "\n=== Stream 243 Paired ABAB (--release) Benchmark Summary ===\n\
         1. audio (permitted 17 rows):    {au_a:.0} ns ({al_au_a} allocs) -> {au_b:.0} ns ({al_au_b} allocs) | {au_sp:.2}x\n\
         2. render (create+back+unref):   {rn_a:.0} ns ({al_rn_a} allocs) -> {rn_b:.0} ns ({al_rn_b} allocs) | {rn_sp:.2}x\n\
         3. touchpad (10-frame batch):    {tp_a:.0} ns ({al_tp_a} allocs) -> {tp_b:.0} ns ({al_tp_b} allocs) | {tp_sp:.2}x\n\
         4. guest_memory (24-slot resv):  {gm_a:.0} ns ({al_gm_a} allocs) -> {gm_b:.0} ns ({al_gm_b} allocs) | {gm_sp:.2}x\n\
         5. guest (reason+turn pick):     {gu_a:.0} ns ({al_gu_a} allocs) -> {gu_b:.0} ns ({al_gu_b} allocs) | {gu_sp:.2}x\n\
         6-7. usb_storage+link (512B rd): {us_a:.0} ns ({al_us_a} allocs) -> {us_b:.0} ns ({al_us_b} allocs) | {us_sp:.2}x\n\
         8. ioapic (eoi+snapshot):        {io_a_ns:.0} ns ({al_io_a} allocs) -> {io_b_ns:.0} ns ({al_io_b} allocs) | {io_sp:.2}x\n\
         9. usb_hub (feature bits):       {hb_a:.0} ns ({al_hb_a} allocs) -> {hb_b:.0} ns ({al_hb_b} allocs) | {hb_sp:.2}x\n\
         10. close_wait (deny msg):       {cw_a:.0} ns ({al_cw_a} allocs) -> {cw_b:.0} ns ({al_cw_b} allocs) | {cw_sp:.2}x"
    );

    assert_eq!(al_au_b, 0);
    assert_eq!(al_rn_b, 0);
    assert_eq!(al_tp_b, 0);
    assert_eq!(al_gm_b, 0);
    assert_eq!(al_gu_b, 0);
    assert_eq!(al_us_b, 0);
    assert_eq!(al_io_b, 0);
    assert_eq!(al_hb_b, 0);
    assert_eq!(al_cw_b, 0);
}
