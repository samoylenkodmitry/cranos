use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::vtx_snd_mp::{
    VIRTIO_DEVICE_ID_SND, VIRTIO_SND_PCM_FMT_S16, VIRTIO_SND_PCM_RATE_48000, VIRTIO_SND_R_PCM_INFO,
    VIRTIO_SND_R_PCM_PREPARE, VIRTIO_SND_R_PCM_RELEASE, VIRTIO_SND_R_PCM_SET_PARAMS,
    VIRTIO_SND_R_PCM_START, VIRTIO_SND_R_PCM_STOP, VIRTIO_SND_S_BAD_MSG, VIRTIO_SND_S_IO_ERR,
    VIRTIO_SND_S_NOT_SUPP, VIRTIO_SND_S_OK, VTX_MP_A_BANNER, VTX_MP_B_BANNER, VTX_MP_BASE_BANNER,
    VTX_MP_BASE_SENTINEL, VTX_MP_STATE_XOR_BASE, VTX_MP_TONE_A_AMP_L, VTX_MP_TONE_A_AMP_R,
    VTX_MP_TONE_A_HALF_PERIOD, VTX_MP_TONE_B_AMP_L, VTX_MP_TONE_B_AMP_R, VTX_MP_TONE_B_HALF_PERIOD,
    VTX_MP_VMCALL_CHECKPOINT, VTX_MP_VMCALL_DONE, VTX_MP_VMCALL_SND_TX, VTX_SND_CHANNELS,
    VTX_SND_GSI, VTX_SND_MMIO_GPA, VTX_SND_PROBE_BYTES, VTX_SND_PROBE_FRAMES,
    VTX_SND_QUEUE_CONTROL, VTX_SND_QUEUE_TX, VTX_SND_SNAPSHOT_MAGIC, VTX_SND_SNAPSHOT_VERSION,
    VtxMpSndProbeSummary, VtxParallelPlan, VtxPcmParams, VtxPcmState, VtxVirtioSnd,
    VtxVirtioSndSnapshot, VtxVirtioSndSnapshotError, build_vtx_mp_init_elf, build_vtx_mp_initramfs,
    expected_mixed_audio_metrics, expected_mp_tone_crcs, generate_tone_pcm,
    mix_two_virtio_snd_streams,
};
use cranos_runtime::vtx_virtio::{
    REG_CONFIG_BASE, REG_DEVICE_FEATURES, REG_DEVICE_FEATURES_SEL, REG_DEVICE_ID,
    REG_DRIVER_FEATURES, REG_DRIVER_FEATURES_SEL, REG_INTERRUPT_ACK, REG_INTERRUPT_STATUS,
    REG_MAGIC_VALUE, REG_QUEUE_DESC_LOW, REG_QUEUE_DEVICE_LOW, REG_QUEUE_DRIVER_LOW,
    REG_QUEUE_NOTIFY, REG_QUEUE_NUM, REG_QUEUE_NUM_MAX, REG_QUEUE_READY, REG_QUEUE_SEL, REG_STATUS,
    REG_VERSION, VIRTIO_F_VERSION_1, VIRTIO_MMIO_MAGIC, VIRTIO_MMIO_VERSION_MODERN,
    VIRTIO_STATUS_ACKNOWLEDGE, VIRTIO_STATUS_DRIVER, VIRTIO_STATUS_DRIVER_OK,
    VIRTIO_STATUS_FEATURES_OK, VIRTQ_DESC_F_INDIRECT, VIRTQ_DESC_F_NEXT, VIRTQ_DESC_F_WRITE,
};

struct CountingAlloc;

static TRACKING_ACTIVE: AtomicBool = AtomicBool::new(false);

thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING_ACTIVE.load(Ordering::Relaxed)
            && TRACK_THIS_THREAD.try_with(Cell::get).unwrap_or(false)
        {
            let _ = THREAD_ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

const RAM_BYTES: usize = 64 * 1024;
const CTRL_DESC_GPA: u64 = 0x1000;
const CTRL_AVAIL_GPA: u64 = 0x1400;
const CTRL_USED_GPA: u64 = 0x1800;
const TX_DESC_GPA: u64 = 0x2000;
const TX_AVAIL_GPA: u64 = 0x2400;
const TX_USED_GPA: u64 = 0x2800;
const REQ_BUF_GPA: u64 = 0x4000;
const RESP_BUF_GPA: u64 = 0x6000;

fn mem_read(ram: &RefCell<Vec<u8>>, gpa: u64, dst: &mut [u8]) -> bool {
    let ram = ram.borrow();
    let Ok(off) = usize::try_from(gpa) else {
        return false;
    };
    let Some(end) = off.checked_add(dst.len()) else {
        return false;
    };
    if end > ram.len() {
        return false;
    }
    dst.copy_from_slice(&ram[off..end]);
    true
}

fn mem_write(ram: &RefCell<Vec<u8>>, gpa: u64, src: &[u8]) -> bool {
    let mut ram = ram.borrow_mut();
    let Ok(off) = usize::try_from(gpa) else {
        return false;
    };
    let Some(end) = off.checked_add(src.len()) else {
        return false;
    };
    if end > ram.len() {
        return false;
    }
    ram[off..end].copy_from_slice(src);
    true
}

fn setup_ready_snd() -> (VtxVirtioSnd, RefCell<Vec<u8>>) {
    let mut snd = VtxVirtioSnd::new(VTX_SND_MMIO_GPA, VTX_SND_GSI);
    assert_eq!(snd.mmio_read(REG_MAGIC_VALUE, 4), VIRTIO_MMIO_MAGIC);
    assert_eq!(snd.mmio_read(REG_VERSION, 4), VIRTIO_MMIO_VERSION_MODERN);
    assert_eq!(snd.mmio_read(REG_DEVICE_ID, 4), VIRTIO_DEVICE_ID_SND);
    // Config space: jacks=0, streams=1, chmaps=1.
    assert_eq!(snd.mmio_read(REG_CONFIG_BASE, 4), 0);
    assert_eq!(snd.mmio_read(REG_CONFIG_BASE + 4, 4), 1);
    assert_eq!(snd.mmio_read(REG_CONFIG_BASE + 8, 4), 1);

    snd.mmio_write(REG_STATUS, 4, VIRTIO_STATUS_ACKNOWLEDGE);
    snd.mmio_write(
        REG_STATUS,
        4,
        VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER,
    );
    snd.mmio_write(REG_DEVICE_FEATURES_SEL, 4, 1);
    assert_eq!(
        snd.mmio_read(REG_DEVICE_FEATURES, 4),
        (VIRTIO_F_VERSION_1 >> 32) as u32
    );
    snd.mmio_write(REG_DRIVER_FEATURES_SEL, 4, 1);
    snd.mmio_write(REG_DRIVER_FEATURES, 4, (VIRTIO_F_VERSION_1 >> 32) as u32);
    snd.mmio_write(
        REG_STATUS,
        4,
        VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER | VIRTIO_STATUS_FEATURES_OK,
    );

    for (q, desc, avail, used) in [
        (
            VTX_SND_QUEUE_CONTROL,
            CTRL_DESC_GPA,
            CTRL_AVAIL_GPA,
            CTRL_USED_GPA,
        ),
        (VTX_SND_QUEUE_TX, TX_DESC_GPA, TX_AVAIL_GPA, TX_USED_GPA),
    ] {
        snd.mmio_write(REG_QUEUE_SEL, 4, q);
        assert_eq!(snd.mmio_read(REG_QUEUE_NUM_MAX, 4), 64);
        snd.mmio_write(REG_QUEUE_NUM, 4, 16);
        snd.mmio_write(REG_QUEUE_DESC_LOW, 4, desc as u32);
        snd.mmio_write(REG_QUEUE_DRIVER_LOW, 4, avail as u32);
        snd.mmio_write(REG_QUEUE_DEVICE_LOW, 4, used as u32);
        snd.mmio_write(REG_QUEUE_READY, 4, 1);
    }

    snd.mmio_write(
        REG_STATUS,
        4,
        VIRTIO_STATUS_ACKNOWLEDGE
            | VIRTIO_STATUS_DRIVER
            | VIRTIO_STATUS_FEATURES_OK
            | VIRTIO_STATUS_DRIVER_OK,
    );
    (snd, RefCell::new(vec![0u8; RAM_BYTES]))
}

fn submit_ctrl(
    snd: &mut VtxVirtioSnd,
    ram: &RefCell<Vec<u8>>,
    avail_idx: &mut u16,
    req: &[u8],
) -> (u32, [u8; 36]) {
    assert!(mem_write(ram, REQ_BUF_GPA, req));
    let mut d0 = [0u8; 16];
    d0[0..8].copy_from_slice(&REQ_BUF_GPA.to_le_bytes());
    d0[8..12].copy_from_slice(&(req.len() as u32).to_le_bytes());
    d0[12..14].copy_from_slice(&VIRTQ_DESC_F_NEXT.to_le_bytes());
    d0[14..16].copy_from_slice(&1u16.to_le_bytes());
    assert!(mem_write(ram, CTRL_DESC_GPA, &d0));

    let mut d1 = [0u8; 16];
    d1[0..8].copy_from_slice(&RESP_BUF_GPA.to_le_bytes());
    d1[8..12].copy_from_slice(&36u32.to_le_bytes());
    d1[12..14].copy_from_slice(&VIRTQ_DESC_F_WRITE.to_le_bytes());
    assert!(mem_write(ram, CTRL_DESC_GPA + 16, &d1));

    let slot = u64::from(*avail_idx % 16);
    assert!(mem_write(
        ram,
        CTRL_AVAIL_GPA + 4 + slot * 2,
        &0u16.to_le_bytes()
    ));
    *avail_idx = avail_idx.wrapping_add(1);
    assert!(mem_write(ram, CTRL_AVAIL_GPA + 2, &avail_idx.to_le_bytes()));

    let eff = snd.mmio_write(REG_QUEUE_NOTIFY, 4, VTX_SND_QUEUE_CONTROL);
    assert_eq!(eff.notify_queue, Some(VTX_SND_QUEUE_CONTROL));
    let res = snd.process_control_queue(|g, d| mem_read(ram, g, d), |g, s| mem_write(ram, g, s));
    assert_eq!(res.processed, 1);
    assert_eq!(res.malformed, 0);
    assert!(res.irq_level);
    assert_eq!(snd.mmio_read(REG_INTERRUPT_STATUS, 4), 1);
    assert!(!snd.mmio_write(REG_INTERRUPT_ACK, 4, 1).irq_level);

    let mut resp = [0u8; 36];
    assert!(mem_read(ram, RESP_BUF_GPA, &mut resp));
    let status = u32::from_le_bytes(resp[0..4].try_into().unwrap());
    (status, resp)
}

#[test]
fn virtio_snd_control_fsm_zero_alloc_tx_pcm_and_mixer_integration() {
    let (mut snd_a, ram_a) = setup_ready_snd();
    let mut ctrl_idx = 0u16;
    let mut tx_idx = 0u16;

    // 1. PCM_INFO reports stereo 48 kHz S16LE playback stream 0.
    let mut info_req = [0u8; 16];
    info_req[0..4].copy_from_slice(&VIRTIO_SND_R_PCM_INFO.to_le_bytes());
    info_req[4..8].copy_from_slice(&0u32.to_le_bytes());
    info_req[8..12].copy_from_slice(&1u32.to_le_bytes());
    info_req[12..16].copy_from_slice(&32u32.to_le_bytes());
    let (st, info_resp) = submit_ctrl(&mut snd_a, &ram_a, &mut ctrl_idx, &info_req);
    assert_eq!(st, VIRTIO_SND_S_OK);
    assert_eq!(
        u64::from_le_bytes(info_resp[12..20].try_into().unwrap()),
        1u64 << VIRTIO_SND_PCM_FMT_S16
    );
    assert_eq!(
        u64::from_le_bytes(info_resp[20..28].try_into().unwrap()),
        1u64 << VIRTIO_SND_PCM_RATE_48000
    );
    assert_eq!(info_resp[29], 2);
    assert_eq!(info_resp[30], 2);

    // 2. Full state machine: SET_PARAMS -> PREPARE -> START -> TX PCM -> STOP -> RELEASE.
    let mut set_req = [0u8; 24];
    set_req[0..4].copy_from_slice(&VIRTIO_SND_R_PCM_SET_PARAMS.to_le_bytes());
    set_req[4..8].copy_from_slice(&0u32.to_le_bytes());
    set_req[8..12].copy_from_slice(&((VTX_SND_PROBE_BYTES * 2) as u32).to_le_bytes());
    set_req[12..16].copy_from_slice(&(VTX_SND_PROBE_BYTES as u32).to_le_bytes());
    set_req[20] = VTX_SND_CHANNELS;
    set_req[21] = VIRTIO_SND_PCM_FMT_S16;
    set_req[22] = VIRTIO_SND_PCM_RATE_48000;
    assert_eq!(
        submit_ctrl(&mut snd_a, &ram_a, &mut ctrl_idx, &set_req).0,
        VIRTIO_SND_S_OK
    );
    assert_eq!(snd_a.pcm_state(), VtxPcmState::ParamsSet);

    let mut cmd8 = [0u8; 8];
    cmd8[0..4].copy_from_slice(&VIRTIO_SND_R_PCM_PREPARE.to_le_bytes());
    assert_eq!(
        submit_ctrl(&mut snd_a, &ram_a, &mut ctrl_idx, &cmd8).0,
        VIRTIO_SND_S_OK
    );
    assert_eq!(snd_a.pcm_state(), VtxPcmState::Prepared);

    cmd8[0..4].copy_from_slice(&VIRTIO_SND_R_PCM_START.to_le_bytes());
    assert_eq!(
        submit_ctrl(&mut snd_a, &ram_a, &mut ctrl_idx, &cmd8).0,
        VIRTIO_SND_S_OK
    );
    assert_eq!(snd_a.pcm_state(), VtxPcmState::Running);

    // 3. Prepare 960-frame stereo S16LE tone on TX Queue 2 and prove ZERO heap allocations!
    let mut tx_frame = [0u8; 8 + VTX_SND_PROBE_BYTES];
    let exp_crc_a = generate_tone_pcm(
        VTX_MP_TONE_A_HALF_PERIOD,
        VTX_MP_TONE_A_AMP_L,
        VTX_MP_TONE_A_AMP_R,
        &mut tx_frame[8..],
    );
    assert!(mem_write(&ram_a, REQ_BUF_GPA, &tx_frame));
    let mut d0 = [0u8; 16];
    d0[0..8].copy_from_slice(&REQ_BUF_GPA.to_le_bytes());
    d0[8..12].copy_from_slice(&(tx_frame.len() as u32).to_le_bytes());
    d0[12..14].copy_from_slice(&VIRTQ_DESC_F_NEXT.to_le_bytes());
    d0[14..16].copy_from_slice(&1u16.to_le_bytes());
    assert!(mem_write(&ram_a, TX_DESC_GPA, &d0));

    let mut d1 = [0u8; 16];
    d1[0..8].copy_from_slice(&RESP_BUF_GPA.to_le_bytes());
    d1[8..12].copy_from_slice(&8u32.to_le_bytes());
    d1[12..14].copy_from_slice(&VIRTQ_DESC_F_WRITE.to_le_bytes());
    assert!(mem_write(&ram_a, TX_DESC_GPA + 16, &d1));

    assert!(mem_write(&ram_a, TX_AVAIL_GPA + 4, &0u16.to_le_bytes()));
    tx_idx = tx_idx.wrapping_add(1);
    assert!(mem_write(&ram_a, TX_AVAIL_GPA + 2, &tx_idx.to_le_bytes()));

    THREAD_ALLOC_COUNT.with(|c| c.set(0));
    TRACK_THIS_THREAD.with(|t| t.set(true));
    TRACKING_ACTIVE.store(true, Ordering::SeqCst);
    let tx_res = snd_a.process_tx_queue(
        |g, d| mem_read(&ram_a, g, d),
        |g, s| mem_write(&ram_a, g, s),
    );
    TRACKING_ACTIVE.store(false, Ordering::SeqCst);
    TRACK_THIS_THREAD.with(|t| t.set(false));

    assert_eq!(THREAD_ALLOC_COUNT.with(Cell::get), 0);
    assert_eq!(tx_res.processed, 1);
    assert_eq!(tx_res.malformed, 0);
    assert!(tx_res.irq_level);
    let mut tx_status = [0u8; 8];
    assert!(mem_read(&ram_a, RESP_BUF_GPA, &mut tx_status));
    assert_eq!(
        u32::from_le_bytes(tx_status[0..4].try_into().unwrap()),
        VIRTIO_SND_S_OK
    );
    assert_eq!(snd_a.last_tx_crc32(), exp_crc_a);
    assert_eq!(snd_a.last_tx_peak(), VTX_MP_TONE_A_AMP_L as u16);
    assert_eq!(snd_a.buffered_bytes(), VTX_SND_PROBE_BYTES);

    // 4. Mix Container A (~444 Hz) and Container B (~889 Hz) through CranOS's real Mixer!
    let mut snd_b = VtxVirtioSnd::new(VTX_SND_MMIO_GPA, VTX_SND_GSI);
    assert_eq!(
        snd_b.control_pcm_set_params(
            0,
            VtxPcmParams {
                buffer_bytes: (VTX_SND_PROBE_BYTES * 2) as u32,
                period_bytes: VTX_SND_PROBE_BYTES as u32,
                features: 0,
                channels: VTX_SND_CHANNELS,
                format: VIRTIO_SND_PCM_FMT_S16,
                rate: VIRTIO_SND_PCM_RATE_48000,
            }
        ),
        VIRTIO_SND_S_OK
    );
    assert_eq!(snd_b.control_pcm_prepare(0), VIRTIO_SND_S_OK);
    assert_eq!(snd_b.control_pcm_start(0), VIRTIO_SND_S_OK);
    let mut pcm_b = [0u8; VTX_SND_PROBE_BYTES];
    let exp_crc_b = generate_tone_pcm(
        VTX_MP_TONE_B_HALF_PERIOD,
        VTX_MP_TONE_B_AMP_L,
        VTX_MP_TONE_B_AMP_R,
        &mut pcm_b,
    );
    assert_ne!(exp_crc_a, exp_crc_b);
    assert_eq!(snd_b.submit_tx_pcm(0, &pcm_b), VIRTIO_SND_S_OK);

    let mix = mix_two_virtio_snd_streams(&mut snd_a, &mut snd_b, 1_000_000);
    assert_eq!(mix.bytes_from_a, VTX_SND_PROBE_BYTES);
    assert_eq!(mix.bytes_from_b, VTX_SND_PROBE_BYTES);
    assert_eq!(mix.frames_rendered, VTX_SND_PROBE_FRAMES);
    assert_eq!(
        mix.mixed_peak,
        (VTX_MP_TONE_A_AMP_L + VTX_MP_TONE_B_AMP_L) as u16
    );
    assert_eq!(mix.underruns, 0);
    assert_ne!(mix.mixed_crc32, exp_crc_a);
    assert_ne!(mix.mixed_crc32, exp_crc_b);

    // 5. STOP -> RELEASE transitions cleanly back to Idle (and rejects RELEASE while Running).
    cmd8[0..4].copy_from_slice(&VIRTIO_SND_R_PCM_RELEASE.to_le_bytes());
    assert_eq!(
        submit_ctrl(&mut snd_a, &ram_a, &mut ctrl_idx, &cmd8).0,
        VIRTIO_SND_S_IO_ERR
    );
    cmd8[0..4].copy_from_slice(&VIRTIO_SND_R_PCM_STOP.to_le_bytes());
    assert_eq!(
        submit_ctrl(&mut snd_a, &ram_a, &mut ctrl_idx, &cmd8).0,
        VIRTIO_SND_S_OK
    );
    assert_eq!(snd_a.pcm_state(), VtxPcmState::Stopped);
    cmd8[0..4].copy_from_slice(&VIRTIO_SND_R_PCM_RELEASE.to_le_bytes());
    assert_eq!(
        submit_ctrl(&mut snd_a, &ram_a, &mut ctrl_idx, &cmd8).0,
        VIRTIO_SND_S_OK
    );
    assert_eq!(snd_a.pcm_state(), VtxPcmState::Idle);
}

#[test]
fn adversarial_128_malformed_out_of_state_oversized_and_cyclic_snd_probes_rejected() {
    let (mut snd, ram) = setup_ready_snd();

    // 1. Out-of-state control and TX PCM rejections (32 cases).
    assert_eq!(snd.control_pcm_prepare(0), VIRTIO_SND_S_IO_ERR);
    assert_eq!(snd.control_pcm_start(0), VIRTIO_SND_S_IO_ERR);
    assert_eq!(snd.control_pcm_stop(0), VIRTIO_SND_S_IO_ERR);
    assert_eq!(snd.control_pcm_release(0), VIRTIO_SND_S_IO_ERR);
    assert_eq!(snd.submit_tx_pcm(0, &[0u8; 64]), VIRTIO_SND_S_IO_ERR); // Idle
    assert_eq!(snd.submit_tx_pcm(1, &[0u8; 64]), VIRTIO_SND_S_BAD_MSG); // invalid stream
    assert_eq!(snd.submit_tx_pcm(0, &[0u8; 3]), VIRTIO_SND_S_BAD_MSG); // unaligned
    assert_eq!(snd.submit_tx_pcm(0, &[]), VIRTIO_SND_S_BAD_MSG); // empty
    assert_eq!(snd.submit_tx_pcm(0, &[0u8; 5000]), VIRTIO_SND_S_BAD_MSG); // oversized

    // Unsupported channels/format/rate fail closed with NOT_SUPP.
    assert_eq!(
        snd.control_pcm_set_params(
            0,
            VtxPcmParams {
                buffer_bytes: 1024,
                period_bytes: 512,
                features: 0,
                channels: 1, // mono unsupported
                format: VIRTIO_SND_PCM_FMT_S16,
                rate: VIRTIO_SND_PCM_RATE_48000,
            }
        ),
        VIRTIO_SND_S_NOT_SUPP
    );
    assert_eq!(
        snd.control_pcm_set_params(
            0,
            VtxPcmParams {
                buffer_bytes: 1024,
                period_bytes: 512,
                features: 0,
                channels: 2,
                format: 99, // unsupported fmt
                rate: VIRTIO_SND_PCM_RATE_48000,
            }
        ),
        VIRTIO_SND_S_NOT_SUPP
    );
    assert_eq!(
        snd.control_pcm_set_params(
            0,
            VtxPcmParams {
                buffer_bytes: 256,
                period_bytes: 512, // period > buffer
                features: 0,
                channels: 2,
                format: VIRTIO_SND_PCM_FMT_S16,
                rate: VIRTIO_SND_PCM_RATE_48000,
            }
        ),
        VIRTIO_SND_S_BAD_MSG
    );

    // 2. 128 adversarial malformed / cyclic / OOB / indirect / zero-len TX & Control chains.
    let mut tx_idx = 0u16;
    let mut ctrl_idx = 0u16;
    for case in 0..128u32 {
        let mut head = 0u16;
        let (addr, len, flags, next) = match case % 6 {
            0 => (REQ_BUF_GPA, 64u32, VIRTQ_DESC_F_NEXT, 0u16), // self-cycle
            1 => (0xFFFF_FFFF_0000u64, 64, VIRTQ_DESC_F_WRITE, 0), // OOB GPA
            2 => (REQ_BUF_GPA, 64, VIRTQ_DESC_F_INDIRECT, 0),   // indirect unsupported
            3 => (0u64, 0, 0, 0),                               // zero addr/len
            4 => (REQ_BUF_GPA, 9000, 0, 0),                     // oversized read desc
            _ => {
                head = 77; // OOB head index
                (REQ_BUF_GPA, 64, 0, 0)
            }
        };
        let mut desc = [0u8; 16];
        desc[0..8].copy_from_slice(&addr.to_le_bytes());
        desc[8..12].copy_from_slice(&len.to_le_bytes());
        desc[12..14].copy_from_slice(&flags.to_le_bytes());
        desc[14..16].copy_from_slice(&next.to_le_bytes());

        if case % 2 == 0 {
            assert!(mem_write(&ram, TX_DESC_GPA, &desc));
            let slot = u64::from(tx_idx % 16);
            assert!(mem_write(
                &ram,
                TX_AVAIL_GPA + 4 + slot * 2,
                &head.to_le_bytes()
            ));
            tx_idx = tx_idx.wrapping_add(1);
            assert!(mem_write(&ram, TX_AVAIL_GPA + 2, &tx_idx.to_le_bytes()));
            let res =
                snd.process_tx_queue(|g, d| mem_read(&ram, g, d), |g, s| mem_write(&ram, g, s));
            assert_eq!(res.processed, 0);
            assert_eq!(res.malformed, 1);
        } else {
            assert!(mem_write(&ram, CTRL_DESC_GPA, &desc));
            let slot = u64::from(ctrl_idx % 16);
            assert!(mem_write(
                &ram,
                CTRL_AVAIL_GPA + 4 + slot * 2,
                &head.to_le_bytes()
            ));
            ctrl_idx = ctrl_idx.wrapping_add(1);
            assert!(mem_write(&ram, CTRL_AVAIL_GPA + 2, &ctrl_idx.to_le_bytes()));
            let res = snd
                .process_control_queue(|g, d| mem_read(&ram, g, d), |g, s| mem_write(&ram, g, s));
            assert_eq!(res.processed, 0);
            assert_eq!(res.malformed, 1);
        }
    }
    assert_eq!(snd.stats().malformed_chains, 128);
    assert_eq!(snd.stats().tx_xfers_ok, 0);
}

#[test]
fn crnvtxa1_tamper_parallel_plan_mp_initramfs_and_probe_summary_are_valid() {
    // 1. CRNVTXA1 snapshot round-trip + every-byte CRC32 tamper detection.
    let (mut snd, _) = setup_ready_snd();
    assert_eq!(
        snd.control_pcm_set_params(
            0,
            VtxPcmParams {
                buffer_bytes: 7680,
                period_bytes: 3840,
                features: 0,
                channels: VTX_SND_CHANNELS,
                format: VIRTIO_SND_PCM_FMT_S16,
                rate: VIRTIO_SND_PCM_RATE_48000,
            }
        ),
        VIRTIO_SND_S_OK
    );
    assert_eq!(snd.control_pcm_prepare(0), VIRTIO_SND_S_OK);
    assert_eq!(snd.control_pcm_start(0), VIRTIO_SND_S_OK);
    let mut pcm = [0u8; 128];
    let _ = generate_tone_pcm(
        VTX_MP_TONE_A_HALF_PERIOD,
        VTX_MP_TONE_A_AMP_L,
        VTX_MP_TONE_A_AMP_R,
        &mut pcm,
    );
    assert_eq!(snd.submit_tx_pcm(0, &pcm), VIRTIO_SND_S_OK);

    let snap = snd.capture_snapshot();
    let encoded = snap.encode();
    assert_eq!(&encoded[0..8], &VTX_SND_SNAPSHOT_MAGIC);
    assert_eq!(
        u32::from_le_bytes(encoded[8..12].try_into().unwrap()),
        VTX_SND_SNAPSHOT_VERSION
    );
    let decoded = VtxVirtioSndSnapshot::decode(&encoded).expect("valid CRNVTXA1 decode");
    assert_eq!(decoded, snap);

    let mut restored = VtxVirtioSnd::new(0, 0);
    restored
        .restore_snapshot(&decoded)
        .expect("CRNVTXA1 restore");
    assert_eq!(restored.capture_snapshot(), snap);

    for idx in 0..encoded.len() {
        let mut tampered = encoded.clone();
        tampered[idx] ^= 0x01;
        assert!(
            VtxVirtioSndSnapshot::decode(&tampered).is_err(),
            "CRNVTXA1 byte flip at {idx} was not rejected"
        );
    }
    assert_eq!(
        VtxVirtioSndSnapshot::decode(&encoded[..10]),
        Err(VtxVirtioSndSnapshotError::TooShort)
    );

    // 2. VtxParallelPlan core assignment rules.
    assert_eq!(VtxParallelPlan::for_unreserved_cores(1), None);
    let p2 = VtxParallelPlan::for_unreserved_cores(2).unwrap();
    assert_eq!(
        (
            p2.parallel_workers,
            p2.worker_a,
            p2.worker_b,
            p2.dual_ap_mode
        ),
        (2, 0, 1, false)
    );
    let p4 = VtxParallelPlan::for_unreserved_cores(4).unwrap();
    assert_eq!(
        (
            p4.parallel_workers,
            p4.worker_a,
            p4.worker_b,
            p4.dual_ap_mode
        ),
        (3, 1, 2, true)
    );

    // 3. Ring-3 multi-core ELF64 + CPIO initramfs & VtxMpSndProbeSummary checks.
    let elf = build_vtx_mp_init_elf();
    assert_eq!(&elf[0..4], b"\x7fELF");
    assert_eq!(elf[4], 2);
    assert_eq!(u16::from_le_bytes([elf[56], elf[57]]), 2);
    let vmcall_count = elf.windows(3).filter(|w| *w == [0x0F, 0x01, 0xC1]).count();
    assert_eq!(vmcall_count, 3); // CHECKPOINT, SND_TX, DONE
    for nr in [
        VTX_MP_VMCALL_CHECKPOINT,
        VTX_MP_VMCALL_SND_TX,
        VTX_MP_VMCALL_DONE,
    ] {
        assert!(elf.windows(4).any(|w| w == (nr as u32).to_le_bytes()));
    }

    let cpio = build_vtx_mp_initramfs();
    assert_eq!(&cpio[0..6], b"070701");
    assert!(cpio.windows(10).any(|w| w == b"TRAILER!!!"));
    assert!(
        cpio.windows(VTX_MP_BASE_BANNER.len())
            .any(|w| w == VTX_MP_BASE_BANNER.as_bytes())
    );
    assert!(
        cpio.windows(VTX_MP_A_BANNER.len())
            .any(|w| w == VTX_MP_A_BANNER.as_bytes())
    );
    assert!(
        cpio.windows(VTX_MP_B_BANNER.len())
            .any(|w| w == VTX_MP_B_BANNER.as_bytes())
    );

    let (crc_a, crc_b) = expected_mp_tone_crcs();
    let (mix_peak, mix_crc) = expected_mixed_audio_metrics();
    assert_ne!(crc_a, crc_b);
    assert_eq!(mix_peak, 19_000);
    assert_ne!(mix_crc, crc_a);
    assert_ne!(mix_crc, crc_b);

    let mut summary = VtxMpSndProbeSummary {
        checkpoint_cpl: 3,
        base_vpid: 1,
        a_vpid: 2,
        b_vpid: 3,
        lapic_id_a: 1,
        lapic_id_b: 2,
        both_in_vmx_simultaneously: true,
        a_cpl: 3,
        b_cpl: 3,
        a_mutated: VTX_MP_BASE_SENTINEL ^ VTX_MP_STATE_XOR_BASE,
        b_mutated: VTX_MP_BASE_SENTINEL ^ (VTX_MP_STATE_XOR_BASE + 1),
        a_cow_pages: 48,
        b_cow_pages: 48,
        a_snd_status: VIRTIO_SND_S_OK,
        b_snd_status: VIRTIO_SND_S_OK,
        a_pcm_crc32: crc_a,
        b_pcm_crc32: crc_b,
        snd_a_snapshot_crc_ok: true,
        snd_b_snapshot_crc_ok: true,
        mixed_peak: mix_peak,
        mixed_crc32: mix_crc,
        mixer_underruns: 0,
        a_serial: String::from(VTX_MP_A_BANNER),
        b_serial: String::from(VTX_MP_B_BANNER),
        base_sentinel_preserved: true,
        arena_bytes_after: 0,
    };
    assert!(summary.all_passed(true));
    summary.lapic_id_b = summary.lapic_id_a;
    assert!(!summary.all_passed(true));
    summary.lapic_id_b = 2;
    summary.both_in_vmx_simultaneously = false;
    assert!(!summary.all_passed(true));
    summary.both_in_vmx_simultaneously = true;
    summary.mixer_underruns = 1;
    assert!(!summary.all_passed(true));
}
