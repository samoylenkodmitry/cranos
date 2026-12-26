use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use cranos_runtime::audio_router::{
    AudioEndpoint, AudioQuantum, AudioRouter, AudioRouterSelftestReport, AudioStream, EndpointId,
    EndpointKind, MixPlan, OutputRouteMode, OwnerKind, StreamDirection, StreamId, StreamRole,
    apply_soft_clip_s16, mix_s16le_for_sink,
};
use cranos_runtime::expert_cache::{
    CacheBucketState, CacheLookup, CacheSlotEntry, ExpertCacheDirectory, ExpertSlabBackend,
    MAX_CACHE_EXPERTS, MAX_CACHE_LAYERS,
};
use cranos_runtime::frame_pool::{FRAME_2M, FramePool, SparseVmId};
use cranos_runtime::surface::Binding;
use cranos_runtime::usb_adb::{
    A_WRTE, ADB_HEADER_BYTES, AdbHeader, SYNC_DATA_MAX, adb_checksum, base64_decode,
    base64_decode_into, base64_encode, base64_encode_into, encode_android_rsa_pubkey,
    encode_android_rsa_pubkey_into, encode_sync_data, encode_sync_data_into, encode_sync_send,
    encode_sync_send_into, parse_sync_status, parse_usb_string_utf16le,
    parse_usb_string_utf16le_into,
};
use cranos_runtime::usb_ncm::{
    MAX_ETH_FRAME, NcmError, NtbParams, UsbNetBridge, decode_ntb16, encode_ntb16, parse_ncm_config,
};
use cranos_runtime::vram_layout::{CacheLimit, resolve_slab_slot_va};

struct CountingAlloc;

static ALLOC_LOCK: Mutex<()> = Mutex::new(());
static TRACK_ENABLED: AtomicBool = AtomicBool::new(false);
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static ALLOC_ZEROED_CALLS: AtomicUsize = AtomicUsize::new(0);
static REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
}

#[inline]
fn record_alloc(counter: &AtomicUsize) {
    if TRACK_ENABLED.load(Ordering::Relaxed)
        && TRACK_THIS_THREAD.try_with(Cell::get).unwrap_or(false)
    {
        counter.fetch_add(1, Ordering::Relaxed);
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc(&ALLOC_CALLS);
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc(&ALLOC_ZEROED_CALLS);
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc(&REALLOC_CALLS);
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

struct TrackDrop;

impl Drop for TrackDrop {
    fn drop(&mut self) {
        TRACK_ENABLED.store(false, Ordering::Release);
        TRACK_THIS_THREAD.with(|c| c.set(false));
    }
}

fn measure_allocs(f: impl FnOnce()) -> (usize, usize, usize) {
    let _guard = ALLOC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    TRACK_THIS_THREAD.with(|c| c.set(false));
    ALLOC_CALLS.store(0, Ordering::SeqCst);
    ALLOC_ZEROED_CALLS.store(0, Ordering::SeqCst);
    REALLOC_CALLS.store(0, Ordering::SeqCst);
    TRACK_THIS_THREAD.with(|c| c.set(true));
    TRACK_ENABLED.store(true, Ordering::Release);
    let _drop = TrackDrop;
    f();
    drop(_drop);
    (
        ALLOC_CALLS.load(Ordering::SeqCst),
        ALLOC_ZEROED_CALLS.load(Ordering::SeqCst),
        REALLOC_CALLS.load(Ordering::SeqCst),
    )
}

fn bench_audio_router_2k() -> u64 {
    let spk = EndpointId(1);
    let hdmi = EndpointId(2);
    let jack = EndpointId(3);
    let vr = EndpointId(5);
    let mic = EndpointId(10);

    let mut router = AudioRouter::new();
    for (id, kind) in [
        (spk, EndpointKind::InternalSpeakers),
        (hdmi, EndpointKind::HdmiDisplayAudio { display_id: 1 }),
        (jack, EndpointKind::HeadphonesJack),
        (EndpointId(4), EndpointKind::UsbAudioDac { bus: 1, addr: 2 }),
        (vr, EndpointKind::VrHeadsetSink { session_id: 1 }),
        (mic, EndpointKind::InternalMic),
        (EndpointId(11), EndpointKind::VrHeadsetMic { session_id: 1 }),
    ] {
        router
            .connect_endpoint(AudioEndpoint::new(id, kind))
            .unwrap();
    }
    router
        .set_route_mode(OutputRouteMode::DualMirror {
            primary: vr,
            secondary: spk,
            secondary_gain_pct: 65,
        })
        .unwrap();
    router.set_quantum(AudioQuantum::PowerSave512);

    let mut pcm_storage = [[0i16; 512]; 16];
    let mut stream_ids = [StreamId(0); 16];
    for i in 0..16usize {
        let sid = StreamId(100 + i as u64);
        stream_ids[i] = sid;
        let role = if i == 15 {
            StreamRole::VoiceCall
        } else if i % 2 == 0 {
            StreamRole::GameVr
        } else {
            StreamRole::Media
        };
        let dir = if i < 14 {
            StreamDirection::Playback
        } else {
            StreamDirection::Capture
        };
        router
            .register_stream(
                AudioStream::new(sid, OwnerKind::Container((i as u32) + 1), dir, role)
                    .with_gain_pct(90),
            )
            .unwrap();
        for (j, s) in pcm_storage[i].iter_mut().enumerate() {
            *s = (((i * 131 + j * 17) % 16_000) as i16) - 8_000;
        }
    }
    let pcms: [(StreamId, &[i16]); 14] =
        core::array::from_fn(|i| (stream_ids[i], &pcm_storage[i][..]));
    let mut plan = MixPlan::new();
    let mut out_vr = [0i16; 512];
    let mut out_spk = [0i16; 512];
    let mut cap_buf = [1_500i16; 512];
    let report = AudioRouterSelftestReport {
        ok: true,
        hotplug_failover_ok: true,
        dual_mirror_ok: true,
        ducking_ok: true,
        mic_privacy_ok: true,
        pacing_and_codec_ok: true,
    };

    let t0 = Instant::now();
    let mut acc = 0i64;
    for step in 0..2_000u32 {
        router.tick_quantum(false, 120);
        router.plan_mix_into(&mut plan);
        mix_s16le_for_sink(&plan, vr, &pcms, &mut out_vr);
        mix_s16le_for_sink(&plan, spk, &pcms, &mut out_spk);
        router.filter_capture_s16le(&mut cap_buf);
        acc = acc
            .wrapping_add(i64::from(out_vr[17]) + i64::from(out_spk[99]) + i64::from(cap_buf[0]));
        if (step & 15) == 0 {
            let enc = router.encode_codec();
            let dec = router.apply_codec(&enc).unwrap();
            let js = report.to_json();
            acc = acc.wrapping_add((enc.len() + js.len() + usize::from(dec.is_some())) as i64);
        }
    }
    black_box(acc);
    t0.elapsed().as_nanos() as u64
}

fn build_multi_slab_expert_dir() -> ExpertCacheDirectory {
    let mut layer_bucket = [u8::MAX; MAX_CACHE_LAYERS];
    let mut buckets = Vec::with_capacity(4);
    let stride = 4 * 1024 * 1024usize; // 4 MiB slots -> 64 slots per 256 MiB slab
    let per_slab = 64usize;
    for bi in 0..4usize {
        let layers: Vec<usize> = (bi * 10..(bi + 1) * 10).collect();
        for &l in &layers {
            layer_bucket[l] = bi as u8;
        }
        let mut b = CacheBucketState::new(stride, layers);
        b.slots_per_slab = per_slab;
        // 8 slabs per bucket = 512 slots across 256-MiB chunks!
        let slabs = 8usize;
        for s in 0..slabs {
            b.push_slab(
                0x1_0000_0000 + ((bi * slabs + s) as u64) * 0x1000_0000,
                (bi * 16 + s + 1) as u32,
                s * per_slab,
                per_slab,
            );
        }
        b.max_slots = slabs * per_slab;
        b.slots = vec![CacheSlotEntry::EMPTY; b.max_slots];
        b.in_use = b.max_slots;
        buckets.push(b);
    }
    let mut dir = ExpertCacheDirectory::new(buckets, layer_bucket);
    for l in 0..MAX_CACHE_LAYERS {
        let bi = l / 10;
        let base_si = ((l % 10) * 48) % dir.buckets[bi].in_use;
        for k in 0..48usize {
            let si = (base_si + k) % dir.buckets[bi].in_use;
            let eid = (l * 7 + k * 3) % MAX_CACHE_EXPERTS;
            dir.bind_prewarmed(bi, si, l, eid);
        }
    }
    dir
}

fn bench_expert_cache_50k() -> u64 {
    let mut dir = build_multi_slab_expert_dir();
    let t0 = Instant::now();
    let mut acc = 0u64;
    for step in 0..50_000usize {
        dir.begin_step();
        let layer = step % MAX_CACHE_LAYERS;
        let k = (step / MAX_CACHE_LAYERS) % 48;
        let eid = (layer * 7 + k * 3) % MAX_CACHE_EXPERTS;
        match dir.lookup_va(layer, eid, 1, |_| true) {
            cranos_runtime::expert_cache::CacheLookup::Hit { base_va, .. } => {
                acc = acc.wrapping_add(base_va >> 12);
            }
            _ => acc = acc.wrapping_add(1),
        }
        if step % 1_000 == 500 {
            let (s1, _) = dir.set_limit_in_place(CacheLimit::MaxMib(4096));
            let (s2, _) = dir.set_limit_in_place(CacheLimit::All);
            acc = acc.wrapping_add((s1 + s2) as u64);
        }
    }
    black_box(acc);
    t0.elapsed().as_nanos() as u64
}

fn bench_frame_pool_10k() -> u64 {
    let base = 0x1_0000_0000u64;
    let total_frames = 2048usize; // 4 GiB arena
    let mut pool = FramePool::new(base, total_frames * FRAME_2M);
    let model_bytes = 256 * FRAME_2M; // 512 MiB model at bottom

    let _l_top = pool.reserve_contiguous(model_bytes, 32 * FRAME_2M).unwrap();
    let hot_vm = SparseVmId(7);
    let idle_vm = SparseVmId(99);
    for vm_idx in 1..=10u64 {
        let vm = SparseVmId(vm_idx);
        for _ in 0..85 {
            pool.alloc_sparse_frame(vm, model_bytes).unwrap();
        }
    }

    let t0 = Instant::now();
    let mut acc = 0u64;
    for step in 0..10_000u32 {
        let hpa = pool.alloc_sparse_frame(hot_vm, model_bytes).unwrap();
        acc = acc.wrapping_add(hpa >> 21);
        assert!(pool.free_sparse_frame(hot_vm, hpa));
        acc = acc.wrapping_add(pool.model_limit_bytes() as u64 >> 21);
        acc = acc.wrapping_add(pool.release_all_sparse(idle_vm) as u64);
        if step % 100 == 0 {
            let l = pool.reserve_contiguous(model_bytes, 16 * FRAME_2M).unwrap();
            acc = acc.wrapping_add(l.offset() as u64);
            assert!(pool.release_contiguous(l));
        }
    }
    black_box(acc);
    t0.elapsed().as_nanos() as u64
}

fn bench_usb_ncm_5k() -> u64 {
    let mut raw_params = [0u8; 28];
    raw_params[0..2].copy_from_slice(&28u16.to_le_bytes());
    raw_params[2..4].copy_from_slice(&0x0001u16.to_le_bytes());
    raw_params[4..8].copy_from_slice(&16384u32.to_le_bytes());
    raw_params[16..20].copy_from_slice(&16384u32.to_le_bytes());
    raw_params[20..22].copy_from_slice(&8u16.to_le_bytes());
    raw_params[22..24].copy_from_slice(&2u16.to_le_bytes());
    raw_params[24..26].copy_from_slice(&8u16.to_le_bytes());
    raw_params[26..28].copy_from_slice(&16u16.to_le_bytes());
    let params = NtbParams::parse(&raw_params).unwrap();

    let vr = Binding {
        instance: 1,
        surface: 1,
    };
    let mut bridge = UsbNetBridge::new();
    assert!(bridge.open_lease(vr));
    bridge.attach_device(0x2833, 0x5018, [0x02, 0x11, 0x22, 0x33, 0x44, 0x55]);

    let pkt_big = [0x5Au8; 1400];
    let pkt_small = [0x33u8; 128];
    let mut ntb = [0u8; 16384];
    let mut rx_dst = [0u8; 1600];

    let cfg_desc: &[u8] = &[
        9, 2, 52, 0, 2, 1, 0, 0xC0, 250, 9, 4, 0, 0, 1, 0x02, 0x0D, 0, 0, 5, 0x24, 0x06, 0, 1, 13,
        0x24, 0x0F, 5, 0, 0, 0, 0, 0xEA, 0x05, 0, 0, 0, 7, 5, 0x81, 0x03, 16, 0, 9, 9, 4, 1, 1, 2,
        0x0A, 0, 1, 0, 7, 5, 0x82, 0x02, 0, 4, 0, 7, 5, 0x01, 0x02, 0, 4, 0,
    ];

    let t0 = Instant::now();
    let mut acc = 0usize;
    for step in 0..5_000u16 {
        assert_eq!(bridge.guest_send(vr, &pkt_big), Some(1400));
        assert_eq!(bridge.guest_send(vr, &pkt_small), Some(128));
        assert_eq!(bridge.guest_send(vr, &pkt_big), Some(1400));
        assert_eq!(bridge.guest_send(vr, &pkt_small), Some(128));

        let n = bridge
            .encode_next_ntb16(step, &params, 1024, &mut ntb)
            .unwrap();
        let cnt = decode_ntb16(&ntb[..n], |frame| {
            acc = acc.wrapping_add(frame.len());
        })
        .unwrap();
        acc = acc.wrapping_add(cnt);

        bridge.push_from_usb(&pkt_big);
        bridge.push_from_usb(&pkt_small);
        acc = acc.wrapping_add(bridge.guest_recv(vr, &mut rx_dst).unwrap());
        acc = acc.wrapping_add(bridge.guest_recv(vr, &mut rx_dst).unwrap());

        if (step & 127) == 0 {
            let parsed = parse_ncm_config(cfg_desc).unwrap();
            acc = acc.wrapping_add(usize::from(parsed.bulk_in_ep));
        }
    }
    black_box(acc);
    t0.elapsed().as_nanos() as u64
}

fn bench_usb_adb_500_25k() -> u64 {
    let payload_64k: Vec<u8> = (0..65_536usize)
        .map(|i| ((i * 29 + 7) & 0xFF) as u8)
        .collect();
    let small_524 = &payload_64k[..524];
    let mut b64 = String::new();
    let utf16_desc: [u8; 26] = [
        26, 3, b'Q', 0, b'U', 0, b'E', 0, b'S', 0, b'T', 0, b'3', 0, b'_', 0, b'H', 0, b'O', 0,
        b'S', 0, b'T', 0, b'1', 0,
    ];

    let t0 = Instant::now();
    let mut acc = 0u64;
    for i in 0..500u32 {
        let sum = adb_checksum(&payload_64k);
        let sync = encode_sync_data(&payload_64k[..32_768]).unwrap();
        acc = acc.wrapping_add(u64::from(sum) + sync.len() as u64 + u64::from(i));
    }
    for i in 0..10_000u32 {
        let hdr = AdbHeader::for_payload(A_WRTE, 1, 2, &payload_64k[..256]);
        let raw = hdr.encode();
        let dec = AdbHeader::decode(&raw, 262_144).unwrap();
        acc = acc.wrapping_add(u64::from(dec.data_check) + u64::from(i));
    }
    for _ in 0..2_000u32 {
        b64 = base64_encode(small_524);
        let raw = base64_decode(b64.as_bytes()).unwrap();
        let send = encode_sync_send("/data/local/tmp/app.apk", 0o100644);
        let s = parse_usb_string_utf16le(&utf16_desc).unwrap();
        acc = acc.wrapping_add((raw.len() + send.len() + s.len()) as u64);
    }
    let _ = b64;
    black_box(acc);
    t0.elapsed().as_nanos() as u64
}

#[test]
fn hotpath_benchmark_suite() {
    let aud = bench_audio_router_2k();
    let exp = bench_expert_cache_50k();
    let fpl = bench_frame_pool_10k();
    let ncm = bench_usb_ncm_5k();
    let adb = bench_usb_adb_500_25k();
    eprintln!(
        "BENCH_RESULT aud_2k_ns={aud} exp_50k_ns={exp} fpl_10k_ns={fpl} ncm_5k_ns={ncm} adb_ns={adb}"
    );
}

#[test]
fn zero_alloc_apis_benchmark_suite() {
    let spk = EndpointId(1);
    let vr = EndpointId(5);
    let mut router = AudioRouter::new();
    router
        .connect_endpoint(AudioEndpoint::new(spk, EndpointKind::InternalSpeakers))
        .unwrap();
    router
        .connect_endpoint(AudioEndpoint::new(
            vr,
            EndpointKind::VrHeadsetSink { session_id: 1 },
        ))
        .unwrap();
    router
        .set_route_mode(OutputRouteMode::DualMirror {
            primary: vr,
            secondary: spk,
            secondary_gain_pct: 65,
        })
        .unwrap();
    let mut codec_buf = Vec::with_capacity(router.encoded_codec_len() + 64);
    let mut json_buf = String::with_capacity(256);
    let report = cranos_runtime::audio_router::run_selftest();

    let payload_64k: Vec<u8> = (0..65_536usize)
        .map(|i| ((i * 29 + 7) & 0xFF) as u8)
        .collect();
    let small_524 = &payload_64k[..524];
    let mut b64_str = String::with_capacity(1024);
    let mut raw_dec = Vec::with_capacity(1024);
    let mut sync_buf = Vec::with_capacity(40_000);
    let mut str_buf = String::with_capacity(64);
    let mut rsa_buf = Vec::with_capacity(1024);
    let mut modulus = [0xA5u8; 256];
    modulus[0] = 0xD1;
    modulus[255] = 0x89;
    let utf16_desc: [u8; 26] = [
        26, 3, b'Q', 0, b'U', 0, b'E', 0, b'S', 0, b'T', 0, b'3', 0, b'_', 0, b'H', 0, b'O', 0,
        b'S', 0, b'T', 0, b'1', 0,
    ];

    let t_aud = Instant::now();
    let mut acc = 0u64;
    for _ in 0..2_000u32 {
        router.encode_codec_into(&mut codec_buf);
        report.write_json_into(&mut json_buf);
        acc = acc.wrapping_add((codec_buf.len() + json_buf.len()) as u64);
    }
    let aud_zero_ns = t_aud.elapsed().as_nanos() as u64;

    let t_adb = Instant::now();
    for i in 0..500u32 {
        let sum = adb_checksum(&payload_64k);
        encode_sync_data_into(&payload_64k[..32_768], &mut sync_buf).unwrap();
        acc = acc.wrapping_add(u64::from(sum) + sync_buf.len() as u64 + u64::from(i));
    }
    for i in 0..10_000u32 {
        let hdr = AdbHeader::for_payload(A_WRTE, 1, 2, &payload_64k[..256]);
        let mut raw = [0u8; ADB_HEADER_BYTES];
        hdr.encode_into(&mut raw);
        let dec = AdbHeader::decode(&raw, 262_144).unwrap();
        acc = acc.wrapping_add(u64::from(dec.data_check) + u64::from(i));
    }
    for i in 0..2_000u32 {
        base64_encode_into(small_524, &mut b64_str);
        base64_decode_into(b64_str.as_bytes(), &mut raw_dec).unwrap();
        encode_sync_send_into("/data/local/tmp/app.apk", 0o100644, &mut sync_buf);
        assert!(parse_usb_string_utf16le_into(&utf16_desc, &mut str_buf));
        if (i & 31) == 0 {
            encode_android_rsa_pubkey_into(&modulus, 65_537, "user@cranos", &mut rsa_buf).unwrap();
        }
        acc = acc
            .wrapping_add((raw_dec.len() + sync_buf.len() + str_buf.len() + rsa_buf.len()) as u64);
    }
    let adb_zero_ns = t_adb.elapsed().as_nanos() as u64;
    black_box(acc);
    eprintln!("BENCH_ZERO_ALLOC aud_codec_json_2k_ns={aud_zero_ns} adb_zero_ns={adb_zero_ns}");
}

#[test]
fn audio_router_zero_alloc_and_bit_exact_parity() {
    fn mix_s16le_reference(
        plan: &MixPlan,
        sink: EndpointId,
        stream_pcms: &[(StreamId, &[i16])],
        out: &mut [i16],
    ) {
        out.fill(0);
        for (sample_idx, dst) in out.iter_mut().enumerate() {
            let mut acc: i32 = 0;
            for route in plan.routes() {
                if route.endpoint_id != sink || route.effective_gain_pct == 0 {
                    continue;
                }
                if let Some((_, pcm)) = stream_pcms.iter().find(|(id, _)| *id == route.stream_id)
                    && let Some(&s) = pcm.get(sample_idx)
                {
                    acc = acc
                        .saturating_add((i32::from(s) * i32::from(route.effective_gain_pct)) / 100);
                }
            }
            *dst = apply_soft_clip_s16(acc);
        }
    }

    let spk = EndpointId(1);
    let vr = EndpointId(2);
    let mic = EndpointId(3);
    let mut router = AudioRouter::new();
    router
        .connect_endpoint(
            AudioEndpoint::new(spk, EndpointKind::InternalSpeakers).with_volume_pct(80),
        )
        .unwrap();
    router
        .connect_endpoint(
            AudioEndpoint::new(vr, EndpointKind::VrHeadsetSink { session_id: 9 })
                .with_volume_pct(95),
        )
        .unwrap();
    router
        .connect_endpoint(AudioEndpoint::new(mic, EndpointKind::InternalMic))
        .unwrap();
    router
        .set_route_mode(OutputRouteMode::DualMirror {
            primary: vr,
            secondary: spk,
            secondary_gain_pct: 60,
        })
        .unwrap();

    let mut pcm_data = vec![[0i16; 600]; 6];
    let mut sids = [StreamId(0); 6];
    for i in 0..6usize {
        let sid = StreamId(10 + i as u64);
        sids[i] = sid;
        let role = match i {
            0 => StreamRole::VoiceCall,
            1 => StreamRole::SystemNotification,
            _ => StreamRole::Media,
        };
        router
            .register_stream(
                AudioStream::new(
                    sid,
                    OwnerKind::NativeApp(1),
                    StreamDirection::Playback,
                    role,
                )
                .with_gain_pct(if i == 2 { 100 } else { 115 }),
            )
            .unwrap();
        for (j, slot) in pcm_data[i].iter_mut().enumerate() {
            *slot = (((i * 409 + j * 97) % 65_000) as i32 - 32_500) as i16;
        }
    }

    let mut plan = MixPlan::new();
    router.plan_mix_into(&mut plan);

    for out_len in [0usize, 1, 15, 255, 256, 257, 512, 610] {
        // Test empty match, single route, and multi-route mixing with unequal slice lengths.
        let one_pcm: [(StreamId, &[i16]); 1] = [(sids[2], &pcm_data[2][..out_len.min(300)])];
        let multi_pcm: [(StreamId, &[i16]); 6] = [
            (sids[0], &pcm_data[0][..out_len.min(270)]),
            (sids[1], &pcm_data[1][..out_len.min(512)]),
            (sids[2], &pcm_data[2][..out_len.min(100)]),
            (sids[3], &pcm_data[3][..0]),
            (sids[4], &pcm_data[4][..out_len.min(600)]),
            (sids[5], &pcm_data[5][..out_len.min(400)]),
        ];
        for pcms in [&one_pcm[..], &multi_pcm[..], &[][..]] {
            for sink in [vr, spk, EndpointId(99)] {
                let mut got = vec![0x5555u16 as i16; out_len];
                let mut want = vec![0x5555u16 as i16; out_len];
                mix_s16le_for_sink(&plan, sink, pcms, &mut got);
                mix_s16le_reference(&plan, sink, pcms, &mut want);
                assert_eq!(
                    got, want,
                    "mix parity mismatch out_len={out_len} sink={sink:?}"
                );
            }
        }
    }

    // Verify codec parity (`encode_codec_into == encode_codec`, `codec_crc32`, `write_json_into == to_json`).
    let enc_ref = router.encode_codec();
    let mut enc_into = Vec::with_capacity(router.encoded_codec_len() + 32);
    router.encode_codec_into(&mut enc_into);
    assert_eq!(enc_into, enc_ref);
    assert_eq!(
        u32::from_le_bytes(enc_ref[enc_ref.len() - 4..].try_into().unwrap()),
        router.codec_crc32()
    );
    let report = cranos_runtime::audio_router::run_selftest();
    assert!(report.ok);
    let json_ref = report.to_json();
    let mut json_into = String::with_capacity(256);
    report.write_json_into(&mut json_into);
    assert_eq!(json_into, json_ref);

    // Steady-state zero-alloc proof.
    let pcms_full: [(StreamId, &[i16]); 6] = core::array::from_fn(|i| (sids[i], &pcm_data[i][..]));
    let mut out_vr = [0i16; 512];
    let mut out_spk = [0i16; 512];
    let mut cap = [1234i16; 512];
    let allocs = measure_allocs(|| {
        for _ in 0..1_000 {
            router.tick_quantum(false, 100);
            router.step_ducking();
            let _ = router.voice_call_active();
            router.plan_mix_into(&mut plan);
            mix_s16le_for_sink(&plan, vr, &pcms_full, &mut out_vr);
            mix_s16le_for_sink(&plan, spk, &pcms_full, &mut out_spk);
            router.filter_capture_s16le(&mut cap);
            router.encode_codec_into(&mut enc_into);
            assert!(router.apply_codec(&enc_into).is_ok());
            report.write_json_into(&mut json_into);
        }
    });
    assert_eq!(
        allocs,
        (0, 0, 0),
        "audio_router hotpath allocated: {allocs:?}"
    );

    // Adversarial codec inputs (truncated, bad magic, corrupt CRC, excess counts).
    assert!(router.apply_codec(&[]).is_err());
    assert!(router.apply_codec(&enc_ref[..enc_ref.len() - 1]).is_err());
    let mut bad_crc = enc_ref.clone();
    *bad_crc.last_mut().unwrap() ^= 0xFF;
    assert!(router.apply_codec(&bad_crc).is_err());
    let mut bad_magic = enc_ref.clone();
    bad_magic[0] ^= 0x01;
    assert!(router.apply_codec(&bad_magic).is_err());
}

#[test]
fn expert_cache_multi_slab_zero_alloc_and_invariants() {
    struct MockSlabBackend {
        next_card: u32,
        next_va: u64,
    }
    impl ExpertSlabBackend for MockSlabBackend {
        fn flush_and_drain(&mut self, _cache: &mut ExpertCacheDirectory) -> bool {
            true
        }
        fn alloc_slab(&mut self, bytes: u64) -> Option<(u64, u32)> {
            let va = self.next_va;
            let cid = self.next_card;
            self.next_va += bytes.max(2 << 20);
            self.next_card += 1;
            Some((va, cid))
        }
        fn give_slab(&mut self, _card_id: u32) -> bool {
            true
        }
    }

    // Irregular slab sizes + uniform slab directory to exercise both fast index & partition_point.
    let mut bucket = CacheBucketState::new(4 * 1024 * 1024, vec![0, 1]);
    bucket.slots_per_slab = 64;
    let slab_sizes = [64usize, 17, 64, 5, 33, 64];
    let mut cursor = 0usize;
    let mut va = 0x2_0000_0000u64;
    for (i, &cnt) in slab_sizes.iter().enumerate() {
        bucket.push_slab(va, (i + 1) as u32, cursor, cnt);
        cursor += cnt;
        va += 0x2000_0000;
    }
    bucket.max_slots = cursor;
    bucket.slots = vec![CacheSlotEntry::EMPTY; cursor];
    bucket.in_use = cursor;

    for si in 0..cursor + 8 {
        assert_eq!(
            bucket.try_slot_va(si),
            resolve_slab_slot_va(&bucket.slab_ranges, bucket.stride, si),
            "try_slot_va mismatch at irregular si={si}"
        );
    }

    let mut dir = build_multi_slab_expert_dir();
    assert_eq!(dir.verify_invariants(), Ok(()));

    // Warmup one eviction per bucket and verify steady-state lookup + set_limit_in_place = (0,0,0).
    let allocs = measure_allocs(|| {
        for step in 0..2_000usize {
            dir.begin_step();
            let layer = step % MAX_CACHE_LAYERS;
            let eid = (step * 13) % MAX_CACHE_EXPERTS;
            match dir.lookup_va(layer, eid, 1, |_| true) {
                CacheLookup::Hit { base_va, .. } => assert_ne!(base_va, 0),
                CacheLookup::Miss | CacheLookup::InFlightMiss => {}
            }
            if step % 250 == 125 {
                let _ = dir.set_limit_in_place(CacheLimit::MaxMib(3072));
                let _ = dir.set_limit_in_place(CacheLimit::MaxMib(1024));
                let _ = dir.set_limit_in_place(CacheLimit::All);
            }
        }
    });
    assert_eq!(
        allocs,
        (0, 0, 0),
        "expert_cache steady-state allocated: {allocs:?}"
    );
    assert_eq!(dir.verify_invariants(), Ok(()));

    // Test set_limit_reclaim shrink -> empty -> regrow cleanly preserves invariants.
    let mut backend = MockSlabBackend {
        next_card: 500,
        next_va: 0x8_0000_0000,
    };
    let (s_half, _) = dir.set_limit_reclaim(CacheLimit::MaxMib(2048), &mut backend);
    assert!(s_half > 0);
    assert_eq!(dir.verify_invariants(), Ok(()));
    let (s_zero, mb_zero) = dir.set_limit_reclaim(CacheLimit::MaxMib(0), &mut backend);
    assert_eq!((s_zero, mb_zero), (0, 0));
    assert_eq!(dir.verify_invariants(), Ok(()));
    let (s_all, _) = dir.set_limit_reclaim(CacheLimit::All, &mut backend);
    assert_eq!(s_all, 4 * 8 * 64);
    assert_eq!(dir.verify_invariants(), Ok(()));
}

#[test]
fn frame_pool_word_boundary_differential_oracle_and_zero_alloc() {
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum OracleState {
        Free,
        Contig(u64),
        Sparse(u64),
        Kept(usize),
        Quarantined,
        Bad,
    }

    struct OraclePool {
        base_hpa: u64,
        frames: Vec<OracleState>,
        contig: [Option<(u64, usize, usize)>; 16],
        gen_num: u64,
        model_first: usize,
    }

    impl OraclePool {
        fn new(base_hpa: u64, total: usize) -> Self {
            Self {
                base_hpa,
                frames: vec![OracleState::Free; total],
                contig: [None; 16],
                gen_num: 0,
                model_first: 0,
            }
        }
        fn model_end(&self, used: usize) -> usize {
            (self.model_first + used.div_ceil(FRAME_2M)).min(self.frames.len())
        }
        fn place_models(&mut self) {
            let mut first = 0;
            let mut best = 0..0;
            for run in self
                .frames
                .split(|f| matches!(f, OracleState::Bad | OracleState::Quarantined))
            {
                if run.len() > best.len() {
                    best = first..first + run.len();
                }
                first += run.len() + 1;
            }
            self.model_first = best.start;
        }
        fn highest_run(&self, lo: usize, hi: usize, need: usize) -> Option<usize> {
            self.frames[lo..hi]
                .windows(need)
                .rposition(|w| w.iter().all(|s| *s == OracleState::Free))
                .map(|i| lo + i)
        }
        fn reserve_contig(
            &mut self,
            model_used: usize,
            frames_need: usize,
        ) -> Option<(usize, u64)> {
            let slot = self.contig.iter().position(Option::is_none)?;
            let mend = self.model_end(model_used);
            let start = self
                .highest_run(0, self.model_first, frames_need)
                .or_else(|| self.highest_run(mend, self.frames.len(), frames_need))?;
            self.gen_num += 1;
            let g = self.gen_num;
            for f in &mut self.frames[start..start + frames_need] {
                *f = OracleState::Contig(g);
            }
            self.contig[slot] = Some((g, start, frames_need));
            Some((slot, start as u64))
        }
        fn release_contig(&mut self, slot: usize) -> bool {
            let Some((g, start, count)) = self.contig[slot].take() else {
                return false;
            };
            for f in &mut self.frames[start..start + count] {
                if *f == OracleState::Contig(g) {
                    *f = OracleState::Free;
                }
            }
            true
        }
        fn alloc_sparse(&mut self, vm: u64, model_used: usize) -> Option<u64> {
            let mend = self.model_end(model_used);
            let idx = (0..self.model_first)
                .rfind(|&i| self.frames[i] == OracleState::Free)
                .or_else(|| {
                    (mend..self.frames.len()).rfind(|&i| self.frames[i] == OracleState::Free)
                })?;
            self.frames[idx] = OracleState::Sparse(vm);
            Some(self.base_hpa + (idx as u64) * (FRAME_2M as u64))
        }
        fn free_sparse(&mut self, vm: u64, hpa: u64) -> bool {
            let Some(off) = hpa.checked_sub(self.base_hpa) else {
                return false;
            };
            let idx = (off as usize) / FRAME_2M;
            if self.frames.get(idx) != Some(&OracleState::Sparse(vm)) {
                return false;
            }
            self.frames[idx] = OracleState::Free;
            true
        }
        fn keep_frames(&mut self, vm: u64, hpas: &[u64]) -> bool {
            let known = hpas.iter().all(|&hpa| {
                let Some(off) = hpa.checked_sub(self.base_hpa) else {
                    return false;
                };
                let idx = (off as usize) / FRAME_2M;
                matches!(
                    self.frames.get(idx),
                    Some(OracleState::Sparse(owner)) if *owner == vm
                ) || matches!(self.frames.get(idx), Some(OracleState::Kept(_)))
            });
            if known {
                for &hpa in hpas {
                    let idx = ((hpa - self.base_hpa) as usize) / FRAME_2M;
                    match &mut self.frames[idx] {
                        OracleState::Kept(n) => *n += 1,
                        s => *s = OracleState::Kept(1),
                    }
                }
            }
            known
        }
        fn release_kept(&mut self, hpas: &[u64]) -> usize {
            let mut freed = 0;
            for &hpa in hpas {
                let Some(off) = hpa.checked_sub(self.base_hpa) else {
                    continue;
                };
                let idx = (off as usize) / FRAME_2M;
                match self.frames.get(idx).copied() {
                    Some(OracleState::Kept(1)) => {
                        self.frames[idx] = OracleState::Free;
                        freed += 1;
                    }
                    Some(OracleState::Kept(n)) => {
                        self.frames[idx] = OracleState::Kept(n - 1);
                    }
                    _ => {}
                }
            }
            freed
        }
        fn release_all_sparse(&mut self, vm: u64) -> usize {
            let mut n = 0;
            for f in &mut self.frames {
                if *f == OracleState::Sparse(vm) {
                    *f = OracleState::Free;
                    n += 1;
                }
            }
            n
        }
        fn model_limit_bytes(&self) -> usize {
            let rel = self.frames[self.model_first..]
                .iter()
                .position(|s| *s != OracleState::Free)
                .unwrap_or(self.frames.len() - self.model_first);
            rel * FRAME_2M
        }
    }

    // Exercise exact 64-bit word boundaries: 63, 64, 65, 127, 128, 129, 256, 257 frames.
    for total in [1usize, 63, 64, 65, 127, 128, 129, 256, 257] {
        let base = 0x1_0000_0000u64;
        let mut pool = FramePool::new(base, total * FRAME_2M);
        let mut oracle = OraclePool::new(base, total);
        let mut live_leases: Vec<Option<cranos_runtime::frame_pool::ContiguousLease>> =
            vec![None; 16];
        let mut sparse_allocs: Vec<(u64, u64)> = Vec::new();
        let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ (total as u64);

        // Seed scattered Bad / Quarantined frames near word boundaries so model_first shifts.
        let mut kept_snapshots: Vec<Vec<u64>> = Vec::new();
        if total >= 20 {
            let bad_idx = (total / 4).max(1);
            let bad_hpa = base + (bad_idx as u64) * (FRAME_2M as u64);
            assert!(pool.retire_frame(bad_hpa, 0));
            oracle.frames[bad_idx] = OracleState::Bad;
            let q_idx = bad_idx.saturating_sub(2);
            if q_idx != bad_idx {
                let q_hpa = base + (q_idx as u64) * (FRAME_2M as u64);
                assert!(pool.quarantine_range(q_hpa, FRAME_2M));
                oracle.frames[q_idx] = OracleState::Quarantined;
            }
            pool.place_models();
            oracle.place_models();
            assert_eq!(pool.model_offset(), oracle.model_first * FRAME_2M);
        }

        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        for _step in 0..800 {
            let cur_limit = pool.model_limit_bytes();
            let max_frames = (cur_limit / FRAME_2M).min(total.min(32));
            let model_used = if max_frames == 0 {
                0
            } else {
                ((next_u64() as usize) % (max_frames * 2 + 1)) * (FRAME_2M / 2)
            }
            .min(cur_limit);
            match next_u64() % 8 {
                0 | 1 => {
                    let vm = (next_u64() % 12) + 1;
                    let got = pool.alloc_sparse_frame(SparseVmId(vm), model_used);
                    let want = oracle.alloc_sparse(vm, model_used);
                    assert_eq!(got, want, "sparse alloc mismatch at total={total}");
                    if let Some(hpa) = got {
                        sparse_allocs.push((vm, hpa));
                    }
                }
                2 => {
                    if !sparse_allocs.is_empty() {
                        let i = (next_u64() as usize) % sparse_allocs.len();
                        let (vm, hpa) = sparse_allocs.swap_remove(i);
                        assert_eq!(
                            pool.free_sparse_frame(SparseVmId(vm), hpa),
                            oracle.free_sparse(vm, hpa)
                        );
                    }
                }
                3 => {
                    let need_frames = ((next_u64() as usize) % 70) + 1;
                    let got = pool.reserve_contiguous(model_used, need_frames * FRAME_2M);
                    let want = oracle.reserve_contig(model_used, need_frames);
                    match (got, want) {
                        (Ok(lease), Some((slot, start))) => {
                            assert_eq!(lease.slot(), slot);
                            assert_eq!(lease.offset(), (start as usize) * FRAME_2M);
                            live_leases[slot] = Some(lease);
                        }
                        (Err(_), None) => {}
                        _ => panic!(
                            "contiguous reserve mismatch at total={total} need={need_frames}"
                        ),
                    }
                }
                4 => {
                    let slot = (next_u64() as usize) % 16;
                    if let Some(lease) = live_leases[slot].take() {
                        assert!(pool.release_contiguous(lease));
                        assert!(oracle.release_contig(slot));
                    }
                }
                5 => {
                    // Snapshot keep_frames on a VM's sparse pages.
                    let vm = (next_u64() % 12) + 1;
                    let hpas: Vec<u64> = sparse_allocs
                        .iter()
                        .filter(|&&(v, _)| v == vm)
                        .map(|&(_, h)| h)
                        .collect();
                    if !hpas.is_empty() {
                        assert_eq!(
                            pool.keep_frames(SparseVmId(vm), hpas.iter().copied()),
                            oracle.keep_frames(vm, &hpas)
                        );
                        sparse_allocs.retain(|&(v, _)| v != vm);
                        kept_snapshots.push(hpas);
                    }
                }
                6 => {
                    if !kept_snapshots.is_empty() {
                        let i = (next_u64() as usize) % kept_snapshots.len();
                        let hpas = kept_snapshots.swap_remove(i);
                        assert_eq!(
                            pool.release_kept(hpas.iter().copied()),
                            oracle.release_kept(&hpas)
                        );
                    }
                }
                _ => {
                    let vm = (next_u64() % 12) + 1;
                    assert_eq!(
                        pool.release_all_sparse(SparseVmId(vm)),
                        oracle.release_all_sparse(vm)
                    );
                    sparse_allocs.retain(|&(v, _)| v != vm);
                }
            }
            assert_eq!(pool.model_limit_bytes(), oracle.model_limit_bytes());
            assert_eq!(
                pool.free_frames(model_used),
                pool.free_frames_above(model_used)
            );
        }
    }

    // Degenerate / adversarial FramePool checks.
    let mut empty = FramePool::new(0x1000_0000, 1024);
    assert_eq!(empty.total_frames(), 0);
    assert_eq!(empty.model_limit_bytes(), 0);
    assert_eq!(empty.alloc_sparse_frame(SparseVmId(1), 0), None);
    assert!(!empty.retire_frame(0x1000_0000, 0));
    assert!(!empty.free_sparse_frame(SparseVmId(1), u64::MAX));
    assert!(!empty.quarantine_range(0x0000_1000, FRAME_2M));

    // Zero-alloc steady-state sparse/contiguous cycle on pre-populated pool.
    let mut hot = FramePool::new(0x4_0000_0000, 512 * FRAME_2M);
    let model_bytes = 64 * FRAME_2M;
    let vm = SparseVmId(42);
    let h0 = hot.alloc_sparse_frame(vm, model_bytes).unwrap();
    assert!(hot.free_sparse_frame(vm, h0));
    let allocs = measure_allocs(|| {
        for _ in 0..2_000 {
            let h = hot.alloc_sparse_frame(vm, model_bytes).unwrap();
            assert!(hot.free_sparse_frame(vm, h));
            let lease = hot.reserve_contiguous(model_bytes, 4 * FRAME_2M).unwrap();
            assert!(hot.release_contiguous(lease));
            black_box(hot.model_limit_bytes());
            black_box(hot.free_frames(model_bytes));
        }
    });
    assert_eq!(
        allocs,
        (0, 0, 0),
        "frame_pool hotpath allocated: {allocs:?}"
    );
}

#[test]
fn usb_ncm_zero_alloc_recycling_and_adversarial_probes() {
    let mut raw_params = [0u8; 28];
    raw_params[0..2].copy_from_slice(&28u16.to_le_bytes());
    raw_params[2..4].copy_from_slice(&0x0001u16.to_le_bytes());
    raw_params[4..8].copy_from_slice(&16384u32.to_le_bytes());
    raw_params[16..20].copy_from_slice(&16384u32.to_le_bytes());
    raw_params[20..22].copy_from_slice(&64u16.to_le_bytes());
    raw_params[22..24].copy_from_slice(&4u16.to_le_bytes());
    raw_params[24..26].copy_from_slice(&64u16.to_le_bytes());
    raw_params[26..28].copy_from_slice(&16u16.to_le_bytes());
    let params = NtbParams::parse(&raw_params).unwrap();

    let vr = Binding {
        instance: 1,
        surface: 7,
    };
    let mut bridge = UsbNetBridge::new();
    bridge.attach_device(0x2833, 0x5018, [0x02, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE]);
    assert!(bridge.open_lease(vr));

    // Warmup internal recycling pool to steady state (>= 4 buffers).
    let f1 = [0x11u8; 64];
    let f2 = [0x22u8; MAX_ETH_FRAME];
    let f3 = [0x33u8; 500];
    let f4 = [0x44u8; 900];
    for f in [&f1[..], &f2[..], &f3[..], &f4[..]] {
        assert_eq!(bridge.guest_send(vr, f), Some(f.len()));
    }
    let mut ntb = [0u8; 16384];
    let mut ntb_len = bridge
        .encode_next_ntb16(1, &params, 1024, &mut ntb)
        .unwrap();
    let mut rx_buf = [0u8; MAX_ETH_FRAME];
    for f in [&f1[..], &f2[..], &f3[..], &f4[..]] {
        bridge.push_from_usb(f);
    }
    for _ in 0..4 {
        assert!(bridge.guest_recv(vr, &mut rx_buf).unwrap() > 0);
    }

    // Prove zero heap allocations across steady-state VR guest TX/RX cycles.
    let allocs = measure_allocs(|| {
        for seq in 0..1_000u16 {
            assert_eq!(bridge.guest_send(vr, &f1), Some(f1.len()));
            assert_eq!(bridge.guest_send(vr, &f2), Some(f2.len()));
            ntb_len = bridge
                .encode_next_ntb16(seq, &params, 1024, &mut ntb)
                .unwrap();
            let mut decoded_bytes = 0usize;
            let count = decode_ntb16(&ntb[..ntb_len], |dg| decoded_bytes += dg.len()).unwrap();
            assert_eq!(count, 2);
            assert_eq!(decoded_bytes, f1.len() + f2.len());
            bridge.push_from_usb(&f1);
            bridge.push_from_usb(&f2);
            assert_eq!(bridge.guest_recv(vr, &mut rx_buf), Some(f1.len()));
            assert_eq!(bridge.guest_recv(vr, &mut rx_buf), Some(f2.len()));
        }
    });
    assert_eq!(
        allocs,
        (0, 0, 0),
        "usb_ncm guest steady-state allocated: {allocs:?}"
    );

    // Host zero-alloc path (`host_send`, `pop_for_usb_into`, `host_recv_into`).
    bridge.release_lease(vr);
    bridge.set_host_active(true);
    let mut usb_out = [0u8; MAX_ETH_FRAME];
    let mut host_in = [0u8; MAX_ETH_FRAME];
    let host_allocs = measure_allocs(|| {
        for _ in 0..1_000 {
            assert!(bridge.host_send(&f3));
            assert_eq!(bridge.pop_for_usb_into(&mut usb_out), Some(f3.len()));
            bridge.push_from_usb(&f4);
            assert_eq!(bridge.host_recv_into(&mut host_in), Some(f4.len()));
        }
    });
    assert_eq!(
        host_allocs,
        (0, 0, 0),
        "usb_ncm host steady-state allocated: {host_allocs:?}"
    );

    // Tight max_len alignment parity: padding pushes 2nd datagram just over `dst` capacity -> split cleanly.
    let exact_1st = encode_ntb16(&[&f1, &f1], 0, &params, 1024, &mut ntb).unwrap();
    bridge.host_send(&f1);
    bridge.host_send(&f1);
    let partial = bridge
        .encode_next_ntb16(0, &params, 1024, &mut ntb[..exact_1st - 1])
        .unwrap();
    let mut seen = Vec::new();
    assert_eq!(
        decode_ntb16(&ntb[..partial], |dg| seen.push(dg.to_vec())).unwrap(),
        1
    );
    let rest = bridge
        .encode_next_ntb16(1, &params, 1024, &mut ntb)
        .unwrap();
    assert_eq!(
        decode_ntb16(&ntb[..rest], |dg| seen.push(dg.to_vec())).unwrap(),
        1
    );
    assert_eq!(seen.len(), 2);

    // 500+ adversarial malformed / overflow NTB16 packets (0 panics!).
    let mut valid_ntb = [0u8; 512];
    let vlen = encode_ntb16(&[&f1], 7, &params, 512, &mut valid_ntb).unwrap();
    for i in 0..600usize {
        let mut pkt = valid_ntb[..vlen].to_vec();
        match i % 6 {
            0 => {
                let idx = i % pkt.len();
                pkt[idx] ^= (i as u8).wrapping_mul(37).max(1);
            }
            1 => pkt.truncate((i % vlen).min(vlen - 1)),
            2 => {
                // Zero block_len or oversized block_len.
                let val = if (i & 1) == 0 { 0u16 } else { u16::MAX };
                pkt[8..10].copy_from_slice(&val.to_le_bytes());
            }
            3 => {
                // Cyclic NDP self-pointer or overflow offset.
                let ndp = u16::from_le_bytes([pkt[10], pkt[11]]) as usize;
                if ndp + 8 <= pkt.len() {
                    pkt[ndp + 6..ndp + 8].copy_from_slice(&(ndp as u16).to_le_bytes());
                }
            }
            4 => {
                // Huge datagram index/len integer overflow probe.
                let ndp = u16::from_le_bytes([pkt[10], pkt[11]]) as usize;
                if ndp + 12 <= pkt.len() {
                    pkt[ndp + 8..ndp + 10].copy_from_slice(&0xFFF0u16.to_le_bytes());
                    pkt[ndp + 10..ndp + 12].copy_from_slice(&0xFFF0u16.to_le_bytes());
                }
            }
            _ => {
                // Truncated NTH16 / garbage config descriptor.
                let bad_cfg: &[u8] = &pkt[..i.min(pkt.len())];
                let _ = parse_ncm_config(bad_cfg);
                let _ = NtbParams::parse(bad_cfg);
            }
        }
        let res = decode_ntb16(&pkt, |_| {});
        if let Err(e) = res {
            assert!(matches!(
                e,
                NcmError::Truncated
                    | NcmError::BadNthSignature
                    | NcmError::BadHeaderLength
                    | NcmError::BadBlockLength
                    | NcmError::BadNdpOffset
                    | NcmError::BadNdpSignature
                    | NcmError::BadNdpLength
                    | NcmError::NdpChainTooDeep
                    | NcmError::DatagramOutOfBounds
            ));
        }
    }
}

#[test]
fn usb_adb_swar_zero_alloc_and_edge_parity() {
    fn naive_checksum(data: &[u8]) -> u32 {
        data.iter().fold(0u32, |a, &b| a.wrapping_add(u32::from(b)))
    }

    // Check every length 0..=600 (all alignments mod 8 & remainders).
    let mut pattern: Vec<u8> = (0..4200usize)
        .map(|i| ((i * 73 + 19) & 0xFF) as u8)
        .collect();
    for len in 0..=600 {
        for off in 0..8 {
            assert_eq!(
                adb_checksum(&pattern[off..off + len]),
                naive_checksum(&pattern[off..off + len]),
                "adb_checksum mismatch len={len} off={off}"
            );
        }
    }
    // Check maximum-byte (0xFF) boundary right across the 255-word SWAR block (2040 bytes).
    pattern.fill(0xFF);
    for len in 2030..=2060 {
        assert_eq!(
            adb_checksum(&pattern[..len]),
            naive_checksum(&pattern[..len])
        );
    }
    for len in 4075..=4095 {
        assert_eq!(
            adb_checksum(&pattern[..len]),
            naive_checksum(&pattern[..len])
        );
    }
    let huge_ff = vec![0xFFu8; 65_536];
    assert_eq!(adb_checksum(&huge_ff), naive_checksum(&huge_ff));

    // Base64 parity across 0..=96 bytes, whitespace, padding, and invalid inputs.
    let mut b64_s = String::with_capacity(256);
    let mut b64_raw = Vec::with_capacity(256);
    for len in 0..=96usize {
        let src: Vec<u8> = (0..len).map(|i| ((i * 41 + 3) & 0xFF) as u8).collect();
        base64_encode_into(&src, &mut b64_s);
        assert_eq!(b64_s, base64_encode(&src));
        base64_decode_into(b64_s.as_bytes(), &mut b64_raw).unwrap();
        assert_eq!(b64_raw, src);
        assert_eq!(base64_decode(b64_s.as_bytes()).unwrap(), src);
    }
    let spaced_b64 = b"  SGVs \t bG8s \r\n IHdv \x0b cmxk \x0c IQ==  ";
    base64_decode_into(spaced_b64, &mut b64_raw).unwrap();
    assert_eq!(&b64_raw, b"Hello, world!");
    assert!(base64_decode_into(b"SGVs=G8=", &mut b64_raw).is_err());
    assert!(base64_decode_into(b"SGVsbG8", &mut b64_raw).is_err());
    assert!(base64_decode_into(b"SGV$bG8=", &mut b64_raw).is_err());

    // Sync send/data/status + RSA pubkey parity.
    let mut sync_buf = Vec::with_capacity(SYNC_DATA_MAX + 16);
    for mode in [0u32, 1, 0o100644, 0o040755, u32::MAX] {
        encode_sync_send_into("/data/local/tmp/test.bin", mode, &mut sync_buf);
        assert_eq!(sync_buf, encode_sync_send("/data/local/tmp/test.bin", mode));
    }
    encode_sync_data_into(b"chunk-payload", &mut sync_buf).unwrap();
    assert_eq!(sync_buf, encode_sync_data(b"chunk-payload").unwrap());
    assert!(encode_sync_data_into(&huge_ff, &mut sync_buf).is_ok());
    let too_big = vec![0xAAu8; SYNC_DATA_MAX + 1];
    assert!(encode_sync_data_into(&too_big, &mut sync_buf).is_err());
    assert!(parse_sync_status(b"OKAY\x00\x00\x00\x00").is_ok());
    assert!(parse_sync_status(b"FAIL\x04\x00\x00\x00oops").is_err());

    let mut modulus = vec![0u8; 258];
    modulus[2] = 0xC1;
    modulus[257] = 0x9F;
    let mut rsa_buf = Vec::with_capacity(1024);
    encode_android_rsa_pubkey_into(&modulus, 65_537, "dev@host", &mut rsa_buf).unwrap();
    assert_eq!(
        rsa_buf,
        encode_android_rsa_pubkey(&modulus, 65_537, "dev@host").unwrap()
    );
    modulus[257] = 0x9E; // even modulus rejected
    assert!(encode_android_rsa_pubkey_into(&modulus, 65_537, "dev@host", &mut rsa_buf).is_err());
    assert!(encode_android_rsa_pubkey_into(&[0u8; 256], 65_537, "x", &mut rsa_buf).is_err());

    // UTF-16LE USB string descriptor parity (trimmed nulls/whitespace, emoji surrogate pair, bad descriptors).
    let utf16_cases: &[(&[u8], Option<&str>)] = &[
        (&[], None),
        (&[4, 2, b'A', 0], None),
        (&[1, 3, b'A', 0], None),
        (&[6, 3, 0, 0, 0x20, 0], None),
        (
            &[
                14, 3, 0, 0, b' ', 0, b'A', 0, 0x3D, 0xD8, 0x00, 0xDE, b' ', 0,
            ],
            Some("A\u{1F600}"),
        ),
        (&[10, 3, b'Q', 0, b'3', 0, 0, 0, b' ', 0], Some("Q3\0")),
        (&[10, 3, 0, 0, b'Q', 0, b'3', 0, 0, 0], Some("Q3")),
    ];
    let mut s_into = String::with_capacity(64);
    for &(raw, expect) in utf16_cases {
        assert_eq!(parse_usb_string_utf16le(raw).as_deref(), expect);
        let ok = parse_usb_string_utf16le_into(raw, &mut s_into);
        assert_eq!(ok.then_some(s_into.as_str()), expect);
    }

    // Zero-alloc steady-state proof for ALL `usb_adb` hot helpers.
    modulus[257] = 0x9F;
    let desc = [
        14u8, 3, 0, 0, b' ', 0, b'Q', 0, b'3', 0, 0x3D, 0xD8, 0x00, 0xDE,
    ];
    let allocs = measure_allocs(|| {
        for i in 0..1_000u32 {
            let sum = adb_checksum(&pattern[..2048]);
            black_box(sum);
            let hdr = AdbHeader::for_payload(A_WRTE, 1, 2, &pattern[..256]);
            let mut hdr_raw = [0u8; ADB_HEADER_BYTES];
            hdr.encode_into(&mut hdr_raw);
            let _ = AdbHeader::decode(&hdr_raw, 262_144).unwrap();
            base64_encode_into(&pattern[..64], &mut b64_s);
            base64_decode_into(b64_s.as_bytes(), &mut b64_raw).unwrap();
            encode_sync_send_into("/data/local/tmp/file.bin", 0o644 + i, &mut sync_buf);
            encode_sync_data_into(&pattern[..1024], &mut sync_buf).unwrap();
            assert!(parse_usb_string_utf16le_into(&desc, &mut s_into));
            if (i & 31) == 0 {
                encode_android_rsa_pubkey_into(&modulus[2..], 65_537, "dev@host", &mut rsa_buf)
                    .unwrap();
            }
        }
    });
    assert_eq!(allocs, (0, 0, 0), "usb_adb hotpath allocated: {allocs:?}");
}
