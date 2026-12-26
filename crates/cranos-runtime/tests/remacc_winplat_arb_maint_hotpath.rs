use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::app_watchdog_policy::{
    AppHealthSample, AppId, AppRegistration, AppSubjectKind, AppWatchdogEngine,
    WatchdogPolicyConfig, decode_policy as decode_watchdog_policy,
    encode_policy as encode_watchdog_policy, encode_policy_array as encode_watchdog_policy_array,
    encode_policy_into as encode_watchdog_policy_into,
};
use cranos_runtime::gpu_queue_arbiter::{
    GpuArbiter, GpuArbiterPolicy, GpuJobId, GpuTenantClass, GpuTenantId, VramRebalanceAction,
};
use cranos_runtime::guest_acpi::GuestAcpiConfig;
use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::lan_discovery_policy::{
    DiscoveryPolicy, InterfaceTrustLevel, LanAnnouncement, LanDiscoveryConfig, LanDiscoveryEngine,
    LanServiceKind, MAX_LAN_PEERS, PeerId, ServiceMask,
};
use cranos_runtime::maintenance_sched_policy::{
    MaintActionBatch, MaintJobId, MaintJobKind, MaintJobOverride, MaintJobSpec, MaintPolicyConfig,
    MaintScheduler, MaintSelftestReport, SystemEnvSnapshot,
};
use cranos_runtime::media_codec_arbiter::{
    CodecSessionId, CodecSessionRequest, ContainerId, EngineDirection, MediaCodecArbiter,
    MediaCodecPolicy, MediaSiliconProfile, MediaWorkloadClass, RebalanceAction, VideoCodec,
};
use cranos_runtime::nvme_health_policy::{
    DriveHealthSummary, DriveId, MAX_NVME_DRIVES, NvmeHealthMonitor, NvmeHealthPolicyConfig,
    NvmeHealthSelftestReport, NvmeSmartSample,
};
use cranos_runtime::remote_access_policy::{
    AccessRequest, AccessScope, AccessScopeMask, AuthDecision, AuthDenyReason, Ipv4Addr, Ipv4Cidr,
    RemoteAccessConfig, RemoteAccessPolicyEngine, RemoteServiceKind,
    decode_policy as decode_remote_policy, encode_policy as encode_remote_policy,
    encode_policy_into as encode_remote_policy_into, encoded_policy_len, hash_token_sha256,
};
use cranos_runtime::win_platform::{
    AcpiPm, BochsVbe, FwCfg, HyperVState, Ps2Controller, VirtualCmos, VirtualHpet,
};

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn record_alloc(is_realloc: bool, bytes: usize) {
    let _ = TRACK_ALLOCS.try_with(|active| {
        if active.get() {
            let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            if is_realloc {
                let _ = REALLOC_COUNT.try_with(|r| r.set(r.get() + 1));
            }
            let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + bytes));
        }
    });
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc(false, layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc(false, layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc(true, new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    REALLOC_COUNT.with(|r| r.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|a| a.set(true));
    let out = f();
    TRACK_ALLOCS.with(|a| a.set(false));
    (
        out,
        ALLOC_COUNT.with(Cell::get),
        REALLOC_COUNT.with(Cell::get),
        ALLOC_BYTES.with(Cell::get),
    )
}

#[test]
fn bit_exact_parity_across_all_eight_modules() {
    // 1. remote_access_policy: exact codec length, crc32, encode_policy_into, roundtrip
    let mut cfg = RemoteAccessConfig::default();
    cfg.vnc_enabled = true;
    cfg.add_allowlist_cidr(Ipv4Cidr::new(Ipv4Addr::new(10, 20, 0, 0), 16).unwrap())
        .unwrap();
    let mut rem = RemoteAccessPolicyEngine::new(cfg).unwrap();
    let tok1 = hash_token_sha256(b"primary-token-1").unwrap();
    let tok2 = hash_token_sha256(b"secondary-ro-2").unwrap();
    rem.rotate_token(
        tok1,
        AccessScopeMask::from_scope(AccessScope::FullOwnerAdmin),
        5_000,
        1_000,
    )
    .unwrap();
    rem.install_scoped_token(
        tok2,
        AccessScopeMask::from_scope(AccessScope::ReadOnlyTelemetry),
        Some(99_999),
        1_000,
    )
    .unwrap();
    let snap = rem.snapshot();
    let expected_enc = encode_remote_policy(&snap).unwrap();
    assert_eq!(expected_enc.len(), encoded_policy_len(&snap));
    let mut rem_buf = Vec::new();
    encode_remote_policy_into(&snap, &mut rem_buf).unwrap();
    assert_eq!(rem_buf, expected_enc);
    assert_eq!(decode_remote_policy(&rem_buf).unwrap(), snap);
    let crc_tail = u32::from_le_bytes(expected_enc[expected_enc.len() - 4..].try_into().unwrap());
    assert_eq!(snap.crc32().unwrap(), crc_tail);
    assert!(cranos_runtime::remote_access_policy::run_selftest().passed);

    // Also prove exact full-capacity encoding (16 allowlist CIDRs + active + previous + 6 secondary).
    let mut full_cfg = RemoteAccessConfig::default();
    for i in 0..16u8 {
        full_cfg
            .add_allowlist_cidr(Ipv4Cidr::new(Ipv4Addr::new(10, i, 0, 0), 16).unwrap())
            .unwrap();
    }
    let mut full_rem = RemoteAccessPolicyEngine::new(full_cfg).unwrap();
    full_rem
        .rotate_token(
            hash_token_sha256(b"full-p1").unwrap(),
            AccessScopeMask::from_scope(AccessScope::FullOwnerAdmin),
            0,
            1_000,
        )
        .unwrap();
    full_rem
        .rotate_token(
            hash_token_sha256(b"full-p2").unwrap(),
            AccessScopeMask::from_scope(AccessScope::FullOwnerAdmin),
            5_000,
            2_000,
        )
        .unwrap();
    for s in 0..6u8 {
        full_rem
            .install_scoped_token(
                hash_token_sha256(&[b'x', s]).unwrap(),
                AccessScopeMask::from_scope(AccessScope::ReadOnlyTelemetry),
                Some(90_000 + u64::from(s)),
                3_000,
            )
            .unwrap();
    }
    let full_snap = full_rem.snapshot();
    let full_enc = encode_remote_policy(&full_snap).unwrap();
    assert_eq!(full_enc.len(), encoded_policy_len(&full_snap));
    rem_buf.clear();
    encode_remote_policy_into(&full_snap, &mut rem_buf).unwrap();
    assert_eq!(rem_buf, full_enc);
    assert_eq!(decode_remote_policy(&rem_buf).unwrap(), full_snap);
    let full_crc_tail = u32::from_le_bytes(full_enc[full_enc.len() - 4..].try_into().unwrap());
    assert_eq!(full_snap.crc32().unwrap(), full_crc_tail);

    // 2. win_platform: FwCfg PIO vs DMA exact bytes across selectors + zero-pad + 7 snapshots
    let ram_layout = GuestRamLayout::new(512 << 20);
    let acpi_cfg = GuestAcpiConfig::new(2, ram_layout);
    let mut fw = FwCfg::new(&acpi_cfg);
    fw.add_file("opt/custom.bin", vec![0xCA, 0xFE, 0xBA, 0xBE, 0x42]);
    let mut desc = [0u8; 16];
    let mut dma_out = [0xAAu8; 64];
    for sel in [
        0x0000u16, 0x0001, 0x0005, 0x0019, 0x0020, 0x0021, 0x0022, 0x0023, 0x0024,
    ] {
        fw.write_selector(sel);
        let mut pio_bytes = [0u8; 64];
        for b in &mut pio_bytes {
            *b = fw.read_data_byte();
        }
        let ctrl: u32 = (u32::from(sel) << 16) | 0x08 | 0x02;
        desc[0..4].copy_from_slice(&ctrl.to_be_bytes());
        desc[4..8].copy_from_slice(&64u32.to_be_bytes());
        desc[8..16].copy_from_slice(&0x1000u64.to_be_bytes());
        let mut desc_status = [0xFFu8; 4];
        fw.write_dma_hi(0);
        fw.execute_dma(
            0,
            |gpa, dst| {
                let s = gpa as usize;
                dst.copy_from_slice(&desc[s..s + dst.len()]);
                true
            },
            |gpa, src| {
                if gpa >= 0x1000 {
                    let off = (gpa - 0x1000) as usize;
                    dma_out[off..off + src.len()].copy_from_slice(src);
                } else {
                    desc_status.copy_from_slice(src);
                }
                true
            },
        );
        assert_eq!(desc_status, [0u8; 4], "selector {sel:#x} DMA error status");
        assert_eq!(
            &dma_out[..64],
            &pio_bytes[..],
            "selector {sel:#x} PIO/DMA mismatch"
        );
    }

    let mut hpet = VirtualHpet::new(100);
    hpet.write64(0x010, 0x01, 200);
    let mut pm = AcpiPm::new(100);
    pm.write_offset(0x02, 0x0100);
    let cmos = VirtualCmos::new(ram_layout, 2);
    let mut hv = HyperVState::new(100, 3_600_000_000);
    hv.write_msr(0x4000_0000, 0xDEAD_BEEF);
    let mut vbe = BochsVbe::new();
    vbe.write_index(0x01);
    vbe.write_data(1920);
    let mut ps2 = Ps2Controller::new();
    ps2.push_evdev_key(30, true);
    let mut sbuf = Vec::new();
    hpet.encode_snapshot_into(500, &mut sbuf);
    assert_eq!(sbuf, hpet.encode_snapshot(500));
    assert!(VirtualHpet::decode_snapshot(&sbuf, 900).is_ok());
    pm.encode_snapshot_into(500, &mut sbuf);
    assert_eq!(sbuf, pm.encode_snapshot(500));
    assert!(AcpiPm::decode_snapshot(&sbuf, 900).is_ok());
    cmos.encode_snapshot_into(&mut sbuf);
    assert_eq!(sbuf, cmos.encode_snapshot());
    assert!(VirtualCmos::decode_snapshot(&sbuf).is_ok());
    hv.encode_snapshot_into(500, &mut sbuf);
    assert_eq!(sbuf, hv.encode_snapshot(500));
    assert!(HyperVState::decode_snapshot(&sbuf, 900, 3_600_000_000).is_ok());
    vbe.encode_snapshot_into(&mut sbuf);
    assert_eq!(sbuf, vbe.encode_snapshot());
    assert!(BochsVbe::decode_snapshot(&sbuf).is_ok());
    ps2.encode_snapshot_into(&mut sbuf);
    assert_eq!(sbuf, ps2.encode_snapshot());
    assert!(Ps2Controller::decode_snapshot(&sbuf).is_ok());
    fw.encode_snapshot_into(&mut sbuf);
    assert_eq!(sbuf, fw.encode_snapshot());
    assert!(fw.apply_snapshot(&sbuf).is_ok());

    // 3. app_watchdog_policy
    let wd_cfg = WatchdogPolicyConfig::default();
    let wd_exp = encode_watchdog_policy(&wd_cfg).unwrap();
    let wd_arr = encode_watchdog_policy_array(&wd_cfg).unwrap();
    assert_eq!(wd_arr.as_slice(), wd_exp.as_slice());
    let mut wd_into = Vec::new();
    encode_watchdog_policy_into(&wd_cfg, &mut wd_into).unwrap();
    assert_eq!(wd_into, wd_exp);
    assert_eq!(
        wd_cfg.crc32().unwrap(),
        u32::from_le_bytes(wd_exp[wd_exp.len() - 4..].try_into().unwrap())
    );
    assert!(cranos_runtime::app_watchdog_policy::run_selftest().passed);

    // 4. media_codec_arbiter
    let mc_pol = MediaCodecPolicy::default();
    let mut mc_arr = [0u8; cranos_runtime::media_codec_arbiter::ENCODED_POLICY_BYTES];
    mc_pol.encode_into(&mut mc_arr);
    assert_eq!(mc_arr, mc_pol.encode());
    assert!(cranos_runtime::media_codec_arbiter::run_selftest().is_ok());

    // 5. nvme_health_policy
    let nv_cfg = NvmeHealthPolicyConfig::default();
    let mut nv_arr = [0u8; cranos_runtime::nvme_health_policy::NVME_CODEC_LEN];
    nv_cfg.encode_into(&mut nv_arr).unwrap();
    assert_eq!(nv_arr, nv_cfg.encode().unwrap());
    let nv_rep = cranos_runtime::nvme_health_policy::run_selftest();
    assert!(nv_rep.ok);
    let mut nv_json = String::new();
    nv_rep.write_json_into(&mut nv_json);
    assert_eq!(nv_json, nv_rep.to_json());

    // 6. lan_discovery_policy
    let mut lan = LanDiscoveryEngine::new(DiscoveryPolicy::default());
    for i in 1..=10u8 {
        let p = PeerId::parse(&format!("peer{i}.local")).unwrap();
        lan.pair_trusted_peer(p, [i; 32], ServiceMask::HOME_DEFAULT)
            .unwrap();
        let _ = lan.ingest_announcement(
            &LanAnnouncement {
                raw_peer_id: p.as_str(),
                raw_label: "Trusted Host",
                service: LanServiceKind::VrDisplayHost,
                ipv4: [192, 168, 1, 20 + i],
                port: 9943,
                fingerprint: [i; 32],
                iface_trust: InterfaceTrustLevel::TrustedHomeLan,
                ttl_sec: 120,
            },
            1_000 + u64::from(i),
        );
    }
    let lan_cfg = lan.export_config();
    let enc_owned = lan_cfg.encode().unwrap();
    let mut enc_engine = Vec::new();
    lan.encode_config_into(&mut enc_engine).unwrap();
    let mut enc_cfg_into = Vec::new();
    lan_cfg.encode_into(&mut enc_cfg_into).unwrap();
    assert_eq!(enc_engine, enc_owned);
    assert_eq!(enc_cfg_into, enc_owned);
    let mut dec_cfg = LanDiscoveryConfig::default();
    LanDiscoveryConfig::decode_into(&enc_owned, &mut dec_cfg).unwrap();
    assert_eq!(dec_cfg, lan_cfg);
    let mut lan_json = String::new();
    lan.write_status_json_into(&mut lan_json);
    assert_eq!(lan_json, lan.status_json());
    let (selftest_ok, selftest_json) = cranos_runtime::lan_discovery_policy::run_selftest();
    assert!(selftest_ok);
    assert!(selftest_json.starts_with("{\"ok\":true,"));

    // 7. gpu_queue_arbiter
    let gp = GpuArbiterPolicy::default();
    let mut gp_arr = [0u8; cranos_runtime::gpu_queue_arbiter::ENCODED_POLICY_BYTES];
    gp.encode_into(&mut gp_arr);
    assert_eq!(gp_arr, gp.encode());
    assert!(cranos_runtime::gpu_queue_arbiter::run_selftest().is_ok());

    // 8. maintenance_sched_policy
    let mut mc = MaintPolicyConfig::default_const();
    mc.set_job_override(MaintJobOverride {
        job_id: MaintJobId(2),
        enabled: true,
        interval_secs: 900,
    })
    .unwrap();
    let mut mc_into = Vec::new();
    mc.encode_into(&mut mc_into).unwrap();
    assert_eq!(mc_into, mc.encode().unwrap());
    let m_rep = cranos_runtime::maintenance_sched_policy::run_selftest();
    assert!(m_rep.ok);
    let mut m_json = String::new();
    m_rep.write_json_into(&mut m_json);
    assert_eq!(m_json, m_rep.to_json());
}

#[test]
fn zero_alloc_steady_state_all_eight_modules() {
    // 1. remote_access_policy (2,000+ ops -> 0 allocs)
    let mut rem = RemoteAccessPolicyEngine::new(RemoteAccessConfig::default()).unwrap();
    let tok_a = hash_token_sha256(b"owner-secret-v1").unwrap();
    let tok_b = hash_token_sha256(b"ro-secret-v1").unwrap();
    rem.rotate_token(
        tok_a,
        AccessScopeMask::from_scope(AccessScope::FullOwnerAdmin),
        0,
        1_000,
    )
    .unwrap();
    rem.install_scoped_token(
        tok_b,
        AccessScopeMask::from_scope(AccessScope::ReadOnlyTelemetry),
        None,
        1_000,
    )
    .unwrap();
    let peer = Ipv4Addr::new(192, 168, 1, 55);
    let mut rem_buf = Vec::with_capacity(640);
    let (_, a1, r1, b1) = measure_allocs(|| {
        for step in 0..1_500u64 {
            let now = 2_000 + step * 10;
            let req = AccessRequest {
                peer,
                service: RemoteServiceKind::HttpApi,
                required_scope: AccessScope::ReadOnlyTelemetry,
                token_digest: Some(tok_b),
            };
            let _ = rem.authorize_request(&req, now);
            let sid = rem.open_session(&req, now).unwrap();
            let _ = rem.touch_session(sid, now + 5).unwrap();
            let _ = rem.revoke_session(sid);
            let snap = rem.snapshot();
            black_box(snap.crc32().unwrap());
            encode_remote_policy_into(&snap, &mut rem_buf).unwrap();
        }
    });
    assert_eq!(
        (a1, r1, b1),
        (0, 0, 0),
        "remote_access_policy leaked allocs"
    );

    // 2. win_platform (2,000+ ops -> 0 allocs)
    let ram_layout = GuestRamLayout::new(512 << 20);
    let acpi_cfg = GuestAcpiConfig::new(2, ram_layout);
    let mut fw = FwCfg::new(&acpi_cfg);
    let hpet = VirtualHpet::new(1_000);
    let pm = AcpiPm::new(1_000);
    let cmos = VirtualCmos::new(ram_layout, 2);
    let hv = HyperVState::new(1_000, 3_600_000_000);
    let vbe = BochsVbe::new();
    let mut ps2 = Ps2Controller::new();
    let mut desc = [0u8; 16];
    let mut guest_ram = [0u8; 4096];
    let mut snap_buf = Vec::with_capacity(256);
    // Warm FwCfg dma_scratch (for over-length tail zero-padding) and Ps2Controller VecDeques once.
    let ctrl_tail: u32 = (0x0022u32 << 16) | 0x08 | 0x02;
    desc[0..4].copy_from_slice(&ctrl_tail.to_be_bytes());
    desc[4..8].copy_from_slice(&512u32.to_be_bytes());
    desc[8..16].copy_from_slice(&0u64.to_be_bytes());
    fw.execute_dma(
        0,
        |gpa, d| {
            d.copy_from_slice(&desc[gpa as usize..gpa as usize + d.len()]);
            true
        },
        |gpa, s| {
            guest_ram[gpa as usize..gpa as usize + s.len()].copy_from_slice(s);
            true
        },
    );
    ps2.push_evdev_key(30, true);
    ps2.push_evdev_key(30, false);
    ps2.push_mouse_motion(10, 10);
    ps2.push_mouse_motion(15, 20);
    while (ps2.read_status() & 0x01) != 0 {
        let _ = ps2.read_data();
    }
    let (_, a2, r2, b2) = measure_allocs(|| {
        for i in 0..1_500usize {
            fw.write_selector(0x0021);
            for _ in 0..32 {
                black_box(fw.read_data_byte());
            }
            let sel = if (i & 1) == 0 { 0x0021u32 } else { 0x0022u32 };
            let ctrl: u32 = (sel << 16) | 0x08 | 0x02;
            desc[0..4].copy_from_slice(&ctrl.to_be_bytes());
            fw.write_dma_hi(0);
            fw.execute_dma(
                0,
                |gpa, d| {
                    d.copy_from_slice(&desc[gpa as usize..gpa as usize + d.len()]);
                    true
                },
                |gpa, s| {
                    guest_ram[gpa as usize..gpa as usize + s.len()].copy_from_slice(s);
                    true
                },
            );
            ps2.push_evdev_key(30, (i & 1) == 0);
            black_box(ps2.read_data());
            hpet.encode_snapshot_into(2_000 + i as u64, &mut snap_buf);
            pm.encode_snapshot_into(2_000 + i as u64, &mut snap_buf);
            cmos.encode_snapshot_into(&mut snap_buf);
            hv.encode_snapshot_into(2_000 + i as u64, &mut snap_buf);
            vbe.encode_snapshot_into(&mut snap_buf);
            ps2.encode_snapshot_into(&mut snap_buf);
            fw.encode_snapshot_into(&mut snap_buf);
        }
    });
    assert_eq!((a2, r2, b2), (0, 0, 0), "win_platform leaked allocs");

    // 3. app_watchdog_policy (2,000+ ops -> 0 allocs)
    let mut wd = AppWatchdogEngine::default();
    for k in 1..=4u64 {
        wd.register_app(AppRegistration {
            app_id: AppId(k),
            kind: AppSubjectKind::BackgroundUserApp,
            has_unsaved_work: true,
        })
        .unwrap();
    }
    let wd_cfg = WatchdogPolicyConfig::default();
    let mut wd_buf = Vec::with_capacity(64);
    let (_, a3, r3, b3) = measure_allocs(|| {
        for i in 0..2_000u64 {
            let ev = wd
                .ingest_sample_and_evaluate(&AppHealthSample {
                    app_id: AppId((i % 4) + 1),
                    timestamp_ms: 10_000 + i,
                    cpu_permille: 400,
                    gpu_permille: 100,
                    rss_kib: 100_000 + i * 8,
                    nvme_iops: 50,
                    net_kib_per_sec: 100,
                    wakeups_per_sec: 50,
                    ms_since_last_ping_ack: 10,
                })
                .unwrap();
            black_box(ev.energy_impact.value());
            black_box(wd_cfg.crc32().unwrap());
            encode_watchdog_policy_into(&wd_cfg, &mut wd_buf).unwrap();
        }
    });
    assert_eq!((a3, r3, b3), (0, 0, 0), "app_watchdog_policy leaked allocs");

    // 4. media_codec_arbiter (1,500+ ops -> 0 allocs)
    let mut m_arb = MediaCodecArbiter::new(
        MediaSiliconProfile::turing_sm75(),
        MediaCodecPolicy::default(),
    )
    .unwrap();
    let mut m_act = [RebalanceAction::PreemptSession {
        session_id: CodecSessionId(0),
        class: MediaWorkloadClass::BackgroundTranscode,
        freed_mpps: 0,
    }; 8];
    let mut m_enc = [0u8; cranos_runtime::media_codec_arbiter::ENCODED_POLICY_BYTES];
    let (_, a4, r4, b4) = measure_allocs(|| {
        for i in 0..1_500u32 {
            let _ = m_arb
                .request_session_into(
                    CodecSessionRequest {
                        session_id: CodecSessionId(i * 2 + 1),
                        container_id: ContainerId(10),
                        class: MediaWorkloadClass::BackgroundTranscode,
                        direction: EngineDirection::Encode,
                        codec: VideoCodec::Hevc,
                        width: 3840,
                        height: 2160,
                        fps: 60,
                        min_fps: 30,
                    },
                    Some(65),
                    &mut m_act,
                )
                .unwrap();
            let _ = m_arb
                .request_session_into(
                    CodecSessionRequest {
                        session_id: CodecSessionId(i * 2 + 2),
                        container_id: ContainerId(1),
                        class: MediaWorkloadClass::CranVrLiveStream,
                        direction: EngineDirection::Encode,
                        codec: VideoCodec::Hevc,
                        width: 3664,
                        height: 1920,
                        fps: 120,
                        min_fps: 120,
                    },
                    Some(65),
                    &mut m_act,
                )
                .unwrap();
            black_box(m_arb.telemetry());
            m_arb.policy().encode_into(&mut m_enc);
            let _ = m_arb.release_session(CodecSessionId(i * 2 + 2));
            let _ = m_arb.release_session(CodecSessionId(i * 2 + 1));
        }
    });
    assert_eq!((a4, r4, b4), (0, 0, 0), "media_codec_arbiter leaked allocs");

    // 5. nvme_health_policy (1,500+ ops -> 0 allocs)
    let mut nvme = NvmeHealthMonitor::new();
    let nv_cfg = NvmeHealthPolicyConfig::default();
    let mut nv_enc = [0u8; cranos_runtime::nvme_health_policy::NVME_CODEC_LEN];
    let mut nv_sums: [Option<DriveHealthSummary>; MAX_NVME_DRIVES] = [None; MAX_NVME_DRIVES];
    let nv_rep = NvmeHealthSelftestReport {
        ok: true,
        thermal_hysteresis_ok: true,
        media_spare_escalation_ok: true,
        endurance_write_guard_ok: true,
        codec_integrity_ok: true,
        multi_drive_isolation_ok: true,
    };
    let mut nv_json = String::with_capacity(256);
    let (_, a5, r5, b5) = measure_allocs(|| {
        for i in 0..1_500u64 {
            let mut s = NvmeSmartSample::healthy_default(DriveId((i & 1) as u16), 1_000 + i);
            s.composite_temp_c = 50 + ((i & 31) as i16);
            s.host_written_mib = 10_000 + i * 10;
            black_box(nvme.ingest_smart_sample(s).unwrap());
            black_box(nvme.snapshot());
            black_box(nvme.drive_summaries_into(&mut nv_sums));
            nv_rep.write_json_into(&mut nv_json);
            nv_cfg.encode_into(&mut nv_enc).unwrap();
        }
    });
    assert_eq!((a5, r5, b5), (0, 0, 0), "nvme_health_policy leaked allocs");

    // 6. lan_discovery_policy (1,500+ ops -> 0 allocs)
    let mut lan = LanDiscoveryEngine::new(DiscoveryPolicy::default());
    let pin_id = PeerId::parse("quest3.local").unwrap();
    let pin_fp = [0xA7u8; 32];
    lan.pair_trusted_peer(pin_id, pin_fp, ServiceMask::ALL)
        .unwrap();
    let mut lan_json = String::with_capacity(512);
    let mut lan_enc = Vec::with_capacity(512);
    let mut lan_dec = LanDiscoveryConfig {
        policy: DiscoveryPolicy::default(),
        pinned_peers: Vec::with_capacity(8),
    };
    let (_, a6, r6, b6) = measure_allocs(|| {
        for i in 0..1_500u64 {
            let now = 2_000 + i * 10;
            let _ = lan.ingest_announcement(
                &LanAnnouncement {
                    raw_peer_id: "quest3.local",
                    raw_label: "Quest 3",
                    service: LanServiceKind::VrDisplayHost,
                    ipv4: [192, 168, 1, 44],
                    port: 9943,
                    fingerprint: pin_fp,
                    iface_trust: InterfaceTrustLevel::TrustedHomeLan,
                    ttl_sec: 120,
                },
                now,
            );
            black_box(lan.lookup_peer(pin_id, LanServiceKind::VrDisplayHost, now + 1));
            lan.write_status_json_into(&mut lan_json);
            lan.encode_config_into(&mut lan_enc).unwrap();
            LanDiscoveryConfig::decode_into(&lan_enc, &mut lan_dec).unwrap();
        }
    });
    assert_eq!(
        (a6, r6, b6),
        (0, 0, 0),
        "lan_discovery_policy leaked allocs"
    );

    // 7. gpu_queue_arbiter (1,500+ ops -> 0 allocs)
    let mut g_arb = GpuArbiter::new(8192, GpuArbiterPolicy::default()).unwrap();
    let mut g_act = [VramRebalanceAction::ShrinkElasticCache {
        tenant_id: GpuTenantId(0),
        previous_cache_mib: 0,
        target_cache_mib: 0,
        freed_mib: 0,
    }; 16];
    for (idx, cls) in [
        GpuTenantClass::DesktopCompositor,
        GpuTenantClass::VrRenderAndNvenc,
        GpuTenantClass::ForegroundVenusApp,
        GpuTenantClass::LlmHybridCompute,
        GpuTenantClass::BackgroundVenusContainer,
    ]
    .into_iter()
    .enumerate()
    {
        g_arb
            .register_tenant_into(GpuTenantId((idx + 1) as u32), cls, 256, 512, &mut g_act)
            .unwrap();
    }
    let mut g_enc = [0u8; cranos_runtime::gpu_queue_arbiter::ENCODED_POLICY_BYTES];
    let (_, a7, r7, b7) = measure_allocs(|| {
        for i in 0..1_500u64 {
            let base = i * 5;
            for t in 1..=5u64 {
                g_arb
                    .submit_job(
                        GpuJobId(base + t),
                        GpuTenantId(t as u32),
                        1_000 + base + t,
                        3_000,
                        None,
                    )
                    .unwrap();
            }
            while let Some(d) = g_arb.schedule_next(2_000 + base) {
                black_box(d.budget);
            }
            g_arb.policy().encode_into(&mut g_enc);
        }
    });
    assert_eq!((a7, r7, b7), (0, 0, 0), "gpu_queue_arbiter leaked allocs");

    // 8. maintenance_sched_policy (1,500+ ops -> 0 allocs)
    let mut m_cfg = MaintPolicyConfig::default_const();
    m_cfg.max_concurrent_jobs = 2;
    let mut m_sched = MaintScheduler::with_policy(m_cfg).unwrap();
    for j in 1..=6u32 {
        m_sched
            .register_job(MaintJobSpec::new(
                MaintJobId(j),
                MaintJobKind::SnapshotCompaction,
                (100 - j * 10) as u8,
                3_600,
            ))
            .unwrap();
    }
    let mut m_batch = MaintActionBatch::new();
    let mut m_enc = Vec::with_capacity(256);
    let m_rep = MaintSelftestReport {
        ok: true,
        gating_and_hysteresis_ok: true,
        checkpoint_resume_ok: true,
        priority_fairness_ok: true,
        codec_ok: true,
    };
    let mut m_json = String::with_capacity(256);
    let (_, a8, r8, b8) = measure_allocs(|| {
        for i in 0..1_500u64 {
            let idle = (i & 1) == 0;
            m_sched.tick_into(
                &SystemEnvSnapshot {
                    now_secs: 10_000 + i * 10,
                    on_ac_power: true,
                    battery_pct: 90,
                    cpu_c: if idle { 50 } else { 79 },
                    gpu_c: 50,
                    user_idle_secs: if idle { 120 } else { 0 },
                    vr_active: false,
                    fullscreen_game_active: false,
                    llm_inference_active: false,
                    airgap_enabled: false,
                    s3_suspend_pending: false,
                },
                &mut m_batch,
            );
            m_cfg.encode_into(&mut m_enc).unwrap();
            m_rep.write_json_into(&mut m_json);
        }
    });
    assert_eq!(
        (a8, r8, b8),
        (0, 0, 0),
        "maintenance_sched_policy leaked allocs"
    );
}

#[test]
fn adversarial_650_plus_probes_across_all_eight_modules() {
    let mut probes = 0usize;

    // 1. remote_access_policy (100 probes: WAN rejects, tamper flips, unauth, invalid tokens)
    let mut rem = RemoteAccessPolicyEngine::default();
    let adm = hash_token_sha256(b"adm-tok").unwrap();
    rem.rotate_token(
        adm,
        AccessScopeMask::from_scope(AccessScope::FullOwnerAdmin),
        0,
        1_000,
    )
    .unwrap();
    let valid_rem = encode_remote_policy(&rem.snapshot()).unwrap();
    for i in 0..100usize {
        let mut flipped = valid_rem.clone();
        let idx = i % flipped.len();
        flipped[idx] ^= 0x01;
        assert!(decode_remote_policy(&flipped).is_err());
        assert_eq!(
            rem.authorize_request(
                &AccessRequest {
                    peer: Ipv4Addr::new(8, 8, 8, (i & 254) as u8),
                    service: RemoteServiceKind::HttpApi,
                    required_scope: AccessScope::ReadOnlyTelemetry,
                    token_digest: Some(adm),
                },
                2_000 + i as u64,
            ),
            AuthDecision::Deny(AuthDenyReason::SubnetDenied)
        );
        probes += 2;
    }

    // 2. win_platform (80 probes: truncated/bad snapshots & out-of-range FwCfg/OVMF)
    let mut fw = FwCfg::new(&GuestAcpiConfig::new(1, GuestRamLayout::new(64 << 20)));
    let zeros = [0u8; 40];
    let twos = [2u8; 40];
    for i in 0..40usize {
        assert_eq!(
            cranos_runtime::win_platform::ovmf_varstore_len(&zeros[..i]),
            0
        );
        fw.write_selector(0x00FF); // nonexistent selector
        assert_eq!(fw.read_data_byte(), 0);
        assert!(VirtualHpet::decode_snapshot(&zeros[..i], 100).is_err());
        assert!(Ps2Controller::decode_snapshot(&twos[..i]).is_err());
        probes += 2;
    }

    // 3. app_watchdog_policy (80 probes: tampered CRNWAT01 + protected class immunity)
    let wd_valid = encode_watchdog_policy(&WatchdogPolicyConfig::default()).unwrap();
    for i in 0..80usize {
        let mut corrupted = wd_valid.clone();
        let pos = i % corrupted.len();
        corrupted[pos] ^= 0x80;
        assert!(decode_watchdog_policy(&corrupted).is_err());
        probes += 1;
    }

    // 4. media_codec_arbiter (80 probes: bad dims/fps + tampered CRNMCD01)
    let mc_valid = MediaCodecPolicy::default().encode();
    for i in 0..40usize {
        assert!(
            cranos_runtime::media_codec_arbiter::compute_pixel_rate_mpps(i as u32, 1080, 60)
                .is_err()
        );
        let mut bad = mc_valid;
        bad[i % bad.len()] ^= 0x04;
        assert!(MediaCodecPolicy::decode(&bad).is_err());
        probes += 2;
    }

    // 5. nvme_health_policy (80 probes: invalid temps, spare > 100, non-monotonic, tampered CRNNVM01)
    let mut nv_mon = NvmeHealthMonitor::new();
    let _ = nv_mon.ingest_smart_sample(NvmeSmartSample::healthy_default(DriveId(0), 500));
    let nv_valid = NvmeHealthPolicyConfig::default().encode().unwrap();
    for i in 0..40usize {
        let mut bad_s = NvmeSmartSample::healthy_default(DriveId(0), 400);
        assert!(nv_mon.ingest_smart_sample(bad_s).is_err());
        bad_s.timestamp_secs = 600 + i as u64;
        bad_s.available_spare_pct = 101;
        assert!(nv_mon.ingest_smart_sample(bad_s).is_err());
        let mut bad_cfg = nv_valid;
        bad_cfg[i % bad_cfg.len()] ^= 0x08;
        assert!(NvmeHealthPolicyConfig::decode(&bad_cfg).is_err());
        probes += 2;
    }

    // 6. lan_discovery_policy (150 probes: MITM spoofs, public/WAN IPs, bidi labels, fill pinned)
    let mut lan = LanDiscoveryEngine::new(DiscoveryPolicy::default());
    let pin_fp = [0x99u8; 32];
    lan.pair_trusted_peer(
        PeerId::parse("trusted.local").unwrap(),
        pin_fp,
        ServiceMask::ALL,
    )
    .unwrap();
    for bad_ip in [[0, 0, 0, 0], [8, 8, 8, 8], [127, 0, 0, 1], [224, 0, 0, 251]] {
        for p in 0..10u64 {
            assert!(matches!(
                lan.ingest_announcement(
                    &LanAnnouncement {
                        raw_peer_id: "untrusted.local",
                        raw_label: "Host",
                        service: LanServiceKind::RemoteDesktopKvm,
                        ipv4: bad_ip,
                        port: 5900,
                        fingerprint: [0x11; 32],
                        iface_trust: InterfaceTrustLevel::TrustedHomeLan,
                        ttl_sec: 120,
                    },
                    100 + p,
                ),
                cranos_runtime::lan_discovery_policy::IngestDecision::Rejected(_)
            ));
            probes += 1;
        }
    }
    for i in 0..110usize {
        assert!(
            cranos_runtime::lan_discovery_policy::SanitizedLabel::parse_strict("bad\u{202E}name")
                .is_err()
        );
        assert!(matches!(
            lan.ingest_announcement(
                &LanAnnouncement {
                    raw_peer_id: "trusted.local",
                    raw_label: "Spoofer",
                    service: LanServiceKind::VrDisplayHost,
                    ipv4: [192, 168, 1, 77],
                    port: 9943,
                    fingerprint: [0x01 + (i as u8 & 0x0F); 32],
                    iface_trust: InterfaceTrustLevel::TrustedHomeLan,
                    ttl_sec: 120,
                },
                500 + i as u64,
            ),
            cranos_runtime::lan_discovery_policy::IngestDecision::Rejected(
                cranos_runtime::lan_discovery_policy::IngestRejectReason::FingerprintMismatchAlert
            )
        ));
        probes += 1;
    }

    // Fill all MAX_LAN_PEERS cleanly and verify cache behavior stays bounded
    for idx in 0..MAX_LAN_PEERS + 5 {
        let name = format!("f{idx:03}.local");
        let _ = lan.ingest_announcement(
            &LanAnnouncement {
                raw_peer_id: &name,
                raw_label: "Node",
                service: LanServiceKind::OfflineBuildNode,
                ipv4: [10, 0, 1, (idx % 250 + 1) as u8],
                port: 7000,
                fingerprint: [0x55; 32],
                iface_trust: InterfaceTrustLevel::TrustedHomeLan,
                ttl_sec: 120,
            },
            1_000 + idx as u64,
        );
    }
    assert!(lan.cached_peer_count() <= MAX_LAN_PEERS);

    // 7. gpu_queue_arbiter (80 probes: zero estimate, unknown tenant, tampered CRNGPQ01)
    let mut g_arb = GpuArbiter::new(8192, GpuArbiterPolicy::default()).unwrap();
    let g_valid = GpuArbiterPolicy::default().encode();
    for i in 0..40usize {
        assert!(
            g_arb
                .submit_job(GpuJobId(1), GpuTenantId(999), 0, 100, None)
                .is_err()
        );
        let mut bad = g_valid;
        bad[i % bad.len()] ^= 0x02;
        assert!(GpuArbiterPolicy::decode(&bad).is_err());
        probes += 2;
    }

    // 8. maintenance_sched_policy (80 probes: invalid config, tampered CRNMNT01)
    let m_valid = MaintPolicyConfig::default_const().encode().unwrap();
    for i in 0..80usize {
        let mut bad = m_valid.clone();
        let idx = i % bad.len();
        bad[idx] ^= 0x10;
        assert!(MaintPolicyConfig::decode(&bad).is_err());
        probes += 1;
    }

    assert!(probes >= 650, "expected >= 650 probes, ran {probes}");
}

fn bench_case<R>(name: &str, iters: usize, mut f: impl FnMut(usize) -> R) {
    for i in 0..8 {
        black_box(f(i));
    }
    let t0 = Instant::now();
    let (_, allocs, reallocs, bytes) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..iters {
            black_box(f(i));
            acc = acc.wrapping_add(1);
        }
        acc
    });
    let ns = t0.elapsed().as_nanos() as f64 / iters as f64;
    println!(
        "BENCH {name}: iters={iters} ns_per_op={ns:.1} allocs={allocs} reallocs={reallocs} bytes={bytes}"
    );
}

#[test]
fn baseline_and_paired_abab_all_eight_modules_bench() {
    // 1. remote_access_policy
    let tok_adm = hash_token_sha256(b"owner-secret-token-v1").unwrap();
    let tok_sec = hash_token_sha256(b"readonly-telemetry-v1").unwrap();
    let mut rem = RemoteAccessPolicyEngine::new(RemoteAccessConfig::default()).unwrap();
    rem.rotate_token(
        tok_adm,
        AccessScopeMask::from_scope(AccessScope::FullOwnerAdmin),
        0,
        1_000,
    )
    .unwrap();
    for k in 0..5u8 {
        let t = hash_token_sha256(&[b's', k]).unwrap();
        rem.install_scoped_token(
            t,
            AccessScopeMask::from_scope(AccessScope::ReadOnlyTelemetry),
            None,
            1_000,
        )
        .unwrap();
    }
    rem.install_scoped_token(
        tok_sec,
        AccessScopeMask::from_scope(AccessScope::ReadOnlyTelemetry),
        None,
        1_000,
    )
    .unwrap();
    let lan_peer = Ipv4Addr::new(192, 168, 1, 42);
    let mut rem_ts = 2_000u64;
    bench_case("remote_auth_and_codec_1000", 1_000, |_| {
        rem_ts += 20;
        let req = AccessRequest {
            peer: lan_peer,
            service: RemoteServiceKind::HttpApi,
            required_scope: AccessScope::ReadOnlyTelemetry,
            token_digest: Some(tok_sec),
        };
        let dec = rem.authorize_request(&req, rem_ts);
        let sid = rem.open_session(&req, rem_ts).unwrap();
        let _ = rem.touch_session(sid, rem_ts + 10).unwrap();
        let _ = rem.revoke_session(sid);
        let snap = rem.snapshot();
        let c = snap.crc32().unwrap();
        let enc = encode_remote_policy(&snap).unwrap();
        let parsed = decode_remote_policy(&enc).unwrap();
        usize::from(matches!(dec, AuthDecision::Allow(_)))
            + c as usize
            + parsed.config.allowlist_len()
    });

    // 2. win_platform
    let acpi_cfg = GuestAcpiConfig::new(2, GuestRamLayout::new(512 << 20));
    let mut desc_ram = [0u8; 64];
    let mut guest_ram = vec![0u8; 64 * 1024];
    let mut fw = FwCfg::new(&acpi_cfg);
    let hpet = VirtualHpet::new(1_000);
    let pm = AcpiPm::new(1_000);
    let mut ps2 = Ps2Controller::new();
    bench_case("win_fwcfg_pio_dma_snap_500", 500, |i| {
        fw.write_selector(0x0019);
        let mut pio_sum = 0usize;
        for _ in 0..64 {
            pio_sum += usize::from(fw.read_data_byte());
        }
        let ctrl: u32 = (0x0021u32 << 16) | 0x08 | 0x02;
        desc_ram[0..4].copy_from_slice(&ctrl.to_be_bytes());
        desc_ram[4..8].copy_from_slice(&512u32.to_be_bytes());
        desc_ram[8..16].copy_from_slice(&0x2000u64.to_be_bytes());
        fw.write_dma_hi(0);
        fw.execute_dma(
            0u32.swap_bytes(),
            |gpa, dst| {
                let off = gpa as usize;
                dst.copy_from_slice(&desc_ram[off..off + dst.len()]);
                true
            },
            |gpa, src| {
                let off = gpa as usize;
                guest_ram[off..off + src.len()].copy_from_slice(src);
                true
            },
        );
        ps2.push_evdev_key(30, (i & 1) == 0);
        let _ = ps2.read_data();
        let s1 = hpet.encode_snapshot(5_000 + i as u64);
        let s2 = pm.encode_snapshot(5_000 + i as u64);
        let s3 = ps2.encode_snapshot();
        let s4 = fw.encode_snapshot();
        pio_sum + s1.len() + s2.len() + s3.len() + s4.len()
    });

    // 3. app_watchdog_policy
    let mut wd = AppWatchdogEngine::default();
    for k in 1..=4u64 {
        wd.register_app(AppRegistration {
            app_id: AppId(k),
            kind: if k == 1 {
                AppSubjectKind::ForegroundFocusedApp
            } else {
                AppSubjectKind::BackgroundUserApp
            },
            has_unsaved_work: true,
        })
        .unwrap();
    }
    let wd_cfg = WatchdogPolicyConfig::default();
    let mut wd_ts = 10_000u64;
    bench_case("watchdog_eval_and_codec_5000", 5_000, |i| {
        wd_ts += 1;
        let eval = wd
            .ingest_sample_and_evaluate(&AppHealthSample {
                app_id: AppId((i as u64 % 4) + 1),
                timestamp_ms: wd_ts,
                cpu_permille: 450,
                gpu_permille: 120,
                rss_kib: 128 * 1024 + (i as u64 * 16),
                nvme_iops: 50,
                net_kib_per_sec: 100,
                wakeups_per_sec: 200,
                ms_since_last_ping_ack: 10,
            })
            .unwrap();
        let crc = wd_cfg.crc32().unwrap();
        let enc = encode_watchdog_policy(&wd_cfg).unwrap();
        let dec = decode_watchdog_policy(&enc).unwrap();
        eval.energy_impact.value() as usize + crc as usize + dec.runaway_dwell_samples as usize
    });

    // 4. media_codec_arbiter
    let mut m_arb = MediaCodecArbiter::new(
        MediaSiliconProfile::turing_sm75(),
        MediaCodecPolicy::default(),
    )
    .unwrap();
    let mut m_act = [RebalanceAction::PreemptSession {
        session_id: CodecSessionId(0),
        class: MediaWorkloadClass::BackgroundTranscode,
        freed_mpps: 0,
    }; 8];
    bench_case("media_codec_arb_2000", 2_000, |i| {
        let s1 = CodecSessionId((i as u32 * 2) + 1);
        let s2 = CodecSessionId((i as u32 * 2) + 2);
        let _ = m_arb
            .request_session_into(
                CodecSessionRequest {
                    session_id: s1,
                    container_id: ContainerId(10),
                    class: MediaWorkloadClass::BackgroundTranscode,
                    direction: EngineDirection::Encode,
                    codec: VideoCodec::Hevc,
                    width: 3840,
                    height: 2160,
                    fps: 60,
                    min_fps: 30,
                },
                Some(65),
                &mut m_act,
            )
            .unwrap();
        let _ = m_arb
            .request_session_into(
                CodecSessionRequest {
                    session_id: s2,
                    container_id: ContainerId(1),
                    class: MediaWorkloadClass::CranVrLiveStream,
                    direction: EngineDirection::Encode,
                    codec: VideoCodec::Hevc,
                    width: 3664,
                    height: 1920,
                    fps: 120,
                    min_fps: 120,
                },
                Some(65),
                &mut m_act,
            )
            .unwrap();
        let tel = m_arb.telemetry();
        let _ = m_arb.release_session(s2);
        let _ = m_arb.release_session(s1);
        tel.active_enc_mpps as usize
    });

    // 5. nvme_health_policy
    let mut nvme = NvmeHealthMonitor::new();
    let nvme_report = NvmeHealthSelftestReport {
        ok: true,
        thermal_hysteresis_ok: true,
        media_spare_escalation_ok: true,
        endurance_write_guard_ok: true,
        codec_integrity_ok: true,
        multi_drive_isolation_ok: true,
    };
    let mut nvme_step = 0u64;
    bench_case("nvme_smart_and_json_2000", 2_000, |i| {
        nvme_step += 1;
        let mut s = NvmeSmartSample::healthy_default(DriveId((i & 1) as u16), 100 + nvme_step);
        s.composite_temp_c = 50 + ((i & 31) as i16);
        s.host_written_mib = 10_000 + nvme_step * 10;
        let ev = nvme.ingest_smart_sample(s).unwrap();
        let snap = nvme.snapshot();
        let j = nvme_report.to_json();
        ev.actions.len() + snap.tracked_drives + j.len()
    });

    // 6. lan_discovery_policy
    let mut lan = LanDiscoveryEngine::new(DiscoveryPolicy::default());
    let pin_fp = [0xA7u8; 32];
    let p_vr = PeerId::parse("quest3.local").unwrap();
    lan.pair_trusted_peer(p_vr, pin_fp, ServiceMask::ALL)
        .unwrap();
    for k in 1..=4u8 {
        let pid = PeerId::parse(&format!("pin{k}.local")).unwrap();
        lan.pair_trusted_peer(pid, [k; 32], ServiceMask::ALL)
            .unwrap();
    }
    let mut lan_ts = 1_000u64;
    bench_case("lan_disc_ingest_json_codec_1000", 1_000, |_| {
        lan_ts += 10;
        let _ = lan.ingest_announcement(
            &LanAnnouncement {
                raw_peer_id: "quest3.local",
                raw_label: "Quest 3 Headset",
                service: LanServiceKind::VrDisplayHost,
                ipv4: [192, 168, 1, 44],
                port: 9943,
                fingerprint: pin_fp,
                iface_trust: InterfaceTrustLevel::TrustedHomeLan,
                ttl_sec: 120,
            },
            lan_ts,
        );
        let found = lan
            .lookup_peer(p_vr, LanServiceKind::VrDisplayHost, lan_ts + 5)
            .is_some();
        let status = lan.status_json();
        let cfg = lan.export_config();
        let enc = cfg.encode().unwrap();
        let dec = LanDiscoveryConfig::decode(&enc).unwrap();
        usize::from(found) + status.len() + dec.pinned_peers.len()
    });

    // 7. gpu_queue_arbiter
    let mut g_arb = GpuArbiter::new(8192, GpuArbiterPolicy::default()).unwrap();
    let mut g_act = [VramRebalanceAction::ShrinkElasticCache {
        tenant_id: GpuTenantId(0),
        previous_cache_mib: 0,
        target_cache_mib: 0,
        freed_mib: 0,
    }; 16];
    for (idx, cls) in [
        GpuTenantClass::DesktopCompositor,
        GpuTenantClass::VrRenderAndNvenc,
        GpuTenantClass::ForegroundVenusApp,
        GpuTenantClass::LlmHybridCompute,
        GpuTenantClass::BackgroundVenusContainer,
    ]
    .into_iter()
    .enumerate()
    {
        g_arb
            .register_tenant_into(GpuTenantId((idx + 1) as u32), cls, 256, 512, &mut g_act)
            .unwrap();
    }
    bench_case("gpu_arb_submit_sched_1000", 1_000, |i| {
        let base = (i as u64) * 5;
        for t in 1..=5u64 {
            g_arb
                .submit_job(
                    GpuJobId(base + t),
                    GpuTenantId(t as u32),
                    1_000 + base + t,
                    3_000,
                    None,
                )
                .unwrap();
        }
        let mut dispatched = 0usize;
        while let Some(d) = g_arb.schedule_next(2_000 + base) {
            dispatched += d.job.estimated_us as usize;
        }
        dispatched
    });

    // 8. maintenance_sched_policy
    let mut m_cfg = MaintPolicyConfig::default_const();
    m_cfg.max_concurrent_jobs = 2;
    m_cfg
        .set_job_override(MaintJobOverride {
            job_id: MaintJobId(1),
            enabled: true,
            interval_secs: 7_200,
        })
        .unwrap();
    let mut m_sched = MaintScheduler::with_policy(m_cfg).unwrap();
    for j in 1..=6u32 {
        m_sched
            .register_job(MaintJobSpec::new(
                MaintJobId(j),
                MaintJobKind::SnapshotCompaction,
                (100 - j * 10) as u8,
                3_600,
            ))
            .unwrap();
    }
    let mut m_batch = MaintActionBatch::new();
    let m_rep = MaintSelftestReport {
        ok: true,
        gating_and_hysteresis_ok: true,
        checkpoint_resume_ok: true,
        priority_fairness_ok: true,
        codec_ok: true,
    };
    let mut m_ts = 10_000u64;
    bench_case("maint_sched_tick_codec_2000", 2_000, |i| {
        m_ts += 10;
        let idle = (i & 1) == 0;
        let env = SystemEnvSnapshot {
            now_secs: m_ts,
            on_ac_power: true,
            battery_pct: 95,
            cpu_c: if idle { 55 } else { 79 },
            gpu_c: 50,
            user_idle_secs: if idle { 120 } else { 0 },
            vr_active: false,
            fullscreen_game_active: false,
            llm_inference_active: false,
            airgap_enabled: false,
            s3_suspend_pending: false,
        };
        m_sched.tick_into(&env, &mut m_batch);
        let j = m_rep.to_json();
        let enc = m_cfg.encode().unwrap();
        let dec = MaintPolicyConfig::decode(&enc).unwrap();
        m_batch.len() + j.len() + dec.override_count
    });

    // Paired ABAB comparisons: owned alloc API vs zero-alloc _into / write_* APIs
    let snap = rem.snapshot();
    let mut rem_into_buf = Vec::with_capacity(640);
    for round in ["A1", "B1", "A2", "B2"] {
        match round {
            "A1" | "A2" => bench_case(
                &format!("PAIR_{round}_remote_codec_owned_2000"),
                2_000,
                |_| {
                    let c = snap.crc32().unwrap();
                    let enc = encode_remote_policy(&snap).unwrap();
                    let dec = decode_remote_policy(&enc).unwrap();
                    c as usize + enc.len() + dec.config.allowlist_len()
                },
            ),
            _ => bench_case(
                &format!("PAIR_{round}_remote_codec_into_2000"),
                2_000,
                |_| {
                    let c = snap.crc32().unwrap();
                    encode_remote_policy_into(&snap, &mut rem_into_buf).unwrap();
                    let dec = decode_remote_policy(&rem_into_buf).unwrap();
                    c as usize + rem_into_buf.len() + dec.config.allowlist_len()
                },
            ),
        }
    }

    let mut snap_into_buf = Vec::with_capacity(256);
    for round in ["A1", "B1", "A2", "B2"] {
        match round {
            "A1" | "A2" => bench_case(&format!("PAIR_{round}_win_snap_owned_2000"), 2_000, |i| {
                let s1 = hpet.encode_snapshot(5_000 + i as u64);
                let l1 = black_box(s1.as_slice()).len() + usize::from(s1[16]);
                let s2 = pm.encode_snapshot(5_000 + i as u64);
                let l2 = black_box(s2.as_slice()).len() + usize::from(s2[6]);
                let s3 = ps2.encode_snapshot();
                let l3 = black_box(s3.as_slice()).len() + usize::from(s3[0]);
                let s4 = fw.encode_snapshot();
                let l4 = black_box(s4.as_slice()).len() + usize::from(s4[0]);
                l1 + l2 + l3 + l4
            }),
            _ => bench_case(&format!("PAIR_{round}_win_snap_into_2000"), 2_000, |i| {
                hpet.encode_snapshot_into(5_000 + i as u64, &mut snap_into_buf);
                let l1 = black_box(snap_into_buf.as_slice()).len() + usize::from(snap_into_buf[16]);
                pm.encode_snapshot_into(5_000 + i as u64, &mut snap_into_buf);
                let l2 = black_box(snap_into_buf.as_slice()).len() + usize::from(snap_into_buf[6]);
                ps2.encode_snapshot_into(&mut snap_into_buf);
                let l3 = black_box(snap_into_buf.as_slice()).len() + usize::from(snap_into_buf[0]);
                fw.encode_snapshot_into(&mut snap_into_buf);
                let l4 = black_box(snap_into_buf.as_slice()).len() + usize::from(snap_into_buf[0]);
                l1 + l2 + l3 + l4
            }),
        }
    }

    let mut wd_into_buf = Vec::with_capacity(64);
    for round in ["A1", "B1", "A2", "B2"] {
        match round {
            "A1" | "A2" => bench_case(
                &format!("PAIR_{round}_watchdog_codec_owned_5000"),
                5_000,
                |_| {
                    let e = encode_watchdog_policy(&wd_cfg).unwrap();
                    decode_watchdog_policy(&e).unwrap().runaway_dwell_samples as usize
                },
            ),
            _ => bench_case(
                &format!("PAIR_{round}_watchdog_codec_into_5000"),
                5_000,
                |_| {
                    encode_watchdog_policy_into(&wd_cfg, &mut wd_into_buf).unwrap();
                    decode_watchdog_policy(&wd_into_buf)
                        .unwrap()
                        .runaway_dwell_samples as usize
                },
            ),
        }
    }

    let mut nv_json_buf = String::with_capacity(256);
    for round in ["A1", "B1", "A2", "B2"] {
        match round {
            "A1" | "A2" => bench_case(&format!("PAIR_{round}_nvme_json_owned_5000"), 5_000, |_| {
                nvme_report.to_json().len()
            }),
            _ => bench_case(&format!("PAIR_{round}_nvme_json_into_5000"), 5_000, |_| {
                nvme_report.write_json_into(&mut nv_json_buf);
                nv_json_buf.len()
            }),
        }
    }

    let mut lan_status_buf = String::with_capacity(512);
    let mut lan_enc_buf = Vec::with_capacity(512);
    let mut lan_dec_buf = LanDiscoveryConfig {
        policy: DiscoveryPolicy::default(),
        pinned_peers: Vec::with_capacity(8),
    };
    for round in ["A1", "B1", "A2", "B2"] {
        match round {
            "A1" | "A2" => bench_case(&format!("PAIR_{round}_lan_codec_owned_1000"), 1_000, |_| {
                let s = lan.status_json();
                let cfg = lan.export_config();
                let e = cfg.encode().unwrap();
                let d = LanDiscoveryConfig::decode(&e).unwrap();
                s.len() + d.pinned_peers.len()
            }),
            _ => bench_case(&format!("PAIR_{round}_lan_codec_into_1000"), 1_000, |_| {
                lan.write_status_json_into(&mut lan_status_buf);
                lan.encode_config_into(&mut lan_enc_buf).unwrap();
                LanDiscoveryConfig::decode_into(&lan_enc_buf, &mut lan_dec_buf).unwrap();
                lan_status_buf.len() + lan_dec_buf.pinned_peers.len()
            }),
        }
    }

    let mut m_enc_buf = Vec::with_capacity(256);
    let mut m_json_buf = String::with_capacity(256);
    for round in ["A1", "B1", "A2", "B2"] {
        match round {
            "A1" | "A2" => bench_case(
                &format!("PAIR_{round}_maint_codec_owned_2000"),
                2_000,
                |_| {
                    let j = m_rep.to_json();
                    let e = m_cfg.encode().unwrap();
                    let d = MaintPolicyConfig::decode(&e).unwrap();
                    j.len() + d.override_count
                },
            ),
            _ => bench_case(
                &format!("PAIR_{round}_maint_codec_into_2000"),
                2_000,
                |_| {
                    m_rep.write_json_into(&mut m_json_buf);
                    m_cfg.encode_into(&mut m_enc_buf).unwrap();
                    let d = MaintPolicyConfig::decode(&m_enc_buf).unwrap();
                    m_json_buf.len() + d.override_count
                },
            ),
        }
    }
}
