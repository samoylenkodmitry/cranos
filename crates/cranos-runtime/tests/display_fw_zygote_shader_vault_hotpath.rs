use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::alloc::System;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::block_volume::crc32_ieee;
use cranos_runtime::container_net_firewall::{
    AllowRule, ContainerId, ContainerNetFirewall, ContainerNetProfile, DropReason,
    EgressRateLimiterConfig, Ipv4Addr, Ipv4Cidr, PacketMeta, PacketProto, PacketVerdict, PortRange,
    RuleProto, TokenBucketConfig,
};
use cranos_runtime::display_topology::{
    ConnectedOutput, ConnectorMode, DisplayProfileStore, DisplayTopology, LayoutArrangement,
    MonitorConfigPatch, TopologyUpdate,
};
use cranos_runtime::linux_app::Entry;
use cranos_runtime::render::Backend;
use cranos_runtime::secret_vault_policy::{
    AccessPolicy, CallerId, SecretEntryId, SecretEntryMeta, SecretOp, SecretOpResult, SecretScope,
    SecretVaultBroker, VaultError, VaultPolicyConfig,
};
use cranos_runtime::shader_handles::{
    ShaderHandleRegistry, ShaderPackScope, ShaderSourceKind, SurfaceId, SurfaceScope,
    UnifiedShaderKey, canonical_overrides_hash, encode_crnp_v2_pack, encode_crnv_bytes_for_sm,
    wgsl_source_hash,
};
use cranos_runtime::vfs_bridge::{ContainerMount, MountMode};
use cranos_runtime::zygote::{
    SPAWN_FLAG_DIR_HOME, SPAWN_FLAG_WAYLAND, ZygoteCommand, ZygoteEvent, ZygoteGroupTable,
    ZygoteHostCaps, decode_command, encode_command,
};

std::thread_local! {
    static COUNT_HOT_ALLOCS: Cell<bool> = const { Cell::new(false) };
}

static HOT_ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static HOT_REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static HOT_ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);
static ALLOC_MEASURE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct CountingAllocator;

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNT_HOT_ALLOCS.try_with(Cell::get).unwrap_or(false) {
            HOT_ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            HOT_ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNT_HOT_ALLOCS.try_with(Cell::get).unwrap_or(false) {
            HOT_REALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            HOT_ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, (usize, usize, usize)) {
    let _guard = ALLOC_MEASURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    HOT_ALLOC_CALLS.store(0, Ordering::SeqCst);
    HOT_REALLOC_CALLS.store(0, Ordering::SeqCst);
    HOT_ALLOC_BYTES.store(0, Ordering::SeqCst);
    COUNT_HOT_ALLOCS.with(|flag| flag.set(true));
    let out = f();
    COUNT_HOT_ALLOCS.with(|flag| flag.set(false));
    (
        out,
        (
            HOT_ALLOC_CALLS.load(Ordering::SeqCst),
            HOT_REALLOC_CALLS.load(Ordering::SeqCst),
            HOT_ALLOC_BYTES.load(Ordering::SeqCst),
        ),
    )
}

fn build_fw_fixture() -> ContainerNetFirewall {
    let mut fw = ContainerNetFirewall::new();
    let _ = fw.add_host_ip(Ipv4Addr::new(192, 168, 1, 10));
    let _ = fw.add_host_ip(Ipv4Addr::new(10, 0, 2, 2));
    let _ = fw.add_host_ip(Ipv4Addr::new(172, 16, 4, 1));
    let _ = fw.add_protected_host_port(9443);
    let _ = fw.add_protected_host_port(9090);

    for idx in 1..=16u32 {
        let cid = ContainerId(idx);
        let mut prof = match idx % 4 {
            0 => ContainerNetProfile::internet_only(cid),
            1 => {
                let rules = (0..8u8)
                    .map(|r| AllowRule {
                        peer_cidr: Ipv4Cidr::new(Ipv4Addr::new(192, 168, r + 1, 0), 24).unwrap(),
                        proto: if r % 2 == 0 {
                            RuleProto::Tcp
                        } else {
                            RuleProto::Udp
                        },
                        peer_ports: PortRange::new(4000, 10000).unwrap(),
                    })
                    .collect();
                ContainerNetProfile::allow_listed(cid, rules)
            }
            2 => ContainerNetProfile::lan_and_internet(cid),
            _ => ContainerNetProfile::internet_only(cid),
        };
        prof.rate_limit = EgressRateLimiterConfig {
            token_bucket: Some(TokenBucketConfig {
                bytes_per_sec: 1_000_000_000,
                burst_bytes: 1_000_000_000,
            }),
            max_active_flows: 256,
            flow_idle_timeout_us: 60_000_000,
        };
        fw.upsert_container(prof).unwrap();
    }

    // Seed 64 active flows in ContainerId(16) and ContainerId(13) to exercise loaded flow tables.
    let src = Ipv4Addr::new(10, 200, 0, 16);
    for port in 0..64u16 {
        assert_eq!(
            fw.evaluate_egress(
                ContainerId(16),
                PacketMeta::egress(
                    PacketProto::Tcp,
                    src,
                    30000 + port,
                    Ipv4Addr::new(1, 1, 1, 1),
                    443,
                    256,
                ),
                1_000,
            ),
            PacketVerdict::Allow
        );
        assert_eq!(
            fw.evaluate_egress(
                ContainerId(13),
                PacketMeta::egress(
                    PacketProto::Tcp,
                    src,
                    30000 + port,
                    Ipv4Addr::new(192, 168, 7, 42),
                    8443,
                    256,
                ),
                1_000,
            ),
            PacketVerdict::Allow
        );
    }
    fw
}

fn build_outputs_fixture() -> [ConnectedOutput; 4] {
    let mk_modes = |w: u32, h: u32, pref_hz: u32| -> Vec<ConnectorMode> {
        vec![
            ConnectorMode {
                width: w,
                height: h,
                refresh_mhz: pref_hz,
                preferred: true,
            },
            ConnectorMode {
                width: w,
                height: h,
                refresh_mhz: 120_000,
                preferred: false,
            },
            ConnectorMode {
                width: w,
                height: h,
                refresh_mhz: 60_000,
                preferred: false,
            },
            ConnectorMode {
                width: w,
                height: h,
                refresh_mhz: 50_000,
                preferred: false,
            },
            ConnectorMode {
                width: 2560,
                height: 1440,
                refresh_mhz: 120_000,
                preferred: false,
            },
            ConnectorMode {
                width: 2560,
                height: 1440,
                refresh_mhz: 60_000,
                preferred: false,
            },
            ConnectorMode {
                width: 1920,
                height: 1080,
                refresh_mhz: 120_000,
                preferred: false,
            },
            ConnectorMode {
                width: 1920,
                height: 1080,
                refresh_mhz: 60_000,
                preferred: false,
            },
            ConnectorMode {
                width: 1680,
                height: 1050,
                refresh_mhz: 60_000,
                preferred: false,
            },
            ConnectorMode {
                width: 1280,
                height: 720,
                refresh_mhz: 60_000,
                preferred: false,
            },
        ]
    };
    [
        ConnectedOutput {
            connector_id: 1,
            name: String::from("eDP-1"),
            crtc: 10,
            current_mode: Some(ConnectorMode {
                width: 1920,
                height: 1080,
                refresh_mhz: 144_014,
                preferred: true,
            }),
            modes: mk_modes(1920, 1080, 144_014),
        },
        ConnectedOutput {
            connector_id: 2,
            name: String::from("HDMI-A-1"),
            crtc: 11,
            current_mode: Some(ConnectorMode {
                width: 3840,
                height: 2160,
                refresh_mhz: 60_000,
                preferred: true,
            }),
            modes: mk_modes(3840, 2160, 60_000),
        },
        ConnectedOutput {
            connector_id: 3,
            name: String::from("DP-1"),
            crtc: 12,
            current_mode: Some(ConnectorMode {
                width: 2560,
                height: 1440,
                refresh_mhz: 144_000,
                preferred: true,
            }),
            modes: mk_modes(2560, 1440, 144_000),
        },
        ConnectedOutput {
            connector_id: 4,
            name: String::from("DP-2"),
            crtc: 13,
            current_mode: Some(ConnectorMode {
                width: 1920,
                height: 1200,
                refresh_mhz: 60_000,
                preferred: true,
            }),
            modes: mk_modes(1920, 1200, 60_000),
        },
    ]
}

fn build_entry_fixture() -> Entry {
    let mounts = vec![
        ContainerMount {
            alias: String::from("docs"),
            host_path: String::from("/vol0/docs"),
            mode: MountMode::ReadWrite,
        },
        ContainerMount {
            alias: String::from("media"),
            host_path: String::from("/vol0/media"),
            mode: MountMode::ReadOnly,
        },
        ContainerMount {
            alias: String::from("games"),
            host_path: String::from("/ntfs1/games"),
            mode: MountMode::CopyOnWrite,
        },
        ContainerMount {
            alias: String::from("work"),
            host_path: String::from("/vol0/work"),
            mode: MountMode::ReadWrite,
        },
    ];
    let mut entry = Entry::new(
        String::from("venus"),
        String::from("firefox"),
        String::from("Firefox"),
        true,
        true,
        false,
        None,
        Some(Backend::Venus),
        false,
        false,
        None,
        None,
        None,
        0,
        0,
    )
    .unwrap()
    .with_policy(true, mounts, Some(String::from("desktop")))
    .unwrap();
    entry.home_dir = Some(String::from("firefox"));
    entry
}

fn dummy_crnv(sm: u32, tag: u8) -> Vec<u8> {
    let mut hdr = [0u32; 32];
    hdr[0] = 0x0002_5482 ^ u32::from(tag);
    let code = [tag; 16];
    encode_crnv_bytes_for_sm(sm, 4, 24, &hdr, &code)
}

type ShaderFixtureItem = (SurfaceScope, u64, String, Vec<u8>);

fn build_shader_registry_fixture() -> (ShaderHandleRegistry<u64>, Vec<ShaderFixtureItem>) {
    const COMPILER_ID: u64 = 0xCAFE_BABE_2601_0001;
    let mut reg: ShaderHandleRegistry<u64> = ShaderHandleRegistry::new(Some(75), COMPILER_ID);

    let mut base_entries_data = Vec::new();
    for i in 0..16u8 {
        let entry_name = format!("fs_base_{i}");
        let wgsl = format!(
            "@fragment fn {entry_name}() -> @location(0) vec4<f32> {{ return vec4<f32>(0.{i}); }}"
        );
        let sh = wgsl_source_hash(&wgsl);
        let blob = dummy_crnv(75, 0x10 + i);
        let key = UnifiedShaderKey::from_wgsl(&wgsl, &[], &entry_name, COMPILER_ID, 75);
        base_entries_data.push((key.crnp_stage_key(), entry_name, sh, blob));
    }
    let base_refs: Vec<_> = base_entries_data
        .iter()
        .map(|(k, _, _, b)| (*k, b.as_slice()))
        .collect();
    let base_pack = encode_crnp_v2_pack(75, COMPILER_ID, &base_refs);
    reg.load_base_pack(&base_pack).unwrap();

    let mut sess_items = Vec::new();
    for s in 1..=8u64 {
        let sid = SurfaceId::new(s).unwrap();
        let entry_name = format!("fs_sess_{s}");
        let wgsl = format!(
            "@fragment fn {entry_name}() -> @location(0) vec4<f32> {{ return vec4<f32>(0.{s}); }}"
        );
        let blob = dummy_crnv(75, 0x80 + s as u8);
        let key = UnifiedShaderKey::from_wgsl(
            &wgsl,
            &[("BLUR_BLOCK", 4.0), ("SHAPE_TIER", 2.0)],
            &entry_name,
            COMPILER_ID,
            75,
        );
        let pack = encode_crnp_v2_pack(75, COMPILER_ID, &[(key.crnp_stage_key(), &blob)]);
        reg.register_pack(ShaderPackScope::Session, SurfaceScope::Surface(sid), &pack)
            .unwrap();
        sess_items.push((
            SurfaceScope::Surface(sid),
            key.source_hash,
            entry_name,
            pack,
        ));
    }
    (reg, sess_items)
}

fn build_vault_fixture() -> (SecretVaultBroker, u64) {
    let cfg = VaultPolicyConfig {
        idle_seal_timeout_ms: 300_000,
        clipboard_ttl_ms: 30_000,
        default_lease_ttl_ms: 60_000,
        max_consecutive_failures: 5,
        auto_seal_on_lock_screen: true,
        auto_seal_on_suspend: true,
        rules: Vec::new(),
    };
    let mut broker = SecretVaultBroker::new(cfg, b"BenchMasterSecret!").unwrap();
    for idx in 1..=16u32 {
        broker
            .insert_entry(
                SecretEntryMeta {
                    id: SecretEntryId(idx),
                    label: format!("entry-label-with-long-name-{idx}"),
                    scope: if idx % 2 == 0 {
                        SecretScope::ssh_sign_only([idx as u8; 32])
                    } else {
                        SecretScope::browser_origin("https://service.example:443")
                    },
                    pinned_caller: CallerId(100 + u64::from(idx)),
                    access_policy: AccessPolicy::AllowPinnedCallerAndScope,
                    exportable: idx % 2 != 0,
                },
                vec![0xA5u8; 64],
            )
            .unwrap();
    }
    let unlock_gen = broker.unlock(b"BenchMasterSecret!", 1_000).unwrap();
    // Fill AuditRing to MAX_AUDIT_RING_ENTRIES (256) cleanly.
    let lease = broker
        .request_lease(
            CallerId(102),
            SecretEntryId(2),
            SecretScope::ssh_sign_only([2u8; 32]),
            false,
            Some(300_000),
            1_100,
        )
        .unwrap();
    for step in 0..260u64 {
        let _ = broker
            .execute_with_lease(
                lease.lease_id,
                CallerId(102),
                unlock_gen,
                SecretOp::SignDigest {
                    digest: [step as u8; 32],
                },
                1_200 + step,
            )
            .unwrap();
    }
    (broker, unlock_gen)
}

#[test]
#[ignore]
fn abab_release_benchmark_display_fw_zygote_shader_vault() {
    // 1. container_net_firewall
    {
        let mut fw = build_fw_fixture();
        let src = Ipv4Addr::new(10, 200, 0, 16);
        let pub_ip = Ipv4Addr::new(1, 1, 1, 1);
        let allow_ip = Ipv4Addr::new(192, 168, 7, 42);
        let host_ip = Ipv4Addr::new(192, 168, 1, 10);

        let ((), alloc_eval) = measure_allocs(|| {
            let v = fw.evaluate_egress(
                ContainerId(16),
                PacketMeta::egress(PacketProto::Tcp, src, 30010, pub_ip, 443, 512),
                2_000,
            );
            assert_eq!(v, PacketVerdict::Allow);
        });

        let t0 = Instant::now();
        let mut allows = 0u64;
        let mut drops = 0u64;
        for step in 0..50_000u64 {
            let port = 30000 + (step % 64) as u16;
            let now = 2_000 + step;
            let v1 = fw.evaluate_egress(
                ContainerId(16),
                PacketMeta::egress(PacketProto::Tcp, src, port, pub_ip, 443, 512),
                now,
            );
            let v2 = fw.evaluate_egress(
                ContainerId(13),
                PacketMeta::egress(PacketProto::Tcp, src, port, allow_ip, 8443, 512),
                now,
            );
            let v3 = fw.evaluate_egress(
                ContainerId(14),
                PacketMeta::egress(PacketProto::Tcp, src, port, host_ip, 8080, 128),
                now,
            );
            if v1 == PacketVerdict::Allow {
                allows += 1;
            }
            if v2 == PacketVerdict::Allow {
                allows += 1;
            }
            if matches!(v3, PacketVerdict::Drop(_)) {
                drops += 1;
            }
        }
        let dt_eval = t0.elapsed();
        black_box((allows, drops));

        let t1 = Instant::now();
        let mut bytes_total = 0usize;
        for _ in 0..2_000 {
            let blob = fw.encode();
            let decoded = ContainerNetFirewall::decode(&blob).unwrap();
            bytes_total = bytes_total.wrapping_add(decoded.container_count());
        }
        let dt_codec = t1.elapsed();
        black_box(bytes_total);

        println!(
            "BENCH fw_eval_150k: {:.3} ms ({:.2} ns/op) allocs={:?}",
            dt_eval.as_secs_f64() * 1e3,
            dt_eval.as_nanos() as f64 / 150_000.0,
            alloc_eval
        );
        println!(
            "BENCH fw_encode_decode_2k: {:.3} ms ({:.2} us/op)",
            dt_codec.as_secs_f64() * 1e3,
            dt_codec.as_secs_f64() * 1e6 / 2_000.0,
        );
    }

    // 2. display_topology
    {
        let outputs = build_outputs_fixture();
        let mut store = DisplayProfileStore::new();
        let update = TopologyUpdate {
            arrangement: Some(LayoutArrangement::ExtendRight),
            primary: Some(String::from("HDMI-A-1")),
            monitors: vec![MonitorConfigPatch {
                name: String::from("HDMI-A-1"),
                width: Some(3840),
                height: Some(2160),
                refresh_mhz: Some(60_000),
                scale_pct: Some(150),
                ..Default::default()
            }],
            reset_auto: false,
        };
        let init =
            DisplayTopology::apply_update(&outputs, &mut store, &update, Some(8u64 << 30)).unwrap();
        black_box(&init);

        let (fp0, alloc_fp) = measure_allocs(|| outputs[1].mode_fingerprint());
        let (crc0, alloc_crc) = measure_allocs(|| store.config_crc32());
        black_box((fp0, crc0));

        let t0 = Instant::now();
        let mut acc = 0u64;
        for i in 0..5_000u32 {
            let fp = outputs[(i as usize) & 3].mode_fingerprint();
            let crc = store.config_crc32();
            acc = acc.wrapping_add(u64::from(fp ^ crc));
        }
        let dt_fp_crc = t0.elapsed();
        black_box(acc);

        let t1 = Instant::now();
        let mut px_sum = 0u64;
        for i in 0..2_000u32 {
            let topo = DisplayTopology::reconcile(&outputs, &store, Some(8u64 << 30)).unwrap();
            let applied =
                DisplayTopology::apply_update(&outputs, &mut store, &update, Some(8u64 << 30))
                    .unwrap();
            let (_, px, py) = applied
                .logical_to_monitor_pixel(1500 + (i as i32 % 400), 400)
                .unwrap();
            px_sum = px_sum.wrapping_add(u64::from(topo.virtual_physical_width + px + py));
        }
        let dt_topo = t1.elapsed();
        black_box(px_sum);

        println!(
            "BENCH disp_fp_crc_5k: {:.3} ms ({:.2} us/op) alloc_fp={:?} alloc_crc={:?}",
            dt_fp_crc.as_secs_f64() * 1e3,
            dt_fp_crc.as_secs_f64() * 1e6 / 5_000.0,
            alloc_fp,
            alloc_crc
        );
        println!(
            "BENCH disp_reconcile_apply_2k: {:.3} ms ({:.2} us/op)",
            dt_topo.as_secs_f64() * 1e3,
            dt_topo.as_secs_f64() * 1e6 / 2_000.0,
        );
    }

    // 3. zygote
    {
        let entry = build_entry_fixture();
        let caps = ZygoteHostCaps::from_entry(&entry);
        let spawn_cmd = ZygoteCommand::Spawn {
            app_id: 7,
            surface_id: 42,
            flags: SPAWN_FLAG_WAYLAND | SPAWN_FLAG_DIR_HOME,
            mem_limit_mib: 2048,
            program: String::from("firefox"),
            home_subpath: String::from("firefox"),
            mounts_csv: String::from("docs:rw,media:ro,games:cow,work:rw"),
            open_file: String::from("/grants/1/report.pdf"),
            wine_exe: String::new(),
            wine_workdir: String::new(),
            wine_args: String::new(),
        };

        let (_, alloc_matches) = measure_allocs(|| caps.matches_entry(&entry));

        let t0 = Instant::now();
        let mut matched = 0usize;
        for _ in 0..50_000 {
            if caps.matches_entry(&entry) {
                matched += 1;
            }
        }
        let dt_caps = t0.elapsed();
        assert_eq!(matched, 50_000);

        let t1 = Instant::now();
        let mut wire_sum = 0usize;
        for _ in 0..10_000 {
            let wire = encode_command(&spawn_cmd).unwrap();
            let decoded = decode_command(&wire).unwrap();
            if matches!(decoded, ZygoteCommand::Spawn { app_id: 7, .. }) {
                wire_sum += wire.len();
            }
        }
        let dt_wire = t1.elapsed();
        black_box(wire_sum);

        let t2 = Instant::now();
        let mut spawn_total = 0u64;
        for _ in 0..1_000 {
            let mut tbl = ZygoteGroupTable::new(String::from("desktop"), String::from("venus"), 1);
            tbl.mark_ready(0x3f);
            for j in 0..12u32 {
                let id = tbl
                    .enqueue_spawn(
                        100 + u64::from(j),
                        Some(0),
                        String::from("firefox"),
                        String::from("Firefox"),
                        SPAWN_FLAG_WAYLAND,
                        1024,
                        String::from("firefox"),
                        String::from("docs:rw"),
                        String::new(),
                    )
                    .unwrap();
                let _ = tbl.pop_command();
                tbl.apply_event(&ZygoteEvent::Spawned {
                    app_id: id,
                    guest_pid: 1000 + j,
                    spawn_us: 12_000,
                });
            }
            spawn_total += tbl.total_spawns;
        }
        let dt_tbl = t2.elapsed();
        black_box(spawn_total);

        println!(
            "BENCH zyg_matches_50k: {:.3} ms ({:.2} ns/op) alloc_matches={:?}",
            dt_caps.as_secs_f64() * 1e3,
            dt_caps.as_nanos() as f64 / 50_000.0,
            alloc_matches
        );
        println!(
            "BENCH zyg_wire_10k: {:.3} ms ({:.2} us/op)",
            dt_wire.as_secs_f64() * 1e3,
            dt_wire.as_secs_f64() * 1e6 / 10_000.0,
        );
        println!(
            "BENCH zyg_table_12k_spawns: {:.3} ms ({:.2} us/12-spawn)",
            dt_tbl.as_secs_f64() * 1e3,
            dt_tbl.as_secs_f64() * 1e6 / 1_000.0,
        );
    }

    // 4. shader_handles
    {
        let (mut reg, sess_items) = build_shader_registry_fixture();
        let ov_constants = [
            ("SHAPE_TIER", 2.0),
            ("BLUR_BLOCK", 4.0),
            ("DITHER", 1.0),
            ("GAMMA", 2.2),
            ("SAMPLES", 8.0),
            ("AA_MODE", 1.0),
            ("PASS", 3.0),
            ("FLAGS", 7.0),
        ];

        let (_, alloc_ov) = measure_allocs(|| canonical_overrides_hash(&ov_constants));

        // Pre-mint 8 handles so authorize + resolve cache hits are steady state.
        let mut minted = Vec::new();
        for (scope, sh, ename, _) in &sess_items {
            let (h, cached) = reg
                .resolve_and_mint(
                    *scope,
                    ShaderSourceKind::Wgsl,
                    *sh,
                    &[("SHAPE_TIER", 2.0), ("BLUR_BLOCK", 4.0)],
                    ename,
                    ename,
                    75,
                    |b| Ok::<u64, ()>(u64::from(b.code[0])),
                )
                .unwrap();
            assert!(!cached);
            minted.push((*scope, *sh, ename.as_str(), h));
        }

        let t0 = Instant::now();
        let mut ov_acc = 0u64;
        for _ in 0..20_000 {
            ov_acc ^= canonical_overrides_hash(&ov_constants);
        }
        let dt_ov = t0.elapsed();
        black_box(ov_acc);

        let t1 = Instant::now();
        let mut auth_acc = 0u64;
        for step in 0..50_000usize {
            let (scope, _, _, h) = minted[step & 7];
            let (_, payload) = reg.authorize(h, scope).unwrap();
            auth_acc = auth_acc.wrapping_add(*payload);
        }
        let dt_auth = t1.elapsed();
        black_box(auth_acc);

        let t2 = Instant::now();
        let mut res_acc = 0usize;
        for step in 0..10_000usize {
            let (scope, sh, ename, _) = minted[step & 7];
            let (h, cached) = reg
                .resolve_and_mint(
                    scope,
                    ShaderSourceKind::Wgsl,
                    sh,
                    &[("BLUR_BLOCK", 4.0), ("SHAPE_TIER", 2.0)],
                    ename,
                    ename,
                    75,
                    |_| Ok::<u64, ()>(0),
                )
                .unwrap();
            assert!(cached);
            res_acc += usize::from(h == minted[step & 7].3);
        }
        let dt_resolve = t2.elapsed();
        black_box(res_acc);

        let t3 = Instant::now();
        let mut revoked_total = 0usize;
        for step in 0..1_000usize {
            let sid = SurfaceId::new(100 + (step % 8) as u64).unwrap();
            let scope = SurfaceScope::Surface(sid);
            let (_, sh, ename, pack) = &sess_items[0];
            reg.register_pack(ShaderPackScope::Session, scope, pack)
                .unwrap();
            let _ = reg
                .resolve_and_mint(
                    scope,
                    ShaderSourceKind::Wgsl,
                    *sh,
                    &[("SHAPE_TIER", 2.0), ("BLUR_BLOCK", 4.0)],
                    ename,
                    ename,
                    75,
                    |b| Ok::<u64, ()>(u64::from(b.code[0])),
                )
                .unwrap();
            let rep = reg.revoke_surface(sid);
            revoked_total += rep.handles_revoked;
        }
        let dt_revoke = t3.elapsed();
        assert_eq!(revoked_total, 1_000);

        println!(
            "BENCH shd_overrides_20k: {:.3} ms ({:.2} ns/op) alloc_ov={:?}",
            dt_ov.as_secs_f64() * 1e3,
            dt_ov.as_nanos() as f64 / 20_000.0,
            alloc_ov
        );
        println!(
            "BENCH shd_authorize_50k: {:.3} ms ({:.2} ns/op)",
            dt_auth.as_secs_f64() * 1e3,
            dt_auth.as_nanos() as f64 / 50_000.0,
        );
        println!(
            "BENCH shd_resolve_hit_10k: {:.3} ms ({:.2} us/op)",
            dt_resolve.as_secs_f64() * 1e3,
            dt_resolve.as_secs_f64() * 1e6 / 10_000.0,
        );
        println!(
            "BENCH shd_reg_mint_revoke_1k: {:.3} ms ({:.2} us/op)",
            dt_revoke.as_secs_f64() * 1e3,
            dt_revoke.as_secs_f64() * 1e6 / 1_000.0,
        );
    }

    // 5. secret_vault_policy
    {
        let (mut broker, unlock_gen) = build_vault_fixture();
        let ssh_caller = CallerId(102);
        let ssh_scope = SecretScope::ssh_sign_only([2u8; 32]);
        let lease = broker
            .request_lease(
                ssh_caller,
                SecretEntryId(2),
                ssh_scope,
                false,
                Some(300_000),
                2_000,
            )
            .unwrap();
        let cfg = VaultPolicyConfig::default();

        let (_, alloc_req) = measure_allocs(|| {
            broker
                .request_lease(
                    CallerId(101),
                    SecretEntryId(1),
                    SecretScope::browser_origin("https://service.example:443"),
                    false,
                    Some(60_000),
                    2_100,
                )
                .unwrap()
        });
        let (_, alloc_sign) = measure_allocs(|| {
            broker
                .execute_with_lease(
                    lease.lease_id,
                    ssh_caller,
                    unlock_gen,
                    SecretOp::SignDigest { digest: [0x55; 32] },
                    2_200,
                )
                .unwrap()
        });
        let (_, alloc_verify) = measure_allocs(|| broker.audit_ring().verify_chain());
        let (_, alloc_crc) = measure_allocs(|| cfg.crc32().unwrap());

        let t0 = Instant::now();
        let mut sig_acc = 0u64;
        for i in 0..5_000u64 {
            let res = broker
                .execute_with_lease(
                    lease.lease_id,
                    ssh_caller,
                    unlock_gen,
                    SecretOp::SignDigest {
                        digest: [i as u8; 32],
                    },
                    2_300 + (i % 1_000),
                )
                .unwrap();
            if let SecretOpResult::Signature(sig) = res {
                sig_acc = sig_acc.wrapping_add(u64::from(sig[0]));
            }
            let denied = broker.execute_with_lease(
                lease.lease_id,
                ssh_caller,
                unlock_gen,
                SecretOp::ReadRawSecret,
                2_300 + (i % 1_000),
            );
            assert_eq!(denied, Err(VaultError::SecretNonExportable));
        }
        let dt_sign = t0.elapsed();
        black_box(sig_acc);

        let t1 = Instant::now();
        let mut ok_verify = 0usize;
        for _ in 0..200 {
            if broker.audit_ring().verify_chain() {
                ok_verify += 1;
            }
        }
        let dt_verify = t1.elapsed();
        assert_eq!(ok_verify, 200);

        let t2 = Instant::now();
        let mut meta_acc = 0usize;
        for _ in 0..1_000 {
            let blob = broker.export_policy_metadata().unwrap();
            let decoded = VaultPolicyConfig::decode(&blob).unwrap();
            let s = broker.status_summary();
            meta_acc += decoded.rules.len() + s.len();
        }
        let dt_meta = t2.elapsed();
        black_box(meta_acc);

        // Sanity check unused helper imports if needed
        let _ = build_entry_fixture();

        println!(
            "BENCH vlt_sign_and_denied_5k: {:.3} ms ({:.2} us/pair) alloc_req={:?} alloc_sign={:?}",
            dt_sign.as_secs_f64() * 1e3,
            dt_sign.as_secs_f64() * 1e6 / 5_000.0,
            alloc_req,
            alloc_sign
        );
        println!(
            "BENCH vlt_audit_verify_200x256: {:.3} ms ({:.2} us/op) alloc_verify={:?}",
            dt_verify.as_secs_f64() * 1e3,
            dt_verify.as_secs_f64() * 1e6 / 200.0,
            alloc_verify
        );
        println!(
            "BENCH vlt_meta_codec_summary_1k: {:.3} ms ({:.2} us/op) alloc_crc={:?}",
            dt_meta.as_secs_f64() * 1e3,
            dt_meta.as_secs_f64() * 1e6 / 1_000.0,
            alloc_crc
        );
    }
}

#[test]
fn firewall_o1_flow_hash_parity_idle_expiry_edge_cases_and_zero_alloc() {
    use cranos_runtime::container_net_firewall::FirewallError;

    // Register MAX_CONTAINERS (64) out of order to prove sorted binary-search index + exact encode order.
    let mut fw = ContainerNetFirewall::new();
    fw.add_host_ip(Ipv4Addr::new(192, 168, 1, 10)).unwrap();
    fw.add_protected_host_port(9443).unwrap();
    for raw_id in (1..=64u32).rev() {
        let mut prof = ContainerNetProfile::internet_only(ContainerId(raw_id));
        prof.rate_limit = EgressRateLimiterConfig {
            token_bucket: None,
            max_active_flows: 256,
            flow_idle_timeout_us: 10_000,
        };
        fw.upsert_container(prof).unwrap();
    }
    assert_eq!(fw.container_count(), 64);
    assert_eq!(
        fw.upsert_container(ContainerNetProfile::airgapped(ContainerId(65))),
        Err(FirewallError::TooManyContainers)
    );

    // Fill 256 flows in ContainerId(1), verify 257th hits FlowLimitExceeded.
    let src = Ipv4Addr::new(10, 200, 0, 1);
    let pub_ip = Ipv4Addr::new(8, 8, 8, 8);
    for port in 0..256u16 {
        assert_eq!(
            fw.evaluate_egress(
                ContainerId(1),
                PacketMeta::egress(PacketProto::Tcp, src, 1000 + port, pub_ip, 443, 64),
                1_000 + u64::from(port),
            ),
            PacketVerdict::Allow
        );
    }
    assert_eq!(fw.active_flow_count(ContainerId(1)), Some(256));
    assert_eq!(
        fw.evaluate_egress(
            ContainerId(1),
            PacketMeta::egress(PacketProto::Tcp, src, 9999, pub_ip, 443, 64),
            2_000,
        ),
        PacketVerdict::Drop(DropReason::FlowLimitExceeded)
    );

    // Explicit close_flow across head/middle/tail exercises backward-shift + swap_remove hash repair.
    for port in (0..256u16).step_by(2) {
        let key = cranos_runtime::container_net_firewall::FlowKey {
            proto: PacketProto::Tcp,
            local_port: 1000 + port,
            remote_ip: pub_ip,
            remote_port: 443,
        };
        assert!(fw.close_flow(ContainerId(1), key));
        assert!(!fw.close_flow(ContainerId(1), key));
    }
    assert_eq!(fw.active_flow_count(ContainerId(1)), Some(128));

    // Remaining odd ports still match, and 128 new ports reuse freed capacity cleanly.
    for port in (1..256u16).step_by(2) {
        assert_eq!(
            fw.evaluate_egress(
                ContainerId(1),
                PacketMeta::egress(PacketProto::Tcp, src, 1000 + port, pub_ip, 443, 64),
                2_500,
            ),
            PacketVerdict::Allow
        );
    }
    for port in 2000..2128u16 {
        assert_eq!(
            fw.evaluate_egress(
                ContainerId(1),
                PacketMeta::egress(PacketProto::Udp, src, port, pub_ip, 53, 64),
                2_600,
            ),
            PacketVerdict::Allow
        );
    }
    assert_eq!(fw.active_flow_count(ContainerId(1)), Some(256));

    // Steady-state 10k packet evaluations with 0 heap allocations.
    let (_, allocs_eval) = measure_allocs(|| {
        for i in 0..10_000u64 {
            let port = if (i & 1) == 0 {
                1000 + (((i as u16) % 128) * 2 + 1)
            } else {
                2000 + ((i as u16) % 128)
            };
            let proto = if (i & 1) == 0 {
                PacketProto::Tcp
            } else {
                PacketProto::Udp
            };
            let dport = if (i & 1) == 0 { 443 } else { 53 };
            assert_eq!(
                fw.evaluate_egress(
                    ContainerId(1),
                    PacketMeta::egress(proto, src, port, pub_ip, dport, 128),
                    2_650,
                ),
                PacketVerdict::Allow
            );
        }
    });
    assert_eq!(allocs_eval, (0, 0, 0));

    // Removing container in middle of swap_remove repairs container_index for swapped slot!
    assert!(fw.remove_container(ContainerId(64)));
    assert_eq!(fw.container_count(), 63);
    assert_eq!(
        fw.evaluate_egress(
            ContainerId(64),
            PacketMeta::egress(PacketProto::Tcp, src, 1234, pub_ip, 443, 64),
            3_000,
        ),
        PacketVerdict::Drop(DropReason::UnknownContainer)
    );
    assert!(fw.profile(ContainerId(1)).is_some());

    // Advance past idle_timeout_us so oldest flows sweep and expire cleanly.
    assert_eq!(
        fw.evaluate_egress(
            ContainerId(1),
            PacketMeta::egress(PacketProto::Tcp, src, 7777, pub_ip, 443, 64),
            20_000,
        ),
        PacketVerdict::Allow
    );
    assert_eq!(fw.active_flow_count(ContainerId(1)), Some(1));

    // encode_into & status_json_into parity + 0 allocs in steady state.
    let expected_blob = fw.encode();
    let expected_json = fw.status_json(2, None);
    let mut blob_buf = Vec::with_capacity(fw.encoded_len() + 64);
    let mut json_buf = String::with_capacity(expected_json.len() + 64);
    fw.encode_into(&mut blob_buf);
    fw.status_json_into(2, None, &mut json_buf);
    let (_, allocs_codec_into) = measure_allocs(|| {
        for _ in 0..50 {
            fw.encode_into(&mut blob_buf);
            fw.status_json_into(2, None, &mut json_buf);
        }
    });
    assert_eq!(allocs_codec_into, (0, 0, 0));
    assert_eq!(blob_buf, expected_blob);
    assert_eq!(json_buf, expected_json);
    assert_eq!(
        ContainerNetFirewall::decode(&blob_buf).unwrap().encode(),
        expected_blob
    );
}

#[test]
fn display_topology_parity_single_mode_overflow_and_zero_alloc() {
    use cranos_runtime::display_topology::SavedMonitorProfile;

    // Generate >64 modes (100 modes with duplicates & unsorted) to exercise both stack and heap paths.
    let mut modes_100 = Vec::new();
    for i in 0..50u32 {
        modes_100.push(ConnectorMode {
            width: 800 + i * 32,
            height: 600 + i * 16,
            refresh_mhz: 60_000 + (i % 4) * 15_000,
            preferred: i == 40,
        });
        modes_100.push(ConnectorMode {
            width: 800 + i * 32,
            height: 600 + i * 16,
            refresh_mhz: 60_000 + (i % 4) * 15_000,
            preferred: i == 40,
        });
    }
    let big_out = ConnectedOutput {
        connector_id: 9,
        name: String::from("DP-BIG"),
        crtc: 19,
        current_mode: Some(modes_100[80]),
        modes: modes_100,
    };
    let fp_big = big_out.mode_fingerprint();
    // Reference CRC check across sorted deduped set
    let mut ref_tuples: Vec<(u32, u32, u32, u8)> = big_out
        .modes
        .iter()
        .filter(|m| m.is_valid())
        .map(|m| (m.width, m.height, m.refresh_mhz, u8::from(m.preferred)))
        .collect();
    ref_tuples.sort_unstable();
    ref_tuples.dedup();
    let mut ref_raw = Vec::new();
    ref_raw.extend_from_slice(big_out.name.as_bytes());
    ref_raw.push(0);
    for (w, h, r, p) in ref_tuples {
        ref_raw.extend_from_slice(&w.to_le_bytes());
        ref_raw.extend_from_slice(&h.to_le_bytes());
        ref_raw.extend_from_slice(&r.to_le_bytes());
        ref_raw.push(p);
    }
    assert_eq!(fp_big, crc32_ieee(&ref_raw));

    // Zero-alloc checks for <=64 modes, config_crc32, encode_into, reconcile_into (even with Single!), and pointer clamp.
    let outputs = build_outputs_fixture();
    let mut store = DisplayProfileStore::new();
    store.arrangement = LayoutArrangement::Single(String::from("HDMI-A-1"));
    store.primary_connector = Some(String::from("HDMI-A-1"));
    store.upsert_profile(SavedMonitorProfile {
        name: String::from("HDMI-A-1"),
        mode_fingerprint: outputs[1].mode_fingerprint(),
        width: 3840,
        height: 2160,
        refresh_mhz: 60_000,
        scale_pct: 150,
        custom_x: 0,
        custom_y: 0,
        enabled: true,
        primary: true,
    });

    let encoded_ref = store.encode();
    let crc_expected = u32::from_le_bytes(encoded_ref[encoded_ref.len() - 4..].try_into().unwrap());
    assert_eq!(store.config_crc32(), crc_expected);
    let mut encode_buf = Vec::with_capacity(store.encoded_len() + 32);
    let mut topo_buf = DisplayTopology::reconcile(&outputs, &store, Some(8u64 << 30)).unwrap();

    let (_, allocs_disp) = measure_allocs(|| {
        for i in 0..500u32 {
            let fp = outputs[(i as usize) & 3].mode_fingerprint();
            assert_ne!(fp, 0);
            assert_eq!(store.config_crc32(), crc_expected);
            store.encode_into(&mut encode_buf);
            DisplayTopology::reconcile_into(&outputs, &store, Some(8u64 << 30), &mut topo_buf)
                .unwrap();
            let _ = topo_buf.clamp_logical_pointer(-50, 9999);
            let _ = topo_buf.logical_to_monitor_pixel(500, 500).unwrap();
        }
    });
    assert_eq!(allocs_disp, (0, 0, 0));
    assert_eq!(encode_buf, encoded_ref);
    assert_eq!(
        topo_buf,
        DisplayTopology::reconcile(&outputs, &store, Some(8u64 << 30)).unwrap()
    );

    // >8 outputs (10 monitors) exercises heap spill inside reconcile_into cleanly.
    let mut many_outputs = Vec::new();
    for idx in 0..10u32 {
        let mut out = outputs[idx as usize % 4].clone();
        out.connector_id = 100 + idx;
        out.name = format!("DP-{idx}");
        many_outputs.push(out);
    }
    let topo_10 =
        DisplayTopology::reconcile(&many_outputs, &DisplayProfileStore::new(), None).unwrap();
    assert_eq!(topo_10.active_display_count(), 10);
}

#[test]
fn zygote_wire_parity_caps_queue_churn_and_zero_alloc() {
    use cranos_runtime::zygote::{decode_command_into, encode_command_into};

    let entry = build_entry_fixture();
    let caps = ZygoteHostCaps::from_entry(&entry);
    let mut mismatch_mount = entry.clone();
    mismatch_mount.mounts[2].mode = MountMode::ReadOnly;
    let mut mismatch_home = entry.clone();
    mismatch_home.home_dir = Some(String::from("other"));

    let mut wire_buf = Vec::with_capacity(512);
    let spawn = ZygoteCommand::Spawn {
        app_id: 42,
        surface_id: 99,
        flags: SPAWN_FLAG_WAYLAND | SPAWN_FLAG_DIR_HOME,
        mem_limit_mib: 2048,
        program: String::from("wine"),
        home_subpath: String::from("wine"),
        mounts_csv: String::from("docs:rw,work:rw"),
        open_file: String::from("/grants/1/doc.pdf"),
        wine_exe: String::from("/host/app/App.exe"),
        wine_workdir: String::from("/host/app"),
        wine_args: String::from("--safe"),
    };
    let expected_wire = encode_command(&spawn).unwrap();
    let mut decoded_cmd = ZygoteCommand::Spawn {
        app_id: 0,
        surface_id: 0,
        flags: 0,
        mem_limit_mib: 0,
        program: String::with_capacity(64),
        home_subpath: String::with_capacity(64),
        mounts_csv: String::with_capacity(64),
        open_file: String::with_capacity(64),
        wine_exe: String::with_capacity(64),
        wine_workdir: String::with_capacity(64),
        wine_args: String::with_capacity(64),
    };

    let (_, allocs_zyg) = measure_allocs(|| {
        for _ in 0..1_000 {
            assert!(caps.matches_entry(&entry));
            assert!(!caps.matches_entry(&mismatch_mount));
            assert!(!caps.matches_entry(&mismatch_home));
            encode_command_into(&spawn, &mut wire_buf).unwrap();
            decode_command_into(&wire_buf, &mut decoded_cmd).unwrap();
        }
    });
    assert_eq!(allocs_zyg, (0, 0, 0));
    assert_eq!(wire_buf, expected_wire);
    assert_eq!(decoded_cmd, spawn);

    // Warm ZygoteGroupTable kill/focus/open_file/pop_command churn without allocations.
    let mut tbl = ZygoteGroupTable::new(String::from("desktop"), String::from("venus"), 1);
    tbl.mark_ready(0x3f);
    let app_id = tbl
        .enqueue_spawn(
            1,
            Some(0),
            String::from("chrome"),
            String::from("Chrome"),
            SPAWN_FLAG_WAYLAND,
            1024,
            String::from("chrome"),
            String::new(),
            String::new(),
        )
        .unwrap();
    assert!(tbl.pop_command().is_some());
    assert!(tbl.apply_event(&ZygoteEvent::Spawned {
        app_id,
        guest_pid: 500,
        spawn_us: 10_000,
    }));
    // Warm VecDeque capacity across 4 items, then verify steady-state Kill/Focus/pop churn allocates 0 bytes.
    tbl.enqueue_focus(app_id).unwrap();
    assert_eq!(tbl.pop_command(), Some(ZygoteCommand::Focus { app_id }));
    let (_, allocs_q) = measure_allocs(|| {
        for _ in 0..500 {
            tbl.enqueue_focus(app_id).unwrap();
            assert_eq!(tbl.pop_command(), Some(ZygoteCommand::Focus { app_id }));
        }
    });
    assert_eq!(allocs_q, (0, 0, 0));
}

#[test]
fn shader_handles_overrides_slab_stage_cache_and_zero_alloc() {
    // Verify canonical_overrides_hash exact parity across 0, 1, 8, and 32 (>16 heap spill) constants
    // including duplicate last-wins and signed zero bits.
    assert_eq!(canonical_overrides_hash(&[]), 0);
    let single = canonical_overrides_hash(&[("ONLY", -0.0)]);
    let single_pos = canonical_overrides_hash(&[("ONLY", 0.0)]);
    assert_ne!(single, single_pos);

    let ov_8 = [
        ("A", 1.0),
        ("Z", 9.0),
        ("M", 4.0),
        ("B", 2.0),
        ("M", 5.0), // duplicate overrides M=4.0
        ("K", 3.0),
        ("D", 7.0),
        ("Q", 8.0),
    ];
    let ov_8_reordered = [
        ("Q", 8.0),
        ("M", 5.0),
        ("D", 7.0),
        ("A", 1.0),
        ("K", 3.0),
        ("Z", 9.0),
        ("B", 2.0),
    ];
    assert_eq!(
        canonical_overrides_hash(&ov_8),
        canonical_overrides_hash(&ov_8_reordered)
    );

    // >16 unique keys test heap spill equivalence regardless of input permutation.
    let names_32: Vec<String> = (0..32u32).map(|i| format!("CONST_{i:02}")).collect();
    let pairs_fwd: Vec<(&str, f64)> = names_32
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i as f64))
        .collect();
    let pairs_rev: Vec<(&str, f64)> = names_32
        .iter()
        .enumerate()
        .rev()
        .map(|(i, s)| (s.as_str(), i as f64))
        .collect();
    assert_eq!(
        canonical_overrides_hash(&pairs_fwd),
        canonical_overrides_hash(&pairs_rev)
    );

    // Warm registry: 0-alloc canonical_overrides_hash (<=16), authorize, resolve_and_mint cache hit,
    // resolve_cached_stage hit, and warm slot reuse on revoke_surface_into + mint!
    let (mut reg, sess_items) = build_shader_registry_fixture();
    let mut handles = Vec::new();
    for (scope, sh, ename, _) in &sess_items {
        let (h, cached) = reg
            .resolve_and_mint(
                *scope,
                ShaderSourceKind::Wgsl,
                *sh,
                &[("SHAPE_TIER", 2.0), ("BLUR_BLOCK", 4.0)],
                ename,
                ename,
                75,
                |b| Ok::<u64, ()>(u64::from(b.code[0])),
            )
            .unwrap();
        assert!(!cached);
        handles.push((*scope, *sh, ename.as_str(), h));
    }

    let (_, allocs_hot) = measure_allocs(|| {
        for step in 0..1_000usize {
            let _ = canonical_overrides_hash(&ov_8);
            let (scope, sh, ename, h) = handles[step & 7];
            let (_, val) = reg.authorize(h, scope).unwrap();
            assert!(*val > 0);
            let (h2, cached) = reg
                .resolve_and_mint(
                    scope,
                    ShaderSourceKind::Wgsl,
                    sh,
                    &[("BLUR_BLOCK", 4.0), ("SHAPE_TIER", 2.0)],
                    ename,
                    ename,
                    75,
                    |_| Ok::<u64, ()>(0),
                )
                .unwrap();
            assert!(cached);
            assert_eq!(h2, h);
            let looked = reg
                .resolve_cached_stage(
                    scope,
                    ShaderSourceKind::Wgsl,
                    sh,
                    &[("BLUR_BLOCK", 4.0), ("SHAPE_TIER", 2.0)],
                    ename,
                    ename,
                    75,
                )
                .unwrap();
            assert_eq!(
                looked,
                cranos_runtime::shader_handles::StageLookupResult::Cached { handle: h }
            );
        }
    });
    assert_eq!(allocs_hot, (0, 0, 0));

    // Verify revoked handle fails even after same slab slot is reused by a newly minted handle!
    let s1 = SurfaceId::new(1).unwrap();
    let old_h1 = handles[0].3;
    let mut reclaimed_buf = Vec::with_capacity(8);
    let (packs_rm, handles_rm) = reg.revoke_surface_into(s1, &mut reclaimed_buf);
    assert_eq!((packs_rm, handles_rm), (1, 1));
    assert!(matches!(
        reg.authorize(old_h1, SurfaceScope::Surface(s1)),
        Err(cranos_runtime::shader_handles::ShaderRegistryError::InvalidOrRevokedHandle)
    ));
    let new_h1 = reg
        .mint_from_trusted_blob(
            ShaderPackScope::Session,
            SurfaceScope::Surface(s1),
            cranos_runtime::shader_handles::TrustedShaderOrigin::TrustedBuilderCompiler,
            &dummy_crnv(75, 0xEE),
            UnifiedShaderKey::from_wgsl("fn fs_new() {}", &[], "fs_new", 0xCAFE_BABE_2601_0001, 75),
            0xEE,
        )
        .unwrap();
    assert_ne!(new_h1, old_h1);
    assert!(matches!(
        reg.authorize(old_h1, SurfaceScope::Surface(s1)),
        Err(cranos_runtime::shader_handles::ShaderRegistryError::InvalidOrRevokedHandle)
    ));
    assert_eq!(
        *reg.authorize(new_h1, SurfaceScope::Surface(s1)).unwrap().1,
        0xEE
    );
}

#[test]
fn vault_broker_lease_sign_verify_crc_zero_alloc_and_adversarial() {
    let (mut broker, unlock_gen) = build_vault_fixture();
    let ssh_caller = CallerId(102);
    let ssh_scope = SecretScope::ssh_sign_only([2u8; 32]);
    let bank_caller = CallerId(101);
    let bank_scope = SecretScope::browser_origin("https://service.example:443");

    // Pump 400 audit entries to force VecDeque wrap-around so both as_slices() segments are non-empty!
    let ssh_lease = broker
        .request_lease(
            ssh_caller,
            SecretEntryId(2),
            ssh_scope,
            false,
            Some(300_000),
            2_000,
        )
        .unwrap();
    let bank_lease = broker
        .request_lease(
            bank_caller,
            SecretEntryId(1),
            bank_scope,
            false,
            Some(300_000),
            2_000,
        )
        .unwrap();
    for step in 0..160u64 {
        let _ = broker
            .execute_with_lease(
                ssh_lease.lease_id,
                ssh_caller,
                unlock_gen,
                SecretOp::SignDigest {
                    digest: [step as u8; 32],
                },
                2_100 + step,
            )
            .unwrap();
    }
    assert!(broker.audit_ring().total_recorded() > 400);
    assert!(broker.audit_ring().verify_chain());

    // Exact byte parity checks for export_policy_metadata_into, status_summary_into, crc32, encode_into.
    let expected_meta = broker.export_policy_metadata().unwrap();
    let expected_summary_pre = broker.status_summary();
    assert!(expected_summary_pre.contains("audit="));
    let expected_cfg = VaultPolicyConfig::decode(&expected_meta).unwrap();
    let expected_crc =
        u32::from_le_bytes(expected_meta[expected_meta.len() - 4..].try_into().unwrap());
    assert_eq!(expected_cfg.crc32().unwrap(), expected_crc);

    let mut meta_buf = Vec::with_capacity(expected_meta.len() + 64);
    let mut cfg_buf = Vec::with_capacity(expected_meta.len() + 64);
    let mut summary_buf = String::with_capacity(128);
    let mut audit_buf = Vec::with_capacity(300);

    // Steady-state 0-allocation verification across ALL hot paths!
    let (_, allocs_vault) = measure_allocs(|| {
        for i in 0..200u64 {
            let now = 2_500 + (i % 500);
            // Warm lease reuse: note active_leases Vec capacity already grew cleanly above if needed,
            // verify request_lease itself doesn't clone label String when slots exist; test execute + verify + crc + *_into:
            let sig = broker
                .execute_with_lease(
                    ssh_lease.lease_id,
                    ssh_caller,
                    unlock_gen,
                    SecretOp::SignDigest {
                        digest: [i as u8; 32],
                    },
                    now,
                )
                .unwrap();
            assert!(matches!(sig, SecretOpResult::Signature(_)));
            assert_eq!(
                broker.execute_with_lease(
                    ssh_lease.lease_id,
                    ssh_caller,
                    unlock_gen,
                    SecretOp::ReadRawSecret,
                    now,
                ),
                Err(VaultError::SecretNonExportable)
            );
            assert!(matches!(
                broker
                    .execute_with_lease(
                        bank_lease.lease_id,
                        bank_caller,
                        unlock_gen,
                        SecretOp::CopyToClipboard {
                            ttl_ms: Some(5_000)
                        },
                        now,
                    )
                    .unwrap(),
                SecretOpResult::CopiedToClipboard { .. }
            ));
            assert!(broker.audit_ring().verify_chain());
            broker.audit_ring().write_entries_into(&mut audit_buf);
            assert_eq!(audit_buf.len(), 256);
            assert_eq!(expected_cfg.crc32().unwrap(), expected_crc);
            expected_cfg.encode_into(&mut cfg_buf).unwrap();
            broker.export_policy_metadata_into(&mut meta_buf).unwrap();
            broker.status_summary_into(&mut summary_buf);
        }
    });
    assert_eq!(allocs_vault, (0, 0, 0));
    assert_eq!(cfg_buf, expected_meta);
    assert_eq!(meta_buf, expected_meta);
    assert_eq!(summary_buf, broker.status_summary());

    // Also test request_lease itself does zero allocations when active_leases has warm capacity.
    let (_, allocs_req_warm) = measure_allocs(|| {
        let l = broker
            .request_lease(
                ssh_caller,
                SecretEntryId(2),
                ssh_scope,
                false,
                Some(10_000),
                3_000,
            )
            .unwrap();
        assert_eq!(l.entry_id, SecretEntryId(2));
    });
    assert_eq!(allocs_req_warm, (0, 0, 0));

    // Tampered audit slice across wrapped ring fails cleanly.
    broker.audit_ring().write_entries_into(&mut audit_buf);
    assert!(cranos_runtime::secret_vault_policy::verify_audit_slice(
        &audit_buf
    ));
    audit_buf[200].timestamp_ms ^= 1;
    assert!(!cranos_runtime::secret_vault_policy::verify_audit_slice(
        &audit_buf
    ));
}
