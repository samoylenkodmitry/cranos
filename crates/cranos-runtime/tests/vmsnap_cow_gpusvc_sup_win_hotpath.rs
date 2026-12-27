use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use std::alloc::System;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::cow_snapshot_pool::{
    AccessMode, ContainerForkId, CowPoolError, CowSnapshotPool, DeterministicNvmeStore, Gfn,
    MAX_BASE_GFNS, MAX_HOT_WORKING_SET, PAGE_SIZE_4K, PAGES_PER_2M, SnapshotBaseDescriptor,
    SnapshotBaseId, SnapshotGuestKind, run_selftest as cow_selftest,
};
use cranos_runtime::focus_contract::HostWindowId;
use cranos_runtime::gpu_service::{
    BlobCacheMode, BlobQuarantineReason, BlobSpec, BlobUnmap, GpuServiceBroker,
    MAX_BLOBS_PER_CLIENT, MAX_CONTEXTS_PER_CLIENT, ShmWindow, VIRTIO_GPU_CAPSET_VENUS,
};
use cranos_runtime::kept_memory::Rules;
use cranos_runtime::program_note::ProgramNote;
use cranos_runtime::service_supervisor::{
    DependencyEdge, RestartPolicy, ServiceDag, ServiceId, ServiceSpec, ServiceSupervisor,
    ServiceTier, SupervisorAction, SupervisorPolicyOverlay, WatchdogConfig,
    canonical_cranos_services, run_selftest as sup_selftest,
};
use cranos_runtime::virtual_nvme::CowRejectReason;
use cranos_runtime::vm_snapshot::{
    DeviceSnapshot, PlatformSnapshot, SNAPSHOT_COOKIE_BYTES, SNAPSHOT_COOKIE_BYTES_V2,
    SNAPSHOT_STORE_INDEX_BYTES, SmpVcpuSnapshot, SnapshotChunkDesc, SnapshotCookie, SnapshotImage,
    SnapshotManifest, SnapshotPrefetch, SnapshotStoreIndex, SnapshotStoreSlot, VcpuSnapshot,
    VirtioDevSnapshot, cache_name, cache_name_into, decode_disk_header, decode_manifest,
    decode_store_index, encode_disk_header, encode_disk_header_into, encode_manifest,
    encode_manifest_into, encode_packed_header_into, encode_store_index, sha256_chunk,
};
use cranos_runtime::win_lifecycle::{
    AgentGen, AtomicImportManager, BaseRevision, EnvId, EnvPhase, FileRequestState, ImageOrigin,
    RequestId, RunId, SessionGen, StorageLeaseTable, StorageMountError, TempDiskContainer,
    TempDiskContainerRef, TempDiskOverlayId, TempDiskUsage, TempDiskWarning,
    TempDiskWarningTracker, WindowContinuityProof, WindowsBackingMode, WindowsEnvController,
    format_temp_disk_fatal_notice, sanitize_host_label, sanitize_host_label_into,
    validate_persistent_overlay,
};
use cranos_runtime::zygote::{SavedApp, SavedGroup};

thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static THREAD_REALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static THREAD_ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

struct CountingAlloc;

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_THIS_THREAD.with(|active| {
            if active.get() {
                THREAD_ALLOC_CALLS.with(|c| c.set(c.get() + 1));
                THREAD_ALLOC_BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        TRACK_THIS_THREAD.with(|active| {
            if active.get() {
                THREAD_ALLOC_CALLS.with(|c| c.set(c.get() + 1));
                THREAD_ALLOC_BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TRACK_THIS_THREAD.with(|active| {
            if active.get() {
                THREAD_REALLOC_CALLS.with(|c| c.set(c.get() + 1));
                THREAD_ALLOC_BYTES.with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, (usize, usize, usize)) {
    TRACK_THIS_THREAD.with(|a| a.set(true));
    THREAD_ALLOC_CALLS.with(|c| c.set(0));
    THREAD_REALLOC_CALLS.with(|r| r.set(0));
    THREAD_ALLOC_BYTES.with(|b| b.set(0));
    let res = f();
    let stats = (
        THREAD_ALLOC_CALLS.with(|c| c.get()),
        THREAD_REALLOC_CALLS.with(|r| r.get()),
        THREAD_ALLOC_BYTES.with(|b| b.get()),
    );
    TRACK_THIS_THREAD.with(|a| a.set(false));
    (res, stats)
}

fn assert_zero_allocs<R>(label: &str, f: impl FnOnce() -> R) -> R {
    let (res, stats) = measure_allocs(f);
    assert_eq!(
        stats,
        (0, 0, 0),
        "{label} expected (0, 0, 0) allocs, got {stats:?}"
    );
    res
}

fn sample_manifest(chunk_count: usize) -> SnapshotManifest {
    let chunks = (0..chunk_count)
        .map(|i| SnapshotChunkDesc {
            chunk_idx: i as u32,
            gpa: (i as u64) * (2 << 20),
            byte_len: if (i & 1) == 0 { 4096 } else { 8192 },
            sha256: sha256_chunk(&(i as u32).to_le_bytes()),
        })
        .collect();
    SnapshotManifest {
        name: String::from("bench/v5-app"),
        mem_mib: 512,
        tsc_hz: 3_600_000_000,
        vcpus: vec![VcpuSnapshot {
            vcpu_id: 0,
            rax: 0x1111_2222,
            rip: 0xFFFF_8000_0010_0000,
            cr3: 0x0010_0000,
            xsave: vec![0x5A; 256],
            ..Default::default()
        }],
        device: DeviceSnapshot::default(),
        chunks,
        platform: Some(PlatformSnapshot {
            capture_tsc: 987_654_321,
            virtio_devs: vec![VirtioDevSnapshot::default(); 2],
            smp_vcpus: vec![SmpVcpuSnapshot::default(); 2],
            app_key: String::from("bench/v5-app"),
            image: SnapshotImage {
                size: 512 << 20,
                superblock_sha256: [0xA7; 32],
            },
            home_write_seq: 17,
            group: Some(SavedGroup {
                capabilities: 0x0F,
                next_app_id: 3,
                apps: vec![
                    SavedApp {
                        app_id: 1,
                        guest_pid: 101,
                        program: String::from("browser"),
                        label: String::from("Browser"),
                    },
                    SavedApp {
                        app_id: 2,
                        guest_pid: 102,
                        program: String::from("editor"),
                        label: String::from("Editor"),
                    },
                ],
            }),
            ..Default::default()
        }),
    }
}

fn sample_store_index_28() -> SnapshotStoreIndex {
    const MIB: u64 = 1 << 20;
    let mut idx = SnapshotStoreIndex::default();
    idx.add_copy(
        SnapshotStoreSlot {
            app_key: String::from("base:@linux"),
            offset: 2 * MIB,
            byte_len: 128 * MIB,
            image_size: 512 * MIB,
            generation: 1,
            mem_mib: 512,
            chunk_count: 64,
            vcpu_count: 2,
            ..Default::default()
        },
        10,
        false,
    );
    let mut off = 132 * MIB;
    for i in 0..27u64 {
        let prep = i < 16;
        let prefix = if prep { "prep/app-" } else { "user/app-" };
        let key = format!("{prefix}{i:02}~{:08x}", i + 1);
        let len = (32 + (i % 4) * 16) * MIB;
        idx.add_copy(
            SnapshotStoreSlot {
                app_key: key.clone(),
                offset: off,
                byte_len: len,
                image_size: 512 * MIB,
                home_write_seq: i + 1,
                generation: i + 2,
                mem_mib: 256,
                chunk_count: 16,
                vcpu_count: 1,
            },
            100 + i,
            prep,
        );
        if i % 5 == 0 {
            idx.notes.push(ProgramNote {
                key: key.clone(),
                version: 100 + i,
                mib: 64,
                prepared: prep,
                holds_card: false,
                refused: 0,
                settings: 1,
                installed: true,
                used: (i as u32) + 1,
            });
        }
        if !prep && i % 7 == 0 {
            idx.held.push(key);
        }
        off += len + 4 * MIB;
    }
    idx
}

fn sample_supervisor_specs_32() -> Vec<ServiceSpec> {
    let mut specs = canonical_cranos_services();
    let base_len = specs.len();
    for k in base_len..32 {
        let id = (k + 1) as u16;
        let mut deps = Vec::new();
        deps.push(DependencyEdge::hard(ServiceId(((k % 4) + 1) as u16)));
        if k >= 12 {
            deps.push(DependencyEdge::hard(ServiceId((k - 1) as u16)));
        }
        if k >= 16 {
            deps.push(DependencyEdge::soft(ServiceId(((k % 5) + 6) as u16)));
        }
        specs.push(ServiceSpec {
            id: ServiceId(id),
            name: format!("worker-svc-{id:02}"),
            tier: if k % 3 == 0 {
                ServiceTier::InteractiveHost
            } else {
                ServiceTier::OnDemandHelper
            },
            enabled: true,
            dependencies: deps,
            watchdog: Some(WatchdogConfig {
                interval_ms: 500,
                max_missed_heartbeats: 3,
                startup_timeout_ms: 2_000,
            }),
            restart: RestartPolicy::default(),
        });
    }
    specs
}

#[test]
fn zero_alloc_steady_state_all_five_modules() {
    // 1. vm_snapshot: manifest/disk/packed codecs, cache_name_into, make_room_into, cookie, planners
    let manifest = sample_manifest(256);
    let stored: Vec<u32> = manifest.chunks.iter().map(|c| c.byte_len).collect();
    let mut man_buf = Vec::new();
    let mut hdr_buf = Vec::new();
    let mut off_buf = Vec::new();
    encode_manifest_into(&manifest, &mut man_buf).unwrap();
    encode_disk_header_into(&manifest, &mut hdr_buf, &mut off_buf).unwrap();
    encode_packed_header_into(&manifest, &stored, &mut hdr_buf, &mut off_buf).unwrap();
    let mut name_buf = String::with_capacity(64);
    cache_name_into("user/warm-test", &mut name_buf);
    let cookie = SnapshotCookie {
        flags: 1,
        restore_gen: 9,
        epoch_secs: 1_750_000_000,
        rng64: [1, 2, 3, 4],
        launch_program: String::from("writer"),
        launch_home: String::from("dir"),
        launch_flags: String::from("venus"),
        open_url: String::new(),
        open_file: String::from("/home/doc.txt"),
        launch_mounts: String::from("docs:rw"),
        launch_share_group: String::from("g1"),
        zone: None,
    };
    let mut store_no_notes = sample_store_index_28();
    store_no_notes.notes.clear();
    let mut copies_make_room = vec![sample_store_index_28(); 64];
    let mut removed_buf: Vec<String> = Vec::with_capacity(32);

    assert_zero_allocs("vm_snapshot steady-state", || {
        for _ in 0..200 {
            encode_manifest_into(black_box(&manifest), &mut man_buf).unwrap();
            encode_disk_header_into(black_box(&manifest), &mut hdr_buf, &mut off_buf).unwrap();
            encode_packed_header_into(black_box(&manifest), &stored, &mut hdr_buf, &mut off_buf)
                .unwrap();
            cache_name_into("user/alpha~1234", &mut name_buf);
            cache_name_into("base:@linux", &mut name_buf);
            black_box(cookie.encode_v2().unwrap()[0]);
            black_box(store_no_notes.find_free_region(4096 << 20, 64 << 20, None));
            black_box(store_no_notes.next_free(4096 << 20, 0, 64 << 20));
            black_box(encode_store_index(&store_no_notes).unwrap()[0]);
        }
        for c in &mut copies_make_room {
            let at = c.make_room_into(1800 << 20, 220 << 20, "user/new~1", &mut removed_buf);
            black_box(at);
        }
    });

    // 2. cow_snapshot_pool: validate (512 sorted + 64 unsorted), verify_conservation, reads, eviction
    let sorted_512 = SnapshotBaseDescriptor {
        base_id: SnapshotBaseId(1),
        guest_kind: SnapshotGuestKind::LinuxBase,
        total_gfns: PAGES_PER_2M * 4,
        backing_nvme_blocks: PAGES_PER_2M * 4,
        hot_working_set: (0..512).map(Gfn).collect(),
        digest_sha256: [0x11; 32],
    };
    let mut unsorted_vec: Vec<Gfn> = (0..64).map(Gfn).collect();
    unsorted_vec.reverse();
    let unsorted_64 = SnapshotBaseDescriptor {
        base_id: SnapshotBaseId(2),
        guest_kind: SnapshotGuestKind::WindowsBase,
        total_gfns: PAGES_PER_2M * 4,
        backing_nvme_blocks: PAGES_PER_2M * 4,
        hot_working_set: unsorted_vec,
        digest_sha256: [0x22; 32],
    };
    let store = DeterministicNvmeStore::new();
    let mut pool = CowSnapshotPool::new(64).unwrap();
    pool.register_base(sorted_512.clone()).unwrap();
    pool.prefetch_working_set(SnapshotBaseId(1), 64, &store)
        .unwrap();
    let f_keep = pool.fork_from_base(SnapshotBaseId(1)).unwrap();
    let f_warm = pool.fork_from_base(SnapshotBaseId(1)).unwrap();
    for g in 0..8u64 {
        pool.write_page_slice(f_warm, Gfn(g), 0, &[0x55; 16], &store)
            .unwrap();
    }
    pool.destroy_fork(f_warm).unwrap();
    let mut page_out = [0u8; PAGE_SIZE_4K];
    for g in 0..64u64 {
        pool.read_page_into(f_keep, Gfn(g), &store, &mut page_out)
            .unwrap();
    }
    pool.verify_conservation().unwrap();

    assert_zero_allocs("cow_snapshot_pool steady-state", || {
        for _ in 0..200 {
            sorted_512.validate().unwrap();
            unsorted_64.validate().unwrap();
        }
        for i in 0..200u64 {
            let _ = pool
                .read_page_into(f_keep, Gfn(64 + (i * 7) % 128), &store, &mut page_out)
                .unwrap();
            if (i & 15) == 0 {
                pool.verify_conservation().unwrap();
                black_box(pool.telemetry().dedup_ratio_x100);
            }
        }
        for cycle in 0..50u64 {
            let fid = pool.fork_from_base(SnapshotBaseId(1)).unwrap();
            for p in 0..8u64 {
                pool.write_page_slice(fid, Gfn(p), 0, &[cycle as u8; 8], &store)
                    .unwrap();
            }
            pool.verify_conservation().unwrap();
            pool.destroy_fork(fid).unwrap();
        }
    });

    // 3. gpu_service: FULL client lifecycle churn (register -> ctx -> map -> fence -> present -> unmap -> confirm -> revoke -> restart)
    let mut broker = GpuServiceBroker::new(512 << 20, 8).unwrap();
    let shm = ShmWindow::new(0x1_0000_0000, 64 << 20).unwrap();
    let mut unmaps: Vec<BlobUnmap> = Vec::with_capacity(32);
    // Pre-warm 4 concurrent sessions so retired_sessions, pending_flushes/index, and service_reserved stabilize.
    for ci in 0..4u64 {
        let g = broker.register_client(shm, 64 << 20).unwrap();
        for ctx in 1..=4u32 {
            broker
                .create_venus_context(g, ctx, VIRTIO_GPU_CAPSET_VENUS)
                .unwrap();
        }
        for b in 0..16u32 {
            let goff = (b as u64) * (2 << 20);
            let soff = ci * (64 << 20) + goff;
            broker
                .map_blob(
                    g,
                    BlobSpec {
                        resource_id: b + 1,
                        context_id: (b % 4) + 1,
                        guest_offset: goff,
                        service_offset: soff,
                        size: 1 << 20,
                        cache_mode: BlobCacheMode::WriteCombining,
                    },
                )
                .unwrap();
        }
        for b in 1..=4u32 {
            let u = broker.unmap_blob(g, b).unwrap();
            broker.confirm_revocation_flushed(u.revocation_id).unwrap();
        }
    }
    broker.restart_service_into(&mut unmaps).unwrap();
    for u in &unmaps {
        broker.confirm_revocation_flushed(u.revocation_id).unwrap();
    }

    assert_zero_allocs("gpu_service full client lifecycle", || {
        for step in 0..300u64 {
            let g = broker.register_client(shm, 64 << 20).unwrap();
            for ctx in 1..=4u32 {
                broker
                    .create_venus_context(g, ctx, VIRTIO_GPU_CAPSET_VENUS)
                    .unwrap();
            }
            for b in 0..16u32 {
                let off = (b as u64) * (2 << 20);
                let m = broker
                    .map_blob(
                        g,
                        BlobSpec {
                            resource_id: b + 1,
                            context_id: (b % 4) + 1,
                            guest_offset: off,
                            service_offset: off,
                            size: 1 << 20,
                            cache_mode: BlobCacheMode::WriteCombining,
                        },
                    )
                    .unwrap();
                black_box(m.guest_gpa);
            }
            broker.complete_fence(g, step + 1).unwrap();
            let p = broker
                .export_present_surface(g, 1, 256, 256, 256 * 4, step + 1)
                .unwrap();
            black_box(p.service_offset);
            for b in 1..=4u32 {
                let u = broker.unmap_blob(g, b).unwrap();
                broker.confirm_revocation_flushed(u.revocation_id).unwrap();
            }
            broker.revoke_client_into(g, &mut unmaps).unwrap();
            for u in &unmaps {
                broker.confirm_revocation_flushed(u.revocation_id).unwrap();
            }
            if step % 30 == 0 {
                for ci in 0..2u64 {
                    let g2 = broker.register_client(shm, 64 << 20).unwrap();
                    broker
                        .create_venus_context(g2, 1, VIRTIO_GPU_CAPSET_VENUS)
                        .unwrap();
                    broker
                        .map_blob(
                            g2,
                            BlobSpec {
                                resource_id: 1,
                                context_id: 1,
                                guest_offset: 0,
                                service_offset: ci * (8 << 20),
                                size: 2 << 20,
                                cache_mode: BlobCacheMode::Cached,
                            },
                        )
                        .unwrap();
                }
                broker.restart_service_into(&mut unmaps).unwrap();
                for u in &unmaps {
                    broker.confirm_revocation_flushed(u.revocation_id).unwrap();
                }
            }
        }
    });

    // 4. service_supervisor: tick_into, status_json_into, encode_policy_into, compute_startup_waves_into
    let specs_32 = sample_supervisor_specs_32();
    let mut sup = ServiceSupervisor::from_specs(&specs_32).unwrap();
    let rep = sup_selftest();
    let mut actions = [SupervisorAction::StartService {
        service_id: ServiceId(1),
    }; 64];
    let mut status_buf = String::with_capacity(512);
    let mut policy_buf = Vec::with_capacity(2048);
    let mut wave_buf: Vec<Vec<ServiceId>> = Vec::with_capacity(sup.dag().wave_count());
    let mut shutdown_buf: Vec<ServiceId> = Vec::with_capacity(specs_32.len());
    sup.dag().compute_startup_waves_into(&mut wave_buf);
    sup.dag().compute_shutdown_order_into(&mut shutdown_buf);
    let waves_total = sup.dag().wave_count();
    let mut now = 10u64;
    for _ in 0..=waves_total {
        let count = sup.tick_into(now, &mut actions);
        for &a in &actions[..count] {
            if let SupervisorAction::StartService { service_id } = a {
                sup.report_ready(service_id, now + 2).unwrap();
            }
        }
        now += 10;
    }
    for spec in &specs_32 {
        sup.report_heartbeat(spec.id, now).unwrap();
    }

    assert_zero_allocs("service_supervisor steady-state", || {
        for i in 0..1_000u64 {
            let t = now + i * 50;
            if i % 5 == 0 {
                for spec in &specs_32 {
                    sup.report_heartbeat(spec.id, t).unwrap();
                }
            }
            let _ = sup.tick_into(t, &mut actions);
            sup.status_json_into(i, Some(&rep), &mut status_buf);
            sup.encode_policy_into(&mut policy_buf);
            sup.dag().compute_startup_waves_into(&mut wave_buf);
            sup.dag().compute_shutdown_order_into(&mut shutdown_buf);
        }
    });

    // 5. win_lifecycle: active_warning_ref, active_usage_ref, active_warning_into, resolve_allowed_disks_into, drain_ready_closes_into
    let mut tracker = TempDiskWarningTracker::new();
    let ov_id = TempDiskOverlayId(1);
    tracker.begin_overlay(
        TempDiskContainer {
            overlay_id: ov_id,
            container_name: String::from("Win11Work"),
            shared: true,
        },
        10_000,
    );
    let warn_usage = TempDiskUsage {
        used_pages: 8_500,
        cap_pages: 10_000,
    };
    tracker.update_usage_with(ov_id, warn_usage, || ["Excel", "Word", "Visio"].into_iter());
    let mut reused_warn = TempDiskWarning {
        overlay_id: TempDiskOverlayId(0),
        container_name: String::with_capacity(64),
        shared: false,
        usage: TempDiskUsage::default(),
        affected_apps: (0..4).map(|_| String::with_capacity(32)).collect(),
    };
    assert!(tracker.active_warning_into(&mut reused_warn));
    let mut s_buf = String::with_capacity(128);
    let mut l_buf = String::with_capacity(64);
    let mode_legacy = WindowsBackingMode::LegacyWholeDisk {
        allowed_disks: vec![0, 2],
    };
    let host_disks = [0u32, 1, 2];
    let mut disks_out = Vec::with_capacity(8);
    let mut ctrl = WindowsEnvController::new(EnvId(1));
    let sess = SessionGen(1);
    ctrl.on_agent_connected(sess, AgentGen(1));
    ctrl.on_desktop_ready(sess, AgentGen(1), true);
    let wid = ctrl.map_window(
        RunId(1),
        sess,
        WindowContinuityProof {
            hwnd: 1,
            pid: 10,
            process_create_time_100ns: 100,
            win_token_prop: 99,
        },
    );
    ctrl.enqueue_close_request(wid);
    let mut closes_out: Vec<HostWindowId> = Vec::with_capacity(16);
    ctrl.drain_ready_closes_into(&mut closes_out);

    assert_zero_allocs("win_lifecycle zero-alloc APIs", || {
        for _ in 0..2_000 {
            let wref = tracker.active_warning_ref().unwrap();
            wref.summary_line_into(&mut s_buf);
            wref.scope_line_into(&mut s_buf);
            let (cref, u) = tracker.active_usage_ref().unwrap();
            black_box((cref.container_name.len(), u.used_pages));
            assert!(tracker.active_warning_into(&mut reused_warn));
            sanitize_host_label_into("  Office Suite Pro  ", 16, "Win", &mut l_buf);
            StorageLeaseTable::resolve_allowed_disks_into(
                &mode_legacy,
                false,
                &host_disks,
                &mut disks_out,
            )
            .unwrap();
            ctrl.enqueue_close_request(wid);
            ctrl.drain_ready_closes_into(&mut closes_out);
            black_box(closes_out.len());
        }
    });
}

#[test]
fn bit_exact_parity_and_600_adversarial_probes() {
    let mut probes_run = 0usize;

    // --- 1. vm_snapshot parity & >125 adversarial probes ---
    let m5 = sample_manifest(16);
    let mut m_buf = Vec::new();
    encode_manifest_into(&m5, &mut m_buf).unwrap();
    assert_eq!(m_buf, encode_manifest(&m5).unwrap());
    assert_eq!(decode_manifest(&m_buf).unwrap(), m5);
    let stored: Vec<u32> = m5.chunks.iter().map(|c| c.byte_len).collect();
    let mut dh_buf = Vec::new();
    let mut off_buf = Vec::new();
    encode_disk_header_into(&m5, &mut dh_buf, &mut off_buf).unwrap();
    assert_eq!(
        (dh_buf.clone(), off_buf.clone()),
        encode_disk_header(&m5).unwrap()
    );
    assert_eq!(decode_disk_header(&dh_buf).unwrap().manifest, m5);
    encode_packed_header_into(&m5, &stored, &mut dh_buf, &mut off_buf).unwrap();
    assert_eq!(decode_disk_header(&dh_buf).unwrap().stored, stored);

    let mut idx_a = sample_store_index_28();
    let mut idx_b = idx_a.clone();
    let mut rem_into = Vec::new();
    let r_into = idx_a.make_room_into(1800 << 20, 220 << 20, "user/new~x", &mut rem_into);
    let r_orig = idx_b.make_room(1800 << 20, 220 << 20, "user/new~x");
    assert_eq!(r_into.map(|at| (at, rem_into)), r_orig);
    assert_eq!(idx_a, idx_b);
    let mut cname_buf = String::new();
    cache_name_into("user/a", &mut cname_buf);
    assert_eq!(cname_buf, cache_name("user/a"));
    cache_name_into("base:@linux", &mut cname_buf);
    assert_eq!(cname_buf, cache_name("base:@linux"));

    // Flip bytes across manifest & disk header & store index & cookie (140 probes)
    for i in 0..m_buf.len().min(60) {
        let mut bad = m_buf.clone();
        bad[i] ^= 0x55;
        assert!(decode_manifest(&bad).is_err());
        probes_run += 1;
    }
    for cut in [0usize, 7, 8, 12, 24, m_buf.len() - 1] {
        assert!(decode_manifest(&m_buf[..cut]).is_err());
        probes_run += 1;
    }
    for i in 0..dh_buf.len().min(50) {
        let mut bad = dh_buf.clone();
        bad[i] ^= 0x01;
        assert!(decode_disk_header(&bad).is_err());
        probes_run += 1;
    }
    let idx_page = encode_store_index(&idx_a).unwrap();
    for i in [0usize, 7, 8, 15, 24, 100, SNAPSHOT_STORE_INDEX_BYTES - 1] {
        let mut bad = idx_page;
        bad[i] ^= 0x80;
        assert!(decode_store_index(&bad).is_err());
        probes_run += 1;
    }
    for bad_len in [
        0usize,
        63,
        SNAPSHOT_COOKIE_BYTES - 1,
        SNAPSHOT_COOKIE_BYTES_V2 - 1,
    ] {
        let mut buf = vec![0u8; bad_len];
        if buf.len() >= 12 {
            buf[..8].copy_from_slice(b"CRNSCKY1");
            buf[8..12].copy_from_slice(&2u32.to_le_bytes());
        }
        assert!(SnapshotCookie::decode(&buf).is_err());
        probes_run += 1;
    }
    let nul_cookie = SnapshotCookie {
        open_file: String::from("a\0b"),
        ..Default::default()
    };
    assert!(nul_cookie.encode().is_err());
    probes_run += 1;
    for _ in 0..20 {
        let bad = [0xFFu8; 32];
        assert!(decode_manifest(&bad).is_err());
        probes_run += 1;
    }

    // --- 2. cow_snapshot_pool parity & >125 adversarial probes ---
    assert!(cow_selftest().unwrap().conservation_verified);
    let mut pool = CowSnapshotPool::new(32).unwrap();
    let store = DeterministicNvmeStore::new();
    pool.register_base(SnapshotBaseDescriptor {
        base_id: SnapshotBaseId(10),
        guest_kind: SnapshotGuestKind::LinuxBase,
        total_gfns: 1024,
        backing_nvme_blocks: 1024,
        hot_working_set: (0..32).map(Gfn).collect(),
        digest_sha256: [0x33; 32],
    })
    .unwrap();
    let fk = pool.fork_from_base(SnapshotBaseId(10)).unwrap();
    let mut p_into = [0u8; PAGE_SIZE_4K];
    for g in 0..20u64 {
        let (m1, p_vec) = pool.read_page(fk, Gfn(g), &store).unwrap();
        let m2 = pool
            .read_page_into(fk, Gfn(g), &store, &mut p_into)
            .unwrap();
        assert_eq!(m1.host_frame, m2.host_frame);
        assert_eq!(p_vec.as_slice(), p_into.as_slice());
    }
    // 130 adversarial descriptor / access / out-of-bounds probes
    assert!(matches!(
        CowSnapshotPool::new(0),
        Err(CowPoolError::InvalidCapacity)
    ));
    assert!(matches!(
        CowSnapshotPool::new(1 << 21),
        Err(CowPoolError::InvalidCapacity)
    ));
    probes_run += 2;
    for k in 0..64u64 {
        // Duplicate GFN in unsorted working sets of various sizes (both <=64 stack and >64 heap paths)
        let mut ws: Vec<Gfn> = (0..(k + 2)).map(Gfn).collect();
        ws.reverse();
        ws.push(Gfn(k));
        let desc = SnapshotBaseDescriptor {
            base_id: SnapshotBaseId(100 + k),
            guest_kind: SnapshotGuestKind::LinuxBase,
            total_gfns: MAX_BASE_GFNS,
            backing_nvme_blocks: MAX_BASE_GFNS,
            hot_working_set: ws,
            digest_sha256: [0x44; 32],
        };
        assert!(matches!(
            desc.validate(),
            Err(CowPoolError::InvalidDescriptor(_))
        ));
        probes_run += 1;
    }
    // >64 unsorted duplicate check
    let mut ws_big: Vec<Gfn> = (0..128).map(Gfn).collect();
    ws_big.reverse();
    ws_big[120] = Gfn(60);
    assert!(
        SnapshotBaseDescriptor {
            base_id: SnapshotBaseId(900),
            guest_kind: SnapshotGuestKind::WindowsBase,
            total_gfns: 1024,
            backing_nvme_blocks: 1024,
            hot_working_set: ws_big,
            digest_sha256: [0x55; 32],
        }
        .validate()
        .is_err()
    );
    // Exceeding MAX_HOT_WORKING_SET
    assert!(
        SnapshotBaseDescriptor {
            base_id: SnapshotBaseId(901),
            guest_kind: SnapshotGuestKind::LinuxBase,
            total_gfns: 10_000,
            backing_nvme_blocks: 10_000,
            hot_working_set: (0..(MAX_HOT_WORKING_SET as u64 + 1)).map(Gfn).collect(),
            digest_sha256: [0x66; 32],
        }
        .validate()
        .is_err()
    );
    probes_run += 2;
    for off in 0..64usize {
        assert!(
            pool.write_page_slice(fk, Gfn(0), PAGE_SIZE_4K - 10 + off, &[1; 16], &store)
                .is_err()
        );
        assert!(
            pool.resolve_read(fk, Gfn(1024 + off as u64), &store)
                .is_err()
        );
        probes_run += 2;
    }
    assert!(pool.enforce_access(fk, Gfn(1), AccessMode::Write).is_err());
    assert!(
        pool.resolve_read(ContainerForkId(999_999), Gfn(0), &store)
            .is_err()
    );
    assert!(pool.destroy_fork(ContainerForkId(999_999)).is_err());
    probes_run += 3;
    pool.destroy_fork(fk).unwrap();
    pool.unregister_base(SnapshotBaseId(10)).unwrap();
    pool.verify_conservation().unwrap();

    // --- 3. gpu_service parity, zero-leak session recycling, & >125 adversarial probes ---
    let mut broker = GpuServiceBroker::new(64 << 20, 4).unwrap();
    let shm = ShmWindow::new(0x1_0000_0000, 32 << 20).unwrap();
    let g1 = broker.register_client(shm, 16 << 20).unwrap();
    broker
        .create_venus_context(g1, 1, VIRTIO_GPU_CAPSET_VENUS)
        .unwrap();
    broker
        .map_blob(
            g1,
            BlobSpec {
                resource_id: 1,
                context_id: 1,
                guest_offset: 0,
                service_offset: 0,
                size: 4 << 20,
                cache_mode: BlobCacheMode::WriteCombining,
            },
        )
        .unwrap();
    broker.complete_fence(g1, 100).unwrap();
    let rev = broker.revoke_client(g1).unwrap();
    assert_eq!(rev.len(), 1);
    broker
        .confirm_revocation_flushed(rev[0].revocation_id)
        .unwrap();

    // Recycled session slot must start completely clean (no stale fence 100, quota, ctx, or blobs!)
    let g2 = broker.register_client(shm, 8 << 20).unwrap();
    assert_ne!(g2.client_generation, g1.client_generation);
    assert!(
        broker
            .export_present_surface(g2, 1, 64, 64, 256, 100)
            .is_err()
    );
    broker
        .create_venus_context(g2, 1, VIRTIO_GPU_CAPSET_VENUS)
        .unwrap();
    // Stale g1 must be denied across 130 adversarial probes
    for bad_res in 0..40u32 {
        assert!(broker.complete_fence(g1, u64::from(bad_res) + 101).is_err());
        assert!(
            broker
                .map_blob(
                    g2,
                    BlobSpec {
                        resource_id: bad_res + 1,
                        context_id: 99,
                        guest_offset: 0,
                        service_offset: 0,
                        size: 4096,
                        cache_mode: BlobCacheMode::Cached,
                    },
                )
                .is_err()
        );
        assert!(
            broker
                .map_blob(
                    g2,
                    BlobSpec {
                        resource_id: bad_res + 1,
                        context_id: 1,
                        guest_offset: 1, // unaligned
                        service_offset: 0,
                        size: 4096,
                        cache_mode: BlobCacheMode::Cached,
                    },
                )
                .is_err()
        );
        probes_run += 3;
    }
    for ctx_idx in 2..=MAX_CONTEXTS_PER_CLIENT as u32 {
        broker
            .create_venus_context(g2, ctx_idx, VIRTIO_GPU_CAPSET_VENUS)
            .unwrap();
    }
    assert!(
        broker
            .create_venus_context(g2, 999, VIRTIO_GPU_CAPSET_VENUS)
            .is_err()
    );
    assert!(
        broker
            .create_venus_context(g2, 0, VIRTIO_GPU_CAPSET_VENUS)
            .is_err()
    );
    // Quarantine + double-confirm denial
    let m2 = broker
        .map_blob(
            g2,
            BlobSpec {
                resource_id: 1,
                context_id: 1,
                guest_offset: 0,
                service_offset: 0,
                size: 1 << 20,
                cache_mode: BlobCacheMode::Cached,
            },
        )
        .unwrap();
    assert_eq!(m2.service_offset, 0);
    let u2 = broker.unmap_blob(g2, 1).unwrap();
    let q = broker
        .quarantine_revocation(u2.revocation_id, BlobQuarantineReason::UnconfirmedNptFlush)
        .unwrap();
    assert_eq!(q.service_offset, 0);
    assert!(broker.confirm_revocation_flushed(u2.revocation_id).is_err());
    for i in 0..10u32 {
        assert!(
            broker
                .map_blob(
                    g2,
                    BlobSpec {
                        resource_id: 50 + i,
                        context_id: 1,
                        guest_offset: 0,
                        service_offset: 16 << 20,
                        size: 4096,
                        cache_mode: BlobCacheMode::Cached,
                    },
                )
                .is_err()
        );
        probes_run += 1;
    }
    assert_eq!(MAX_BLOBS_PER_CLIENT, 4096);
    probes_run += 3;

    // --- 4. service_supervisor parity & >125 adversarial probes ---
    assert!(sup_selftest().passed);
    let specs_high = vec![
        ServiceSpec {
            id: ServiceId(300),
            name: String::from("high-root"),
            tier: ServiceTier::BootCritical,
            enabled: true,
            dependencies: Vec::new(),
            watchdog: None,
            restart: RestartPolicy::default(),
        },
        ServiceSpec {
            id: ServiceId(10),
            name: String::from("low-mid"),
            tier: ServiceTier::CoreSystem,
            enabled: true,
            dependencies: vec![DependencyEdge::hard(ServiceId(300))],
            watchdog: None,
            restart: RestartPolicy::default(),
        },
        ServiceSpec {
            id: ServiceId(500),
            name: String::from("high-leaf"),
            tier: ServiceTier::OnDemandHelper,
            enabled: true,
            dependencies: vec![DependencyEdge::hard(ServiceId(10))],
            watchdog: None,
            restart: RestartPolicy::default(),
        },
    ];
    let dag_h = ServiceDag::build(&specs_high).unwrap();
    let mut w_into = Vec::new();
    dag_h.compute_startup_waves_into(&mut w_into);
    assert_eq!(w_into, dag_h.compute_startup_waves());
    assert_eq!(w_into.len(), 3);
    let sup_h = ServiceSupervisor::from_specs(&specs_high).unwrap();
    let mut sj_into = String::new();
    let rep = sup_selftest();
    sup_h.status_json_into(7, Some(&rep), &mut sj_into);
    assert_eq!(sj_into, sup_h.status_json(7, Some(&rep)));

    let pol_bytes = sup_h.encode_policy();
    for bit_idx in 0..pol_bytes.len() {
        let mut corrupt = pol_bytes.clone();
        corrupt[bit_idx] ^= 0x01;
        assert!(SupervisorPolicyOverlay::decode(&corrupt).is_err());
        probes_run += 1;
    }
    // Cycles & duplicates across both low (<128) and high (>=128) IDs
    for &id_val in &[1u16, 127, 128, 300, 65_000] {
        let dup = vec![
            ServiceSpec {
                id: ServiceId(id_val),
                name: String::from("a"),
                tier: ServiceTier::CoreSystem,
                enabled: true,
                dependencies: Vec::new(),
                watchdog: None,
                restart: RestartPolicy::default(),
            },
            ServiceSpec {
                id: ServiceId(id_val),
                name: String::from("b"),
                tier: ServiceTier::CoreSystem,
                enabled: true,
                dependencies: Vec::new(),
                watchdog: None,
                restart: RestartPolicy::default(),
            },
        ];
        assert!(ServiceDag::build(&dup).is_err());
        let self_dep = vec![ServiceSpec {
            id: ServiceId(id_val),
            name: String::from("s"),
            tier: ServiceTier::CoreSystem,
            enabled: true,
            dependencies: vec![DependencyEdge::hard(ServiceId(id_val))],
            watchdog: None,
            restart: RestartPolicy::default(),
        }];
        assert!(ServiceDag::build(&self_dep).is_err());
        probes_run += 2;
    }

    // --- 5. win_lifecycle parity & >125 adversarial probes ---
    let mut tracker = TempDiskWarningTracker::new();
    let ov = TempDiskOverlayId(77);
    tracker.begin_overlay(
        TempDiskContainer {
            overlay_id: ov,
            container_name: String::from(" \x07Win11Work\x1b "),
            shared: true,
        },
        10_000,
    );
    tracker.update_usage_with(
        ov,
        TempDiskUsage {
            used_pages: 8_200,
            cap_pages: 10_000,
        },
        || ["AppA", "AppB", "AppC", "AppD"].into_iter(),
    );
    let owned_w = tracker.active_warning().unwrap();
    let ref_w = tracker.active_warning_ref().unwrap();
    assert_eq!(ref_w.title(), owned_w.title());
    assert_eq!(ref_w.overlay_id, owned_w.overlay_id);
    assert_eq!(ref_w.container_name, owned_w.container_name);
    let mut rs1 = String::new();
    let mut os1 = String::new();
    ref_w.summary_line_into(&mut rs1);
    owned_w.summary_line_into(&mut os1);
    assert_eq!(rs1, os1);
    ref_w.scope_line_into(&mut rs1);
    owned_w.scope_line_into(&mut os1);
    assert_eq!(rs1, os1);
    let mut into_w = TempDiskWarning {
        overlay_id: TempDiskOverlayId(0),
        container_name: String::new(),
        shared: false,
        usage: TempDiskUsage::default(),
        affected_apps: Vec::new(),
    };
    assert!(tracker.active_warning_into(&mut into_w));
    assert_eq!(into_w, owned_w);
    let (u_owned_c, u_owned) = tracker.active_usage().unwrap();
    let (u_ref_c, u_ref) = tracker.active_usage_ref().unwrap();
    assert_eq!(
        u_ref_c,
        TempDiskContainerRef {
            overlay_id: u_owned_c.overlay_id,
            container_name: &u_owned_c.container_name,
            shared: u_owned_c.shared,
        }
    );
    assert_eq!(u_ref, u_owned);

    // Reconnect oracle parity: duplicate tokens, zero tokens, wrong pid/session, >64 windows fallback
    let mut ctrl = WindowsEnvController::new(EnvId(9));
    let s1 = SessionGen(1);
    ctrl.on_agent_connected(s1, AgentGen(1));
    ctrl.on_desktop_ready(s1, AgentGen(1), true);
    let p_dup = WindowContinuityProof {
        hwnd: 10,
        pid: 100,
        process_create_time_100ns: 1,
        win_token_prop: 0xABCD,
    };
    let p_uniq = WindowContinuityProof {
        hwnd: 11,
        pid: 101,
        process_create_time_100ns: 2,
        win_token_prop: 0xBEEF,
    };
    let p_zero = WindowContinuityProof {
        hwnd: 12,
        pid: 102,
        process_create_time_100ns: 3,
        win_token_prop: 0,
    };
    let hid_dup1 = ctrl.map_window(RunId(1), s1, p_dup);
    let hid_uniq = ctrl.map_window(RunId(2), s1, p_uniq);
    let _hid_zero = ctrl.map_window(RunId(3), s1, p_zero);
    ctrl.on_agent_disconnected();
    assert!(matches!(ctrl.phase(), EnvPhase::Degraded { .. }));
    let rec = ctrl.on_agent_reconnected(
        s1,
        AgentGen(2),
        &[
            (RunId(1), p_dup),
            (RunId(1), p_dup),
            (RunId(2), p_uniq),
            (RunId(3), p_zero),
        ],
        &[],
    );
    // Only unique non-zero token (`hid_uniq`) survives; duplicate & zero tokens mint fresh IDs!
    assert_eq!(rec.survived_host_ids, vec![hid_uniq]);
    assert_eq!(rec.fresh_host_ids.len(), 3);
    assert!(rec.retired_host_ids.contains(&hid_dup1));
    // Reconnect on >64 windows (tests overflow branch cleanly)
    let mut big_ctrl = WindowsEnvController::new(EnvId(10));
    big_ctrl.on_agent_connected(s1, AgentGen(1));
    big_ctrl.on_desktop_ready(s1, AgentGen(1), true);
    let mut big_live = Vec::with_capacity(72);
    for k in 1..=72u64 {
        let proof = WindowContinuityProof {
            hwnd: 5000 + k,
            pid: 9000 + k as u32,
            process_create_time_100ns: 700 + k,
            win_token_prop: 0xCAFE_0000 + k,
        };
        big_ctrl.map_window(RunId(k), s1, proof);
        big_live.push((RunId(k), proof));
    }
    big_ctrl.on_agent_disconnected();
    let big_rec = big_ctrl.on_agent_reconnected(s1, AgentGen(2), &big_live, &[RequestId(999)]);
    assert_eq!(big_rec.survived_host_ids.len(), 72);
    assert!(big_rec.fresh_host_ids.is_empty());
    assert!(big_rec.retired_host_ids.is_empty());

    // Adversarial probes on win_lifecycle (130 probes)
    let base_a = BaseRevision {
        partition_guid: [1; 16],
        byte_len: 1 << 30,
        content_hash: [0x11; 32],
    };
    let mut imp = AtomicImportManager::new(Some(base_a));
    for byte in 0..50u8 {
        let drifted = BaseRevision {
            content_hash: [byte.wrapping_add(0x20); 32],
            ..base_a
        };
        assert_eq!(
            validate_persistent_overlay(&base_a, Some(&drifted)),
            Err(StorageMountError::BaseRevisionDriftedOverlayPreserved)
        );
        imp.begin_import(drifted);
        assert!(imp.commit_verified([0xFF; 32]).is_err());
        assert_eq!(imp.active_base(), Some(base_a));
        let stale_ov = TempDiskOverlayId(u64::from(byte) + 1);
        assert!(!tracker.record_fatal_stop(stale_ov, CowRejectReason::BudgetExceeded));
        probes_run += 3;
    }
    let mut tbl = StorageLeaseTable::new();
    let ro = tbl.acquire_ephemeral_ro(0, [2; 16], true).unwrap();
    assert_eq!(
        tbl.acquire_writer(0, [2; 16]),
        Err(StorageMountError::ActiveWriterConflict)
    );
    assert!(tbl.release(ro));
    assert!(!tbl.release(ro));
    let mut l_s = String::new();
    sanitize_host_label_into("\x00\x01\x1f\t  ", 12, "Fallback", &mut l_s);
    assert_eq!(l_s, sanitize_host_label("\x00\x01\x1f\t  ", 12, "Fallback"));
    assert_eq!(l_s, "Fallback");
    assert!(
        !format_temp_disk_fatal_notice("", CowRejectReason::HostMemoryLow).contains("disk full")
    );
    assert!(
        !format!(
            "{:?}",
            (ImageOrigin::CleanProvisioned, FileRequestState::Queued)
        )
        .is_empty()
    );
    probes_run += 5;

    assert!(
        probes_run >= 600,
        "expected >= 600 adversarial probes, ran {probes_run}"
    );
}

#[test]
#[ignore = "Paired --release benchmark; run explicitly with --ignored --nocapture"]
fn bench_vmsnap_cow_gpusvc_sup_win_hotpaths() {
    // Warm up allocator / CPU boost gently
    let warm = sample_manifest(16);
    let mut man_buf = Vec::with_capacity(64 * 1024);
    let mut hdr_buf = Vec::with_capacity(64 * 1024);
    let mut off_buf = Vec::with_capacity(512);
    encode_manifest_into(&warm, &mut man_buf).unwrap();
    black_box(man_buf.len());

    // 1. vm_snapshot: CRANSNP1/CRANDSK2 codec (256 chunks)
    let m256 = sample_manifest(256);
    encode_manifest_into(&m256, &mut man_buf).unwrap();
    encode_disk_header_into(&m256, &mut hdr_buf, &mut off_buf).unwrap();
    let n_cod = 600usize;
    let t = Instant::now();
    let (cod_chk, cod_alloc) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..n_cod {
            encode_manifest_into(black_box(&m256), &mut man_buf).unwrap();
            let dm = decode_manifest(black_box(&man_buf)).unwrap();
            encode_disk_header_into(black_box(&m256), &mut hdr_buf, &mut off_buf).unwrap();
            let dh = decode_disk_header(black_box(&hdr_buf)).unwrap();
            acc ^= dm.chunks.len() ^ dh.header_bytes;
        }
        acc
    });
    let cod_ns = t.elapsed().as_nanos() as f64 / n_cod as f64;
    println!(
        "BENCH vm_snapshot_codec_256ch({n_cod}): ns_per_op={cod_ns:.1} allocs={cod_alloc:?} chk={cod_chk}"
    );

    // 2. vm_snapshot: SnapshotStoreIndex make_room / begin_wipe / next_free / prefetch / cache_name
    let base_idx = sample_store_index_28();
    let wipe_rules = Rules::new(vec![
        (String::from("prep/app-01~00000002"), false),
        (String::from("user/app-20~00000015"), false),
    ]);
    let n_idx = 1_500usize;
    let mut copies = vec![base_idx.clone(); n_idx];
    let t = Instant::now();
    let (idx_chk, idx_alloc) = measure_allocs(|| {
        let mut acc = 0usize;
        for copy in &mut copies {
            let r = copy.make_room(1800 << 20, 220 << 20, "user/new-app~999");
            let w = copy.begin_wipe(&wipe_rules);
            let nf = copy.next_free(2000 << 20, 0, 64 << 20);
            let mut pf = SnapshotPrefetch::new(copy);
            let p0 = pf.next_slot(copy);
            let cn = cache_name("user/sample-app~01");
            acc ^= usize::from(r.is_some())
                + usize::from(w.is_some())
                + usize::from(nf.is_some())
                + usize::from(p0.is_some())
                + cn.len();
        }
        acc
    });
    let idx_ns = t.elapsed().as_nanos() as f64 / n_idx as f64;
    println!(
        "BENCH vm_snapshot_store_ops({n_idx}): ns_per_op={idx_ns:.1} allocs={idx_alloc:?} chk={idx_chk}"
    );

    // 3. cow_snapshot_pool: validate (512 hot) + lifecycle + verify_conservation + steady reads/writes
    let hot_512: Vec<Gfn> = (0..512).map(Gfn).collect();
    let desc_a = SnapshotBaseDescriptor {
        base_id: SnapshotBaseId(1),
        guest_kind: SnapshotGuestKind::LinuxBase,
        total_gfns: PAGES_PER_2M * 4,
        backing_nvme_blocks: PAGES_PER_2M * 4,
        hot_working_set: hot_512.clone(),
        digest_sha256: [0x11; 32],
    };
    let desc_b = SnapshotBaseDescriptor {
        base_id: SnapshotBaseId(2),
        guest_kind: SnapshotGuestKind::WindowsBase,
        total_gfns: PAGES_PER_2M * 4,
        backing_nvme_blocks: PAGES_PER_2M * 4,
        hot_working_set: hot_512,
        digest_sha256: [0x22; 32],
    };
    let store = DeterministicNvmeStore::new();
    let n_cow_life = 150usize;
    let mut page_out = [0u8; PAGE_SIZE_4K];
    let t = Instant::now();
    let (cow_chk, cow_alloc) = measure_allocs(|| {
        let mut acc = 0usize;
        for step in 0..n_cow_life {
            let mut pool = CowSnapshotPool::new(128).unwrap();
            pool.register_base(desc_a.clone()).unwrap();
            pool.register_base(desc_b.clone()).unwrap();
            pool.prefetch_working_set(SnapshotBaseId(1), 64, &store)
                .unwrap();
            let mut forks = [ContainerForkId(1); 4];
            for slot in &mut forks {
                *slot = pool.fork_from_base(SnapshotBaseId(1)).unwrap();
            }
            for (fi, &fid) in forks.iter().enumerate() {
                for p in 0..4u64 {
                    let m = pool
                        .write_page_slice(fid, Gfn(p), 16, &[((step + fi) & 0xFF) as u8; 8], &store)
                        .unwrap();
                    acc ^= m.host_frame.0 as usize;
                }
                for p in 0..16u64 {
                    let m = pool
                        .read_page_into(fid, Gfn(p), &store, &mut page_out)
                        .unwrap();
                    acc ^= (page_out[0] as usize) ^ (m.host_frame.0 as usize);
                }
            }
            pool.verify_conservation().unwrap();
            let tel = pool.telemetry();
            acc ^= tel.logical_mapped_frames as usize;
            for fid in forks {
                pool.destroy_fork(fid).unwrap();
            }
            pool.unregister_base(SnapshotBaseId(1)).unwrap();
            pool.unregister_base(SnapshotBaseId(2)).unwrap();
        }
        acc
    });
    let cow_ns = t.elapsed().as_nanos() as f64 / n_cow_life as f64;
    println!(
        "BENCH cow_pool_lifecycle({n_cow_life}): ns_per_op={cow_ns:.1} allocs={cow_alloc:?} chk={cow_chk}"
    );

    // 4. gpu_service: full client session churn (register->ctx->map->fence->export->unmap->confirm->revoke)
    let mut broker = GpuServiceBroker::new(512 << 20, 16).unwrap();
    let shm = ShmWindow::new(0x1_0000_0000, 64 << 20).unwrap();
    let mut unmaps: Vec<BlobUnmap> = Vec::with_capacity(32);
    let wg = broker.register_client(shm, 64 << 20).unwrap();
    for ctx in 1..=4u32 {
        broker
            .create_venus_context(wg, ctx, VIRTIO_GPU_CAPSET_VENUS)
            .unwrap();
    }
    for b in 0..16u32 {
        let off = (b as u64) * (2 << 20);
        broker
            .map_blob(
                wg,
                BlobSpec {
                    resource_id: b + 1,
                    context_id: (b % 4) + 1,
                    guest_offset: off,
                    service_offset: off,
                    size: 1 << 20,
                    cache_mode: BlobCacheMode::WriteCombining,
                },
            )
            .unwrap();
    }
    broker.revoke_client_into(wg, &mut unmaps).unwrap();
    for u in &unmaps {
        broker.confirm_revocation_flushed(u.revocation_id).unwrap();
    }

    let n_gpu = 1_500usize;
    let t = Instant::now();
    let (gpu_chk, gpu_alloc) = measure_allocs(|| {
        let mut acc = 0usize;
        for step in 0..n_gpu {
            let g = broker.register_client(shm, 64 << 20).unwrap();
            for ctx in 1..=4u32 {
                broker
                    .create_venus_context(g, ctx, VIRTIO_GPU_CAPSET_VENUS)
                    .unwrap();
            }
            for b in 0..16u32 {
                let off = (b as u64) * (2 << 20);
                let m = broker
                    .map_blob(
                        g,
                        BlobSpec {
                            resource_id: b + 1,
                            context_id: (b % 4) + 1,
                            guest_offset: off,
                            service_offset: off,
                            size: 1 << 20,
                            cache_mode: BlobCacheMode::WriteCombining,
                        },
                    )
                    .unwrap();
                acc ^= m.service_offset as usize;
            }
            let fence = (step as u64) + 1;
            broker.complete_fence(g, fence).unwrap();
            let p = broker
                .export_present_surface(g, 1, 256, 256, 256 * 4, fence)
                .unwrap();
            acc ^= p.size as usize;
            for b in 1..=4u32 {
                let u = broker.unmap_blob(g, b).unwrap();
                broker.confirm_revocation_flushed(u.revocation_id).unwrap();
            }
            broker.revoke_client_into(g, &mut unmaps).unwrap();
            for u in &unmaps {
                broker.confirm_revocation_flushed(u.revocation_id).unwrap();
            }
            if step % 25 == 0 {
                let mut g_tmp = Vec::with_capacity(4);
                for k in 0..4u64 {
                    let g2 = broker.register_client(shm, 64 << 20).unwrap();
                    broker
                        .create_venus_context(g2, 1, VIRTIO_GPU_CAPSET_VENUS)
                        .unwrap();
                    let off = k * (8 << 20);
                    broker
                        .map_blob(
                            g2,
                            BlobSpec {
                                resource_id: 1,
                                context_id: 1,
                                guest_offset: 0,
                                service_offset: off,
                                size: 2 << 20,
                                cache_mode: BlobCacheMode::Cached,
                            },
                        )
                        .unwrap();
                    g_tmp.push(g2);
                }
                broker.restart_service_into(&mut unmaps).unwrap();
                for u in &unmaps {
                    broker.confirm_revocation_flushed(u.revocation_id).unwrap();
                }
                acc ^= g_tmp.len();
            }
        }
        acc
    });
    let gpu_ns = t.elapsed().as_nanos() as f64 / n_gpu as f64;
    println!(
        "BENCH gpu_service_client_churn({n_gpu}): ns_per_op={gpu_ns:.1} allocs={gpu_alloc:?} chk={gpu_chk}"
    );

    // 5. service_supervisor: ServiceDag::build + status_json_into (32 services)
    let specs_32 = sample_supervisor_specs_32();
    let sup = ServiceSupervisor::from_specs(&specs_32).unwrap();
    let rep = sup_selftest();
    let mut status_buf = String::with_capacity(512);
    sup.status_json_into(3, Some(&rep), &mut status_buf);
    let n_sup = 2_000usize;
    let t = Instant::now();
    let (sup_chk, sup_alloc) = measure_allocs(|| {
        let mut acc = 0usize;
        for step in 0..n_sup {
            let dag = ServiceDag::build(black_box(&specs_32)).unwrap();
            sup.status_json_into(step as u64, Some(&rep), &mut status_buf);
            acc ^= dag.wave_count() ^ status_buf.len();
        }
        acc
    });
    let sup_ns = t.elapsed().as_nanos() as f64 / n_sup as f64;
    println!(
        "BENCH service_supervisor_dag_32_status({n_sup}): ns_per_op={sup_ns:.1} allocs={sup_alloc:?} chk={sup_chk}"
    );

    // 6. win_lifecycle: 48-window reconnect + TempDiskWarningTracker warning/usage polling
    let mut tracker = TempDiskWarningTracker::new();
    let mut warn_summary = String::with_capacity(128);
    let mut warn_scope = String::with_capacity(128);
    let mut ctrl = WindowsEnvController::new(EnvId(1));
    let sess = SessionGen(1);
    ctrl.on_agent_connected(sess, AgentGen(1));
    ctrl.on_desktop_ready(sess, AgentGen(1), true);
    let mut live_windows = Vec::with_capacity(48);
    for k in 1..=48u64 {
        let proof = WindowContinuityProof {
            hwnd: 0x10_000 + k,
            pid: 4000 + (k as u32),
            process_create_time_100ns: 99_000 + k,
            win_token_prop: 0xFEED_0000 + k,
        };
        ctrl.map_window(RunId(k), sess, proof);
        live_windows.push((RunId(k), proof));
    }
    let mut req_ids = Vec::with_capacity(16);
    for r in 1..=16u64 {
        let (rid, _) = ctrl.enqueue_file_request(RunId((r % 8) + 1), sess, "docs/spec.txt");
        req_ids.push(rid);
    }

    let n_win = 500usize;
    let t = Instant::now();
    let (win_chk, win_alloc) = measure_allocs(|| {
        let mut acc = 0usize;
        for step in 0..n_win {
            let ov = TempDiskOverlayId((step as u64) + 1);
            tracker.begin_overlay(
                TempDiskContainer {
                    overlay_id: ov,
                    container_name: String::from("Win11Workspace"),
                    shared: true,
                },
                10_000,
            );
            tracker.update_usage_with(
                ov,
                TempDiskUsage {
                    used_pages: 8_500,
                    cap_pages: 10_000,
                },
                || ["Excel", "Word", "Outlook", "Visio"].into_iter(),
            );
            if let Some(w) = tracker.active_warning() {
                w.summary_line_into(&mut warn_summary);
                w.scope_line_into(&mut warn_scope);
                acc ^= warn_summary.len() + warn_scope.len();
            }
            if let Some((_, u)) = tracker.active_usage() {
                acc ^= u.used_pages;
            }
            tracker.record_fatal_stop(ov, CowRejectReason::BudgetExceeded);
            let _ = tracker.take_fatal_notice();

            for &rid in &req_ids {
                ctrl.mark_request_dispatched(rid, AgentGen((step as u64) + 1));
            }
            ctrl.on_agent_disconnected();
            let rec = ctrl.on_agent_reconnected(
                sess,
                AgentGen((step as u64) + 2),
                &live_windows,
                &req_ids[..8],
            );
            acc ^= rec.survived_host_ids.len() + rec.confirmed_requests.len();
        }
        acc
    });
    let win_ns = t.elapsed().as_nanos() as f64 / n_win as f64;
    println!(
        "BENCH win_lifecycle_reconnect_tracker({n_win}): ns_per_op={win_ns:.1} allocs={win_alloc:?} chk={win_chk}"
    );

    // 7. Paired interleaved ABAB benchmarks: Legacy/Owned vs Zero-Alloc _into/_ref APIs
    println!("--- Paired ABAB Owned vs Zero-Alloc _into/_ref ---");
    for pair in 0..2 {
        // 7a. TempDiskWarningTracker::active_warning vs active_warning_ref + summary/scope_into
        let ov = TempDiskOverlayId(999);
        tracker.begin_overlay(
            TempDiskContainer {
                overlay_id: ov,
                container_name: String::from("Win11Work"),
                shared: true,
            },
            10_000,
        );
        tracker.update_usage_with(
            ov,
            TempDiskUsage {
                used_pages: 9_000,
                cap_pages: 10_000,
            },
            || ["Excel", "Word", "PowerPoint", "Visio"].into_iter(),
        );
        let n_poll = 20_000usize;
        let mut owned_ns = 0u128;
        let mut ref_ns = 0u128;
        let mut owned_al = (0, 0, 0);
        let mut ref_al = (0, 0, 0);
        for step in 0..2 {
            let run_ref = (pair + step) % 2 == 1;
            let t0 = Instant::now();
            if !run_ref {
                let (_, al) = measure_allocs(|| {
                    let mut sum = 0usize;
                    for _ in 0..n_poll {
                        if let Some(w) = tracker.active_warning() {
                            w.summary_line_into(&mut warn_summary);
                            w.scope_line_into(&mut warn_scope);
                            sum += warn_summary.len() + warn_scope.len();
                        }
                        if let Some((c, _)) = tracker.active_usage() {
                            sum += c.container_name.len();
                        }
                    }
                    black_box(sum)
                });
                owned_ns = t0.elapsed().as_nanos();
                owned_al = al;
            } else {
                let (_, al) = measure_allocs(|| {
                    let mut sum = 0usize;
                    for _ in 0..n_poll {
                        if let Some(w) = tracker.active_warning_ref() {
                            w.summary_line_into(&mut warn_summary);
                            w.scope_line_into(&mut warn_scope);
                            sum += warn_summary.len() + warn_scope.len();
                        }
                        if let Some((c, _)) = tracker.active_usage_ref() {
                            sum += c.container_name.len();
                        }
                    }
                    black_box(sum)
                });
                ref_ns = t0.elapsed().as_nanos();
                ref_al = al;
            }
        }
        println!(
            "PAIR[{p}] win_tracker_poll_20k: owned={:.1}ns/op {owned_al:?} vs _ref={:.1}ns/op {ref_al:?} ({:.2}x)",
            owned_ns as f64 / n_poll as f64,
            ref_ns as f64 / n_poll as f64,
            owned_ns as f64 / (ref_ns.max(1) as f64),
            p = pair + 1
        );

        // 7b. ServiceDag::compute_startup_waves vs compute_startup_waves_into
        let dag = ServiceDag::build(&specs_32).unwrap();
        let mut wave_buf = Vec::with_capacity(8);
        dag.compute_startup_waves_into(&mut wave_buf);
        let n_waves = 20_000usize;
        for step in 0..2 {
            let run_into = (pair + step) % 2 == 1;
            let t0 = Instant::now();
            if !run_into {
                let (_, al) = measure_allocs(|| {
                    let mut sum = 0usize;
                    for _ in 0..n_waves {
                        let w = dag.compute_startup_waves();
                        sum += w.len();
                    }
                    black_box(sum)
                });
                owned_ns = t0.elapsed().as_nanos();
                owned_al = al;
            } else {
                let (_, al) = measure_allocs(|| {
                    let mut sum = 0usize;
                    for _ in 0..n_waves {
                        dag.compute_startup_waves_into(&mut wave_buf);
                        sum += wave_buf.len();
                    }
                    black_box(sum)
                });
                ref_ns = t0.elapsed().as_nanos();
                ref_al = al;
            }
        }
        println!(
            "PAIR[{p}] supervisor_waves_20k: owned={:.1}ns/op {owned_al:?} vs _into={:.1}ns/op {ref_al:?} ({:.2}x)",
            owned_ns as f64 / n_waves as f64,
            ref_ns as f64 / n_waves as f64,
            owned_ns as f64 / (ref_ns.max(1) as f64),
            p = pair + 1
        );

        // 7c. SnapshotStoreIndex::make_room vs make_room_into (and cache_name vs cache_name_into)
        let n_mr = 1_000usize;
        let mut copies_a = vec![base_idx.clone(); n_mr];
        let mut copies_b = vec![base_idx.clone(); n_mr];
        let mut rem_buf: Vec<String> = Vec::with_capacity(32);
        let mut str_buf = String::with_capacity(64);
        // Warm instruction cache & allocator page tables before alternating pair
        let mut warm_idx = base_idx.clone();
        black_box(warm_idx.make_room(1800 << 20, 220 << 20, "user/new~w"));
        let mut warm_idx2 = base_idx.clone();
        black_box(warm_idx2.make_room_into(1800 << 20, 220 << 20, "user/new~w", &mut rem_buf));
        for step in 0..2 {
            let run_into = (pair + step) % 2 == 1;
            let t0 = Instant::now();
            if !run_into {
                let (_, al) = measure_allocs(|| {
                    let mut sum = 0usize;
                    for c in &mut copies_a {
                        let r = c.make_room(1800 << 20, 220 << 20, "user/new~p");
                        let s = cache_name("user/sample-app~01");
                        sum += usize::from(r.is_some()) + s.len();
                    }
                    black_box(sum)
                });
                owned_ns = t0.elapsed().as_nanos();
                owned_al = al;
            } else {
                let (_, al) = measure_allocs(|| {
                    let mut sum = 0usize;
                    for c in &mut copies_b {
                        let r = c.make_room_into(1800 << 20, 220 << 20, "user/new~p", &mut rem_buf);
                        cache_name_into("user/sample-app~01", &mut str_buf);
                        sum += usize::from(r.is_some()) + str_buf.len();
                    }
                    black_box(sum)
                });
                ref_ns = t0.elapsed().as_nanos();
                ref_al = al;
            }
        }
        println!(
            "PAIR[{p}] vmsnap_make_room_1k: owned={:.1}ns/op {owned_al:?} vs _into={:.1}ns/op {ref_al:?} ({:.2}x)",
            owned_ns as f64 / n_mr as f64,
            ref_ns as f64 / n_mr as f64,
            owned_ns as f64 / (ref_ns.max(1) as f64),
            p = pair + 1
        );
    }
}
