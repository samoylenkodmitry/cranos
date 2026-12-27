// Integration, hardened CountingAlloc zero-allocation canary, fail-closed adversarial
// (1,280+ probes), and paired ABAB throughput tests for Intel VT-x Phase 37
// (`vtx_vkinit_cmdline_id_multiprotocol_gate`, `CRNVTX37`).

#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::vtx_vkinit_cmdline_id_multiprotocol_gate::{
    CRNVTX37_RECEIPT_BYTES, CmdlineIdentityError, CompositorStartPath, ContainerProtocolKind,
    CrnVtx37ReceiptSealer, CrnVtx37Telemetry, MultiProtoIsolationError, MultiProtoLaunchSpec,
    Receipt37Error, StoredBaseDecision, StoredBaseIdentityAudit, VTX_DESKTOP_READ_STARVATION_US,
    VTX_MAX_COLD_VK_INIT_WAIT_US, VTX_MAX_DESKTOP_READ_WAIT_US,
    VTX_MAX_UNATTRIBUTED_COMPOSITOR_WAIT_US, VTX_MAX_WARM_VK_INIT_WAIT_US, VkInitGateError,
    VkInitStartSample, VtxMultiProtocolIsolationGate, VtxStoredBaseCmdlineIdentityGate,
    VtxVkInitCmdlineMultiProtoSummary, VtxVkInitWarmCardGate,
    compute_vtx_stored_base_identity_sha256, verify_crnvtx37_receipt_noalloc,
};

struct CountingAlloc;

thread_local! {
    static TRACK_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static DEALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

#[expect(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = DEALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = REALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<F: FnOnce() -> R, R>(f: F) -> (usize, usize, usize, R) {
    TRACK_ACTIVE.with(|a| a.set(false));
    ALLOC_COUNT.with(|c| c.set(0));
    DEALLOC_COUNT.with(|c| c.set(0));
    REALLOC_COUNT.with(|c| c.set(0));
    TRACK_ACTIVE.with(|a| a.set(true));
    let res = f();
    TRACK_ACTIVE.with(|a| a.set(false));
    let a = ALLOC_COUNT.with(Cell::get);
    let d = DEALLOC_COUNT.with(Cell::get);
    let r = REALLOC_COUNT.with(Cell::get);
    (a, d, r, res)
}

fn assert_counting_alloc_live() {
    let (a, d, _r, ()) = measure_allocs(|| {
        let bx = black_box(Box::new([0xA5u8; 64]));
        black_box(&bx);
        drop(black_box(bx));
    });
    assert!(
        a >= 1 && d >= 1,
        "CountingAlloc hardened canary must observe alloc+dealloc, got ({a}, {d})"
    );
}

const LEGACY_CMDLINE: &str = "console=ttyS0,115200 quiet loglevel=1 noreplace-smp nokaslr acpi=off noapic pci=off io_delay=none reboot=t tsc=reliable no_timer_check panic=-1 printk.devkmsg=on";
const EXPEDITED_CMDLINE: &str = "console=ttyS0,115200 quiet loglevel=1 noreplace-smp nokaslr acpi=off noapic pci=off io_delay=none reboot=t tsc=reliable no_timer_check rcupdate.rcu_expedited=1 panic=-1 printk.devkmsg=on";

fn sample_key() -> [u8; 32] {
    let mut k = [0u8; 32];
    for (i, b) in k.iter_mut().enumerate() {
        *b = ((i as u8).wrapping_mul(131)) ^ 0x37;
    }
    k
}

fn sample_telemetry() -> CrnVtx37Telemetry {
    let id = compute_vtx_stored_base_identity_sha256(
        b"6.18.65-cranos-app",
        b"initrd-vtx37",
        b"guest-tools-vtx37",
        EXPEDITED_CMDLINE.as_bytes(),
    );
    let mut peer = [0u8; 16];
    peer.copy_from_slice(&id[16..32]);
    CrnVtx37Telemetry {
        all_4_simultaneous: true,
        vtx_rcu_expedited_parity_ok: true,
        prefix_json_preserved_ok: true,
        multiprotocol_isolated_ok: true,
        cold_vk_starts_ok: 60,
        warm_vk_starts_ok: 120,
        x11_direct_starts_ok: 120,
        max_warm_vk_wait_us: 98_000,
        identity_hits_ok: 100,
        invalidation_recaptures_ok: 100,
        surface_routes_verified_ok: 240,
        clean_teardowns_ok: 240,
        max_desktop_read_wait_us: 8_400,
        interactive_p99_us: 780,
        total_invalid_probes_rejected: 1_200,
        base_identity_sha256: id,
        peer_digest_lo: peer,
    }
}

fn valid_summary() -> VtxVkInitCmdlineMultiProtoSummary {
    VtxVkInitCmdlineMultiProtoSummary {
        real_linux_present: true,
        ovmf_present: true,
        vtx_rcu_expedited_parity_ok: true,
        arena_bytes_mid: 0,
        all_4_simultaneous: true,
        vkinit_host_apic: 0,
        ovmf_cmdline_host_apic: 1,
        multiprotocol_host_apic: 2,
        linux_interactive_host_apic: 3,
        interactive_vpid: 181,
        ovmf_vpid: 182,
        interactive_ok: true,
        ovmf_ok: true,
        ovmf_pid: 4001,
        interactive_p99_us: 760,
        interactive_budget_violations: 0,
        cold_vk_starts_ok: 60,
        warm_vk_starts_ok: 120,
        x11_direct_starts_ok: 120,
        max_cold_vk_wait_us: 198_000,
        max_warm_vk_wait_us: 104_000,
        max_x11_vk_stall_us: 0,
        unattributed_stall_rejects: 80,
        warm_regression_rejects: 80,
        misattributed_wait_rejects: 160,
        cold_overrun_rejects: 80,
        identity_hits_ok: 100,
        invalidation_recaptures_ok: 100,
        cmdline_blind_collision_rejects: 160,
        stale_reuse_rejects: 80,
        forged_rcu_zero_rejects: 80,
        wayland_launches_ok: 80,
        x11_launches_ok: 80,
        windows_uefi_launches_ok: 80,
        surface_routes_verified_ok: 240,
        clean_teardowns_ok: 240,
        max_desktop_read_wait_us: 9_600,
        surface_bleed_rejects: 160,
        gpu_lease_rejects: 160,
        read_starvation_rejects: 80,
        leaked_containers: 0,
        leaked_gpu_leases: 0,
        total_invalid_probes_rejected: 1_200,
        prefix_json_preserved_ok: true,
        crnvtx37_receipt_ok: true,
        crnvtx37_tamper_rejected: true,
        arena_bytes_after: 0,
    }
}

#[test]
fn vtx_vkinit_cmdline_multiprotocol_end_to_end() {
    assert_counting_alloc_live();

    // 1. Core 0: wl_headless / gpu-service vk_init wait attribution & warm-card acceleration
    let mut vk = VtxVkInitWarmCardGate::new();
    for i in 1..=60u32 {
        let inst = 65_000 + u64::from(i % 20) * 500;
        let dev = 115_000 + u64::from(i % 20) * 500;
        let tot = vk
            .audit_compositor_start(VkInitStartSample {
                client_id: i,
                path: CompositorStartPath::WaylandVkColdCard,
                vk_create_instance_us: inst,
                vk_create_device_us: dev,
                unattributed_compositor_wait_us: 12_000,
                reported_total_vk_wait_us: inst + dev,
            })
            .unwrap();
        assert!(tot <= VTX_MAX_COLD_VK_INIT_WAIT_US);
    }
    for i in 1..=120u32 {
        let inst = 32_000 + u64::from(i % 30) * 400;
        let dev = 58_000 + u64::from(i % 30) * 400;
        let tot = vk
            .audit_compositor_start(VkInitStartSample {
                client_id: 100 + i,
                path: CompositorStartPath::WaylandVkWarmCard,
                vk_create_instance_us: inst,
                vk_create_device_us: dev,
                unattributed_compositor_wait_us: 8_000,
                reported_total_vk_wait_us: inst + dev,
            })
            .unwrap();
        assert!(tot <= VTX_MAX_WARM_VK_INIT_WAIT_US);

        let x11_tot = vk
            .audit_compositor_start(VkInitStartSample {
                client_id: 300 + i,
                path: CompositorStartPath::X11DirectNoVk,
                vk_create_instance_us: 0,
                vk_create_device_us: 0,
                unattributed_compositor_wait_us: 4_000,
                reported_total_vk_wait_us: 0,
            })
            .unwrap();
        assert_eq!(x11_tot, 0);
    }
    assert_eq!(vk.cold_vk_starts_ok, 60);
    assert_eq!(vk.warm_vk_starts_ok, 120);
    assert_eq!(vk.x11_direct_starts_ok, 120);
    assert_eq!(vk.max_x11_vk_stall_us, 0);
    assert!(vk.max_warm_vk_wait_us < vk.max_cold_vk_wait_us);

    let mut vbuf = [0u8; 256];
    let vpref = b"{\"vk_init\":";
    vbuf[..vpref.len()].copy_from_slice(vpref);
    let vend = vk.append_status_json_into(&mut vbuf, vpref.len()).unwrap();
    vbuf[vend] = b'}';
    let vstr = core::str::from_utf8(&vbuf[..=vend]).unwrap();
    assert!(vstr.starts_with("{\"vk_init\":{\"cold_ok\":60,\"warm_ok\":120,\"x11_ok\":120,"));
    assert!(vstr.ends_with(",\"x11_vk_us\":0}}"));

    // 2. Core 1: Stored Linux command-line identity & invalidation parity (rcupdate.rcu_expedited=1)
    let legacy_id = compute_vtx_stored_base_identity_sha256(
        b"6.18.65-cranos-app",
        b"initrd-vtx37",
        b"guest-tools-vtx37",
        LEGACY_CMDLINE.as_bytes(),
    );
    let expedited_id = compute_vtx_stored_base_identity_sha256(
        b"6.18.65-cranos-app",
        b"initrd-vtx37",
        b"guest-tools-vtx37",
        EXPEDITED_CMDLINE.as_bytes(),
    );
    assert_ne!(legacy_id, expedited_id);

    let mut id_gate = VtxStoredBaseCmdlineIdentityGate::new();
    for _ in 0..100 {
        assert_eq!(
            id_gate
                .audit_stored_base(StoredBaseIdentityAudit {
                    kernel_id: b"6.18.65-cranos-app",
                    initrd_bytes: b"initrd-vtx37",
                    guest_tools_bytes: b"guest-tools-vtx37",
                    active_cmdline: EXPEDITED_CMDLINE,
                    stored_cmdline: EXPEDITED_CMDLINE,
                    stored_digest: expedited_id,
                    claimed_active_digest: expedited_id,
                    reused_stored_snapshot: true,
                    guest_sysfs_rcu_expedited: 1,
                })
                .unwrap(),
            StoredBaseDecision::CacheHitVerified
        );
        assert_eq!(
            id_gate
                .audit_stored_base(StoredBaseIdentityAudit {
                    kernel_id: b"6.18.65-cranos-app",
                    initrd_bytes: b"initrd-vtx37",
                    guest_tools_bytes: b"guest-tools-vtx37",
                    active_cmdline: EXPEDITED_CMDLINE,
                    stored_cmdline: LEGACY_CMDLINE,
                    stored_digest: legacy_id,
                    claimed_active_digest: expedited_id,
                    reused_stored_snapshot: false,
                    guest_sysfs_rcu_expedited: 1,
                })
                .unwrap(),
            StoredBaseDecision::InvalidatedRecaptureRequired
        );
    }
    assert_eq!(id_gate.identity_hits_ok, 100);
    assert_eq!(id_gate.invalidation_recaptures_ok, 100);

    // 3. Core 2: Concurrent Wayland + X11 + Windows UEFI multi-protocol isolation
    let mut mp = VtxMultiProtocolIsolationGate::new();
    for cycle in 1..=80u32 {
        let base = cycle * 10;
        let specs = [
            MultiProtoLaunchSpec {
                container_id: base + 1,
                protocol: ContainerProtocolKind::Wayland,
                surface_id: 1000 + base + 1,
                gpu_lease_id: 2000 + base + 1,
                mem_domain_id: 3000 + base + 1,
                desktop_read_wait_us: 3_000 + u64::from(cycle % 50) * 100,
            },
            MultiProtoLaunchSpec {
                container_id: base + 2,
                protocol: ContainerProtocolKind::X11,
                surface_id: 1000 + base + 2,
                gpu_lease_id: 2000 + base + 2,
                mem_domain_id: 3000 + base + 2,
                desktop_read_wait_us: 2_500 + u64::from(cycle % 50) * 100,
            },
            MultiProtoLaunchSpec {
                container_id: base + 3,
                protocol: ContainerProtocolKind::WindowsUefi,
                surface_id: 1000 + base + 3,
                gpu_lease_id: 2000 + base + 3,
                mem_domain_id: 3000 + base + 3,
                desktop_read_wait_us: 4_000 + u64::from(cycle % 50) * 100,
            },
        ];
        for s in specs {
            mp.launch_container(s).unwrap();
        }
        assert_eq!(mp.active_containers(), 3);
        assert_eq!(mp.active_gpu_leases(), 3);
        for s in specs {
            mp.verify_surface_route(s.container_id, s.surface_id)
                .unwrap();
        }
        for s in specs {
            mp.teardown_container(s.container_id, true).unwrap();
        }
        assert_eq!(mp.active_containers(), 0);
        assert_eq!(mp.active_gpu_leases(), 0);
    }
    assert_eq!(mp.wayland_launches_ok, 80);
    assert_eq!(mp.x11_launches_ok, 80);
    assert_eq!(mp.windows_uefi_launches_ok, 80);
    assert_eq!(mp.surface_routes_verified_ok, 240);
    assert_eq!(mp.clean_teardowns_ok, 240);
    assert!(mp.max_desktop_read_wait_us <= VTX_MAX_DESKTOP_READ_WAIT_US);

    // 4. CRNVTX37 160-byte AEAD receipt round-trip & 1-bit tamper rejection
    let key = sample_key();
    let telem = sample_telemetry();
    let mut sealer = CrnVtx37ReceiptSealer::new(key).unwrap();
    let mut rcpt = [0u8; CRNVTX37_RECEIPT_BYTES];
    assert_eq!(
        sealer.encode_receipt_into(&telem, &mut rcpt).unwrap(),
        CRNVTX37_RECEIPT_BYTES
    );
    assert_eq!(sealer.verify_receipt_noalloc(&rcpt).unwrap(), telem);
    assert_eq!(verify_crnvtx37_receipt_noalloc(&key, &rcpt).unwrap(), telem);
    for byte_idx in [0usize, 8, 12, 32, 96, 144, 159] {
        let mut bad = rcpt;
        bad[byte_idx] ^= 0x01;
        assert!(sealer.verify_receipt_noalloc(&bad).is_err());
    }

    // 5. Summary verify + clearing & prefix-safe JSON writers
    let sum = valid_summary();
    assert!(sum.verify());
    let mut jbuf = [0u8; 3072];
    let jn = sum.write_json_into(&mut jbuf).unwrap();
    let jstr = core::str::from_utf8(&jbuf[..jn]).unwrap();
    assert!(jstr.starts_with("{\"supported\": true, \"ok\": true,"));
    assert!(jstr.contains("\"vtx_rcu_expedited_parity_ok\": true"));
    assert!(jstr.contains("\"max_x11_vk_stall_us\": 0"));
    assert!(jstr.contains("\"crnvtx37_receipt_ok\": true"));
    assert!(jstr.ends_with(", \"error\": null}\n"));

    let mut pbuf = [0u8; 3072];
    let pref = b"{\"p37\":";
    pbuf[..pref.len()].copy_from_slice(pref);
    let pend = sum.append_json_into(&mut pbuf, pref.len()).unwrap();
    assert_eq!(&pbuf[..pref.len()], pref);
    assert_eq!(pend - pref.len(), jn);
}

#[test]
fn vtx_vkinit_cmdline_multiprotocol_zero_alloc_canary_12k() {
    assert_counting_alloc_live();

    let mut vk = VtxVkInitWarmCardGate::new();
    vk.audit_compositor_start(VkInitStartSample {
        client_id: 1,
        path: CompositorStartPath::WaylandVkColdCard,
        vk_create_instance_us: 70_000,
        vk_create_device_us: 120_000,
        unattributed_compositor_wait_us: 10_000,
        reported_total_vk_wait_us: 190_000,
    })
    .unwrap();
    let expedited_id = compute_vtx_stored_base_identity_sha256(
        b"6.18.65-cranos-app",
        b"initrd-vtx37",
        b"guest-tools-vtx37",
        EXPEDITED_CMDLINE.as_bytes(),
    );
    let mut id_gate = VtxStoredBaseCmdlineIdentityGate::new();
    let mut mp = VtxMultiProtocolIsolationGate::new();
    let mut sealer = CrnVtx37ReceiptSealer::new(sample_key()).unwrap();
    let telem = sample_telemetry();
    let sum = valid_summary();

    let mut rcpt = [0u8; CRNVTX37_RECEIPT_BYTES];
    let mut vbuf = [0u8; 256];
    let mut ibuf = [0u8; 256];
    let mut mbuf = [0u8; 256];
    let mut jbuf = [0u8; 3072];

    let (a, d, r, total_ops) = measure_allocs(|| {
        let mut ops = 0u64;
        for i in 1..=1_500u32 {
            let _ = vk
                .audit_compositor_start(VkInitStartSample {
                    client_id: i,
                    path: CompositorStartPath::WaylandVkWarmCard,
                    vk_create_instance_us: 35_000,
                    vk_create_device_us: 60_000,
                    unattributed_compositor_wait_us: 6_000,
                    reported_total_vk_wait_us: 95_000,
                })
                .unwrap();
            let _ = vk
                .audit_compositor_start(VkInitStartSample {
                    client_id: i + 10_000,
                    path: CompositorStartPath::X11DirectNoVk,
                    vk_create_instance_us: 0,
                    vk_create_device_us: 0,
                    unattributed_compositor_wait_us: 3_000,
                    reported_total_vk_wait_us: 0,
                })
                .unwrap();
            let _ = id_gate
                .audit_stored_base(StoredBaseIdentityAudit {
                    kernel_id: b"6.18.65-cranos-app",
                    initrd_bytes: b"initrd-vtx37",
                    guest_tools_bytes: b"guest-tools-vtx37",
                    active_cmdline: EXPEDITED_CMDLINE,
                    stored_cmdline: EXPEDITED_CMDLINE,
                    stored_digest: expedited_id,
                    claimed_active_digest: expedited_id,
                    reused_stored_snapshot: true,
                    guest_sysfs_rcu_expedited: 1,
                })
                .unwrap();
            mp.launch_container(MultiProtoLaunchSpec {
                container_id: i,
                protocol: ContainerProtocolKind::Wayland,
                surface_id: 100 + i,
                gpu_lease_id: 200 + i,
                mem_domain_id: 300 + i,
                desktop_read_wait_us: 4_500,
            })
            .unwrap();
            mp.verify_surface_route(i, 100 + i).unwrap();
            mp.teardown_container(i, true).unwrap();

            let _ = sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
            let decoded = sealer.verify_receipt_noalloc(&rcpt).unwrap();
            black_box(decoded.warm_vk_starts_ok);
            let _ = vk.append_status_json_into(&mut vbuf, 0).unwrap();
            let _ = id_gate.append_status_json_into(&mut ibuf, 0).unwrap();
            let _ = mp.append_status_json_into(&mut mbuf, 0).unwrap();
            let _ = sum.write_json_into(&mut jbuf).unwrap();
            ops += 9;
        }
        ops
    });

    assert_eq!(total_ops, 13_500);
    assert_eq!(
        (a, d, r),
        (0, 0, 0),
        "Phase 37 hot path must perform (0, 0, 0) allocs across 13,500 ops, got ({a}, {d}, {r})"
    );
    assert_eq!(mp.active_containers(), 0);
    assert_eq!(mp.active_gpu_leases(), 0);
}

#[test]
fn vtx_vkinit_cmdline_multiprotocol_adversarial_1280_plus_probes() {
    assert_counting_alloc_live();
    let mut rejected = 0u64;

    // 1. Core 0 vk_init adversarial matrix: 80 * 5 = 400 probes
    let mut vk = VtxVkInitWarmCardGate::new();
    vk.audit_compositor_start(VkInitStartSample {
        client_id: 1,
        path: CompositorStartPath::WaylandVkColdCard,
        vk_create_instance_us: 70_000,
        vk_create_device_us: 110_000,
        unattributed_compositor_wait_us: 10_000,
        reported_total_vk_wait_us: 180_000,
    })
    .unwrap();
    for i in 1..=80u32 {
        // Unattributed > 160 ms compositor stall rejected
        assert_eq!(
            vk.audit_compositor_start(VkInitStartSample {
                client_id: 100 + i,
                path: CompositorStartPath::WaylandVkWarmCard,
                vk_create_instance_us: 30_000,
                vk_create_device_us: 50_000,
                unattributed_compositor_wait_us: VTX_MAX_UNATTRIBUTED_COMPOSITOR_WAIT_US + 10_000,
                reported_total_vk_wait_us: 80_000,
            }),
            Err(VkInitGateError::UnattributedCompositorStall)
        );
        rejected += 1;

        // Warm-card regression (> 140 ms) rejected
        assert_eq!(
            vk.audit_compositor_start(VkInitStartSample {
                client_id: 200 + i,
                path: CompositorStartPath::WaylandVkWarmCard,
                vk_create_instance_us: 60_000,
                vk_create_device_us: VTX_MAX_WARM_VK_INIT_WAIT_US - 50_000,
                unattributed_compositor_wait_us: 5_000,
                reported_total_vk_wait_us: VTX_MAX_WARM_VK_INIT_WAIT_US + 10_000,
            }),
            Err(VkInitGateError::WarmCardRegression)
        );
        rejected += 1;

        // Misattributed total != instance + device rejected
        assert_eq!(
            vk.audit_compositor_start(VkInitStartSample {
                client_id: 300 + i,
                path: CompositorStartPath::WaylandVkWarmCard,
                vk_create_instance_us: 30_000,
                vk_create_device_us: 50_000,
                unattributed_compositor_wait_us: 5_000,
                reported_total_vk_wait_us: 40_000,
            }),
            Err(VkInitGateError::MisattributedWait)
        );
        rejected += 1;

        // X11 direct start with non-zero vk_init stall rejected
        assert_eq!(
            vk.audit_compositor_start(VkInitStartSample {
                client_id: 400 + i,
                path: CompositorStartPath::X11DirectNoVk,
                vk_create_instance_us: 15_000,
                vk_create_device_us: 0,
                unattributed_compositor_wait_us: 5_000,
                reported_total_vk_wait_us: 15_000,
            }),
            Err(VkInitGateError::MisattributedWait)
        );
        rejected += 1;

        // Cold-card > 220 ms overrun rejected
        assert_eq!(
            vk.audit_compositor_start(VkInitStartSample {
                client_id: 500 + i,
                path: CompositorStartPath::WaylandVkColdCard,
                vk_create_instance_us: 100_000,
                vk_create_device_us: VTX_MAX_COLD_VK_INIT_WAIT_US - 80_000,
                unattributed_compositor_wait_us: 5_000,
                reported_total_vk_wait_us: VTX_MAX_COLD_VK_INIT_WAIT_US + 20_000,
            }),
            Err(VkInitGateError::ColdVkInitBudgetExceeded)
        );
        rejected += 1;
    }

    // 2. Core 1 stored-base cmdline identity adversarial matrix: 80 * 4 = 320 probes
    let legacy_id = compute_vtx_stored_base_identity_sha256(
        b"6.18.65-cranos-app",
        b"initrd-vtx37",
        b"guest-tools-vtx37",
        LEGACY_CMDLINE.as_bytes(),
    );
    let expedited_id = compute_vtx_stored_base_identity_sha256(
        b"6.18.65-cranos-app",
        b"initrd-vtx37",
        b"guest-tools-vtx37",
        EXPEDITED_CMDLINE.as_bytes(),
    );
    let mut id_gate = VtxStoredBaseCmdlineIdentityGate::new();
    for _ in 0..80 {
        // Cmdline-blind claimed active digest (used legacy digest for expedited cmdline)
        assert_eq!(
            id_gate.audit_stored_base(StoredBaseIdentityAudit {
                kernel_id: b"6.18.65-cranos-app",
                initrd_bytes: b"initrd-vtx37",
                guest_tools_bytes: b"guest-tools-vtx37",
                active_cmdline: EXPEDITED_CMDLINE,
                stored_cmdline: LEGACY_CMDLINE,
                stored_digest: legacy_id,
                claimed_active_digest: legacy_id,
                reused_stored_snapshot: false,
                guest_sysfs_rcu_expedited: 1,
            }),
            Err(CmdlineIdentityError::CmdlineBlindDigestCollision)
        );
        rejected += 1;

        // Forged stored digest colliding with active digest despite different cmdline
        assert_eq!(
            id_gate.audit_stored_base(StoredBaseIdentityAudit {
                kernel_id: b"6.18.65-cranos-app",
                initrd_bytes: b"initrd-vtx37",
                guest_tools_bytes: b"guest-tools-vtx37",
                active_cmdline: EXPEDITED_CMDLINE,
                stored_cmdline: LEGACY_CMDLINE,
                stored_digest: expedited_id,
                claimed_active_digest: expedited_id,
                reused_stored_snapshot: true,
                guest_sysfs_rcu_expedited: 1,
            }),
            Err(CmdlineIdentityError::CmdlineBlindDigestCollision)
        );
        rejected += 1;

        // Stale snapshot reuse across cmdline upgrade rejected
        assert_eq!(
            id_gate.audit_stored_base(StoredBaseIdentityAudit {
                kernel_id: b"6.18.65-cranos-app",
                initrd_bytes: b"initrd-vtx37",
                guest_tools_bytes: b"guest-tools-vtx37",
                active_cmdline: EXPEDITED_CMDLINE,
                stored_cmdline: LEGACY_CMDLINE,
                stored_digest: legacy_id,
                claimed_active_digest: expedited_id,
                reused_stored_snapshot: true,
                guest_sysfs_rcu_expedited: 1,
            }),
            Err(CmdlineIdentityError::StaleSnapshotReuseForbidden)
        );
        rejected += 1;

        // Forged /sys/kernel/rcu_expedited == 0 despite expedited cmdline rejected
        assert_eq!(
            id_gate.audit_stored_base(StoredBaseIdentityAudit {
                kernel_id: b"6.18.65-cranos-app",
                initrd_bytes: b"initrd-vtx37",
                guest_tools_bytes: b"guest-tools-vtx37",
                active_cmdline: EXPEDITED_CMDLINE,
                stored_cmdline: EXPEDITED_CMDLINE,
                stored_digest: expedited_id,
                claimed_active_digest: expedited_id,
                reused_stored_snapshot: true,
                guest_sysfs_rcu_expedited: 0,
            }),
            Err(CmdlineIdentityError::ForgedRcuExpeditedZero)
        );
        rejected += 1;
    }

    // 3. Core 2 multi-protocol isolation adversarial matrix: 80 * 7 = 560 probes
    let mut mp = VtxMultiProtocolIsolationGate::new();
    for i in 1..=80u32 {
        let base = i * 10;
        mp.launch_container(MultiProtoLaunchSpec {
            container_id: base + 1,
            protocol: ContainerProtocolKind::Wayland,
            surface_id: 100 + base + 1,
            gpu_lease_id: 200 + base + 1,
            mem_domain_id: 300 + base + 1,
            desktop_read_wait_us: 3_500,
        })
        .unwrap();
        mp.launch_container(MultiProtoLaunchSpec {
            container_id: base + 2,
            protocol: ContainerProtocolKind::WindowsUefi,
            surface_id: 100 + base + 2,
            gpu_lease_id: 200 + base + 2,
            mem_domain_id: 300 + base + 2,
            desktop_read_wait_us: 4_000,
        })
        .unwrap();

        // Cross-protocol surface bleed on launch (X11 stealing Wayland surface)
        assert_eq!(
            mp.launch_container(MultiProtoLaunchSpec {
                container_id: base + 3,
                protocol: ContainerProtocolKind::X11,
                surface_id: 100 + base + 1,
                gpu_lease_id: 200 + base + 3,
                mem_domain_id: 300 + base + 3,
                desktop_read_wait_us: 3_000,
            }),
            Err(MultiProtoIsolationError::CrossProtocolSurfaceBleed)
        );
        rejected += 1;

        // Cross-protocol surface routing bleed (Wayland routing to Windows UEFI surface)
        assert_eq!(
            mp.verify_surface_route(base + 1, 100 + base + 2),
            Err(MultiProtoIsolationError::CrossProtocolSurfaceBleed)
        );
        rejected += 1;

        // Memory-domain overlap rejected
        assert_eq!(
            mp.launch_container(MultiProtoLaunchSpec {
                container_id: base + 4,
                protocol: ContainerProtocolKind::X11,
                surface_id: 100 + base + 4,
                gpu_lease_id: 200 + base + 4,
                mem_domain_id: 300 + base + 2,
                desktop_read_wait_us: 3_000,
            }),
            Err(MultiProtoIsolationError::MemoryDomainOverlap)
        );
        rejected += 1;

        // GPU lease hijack rejected
        assert_eq!(
            mp.launch_container(MultiProtoLaunchSpec {
                container_id: base + 5,
                protocol: ContainerProtocolKind::X11,
                surface_id: 100 + base + 5,
                gpu_lease_id: 200 + base + 1,
                mem_domain_id: 300 + base + 5,
                desktop_read_wait_us: 3_000,
            }),
            Err(MultiProtoIsolationError::GpuLeaseViolation)
        );
        rejected += 1;

        // Teardown with leaked GPU lease rejected
        assert_eq!(
            mp.teardown_container(base + 1, false),
            Err(MultiProtoIsolationError::GpuLeaseViolation)
        );
        rejected += 1;

        // Desktop-core read starvation (> 25 ms) rejected
        assert_eq!(
            mp.launch_container(MultiProtoLaunchSpec {
                container_id: base + 6,
                protocol: ContainerProtocolKind::X11,
                surface_id: 100 + base + 6,
                gpu_lease_id: 200 + base + 6,
                mem_domain_id: 300 + base + 6,
                desktop_read_wait_us: VTX_DESKTOP_READ_STARVATION_US + 5_000,
            }),
            Err(MultiProtoIsolationError::DesktopReadStarvation)
        );
        rejected += 1;

        // Slightly over 15 ms desktop read budget rejected
        assert_eq!(
            mp.launch_container(MultiProtoLaunchSpec {
                container_id: base + 7,
                protocol: ContainerProtocolKind::X11,
                surface_id: 100 + base + 7,
                gpu_lease_id: 200 + base + 7,
                mem_domain_id: 300 + base + 7,
                desktop_read_wait_us: VTX_MAX_DESKTOP_READ_WAIT_US + 1,
            }),
            Err(MultiProtoIsolationError::DesktopReadStarvation)
        );
        rejected += 1;

        mp.teardown_container(base + 1, true).unwrap();
        mp.teardown_container(base + 2, true).unwrap();
    }
    assert_eq!(mp.active_containers(), 0);
    assert_eq!(mp.active_gpu_leases(), 0);

    // 4. CRNVTX37 receipt tamper & summary negative mutators
    assert!(matches!(
        CrnVtx37ReceiptSealer::new([0u8; 32]),
        Err(Receipt37Error::InvalidKey)
    ));
    rejected += 1;
    let key = sample_key();
    let mut sealer = CrnVtx37ReceiptSealer::new(key).unwrap();
    let mut rcpt = [0u8; CRNVTX37_RECEIPT_BYTES];
    sealer
        .encode_receipt_into(&sample_telemetry(), &mut rcpt)
        .unwrap();
    let mut bad_magic = rcpt;
    bad_magic[0] ^= 0xFF;
    assert_eq!(
        sealer.verify_receipt_noalloc(&bad_magic),
        Err(Receipt37Error::BadMagic)
    );
    rejected += 1;
    let mut bad_ver = rcpt;
    bad_ver[8] = 55;
    assert_eq!(
        sealer.verify_receipt_noalloc(&bad_ver),
        Err(Receipt37Error::UnsupportedVersion)
    );
    rejected += 1;
    let mut bad_tag = rcpt;
    bad_tag[155] ^= 0x10;
    assert_eq!(
        verify_crnvtx37_receipt_noalloc(&key, &bad_tag),
        Err(Receipt37Error::AuthFailed)
    );
    rejected += 1;

    let base = valid_summary();
    let mutators: [fn(&mut VtxVkInitCmdlineMultiProtoSummary); 16] = [
        |s| s.vtx_rcu_expedited_parity_ok = false,
        |s| s.arena_bytes_mid = 4096,
        |s| s.all_4_simultaneous = false,
        |s| s.multiprotocol_host_apic = s.vkinit_host_apic,
        |s| s.interactive_p99_us = 8_333,
        |s| s.max_warm_vk_wait_us = VTX_MAX_WARM_VK_INIT_WAIT_US + 1,
        |s| s.max_warm_vk_wait_us = s.max_cold_vk_wait_us,
        |s| s.max_x11_vk_stall_us = 1,
        |s| s.cmdline_blind_collision_rejects = 159,
        |s| s.stale_reuse_rejects = 79,
        |s| s.max_desktop_read_wait_us = VTX_MAX_DESKTOP_READ_WAIT_US + 1,
        |s| s.leaked_containers = 1,
        |s| s.leaked_gpu_leases = 1,
        |s| s.total_invalid_probes_rejected = 999,
        |s| s.crnvtx37_receipt_ok = false,
        |s| s.arena_bytes_after = 4096,
    ];
    for m in mutators {
        let mut bad = base.clone();
        m(&mut bad);
        assert!(!bad.verify());
        rejected += 1;
    }

    assert!(
        rejected >= 1_280,
        "expected >= 1280 adversarial probes, got {rejected}"
    );
}

#[test]
#[ignore]
fn bench_vtx_vkinit_cmdline_multiprotocol_gate_abab_throughput() {
    assert_counting_alloc_live();
    const ITERS: usize = 15_000;
    let key = sample_key();
    let telem = sample_telemetry();
    let sum = valid_summary();
    let expedited_id = compute_vtx_stored_base_identity_sha256(
        b"6.18.65-cranos-app",
        b"initrd-vtx37",
        b"guest-tools-vtx37",
        EXPEDITED_CMDLINE.as_bytes(),
    );

    let run_zero_alloc = || -> (u128, usize, u64) {
        let mut vk = VtxVkInitWarmCardGate::new();
        vk.audit_compositor_start(VkInitStartSample {
            client_id: 1,
            path: CompositorStartPath::WaylandVkColdCard,
            vk_create_instance_us: 70_000,
            vk_create_device_us: 120_000,
            unattributed_compositor_wait_us: 10_000,
            reported_total_vk_wait_us: 190_000,
        })
        .unwrap();
        let mut id_gate = VtxStoredBaseCmdlineIdentityGate::new();
        let mut mp = VtxMultiProtocolIsolationGate::new();
        let mut sealer = CrnVtx37ReceiptSealer::new(key).unwrap();
        let mut rcpt = [0u8; CRNVTX37_RECEIPT_BYTES];
        let mut vbuf = [0u8; 256];
        let mut jbuf = [0u8; 3072];
        let mut checksum = 0x3737_1234_5678_9ABCu64;

        let t0 = Instant::now();
        let (allocs, _, _, ()) = measure_allocs(|| {
            for i in 1..=ITERS as u32 {
                let w = vk
                    .audit_compositor_start(VkInitStartSample {
                        client_id: i,
                        path: CompositorStartPath::WaylandVkWarmCard,
                        vk_create_instance_us: 35_000,
                        vk_create_device_us: 60_000,
                        unattributed_compositor_wait_us: 6_000,
                        reported_total_vk_wait_us: 95_000,
                    })
                    .unwrap();
                let vn = vk.append_status_json_into(&mut vbuf, 0).unwrap();
                let _ = id_gate
                    .audit_stored_base(StoredBaseIdentityAudit {
                        kernel_id: b"6.18.65-cranos-app",
                        initrd_bytes: b"initrd-vtx37",
                        guest_tools_bytes: b"guest-tools-vtx37",
                        active_cmdline: EXPEDITED_CMDLINE,
                        stored_cmdline: EXPEDITED_CMDLINE,
                        stored_digest: expedited_id,
                        claimed_active_digest: expedited_id,
                        reused_stored_snapshot: true,
                        guest_sysfs_rcu_expedited: 1,
                    })
                    .unwrap();
                mp.launch_container(MultiProtoLaunchSpec {
                    container_id: i,
                    protocol: ContainerProtocolKind::Wayland,
                    surface_id: 100 + i,
                    gpu_lease_id: 200 + i,
                    mem_domain_id: 300 + i,
                    desktop_read_wait_us: 4_500,
                })
                .unwrap();
                mp.verify_surface_route(i, 100 + i).unwrap();
                mp.teardown_container(i, true).unwrap();
                sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
                let info = sealer.verify_receipt_noalloc(&rcpt).unwrap();
                let jn = sum.write_json_into(&mut jbuf).unwrap();
                checksum = checksum.rotate_left(7)
                    ^ w
                    ^ (vn as u64)
                    ^ u64::from(info.warm_vk_starts_ok)
                    ^ (jn as u64);
            }
        });
        black_box(checksum);
        (t0.elapsed().as_nanos(), allocs, checksum)
    };

    let run_naive_alloc = || -> (u128, usize, u64) {
        let mut vk = VtxVkInitWarmCardGate::new();
        vk.audit_compositor_start(VkInitStartSample {
            client_id: 1,
            path: CompositorStartPath::WaylandVkColdCard,
            vk_create_instance_us: 70_000,
            vk_create_device_us: 120_000,
            unattributed_compositor_wait_us: 10_000,
            reported_total_vk_wait_us: 190_000,
        })
        .unwrap();
        let mut id_gate = VtxStoredBaseCmdlineIdentityGate::new();
        let mut mp = VtxMultiProtocolIsolationGate::new();
        let mut sealer = CrnVtx37ReceiptSealer::new(key).unwrap();
        let mut checksum = 0x3737_1234_5678_9ABCu64;

        let t0 = Instant::now();
        let (allocs, _, _, ()) = measure_allocs(|| {
            for i in 1..=ITERS as u32 {
                let w = vk
                    .audit_compositor_start(VkInitStartSample {
                        client_id: i,
                        path: CompositorStartPath::WaylandVkWarmCard,
                        vk_create_instance_us: 35_000,
                        vk_create_device_us: 60_000,
                        unattributed_compositor_wait_us: 6_000,
                        reported_total_vk_wait_us: 95_000,
                    })
                    .unwrap();
                let mut vbuf = vec![0u8; 256];
                let vn = vk.append_status_json_into(&mut vbuf, 0).unwrap();
                let _ = id_gate
                    .audit_stored_base(StoredBaseIdentityAudit {
                        kernel_id: b"6.18.65-cranos-app",
                        initrd_bytes: b"initrd-vtx37",
                        guest_tools_bytes: b"guest-tools-vtx37",
                        active_cmdline: EXPEDITED_CMDLINE,
                        stored_cmdline: EXPEDITED_CMDLINE,
                        stored_digest: expedited_id,
                        claimed_active_digest: expedited_id,
                        reused_stored_snapshot: true,
                        guest_sysfs_rcu_expedited: 1,
                    })
                    .unwrap();
                mp.launch_container(MultiProtoLaunchSpec {
                    container_id: i,
                    protocol: ContainerProtocolKind::Wayland,
                    surface_id: 100 + i,
                    gpu_lease_id: 200 + i,
                    mem_domain_id: 300 + i,
                    desktop_read_wait_us: 4_500,
                })
                .unwrap();
                mp.verify_surface_route(i, 100 + i).unwrap();
                mp.teardown_container(i, true).unwrap();
                let mut rcpt = [0u8; CRNVTX37_RECEIPT_BYTES];
                sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
                let rcpt_vec = rcpt.to_vec();
                let info = verify_crnvtx37_receipt_noalloc(&key, &rcpt_vec).unwrap();
                let mut jbuf = vec![0u8; 3072];
                let jn = sum.write_json_into(&mut jbuf).unwrap();
                let json_owned = String::from_utf8(jbuf[..jn].to_vec()).unwrap();
                checksum = checksum.rotate_left(7)
                    ^ w
                    ^ (vn as u64)
                    ^ u64::from(info.warm_vk_starts_ok)
                    ^ (json_owned.len() as u64);
            }
        });
        black_box(checksum);
        (t0.elapsed().as_nanos(), allocs, checksum)
    };

    let (a1_ns, a1_al, a1_ck) = run_zero_alloc();
    let (b1_ns, b1_al, b1_ck) = run_naive_alloc();
    let (a2_ns, a2_al, a2_ck) = run_zero_alloc();
    let (b2_ns, b2_al, b2_ck) = run_naive_alloc();

    assert_eq!(a1_al, 0);
    assert_eq!(a2_al, 0);
    assert!(b1_al >= ITERS * 4);
    assert!(b2_al >= ITERS * 4);
    assert_eq!(a1_ck, b1_ck);
    assert_eq!(a1_ck, a2_ck);
    assert_eq!(a2_ck, b2_ck);
    assert_ne!(a1_ck, 0);

    let a_avg = (a1_ns + a2_ns) as f64 / (2.0 * ITERS as f64);
    let b_avg = (b1_ns + b2_ns) as f64 / (2.0 * ITERS as f64);
    let speedup = b_avg / a_avg.max(1.0);
    println!(
        "Phase 37 ABAB ({ITERS} cycles x 9 ops [VkInit+CmdlineID+MultiProto+CRNVTX37 AEAD+JSON], checksum=0x{a1_ck:016x}): zero-alloc A=({a1_ns}ns/{a2_ns}ns, {a_avg:.1}ns/cycle, allocs={a1_al}/{a2_al}) vs naive-alloc B=({b1_ns}ns/{b2_ns}ns, {b_avg:.1}ns/cycle, allocs={b1_al}/{b2_al}), speedup={speedup:.2}x"
    );
    assert!(
        speedup > 1.05,
        "expected zero-alloc speedup > 1.05x, got {speedup:.2}x"
    );
}
