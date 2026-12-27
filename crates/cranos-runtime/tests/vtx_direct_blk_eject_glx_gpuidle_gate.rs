// Integration, hardened CountingAlloc zero-allocation canary, fail-closed adversarial
// (1,280+ probes), and paired ABAB throughput tests for Intel VT-x Phase 34
// (`vtx_direct_blk_eject_glx_gpuidle_gate`, `CRNVTX34`).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::vtx_direct_blk_eject_glx_gpuidle_gate::{
    CRNVTX34_RECEIPT_BYTES, CrnVtx34ReceiptSealer, CrnVtx34Telemetry, DirectBlkEjectError,
    DirectBlkReadSpec, EjectDiskEvent, GlxClientProfile, GlxDiscoveryError, GlxStartAudit,
    GpuTeardownAudit, GpuTeardownError, PcieLinkPowerState, Receipt34Error,
    VTX_GPU_IDLE_CREEP_BLOCK_MW, VTX_GPU_P8_STATE, VTX_MAX_DIRECT_BLK_WAIT_US,
    VTX_MAX_EJECT_DESKTOP_STALL_US, VTX_MAX_GPU_IDLE_DELTA_MW, VtxDirectBlkBypassAndEjectUiGate,
    VtxDirectBlkEjectGlxGpuIdleSummary, VtxGlxDiscoveryTrimAnd3dCapGate,
    VtxGpuTeardownAndIdlePowerGate, verify_crnvtx34_receipt_noalloc,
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

#[allow(unsafe_code)]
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

fn sample_key() -> [u8; 32] {
    let mut k = [0u8; 32];
    for (i, b) in k.iter_mut().enumerate() {
        *b = ((i as u8).wrapping_mul(107)) ^ 0x34;
    }
    k
}

fn digest_u32(v: u32) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = (v as u8)
            .wrapping_mul(43)
            .wrapping_add((i as u8).wrapping_mul(29))
            ^ 0xE6;
    }
    out[0] |= 1;
    out
}

fn sample_telemetry() -> CrnVtx34Telemetry {
    let d = digest_u32(13);
    let mut peer = [0u8; 16];
    peer.copy_from_slice(&d[16..32]);
    CrnVtx34Telemetry {
        all_4_simultaneous: true,
        pcie_l1_p8_verified: true,
        prefix_json_preserved_ok: true,
        abrupt_ejects_handled_ok: 60,
        trimmed_2d_starts_ok: 120,
        multisample_3d_contexts_ok: 80,
        gpu_teardowns_ok: 100,
        max_gpu_idle_delta_mw: 420,
        idle_creep_rejects: 120,
        direct_blk_reads_ok: 160,
        max_eject_desktop_stall_us: 14_000,
        total_invalid_probes_rejected: 1_120,
        workload_sha256: digest_u32(34),
        peer_digest_lo: peer,
    }
}

fn valid_summary() -> VtxDirectBlkEjectGlxGpuIdleSummary {
    VtxDirectBlkEjectGlxGpuIdleSummary {
        real_linux_present: true,
        ovmf_present: true,
        arena_bytes_mid: 0,
        all_4_simultaneous: true,
        blk_eject_host_apic: 0,
        ovmf_glx_host_apic: 1,
        gpuidle_host_apic: 2,
        linux_interactive_host_apic: 3,
        interactive_vpid: 148,
        ovmf_vpid: 149,
        interactive_ok: true,
        ovmf_ok: true,
        ovmf_pid: 4001,
        interactive_p99_us: 640,
        interactive_budget_violations: 0,
        direct_blk_reads_ok: 160,
        total_core0_wait_saved_us: 48_000,
        core0_wakeups_accepted: 0,
        core0_wakeup_violations_rejected: 80,
        abrupt_ejects_handled_ok: 60,
        revoked_inflight_grants: 60,
        max_eject_desktop_stall_us: 14_000,
        desktop_hangs_rejected: 80,
        leaked_inflight_blk_reqs: 0,
        trimmed_2d_starts_ok: 120,
        multisample_3d_contexts_ok: 80,
        total_2d_shader_paged_kib: 0,
        broken_multisample_contexts: 0,
        shader_bloat_rejects: 80,
        broken_multisample_rejects: 80,
        gpu_teardowns_ok: 100,
        max_gpu_idle_delta_mw: 420,
        stray_lease_rejects: 60,
        lingering_boost_rejects: 60,
        non_l1_p8_rejects: 60,
        idle_creep_rejects: 120,
        leaked_vram_leases: 0,
        total_invalid_probes_rejected: 1_120,
        prefix_json_preserved_ok: true,
        crnvtx34_receipt_ok: true,
        crnvtx34_tamper_rejected: true,
        arena_bytes_after: 0,
    }
}

#[test]
fn vtx_direct_blk_eject_glx_gpuidle_gate_end_to_end() {
    assert_counting_alloc_live();
    let key = sample_key();

    // 1. Direct virtio-blk Core-0 bypass + slow-disk abrupt-eject UI safety!
    let mut blk = VtxDirectBlkBypassAndEjectUiGate::new();
    for i in 1..=120u32 {
        blk.submit_direct_blk_read(DirectBlkReadSpec {
            req_id: i,
            disk_id: 1,
            lba: u64::from(i) * 8,
            sectors: 8,
            core0_wakeups: 0,
            direct_wait_us: 40 + (i % 60),
            saved_core0_wait_us: 250,
        })
        .unwrap();
        assert_eq!(blk.complete_direct_blk_read(i), Ok(4096));
    }
    for e in 1..=60u32 {
        let rid = 10_000 + e;
        blk.submit_direct_blk_read(DirectBlkReadSpec {
            req_id: rid,
            disk_id: 2,
            lba: u64::from(e) * 16,
            sectors: 16,
            core0_wakeups: 0,
            direct_wait_us: 80,
            saved_core0_wait_us: 300,
        })
        .unwrap();
        // Reject multi-second prepare_sync desktop hang before cleanly ejecting within <=50ms!
        assert_eq!(
            blk.handle_abrupt_disk_eject(EjectDiskEvent {
                disk_id: 2,
                desktop_stall_us: 2_500_000,
                sync_blocked_desktop: true,
            }),
            Err(DirectBlkEjectError::DesktopEjectStallExceeded)
        );
        assert_eq!(
            blk.handle_abrupt_disk_eject(EjectDiskEvent {
                disk_id: 2,
                desktop_stall_us: 8_000 + u64::from(e) * 100,
                sync_blocked_desktop: false,
            }),
            Ok(1)
        );
    }
    assert_eq!(blk.core0_wakeups_accepted, 0);
    assert_eq!(blk.active_inflight_count(), 0);
    assert_eq!(blk.abrupt_ejects_handled_ok, 60);
    assert_eq!(blk.revoked_inflight_grants, 60);
    assert!(blk.max_eject_desktop_stall_us <= VTX_MAX_EJECT_DESKTOP_STALL_US);

    // Prefix-safe direct-blk status JSON append at (0, 0, 0) allocs!
    let mut bbuf = [0u8; 256];
    let bpref = b"{\"blk_eject\":";
    bbuf[..bpref.len()].copy_from_slice(bpref);
    let (ba, bd, br, bend) = measure_allocs(|| {
        let end = blk.append_status_json_into(&mut bbuf, bpref.len()).unwrap();
        bbuf[end] = b'}';
        end + 1
    });
    assert_eq!((ba, bd, br), (0, 0, 0));
    let bstr = core::str::from_utf8(&bbuf[..bend]).unwrap();
    assert!(bstr.starts_with("{\"blk_eject\":{\"reads\":120,\"c0_wake\":0,"));
    assert!(bstr.ends_with("}}"));

    // 2. GLX discovery trim (0 KiB LLVM/shader on 2D) + 3D/VR multisample preserved!
    let mut glx = VtxGlxDiscoveryTrimAnd3dCapGate::new();
    for i in 1..=100u32 {
        glx.audit_glx_client_start(GlxStartAudit {
            client_id: i,
            profile: GlxClientProfile::TwoDCachedConfig,
            shader_llvm_paged_kib: 0,
            requested_samples: 0,
            granted_samples: 0,
            fbconfig_multisample_ok: true,
        })
        .unwrap();
    }
    for i in 1..=60u32 {
        let prof = if (i & 1) == 0 {
            GlxClientProfile::ThreeDMultisample
        } else {
            GlxClientProfile::VrStereoMultisample
        };
        glx.audit_glx_client_start(GlxStartAudit {
            client_id: 500 + i,
            profile: prof,
            shader_llvm_paged_kib: 24_576,
            requested_samples: 4,
            granted_samples: 4,
            fbconfig_multisample_ok: true,
        })
        .unwrap();
    }
    assert_eq!(glx.trimmed_2d_starts_ok, 100);
    assert_eq!(glx.multisample_3d_contexts_ok, 60);
    assert_eq!(glx.total_2d_shader_paged_kib, 0);
    assert_eq!(glx.broken_multisample_contexts, 0);

    // 3. GPU compute/service teardown into PCIe L1/ASPM + P8 with <=1,500 mW delta!
    let mut gpu = VtxGpuTeardownAndIdlePowerGate::new(11_200, 420, 30).unwrap();
    for i in 1..=100u32 {
        gpu.acquire_vram_lease(i, 4096).unwrap();
        gpu.release_vram_lease(i).unwrap();
        let delta = gpu
            .verify_teardown_idle(GpuTeardownAudit {
                temp_c_tenths: 420 + (i as u16 % 15),
                pcie_state: PcieLinkPowerState::L1AspmIdle,
                gpu_pstate: VTX_GPU_P8_STATE,
                compute_boost_active: false,
                measured_idle_mw: 11_200 + (i % 500),
            })
            .unwrap();
        assert!(delta <= VTX_MAX_GPU_IDLE_DELTA_MW);
    }
    assert_eq!(gpu.gpu_teardowns_ok, 100);
    assert_eq!(gpu.active_vram_lease_count(), 0);

    // 4. CRNVTX34 160-byte AEAD receipt + every-byte tamper check!
    let mut sealer = CrnVtx34ReceiptSealer::new(key).unwrap();
    let telem = sample_telemetry();
    let mut rcpt = [0u8; CRNVTX34_RECEIPT_BYTES];
    sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
    assert_eq!(sealer.verify_receipt_noalloc(&rcpt), Ok(telem));
    assert_eq!(verify_crnvtx34_receipt_noalloc(&key, &rcpt), Ok(telem));
    for idx in 0..CRNVTX34_RECEIPT_BYTES {
        let mut bad = rcpt;
        bad[idx] ^= 0x01;
        assert!(sealer.verify_receipt_noalloc(&bad).is_err());
    }

    // 5. Summary verify + clearing write_json_into + prefix-safe append_json_into at (0, 0, 0) allocs!
    let sum = valid_summary();
    assert!(sum.verify());
    let mut jbuf = [0xCCu8; 2560];
    let (wa, wd, wr, wn) = measure_allocs(|| sum.write_json_into(&mut jbuf).unwrap());
    assert_eq!((wa, wd, wr), (0, 0, 0));
    assert!(
        core::str::from_utf8(&jbuf[..wn])
            .unwrap()
            .starts_with("{\"supported\": true, \"ok\": true,")
    );

    let prefix = b"{\"phase34\":";
    jbuf[..prefix.len()].copy_from_slice(prefix);
    let (aa, ad, ar, end) = measure_allocs(|| {
        let n = sum.append_json_into(&mut jbuf, prefix.len()).unwrap();
        jbuf[n] = b'}';
        n + 1
    });
    assert_eq!((aa, ad, ar), (0, 0, 0));
    let js = core::str::from_utf8(&jbuf[..end]).unwrap();
    assert!(js.starts_with("{\"phase34\":{\"supported\": true, \"ok\": true,"));
    assert!(js.ends_with("}\n}"));
}

#[test]
fn vtx_direct_blk_eject_glx_gpuidle_gate_zero_alloc_canary_12k() {
    assert_counting_alloc_live();
    let key = sample_key();
    let mut blk = VtxDirectBlkBypassAndEjectUiGate::new();
    let mut glx = VtxGlxDiscoveryTrimAnd3dCapGate::new();
    let mut gpu = VtxGpuTeardownAndIdlePowerGate::new(11_200, 420, 30).unwrap();
    let mut sealer = CrnVtx34ReceiptSealer::new(key).unwrap();
    let telem = sample_telemetry();
    let sum = valid_summary();
    let mut rcpt = [0u8; CRNVTX34_RECEIPT_BYTES];
    let mut bbuf = [0u8; 256];
    let mut jbuf = [0u8; 2560];

    // 1,500 cycles * 9 steady-state operations = 13,500 ops at (0, 0, 0) allocs!
    let (allocs, deallocs, reallocs, acc) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 1..=1_500u64 {
            let rid = i as u32;
            blk.submit_direct_blk_read(DirectBlkReadSpec {
                req_id: rid,
                disk_id: 1,
                lba: i * 8,
                sectors: 8,
                core0_wakeups: 0,
                direct_wait_us: 50,
                saved_core0_wait_us: 200,
            })
            .unwrap();
            let bytes = blk.complete_direct_blk_read(rid).unwrap();
            let bn = blk.append_status_json_into(&mut bbuf, 0).unwrap();
            glx.audit_glx_client_start(GlxStartAudit {
                client_id: rid,
                profile: GlxClientProfile::TwoDCachedConfig,
                shader_llvm_paged_kib: 0,
                requested_samples: 0,
                granted_samples: 0,
                fbconfig_multisample_ok: true,
            })
            .unwrap();
            let delta = gpu
                .verify_teardown_idle(GpuTeardownAudit {
                    temp_c_tenths: 425,
                    pcie_state: PcieLinkPowerState::L1AspmIdle,
                    gpu_pstate: VTX_GPU_P8_STATE,
                    compute_boost_active: false,
                    measured_idle_mw: 11_500,
                })
                .unwrap();
            sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
            let dec = sealer.verify_receipt_noalloc(&rcpt).unwrap();
            let jn = sum.write_json_into(&mut jbuf).unwrap();
            acc = acc
                .wrapping_add(bytes)
                .wrapping_add(bn as u64)
                .wrapping_add(u64::from(delta))
                .wrapping_add(u64::from(dec.gpu_teardowns_ok))
                .wrapping_add(jn as u64);
        }
        acc
    });
    assert_eq!((allocs, deallocs, reallocs), (0, 0, 0));
    assert_ne!(acc, 0);
}

#[test]
fn vtx_direct_blk_eject_glx_gpuidle_gate_adversarial_1280_plus_probes() {
    assert_counting_alloc_live();
    let key = sample_key();
    let mut rejected = 0usize;

    // 1. Direct-blk bypass & abrupt-eject adversarial probes (320 probes)
    let mut blk = VtxDirectBlkBypassAndEjectUiGate::new();
    for i in 1..=80u32 {
        assert_eq!(
            blk.submit_direct_blk_read(DirectBlkReadSpec {
                req_id: i,
                disk_id: 1,
                lba: 0,
                sectors: 8,
                core0_wakeups: 1,
                direct_wait_us: 50,
                saved_core0_wait_us: 200,
            }),
            Err(DirectBlkEjectError::Core0WakeupForbidden)
        );
        assert_eq!(
            blk.submit_direct_blk_read(DirectBlkReadSpec {
                req_id: i,
                disk_id: 1,
                lba: 0,
                sectors: 8,
                core0_wakeups: 0,
                direct_wait_us: VTX_MAX_DIRECT_BLK_WAIT_US + 1,
                saved_core0_wait_us: 200,
            }),
            Err(DirectBlkEjectError::DirectWaitBudgetExceeded)
        );
        assert_eq!(
            blk.handle_abrupt_disk_eject(EjectDiskEvent {
                disk_id: 2,
                desktop_stall_us: VTX_MAX_EJECT_DESKTOP_STALL_US + 1,
                sync_blocked_desktop: false,
            }),
            Err(DirectBlkEjectError::DesktopEjectStallExceeded)
        );
        assert_eq!(
            blk.handle_abrupt_disk_eject(EjectDiskEvent {
                disk_id: 2,
                desktop_stall_us: 5_000,
                sync_blocked_desktop: true,
            }),
            Err(DirectBlkEjectError::DesktopEjectStallExceeded)
        );
        rejected += 4;
    }

    // 2. GLX discovery bloat & broken multisample adversarial probes (240 probes)
    let mut glx = VtxGlxDiscoveryTrimAnd3dCapGate::new();
    for i in 1..=80u32 {
        assert_eq!(
            glx.audit_glx_client_start(GlxStartAudit {
                client_id: i,
                profile: GlxClientProfile::TwoDCachedConfig,
                shader_llvm_paged_kib: 1024,
                requested_samples: 0,
                granted_samples: 0,
                fbconfig_multisample_ok: true,
            }),
            Err(GlxDiscoveryError::ShaderCompilerBloatOn2dStart)
        );
        assert_eq!(
            glx.audit_glx_client_start(GlxStartAudit {
                client_id: 1000 + i,
                profile: GlxClientProfile::ThreeDMultisample,
                shader_llvm_paged_kib: 8192,
                requested_samples: 4,
                granted_samples: 2,
                fbconfig_multisample_ok: true,
            }),
            Err(GlxDiscoveryError::MultisampleCapabilityBroken)
        );
        assert_eq!(
            glx.audit_glx_client_start(GlxStartAudit {
                client_id: 2000 + i,
                profile: GlxClientProfile::VrStereoMultisample,
                shader_llvm_paged_kib: 8192,
                requested_samples: 4,
                granted_samples: 4,
                fbconfig_multisample_ok: false,
            }),
            Err(GlxDiscoveryError::MultisampleCapabilityBroken)
        );
        rejected += 3;
    }

    // 3. GPU teardown & post-unload idle creep adversarial probes (500 probes)
    let mut gpu = VtxGpuTeardownAndIdlePowerGate::new(11_200, 420, 30).unwrap();
    for i in 1..=100u32 {
        gpu.acquire_vram_lease(i, 1024).unwrap();
        assert_eq!(
            gpu.verify_teardown_idle(GpuTeardownAudit {
                temp_c_tenths: 420,
                pcie_state: PcieLinkPowerState::L1AspmIdle,
                gpu_pstate: VTX_GPU_P8_STATE,
                compute_boost_active: false,
                measured_idle_mw: 11_300,
            }),
            Err(GpuTeardownError::StrayVramLeaseActive)
        );
        gpu.release_vram_lease(i).unwrap();
        assert_eq!(
            gpu.verify_teardown_idle(GpuTeardownAudit {
                temp_c_tenths: 420,
                pcie_state: PcieLinkPowerState::L1AspmIdle,
                gpu_pstate: VTX_GPU_P8_STATE,
                compute_boost_active: true,
                measured_idle_mw: 11_300,
            }),
            Err(GpuTeardownError::ComputeBoostLingering)
        );
        assert_eq!(
            gpu.verify_teardown_idle(GpuTeardownAudit {
                temp_c_tenths: 420,
                pcie_state: PcieLinkPowerState::L0Active,
                gpu_pstate: 0,
                compute_boost_active: false,
                measured_idle_mw: 11_300,
            }),
            Err(GpuTeardownError::PcieNotInL1P8)
        );
        assert_eq!(
            gpu.verify_teardown_idle(GpuTeardownAudit {
                temp_c_tenths: 420,
                pcie_state: PcieLinkPowerState::L1AspmIdle,
                gpu_pstate: VTX_GPU_P8_STATE,
                compute_boost_active: false,
                measured_idle_mw: 11_200 + VTX_GPU_IDLE_CREEP_BLOCK_MW + 100,
            }),
            Err(GpuTeardownError::PostUnloadIdleCreepBlocked)
        );
        assert_eq!(
            gpu.verify_teardown_idle(GpuTeardownAudit {
                temp_c_tenths: 420,
                pcie_state: PcieLinkPowerState::L1AspmIdle,
                gpu_pstate: VTX_GPU_P8_STATE,
                compute_boost_active: false,
                measured_idle_mw: 11_200 + VTX_MAX_GPU_IDLE_DELTA_MW + 100,
            }),
            Err(GpuTeardownError::IdleDeltaBudgetExceeded)
        );
        rejected += 5;
    }

    // 4. Every-byte 160 B CRNVTX34 receipt tamper + 32 B key tamper (194 probes)
    let mut sealer = CrnVtx34ReceiptSealer::new(key).unwrap();
    let telem = sample_telemetry();
    let mut rcpt = [0u8; CRNVTX34_RECEIPT_BYTES];
    sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
    assert_eq!(
        verify_crnvtx34_receipt_noalloc(&key, &rcpt[..159]),
        Err(Receipt34Error::BufferTooSmall)
    );
    assert_eq!(
        verify_crnvtx34_receipt_noalloc(&[0u8; 32], &rcpt),
        Err(Receipt34Error::InvalidParams)
    );
    rejected += 2;
    for b in 0..CRNVTX34_RECEIPT_BYTES {
        let mut bad = rcpt;
        bad[b] ^= 0x80;
        assert!(sealer.verify_receipt_noalloc(&bad).is_err());
        rejected += 1;
    }
    for k in 0..32 {
        let mut bad_key = key;
        bad_key[k] ^= 0x01;
        assert_eq!(
            verify_crnvtx34_receipt_noalloc(&bad_key, &rcpt),
            Err(Receipt34Error::CryptoAuthFailed)
        );
        rejected += 1;
    }

    // 5. Fail-closed single-field summary mutation matrix (38 mutations)
    let base = valid_summary();
    assert!(base.verify());
    let mutators: [fn(&mut VtxDirectBlkEjectGlxGpuIdleSummary); 38] = [
        |s| s.arena_bytes_mid = 4096,
        |s| s.all_4_simultaneous = false,
        |s| s.ovmf_glx_host_apic = s.blk_eject_host_apic,
        |s| s.gpuidle_host_apic = s.linux_interactive_host_apic,
        |s| s.interactive_vpid = 0,
        |s| s.ovmf_vpid = s.interactive_vpid,
        |s| s.interactive_ok = false,
        |s| s.ovmf_ok = false,
        |s| s.ovmf_pid = 4002,
        |s| s.interactive_p99_us = 0,
        |s| s.interactive_p99_us = 8_333,
        |s| s.interactive_budget_violations = 1,
        |s| s.direct_blk_reads_ok = 99,
        |s| s.total_core0_wait_saved_us = 0,
        |s| s.core0_wakeups_accepted = 1,
        |s| s.core0_wakeup_violations_rejected = 79,
        |s| s.abrupt_ejects_handled_ok = 49,
        |s| s.revoked_inflight_grants = 49,
        |s| s.max_eject_desktop_stall_us = VTX_MAX_EJECT_DESKTOP_STALL_US + 1,
        |s| s.desktop_hangs_rejected = 79,
        |s| s.leaked_inflight_blk_reqs = 1,
        |s| s.trimmed_2d_starts_ok = 99,
        |s| s.multisample_3d_contexts_ok = 59,
        |s| s.total_2d_shader_paged_kib = 512,
        |s| s.broken_multisample_contexts = 1,
        |s| s.shader_bloat_rejects = 79,
        |s| s.broken_multisample_rejects = 79,
        |s| s.gpu_teardowns_ok = 99,
        |s| s.max_gpu_idle_delta_mw = VTX_MAX_GPU_IDLE_DELTA_MW + 1,
        |s| s.stray_lease_rejects = 59,
        |s| s.lingering_boost_rejects = 59,
        |s| s.non_l1_p8_rejects = 59,
        |s| s.idle_creep_rejects = 99,
        |s| s.leaked_vram_leases = 1,
        |s| s.total_invalid_probes_rejected = 999,
        |s| s.prefix_json_preserved_ok = false,
        |s| s.crnvtx34_receipt_ok = false,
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
fn bench_vtx_direct_blk_eject_glx_gpuidle_gate_abab_throughput() {
    assert_counting_alloc_live();
    const ITERS: usize = 15_000;
    let key = sample_key();
    let telem = sample_telemetry();
    let sum = valid_summary();

    let run_zero_alloc = || -> (u128, usize, u64) {
        let blk = VtxDirectBlkBypassAndEjectUiGate::new();
        let mut glx = VtxGlxDiscoveryTrimAnd3dCapGate::new();
        let mut gpu = VtxGpuTeardownAndIdlePowerGate::new(11_200, 420, 30).unwrap();
        let mut sealer = CrnVtx34ReceiptSealer::new(key).unwrap();
        let mut rcpt = [0u8; CRNVTX34_RECEIPT_BYTES];
        let mut bbuf = [0u8; 256];
        let mut jbuf = [0u8; 2560];
        let mut checksum = 0x3434_1234_5678_9ABCu64;

        let t0 = Instant::now();
        let (allocs, _, _, ()) = measure_allocs(|| {
            for i in 1..=ITERS as u64 {
                let bn = blk.append_status_json_into(&mut bbuf, 0).unwrap();
                glx.audit_glx_client_start(GlxStartAudit {
                    client_id: i as u32,
                    profile: GlxClientProfile::TwoDCachedConfig,
                    shader_llvm_paged_kib: 0,
                    requested_samples: 0,
                    granted_samples: 0,
                    fbconfig_multisample_ok: true,
                })
                .unwrap();
                let delta = gpu
                    .verify_teardown_idle(GpuTeardownAudit {
                        temp_c_tenths: 425,
                        pcie_state: PcieLinkPowerState::L1AspmIdle,
                        gpu_pstate: VTX_GPU_P8_STATE,
                        compute_boost_active: false,
                        measured_idle_mw: 11_500,
                    })
                    .unwrap();
                sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
                let info = sealer.verify_receipt_noalloc(&rcpt).unwrap();
                let jn = sum.write_json_into(&mut jbuf).unwrap();
                checksum = checksum.rotate_left(7)
                    ^ (bn as u64)
                    ^ u64::from(delta)
                    ^ u64::from(info.gpu_teardowns_ok)
                    ^ (jn as u64);
            }
        });
        black_box(checksum);
        (t0.elapsed().as_nanos(), allocs, checksum)
    };

    let run_naive_alloc = || -> (u128, usize, u64) {
        let blk = VtxDirectBlkBypassAndEjectUiGate::new();
        let mut glx = VtxGlxDiscoveryTrimAnd3dCapGate::new();
        let mut gpu = VtxGpuTeardownAndIdlePowerGate::new(11_200, 420, 30).unwrap();
        let mut sealer = CrnVtx34ReceiptSealer::new(key).unwrap();
        let mut checksum = 0x3434_1234_5678_9ABCu64;

        let t0 = Instant::now();
        let (allocs, _, _, ()) = measure_allocs(|| {
            for i in 1..=ITERS as u64 {
                let mut bbuf = vec![0u8; 256];
                let bn = blk.append_status_json_into(&mut bbuf, 0).unwrap();
                glx.audit_glx_client_start(GlxStartAudit {
                    client_id: i as u32,
                    profile: GlxClientProfile::TwoDCachedConfig,
                    shader_llvm_paged_kib: 0,
                    requested_samples: 0,
                    granted_samples: 0,
                    fbconfig_multisample_ok: true,
                })
                .unwrap();
                let delta = gpu
                    .verify_teardown_idle(GpuTeardownAudit {
                        temp_c_tenths: 425,
                        pcie_state: PcieLinkPowerState::L1AspmIdle,
                        gpu_pstate: VTX_GPU_P8_STATE,
                        compute_boost_active: false,
                        measured_idle_mw: 11_500,
                    })
                    .unwrap();
                let mut rcpt = [0u8; CRNVTX34_RECEIPT_BYTES];
                sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
                let rcpt_vec = rcpt.to_vec();
                let info = verify_crnvtx34_receipt_noalloc(&key, &rcpt_vec).unwrap();
                let mut jbuf = vec![0u8; 2560];
                let jn = sum.write_json_into(&mut jbuf).unwrap();
                let json_owned = String::from_utf8(jbuf[..jn].to_vec()).unwrap();
                checksum = checksum.rotate_left(7)
                    ^ (bn as u64)
                    ^ u64::from(delta)
                    ^ u64::from(info.gpu_teardowns_ok)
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
        "Phase 34 ABAB ({ITERS} cycles x 6 ops [BlkEjectJSON+GlxAudit+GpuIdle+CRNVTX34 AEAD+SummaryJSON], checksum=0x{a1_ck:016x}): zero-alloc A=({a1_ns}ns/{a2_ns}ns, {a_avg:.1}ns/cycle, allocs={a1_al}/{a2_al}) vs naive-alloc B=({b1_ns}ns/{b2_ns}ns, {b_avg:.1}ns/cycle, allocs={b1_al}/{b2_al}), speedup={speedup:.2}x"
    );
    assert!(
        speedup > 1.05,
        "expected zero-alloc speedup > 1.05x, got {speedup:.2}x"
    );
}
