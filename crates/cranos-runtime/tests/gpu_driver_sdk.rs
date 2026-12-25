// Host integration tests for Track F Stage 4 Priority #6 (#173 / #2):
// capability-mediated Ring-3 GPU driver SDK adversarial isolation, 100+ consecutive fault
// recovery cycles, multi-driver isolation, rollback revisions, and manifest codec round-trip.

use cranos_runtime::gpu_driver_sdk::{
    BAR0_PMC_BOOT_0, BAR0_PTIMER_LO, BAR0_USERMODE_DOORBELL_BASE, BarWindow,
    DEFAULT_RPC_TIMEOUT_MS, FirmwareCapFlags, GPU_DRIVER_ABI_VERSION, GPU_PAGE_SIZE, GpuBarIndex,
    GpuCapabilityToken, GpuCommandEntry, GpuDoorbellId, GpuDriverHarness, GpuDriverId,
    GpuDriverLifecycle, GpuDriverManifest, GpuDriverRegistry, GpuFaultInjection, GpuFaultReason,
    GpuSdkError, GpuSmArch, MAX_FIRMWARE_RPC_PAYLOAD, RPC_OP_CLOCK_HINT, RPC_OP_PRIVILEGED_BASE,
    RPC_OP_QUERY_CAPS, SimulatedGpuDevice, run_adversarial_and_recovery_probe,
};
use sha2::{Digest, Sha256};

fn hash(tag: &str) -> [u8; 32] {
    Sha256::digest(tag.as_bytes()).into()
}

#[test]
fn adversarial_isolation_suite_1200_probes_zero_escapes_and_zero_leaks() {
    // Runs 1,200+ adversarial probes across BAR0 forbidden zones (PBUS, XVE PCI config mirror,
    // PFB MMU root, PMU/GSP/SEC2 falcons, VBIOS ROM), read-only BAR0 writes, out-of-range BAR1,
    // DMA buffer overruns, unmapped GPU VA pushbuffer submissions, forged capability tokens,
    // privileged/oversized firmware RPCs, VRAM quota overflow, foreign doorbells, and
    // revoked use-after-detach tokens.
    let summary =
        run_adversarial_and_recovery_probe(1_200, 12).expect("adversarial probe harness succeeds");

    assert!(
        summary.adversarial_probes >= 1_213,
        "expected >= 1213 probes, got {}",
        summary.adversarial_probes
    );
    assert_eq!(summary.unauthorized_succeeded, 0);
    assert_eq!(summary.unauthorized_blocked, summary.adversarial_probes);
    assert_eq!(summary.leaked_vram_bytes, 0);
    assert_eq!(summary.leaked_dma_bytes, 0);
    assert_eq!(summary.leaked_handles, 0);
    assert_eq!(summary.post_recovery_commands_completed, 12);

    // Also verify manifest validation directly rejects every forbidden BAR0 security zone,
    // overlapping BAR windows, privileged RPC opcodes, and bad ABI version fail-closed.
    let mut bad_manifest = GpuDriverManifest::default_turing("rogue_gsp", hash("rogue-1"), 1);
    bad_manifest.bar_windows.push(BarWindow {
        bar: GpuBarIndex::Bar0,
        offset: 0x0011_0000, // GSP falcon control
        len: 0x100,
        readable: true,
        writable: true,
    });
    assert!(matches!(
        bad_manifest.validate(),
        Err(GpuSdkError::ForbiddenBarWindow {
            bar: GpuBarIndex::Bar0,
            ..
        })
    ));

    let mut xve_manifest = GpuDriverManifest::default_turing("rogue_xve", hash("rogue-2"), 1);
    xve_manifest.bar_windows.push(BarWindow {
        bar: GpuBarIndex::Bar0,
        offset: 0x0008_8000, // XVE PCI config mirror
        len: 0x100,
        readable: true,
        writable: false,
    });
    assert!(matches!(
        xve_manifest.validate(),
        Err(GpuSdkError::ForbiddenBarWindow { .. })
    ));

    let mut overlap_manifest = GpuDriverManifest::default_turing("overlap_bar", hash("rogue-3"), 1);
    overlap_manifest.bar_windows.push(BarWindow {
        bar: GpuBarIndex::Bar0,
        offset: BAR0_PMC_BOOT_0 + 0x80,
        len: 0x100,
        readable: true,
        writable: false,
    });
    assert!(matches!(
        overlap_manifest.validate(),
        Err(GpuSdkError::OverlappingBarWindow {
            bar: GpuBarIndex::Bar0
        })
    ));

    let mut priv_rpc = GpuDriverManifest::default_turing("priv_rpc", hash("rogue-4"), 1);
    priv_rpc.allowed_rpc_opcodes.push(RPC_OP_PRIVILEGED_BASE);
    assert!(matches!(
        priv_rpc.validate(),
        Err(GpuSdkError::RpcOpcodeDenied(RPC_OP_PRIVILEGED_BASE))
    ));

    let mut bad_abi = GpuDriverManifest::default_turing("bad_abi", hash("rogue-5"), 1);
    bad_abi.abi_version = GPU_DRIVER_ABI_VERSION + 1;
    assert!(matches!(
        bad_abi.validate(),
        Err(GpuSdkError::InvalidManifest("abi_version", _))
    ));
}

#[test]
fn fault_recovery_suite_120_consecutive_mixed_cycles_zero_leaks() {
    let manifest = GpuDriverManifest::default_turing("nv_recovery_test", hash("rec-drv-v1"), 1);
    let mut harness = GpuDriverHarness::new(GpuDriverId(7), SimulatedGpuDevice::new_turing());
    let (mut token, mut doorbell) = harness.start(manifest, 1_000).expect("start driver");
    assert_eq!(harness.lifecycle(), GpuDriverLifecycle::Active);

    let mut now_ms = 5_000u64;
    let total_cycles = 120u32;

    for cycle in 0..total_cycles {
        now_ms += 50;
        let vram = harness
            .alloc_vram(token, GPU_PAGE_SIZE * 8, true)
            .expect("alloc vram");
        let dma = harness
            .alloc_dma(token, GPU_PAGE_SIZE * 2, true)
            .expect("alloc dma");
        let extra_db = harness.alloc_doorbell(token).expect("alloc extra doorbell");
        harness
            .dma_write(token, dma.id, 0, &[0xDE, 0xAD, 0xBE, 0xEF])
            .expect("dma write");
        let readback = harness.dma_read(token, dma.id, 0, 4).expect("dma read");
        assert_eq!(readback, vec![0xDE, 0xAD, 0xBE, 0xEF]);

        let entry = GpuCommandEntry {
            pushbuffer_gpu_va: dma.gpu_va,
            pushbuffer_len: 128,
            channel_id: 0,
            doorbell,
            flags: 0,
        };

        let reason = match cycle % 6 {
            0 => {
                let bad_va = vram.gpu_va + 0x5555_0000;
                harness.inject_fault(GpuFaultInjection::NextCommandMmuFault(bad_va));
                let res = harness.submit_command(token, entry);
                assert!(matches!(
                    res,
                    Err(GpuSdkError::DeviceFaulted(GpuFaultReason::MmuFault { .. }))
                ));
                GpuFaultReason::MmuFault { fault_va: bad_va }
            }
            1 => {
                harness.inject_fault(GpuFaultInjection::NextCommandHang);
                let fence = harness.submit_command(token, entry).expect("submit hung");
                let res = harness.complete_next_fence(token);
                assert!(matches!(
                    res,
                    Err(GpuSdkError::DeviceFaulted(
                        GpuFaultReason::PushbufferHang { .. }
                    ))
                ));
                GpuFaultReason::PushbufferHang { fence }
            }
            2 => {
                harness.inject_fault(GpuFaultInjection::NextRpcTimeout);
                let res = harness.send_firmware_rpc(token, RPC_OP_QUERY_CAPS, &[7], now_ms);
                let seq = match res {
                    Err(GpuSdkError::RpcTimeout(seq)) => seq,
                    other => panic!("expected RpcTimeout, got {other:?}"),
                };
                now_ms += DEFAULT_RPC_TIMEOUT_MS + 10;
                assert!(matches!(
                    harness.tick_watchdog(now_ms),
                    Err(GpuSdkError::DeviceFaulted(
                        GpuFaultReason::GspRpcTimeout { .. }
                    ))
                ));
                GpuFaultReason::GspRpcTimeout { seq }
            }
            3 => {
                harness.inject_fault(GpuFaultInjection::NextBarTimeout);
                assert!(matches!(
                    harness.bar_read(token, GpuBarIndex::Bar0, BAR0_PTIMER_LO, 4),
                    Err(GpuSdkError::DeviceFaulted(
                        GpuFaultReason::BarTimeout { .. }
                    ))
                ));
                GpuFaultReason::BarTimeout {
                    bar: GpuBarIndex::Bar0,
                    offset: BAR0_PTIMER_LO,
                }
            }
            4 => {
                harness.inject_fault(GpuFaultInjection::NextDmaOverrun);
                assert!(matches!(
                    harness.dma_write(token, dma.id, 0, &[1, 2, 3, 4]),
                    Err(GpuSdkError::DeviceFaulted(
                        GpuFaultReason::DmaOverrun { .. }
                    ))
                ));
                GpuFaultReason::DmaOverrun {
                    addr: dma.device_offset,
                    len: 4,
                }
            }
            _ => {
                harness.inject_fault(GpuFaultInjection::NextMalformedRpcReply);
                let res = harness.send_firmware_rpc(token, RPC_OP_CLOCK_HINT, &[2], now_ms);
                let seq = match res {
                    Err(GpuSdkError::MalformedFirmwareReply(seq)) => seq,
                    other => panic!("expected MalformedFirmwareReply, got {other:?}"),
                };
                GpuFaultReason::MalformedFirmwareReply { seq }
            }
        };

        assert_eq!(harness.lifecycle(), GpuDriverLifecycle::Faulted);
        let old_token = token;
        let report = harness
            .fault_and_recover(reason, now_ms)
            .expect("fault_and_recover succeeds");
        assert_eq!(harness.lifecycle(), GpuDriverLifecycle::Active);
        assert_eq!(report.leaked_vram_bytes, 0);
        assert_eq!(report.leaked_dma_bytes, 0);
        assert_eq!(report.leaked_handles, 0);
        assert_eq!(report.reclaimed_vram_bytes, GPU_PAGE_SIZE * 8);
        assert_eq!(report.unmapped_dma_bytes, GPU_PAGE_SIZE * 2);
        assert_ne!(report.new_token, old_token);

        // Old token and old doorbell must both fail closed.
        assert_eq!(
            harness.bar_read(old_token, GpuBarIndex::Bar0, BAR0_PMC_BOOT_0, 4),
            Err(GpuSdkError::InvalidCapabilityToken)
        );
        token = report.new_token;
        doorbell = report.new_doorbell;

        // Clean post-recovery command submission + completion proves restored operation.
        let post_dma = harness
            .alloc_dma(token, GPU_PAGE_SIZE, true)
            .expect("post-recovery alloc dma");
        assert!(matches!(
            harness.submit_command(
                token,
                GpuCommandEntry {
                    pushbuffer_gpu_va: post_dma.gpu_va,
                    pushbuffer_len: 64,
                    channel_id: 0,
                    doorbell: extra_db,
                    flags: 0,
                }
            ),
            Err(GpuSdkError::InvalidDoorbell(_))
        ));
        let fence = harness
            .submit_command(
                token,
                GpuCommandEntry {
                    pushbuffer_gpu_va: post_dma.gpu_va,
                    pushbuffer_len: 64,
                    channel_id: 0,
                    doorbell,
                    flags: 0,
                },
            )
            .expect("post-recovery submit");
        assert_eq!(
            harness
                .complete_next_fence(token)
                .expect("complete post-recovery fence"),
            Some(fence)
        );
        harness
            .bar_write(
                token,
                GpuBarIndex::Bar0,
                BAR0_USERMODE_DOORBELL_BASE,
                4,
                fence.0,
            )
            .expect("post-recovery doorbell write");
        harness
            .free_allocation(token, post_dma.id)
            .expect("free post-recovery dma");
    }

    // Exercise suspend -> resume -> detach lifecycle.
    harness.suspend(token).expect("suspend");
    assert_eq!(harness.lifecycle(), GpuDriverLifecycle::Suspended);
    assert!(matches!(
        harness.alloc_vram(token, GPU_PAGE_SIZE, true),
        Err(GpuSdkError::InvalidLifecycleState { .. })
    ));
    harness.resume(token).expect("resume");
    assert_eq!(harness.lifecycle(), GpuDriverLifecycle::Active);
    harness.detach(token).expect("detach");
    assert_eq!(harness.lifecycle(), GpuDriverLifecycle::Detached);

    let tel = harness.telemetry();
    assert_eq!(tel.successful_recoveries, u64::from(total_cycles));
    assert_eq!(tel.flr_resets, u64::from(total_cycles));
    assert_eq!(tel.iommu_tlb_flushes, u64::from(total_cycles) + 1);
    assert_eq!(tel.commands_completed, u64::from(total_cycles));
    assert_eq!(tel.current_vram_bytes, 0);
    assert_eq!(tel.current_dma_bytes, 0);
    assert_eq!(tel.active_allocations, 0);
    assert_eq!(tel.active_doorbells, 0);
    assert_eq!(tel.inflight_fences, 0);
    assert_eq!(tel.active_grants, 0);
    assert_eq!(harness.device().active_dma_buffers(), 0);
}

#[test]
fn multi_driver_isolation_rollback_revisions_and_manifest_codec_round_trip() {
    // 1. CRC32-authenticated manifest serialization round-trip + tamper detection.
    let m1 = GpuDriverManifest::default_turing("nv_turing_rev1", hash("rev1-elf"), 1);
    let bytes = m1.encode().expect("encode manifest");
    let decoded = GpuDriverManifest::decode(&bytes).expect("decode manifest");
    assert_eq!(decoded, m1);
    assert_eq!(
        decoded.manifest_digest().unwrap(),
        m1.manifest_digest().unwrap()
    );

    let mut tampered = bytes.clone();
    tampered[20] ^= 0x01;
    assert!(matches!(
        GpuDriverManifest::decode(&tampered),
        Err(GpuSdkError::CodecError(_))
    ));
    assert!(matches!(
        GpuDriverManifest::decode(&bytes[..bytes.len() - 5]),
        Err(GpuSdkError::CodecError(_))
    ));

    // 2. Multi-driver strict cross-domain token isolation.
    let mut registry = GpuDriverRegistry::new();
    let (drv_a, tok_a, db_a) = registry
        .register_and_start(SimulatedGpuDevice::new_turing(), m1.clone(), 1_000)
        .expect("register driver A");

    let mut m_b = GpuDriverManifest::default_turing("nv_ampere_rev1", hash("amp-rev1"), 1);
    m_b.pci_device_id = 0x2204;
    m_b.sm_arch = GpuSmArch::Ampere;
    let dev_b = SimulatedGpuDevice::new(0x10DE, 0x2204, GpuSmArch::Ampere, 16 << 20, 64 << 20);
    let (drv_b, tok_b, _db_b) = registry
        .register_and_start(dev_b, m_b, 1_100)
        .expect("register driver B");

    assert_eq!(registry.len(), 2);
    assert_ne!(tok_a, tok_b);

    // Driver A's token cannot access Driver B's BAR, VRAM, DMA, or RPCs (and vice versa).
    assert_eq!(
        registry
            .driver_mut(drv_b)
            .unwrap()
            .bar_read(tok_a, GpuBarIndex::Bar0, BAR0_PMC_BOOT_0, 4),
        Err(GpuSdkError::InvalidCapabilityToken)
    );
    assert_eq!(
        registry
            .driver_mut(drv_a)
            .unwrap()
            .alloc_vram(tok_b, GPU_PAGE_SIZE, true),
        Err(GpuSdkError::InvalidCapabilityToken)
    );
    assert_eq!(
        registry.driver_mut(drv_a).unwrap().send_firmware_rpc(
            tok_b,
            RPC_OP_QUERY_CAPS,
            &[0],
            1_200
        ),
        Err(GpuSdkError::InvalidCapabilityToken)
    );
    assert_eq!(
        registry.driver_mut(drv_a).unwrap().bar_read(
            GpuCapabilityToken::from_raw(0),
            GpuBarIndex::Bar0,
            BAR0_PMC_BOOT_0,
            4
        ),
        Err(GpuSdkError::InvalidCapabilityToken)
    );

    // Legitimate Driver A and B operations stay completely disjoint.
    let alloc_a = registry
        .driver_mut(drv_a)
        .unwrap()
        .alloc_dma(tok_a, GPU_PAGE_SIZE, true)
        .expect("alloc A");
    let fence_a = registry
        .driver_mut(drv_a)
        .unwrap()
        .submit_command(
            tok_a,
            GpuCommandEntry {
                pushbuffer_gpu_va: alloc_a.gpu_va,
                pushbuffer_len: 64,
                channel_id: 0,
                doorbell: db_a,
                flags: 0,
            },
        )
        .expect("submit A");
    assert_eq!(
        registry
            .driver_mut(drv_a)
            .unwrap()
            .complete_next_fence(tok_a)
            .unwrap(),
        Some(fence_a)
    );
    assert_eq!(
        registry
            .driver_mut(drv_b)
            .unwrap()
            .bar_read(tok_b, GpuBarIndex::Bar0, BAR0_PMC_BOOT_0, 4)
            .unwrap(),
        u64::from(GpuSmArch::Ampere.boot0_id())
    );

    // 3. Rollback revision enforcement: reject downgrade, allow upgrade, then atomic rollback.
    let m1_same = GpuDriverManifest::default_turing("nv_turing_rev1_dup", hash("rev1-dup"), 1);
    assert!(matches!(
        registry.upgrade_driver(drv_a, tok_a, m1_same, 2_000),
        Err(GpuSdkError::RevisionRollbackRejected {
            current: 1,
            attempted: 1
        })
    ));

    let m2 = GpuDriverManifest::default_turing("nv_turing_rev2", hash("rev2-elf"), 2);
    let (tok_a2, _db_a2) = registry
        .upgrade_driver(drv_a, tok_a, m2, 2_100)
        .expect("upgrade driver A to rev 2");
    assert_eq!(
        registry
            .driver(drv_a)
            .unwrap()
            .manifest()
            .unwrap()
            .rollback_revision,
        2
    );
    // Rev 1 token must be revoked after upgrade.
    assert_eq!(
        registry
            .driver_mut(drv_a)
            .unwrap()
            .bar_read(tok_a, GpuBarIndex::Bar0, BAR0_PMC_BOOT_0, 4),
        Err(GpuSdkError::InvalidCapabilityToken)
    );

    // Roll back atomically from rev 2 to last-known-good rev 1.
    let (tok_rb, _db_rb, rb_rev) = registry
        .rollback_driver(drv_a, tok_a2, 2_200)
        .expect("rollback driver A to rev 1");
    assert_eq!(rb_rev, 1);
    assert_eq!(
        registry
            .driver(drv_a)
            .unwrap()
            .manifest()
            .unwrap()
            .rollback_revision,
        1
    );
    // Rev 2 token is revoked, rollback token works cleanly.
    assert_eq!(
        registry
            .driver_mut(drv_a)
            .unwrap()
            .bar_read(tok_a2, GpuBarIndex::Bar0, BAR0_PMC_BOOT_0, 4),
        Err(GpuSdkError::InvalidCapabilityToken)
    );
    assert_eq!(
        registry
            .driver_mut(drv_a)
            .unwrap()
            .bar_read(tok_rb, GpuBarIndex::Bar0, BAR0_PMC_BOOT_0, 4)
            .unwrap(),
        u64::from(GpuSmArch::Turing.boot0_id())
    );

    // Extra check: FirmwareCapFlags rejects reserved bits and oversized RPC payload fails closed.
    assert!(FirmwareCapFlags::from_bits(1 << 31).is_none());
    let oversized = vec![0u8; MAX_FIRMWARE_RPC_PAYLOAD + 4];
    assert!(matches!(
        registry.driver_mut(drv_a).unwrap().send_firmware_rpc(
            tok_rb,
            RPC_OP_QUERY_CAPS,
            &oversized,
            2_300
        ),
        Err(GpuSdkError::RpcPayloadTooLarge(_))
    ));
    assert!(matches!(
        registry.driver_mut(drv_a).unwrap().submit_command(
            tok_rb,
            GpuCommandEntry {
                pushbuffer_gpu_va: 0,
                pushbuffer_len: 64,
                channel_id: 0,
                doorbell: GpuDoorbellId(42),
                flags: 0,
            }
        ),
        Err(GpuSdkError::InvalidDoorbell(_))
    ));
}
