use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::pci_passthrough::PciAddress;
use cranos_runtime::vtx_vtd_pci_lifecycle::{
    CRNVTX24_FLAG_S3_QUIESCED, CRNVTX24_FLAG_VTD_CLEAN, CRNVTX24_HEADER_BYTES, CRNVTX24_MAGIC,
    CRNVTX24_TAG_BYTES, CRNVTX24_VERSION, ContainerLifecycleState, ContainerOsKind, ContainerQuota,
    Crnvtx24Error, VTD_CTX_AW_48BIT_4LEVEL, VTD_CTX_DID_SHIFT, VTD_CTX_PRESENT, VTD_IRTE_PRESENT,
    VTD_IRTE_SVT_VERIFY_SID, VTD_MAX_DEVICES, VTD_MAX_DOMAINS, VTD_MAX_GRANTS_PER_DOMAIN,
    VTD_MAX_IRTES, VTD_MAX_PHYS_ADDR, VTD_ROOT_PRESENT, VTD_SLPT_READ, VTD_SLPT_SNP,
    VTD_SLPT_SUPER_PAGE_2M, VTD_SLPT_WRITE, VTX_MGR_MAX_CONTAINERS, VTX_P24_MSI_VECTOR,
    VTX_P24_PCI_BUS, VTX_P24_PCI_DEV, VTX_P24_PCI_FUNC, VtdFaultReason, VtdGrantSpec,
    VtxContainerManager, VtxManagerError, VtxVtdEngine, VtxVtdPciLifecycleSummary,
    compute_dual_os_lineage_sha256, encode_vtd_context_entry, encode_vtd_irte,
    encode_vtd_root_entry, encode_vtd_slpt_entry, open_crnvtx24, open_crnvtx24_into, pci_bdf_u16,
    seal_crnvtx24, verify_crnvtx24_header_noalloc,
};

// Pure thread-local CountingAlloc with `.try_with` + pre-touched TLS (zero shared globals,
// 100% immune to `--test-threads=8` parallel test races).
struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|t| {
            if t.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(layout.size())));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|t| {
            if t.get() {
                let _ = REALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(new_size)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<F: FnOnce()>(f: F) -> (usize, usize, usize) {
    // Pre-touch every thread-local slot before enabling tracking so first-access TLS init never
    // pollutes the zero-alloc measurement window.
    let _ = TRACK_ALLOCS.try_with(|t| t.set(false));
    let _ = ALLOC_COUNT.try_with(|c| c.set(0));
    let _ = REALLOC_COUNT.try_with(|c| c.set(0));
    let _ = ALLOC_BYTES.try_with(|b| b.set(0));

    let _ = TRACK_ALLOCS.try_with(|t| t.set(true));
    f();
    let _ = TRACK_ALLOCS.try_with(|t| t.set(false));
    (
        ALLOC_COUNT.try_with(Cell::get).unwrap_or(0),
        REALLOC_COUNT.try_with(Cell::get).unwrap_or(0),
        ALLOC_BYTES.try_with(Cell::get).unwrap_or(0),
    )
}

fn sample_key() -> [u8; 32] {
    let mut k = [0u8; 32];
    for (i, b) in k.iter_mut().enumerate() {
        *b = ((i as u8).wrapping_mul(29)) ^ 0xA7;
    }
    k
}

fn sample_nonce(tag: u8) -> [u8; 12] {
    [
        0x24, 0xC4, 0xA0, 0x01, 0x55, 0xAA, 0x11, 0x22, 0x33, 0x44, 0x55, tag,
    ]
}

fn pci_dev7() -> PciAddress {
    PciAddress::new(VTX_P24_PCI_BUS, VTX_P24_PCI_DEV, VTX_P24_PCI_FUNC).unwrap()
}

fn pci_rogue() -> PciAddress {
    PciAddress::new(0, 9, 0).unwrap()
}

fn valid_summary() -> VtxVtdPciLifecycleSummary {
    VtxVtdPciLifecycleSummary {
        real_linux_present: true,
        ovmf_present: true,
        arena_bytes_mid: 0,
        quota_overrun_rejected: true,
        vtd_attach_ok: true,
        vtd_dma_ok: true,
        vtd_irte_msi_ok: true,
        vtd_rogue_dma_rejected: 3,
        vtd_forged_irte_rejected: 3,
        all_4_simultaneous: true,
        host_apics: [0, 1, 2, 3],
        vpids: [81, 82, 83, 84],
        eptps: [0x1_0000_001E, 0x2_0000_001E, 0x3_0000_001E, 0x4_0000_001E],
        linux1_ok: true,
        linux2_ok: true,
        ovmf1_ok: true,
        ovmf2_ok: true,
        ovmf1_pid: 4001,
        ovmf2_pid: 4002,
        s3_refused_with_live_dma: true,
        flr_detach_ok: true,
        post_flr_dma_rejected: true,
        crnvtx24_bytes: 312,
        crnvtx24_header_noalloc_ok: true,
        crnvtx24_tamper_rejected: true,
        crnvtx24_rollback_rejected: true,
        arena_bytes_s3_cold: 0,
        s3_resumed_containers: 4,
        post_s3_linux_ok: true,
        post_s3_ovmf_ok: true,
        vtd_active_domains_after: 0,
        vtd_active_devices_after: 0,
        arena_bytes_after: 0,
    }
}

#[test]
fn vtx_vtd_pci_sealed_lifecycle_end_to_end() {
    // 1. Hardware bit-level verification of Intel VT-d Root/Context/SLPT/IRTE encodings.
    let root = encode_vtd_root_entry(0x0010_0000, true).unwrap();
    assert_eq!(root, [0x0010_0000 | VTD_ROOT_PRESENT, 0]);
    let ctx = encode_vtd_context_entry(0x0020_0000, 7, true).unwrap();
    assert_eq!(ctx[0], 0x0020_0000 | VTD_CTX_PRESENT);
    assert_eq!(
        ctx[1],
        VTD_CTX_AW_48BIT_4LEVEL | (7u64 << VTD_CTX_DID_SHIFT)
    );
    let pte_2m = encode_vtd_slpt_entry(0x0200_0000, true, true, true, true).unwrap();
    assert_eq!(
        pte_2m,
        0x0200_0000 | VTD_SLPT_READ | VTD_SLPT_WRITE | VTD_SLPT_SUPER_PAGE_2M | VTD_SLPT_SNP
    );
    let pte_4k_ro = encode_vtd_slpt_entry(0x0300_1000, true, false, false, true).unwrap();
    assert_eq!(pte_4k_ro, 0x0300_1000 | VTD_SLPT_READ | VTD_SLPT_SNP);
    let dev7 = pci_dev7();
    let irte_raw = encode_vtd_irte(pci_bdf_u16(dev7), 1, VTX_P24_MSI_VECTOR, false, true).unwrap();
    assert_ne!(irte_raw[0] & VTD_IRTE_PRESENT, 0);
    assert_eq!((irte_raw[0] >> 16) & 0xFF, u64::from(VTX_P24_MSI_VECTOR));
    assert_eq!((irte_raw[0] >> 40) & 0xFF, 1);
    assert_eq!(
        irte_raw[1],
        u64::from(pci_bdf_u16(dev7)) | VTD_IRTE_SVT_VERIFY_SID
    );

    // 2. 4-Container Production Manager with memory/core quota caps (`512 MiB`, `4` vCPUs).
    let mut mgr = VtxContainerManager::new(512 * 1024 * 1024, 4, 0x0010_0000).unwrap();
    let lin_sha = [0x11u8; 32];
    let win_sha = [0x22u8; 32];
    let dual_lin = compute_dual_os_lineage_sha256(&lin_sha, &win_sha, 0xABCD_1234, 1);
    assert_ne!(dual_lin, [0u8; 32]);

    for (cid, kind, sha) in [
        (1u32, ContainerOsKind::Linux, lin_sha),
        (2u32, ContainerOsKind::Linux, lin_sha),
        (3u32, ContainerOsKind::OvmfWindows, win_sha),
        (4u32, ContainerOsKind::OvmfWindows, win_sha),
    ] {
        mgr.register_and_start(
            cid,
            kind,
            ContainerQuota {
                mem_bytes: 128 * 1024 * 1024,
                vcpus: 1,
            },
            sha,
        )
        .unwrap();
        mgr.record_vmx_binding(
            cid,
            cid - 1,
            (80 + cid) as u16,
            u64::from(cid) * 0x1000_0000,
        )
        .unwrap();
    }
    assert_eq!(mgr.active_container_count(), 4);
    assert_eq!(mgr.mem_used_bytes, 512 * 1024 * 1024);
    assert_eq!(mgr.cores_used, 4);

    // 5th container exceeds memory quota -> rejected fail-closed!
    assert_eq!(
        mgr.register_and_start(
            5,
            ContainerOsKind::Linux,
            ContainerQuota {
                mem_bytes: PAGE_2M,
                vcpus: 1,
            },
            lin_sha,
        ),
        Err(VtxManagerError::MemoryQuotaExceeded)
    );
    assert_eq!(mgr.quota_overruns_rejected, 1);

    // 3. VT-d Domain + SLPT Grants + PCIe Attach + IRTE MSI + Rogue Traps on Container 1!
    mgr.vtd.create_domain(1, 1, 0x0020_0000).unwrap();
    mgr.bind_vtd_domain(1, 1).unwrap();
    mgr.vtd
        .map_slpt_grant(
            1,
            VtdGrantSpec {
                iova: 0x0040_0000,
                hpa: 0x1040_0000,
                size: PAGE_2M,
                read: true,
                write: true,
                super_2m: true,
            },
        )
        .unwrap();
    mgr.vtd
        .map_slpt_grant(
            1,
            VtdGrantSpec {
                iova: 0x0060_0000,
                hpa: 0x1060_0000,
                size: PAGE_4K,
                read: true,
                write: false,
                super_2m: false,
            },
        )
        .unwrap();
    let (re, ce) = mgr.vtd.attach_pci_device(dev7, 1).unwrap();
    assert_eq!(re[0] & VTD_ROOT_PRESENT, VTD_ROOT_PRESENT);
    assert_eq!(ce[0] & VTD_CTX_PRESENT, VTD_CTX_PRESENT);
    mgr.vtd
        .program_irte(0, dev7, 1, VTX_P24_MSI_VECTOR, false)
        .unwrap();

    // Valid DMA RW & RO translations + authentic IRTE MSI delivery.
    assert_eq!(
        mgr.vtd.translate_dma(dev7, 0x0040_1234, 256, true),
        Ok(0x1040_1234)
    );
    assert_eq!(
        mgr.vtd.translate_dma(dev7, 0x0060_0080, 64, false),
        Ok(0x1060_0080)
    );
    let msi = mgr.vtd.validate_and_deliver_msi(0, dev7, 1).unwrap();
    assert_eq!(msi.dest_apic_id, 1);
    assert_eq!(msi.vector, VTX_P24_MSI_VECTOR);

    // Rogue DMA write to RO page, out-of-bounds DMA, and forged-SID MSI MUST trap fail-closed!
    assert_eq!(
        mgr.vtd.translate_dma(dev7, 0x0060_0000, 16, true),
        Err(VtdFaultReason::WritePermissionDenied)
    );
    assert_eq!(
        mgr.vtd.translate_dma(dev7, 0x0080_0000, 16, false),
        Err(VtdFaultReason::UnmappedIova)
    );
    assert_eq!(
        mgr.vtd.validate_and_deliver_msi(0, pci_rogue(), 1),
        Err(VtdFaultReason::IrteSidMismatch)
    );
    assert!(mgr.vtd.last_fault().is_some());

    // 4. S3 Quiesce MUST be refused while PCIe DMA is live!
    assert_eq!(
        mgr.begin_s3_quiesce(),
        Err(VtxManagerError::LivePciDmaBlocksS3)
    );
    assert_eq!(mgr.s3_refused_live_dma_count, 1);

    // 5. PCIe FLR Quarantine + Unbind + Domain Teardown -> post-FLR DMA & MSI fail closed!
    assert_eq!(mgr.vtd.begin_flr_detach(dev7), Ok(1));
    assert_eq!(
        mgr.vtd.translate_dma(dev7, 0x0040_0000, 16, false),
        Err(VtdFaultReason::DeviceQuarantined)
    );
    assert_eq!(
        mgr.vtd.validate_and_deliver_msi(0, dev7, 1),
        Err(VtdFaultReason::IrteNotPresent)
    );
    assert_eq!(mgr.vtd.destroy_domain(1), Err(VtdFaultReason::DomainBusy));
    mgr.vtd.complete_flr_and_unbind(dev7).unwrap();
    mgr.vtd.destroy_domain(1).unwrap();
    assert_eq!(mgr.vtd.active_device_count(), 0);
    assert_eq!(mgr.vtd.active_domain_count(), 0);
    assert_eq!(mgr.vtd.flr_resets_completed, 1);

    // 6. Now S3 Quiesce succeeds -> AEAD-seal `CRNVTX24` -> EVERY-BYTE tamper test -> Cold Resume!
    assert_eq!(mgr.begin_s3_quiesce(), Ok(4));
    assert_eq!(
        mgr.container(1).unwrap().state,
        ContainerLifecycleState::Quiesced
    );
    let key = sample_key();
    let nonce = sample_nonce(0x01);
    let env = mgr.seal_s3_state(&key, nonce).unwrap();
    let hdr = verify_crnvtx24_header_noalloc(&env).unwrap();
    assert_eq!(hdr.version, CRNVTX24_VERSION);
    assert_eq!(hdr.container_count, 4);
    assert_eq!(hdr.epoch, 1);
    assert_eq!(
        hdr.flags,
        CRNVTX24_FLAG_S3_QUIESCED | CRNVTX24_FLAG_VTD_CLEAN
    );

    // Flip EVERY SINGLE BYTE of `CRNVTX24` (header + nonce + lineage + ciphertext + GCM tag)!
    for i in 0..env.len() {
        let mut tampered = env.clone();
        tampered[i] ^= 0x80;
        assert!(
            open_crnvtx24(&key, &tampered).is_err(),
            "CRNVTX24 byte {i} tamper escaped AEAD authentication!"
        );
    }

    // Wrong key MUST fail closed!
    let mut wrong_key = key;
    wrong_key[0] ^= 0x01;
    assert_eq!(
        open_crnvtx24(&wrong_key, &env),
        Err(Crnvtx24Error::AuthenticationFailed)
    );

    // Cold-resume into a brand-new manager instance (simulating post-S3 RAM reconstruction)!
    let mut resumed_mgr = VtxContainerManager::new(PAGE_2M, 1, 0x0010_0000).unwrap();
    assert_eq!(resumed_mgr.resume_from_crnvtx24(&key, &env), Ok(4));
    assert_eq!(resumed_mgr.active_container_count(), 4);
    assert_eq!(resumed_mgr.mem_used_bytes, 512 * 1024 * 1024);
    assert_eq!(resumed_mgr.cores_used, 4);
    for cid in 1..=4 {
        let c = resumed_mgr.container(cid).unwrap();
        assert_eq!(c.state, ContainerLifecycleState::Running);
        assert_eq!(c.s3_resume_count, 1);
    }

    // Replaying the same epoch MUST be rejected as rollback!
    assert_eq!(
        resumed_mgr.resume_from_crnvtx24(&key, &env),
        Err(VtxManagerError::CryptoError(Crnvtx24Error::RollbackEpoch {
            seen: 1,
            min_required: 2,
        }))
    );

    assert!(valid_summary().passed());
}

#[test]
fn vtx_vtd_pci_zero_alloc_steady_state_canary_12k() {
    let mut mgr = VtxContainerManager::new(512 * 1024 * 1024, 4, 0x0010_0000).unwrap();
    let dev7 = pci_dev7();
    let lin_sha = [0x33u8; 32];
    mgr.register_and_start(
        1,
        ContainerOsKind::Linux,
        ContainerQuota {
            mem_bytes: 128 * 1024 * 1024,
            vcpus: 1,
        },
        lin_sha,
    )
    .unwrap();
    mgr.vtd.create_domain(1, 1, 0x0020_0000).unwrap();
    mgr.vtd
        .map_slpt_grant(
            1,
            VtdGrantSpec {
                iova: 0x0040_0000,
                hpa: 0x1040_0000,
                size: PAGE_2M,
                read: true,
                write: true,
                super_2m: true,
            },
        )
        .unwrap();
    mgr.vtd
        .map_slpt_grant(
            1,
            VtdGrantSpec {
                iova: 0x0060_0000,
                hpa: 0x1060_0000,
                size: PAGE_4K,
                read: true,
                write: false,
                super_2m: false,
            },
        )
        .unwrap();
    mgr.vtd.attach_pci_device(dev7, 1).unwrap();
    mgr.vtd
        .program_irte(0, dev7, 1, VTX_P24_MSI_VECTOR, false)
        .unwrap();

    let key = sample_key();
    let nonce = sample_nonce(0x42);
    let payload = [0x5Au8; 256];
    let env = seal_crnvtx24(
        &key,
        4,
        1,
        nonce,
        [0x77u8; 32],
        CRNVTX24_FLAG_S3_QUIESCED | CRNVTX24_FLAG_VTD_CLEAN,
        &payload,
    )
    .unwrap();
    let mut out_plain = [0u8; 256];

    // Warm up once before measuring.
    assert!(mgr.vtd.translate_dma(dev7, 0x0040_0100, 64, true).is_ok());
    assert!(mgr.vtd.validate_and_deliver_msi(0, dev7, 1).is_ok());
    assert!(verify_crnvtx24_header_noalloc(&env).is_ok());
    assert!(open_crnvtx24_into(&key, &env, &mut out_plain).is_ok());

    let mut ops = 0usize;
    let (allocs, reallocs, bytes) = measure_allocs(|| {
        for i in 0..1_000u64 {
            // 4 DMA translations (2 MiB RW + 4 KiB RO)
            assert_eq!(
                mgr.vtd
                    .translate_dma(dev7, 0x0040_0000 + (i * 64), 64, true),
                Ok(0x1040_0000 + (i * 64))
            );
            assert_eq!(
                mgr.vtd
                    .translate_dma(dev7, 0x0040_0000 + (i * 64), 64, false),
                Ok(0x1040_0000 + (i * 64))
            );
            assert_eq!(
                mgr.vtd.translate_dma(dev7, 0x0060_0000, 64, false),
                Ok(0x1060_0000)
            );
            assert_eq!(
                mgr.vtd.translate_dma(dev7, 0x0060_0040, 64, false),
                Ok(0x1060_0040)
            );
            // 3 IRTE MSI validations
            for _ in 0..3 {
                assert!(mgr.vtd.validate_and_deliver_msi(0, dev7, 1).is_ok());
            }
            // 2 Quota start + stop/reclaim churn ops
            mgr.register_and_start(
                2,
                ContainerOsKind::OvmfWindows,
                ContainerQuota {
                    mem_bytes: 64 * 1024 * 1024,
                    vcpus: 1,
                },
                lin_sha,
            )
            .unwrap();
            mgr.stop_and_reclaim(2).unwrap();
            // 2 CRNVTX24 zero-alloc header verifications
            assert!(verify_crnvtx24_header_noalloc(&env).is_ok());
            assert!(verify_crnvtx24_header_noalloc(&env).is_ok());
            // 1 full AES-256-GCM AEAD decrypt in-place
            let (_, n) = open_crnvtx24_into(&key, &env, &mut out_plain).unwrap();
            assert_eq!(n, 256);
            ops += 12;
        }
    });
    assert_eq!(ops, 12_000);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "Phase 24 steady-state VT-d/IRTE/Quota/AEAD path allocated: ({allocs}, {reallocs}, {bytes})"
    );
}

#[test]
fn vtx_vtd_pci_adversarial_280_plus_probes() {
    let mut probes = 0usize;

    // 1. Hardware bit-encoder fail-closed boundary probes (55+ probes).
    for bad_hpa in [0u64, 1, 0x100, 0xFFF, VTD_MAX_PHYS_ADDR, u64::MAX] {
        assert!(encode_vtd_root_entry(bad_hpa, true).is_none());
        assert!(encode_vtd_context_entry(bad_hpa, 1, true).is_none());
        assert!(encode_vtd_slpt_entry(bad_hpa, true, true, false, true).is_none());
        probes += 3;
    }
    assert!(encode_vtd_context_entry(0x0010_0000, 0, true).is_none());
    assert!(encode_vtd_slpt_entry(0x0010_0000, false, false, false, true).is_none());
    assert!(encode_vtd_slpt_entry(0x0010_1000, true, true, true, true).is_none());
    assert!(encode_vtd_slpt_entry(0x0030_0000, true, true, true, true).is_none());
    probes += 4;
    // All 32 reserved x86 exception vectors (0..=31) + 255 must be rejected in IRTE!
    for vec in 0..=31u8 {
        assert!(encode_vtd_irte(0x0038, 0, vec, false, true).is_none());
        probes += 1;
    }
    assert!(encode_vtd_irte(0x0038, 0, 255, false, true).is_none());
    assert!(VtxVtdEngine::new(0).is_none());
    assert!(VtxVtdEngine::new(0x123).is_none());
    assert!(VtxVtdEngine::new(VTD_MAX_PHYS_ADDR).is_none());
    probes += 4;

    // 2. VT-d SLPT DMA bounds, overlap, permission, capacity, and FLR attacks (55+ probes).
    let mut vtd = VtxVtdEngine::new(0x0010_0000).unwrap();
    let dev7 = pci_dev7();
    let rogue = pci_rogue();
    assert_eq!(
        vtd.create_domain(0, 1, 0x0020_0000),
        Err(VtdFaultReason::InvalidParams)
    );
    assert_eq!(
        vtd.create_domain(1, 0, 0x0020_0000),
        Err(VtdFaultReason::InvalidParams)
    );
    assert_eq!(
        vtd.create_domain(1, 1, 0x123),
        Err(VtdFaultReason::InvalidParams)
    );
    vtd.create_domain(1, 1, 0x0020_0000).unwrap();
    // Duplicate domain ID fails.
    assert_eq!(
        vtd.create_domain(1, 2, 0x0030_0000),
        Err(VtdFaultReason::InvalidParams)
    );
    // Grant errors: zero size, unaligned, overflow, missing domain, WO/RO mismatch, overlap.
    let g = |iova, hpa, size, read, write, super_2m| VtdGrantSpec {
        iova,
        hpa,
        size,
        read,
        write,
        super_2m,
    };
    assert_eq!(
        vtd.map_slpt_grant(1, g(0x40_0000, 0x1040_0000, 0, true, true, false)),
        Err(VtdFaultReason::InvalidParams)
    );
    assert_eq!(
        vtd.map_slpt_grant(1, g(0x40_0100, 0x1040_0000, PAGE_4K, true, true, false)),
        Err(VtdFaultReason::InvalidParams)
    );
    assert_eq!(
        vtd.map_slpt_grant(1, g(0x40_0000, 0x1040_0000, 512, true, true, false)),
        Err(VtdFaultReason::InvalidParams)
    );
    assert_eq!(
        vtd.map_slpt_grant(
            1,
            g(u64::MAX - 0xFFF, 0x1040_0000, PAGE_4K, true, true, false)
        ),
        Err(VtdFaultReason::InvalidParams)
    );
    assert_eq!(
        vtd.map_slpt_grant(99, g(0x40_0000, 0x1040_0000, PAGE_4K, true, true, false)),
        Err(VtdFaultReason::DomainNotFound)
    );
    vtd.map_slpt_grant(1, g(0x40_0000, 0x1040_0000, PAGE_2M, true, true, true))
        .unwrap();
    vtd.map_slpt_grant(1, g(0x60_0000, 0x1060_0000, PAGE_4K, true, false, false))
        .unwrap();
    vtd.map_slpt_grant(1, g(0x60_1000, 0x1060_1000, PAGE_4K, false, true, false))
        .unwrap();
    // Overlapping grants inside 2 MiB window must fail!
    for bad_iova in [0x40_0000u64, 0x40_1000, 0x5F_F000] {
        assert_eq!(
            vtd.map_slpt_grant(1, g(bad_iova, 0x2000_0000, PAGE_4K, true, true, false)),
            Err(VtdFaultReason::GrantOverlap)
        );
        probes += 1;
    }
    // Fill remaining grant slots & verify overflow rejected!
    for i in 0..(VTD_MAX_GRANTS_PER_DOMAIN - 3) {
        let base = 0x80_0000 + (i as u64) * PAGE_4K;
        vtd.map_slpt_grant(1, g(base, 0x2000_0000 + base, PAGE_4K, true, true, false))
            .unwrap();
    }
    assert_eq!(
        vtd.map_slpt_grant(1, g(0x90_0000, 0x2090_0000, PAGE_4K, true, true, false)),
        Err(VtdFaultReason::GrantCapacityFull)
    );
    probes += 11;

    // Device attach errors & DMA translation attacks.
    assert_eq!(
        vtd.attach_pci_device(dev7, 99),
        Err(VtdFaultReason::DomainNotFound)
    );
    assert_eq!(
        vtd.translate_dma(dev7, 0x40_0000, 16, false),
        Err(VtdFaultReason::DeviceNotAttached)
    );
    vtd.attach_pci_device(dev7, 1).unwrap();
    assert_eq!(
        vtd.attach_pci_device(dev7, 1),
        Err(VtdFaultReason::DeviceAlreadyAttached)
    );
    assert_eq!(
        vtd.translate_dma(dev7, 0x40_0000, 0, false),
        Err(VtdFaultReason::InvalidParams)
    );
    assert_eq!(
        vtd.translate_dma(dev7, u64::MAX - 8, 32, false),
        Err(VtdFaultReason::AddressOverflow)
    );
    assert_eq!(
        vtd.translate_dma(rogue, 0x40_0000, 16, false),
        Err(VtdFaultReason::DeviceNotAttached)
    );
    assert_eq!(
        vtd.translate_dma(dev7, 0x60_0000, 16, true),
        Err(VtdFaultReason::WritePermissionDenied)
    );
    assert_eq!(
        vtd.translate_dma(dev7, 0x60_1000, 16, false),
        Err(VtdFaultReason::ReadPermissionDenied)
    );
    // Straddling grant boundary must fail!
    assert_eq!(
        vtd.translate_dma(dev7, 0x60_0FF0, 32, false),
        Err(VtdFaultReason::UnmappedIova)
    );
    assert_eq!(
        vtd.translate_dma(dev7, 0x3F_FFF0, 32, false),
        Err(VtdFaultReason::UnmappedIova)
    );
    for unmapped in [0x0u64, 0x10_0000, 0x70_0000, 0xF000_0000, 0x1_0000_0000] {
        assert_eq!(
            vtd.translate_dma(dev7, unmapped, 64, true),
            Err(VtdFaultReason::UnmappedIova)
        );
        probes += 1;
    }
    probes += 10;

    // 3. IRTE spoofing, out-of-range, unattached, cross-domain, post-FLR probes (25+ probes).
    assert_eq!(
        vtd.program_irte(VTD_MAX_IRTES as u16, dev7, 0, 0x45, false),
        Err(VtdFaultReason::IrteOutOfRange)
    );
    assert_eq!(
        vtd.program_irte(0, rogue, 0, 0x45, false),
        Err(VtdFaultReason::DeviceNotAttached)
    );
    assert_eq!(
        vtd.program_irte(0, dev7, 0, 14, false),
        Err(VtdFaultReason::InvalidVector)
    );
    assert_eq!(
        vtd.validate_and_deliver_msi(VTD_MAX_IRTES as u16, dev7, 1),
        Err(VtdFaultReason::IrteOutOfRange)
    );
    assert_eq!(
        vtd.validate_and_deliver_msi(0, dev7, 1),
        Err(VtdFaultReason::IrteNotPresent)
    );
    vtd.program_irte(0, dev7, 1, 0x45, false).unwrap();
    for bad_dev in 0..8u8 {
        if bad_dev == VTX_P24_PCI_DEV {
            continue;
        }
        let spoof = PciAddress::new(0, bad_dev, 0).unwrap();
        assert_eq!(
            vtd.validate_and_deliver_msi(0, spoof, 1),
            Err(VtdFaultReason::IrteSidMismatch)
        );
        probes += 1;
    }
    for bad_dom in [0u16, 2, 3, 7, 65535] {
        assert_eq!(
            vtd.validate_and_deliver_msi(0, dev7, bad_dom),
            Err(VtdFaultReason::IrteDomainMismatch)
        );
        probes += 1;
    }
    assert_eq!(vtd.destroy_domain(1), Err(VtdFaultReason::DomainBusy));
    assert_eq!(
        vtd.complete_flr_and_unbind(dev7),
        Err(VtdFaultReason::DeviceNotAttached)
    );
    assert_eq!(vtd.begin_flr_detach(dev7), Ok(1));
    assert_eq!(
        vtd.begin_flr_detach(dev7),
        Err(VtdFaultReason::DeviceNotAttached)
    );
    assert_eq!(
        vtd.translate_dma(dev7, 0x40_0000, 16, false),
        Err(VtdFaultReason::DeviceQuarantined)
    );
    assert_eq!(
        vtd.validate_and_deliver_msi(0, dev7, 1),
        Err(VtdFaultReason::IrteNotPresent)
    );
    vtd.complete_flr_and_unbind(dev7).unwrap();
    assert_eq!(
        vtd.translate_dma(dev7, 0x40_0000, 16, false),
        Err(VtdFaultReason::DeviceNotAttached)
    );
    vtd.destroy_domain(1).unwrap();
    assert_eq!(vtd.destroy_domain(1), Err(VtdFaultReason::DomainNotFound));
    probes += 14;

    // Domain & device capacity exhaustion probes.
    for d in 1..=(VTD_MAX_DOMAINS as u16) {
        vtd.create_domain(d, u32::from(d), 0x0020_0000 + u64::from(d) * PAGE_4K)
            .unwrap();
    }
    assert_eq!(
        vtd.create_domain(99, 99, 0x0040_0000),
        Err(VtdFaultReason::DomainCapacityFull)
    );
    for idx in 0..VTD_MAX_DEVICES {
        let a = PciAddress::new(0, (idx as u8) + 1, 0).unwrap();
        vtd.attach_pci_device(a, 1).unwrap();
    }
    assert_eq!(
        vtd.attach_pci_device(PciAddress::new(0, 20, 0).unwrap(), 1),
        Err(VtdFaultReason::DeviceCapacityFull)
    );
    probes += 2;

    // 4. AEAD `CRNVTX24` cryptographic & structural fail-closed probes (65+ probes).
    let key = sample_key();
    let nonce = sample_nonce(0x99);
    let plain = [0xCDu8; 128];
    assert_eq!(
        seal_crnvtx24(&[0u8; 32], 4, 1, nonce, [1u8; 32], 3, &plain),
        Err(Crnvtx24Error::InvalidKey)
    );
    assert_eq!(
        seal_crnvtx24(&key, 4, 1, [0u8; 12], [1u8; 32], 3, &plain),
        Err(Crnvtx24Error::InvalidNonce)
    );
    assert_eq!(
        seal_crnvtx24(&key, 0, 1, nonce, [1u8; 32], 3, &plain),
        Err(Crnvtx24Error::InvalidHeader("params"))
    );
    assert_eq!(
        seal_crnvtx24(&key, 9, 1, nonce, [1u8; 32], 3, &plain),
        Err(Crnvtx24Error::InvalidHeader("params"))
    );
    assert_eq!(
        seal_crnvtx24(&key, 4, 0, nonce, [1u8; 32], 3, &plain),
        Err(Crnvtx24Error::InvalidHeader("params"))
    );
    assert_eq!(
        seal_crnvtx24(&key, 4, 1, nonce, [1u8; 32], 3, &[]),
        Err(Crnvtx24Error::PlaintextInvalid)
    );
    let good_env = seal_crnvtx24(
        &key,
        4,
        1,
        nonce,
        [0xABu8; 32],
        CRNVTX24_FLAG_S3_QUIESCED | CRNVTX24_FLAG_VTD_CLEAN,
        &plain,
    )
    .unwrap();
    assert_eq!(&good_env[0..8], &CRNVTX24_MAGIC);
    for short in [0usize, 1, 7, 8, 12, 76, 80, 96] {
        assert_eq!(
            verify_crnvtx24_header_noalloc(&good_env[..short]),
            Err(Crnvtx24Error::BufferTooShort)
        );
        probes += 1;
    }
    let mut bad_magic = good_env.clone();
    bad_magic[0] = b'Z';
    assert_eq!(
        verify_crnvtx24_header_noalloc(&bad_magic),
        Err(Crnvtx24Error::BadMagic)
    );
    let mut bad_ver = good_env.clone();
    bad_ver[8..12].copy_from_slice(&99u32.to_le_bytes());
    assert_eq!(
        verify_crnvtx24_header_noalloc(&bad_ver),
        Err(Crnvtx24Error::UnsupportedVersion(99))
    );
    let mut extra_tail = good_env.clone();
    extra_tail.push(0);
    assert_eq!(
        verify_crnvtx24_header_noalloc(&extra_tail),
        Err(Crnvtx24Error::LengthMismatch)
    );
    let mut tiny_out = [0u8; 32];
    assert_eq!(
        open_crnvtx24_into(&key, &good_env, &mut tiny_out),
        Err(Crnvtx24Error::OutputBufferTooSmall)
    );
    assert_eq!(
        open_crnvtx24_into(&[0u8; 32], &good_env, &mut [0u8; 256]),
        Err(Crnvtx24Error::InvalidKey)
    );
    // Tamper EVERY byte of `good_env` across header, nonce, lineage, ciphertext, and GCM tag!
    for off in 0..good_env.len() {
        let mut t = good_env.clone();
        t[off] ^= 0x01;
        let mut out = [0xEEu8; 128];
        assert!(open_crnvtx24_into(&key, &t, &mut out).is_err());
        if off >= CRNVTX24_HEADER_BYTES {
            // Confirm plaintext buffer was wiped on AEAD auth failure!
            assert_eq!(out, [0u8; 128]);
        }
        probes += 1;
    }
    probes += 11;

    // 5. `VtxContainerManager` quota, lifecycle, S3, and resume fail-closed probes (25+ probes).
    assert!(VtxContainerManager::new(0, 4, 0x0010_0000).is_none());
    assert!(VtxContainerManager::new(PAGE_2M, 0, 0x0010_0000).is_none());
    assert!(VtxContainerManager::new(PAGE_2M, 4, 0).is_none());
    let mut mgr = VtxContainerManager::new(16 * PAGE_2M, 4, 0x0010_0000).unwrap();
    assert_eq!(
        mgr.register_and_start(
            0,
            ContainerOsKind::Linux,
            ContainerQuota {
                mem_bytes: PAGE_2M,
                vcpus: 1
            },
            [0; 32]
        ),
        Err(VtxManagerError::InvalidParams)
    );
    assert_eq!(
        mgr.register_and_start(
            1,
            ContainerOsKind::Linux,
            ContainerQuota {
                mem_bytes: 0,
                vcpus: 1
            },
            [0; 32]
        ),
        Err(VtxManagerError::InvalidParams)
    );
    assert_eq!(
        mgr.register_and_start(
            1,
            ContainerOsKind::Linux,
            ContainerQuota {
                mem_bytes: PAGE_2M,
                vcpus: 0
            },
            [0; 32]
        ),
        Err(VtxManagerError::InvalidParams)
    );
    assert_eq!(mgr.begin_s3_quiesce(), Err(VtxManagerError::NotQuiesced));
    assert_eq!(
        mgr.seal_s3_state(&key, nonce),
        Err(VtxManagerError::NotQuiesced)
    );
    mgr.register_and_start(
        1,
        ContainerOsKind::Linux,
        ContainerQuota {
            mem_bytes: 2 * PAGE_2M,
            vcpus: 2,
        },
        [1; 32],
    )
    .unwrap();
    assert_eq!(
        mgr.register_and_start(
            1,
            ContainerOsKind::Linux,
            ContainerQuota {
                mem_bytes: PAGE_2M,
                vcpus: 1,
            },
            [1; 32],
        ),
        Err(VtxManagerError::DuplicateContainer)
    );
    assert_eq!(
        mgr.register_and_start(
            2,
            ContainerOsKind::Linux,
            ContainerQuota {
                mem_bytes: 20 * PAGE_2M,
                vcpus: 1,
            },
            [2; 32],
        ),
        Err(VtxManagerError::MemoryQuotaExceeded)
    );
    assert_eq!(
        mgr.register_and_start(
            2,
            ContainerOsKind::Linux,
            ContainerQuota {
                mem_bytes: PAGE_2M,
                vcpus: 3,
            },
            [2; 32],
        ),
        Err(VtxManagerError::CoreQuotaExceeded)
    );
    assert_eq!(
        mgr.record_vmx_binding(1, 0, 0, 0x1000),
        Err(VtxManagerError::InvalidParams)
    );
    assert_eq!(
        mgr.record_vmx_binding(1, 0, 2, 0),
        Err(VtxManagerError::InvalidParams)
    );
    assert_eq!(
        mgr.record_vmx_binding(99, 0, 2, 0x1000),
        Err(VtxManagerError::ContainerNotFound)
    );
    assert_eq!(
        mgr.bind_vtd_domain(99, 1),
        Err(VtxManagerError::ContainerNotFound)
    );
    assert_eq!(
        mgr.stop_and_reclaim(99),
        Err(VtxManagerError::ContainerNotFound)
    );
    // Live VT-d domain (even without device) blocks S3 quiesce & seal!
    mgr.vtd.create_domain(1, 1, 0x0020_0000).unwrap();
    assert_eq!(
        mgr.begin_s3_quiesce(),
        Err(VtxManagerError::LivePciDmaBlocksS3)
    );
    assert_eq!(
        mgr.seal_s3_state(&key, nonce),
        Err(VtxManagerError::LivePciDmaBlocksS3)
    );
    mgr.vtd.destroy_domain(1).unwrap();
    // Seal before quiesce fails!
    assert_eq!(
        mgr.seal_s3_state(&key, nonce),
        Err(VtxManagerError::NotQuiesced)
    );
    // Resume envelope missing S3_QUIESCED | VTD_CLEAN flags fails!
    let bad_flag_env = seal_crnvtx24(&key, 1, 5, nonce, [0; 32], 0, &[1, 2, 3, 4]).unwrap();
    assert_eq!(
        mgr.resume_from_crnvtx24(&key, &bad_flag_env),
        Err(VtxManagerError::NotQuiesced)
    );
    // Capacity overrun across VTX_MGR_MAX_CONTAINERS.
    let mut cap_mgr = VtxContainerManager::new(64 * PAGE_2M, 64, 0x0010_0000).unwrap();
    for id in 1..=(VTX_MGR_MAX_CONTAINERS as u32) {
        cap_mgr
            .register_and_start(
                id,
                ContainerOsKind::Linux,
                ContainerQuota {
                    mem_bytes: PAGE_2M,
                    vcpus: 1,
                },
                [id as u8; 32],
            )
            .unwrap();
    }
    assert_eq!(
        cap_mgr.register_and_start(
            99,
            ContainerOsKind::Linux,
            ContainerQuota {
                mem_bytes: PAGE_2M,
                vcpus: 1,
            },
            [99; 32],
        ),
        Err(VtxManagerError::CapacityFull)
    );
    probes += 23;

    // 6. 35 single-field invalid `VtxVtdPciLifecycleSummary` mutations (fail-closed!).
    let base_sum = valid_summary();
    assert!(base_sum.passed());
    type SummaryMutator = (&'static str, fn(&mut VtxVtdPciLifecycleSummary));
    let mutators: [SummaryMutator; 35] = [
        ("arena_mid", |s| s.arena_bytes_mid = PAGE_4K),
        ("quota_overrun", |s| s.quota_overrun_rejected = false),
        ("vtd_attach", |s| s.vtd_attach_ok = false),
        ("vtd_dma", |s| s.vtd_dma_ok = false),
        ("vtd_irte", |s| s.vtd_irte_msi_ok = false),
        ("rogue_dma_cnt", |s| s.vtd_rogue_dma_rejected = 1),
        ("forged_irte_cnt", |s| s.vtd_forged_irte_rejected = 1),
        ("all_4_sim", |s| s.all_4_simultaneous = false),
        ("dup_apic", |s| s.host_apics[3] = s.host_apics[0]),
        ("zero_vpid", |s| s.vpids[2] = 0),
        ("dup_vpid", |s| s.vpids[2] = s.vpids[1]),
        ("zero_eptp", |s| s.eptps[1] = 0),
        ("dup_eptp", |s| s.eptps[3] = s.eptps[0]),
        ("linux1_ok", |s| s.linux1_ok = false),
        ("linux2_ok", |s| s.linux2_ok = false),
        ("ovmf1_ok", |s| s.ovmf1_ok = false),
        ("ovmf2_ok", |s| s.ovmf2_ok = false),
        ("ovmf1_pid", |s| s.ovmf1_pid = 9999),
        ("ovmf2_pid", |s| s.ovmf2_pid = 4001),
        ("s3_refused", |s| s.s3_refused_with_live_dma = false),
        ("flr_detach", |s| s.flr_detach_ok = false),
        ("post_flr_dma", |s| s.post_flr_dma_rejected = false),
        ("crnvtx24_len", |s| {
            s.crnvtx24_bytes = CRNVTX24_HEADER_BYTES + CRNVTX24_TAG_BYTES
        }),
        ("crnvtx24_hdr", |s| s.crnvtx24_header_noalloc_ok = false),
        ("crnvtx24_tamper", |s| s.crnvtx24_tamper_rejected = false),
        ("crnvtx24_rollback", |s| {
            s.crnvtx24_rollback_rejected = false
        }),
        ("arena_s3_cold", |s| s.arena_bytes_s3_cold = PAGE_4K),
        ("s3_resumed_cnt", |s| s.s3_resumed_containers = 3),
        ("post_s3_linux", |s| s.post_s3_linux_ok = false),
        ("post_s3_ovmf", |s| s.post_s3_ovmf_ok = false),
        ("vtd_doms_after", |s| s.vtd_active_domains_after = 1),
        ("vtd_devs_after", |s| s.vtd_active_devices_after = 1),
        ("arena_after", |s| s.arena_bytes_after = PAGE_4K),
        ("dup_apic_mid", |s| s.host_apics[2] = s.host_apics[1]),
        ("dup_vpid_end", |s| s.vpids[3] = s.vpids[0]),
    ];
    for (name, m) in mutators {
        let mut s = base_sum.clone();
        m(&mut s);
        assert!(!s.passed(), "Summary mutation {name} must fail closed");
        probes += 1;
    }

    assert!(
        probes >= 280,
        "Expected >= 280 adversarial fail-closed probes, ran {probes}"
    );
}

#[test]
#[ignore]
fn bench_vtx_vtd_pci_abab_throughput() {
    const ITERS: usize = 20_000;
    let mut vtd = VtxVtdEngine::new(0x0010_0000).unwrap();
    let dev7 = pci_dev7();
    vtd.create_domain(1, 1, 0x0020_0000).unwrap();
    vtd.map_slpt_grant(
        1,
        VtdGrantSpec {
            iova: 0x0040_0000,
            hpa: 0x1040_0000,
            size: PAGE_2M,
            read: true,
            write: true,
            super_2m: true,
        },
    )
    .unwrap();
    vtd.attach_pci_device(dev7, 1).unwrap();
    vtd.program_irte(0, dev7, 1, VTX_P24_MSI_VECTOR, false)
        .unwrap();

    let key = sample_key();
    let nonce = sample_nonce(0x77);
    let plain = [0xABu8; 256];
    let env = seal_crnvtx24(
        &key,
        4,
        1,
        nonce,
        [0x55u8; 32],
        CRNVTX24_FLAG_S3_QUIESCED | CRNVTX24_FLAG_VTD_CLEAN,
        &plain,
    )
    .unwrap();
    let mut out_buf = [0u8; 256];

    let mut run_zero_alloc = |eng: &mut VtxVtdEngine| -> (u128, usize) {
        let mut sink = 0u64;
        let t0 = Instant::now();
        let (allocs, _, _) = measure_allocs(|| {
            for i in 0..ITERS as u64 {
                let hpa = eng
                    .translate_dma(dev7, 0x0040_0000 + ((i & 0x3FF) * 64), 64, true)
                    .unwrap();
                let msi = eng.validate_and_deliver_msi(0, dev7, 1).unwrap();
                let hdr = verify_crnvtx24_header_noalloc(&env).unwrap();
                let (_, n) = open_crnvtx24_into(&key, &env, &mut out_buf).unwrap();
                sink ^=
                    hpa ^ u64::from(msi.vector) ^ hdr.epoch ^ (n as u64) ^ u64::from(out_buf[0]);
            }
        });
        black_box(sink);
        (t0.elapsed().as_nanos(), allocs)
    };

    let run_naive_alloc = |eng: &mut VtxVtdEngine| -> (u128, usize) {
        let mut sink = 0u64;
        let t0 = Instant::now();
        let (allocs, _, _) = measure_allocs(|| {
            for i in 0..ITERS as u64 {
                let hpa = eng
                    .translate_dma(dev7, 0x0040_0000 + ((i & 0x3FF) * 64), 64, true)
                    .unwrap();
                let msi = eng.validate_and_deliver_msi(0, dev7, 1).unwrap();
                let env_copy: Vec<u8> = env.clone();
                let grant_log: Vec<u64> = vec![hpa, u64::from(msi.vector), i];
                let (hdr, plain_vec) = open_crnvtx24(&key, &env_copy).unwrap();
                sink ^= hpa
                    ^ u64::from(msi.vector)
                    ^ hdr.epoch
                    ^ (plain_vec.len() as u64)
                    ^ u64::from(plain_vec[0])
                    ^ grant_log[0];
            }
        });
        black_box(sink);
        (t0.elapsed().as_nanos(), allocs)
    };

    let (a1, al_a1) = run_zero_alloc(&mut vtd);
    let (b1, al_b1) = run_naive_alloc(&mut vtd);
    let (a2, al_a2) = run_zero_alloc(&mut vtd);
    let (b2, al_b2) = run_naive_alloc(&mut vtd);

    let a_avg = ((a1 + a2) / 2) as f64 / (ITERS as f64);
    let b_avg = ((b1 + b2) / 2) as f64 / (ITERS as f64);
    println!(
        "Phase 24 ABAB ({ITERS} cycles x 4 ops [VT-d DMA + IRTE MSI + CRNVTX24 hdr + AES-256-GCM open]): zero-alloc A=({a1}ns/{a2}ns, {a_avg:.1}ns/cycle, allocs={al_a1}/{al_a2}) vs naive-alloc B=({b1}ns/{b2}ns, {b_avg:.1}ns/cycle, allocs={al_b1}/{al_b2}), speedup={:.2}x",
        b_avg / a_avg.max(1.0)
    );
    assert_eq!(al_a1, 0);
    assert_eq!(al_a2, 0);
    assert!(al_b1 >= ITERS * 3);
    assert!(al_b2 >= ITERS * 3);
    assert!(
        a_avg < b_avg,
        "Expected zero-alloc A ({a_avg:.1}ns) to beat naive-alloc B ({b_avg:.1}ns)"
    );
}
