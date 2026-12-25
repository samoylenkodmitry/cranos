use cranos_runtime::gpu_vas::{
    GPU_VA_DEFAULT_BASE, GPU_VA_DEFAULT_GUARD_GAP, GPU_VA_RESERVED_PDES, GPU_VA_RESERVED_SIZE,
    GpuAccessKind, GpuClientId, GpuMapFlags, GpuMapRequest, GpuMemAperture, GpuPageSize,
    GpuPhysSpan, GpuVasConfig, GpuVasError, GpuVasId, GpuVasManager, TURING_MMU_INVALIDATE_PDB_CMD,
    TURING_VA_LIMIT, TlbInvalidateTicket, TuringDualPde, TuringPde, TuringPte, TuringVaIndices,
    encode_instance_block_pdb, encode_tlb_invalidate_pdb,
};

const MIB: u64 = 1024 * 1024;
const KIB: u64 = 1024;

#[test]
fn turing_mmu_ver2_pte_pde_dual_pde_and_tlb_codecs_match_hardware_layout() {
    // 49-bit VA index splitting across all 5 Turing MMU VER2 levels.
    let va =
        (2u64 << 47) | (0x123u64 << 38) | (0x1ABu64 << 29) | (0x7Cu64 << 21) | (0x155u64 << 12);
    let idx = TuringVaIndices::from_va(va).expect("valid 49-bit VA");
    assert_eq!(idx.pd3, 2);
    assert_eq!(idx.pd2, 0x123);
    assert_eq!(idx.pd1, 0x1AB);
    assert_eq!(idx.pd0, 0x7C);
    assert_eq!(idx.pt_4k, 0x155);
    assert_eq!(idx.pt_64k, (0x155 >> 4) as u16);
    assert_eq!(
        TuringVaIndices::from_va(TURING_VA_LIMIT),
        Err(GpuVasError::AddressOverflow)
    );

    // PDE encoding matches bare-metal `(pa >> 4) | (1 << 1)` for VRAM tables.
    let pde = TuringPde {
        aperture: GpuMemAperture::Vram,
        phys_addr: 0x0000_0001_2345_6000,
        volatile: false,
    };
    let raw_pde = pde.encode().expect("encode PDE");
    assert_eq!(raw_pde, (0x0000_0001_2345_6000u64 >> 4) | (1u64 << 1));
    assert_eq!(TuringPde::decode(raw_pde).unwrap(), Some(pde));
    assert_eq!(TuringPde::decode(0).unwrap(), None);
    assert!(matches!(
        TuringPde::decode(raw_pde | 1),
        Err(GpuVasError::InvalidPageTableEntry(_))
    ));

    // PTE encoding matches bare-metal `GpuMmu::make_pte_kind` bit-for-bit.
    let vram_pte = TuringPte {
        phys_addr: 0x0000_0000_8020_0000,
        aperture: GpuMemAperture::Vram,
        volatile: false,
        privileged: true,
        read_only: true,
        atomic_disable: false,
        kind: 0x06,
    };
    let expected_raw = 1u64
        | (1u64 << 5)
        | (1u64 << 6)
        | ((0x0000_0000_8020_0000u64 & !0xFFFu64) >> 4)
        | (0x06u64 << 56);
    let raw_pte = vram_pte.encode().expect("encode VRAM PTE");
    assert_eq!(raw_pte, expected_raw);
    assert_eq!(TuringPte::decode(raw_pte).unwrap(), Some(vram_pte));

    // Coherent sysmem PTE sets aperture=2 and volatile=1.
    let sys_pte = TuringPte {
        phys_addr: 0x0000_0004_1234_5000,
        aperture: GpuMemAperture::SysmemCoherent,
        volatile: false, // auto-promoted to volatile for sysmem
        privileged: false,
        read_only: false,
        atomic_disable: true,
        kind: 0,
    };
    let raw_sys = sys_pte.encode().expect("encode sysmem PTE");
    assert_eq!((raw_sys >> 1) & 3, 2);
    assert_eq!((raw_sys >> 3) & 1, 1);
    assert_eq!((raw_sys >> 7) & 1, 1);
    let decoded_sys = TuringPte::decode(raw_sys).unwrap().unwrap();
    assert_eq!(decoded_sys.phys_addr, sys_pte.phys_addr);
    assert_eq!(decoded_sys.aperture, GpuMemAperture::SysmemCoherent);
    assert!(decoded_sys.volatile);
    assert!(decoded_sys.atomic_disable);
    // Reserved PTE aperture value 1 rejected fail-closed.
    assert!(matches!(
        TuringPte::decode(1u64 | (1u64 << 1)),
        Err(GpuVasError::InvalidPageTableEntry(_))
    ));

    // Level-3 DUAL_PDE roundtrips (Huge 2M leaf and SubTables for 64K + 4K PTs) + hybrid rejection.
    let (h_lo, h_hi) = TuringDualPde::Huge2M(vram_pte).encode().unwrap();
    assert_eq!(h_hi, 0);
    assert_eq!(
        TuringDualPde::decode(h_lo, h_hi).unwrap(),
        TuringDualPde::Huge2M(vram_pte)
    );
    assert!(matches!(
        TuringDualPde::decode(h_lo, raw_pde),
        Err(GpuVasError::InvalidPageTableEntry(_))
    ));
    let sub = TuringDualPde::SubTables {
        big_64k_pt: Some(TuringPde {
            aperture: GpuMemAperture::Vram,
            phys_addr: 0x0000_0000_0400_1000,
            volatile: false,
        }),
        small_4k_pt: Some(pde),
    };
    let (s_lo, s_hi) = sub.encode().unwrap();
    assert_eq!(TuringDualPde::decode(s_lo, s_hi).unwrap(), sub);

    // Instance-block PDB header & targeted TLB invalidation register encoding.
    let pdb = 0x0000_0001_0400_2000u64;
    let (inst_lo, inst_hi) = encode_instance_block_pdb(pdb).unwrap();
    assert_eq!(inst_lo, 0x0400_2000 | (1 << 10) | (1 << 11));
    assert_eq!(inst_hi, 1);
    let (inv_lo, inv_hi, inv_cmd) = encode_tlb_invalidate_pdb(pdb).unwrap();
    assert_eq!(inv_lo, (pdb >> 8) as u32);
    assert_eq!(inv_hi, (pdb >> 40) as u32);
    assert_eq!(inv_cmd, TURING_MMU_INVALIDATE_PDB_CMD);
    assert_eq!(
        encode_instance_block_pdb(0),
        Err(GpuVasError::InvalidPdb(0))
    );
    assert_eq!(
        encode_tlb_invalidate_pdb(0x1001),
        Err(GpuVasError::InvalidPdb(0x1001))
    );
}

#[test]
fn concurrent_clients_get_distinct_pdbs_and_map_identical_vas_to_disjoint_vram() {
    let mut mgr = GpuVasManager::new(GpuVasConfig::default())
        .unwrap()
        .with_pdb_pool(0x0400_0000, 0x0410_0000)
        .unwrap();

    let c1 = GpuClientId::new(101).unwrap();
    let c2 = GpuClientId::new(202).unwrap();
    assert_eq!(GpuClientId::new(0), Err(GpuVasError::InvalidClientId));

    let (vas1, pdb1) = mgr.create_vas_from_pool(c1, "client-alpha").unwrap();
    let (vas2, pdb2) = mgr.create_vas_from_pool(c2, "client-beta").unwrap();
    assert_ne!(vas1, vas2);
    assert_ne!(pdb1, pdb2);
    assert_eq!(mgr.pdb_phys(vas1).unwrap(), pdb1);
    assert_eq!(mgr.pdb_phys(vas2).unwrap(), pdb2);

    // Reject duplicate root PDB across clients.
    assert_eq!(
        mgr.create_vas(GpuClientId(303), pdb1, "spoofed-pdb"),
        Err(GpuVasError::DuplicatePdb(pdb1))
    );

    // Both clients auto-map their first 2 MiB VRAM buffer -> identical guest GPU VA, disjoint VRAM!
    let vram_a = GpuPhysSpan::new(GpuMemAperture::Vram, 0x1000_0000, 2 * MIB).unwrap();
    let vram_b = GpuPhysSpan::new(GpuMemAperture::Vram, 0x1020_0000, 2 * MIB).unwrap();
    let h_a1 = mgr
        .map_auto(&GpuMapRequest {
            vas_id: vas1,
            phys: vram_a,
            page_size: GpuPageSize::Page2M,
            flags: GpuMapFlags::read_write(0x06),
            allow_shared_ro: false,
        })
        .unwrap();
    let h_b1 = mgr
        .map_auto(&GpuMapRequest {
            vas_id: vas2,
            phys: vram_b,
            page_size: GpuPageSize::Page2M,
            flags: GpuMapFlags::read_write(0x00),
            allow_shared_ro: false,
        })
        .unwrap();
    assert_eq!(h_a1.gpu_va, GPU_VA_DEFAULT_BASE);
    assert_eq!(h_b1.gpu_va, GPU_VA_DEFAULT_BASE);

    // Same guest VA translates to strictly disjoint physical VRAM and distinct PDBs.
    let acc_a = mgr
        .validate_va_access(vas1, h_a1.gpu_va + 4096, 8192, GpuAccessKind::Write)
        .unwrap();
    let acc_b = mgr
        .validate_va_access(vas2, h_b1.gpu_va + 4096, 8192, GpuAccessKind::Write)
        .unwrap();
    assert_eq!(acc_a.pdb_phys, pdb1);
    assert_eq!(acc_b.pdb_phys, pdb2);
    assert_eq!(acc_a.phys_addr, 0x1000_1000);
    assert_eq!(acc_b.phys_addr, 0x1020_1000);
    let pte_a = TuringPte::decode(acc_a.pte_raw).unwrap().unwrap();
    let pte_b = TuringPte::decode(acc_b.pte_raw).unwrap().unwrap();
    assert_eq!(pte_a.kind, 0x06);
    assert_eq!(pte_b.kind, 0x00);
    assert!(!pte_a.read_only);

    // Second auto-allocation in vas1 must respect the 64 KiB guard gap after h_a1.
    let vram_a2 = GpuPhysSpan::new(GpuMemAperture::Vram, 0x1040_0000, 64 * KIB).unwrap();
    let h_a2 = mgr
        .map_auto(&GpuMapRequest {
            vas_id: vas1,
            phys: vram_a2,
            page_size: GpuPageSize::Page64K,
            flags: GpuMapFlags::read_write(0),
            allow_shared_ro: false,
        })
        .unwrap();
    assert!(h_a2.gpu_va >= h_a1.gpu_va + h_a1.size + GPU_VA_DEFAULT_GUARD_GAP);
    // Guard gap itself is strictly unmapped.
    assert_eq!(
        mgr.validate_va_access(vas1, h_a1.gpu_va + h_a1.size, 4096, GpuAccessKind::Read),
        Err(GpuVasError::UnmappedAddress {
            vas_id: vas1,
            gpu_va: h_a1.gpu_va + h_a1.size,
        })
    );

    // Cross-client handle forgery rejected fail-closed.
    assert_eq!(
        mgr.validate_handle(vas2, h_a1, 0, 4096, GpuAccessKind::Read),
        Err(GpuVasError::ForeignVasHandle {
            expected: vas2,
            actual: vas1,
        })
    );

    // Explicit read-only sharing (e.g. immutable model weights / shaders) is allowed for reads
    // only, while writable aliasing against it is strictly rejected.
    let shared_ro =
        GpuPhysSpan::new(GpuMemAperture::SysmemCoherent, 0x2000_0000, 128 * KIB).unwrap();
    let ro_1 = mgr
        .map_auto(&GpuMapRequest {
            vas_id: vas1,
            phys: shared_ro,
            page_size: GpuPageSize::Page64K,
            flags: GpuMapFlags::read_only(0),
            allow_shared_ro: true,
        })
        .unwrap();
    let ro_2 = mgr
        .map_fixed(
            ro_1.gpu_va + 4 * MIB,
            &GpuMapRequest {
                vas_id: vas2,
                phys: shared_ro,
                page_size: GpuPageSize::Page64K,
                flags: GpuMapFlags::read_only(0),
                allow_shared_ro: true,
            },
        )
        .unwrap();
    assert!(
        mgr.validate_va_access(vas1, ro_1.gpu_va, 4096, GpuAccessKind::Read)
            .is_ok()
    );
    assert!(
        mgr.validate_va_access(vas2, ro_2.gpu_va, 4096, GpuAccessKind::Execute)
            .is_ok()
    );
    assert_eq!(
        mgr.validate_va_access(vas2, ro_2.gpu_va, 4096, GpuAccessKind::Write),
        Err(GpuVasError::WriteToReadOnly {
            vas_id: vas2,
            gpu_va: ro_2.gpu_va,
        })
    );
    // Writable map against the shared RO span is rejected fail-closed.
    assert_eq!(
        mgr.map_auto(&GpuMapRequest {
            vas_id: vas2,
            phys: shared_ro,
            page_size: GpuPageSize::Page64K,
            flags: GpuMapFlags::read_write(0),
            allow_shared_ro: false,
        }),
        Err(GpuVasError::PhysicalAliasConflict { existing_vas: vas1 })
    );

    // Materialize exact hardware PTEs for a 64 KiB multi-page mapping.
    let ptes = mgr.build_mapping_ptes(vas1, ro_1.gpu_va).unwrap();
    assert_eq!(ptes.len(), 2);
    assert_eq!(ptes[0].0, ro_1.gpu_va);
    assert_eq!(ptes[1].0, ro_1.gpu_va + 64 * KIB);
    let d0 = TuringPte::decode(ptes[0].1).unwrap().unwrap();
    let d1 = TuringPte::decode(ptes[1].1).unwrap().unwrap();
    assert!(d0.read_only && d1.read_only);
    assert_eq!(d0.phys_addr, 0x2000_0000);
    assert_eq!(d1.phys_addr, 0x2001_0000);
}

#[test]
fn cross_client_vram_aliasing_blocked_until_two_phase_tlb_invalidate_completes() {
    let mut mgr = GpuVasManager::new(GpuVasConfig::default())
        .unwrap()
        .with_pdb_pool(0x0500_0000, 0x0501_0000)
        .unwrap();

    let (vas_a, pdb_a) = mgr.create_vas_from_pool(GpuClientId(1), "owner-a").unwrap();
    let (vas_b, pdb_b) = mgr.create_vas_from_pool(GpuClientId(2), "owner-b").unwrap();

    let slab = GpuPhysSpan::new(GpuMemAperture::Vram, 0x3000_0000, 2 * MIB).unwrap();
    let h_a = mgr
        .map_auto(&GpuMapRequest {
            vas_id: vas_a,
            phys: slab,
            page_size: GpuPageSize::Page2M,
            flags: GpuMapFlags::read_write(0),
            allow_shared_ro: false,
        })
        .unwrap();

    // Every overlapping physical VRAM attempt from client B (full, interior, edge, RO or RW) is denied.
    for (base, sz, rw, shared_ro) in [
        (0x3000_0000, 2 * MIB, true, false),
        (0x3000_0000, 4 * KIB, false, true),
        (0x3010_0000, 64 * KIB, true, false),
        (0x301F_F000, 8 * KIB, false, false),
        (0x2FFF_F000, 8 * KIB, true, false),
    ] {
        let overlap = GpuPhysSpan::new(GpuMemAperture::Vram, base, sz).unwrap();
        let page_size = if sz >= 2 * MIB && (base & (2 * MIB - 1)) == 0 {
            GpuPageSize::Page2M
        } else {
            GpuPageSize::Page4K
        };
        let flags = if rw {
            GpuMapFlags::read_write(0)
        } else {
            GpuMapFlags::read_only(0)
        };
        assert_eq!(
            mgr.map_auto(&GpuMapRequest {
                vas_id: vas_b,
                phys: overlap,
                page_size,
                flags,
                allow_shared_ro: shared_ro,
            }),
            Err(GpuVasError::PhysicalAliasConflict {
                existing_vas: vas_a
            })
        );
    }

    // Phase 1: begin_unmap immediately revokes VA access in vas_a but quarantines VRAM & VA slot.
    let ticket = mgr.begin_unmap(vas_a, h_a.gpu_va).unwrap();
    assert_eq!(
        mgr.validate_va_access(vas_a, h_a.gpu_va, 4096, GpuAccessKind::Read),
        Err(GpuVasError::UnmappedAddress {
            vas_id: vas_a,
            gpu_va: h_a.gpu_va,
        })
    );
    // Client B still CANNOT take the physical VRAM before TLB invalidation is confirmed!
    assert_eq!(
        mgr.map_auto(&GpuMapRequest {
            vas_id: vas_b,
            phys: slab,
            page_size: GpuPageSize::Page2M,
            flags: GpuMapFlags::read_write(0),
            allow_shared_ro: false,
        }),
        Err(GpuVasError::PhysicalRangeQuarantined { ticket })
    );
    // Even client A cannot reuse the quarantined VA slot before TLB invalidation!
    let other_vram = GpuPhysSpan::new(GpuMemAperture::Vram, 0x3100_0000, 2 * MIB).unwrap();
    assert_eq!(
        mgr.map_fixed(
            h_a.gpu_va,
            &GpuMapRequest {
                vas_id: vas_a,
                phys: other_vram,
                page_size: GpuPageSize::Page2M,
                flags: GpuMapFlags::read_write(0),
                allow_shared_ro: false,
            }
        ),
        Err(GpuVasError::VaOverlap { gpu_va: h_a.gpu_va })
    );
    let snap = mgr.summary();
    assert_eq!(snap.pending_tlb_tickets, 1);
    assert_eq!(snap.total_quarantined_phys_leases, 1);
    assert_eq!(snap.quarantined_phys_bytes, 2 * MIB);
    assert_eq!(snap.total_quarantine_rejections, 1);

    // Phase 2: confirm hardware TLB invalidation -> releases quarantine cleanly.
    let reclaim = mgr.confirm_tlb_invalidate(ticket).unwrap();
    assert_eq!(reclaim.ticket, ticket);
    assert_eq!(reclaim.pdb_phys, pdb_a);
    assert_eq!(reclaim.reclaimed_entries, 1);
    assert_eq!(reclaim.reclaimed_phys_bytes, 2 * MIB);
    assert_eq!(reclaim.reclaimed_va_bytes, 2 * MIB);
    assert!(!reclaim.reclaimed_pdb);
    assert_eq!(
        mgr.confirm_tlb_invalidate(ticket),
        Err(GpuVasError::UnknownTlbTicket(ticket))
    );

    // Now client B can cleanly claim the released physical VRAM!
    let h_b = mgr
        .map_auto(&GpuMapRequest {
            vas_id: vas_b,
            phys: slab,
            page_size: GpuPageSize::Page2M,
            flags: GpuMapFlags::read_write(0),
            allow_shared_ro: false,
        })
        .unwrap();
    let valid_b = mgr
        .validate_va_access(vas_b, h_b.gpu_va, 4096, GpuAccessKind::DmaWrite)
        .unwrap();
    assert_eq!(valid_b.pdb_phys, pdb_b);
    assert_eq!(valid_b.phys_addr, 0x3000_0000);

    // Two-phase asynchronous VAS destroy also quarantines both PDB and VRAM until TLB flush.
    let destroy_ticket = mgr.begin_destroy_vas(vas_b).unwrap();
    assert_eq!(
        mgr.validate_va_access(vas_b, h_b.gpu_va, 4096, GpuAccessKind::Read),
        Err(GpuVasError::UnknownVas(vas_b))
    );
    assert_eq!(
        mgr.create_vas(GpuClientId(3), pdb_b, "premature-pdb-reuse"),
        Err(GpuVasError::DuplicatePdb(pdb_b))
    );
    assert_eq!(
        mgr.map_auto(&GpuMapRequest {
            vas_id: vas_a,
            phys: slab,
            page_size: GpuPageSize::Page2M,
            flags: GpuMapFlags::read_write(0),
            allow_shared_ro: false,
        }),
        Err(GpuVasError::PhysicalRangeQuarantined {
            ticket: destroy_ticket
        })
    );
    let destroy_reclaim = mgr.confirm_tlb_invalidate(destroy_ticket).unwrap();
    assert_eq!(destroy_reclaim.pdb_phys, pdb_b);
    assert!(destroy_reclaim.reclaimed_pdb);
    assert_eq!(destroy_reclaim.reclaimed_phys_bytes, 2 * MIB);

    // Reclaiming vas_a via destroy_vas leaves zero active/quarantined state.
    let _ = mgr.destroy_vas(vas_a).unwrap();
    let final_snap = mgr.summary();
    assert_eq!(final_snap.active_vases, 0);
    assert_eq!(final_snap.total_active_phys_leases, 0);
    assert_eq!(final_snap.total_quarantined_phys_leases, 0);
    assert_eq!(final_snap.pending_tlb_tickets, 0);
}

#[test]
fn thousand_invalid_va_submissions_fail_closed_across_all_fault_classes() {
    let mut mgr = GpuVasManager::new(GpuVasConfig::default()).unwrap();
    let vas_a = mgr
        .create_vas(GpuClientId(10), 0x0600_1000, "client-a")
        .unwrap();
    let vas_b = mgr
        .create_vas(GpuClientId(20), 0x0600_2000, "client-b")
        .unwrap();

    // Map 4 distinct regions in vas_a: RW (64K), RO (64K), Privileged (4K), and a second RW (4K).
    let rw_a = mgr
        .map_auto(&GpuMapRequest {
            vas_id: vas_a,
            phys: GpuPhysSpan::new(GpuMemAperture::Vram, 0x4000_0000, 64 * KIB).unwrap(),
            page_size: GpuPageSize::Page64K,
            flags: GpuMapFlags::read_write(0),
            allow_shared_ro: false,
        })
        .unwrap();
    let ro_a = mgr
        .map_auto(&GpuMapRequest {
            vas_id: vas_a,
            phys: GpuPhysSpan::new(GpuMemAperture::Vram, 0x4010_0000, 64 * KIB).unwrap(),
            page_size: GpuPageSize::Page64K,
            flags: GpuMapFlags::read_only(0),
            allow_shared_ro: false,
        })
        .unwrap();
    let priv_a = mgr
        .map_auto(&GpuMapRequest {
            vas_id: vas_a,
            phys: GpuPhysSpan::new(GpuMemAperture::Vram, 0x4020_0000, 4 * KIB).unwrap(),
            page_size: GpuPageSize::Page4K,
            flags: GpuMapFlags {
                readable: true,
                writable: true,
                kind: 0,
                uncached: false,
                privileged: true,
            },
            allow_shared_ro: false,
        })
        .unwrap();
    // Map a distinct high fixed VA strictly inside vas_b only (foreign to vas_a).
    let foreign_va = GPU_VA_DEFAULT_BASE + 16 * MIB;
    let h_b = mgr
        .map_fixed(
            foreign_va,
            &GpuMapRequest {
                vas_id: vas_b,
                phys: GpuPhysSpan::new(GpuMemAperture::Vram, 0x4100_0000, 64 * KIB).unwrap(),
                page_size: GpuPageSize::Page64K,
                flags: GpuMapFlags::read_write(0),
                allow_shared_ro: false,
            },
        )
        .unwrap();

    // Confirm valid batch submission succeeds first.
    let pdb = mgr
        .validate_submission(
            vas_a,
            &[
                (rw_a.gpu_va, rw_a.size, GpuAccessKind::Write),
                (ro_a.gpu_va, ro_a.size, GpuAccessKind::Execute),
                (priv_a.gpu_va, priv_a.size, GpuAccessKind::Read),
            ],
        )
        .unwrap();
    assert_eq!(pdb, 0x0600_1000);

    // Inject 1,000 invalid requests spanning every fault category (10 categories x 100 iterations).
    let mut rejected = 0usize;
    for i in 0..100u64 {
        // 1. Out-of-bounds extending past rw_a end (including across guard gap into ro_a).
        let oob_off = (i * 512) % rw_a.size;
        let oob_len = (rw_a.size - oob_off) + 1 + i;
        assert!(matches!(
            mgr.validate_va_access(vas_a, rw_a.gpu_va + oob_off, oob_len, GpuAccessKind::Read),
            Err(GpuVasError::OutOfBounds { .. })
        ));
        rejected += 1;

        // 2. Write to read-only mapping.
        assert_eq!(
            mgr.validate_va_access(vas_a, ro_a.gpu_va + i * 16, 64, GpuAccessKind::Write),
            Err(GpuVasError::WriteToReadOnly {
                vas_id: vas_a,
                gpu_va: ro_a.gpu_va + i * 16,
            })
        );
        rejected += 1;

        // 3. DMA write to read-only mapping.
        assert_eq!(
            mgr.validate_va_access(vas_a, ro_a.gpu_va + i * 32, 128, GpuAccessKind::DmaWrite),
            Err(GpuVasError::WriteToReadOnly {
                vas_id: vas_a,
                gpu_va: ro_a.gpu_va + i * 32,
            })
        );
        rejected += 1;

        // 4. Wrap-around / >49-bit virtual addresses.
        let wrap_va = if i % 2 == 0 {
            u64::MAX - i * 16
        } else {
            TURING_VA_LIMIT - 64
        };
        assert_eq!(
            mgr.validate_va_access(vas_a, wrap_va, 128 + i, GpuAccessKind::Read),
            Err(GpuVasError::AddressOverflow)
        );
        rejected += 1;

        // 5. Unmapped address in GSP reserved PDE window.
        let gsp_va = GPU_VA_RESERVED_PDES + (i * 4096) % GPU_VA_RESERVED_SIZE;
        assert_eq!(
            mgr.validate_va_access(vas_a, gsp_va, 4096, GpuAccessKind::Read),
            Err(GpuVasError::UnmappedAddress {
                vas_id: vas_a,
                gpu_va: gsp_va,
            })
        );
        rejected += 1;

        // 6. Unmapped address inside the guard gap between rw_a and ro_a.
        let gap_va = rw_a.gpu_va + rw_a.size + (i * 256) % GPU_VA_DEFAULT_GUARD_GAP;
        assert_eq!(
            mgr.validate_va_access(vas_a, gap_va, 64, GpuAccessKind::Write),
            Err(GpuVasError::UnmappedAddress {
                vas_id: vas_a,
                gpu_va: gap_va,
            })
        );
        rejected += 1;

        // 7. Foreign VA mapped only in vas_b submitted under vas_a.
        assert_eq!(
            mgr.validate_va_access(vas_a, foreign_va + i * 64, 64, GpuAccessKind::Read),
            Err(GpuVasError::UnmappedAddress {
                vas_id: vas_a,
                gpu_va: foreign_va + i * 64,
            })
        );
        rejected += 1;

        // 8. Foreign VAS capability handle forgery (vas_a presenting vas_b's handle).
        assert_eq!(
            mgr.validate_handle(vas_a, h_b, i * 16, 64, GpuAccessKind::Write),
            Err(GpuVasError::ForeignVasHandle {
                expected: vas_a,
                actual: vas_b,
            })
        );
        rejected += 1;

        // 9. Execute targeting privileged mapping.
        assert_eq!(
            mgr.validate_va_access(
                vas_a,
                priv_a.gpu_va + (i * 16) % 4096,
                16,
                GpuAccessKind::Execute
            ),
            Err(GpuVasError::PrivilegedAccessDenied {
                vas_id: vas_a,
                gpu_va: priv_a.gpu_va + (i * 16) % 4096,
            })
        );
        rejected += 1;

        // 10. Alternating zero-length, unknown-VAS, and empty submission rejections.
        match i % 3 {
            0 => assert_eq!(
                mgr.validate_va_access(vas_a, rw_a.gpu_va, 0, GpuAccessKind::Read),
                Err(GpuVasError::ZeroLengthAccess)
            ),
            1 => assert_eq!(
                mgr.validate_va_access(GpuVasId(99_999 + i), rw_a.gpu_va, 64, GpuAccessKind::Read),
                Err(GpuVasError::UnknownVas(GpuVasId(99_999 + i)))
            ),
            _ => assert_eq!(
                mgr.validate_submission(vas_a, &[]),
                Err(GpuVasError::EmptySubmission)
            ),
        }
        rejected += 1;
    }

    assert_eq!(rejected, 1000);
    // Reject fixed mapping into GSP reserved PDE window as well.
    assert_eq!(
        mgr.map_fixed(
            GPU_VA_RESERVED_PDES,
            &GpuMapRequest {
                vas_id: vas_a,
                phys: GpuPhysSpan::new(GpuMemAperture::Vram, 0x4200_0000, 4 * KIB).unwrap(),
                page_size: GpuPageSize::Page4K,
                flags: GpuMapFlags::read_write(0),
                allow_shared_ro: false,
            }
        ),
        Err(GpuVasError::VaOutOfWindow {
            gpu_va: GPU_VA_RESERVED_PDES,
            size: 4 * KIB,
        })
    );
    // Reject invalid flags (!readable or allow_shared_ro + writable).
    assert_eq!(
        mgr.map_auto(&GpuMapRequest {
            vas_id: vas_a,
            phys: GpuPhysSpan::new(GpuMemAperture::Vram, 0x4200_0000, 4 * KIB).unwrap(),
            page_size: GpuPageSize::Page4K,
            flags: GpuMapFlags {
                readable: false,
                writable: true,
                kind: 0,
                uncached: false,
                privileged: false,
            },
            allow_shared_ro: false,
        }),
        Err(GpuVasError::InvalidFlags)
    );
    assert_eq!(
        mgr.map_auto(&GpuMapRequest {
            vas_id: vas_a,
            phys: GpuPhysSpan::new(GpuMemAperture::Vram, 0x4200_0000, 4 * KIB).unwrap(),
            page_size: GpuPageSize::Page4K,
            flags: GpuMapFlags::read_write(0),
            allow_shared_ro: true,
        }),
        Err(GpuVasError::InvalidFlags)
    );

    let snap = mgr.summary();
    assert_eq!(snap.total_validations_denied, 1000);
    assert_eq!(snap.total_validations_ok, 3);

    // Valid access still succeeds unaffected after 1,000 attacks.
    assert!(
        mgr.validate_va_access(vas_a, rw_a.gpu_va, 4096, GpuAccessKind::DmaRead)
            .is_ok()
    );
    assert!(
        mgr.validate_handle(vas_b, h_b, 0, 4096, GpuAccessKind::Write)
            .is_ok()
    );
}

#[test]
fn client_death_reclaims_100_percent_across_100_churn_cycles_with_zero_leaks() {
    // Only 16 PDB pages in pool across 100 cycles (200 VAS creations) strictly proves zero PDB leaks!
    let pool_base = 0x0700_0000u64;
    let pool_pages = 16u64;
    let mut mgr = GpuVasManager::new(GpuVasConfig::default())
        .unwrap()
        .with_pdb_pool(pool_base, pool_base + pool_pages * 4 * KIB)
        .unwrap();
    assert_eq!(mgr.pdb_pool_available_pages(), Some(pool_pages));

    // Reuse the EXACT same physical VRAM and sysmem ranges on every cycle to prove 100% reclamation.
    let vram_slot_a0 = GpuPhysSpan::new(GpuMemAperture::Vram, 0x5000_0000, 2 * MIB).unwrap();
    let vram_slot_a1 = GpuPhysSpan::new(GpuMemAperture::Vram, 0x5020_0000, 64 * KIB).unwrap();
    let sys_slot_a2 =
        GpuPhysSpan::new(GpuMemAperture::SysmemCoherent, 0x6000_0000, 16 * KIB).unwrap();
    let vram_slot_b0 = GpuPhysSpan::new(GpuMemAperture::Vram, 0x5040_0000, 2 * MIB).unwrap();
    let shared_ro_slot = GpuPhysSpan::new(GpuMemAperture::Vram, 0x5080_0000, 64 * KIB).unwrap();

    for cycle in 0..100u64 {
        let client_a = GpuClientId::new(1000 + cycle * 2).unwrap();
        let client_b = GpuClientId::new(1001 + cycle * 2).unwrap();
        let (vas_a, pdb_a) = mgr.create_vas_from_pool(client_a, "churn-a").unwrap();
        let (vas_b, pdb_b) = mgr.create_vas_from_pool(client_b, "churn-b").unwrap();
        assert_ne!(pdb_a, pdb_b);

        let ha0 = mgr
            .map_auto(&GpuMapRequest {
                vas_id: vas_a,
                phys: vram_slot_a0,
                page_size: GpuPageSize::Page2M,
                flags: GpuMapFlags::read_write(0),
                allow_shared_ro: false,
            })
            .unwrap();
        let ha1 = mgr
            .map_auto(&GpuMapRequest {
                vas_id: vas_a,
                phys: vram_slot_a1,
                page_size: GpuPageSize::Page64K,
                flags: GpuMapFlags::read_write(0),
                allow_shared_ro: false,
            })
            .unwrap();
        let ha2 = mgr
            .map_auto(&GpuMapRequest {
                vas_id: vas_a,
                phys: sys_slot_a2,
                page_size: GpuPageSize::Page4K,
                flags: GpuMapFlags::read_write_uncached(0),
                allow_shared_ro: false,
            })
            .unwrap();
        let _ha_ro = mgr
            .map_auto(&GpuMapRequest {
                vas_id: vas_a,
                phys: shared_ro_slot,
                page_size: GpuPageSize::Page64K,
                flags: GpuMapFlags::read_only(0),
                allow_shared_ro: true,
            })
            .unwrap();

        let hb0 = mgr
            .map_auto(&GpuMapRequest {
                vas_id: vas_b,
                phys: vram_slot_b0,
                page_size: GpuPageSize::Page2M,
                flags: GpuMapFlags::read_write(0),
                allow_shared_ro: false,
            })
            .unwrap();
        let hb_ro = mgr
            .map_auto(&GpuMapRequest {
                vas_id: vas_b,
                phys: shared_ro_slot,
                page_size: GpuPageSize::Page64K,
                flags: GpuMapFlags::read_only(0),
                allow_shared_ro: true,
            })
            .unwrap();

        // Both clients start at the same guest VA backed by disjoint VRAM.
        assert_eq!(ha0.gpu_va, hb0.gpu_va);
        assert_eq!(
            mgr.validate_va_access(vas_a, ha0.gpu_va, 4096, GpuAccessKind::Write)
                .unwrap()
                .phys_addr,
            vram_slot_a0.phys_base
        );
        assert_eq!(
            mgr.validate_va_access(vas_b, hb0.gpu_va, 4096, GpuAccessKind::Write)
                .unwrap()
                .phys_addr,
            vram_slot_b0.phys_base
        );

        // Leave one unmap in flight (pending TLB ticket) on vas_a when client A dies abruptly!
        let _dangling_ticket: TlbInvalidateTicket = mgr.begin_unmap(vas_a, ha1.gpu_va).unwrap();
        assert_eq!(mgr.quarantined_phys_lease_count(), 1);

        // Client A dies -> destroy_vas reclaims all active + pending mappings, leases, and PDB.
        let rep_a = mgr.destroy_vas(vas_a).unwrap();
        assert_eq!(rep_a.vas_id, vas_a);
        assert_eq!(rep_a.client_id, client_a);
        assert_eq!(rep_a.pdb_phys, pdb_a);
        assert_eq!(rep_a.reclaimed_mappings, 3); // ha0, ha2, ha_ro (ha1 was already pending)
        assert_eq!(rep_a.reclaimed_pending_tickets, 1);
        assert_eq!(
            rep_a.reclaimed_phys_bytes,
            vram_slot_a0.size + vram_slot_a1.size + sys_slot_a2.size + shared_ro_slot.size
        );
        assert_eq!(
            rep_a.reclaimed_va_bytes,
            vram_slot_a0.size + vram_slot_a1.size + sys_slot_a2.size + shared_ro_slot.size
        );

        // Stale handles from dead vas_a fail closed immediately; vas_b remains completely unaffected!
        assert_eq!(
            mgr.validate_handle(vas_a, ha2, 0, 4096, GpuAccessKind::Read),
            Err(GpuVasError::UnknownVas(vas_a))
        );
        assert!(
            mgr.validate_va_access(vas_b, hb_ro.gpu_va, 4096, GpuAccessKind::Read)
                .is_ok()
        );

        // Client B dies -> destroy_vas reclaims 100% of vas_b too.
        let rep_b = mgr.destroy_vas(vas_b).unwrap();
        assert_eq!(rep_b.reclaimed_mappings, 2);
        assert_eq!(
            rep_b.reclaimed_phys_bytes,
            vram_slot_b0.size + shared_ro_slot.size
        );

        // Zero leaks after every single cycle!
        let snap = mgr.summary();
        assert_eq!(snap.active_vases, 0);
        assert_eq!(snap.total_active_mappings, 0);
        assert_eq!(snap.total_active_phys_leases, 0);
        assert_eq!(snap.total_quarantined_phys_leases, 0);
        assert_eq!(snap.total_mapped_va_bytes, 0);
        assert_eq!(snap.total_mapped_phys_bytes, 0);
        assert_eq!(snap.quarantined_phys_bytes, 0);
        assert_eq!(snap.pending_tlb_tickets, 0);
        assert_eq!(mgr.pdb_pool_available_pages(), Some(pool_pages));
    }

    let final_snap = mgr.summary();
    assert_eq!(final_snap.total_vases_created, 200);
    assert_eq!(final_snap.total_vases_destroyed, 200);
    assert_eq!(mgr.active_phys_lease_count(), 0);
    assert_eq!(mgr.quarantined_phys_lease_count(), 0);

    // Status JSON renders cleanly with expected fields.
    let json = mgr.status_json(true, false);
    assert!(json.contains("\"ok\":true"));
    assert!(json.contains("\"turing_va_bits\":49"));
    assert!(json.contains("\"active_vases\":0"));
    assert!(json.contains("\"total_vases_created\":200"));
    assert!(json.contains("\"total_vases_destroyed\":200"));
    assert!(json.contains("\"pending_tlb_tickets\":0"));
}
