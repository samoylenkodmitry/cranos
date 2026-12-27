// Integration tests for complete per-client GPU Virtual Address Spaces:
// - 5-level Turing MMU VER2 hardware page-table hierarchy & walker per client
// - Disjoint physical translation for identical GPU VAs across concurrent clients
// - 500+ adversarial cross-client / RO-write / stale-generation / quota / alias probes
// - Explicit revocable read-only surface export/import capability grants
// - Single-client MMU fault isolation & quarantine preserving sibling clients
// - 100-client create/map/walk/fault/destroy zero-leak reclamation

#![forbid(unsafe_code)]

use cranos_runtime::gpu_vas::{
    GmmuWalkFault, GpuAccessKind, GpuClientId, GpuClientQuota, GpuDomainError, GpuMapFlags,
    GpuMemAperture, GpuPageSize, GpuPhysSpan, GpuVasConfig, GpuVasError, PerClientGpuVasDomain,
    TURING_MMU_INVALIDATE_PDB_CMD,
};

const KIB: u64 = 1024;
const MIB: u64 = 1024 * 1024;
const SHARED_GPU_VA_4K: u64 = 0x0010_4000_0000;
const SHARED_GPU_VA_64K: u64 = 0x0010_5000_0000;
const SHARED_GPU_VA_2M: u64 = 0x0010_6000_0000;

fn new_test_domain() -> PerClientGpuVasDomain {
    PerClientGpuVasDomain::new(GpuVasConfig::default(), 0x0400_0000, 512)
        .expect("domain initializes")
}

#[test]
fn identical_gpu_vas_resolve_to_disjoint_physical_frames_across_5level_turing_tables() {
    let mut dom = new_test_domain();
    let client_a = GpuClientId::new(10).unwrap();
    let client_b = GpuClientId::new(20).unwrap();

    let tok_a = dom
        .create_client_vas(client_a, "compositor", GpuClientQuota::default())
        .expect("create vas A");
    let tok_b = dom
        .create_client_vas(client_b, "shader-app", GpuClientQuota::default())
        .expect("create vas B");
    assert_ne!(tok_a.vas_id, tok_b.vas_id);
    assert_ne!(tok_a.pdb_phys, tok_b.pdb_phys);
    assert_ne!(tok_a.inst_block_pdb_lo, tok_b.inst_block_pdb_lo);

    // Map identical GPU VAs in both clients across all 3 Turing page sizes (4K, 64K, 2M).
    let span_a_4k = GpuPhysSpan::new(GpuMemAperture::Vram, 0x1000_0000, 16 * KIB).unwrap();
    let span_b_4k = GpuPhysSpan::new(GpuMemAperture::Vram, 0x2000_0000, 16 * KIB).unwrap();
    let span_a_64k = GpuPhysSpan::new(GpuMemAperture::Vram, 0x1010_0000, 128 * KIB).unwrap();
    let span_b_64k = GpuPhysSpan::new(GpuMemAperture::Vram, 0x2010_0000, 128 * KIB).unwrap();
    let span_a_2m = GpuPhysSpan::new(GpuMemAperture::Vram, 0x1020_0000, 2 * MIB).unwrap();
    let span_b_2m = GpuPhysSpan::new(GpuMemAperture::Vram, 0x2020_0000, 2 * MIB).unwrap();

    dom.map_fixed(
        client_a,
        tok_a,
        SHARED_GPU_VA_4K,
        span_a_4k,
        GpuPageSize::Page4K,
        GpuMapFlags::read_write(0x00),
        false,
    )
    .expect("map A 4K");
    dom.map_fixed(
        client_b,
        tok_b,
        SHARED_GPU_VA_4K,
        span_b_4k,
        GpuPageSize::Page4K,
        GpuMapFlags::read_only(0x06),
        false,
    )
    .expect("map B 4K");

    dom.map_fixed(
        client_a,
        tok_a,
        SHARED_GPU_VA_64K,
        span_a_64k,
        GpuPageSize::Page64K,
        GpuMapFlags::read_write(0x06),
        false,
    )
    .expect("map A 64K");
    dom.map_fixed(
        client_b,
        tok_b,
        SHARED_GPU_VA_64K,
        span_b_64k,
        GpuPageSize::Page64K,
        GpuMapFlags::read_write(0x00),
        false,
    )
    .expect("map B 64K");

    dom.map_fixed(
        client_a,
        tok_a,
        SHARED_GPU_VA_2M,
        span_a_2m,
        GpuPageSize::Page2M,
        GpuMapFlags::read_write(0x00),
        false,
    )
    .expect("map A 2M");
    dom.map_fixed(
        client_b,
        tok_b,
        SHARED_GPU_VA_2M,
        span_b_2m,
        GpuPageSize::Page2M,
        GpuMapFlags::read_write(0x00),
        false,
    )
    .expect("map B 2M");

    // Hardware 5-level Turing GMMU walks on identical GPU VAs resolve to distinct physical frames.
    let wa_4k = dom
        .walk_client_va(
            client_a,
            tok_a,
            SHARED_GPU_VA_4K + 0x2345,
            GpuAccessKind::Write,
        )
        .expect("walk A 4K");
    let wb_4k = dom
        .walk_client_va(
            client_b,
            tok_b,
            SHARED_GPU_VA_4K + 0x2345,
            GpuAccessKind::Read,
        )
        .expect("walk B 4K");
    assert_eq!(wa_4k.phys_addr, 0x1000_2345);
    assert_eq!(wb_4k.phys_addr, 0x2000_2345);
    assert_eq!(wa_4k.page_size, GpuPageSize::Page4K);
    assert_eq!(wb_4k.page_size, GpuPageSize::Page4K);
    assert!(!wa_4k.read_only && wb_4k.read_only);
    assert_eq!(wb_4k.kind, 0x06);

    // Client B's 4K page is RO: hardware walk rejects writes while Client A writes the same VA.
    assert_eq!(
        dom.walk_client_va(
            client_b,
            tok_b,
            SHARED_GPU_VA_4K + 0x100,
            GpuAccessKind::Write
        ),
        Err(GpuDomainError::Walk(GmmuWalkFault::WriteToReadOnly {
            gpu_va: SHARED_GPU_VA_4K + 0x100,
            phys_addr: 0x2000_0100,
        }))
    );

    let wa_64k = dom
        .walk_client_va(
            client_a,
            tok_a,
            SHARED_GPU_VA_64K + 0x1_2340,
            GpuAccessKind::Write,
        )
        .expect("walk A 64K");
    let wb_64k = dom
        .walk_client_va(
            client_b,
            tok_b,
            SHARED_GPU_VA_64K + 0x1_2340,
            GpuAccessKind::Write,
        )
        .expect("walk B 64K");
    assert_eq!(wa_64k.phys_addr, 0x1011_2340);
    assert_eq!(wb_64k.phys_addr, 0x2011_2340);
    assert_eq!(wa_64k.page_size, GpuPageSize::Page64K);
    assert_eq!(wb_64k.page_size, GpuPageSize::Page64K);

    let wa_2m = dom
        .walk_client_va(
            client_a,
            tok_a,
            SHARED_GPU_VA_2M + 0x15_4321,
            GpuAccessKind::Write,
        )
        .expect("walk A 2M");
    let wb_2m = dom
        .walk_client_va(
            client_b,
            tok_b,
            SHARED_GPU_VA_2M + 0x15_4321,
            GpuAccessKind::Write,
        )
        .expect("walk B 2M");
    assert_eq!(wa_2m.phys_addr, 0x1035_4321);
    assert_eq!(wb_2m.phys_addr, 0x2035_4321);
    assert_eq!(wa_2m.page_size, GpuPageSize::Page2M);
    assert_eq!(wb_2m.page_size, GpuPageSize::Page2M);

    // Tear down both VASes and confirm 100% page-table reclamation.
    let ra = dom.destroy_client_vas(client_a, tok_a).expect("destroy A");
    let rb = dom.destroy_client_vas(client_b, tok_b).expect("destroy B");
    assert_eq!(ra.leaked_table_pages, 0);
    assert_eq!(rb.leaked_table_pages, 0);
    assert_eq!(ra.tlb_invalidate_words.2, TURING_MMU_INVALIDATE_PDB_CMD);

    let tel = dom.telemetry();
    assert_eq!(tel.active_clients, 0);
    assert_eq!(tel.active_vases, 0);
    assert_eq!(tel.allocated_table_pages, 0);
    assert_eq!(tel.free_table_pages, tel.table_pool_capacity_pages);
    assert_eq!(tel.active_mappings, 0);
    assert_eq!(tel.active_phys_leases, 0);
    assert_eq!(tel.quarantined_phys_leases, 0);
}

#[test]
fn revocable_ro_surface_export_import_and_adversarial_probes_fail_closed() {
    let mut dom = new_test_domain();
    let owner = GpuClientId::new(1).unwrap();
    let compositor = GpuClientId::new(2).unwrap();
    let intruder = GpuClientId::new(3).unwrap();

    let tok_owner = dom
        .create_client_vas(
            owner,
            "app-producer",
            GpuClientQuota {
                max_mapped_bytes: 8 * MIB,
                max_mappings: 8,
                max_channels: 2,
                max_exports: 2,
            },
        )
        .expect("owner vas");
    let tok_comp = dom
        .create_client_vas(compositor, "compositor", GpuClientQuota::default())
        .expect("compositor vas");
    let tok_intr = dom
        .create_client_vas(intruder, "intruder", GpuClientQuota::default())
        .expect("intruder vas");

    let ch_owner = dom.open_channel(owner, tok_owner).expect("owner channel");
    let ch_comp = dom
        .open_channel(compositor, tok_comp)
        .expect("comp channel");

    let rw_span = GpuPhysSpan::new(GpuMemAperture::Vram, 0x3000_0000, 64 * KIB).unwrap();
    let ro_span = GpuPhysSpan::new(GpuMemAperture::Vram, 0x3010_0000, 64 * KIB).unwrap();
    let priv_span = GpuPhysSpan::new(GpuMemAperture::Vram, 0x3020_0000, 64 * KIB).unwrap();

    let h_rw = dom
        .map_auto(
            owner,
            tok_owner,
            rw_span,
            GpuPageSize::Page64K,
            GpuMapFlags::read_write(0),
            false,
        )
        .expect("map owner rw");
    let h_ro = dom
        .map_auto(
            owner,
            tok_owner,
            ro_span,
            GpuPageSize::Page64K,
            GpuMapFlags::read_only(0x06),
            true,
        )
        .expect("map owner ro");
    let mut priv_flags = GpuMapFlags::read_only(0);
    priv_flags.privileged = true;
    let h_priv = dom
        .map_auto(
            owner,
            tok_owner,
            priv_span,
            GpuPageSize::Page64K,
            priv_flags,
            false,
        )
        .expect("map owner priv");

    // Writable buffer CANNOT be exported; only explicit RO scanout surfaces can.
    assert_eq!(
        dom.export_ro_surface(owner, tok_owner, h_rw, compositor),
        Err(GpuDomainError::ExportRequiresReadOnly)
    );
    let grant = dom
        .export_ro_surface(owner, tok_owner, h_ro, compositor)
        .expect("export RO scanout");

    // Third-party intruder CANNOT import a grant scoped to compositor.
    assert_eq!(
        dom.import_ro_surface(intruder, tok_intr, grant),
        Err(GpuDomainError::UnauthorizedImporter {
            grant,
            expected: compositor,
            actual: intruder,
        })
    );
    let imported = dom
        .import_ro_surface(compositor, tok_comp, grant)
        .expect("compositor imports RO scanout");

    // Compositor can read imported surface through its OWN 5-level Turing PDB, never write it.
    let walks = dom
        .submit_channel(
            compositor,
            ch_comp,
            &[(imported.gpu_va, 4096, GpuAccessKind::Read)],
        )
        .expect("compositor reads imported RO surface");
    assert_eq!(walks[0].phys_addr, ro_span.phys_base);
    assert!(walks[0].read_only);
    assert!(matches!(
        dom.submit_channel(
            compositor,
            ch_comp,
            &[(imported.gpu_va, 4096, GpuAccessKind::Write)],
        ),
        Err(GpuDomainError::Vas(GpuVasError::WriteToReadOnly { .. }))
    ));

    // Revoking export immediately unmaps imported PTEs so compositor walk faults Unmapped.
    assert!(dom.revoke_export(owner, grant).expect("revoke export"));
    assert!(matches!(
        dom.walk_client_va(compositor, tok_comp, imported.gpu_va, GpuAccessKind::Read),
        Err(GpuDomainError::Walk(GmmuWalkFault::Unmapped { .. }))
    ));

    // Run 600 adversarial fail-closed probes across cross-client channels, stale/forged tokens,
    // RO writes, privileged execute, unmapped addresses, guard-gap overflows, and quota caps.
    let mut denied = 0usize;
    for i in 0u64..100 {
        let off = (i % 16) * 4096;
        // 1. Intruder presenting owner's channel.
        assert!(
            dom.submit_channel(
                intruder,
                ch_owner,
                &[(h_rw.gpu_va + off, 4096, GpuAccessKind::Read)]
            )
            .is_err()
        );
        denied += 1;
        // 2. Owner writing RO surface.
        assert!(
            dom.submit_channel(
                owner,
                ch_owner,
                &[(h_ro.gpu_va + off, 4096, GpuAccessKind::Write)]
            )
            .is_err()
        );
        denied += 1;
        // 3. Owner executing privileged surface.
        assert!(
            dom.submit_channel(
                owner,
                ch_owner,
                &[(h_priv.gpu_va + off, 4096, GpuAccessKind::Execute)],
            )
            .is_err()
        );
        denied += 1;
        // 4. Owner reading across mapping boundary into guard gap.
        assert!(
            dom.submit_channel(
                owner,
                ch_owner,
                &[(h_rw.gpu_va + 60 * KIB, 8 * KIB, GpuAccessKind::Read)],
            )
            .is_err()
        );
        denied += 1;
        // 5. Intruder walking owner's VA using intruder's VAS.
        assert!(
            dom.walk_client_va(intruder, tok_intr, h_rw.gpu_va + off, GpuAccessKind::Read)
                .is_err()
        );
        denied += 1;
        // 6. Stale generation token probe.
        let mut stale_tok = tok_owner;
        stale_tok.generation += 1 + i;
        assert!(
            dom.walk_client_va(owner, stale_tok, h_rw.gpu_va, GpuAccessKind::Read)
                .is_err()
        );
        denied += 1;
    }
    assert_eq!(denied, 600);

    // Per-client byte quota enforcement (owner max_mapped_bytes = 8 MiB).
    let oversized = GpuPhysSpan::new(GpuMemAperture::Vram, 0x3800_0000, 16 * MIB).unwrap();
    assert!(matches!(
        dom.map_auto(
            owner,
            tok_owner,
            oversized,
            GpuPageSize::Page2M,
            GpuMapFlags::read_write(0),
            false,
        ),
        Err(GpuDomainError::QuotaExceeded { .. })
    ));

    // Physical alias conflict: intruder cannot map owner's live writable physical span.
    assert!(matches!(
        dom.map_auto(
            intruder,
            tok_intr,
            rw_span,
            GpuPageSize::Page64K,
            GpuMapFlags::read_write(0),
            false,
        ),
        Err(GpuDomainError::Vas(
            GpuVasError::PhysicalAliasConflict { .. }
        ))
    ));

    // Clean teardown to 0 leaks.
    dom.destroy_client_vas(owner, tok_owner).unwrap();
    dom.destroy_client_vas(compositor, tok_comp).unwrap();
    dom.destroy_client_vas(intruder, tok_intr).unwrap();
    let tel = dom.telemetry();
    assert_eq!(tel.active_clients, 0);
    assert_eq!(tel.active_channels, 0);
    assert_eq!(tel.active_exports, 0);
    assert_eq!(tel.allocated_table_pages, 0);
    assert!(tel.cross_client_denials >= 200);
    assert!(tel.quota_denials >= 1);
}

#[test]
fn single_client_fault_quarantine_preserves_siblings_and_100_client_cycle_leaks_zero() {
    let mut dom = new_test_domain();
    let sibling = GpuClientId::new(100).unwrap();
    let hostile = GpuClientId::new(200).unwrap();

    let tok_sib = dom
        .create_client_vas(sibling, "desktop-compositor", GpuClientQuota::default())
        .expect("sibling vas");
    let ch_sib = dom.open_channel(sibling, tok_sib).expect("sibling channel");
    let sib_span = GpuPhysSpan::new(GpuMemAperture::Vram, 0x4000_0000, 2 * MIB).unwrap();
    let h_sib = dom
        .map_auto(
            sibling,
            tok_sib,
            sib_span,
            GpuPageSize::Page2M,
            GpuMapFlags::read_write(0),
            false,
        )
        .expect("sibling map");

    let tok_bad = dom
        .create_client_vas(hostile, "hostile-client", GpuClientQuota::default())
        .expect("hostile vas");
    let ch_bad = dom.open_channel(hostile, tok_bad).expect("hostile channel");
    let bad_span = GpuPhysSpan::new(GpuMemAperture::Vram, 0x4020_0000, 2 * MIB).unwrap();
    let h_bad = dom
        .map_auto(
            hostile,
            tok_bad,
            bad_span,
            GpuPageSize::Page2M,
            GpuMapFlags::read_write(0),
            false,
        )
        .expect("hostile map");

    // Hostile client triggers MMU page fault -> isolated & quarantined while sibling keeps running.
    assert!(matches!(
        dom.walk_client_va(
            hostile,
            tok_bad,
            h_bad.gpu_va + 2 * MIB,
            GpuAccessKind::Write
        ),
        Err(GpuDomainError::Walk(GmmuWalkFault::Unmapped { .. }))
    ));
    let receipt = dom
        .isolate_faulting_client(hostile, tok_bad, true)
        .expect("isolate hostile");
    assert_eq!(receipt.siblings_preserved, 1);
    assert_eq!(receipt.leaked_table_pages, 0);
    assert_eq!(receipt.reclaimed_phys_bytes, 2 * MIB);
    assert!(receipt.reclaimed_table_pages >= 4);

    // Quarantined client cannot respawn or submit on its dead channel.
    assert_eq!(
        dom.create_client_vas(hostile, "respawn", GpuClientQuota::default()),
        Err(GpuDomainError::ClientQuarantined(hostile))
    );
    assert!(
        dom.submit_channel(
            hostile,
            ch_bad,
            &[(h_bad.gpu_va, 4096, GpuAccessKind::Write)]
        )
        .is_err()
    );

    // Sibling client stays 100% healthy and can reuse the reclaimed physical span immediately.
    let sib_walks = dom
        .submit_channel(
            sibling,
            ch_sib,
            &[(h_sib.gpu_va, 4096, GpuAccessKind::Write)],
        )
        .expect("sibling survives hostile fault");
    assert_eq!(sib_walks[0].phys_addr, sib_span.phys_base);
    let reused = dom
        .map_auto(
            sibling,
            tok_sib,
            bad_span,
            GpuPageSize::Page2M,
            GpuMapFlags::read_write(0),
            false,
        )
        .expect("sibling reuses reclaimed span after TLB flush");
    assert!(
        dom.walk_client_va(sibling, tok_sib, reused.gpu_va, GpuAccessKind::Write)
            .is_ok()
    );
    dom.destroy_client_vas(sibling, tok_sib).unwrap();

    // 100-client create/map/walk/fault-or-destroy cycle -> 0 leaked pages/tables/channels/leases.
    for idx in 0u64..100 {
        let cid = GpuClientId::new(1000 + idx).unwrap();
        let tok = dom
            .create_client_vas(cid, "cycle-client", GpuClientQuota::default())
            .expect("cycle create");
        let ch = dom.open_channel(cid, tok).expect("cycle channel");
        let base_pa = 0x5000_0000 + (idx % 8) * 4 * MIB;
        let span_4k = GpuPhysSpan::new(GpuMemAperture::Vram, base_pa, 8 * KIB).unwrap();
        let span_2m = GpuPhysSpan::new(GpuMemAperture::Vram, base_pa + 2 * MIB, 2 * MIB).unwrap();
        let h1 = dom
            .map_auto(
                cid,
                tok,
                span_4k,
                GpuPageSize::Page4K,
                GpuMapFlags::read_write(0),
                false,
            )
            .expect("cycle map 4K");
        let h2 = dom
            .map_auto(
                cid,
                tok,
                span_2m,
                GpuPageSize::Page2M,
                GpuMapFlags::read_write(0),
                false,
            )
            .expect("cycle map 2M");
        let res = dom
            .submit_channel(
                cid,
                ch,
                &[
                    (h1.gpu_va, 4096, GpuAccessKind::Write),
                    (h2.gpu_va + 4096, 4096, GpuAccessKind::Read),
                ],
            )
            .expect("cycle submit");
        assert_eq!(res[0].phys_addr, span_4k.phys_base);
        assert_eq!(res[1].phys_addr, span_2m.phys_base + 4096);

        let rec = if idx % 3 == 0 {
            dom.isolate_faulting_client(cid, tok, false)
                .expect("cycle fault isolate")
        } else {
            dom.destroy_client_vas(cid, tok).expect("cycle destroy")
        };
        assert_eq!(rec.leaked_table_pages, 0);
        assert_eq!(rec.reclaimed_mappings, 2);
        assert_eq!(rec.reclaimed_channels, 1);
    }

    let tel = dom.telemetry();
    assert_eq!(tel.active_clients, 0);
    assert_eq!(tel.active_vases, 0);
    assert_eq!(tel.active_channels, 0);
    assert_eq!(tel.active_exports, 0);
    assert_eq!(tel.allocated_table_pages, 0);
    assert_eq!(tel.free_table_pages, tel.table_pool_capacity_pages);
    assert_eq!(tel.active_mappings, 0);
    assert_eq!(tel.active_phys_leases, 0);
    assert_eq!(tel.quarantined_phys_leases, 0);
    assert_eq!(tel.total_clients_created, 102);
    assert_eq!(tel.total_clients_destroyed, 102);
    assert!(tel.fault_isolations >= 34);
    assert!(tel.gmmu_walks_ok >= 200);
}
