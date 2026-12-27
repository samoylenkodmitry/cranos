#![forbid(unsafe_code)]
//! Kernel host for isolated per-client GPU Virtual Address Spaces (`PerClientGpuVasDomain`),
//! live 5-level Turing `MMU VER2` page-table walk verification, cross-client isolation,
//! revocable read-only surface export/import, single-client MMU fault quarantine, and
//! zero-leak teardown diagnostics (`GET /gpu/vas/clients`, `POST /gpu/vas/selftest`).

use alloc::string::String;
use core::fmt::Write;

use crate::sync::SpinMutex;
use cranos_runtime::gpu_vas::{
    GmmuWalkFault, GpuAccessKind, GpuClientId, GpuClientQuota, GpuDomainError, GpuMapFlags,
    GpuMemAperture, GpuPageSize, GpuPhysSpan, GpuVasConfig, GpuVasError, GpuVasToken,
    PerClientGpuVasDomain, TURING_MMU_INVALIDATE_PDB_CMD,
};

const KIB: u64 = 1024;
const MIB: u64 = 1024 * 1024;
const KERNEL_GMMU_TABLE_POOL_BASE: u64 = 0x0400_0000;
const KERNEL_GMMU_TABLE_POOL_PAGES: usize = 512;

static GPU_VAS_DOMAIN: SpinMutex<Option<PerClientGpuVasDomain>> = SpinMutex::new(None);

fn with_domain<R>(f: impl FnOnce(&mut PerClientGpuVasDomain) -> R) -> R {
    let mut guard = GPU_VAS_DOMAIN.lock();
    let dom = guard.get_or_insert_with(|| {
        PerClientGpuVasDomain::new(
            GpuVasConfig::default(),
            KERNEL_GMMU_TABLE_POOL_BASE,
            KERNEL_GMMU_TABLE_POOL_PAGES,
        )
        .expect("default PerClientGpuVasDomain configuration is valid")
    });
    f(dom)
}

pub(crate) fn create_client_vas(
    client_id: GpuClientId,
    label: &str,
    quota: GpuClientQuota,
) -> Result<GpuVasToken, GpuDomainError> {
    with_domain(|dom| dom.create_client_vas(client_id, label, quota))
}

pub(crate) fn destroy_client_vas(
    client_id: GpuClientId,
    token: GpuVasToken,
) -> Result<cranos_runtime::gpu_vas::ClientTeardownReceipt, GpuDomainError> {
    with_domain(|dom| dom.destroy_client_vas(client_id, token))
}

pub(crate) fn clients_status_json(native_compute_active: bool, shared_card_active: bool) -> String {
    let tel = with_domain(|dom| dom.telemetry());
    let mut out = String::with_capacity(512);
    let _ = writeln!(
        out,
        "{{\"ok\":true,\"native_compute_active\":{},\"shared_card_active\":{},\"active_clients\":{},\"active_vases\":{},\"active_channels\":{},\"active_exports\":{},\"table_pool_capacity_pages\":{},\"allocated_table_pages\":{},\"free_table_pages\":{},\"active_mappings\":{},\"active_phys_leases\":{},\"quarantined_phys_leases\":{},\"total_mapped_bytes\":{},\"gmmu_walks_ok\":{},\"gmmu_walks_faulted\":{},\"cross_client_denials\":{},\"quota_denials\":{},\"fault_isolations\":{},\"total_clients_created\":{},\"total_clients_destroyed\":{},\"total_tlb_flushes\":{}}}",
        native_compute_active,
        shared_card_active,
        tel.active_clients,
        tel.active_vases,
        tel.active_channels,
        tel.active_exports,
        tel.table_pool_capacity_pages,
        tel.allocated_table_pages,
        tel.free_table_pages,
        tel.active_mappings,
        tel.active_phys_leases,
        tel.quarantined_phys_leases,
        tel.total_mapped_bytes,
        tel.gmmu_walks_ok,
        tel.gmmu_walks_faulted,
        tel.cross_client_denials,
        tel.quota_denials,
        tel.fault_isolations,
        tel.total_clients_created,
        tel.total_clients_destroyed,
        tel.total_tlb_flushes,
    );
    out
}

// Runs a bounded, isolated bare-metal verification of per-client 5-level Turing GMMU page-table
// translation, cross-client isolation, 600 adversarial probes, revocable RO surface export/import,
// single-client MMU fault quarantine preserving siblings, and 100-client zero-leak teardown.
pub(crate) fn run_selftest_json() -> String {
    match run_selftest_inner() {
        Ok(report) => report,
        Err(err) => {
            let mut out = String::with_capacity(64 + err.len());
            let _ = writeln!(out, "{{\"ok\":false,\"error\":\"{}\"}}", err);
            out
        }
    }
}

fn run_selftest_inner() -> Result<String, &'static str> {
    const VA_4K: u64 = 0x0010_4000_0000;
    const VA_64K: u64 = 0x0010_5000_0000;
    const VA_2M: u64 = 0x0010_6000_0000;

    let mut dom = PerClientGpuVasDomain::new(
        GpuVasConfig::default(),
        KERNEL_GMMU_TABLE_POOL_BASE,
        KERNEL_GMMU_TABLE_POOL_PAGES,
    )
    .map_err(|_| "domain init failed")?;

    let client_a = GpuClientId::new(1).map_err(|_| "client_a")?;
    let client_b = GpuClientId::new(2).map_err(|_| "client_b")?;
    let client_c = GpuClientId::new(3).map_err(|_| "client_c")?;

    let tok_a = dom
        .create_client_vas(
            client_a,
            "selftest-compositor",
            GpuClientQuota {
                max_mapped_bytes: 16 * MIB,
                max_mappings: 16,
                max_channels: 4,
                max_exports: 4,
            },
        )
        .map_err(|_| "create vas A")?;
    let tok_b = dom
        .create_client_vas(client_b, "selftest-shader", GpuClientQuota::default())
        .map_err(|_| "create vas B")?;
    let tok_c = dom
        .create_client_vas(client_c, "selftest-hostile", GpuClientQuota::default())
        .map_err(|_| "create vas C")?;

    if tok_a.pdb_phys == tok_b.pdb_phys
        || tok_a.pdb_phys == tok_c.pdb_phys
        || tok_b.pdb_phys == tok_c.pdb_phys
        || tok_a.inst_block_pdb_lo == tok_b.inst_block_pdb_lo
    {
        return Err("client PDBs are not distinct");
    }

    let ch_a = dom.open_channel(client_a, tok_a).map_err(|_| "open ch A")?;
    let ch_b = dom.open_channel(client_b, tok_b).map_err(|_| "open ch B")?;
    let ch_c = dom.open_channel(client_c, tok_c).map_err(|_| "open ch C")?;

    // 1. Identical GPU VAs across Client A & Client B resolve to disjoint physical frames across 4K, 64K, and 2M.
    let span_a_4k =
        GpuPhysSpan::new(GpuMemAperture::Vram, 0x1000_0000, 16 * KIB).map_err(|_| "span_a_4k")?;
    let span_b_4k =
        GpuPhysSpan::new(GpuMemAperture::Vram, 0x2000_0000, 16 * KIB).map_err(|_| "span_b_4k")?;
    let span_a_64k =
        GpuPhysSpan::new(GpuMemAperture::Vram, 0x1010_0000, 128 * KIB).map_err(|_| "span_a_64k")?;
    let span_b_64k =
        GpuPhysSpan::new(GpuMemAperture::Vram, 0x2010_0000, 128 * KIB).map_err(|_| "span_b_64k")?;
    let span_a_2m =
        GpuPhysSpan::new(GpuMemAperture::Vram, 0x1020_0000, 2 * MIB).map_err(|_| "span_a_2m")?;
    let span_b_2m =
        GpuPhysSpan::new(GpuMemAperture::Vram, 0x2020_0000, 2 * MIB).map_err(|_| "span_b_2m")?;

    let h_a_4k = dom
        .map_fixed(
            client_a,
            tok_a,
            VA_4K,
            span_a_4k,
            GpuPageSize::Page4K,
            GpuMapFlags::read_write(0x00),
            false,
        )
        .map_err(|_| "map A 4K")?;
    let _h_b_4k = dom
        .map_fixed(
            client_b,
            tok_b,
            VA_4K,
            span_b_4k,
            GpuPageSize::Page4K,
            GpuMapFlags::read_only(0x06),
            false,
        )
        .map_err(|_| "map B 4K")?;
    let _h_a_64k = dom
        .map_fixed(
            client_a,
            tok_a,
            VA_64K,
            span_a_64k,
            GpuPageSize::Page64K,
            GpuMapFlags::read_write(0x06),
            false,
        )
        .map_err(|_| "map A 64K")?;
    let _h_b_64k = dom
        .map_fixed(
            client_b,
            tok_b,
            VA_64K,
            span_b_64k,
            GpuPageSize::Page64K,
            GpuMapFlags::read_write(0x00),
            false,
        )
        .map_err(|_| "map B 64K")?;
    let _h_a_2m = dom
        .map_fixed(
            client_a,
            tok_a,
            VA_2M,
            span_a_2m,
            GpuPageSize::Page2M,
            GpuMapFlags::read_write(0x00),
            false,
        )
        .map_err(|_| "map A 2M")?;
    let _h_b_2m = dom
        .map_fixed(
            client_b,
            tok_b,
            VA_2M,
            span_b_2m,
            GpuPageSize::Page2M,
            GpuMapFlags::read_write(0x00),
            false,
        )
        .map_err(|_| "map B 2M")?;

    let wa_4k = dom
        .walk_client_va(client_a, tok_a, VA_4K + 0x1234, GpuAccessKind::Write)
        .map_err(|_| "walk A 4K")?;
    let wb_4k = dom
        .walk_client_va(client_b, tok_b, VA_4K + 0x1234, GpuAccessKind::Read)
        .map_err(|_| "walk B 4K")?;
    let wa_64k = dom
        .walk_client_va(client_a, tok_a, VA_64K + 0x1_0400, GpuAccessKind::Write)
        .map_err(|_| "walk A 64K")?;
    let wb_64k = dom
        .walk_client_va(client_b, tok_b, VA_64K + 0x1_0400, GpuAccessKind::Write)
        .map_err(|_| "walk B 64K")?;
    let wa_2m = dom
        .walk_client_va(client_a, tok_a, VA_2M + 0x05_0080, GpuAccessKind::Write)
        .map_err(|_| "walk A 2M")?;
    let wb_2m = dom
        .walk_client_va(client_b, tok_b, VA_2M + 0x05_0080, GpuAccessKind::Write)
        .map_err(|_| "walk B 2M")?;

    if wa_4k.phys_addr != 0x1000_1234
        || wb_4k.phys_addr != 0x2000_1234
        || wa_64k.phys_addr != 0x1011_0400
        || wb_64k.phys_addr != 0x2011_0400
        || wa_2m.phys_addr != 0x1025_0080
        || wb_2m.phys_addr != 0x2025_0080
    {
        return Err("5-level Turing GMMU walk translation mismatch");
    }
    if !matches!(
        dom.walk_client_va(client_b, tok_b, VA_4K + 0x100, GpuAccessKind::Write),
        Err(GpuDomainError::Walk(GmmuWalkFault::WriteToReadOnly { .. }))
    ) {
        return Err("RO PTE write was not trapped by GMMU walk");
    }

    // 2. Explicit revocable RO scanout export/import + writable/unauthorized denial.
    let ro_span =
        GpuPhysSpan::new(GpuMemAperture::Vram, 0x3000_0000, 64 * KIB).map_err(|_| "ro span")?;
    let h_a_ro = dom
        .map_auto(
            client_a,
            tok_a,
            ro_span,
            GpuPageSize::Page64K,
            GpuMapFlags::read_only(0x06),
            true,
        )
        .map_err(|_| "map A ro")?;
    if !matches!(
        dom.export_ro_surface(client_a, tok_a, h_a_4k, client_b),
        Err(GpuDomainError::ExportRequiresReadOnly)
    ) {
        return Err("writable surface export was not rejected");
    }
    let grant = dom
        .export_ro_surface(client_a, tok_a, h_a_ro, client_b)
        .map_err(|_| "export ro surface")?;
    if !matches!(
        dom.import_ro_surface(client_c, tok_c, grant),
        Err(GpuDomainError::UnauthorizedImporter { .. })
    ) {
        return Err("unauthorized 3rd-client import was not rejected");
    }
    let imp_b = dom
        .import_ro_surface(client_b, tok_b, grant)
        .map_err(|_| "import ro surface")?;
    let imp_walk = dom
        .submit_channel(client_b, ch_b, &[(imp_b.gpu_va, 4096, GpuAccessKind::Read)])
        .map_err(|_| "read imported ro")?;
    if imp_walk[0].phys_addr != ro_span.phys_base || !imp_walk[0].read_only {
        return Err("imported RO surface translation mismatch");
    }
    if !matches!(
        dom.submit_channel(
            client_b,
            ch_b,
            &[(imp_b.gpu_va, 4096, GpuAccessKind::Write)]
        ),
        Err(GpuDomainError::Vas(GpuVasError::WriteToReadOnly { .. }))
    ) {
        return Err("write to imported RO surface was not denied");
    }
    if !dom
        .revoke_export(client_a, grant)
        .map_err(|_| "revoke export")?
    {
        return Err("revoke_export returned false");
    }
    if !matches!(
        dom.walk_client_va(client_b, tok_b, imp_b.gpu_va, GpuAccessKind::Read),
        Err(GpuDomainError::Walk(GmmuWalkFault::Unmapped { .. }))
    ) {
        return Err("revoked export remained mapped");
    }

    // 3. 600 adversarial fail-closed probes + quota cap + physical alias conflict.
    let mut priv_flags = GpuMapFlags::read_only(0);
    priv_flags.privileged = true;
    let priv_span =
        GpuPhysSpan::new(GpuMemAperture::Vram, 0x3010_0000, 64 * KIB).map_err(|_| "priv span")?;
    let h_a_priv = dom
        .map_auto(
            client_a,
            tok_a,
            priv_span,
            GpuPageSize::Page64K,
            priv_flags,
            false,
        )
        .map_err(|_| "map priv")?;

    let mut adversarial_denied = 0u64;
    for i in 0u64..100 {
        let off = (i % 4) * 4096;
        if dom
            .submit_channel(client_c, ch_a, &[(VA_4K + off, 4096, GpuAccessKind::Read)])
            .is_err()
        {
            adversarial_denied += 1;
        }
        if dom
            .submit_channel(client_b, ch_b, &[(VA_4K + off, 4096, GpuAccessKind::Write)])
            .is_err()
        {
            adversarial_denied += 1;
        }
        if dom
            .submit_channel(
                client_a,
                ch_a,
                &[(h_a_priv.gpu_va + off, 4096, GpuAccessKind::Execute)],
            )
            .is_err()
        {
            adversarial_denied += 1;
        }
        if dom
            .submit_channel(
                client_a,
                ch_a,
                &[(VA_4K + 12 * KIB, 8 * KIB, GpuAccessKind::Read)],
            )
            .is_err()
        {
            adversarial_denied += 1;
        }
        if dom
            .walk_client_va(client_c, tok_c, VA_4K + off, GpuAccessKind::Read)
            .is_err()
        {
            adversarial_denied += 1;
        }
        let mut stale = tok_a;
        stale.generation += 1 + i;
        if dom
            .walk_client_va(client_a, stale, VA_4K, GpuAccessKind::Read)
            .is_err()
        {
            adversarial_denied += 1;
        }
    }
    if adversarial_denied != 600 {
        return Err("adversarial denial count mismatch");
    }

    let quota_span =
        GpuPhysSpan::new(GpuMemAperture::Vram, 0x3400_0000, 32 * MIB).map_err(|_| "quota span")?;
    if !matches!(
        dom.map_auto(
            client_a,
            tok_a,
            quota_span,
            GpuPageSize::Page2M,
            GpuMapFlags::read_write(0),
            false,
        ),
        Err(GpuDomainError::QuotaExceeded { .. })
    ) {
        return Err("client byte quota was not enforced");
    }
    if !matches!(
        dom.map_auto(
            client_c,
            tok_c,
            span_a_4k,
            GpuPageSize::Page4K,
            GpuMapFlags::read_write(0),
            false,
        ),
        Err(GpuDomainError::Vas(
            GpuVasError::PhysicalAliasConflict { .. }
        ))
    ) {
        return Err("writable physical alias conflict was not rejected");
    }

    // 4. Single-client MMU fault isolation & quarantine of Client C while A & B keep running.
    let hostile_span =
        GpuPhysSpan::new(GpuMemAperture::Vram, 0x3800_0000, 2 * MIB).map_err(|_| "hostile span")?;
    let h_c = dom
        .map_auto(
            client_c,
            tok_c,
            hostile_span,
            GpuPageSize::Page2M,
            GpuMapFlags::read_write(0),
            false,
        )
        .map_err(|_| "map hostile")?;
    if !matches!(
        dom.walk_client_va(client_c, tok_c, h_c.gpu_va + 2 * MIB, GpuAccessKind::Write),
        Err(GpuDomainError::Walk(GmmuWalkFault::Unmapped { .. }))
    ) {
        return Err("hostile out-of-bounds VA did not fault");
    }
    let fault_rec = dom
        .isolate_faulting_client(client_c, tok_c, true)
        .map_err(|_| "isolate client C")?;
    if fault_rec.siblings_preserved != 2
        || fault_rec.leaked_table_pages != 0
        || fault_rec.reclaimed_phys_bytes != 2 * MIB
        || fault_rec.tlb_invalidate_words.2 != TURING_MMU_INVALIDATE_PDB_CMD
    {
        return Err("fault isolation receipt mismatch");
    }
    if !matches!(
        dom.create_client_vas(client_c, "respawn", GpuClientQuota::default()),
        Err(GpuDomainError::ClientQuarantined(_))
    ) {
        return Err("quarantined client C was allowed to respawn");
    }
    if dom
        .submit_channel(client_c, ch_c, &[(h_c.gpu_va, 4096, GpuAccessKind::Write)])
        .is_ok()
    {
        return Err("killed client C channel remained callable");
    }
    // Siblings A and B stay 100% operational.
    dom.submit_channel(client_a, ch_a, &[(VA_2M, 4096, GpuAccessKind::Write)])
        .map_err(|_| "sibling A broken after C fault")?;
    dom.submit_channel(client_b, ch_b, &[(VA_2M, 4096, GpuAccessKind::Write)])
        .map_err(|_| "sibling B broken after C fault")?;

    let ra = dom
        .destroy_client_vas(client_a, tok_a)
        .map_err(|_| "destroy A")?;
    let rb = dom
        .destroy_client_vas(client_b, tok_b)
        .map_err(|_| "destroy B")?;
    if ra.leaked_table_pages != 0 || rb.leaked_table_pages != 0 {
        return Err("table leak on A/B destroy");
    }

    // 5. 100-client create/map/walk/fault-or-destroy cycle verifying 0 leaked pages/tables.
    for idx in 0u64..100 {
        let cid = GpuClientId::new(1000 + idx).map_err(|_| "cycle cid")?;
        let tok = dom
            .create_client_vas(cid, "cycle", GpuClientQuota::default())
            .map_err(|_| "cycle create")?;
        let ch = dom.open_channel(cid, tok).map_err(|_| "cycle ch")?;
        let pa = 0x5000_0000 + (idx % 8) * 4 * MIB;
        let s4k = GpuPhysSpan::new(GpuMemAperture::Vram, pa, 8 * KIB).map_err(|_| "cycle 4k")?;
        let s2m = GpuPhysSpan::new(GpuMemAperture::Vram, pa + 2 * MIB, 2 * MIB)
            .map_err(|_| "cycle 2m")?;
        let m1 = dom
            .map_auto(
                cid,
                tok,
                s4k,
                GpuPageSize::Page4K,
                GpuMapFlags::read_write(0),
                false,
            )
            .map_err(|_| "cycle map 4k")?;
        let m2 = dom
            .map_auto(
                cid,
                tok,
                s2m,
                GpuPageSize::Page2M,
                GpuMapFlags::read_write(0),
                false,
            )
            .map_err(|_| "cycle map 2m")?;
        let walks = dom
            .submit_channel(
                cid,
                ch,
                &[
                    (m1.gpu_va, 4096, GpuAccessKind::Write),
                    (m2.gpu_va + 4096, 4096, GpuAccessKind::Read),
                ],
            )
            .map_err(|_| "cycle submit")?;
        if walks[0].phys_addr != s4k.phys_base || walks[1].phys_addr != s2m.phys_base + 4096 {
            return Err("cycle walk mismatch");
        }
        let rec = if idx % 3 == 0 {
            dom.isolate_faulting_client(cid, tok, false)
                .map_err(|_| "cycle fault")?
        } else {
            dom.destroy_client_vas(cid, tok)
                .map_err(|_| "cycle destroy")?
        };
        if rec.leaked_table_pages != 0 {
            return Err("cycle table leak");
        }
    }

    let tel = dom.telemetry();
    if tel.active_clients != 0
        || tel.active_vases != 0
        || tel.active_channels != 0
        || tel.active_exports != 0
        || tel.allocated_table_pages != 0
        || tel.active_mappings != 0
        || tel.active_phys_leases != 0
        || tel.quarantined_phys_leases != 0
    {
        return Err("non-zero state remained after selftest teardown");
    }

    let mut out = String::with_capacity(448);
    let _ = writeln!(
        out,
        "{{\"ok\":true,\"identical_va_disjoint_walks\":true,\"page_sizes_verified\":3,\"adversarial_denied\":{},\"ro_export_revoked\":true,\"fault_siblings_preserved\":{},\"stress_clients\":100,\"leaked_table_pages\":0,\"leaked_pages\":0,\"active_clients_after\":{},\"active_vases_after\":{},\"allocated_table_pages_after\":{},\"quarantined_leases_after\":{},\"gmmu_walks_ok\":{},\"gmmu_walks_faulted\":{},\"cross_client_denials\":{},\"quota_denials\":{},\"fault_isolations\":{},\"tlb_flushes\":{}}}",
        adversarial_denied,
        fault_rec.siblings_preserved,
        tel.active_clients,
        tel.active_vases,
        tel.allocated_table_pages,
        tel.quarantined_phys_leases,
        tel.gmmu_walks_ok,
        tel.gmmu_walks_faulted,
        tel.cross_client_denials,
        tel.quota_denials,
        tel.fault_isolations,
        tel.total_tlb_flushes,
    );
    Ok(out)
}
