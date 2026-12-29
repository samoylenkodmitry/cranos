use alloc::string::String;
use core::fmt::Write;

use cranos_runtime::gpu_vas::{
    GmmuWalkFault, GpuAccessKind, GpuClientId, GpuClientQuota, GpuDomainError, GpuMapFlags,
    GpuMemAperture, GpuPageSize, GpuPhysSpan, GpuVasConfig, PerClientGpuVasDomain,
    TURING_MMU_INVALIDATE_PDB_CMD,
};

use super::domain::{KERNEL_GMMU_TABLE_POOL_BASE, KERNEL_GMMU_TABLE_POOL_PAGES, KIB, MIB};
use super::selftest_adversarial::verify_adversarial_and_quotas;
use super::selftest_walks::{
    SelftestClients, VA_2M, verify_disjoint_walks, verify_ro_export_and_revoke,
};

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

fn verify_fault_quarantine_and_teardown(
    dom: &mut PerClientGpuVasDomain,
    c: &SelftestClients,
) -> Result<usize, &'static str> {
    // 4. Single-client MMU fault isolation & quarantine of Client C while A & B keep running.
    let hostile_span =
        GpuPhysSpan::new(GpuMemAperture::Vram, 0x3800_0000, 2 * MIB).map_err(|_| "hostile span")?;
    let h_c = dom
        .map_auto(
            c.client_c,
            c.tok_c,
            hostile_span,
            GpuPageSize::Page2M,
            GpuMapFlags::read_write(0),
            false,
        )
        .map_err(|_| "map hostile")?;
    if !matches!(
        dom.walk_client_va(
            c.client_c,
            c.tok_c,
            h_c.gpu_va + 2 * MIB,
            GpuAccessKind::Write
        ),
        Err(GpuDomainError::Walk(GmmuWalkFault::Unmapped { .. }))
    ) {
        return Err("hostile out-of-bounds VA did not fault");
    }
    let fault_rec = dom
        .isolate_faulting_client(c.client_c, c.tok_c, true)
        .map_err(|_| "isolate client C")?;
    if fault_rec.siblings_preserved != 2
        || fault_rec.leaked_table_pages != 0
        || fault_rec.reclaimed_phys_bytes != 2 * MIB
        || fault_rec.tlb_invalidate_words.2 != TURING_MMU_INVALIDATE_PDB_CMD
    {
        return Err("fault isolation receipt mismatch");
    }
    if !matches!(
        dom.create_client_vas(c.client_c, "respawn", GpuClientQuota::default()),
        Err(GpuDomainError::ClientQuarantined(_))
    ) {
        return Err("quarantined client C was allowed to respawn");
    }
    if dom
        .submit_channel(
            c.client_c,
            c.ch_c,
            &[(h_c.gpu_va, 4096, GpuAccessKind::Write)],
        )
        .is_ok()
    {
        return Err("killed client C channel remained callable");
    }
    // Siblings A and B stay 100% operational.
    dom.submit_channel(c.client_a, c.ch_a, &[(VA_2M, 4096, GpuAccessKind::Write)])
        .map_err(|_| "sibling A broken after C fault")?;
    dom.submit_channel(c.client_b, c.ch_b, &[(VA_2M, 4096, GpuAccessKind::Write)])
        .map_err(|_| "sibling B broken after C fault")?;

    let ra = dom
        .destroy_client_vas(c.client_a, c.tok_a)
        .map_err(|_| "destroy A")?;
    let rb = dom
        .destroy_client_vas(c.client_b, c.tok_b)
        .map_err(|_| "destroy B")?;
    if ra.leaked_table_pages != 0 || rb.leaked_table_pages != 0 {
        return Err("table leak on A/B destroy");
    }
    Ok(fault_rec.siblings_preserved)
}

fn verify_stress_cycles(dom: &mut PerClientGpuVasDomain) -> Result<(), &'static str> {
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
    Ok(())
}

fn run_selftest_inner() -> Result<String, &'static str> {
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
    let clients = SelftestClients {
        client_a,
        client_b,
        client_c,
        tok_a,
        tok_b,
        tok_c,
        ch_a,
        ch_b,
        ch_c,
    };

    let (h_a_4k, span_a_4k) = verify_disjoint_walks(&mut dom, &clients)?;
    verify_ro_export_and_revoke(&mut dom, &clients, h_a_4k)?;
    let adversarial_denied = verify_adversarial_and_quotas(&mut dom, &clients, span_a_4k)?;
    let siblings_preserved = verify_fault_quarantine_and_teardown(&mut dom, &clients)?;
    verify_stress_cycles(&mut dom)?;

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
        siblings_preserved,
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
