use cranos_runtime::gpu_vas::{
    GmmuWalkFault, GpuAccessKind, GpuChannelHandle, GpuClientId, GpuDomainError, GpuMapFlags,
    GpuMemAperture, GpuPageSize, GpuPhysSpan, GpuVasError, GpuVasHandle, GpuVasToken,
    PerClientGpuVasDomain,
};

use super::domain::{KIB, MIB};

pub(super) const VA_4K: u64 = 0x0010_4000_0000;
pub(super) const VA_64K: u64 = 0x0010_5000_0000;
pub(super) const VA_2M: u64 = 0x0010_6000_0000;

pub(super) struct SelftestClients {
    pub(super) client_a: GpuClientId,
    pub(super) client_b: GpuClientId,
    pub(super) client_c: GpuClientId,
    pub(super) tok_a: GpuVasToken,
    pub(super) tok_b: GpuVasToken,
    pub(super) tok_c: GpuVasToken,
    pub(super) ch_a: GpuChannelHandle,
    pub(super) ch_b: GpuChannelHandle,
    pub(super) ch_c: GpuChannelHandle,
}

pub(super) fn verify_disjoint_walks(
    dom: &mut PerClientGpuVasDomain,
    c: &SelftestClients,
) -> Result<(GpuVasHandle, GpuPhysSpan), &'static str> {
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
            c.client_a,
            c.tok_a,
            VA_4K,
            span_a_4k,
            GpuPageSize::Page4K,
            GpuMapFlags::read_write(0x00),
            false,
        )
        .map_err(|_| "map A 4K")?;
    let _h_b_4k = dom
        .map_fixed(
            c.client_b,
            c.tok_b,
            VA_4K,
            span_b_4k,
            GpuPageSize::Page4K,
            GpuMapFlags::read_only(0x06),
            false,
        )
        .map_err(|_| "map B 4K")?;
    let _h_a_64k = dom
        .map_fixed(
            c.client_a,
            c.tok_a,
            VA_64K,
            span_a_64k,
            GpuPageSize::Page64K,
            GpuMapFlags::read_write(0x06),
            false,
        )
        .map_err(|_| "map A 64K")?;
    let _h_b_64k = dom
        .map_fixed(
            c.client_b,
            c.tok_b,
            VA_64K,
            span_b_64k,
            GpuPageSize::Page64K,
            GpuMapFlags::read_write(0x00),
            false,
        )
        .map_err(|_| "map B 64K")?;
    let _h_a_2m = dom
        .map_fixed(
            c.client_a,
            c.tok_a,
            VA_2M,
            span_a_2m,
            GpuPageSize::Page2M,
            GpuMapFlags::read_write(0x00),
            false,
        )
        .map_err(|_| "map A 2M")?;
    let _h_b_2m = dom
        .map_fixed(
            c.client_b,
            c.tok_b,
            VA_2M,
            span_b_2m,
            GpuPageSize::Page2M,
            GpuMapFlags::read_write(0x00),
            false,
        )
        .map_err(|_| "map B 2M")?;

    let wa_4k = dom
        .walk_client_va(c.client_a, c.tok_a, VA_4K + 0x1234, GpuAccessKind::Write)
        .map_err(|_| "walk A 4K")?;
    let wb_4k = dom
        .walk_client_va(c.client_b, c.tok_b, VA_4K + 0x1234, GpuAccessKind::Read)
        .map_err(|_| "walk B 4K")?;
    let wa_64k = dom
        .walk_client_va(c.client_a, c.tok_a, VA_64K + 0x1_0400, GpuAccessKind::Write)
        .map_err(|_| "walk A 64K")?;
    let wb_64k = dom
        .walk_client_va(c.client_b, c.tok_b, VA_64K + 0x1_0400, GpuAccessKind::Write)
        .map_err(|_| "walk B 64K")?;
    let wa_2m = dom
        .walk_client_va(c.client_a, c.tok_a, VA_2M + 0x05_0080, GpuAccessKind::Write)
        .map_err(|_| "walk A 2M")?;
    let wb_2m = dom
        .walk_client_va(c.client_b, c.tok_b, VA_2M + 0x05_0080, GpuAccessKind::Write)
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
        dom.walk_client_va(c.client_b, c.tok_b, VA_4K + 0x100, GpuAccessKind::Write),
        Err(GpuDomainError::Walk(GmmuWalkFault::WriteToReadOnly { .. }))
    ) {
        return Err("RO PTE write was not trapped by GMMU walk");
    }
    Ok((h_a_4k, span_a_4k))
}

pub(super) fn verify_ro_export_and_revoke(
    dom: &mut PerClientGpuVasDomain,
    c: &SelftestClients,
    h_a_4k: GpuVasHandle,
) -> Result<(), &'static str> {
    // 2. Explicit revocable RO scanout export/import + writable/unauthorized denial.
    let ro_span =
        GpuPhysSpan::new(GpuMemAperture::Vram, 0x3000_0000, 64 * KIB).map_err(|_| "ro span")?;
    let h_a_ro = dom
        .map_auto(
            c.client_a,
            c.tok_a,
            ro_span,
            GpuPageSize::Page64K,
            GpuMapFlags::read_only(0x06),
            true,
        )
        .map_err(|_| "map A ro")?;
    if !matches!(
        dom.export_ro_surface(c.client_a, c.tok_a, h_a_4k, c.client_b),
        Err(GpuDomainError::ExportRequiresReadOnly)
    ) {
        return Err("writable surface export was not rejected");
    }
    let grant = dom
        .export_ro_surface(c.client_a, c.tok_a, h_a_ro, c.client_b)
        .map_err(|_| "export ro surface")?;
    if !matches!(
        dom.import_ro_surface(c.client_c, c.tok_c, grant),
        Err(GpuDomainError::UnauthorizedImporter { .. })
    ) {
        return Err("unauthorized 3rd-client import was not rejected");
    }
    let imp_b = dom
        .import_ro_surface(c.client_b, c.tok_b, grant)
        .map_err(|_| "import ro surface")?;
    let imp_walk = dom
        .submit_channel(
            c.client_b,
            c.ch_b,
            &[(imp_b.gpu_va, 4096, GpuAccessKind::Read)],
        )
        .map_err(|_| "read imported ro")?;
    if imp_walk[0].phys_addr != ro_span.phys_base || !imp_walk[0].read_only {
        return Err("imported RO surface translation mismatch");
    }
    if !matches!(
        dom.submit_channel(
            c.client_b,
            c.ch_b,
            &[(imp_b.gpu_va, 4096, GpuAccessKind::Write)]
        ),
        Err(GpuDomainError::Vas(GpuVasError::WriteToReadOnly { .. }))
    ) {
        return Err("write to imported RO surface was not denied");
    }
    if !dom
        .revoke_export(c.client_a, grant)
        .map_err(|_| "revoke export")?
    {
        return Err("revoke_export returned false");
    }
    if !matches!(
        dom.walk_client_va(c.client_b, c.tok_b, imp_b.gpu_va, GpuAccessKind::Read),
        Err(GpuDomainError::Walk(GmmuWalkFault::Unmapped { .. }))
    ) {
        return Err("revoked export remained mapped");
    }
    Ok(())
}
