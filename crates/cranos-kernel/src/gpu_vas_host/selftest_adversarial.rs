use cranos_runtime::gpu_vas::{
    GpuAccessKind, GpuDomainError, GpuMapFlags, GpuMemAperture, GpuPageSize, GpuPhysSpan,
    GpuVasError, PerClientGpuVasDomain,
};

use super::domain::{KIB, MIB};
use super::selftest_walks::{SelftestClients, VA_4K};

pub(super) fn verify_adversarial_and_quotas(
    dom: &mut PerClientGpuVasDomain,
    c: &SelftestClients,
    span_a_4k: GpuPhysSpan,
) -> Result<u64, &'static str> {
    // 3. 600 adversarial fail-closed probes + quota cap + physical alias conflict.
    let mut priv_flags = GpuMapFlags::read_only(0);
    priv_flags.privileged = true;
    let priv_span =
        GpuPhysSpan::new(GpuMemAperture::Vram, 0x3010_0000, 64 * KIB).map_err(|_| "priv span")?;
    let h_a_priv = dom
        .map_auto(
            c.client_a,
            c.tok_a,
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
            .submit_channel(
                c.client_c,
                c.ch_a,
                &[(VA_4K + off, 4096, GpuAccessKind::Read)],
            )
            .is_err()
        {
            adversarial_denied += 1;
        }
        if dom
            .submit_channel(
                c.client_b,
                c.ch_b,
                &[(VA_4K + off, 4096, GpuAccessKind::Write)],
            )
            .is_err()
        {
            adversarial_denied += 1;
        }
        if dom
            .submit_channel(
                c.client_a,
                c.ch_a,
                &[(h_a_priv.gpu_va + off, 4096, GpuAccessKind::Execute)],
            )
            .is_err()
        {
            adversarial_denied += 1;
        }
        if dom
            .submit_channel(
                c.client_a,
                c.ch_a,
                &[(VA_4K + 12 * KIB, 8 * KIB, GpuAccessKind::Read)],
            )
            .is_err()
        {
            adversarial_denied += 1;
        }
        if dom
            .walk_client_va(c.client_c, c.tok_c, VA_4K + off, GpuAccessKind::Read)
            .is_err()
        {
            adversarial_denied += 1;
        }
        let mut stale = c.tok_a;
        stale.generation += 1 + i;
        if dom
            .walk_client_va(c.client_a, stale, VA_4K, GpuAccessKind::Read)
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
            c.client_a,
            c.tok_a,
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
            c.client_c,
            c.tok_c,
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
    Ok(adversarial_denied)
}
