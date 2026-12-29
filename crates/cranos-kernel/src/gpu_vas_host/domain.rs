use alloc::string::String;
use core::fmt::Write;

use crate::sync::SpinMutex;
use cranos_runtime::gpu_vas::{
    ClientTeardownReceipt, GpuClientId, GpuClientQuota, GpuDomainError, GpuVasConfig, GpuVasToken,
    PerClientGpuVasDomain,
};

pub(super) const KIB: u64 = 1024;
pub(super) const MIB: u64 = 1024 * 1024;
pub(super) const KERNEL_GMMU_TABLE_POOL_BASE: u64 = 0x0400_0000;
pub(super) const KERNEL_GMMU_TABLE_POOL_PAGES: usize = 512;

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
) -> Result<ClientTeardownReceipt, GpuDomainError> {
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
