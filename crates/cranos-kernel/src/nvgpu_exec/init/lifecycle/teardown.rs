use crate::nvgpu;
use cranos_runtime::gpu_vas::GpuClientId;

use super::super::super::mmu::{PRIV_ROOT, USER_ROOT, flush_tlb_for_pdb};
use super::super::super::state::{COMPUTE, ComputeBackend, with_vas_manager};
use super::super::gsp_ctx::unset_page_dir;

pub fn teardown() {
    crate::nvgpu_card::set_compute_paused(false);
    if let Some(st) = unsafe { (*core::ptr::addr_of_mut!(COMPUTE)).take() } {
        match st.backend {
            ComputeBackend::Native(n) => {
                if let Some(tok) = n.domain_token {
                    let _ = crate::gpu_vas_host::destroy_client_vas(GpuClientId(1), tok);
                }
                if let Some(vas_id) = n.vas_id {
                    flush_tlb_for_pdb(n.bar0, n.mmu.root.vram_paddr, false);
                    with_vas_manager(|mgr| {
                        let _ = mgr.destroy_vas(vas_id);
                    });
                }
                unset_page_dir(USER_ROOT, n.user_dev, n.user_vas);
                let _ = nvgpu::rpc_free_client(USER_ROOT);
                let _ = nvgpu::rpc_free_client(PRIV_ROOT);
            }
            ComputeBackend::Shared(s) => s.teardown(),
        }
    }
}
