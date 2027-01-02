use crate::nvgpu;
use crate::{cpu, kprintln};
use alloc::string::String;
use cranos_runtime::gpu_vas::GpuVasId;
use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::{
    NvexecDebugVaSummary, write_nvexec_debug_va_summary_into,
};

use super::super::mmu::{
    CMD_PERF_BOOST, CMD_PERF_GET_CURRENT_PSTATE, PERF_BOOST_DURATION_SECS, PERF_BOOST_FLAGS_CLEAR,
    PERF_BOOST_FLAGS_MAX, PERF_BOOST_REFRESH_NS, USER_ROOT, rd32_le, wr32_le,
};
use super::super::state::{ComputeBackend, ComputeState, with_vas_manager};

impl ComputeState {
    pub fn debug_va_summary(&self) -> String {
        match &self.backend {
            ComputeBackend::Native(n) => {
                let s = with_vas_manager(|mgr| mgr.summary());
                let mut out = String::with_capacity(112);
                write_nvexec_debug_va_summary_into(
                    NvexecDebugVaSummary {
                        root_pdb: n.mmu.root.vram_paddr,
                        vas_id_raw: n.vas_id.map(GpuVasId::raw),
                        active_vases: s.active_vases,
                        total_active_mappings: s.total_active_mappings,
                        pending_tlb_tickets: s.pending_tlb_tickets,
                    },
                    &mut out,
                );
                out
            }
            ComputeBackend::Shared(s) => s.debug_va_summary(),
        }
    }

    pub fn set_perf_boost(&mut self, active: bool) {
        let ComputeBackend::Native(n) = &mut self.backend else {
            return;
        };
        let now = cpu::now_nanos();
        if active {
            if n.boost_active && now.saturating_sub(n.boost_refresh_ns) < PERF_BOOST_REFRESH_NS {
                return;
            }
            let mut boost_p = [0u8; 8];
            wr32_le(&mut boost_p, 0, PERF_BOOST_FLAGS_MAX);
            wr32_le(&mut boost_p, 4, PERF_BOOST_DURATION_SECS);
            if let Err(e) =
                nvgpu::rpc_rm_control(USER_ROOT, n.user_subdev, CMD_PERF_BOOST, &boost_p)
            {
                kprintln!("[nvgpu] warn: PERF_BOOST set failed: {}", e);
                return;
            }
            n.boost_active = true;
            n.boost_refresh_ns = now;
        } else if n.boost_active {
            let mut boost_p = [0u8; 8];
            wr32_le(&mut boost_p, 0, PERF_BOOST_FLAGS_CLEAR);
            wr32_le(&mut boost_p, 4, 0);
            if let Err(e) =
                nvgpu::rpc_rm_control(USER_ROOT, n.user_subdev, CMD_PERF_BOOST, &boost_p)
            {
                kprintln!("[nvgpu] warn: PERF_BOOST clear failed: {}", e);
            }
            n.boost_active = false;
            n.boost_refresh_ns = 0;
        }
    }

    pub fn query_pstate(&self) -> u32 {
        let Ok(n) = self.native() else {
            return 0xFFFF_FFFF;
        };
        let req = [0u8; 4];
        match nvgpu::rpc_rm_control(USER_ROOT, n.user_subdev, CMD_PERF_GET_CURRENT_PSTATE, &req) {
            Ok(r) if r.len() >= 4 => rd32_le(&r, 0),
            _ => 0xFFFF_FFFF,
        }
    }
}
