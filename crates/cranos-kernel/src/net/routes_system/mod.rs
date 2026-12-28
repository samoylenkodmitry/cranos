//! System health, diagnostics, KVM, logs, tools, scripts, filesystem, and GPU/boot endpoints.

mod boot_build;
mod fs_storage;
mod gpu_runtime;
mod gpu_wgpu;
mod health_tools;
mod models_llm;
mod net_input;

use super::stack::NetStack;
use cranos_net::http::HttpRequestContext;

impl NetStack {
    pub(super) fn try_dispatch_system(
        &mut self,
        conn_idx: usize,
        ctx: HttpRequestContext<'_>,
    ) -> bool {
        self.try_dispatch_health_tools(conn_idx, ctx)
            || self.try_dispatch_boot_build(conn_idx, ctx)
            || self.try_dispatch_models_llm(conn_idx, ctx)
            || self.try_dispatch_fs_storage(conn_idx, ctx)
            || self.try_dispatch_net_input(conn_idx, ctx)
            || self.try_dispatch_gpu_runtime(conn_idx, ctx)
            || self.try_dispatch_gpu_wgpu(conn_idx, ctx)
    }
}
