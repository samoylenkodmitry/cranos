use super::super::super::stack::NetStack;
use cranos_net::http::HttpRequestContext;

impl NetStack {
    pub(in super::super) fn try_dispatch_gpu_wgpu(
        &mut self,
        conn_idx: usize,
        ctx: HttpRequestContext<'_>,
    ) -> bool {
        self.try_dispatch_gpu_wgpu_shaders(conn_idx, ctx)
            || self.try_dispatch_gpu_wgpu_probes(conn_idx, ctx)
    }
}
