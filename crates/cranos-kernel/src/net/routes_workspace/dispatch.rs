use super::super::stack::NetStack;
use cranos_net::http::HttpRequestContext;

impl NetStack {
    pub(in crate::net) fn try_dispatch_workspace(
        &mut self,
        conn_idx: usize,
        ctx: HttpRequestContext<'_>,
    ) -> bool {
        self.try_dispatch_gpu_display(conn_idx, &ctx)
            || self.try_dispatch_ram_sandbox(conn_idx, &ctx)
            || self.try_dispatch_personal_vfs(conn_idx, &ctx)
            || self.try_dispatch_power_sys(conn_idx, &ctx)
            || self.try_dispatch_search_zim(conn_idx, &ctx)
            || self.try_dispatch_desktop_storage(conn_idx, &ctx)
    }
}
