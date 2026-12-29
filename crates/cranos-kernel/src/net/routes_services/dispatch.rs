use super::super::stack::NetStack;
use cranos_net::http::HttpRequestContext;

impl NetStack {
    pub(in crate::net) fn try_dispatch_services(
        &mut self,
        conn_idx: usize,
        ctx: HttpRequestContext<'_>,
    ) -> bool {
        self.try_dispatch_policies_storage(conn_idx, &ctx)
            || self.try_dispatch_zygote_apps(conn_idx, &ctx)
            || self.try_dispatch_vm_snapshots(conn_idx, &ctx)
            || self.try_dispatch_vulkan_audio(conn_idx, &ctx)
            || self.try_dispatch_openai_config(conn_idx, &ctx)
            || self.try_dispatch_vr_captures(conn_idx, &ctx)
            || self.try_dispatch_vr_host_desktop(conn_idx, &ctx)
    }
}
