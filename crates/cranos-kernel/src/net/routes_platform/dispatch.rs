use super::super::stack::NetStack;
use cranos_net::http::HttpRequestContext;

impl NetStack {
    pub(in crate::net) fn try_dispatch_platform(
        &mut self,
        conn_idx: usize,
        ctx: HttpRequestContext<'_>,
    ) -> bool {
        self.try_dispatch_boot_clipboard_apps(conn_idx, &ctx)
            || self.try_dispatch_runtime_security(conn_idx, &ctx)
            || self.try_dispatch_drivers_dev(conn_idx, &ctx)
            || self.try_dispatch_vtx_probes(conn_idx, &ctx)
            || self.try_dispatch_usb_adb_remote(conn_idx, &ctx)
            || self.try_dispatch_vm_gpu_iommu(conn_idx, &ctx)
    }
}
