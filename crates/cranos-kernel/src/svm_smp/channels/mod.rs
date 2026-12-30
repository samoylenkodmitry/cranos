// Inter-vCPU IRQ notification state, synchronous BSP hypercall proxy, and pooled VFS polling.

mod notify;
mod pooled_vfs;
mod proxy;

pub(super) use notify::{VcpuNotify, wake_vcpu_mask};
pub(super) use pooled_vfs::{BspPendingVfs, poll_pooled_vfs};
pub(super) use proxy::{BspVmProxy, ProxyRequest};
