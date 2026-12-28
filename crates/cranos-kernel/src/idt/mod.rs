mod dispatch;
mod fx;
mod irq;
mod recovery;
mod ring3;
mod stubs;
mod table;

pub use cranos_x86::idt::FaultInfo;
pub use fx::init_simd;
pub use irq::{
    AP_SVM_WAKE_VECTOR, DRIVER_MSI_VECTOR_BASE, DRIVER_MSI_VECTOR_COUNT, GPU_MSI_VECTOR_BASE,
    GPU_MSI_VECTOR_COUNT, NET_RX_IRQ_VECTOR, clear_driver_msi_slot, clear_gpu_msi_pending,
    has_gpu_msi_pending, has_net_rx_irq_pending, net_rx_irq_total, peek_driver_msi_count,
    take_driver_msi_count, take_gpu_msi_pending, take_gpu_msi_slot, take_net_rx_irq_pending,
};
pub(crate) use recovery::{
    arm_recovery_ownership_probe, finish_recovery_ownership_probe,
    probe_non_owner_recovery_on_current_core,
};
pub use recovery::{safe_rdmsr_local, try_call_u64};
pub use ring3::{SliceStop, UserContext, try_call_ring3};
pub use table::{init, load};
