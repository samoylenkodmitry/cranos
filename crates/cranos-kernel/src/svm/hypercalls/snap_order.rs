use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::close_wait::{Order, SaveOrder};

pub(in crate::svm) static SINGLE_VCPU_SNAP_SURFACE: AtomicU64 = AtomicU64::new(0);
pub(in crate::svm) static SINGLE_VCPU_SAVE_ORDER: SaveOrder = SaveOrder::new();

pub(crate) fn give_order(surface_id: u64, order: Order) -> bool {
    save_order(surface_id)
        .inspect(|save| save.give(order))
        .is_some()
}

pub(crate) fn save_order(surface_id: u64) -> Option<&'static SaveOrder> {
    (active_single_vcpu_surface() == Some(surface_id)).then_some(&SINGLE_VCPU_SAVE_ORDER)
}

pub(crate) fn active_single_vcpu_surface() -> Option<u64> {
    Some(SINGLE_VCPU_SNAP_SURFACE.load(Ordering::Acquire)).filter(|sid| *sid != 0)
}

pub(in crate::svm) struct SingleVcpuSnapGuard(pub(in crate::svm) u64);

impl Drop for SingleVcpuSnapGuard {
    fn drop(&mut self) {
        if self.0 != 0
            && SINGLE_VCPU_SNAP_SURFACE
                .compare_exchange(self.0, 0, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            SINGLE_VCPU_SAVE_ORDER.clear();
        }
    }
}
