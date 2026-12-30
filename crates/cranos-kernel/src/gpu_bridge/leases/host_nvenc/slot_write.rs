use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::host_nvenc::write_scatter_gather_rows;

use super::super::super::state::{HOST_SLOT_ACTIVE_WRITERS, ServiceState, lock_state};

/// Copies packed linear pixel rows into a pinned WB host NVENC slot without holding `GPU_SERVICE`
/// during the copy, guaranteeing writer revocation before `FREE_HOST_SLOT` and before VM RAM
/// reclamation.
pub fn host_nvenc_write_slot_rows(
    channel: usize,
    slot_id: u32,
    src_row_bytes: usize,
    src_stride: usize,
    src: &[u8],
) -> Result<(), String> {
    let mapping = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) if svc.service_vm_alive && !svc.stopping => {
                let mapping = svc.host_nvenc.begin_slot_write(channel, slot_id)?;
                HOST_SLOT_ACTIVE_WRITERS.fetch_add(1, Ordering::SeqCst);
                mapping
            }
            _ => {
                return Err(String::from(
                    "GPU-service micro-VM unavailable for host slot write",
                ));
            }
        }
    };

    struct WriterReleaseGuard {
        channel: usize,
        slot_id: u32,
        slot_generation: u64,
    }
    impl Drop for WriterReleaseGuard {
        fn drop(&mut self) {
            if let ServiceState::Active(svc) = &mut *lock_state() {
                svc.host_nvenc
                    .end_slot_write(self.channel, self.slot_id, self.slot_generation);
            }
            HOST_SLOT_ACTIVE_WRITERS.fetch_sub(1, Ordering::Release);
        }
    }
    let _release = WriterReleaseGuard {
        channel: mapping.channel,
        slot_id: mapping.slot_id,
        slot_generation: mapping.slot_generation,
    };

    write_scatter_gather_rows(
        &mapping.host_ranges,
        mapping.pitch_bytes,
        mapping.height,
        src_row_bytes,
        src_stride,
        src,
        |phys_addr, chunk| {
            // SAFETY: `validate_host_slot_pfn_runs` verified every range lies inside identity-mapped
            // WB GPU-service RAM, `_release` keeps `HOST_SLOT_ACTIVE_WRITERS >= 1` so VM RAM cannot
            // be reclaimed until this copy completes, and `begin_slot_write` enforces exclusive
            // write access while no encode/free is active on this slot.
            unsafe {
                core::ptr::copy_nonoverlapping(chunk.as_ptr(), phys_addr as *mut u8, chunk.len());
            }
        },
    )
}
