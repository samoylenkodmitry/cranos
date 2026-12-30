use alloc::vec::Vec;

use cranos_runtime::gpu_service::{ClientGrant, ShmWindow};
use cranos_runtime::npt_plan::NptDiff;
use cranos_runtime::venus_bridge::GuestNptAction;

use crate::npt::NptTable;

use super::super::super::card_rpc::release_client_ref_for;
use super::super::super::display::{confirm_guest_npt_unmapped, quarantine_guest_npt_unmap};
use super::super::super::parking;
use super::super::super::state::VenusGuestInfo;

/// RAII lease representing one isolated Linux app guest connected to the GPU-service micro-VM.
///
/// Must be declared BEFORE the app guest's `NptTable` so even if the guest future is cancelled
/// mid-flight, its `NptTable` drops first (guaranteeing the guest can never re-enter `VMRUN`)
/// before [`VenusClientLease::drop`] closes the client and decrements the service refcount.
pub struct VenusClientLease {
    pub(in crate::gpu_bridge) grant: ClientGrant,
    pub(in crate::gpu_bridge) instance_id: u64,
    pub(in crate::gpu_bridge) shm: ShmWindow,
    pub(in crate::gpu_bridge) nvenc: bool,
    pub(in crate::gpu_bridge) vrbus: bool,
    pub(in crate::gpu_bridge) kept: bool,
    pub(in crate::gpu_bridge) detached: bool,
}

impl VenusClientLease {
    pub const fn grant(&self) -> ClientGrant {
        self.grant
    }

    pub const fn shm(&self) -> ShmWindow {
        self.shm
    }

    pub const fn nvenc_enabled(&self) -> bool {
        self.nvenc
    }

    pub const fn vrbus_enabled(&self) -> bool {
        self.vrbus
    }

    pub const fn guest_info(&self) -> VenusGuestInfo {
        VenusGuestInfo {
            grant: self.grant,
            nvenc: self.nvenc,
            vrbus: self.vrbus,
            kept: self.kept,
        }
    }

    /// Explicitly unmaps all active Venus blobs from `npt`, flushes the guest TLB, confirms (or
    /// quarantines) every revocation, closes the client in the GPU-service VM, and decrements the
    /// active client refcount (stopping the GPU-service VM when the last client exits).
    pub fn detach_with_npt(&mut self, npt: &mut NptTable, mut flush_tlb: impl FnMut()) {
        if self.detached {
            return;
        }
        self.detached = true;
        let (unmaps, stays) = parking::leave(self.grant);
        let mut diff: Option<NptDiff> = None;
        for action in unmaps {
            if let GuestNptAction::Unmap {
                revocation_id,
                guest_range,
            } = action
            {
                let d = diff.get_or_insert_with(|| NptDiff {
                    unmap_guest_ranges: Vec::with_capacity(1),
                    map_spans: Vec::new(),
                });
                d.unmap_guest_ranges.clear();
                d.unmap_guest_ranges.push(guest_range);
                if npt.apply_diff(d, &mut flush_tlb).is_ok() {
                    confirm_guest_npt_unmapped(revocation_id);
                } else {
                    quarantine_guest_npt_unmap(revocation_id);
                }
            }
        }
        if !stays {
            release_client_ref_for(self.instance_id);
        }
    }
}

impl Drop for VenusClientLease {
    fn drop(&mut self) {
        if self.detached {
            return;
        }
        self.detached = true;
        // Cancellation path: guest NptTable has already dropped while guest is halted.
        let (unmaps, stays) = parking::leave(self.grant);
        for action in unmaps {
            if let GuestNptAction::Unmap { revocation_id, .. } = action {
                confirm_guest_npt_unmapped(revocation_id);
            }
        }
        if !stays {
            release_client_ref_for(self.instance_id);
        }
    }
}
