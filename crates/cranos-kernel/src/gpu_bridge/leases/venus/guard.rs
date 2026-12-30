use cranos_runtime::gpu_service::ClientGrant;
use cranos_runtime::venus_bridge::GuestNptAction;

use super::super::super::card_rpc::{close_client_actions, release_client_ref_for};
use super::super::super::display::confirm_guest_npt_unmapped;

pub(in crate::gpu_bridge) struct AcquireGuard {
    pub(in crate::gpu_bridge) active: bool,
    pub(in crate::gpu_bridge) instance_id: u64,
    pub(in crate::gpu_bridge) grant: Option<ClientGrant>,
}

impl AcquireGuard {
    pub(in crate::gpu_bridge) fn disarm(&mut self) {
        self.active = false;
        self.grant = None;
    }
}

impl Drop for AcquireGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        if let Some(grant) = self.grant.take() {
            let unmaps = close_client_actions(grant);
            for action in unmaps {
                if let GuestNptAction::Unmap { revocation_id, .. } = action {
                    confirm_guest_npt_unmapped(revocation_id);
                }
            }
        }
        release_client_ref_for(self.instance_id);
    }
}
