use cranos_runtime::backdrop_effect::{
    BackdropClientId, BackdropEffectSpec, BackdropGrant, BackdropRejectReason,
    ValidatedBackdropEffect,
};
use cranos_runtime::focus_contract::HostWindowId;

use super::globals::STATE;

#[allow(dead_code)]
pub(in super::super) fn grant_backdrop_capability(grant: BackdropGrant) {
    let mut st = STATE.lock();
    st.backdrop_grants.grant(grant);
    if let Some(ref mut scene) = st.scene {
        scene.grant_backdrop(grant);
    }
}

#[allow(dead_code)]
pub(in super::super) fn revoke_backdrop_capability(client_id: BackdropClientId) -> u64 {
    let mut st = STATE.lock();
    let _ = st.backdrop_grants.revoke(client_id);
    if let Some(ref mut scene) = st.scene {
        let freed = scene.revoke_backdrop(client_id);
        if freed > 0 {
            st.backdrop_client_reclaims += 1;
        }
        freed
    } else {
        0
    }
}

#[allow(dead_code)]
pub(in super::super) fn reclaim_dead_backdrop_client(client_id: BackdropClientId) -> u64 {
    let mut st = STATE.lock();
    let _ = st.backdrop_grants.revoke(client_id);
    if let Some(ref mut scene) = st.scene {
        let freed = scene.on_client_died(client_id);
        if freed > 0 {
            st.backdrop_client_reclaims += 1;
        }
        freed
    } else {
        0
    }
}

#[allow(dead_code)]
pub(in super::super) fn set_window_protected(host_id: HostWindowId, protected: bool) {
    let mut st = STATE.lock();
    if protected {
        if !st.protected_windows.contains(&host_id) {
            st.protected_windows.push(host_id);
        }
    } else {
        st.protected_windows.retain(|&id| id != host_id);
    }
    if let Some(ref mut scene) = st.scene {
        let _ = scene.set_window_protected(host_id, protected);
    }
}

#[allow(dead_code)]
pub(in super::super) fn configure_window_backdrop(
    host_id: HostWindowId,
    spec: BackdropEffectSpec,
) -> Result<ValidatedBackdropEffect, BackdropRejectReason> {
    let mut st = STATE.lock();
    let Some(ref mut scene) = st.scene else {
        st.backdrop_denied_requests += 1;
        return Err(BackdropRejectReason::UnknownWindow);
    };
    let res = scene.set_window_backdrop_effect(host_id, spec);
    if res.is_err() {
        st.backdrop_denied_requests += 1;
    }
    res
}
