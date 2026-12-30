use alloc::borrow::Cow;
use alloc::string::String;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::crandesk_wire::InputAction;
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::assign_str_reusing_capacity;
use cranvr_proto::wire::{KIND_CONTROL, PacketBuf};

use crate::embedded_apps::{self, EmbeddedAppRegistration};
use crate::net;

use super::super::discovery::{execute_launch_usb_android, execute_scan, poll_discovery};
use super::super::session::{poll_session, start_connect, tear_down_session};
use super::super::ui::mount;
use super::store::{CranDeskState, STATE, bump_rev};
use super::types::{PendingAction, SessionPhase};

static REGISTERED: AtomicBool = AtomicBool::new(false);

/// Registers the preinstalled `CranDesk` app inside [`embedded_apps`].
pub fn register() {
    if REGISTERED.swap(true, Ordering::AcqRel) {
        return;
    }
    embedded_apps::register(EmbeddedAppRegistration {
        id: "crandesk",
        label: "CranDesk",
        init: on_init,
        mount,
        on_launch: Some(on_launch),
        on_screenshot: None,
    });
}

fn on_init() {
    let mut st = STATE.lock();
    assign_str_reusing_capacity(
        &mut st.status,
        "Ready for direct LAN discovery & USB Android host",
    );
}

fn on_launch() {
    {
        let mut st = STATE.lock();
        st.window_open = true;
        st.pending_actions.push_back(PendingAction::Scan);
    }
    bump_rev();
}

pub(in crate::crandesk_app) fn close_window() {
    {
        let mut st = STATE.lock();
        st.window_open = false;
        st.pending_actions.push_back(PendingAction::Disconnect);
    }
    bump_rev();
}

pub(in crate::crandesk_app) fn toggle_sharing() {
    {
        let mut st = STATE.lock();
        st.sharing = !st.sharing;
        let msg = if st.sharing {
            "Sharing discovery active on UDP 9970"
        } else {
            "Discovery paused"
        };
        assign_str_reusing_capacity(&mut st.status, msg);
    }
    bump_rev();
}

pub(in crate::crandesk_app) fn queue_action(action: PendingAction) {
    STATE.lock().pending_actions.push_back(action);
    bump_rev();
}

pub(in crate::crandesk_app) fn queue_input(action: InputAction, reliable: bool) {
    let mut st = STATE.lock();
    if st.session.is_none() {
        return;
    }
    if st.pending_inputs.len() >= 128 {
        // Coalesce stale pointer moves under heavy motion rather than dropping clicks/keys.
        if matches!(action, InputAction::PointerMoveAbs { .. }) {
            return;
        }
        st.pending_inputs.pop_front();
    }
    st.pending_inputs.push_back((action, reliable));
}

pub(in crate::crandesk_app) fn trigger_scan() {
    queue_action(PendingAction::Scan);
}

pub(in crate::crandesk_app) fn connect_peer(ip: [u8; 4], port: u16, name: String) {
    queue_action(PendingAction::Connect { ip, port, name });
}

pub(in crate::crandesk_app) fn disconnect() {
    queue_action(PendingAction::Disconnect);
}

pub(in crate::crandesk_app) fn launch_usb_android() {
    queue_action(PendingAction::LaunchUsbAndroid);
}

/// Polls bare-metal discovery UDP `:9970` and any active encrypted CranDesk viewer session
/// on the BSP loop (near-zero cost when idle, strictly non-blocking).
pub fn poll() {
    if !net::is_ready() {
        return;
    }

    // 1. Execute at most one queued UI action outside STATE lock.
    let next_action = STATE.lock().pending_actions.pop_front();
    if let Some(action) = next_action {
        match action {
            PendingAction::Scan => execute_scan(),
            PendingAction::Connect { ip, port, name } => start_connect(ip, port, name),
            PendingAction::Disconnect => tear_down_session(Some(Cow::Borrowed("Disconnected"))),
            PendingAction::RequestKeyframe => {
                let mut st = STATE.lock();
                let CranDeskState {
                    ref mut session,
                    ref mut pbuf,
                    ref mut pkt_pool,
                    ref mut pending_tcp_tx,
                    ..
                } = *st;
                if let Some(sess) = session.as_mut()
                    && let SessionPhase::Active(active) = &mut sess.phase
                    && active.ready
                {
                    let pbuf = pbuf.get_or_insert_with(PacketBuf::new);
                    let body = pbuf.begin(KIND_CONTROL);
                    body.push(7); // ControlMsg::RequestKeyFrame
                    if let Ok(framed) = active.tcp_tx.seal(pbuf) {
                        pending_tcp_tx.push_back(pkt_pool.take_copy(framed));
                    }
                }
            }
            PendingAction::LaunchUsbAndroid => execute_launch_usb_android(),
        }
    }

    // 2. Poll LAN discovery & peer gossip on UDP :9970.
    poll_discovery();

    // 3. Poll active viewer session (connect future, handshake, TCP control, UDP tiles/input).
    poll_session();
}
