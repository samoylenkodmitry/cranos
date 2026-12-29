use alloc::string::String;

use cranos_runtime::kernel_system_ui_vr_host_hotpath::format_vr_approved_notice;
use cranvr_proto::identity::format_code;
use cranvr_proto::message::RejectReason;

use crate::{cpu, vr_captures};

use super::super::state::Ipv4Outbox;
use super::poll::{flush_ipv4_outbox, with_host};

/// Approves a pending Quest 3 pairing request (if `expected_code` is provided, verifies exact
/// match), persists the headset public key to ESP FAT32, and starts streaming immediately.
pub fn approve_pending_pairing(expected_code: Option<u32>) -> Result<String, String> {
    let now_ns = cpu::now_nanos();
    let mut outbox = Ipv4Outbox::new();
    let res = with_host(|st| {
        let Some(sess) = st.session.as_mut() else {
            return Err(String::from("No headset awaiting approval."));
        };
        let Some(pending) = sess.pending_approval.take() else {
            return Err(String::from("No pending pairing code."));
        };
        if let Some(code) = expected_code
            && code != pending.code
        {
            sess.pending_approval = Some(pending);
            return Err(String::from("Pairing code does not match."));
        }
        if !st.paired_keys.contains(&pending.client_key) {
            st.paired_keys.push(pending.client_key);
            vr_captures::save_paired_keys(&st.paired_keys);
        }
        let code_str = format_code(pending.code);
        let msg = format_vr_approved_notice(&pending.caps.name, &code_str);
        st.accept_authenticated_session(pending.caps, now_ns, &mut outbox);
        st.flush_usb_tx();
        Ok(msg)
    });
    // NOTE: when invoked from HTTP inside `NET_STATE`, the outbox flush must happen outside
    // `NET_STATE`, so `approve_pending_pairing` is invoked from `PendingHttpAction` on BSP!
    flush_ipv4_outbox(&mut outbox);
    res
}

/// Denies a pending Quest 3 pairing request and closes the connection.
pub fn deny_pending_pairing() -> Result<String, String> {
    let now_ns = cpu::now_nanos();
    let mut outbox = Ipv4Outbox::new();
    let res = with_host(|st| {
        let mut out_tcp = core::mem::take(&mut st.tcp_scratch);
        out_tcp.clear();
        let transport = {
            let Some(sess) = st.session.as_mut() else {
                st.reclaim_tcp_scratch(out_tcp);
                return Err(String::from("No headset awaiting approval."));
            };
            if sess.pending_approval.is_none() {
                st.reclaim_tcp_scratch(out_tcp);
                return Err(String::from("No pending pairing code."));
            }
            sess.core.reject(RejectReason::Denied, &mut out_tcp);
            sess.transport
        };
        st.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, &mut outbox);
        st.reclaim_tcp_scratch(out_tcp);
        st.teardown_session("pairing denied by user", now_ns, &mut outbox);
        st.flush_usb_tx();
        Ok(String::from("Denied pending headset pairing."))
    });
    flush_ipv4_outbox(&mut outbox);
    res
}
