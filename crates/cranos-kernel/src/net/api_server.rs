//! Inbound HTTP/1.1 API server, SSE streaming, deferred action queue, and CranVR TCP/UDP bridge.

use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_net::device::{MAX_VR_EVENTS, VNC_PORT, VR_TCP_MAX_TX_BUF, VrNetEvent};
use cranos_net::http::{
    append_http_response, append_sse_chunk, append_sse_eof, append_sse_headers,
    check_bearer_auth as wire_check_bearer_auth, write_debug_ok_error_into, write_json_error_into,
    write_json_ok_error_into, write_json_ok_error_squote_into, write_serde_error_json_into,
};
use cranos_net::wire::{TCP_ACK, TCP_FIN};
use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::write_net_boot_disk_err_json_into;
use cranos_runtime::net_iface::{IfaceId, LinkKind};
use cranos_runtime::session_end::Goal;

use crate::cpu;

use super::listener::{ApiConn, ApiConnState, ConnKind};
use super::stack::{NET_STATE, NetStack, is_ready, udp_send_batch};

static LISTENERS_ENABLED: AtomicBool = AtomicBool::new(false);

// Read by /vr/status while NET_STATE may already be held. Count local
// acceptance at the NIC, separately from receiver-reported packet loss.
static VR_UDP_ATTEMPTED: AtomicU64 = AtomicU64::new(0);
static VR_UDP_REJECTED: AtomicU64 = AtomicU64::new(0);

/// Enables incoming HTTP API, VNC, and CranVR TCP listeners once deferred storage and
/// interface discovery has finished, while allowing early DHCP and guest egress immediately.
pub fn enable_listeners() {
    LISTENERS_ENABLED.store(true, Ordering::Release);
}

/// See [`crate::session_end::remote`].
pub enum RemoteEnd {
    Begin(Goal),
    /// A restart with the test of the graphics card as its last step.
    TestCard(crate::card_test::Request),
    Cancel,
}

pub enum PendingHttpAction {
    EndSession {
        conn_idx: usize,
        request: RemoteEnd,
    },
    Tool {
        conn_idx: usize,
        name: String,
        payload: String,
        as_llm: bool,
    },
    Script {
        conn_idx: usize,
        code: String,
        arg: Option<String>,
    },
    Sandbox {
        conn_idx: usize,
        code: String,
        a0: u64,
        a1: u64,
        a2: u64,
        a3: u64,
        timeout_ms: u64,
    },
    Pcap {
        conn_idx: usize,
        duration_ms: u64,
    },
    Triage {
        conn_idx: usize,
    },
    Bundle {
        conn_idx: usize,
    },
    BootSlots {
        conn_idx: usize,
        op: crate::boot_slots::HttpOp,
    },
    WarmReboot {
        conn_idx: usize,
        req: crate::warm_handoff::WarmRebootRequest,
    },
    DevKernelOp {
        conn_idx: usize,
        caller: cranos_runtime::dev_loop::DevCaller,
        body: String,
    },
    LoadModel {
        conn_idx: usize,
        selector: String,
        backend: Option<String>,
        fallback: Option<String>,
        open_chat: bool,
    },
    UnloadModel {
        conn_idx: usize,
    },
    DemoMode {
        conn_idx: usize,
        open: bool,
        tab: Option<String>,
        gpu: bool,
    },
    RemoteWindow {
        conn_idx: usize,
        cmd: crate::remote_window::RemoteWindowCmd,
    },
    WebSearch {
        conn_idx: usize,
        query: String,
        limit: usize,
        engine: Option<String>,
    },
    WebFetch {
        conn_idx: usize,
        url: String,
        max_chars: usize,
    },
    SearchIndex {
        conn_idx: usize,
        path: String,
        max_files: usize,
        max_mb: usize,
    },
    SaveCaptures {
        conn_idx: usize,
    },
    StopStorageService {
        conn_idx: usize,
    },
    WriteText {
        conn_idx: usize,
        path: String,
        text: String,
    },
    Files {
        conn_idx: usize,
        action: String,
        path: String,
        dst: Option<String>,
    },
    ZimList {
        conn_idx: usize,
        rescan: bool,
    },
    ListModels {
        conn_idx: usize,
        rescan: bool,
    },
    ZimSearch {
        conn_idx: usize,
        query: String,
        archive: Option<String>,
        mode: Option<String>,
        limit: usize,
    },
    ZimRead {
        conn_idx: usize,
        archive: String,
        path: String,
        max_chars: usize,
        offset: usize,
        raw: bool,
    },
    Desktop {
        conn_idx: usize,
        payload: String,
    },
    DesktopControls {
        conn_idx: usize,
    },
    VrPairApprove {
        conn_idx: usize,
        code: Option<u32>,
    },
    VrPairDeny {
        conn_idx: usize,
    },
    VrSetStream {
        conn_idx: usize,
        payload: String,
    },
    VmSnapshotCapture {
        conn_idx: usize,
        payload: String,
    },
    VmSnapshotRestore {
        conn_idx: usize,
        payload: String,
    },
    VmUefiBoot {
        conn_idx: usize,
        payload: String,
    },
    ConfigStatus {
        conn_idx: usize,
    },
    SystemConfig {
        conn_idx: usize,
        payload: String,
    },
    ContainersConfig {
        conn_idx: usize,
        payload: String,
    },
    IntentsDefault {
        conn_idx: usize,
        payload: String,
    },
    FilesOpen {
        conn_idx: usize,
        payload: String,
    },
    AppSearch {
        conn_idx: usize,
        query: String,
    },
    AppInstall {
        conn_idx: usize,
        payload: String,
    },
    AppInstallStatus {
        conn_idx: usize,
    },
    AppInstallCancel {
        conn_idx: usize,
        payload: String,
    },
    DisplaySetMode {
        conn_idx: usize,
        payload: String,
    },
    VrLaunchGame {
        conn_idx: usize,
        payload: String,
    },
    VrMenu {
        conn_idx: usize,
    },
    VrMenuRequest {
        conn_idx: usize,
        payload: String,
    },
}

impl NetStack {
    pub(super) fn take_api_json_scratch(&mut self) -> String {
        let mut s = core::mem::take(&mut self.api_json_scratch);
        s.clear();
        s
    }

    pub(super) fn return_api_json_scratch(&mut self, mut scratch: String) {
        if scratch.capacity() <= 65_536 {
            scratch.clear();
            self.api_json_scratch = scratch;
        }
    }

    pub(super) fn finish_api_scratch(
        &mut self,
        conn_idx: usize,
        status: &str,
        content_type: &str,
        scratch: String,
    ) {
        self.send_api_http_response(conn_idx, status, content_type, &scratch);
        if scratch.capacity() <= 65_536 {
            self.api_body_scratch = scratch;
        }
    }

    pub(super) fn send_api_json_ok_err(&mut self, conn_idx: usize, status: &str, err: &str) {
        let mut scratch = core::mem::take(&mut self.api_body_scratch);
        scratch.clear();
        write_json_ok_error_into(&mut scratch, err);
        self.finish_api_scratch(conn_idx, status, "application/json", scratch);
    }

    pub(super) fn send_api_json_ok_err_squote(&mut self, conn_idx: usize, status: &str, err: &str) {
        let mut scratch = core::mem::take(&mut self.api_body_scratch);
        scratch.clear();
        write_json_ok_error_squote_into(&mut scratch, err);
        self.finish_api_scratch(conn_idx, status, "application/json", scratch);
    }

    pub(super) fn send_api_json_err(&mut self, conn_idx: usize, status: &str, err: &str) {
        let mut scratch = core::mem::take(&mut self.api_body_scratch);
        scratch.clear();
        write_json_error_into(&mut scratch, err);
        self.finish_api_scratch(conn_idx, status, "application/json", scratch);
    }

    pub(super) fn send_api_serde_err(
        &mut self,
        conn_idx: usize,
        status: &str,
        ok_false: bool,
        err: &str,
        trailing_newline: bool,
    ) {
        let mut scratch = core::mem::take(&mut self.api_body_scratch);
        scratch.clear();
        write_serde_error_json_into(&mut scratch, ok_false, err, trailing_newline);
        self.finish_api_scratch(conn_idx, status, "application/json", scratch);
    }

    pub(super) fn send_api_debug_ok_err(&mut self, conn_idx: usize, status: &str, err: &str) {
        let mut scratch = core::mem::take(&mut self.api_body_scratch);
        scratch.clear();
        write_debug_ok_error_into(&mut scratch, err);
        self.finish_api_scratch(conn_idx, status, "application/json", scratch);
    }

    pub(super) fn send_api_json_line(&mut self, conn_idx: usize, status: &str, json: &str) {
        let mut scratch = core::mem::take(&mut self.api_body_scratch);
        scratch.clear();
        scratch.reserve(json.len() + 1);
        scratch.push_str(json);
        scratch.push('\n');
        self.finish_api_scratch(conn_idx, status, "application/json", scratch);
    }

    pub(super) fn end_session(&mut self, conn_idx: usize, request: RemoteEnd) {
        self.api_conns[conn_idx].keep_alive = false;
        self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
        self.pending_http_actions
            .push(PendingHttpAction::EndSession { conn_idx, request });
    }

    pub(super) fn send_api_http_response(
        &mut self,
        conn_idx: usize,
        status: &str,
        content_type: &str,
        body: &str,
    ) {
        self.send_api_http_bytes_extra(conn_idx, status, content_type, "", body.as_bytes());
    }

    pub(super) fn send_api_http_bytes(
        &mut self,
        conn_idx: usize,
        status: &str,
        content_type: &str,
        body: &[u8],
    ) {
        self.send_api_http_bytes_extra(conn_idx, status, content_type, "", body);
    }

    pub(super) fn http_response_keep_alive(conn: &ApiConn, status: &str) -> bool {
        conn.keep_alive
            && !conn.peer_fin_recvd
            && !status.starts_with("400")
            && !status.starts_with("401")
    }

    pub(super) fn send_api_http_bytes_extra(
        &mut self,
        conn_idx: usize,
        status: &str,
        content_type: &str,
        extra_hdrs: &str,
        body: &[u8],
    ) {
        let keep_alive = Self::http_response_keep_alive(&self.api_conns[conn_idx], status);
        let c = &mut self.api_conns[conn_idx];
        c.state = ApiConnState::Established;
        append_http_response(
            &mut c.tx_buf,
            status,
            content_type,
            extra_hdrs,
            body,
            keep_alive,
        );
        c.close_after_tx = !keep_alive;
        if !keep_alive {
            c.rx_buf.clear();
        }
        let newest = crate::fat32::number();
        c.waits_for_change = (newest > c.changes_before).then_some(newest);
        self.api_requests_served += 1;
        self.pump_tx(conn_idx);
    }

    // RFB has no bearer authentication. The boot setting controls both
    // the TCP listener and its advertised port independently of HTTP.
    pub(super) fn vnc_port(&self) -> u16 {
        if self.vnc_disabled { 0 } else { VNC_PORT }
    }

    #[inline]
    pub(super) fn listeners_enabled(&self) -> bool {
        LISTENERS_ENABLED.load(Ordering::Acquire)
    }

    fn push_vr_event(&mut self, ev: VrNetEvent) {
        if self.vr_events.len() < MAX_VR_EVENTS {
            self.vr_events.push_back(ev);
        }
    }

    pub(super) fn on_vr_accept(&mut self, idx: usize) {
        let id = self.next_vr_conn_id;
        self.next_vr_conn_id = self.next_vr_conn_id.wrapping_add(1).max(1);
        let iface = self.api_conns[idx].tuple.iface;
        let link_kind = self
            .engine
            .router
            .interface(iface)
            .map_or(LinkKind::Ethernet, |i| i.kind);
        let c = &mut self.api_conns[idx];
        c.vr_conn_id = id;
        let ev = VrNetEvent::TcpAccepted {
            iface,
            link_kind,
            conn_id: id,
            peer_ip: c.tuple.peer_ip,
            peer_mac: c.tuple.peer_mac,
        };
        self.push_vr_event(ev);
    }

    pub(super) fn on_vr_rx(&mut self, idx: usize) {
        let c = &mut self.api_conns[idx];
        if c.vr_conn_id == 0 || c.rx_buf.is_empty() {
            return;
        }
        let conn_id = c.vr_conn_id;
        let data = core::mem::take(&mut c.rx_buf);
        self.push_vr_event(VrNetEvent::TcpData { conn_id, data });
    }

    pub(super) fn on_vr_close(&mut self, idx: usize) {
        let c = &mut self.api_conns[idx];
        if c.kind == ConnKind::CranVr && c.vr_conn_id != 0 {
            let conn_id = core::mem::replace(&mut c.vr_conn_id, 0);
            self.push_vr_event(VrNetEvent::TcpClosed { conn_id });
        }
    }

    pub(super) fn check_bearer_auth(&self, req_headers: &str, path: &str) -> bool {
        wire_check_bearer_auth(req_headers, path, &self.auth_token)
    }

    pub(super) fn pump_tx(&mut self, conn_idx: usize) {
        let now = cpu::now_nanos();
        // Flush deferred VNC incremental updates when the shadow framebuffer changes
        if self.api_conns[conn_idx].kind == ConnKind::Vnc
            && self.api_conns[conn_idx].state == ApiConnState::Established
        {
            let c = &mut self.api_conns[conn_idx];
            if let Some(mut vnc) = c.vnc.take() {
                vnc.maybe_flush_fbu(&mut c.tx_buf);
                c.vnc = Some(vnc);
            }
        }

        if !matches!(
            self.api_conns[conn_idx].state,
            ApiConnState::Established | ApiConnState::Streaming
        ) {
            return;
        }

        // A remote caller can cut the power after the answer, so the change is on the disk before it.
        if let Some(number) = self.api_conns[conn_idx].waits_for_change {
            let c = &mut self.api_conns[conn_idx];
            c.last_ns = now;
            let Some(result) = crate::fat32::result(number) else {
                return;
            };
            c.waits_for_change = None;
            if let Err(why) = result {
                c.tx_buf.clear();
                c.changes_before = number;
                if let Some(body) = c.without_disk.take() {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                } else {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    write_net_boot_disk_err_json_into(why, &mut body);
                    self.finish_api_scratch(conn_idx, "400 Bad Request", "application/json", body);
                }
                return;
            }
        }

        self.send_queued(conn_idx, now);

        // Send FIN once all queued bytes have been sent AND acknowledged on close_after_tx connections
        let ready_to_fin = {
            let c = &self.api_conns[conn_idx];
            c.close_after_tx && c.tx_acked >= c.tx_buf.len() && c.tx_sent >= c.tx_buf.len()
        };
        if ready_to_fin {
            let (tuple, fin_seq, peer_seq) = {
                let c = &self.api_conns[conn_idx];
                (c.tuple, c.our_una, c.peer_seq)
            };
            self.send_tcp_on(tuple, fin_seq, peer_seq, TCP_ACK | TCP_FIN, &[]);
            let c = &mut self.api_conns[conn_idx];
            c.our_una = fin_seq.wrapping_add(1);
            c.tx_buf.clear();
            c.tx_acked = 0;
            c.tx_sent = 0;
            c.state = ApiConnState::FinWait;
            c.last_ns = now;
            c.last_tx_ns = now;
        }
    }

    pub(super) fn reset_api_conn(&mut self, idx: usize) {
        self.on_vr_close(idx);
        if self
            .pending_api_prompt
            .as_ref()
            .is_some_and(|(conn_idx, _)| *conn_idx == idx)
        {
            self.pending_api_prompt = None;
        }
        self.api_conns[idx].reset();
    }
}

pub fn drain_vr_events(out: &mut Vec<VrNetEvent>) {
    if !is_ready() {
        return;
    }
    if let Some(st) = NET_STATE.lock().as_mut() {
        out.extend(st.vr_events.drain(..));
    }
}

pub fn vr_tcp_send(conn_id: u32, data: &[u8]) -> bool {
    if data.is_empty() {
        return true;
    }
    if !is_ready() {
        return false;
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return false;
    };
    let Some(idx) = st.api_conns.iter().position(|c| {
        c.kind == ConnKind::CranVr
            && c.state == ApiConnState::Established
            && c.vr_conn_id == conn_id
            && !c.close_after_tx
    }) else {
        return false;
    };
    let conn = &mut st.api_conns[idx];
    if !cranos_runtime::tcp::append_record(
        &mut conn.tx_buf,
        &mut conn.tx_acked,
        &mut conn.tx_sent,
        VR_TCP_MAX_TX_BUF,
        data,
    ) {
        return false;
    }
    st.pump_tx(idx);
    true
}

pub fn vr_tcp_close(conn_id: u32) {
    if !is_ready() {
        return;
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return;
    };
    if let Some(idx) = st.api_conns.iter().position(|c| {
        c.kind == ConnKind::CranVr
            && c.state == ApiConnState::Established
            && c.vr_conn_id == conn_id
    }) {
        st.api_conns[idx].close_after_tx = true;
        st.pump_tx(idx);
    }
}

pub fn vr_udp_counts() -> (u64, u64) {
    (
        VR_UDP_ATTEMPTED.load(Ordering::Relaxed),
        VR_UDP_REJECTED.load(Ordering::Relaxed),
    )
}

pub fn vr_udp_send_batch(
    iface: IfaceId,
    dst_ip: [u8; 4],
    dst_mac: Option<[u8; 6]>,
    src_port: u16,
    dst_port: u16,
    payloads: &[Vec<u8>],
) {
    if payloads.is_empty() {
        return;
    }
    let count = payloads.len() as u64;
    VR_UDP_ATTEMPTED.fetch_add(count, Ordering::Relaxed);
    let sent = udp_send_batch(Some(iface), dst_ip, dst_mac, src_port, dst_port, payloads) as u64;
    let rejected = count.saturating_sub(sent);
    if rejected != 0 {
        VR_UDP_REJECTED.fetch_add(rejected, Ordering::Relaxed);
    }
}

pub fn take_pending_http_action() -> Option<PendingHttpAction> {
    if !is_ready() {
        return None;
    }
    NET_STATE.lock().as_mut().and_then(|st| {
        if st.pending_http_actions.is_empty() {
            None
        } else {
            Some(st.pending_http_actions.remove(0))
        }
    })
}

pub fn http_conn_token(conn_idx: usize) -> Option<u64> {
    if !is_ready() {
        return None;
    }
    let guard = NET_STATE.lock();
    let conn = guard.as_ref()?.api_conns.get(conn_idx)?;
    (conn.state == ApiConnState::WaitingLlm).then_some(conn.generation)
}

pub fn http_conn_waiting(conn_idx: usize, token: u64) -> bool {
    if !is_ready() {
        return false;
    }
    let guard = NET_STATE.lock();
    guard
        .as_ref()
        .and_then(|st| st.api_conns.get(conn_idx))
        .is_some_and(|c| c.state == ApiConnState::WaitingLlm && c.generation == token)
}

/// A client that waits for an answer. A later client on the same connection never gets it.
#[derive(Clone, Copy, Debug)]
pub struct HttpClient {
    pub conn_idx: usize,
    pub token: u64,
}

impl HttpClient {
    pub fn new(conn_idx: usize) -> Option<Self> {
        http_conn_token(conn_idx).map(|token| Self { conn_idx, token })
    }

    pub fn answer(self, body: &str) {
        self.answer_status("200 OK", body);
    }

    /// `status` is a line like `200 OK`. The body is JSON.
    pub fn answer_status(self, status: &str, body: &str) {
        finish_http_response_for(
            self.conn_idx,
            self.token,
            status,
            "application/json",
            body.as_bytes(),
        );
    }
}

pub fn finish_http_response_for(
    conn_idx: usize,
    token: u64,
    status: &str,
    content_type: &str,
    body: &[u8],
) {
    if !is_ready() {
        return;
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return;
    };
    if conn_idx >= st.api_conns.len()
        || st.api_conns[conn_idx].state != ApiConnState::WaitingLlm
        || st.api_conns[conn_idx].generation != token
    {
        return;
    }
    st.send_api_http_bytes_extra(conn_idx, status, content_type, "", body);
}

pub fn finish_http_response(conn_idx: usize, status: &str, content_type: &str, body: &[u8]) {
    finish_http_response_extra(conn_idx, status, content_type, "", body);
}

/// Answers a request that works for this session also without the disk.
pub fn finish_http_change(conn_idx: usize, saved: &str, not_saved: String) {
    if let Some(conn) = NET_STATE
        .lock()
        .as_mut()
        .and_then(|net| net.api_conns.get_mut(conn_idx))
    {
        conn.without_disk = Some(not_saved);
    }
    finish_http_response(conn_idx, "200 OK", "application/json", saved.as_bytes());
}

pub fn finish_http_response_extra(
    conn_idx: usize,
    status: &str,
    content_type: &str,
    extra_hdrs: &str,
    body: &[u8],
) {
    if !is_ready() {
        return;
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return;
    };
    if conn_idx >= st.api_conns.len() || st.api_conns[conn_idx].state != ApiConnState::WaitingLlm {
        return;
    }
    st.send_api_http_bytes_extra(conn_idx, status, content_type, extra_hdrs, body);
}

/// A connection owns its receipt so a recycled TCP slot never receives
/// an earlier client's response. The builder can outlive a disconnect.
pub fn await_build(idx: usize, receipt: crate::tools::BuildReceipt) {
    if let Some(conn) = NET_STATE
        .lock()
        .as_mut()
        .and_then(|st| st.api_conns.get_mut(idx))
        && conn.state == ApiConnState::WaitingLlm
    {
        conn.build = Some(receipt);
    }
}

pub fn take_completed_build() -> Option<(
    usize,
    crate::tools::PendingInvocation,
    crate::tools::ToolOutcome,
)> {
    let mut guard = NET_STATE.lock();
    let st = guard.as_mut()?;
    for (idx, conn) in st.api_conns.iter_mut().enumerate() {
        if conn.state == ApiConnState::WaitingLlm
            && conn
                .build
                .as_ref()
                .is_some_and(crate::tools::is_build_complete)
        {
            let receipt = conn.build.take()?;
            if let Some((inv, outcome)) = crate::tools::take_completed_build(receipt) {
                return Some((idx, inv, outcome));
            }
        }
    }
    None
}

pub fn take_pending_api_prompt() -> Option<(usize, crate::openai::OpenAiChatRequest)> {
    if !is_ready() {
        return None;
    }
    NET_STATE
        .lock()
        .as_mut()
        .and_then(|st| st.pending_api_prompt.take())
}

pub fn cancel_pending_api_prompt(reason: &str) -> bool {
    let Some((conn_idx, _)) = take_pending_api_prompt() else {
        return false;
    };
    let mut body = String::with_capacity(reason.len() + 18);
    write_json_error_into(&mut body, reason);
    finish_http_response(
        conn_idx,
        "503 Service Unavailable",
        "application/json",
        body.as_bytes(),
    );
    true
}

pub fn is_api_conn_alive(conn_idx: usize) -> bool {
    if !is_ready() {
        return false;
    }
    let guard = NET_STATE.lock();
    let Some(st) = guard.as_ref() else {
        return false;
    };
    conn_idx < st.api_conns.len()
        && matches!(
            st.api_conns[conn_idx].state,
            ApiConnState::WaitingLlm | ApiConnState::Streaming
        )
}

pub fn begin_api_sse(conn_idx: usize) -> bool {
    if !is_ready() {
        return false;
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return false;
    };
    if conn_idx >= st.api_conns.len() || st.api_conns[conn_idx].state != ApiConnState::WaitingLlm {
        return false;
    }
    let c = &mut st.api_conns[conn_idx];
    c.state = ApiConnState::Streaming;
    c.keep_alive = false;
    c.tx_buf.clear();
    c.tx_acked = 0;
    c.tx_sent = 0;
    append_sse_headers(&mut c.tx_buf);
    c.close_after_tx = false;
    c.rx_buf.clear();
    st.api_requests_served += 1;
    st.pump_tx(conn_idx);
    true
}

pub fn push_api_sse_chunk(conn_idx: usize, data: &[u8]) -> bool {
    if data.is_empty() || !is_ready() {
        return is_api_conn_alive(conn_idx);
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return false;
    };
    if conn_idx >= st.api_conns.len() || st.api_conns[conn_idx].state != ApiConnState::Streaming {
        return false;
    }
    let c = &mut st.api_conns[conn_idx];
    if c.tx_acked >= 4096 && c.tx_acked == c.tx_buf.len() {
        c.tx_buf.clear();
        c.tx_acked = 0;
        c.tx_sent = 0;
    }
    append_sse_chunk(&mut c.tx_buf, data);
    st.pump_tx(conn_idx);
    true
}

pub fn finish_api_sse(conn_idx: usize) {
    if !is_ready() {
        return;
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return;
    };
    if conn_idx >= st.api_conns.len() || st.api_conns[conn_idx].state != ApiConnState::Streaming {
        return;
    }
    let c = &mut st.api_conns[conn_idx];
    append_sse_eof(&mut c.tx_buf);
    c.close_after_tx = true;
    st.pump_tx(conn_idx);
}

pub fn finish_api_json(conn_idx: usize, body: &str) {
    if !is_ready() {
        return;
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return;
    };
    if conn_idx >= st.api_conns.len() || st.api_conns[conn_idx].state != ApiConnState::WaitingLlm {
        return;
    }
    st.send_api_http_response(conn_idx, "200 OK", "application/json", body);
}
