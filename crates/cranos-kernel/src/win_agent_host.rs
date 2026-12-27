//! Host-side bridge for the driverless interactive-user-session Windows 11 multi-window agent
//! (`cranos-win-agent.exe`) over the VM-private loopback TCP endpoint (`10.77.0.1:47701`).
//!
//! Responsibilities:
//! - Owns the per-VM [`LocalTcpServer`], [`AgentStreamDecoder`], and [`WindowsEnvController`].
//! - Never opens a host OS/network listener and keeps host file grants disabled until agent
//!   identity and session handoff are independently verified.
//! - Gates app launches and multi-window input strictly on unlocked matching `DesktopReady`.
//! - Bridges `WinMeta` / `WinFrame` / `WinEvent` directly into CranOS's shared Wire ABI v2
//!   compositor (`live_window::handle_meta_v2_result`, `present_v2`, `poll_event_v2`).
//! - Coordinates explicit `RecoveryDesktop` switching without input duplication or stuck keys.

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use cranos_runtime::guest_eth::GuestEthBridge;
use cranos_runtime::guest_tcp::{LocalTcpServer, TcpEvent, WIN_AGENT_TCP_PORT};
use cranos_runtime::kernel_bridge_winagent_net_hotpath::with_reconnect_proofs_and_receipts;
use cranos_runtime::kernel_desk_winhost_llmsess_hotpath::{WinLinkEntry, WinLinkTable};
use cranos_runtime::kernel_naga_net_input_pal_hotpath::{
    build_unmap_meta_v2, clear_with_bounded_retention, derive_win_app_label,
    encode_heartbeat_ack_frame, encode_heartbeat_frame, encode_hello_ack_frame,
    encode_launch_app_into, encode_look_frame, encode_win_event_frame, encode_win_mapped_frame,
    write_launch_error_into,
};
use cranos_runtime::start_record::{StartRecord, Step};
use cranos_runtime::surface::{Binding, KEY, RESIZE};
use cranos_runtime::win_agent_proto::{
    AGENT_PROTO_VERSION, AgentFrame, AgentStreamDecoder, CAP_FRAME_REQUEST, FIRST_PROOF_HOST_CAPS,
    GuestSessionState, LaunchOutcome, decode_frame_to_rgba8,
};
use cranos_runtime::win_lifecycle::{
    AgentGen, EnvId, EnvPhase, InputOwner, InputRouteResult, RequestId, RunId, SessionGen,
    WindowsEnvController, WindowsLaunchInbox,
};
use cranos_runtime::window_protocol_v2::{
    CLOSE_REQUEST, MetaResultV2, PRESENT_FLAG_OPAQUE, PixelFormatV2, PresentV2, REQUEST_SHIFT,
    WM_V2_VERSION,
};

use crate::sync::SpinMutex;
use crate::{kprintln, live_window};

const HEARTBEAT_INTERVAL_NS: u64 = 5_000_000_000;

#[derive(Default)]
struct WinAgentCommandQueue {
    active_binding: Option<Binding>,
    recovery_desktop_active: bool,
    recovery_desktop_req: Option<bool>,
    recovery_ui_rev: u64,
    launches: WindowsLaunchInbox,
    // The time of the first request in `launches`.
    asked_ns: u64,
    // The running guest opens the programs of `launches`. Without such a guest they wait for the next one.
    serves: bool,
    // The programs of the person that did not open, with the reason.
    not_opened: Option<String>,
}

static QUEUE: SpinMutex<WinAgentCommandQueue> = SpinMutex::new(WinAgentCommandQueue {
    active_binding: None,
    recovery_desktop_active: false,
    recovery_desktop_req: None,
    recovery_ui_rev: 0,
    launches: WindowsLaunchInbox::new(),
    asked_ns: 0,
    serves: false,
    not_opened: None,
});

/// Snapshot of Windows multi-window agent runtime health exposed via `GET /vm/uefi/status`.
#[derive(Clone, Debug, Default)]
pub struct WinAgentTelemetry {
    pub agent_mode: bool,
    pub agent_connected: bool,
    pub agent_phase: String,
    pub input_owner: String,
    pub host_file_grants_enabled: bool,
    pub agent_gen: u64,
    pub session_gen: u64,
    pub mapped_windows: usize,
    pub frames_decoded: u64,
    pub events_sent: u64,
    pub launches_sent: u64,
    pub launches_succeeded: u64,
    pub launches_failed: u64,
    /// The difference between the clock of Windows and the clock of CranOS at the start of a program.
    pub clock_off_ms: Option<i64>,
    pub forced_resets: u64,
    pub concurrent_syn_resets: u64,
    pub last_launch_error: String,
}

/// Queues a per-application launch into the active Windows 11 VM's multi-window agent.
/// Rejects empty commands and refuses enqueueing into a desktop-only VM (`agent_mode == false`)
/// unless `allow_before_boot` is set by the atomic cold-start launcher.
pub fn enqueue_app_launch(
    label: String,
    exe_path: String,
    args: Vec<String>,
    working_dir: String,
    allow_before_boot: bool,
) -> Result<u64, String> {
    if exe_path.trim().is_empty() {
        return Err(String::from("exe_path must not be empty"));
    }
    if !allow_before_boot {
        if !crate::svm_uefi::is_running() {
            return Err(String::from("No Windows 11 VM is currently running."));
        }
        if !crate::svm_uefi::is_agent_mode_enabled() {
            return Err(String::from(
                "Active Windows 11 VM is desktop-only (multi-window agent mode is disabled).",
            ));
        }
    }
    let display_label = if label.trim().is_empty() {
        String::from(derive_win_app_label(&label, &exe_path))
    } else {
        label
    };
    let run_id = {
        let mut q = QUEUE.lock();
        if q.launches.pending().next().is_none() {
            q.asked_ns = crate::cpu::now_nanos();
        }
        q.launches
            .enqueue(display_label, exe_path, args, working_dir)
    };
    crate::smp::wake_bsp();
    crate::svm_uefi::wake();
    Ok(run_id.0)
}

pub fn pending_launch_revision() -> u64 {
    QUEUE.lock().launches.revision()
}

pub fn pending_launches() -> Vec<(RunId, String)> {
    let q = QUEUE.lock();
    let iter = q.launches.pending();
    let mut out = Vec::with_capacity(iter.size_hint().0);
    for (run, label) in iter {
        out.push((run, String::from(label)));
    }
    out
}

/// The time of the click on the first program that did not start yet.
pub fn asked_ns() -> Option<u64> {
    let q = QUEUE.lock();
    q.launches.pending().next().map(|_| q.asked_ns)
}

/// A person opened a program that did not start yet.
pub fn is_waited_for() -> bool {
    QUEUE.lock().launches.pending().next().is_some()
}

pub fn cancel_launch(run: RunId) -> bool {
    let cancelled = QUEUE.lock().launches.cancel(run);
    crate::svm_uefi::wake();
    cancelled
}

pub fn take_launch_failure_notice() -> Option<String> {
    let mut q = QUEUE.lock();
    q.not_opened
        .take()
        .or_else(|| q.launches.take_failure_notice())
}

/// No guest comes for the waiting programs. The desktop names the first one and the reason.
pub fn drop_waiting(why: &str) {
    let mut q = QUEUE.lock();
    let queue = &mut *q;
    if let Some((_, label)) = queue.launches.pending().next() {
        queue.not_opened = Some(cranos_runtime::user_message::app_launch_failure(label, why));
    }
    queue.launches.clear();
}

/// A program waits or has a window in the running guest.
pub fn has_work() -> bool {
    let (binding, waits) = {
        let q = QUEUE.lock();
        (
            q.active_binding,
            q.launches.is_busy() || q.recovery_desktop_active,
        )
    };
    waits || binding.is_some_and(live_window::has_v2_windows)
}

/// Requests opening (`open = true`) or leaving (`open = false`) the explicit Recovery Desktop
/// view while keeping the Windows VM, open windows, and unsaved state alive.
pub fn set_recovery_desktop(open: bool) -> Result<(), String> {
    if !crate::svm_uefi::is_running() {
        return Err(String::from("No Windows 11 VM is currently running."));
    }
    let mut q = QUEUE.lock();
    q.recovery_desktop_req = Some(open);
    if q.recovery_desktop_active != open {
        q.recovery_desktop_active = open;
        q.recovery_ui_rev = q.recovery_ui_rev.wrapping_add(1).max(1);
    }
    drop(q);
    crate::smp::wake_bsp();
    crate::svm_uefi::wake();
    Ok(())
}

/// Returns the active Windows VM [`Binding`] whose floating v2 windows are currently hidden
/// behind the explicit Recovery Desktop GOP view, or `None` when Recovery Desktop is inactive.
pub fn recovery_desktop_binding() -> Option<Binding> {
    let q = QUEUE.lock();
    if q.recovery_desktop_active {
        q.active_binding
    } else {
        None
    }
}

/// Returns `true` when the user has explicitly opened the direct GOP Recovery Desktop so the
/// compositor displays the full VM framebuffer instead of that Windows guest's v2 windows.
pub fn recovery_desktop_active() -> bool {
    recovery_desktop_binding().is_some()
}

/// Monotonic revision bumped whenever Recovery Desktop visibility toggles or resets on VM exit.
pub fn recovery_ui_rev() -> u64 {
    QUEUE.lock().recovery_ui_rev
}

/// Resolves the friendly application label for a Windows v2 window's `(binding, launch_id)`.
pub fn app_label_for_launch(binding: Binding, launch_id: u32) -> Option<String> {
    if launch_id == 0 {
        return None;
    }
    let q = QUEUE.lock();
    if q.active_binding != Some(binding) {
        return None;
    }
    q.launches.label_for_window(launch_id).map(String::from)
}

/// Collects deduplicated host-authored application labels for active windows and pending launches
/// bound strictly to `binding` (never falling back to raw guest window titles or paths).
pub fn app_labels_for_binding(binding: Binding, active_launch_ids: &[u32]) -> Vec<String> {
    let q = QUEUE.lock();
    if q.active_binding != Some(binding) {
        return Vec::new();
    }
    let mut labels = Vec::with_capacity(active_launch_ids.len());
    for &launch_id in active_launch_ids {
        if launch_id != 0
            && let Some(lbl) = q.launches.label_for_window(launch_id)
            && !labels.iter().any(|existing| existing == lbl)
        {
            labels.push(String::from(lbl));
        }
    }
    for (_, lbl) in q.launches.pending() {
        if !labels.iter().any(|existing| existing == lbl) {
            labels.push(String::from(lbl));
        }
    }
    labels
}

/// Clears global queue & Recovery Desktop state when the departing Windows VM binding exits.
pub fn clear_global_state_for_binding(binding: Option<Binding>) {
    let mut q = QUEUE.lock();
    if let Some(b) = binding
        && q.active_binding.is_some()
        && q.active_binding != Some(b)
    {
        return;
    }
    let was_recovery = q.recovery_desktop_active;
    q.active_binding = None;
    q.recovery_desktop_active = false;
    q.recovery_desktop_req = None;
    if was_recovery {
        q.recovery_ui_rev = q.recovery_ui_rev.wrapping_add(1).max(1);
    }
    if core::mem::take(&mut q.serves) {
        q.launches.guest_ended();
    }
}

/// Clears global queue & Recovery Desktop state when the UEFI / Windows VM exits.
pub fn clear_global_state() {
    clear_global_state_for_binding(None);
}

/// Per-VM coordinator bridging [`LocalTcpServer`] (`10.77.0.1:47701`), [`AgentStreamDecoder`],
/// [`WindowsEnvController`], and CranOS's shared `live_window` Wire ABI v2 table.
pub struct WinAgentHost {
    enabled: bool,
    // The guest opens the programs that a person starts.
    serves: bool,
    binding: Option<Binding>,
    tcp: LocalTcpServer,
    decoder: AgentStreamDecoder,
    ctrl: WindowsEnvController,
    ever_connected: bool,
    recovery_opened: bool,
    cleaned_up: bool,
    session_gen_counter: u64,
    agent_gen_counter: u64,
    last_win_session: Option<(u32, u64)>,
    active_session_gen: Option<SessionGen>,
    active_agent_gen: Option<AgentGen>,
    active_negotiated_caps: u32,
    local_to_host: WinLinkTable,
    held_raw_desktop_keys: Vec<u32>,
    pending_desktop_key_releases: Vec<u32>,
    pending_agent_key_releases: VecDeque<(u32, u64, u32)>,
    rx_frame: AgentFrame,
    rx_scratch: Vec<u8>,
    tx_scratch: Vec<u8>,
    last_heartbeat_tx_ns: u64,
    // The look of the desktop that the agent has, or 0.
    look: u64,
    frames_decoded: u64,
    first_picture_ns: Option<u64>,
    start: Arc<StartRecord>,
    events_sent: u64,
    launches_sent: u64,
    launches_succeeded: u64,
    launches_failed: u64,
    clock_off_ms: Option<i64>,
    last_launch_error: String,
}

impl WinAgentHost {
    pub fn new(
        session_id: u64,
        binding: Option<Binding>,
        enabled: bool,
        serves: bool,
        start: Arc<StartRecord>,
    ) -> Self {
        let mut q = QUEUE.lock();
        q.serves = serves;
        let was_recovery = q.recovery_desktop_active;
        q.active_binding = binding;
        q.recovery_desktop_active = false;
        q.recovery_desktop_req = None;
        if was_recovery {
            q.recovery_ui_rev = q.recovery_ui_rev.wrapping_add(1).max(1);
        }
        drop(q);
        Self {
            enabled,
            serves,
            binding,
            tcp: LocalTcpServer::new(WIN_AGENT_TCP_PORT),
            decoder: AgentStreamDecoder::new_host(),
            ctrl: WindowsEnvController::new(EnvId(session_id)),
            ever_connected: false,
            recovery_opened: false,
            cleaned_up: false,
            session_gen_counter: 0,
            agent_gen_counter: 0,
            last_win_session: None,
            active_session_gen: None,
            active_agent_gen: None,
            active_negotiated_caps: 0,
            local_to_host: WinLinkTable::new(),
            held_raw_desktop_keys: Vec::new(),
            pending_desktop_key_releases: Vec::new(),
            pending_agent_key_releases: VecDeque::new(),
            rx_frame: AgentFrame::Heartbeat { millis: 0 },
            rx_scratch: Vec::new(),
            tx_scratch: Vec::new(),
            last_heartbeat_tx_ns: 0,
            look: 0,
            frames_decoded: 0,
            first_picture_ns: None,
            start,
            events_sent: 0,
            launches_sent: 0,
            launches_succeeded: 0,
            launches_failed: 0,
            clock_off_ms: None,
            last_launch_error: String::new(),
        }
    }

    /// The agent in a stored guest still has the connection to the CranOS of that time. A reset ends it at
    /// once. The agent then connects to this CranOS.
    pub fn start_from_copy(&mut self, tcp: LocalTcpServer) {
        self.tcp = tcp;
        self.tcp.force_reset();
    }

    /// Returns `true` once whenever Recovery Desktop was freshly opened so the caller can
    /// invalidate its Bochs VBE diff cache and immediately blit a fresh GOP frame.
    pub fn take_recovery_opened(&mut self) -> bool {
        core::mem::take(&mut self.recovery_opened)
    }

    /// Idempotently unmaps ONLY this departing VM binding's v2 windows (including any owned
    /// dialogs), clears its queued launches and labels, resets TCP/controller state, and wakes
    /// BSP so Cranpose removes stale windows immediately without affecting any sibling guest.
    pub fn shutdown_cleanup(&mut self) {
        if self.cleaned_up {
            return;
        }
        self.cleaned_up = true;
        let b = self.binding;
        self.unmap_all_v2_windows(b);
        if let Some(binding) = b {
            let _ = live_window::purge_v2_binding(binding);
        }
        self.tcp.reset();
        self.decoder.reset();
        self.active_agent_gen = None;
        self.active_negotiated_caps = 0;
        self.active_session_gen = None;
        self.held_raw_desktop_keys.clear();
        self.pending_desktop_key_releases.clear();
        self.pending_agent_key_releases.clear();
        self.rx_frame = AgentFrame::Heartbeat { millis: 0 };
        clear_with_bounded_retention(&mut self.rx_scratch, 64 * 1024);
        clear_with_bounded_retention(&mut self.tx_scratch, 4096);
        self.ctrl.on_vm_stopped();
        clear_global_state_for_binding(b);
        crate::smp::wake_bsp();
    }

    /// The person is signed in and a program can open.
    pub fn is_ready(&self) -> bool {
        self.tcp.is_connected() && matches!(self.ctrl.phase(), EnvPhase::Ready { .. })
    }

    /// The person looks at the whole screen of Windows for a repair.
    pub fn shows_desktop(&self) -> bool {
        self.ctrl.input_owner() == InputOwner::RecoveryDesktop
    }

    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn tcp_opt_mut(&mut self) -> Option<&mut LocalTcpServer> {
        self.enabled.then_some(&mut self.tcp)
    }

    /// The time of the first picture of a program in this container.
    pub fn first_picture_ns(&self) -> Option<u64> {
        self.first_picture_ns
    }

    /// Returns `true` when outbound TCP segments, unread TCP bytes, or buffered coalesced wire
    /// frames remain queued for immediate follow-up polling.
    pub fn has_pending_work(&self) -> bool {
        self.enabled
            && (self.tcp.has_out_ipv4()
                || self.tcp.has_rx_bytes()
                || self.decoder.buffered_bytes() > 0)
    }

    /// The time of the next work of [`Self::poll`] that no event brings.
    pub fn next_work_ns(&self) -> Option<u64> {
        let heartbeat = self.is_ready().then(|| {
            self.last_heartbeat_tx_ns
                .saturating_add(HEARTBEAT_INTERVAL_NS)
        });
        self.tcp
            .next_timer_ns()
            .into_iter()
            .chain(heartbeat)
            .min()
            .filter(|_| self.enabled)
    }

    /// Returns `true` when multi-window agent currently owns keyboard/pointer input (so direct
    /// GOP/HID desktop input must not duplicate events into Windows).
    pub fn agent_owns_input(&self) -> bool {
        self.enabled && matches!(self.ctrl.input_owner(), InputOwner::MultiWindowAgent(_))
    }

    /// Records every direct GOP desktop key event (pre-sign-in, locked, degraded, or explicit
    /// RecoveryDesktop) so switching into `MultiWindowAgent` emits exact PS/2 key-up releases first.
    pub fn note_desktop_key(&mut self, evdev_code: u32, pressed: bool) {
        if !self.enabled {
            return;
        }
        if pressed {
            if !self.held_raw_desktop_keys.contains(&evdev_code) {
                self.held_raw_desktop_keys.push(evdev_code);
            }
        } else {
            self.held_raw_desktop_keys.retain(|&c| c != evdev_code);
        }
        if self.ctrl.input_owner() == InputOwner::RecoveryDesktop {
            let _ = self.ctrl.route_key(evdev_code, pressed, None);
        }
    }

    /// Drains any PS/2 key-up releases that must be injected into the desktop seat before
    /// `MultiWindowAgent` begins receiving input.
    pub fn take_desktop_key_releases(&mut self) -> Vec<u32> {
        core::mem::take(&mut self.pending_desktop_key_releases)
    }

    /// Resets transient TCP & agent state across a VM warm reset (preserving queued launches).
    pub fn on_warm_reset(&mut self, binding: Option<Binding>) {
        if !self.enabled {
            return;
        }
        self.unmap_all_v2_windows(binding);
        if let Some(b) = binding {
            let _ = live_window::purge_v2_binding(b);
        }
        self.tcp.reset();
        self.decoder.reset();
        self.ctrl.on_agent_disconnected();
        self.active_agent_gen = None;
        self.held_raw_desktop_keys.clear();
        self.pending_desktop_key_releases.clear();
        self.pending_agent_key_releases.clear();
        self.rx_frame = AgentFrame::Heartbeat { millis: 0 };
        clear_with_bounded_retention(&mut self.rx_scratch, 64 * 1024);
        clear_with_bounded_retention(&mut self.tx_scratch, 4096);
    }

    /// Processes a TCP lifecycle event returned by `GuestEthBridge::handle_tx_frame_with_tcp`.
    pub fn on_tcp_event(&mut self, ev: TcpEvent, binding: Option<Binding>) {
        if !self.enabled {
            return;
        }
        match ev {
            TcpEvent::Connected => {
                self.decoder.reset();
            }
            TcpEvent::Disconnected => {
                self.handle_disconnect(binding);
            }
            TcpEvent::None | TcpEvent::DataAvailable => {}
        }
    }

    /// Advances the Windows agent state machine: drains queued launches/recovery toggles,
    /// decodes inbound wire frames, bridges `live_window` v2 events, and polls TCP timers.
    pub fn poll(&mut self, binding: Option<Binding>, eth_bridge: &mut GuestEthBridge, now_ns: u64) {
        if !self.enabled {
            return;
        }
        let was_agent_owner = matches!(self.ctrl.input_owner(), InputOwner::MultiWindowAgent(_));

        // 1. Apply launch changes even when the guest has not connected yet.
        let recovery_req = {
            let mut q = QUEUE.lock();
            if q.active_binding.is_none() {
                q.active_binding = binding;
            }
            if self.serves {
                q.launches.sync(&mut self.ctrl);
            }
            q.recovery_desktop_req.take()
        };
        if let Some(open) = recovery_req {
            if open {
                let agent_releases = self.ctrl.open_recovery_desktop();
                for (host_id, evdev_code) in agent_releases {
                    if let Some(link) = self.local_to_host.find_by_host(host_id) {
                        let entry = (link.local_win_id, link.host_token, evdev_code);
                        if !self.pending_agent_key_releases.contains(&entry) {
                            self.pending_agent_key_releases.push_back(entry);
                        }
                    }
                }
                self.recovery_opened = true;
                {
                    let mut q = QUEUE.lock();
                    if !q.recovery_desktop_active {
                        q.recovery_desktop_active = true;
                        q.recovery_ui_rev = q.recovery_ui_rev.wrapping_add(1).max(1);
                    }
                }
                crate::smp::wake_bsp();
                kprintln!("[win-agent] switched InputOwner -> RecoveryDesktop");
            } else {
                let releases = self.ctrl.leave_recovery_desktop();
                for code in releases
                    .into_iter()
                    .chain(self.held_raw_desktop_keys.drain(..))
                {
                    if !self.pending_desktop_key_releases.contains(&code) {
                        self.pending_desktop_key_releases.push(code);
                    }
                }
                {
                    let mut q = QUEUE.lock();
                    if q.recovery_desktop_active {
                        q.recovery_desktop_active = false;
                        q.recovery_ui_rev = q.recovery_ui_rev.wrapping_add(1).max(1);
                    }
                }
                crate::smp::wake_bsp();
                kprintln!(
                    "[win-agent] left RecoveryDesktop (InputOwner -> {:?})",
                    self.ctrl.input_owner()
                );
            }
        }

        // 2. Poll TCP retransmit timers.
        if self.tcp.poll_timers(now_ns) {
            self.handle_disconnect(binding);
        }

        // 3. Feed inbound TCP bytes into the byte-0-validating stream decoder, and ALWAYS drain
        //    complete buffered frames on subsequent polls even when no new TCP bytes arrived
        //    (preventing >32-frame coalesced bursts from stalling in the decoder buffer).
        if self.tcp.has_rx_bytes() {
            self.tcp
                .take_rx_bytes_into(256 * 1024, &mut self.rx_scratch);
            if let Err(err) = self.decoder.push_bytes(&self.rx_scratch) {
                kprintln!("[win-agent] stream error on push ({err:?}) — resetting TCP");
                self.rx_scratch.clear();
                self.tcp.force_reset();
                self.handle_disconnect(binding);
            } else {
                self.rx_scratch.clear();
            }
        }
        if self.tcp.is_connected() && self.decoder.buffered_bytes() > 0 {
            let mut rx_frame =
                core::mem::replace(&mut self.rx_frame, AgentFrame::Heartbeat { millis: 0 });
            for _ in 0..32 {
                match self.decoder.pop_frame_into(&mut rx_frame) {
                    Ok(true) => {
                        self.handle_frame(&rx_frame, binding, now_ns);
                        if !self.tcp.is_connected() {
                            break;
                        }
                    }
                    Ok(false) => break,
                    Err(err) => {
                        kprintln!("[win-agent] stream error on decode ({err:?}) — resetting TCP");
                        self.tcp.force_reset();
                        self.handle_disconnect(binding);
                        break;
                    }
                }
            }
            if self.tcp.is_connected() {
                self.rx_frame = rx_frame;
            }
        }

        // 4. Flush any urgent agent key-up releases emitted on switch into RecoveryDesktop
        //    (must run even though `input_owner` is already `RecoveryDesktop` so held modifiers
        //    like Shift never stick inside Windows), then when Ready flush launches & v2 events.
        if self.tcp.is_connected() && !self.pending_agent_key_releases.is_empty() {
            while let Some(&(local_win_id, host_token, evdev_code)) =
                self.pending_agent_key_releases.front()
            {
                if !self.tcp.can_send_urgent() {
                    break;
                }
                let wire_ev = encode_win_event_frame(
                    KEY,
                    evdev_code,
                    0,
                    local_win_id,
                    host_token,
                    cranos_runtime::window_protocol_v2::SCALE_1X_MILLI,
                    0,
                );
                if self.tcp.send_urgent(&wire_ev, now_ns) {
                    self.pending_agent_key_releases.pop_front();
                    self.events_sent = self.events_sent.saturating_add(1);
                } else {
                    break;
                }
            }
        }

        if self.tcp.is_connected() && matches!(self.ctrl.phase(), EnvPhase::Ready { .. }) {
            // A program reads the look at its start, so the look goes first.
            let look = cranos_shell::theme::guest_answer();
            if look != self.look && self.tcp.can_send_urgent() {
                let frame = encode_look_frame(look == 1);
                if self.tcp.send_urgent(&frame, now_ns) {
                    self.look = look;
                }
            }
            while self.ctrl.peek_ready_launch().is_some() {
                let mut q = QUEUE.lock();
                let tx_scratch = &mut self.tx_scratch;
                let tcp = &mut self.tcp;
                let sent = q.launches.dispatch_next(&mut self.ctrl, |launch| {
                    encode_launch_app_into(
                        launch.req_id.0,
                        launch.run_id.0,
                        &launch.exe_path,
                        &launch.args,
                        &launch.working_dir,
                        tx_scratch,
                    );
                    tcp.send_normal(tx_scratch, now_ns)
                });
                if sent.is_none() {
                    break;
                }
                self.launches_sent = self.launches_sent.saturating_add(1);
                self.start.mark(Step::Told, || now_ns);
            }

            if let Some(b) = binding {
                for _ in 0..32 {
                    if !self.tcp.can_send_urgent() {
                        break;
                    }
                    let Some(ev) = live_window::poll_event_v2(b) else {
                        break;
                    };
                    if ev.rax == 0 {
                        break;
                    }
                    let kind = ev.kind();
                    let local_win_id = ev.local_win_id();
                    let host_id = self.local_to_host.lookup_host_id(local_win_id, ev.r8);
                    let allow = if kind == KEY {
                        matches!(
                            self.ctrl.route_key(ev.a(), ev.b() != 0, host_id),
                            InputRouteResult::DeliveredToAgent(_, _)
                        )
                    } else if kind == CLOSE_REQUEST {
                        host_id.is_some()
                    } else {
                        host_id.is_some()
                            && matches!(self.ctrl.input_owner(), InputOwner::MultiWindowAgent(_))
                    };
                    if !allow {
                        if kind == RESIZE
                            && let Some(hid) = host_id
                        {
                            let req = (ev.r10 >> REQUEST_SHIFT) as u32;
                            if req != 0 {
                                live_window::retire_v2_resize_request(b, hid, req);
                            }
                        }
                        continue;
                    }
                    let wire_ev = encode_win_event_frame(
                        kind,
                        ev.a(),
                        ev.b(),
                        local_win_id,
                        ev.r8,
                        ev.r9,
                        ev.r10,
                    );
                    if self.tcp.send_urgent(&wire_ev, now_ns) {
                        self.events_sent = self.events_sent.saturating_add(1);
                    } else if kind == RESIZE
                        && let Some(hid) = host_id
                    {
                        let req = (ev.r10 >> REQUEST_SHIFT) as u32;
                        if req != 0 {
                            live_window::retire_v2_resize_request(b, hid, req);
                        }
                    }
                }
            }

            if now_ns.saturating_sub(self.last_heartbeat_tx_ns) >= HEARTBEAT_INTERVAL_NS {
                self.last_heartbeat_tx_ns = now_ns;
                let hb = encode_heartbeat_frame(now_ns / 1_000_000);
                let _ = self.tcp.send_urgent(&hb, now_ns);
            }
        }

        // 5. If input just transitioned into MultiWindowAgent (from sign-in or RecoveryDesktop),
        //    queue exact PS/2 key-up releases for any keys still held on the direct GOP desktop.
        if !was_agent_owner && matches!(self.ctrl.input_owner(), InputOwner::MultiWindowAgent(_)) {
            for code in self.held_raw_desktop_keys.drain(..) {
                if !self.pending_desktop_key_releases.contains(&code) {
                    self.pending_desktop_key_releases.push(code);
                }
            }
        }

        // 6. Drain outbound TCP segments into the VM-private Ethernet bridge RX queue.
        eth_bridge.drain_local_tcp(&mut self.tcp);
    }

    /// Captures live status telemetry for `GET /vm/uefi/status`.
    pub fn telemetry(&self) -> WinAgentTelemetry {
        let phase_str = match self.ctrl.phase() {
            EnvPhase::Stopped => "stopped",
            EnvPhase::Booting => "booting",
            EnvPhase::AwaitingSignIn => "awaiting_sign_in",
            EnvPhase::AgentConnectedAwaitingDesktop { .. } => "agent_connected_awaiting_desktop",
            EnvPhase::Ready { .. } => "ready",
            EnvPhase::Locked { .. } => "locked",
            EnvPhase::Degraded { .. } => "degraded",
            EnvPhase::ShuttingDownGraceful => "shutting_down",
        };
        let owner_str = match self.ctrl.input_owner() {
            InputOwner::None => "none",
            InputOwner::MultiWindowAgent(_) => "agent",
            InputOwner::RecoveryDesktop => "recovery_desktop",
        };
        let tcp_stats = self.tcp.stats();
        WinAgentTelemetry {
            agent_mode: self.enabled,
            agent_connected: self.tcp.is_connected() && self.active_agent_gen.is_some(),
            agent_phase: String::from(phase_str),
            input_owner: String::from(owner_str),
            host_file_grants_enabled: self.ctrl.host_file_grants_enabled(),
            agent_gen: self.active_agent_gen.map_or(0, |g| g.0),
            session_gen: self.active_session_gen.map_or(0, |s| s.0),
            mapped_windows: self.local_to_host.len(),
            frames_decoded: self.frames_decoded,
            events_sent: self.events_sent,
            launches_sent: self.launches_sent,
            launches_succeeded: self.launches_succeeded,
            launches_failed: self.launches_failed,
            clock_off_ms: self.clock_off_ms,
            forced_resets: tcp_stats.forced_resets,
            concurrent_syn_resets: tcp_stats.concurrent_syn_resets,
            last_launch_error: self.last_launch_error.clone(),
        }
    }

    fn retire_all_open_resizes(&self, binding: Option<Binding>) {
        let Some(b) = binding else {
            return;
        };
        let numbered = (self.active_negotiated_caps & CAP_FRAME_REQUEST) != 0;
        for link in self.local_to_host.as_slice() {
            live_window::set_v2_window_numbered_resizes(b, link.host_id, numbered);
        }
    }

    fn handle_disconnect(&mut self, _binding: Option<Binding>) {
        self.decoder.reset();
        self.active_agent_gen = None;
        self.active_negotiated_caps = 0;
        self.look = 0;
        self.pending_agent_key_releases.clear();
        self.rx_frame = AgentFrame::Heartbeat { millis: 0 };
        clear_with_bounded_retention(&mut self.rx_scratch, 64 * 1024);
        clear_with_bounded_retention(&mut self.tx_scratch, 4096);
        self.ctrl.on_agent_disconnected();
    }

    fn unmap_all_v2_windows(&mut self, binding: Option<Binding>) {
        let Some(b) = binding else {
            self.local_to_host.clear();
            return;
        };
        for link in self.local_to_host.drain_all() {
            let unmap = build_unmap_meta_v2(link.local_win_id, link.host_token);
            let _ = live_window::handle_meta_v2_result(b, &unmap);
            self.ctrl.unmap_window(link.host_id);
        }
    }

    fn handle_frame(&mut self, frame: &AgentFrame, binding: Option<Binding>, now_ns: u64) {
        match frame {
            AgentFrame::Hello {
                proto_ver,
                caps,
                win_session_id,
                user_sid_hash,
                live_windows,
                completed_receipts,
                ..
            } => {
                let (proto_ver, caps, win_session_id, user_sid_hash) =
                    (*proto_ver, *caps, *win_session_id, *user_sid_hash);
                if proto_ver != AGENT_PROTO_VERSION {
                    kprintln!("[win-agent] unsupported protocol version {proto_ver} — resetting");
                    self.tcp.force_reset();
                    self.handle_disconnect(binding);
                    return;
                }
                let sgen = if self.last_win_session == Some((win_session_id, user_sid_hash))
                    && let Some(existing) = self.active_session_gen
                {
                    existing
                } else {
                    self.session_gen_counter = self.session_gen_counter.saturating_add(1);
                    self.last_win_session = Some((win_session_id, user_sid_hash));
                    SessionGen(self.session_gen_counter)
                };
                self.agent_gen_counter = self.agent_gen_counter.saturating_add(1);
                let agen = AgentGen(self.agent_gen_counter);
                if self.ever_connected && self.active_session_gen != Some(sgen) {
                    // Match the controller's queue retirement on a user change.
                    QUEUE.lock().launches.clear();
                }
                self.active_session_gen = Some(sgen);
                self.active_agent_gen = Some(agen);
                let negotiated_caps = caps & FIRST_PROOF_HOST_CAPS;
                let numbered_resizes = (negotiated_caps & CAP_FRAME_REQUEST) != 0;
                self.active_negotiated_caps = negotiated_caps;

                if self.ever_connected {
                    let summary = with_reconnect_proofs_and_receipts(
                        live_windows,
                        completed_receipts,
                        |proofs, receipts| {
                            self.ctrl.on_agent_reconnected(sgen, agen, proofs, receipts)
                        },
                    );
                    if let Some(b) = binding {
                        for retired in &summary.retired_host_ids {
                            if let Some(link) = self.local_to_host.remove_first_by_host(*retired) {
                                let unmap = build_unmap_meta_v2(link.local_win_id, link.host_token);
                                let _ = live_window::handle_meta_v2_result(b, &unmap);
                            }
                        }
                    }
                    for survived in &summary.survived_host_ids {
                        if let Some(link) = self.local_to_host.find_by_host(*survived) {
                            if let Some(b) = binding {
                                live_window::set_v2_window_numbered_resizes(
                                    b,
                                    link.host_id,
                                    numbered_resizes,
                                );
                            }
                            let min_commit_seq = binding
                                .map_or(0, |b| live_window::v2_newest_commit_seq(b, link.host_id));
                            let mapped = encode_win_mapped_frame(
                                link.local_win_id,
                                link.host_id.0,
                                link.host_token,
                                min_commit_seq,
                            );
                            let _ = self.tcp.send_urgent(&mapped, now_ns);
                        }
                    }
                    kprintln!(
                        "[win-agent] reconnected gen={} session={} survived={} retired={} fresh={} caps={:#x}",
                        agen.0,
                        sgen.0,
                        summary.survived_host_ids.len(),
                        summary.retired_host_ids.len(),
                        summary.fresh_host_ids.len(),
                        negotiated_caps,
                    );
                } else {
                    self.ever_connected = true;
                    self.ctrl.on_agent_connected(sgen, agen);
                    kprintln!(
                        "[win-agent] connected gen={} session={} (win_session={} caps={:#x})",
                        agen.0,
                        sgen.0,
                        win_session_id,
                        negotiated_caps
                    );
                }
                let ack = encode_hello_ack_frame(agen.0, negotiated_caps);
                let _ = self.tcp.send_urgent(&ack, now_ns);
            }
            AgentFrame::SessionState {
                state,
                win_session_id,
                user_sid_hash,
            } => {
                let (Some(sgen), Some(agen)) = (self.active_session_gen, self.active_agent_gen)
                else {
                    return;
                };
                if self.last_win_session != Some((*win_session_id, *user_sid_hash)) {
                    self.ctrl.on_session_locked();
                    self.retire_all_open_resizes(binding);
                    return;
                }
                match state {
                    GuestSessionState::DesktopReadyUnlocked => {
                        if self.ctrl.on_desktop_ready(sgen, agen, true) {
                            kprintln!(
                                "[win-agent] DesktopReadyUnlocked (gen={} session={} owner={:?})",
                                agen.0,
                                sgen.0,
                                self.ctrl.input_owner()
                            );
                        }
                    }
                    GuestSessionState::Locked
                    | GuestSessionState::SigningOut
                    | GuestSessionState::AwaitingSignIn => {
                        self.ctrl.on_session_locked();
                        self.retire_all_open_resizes(binding);
                        kprintln!("[win-agent] session state -> {state:?} (locked/masked)");
                    }
                }
            }
            AgentFrame::WinMeta { meta, proof } => {
                let (Some(b), Some(sgen)) = (binding, self.active_session_gen) else {
                    return;
                };
                match live_window::handle_meta_v2_result(b, meta) {
                    MetaResultV2::Mapped {
                        host_id,
                        host_token,
                    } => {
                        self.start.mark(Step::Window, crate::cpu::now_nanos);
                        live_window::set_v2_window_numbered_resizes(
                            b,
                            host_id,
                            (self.active_negotiated_caps & CAP_FRAME_REQUEST) != 0,
                        );
                        self.ctrl.register_mapped_window(
                            host_id,
                            RunId(u64::from(meta.launch_id)),
                            sgen,
                            *proof,
                        );
                        self.local_to_host.insert_or_replace(WinLinkEntry {
                            local_win_id: meta.local_win_id,
                            host_id,
                            host_token,
                        });
                        let reply =
                            encode_win_mapped_frame(meta.local_win_id, host_id.0, host_token, 0);
                        let _ = self.tcp.send_urgent(&reply, now_ns);
                        kprintln!(
                            "[win-agent] mapped local={} host={} launch={} kind={} modal={} title='{}'",
                            meta.local_win_id,
                            host_id.0,
                            meta.launch_id,
                            meta.kind,
                            meta.modal_scope,
                            meta.title_str()
                        );
                    }
                    MetaResultV2::Unmapped(host_id) => {
                        self.local_to_host.remove_all_by_host(host_id);
                        self.ctrl.unmap_window(host_id);
                        kprintln!(
                            "[win-agent] unmapped local={} host={}",
                            meta.local_win_id,
                            host_id.0
                        );
                    }
                    MetaResultV2::Updated(_)
                    | MetaResultV2::StartMove(_)
                    | MetaResultV2::StartResize { .. }
                    | MetaResultV2::AckedConfigure { .. }
                    | MetaResultV2::Minimize(_)
                    | MetaResultV2::SetMaximized { .. }
                    | MetaResultV2::SetFullscreen { .. }
                    | MetaResultV2::Rejected => {}
                }
            }
            AgentFrame::WinFrame {
                local_win_id,
                host_token,
                commit_seq,
                width,
                height,
                encoding,
                request,
                data,
            } => {
                if self.ctrl.previews_masked() {
                    return;
                }
                let Some(b) = binding else {
                    return;
                };
                let (local_win_id, host_token, commit_seq, width, height, encoding, request) = (
                    *local_win_id,
                    *host_token,
                    *commit_seq,
                    *width,
                    *height,
                    *encoding,
                    *request,
                );
                let Some(rgba) = decode_frame_to_rgba8(width, height, encoding, data) else {
                    return;
                };
                let request = if (self.active_negotiated_caps & CAP_FRAME_REQUEST) != 0 {
                    request
                } else {
                    0
                };
                let desc = PresentV2 {
                    version: WM_V2_VERSION,
                    local_win_id,
                    host_token,
                    commit_seq,
                    pixels_gva: 1,
                    pixel_format: PixelFormatV2::Xrgb8888 as u32,
                    stride_bytes: width.saturating_mul(4),
                    raster_w: width,
                    raster_h: height,
                    logical_buffer_w: width,
                    logical_buffer_h: height,
                    geom_x: 0,
                    geom_y: 0,
                    geom_w: width,
                    geom_h: height,
                    opaque_flags: PRESENT_FLAG_OPAQUE,
                    request,
                };
                if live_window::present_v2(b, &desc, rgba) == 0 {
                    self.frames_decoded = self.frames_decoded.saturating_add(1);
                    let at = *self
                        .first_picture_ns
                        .get_or_insert_with(crate::cpu::now_nanos);
                    if self.start.mark(Step::Picture, || at) {
                        for line in self.start.lines() {
                            kprintln!("[start] {line}");
                        }
                    }
                }
            }
            AgentFrame::LaunchResult {
                req_id,
                run_id,
                outcome,
            } => {
                let (req_id, run_id) = (*req_id, *run_id);
                let failed = matches!(outcome, LaunchOutcome::Failed { .. });
                if !QUEUE
                    .lock()
                    .launches
                    .record_result(RequestId(req_id), RunId(run_id), failed)
                {
                    return;
                }
                match outcome {
                    LaunchOutcome::Started { pid } => {
                        self.start.mark(Step::Opened, crate::cpu::now_nanos);
                        self.launches_succeeded = self.launches_succeeded.saturating_add(1);
                        kprintln!("[win-agent] launch req={req_id} run={run_id} started pid={pid}");
                    }
                    LaunchOutcome::Adopted { existing_run_id } => {
                        self.launches_succeeded = self.launches_succeeded.saturating_add(1);
                        kprintln!(
                            "[win-agent] launch req={req_id} run={run_id} adopted into run={existing_run_id}"
                        );
                    }
                    LaunchOutcome::Failed { code, message } => {
                        self.launches_failed = self.launches_failed.saturating_add(1);
                        write_launch_error_into(&mut self.last_launch_error, *code, message);
                        kprintln!(
                            "[win-agent] launch req={req_id} run={run_id} failed code={code}: {message}"
                        );
                    }
                }
            }
            AgentFrame::RunExited { run_id, exit_code } => {
                kprintln!("[win-agent] run={run_id} exited code={exit_code}");
            }
            // The agent tells the clock of Windows when it opens a program.
            AgentFrame::Heartbeat { millis } => {
                let millis = *millis;
                self.clock_off_ms = match crate::local_time::guest_ns() / 1_000_000 {
                    0 => None,
                    right => Some(millis as i64 - right as i64),
                };
                let ack = encode_heartbeat_ack_frame(millis);
                let _ = self.tcp.send_urgent(&ack, now_ns);
            }
            AgentFrame::HelloAck { .. }
            | AgentFrame::WinMapped { .. }
            | AgentFrame::WinEvent { .. }
            | AgentFrame::LaunchApp { .. }
            | AgentFrame::HeartbeatAck { .. }
            | AgentFrame::Look { .. } => {}
        }
    }
}

impl Drop for WinAgentHost {
    fn drop(&mut self) {
        self.shutdown_cleanup();
    }
}
