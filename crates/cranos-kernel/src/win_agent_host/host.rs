use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use cranos_runtime::guest_tcp::{LocalTcpServer, TcpEvent, WIN_AGENT_TCP_PORT};
use cranos_runtime::kernel_desk_winhost_llmsess_hotpath::WinLinkTable;
use cranos_runtime::kernel_naga_net_input_pal_hotpath::{
    build_unmap_meta_v2, clear_with_bounded_retention,
};
use cranos_runtime::start_record::StartRecord;
use cranos_runtime::surface::Binding;
use cranos_runtime::win_agent_proto::{AgentFrame, AgentStreamDecoder, CAP_FRAME_REQUEST};
use cranos_runtime::win_lifecycle::{
    AgentGen, EnvId, EnvPhase, InputOwner, SessionGen, WindowsEnvController,
};

use crate::live_window;

use super::queue::{QUEUE, clear_global_state_for_binding};

pub(super) const HEARTBEAT_INTERVAL_NS: u64 = 5_000_000_000;

/// Per-VM coordinator bridging [`LocalTcpServer`] (`10.77.0.1:47701`), [`AgentStreamDecoder`],
/// [`WindowsEnvController`], and CranOS's shared `live_window` Wire ABI v2 table.
pub struct WinAgentHost {
    pub(super) enabled: bool,
    // The guest opens the programs that a person starts.
    pub(super) serves: bool,
    pub(super) binding: Option<Binding>,
    pub(super) tcp: LocalTcpServer,
    pub(super) decoder: AgentStreamDecoder,
    pub(super) ctrl: WindowsEnvController,
    pub(super) ever_connected: bool,
    pub(super) recovery_opened: bool,
    pub(super) cleaned_up: bool,
    pub(super) session_gen_counter: u64,
    pub(super) agent_gen_counter: u64,
    pub(super) last_win_session: Option<(u32, u64)>,
    pub(super) active_session_gen: Option<SessionGen>,
    pub(super) active_agent_gen: Option<AgentGen>,
    pub(super) active_negotiated_caps: u32,
    pub(super) local_to_host: WinLinkTable,
    pub(super) held_raw_desktop_keys: Vec<u32>,
    pub(super) pending_desktop_key_releases: Vec<u32>,
    pub(super) pending_agent_key_releases: VecDeque<(u32, u64, u32)>,
    pub(super) rx_frame: AgentFrame,
    pub(super) rx_scratch: Vec<u8>,
    pub(super) tx_scratch: Vec<u8>,
    pub(super) frame_scratch: Vec<u8>,
    pub(super) last_heartbeat_tx_ns: u64,
    // The look of the desktop that the agent has, or 0.
    pub(super) look: u64,
    pub(super) frames_decoded: u64,
    pub(super) first_picture_ns: Option<u64>,
    pub(super) start: Arc<StartRecord>,
    pub(super) events_sent: u64,
    pub(super) launches_sent: u64,
    pub(super) launches_succeeded: u64,
    pub(super) launches_failed: u64,
    pub(super) clock_off_ms: Option<i64>,
    pub(super) last_launch_error: String,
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
            frame_scratch: Vec::new(),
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
        clear_with_bounded_retention(&mut self.frame_scratch, 0);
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
        clear_with_bounded_retention(&mut self.frame_scratch, 0);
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

    pub(super) fn retire_all_open_resizes(&self, binding: Option<Binding>) {
        let Some(b) = binding else {
            return;
        };
        let numbered = (self.active_negotiated_caps & CAP_FRAME_REQUEST) != 0;
        for link in self.local_to_host.as_slice() {
            live_window::set_v2_window_numbered_resizes(b, link.host_id, numbered);
        }
    }

    pub(super) fn handle_disconnect(&mut self, _binding: Option<Binding>) {
        self.decoder.reset();
        self.active_agent_gen = None;
        self.active_negotiated_caps = 0;
        self.look = 0;
        self.pending_agent_key_releases.clear();
        self.rx_frame = AgentFrame::Heartbeat { millis: 0 };
        clear_with_bounded_retention(&mut self.rx_scratch, 64 * 1024);
        clear_with_bounded_retention(&mut self.tx_scratch, 4096);
        clear_with_bounded_retention(&mut self.frame_scratch, 0);
        self.ctrl.on_agent_disconnected();
    }

    pub(super) fn unmap_all_v2_windows(&mut self, binding: Option<Binding>) {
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
}

impl Drop for WinAgentHost {
    fn drop(&mut self) {
        self.shutdown_cleanup();
    }
}
