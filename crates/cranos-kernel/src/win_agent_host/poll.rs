use cranos_runtime::guest_eth::GuestEthBridge;
use cranos_runtime::kernel_naga_net_input_pal_hotpath::{
    encode_heartbeat_frame, encode_launch_app_into, encode_look_frame, encode_win_event_frame,
};
use cranos_runtime::start_record::Step;
use cranos_runtime::surface::{Binding, KEY, RESIZE};
use cranos_runtime::win_agent_proto::AgentFrame;
use cranos_runtime::win_lifecycle::{EnvPhase, InputOwner, InputRouteResult};
use cranos_runtime::window_protocol_v2::{CLOSE_REQUEST, REQUEST_SHIFT};

use crate::{kprintln, live_window};

use super::host::{HEARTBEAT_INTERVAL_NS, WinAgentHost};
use super::queue::QUEUE;

impl WinAgentHost {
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
}
