#![cfg_attr(windows, windows_subsystem = "windows")]

#[cfg(windows)]
mod win32;
#[cfg(windows)]
mod win32_wait;

#[cfg(not(windows))]
fn main() {
    eprintln!(
        "cranos-win-agent is a Windows interactive-session binary; cross-build with scripts/build_win_agent.sh."
    );
}

#[cfg(windows)]
fn main() {
    use std::collections::{HashMap, HashSet};
    use std::io::{ErrorKind, Read};
    use std::net::TcpStream;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use cranos_win_agent::capture_pool::{CapturePool, DEFAULT_CAPTURE_WORKERS};
    use cranos_win_agent::pace::{
        ACTIVE_TICK, ENUM_IDLE, ENUM_LAUNCHING, FIRST_FRAME_RETRY, LAUNCH_FAST_WINDOW,
        LoopWaitInput, Pace, TYPING,
    };
    use cranos_win_agent::proto::{
        AGENT_STREAM_MAGIC, CAP_FRAME_REQUEST, DEFAULT_EVENT_BATCH_LIMIT, DEFAULT_MAX_LOG_BYTES,
        EV_KEY, EV_RESIZE, EncodedFrame, FrameSignature, GuestSessionState, HostFrame,
        HostFrameDecoder, META_FLAG_CSD, META_FLAG_RESIZABLE, META_OP_MAP, META_OP_UNMAP,
        META_OP_UPDATE, OutboundTxQueue, QueuedWinEvent, ResizeAckTracker, WinEventQueue,
        WindowContinuityProof, WindowMetaV2, append_bounded_log_into, copy_c_utf8,
        encode_clock_bytes, encode_heartbeat_ack_bytes, encode_hello, encode_launch_failed,
        encode_launch_started_bytes, encode_run_exited_bytes, encode_session_state_bytes,
        encode_win_frame_header_for_caps, encode_win_meta_bytes, format_log_line_into,
        parse_cli_args,
    };
    use cranos_win_agent::reconnect::pause_before_connect;
    use cranos_win_agent::{clock, look};

    use win32::{
        DiscoveredWin, HWND, RunTracker, SessionMonitor, SingleInstanceGuard,
        attach_parent_console, capture_and_encode_window, come_before_programs, dispatch_win_event,
        enumerate_visible_windows_into, query_session_identity, release_modifier_keys,
    };
    use win32_wait::{SocketEvent, WakeEvent, WinShowHook, wait_for_events};

    struct AgentLogger {
        path: Option<std::path::PathBuf>,
        mirror_stderr: bool,
        start: Instant,
    }

    impl AgentLogger {
        fn new(explicit_path: Option<String>, mirror_stderr: bool) -> Self {
            let path = explicit_path.map(std::path::PathBuf::from).or_else(|| {
                std::env::var_os("LOCALAPPDATA").map(|base| {
                    std::path::PathBuf::from(base)
                        .join("CranOS")
                        .join("win-agent.log")
                })
            });
            Self {
                path,
                mirror_stderr,
                start: Instant::now(),
            }
        }

        fn log(&self, msg: &str) {
            let mut line = String::with_capacity(msg.len() + 16);
            format_log_line_into(&mut line, self.start.elapsed().as_millis(), msg);
            if self.mirror_stderr {
                eprintln!("{line}");
            }
            if let Some(ref p) = self.path {
                if let Some(parent) = p.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let mut existing = std::fs::read_to_string(p).unwrap_or_default();
                append_bounded_log_into(&mut existing, &line, DEFAULT_MAX_LOG_BYTES);
                let _ = std::fs::write(p, existing);
            }
        }
    }

    let opts = parse_cli_args(std::env::args().skip(1));
    if opts.service {
        return clock::serve();
    }
    let console_attached = opts.attach_console && attach_parent_console();
    let logger = AgentLogger::new(opts.log_path, console_attached);

    let _single_instance = match SingleInstanceGuard::acquire("Local\\CranOSWinAgentV1") {
        Ok(Some(guard)) => Some(guard),
        Ok(None) => {
            logger.log(
                "another cranos-win-agent instance is already active in this session; exiting",
            );
            return;
        }
        Err(code) => {
            logger.log(&format!(
                "single-instance mutex creation failed (win32 error {code}); continuing"
            ));
            None
        }
    };

    come_before_programs();
    let addr = opts.addr;
    let include_unmanaged = opts.include_unmanaged;
    let mod_release_dwell = Duration::from_millis(opts.mod_release_dwell_ms);

    let monitor = SessionMonitor::new();
    let (win_session_id, user_sid_hash) = query_session_identity();
    logger.log(&format!(
        "starting cranos-win-agent addr={addr} session_id={win_session_id} include_unmanaged={include_unmanaged} mod_release_dwell_ms={}",
        opts.mod_release_dwell_ms
    ));
    struct CompletedCapture {
        epoch: u64,
        local_win_id: u32,
        host_token: u64,
        resize_request: u32,
        frame: EncodedFrame,
    }

    let mut runs = RunTracker::new();
    let capture_wake = Arc::new(WakeEvent::new());
    let win_show_hook = WinShowHook::install();
    let capture_pool: CapturePool<u64, CompletedCapture> = CapturePool::with_wake(
        DEFAULT_CAPTURE_WORKERS,
        Some({
            let wake = Arc::clone(&capture_wake);
            Arc::new(move || wake.signal())
        }),
    );

    struct TrackedWindow {
        local_win_id: u32,
        host_token: u64,
        map_sent: bool,
        parent_local_id: u32,
        kind: u32,
        modal_scope: u32,
        title: String,
        run_id: u64,
        proof: WindowContinuityProof,
        commit_seq: u64,
        last_frame_sig: Option<FrameSignature>,
        last_sent_w: u32,
        last_sent_h: u32,
        pending_first_frame: Option<CompletedCapture>,
        created_at: Instant,
        last_capture_submit: Instant,
        pace: Pace,
        resize: ResizeAckTracker,
    }

    impl TrackedWindow {
        fn enqueue_completed(
            &mut self,
            comp: CompletedCapture,
            tx_queue: &mut OutboundTxQueue,
            host_caps: u32,
        ) {
            let frame_sig = comp.frame.signature();
            let force_ack = self.resize.should_force_send(comp.resize_request);
            if !force_ack && self.last_frame_sig == Some(frame_sig) {
                return;
            }
            self.pace.changed();
            let next_seq = self.commit_seq.saturating_add(1);
            let hdr = encode_win_frame_header_for_caps(
                self.local_win_id,
                self.host_token,
                next_seq,
                comp.frame.wire_width,
                comp.frame.wire_height,
                comp.frame.encoding,
                comp.resize_request,
                host_caps,
                comp.frame.data.len(),
            );
            if tx_queue.enqueue_win_frame(self.local_win_id, hdr, comp.frame.data) {
                // Record raw-dimension signature + wire dims + ack ONLY after acceptance so
                // backpressure retries on idle and equal-area resizes never get skipped.
                self.resize.record_enqueued(comp.resize_request);
                self.last_frame_sig = Some(frame_sig);
                self.last_sent_w = comp.frame.wire_width;
                self.last_sent_h = comp.frame.wire_height;
                self.commit_seq = next_seq;
            }
        }

        fn is_awaiting_first_frame(&self, now: Instant) -> bool {
            self.commit_seq == 0
                && now.saturating_duration_since(self.created_at) < LAUNCH_FAST_WINDOW
        }

        fn capture_pause(&self, now: Instant, typing: bool) -> Duration {
            if typing {
                TYPING
            } else if self.is_awaiting_first_frame(now) {
                FIRST_FRAME_RETRY
            } else {
                self.pace.pause()
            }
        }
    }

    let mut windows_by_hwnd: HashMap<u64, TrackedWindow> = HashMap::new();
    let mut hwnd_by_local: HashMap<u32, u64> = HashMap::new();
    let mut pid_map: HashMap<u32, u64> = HashMap::with_capacity(16);
    let mut enum_hwnds: Vec<HWND> = Vec::with_capacity(64);
    let mut discovered_buf: Vec<DiscoveredWin> = Vec::with_capacity(16);
    let mut exited_buf: Vec<(u64, i32)> = Vec::with_capacity(4);
    let mut boot_nonce: u64 = 0xA6E1_0001;
    let mut capture_epoch: u64 = 1;
    let mut capture_rr_cursor: usize = 0;
    let mut backoff_ms: u64 = 250;

    // Seed any surviving managed windows stamped with `CRANOS_RUN_ID` + `CRANOS_WIN_TOKEN`
    // before initial `Hello` so a freshly restarted helper process reconciles surviving
    // HostWindowIds AND preserves their app run_id without pulling in unrelated desktop windows!
    {
        runs.pid_to_run_map_into(&mut pid_map);
        enumerate_visible_windows_into(
            &pid_map,
            include_unmanaged,
            &mut enum_hwnds,
            &mut discovered_buf,
        );
        discovered_buf.sort_by_key(|d| u8::from(d.owner_hwnd != 0));
        for d in discovered_buf.drain(..) {
            let local_id = (d.proof.win_token_prop & 0xFFFF_FFFF) as u32;
            if local_id == 0 {
                continue;
            }
            let parent_local = if d.owner_hwnd != 0 {
                windows_by_hwnd
                    .get(&d.owner_hwnd)
                    .map_or(0, |p| p.local_win_id)
            } else {
                0
            };
            hwnd_by_local.insert(local_id, d.hwnd);
            windows_by_hwnd.insert(
                d.hwnd,
                TrackedWindow {
                    local_win_id: local_id,
                    host_token: 0,
                    map_sent: false,
                    parent_local_id: parent_local,
                    kind: d.kind,
                    modal_scope: d.modal_scope,
                    title: d.title,
                    run_id: d.run_id,
                    proof: d.proof,
                    commit_seq: 0,
                    last_frame_sig: None,
                    last_sent_w: 0,
                    last_sent_h: 0,
                    pending_first_frame: None,
                    created_at: Instant::now(),
                    last_capture_submit: Instant::now() - Duration::from_secs(1),
                    pace: Pace::awake(Instant::now()),
                    resize: ResizeAckTracker::new(),
                },
            );
        }
    }

    loop {
        monitor.pump_messages();
        let Ok(mut stream) = TcpStream::connect_timeout(
            &addr
                .parse()
                .unwrap_or_else(|_| "10.77.0.1:47701".parse().unwrap()),
            Duration::from_secs(2),
        ) else {
            std::thread::sleep(Duration::from_millis(backoff_ms));
            backoff_ms = (backoff_ms * 2).min(2000);
            continue;
        };
        backoff_ms = 250;
        let connected = Instant::now();
        let _ = stream.set_nodelay(true);
        let _ = stream.set_nonblocking(true);
        let sock_event = SocketEvent::attach(&stream);
        logger.log(&format!("connected to gateway {addr}"));

        boot_nonce = boot_nonce.wrapping_add(1);
        let mut live_snapshot: Vec<(u64, WindowContinuityProof)> =
            Vec::with_capacity(windows_by_hwnd.len());
        for w in windows_by_hwnd.values() {
            live_snapshot.push((w.run_id, w.proof));
        }

        // Reset tokens until host confirms surviving windows via WinMapped (sent before HelloAck).
        capture_epoch = capture_epoch.wrapping_add(1).max(1);
        capture_pool.clear_completed();
        for w in windows_by_hwnd.values_mut() {
            w.host_token = 0;
            w.map_sent = false;
            w.last_frame_sig = None;
            w.pending_first_frame = None;
            w.resize.reset();
        }

        let mut tx_queue = OutboundTxQueue::new();
        tx_queue.push_control_slice(&AGENT_STREAM_MAGIC);
        tx_queue.push_control(encode_hello(
            win_session_id,
            user_sid_hash,
            boot_nonce,
            &live_snapshot,
            &[],
        ));

        let mut decoder = HostFrameDecoder::new();
        let mut event_queue = WinEventQueue::new();
        let mut event_batch: Vec<QueuedWinEvent> = Vec::with_capacity(DEFAULT_EVENT_BATCH_LIMIT);
        let mut mod_rel_buf: Vec<u32> = Vec::with_capacity(8);
        let mut completed_buf: Vec<(u64, u64, CompletedCapture)> = Vec::with_capacity(16);
        let mut candidates_buf: Vec<(u32, u64)> = Vec::with_capacity(16);
        let mut seen_hwnds: HashSet<u64> = HashSet::with_capacity(16);
        let mut gone_hwnds: Vec<u64> = Vec::with_capacity(8);
        let mut rx_buf = [0u8; 32 * 1024];
        let mut hello_acked = false;
        let mut host_caps: u32 = 0;
        let mut last_state: Option<GuestSessionState> = None;
        let mut last_enum = Instant::now() - Duration::from_secs(1);

        'conn: loop {
            monitor.pump_messages();

            // Reset before draining so any packet/RST arriving during or after read re-arms it.
            sock_event.reset();

            // 1. Drain inbound host frames.
            loop {
                match stream.read(&mut rx_buf) {
                    Ok(0) => break 'conn,
                    Ok(n) => decoder.push(&rx_buf[..n]),
                    Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                    Err(_) => break 'conn,
                }
            }

            loop {
                let frame = match decoder.pop() {
                    Ok(Some(frame)) => frame,
                    Ok(None) => break,
                    Err(why) => {
                        logger.log(&format!("broken message of the gateway: {why}"));
                        break 'conn;
                    }
                };
                match frame {
                    HostFrame::Unknown => {}
                    HostFrame::HelloAck { agent_gen, caps } => {
                        hello_acked = true;
                        host_caps = caps;
                        let st = monitor.current_state();
                        last_state = Some(st);
                        logger.log(&format!(
                            "hello acked gen={agent_gen} caps={caps:#x} initial_state={st:?}"
                        ));
                        tx_queue.push_control_slice(&encode_session_state_bytes(
                            st,
                            win_session_id,
                            user_sid_hash,
                        ));
                    }
                    HostFrame::WinMapped {
                        local_win_id,
                        host_token,
                        min_commit_seq,
                        ..
                    } => {
                        if let Some(&hwnd) = hwnd_by_local.get(&local_win_id)
                            && let Some(tw) = windows_by_hwnd.get_mut(&hwnd)
                        {
                            tw.host_token = host_token;
                            tw.map_sent = true;
                            // Resume commit_seq strictly past the host's last accepted seq so the
                            // first fresh paint after a helper restart is accepted immediately!
                            tw.commit_seq = tw.commit_seq.max(min_commit_seq);
                            tw.last_frame_sig = None;
                            tw.resize.reset();
                            if last_state == Some(GuestSessionState::DesktopReadyUnlocked)
                                && let Some(comp) = tw.pending_first_frame.take()
                                && comp.epoch == capture_epoch
                                && comp.local_win_id == tw.local_win_id
                            {
                                tw.enqueue_completed(comp, &mut tx_queue, host_caps);
                            }
                        }
                    }
                    HostFrame::WinEvent {
                        kind,
                        a,
                        b,
                        local_win_id,
                        host_token,
                        state_flags,
                        ..
                    } => {
                        // Validate window ownership & token BEFORE queueing/coalescing so a stale
                        // token can never coalesce against or perturb a live window's input queue.
                        if let Some(&hwnd) = hwnd_by_local.get(&local_win_id)
                            && let Some(tw) = windows_by_hwnd.get_mut(&hwnd)
                            && tw.host_token != 0
                            && tw.host_token == host_token
                        {
                            tw.pace = Pace::awake(Instant::now());
                            event_queue.push(QueuedWinEvent {
                                kind,
                                a,
                                b,
                                local_win_id,
                                host_token,
                                state_flags,
                            });
                        }
                    }
                    HostFrame::LaunchApp {
                        req_id,
                        run_id,
                        exe_path,
                        args,
                        working_dir,
                    } => {
                        clock::wait_until_right();
                        match runs.launch_app(run_id, &exe_path, &args, &working_dir) {
                            Ok(pid) => {
                                tx_queue.push_control_slice(&encode_clock_bytes(
                                    clock::own_ns() / 1_000_000,
                                ));
                                logger.log(&format!(
                                    "launched run_id={run_id} pid={pid} exe={exe_path}"
                                ));
                                tx_queue.push_control_slice(&encode_launch_started_bytes(
                                    req_id, run_id, pid,
                                ));
                            }
                            Err((code, msg)) => {
                                logger.log(&format!(
                                    "launch failed run_id={run_id} exe={exe_path} code={code}: {msg}"
                                ));
                                tx_queue
                                    .push_control(encode_launch_failed(req_id, run_id, code, &msg));
                            }
                        }
                    }
                    HostFrame::Heartbeat { millis } => {
                        tx_queue.push_control_slice(&encode_heartbeat_ack_bytes(millis));
                    }
                    HostFrame::HeartbeatAck { .. } => {}
                    HostFrame::Look { dark } => look::show(dark),
                }
            }

            // 2. Track interactive session lock/unlock transitions positively BEFORE dispatching
            //    any queued WinEvents: if the desktop is locked or not ready, discard pending
            //    input and immediately release any held Win32 modifiers.
            let cur_state = monitor.current_state();
            if hello_acked && last_state != Some(cur_state) {
                last_state = Some(cur_state);
                if cur_state != GuestSessionState::DesktopReadyUnlocked {
                    // Drop any unsent pixel frames and invalidate in-flight pre-lock captures so
                    // lock transitions never leak stale pixels and unlock always re-sends cleanly.
                    capture_epoch = capture_epoch.wrapping_add(1).max(1);
                    capture_pool.clear_completed();
                    tx_queue.clear_frames();
                    for tw in windows_by_hwnd.values_mut() {
                        tw.last_frame_sig = None;
                        tw.pending_first_frame = None;
                        tw.resize.reset();
                    }
                }
                tx_queue.push_control_slice(&encode_session_state_bytes(
                    cur_state,
                    win_session_id,
                    user_sid_hash,
                ));
            }
            if !hello_acked || cur_state != GuestSessionState::DesktopReadyUnlocked {
                event_queue.take_all_modifier_releases_into(&mut mod_rel_buf);
                if !mod_rel_buf.is_empty() {
                    release_modifier_keys(&mod_rel_buf);
                }
            } else {
                // 2b. Dispatch one ordered event batch per tick (pacing modifier transitions
                //     cleanly across 4 ms ticks so WinUI/RichEdit queues observe accurate live
                //     modifier state, and accounting held modifiers strictly on successful
                //     SendInput dispatch).
                event_queue.pop_tick_batch_into(
                    DEFAULT_EVENT_BATCH_LIMIT,
                    Instant::now(),
                    mod_release_dwell,
                    &mut event_batch,
                );
                for &ev in &event_batch {
                    if let Some(&hwnd) = hwnd_by_local.get(&ev.local_win_id)
                        && let Some(tw) = windows_by_hwnd.get_mut(&hwnd)
                        && tw.host_token != 0
                        && tw.host_token == ev.host_token
                    {
                        let out = dispatch_win_event(
                            hwnd,
                            ev.kind,
                            ev.a,
                            ev.b,
                            tw.last_sent_w,
                            tw.last_sent_h,
                        );
                        if ev.kind == EV_RESIZE && (host_caps & CAP_FRAME_REQUEST) != 0 {
                            tw.resize.record_applied_state_flags(ev.state_flags);
                        }
                        if ev.kind == EV_KEY {
                            event_queue.record_key_dispatch_at(
                                ev.local_win_id,
                                ev.host_token,
                                ev.a,
                                ev.b != 0,
                                out.dispatched,
                                Instant::now(),
                            );
                        }
                        if out.refocused {
                            logger.log(&format!(
                                "EV_KEY refocused hwnd=0x{hwnd:x} fg_before=0x{:x}",
                                out.fg_before
                            ));
                        }
                        if let Some(err) = out.send_input_err {
                            logger.log(&format!(
                                "SendInput failed kind={} win32_err={err}",
                                ev.kind
                            ));
                        }
                    }
                }
            }

            if hello_acked {
                // 3. Reap exited runs and synchronize visible Win32 windows: immediately on
                //    `EVENT_OBJECT_SHOW` (or every 8 ms) while a launched app awaits its first
                //    window, and every 50 ms at steady state.
                let now_enum = Instant::now();
                let awaiting_first_window =
                    runs.has_recent_launch_matching(now_enum, LAUNCH_FAST_WINDOW, |rid| {
                        !windows_by_hwnd.values().any(|tw| tw.run_id == rid)
                    });
                let show_hint = win_show_hook.take_hint();
                let enum_interval = if awaiting_first_window {
                    ENUM_LAUNCHING
                } else {
                    ENUM_IDLE
                };
                if last_enum.elapsed() >= enum_interval
                    || (show_hint
                        && (awaiting_first_window || last_enum.elapsed() >= ENUM_LAUNCHING))
                {
                    last_enum = now_enum;
                    runs.reap_exited_into(&mut exited_buf);
                    for &(rid, exit_code) in &exited_buf {
                        tx_queue.push_control_slice(&encode_run_exited_bytes(rid, exit_code));
                    }

                    runs.pid_to_run_map_into(&mut pid_map);
                    runs.raise(&pid_map);
                    enumerate_visible_windows_into(
                        &pid_map,
                        include_unmanaged,
                        &mut enum_hwnds,
                        &mut discovered_buf,
                    );
                    // Ensure owners are mapped before owned modal dialogs so parent_local_id resolves.
                    discovered_buf.sort_by_key(|d| u8::from(d.owner_hwnd != 0));
                    seen_hwnds.clear();
                    seen_hwnds.extend(discovered_buf.iter().map(|d| d.hwnd));

                    // Unmap disappeared windows.
                    gone_hwnds.clear();
                    gone_hwnds.extend(
                        windows_by_hwnd
                            .keys()
                            .copied()
                            .filter(|h| !seen_hwnds.contains(h)),
                    );
                    for &h in &gone_hwnds {
                        if let Some(tw) = windows_by_hwnd.remove(&h) {
                            hwnd_by_local.remove(&tw.local_win_id);
                            capture_pool.remove_key(h);
                            tx_queue.drop_window_frames(tw.local_win_id);
                            event_queue.take_window_modifier_releases_into(
                                tw.local_win_id,
                                &mut mod_rel_buf,
                            );
                            if !mod_rel_buf.is_empty() {
                                release_modifier_keys(&mod_rel_buf);
                            }
                            if tw.host_token != 0 {
                                let meta = WindowMetaV2 {
                                    op: META_OP_UNMAP,
                                    local_win_id: tw.local_win_id,
                                    parent_local_id: 0,
                                    launch_id: (tw.run_id & 0xFFFF_FFFF) as u32,
                                    kind: tw.kind,
                                    modal_scope: tw.modal_scope,
                                    flags: 0,
                                    host_token: tw.host_token,
                                    title: [0u8; 64],
                                    app_id: [0u8; 48],
                                };
                                tx_queue
                                    .push_control_slice(&encode_win_meta_bytes(&meta, tw.proof));
                            }
                        }
                    }

                    // Map new windows and update changed metadata (title / modal_scope / parent).
                    for d in discovered_buf.drain(..) {
                        let parent_local = if d.owner_hwnd != 0 {
                            windows_by_hwnd
                                .get(&d.owner_hwnd)
                                .map_or(0, |p| p.local_win_id)
                        } else {
                            0
                        };
                        // `PrintWindow` captures the full Win32 decorated window frame, so mark
                        // `META_FLAG_CSD` to avoid double titlebars and cursor-coordinate offset.
                        let flags =
                            META_FLAG_CSD | if d.resizable { META_FLAG_RESIZABLE } else { 0 };
                        if let Some(tw) = windows_by_hwnd.get_mut(&d.hwnd) {
                            if tw.host_token == 0 {
                                if !tw.map_sent {
                                    tw.map_sent = true;
                                    let meta = WindowMetaV2 {
                                        op: META_OP_MAP,
                                        local_win_id: tw.local_win_id,
                                        parent_local_id: parent_local,
                                        launch_id: (d.run_id & 0xFFFF_FFFF) as u32,
                                        kind: d.kind,
                                        modal_scope: d.modal_scope,
                                        flags,
                                        host_token: 0,
                                        title: copy_c_utf8(&d.title),
                                        app_id: copy_c_utf8(&d.app_id),
                                    };
                                    tx_queue
                                        .push_control_slice(&encode_win_meta_bytes(&meta, d.proof));
                                }
                            } else if tw.title != d.title
                                || tw.modal_scope != d.modal_scope
                                || tw.parent_local_id != parent_local
                                || tw.kind != d.kind
                            {
                                tw.title.clear();
                                tw.title.push_str(&d.title);
                                tw.modal_scope = d.modal_scope;
                                tw.parent_local_id = parent_local;
                                tw.kind = d.kind;
                                let meta = WindowMetaV2 {
                                    op: META_OP_UPDATE,
                                    local_win_id: tw.local_win_id,
                                    parent_local_id: parent_local,
                                    launch_id: (tw.run_id & 0xFFFF_FFFF) as u32,
                                    kind: d.kind,
                                    modal_scope: d.modal_scope,
                                    flags,
                                    host_token: tw.host_token,
                                    title: copy_c_utf8(&d.title),
                                    app_id: copy_c_utf8(&d.app_id),
                                };
                                tx_queue.push_control_slice(&encode_win_meta_bytes(&meta, d.proof));
                            }
                        } else {
                            let local_id = ((d.proof.win_token_prop & 0xFFFF_FFFF) as u32).max(1);
                            let meta = WindowMetaV2 {
                                op: META_OP_MAP,
                                local_win_id: local_id,
                                parent_local_id: parent_local,
                                launch_id: (d.run_id & 0xFFFF_FFFF) as u32,
                                kind: d.kind,
                                modal_scope: d.modal_scope,
                                flags,
                                host_token: 0,
                                title: copy_c_utf8(&d.title),
                                app_id: copy_c_utf8(&d.app_id),
                            };
                            tx_queue.push_control_slice(&encode_win_meta_bytes(&meta, d.proof));
                            hwnd_by_local.insert(local_id, d.hwnd);
                            windows_by_hwnd.insert(
                                d.hwnd,
                                TrackedWindow {
                                    local_win_id: local_id,
                                    host_token: 0,
                                    map_sent: true,
                                    parent_local_id: parent_local,
                                    kind: d.kind,
                                    modal_scope: d.modal_scope,
                                    title: d.title,
                                    run_id: d.run_id,
                                    proof: d.proof,
                                    commit_seq: 0,
                                    last_frame_sig: None,
                                    last_sent_w: 0,
                                    last_sent_h: 0,
                                    pending_first_frame: None,
                                    created_at: now_enum,
                                    last_capture_submit: now_enum - Duration::from_secs(1),
                                    pace: Pace::awake(now_enum),
                                    resize: ResizeAckTracker::new(),
                                },
                            );
                        }
                    }
                }

                // 4. Submit off-thread capture + hash + RLE/Raw encoding jobs into the bounded
                //    worker pool in round-robin window order so sibling windows never starve.
                //    Throttle to 10 Hz while a keystroke burst is draining so 1-vCPU guests
                //    prioritize interactive input while still refreshing siblings. `pace` gives the
                //    rate of all other times.
                if last_state == Some(GuestSessionState::DesktopReadyUnlocked) {
                    let now = Instant::now();
                    let typing = !event_queue.is_empty();
                    let tx_busy = tx_queue.queued_frame_bytes() >= 512 * 1024;
                    candidates_buf.clear();
                    candidates_buf.extend(windows_by_hwnd.iter().filter_map(|(&hwnd, tw)| {
                        let eager_first = tw.host_token == 0
                            && tw.map_sent
                            && tw.commit_seq == 0
                            && tw.pending_first_frame.is_none()
                            && !capture_pool.is_in_flight(hwnd);
                        let needs_ack = tw.resize.needs_ack();
                        let pause = tw.capture_pause(now, typing);
                        if !eager_first
                            && (tw.host_token == 0
                                || (!needs_ack
                                    && now.duration_since(tw.last_capture_submit) < pause))
                        {
                            return None;
                        }
                        if !needs_ack && tx_busy && tx_queue.has_queued_frame_for(tw.local_win_id) {
                            return None;
                        }
                        Some((tw.local_win_id, hwnd))
                    }));
                    candidates_buf.sort_unstable_by_key(|&(id, _)| id);
                    if !candidates_buf.is_empty() {
                        let start = capture_rr_cursor % candidates_buf.len();
                        candidates_buf.rotate_left(start);
                        for &(_id, hwnd) in &candidates_buf {
                            let Some(tw) = windows_by_hwnd.get_mut(&hwnd) else {
                                continue;
                            };
                            let epoch = capture_epoch;
                            let local_win_id = tw.local_win_id;
                            let host_token = tw.host_token;
                            let resize_request = tw.resize.applied_request();
                            let prev_sig = if tw.resize.needs_ack() {
                                None
                            } else {
                                tw.last_frame_sig
                            };
                            if capture_pool.try_submit(hwnd, tw.commit_seq + 1, move || {
                                capture_and_encode_window(hwnd, prev_sig).map(|frame| {
                                    CompletedCapture {
                                        epoch,
                                        local_win_id,
                                        host_token,
                                        resize_request,
                                        frame,
                                    }
                                })
                            }) {
                                tw.last_capture_submit = now;
                                tw.pace.looked(now);
                                capture_rr_cursor = capture_rr_cursor.wrapping_add(1);
                            }
                        }
                    }
                }

                // 5. Drain worker-encoded frames in O(1) on the main loop (zero pixel hashing,
                //    RLE encoding, or payload copy) and enqueue into the bounded TX queue.
                capture_pool.drain_completed_into(&mut completed_buf);
                for (hwnd, _seq, comp) in completed_buf.drain(..) {
                    if last_state != Some(GuestSessionState::DesktopReadyUnlocked)
                        || comp.epoch != capture_epoch
                    {
                        continue;
                    }
                    let Some(tw) = windows_by_hwnd.get_mut(&hwnd) else {
                        continue;
                    };
                    if tw.local_win_id != comp.local_win_id {
                        continue;
                    }
                    if tw.host_token == 0 {
                        if comp.host_token == 0 && tw.commit_seq == 0 {
                            tw.pending_first_frame = Some(comp);
                        }
                        continue;
                    }
                    let token_matches = tw.host_token == comp.host_token
                        || (comp.host_token == 0 && tw.commit_seq == 0);
                    if !token_matches {
                        continue;
                    }
                    tw.enqueue_completed(comp, &mut tx_queue, host_caps);
                }
            }

            // 6. Flush outbound wire bytes non-blockingly in O(1) with bounded per-tick budget.
            if !tx_queue.is_empty() {
                let flush_budget = if event_queue.is_empty() {
                    1024 * 1024
                } else {
                    256 * 1024
                };
                if tx_queue
                    .flush_nonblocking(&mut stream, flush_budget)
                    .is_err()
                {
                    break 'conn;
                }
            }

            let now_wait = Instant::now();
            let awaiting_win_mapped = hello_acked
                && windows_by_hwnd.values().any(|tw| {
                    tw.host_token == 0
                        && now_wait.saturating_duration_since(tw.created_at) < LAUNCH_FAST_WINDOW
                });
            let awaiting_first_window = hello_acked
                && runs.has_recent_launch_matching(now_wait, LAUNCH_FAST_WINDOW, |rid| {
                    !windows_by_hwnd.values().any(|tw| tw.run_id == rid)
                });
            let awaiting_first_frame = hello_acked
                && last_state == Some(GuestSessionState::DesktopReadyUnlocked)
                && windows_by_hwnd
                    .values()
                    .any(|tw| tw.host_token != 0 && tw.is_awaiting_first_frame(now_wait));
            let enum_interval = if awaiting_first_window {
                ENUM_LAUNCHING
            } else {
                ENUM_IDLE
            };
            let enum_remaining =
                enum_interval.saturating_sub(now_wait.saturating_duration_since(last_enum));
            let next_capture_remaining =
                if hello_acked && last_state == Some(GuestSessionState::DesktopReadyUnlocked) {
                    let typing = !event_queue.is_empty();
                    windows_by_hwnd
                        .iter()
                        .filter_map(|(&hwnd, tw)| {
                            if tw.host_token == 0 || capture_pool.is_in_flight(hwnd) {
                                return None;
                            }
                            if tw.resize.needs_ack() {
                                return Some(Duration::ZERO);
                            }
                            let pause = tw.capture_pause(now_wait, typing);
                            Some(pause.saturating_sub(
                                now_wait.saturating_duration_since(tw.last_capture_submit),
                            ))
                        })
                        .min()
                } else {
                    None
                };
            let wait_input = LoopWaitInput {
                hello_acked,
                has_tx_pending: !tx_queue.is_empty(),
                has_input_pending: !event_queue.is_empty(),
                awaiting_win_mapped,
                awaiting_first_window,
                awaiting_first_frame,
                enum_remaining,
                next_capture_remaining,
            };
            let wait = if sock_event.is_valid() {
                wait_input.max_wait()
            } else {
                wait_input.max_wait().min(ACTIVE_TICK)
            };
            wait_for_events(&sock_event, &capture_wake, wait);
        }

        capture_epoch = capture_epoch.wrapping_add(1).max(1);
        capture_pool.clear_completed();
        event_queue.take_all_modifier_releases_into(&mut mod_rel_buf);
        if !mod_rel_buf.is_empty() {
            release_modifier_keys(&mod_rel_buf);
        }
        logger.log("gateway connection closed; reconnecting");
        std::thread::sleep(pause_before_connect(connected.elapsed()));
    }
}
