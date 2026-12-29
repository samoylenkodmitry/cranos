use core::sync::atomic::Ordering;

use cranos_net::device::{BUF_SIZE, MAX_TCP_CONNS};
use cranos_net::wire::{TCP_ACK, TCP_FIN};
use cranos_runtime::net_irq::ArmOutcome;

use crate::cpu;
use crate::kprintln;

use super::super::listener::{ApiConn, ApiConnState, ConnKind};
use super::state::{NET_IRQ_ARMED, NET_IRQ_CAPABLE, NET_STATE, is_ready};

/// Returns true when any HTTP or VNC TCP connection has queued/in-flight TX data so the
/// main loop avoids halting between ACKs and sustains full Gigabit transfer throughput.
pub fn has_pending_tx() -> bool {
    if crate::wifi::wants_immediate_poll() {
        return true;
    }
    if !is_ready() {
        return false;
    }
    if let Some(st) = NET_STATE.lock().as_ref() {
        if st.pending_end.is_some() || st.pending_sleep.is_some() {
            return true;
        }
        return st.api_conns.iter().any(ApiConn::has_unsent_or_inflight);
    }
    false
}

/// Performs a single non-blocking poll of newly arrived NIC RX packets and pending TX,
/// returning `true` only if at least one packet was received or TX bytes were flushed.
pub fn poll_nonblocking_progress() -> bool {
    if !is_ready() {
        return false;
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return false;
    };
    let mut progressed = false;
    let mut buf = [0u8; BUF_SIZE];
    while let Some((iface, n)) = st.engine.deferred_host_rx.pop_into(&mut buf) {
        st.handle_background_frame(iface, &buf[..n]);
        progressed = true;
    }
    for _ in 0..128 {
        let Some((iface, n)) = st.recv_frame_any(&mut buf) else {
            break;
        };
        st.handle_background_frame(iface, &buf[..n]);
        progressed = true;
    }
    for i in 0..MAX_TCP_CONNS {
        let state = st.api_conns[i].state;
        if matches!(state, ApiConnState::Established | ApiConnState::Streaming)
            && st.api_conns[i].has_unsent_or_inflight()
        {
            let before = st.api_conns[i].tx_sent;
            st.pump_tx(i);
            if st.api_conns[i].tx_sent != before {
                progressed = true;
            }
        }
    }
    progressed
}

/// Arms wired NIC RX MSI interrupts right before Core 0 enters idle `HLT`/CC6 sleep using a
/// zero-race NAPI protocol. Returns `true` when it is safe to sleep, or `false` if an RX packet
/// is already pending (so the caller skips `HLT` and drains `net::poll()` immediately).
pub fn arm_rx_irq_for_idle() -> bool {
    if !NET_IRQ_CAPABLE.load(Ordering::Acquire) || !is_ready() {
        return true;
    }
    let Some(mut guard) = NET_STATE.try_lock() else {
        return false;
    };
    let Some(st) = guard.as_mut() else {
        return true;
    };
    if !st.engine.deferred_host_rx.is_empty() {
        return false;
    }
    let _ = crate::idt::take_net_rx_irq_pending();
    let mut armed_count = 0usize;
    let mut rx_pending = false;
    for ki in &mut st.engine.ifaces {
        match ki.hw.arm_rx_irq_for_idle() {
            ArmOutcome::ArmedForIdle => armed_count += 1,
            ArmOutcome::RxAlreadyPending => {
                rx_pending = true;
                break;
            }
            ArmOutcome::NotCapable => {}
        }
    }
    if rx_pending || crate::idt::has_net_rx_irq_pending() {
        let irq_fired = crate::idt::take_net_rx_irq_pending();
        for ki in &mut st.engine.ifaces {
            ki.hw.disarm_rx_irq_on_wake(irq_fired);
        }
        NET_IRQ_ARMED.store(false, Ordering::Release);
        return false;
    }
    NET_IRQ_ARMED.store(armed_count > 0, Ordering::Release);
    true
}

/// Masks wired NIC RX MSI interrupts immediately after Core 0 wakes from idle `HLT`/CC6 sleep
/// so active polling and burst traffic execute without interrupt storms. Returns `true` when a
/// wired NIC RX MSI interrupt woke Core 0.
pub fn on_idle_wake() -> bool {
    let was_armed = NET_IRQ_ARMED.swap(false, Ordering::AcqRel);
    let irq_fired = crate::idt::take_net_rx_irq_pending();
    if !was_armed && !irq_fired {
        return false;
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return irq_fired;
    };
    let mut woke = false;
    for ki in &mut st.engine.ifaces {
        woke |= ki.hw.disarm_rx_irq_on_wake(irq_fired);
    }
    woke
}

/// Polls the NIC RX ring for ARP, incoming ICMP ping, HTTP/KVM/OpenAI API, and VNC (:5900).
pub fn poll() {
    if NET_IRQ_ARMED.load(Ordering::Acquire) || crate::idt::has_net_rx_irq_pending() {
        let _ = on_idle_wake();
    }
    crate::wifi::poll_tick();
    if !is_ready() {
        return;
    }
    let forced;
    let sleep_due;
    {
        let mut guard = NET_STATE.lock();
        let Some(st) = guard.as_mut() else {
            return;
        };
        let now = cpu::now_nanos();
        st.poll_interfaces(now);
        let vnc_port = st.vnc_port();
        st.engine.send_beacons(now, vnc_port);
        let mut buf = [0u8; BUF_SIZE];
        while let Some((iface, n)) = st.engine.deferred_host_rx.pop_into(&mut buf) {
            st.handle_background_frame(iface, &buf[..n]);
        }
        for _ in 0..256 {
            let Some((iface, n)) = st.recv_frame_any(&mut buf) else {
                break;
            };
            st.handle_background_frame(iface, &buf[..n]);
        }
        for i in 0..MAX_TCP_CONNS {
            let state = st.api_conns[i].state;
            if state == ApiConnState::Free {
                continue;
            }
            let idle = now.saturating_sub(st.api_conns[i].last_ns);
            let expired = match state {
                ApiConnState::SynRecvd | ApiConnState::FinWait => idle > 5_000_000_000,
                ApiConnState::Established => match st.api_conns[i].kind {
                    ConnKind::Http => idle > 20_000_000_000,
                    ConnKind::Vnc => idle > 600_000_000_000,
                    ConnKind::CranVr => idle > 60_000_000_000,
                },
                ApiConnState::WaitingLlm | ApiConnState::Streaming => false,
                ApiConnState::Free => false,
            };
            if expired {
                if st.api_conns[i].is_idle_keep_alive_http() {
                    let (t, s, a) = (
                        st.api_conns[i].tuple,
                        st.api_conns[i].our_una,
                        st.api_conns[i].peer_seq,
                    );
                    st.send_tcp_on(t, s, a, TCP_ACK | TCP_FIN, &[]);
                }
                st.reset_api_conn(i);
            } else if matches!(state, ApiConnState::Established | ApiConnState::Streaming) {
                st.pump_tx(i);
            }
        }
        forced = st.pending_end.take_if(|(at, _)| now >= *at);
        sleep_due = st.pending_sleep.take_if(|at| now >= *at);
    }
    if let Some((_, goal)) = forced {
        kprintln!(
            "[net] {} without the programs, for a remote caller",
            goal.verb()
        );
        crate::interactive::checkpoint();
        crate::storage_bridge::unmount_before_restart();
        cpu::finish(goal);
    }
    if sleep_due.is_some()
        && let Err(err) = crate::s3_sleep::enter_s3()
    {
        kprintln!("[net] scheduled S3 sleep refused: {}", err);
    }
}
