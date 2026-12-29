use core::sync::atomic::{AtomicU16, Ordering};
use std::sync::{Mutex, MutexGuard};

use cranos_runtime::kernel_system_ui_vr_host_hotpath::with_joined_pair_str;

use crate::gpu_bridge;
use crate::net::{self, CRANVR_MEDIA_PORT, CRANVR_PORT, UdpSubId, VrNetEvent};
use crate::{cpu, vr_runtime};

use super::super::state::{Ipv4Outbound, Ipv4Outbox, PeerTransport, PollIoScratch, VrHostState};

static VR_HOST: Mutex<Option<VrHostState>> = Mutex::new(None);

pub(super) fn host_lock() -> MutexGuard<'static, Option<VrHostState>> {
    VR_HOST.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) fn with_host<R>(f: impl FnOnce(&mut VrHostState) -> R) -> R {
    let mut guard = host_lock();
    let st = guard.get_or_insert_with(VrHostState::new);
    st.ensure_init();
    f(st)
}

static POLL_IO_SCRATCH: Mutex<PollIoScratch> = Mutex::new(PollIoScratch::new());

pub(super) fn flush_ipv4_outbox(outbox: &mut Ipv4Outbox) {
    let Ipv4Outbox {
        items,
        pkt_pool,
        batch_pool,
    } = outbox;
    for item in items.drain(..) {
        match item {
            Ipv4Outbound::TcpSend { conn_id, data } => {
                if !net::vr_tcp_send(conn_id, &data) {
                    net::vr_tcp_close(conn_id);
                    with_host(|st| {
                        st.ipv4_tcp_rejected = st.ipv4_tcp_rejected.saturating_add(1);
                        if let Some(s) = st.session.as_mut()
                            && s.transport.matches_ipv4_conn(conn_id)
                        {
                            s.tcp_failed = true;
                        }
                    });
                }
                pkt_pool.recycle(data);
            }
            Ipv4Outbound::TcpClose { conn_id } => {
                net::vr_tcp_close(conn_id);
            }
            Ipv4Outbound::UdpSend {
                iface,
                dst_ip,
                dst_mac,
                src_port,
                dst_port,
                payload,
            } => {
                net::vr_udp_send_batch(
                    iface,
                    dst_ip,
                    dst_mac,
                    src_port,
                    dst_port,
                    core::slice::from_ref(&payload),
                );
                pkt_pool.recycle(payload);
            }
            Ipv4Outbound::UdpSendBatch {
                iface,
                dst_ip,
                dst_mac,
                src_port,
                dst_port,
                mut payloads,
            } => {
                net::vr_udp_send_batch(iface, dst_ip, dst_mac, src_port, dst_port, &payloads);
                for pkt in payloads.drain(..) {
                    pkt_pool.recycle(pkt);
                }
                if payloads.capacity() > 0 && payloads.capacity() <= 256 && batch_pool.len() < 8 {
                    batch_pool.push(payloads);
                }
            }
        }
    }
}

static VR_DISC_SUB_ID: AtomicU16 = AtomicU16::new(0);
static VR_MEDIA_SUB_ID: AtomicU16 = AtomicU16::new(0);

/// Polls bare-metal CranVR transports (Ethernet/Wi-Fi IPv4 + USB 3.0 IPv6), Protocol v26 session
/// logic, on-demand GPU-service NVENC channels, separate cursor updates, and universal VR bus queues.
pub fn poll() {
    if net::is_ready() {
        if VR_DISC_SUB_ID.load(Ordering::Acquire) == 0
            && let Ok(id) = net::subscribe_udp(CRANVR_PORT, true)
        {
            VR_DISC_SUB_ID.store(id.0, Ordering::Release);
        }
        if VR_MEDIA_SUB_ID.load(Ordering::Acquire) == 0
            && let Ok(id) = net::subscribe_udp(CRANVR_MEDIA_PORT, false)
        {
            VR_MEDIA_SUB_ID.store(id.0, Ordering::Release);
        }
    }
    let mut scratch = {
        let mut guard = POLL_IO_SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
        core::mem::take(&mut *guard)
    };
    scratch.clear_bounded();

    let disc_sub = VR_DISC_SUB_ID.load(Ordering::Acquire);
    if disc_sub != 0 {
        net::drain_udp(UdpSubId(disc_sub), &mut scratch.ipv4_disc_udp);
    }
    let media_sub = VR_MEDIA_SUB_ID.load(Ordering::Acquire);
    if media_sub != 0 {
        net::drain_udp(UdpSubId(media_sub), &mut scratch.ipv4_media_udp);
    }
    net::drain_vr_events(&mut scratch.ipv4_events);

    let now_ns = cpu::now_nanos();
    gpu_bridge::pump_vr_bus(now_ns);

    with_host(|st| {
        let outbox = &mut scratch.outbox;
        // The protocol has already sealed the refused TCP record. Later
        // records cannot repair that gap. Retire only the affected session.
        if st.session.as_ref().is_some_and(|s| s.tcp_failed) {
            st.teardown_session("TCP transmit rejected", now_ns, outbox);
        }
        for dgram in scratch.ipv4_disc_udp.drain(..) {
            st.handle_discovery_udp_ipv4(
                dgram.iface,
                dgram.src_ip,
                dgram.src_mac,
                dgram.src_port,
                &dgram.payload,
                outbox,
            );
        }
        for dgram in scratch.ipv4_media_udp.drain(..) {
            st.feed_session_udp_ipv4(dgram, now_ns, outbox);
        }
        for ev in scratch.ipv4_events.drain(..) {
            match ev {
                VrNetEvent::TcpAccepted {
                    iface,
                    link_kind,
                    conn_id,
                    peer_ip,
                    peer_mac,
                } => {
                    st.accept_transport_conn(
                        PeerTransport::Ipv4 {
                            iface,
                            link_kind,
                            conn_id,
                            peer_ip,
                            peer_mac,
                            udp_port: None,
                        },
                        now_ns,
                        outbox,
                    );
                }
                VrNetEvent::TcpData { conn_id, data } => {
                    st.feed_session_tcp(|tr| tr.matches_ipv4_conn(conn_id), &data, now_ns, outbox);
                }
                VrNetEvent::TcpClosed { conn_id } => {
                    if let Some(label) = st
                        .session
                        .as_ref()
                        .filter(|s| s.transport.matches_ipv4_conn(conn_id))
                        .map(|s| s.transport.label())
                    {
                        with_joined_pair_str::<64, _>(label, " TCP closed", |reason| {
                            st.teardown_session(reason, now_ns, outbox);
                        });
                    }
                }
            }
        }

        st.poll_usb_transport(now_ns, outbox);
        st.sync_game_exit_override();
        st.poll_gpu_lease(now_ns);
        st.poll_nvenc_events(now_ns, outbox);
        st.poll_recommend_bench(now_ns, outbox);
        st.pump_nvenc_channels(now_ns);
        st.send_capture_notes(now_ns, outbox);
        st.poll_cursor_and_session_updates(now_ns, outbox);

        // Flush any USB frames queued during session/NVENC work.
        st.flush_usb_tx();
    });

    if !scratch.outbox.items.is_empty() {
        flush_ipv4_outbox(&mut scratch.outbox);
    }
    scratch.clear_bounded();
    {
        let mut guard = POLL_IO_SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
        *guard = scratch;
    }
    gpu_bridge::pump_vr_bus(cpu::now_nanos());
}

/// Returns `true` when bare-metal CranVR has immediate streaming, in-flight NVENC, or
/// GPU-service acquisition work. Idle connected desktop sessions return `false` so Core 0
/// can enter deep sleep between 4 ms LAPIC ticks.
pub fn is_busy() -> bool {
    if vr_runtime::is_connected() && gpu_bridge::has_vr_bus_clients() {
        return true;
    }
    let guard = host_lock();
    let Some(st) = guard.as_ref() else {
        return false;
    };
    st.has_active_nvenc_work()
}
