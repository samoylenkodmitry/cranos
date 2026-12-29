use cranos_runtime::gpu_service::HOST_NVENC_CHANNELS;
use cranos_runtime::vr_host_hotpath::UdpPacketArena;

use crate::net::{self, CRANVR_MEDIA_PORT};
use crate::vr_captures::Then;
use crate::{desktop_bridge, gpu_bridge, kprintln, vr_runtime};

use super::channels::ChannelPhase;
use super::host_state::VrHostState;
use super::outbox::{Ipv4Outbox, PeerTransport};

impl VrHostState {
    pub(in crate::vr_host) fn emit_tcp_slice_to_peer(
        &mut self,
        transport: PeerTransport,
        data: &[u8],
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        if data.is_empty() {
            return;
        }
        match transport {
            PeerTransport::Ipv4 { conn_id, .. } => {
                outbox.push_tcp_slice(conn_id, data);
            }
            PeerTransport::UsbIpv6 { conn_id, .. } => {
                if let Some(stack) = self.usb_stack.as_mut()
                    && !stack.tcp_send(conn_id, data, now_ns)
                {
                    stack.tcp_close(conn_id, now_ns);
                    self.usb_tcp_rejected = self.usb_tcp_rejected.saturating_add(1);
                    if let Some(s) = self.session.as_mut()
                        && s.transport.matches_usb_conn(conn_id)
                    {
                        s.tcp_failed = true;
                    }
                }
            }
        }
    }

    pub(in crate::vr_host) fn close_peer(
        &mut self,
        transport: PeerTransport,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        match transport {
            PeerTransport::Ipv4 { conn_id, .. } => {
                outbox.push_tcp_close(conn_id);
            }
            PeerTransport::UsbIpv6 { conn_id, .. } => {
                if let Some(stack) = self.usb_stack.as_mut() {
                    stack.tcp_close(conn_id, now_ns);
                }
            }
        }
    }

    pub(in crate::vr_host) fn send_usb_udp(
        &mut self,
        ip: [u8; 16],
        mac: [u8; 6],
        src_port: u16,
        dst_port: u16,
        payloads: &[impl AsRef<[u8]>],
    ) {
        let count = payloads.len();
        let rejected = self.usb_stack.as_mut().map_or(count, |stack| {
            stack.send_udp_batch(
                ip,
                Some(mac),
                src_port,
                dst_port,
                payloads,
                net::usb::flush_tx,
            )
        });
        self.usb_udp_attempted = self.usb_udp_attempted.saturating_add(count as u64);
        self.usb_udp_rejected = self.usb_udp_rejected.saturating_add(rejected as u64);
    }

    pub(in crate::vr_host) fn emit_udp_arena_to_peer(
        &mut self,
        transport: PeerTransport,
        arena: &UdpPacketArena,
        outbox: &mut Ipv4Outbox,
    ) {
        if arena.is_empty() {
            return;
        }
        match transport {
            PeerTransport::Ipv4 {
                iface,
                peer_ip,
                peer_mac,
                udp_port: Some(port),
                ..
            } => {
                outbox.push_udp_arena(
                    iface,
                    peer_ip,
                    Some(peer_mac),
                    CRANVR_MEDIA_PORT,
                    port,
                    arena,
                );
            }
            PeerTransport::UsbIpv6 {
                peer_ip,
                peer_mac,
                udp_port: Some(port),
                ..
            } => {
                arena.for_each_slice_chunk::<128>(|chunk| {
                    self.send_usb_udp(peer_ip, peer_mac, CRANVR_MEDIA_PORT, port, chunk);
                });
            }
            _ => {}
        }
    }

    pub(in crate::vr_host) fn teardown_session(
        &mut self,
        reason: &str,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        if let Some(mut sess) = self.session.take() {
            kprintln!(
                "[vr] session closed ({}, reason={}, frames={})",
                sess.transport.label(),
                reason,
                sess.frames_sent()
            );
            if let Some(rec) = sess.active_recording.take() {
                match rec.finish_and_store(Then::Toast("Saved recording")) {
                    Ok(summary) => {
                        kprintln!(
                            "[vr] finalized MP4 on disconnect ({} frames, {} ms)",
                            summary.video_frames,
                            summary.duration_ms
                        );
                    }
                    Err(err) => {
                        kprintln!("[vr] discarded incomplete recording on disconnect: {err}")
                    }
                }
            }
            sess.client_capture_rx.clear();
            if sess.desktop_grant_id.take().is_some() {
                desktop_bridge::revoke_host_desktop();
            }
            vr_runtime::on_session_disconnected();
            self.close_peer(sess.transport, now_ns, outbox);
        }
        for ch in 0..HOST_NVENC_CHANNELS {
            self.begin_channel_close(ch);
        }
        self.desktop_idle_slept_seq = 0;
        self.lease_acquiring = None;
    }

    pub(in crate::vr_host) fn begin_channel_close(&mut self, ch: usize) {
        let next = match &mut self.channels[ch] {
            ChannelPhase::Idle | ChannelPhase::Closing { .. } => return,
            ChannelPhase::InitPending { .. } => ChannelPhase::Closing {
                has_slot: [false, false],
                in_flight: [false, false],
                freeing: [false, false],
                shutdown_sent: false,
            },
            ChannelPhase::AllocSlot { next_slot, .. } => ChannelPhase::Closing {
                has_slot: [*next_slot >= 1, false],
                in_flight: [false, false],
                freeing: [false, false],
                shutdown_sent: false,
            },
            ChannelPhase::Ready { in_flight, .. } => ChannelPhase::Closing {
                has_slot: [true, true],
                in_flight: *in_flight,
                freeing: [false, false],
                shutdown_sent: false,
            },
        };
        self.channels[ch] = next;
        self.drive_channel_close(ch);
    }

    pub(in crate::vr_host) fn drive_channel_close(&mut self, ch: usize) {
        let ChannelPhase::Closing {
            has_slot,
            in_flight,
            freeing,
            shutdown_sent,
        } = &mut self.channels[ch]
        else {
            return;
        };
        if !gpu_bridge::is_host_nvenc_available() {
            self.channels[ch] = ChannelPhase::Idle;
            return;
        }
        if freeing[0] || freeing[1] || *shutdown_sent {
            return;
        }
        for slot in 0..2usize {
            if has_slot[slot] {
                if in_flight[slot] {
                    return;
                }
                if gpu_bridge::host_nvenc_free_slot(ch, slot as u32).is_ok() {
                    freeing[slot] = true;
                }
                return;
            }
        }
        if gpu_bridge::host_nvenc_shutdown(ch).is_ok() {
            *shutdown_sent = true;
        } else {
            self.channels[ch] = ChannelPhase::Idle;
        }
    }
}
