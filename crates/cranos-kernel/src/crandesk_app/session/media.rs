use cranos_runtime::crandesk_wire::{
    KIND_CURSOR, KIND_PROBE_ACK, KIND_TILE, decode_cursor_pos, decode_probe_ack, encode_feedback,
};
use cranpose_ui::ImageBitmap;
use cranvr_proto::secure::{UdpRx, UdpTx};
use cranvr_proto::wire::KIND_DATAGRAM;

use crate::crandesk_app::state::{BITMAP_MIN_INTERVAL_NS, ViewerSession};
use crate::net;

use super::packet::{PollScratch, enqueue_sealed_datagram};

pub(super) fn drain_media_udp(
    sess: &mut ViewerSession,
    udp_tx: &UdpTx,
    udp_rx: &mut UdpRx,
    io: &mut PollScratch,
) {
    let Some(sub) = sess.media_udp_sub else {
        return;
    };
    io.udp_rx_scratch.clear();
    net::drain_udp(sub, &mut io.udp_rx_scratch);
    let mut saw_frame_end = false;
    let mut tile_error = false;
    for mut dg in io.udp_rx_scratch.drain(..) {
        let Ok(content) = udp_rx.open(&mut dg.payload) else {
            continue;
        };
        if content.len() < 2 || content[0] != KIND_DATAGRAM {
            continue;
        }
        let inner = &content[1..];
        match inner[0] {
            KIND_PROBE_ACK => {
                if let Some(ack) = decode_probe_ack(inner) {
                    let rtt_ns = io.now.saturating_sub(ack.t0_ns);
                    sess.rtt_us = Some((rtt_ns / 1_000).min(u32::MAX as u64) as u32);
                    io.ui_dirty = true;
                }
            }
            KIND_CURSOR => {
                if let Some(c) = decode_cursor_pos(inner) {
                    sess.cursor_x = c.x;
                    sess.cursor_y = c.y;
                    sess.cursor_visible = c.visible;
                    io.ui_dirty = true;
                }
            }
            KIND_TILE => match sess.tiles.push_tile_datagram(inner) {
                Ok(Some(frame_end)) => {
                    sess.bitmap_dirty = true;
                    if frame_end {
                        saw_frame_end = true;
                    }
                }
                Ok(None) => {}
                Err(_) => {
                    tile_error = true;
                }
            },
            _ => {}
        }
    }
    if tile_error {
        let fb_pkt = encode_feedback(0, true, 1);
        enqueue_sealed_datagram(
            &mut io.pbuf,
            udp_tx,
            &mut io.pending_udp,
            &mut io.pkt_pool,
            &fb_pkt,
        );
    }
    if sess.bitmap_dirty
        && sess.tiles.width > 0
        && sess.tiles.height > 0
        && (saw_frame_end || io.now.saturating_sub(sess.last_bitmap_ns) >= BITMAP_MIN_INTERVAL_NS)
        && let Ok(bmp) =
            ImageBitmap::from_rgba8(sess.tiles.width, sess.tiles.height, sess.tiles.rgba.clone())
    {
        sess.bitmap = Some(bmp);
        sess.bitmap_dirty = false;
        sess.last_bitmap_ns = io.now;
        sess.frames_in_window = sess.frames_in_window.saturating_add(1);
        if io.now.saturating_sub(sess.fps_window_ns) >= 1_000_000_000 {
            sess.fps = sess.frames_in_window;
            sess.frames_in_window = 0;
            sess.fps_window_ns = io.now;
        }
        io.ui_dirty = true;
    }
}
