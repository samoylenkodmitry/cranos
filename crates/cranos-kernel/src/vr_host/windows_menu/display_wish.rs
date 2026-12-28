use cranos_runtime::gpu_service::HOST_NVENC_CHANNELS;
use cranvr_proto::message::{DESKTOP_STREAM, DesktopWish, HostMsg};

use super::super::state::{Ipv4Outbox, VrHostState};

impl VrHostState {
    pub(in crate::vr_host) fn handle_display_wish(
        &mut self,
        stream: u8,
        wish: DesktopWish,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) {
        if stream == DESKTOP_STREAM {
            let mut emit_stop = None;
            if let Some(sess) = self.session.as_mut() {
                let was_enabled = sess.desktop_wish.enabled;
                sess.desktop_wish = wish;
                if was_enabled && !wish.enabled {
                    emit_stop = Some(sess.transport);
                }
            }
            if let Some(transport) = emit_stop {
                let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
                out_tcp.clear();
                if let Some(sess) = self.session.as_mut() {
                    let _ = sess.core.send_control(
                        &HostMsg::DisplayStream {
                            stream: DESKTOP_STREAM,
                            params: None,
                        },
                        &mut out_tcp,
                    );
                }
                self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
                self.reclaim_tcp_scratch(out_tcp);
            }
            self.desktop_idle_slept_seq = 0;
            if !wish.enabled {
                self.begin_channel_close(0);
            }
            return;
        }
        let Some(slot_idx) = cranvr_proto::message::window_index(stream).map(usize::from) else {
            return;
        };
        let ch = 1 + slot_idx;
        if ch >= HOST_NVENC_CHANNELS {
            return;
        }
        let mut notify_stopped = false;
        if let Some(sess) = self.session.as_mut()
            && let Some(entry) = sess.lifted.iter_mut().find(|l| l.slot == slot_idx)
        {
            let was = entry.wish.is_some_and(|w| w.enabled);
            entry.wish = wish.enabled.then_some(wish);
            if was && !wish.enabled {
                notify_stopped = true;
            }
        }
        if !wish.enabled {
            self.begin_channel_close(ch);
            if notify_stopped && self.session.is_some() {
                let mut out_tcp = core::mem::take(&mut self.tcp_scratch);
                out_tcp.clear();
                let transport = {
                    let sess = self.session.as_mut().expect("checked");
                    let _ = sess.core.send_control(
                        &HostMsg::DisplayStream {
                            stream,
                            params: None,
                        },
                        &mut out_tcp,
                    );
                    sess.transport
                };
                self.emit_tcp_slice_to_peer(transport, &out_tcp, now_ns, outbox);
                self.reclaim_tcp_scratch(out_tcp);
            }
        }
    }
}
