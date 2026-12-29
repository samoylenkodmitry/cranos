use core::sync::atomic::{AtomicBool, Ordering};

use cranos_net::device::VNC_PORT;
use cranos_net::wire::{TCP_ACK, TCP_FIN};
use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::write_net_boot_disk_err_json_into;

use crate::cpu;

use super::super::listener::{ApiConnState, ConnKind};
use super::super::stack::NetStack;

static LISTENERS_ENABLED: AtomicBool = AtomicBool::new(false);

/// Enables incoming HTTP API, VNC, and CranVR TCP listeners once deferred storage and
/// interface discovery has finished, while allowing early DHCP and guest egress immediately.
pub fn enable_listeners() {
    LISTENERS_ENABLED.store(true, Ordering::Release);
}

impl NetStack {
    // RFB has no bearer authentication. The boot setting controls both
    // the TCP listener and its advertised port independently of HTTP.
    pub(in crate::net) fn vnc_port(&self) -> u16 {
        if self.vnc_disabled { 0 } else { VNC_PORT }
    }

    #[inline]
    pub(in crate::net) fn listeners_enabled(&self) -> bool {
        LISTENERS_ENABLED.load(Ordering::Acquire)
    }

    pub(in crate::net) fn pump_tx(&mut self, conn_idx: usize) {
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

    pub(in crate::net) fn reset_api_conn(&mut self, idx: usize) {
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
