use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use cranos_runtime::crandesk_wire::{
    CRANDESK_PORT, DiscoveryAnswer, KIND_DISC_ANSWER, KIND_DISC_PEERS_ANSWER, KIND_DISC_QUERY,
    MAGIC, PathKind, build_android_shell_host_cmd, decode_discovery_answer_into,
    decode_peers_answer_into, encode_discovery_answer_into, encode_discovery_query,
    encode_peers_query, parse_android_shell_launch_output,
};
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::{
    write_crandesk_found_hosts_status_into, write_crandesk_prefixed_status_into,
    write_crandesk_usb_active_status_into, write_crandesk_usb_started_status_into,
};
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::assign_str_reusing_capacity;
use cranvr_proto::identity::to_hex;

use crate::adb;
use crate::cpu;
use crate::net;

use super::session::start_connect;
use super::state::{
    CranDeskState, DiscoveredPeer, DiscoveryReply, MAX_PEERS, STATE, bump_rev, ensure_identity,
    self_fingerprint,
};

pub(super) fn execute_scan() {
    let nonce = cpu::now_nanos() | 1;
    let gossip_nonce = nonce.wrapping_add(0x101) | 1;
    let query_arr = encode_discovery_query(nonce);
    let query = STATE.lock().pkt_pool.take_copy(&query_arr);
    let sent = net::udp_send_batch(
        None,
        [255, 255, 255, 255],
        Some([0xff; 6]),
        CRANDESK_PORT,
        CRANDESK_PORT,
        core::slice::from_ref(&query),
    );
    let mut st = STATE.lock();
    st.pkt_pool.recycle(query);
    st.scan_nonce = nonce;
    st.gossip_nonce = gossip_nonce;
    let msg = if sent > 0 {
        "Scanning LAN & peer gossip for CranDesk hosts..."
    } else {
        "Waiting for network interface..."
    };
    assign_str_reusing_capacity(&mut st.status, msg);
    bump_rev();
}

pub(super) fn execute_launch_usb_android() {
    if crate::xhci::adb_info().is_none() {
        assign_str_reusing_capacity(
            &mut STATE.lock().status,
            "No USB Android device attached (enable USB debugging & plug in)",
        );
        bump_rev();
        return;
    }
    let id = ensure_identity();
    let pub_hex = to_hex(&id.public_key());
    {
        assign_str_reusing_capacity(
            &mut STATE.lock().status,
            "Launching CranDesk host over bare-metal USB ADB...",
        );
    }
    bump_rev();

    let cmd = build_android_shell_host_cmd(&pub_hex, CRANDESK_PORT);
    match adb::shell(&cmd, 12_000) {
        Ok(out) => match parse_android_shell_launch_output(&out) {
            Ok((model, Some(ip))) => {
                let now = cpu::now_nanos();
                {
                    let mut st = STATE.lock();
                    if let Some(existing) = st.peers.iter_mut().find(|p| p.ip == ip) {
                        assign_str_reusing_capacity(&mut existing.name, &model);
                        existing.port = CRANDESK_PORT;
                        existing.last_seen_ns = now;
                    } else if st.peers.len() < MAX_PEERS {
                        st.peers.push(DiscoveredPeer {
                            name: model.clone(),
                            ip,
                            port: CRANDESK_PORT,
                            fingerprint: [0; 8],
                            path_kind: PathKind::classify_ipv4(ip),
                            last_seen_ns: now,
                        });
                    }
                    st.peers_arc = Some(Arc::from(st.peers.as_slice()));
                    write_crandesk_usb_active_status_into(
                        &mut st.status,
                        &model,
                        ip,
                        CRANDESK_PORT,
                    );
                }
                bump_rev();
                start_connect(ip, CRANDESK_PORT, model);
            }
            Ok((model, None)) => {
                write_crandesk_usb_started_status_into(
                    &mut STATE.lock().status,
                    &model,
                    CRANDESK_PORT,
                );
                bump_rev();
                execute_scan();
            }
            Err(err) => {
                write_crandesk_prefixed_status_into(
                    &mut STATE.lock().status,
                    "USB Android launch failed: ",
                    &err,
                );
                bump_rev();
            }
        },
        Err(err) => {
            write_crandesk_prefixed_status_into(&mut STATE.lock().status, "USB ADB failed: ", &err);
            bump_rev();
        }
    }
}

pub(super) fn poll_discovery() {
    let (sub_id, mut incoming) = {
        let mut st = STATE.lock();
        if st.udp_sub.is_none() {
            match net::subscribe_udp(CRANDESK_PORT, true) {
                Ok(id) => st.udp_sub = Some(id),
                Err(_) => return,
            }
        }
        let Some(id) = st.udp_sub else {
            return;
        };
        (id, core::mem::take(&mut st.udp_rx_scratch))
    };

    incoming.clear();
    net::drain_udp(sub_id, &mut incoming);
    if incoming.is_empty() {
        STATE.lock().udp_rx_scratch = incoming;
        return;
    }

    let now = cpu::now_nanos();
    let self_fp = self_fingerprint();
    let local_ip = net::primary_ipv4().unwrap_or([0; 4]);
    let mut replies: Vec<DiscoveryReply>;
    let mut changed = false;

    {
        let mut guard = STATE.lock();
        let CranDeskState {
            sharing,
            scan_nonce,
            gossip_nonce,
            last_queries_answered,
            peers,
            peers_arc,
            status,
            session,
            udp_rx_scratch,
            disc_replies_scratch,
            pkt_pool,
            wire_scratch,
            disc_ans_scratch,
            disc_hints_scratch,
            ..
        } = &mut *guard;
        replies = core::mem::take(disc_replies_scratch);
        replies.clear();
        let mut peers_changed = false;
        let scan_nonce = *scan_nonce;
        let gossip_nonce = *gossip_nonce;
        let ans = disc_ans_scratch.get_or_insert_with(|| DiscoveryAnswer {
            port: 0,
            fingerprint: [0; 8],
            caps: 0,
            name: String::new(),
            candidates_v4: Vec::with_capacity(4),
        });
        for pkt in incoming.drain(..) {
            if pkt.payload.len() < 15 || pkt.payload[0..4] != MAGIC {
                continue;
            }
            match pkt.payload[4] {
                KIND_DISC_QUERY if *sharing => {
                    let nonce = u64::from_le_bytes([
                        pkt.payload[7],
                        pkt.payload[8],
                        pkt.payload[9],
                        pkt.payload[10],
                        pkt.payload[11],
                        pkt.payload[12],
                        pkt.payload[13],
                        pkt.payload[14],
                    ]);
                    encode_discovery_answer_into(
                        nonce,
                        pkt.local_ip,
                        CRANDESK_PORT,
                        self_fp,
                        "CranOS",
                        wire_scratch,
                    );
                    replies.push((
                        Some(pkt.iface),
                        pkt.src_ip,
                        Some(pkt.src_mac),
                        pkt.src_port,
                        pkt_pool.take_copy(wire_scratch),
                    ));
                    *last_queries_answered = last_queries_answered.wrapping_add(1);
                    changed = true;
                }
                KIND_DISC_ANSWER => {
                    if decode_discovery_answer_into(&pkt.payload, scan_nonce, ans) {
                        if ans.fingerprint == self_fp || pkt.src_ip == local_ip {
                            continue;
                        }
                        let mut best_ip = pkt.src_ip;
                        let mut best_port = ans.port;
                        let mut best_kind = PathKind::classify_ipv4(pkt.src_ip);
                        for cand in &ans.candidates_v4 {
                            if cand.ip != local_ip && (cand.kind as u8) < (best_kind as u8) {
                                best_ip = cand.ip;
                                best_port = cand.port;
                                best_kind = cand.kind;
                            }
                        }
                        let is_new_lan_host = !peers
                            .iter()
                            .any(|p| p.fingerprint == ans.fingerprint && p.fingerprint != [0; 8]);
                        if let Some(existing) = peers.iter_mut().find(|p| {
                            (p.fingerprint != [0; 8] && p.fingerprint == ans.fingerprint)
                                || p.ip == best_ip
                        }) {
                            assign_str_reusing_capacity(&mut existing.name, &ans.name);
                            existing.ip = best_ip;
                            existing.port = best_port;
                            existing.fingerprint = ans.fingerprint;
                            existing.path_kind = best_kind;
                            existing.last_seen_ns = now;
                            peers_changed = true;
                        } else if peers.len() < MAX_PEERS {
                            peers.push(DiscoveredPeer {
                                name: ans.name.clone(),
                                ip: best_ip,
                                port: best_port,
                                fingerprint: ans.fingerprint,
                                path_kind: best_kind,
                                last_seen_ns: now,
                            });
                            peers_changed = true;
                        }
                        // Ask LAN-discovered hosts for cross-subnet/Tailscale peer hints via gossip.
                        if is_new_lan_host && gossip_nonce != 0 {
                            let pq = encode_peers_query(gossip_nonce);
                            replies.push((
                                Some(pkt.iface),
                                pkt.src_ip,
                                Some(pkt.src_mac),
                                ans.port,
                                pkt_pool.take_copy(&pq),
                            ));
                        }
                        if session.is_none() {
                            write_crandesk_found_hosts_status_into(status, peers.len());
                        }
                        changed = true;
                    }
                }
                KIND_DISC_PEERS_ANSWER
                    if decode_peers_answer_into(&pkt.payload, gossip_nonce, disc_hints_scratch) =>
                {
                    for h in disc_hints_scratch.iter() {
                        if h.ip == local_ip || peers.iter().any(|p| p.ip == h.ip) {
                            continue;
                        }
                        let q = encode_discovery_query(scan_nonce);
                        replies.push((None, h.ip, None, h.port, pkt_pool.take_copy(&q)));
                    }
                }
                _ => {}
            }
        }
        if peers_changed {
            *peers_arc = Some(Arc::from(peers.as_slice()));
        }
        *udp_rx_scratch = incoming;
    }

    if !replies.is_empty() {
        for (iface, dst_ip, dst_mac, dst_port, payload) in &replies {
            let _ = net::udp_send_batch(
                *iface,
                *dst_ip,
                *dst_mac,
                CRANDESK_PORT,
                *dst_port,
                core::slice::from_ref(payload),
            );
        }
        let mut guard = STATE.lock();
        for (_, _, _, _, payload) in replies.drain(..) {
            guard.pkt_pool.recycle(payload);
        }
        guard.disc_replies_scratch = replies;
    } else {
        STATE.lock().disc_replies_scratch = replies;
    }
    if changed {
        bump_rev();
    }
}
