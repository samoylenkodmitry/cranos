use alloc::borrow::Cow;
use alloc::boxed::Box;

use cranos_runtime::crandesk_wire::{
    CandidateV4, CodecMode, PREAMBLE_LEN, PathKind, encode_client_hello_into, make_preamble,
    validate_preamble,
};
use cranvr_proto::secure::{self, Ephemeral, HostHello, Role};
use cranvr_proto::wire::KIND_HANDSHAKE;

use crate::crandesk_app::state::{
    ActiveSession, MAX_HANDSHAKE_LEN, SessionPhase, ViewerSession, ensure_identity, random_nonce_32,
};
use crate::net;

use super::packet::{PollScratch, enqueue_sealed_control, flush_tcp_tx};

pub(super) fn poll_preamble(sess: &mut ViewerSession, io: &mut PollScratch) {
    let SessionPhase::HandshakePreamble { stream, rx_buf } = &mut sess.phase else {
        return;
    };
    if let Err(e) = flush_tcp_tx(stream, &mut io.pending_tcp, &mut io.pkt_pool) {
        io.fatal_err = Some(Cow::Borrowed(e));
        return;
    }
    let mut tmp = [0u8; 64];
    match stream.try_read_nonblocking(&mut tmp) {
        Ok(Some(0)) => io.fatal_err = Some(Cow::Borrowed("peer closed during preamble")),
        Ok(Some(n)) => rx_buf.extend_from_slice(&tmp[..n]),
        Ok(None) => {}
        Err(e) => io.fatal_err = Some(Cow::Borrowed(e)),
    }
    if io.fatal_err.is_some() || rx_buf.len() < PREAMBLE_LEN {
        return;
    }
    let mut peer_preamble = [0u8; PREAMBLE_LEN];
    peer_preamble.copy_from_slice(&rx_buf[..PREAMBLE_LEN]);
    rx_buf.drain(..PREAMBLE_LEN);
    if let Err(e) = validate_preamble(&peer_preamble) {
        io.fatal_err = Some(Cow::Borrowed(e));
        return;
    }
    let Ok(eph) = Ephemeral::new() else {
        io.fatal_err = Some(Cow::Borrowed("X25519 key generation failed"));
        return;
    };
    let pub_eph = eph.public();
    let mut pkt = io.pkt_pool.take_empty();
    pkt.extend_from_slice(&((1 + pub_eph.len()) as u32).to_le_bytes());
    pkt.push(KIND_HANDSHAKE);
    pkt.extend_from_slice(&pub_eph);
    io.pending_tcp.push_back(pkt);
    let leftover = core::mem::take(rx_buf);
    let dummy = core::mem::replace(&mut sess.phase, SessionPhase::Connecting);
    if let SessionPhase::HandshakePreamble { stream, .. } = dummy {
        sess.phase = SessionPhase::HandshakeHostHello {
            stream,
            eph,
            my_preamble: make_preamble(),
            peer_preamble,
            rx_buf: leftover,
        };
    }
}

pub(super) fn poll_host_hello(sess: &mut ViewerSession, io: &mut PollScratch) {
    let SessionPhase::HandshakeHostHello {
        stream,
        eph,
        my_preamble,
        peer_preamble,
        rx_buf,
    } = &mut sess.phase
    else {
        return;
    };
    if let Err(e) = flush_tcp_tx(stream, &mut io.pending_tcp, &mut io.pkt_pool) {
        io.fatal_err = Some(Cow::Borrowed(e));
        return;
    }
    let mut tmp = [0u8; 512];
    loop {
        match stream.try_read_nonblocking(&mut tmp) {
            Ok(Some(0)) => {
                io.fatal_err = Some(Cow::Borrowed("peer closed during handshake"));
                break;
            }
            Ok(Some(n)) => {
                rx_buf.extend_from_slice(&tmp[..n]);
                if rx_buf.len() > MAX_HANDSHAKE_LEN + 4 {
                    io.fatal_err = Some(Cow::Borrowed("oversized handshake packet"));
                    break;
                }
            }
            Ok(None) => break,
            Err(e) => {
                io.fatal_err = Some(Cow::Borrowed(e));
                break;
            }
        }
    }
    if io.fatal_err.is_some() || rx_buf.len() < 4 {
        return;
    }
    let pkt_len = u32::from_le_bytes([rx_buf[0], rx_buf[1], rx_buf[2], rx_buf[3]]) as usize;
    if pkt_len == 0 || pkt_len > MAX_HANDSHAKE_LEN {
        io.fatal_err = Some(Cow::Borrowed("invalid handshake length"));
        return;
    }
    if rx_buf.len() < 4 + pkt_len {
        return;
    }
    let parsed = {
        let body = &rx_buf[4..4 + pkt_len];
        if body.first().copied() != Some(KIND_HANDSHAKE) {
            Err("missing HostHello")
        } else {
            HostHello::parse(&body[1..]).map_err(|_| "malformed HostHello")
        }
    };
    rx_buf.drain(..4 + pkt_len);
    let host_hello = match parsed {
        Ok(v) => v,
        Err(msg) => {
            io.fatal_err = Some(Cow::Borrowed(msg));
            return;
        }
    };
    let transcript = secure::transcript_hash(
        my_preamble,
        peer_preamble,
        &eph.public(),
        &host_hello.ephemeral,
        &host_hello.key,
    );
    if !secure::verify_host(&host_hello.key, &transcript, &host_hello.signature) {
        io.fatal_err = Some(Cow::Borrowed("invalid host signature"));
        return;
    }
    let Ok(shared) = eph.agree(&host_hello.ephemeral) else {
        io.fatal_err = Some(Cow::Borrowed("X25519 agreement failed"));
        return;
    };
    let identity = ensure_identity();
    let mut ch = secure::derive(Role::Client, &shared, &transcript);
    // Flight 3: Sealed ClientAuth.
    let sig = secure::sign_as_client(&identity, &transcript);
    let ab = io.pbuf.begin(KIND_HANDSHAKE);
    ab.extend_from_slice(&identity.public_key());
    ab.extend_from_slice(&sig);
    if let Ok(framed) = ch.tcp_tx.seal(&mut io.pbuf) {
        io.pending_tcp.push_back(io.pkt_pool.take_copy(framed));
    }
    // ControlMsg::ClientHello requesting CodecMode::Tiles.
    let local_ip = net::primary_ipv4().unwrap_or([0; 4]);
    let cand_arr = [CandidateV4 {
        ip: local_ip,
        port: sess.media_udp_port,
        kind: PathKind::Lan,
    }];
    let cands: &[CandidateV4] = if local_ip != [0; 4] { &cand_arr } else { &[] };
    let nonce = random_nonce_32();
    encode_client_hello_into(
        "CranOS",
        cranos_runtime::crandesk_wire::CRANOS_CAPS,
        cands,
        CodecMode::Tiles,
        60,
        30_000_000,
        &nonce,
        &mut io.wire_scratch,
    );
    enqueue_sealed_control(
        &mut io.pbuf,
        &mut ch.tcp_tx,
        &mut io.pending_tcp,
        &mut io.pkt_pool,
        &io.wire_scratch,
    );
    let leftover = core::mem::take(rx_buf);
    let dummy = core::mem::replace(&mut sess.phase, SessionPhase::Connecting);
    if let SessionPhase::HandshakeHostHello { stream, .. } = dummy {
        sess.phase = SessionPhase::Active(Box::new(ActiveSession {
            stream,
            tcp_tx: ch.tcp_tx,
            tcp_rx: ch.tcp_rx,
            udp_tx: ch.udp_tx,
            udp_rx: ch.udp_rx,
            rx_buf: leftover,
            ready: false,
            awaiting_approval: false,
        }));
    }
}
