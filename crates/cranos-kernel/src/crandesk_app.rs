//! Preinstalled native CranDesk application for CranOS.
//!
//! Speaks the `CRDK` v1 discovery protocol directly over CranOS's bare-metal UDP stack
//! (`net::subscribe_udp(9970, true)` / `net::udp_send_batch`) with zero Linux VM or relay
//! server, and mounts a native Cranpose window via [`crate::embedded_apps`].

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranpose::{prelude::*, rememberWindowStateAt};
use cranpose::text::{FontWeight, TextUnit};
use cranpose_core::remember;
use cranpose_ui::{
    Alignment, BoxSpec, Color, ColumnSpec, HorizontalAlignment, LinearArrangement, Modifier,
    RowSpec, Size, VerticalAlignment,
};
use cranos_runtime::net_iface::{IfaceId, UdpDatagram, UdpSubId};
use cranos_shell::controls::Action;

use crate::app_window::{AppWindow, Limits};
use crate::cpu;
use crate::embedded_apps::{self, EmbeddedAppRegistration};
use crate::net;
use crate::sync::SpinMutex;

pub const CRANDESK_PORT: u16 = 9970;
const MAGIC: [u8; 4] = *b"CRDK";
const PROTOCOL_VERSION: u16 = 1;
const KIND_QUERY: u8 = 1;
const KIND_ANSWER: u8 = 2;
const QUERY_LEN: usize = 224;
const MAX_NAME: usize = 40;
const MAX_PEERS: usize = 16;

// Capability bits matching `crandesk-proto::caps`.
const CAP_HOST: u32 = 1 << 0;
const CAP_VIEWER: u32 = 1 << 1;
const CAP_TILES: u32 = 1 << 2;
const CAP_CURSOR: u32 = 1 << 5;
const CAP_INPUT: u32 = 1 << 6;
const CRANOS_CAPS: u32 = CAP_HOST | CAP_VIEWER | CAP_TILES | CAP_CURSOR | CAP_INPUT;

#[derive(Clone, Debug)]
struct DiscoveredPeer {
    name: String,
    ip: [u8; 4],
    port: u16,
    last_seen_ns: u64,
}

struct CranDeskState {
    udp_sub: Option<UdpSubId>,
    window_open: bool,
    sharing: bool,
    scan_nonce: u64,
    last_queries_answered: u64,
    peers: Vec<DiscoveredPeer>,
    status: String,
}

impl CranDeskState {
    const fn new() -> Self {
        Self {
            udp_sub: None,
            window_open: false,
            sharing: true,
            scan_nonce: 0,
            last_queries_answered: 0,
            peers: Vec::new(),
            status: String::new(),
        }
    }
}

static STATE: SpinMutex<CranDeskState> = SpinMutex::new(CranDeskState::new());
static REVISION: AtomicU64 = AtomicU64::new(1);
static REGISTERED: AtomicBool = AtomicBool::new(false);

fn bump_rev() {
    REVISION.fetch_add(1, Ordering::Release);
}

/// Registers the preinstalled `CranDesk` app inside [`embedded_apps`].
pub fn register() {
    if REGISTERED.swap(true, Ordering::AcqRel) {
        return;
    }
    embedded_apps::register(EmbeddedAppRegistration {
        id: "crandesk",
        label: "CranDesk",
        init: on_init,
        mount,
        on_launch: Some(on_launch),
        on_screenshot: None,
    });
}

fn on_init() {
    let mut st = STATE.lock();
    st.status = String::from("Ready for direct LAN discovery on port 9970");
}

fn on_launch() {
    {
        let mut st = STATE.lock();
        st.window_open = true;
    }
    bump_rev();
    trigger_scan();
}

/// Closes the native CranDesk window.
fn close_window() {
    {
        let mut st = STATE.lock();
        st.window_open = false;
    }
    bump_rev();
}

fn toggle_sharing() {
    {
        let mut st = STATE.lock();
        st.sharing = !st.sharing;
        st.status = if st.sharing {
            String::from("Sharing discovery active on UDP 9970")
        } else {
            String::from("Discovery paused")
        };
    }
    bump_rev();
}

/// Broadcasts a `CRDK` v1 discovery query over bare-metal Ethernet/Wi-Fi.
pub fn trigger_scan() {
    let nonce = cpu::now_nanos() | 1;
    let mut query = vec![0u8; QUERY_LEN];
    query[0..4].copy_from_slice(&MAGIC);
    query[4] = KIND_QUERY;
    query[5..7].copy_from_slice(&PROTOCOL_VERSION.to_le_bytes());
    query[7..15].copy_from_slice(&nonce.to_le_bytes());
    let sent = net::udp_send_batch(
        None,
        [255, 255, 255, 255],
        Some([0xff; 6]),
        CRANDESK_PORT,
        CRANDESK_PORT,
        &[query],
    );
    let mut st = STATE.lock();
    st.scan_nonce = nonce;
    st.status = if sent > 0 {
        String::from("Scanning LAN for CranDesk peers...")
    } else {
        String::from("Waiting for network interface...")
    };
    bump_rev();
}

/// Polls bare-metal UDP port `9970` on the BSP loop (near-zero cost when idle).
pub fn poll() {
    if !net::is_ready() {
        return;
    }
    let sub_id = {
        let mut st = STATE.lock();
        if st.udp_sub.is_none() {
            match net::subscribe_udp(CRANDESK_PORT, true) {
                Ok(id) => st.udp_sub = Some(id),
                Err(_) => return,
            }
        }
        match st.udp_sub {
            Some(id) => id,
            None => return,
        }
    };

    let mut incoming: Vec<UdpDatagram> = Vec::new();
    net::drain_udp(sub_id, &mut incoming);
    if incoming.is_empty() {
        return;
    }

    let now = cpu::now_nanos();
    let mut replies: Vec<(IfaceId, [u8; 4], [u8; 6], u16, Vec<u8>)> = Vec::new();
    let mut changed = false;

    {
        let mut st = STATE.lock();
        for pkt in incoming {
            if pkt.payload.len() < 15 || pkt.payload[0..4] != MAGIC {
                continue;
            }
            match pkt.payload[4] {
                KIND_QUERY if st.sharing => {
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
                    let answer = encode_answer(nonce, pkt.local_ip, CRANDESK_PORT);
                    replies.push((pkt.iface, pkt.src_ip, pkt.src_mac, pkt.src_port, answer));
                    st.last_queries_answered = st.last_queries_answered.wrapping_add(1);
                    changed = true;
                }
                KIND_ANSWER => {
                    if let Some((name, port)) = decode_answer(&pkt.payload, st.scan_nonce) {
                        if let Some(existing) = st.peers.iter_mut().find(|p| p.ip == pkt.src_ip) {
                            existing.name = name;
                            existing.port = port;
                            existing.last_seen_ns = now;
                        } else if st.peers.len() < MAX_PEERS {
                            st.peers.push(DiscoveredPeer {
                                name,
                                ip: pkt.src_ip,
                                port,
                                last_seen_ns: now,
                            });
                        }
                        st.status = format!("Found {} LAN peer(s)", st.peers.len());
                        changed = true;
                    }
                }
                _ => {}
            }
        }
    }

    for (iface, dst_ip, dst_mac, dst_port, payload) in replies {
        let _ = net::udp_send_batch(
            Some(iface),
            dst_ip,
            Some(dst_mac),
            CRANDESK_PORT,
            dst_port,
            &[payload],
        );
    }

    if changed {
        bump_rev();
    }
}

fn encode_answer(nonce: u64, local_ip: [u8; 4], port: u16) -> Vec<u8> {
    let name = b"CranOS";
    let fp = [0x43u8, 0x52, 0x41, 0x4e, 0x4f, 0x53, 0x00, 0x01];
    let mut out = Vec::with_capacity(64);
    out.extend_from_slice(&MAGIC);
    out.push(KIND_ANSWER);
    out.extend_from_slice(&PROTOCOL_VERSION.to_le_bytes());
    out.extend_from_slice(&nonce.to_le_bytes());
    out.extend_from_slice(&port.to_le_bytes());
    out.extend_from_slice(&fp);
    out.extend_from_slice(&CRANOS_CAPS.to_le_bytes());
    out.push(name.len() as u8);
    out.extend_from_slice(name);
    // One direct IPv4 LAN candidate (PathKind::Lan = 1).
    out.push(1);
    out.push(1);
    out.extend_from_slice(&port.to_le_bytes());
    out.push(4);
    out.extend_from_slice(&local_ip);
    out
}

fn decode_answer(bytes: &[u8], expected_nonce: u64) -> Option<(String, u16)> {
    if bytes.len() < 31 || bytes[0..4] != MAGIC || bytes[4] != KIND_ANSWER {
        return None;
    }
    let nonce = u64::from_le_bytes(bytes[7..15].try_into().ok()?);
    if expected_nonce != 0 && nonce != expected_nonce {
        return None;
    }
    let port = u16::from_le_bytes([bytes[15], bytes[16]]);
    let name_len = bytes[29] as usize;
    if name_len > MAX_NAME || 30 + name_len > bytes.len() {
        return None;
    }
    let name = core::str::from_utf8(&bytes[30..30 + name_len]).ok()?;
    Some((String::from(name), port))
}

fn style(size: f32, color: Color, bold: bool) -> TextStyle {
    TextStyle {
        span_style: SpanStyle {
            color: Some(color),
            font_size: TextUnit::Sp(size),
            font_weight: bold.then_some(FontWeight::BOLD),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn mount() {
    let _rev = REVISION.load(Ordering::Acquire);
    let (open, sharing, peers, status, answered) = {
        let st = STATE.lock();
        (
            st.window_open,
            st.sharing,
            st.peers.clone(),
            st.status.clone(),
            st.last_queries_answered,
        )
    };
    if !open {
        return;
    }

    let ip = net::ip_string();
    let card_bg = Color::rgba(0.11, 0.125, 0.16, 1.0);
    let green = Color::rgba(0.20, 0.78, 0.45, 1.0);
    let muted = Color::rgba(0.62, 0.66, 0.74, 1.0);
    let btn_bg = Color::rgba(0.20, 0.23, 0.29, 1.0);

    cranpose::key(0x4352_444b_0000_0001u64, move || {
        let win_state = rememberWindowStateAt(160.0, 120.0, 560.0, 380.0);
        let win = AppWindow {
            id: String::from("crandesk"),
            title: String::from("CranDesk"),
            detail: format!("{ip}:{CRANDESK_PORT}"),
            state: win_state,
            active: true,
            limits: Some(Limits {
                min: Size::new(380.0, 260.0),
                max: Size::new(1280.0, 820.0),
            }),
            on_close: Action::new(close_window),
            on_resized: alloc::rc::Rc::new(|_, _| {}),
            inset: 48.0,
        };
        let _ = remember(|| 0u8);
        AppWindow(
            win,
            Modifier::empty(),
            || {},
            move || {
                Column(
                    Modifier::empty()
                        .fill_max_size()
                        .background(Color::rgba(0.06, 0.07, 0.09, 1.0))
                        .padding(16.0),
                    ColumnSpec::new()
                        .vertical_arrangement(LinearArrangement::spaced_by(12.0))
                        .horizontal_alignment(HorizontalAlignment::Start),
                    {
                        let ip = ip.clone();
                        let status = status.clone();
                        let peers = peers.clone();
                        move || {
                            Row(
                                Modifier::empty().fill_max_width(),
                                RowSpec::new()
                                    .horizontal_arrangement(LinearArrangement::SpaceBetween)
                                    .vertical_alignment(VerticalAlignment::CenterVertically),
                                {
                                    let ip = ip.clone();
                                    move || {
                                        Column(
                                            Modifier::empty(),
                                            ColumnSpec::new()
                                                .vertical_arrangement(LinearArrangement::spaced_by(2.0))
                                                .horizontal_alignment(HorizontalAlignment::Start),
                                            {
                                                let ip = ip.clone();
                                                move || {
                                                    Text(
                                                        "CranDesk (Native)",
                                                        Modifier::empty(),
                                                        style(18.0, Color::WHITE, true),
                                                    );
                                                    Text(
                                                        format!(
                                                            "Direct LAN  •  {ip}:{CRANDESK_PORT}  •  {answered} queries"
                                                        ),
                                                        Modifier::empty(),
                                                        style(12.0, muted, false),
                                                    );
                                                }
                                            },
                                        );
                                        Row(
                                            Modifier::empty(),
                                            RowSpec::new()
                                                .horizontal_arrangement(LinearArrangement::spaced_by(8.0))
                                                .vertical_alignment(VerticalAlignment::CenterVertically),
                                            move || {
                                                let label = if sharing { "Sharing: ON" } else { "Paused" };
                                                let bg = if sharing { green } else { btn_bg };
                                                Box(
                                                    Modifier::empty()
                                                        .background(bg)
                                                        .rounded_corners(6.0)
                                                        .padding_symmetric(10.0, 6.0)
                                                        .clickable(|_| toggle_sharing()),
                                                    BoxSpec::new().content_alignment(Alignment::CENTER),
                                                    move || {
                                                        Text(
                                                            label,
                                                            Modifier::empty(),
                                                            style(12.0, Color::WHITE, true),
                                                        );
                                                    },
                                                );
                                                Box(
                                                    Modifier::empty()
                                                        .background(btn_bg)
                                                        .rounded_corners(6.0)
                                                        .padding_symmetric(10.0, 6.0)
                                                        .clickable(|_| trigger_scan()),
                                                    BoxSpec::new().content_alignment(Alignment::CENTER),
                                                    || {
                                                        Text(
                                                            "Scan",
                                                            Modifier::empty(),
                                                            style(12.0, Color::WHITE, false),
                                                        );
                                                    },
                                                );
                                            },
                                        );
                                    }
                                },
                            );

                            Text(
                                status.clone(),
                                Modifier::empty(),
                                style(12.0, muted, false),
                            );

                            for peer in peers.iter() {
                                let label = format!(
                                    "{}  ({}.{}.{}.{}:{})",
                                    peer.name,
                                    peer.ip[0],
                                    peer.ip[1],
                                    peer.ip[2],
                                    peer.ip[3],
                                    peer.port
                                );
                                Box(
                                    Modifier::empty()
                                        .fill_max_width()
                                        .background(card_bg)
                                        .rounded_corners(8.0)
                                        .padding(10.0),
                                    BoxSpec::new().content_alignment(Alignment::TOP_START),
                                    move || {
                                        Text(
                                            label.clone(),
                                            Modifier::empty(),
                                            style(13.0, Color::WHITE, false),
                                        );
                                    },
                                );
                            }
                        }
                    },
                );
            },
        );
    });
}
