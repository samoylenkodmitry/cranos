//! Bare-metal network integration for CranOS built atop the pure `cranos-net` stack.

mod api_server;
mod client;
pub mod guest;
mod listener;
mod nic;
mod routes;
mod routes_platform;
mod routes_services;
mod routes_system;
mod routes_workspace;
mod stack;
mod telemetry;
mod tools;
mod transmit;
pub mod usb;

pub use api_server::{
    HttpClient, PendingHttpAction, RemoteEnd, await_build, begin_api_sse,
    cancel_pending_api_prompt, drain_vr_events, enable_listeners, finish_api_json, finish_api_sse,
    finish_http_change, finish_http_response, finish_http_response_extra, finish_http_response_for,
    http_conn_token, http_conn_waiting, is_api_conn_alive, push_api_sse_chunk,
    take_completed_build, take_pending_api_prompt, take_pending_http_action, vr_tcp_close,
    vr_tcp_send, vr_udp_counts, vr_udp_send_batch,
};
pub use client::{
    AsyncTcpStream, TcpNonblockErr, block_on_net, dns_resolve_async, sntp_query_async,
};
pub(crate) use cranos_net::device::NetDevice;
pub use cranos_net::device::{
    CRANVR_MEDIA_PORT, CRANVR_PORT, DesktopLink, InterfaceUiSummary, VrNetEvent,
};
pub(crate) use cranos_net::http::dev_http_status;
pub use cranos_net::wire::parse_ipv4;
pub use cranos_runtime::net_iface::{IfaceId, LinkKind, UdpDatagram, UdpSubId};
pub use stack::{
    alloc_ephemeral_port, arm_rx_irq_for_idle, claimed_pci_bdfs, desktop_link, dhcp_ntp_server,
    drain_udp, has_pending_tx, init, interface_summaries, interfaces_revision, ip_string,
    is_airgap, is_ready, last_remote_activity_ns, on_idle_wake, poll, poll_nonblocking_progress,
    primary_ipv4, resume_after_s3, set_watchdog_left_s, shutdown_for_reboot, subscribe_udp,
    summary_line, suspend_for_s3, udp_send_batch, unsubscribe_udp,
};
pub(crate) use stack::{refresh_irq_capable, register_device};
pub use telemetry::{
    format_models_list_json, inference_json, record_boot_gguf_scan_us, record_boot_gsp_init_us,
    record_boot_recovery, record_boot_zim_scan_us, record_desktop_interactive, record_first_token,
    record_model_ready, record_model_unloaded, record_zero_block_boot_plan, set_active_model,
    set_model_loading, set_queued_prompt_pending,
};
pub use tools::{
    NetTcpStream, arp_scan_lan, capture_pcap, detect_dhcp_servers, http_get, info_report, ping,
    run_dhcp_refresh, send_wol, sniff_wire, tcp_port_scan,
};

use crate::cpu;
use cranos_net::device::{API_PORT, TCP_MSS, VNC_PORT};
use cranos_net::wire::{ETH_TYPE_IPV4, TCP_ACK, TCP_FIN, TCP_PSH, TCP_RST, TCP_SYN};
use listener::TcpTuple;
use stack::{LAST_REMOTE_ACTIVITY_NS, NET_STATE, NetStack};
