mod events;
mod lifecycle;
mod poll;
mod power;
mod rx;
mod state;
mod tx;
mod udp_query;

pub use lifecycle::init;
pub(crate) use lifecycle::{refresh_irq_capable, register_device};
pub use poll::{
    arm_rx_irq_for_idle, has_pending_tx, on_idle_wake, poll, poll_nonblocking_progress,
};
pub use power::{resume_after_s3, shutdown_for_reboot, suspend_for_s3};
pub(super) use state::{LAST_REMOTE_ACTIVITY_NS, NET_STATE, NetStack, WATCHDOG_LEFT_S};
pub use state::{
    claimed_pci_bdfs, interfaces_revision, is_airgap, is_ready, last_remote_activity_ns,
    primary_ipv4, set_watchdog_left_s,
};
pub use udp_query::{
    alloc_ephemeral_port, desktop_link, dhcp_ntp_server, drain_udp, interface_summaries, ip_string,
    subscribe_udp, summary_line, udp_send_batch, unsubscribe_udp,
};
