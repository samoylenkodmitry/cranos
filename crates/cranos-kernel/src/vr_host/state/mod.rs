mod channels;
mod host_io;
mod host_state;
mod outbox;
mod session;

pub(super) use channels::{
    CROP_BITRATE_BPS, CROP_RECORDER_CHANNEL, CROP_RECORDER_STREAM, ChannelConfig, ChannelPhase,
    DESKTOP_BITRATE_BPS, LEASE_RETRY_BACKOFF_NS, LiftedEntry, MAX_LIFTED_SLOTS, WINDOW_BITRATE_BPS,
};
pub(super) use host_state::VrHostState;
pub(super) use outbox::{Ipv4Outbound, Ipv4Outbox, PeerTransport, PollIoScratch};
pub(super) use session::{
    APPROVAL_TIMEOUT_NS, ActiveSession, CURSOR_HEARTBEAT_NS, HOST_DISPLAY_NAME,
    HYBRID_TCP_SHARD_LEN, MENU_STATUS_INTERVAL_NS, PendingApproval, SAVES_RECORDING,
    SAVES_SCREENSHOT, WINDOW_SYNC_INTERVAL_NS,
};
