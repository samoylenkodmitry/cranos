use cranos_runtime::kernel_bridge_winagent_net_hotpath::NewRenoRecoveryState;
use cranos_runtime::net_iface::IfaceId;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in super::super) struct TcpTuple {
    pub(in super::super) iface: IfaceId,
    pub(in super::super) local_ip: [u8; 4],
    pub(in super::super) local_port: u16,
    pub(in super::super) peer_mac: [u8; 6],
    pub(in super::super) peer_ip: [u8; 4],
    pub(in super::super) peer_port: u16,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in super::super) enum ConnKind {
    Http,
    Vnc,
    CranVr,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in super::super) enum ApiConnState {
    Free,
    SynRecvd,
    Established,
    WaitingLlm,
    Streaming,
    FinWait,
}

#[derive(Clone, Copy)]
pub(in super::super) enum Recovery {
    Counting(u8),
    Pending { recover_seq: u32 },
    Sent { recover_seq: u32 },
}

impl Recovery {
    #[inline]
    pub(super) const fn to_runtime(self) -> NewRenoRecoveryState {
        match self {
            Self::Counting(c) => NewRenoRecoveryState::Counting(c),
            Self::Pending { recover_seq } => NewRenoRecoveryState::Pending { recover_seq },
            Self::Sent { recover_seq } => NewRenoRecoveryState::Sent { recover_seq },
        }
    }

    #[inline]
    pub(super) const fn from_runtime(state: NewRenoRecoveryState) -> Self {
        match state {
            NewRenoRecoveryState::Counting(c) => Self::Counting(c),
            NewRenoRecoveryState::Pending { recover_seq } => Self::Pending { recover_seq },
            NewRenoRecoveryState::Sent { recover_seq } => Self::Sent { recover_seq },
        }
    }
}

#[derive(Default)]
pub(in super::super) struct ReceiveStats {
    pub(in super::super) syn_retries: u64,
    pub(in super::super) late_syns: u64,
    pub(in super::super) overlaps: u64,
    pub(in super::super) gaps: u64,
    pub(in super::super) full: u64,
}
