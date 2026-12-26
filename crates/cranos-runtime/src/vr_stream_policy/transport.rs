use alloc::string::String;

use crate::openai_sse::push_u64_dec;

/// Maximum transports arbitrated per CranVR host session.
pub const MAX_TRANSPORTS: usize = 3;
/// Default anti-flap dwell hysteresis before switching across non-lost healthy links (`2.0 s`).
pub const DEFAULT_DWELL_US: u64 = 2_000_000;
/// Default heartbeat staleness timeout (`1.5 s`) marking a transport lost cleanly.
pub const DEFAULT_STALE_TIMEOUT_US: u64 = 1_500_000;
/// Critical packet-loss ratio triggering immediate failover (`30,000 ppm` = `3.0%`).
pub const LOSS_FAILOVER_PPM: u32 = 30_000;
/// High round-trip time threshold triggering congestion fallback (`28_000 us` = `28 ms`).
pub const RTT_FAILOVER_US: u32 = 28_000;

/// Transport medium linking host CranOS / CranVR to the standalone headset.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum VrTransportKind {
    /// USB CDC-NCM / ADB local tunnel (lowest jitter and highest bandwidth headroom).
    UsbTunnel = 0,
    /// Wi-Fi 6 / 6E LAN UDP stream.
    WifiLan = 1,
    /// Wired host Ethernet bridge toward local AP / router.
    WiredEthernetBridge = 2,
}

impl VrTransportKind {
    /// Stable lowercase wire identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UsbTunnel => "usb_tunnel",
            Self::WifiLan => "wifi_lan",
            Self::WiredEthernetBridge => "wired_ethernet_bridge",
        }
    }

    /// Encodes transport kind into wire byte.
    pub const fn to_wire(self) -> u8 {
        self as u8
    }

    /// Decodes transport kind from wire byte.
    pub const fn from_wire(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::UsbTunnel),
            1 => Some(Self::WifiLan),
            2 => Some(Self::WiredEthernetBridge),
            _ => None,
        }
    }

    const fn index(self) -> usize {
        self as usize
    }

    const fn base_preference_bonus(self) -> i64 {
        match self {
            Self::UsbTunnel => 40_000,
            Self::WiredEthernetBridge => 20_000,
            Self::WifiLan => 0,
        }
    }
}

/// Reason a transport transition occurred mid-session without tearing down the stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransportSwitchReason {
    /// First healthy transport brought online for this session.
    InitialSelection,
    /// Active transport disconnected or missed heartbeat deadline.
    PrimaryLost,
    /// Active transport packet loss exceeded safe streaming bounds.
    HighPacketLoss,
    /// Higher-priority healthy transport recovered cleanly or RTT/congestion degraded current link.
    CongestionFallback,
    /// Explicit user preference override selected a healthy link.
    UserPreferred,
}

impl TransportSwitchReason {
    /// Stable lowercase diagnostic label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InitialSelection => "initial_selection",
            Self::PrimaryLost => "primary_lost",
            Self::HighPacketLoss => "high_packet_loss",
            Self::CongestionFallback => "congestion_fallback",
            Self::UserPreferred => "user_preferred",
        }
    }
}

/// Live telemetry snapshot for one candidate VR transport link.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransportHealth {
    /// Transport medium kind.
    pub kind: VrTransportKind,
    /// Physical or tunnel link status (`true` when attached and reachable).
    pub connected: bool,
    /// Measured round-trip time in microseconds.
    pub rtt_us: u32,
    /// Measured inter-packet jitter in microseconds.
    pub jitter_us: u32,
    /// Packet loss in parts per million (`0..=1_000_000`).
    pub loss_ppm: u32,
    /// Measured sustained throughput in kilobits per second.
    pub throughput_kbps: u32,
    /// Timestamp of last valid keepalive or datagram ack, in microseconds.
    pub last_heartbeat_us: u64,
}

impl TransportHealth {
    /// Returns `true` when attached, within heartbeat timeout, and carrying non-zero bandwidth.
    #[inline]
    pub fn is_healthy(self, now_us: u64, stale_timeout_us: u64) -> bool {
        self.connected
            && self.throughput_kbps > 0
            && self.loss_ppm <= 1_000_000
            && now_us.saturating_sub(self.last_heartbeat_us) <= stale_timeout_us
    }

    /// Returns `true` when packet loss or RTT exceeds safe continuous VR threshold.
    #[inline]
    pub const fn is_severely_degraded(self) -> bool {
        self.loss_ppm >= LOSS_FAILOVER_PPM || self.rtt_us >= RTT_FAILOVER_US
    }

    /// Ranks healthy candidates monotonically (higher score is preferred).
    #[inline]
    pub fn quality_score(self) -> i64 {
        let bw_score = (i64::from(self.throughput_kbps) / 250).min(12_000);
        let rtt_penalty = i64::from(self.rtt_us / 4);
        let jitter_penalty = i64::from(self.jitter_us);
        let loss_penalty = i64::from(self.loss_ppm) * 4;
        self.kind.base_preference_bonus() + bw_score - rtt_penalty - jitter_penalty - loss_penalty
    }
}

/// Output produced by [`TransportArbiter::evaluate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransportDecision {
    /// Currently active transport for active VR frames (`None` only when zero healthy links exist).
    pub selected: Option<VrTransportKind>,
    /// `true` when `selected` changed on this evaluation tick.
    pub switched: bool,
    /// Diagnostic reason when `switched == true`.
    pub reason: Option<TransportSwitchReason>,
    /// Cumulative mid-session failovers / switches executed cleanly without tearing down VR.
    pub failover_count: u64,
}

impl TransportDecision {
    /// Writes a compact JSON representation of this decision into `out` with zero heap
    /// allocations once `out` has capacity.
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        out.push_str("{\"selected\":");
        match self.selected {
            Some(kind) => {
                out.push('"');
                out.push_str(kind.as_str());
                out.push('"');
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"switched\":");
        out.push_str(if self.switched { "true" } else { "false" });
        out.push_str(",\"reason\":");
        match self.reason {
            Some(reason) => {
                out.push('"');
                out.push_str(reason.as_str());
                out.push('"');
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"failover_count\":");
        push_u64_dec(out, self.failover_count);
        out.push('}');
    }
}

/// Stateful USB/Wi-Fi/Ethernet transport arbiter with anti-flap dwell hysteresis and instant
/// mid-session failover when the active primary transport disconnects or stalls.
#[derive(Clone, Debug)]
pub struct TransportArbiter {
    links: [Option<TransportHealth>; MAX_TRANSPORTS],
    user_preferred: Option<VrTransportKind>,
    active: Option<VrTransportKind>,
    last_switch_us: u64,
    dwell_us: u64,
    stale_timeout_us: u64,
    failover_count: u64,
}

impl Default for TransportArbiter {
    fn default() -> Self {
        Self::new(DEFAULT_DWELL_US, DEFAULT_STALE_TIMEOUT_US)
    }
}

impl TransportArbiter {
    /// Creates an empty arbiter configured with `dwell_us` hysteresis and `stale_timeout_us`.
    pub const fn new(dwell_us: u64, stale_timeout_us: u64) -> Self {
        Self {
            links: [None; MAX_TRANSPORTS],
            user_preferred: None,
            active: None,
            last_switch_us: 0,
            dwell_us,
            stale_timeout_us,
            failover_count: 0,
        }
    }

    /// Updates live health metrics for `health.kind`.
    #[inline]
    pub fn update_health(&mut self, mut health: TransportHealth) {
        health.loss_ppm = health.loss_ppm.min(1_000_000);
        self.links[health.kind.index()] = Some(health);
    }

    /// Sets or clears explicit user transport preference.
    pub fn set_user_preference(&mut self, preferred: Option<VrTransportKind>) {
        self.user_preferred = preferred;
    }

    /// Current user transport preference override, if any.
    pub const fn user_preference(&self) -> Option<VrTransportKind> {
        self.user_preferred
    }

    /// Currently active transport, if selected.
    pub const fn active_transport(&self) -> Option<VrTransportKind> {
        self.active
    }

    /// Latest recorded health telemetry for `kind`.
    pub const fn health(&self, kind: VrTransportKind) -> Option<TransportHealth> {
        self.links[kind.index()]
    }

    /// Total mid-session switches completed since creation.
    pub const fn failover_count(&self) -> u64 {
        self.failover_count
    }

    /// Writes a compact JSON status snapshot of active link, preference, and failover count into
    /// `out` with zero heap allocations once `out` has capacity.
    pub fn write_status_json_into(&self, out: &mut String) {
        out.clear();
        out.push_str("{\"active\":");
        match self.active {
            Some(kind) => {
                out.push('"');
                out.push_str(kind.as_str());
                out.push('"');
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"user_preferred\":");
        match self.user_preferred {
            Some(kind) => {
                out.push('"');
                out.push_str(kind.as_str());
                out.push('"');
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"failover_count\":");
        push_u64_dec(out, self.failover_count);
        out.push_str(",\"dwell_us\":");
        push_u64_dec(out, self.dwell_us);
        out.push_str(",\"stale_timeout_us\":");
        push_u64_dec(out, self.stale_timeout_us);
        out.push('}');
    }

    fn best_healthy_candidate(&self, now_us: u64) -> Option<(TransportHealth, i64)> {
        if let Some(pref) = self.user_preferred
            && let Some(h) = self.links[pref.index()]
            && h.is_healthy(now_us, self.stale_timeout_us)
            && !h.is_severely_degraded()
        {
            return Some((h, h.quality_score()));
        }

        let mut best_clean: Option<(TransportHealth, i64)> = None;
        let mut best_any: Option<(TransportHealth, i64)> = None;
        for slot in self.links.into_iter().flatten() {
            if !slot.is_healthy(now_us, self.stale_timeout_us) {
                continue;
            }
            let score = slot.quality_score();
            if !slot.is_severely_degraded() && best_clean.is_none_or(|(_, bs)| score > bs) {
                best_clean = Some((slot, score));
            }
            if best_any.is_none_or(|(_, bs)| score > bs) {
                best_any = Some((slot, score));
            }
        }
        best_clean.or(best_any)
    }

    /// Evaluates candidate transport health at `now_us` and switches seamlessly when required.
    #[inline]
    pub fn evaluate(&mut self, now_us: u64) -> TransportDecision {
        let best = self.best_healthy_candidate(now_us);
        let cur_health = self.active.and_then(|k| self.links[k.index()]);

        let Some(cur_kind) = self.active else {
            return if let Some((b, _)) = best {
                self.active = Some(b.kind);
                self.last_switch_us = now_us;
                TransportDecision {
                    selected: Some(b.kind),
                    switched: true,
                    reason: Some(TransportSwitchReason::InitialSelection),
                    failover_count: self.failover_count,
                }
            } else {
                TransportDecision {
                    selected: None,
                    switched: false,
                    reason: None,
                    failover_count: self.failover_count,
                }
            };
        };

        let cur_ok = cur_health.is_some_and(|h| h.is_healthy(now_us, self.stale_timeout_us));
        if !cur_ok {
            return if let Some((b, _)) = best {
                self.active = Some(b.kind);
                self.last_switch_us = now_us;
                self.failover_count = self.failover_count.saturating_add(1);
                TransportDecision {
                    selected: Some(b.kind),
                    switched: true,
                    reason: Some(TransportSwitchReason::PrimaryLost),
                    failover_count: self.failover_count,
                }
            } else {
                self.active = None;
                self.last_switch_us = now_us;
                TransportDecision {
                    selected: None,
                    switched: true,
                    reason: Some(TransportSwitchReason::PrimaryLost),
                    failover_count: self.failover_count,
                }
            };
        }

        let cur = cur_health.expect("cur_ok ensures cur_health is Some");
        let Some((cand, cand_score)) = best else {
            return TransportDecision {
                selected: Some(cur_kind),
                switched: false,
                reason: None,
                failover_count: self.failover_count,
            };
        };
        if cand.kind == cur_kind {
            return TransportDecision {
                selected: Some(cur_kind),
                switched: false,
                reason: None,
                failover_count: self.failover_count,
            };
        }

        // Immediate lossless failover if active link suffers severe loss or user explicit switch.
        if Some(cand.kind) == self.user_preferred
            && self.user_preferred != Some(cur_kind)
            && !cand.is_severely_degraded()
        {
            self.active = Some(cand.kind);
            self.last_switch_us = now_us;
            self.failover_count = self.failover_count.saturating_add(1);
            return TransportDecision {
                selected: Some(cand.kind),
                switched: true,
                reason: Some(TransportSwitchReason::UserPreferred),
                failover_count: self.failover_count,
            };
        }

        if cur.loss_ppm >= LOSS_FAILOVER_PPM && cand.loss_ppm + 5_000 < cur.loss_ppm {
            self.active = Some(cand.kind);
            self.last_switch_us = now_us;
            self.failover_count = self.failover_count.saturating_add(1);
            return TransportDecision {
                selected: Some(cand.kind),
                switched: true,
                reason: Some(TransportSwitchReason::HighPacketLoss),
                failover_count: self.failover_count,
            };
        }

        // Non-emergency switches (e.g. USB reconnect or congestion fallback) obey dwell hysteresis.
        let dwell_elapsed = now_us.saturating_sub(self.last_switch_us) >= self.dwell_us;
        if dwell_elapsed
            && ((cur.rtt_us >= RTT_FAILOVER_US && !cand.is_severely_degraded())
                || cand_score > cur.quality_score() + 4_000)
        {
            self.active = Some(cand.kind);
            self.last_switch_us = now_us;
            self.failover_count = self.failover_count.saturating_add(1);
            return TransportDecision {
                selected: Some(cand.kind),
                switched: true,
                reason: Some(TransportSwitchReason::CongestionFallback),
                failover_count: self.failover_count,
            };
        }

        TransportDecision {
            selected: Some(cur_kind),
            switched: false,
            reason: None,
            failover_count: self.failover_count,
        }
    }
}
