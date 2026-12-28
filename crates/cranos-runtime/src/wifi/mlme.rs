//! Pure `no_std + alloc` IEEE 802.11 Station MLME, association, key lifecycle, and
//! reconnect backoff state machine.
//!
//! Strictly separated from hardware DMA rings and data queues: hardware drivers feed
//! management frames, EAPOL control frames, and timer ticks into [`WifiMlme`], execute the
//! returned [`MlmeAction`] commands, and gate Layer-1 data forwarding on [`WifiMlme::is_data_port_open`].

use alloc::string::String;
use alloc::vec::Vec;

use crate::openai_sse::{push_i32_dec, push_u64_dec};
use crate::tool_json_hotpath::push_hex_u8;
use crate::wgsl_pipeline::json_escape_into;
use crate::wifi::eapol::{FourWayHandshake, HandshakeError, HandshakeOutput};
use crate::wifi::frame::{
    AssocLinkConfig, BssInfo, CIPHER_CCMP_128, MgmtResponse, RsnInfo, STANDARD_CHANNELS, ScanTable,
    SecurityKind, build_assoc_req, build_auth_req, build_deauth, parse_beacon_or_probe,
    parse_mgmt_response,
};
use crate::wifi::profile::{WifiCredentials, WifiProfile};

pub const SCAN_TIMEOUT_NS: u64 = 15_000_000_000;
pub const AUTH_TIMEOUT_NS: u64 = 2_000_000_000;
pub const ASSOC_TIMEOUT_NS: u64 = 2_000_000_000;
pub const HANDSHAKE_TIMEOUT_NS: u64 = 4_000_000_000;
pub const INITIAL_BACKOFF_NS: u64 = 2_000_000_000;
pub const MAX_BACKOFF_NS: u64 = 30_000_000_000;

/// High-level STA connection state (redacted; never holds or formats secret material).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MlmeState {
    #[default]
    Idle,
    Scanning,
    Authenticating,
    Associating,
    FourWayHandshake,
    Connected,
    Backoff,
}

impl MlmeState {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Scanning => "scanning",
            Self::Authenticating => "authenticating",
            Self::Associating => "associating",
            Self::FourWayHandshake => "handshake",
            Self::Connected => "connected",
            Self::Backoff => "backoff",
        }
    }
}

/// Hardware/control commands emitted by [`WifiMlme`] for the wireless device driver to execute.
#[derive(Clone, PartialEq, Eq)]
pub enum MlmeAction {
    StartScan {
        channels: Vec<u8>,
    },
    TuneChannel {
        channel: u8,
        freq_mhz: u16,
    },
    ConfigureBss {
        bssid: [u8; 6],
        aid: u16,
        link: AssocLinkConfig,
    },
    SendMgmt(Vec<u8>),
    SendEapol {
        dst_mac: [u8; 6],
        payload: Vec<u8>,
    },
    InstallPairwiseKey {
        bssid: [u8; 6],
        tk: [u8; 16],
    },
    InstallGroupKey {
        bssid: [u8; 6],
        key_id: u8,
        gtk: [u8; 16],
        rsc: [u8; 6],
    },
    ClearKeys,
    SetDataPortOpen(bool),
}

impl core::fmt::Debug for MlmeAction {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::StartScan { channels } => f
                .debug_struct("StartScan")
                .field("channels", &channels.len())
                .finish(),
            Self::TuneChannel { channel, freq_mhz } => f
                .debug_struct("TuneChannel")
                .field("channel", channel)
                .field("freq_mhz", freq_mhz)
                .finish(),
            Self::ConfigureBss { bssid, aid, link } => f
                .debug_struct("ConfigureBss")
                .field("bssid", bssid)
                .field("aid", aid)
                .field("mode", &link.mode)
                .field("width", &link.width)
                .finish(),
            Self::SendMgmt(bytes) => f.debug_tuple("SendMgmt").field(&bytes.len()).finish(),
            Self::SendEapol { dst_mac, payload } => f
                .debug_struct("SendEapol")
                .field("dst_mac", dst_mac)
                .field("len", &payload.len())
                .finish(),
            Self::InstallPairwiseKey { bssid, .. } => f
                .debug_struct("InstallPairwiseKey")
                .field("bssid", bssid)
                .field("tk", &"[REDACTED]")
                .finish(),
            Self::InstallGroupKey {
                bssid, key_id, rsc, ..
            } => f
                .debug_struct("InstallGroupKey")
                .field("bssid", bssid)
                .field("key_id", key_id)
                .field("rsc", rsc)
                .field("gtk", &"[REDACTED]")
                .finish(),
            Self::ClearKeys => f.write_str("ClearKeys"),
            Self::SetDataPortOpen(open) => f.debug_tuple("SetDataPortOpen").field(open).finish(),
        }
    }
}

/// Strictly redacted status snapshot safe for UI, HTTP `/wifi/status`, logs, and bundles.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WifiStatusSnapshot {
    pub state: MlmeState,
    pub data_port_open: bool,
    pub ssid: Option<String>,
    pub bssid: Option<[u8; 6]>,
    pub channel: u8,
    pub freq_mhz: u16,
    pub rssi_dbm: i8,
    pub security: Option<SecurityKind>,
    pub retry_attempts: u32,
    pub last_error: Option<String>,
    pub scanned_count: usize,
}

/// Pure 802.11 STA MLME state machine (handles scan, auth, assoc, WPA2 4-way handshake,
/// GTK rotation, deauth/beacon-loss teardown, and bounded exponential reconnect backoff).
pub struct WifiMlme {
    sta_mac: [u8; 6],
    state: MlmeState,
    scan: ScanTable,
    scan_deadline_ns: Option<u64>,
    target: Option<WifiProfile>,
    active_bss: Option<BssInfo>,
    handshake: Option<FourWayHandshake>,
    snonce: [u8; 32],
    seq: u16,
    deadline_ns: u64,
    rekey_deadline_ns: Option<u64>,
    retry_attempts: u32,
    last_error_buf: String,
    has_last_error: bool,
    data_port_open: bool,
    pending_port_open: bool,
}

impl WifiMlme {
    pub fn new(sta_mac: [u8; 6]) -> Self {
        Self {
            sta_mac,
            state: MlmeState::Idle,
            scan: ScanTable::new(),
            scan_deadline_ns: None,
            target: None,
            active_bss: None,
            handshake: None,
            snonce: [0; 32],
            seq: 1,
            deadline_ns: 0,
            rekey_deadline_ns: None,
            retry_attempts: 0,
            last_error_buf: String::new(),
            has_last_error: false,
            data_port_open: false,
            pending_port_open: false,
        }
    }

    fn set_last_error(&mut self, reason: &str) {
        self.last_error_buf.clear();
        self.last_error_buf.push_str(reason);
        self.has_last_error = true;
    }

    fn set_last_error_u16(&mut self, prefix: &str, code: u16, suffix: &str) {
        self.last_error_buf.clear();
        self.last_error_buf.push_str(prefix);
        push_u64_dec(&mut self.last_error_buf, u64::from(code));
        self.last_error_buf.push_str(suffix);
        self.has_last_error = true;
    }

    fn clear_last_error(&mut self) {
        self.last_error_buf.clear();
        self.has_last_error = false;
    }

    pub const fn state(&self) -> MlmeState {
        self.state
    }

    pub const fn is_data_port_open(&self) -> bool {
        self.data_port_open
    }

    /// Returns `true` when the MLME is in `Backoff`, its retry deadline has elapsed,
    /// and a target profile is still configured.
    pub const fn backoff_retry_due(&self, now_ns: u64) -> bool {
        matches!(self.state, MlmeState::Backoff)
            && now_ns >= self.deadline_ns
            && self.target.is_some()
    }

    /// Returns `true` when the active or target connection requires WPA2/RSN link-layer protection
    /// on ordinary data frames (both TX and RX). Never derived solely from hardware key presence.
    pub fn requires_encryption(&self) -> bool {
        self.target
            .as_ref()
            .is_some_and(|p| matches!(p.credentials, WifiCredentials::Wpa2Psk(_)))
            || self.handshake.is_some()
            || self
                .active_bss
                .as_ref()
                .is_some_and(|b| b.security != SecurityKind::Open)
    }

    /// Commits a pending `SetDataPortOpen(true)` transition after all prerequisite hardware
    /// actions (BSS setup, key installation) have succeeded.
    pub fn confirm_data_port_open(&mut self) {
        if self.pending_port_open && self.active_bss.is_some() {
            self.pending_port_open = false;
            self.data_port_open = true;
            self.state = MlmeState::Connected;
            self.retry_attempts = 0;
            self.clear_last_error();
        }
    }

    /// Fails closed after a required hardware action fails (scan start, channel tune, BSS
    /// configuration, key installation, or frame TX), closing the data port and retaining `reason`.
    pub fn on_hardware_failure(&mut self, reason: &str, now_ns: u64) {
        self.pending_port_open = false;
        self.data_port_open = false;
        self.rekey_deadline_ns = None;
        self.scan_deadline_ns = None;
        self.handshake = None;
        self.active_bss = None;
        self.set_last_error(reason);
        if self.target.is_some() {
            self.enter_backoff_preserving_error(now_ns);
        } else {
            self.state = MlmeState::Idle;
        }
    }

    pub fn scan_results(&self) -> &[BssInfo] {
        self.scan.entries()
    }

    pub fn active_bss(&self) -> Option<&BssInfo> {
        self.active_bss.as_ref()
    }

    /// Returns the currently targeted or connected [`WifiProfile`], if any.
    pub fn target_profile(&self) -> Option<&WifiProfile> {
        self.target.as_ref()
    }

    pub fn current_ssid(&self) -> Option<&str> {
        self.active_bss
            .as_ref()
            .map(|b| b.ssid.as_str())
            .or_else(|| self.target.as_ref().map(|p| p.ssid.as_str()))
    }

    pub fn last_error_str(&self) -> Option<&str> {
        self.has_last_error.then_some(self.last_error_buf.as_str())
    }

    /// Populates `out` with a redacted status snapshot, reusing existing `String` capacities
    /// when `ssid` or `last_error` remain present across polls.
    pub fn status_into(&self, out: &mut WifiStatusSnapshot) {
        out.state = self.state;
        out.data_port_open = self.data_port_open;
        assign_opt_str(&mut out.ssid, self.current_ssid());
        out.bssid = self.active_bss.as_ref().map(|b| b.bssid);
        out.channel = self.active_bss.as_ref().map_or(0, |b| b.channel);
        out.freq_mhz = self.active_bss.as_ref().map_or(0, |b| b.freq_mhz);
        out.rssi_dbm = self.active_bss.as_ref().map_or(0, |b| b.rssi_dbm);
        out.security = self.active_bss.as_ref().map(|b| b.security);
        out.retry_attempts = self.retry_attempts;
        assign_opt_str(&mut out.last_error, self.last_error_str());
        out.scanned_count = self.scan.entries().len();
    }

    pub fn status(&self) -> WifiStatusSnapshot {
        let mut out = WifiStatusSnapshot::default();
        self.status_into(&mut out);
        out
    }

    /// Formats a redacted JSON status object into caller-owned `out` with zero allocations once
    /// `out` holds sufficient capacity.
    pub fn write_status_json_into(&self, out: &mut String) {
        out.clear();
        out.push_str("{\"state\":\"");
        out.push_str(self.state.as_str());
        out.push_str("\",\"data_port_open\":");
        out.push_str(if self.data_port_open { "true" } else { "false" });
        out.push_str(",\"ssid\":");
        match self.current_ssid() {
            Some(ssid) => {
                out.push('"');
                json_escape_into(ssid, out);
                out.push('"');
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"bssid\":");
        match self.active_bss.as_ref() {
            Some(bss) => {
                out.push('"');
                for (i, &b) in bss.bssid.iter().enumerate() {
                    if i > 0 {
                        out.push(':');
                    }
                    push_hex_u8(out, b);
                }
                out.push('"');
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"channel\":");
        push_u64_dec(
            out,
            u64::from(self.active_bss.as_ref().map_or(0, |b| b.channel)),
        );
        out.push_str(",\"freq_mhz\":");
        push_u64_dec(
            out,
            u64::from(self.active_bss.as_ref().map_or(0, |b| b.freq_mhz)),
        );
        out.push_str(",\"rssi_dbm\":");
        push_i32_dec(
            out,
            i32::from(self.active_bss.as_ref().map_or(0, |b| b.rssi_dbm)),
        );
        out.push_str(",\"security\":");
        match self.active_bss.as_ref() {
            Some(bss) => {
                out.push('"');
                out.push_str(bss.security.as_str());
                out.push('"');
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"retry_attempts\":");
        push_u64_dec(out, u64::from(self.retry_attempts));
        out.push_str(",\"last_error\":");
        match self.last_error_str() {
            Some(err) => {
                out.push('"');
                json_escape_into(err, out);
                out.push('"');
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"scanned_count\":");
        push_u64_dec(out, self.scan.entries().len() as u64);
        out.push('}');
    }

    fn next_seq(&mut self) -> u16 {
        let s = self.seq;
        self.seq = (self.seq + 1) & 0x0FFF;
        s
    }

    /// Zero-allocation variant of [`Self::start_scan`] writing emitted actions into caller `out`.
    pub fn start_scan_into(&mut self, now_ns: u64, out: &mut Vec<MlmeAction>) {
        out.clear();
        if self.scan_deadline_ns.is_some()
            || matches!(
                self.state,
                MlmeState::Scanning
                    | MlmeState::Authenticating
                    | MlmeState::Associating
                    | MlmeState::FourWayHandshake
            )
        {
            return;
        }
        self.scan.clear();
        self.scan_deadline_ns = Some(now_ns.saturating_add(SCAN_TIMEOUT_NS));
        if self.state == MlmeState::Idle || self.state == MlmeState::Backoff {
            self.state = MlmeState::Scanning;
        }
        out.push(MlmeAction::StartScan {
            channels: STANDARD_CHANNELS.to_vec(),
        });
    }

    /// Requests a fresh scan across all standard 2.4 GHz and 5 GHz channels.
    ///
    /// Coalesces overlapping requests while a scan is already running and refuses to retune
    /// off-channel while an authentication, association, or 4-way handshake join is in progress.
    pub fn start_scan(&mut self, now_ns: u64) -> Vec<MlmeAction> {
        let mut actions = Vec::new();
        self.start_scan_into(now_ns, &mut actions);
        actions
    }

    /// Buffer-reusing variant of [`Self::connect`] writing emitted actions into caller `out`.
    pub fn connect_into(
        &mut self,
        profile: WifiProfile,
        snonce: [u8; 32],
        now_ns: u64,
        out: &mut Vec<MlmeAction>,
    ) {
        out.clear();
        self.teardown_active_into(true, out);
        self.target = Some(profile);
        self.snonce = snonce;
        self.retry_attempts = 0;
        self.clear_last_error();
        if self.scan_deadline_ns.is_some() {
            self.state = MlmeState::Scanning;
        } else if let Some(bss) = self.pick_target_bss() {
            self.begin_auth_into(bss, now_ns, out);
        } else {
            self.scan.clear();
            self.scan_deadline_ns = Some(now_ns.saturating_add(SCAN_TIMEOUT_NS));
            self.state = MlmeState::Scanning;
            out.push(MlmeAction::StartScan {
                channels: STANDARD_CHANNELS.to_vec(),
            });
        }
    }

    /// Requests connection to `profile` using `snonce` (caller-supplied cryptographic nonce).
    /// Reuses an in-flight firmware scan if one is already running (waiting for completion
    /// before tuning), begins authentication immediately if a matching BSS is cached, or starts
    /// a fresh scan otherwise.
    pub fn connect(
        &mut self,
        profile: WifiProfile,
        snonce: [u8; 32],
        now_ns: u64,
    ) -> Vec<MlmeAction> {
        let mut actions = Vec::new();
        self.connect_into(profile, snonce, now_ns, &mut actions);
        actions
    }

    /// Buffer-reusing variant of [`Self::disconnect`] writing emitted actions into caller `out`.
    pub fn disconnect_into(&mut self, out: &mut Vec<MlmeAction>) {
        out.clear();
        self.target = None;
        self.scan_deadline_ns = None;
        self.retry_attempts = 0;
        self.clear_last_error();
        self.teardown_active_into(true, out);
        self.state = MlmeState::Idle;
    }

    /// Explicitly disconnects from the active BSS and clears target auto-reconnect state.
    pub fn disconnect(&mut self) -> Vec<MlmeAction> {
        let mut actions = Vec::new();
        self.disconnect_into(&mut actions);
        actions
    }

    /// Feeds a received Beacon or Probe Response management frame into the scan table.
    pub fn on_beacon_or_probe(
        &mut self,
        frame: &[u8],
        freq_mhz: u16,
        rssi_dbm: i8,
        now_ns: u64,
    ) -> bool {
        if let Some(info) = parse_beacon_or_probe(frame, freq_mhz, rssi_dbm, now_ns) {
            if let Some(active) = self.active_bss.as_mut()
                && active.bssid == info.bssid
            {
                active.rssi_dbm = info.rssi_dbm;
                active.last_seen_ns = now_ns;
            }
            self.scan.upsert(info);
            true
        } else {
            false
        }
    }

    /// Buffer-reusing variant of [`Self::on_scan_complete`] writing actions into caller `out`.
    pub fn on_scan_complete_into(&mut self, now_ns: u64, out: &mut Vec<MlmeAction>) {
        out.clear();
        self.scan_deadline_ns = None;
        if self.state != MlmeState::Scanning {
            return;
        }
        if self.target.is_none() {
            self.state = MlmeState::Idle;
            return;
        }
        if let Some(bss) = self.pick_target_bss() {
            self.begin_auth_into(bss, now_ns, out);
        } else {
            self.enter_backoff("target network not found in scan", now_ns);
        }
    }

    /// Notifies MLME that a firmware scan completed. If a target profile is pending, starts auth
    /// against the strongest matching BSS or schedules reconnect backoff if not found.
    pub fn on_scan_complete(&mut self, now_ns: u64) -> Vec<MlmeAction> {
        let mut actions = Vec::new();
        self.on_scan_complete_into(now_ns, &mut actions);
        actions
    }

    /// Zero-allocation-when-ignored variant of [`Self::on_mgmt_frame`] writing emitted actions
    /// into caller `out`.
    pub fn on_mgmt_frame_into(&mut self, frame: &[u8], now_ns: u64, out: &mut Vec<MlmeAction>) {
        out.clear();
        let Some((bssid, group_cipher)) = self
            .active_bss
            .as_ref()
            .map(|bss| (bss.bssid, bss.group_cipher))
        else {
            return;
        };
        let Some(msg) = parse_mgmt_response(frame) else {
            return;
        };
        match msg {
            MgmtResponse::Auth {
                dst_mac,
                bssid: rx_bssid,
                algorithm,
                seq_num,
                status_code,
            } if self.state == MlmeState::Authenticating
                && dst_mac == self.sta_mac
                && rx_bssid == bssid =>
            {
                if algorithm != 0 || seq_num != 2 || status_code != 0 {
                    self.fail_with_code_and_backoff(
                        "authentication rejected (status=",
                        status_code,
                        ")",
                        now_ns,
                        out,
                    );
                    return;
                }
                let seq = self.next_seq();
                let is_wpa2 = matches!(
                    self.target.as_ref().map(|p| &p.credentials),
                    Some(WifiCredentials::Wpa2Psk(_))
                );
                let sta_rsn_buf = is_wpa2.then(|| build_sta_wpa2_ie_bytes(group_cipher));
                let assoc = {
                    let Some(bss) = self.active_bss.as_ref() else {
                        return;
                    };
                    build_assoc_req(
                        bss,
                        self.sta_mac,
                        seq,
                        sta_rsn_buf.as_ref().map(|b| b.as_slice()),
                    )
                };
                self.state = MlmeState::Associating;
                self.deadline_ns = now_ns.saturating_add(ASSOC_TIMEOUT_NS);
                out.push(MlmeAction::SendMgmt(assoc));
            }
            MgmtResponse::AssocResp {
                dst_mac,
                bssid: rx_bssid,
                status_code,
                aid,
                wmm,
                ht,
                vht,
            } if self.state == MlmeState::Associating
                && dst_mac == self.sta_mac
                && rx_bssid == bssid =>
            {
                if status_code != 0 {
                    self.fail_with_code_and_backoff(
                        "association rejected (status=",
                        status_code,
                        ")",
                        now_ns,
                        out,
                    );
                    return;
                }
                let (link, ap_rsn) = {
                    let Some(bss) = self.active_bss.as_ref() else {
                        return;
                    };
                    let link = AssocLinkConfig::negotiate(bss, wmm, ht, vht);
                    let ap_rsn = if self
                        .target
                        .as_ref()
                        .and_then(|p| p.credentials.psk())
                        .is_some()
                    {
                        bss.rsn_ie.clone()
                    } else {
                        Vec::new()
                    };
                    (link, ap_rsn)
                };
                out.push(MlmeAction::ConfigureBss { bssid, aid, link });
                let psk = self
                    .target
                    .as_ref()
                    .and_then(|p| p.credentials.psk())
                    .copied();
                match psk {
                    Some(pmk) => {
                        let sta_rsn = RsnInfo::build_sta_wpa2_ie(group_cipher);
                        self.handshake = Some(FourWayHandshake::new(
                            pmk,
                            bssid,
                            self.sta_mac,
                            self.snonce,
                            sta_rsn,
                            ap_rsn,
                        ));
                        self.state = MlmeState::FourWayHandshake;
                        self.deadline_ns = now_ns.saturating_add(HANDSHAKE_TIMEOUT_NS);
                    }
                    None => {
                        self.pending_port_open = true;
                        out.push(MlmeAction::SetDataPortOpen(true));
                    }
                }
            }
            MgmtResponse::Deauth {
                dst_mac,
                bssid: rx_bssid,
                reason_code,
            } if rx_bssid == bssid && (dst_mac == self.sta_mac || dst_mac == [0xFF; 6]) => {
                self.fail_with_code_and_backoff(
                    "deauthenticated (reason=",
                    reason_code,
                    ")",
                    now_ns,
                    out,
                );
            }
            MgmtResponse::Disassoc {
                dst_mac,
                bssid: rx_bssid,
                reason_code,
            } if rx_bssid == bssid && (dst_mac == self.sta_mac || dst_mac == [0xFF; 6]) => {
                self.fail_with_code_and_backoff(
                    "disassociated (reason=",
                    reason_code,
                    ")",
                    now_ns,
                    out,
                );
            }
            _ => {}
        }
    }

    /// Feeds a received 802.11 management frame (Auth, AssocResp, Deauth, Disassoc).
    pub fn on_mgmt_frame(&mut self, frame: &[u8], now_ns: u64) -> Vec<MlmeAction> {
        let mut actions = Vec::new();
        self.on_mgmt_frame_into(frame, now_ns, &mut actions);
        actions
    }

    /// Buffer-reusing variant of [`Self::on_eapol_frame`] writing emitted actions into `out`.
    pub fn on_eapol_frame_into(
        &mut self,
        src_mac: [u8; 6],
        eapol_payload: &[u8],
        now_ns: u64,
        out: &mut Vec<MlmeAction>,
    ) {
        out.clear();
        let Some(bss) = self.active_bss.as_ref() else {
            return;
        };
        if src_mac != bss.bssid {
            return;
        }
        let bssid = bss.bssid;
        if !matches!(
            self.state,
            MlmeState::FourWayHandshake | MlmeState::Connected
        ) {
            return;
        }
        let Some(hs) = self.handshake.as_mut() else {
            return;
        };
        match hs.on_eapol_frame(eapol_payload) {
            Ok(HandshakeOutput::SendM2(m2)) => {
                if self.state == MlmeState::Connected {
                    self.rekey_deadline_ns = Some(now_ns.saturating_add(HANDSHAKE_TIMEOUT_NS));
                } else {
                    self.deadline_ns = now_ns.saturating_add(HANDSHAKE_TIMEOUT_NS);
                }
                out.push(MlmeAction::SendEapol {
                    dst_mac: bssid,
                    payload: m2,
                });
            }
            Ok(HandshakeOutput::Complete {
                m4_frame,
                ptk_tk,
                gtk,
            }) => {
                out.push(MlmeAction::SendEapol {
                    dst_mac: bssid,
                    payload: m4_frame,
                });
                out.push(MlmeAction::InstallPairwiseKey { bssid, tk: ptk_tk });
                if let Some(gtk) = gtk {
                    out.push(MlmeAction::InstallGroupKey {
                        bssid,
                        key_id: gtk.key_id,
                        gtk: gtk.key,
                        rsc: gtk.rsc,
                    });
                }
                self.rekey_deadline_ns = None;
                if !self.data_port_open {
                    self.pending_port_open = true;
                    out.push(MlmeAction::SetDataPortOpen(true));
                }
            }
            Ok(HandshakeOutput::RetransmitM4(m4_frame)) => {
                out.push(MlmeAction::SendEapol {
                    dst_mac: bssid,
                    payload: m4_frame,
                });
            }
            Ok(HandshakeOutput::GroupKeyRotated { m2_frame, gtk }) => {
                out.push(MlmeAction::SendEapol {
                    dst_mac: bssid,
                    payload: m2_frame,
                });
                out.push(MlmeAction::InstallGroupKey {
                    bssid,
                    key_id: gtk.key_id,
                    gtk: gtk.key,
                    rsc: gtk.rsc,
                });
            }
            Ok(HandshakeOutput::RetransmitGroupM2(m2_frame)) => {
                out.push(MlmeAction::SendEapol {
                    dst_mac: bssid,
                    payload: m2_frame,
                });
            }
            Err(HandshakeError::InvalidMic | HandshakeError::KeyUnwrapFailed) => {
                if self.state != MlmeState::Connected || self.rekey_deadline_ns.is_some() {
                    self.fail_and_backoff_with_deauth_into(
                        "WPA2 handshake authentication failed",
                        now_ns,
                        out,
                    );
                }
            }
            Err(HandshakeError::NonceMismatch) => {
                if self.state != MlmeState::Connected || self.rekey_deadline_ns.is_some() {
                    self.fail_and_backoff_with_deauth_into(
                        "WPA2 handshake nonce mismatch",
                        now_ns,
                        out,
                    );
                }
            }
            Err(HandshakeError::RsnIeMismatch) => {
                if self.state != MlmeState::Connected || self.rekey_deadline_ns.is_some() {
                    self.fail_and_backoff_with_deauth_into("WPA2 RSN IE mismatch", now_ns, out);
                }
            }
            Err(HandshakeError::MissingGtk) => {
                if self.state != MlmeState::Connected || self.rekey_deadline_ns.is_some() {
                    self.fail_and_backoff_with_deauth_into(
                        "WPA2 handshake missing GTK",
                        now_ns,
                        out,
                    );
                }
            }
            Err(
                HandshakeError::MalformedFrame
                | HandshakeError::UnsupportedDescriptor
                | HandshakeError::UnexpectedState
                | HandshakeError::ReplayCounterRegression,
            ) => {}
        }
    }

    /// Feeds a received EAPOL (`0x888E`) payload from the active AP into the 4-way / GTK handshake.
    pub fn on_eapol_frame(
        &mut self,
        src_mac: [u8; 6],
        eapol_payload: &[u8],
        now_ns: u64,
    ) -> Vec<MlmeAction> {
        let mut actions = Vec::new();
        self.on_eapol_frame_into(src_mac, eapol_payload, now_ns, &mut actions);
        actions
    }

    /// Buffer-reusing variant of [`Self::on_beacon_loss`] writing emitted actions into `out`.
    pub fn on_beacon_loss_into(&mut self, now_ns: u64, out: &mut Vec<MlmeAction>) {
        out.clear();
        if self.state == MlmeState::Connected {
            self.fail_and_backoff_into("beacon loss", now_ns, out);
        }
    }

    /// Handles firmware beacon-loss notification while connected.
    pub fn on_beacon_loss(&mut self, now_ns: u64) -> Vec<MlmeAction> {
        let mut actions = Vec::new();
        self.on_beacon_loss_into(now_ns, &mut actions);
        actions
    }

    /// Zero-allocation steady-state variant of [`Self::tick`] writing emitted actions into `out`.
    pub fn tick_into(
        &mut self,
        now_ns: u64,
        next_snonce: Option<[u8; 32]>,
        out: &mut Vec<MlmeAction>,
    ) {
        out.clear();
        match self.state {
            MlmeState::Scanning if self.scan_deadline_ns.is_none_or(|dl| now_ns >= dl) => {
                self.scan_deadline_ns = None;
                if self.target.is_some() {
                    self.enter_backoff("scan timed out", now_ns);
                } else {
                    self.state = MlmeState::Idle;
                }
            }
            MlmeState::Authenticating if now_ns >= self.deadline_ns => {
                self.fail_and_backoff_into("authentication timed out", now_ns, out);
            }
            MlmeState::Associating if now_ns >= self.deadline_ns => {
                self.fail_and_backoff_into("association timed out", now_ns, out);
            }
            MlmeState::FourWayHandshake if now_ns >= self.deadline_ns => {
                self.fail_and_backoff_with_deauth_into(
                    "WPA2 4-way handshake timed out",
                    now_ns,
                    out,
                );
            }
            MlmeState::Connected => {
                // Expire a lost background scan without disturbing the active data link.
                if let Some(sdl) = self.scan_deadline_ns
                    && now_ns >= sdl
                {
                    self.scan_deadline_ns = None;
                }
                if let Some(dl) = self.rekey_deadline_ns
                    && now_ns >= dl
                {
                    self.fail_and_backoff_with_deauth_into(
                        "WPA2 pairwise rekey timed out",
                        now_ns,
                        out,
                    );
                }
            }
            MlmeState::Backoff if now_ns >= self.deadline_ns && self.target.is_some() => {
                if let Some(snonce) = next_snonce {
                    self.snonce = snonce;
                }
                // Evict stale pre-backoff scan entries so vanished APs cannot be re-selected.
                self.scan.clear();
                self.scan_deadline_ns = Some(now_ns.saturating_add(SCAN_TIMEOUT_NS));
                self.state = MlmeState::Scanning;
                out.push(MlmeAction::StartScan {
                    channels: STANDARD_CHANNELS.to_vec(),
                });
            }
            _ => {}
        }
    }

    /// Periodic timer tick driving auth/assoc/handshake timeouts and reconnect backoff.
    pub fn tick(&mut self, now_ns: u64, next_snonce: Option<[u8; 32]>) -> Vec<MlmeAction> {
        let mut actions = Vec::new();
        self.tick_into(now_ns, next_snonce, &mut actions);
        actions
    }

    fn pick_target_bss(&self) -> Option<BssInfo> {
        let target = self.target.as_ref()?;
        let require_wpa2 = matches!(target.credentials, WifiCredentials::Wpa2Psk(_));
        self.scan.best_for_ssid(&target.ssid, require_wpa2).cloned()
    }

    fn begin_auth_into(&mut self, bss: BssInfo, now_ns: u64, out: &mut Vec<MlmeAction>) {
        let seq = self.next_seq();
        let auth = build_auth_req(bss.bssid, self.sta_mac, seq);
        let channel = bss.channel;
        let freq_mhz = bss.freq_mhz;
        self.scan_deadline_ns = None;
        self.rekey_deadline_ns = None;
        self.active_bss = Some(bss);
        self.handshake = None;
        self.state = MlmeState::Authenticating;
        self.deadline_ns = now_ns.saturating_add(AUTH_TIMEOUT_NS);
        out.push(MlmeAction::TuneChannel { channel, freq_mhz });
        out.push(MlmeAction::SendMgmt(auth));
    }

    fn teardown_active_into(&mut self, send_deauth: bool, out: &mut Vec<MlmeAction>) {
        self.rekey_deadline_ns = None;
        self.pending_port_open = false;
        if self.data_port_open {
            self.data_port_open = false;
            out.push(MlmeAction::SetDataPortOpen(false));
        }
        if self.handshake.take().is_some() {
            out.push(MlmeAction::ClearKeys);
        }
        if let Some(bss) = self.active_bss.take()
            && send_deauth
        {
            let seq = self.next_seq();
            out.push(MlmeAction::SendMgmt(build_deauth(
                bss.bssid,
                self.sta_mac,
                seq,
                3,
            )));
        }
    }

    fn finish_failure_transition(&mut self, now_ns: u64) {
        if self.target.is_some() {
            self.enter_backoff_preserving_error(now_ns);
        } else {
            self.state = MlmeState::Idle;
        }
    }

    fn fail_and_backoff_into(&mut self, reason: &str, now_ns: u64, out: &mut Vec<MlmeAction>) {
        self.set_last_error(reason);
        self.teardown_active_into(false, out);
        self.finish_failure_transition(now_ns);
    }

    fn fail_and_backoff_with_deauth_into(
        &mut self,
        reason: &str,
        now_ns: u64,
        out: &mut Vec<MlmeAction>,
    ) {
        self.set_last_error(reason);
        self.teardown_active_into(true, out);
        self.finish_failure_transition(now_ns);
    }

    fn fail_with_code_and_backoff(
        &mut self,
        prefix: &str,
        code: u16,
        suffix: &str,
        now_ns: u64,
        out: &mut Vec<MlmeAction>,
    ) {
        self.set_last_error_u16(prefix, code, suffix);
        self.teardown_active_into(false, out);
        self.finish_failure_transition(now_ns);
    }

    fn enter_backoff_preserving_error(&mut self, now_ns: u64) {
        let shift = self.retry_attempts.min(4);
        let delay = INITIAL_BACKOFF_NS
            .saturating_mul(1u64 << shift)
            .min(MAX_BACKOFF_NS);
        self.retry_attempts = self.retry_attempts.saturating_add(1);
        self.state = MlmeState::Backoff;
        self.deadline_ns = now_ns.saturating_add(delay);
    }

    fn enter_backoff(&mut self, reason: &str, now_ns: u64) {
        self.set_last_error(reason);
        self.enter_backoff_preserving_error(now_ns);
    }
}

fn assign_opt_str(slot: &mut Option<String>, val: Option<&str>) {
    match val {
        Some(src) => match slot {
            Some(dst) => {
                dst.clear();
                dst.push_str(src);
            }
            None => *slot = Some(String::from(src)),
        },
        None => *slot = None,
    }
}

fn build_sta_wpa2_ie_bytes(group_cipher: [u8; 4]) -> [u8; 22] {
    let gc = if group_cipher[..3] == [0x00, 0x0F, 0xAC] {
        group_cipher
    } else {
        CIPHER_CCMP_128
    };
    [
        48, 20, 1, 0, gc[0], gc[1], gc[2], gc[3], 1, 0, 0x00, 0x0F, 0xAC, 0x04, 1, 0, 0x00, 0x0F,
        0xAC, 0x02, 0, 0,
    ]
}
