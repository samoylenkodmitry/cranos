//! Pure `no_std + alloc` IEEE 802.11 Station MLME, association, key lifecycle, and
//! reconnect backoff state machine.
//!
//! Strictly separated from hardware DMA rings and data queues: hardware drivers feed
//! management frames, EAPOL control frames, and timer ticks into [`WifiMlme`], execute the
//! returned [`MlmeAction`] commands, and gate Layer-1 data forwarding on [`WifiMlme::is_data_port_open`].

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::wifi::eapol::{FourWayHandshake, HandshakeError, HandshakeOutput};
use crate::wifi::frame::{
    AssocLinkConfig, BssInfo, MgmtResponse, RsnInfo, STANDARD_CHANNELS, ScanTable, SecurityKind,
    build_assoc_req, build_auth_req, build_deauth, parse_beacon_or_probe, parse_mgmt_response,
};
use crate::wifi::profile::{WifiCredentials, WifiProfile};

pub const SCAN_TIMEOUT_NS: u64 = 15_000_000_000;
pub const AUTH_TIMEOUT_NS: u64 = 2_000_000_000;
pub const ASSOC_TIMEOUT_NS: u64 = 2_000_000_000;
pub const HANDSHAKE_TIMEOUT_NS: u64 = 4_000_000_000;
pub const INITIAL_BACKOFF_NS: u64 = 2_000_000_000;
pub const MAX_BACKOFF_NS: u64 = 30_000_000_000;

/// High-level STA connection state (redacted; never holds or formats secret material).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlmeState {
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
#[derive(Clone, Debug, PartialEq, Eq)]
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
    last_error: Option<String>,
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
            last_error: None,
            data_port_open: false,
            pending_port_open: false,
        }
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
            self.last_error = None;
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
        if self.target.is_some() {
            let _ = self.enter_backoff(reason, now_ns);
        } else {
            self.last_error = Some(String::from(reason));
            self.state = MlmeState::Idle;
        }
    }

    pub fn scan_results(&self) -> &[BssInfo] {
        self.scan.entries()
    }

    pub fn active_bss(&self) -> Option<&BssInfo> {
        self.active_bss.as_ref()
    }

    pub fn current_ssid(&self) -> Option<&str> {
        self.active_bss
            .as_ref()
            .map(|b| b.ssid.as_str())
            .or_else(|| self.target.as_ref().map(|p| p.ssid.as_str()))
    }

    pub fn last_error_str(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    pub fn status(&self) -> WifiStatusSnapshot {
        WifiStatusSnapshot {
            state: self.state,
            data_port_open: self.data_port_open,
            ssid: self
                .active_bss
                .as_ref()
                .map(|b| b.ssid.clone())
                .or_else(|| self.target.as_ref().map(|p| p.ssid.clone())),
            bssid: self.active_bss.as_ref().map(|b| b.bssid),
            channel: self.active_bss.as_ref().map_or(0, |b| b.channel),
            freq_mhz: self.active_bss.as_ref().map_or(0, |b| b.freq_mhz),
            rssi_dbm: self.active_bss.as_ref().map_or(0, |b| b.rssi_dbm),
            security: self.active_bss.as_ref().map(|b| b.security),
            retry_attempts: self.retry_attempts,
            last_error: self.last_error.clone(),
            scanned_count: self.scan.entries().len(),
        }
    }

    fn next_seq(&mut self) -> u16 {
        let s = self.seq;
        self.seq = (self.seq + 1) & 0x0FFF;
        s
    }

    /// Requests a fresh scan across all standard 2.4 GHz and 5 GHz channels.
    ///
    /// Coalesces overlapping requests while a scan is already running and refuses to retune
    /// off-channel while an authentication, association, or 4-way handshake join is in progress.
    pub fn start_scan(&mut self, now_ns: u64) -> Vec<MlmeAction> {
        if self.scan_deadline_ns.is_some()
            || matches!(
                self.state,
                MlmeState::Scanning
                    | MlmeState::Authenticating
                    | MlmeState::Associating
                    | MlmeState::FourWayHandshake
            )
        {
            return Vec::new();
        }
        self.scan.clear();
        self.scan_deadline_ns = Some(now_ns.saturating_add(SCAN_TIMEOUT_NS));
        if self.state == MlmeState::Idle || self.state == MlmeState::Backoff {
            self.state = MlmeState::Scanning;
        }
        alloc::vec![MlmeAction::StartScan {
            channels: STANDARD_CHANNELS.to_vec(),
        }]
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
        let mut actions = self.teardown_active(true, None);
        self.target = Some(profile);
        self.snonce = snonce;
        self.retry_attempts = 0;
        self.last_error = None;
        if self.scan_deadline_ns.is_some() {
            self.state = MlmeState::Scanning;
        } else if let Some(bss) = self.pick_target_bss() {
            actions.extend(self.begin_auth(bss, now_ns));
        } else {
            self.scan.clear();
            self.scan_deadline_ns = Some(now_ns.saturating_add(SCAN_TIMEOUT_NS));
            self.state = MlmeState::Scanning;
            actions.push(MlmeAction::StartScan {
                channels: STANDARD_CHANNELS.to_vec(),
            });
        }
        actions
    }

    /// Explicitly disconnects from the active BSS and clears target auto-reconnect state.
    pub fn disconnect(&mut self) -> Vec<MlmeAction> {
        self.target = None;
        self.scan_deadline_ns = None;
        self.retry_attempts = 0;
        self.last_error = None;
        let actions = self.teardown_active(true, None);
        self.state = MlmeState::Idle;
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

    /// Notifies MLME that a firmware scan completed. If a target profile is pending, starts auth
    /// against the strongest matching BSS or schedules reconnect backoff if not found.
    pub fn on_scan_complete(&mut self, now_ns: u64) -> Vec<MlmeAction> {
        self.scan_deadline_ns = None;
        if self.state != MlmeState::Scanning {
            return Vec::new();
        }
        if self.target.is_none() {
            self.state = MlmeState::Idle;
            return Vec::new();
        }
        if let Some(bss) = self.pick_target_bss() {
            self.begin_auth(bss, now_ns)
        } else {
            self.enter_backoff("target network not found in scan", now_ns)
        }
    }

    /// Feeds a received 802.11 management frame (Auth, AssocResp, Deauth, Disassoc).
    pub fn on_mgmt_frame(&mut self, frame: &[u8], now_ns: u64) -> Vec<MlmeAction> {
        let Some(msg) = parse_mgmt_response(frame) else {
            return Vec::new();
        };
        let Some(bss) = self.active_bss.clone() else {
            return Vec::new();
        };
        match msg {
            MgmtResponse::Auth {
                dst_mac,
                bssid,
                algorithm,
                seq_num,
                status_code,
            } if self.state == MlmeState::Authenticating
                && dst_mac == self.sta_mac
                && bssid == bss.bssid =>
            {
                if algorithm != 0 || seq_num != 2 || status_code != 0 {
                    return self.fail_and_backoff(
                        &format!("authentication rejected (status={status_code})"),
                        now_ns,
                    );
                }
                let sta_rsn = self.sta_rsn_ie_for(&bss);
                let seq = self.next_seq();
                let assoc = build_assoc_req(&bss, self.sta_mac, seq, sta_rsn.as_deref());
                self.state = MlmeState::Associating;
                self.deadline_ns = now_ns.saturating_add(ASSOC_TIMEOUT_NS);
                alloc::vec![MlmeAction::SendMgmt(assoc)]
            }
            MgmtResponse::AssocResp {
                dst_mac,
                bssid,
                status_code,
                aid,
                wmm,
                ht,
                vht,
            } if self.state == MlmeState::Associating
                && dst_mac == self.sta_mac
                && bssid == bss.bssid =>
            {
                if status_code != 0 {
                    return self.fail_and_backoff(
                        &format!("association rejected (status={status_code})"),
                        now_ns,
                    );
                }
                let link = AssocLinkConfig::negotiate(&bss, wmm, ht, vht);
                let mut actions = alloc::vec![MlmeAction::ConfigureBss {
                    bssid: bss.bssid,
                    aid,
                    link,
                }];
                let psk = self
                    .target
                    .as_ref()
                    .and_then(|p| p.credentials.psk())
                    .copied();
                match psk {
                    Some(pmk) => {
                        let sta_rsn = self
                            .sta_rsn_ie_for(&bss)
                            .unwrap_or_else(|| RsnInfo::build_sta_wpa2_ie(bss.group_cipher));
                        self.handshake = Some(FourWayHandshake::new(
                            pmk,
                            bss.bssid,
                            self.sta_mac,
                            self.snonce,
                            sta_rsn,
                            bss.rsn_ie.clone(),
                        ));
                        self.state = MlmeState::FourWayHandshake;
                        self.deadline_ns = now_ns.saturating_add(HANDSHAKE_TIMEOUT_NS);
                    }
                    None => {
                        self.pending_port_open = true;
                        actions.push(MlmeAction::SetDataPortOpen(true));
                    }
                }
                actions
            }
            MgmtResponse::Deauth {
                dst_mac,
                bssid,
                reason_code,
            } if bssid == bss.bssid && (dst_mac == self.sta_mac || dst_mac == [0xFF; 6]) => {
                self.fail_and_backoff(&format!("deauthenticated (reason={reason_code})"), now_ns)
            }
            MgmtResponse::Disassoc {
                dst_mac,
                bssid,
                reason_code,
            } if bssid == bss.bssid && (dst_mac == self.sta_mac || dst_mac == [0xFF; 6]) => {
                self.fail_and_backoff(&format!("disassociated (reason={reason_code})"), now_ns)
            }
            _ => Vec::new(),
        }
    }

    /// Feeds a received EAPOL (`0x888E`) payload from the active AP into the 4-way / GTK handshake.
    pub fn on_eapol_frame(
        &mut self,
        src_mac: [u8; 6],
        eapol_payload: &[u8],
        now_ns: u64,
    ) -> Vec<MlmeAction> {
        let Some(bss) = self.active_bss.as_ref() else {
            return Vec::new();
        };
        if src_mac != bss.bssid {
            return Vec::new();
        }
        let bssid = bss.bssid;
        if !matches!(
            self.state,
            MlmeState::FourWayHandshake | MlmeState::Connected
        ) {
            return Vec::new();
        }
        let Some(hs) = self.handshake.as_mut() else {
            return Vec::new();
        };
        match hs.on_eapol_frame(eapol_payload) {
            Ok(HandshakeOutput::SendM2(m2)) => {
                if self.state == MlmeState::Connected {
                    self.rekey_deadline_ns = Some(now_ns.saturating_add(HANDSHAKE_TIMEOUT_NS));
                } else {
                    self.deadline_ns = now_ns.saturating_add(HANDSHAKE_TIMEOUT_NS);
                }
                alloc::vec![MlmeAction::SendEapol {
                    dst_mac: bssid,
                    payload: m2,
                }]
            }
            Ok(HandshakeOutput::Complete {
                m4_frame,
                ptk_tk,
                gtk,
            }) => {
                let mut actions = alloc::vec![
                    MlmeAction::SendEapol {
                        dst_mac: bssid,
                        payload: m4_frame,
                    },
                    MlmeAction::InstallPairwiseKey { bssid, tk: ptk_tk },
                ];
                if let Some(gtk) = gtk {
                    actions.push(MlmeAction::InstallGroupKey {
                        bssid,
                        key_id: gtk.key_id,
                        gtk: gtk.key,
                        rsc: gtk.rsc,
                    });
                }
                self.rekey_deadline_ns = None;
                if !self.data_port_open {
                    self.pending_port_open = true;
                    actions.push(MlmeAction::SetDataPortOpen(true));
                }
                actions
            }
            Ok(HandshakeOutput::RetransmitM4(m4_frame)) => {
                alloc::vec![MlmeAction::SendEapol {
                    dst_mac: bssid,
                    payload: m4_frame,
                }]
            }
            Ok(HandshakeOutput::GroupKeyRotated { m2_frame, gtk }) => {
                alloc::vec![
                    MlmeAction::SendEapol {
                        dst_mac: bssid,
                        payload: m2_frame,
                    },
                    MlmeAction::InstallGroupKey {
                        bssid,
                        key_id: gtk.key_id,
                        gtk: gtk.key,
                        rsc: gtk.rsc,
                    },
                ]
            }
            Ok(HandshakeOutput::RetransmitGroupM2(m2_frame)) => {
                alloc::vec![MlmeAction::SendEapol {
                    dst_mac: bssid,
                    payload: m2_frame,
                }]
            }
            Err(HandshakeError::InvalidMic | HandshakeError::KeyUnwrapFailed) => {
                if self.state == MlmeState::Connected && self.rekey_deadline_ns.is_none() {
                    Vec::new()
                } else {
                    self.fail_and_backoff_with_deauth(
                        "WPA2 handshake authentication failed",
                        now_ns,
                    )
                }
            }
            Err(HandshakeError::NonceMismatch) => {
                if self.state == MlmeState::Connected && self.rekey_deadline_ns.is_none() {
                    Vec::new()
                } else {
                    self.fail_and_backoff_with_deauth("WPA2 handshake nonce mismatch", now_ns)
                }
            }
            Err(HandshakeError::RsnIeMismatch) => {
                if self.state == MlmeState::Connected && self.rekey_deadline_ns.is_none() {
                    Vec::new()
                } else {
                    self.fail_and_backoff_with_deauth("WPA2 RSN IE mismatch", now_ns)
                }
            }
            Err(HandshakeError::MissingGtk) => {
                if self.state == MlmeState::Connected && self.rekey_deadline_ns.is_none() {
                    Vec::new()
                } else {
                    self.fail_and_backoff_with_deauth("WPA2 handshake missing GTK", now_ns)
                }
            }
            Err(
                HandshakeError::MalformedFrame
                | HandshakeError::UnsupportedDescriptor
                | HandshakeError::UnexpectedState
                | HandshakeError::ReplayCounterRegression,
            ) => Vec::new(),
        }
    }

    /// Handles firmware beacon-loss notification while connected.
    pub fn on_beacon_loss(&mut self, now_ns: u64) -> Vec<MlmeAction> {
        if self.state == MlmeState::Connected {
            self.fail_and_backoff("beacon loss", now_ns)
        } else {
            Vec::new()
        }
    }

    /// Periodic timer tick driving auth/assoc/handshake timeouts and reconnect backoff.
    pub fn tick(&mut self, now_ns: u64, next_snonce: Option<[u8; 32]>) -> Vec<MlmeAction> {
        match self.state {
            MlmeState::Scanning if self.scan_deadline_ns.is_none_or(|dl| now_ns >= dl) => {
                self.scan_deadline_ns = None;
                if self.target.is_some() {
                    self.enter_backoff("scan timed out", now_ns)
                } else {
                    self.state = MlmeState::Idle;
                    Vec::new()
                }
            }
            MlmeState::Authenticating if now_ns >= self.deadline_ns => {
                self.fail_and_backoff("authentication timed out", now_ns)
            }
            MlmeState::Associating if now_ns >= self.deadline_ns => {
                self.fail_and_backoff("association timed out", now_ns)
            }
            MlmeState::FourWayHandshake if now_ns >= self.deadline_ns => {
                self.fail_and_backoff_with_deauth("WPA2 4-way handshake timed out", now_ns)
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
                    return self
                        .fail_and_backoff_with_deauth("WPA2 pairwise rekey timed out", now_ns);
                }
                Vec::new()
            }
            MlmeState::Backoff if now_ns >= self.deadline_ns && self.target.is_some() => {
                if let Some(snonce) = next_snonce {
                    self.snonce = snonce;
                }
                // Evict stale pre-backoff scan entries so vanished APs cannot be re-selected.
                self.scan.clear();
                self.scan_deadline_ns = Some(now_ns.saturating_add(SCAN_TIMEOUT_NS));
                self.state = MlmeState::Scanning;
                alloc::vec![MlmeAction::StartScan {
                    channels: STANDARD_CHANNELS.to_vec(),
                }]
            }
            _ => Vec::new(),
        }
    }

    fn pick_target_bss(&self) -> Option<BssInfo> {
        let target = self.target.as_ref()?;
        let require_wpa2 = matches!(target.credentials, WifiCredentials::Wpa2Psk(_));
        self.scan.best_for_ssid(&target.ssid, require_wpa2).cloned()
    }

    fn sta_rsn_ie_for(&self, bss: &BssInfo) -> Option<Vec<u8>> {
        match self.target.as_ref()?.credentials {
            WifiCredentials::Open => None,
            WifiCredentials::Wpa2Psk(_) => Some(RsnInfo::build_sta_wpa2_ie(bss.group_cipher)),
        }
    }

    fn begin_auth(&mut self, bss: BssInfo, now_ns: u64) -> Vec<MlmeAction> {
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
        alloc::vec![
            MlmeAction::TuneChannel { channel, freq_mhz },
            MlmeAction::SendMgmt(auth),
        ]
    }

    fn teardown_active(&mut self, send_deauth: bool, reason: Option<&str>) -> Vec<MlmeAction> {
        let mut actions = Vec::new();
        self.rekey_deadline_ns = None;
        self.pending_port_open = false;
        if self.data_port_open {
            self.data_port_open = false;
            actions.push(MlmeAction::SetDataPortOpen(false));
        }
        if self.handshake.take().is_some() {
            actions.push(MlmeAction::ClearKeys);
        }
        if let Some(bss) = self.active_bss.take()
            && send_deauth
        {
            let seq = self.next_seq();
            actions.push(MlmeAction::SendMgmt(build_deauth(
                bss.bssid,
                self.sta_mac,
                seq,
                3,
            )));
        }
        if let Some(r) = reason {
            self.last_error = Some(String::from(r));
        }
        actions
    }

    fn fail_and_backoff(&mut self, reason: &str, now_ns: u64) -> Vec<MlmeAction> {
        let mut actions = self.teardown_active(false, Some(reason));
        if self.target.is_some() {
            actions.extend(self.enter_backoff(reason, now_ns));
        } else {
            self.state = MlmeState::Idle;
        }
        actions
    }

    fn fail_and_backoff_with_deauth(&mut self, reason: &str, now_ns: u64) -> Vec<MlmeAction> {
        let mut actions = self.teardown_active(true, Some(reason));
        if self.target.is_some() {
            actions.extend(self.enter_backoff(reason, now_ns));
        } else {
            self.state = MlmeState::Idle;
        }
        actions
    }

    fn enter_backoff(&mut self, reason: &str, now_ns: u64) -> Vec<MlmeAction> {
        self.last_error = Some(String::from(reason));
        let shift = self.retry_attempts.min(4);
        let delay = INITIAL_BACKOFF_NS
            .saturating_mul(1u64 << shift)
            .min(MAX_BACKOFF_NS);
        self.retry_attempts = self.retry_attempts.saturating_add(1);
        self.state = MlmeState::Backoff;
        self.deadline_ns = now_ns.saturating_add(delay);
        Vec::new()
    }
}
