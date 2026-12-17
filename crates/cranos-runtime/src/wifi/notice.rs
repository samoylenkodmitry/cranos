//! Transient UI notice state machine for the Network & Wi-Fi panel.
//!
//! Ensures action feedback (`Connecting...`, `Scanning...`) clears automatically once
//! the authoritative MLME state connects, finishes scanning, or reports an error.

use alloc::format;
use alloc::string::String;

/// Authoritative live Wi-Fi snapshot needed to reconcile transient UI notices.
#[derive(Clone, Copy, Debug)]
pub struct WifiLiveStatus<'a> {
    pub available: bool,
    pub state: &'a str,
    pub data_port_open: bool,
    pub ssid: Option<&'a str>,
    pub last_error: Option<&'a str>,
}

/// Transient feedback banner shown in System Settings -> Network & Wi-Fi.
#[derive(Clone, Default, Debug, PartialEq, Eq)]
pub enum WifiUiNotice {
    #[default]
    None,
    Scanning,
    Connecting {
        target_ssid: String,
    },
    Message(String),
}

impl WifiUiNotice {
    /// Reconciles transient notices against live Wi-Fi status.
    ///
    /// Returns a one-shot user toast message when an in-flight connection succeeds.
    pub fn reconcile(&mut self, live: WifiLiveStatus<'_>) -> Option<String> {
        match self {
            Self::Connecting { target_ssid } => {
                if !live.available {
                    *self = Self::None;
                    None
                } else if live.data_port_open && live.ssid == Some(target_ssid.as_str()) {
                    let toast = format!("Connected to '{target_ssid}'");
                    *self = Self::None;
                    Some(toast)
                } else if live.last_error.is_some()
                    || matches!(live.state, "idle" | "backoff" | "unavailable")
                {
                    *self = Self::None;
                    None
                } else {
                    None
                }
            }
            Self::Scanning => {
                if !live.available || live.state != "scanning" {
                    *self = Self::None;
                }
                None
            }
            Self::None | Self::Message(_) => None,
        }
    }

    /// Formats the notice text to display alongside `live`, suppressing stale progress text.
    pub fn display_text(&self, live: WifiLiveStatus<'_>) -> Option<String> {
        match self {
            Self::None => None,
            Self::Scanning => (live.available && live.state == "scanning")
                .then(|| String::from("Scanning for Wi-Fi networks...")),
            Self::Connecting { target_ssid } => {
                if !live.available
                    || (live.data_port_open && live.ssid == Some(target_ssid.as_str()))
                    || live.last_error.is_some()
                    || matches!(live.state, "idle" | "backoff" | "unavailable")
                {
                    None
                } else {
                    Some(format!("Connecting to '{target_ssid}' ({})...", live.state))
                }
            }
            Self::Message(msg) => (!msg.is_empty()).then(|| msg.clone()),
        }
    }
}
