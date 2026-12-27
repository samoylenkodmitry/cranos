//! Transient UI notice state machine for the Network & Wi-Fi panel.
//!
//! Ensures action feedback (`Connecting...`, `Scanning...`) clears automatically once
//! the authoritative MLME state connects, finishes scanning, or reports an error.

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
                    let mut toast = String::with_capacity(15 + target_ssid.len());
                    toast.push_str("Connected to '");
                    toast.push_str(target_ssid);
                    toast.push('\'');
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

    /// Appends the notice text to display alongside `live` into `out` without clearing `out`.
    ///
    /// Returns `true` when notice text was appended and `false` when suppressed or empty.
    pub fn append_display_text_into(&self, live: WifiLiveStatus<'_>, out: &mut String) -> bool {
        match self {
            Self::None => false,
            Self::Scanning => {
                if live.available && live.state == "scanning" {
                    out.push_str("Scanning for Wi-Fi networks...");
                    true
                } else {
                    false
                }
            }
            Self::Connecting { target_ssid } => {
                if !live.available
                    || (live.data_port_open && live.ssid == Some(target_ssid.as_str()))
                    || live.last_error.is_some()
                    || matches!(live.state, "idle" | "backoff" | "unavailable")
                {
                    false
                } else {
                    out.reserve(22 + target_ssid.len() + live.state.len());
                    out.push_str("Connecting to '");
                    out.push_str(target_ssid);
                    out.push_str("' (");
                    out.push_str(live.state);
                    out.push_str(")...");
                    true
                }
            }
            Self::Message(msg) => {
                if msg.is_empty() {
                    false
                } else {
                    out.push_str(msg);
                    true
                }
            }
        }
    }

    /// Clears `out` and writes the notice text to display alongside `live`.
    #[inline]
    pub fn write_display_text_into(&self, live: WifiLiveStatus<'_>, out: &mut String) -> bool {
        out.clear();
        self.append_display_text_into(live, out)
    }

    /// Formats the notice text to display alongside `live`, suppressing stale progress text.
    pub fn display_text(&self, live: WifiLiveStatus<'_>) -> Option<String> {
        let mut out = String::new();
        self.append_display_text_into(live, &mut out).then_some(out)
    }
}
