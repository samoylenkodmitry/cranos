use cranos_runtime::wifi::notice::{WifiLiveStatus, WifiUiNotice};

fn live<'a>(
    state: &'a str,
    data_port_open: bool,
    ssid: Option<&'a str>,
    last_error: Option<&'a str>,
) -> WifiLiveStatus<'a> {
    WifiLiveStatus {
        available: true,
        state,
        data_port_open,
        ssid,
        last_error,
    }
}

#[test]
fn connecting_notice_tracks_phases_and_clears_on_connected() {
    let mut notice = WifiUiNotice::Connecting {
        target_ssid: String::from("lab-5g"),
    };

    for phase in ["scanning", "authenticating", "associating", "four_way"] {
        let status = live(phase, false, Some("lab-5g"), None);
        assert_eq!(notice.reconcile(status), None);
        assert_eq!(
            notice.display_text(status).as_deref(),
            Some(format!("Connecting to 'lab-5g' ({phase})...").as_str())
        );
    }

    let connected = live("connected", true, Some("lab-5g"), None);
    // Defense in depth: even before reconcile runs, display_text never shows stale Connecting.
    assert_eq!(notice.display_text(connected), None);
    assert_eq!(
        notice.reconcile(connected),
        Some(String::from("Connected to 'lab-5g'"))
    );
    assert_eq!(notice, WifiUiNotice::None);
    assert_eq!(notice.display_text(connected), None);
}

#[test]
fn connecting_notice_clears_on_error_backoff_or_idle() {
    for status in [
        live("backoff", false, Some("lab-5g"), Some("wrong passphrase")),
        live("authenticating", false, Some("lab-5g"), Some("auth rejected")),
        live("idle", false, None, None),
        WifiLiveStatus {
            available: false,
            state: "unavailable",
            data_port_open: false,
            ssid: None,
            last_error: None,
        },
    ] {
        let mut notice = WifiUiNotice::Connecting {
            target_ssid: String::from("lab-5g"),
        };
        assert_eq!(notice.display_text(status), None);
        assert_eq!(notice.reconcile(status), None);
        assert_eq!(notice, WifiUiNotice::None);
    }
}

#[test]
fn connecting_to_new_ssid_does_not_clear_from_old_ssid_link() {
    let mut notice = WifiUiNotice::Connecting {
        target_ssid: String::from("new-net"),
    };
    let old_connected = live("connected", true, Some("old-net"), None);
    assert_eq!(notice.reconcile(old_connected), None);
    assert!(notice.display_text(old_connected).is_some());
}

#[test]
fn scanning_notice_clears_when_scan_completes() {
    let mut notice = WifiUiNotice::Scanning;
    let scanning = live("scanning", false, None, None);
    assert_eq!(notice.reconcile(scanning), None);
    assert_eq!(
        notice.display_text(scanning).as_deref(),
        Some("Scanning for Wi-Fi networks...")
    );

    let done = live("idle", false, None, None);
    assert_eq!(notice.display_text(done), None);
    assert_eq!(notice.reconcile(done), None);
    assert_eq!(notice, WifiUiNotice::None);
}

#[test]
fn explicit_message_persists_across_reconcile() {
    let mut notice = WifiUiNotice::Message(String::from("Removed saved Wi-Fi profile 'lab-5g'"));
    let idle = live("idle", false, None, None);
    assert_eq!(notice.reconcile(idle), None);
    assert_eq!(
        notice.display_text(idle).as_deref(),
        Some("Removed saved Wi-Fi profile 'lab-5g'")
    );
}
