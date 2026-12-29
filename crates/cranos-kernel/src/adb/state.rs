use alloc::string::String;
use alloc::vec::Vec;
use std::sync::Mutex;

use rsa::RsaPrivateKey;

pub(super) const MAX_SHELL_OUTPUT: usize = 512 * 1024;
pub(super) const MAX_PUSH_FILE_BYTES: usize = 128 * 1024 * 1024;
pub(super) const MAX_KEY_BYTES: usize = 32 * 1024;

pub(super) struct AdbKeyMaterial {
    pub(super) private: RsaPrivateKey,
    pub(super) pubkey_wire: Vec<u8>,
    pub(super) source: String,
}

#[derive(Clone, PartialEq, Eq)]
pub(super) struct AttachedId {
    pub(super) port: u8,
    pub(super) route: u32,
    pub(super) vendor: u16,
    pub(super) product: u16,
    pub(super) serial: String,
}

pub(super) struct AdbState {
    pub(super) keys: Vec<AdbKeyMaterial>,
    pub(super) active_key_idx: usize,
    pub(super) key_searched: bool,
    pub(super) connected_to: Option<AttachedId>,
    pub(super) banner: String,
    pub(super) max_data: u32,
    pub(super) next_local_id: u32,
    pub(super) last_error: String,
    pub(super) rx_scratch: Vec<u8>,
    pub(super) sync_pkt_buf: Vec<u8>,
}

impl AdbState {
    const fn new() -> Self {
        Self {
            keys: Vec::new(),
            active_key_idx: 0,
            key_searched: false,
            connected_to: None,
            banner: String::new(),
            max_data: 4096,
            next_local_id: 1,
            last_error: String::new(),
            rx_scratch: Vec::new(),
            sync_pkt_buf: Vec::new(),
        }
    }
}

pub(super) static STATE: Mutex<AdbState> = Mutex::new(AdbState::new());

/// Called by xHCI hot-plug teardown whenever the USB ADB device detaches or re-enumerates.
pub fn on_usb_detached() {
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    st.connected_to = None;
    st.banner.clear();
    st.max_data = 4096;
    st.rx_scratch = Vec::new();
    st.sync_pkt_buf = Vec::new();
}

#[inline]
pub(super) fn record_last_error<T>(st: &mut AdbState, msg: String) -> Result<T, String> {
    st.last_error.clear();
    st.last_error.push_str(&msg);
    Err(msg)
}
