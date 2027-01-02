use alloc::string::String;

use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::str_char_count_fast;

use crate::ui::types::WifiUiSnapshot;

#[derive(Default)]
pub struct WifiUiState {
    pub ssid_input: String,
    pub passphrase_input: String,
    pub open_network: bool,
    pub save_profile: bool,
    pub auto_connect: bool,
    pub notice: cranos_runtime::wifi::notice::WifiUiNotice,
}

impl core::fmt::Debug for WifiUiState {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("WifiUiState")
            .field("ssid_input", &self.ssid_input)
            .field(
                "passphrase_len",
                &str_char_count_fast(&self.passphrase_input),
            )
            .field("open_network", &self.open_network)
            .field("save_profile", &self.save_profile)
            .field("auto_connect", &self.auto_connect)
            .field("notice", &self.notice)
            .finish()
    }
}

impl WifiUiState {
    pub fn clear_passphrase(&mut self) {
        // Zeroize live bytes before clearing so prior keystrokes do not linger in the buffer.
        // A deleted letter can stay behind the end of the text, so this covers the whole buffer.
        unsafe {
            let buffer = self.passphrase_input.as_mut_vec();
            for at in 0..buffer.capacity() {
                core::ptr::write_volatile(buffer.as_mut_ptr().add(at), 0);
            }
        }
        self.passphrase_input.clear();
    }

    pub fn take_passphrase(&mut self) -> String {
        core::mem::take(&mut self.passphrase_input)
    }

    pub fn redacted_snapshot(&self) -> WifiUiSnapshot {
        WifiUiSnapshot {
            ssid_input: self.ssid_input.clone(),
            passphrase_len: str_char_count_fast(&self.passphrase_input),
            open_network: self.open_network,
            save_profile: self.save_profile,
            auto_connect: self.auto_connect,
            notice: self.notice.clone(),
        }
    }
}
