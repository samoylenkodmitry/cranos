use alloc::string::String;

#[derive(Clone, Debug)]
pub struct ChatMessage {
    pub is_user: bool,
    pub text: String,
    pub meta: String,
}

#[derive(Clone, Debug)]
pub struct ModelLoadProgress {
    pub title: String,
    pub path: String,
    pub done_bytes: u64,
    pub total_bytes: u64,
    pub mb_per_sec: u64,
    pub stage: String,
}

#[derive(Clone, Debug, Default)]
pub struct SystemSummary {
    pub cpu_brand: String,
    pub logical_cores: usize,
    pub physical_cores: usize,
    pub ram_mib: usize,
    pub arena_mib: usize,
    pub simd_label: String,
    pub huge_pages_1g: bool,
    pub barrier_ns: u64,
    pub gop_res: String,
    pub input_summary: String,
    pub storage_summary: String,
    pub audio_summary: String,
    pub net_summary: String,
    pub link: Option<crate::net::DesktopLink>,
    pub model_name: String,
    pub model_detail: String,
    pub has_model: bool,
    pub is_looped: bool,
    pub has_routecrack: bool,
    pub has_tools: bool,
    pub boot_ms: u64,
}

/// Redacted UI snapshot of the Network & Wi-Fi form. Holds only `passphrase_len` (never the
/// plaintext passphrase) so render/layout snapshots cannot retain secret material.
#[derive(Clone, Default, Debug)]
pub struct WifiUiSnapshot {
    pub ssid_input: String,
    pub passphrase_len: usize,
    pub open_network: bool,
    pub save_profile: bool,
    pub auto_connect: bool,
    pub notice: cranos_runtime::wifi::notice::WifiUiNotice,
}
