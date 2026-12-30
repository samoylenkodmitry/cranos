use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::{
    ui_chat_pinned_to_bottom, ui_scroll_moved, ui_scroll_needs_advance,
};
use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::str_char_count_fast;
use cranos_runtime::text_edit::{History, TextEdit};
use cranpose::prelude::*;

use crate::desktop::{
    APP_COUNT, AppId, DesktopState, EditorUiState, InputTarget, KiwixUiState, TerminalUiState,
    WebUiState,
};
use crate::ext4::DiscoveredModel;
use crate::llm_session::{PerfMetrics, SessionPhase};
use crate::zim::ZimArchiveInfo;

use super::types::{
    ChatMessage, ContainerEditorDraft, ModelLoadProgress, SystemSummary, UiAction, WifiUiSnapshot,
};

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

pub struct UiShared {
    pub sys: SystemSummary,
    pub discovered_models: Vec<DiscoveredModel>,
    pub models_scanned: bool,
    pub active_model_idx: Option<usize>,
    pub gpu_ready: bool,
    pub gpu_status: String,
    pub ext4_count: usize,
    pub ntfs_count: usize,
    pub esp_count: usize,
    pub triage_report: String,
    pub system_tab: crate::system_ui::SystemTab,
    pub storage_snapshot: crate::system_config::StorageSnapshot,
    pub container_editor: Option<ContainerEditorDraft>,
    pub installer_query: String,
    /// The program whose files of earlier sessions the settings list.
    pub files_of: Option<String>,
    pub hotkey_recording_id: Option<String>,
    pub display_outputs: Option<Rc<cranos_runtime::gpu_protocol::displays::DisplayInventory>>,
    pub virtual_displays: Rc<Vec<crate::vr_host::VirtualDisplaySummary>>,
    pub vr_menu: Rc<crate::vr_host::LocalVrMenuSnapshot>,
    pub vr_page_id: String,
    pub wifi: WifiUiState,
    pub airgap_mode: bool,
    pub loading_progress: Option<ModelLoadProgress>,
    pub load_error: Option<String>,
    pub queued_prompt: cranos_runtime::boot_profile::LoadPromptQueue,
    pub messages: Vec<ChatMessage>,
    pub ai_scripts: Vec<String>,
    pub draft: String,
    pub phase: SessionPhase,
    pub llm_waiting_busy_cores: bool,
    pub llm_gpu_cooling: bool,
    pub thinking: bool,
    pub tools_enabled: bool,
    pub ring0_unlocked: bool,
    pub max_gen_tokens: usize,
    pub loopcd_label: &'static str,
    pub power_label: String,
    pub thermal_pill: String,
    pub usb_hid_count: usize,
    pub perf: PerfMetrics,
    pub caret_visible: bool,
    /// Lower left corner of the control that the last key pressed, in desktop units. A click clears it.
    pub ring_place: Option<(f32, f32)>,
    /// Cursor of the field that got the last key.
    pub field: (InputTarget, TextEdit),
    /// Changes of each field for Ctrl+Z.
    pub histories: Vec<(InputTarget, History)>,
    pub desktop: DesktopState,
    pub kiwix: KiwixUiState,
    pub files: crate::files_ui::FilesUiState,
    pub editor: EditorUiState,
    pub web: WebUiState,
    pub terminal: TerminalUiState,
    pub actions: Vec<UiAction>,
    pub rev_state: Option<MutableState<u64>>,
    pub win_scrolls: [Option<ScrollState>; APP_COUNT],
    pub files_preview_scroll: Option<ScrollState>,
    pub files_list_scroll: Option<LazyListState>,
    pub auto_scroll_requested: bool,
    pub pin_to_bottom: bool,
    pub rev_counter: u64,
}

impl UiShared {
    #[expect(clippy::too_many_arguments)]
    pub fn new(
        sys: SystemSummary,
        discovered_models: Vec<DiscoveredModel>,
        zim_catalog: Vec<ZimArchiveInfo>,
        usb_hid_count: usize,
        screen_w: f32,
        screen_h: f32,
        ext4_count: usize,
        ntfs_count: usize,
        esp_count: usize,
    ) -> Rc<RefCell<Self>> {
        let default_tools = sys.has_tools;
        let has_model = sys.has_model;
        Rc::new(RefCell::new(Self {
            sys,
            models_scanned: !discovered_models.is_empty(),
            discovered_models,
            active_model_idx: None,
            gpu_ready: false,
            gpu_status: String::from("Runs on the processor"),
            ext4_count,
            ntfs_count,
            esp_count,
            triage_report: String::new(),
            system_tab: crate::system_ui::SystemTab::default(),
            storage_snapshot: crate::system_config::StorageSnapshot::default(),
            container_editor: None,
            installer_query: String::new(),
            files_of: None,
            hotkey_recording_id: None,
            display_outputs: None,
            virtual_displays: Rc::new(Vec::new()),
            vr_menu: Rc::new(crate::vr_host::LocalVrMenuSnapshot::default()),
            vr_page_id: String::from("cranos"),
            wifi: WifiUiState::default(),
            airgap_mode: false,
            loading_progress: None,
            load_error: None,
            queued_prompt: cranos_runtime::boot_profile::LoadPromptQueue::new(),
            messages: Vec::new(),
            ai_scripts: Vec::new(),
            draft: String::new(),
            phase: SessionPhase::Idle,
            llm_waiting_busy_cores: false,
            llm_gpu_cooling: false,
            thinking: false,
            tools_enabled: default_tools,
            ring0_unlocked: false,
            max_gen_tokens: 1536,
            loopcd_label: "OFF",
            power_label: String::from("Auto"),
            thermal_pill: String::new(),
            usb_hid_count,
            perf: PerfMetrics::default(),
            caret_visible: true,
            ring_place: None,
            field: (InputTarget::None, TextEdit::default()),
            histories: Vec::new(),
            desktop: DesktopState::new(screen_w, screen_h, has_model),
            kiwix: KiwixUiState::new(zim_catalog),
            files: crate::files_ui::FilesUiState::default(),
            editor: EditorUiState::default(),
            web: WebUiState::default(),
            terminal: TerminalUiState::default(),
            actions: Vec::new(),
            rev_state: None,
            win_scrolls: [None; APP_COUNT],
            files_preview_scroll: None,
            files_list_scroll: None,
            auto_scroll_requested: false,
            pin_to_bottom: true,
            rev_counter: 0,
        }))
    }

    pub fn notify(&mut self) {
        self.rev_counter = self.rev_counter.wrapping_add(1);
        if let Some(state) = self.rev_state {
            state.set(self.rev_counter);
        }
    }

    pub fn active_scroll(&self) -> Option<ScrollState> {
        let id = self.desktop.focused().unwrap_or(AppId::Chat);
        self.win_scrolls[id.index()]
    }

    pub fn request_scroll_to_bottom(&mut self, force: bool) {
        if force {
            self.pin_to_bottom = true;
            self.auto_scroll_requested = true;
        } else if self.pin_to_bottom {
            self.auto_scroll_requested = true;
        }
    }

    pub fn scroll_app_by(&mut self, id: AppId, delta: f32) -> bool {
        if id == AppId::Files {
            return match (
                self.files.reading,
                self.files_preview_scroll,
                self.files_list_scroll,
            ) {
                (true, Some(text), _) => ui_scroll_moved(text.dispatch_raw_delta(delta)),
                (false, _, Some(list)) => ui_scroll_moved(list.dispatch_scroll_delta(-delta)),
                _ => false,
            };
        }
        if let Some(st) = self.win_scrolls[id.index()] {
            let moved = ui_scroll_moved(st.dispatch_raw_delta(delta));
            if id == AppId::Chat {
                let val = st.value_non_reactive();
                let max = st.max_value();
                self.pin_to_bottom = ui_chat_pinned_to_bottom(val, max);
            }
            return moved;
        }
        false
    }

    pub fn scroll_by(&mut self, delta: f32) -> bool {
        let id = self.desktop.focused().unwrap_or(AppId::Chat);
        self.scroll_app_by(id, delta)
    }

    pub fn scroll_to_end(&mut self) -> bool {
        if let Some(st) = self.win_scrolls[AppId::Chat.index()] {
            let max = st.max_value();
            let cur = st.value_non_reactive();
            self.pin_to_bottom = true;
            if ui_scroll_needs_advance(cur, max) {
                st.scroll_to(max);
                return true;
            }
        }
        false
    }

    pub fn scroll_app_to_end(&mut self, id: AppId) {
        if id == AppId::Files {
            self.scroll_app_by(id, 1.0e6);
            return;
        }
        if let Some(st) = self.win_scrolls[id.index()] {
            let max = st.max_value();
            st.scroll_to(max);
        }
    }

    pub fn scroll_app_to_top(&mut self, id: AppId) {
        if id == AppId::Files {
            if let Some(list) = self.files_list_scroll {
                list.scroll_to_item(0, 0.0);
            }
            if let Some(text) = self.files_preview_scroll {
                text.scroll_to(0.0);
            }
            return;
        }
        if let Some(st) = self.win_scrolls[id.index()] {
            st.scroll_to(0.0);
        }
    }

    pub fn scroll_to_top(&mut self) -> bool {
        if self.desktop.is_focused(AppId::Files) {
            self.scroll_app_to_top(AppId::Files);
            return true;
        }
        if let Some(st) = self.active_scroll() {
            let cur = st.value_non_reactive();
            if cur > 0.5 {
                st.scroll_to(0.0);
                return true;
            }
        }
        false
    }
}

#[derive(Clone)]
pub struct UiHandle(pub Rc<RefCell<UiShared>>);

impl PartialEq for UiHandle {
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}
