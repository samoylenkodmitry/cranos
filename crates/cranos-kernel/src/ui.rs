//! Root of the desktop: state, actions, the windows of the built-in apps and the launcher.
//!
//! `shell_ui` has the menu bar, the menus, the Control Center, the notifications and the dock.

use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranos_runtime::kernel_60hz_pass4_ui_clone_hotpath::{CachedRcSlice, CachedStrRc};
use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::{
    ui_chat_pinned_to_bottom, ui_cranvr_subtitle, ui_discovered_label_capacity, ui_scroll_moved,
    ui_scroll_needs_advance,
};
use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::{
    CachedRcSnapshot, CachedString, UiFingerprint, UiFingerprintHasher, str_char_count_fast,
};
use cranos_runtime::session_end::Goal;
use cranos_runtime::ui_apps_drvhost_hotpath::{
    write_discovered_label_into, write_kiwix_subtitle_into, write_suffixed_str_into,
};
use cranpose::{key, prelude::*};
use cranpose_foundation::PointerButton;

use crate::desktop::{
    ALL_APPS, APP_COUNT, AppId, DOCK_AREA_H, DesktopState, EditorUiState, InputTarget,
    KiwixUiState, LayoutMode, TOP_BAR_H, TerminalUiState, WebUiState, WinRect,
};

use cranos_runtime::text_edit::{History, TextEdit};

use crate::app_views::{
    ChatState, ChatView, EditorView, KiwixView, ModelsState, ModelsView, TerminalView, WebView,
};
use crate::desktop_apps::WindowFrame;
use crate::ext4::DiscoveredModel;
use crate::llm_session::{PerfMetrics, SessionPhase};
use crate::shell_ui;
use crate::zim::ZimArchiveInfo;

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

#[derive(Clone, Debug)]
pub enum UiAction {
    /// The person takes back the right of a program to change an open file.
    StopFileChanges {
        guest: cranos_runtime::surface::Binding,
        grant: u64,
    },
    SendPrompt(String),
    StopGeneration,
    ToggleThinking,
    ToggleTools,
    CycleLoopCd,
    CyclePowerProfile,
    SetPowerProfile(&'static str),
    ToggleRing0,
    RunRamScript(String),
    RunBenchmark,
    ClearChat,
    OpenModelChooser,
    CloseModelChooser,
    RescanModels,
    LoadModel(usize),
    UnloadModel,
    #[cfg(feature = "desktop-demo")]
    OpenDemo {
        tab: Option<String>,
        gpu: bool,
    },
    ToggleTriage,
    RefreshTriage,
    CheckMemory,
    RefreshStorage,
    StartStorageService,
    StopStorageService,
    AllowWritesWithFaultedDisk,
    RefreshDisplays,
    ApplyDisplayMode {
        name: String,
        enabled: bool,
        width: u32,
        height: u32,
        millihz: u32,
        layout: cranos_runtime::system_config::DisplayLayout,
    },
    OpenAppInstaller,
    InstallerSearch,
    InstallerSelect(String, crate::app_installer::PackageSource),
    InstallerToggleOption(&'static str),
    InstallerSetTargetContainer(Option<String>),
    /// See [`crate::app_installer::install_selected`].
    InstallerInstall {
        confirmed: bool,
    },
    InstallerCancel(u64),
    InstallerRescan,
    RefreshVrMenu,
    VrMenuRequest(cranvr_common::menu::Request),
    UpdateConfig(crate::system_config::ConfigChange),
    OpenContainerEditor(Option<usize>),
    StartAddContainer {
        image: String,
        program: String,
        has_venus: bool,
        has_audio: bool,
        has_vfs_ro: bool,
    },
    SaveContainerDraft,
    RemoveContainer(usize),
    CancelContainerEditor,
    DiagnoseTriageWithLlm,
    NetworkDhcpRefresh,
    WifiScan,
    WifiConnect,
    WifiConnectSaved(String),
    WifiDisconnect,
    WifiForget(String),
    WinOpen(AppId),
    /// Opens the choice of a setting by its tag, above the open window of the settings.
    OpenSetting(&'static str),
    WinDockClick(AppId),
    /// Shows the page with all containers. A click in the dock hides it when it is in front.
    ShowContainers {
        dock: bool,
    },
    WinClose(AppId),
    StartGuest(Option<usize>, bool),
    OpenOrResumeContainer(usize),
    CloseGuest(u64),
    /// Shows a guest in the common window. A dock click on the guest in front hides the window.
    /// `launch`: the program in a shared guest. `dock`: a second click hides the window.
    ShowGuest {
        binding: cranos_runtime::surface::Binding,
        launch: Option<u32>,
        dock: bool,
    },
    /// See [`crate::session_end::quit`].
    QuitGuest(u64),
    /// Ends a closed program that keeps the graphics card. The text is the key of its memory.
    EndKeptCard(String),
    /// Quits the program of this window. See [`crate::live_window::quit_programs`].
    QuitProgram(cranos_runtime::focus_contract::HostWindowId),
    /// See [`crate::live_window::close_v2_window`].
    CloseV2Window(cranos_runtime::focus_contract::HostWindowId),
    /// Quits a guest and starts this entry of the catalog fresh.
    RelaunchGuest(u64, usize),
    SelectGuest(u64, u64),
    WinMinimize(AppId),
    WinMaximize(AppId),
    WinMinimizeAll,
    /// Moves a guest window into the dock.
    MinimizeV2Window(cranos_runtime::focus_contract::HostWindowId),
    /// Fills the work area with a guest window, or gives it its size back.
    ZoomV2Window(cranos_runtime::focus_contract::HostWindowId),
    SwitchWorkspace(u8),
    ToggleLayout,
    OpenApplication(u64),
    FocusV2Window(cranos_runtime::focus_contract::HostWindowId),
    KiwixSearch,
    KiwixRescan,
    KiwixHistoryBack,
    KiwixOpen {
        archive: String,
        path: String,
        offset: usize,
    },
    FilesNavigate(String),
    FilesToggleHidden,
    /// Selects a row and shows its preview.
    FilesSelect(String),
    /// Goes back or forward in the history of folders.
    FilesStep(crate::files_ui::Step),
    FilesOpen(String),
    FilesOpenWith {
        path: String,
        target: cranos_runtime::intent::IntentTarget,
    },
    /// Opens the address of a question. `allow` stops the questions for this session.
    OpenLink {
        question: crate::links::Question,
        allow: bool,
    },
    /// The answer to the question about saved memory without a key.
    OldMemory {
        question: cranos_runtime::old_memory::Question,
        answer: cranos_runtime::old_memory::Answer,
    },
    FilesSetDefault {
        media: cranos_runtime::intent::MediaType,
        verb: cranos_runtime::intent::IntentVerb,
        target: cranos_runtime::intent::IntentTarget,
    },
    FilesClearDefault {
        media: cranos_runtime::intent::MediaType,
        verb: cranos_runtime::intent::IntentVerb,
    },
    FilesBuildIndex(String),
    FilesQuery,
    EditorNew,
    EditorOpen(String),
    EditorSave,
    EditorRun,
    EditorAskAi(bool), // true = fix error, false = code review
    OpenSnippetInEditor {
        name: String,
        code: String,
        is_asm: bool,
    },
    RunCodeSnippet {
        code: String,
        is_asm: bool,
    },
    WebGo,
    WebFetch(String),
    TerminalExec(String),
    TerminalOverflow,
    AskAiAbout {
        title: String,
        excerpt: String,
    },
    /// The container and the clipboard entry on the screen at the click.
    ApproveClipboard(cranos_runtime::surface::Binding, u64),
    ToggleContainerClipboardPolicy(cranos_runtime::surface::Binding),
    SelectClipboardEntry(u64),
    DeleteClipboardEntry(u64),
    ClearClipboard,
    SetAudioConfig(cranos_runtime::audio::AudioConfig),
    PlayAudioTestChime,
    LaunchAppRecord(String),
    /// Reads the installed programs again. `true` also shows the number of them.
    RefreshApps(bool),
    CancelWindowsLaunch(cranos_runtime::win_lifecycle::RunId),
    DismissWindowsTempDiskWarning(cranos_runtime::win_lifecycle::TempDiskOverlayId),
    SetWinRecoveryDesktop(bool),
    WarmBaseContainer(String),
    TriggerScreenshot,
    HotkeyStartRecord(String),
    HotkeyCancelRecord,
    HotkeyToggleGuest(String),
    HotkeyAddApp(String),
    /// Enters ACPI S3 deep sleep when supported and unblocked, or shows a refusal notice.
    Sleep,
    /// Asks the person before the end of the session.
    AskEnd(Goal),
    EndSession(Goal),
    /// Keeps the programs of this panel. See [`crate::session_end::panels`].
    CancelEnd(u64),
    /// Brings the next program of this panel to the front that waits for the person.
    ShowWaiting(u64),
    /// Goes on without the programs and the disks on this panel.
    EndAnyway(u64),
    /// Closes the panel of a program that ended. See [`crate::ended_programs::panels`].
    CloseEnded(u64),
    /// Starts the program of this panel.
    OpenAgain(u64),
    /// Ends a closed program that waits in the memory. The text is the name of its memory.
    QuitClosed(String),
    LockScreen,
    /// Opens the screen that sets, changes or removes the password.
    Password(crate::lock_screen::Task),
}

impl UiAction {
    /// Opens a built-in app. The app of the guests is the page with all containers.
    pub fn open(id: AppId) -> Self {
        if id == AppId::Guest {
            Self::ShowContainers { dock: false }
        } else {
            Self::WinOpen(id)
        }
    }

    /// A click on the icon of a built-in app in the dock.
    pub fn dock_click(id: AppId) -> Self {
        if id == AppId::Guest {
            Self::ShowContainers { dock: true }
        } else {
            Self::WinDockClick(id)
        }
    }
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

/// Editable draft for configuring an existing or newly discovered Linux container entry.
#[derive(Clone, Debug)]
pub struct ContainerEditorDraft {
    pub index: Option<usize>,
    pub image: String,
    pub program: String,
    pub label: String,
    pub memory_mib: usize,
    pub vcpus: usize,
    pub render: Option<cranos_runtime::render::Backend>,
    pub web: bool,
    pub audio: bool,
    pub vfs_ro: bool,
    pub allow_grants: bool,
    pub clipboard_policy: cranos_runtime::clipboard::ClipboardPolicy,
    pub mounts: Vec<cranos_runtime::vfs_bridge::ContainerMount>,
    pub share_group: Option<String>,
    pub nvenc: bool,
    pub vrbus: bool,
    pub openvr: Option<cranos_runtime::linux_app::OpenVrRuntime>,
    pub home: Option<cranos_runtime::block_volume::Id>,
    pub home_dir: Option<String>,
    pub extra: Option<cranos_runtime::guest_net::Ports>,
    pub vr_grant: Option<cranos_runtime::guest_net::VrPeerGrant>,
    pub keep_memory: bool,
}

impl ContainerEditorDraft {
    pub fn from_entry(index: usize, entry: &cranos_runtime::linux_app::Entry) -> Self {
        Self {
            index: Some(index),
            image: String::from(entry.image()),
            program: String::from(entry.program()),
            label: entry.label.clone(),
            memory_mib: entry.memory_mib,
            vcpus: entry.vcpus,
            render: entry.render,
            web: entry.web,
            audio: entry.audio,
            vfs_ro: entry.vfs_ro,
            allow_grants: entry.allow_grants,
            clipboard_policy: entry.clipboard_policy,
            mounts: entry.mounts.clone(),
            share_group: entry.share_group.clone(),
            nvenc: entry.nvenc,
            vrbus: entry.vrbus,
            openvr: entry.openvr,
            home: entry.home,
            home_dir: entry.home_dir.clone(),
            extra: entry.extra,
            vr_grant: entry.vr_grant,
            keep_memory: entry.keep_memory,
        }
    }

    pub fn new_discovered(
        image: String,
        program: String,
        has_venus: bool,
        has_audio: bool,
        has_vfs_ro: bool,
    ) -> Self {
        let mut label =
            String::with_capacity(ui_discovered_label_capacity(program.len(), image.len()));
        write_discovered_label_into(&mut label, &program, &image);
        let home_dir = cranos_runtime::home_volume::plan_ui_home_volumes(
            &crate::system_config::home_volume_candidates(),
        )
        .default_ext4_home_dir(&program);
        Self {
            index: None,
            image,
            program,
            label,
            memory_mib: 0,
            vcpus: 0,
            render: if has_venus {
                Some(cranos_runtime::render::Backend::Venus)
            } else {
                None
            },
            web: true,
            audio: has_audio,
            vfs_ro: has_vfs_ro,
            allow_grants: true,
            clipboard_policy: cranos_runtime::clipboard::ClipboardPolicy::Manual,
            mounts: Vec::new(),
            share_group: None,
            nvenc: false,
            vrbus: false,
            openvr: None,
            home: None,
            home_dir,
            extra: None,
            vr_grant: None,
            keep_memory: true,
        }
    }

    #[expect(clippy::wrong_self_convention)]
    pub fn into_entry(&self) -> Result<cranos_runtime::linux_app::Entry, &'static str> {
        cranos_runtime::linux_app::Entry::new(
            self.image.clone(),
            self.program.clone(),
            self.label.clone(),
            self.web,
            self.audio,
            self.vfs_ro,
            self.home,
            self.render,
            self.nvenc,
            self.vrbus,
            self.openvr,
            self.extra,
            self.vr_grant,
            self.memory_mib,
            self.vcpus,
        )?
        .with_policy(
            self.allow_grants,
            self.mounts.clone(),
            self.share_group.clone(),
        )?
        .with_clipboard_policy(self.clipboard_policy)
        .with_keep_memory(self.keep_memory)
        .with_home_dir(self.home_dir.clone())
    }
}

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

fn empty_audio_snapshot() -> crate::audio::AudioUiSnapshot {
    crate::audio::AudioUiSnapshot {
        cfg: cranos_runtime::audio::AudioConfig::default_const(),
        hda_ready: false,
        hda_summary: String::new(),
        headset_connected: false,
        speakers_active: false,
        headset_active: false,
        out_peak_pct: 0,
        mic_peak_pct: 0,
        mic_packets: 0,
        mic_buffered_bytes: 0,
        underruns: 0,
        causes: cranos_runtime::audio::gaps::Causes::default(),
        dropped_frames: 0,
        start_ahead: None,
        output: "none",
        output_restarts: 0,
        active_streams: Vec::new(),
    }
}

fn empty_wifi_info() -> crate::wifi::WifiInterfaceInfo {
    crate::wifi::WifiInterfaceInfo {
        available: false,
        airgap_blocked: false,
        state: "idle",
        data_port_open: false,
        mac: [0; 6],
        fw_version: String::new(),
        ssid: None,
        bssid: None,
        channel: 0,
        freq_mhz: 0,
        rssi_dbm: 0,
        security: None,
        retry_attempts: 0,
        last_error: None,
        tx_packets: 0,
        rx_packets: 0,
        tx_errors: 0,
        rx_ccmp_errors: 0,
        rx_replays: 0,
        rx_duplicates: 0,
        rx_replays_ooo: 0,
        link_mode: "",
        channel_width_mhz: 0,
        link_speed_mbps: 0,
    }
}

struct UiFrameSnapshotCache {
    chat: Option<(UiFingerprint, Option<TextEdit>, Rc<ChatState>)>,
    chat_messages: CachedRcSlice<ChatMessage>,
    chat_draft: CachedStrRc,
    kiwix: CachedRcSnapshot<KiwixUiState>,
    web: CachedRcSnapshot<WebUiState>,
    terminal: CachedRcSnapshot<TerminalUiState>,
    editor: CachedRcSnapshot<EditorUiState>,
    models: CachedRcSnapshot<ModelsState>,
    discovered_models: CachedRcSlice<DiscoveredModel>,
    ai_scripts: CachedRcSlice<String>,
    gpu_status: CachedStrRc,
    power_label: CachedStrRc,
    installer_query: CachedStrRc,
    hotkey_recording_id: CachedStrRc,
    cfg: CachedRcSnapshot<cranos_runtime::system_config::SystemConfig>,
    storage: CachedRcSnapshot<crate::system_config::StorageSnapshot>,
    container_editor: CachedRcSnapshot<ContainerEditorDraft>,
    triage_report: CachedRcSnapshot<str>,
    sys: CachedRcSnapshot<SystemSummary>,
    empty_cfg: Rc<cranos_runtime::system_config::SystemConfig>,
    empty_installer: Rc<crate::app_installer::InstallerSnapshot>,
    empty_storage: Rc<crate::system_config::StorageSnapshot>,
    empty_sys: Rc<SystemSummary>,
    empty_str: Rc<str>,
    kiwix_subtitle: CachedString,
    editor_subtitle: CachedString,
}

impl UiFrameSnapshotCache {
    fn new() -> Self {
        Self {
            chat: None,
            chat_messages: CachedRcSlice::new(),
            chat_draft: CachedStrRc::new(),
            kiwix: CachedRcSnapshot::new(),
            web: CachedRcSnapshot::new(),
            terminal: CachedRcSnapshot::new(),
            editor: CachedRcSnapshot::new(),
            models: CachedRcSnapshot::new(),
            discovered_models: CachedRcSlice::new(),
            ai_scripts: CachedRcSlice::new(),
            gpu_status: CachedStrRc::new(),
            power_label: CachedStrRc::new(),
            installer_query: CachedStrRc::new(),
            hotkey_recording_id: CachedStrRc::new(),
            cfg: CachedRcSnapshot::new(),
            storage: CachedRcSnapshot::new(),
            container_editor: CachedRcSnapshot::new(),
            triage_report: CachedRcSnapshot::new(),
            sys: CachedRcSnapshot::new(),
            empty_cfg: Rc::new(cranos_runtime::system_config::SystemConfig::default()),
            empty_installer: Rc::new(crate::app_installer::empty_snapshot()),
            empty_storage: Rc::new(crate::system_config::StorageSnapshot::default()),
            empty_sys: Rc::new(SystemSummary::default()),
            empty_str: Rc::from(""),
            kiwix_subtitle: CachedString::with_capacity(32),
            editor_subtitle: CachedString::with_capacity(48),
        }
    }
}

fn hash_sys_summary(h: &mut UiFingerprintHasher, sys: &SystemSummary) {
    h.write_str(&sys.cpu_brand);
    h.write_usize(sys.logical_cores);
    h.write_usize(sys.physical_cores);
    h.write_usize(sys.ram_mib);
    h.write_usize(sys.arena_mib);
    h.write_str(&sys.simd_label);
    h.write_bool(sys.huge_pages_1g);
    h.write_u64(sys.barrier_ns);
    h.write_str(&sys.gop_res);
    h.write_str(&sys.input_summary);
    h.write_str(&sys.storage_summary);
    h.write_str(&sys.audio_summary);
    h.write_str(&sys.net_summary);
    match &sys.link {
        Some(link) => {
            h.write_u64(1);
            h.write_bool(link.wireless);
            h.write_bool(link.up);
            match link.address {
                Some(ip) => {
                    h.write_u64(1);
                    h.write_bytes(&ip);
                }
                None => h.write_u64(0),
            }
        }
        None => h.write_u64(0),
    }
    h.write_str(&sys.model_name);
    h.write_str(&sys.model_detail);
    h.write_bool(sys.has_model);
    h.write_bool(sys.is_looped);
    h.write_bool(sys.has_routecrack);
    h.write_bool(sys.has_tools);
    h.write_u64(sys.boot_ms);
}

fn fp_sys(sys: &SystemSummary) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    hash_sys_summary(&mut h, sys);
    h.finish()
}

fn fp_str(s: &str) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_str(s);
    h.finish()
}

fn fp_str_slice(items: &[String]) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_usize(items.len());
    for item in items {
        h.write_str(item);
    }
    h.finish()
}

fn fp_discovered_models(models: &[DiscoveredModel]) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_usize(models.len());
    for m in models {
        h.write_usize(m.vol_idx);
        h.write_u64(u64::from(m.inode));
        h.write_str(&m.path);
        h.write_str(&m.filename);
        h.write_u64(m.size_bytes);
        h.write_str(&m.arch);
        h.write_str(&m.title);
    }
    h.finish()
}

fn fp_chat_messages(messages: &[ChatMessage]) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_usize(messages.len());
    for m in messages {
        h.write_bool(m.is_user);
        h.write_str(&m.text);
        h.write_str(&m.meta);
    }
    h.finish()
}

fn fp_chat(s: &UiShared, messages_fp: UiFingerprint) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_u64(messages_fp.0);
    h.write_u64(messages_fp.1);
    h.write_usize(s.ai_scripts.len());
    for p in &s.ai_scripts {
        h.write_str(p);
    }
    h.write_str(&s.draft);
    match s.phase {
        SessionPhase::Idle => h.write_u64(0),
        SessionPhase::Prefilling {
            done,
            total,
            kv_base,
            is_tool,
        } => {
            h.write_u64(1);
            h.write_usize(done);
            h.write_usize(total);
            h.write_usize(kv_base);
            h.write_bool(is_tool);
        }
        SessionPhase::Generating => h.write_u64(2),
    }
    h.write_bool(s.thinking);
    h.write_bool(s.tools_enabled);
    h.write_str(s.loopcd_label);
    hash_sys_summary(&mut h, &s.sys);
    h.finish()
}

fn fp_kiwix(kw: &KiwixUiState) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_usize(kw.catalog.len());
    for z in &kw.catalog {
        h.write_str(&z.filename);
        h.write_u64(z.size_bytes);
    }
    h.write_str(&kw.selected_archive);
    h.write_str(&kw.mode);
    h.write_str(&kw.query);
    h.write_str(&kw.status);
    h.write_usize(kw.hits.len());
    for hit in &kw.hits {
        h.write_str(&hit.archive);
        h.write_str(&hit.path);
        h.write_str(&hit.title);
        h.write_str(hit.source);
    }
    h.write_str(&kw.article_title);
    h.write_str(&kw.article_archive);
    h.write_str(&kw.article_path);
    h.write_str(&kw.article_text);
    h.write_usize(kw.article_offset);
    h.write_usize(kw.article_total);
    h.write_usize(kw.history.len());
    h.finish()
}

fn fp_web(wb: &WebUiState) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_str(&wb.engine);
    h.write_str(&wb.query);
    h.write_str(&wb.status);
    h.write_str(&wb.page_url);
    h.write_str(&wb.page_text);
    match &wb.failure {
        Some(f) => {
            h.write_u64(1);
            h.write_str(f.text);
            h.write_bool(f.offline);
            h.write_str(&f.cause);
        }
        None => h.write_u64(0),
    }
    h.write_usize(wb.results.len());
    for r in &wb.results {
        h.write_str(&r.title);
        h.write_str(&r.url);
        h.write_str(&r.snippet);
        h.write_str(r.source);
    }
    h.finish()
}

fn fp_terminal(tm: &TerminalUiState) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_str(&tm.input);
    h.write_bool(tm.input_overflow);
    h.write_usize(tm.lines.len());
    for line in &tm.lines {
        h.write_u64(u64::from(line.kind));
        h.write_str(&line.text);
    }
    h.finish()
}

fn fp_editor(ed: &EditorUiState) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_str(&ed.filename);
    h.write_str(&ed.source);
    h.write_bool(ed.is_asm);
    h.write_bool(ed.dirty);
    h.write_str(&ed.output);
    h.write_bool(ed.output_ok);
    h.write_str(&ed.last_error);
    h.write_str(&ed.status);
    h.write_usize(ed.ram_files.len());
    for (p, n) in &ed.ram_files {
        h.write_str(p);
        h.write_usize(*n);
    }
    h.finish()
}

fn fp_models(s: &UiShared) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_usize(s.discovered_models.len());
    for m in &s.discovered_models {
        h.write_usize(m.vol_idx);
        h.write_u64(u64::from(m.inode));
        h.write_str(&m.path);
        h.write_str(&m.filename);
        h.write_u64(m.size_bytes);
        h.write_str(&m.arch);
        h.write_str(&m.title);
    }
    h.write_opt_usize(s.active_model_idx);
    h.write_bool(s.gpu_ready);
    h.write_str(&s.gpu_status);
    match &s.loading_progress {
        Some(lp) => {
            h.write_u64(1);
            h.write_str(&lp.title);
            h.write_str(&lp.path);
            h.write_u64(lp.done_bytes);
            h.write_u64(lp.total_bytes);
            h.write_u64(lp.mb_per_sec);
            h.write_str(&lp.stage);
        }
        None => h.write_u64(0),
    }
    h.write_opt_str(s.load_error.as_deref());
    h.write_bool(s.models_scanned);
    h.finish()
}

fn fp_storage(st: &crate::system_config::StorageSnapshot) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_usize(st.disks.len());
    for d in &st.disks {
        h.write_usize(d.disk_idx);
        h.write_str(&d.model);
        h.write_u64(u64::from(d.nsid));
        h.write_usize(d.sector_size);
        h.write_u64(d.size_mib);
        h.write_bytes(&[d.pci_loc.0, d.pci_loc.1, d.pci_loc.2]);
    }
    h.write_usize(st.volumes.len());
    for v in &st.volumes {
        h.write_str(&v.id_hex);
        h.write_str(v.kind);
        h.write_usize(v.disk_idx);
        h.write_opt_usize(v.gpt_part);
        h.write_opt_str(v.file_path.as_deref());
        h.write_str(&v.location);
        h.write_str(&v.short_name);
        h.write_u64(v.size_mib);
        h.write_bool(v.duplicate);
        h.write_usize(v.bound_apps.len());
        for app in &v.bound_apps {
            h.write_str(app);
        }
    }
    h.write_usize(st.discovered_images.len());
    for img in &st.discovered_images {
        h.write_str(&img.image);
        h.write_str(&img.path);
        h.write_u64(img.size_mib);
        h.write_bool(img.has_home);
        h.write_bool(img.has_audio);
        h.write_bool(img.has_vfs_ro);
        h.write_bool(img.has_venus_core);
        h.write_bool(img.has_vr_audio);
        h.write_usize(img.programs.len());
        for p in &img.programs {
            h.write_str(p);
        }
    }
    h.write_usize(st.writable_volumes.len());
    for w in &st.writable_volumes {
        h.write_str(&w.mount);
        h.write_str(&w.label);
        h.write_usize(w.disk_idx);
        h.write_usize(w.part_num);
        h.write_u64(w.free_bytes);
        h.write_u64(w.total_bytes);
        h.write_bool(w.is_esp);
    }
    h.write_opt_u64(st.esp_free_mib);
    h.write_opt_u64(st.esp_total_mib);
    h.write_opt_str(st.captures_root.as_deref());
    h.write_usize(st.shares.len());
    for sh in &st.shares {
        h.write_str(&sh.host_path);
        h.write_str(&sh.alias);
        h.write_u64(sh.mode as u64);
    }
    h.finish()
}

fn fp_container_editor(d: &ContainerEditorDraft) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_opt_usize(d.index);
    h.write_str(&d.image);
    h.write_str(&d.program);
    h.write_str(&d.label);
    h.write_usize(d.memory_mib);
    h.write_usize(d.vcpus);
    h.write_opt_u64(d.render.map(|r| r as u64));
    h.write_bool(d.web);
    h.write_bool(d.audio);
    h.write_bool(d.vfs_ro);
    h.write_bool(d.allow_grants);
    h.write_u64(d.clipboard_policy as u64);
    h.write_usize(d.mounts.len());
    for m in &d.mounts {
        h.write_str(&m.host_path);
        h.write_str(&m.alias);
        h.write_u64(m.mode as u64);
    }
    h.write_opt_str(d.share_group.as_deref());
    h.write_bool(d.nvenc);
    h.write_bool(d.vrbus);
    h.write_opt_u64(d.openvr.map(|r| r as u64));
    match d.home {
        Some(id) => {
            h.write_u64(1);
            let hex = id.to_hex_buf();
            h.write_bytes(&hex);
        }
        None => h.write_u64(0),
    }
    h.write_opt_str(d.home_dir.as_deref());
    h.write_bool(d.extra.is_some());
    h.write_bool(d.vr_grant.is_some());
    h.write_bool(d.keep_memory);
    h.finish()
}

fn build_system_view_props(
    sh_b: &UiShared,
    active_input: InputTarget,
    cursor: TextEdit,
    cache: &mut UiFrameSnapshotCache,
) -> crate::system_ui::SystemViewProps {
    use crate::system_ui::SystemTab;
    let tab = sh_b.system_tab;
    let needs_cfg = matches!(
        tab,
        SystemTab::General
            | SystemTab::Appearance
            | SystemTab::Apps
            | SystemTab::Storage
            | SystemTab::Keyboard
            | SystemTab::Shortcuts
            | SystemTab::Displays
    );
    let needs_storage = tab == SystemTab::Storage;
    let needs_installer = tab == SystemTab::Installer;
    let needs_triage = tab == SystemTab::Triage;
    let needs_network = tab == SystemTab::Network;
    let needs_audio = tab == SystemTab::Audio;
    let needs_displays = tab == SystemTab::Displays;
    let needs_sys = matches!(tab, SystemTab::General | SystemTab::Triage);
    let needs_hotkeys = matches!(tab, SystemTab::Keyboard | SystemTab::Shortcuts);
    crate::system_ui::SystemViewProps {
        tab,
        cfg: if needs_cfg {
            let mut h = UiFingerprintHasher::new();
            h.write_u64(crate::system_config::revision());
            cache
                .cfg
                .get_or_build(h.finish(), crate::system_config::snapshot)
        } else {
            Rc::clone(&cache.empty_cfg)
        },
        storage: if needs_storage {
            cache
                .storage
                .get_or_build(fp_storage(&sh_b.storage_snapshot), || {
                    sh_b.storage_snapshot.clone()
                })
        } else {
            Rc::clone(&cache.empty_storage)
        },
        container_editor: if needs_storage {
            sh_b.container_editor.as_ref().map(|d| {
                cache
                    .container_editor
                    .get_or_build(fp_container_editor(d), || d.clone())
            })
        } else {
            None
        },
        installer_query: if needs_installer {
            cache.installer_query.get_or_update(&sh_b.installer_query)
        } else {
            Rc::clone(&cache.empty_str)
        },
        installer: if needs_installer {
            Rc::new(crate::app_installer::snapshot())
        } else {
            Rc::clone(&cache.empty_installer)
        },
        report: if needs_triage {
            cache
                .triage_report
                .get_or_build_rc(fp_str(&sh_b.triage_report), || {
                    Rc::from(sh_b.triage_report.as_str())
                })
        } else {
            Rc::clone(&cache.empty_str)
        },
        memory: if needs_triage {
            crate::memory_check::report()
        } else {
            cranos_runtime::memory_check::Report::default()
        },
        has_model: sh_b.sys.has_model,
        sys: if needs_sys {
            cache
                .sys
                .get_or_build(fp_sys(&sh_b.sys), || sh_b.sys.clone())
        } else {
            Rc::clone(&cache.empty_sys)
        },
        power_label: if tab == SystemTab::General {
            cache.power_label.get_or_update(&sh_b.power_label)
        } else {
            Rc::clone(&cache.empty_str)
        },
        ring0_unlocked: sh_b.ring0_unlocked,
        vr_connected: needs_displays && crate::vr_runtime::is_connected(),
        display_outputs: if needs_displays {
            sh_b.display_outputs.as_ref().map(Rc::clone)
        } else {
            None
        },
        virtual_displays: Rc::clone(&sh_b.virtual_displays),
        interfaces: if needs_network {
            crate::net::interface_summaries()
        } else {
            Vec::new()
        },
        wifi_info: if needs_network {
            crate::wifi::status_info()
        } else {
            empty_wifi_info()
        },
        wifi_scans: if needs_network {
            crate::wifi::scan_results()
        } else {
            Vec::new()
        },
        wifi_saved: if needs_network {
            crate::wifi::saved_profiles()
        } else {
            Vec::new()
        },
        wifi_ui: if needs_network {
            sh_b.wifi.redacted_snapshot()
        } else {
            WifiUiSnapshot::default()
        },
        audio: if needs_audio {
            crate::audio::snapshot()
        } else {
            empty_audio_snapshot()
        },
        input: (active_input, cursor),
        hotkey_recording_id: if needs_hotkeys {
            cache
                .hotkey_recording_id
                .get_or_update_opt(sh_b.hotkey_recording_id.as_deref())
        } else {
            None
        },
    }
}

#[composable]
pub fn CranosApp(handle: UiHandle) {
    let shared = handle.0;
    cranos_shell::theme::FollowLook();
    let rev = rememberMutableStateOf(|| 0u64);
    let rects_scratch =
        remember(|| Rc::new(RefCell::new(Vec::with_capacity(APP_COUNT)))).with(|r| Rc::clone(r));
    let snap_cache =
        remember(|| Rc::new(RefCell::new(UiFrameSnapshotCache::new()))).with(|c| Rc::clone(c));
    // Unconditional fixed slot order for per-window ScrollStates
    let sc0 = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let sc1 = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let sc2 = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let sc3 = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let sc4 = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let sc5 = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let sc6 = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let sc7 = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let sc8 = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let sc9 = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let sc10 = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let sc_fs_prev = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let win_scrolls: [ScrollState; APP_COUNT] =
        [sc0, sc1, sc2, sc3, sc4, sc5, sc6, sc7, sc8, sc9, sc10];

    {
        let mut s = shared.borrow_mut();
        if s.rev_state.is_none() {
            s.rev_state = Some(rev);
        }
        for i in 0..APP_COUNT {
            if s.win_scrolls[i].is_none() {
                s.win_scrolls[i] = Some(win_scrolls[i]);
            }
        }
        if s.files_preview_scroll.is_none() {
            s.files_preview_scroll = Some(sc_fs_prev);
        }
    }
    let _ = rev.get();
    crate::gpu_compositor::count_ui_composition();
    cranpose::remember(|| {
        crate::clipboard::install_cranpose_clipboard();
    });
    let handle = UiHandle(Rc::clone(&shared));

    // Snapshot only the workspace dimensions in the outer frame; per-window state is read
    // lazily inside the visible-window loop so closed built-in apps incur zero per-frame clones.
    let (ws_w, screen_h) = {
        let s = shared.borrow();
        (
            s.desktop.workspace_w(),
            s.desktop.workspace_h() + TOP_BAR_H + DOCK_AREA_H,
        )
    };

    Box(
        Modifier::empty().fill_max_size(),
        BoxSpec::default(),
        move || {
            shell_ui::Wallpaper(ws_w, screen_h);
            let shared = Rc::clone(&shared);
            let bar = handle.clone();
            let rects_col = Rc::clone(&rects_scratch);
            let snap_col = Rc::clone(&snap_cache);
            Column(
                Modifier::empty().fill_max_size(),
                ColumnSpec::default(),
                move || {
                    shell_ui::MenuBar(rev.get(), bar.clone());

                    // Workspace: windows and the launcher
                    let s_ws = Rc::clone(&shared);
                    let s_bg = Rc::clone(&s_ws);
                    let rects_ws = Rc::clone(&rects_col);
                    let snap_ws = Rc::clone(&snap_col);
                    Box(
                        Modifier::empty()
                            .fill_max_width()
                            .weight(1.0)
                            .clip_to_bounds()
                            .pointer_input((), move |scope| {
                                let s_bg = Rc::clone(&s_bg);
                                async move {
                                    scope
                                        .await_pointer_event_scope(|await_scope| async move {
                                            loop {
                                                let ev = await_scope.await_pointer_event().await;
                                                if ev.kind
                                                    == PointerEventKind::ButtonDown(
                                                        PointerButton::Secondary,
                                                    )
                                                {
                                                    let mut st = s_bg.borrow_mut();
                                                    st.desktop.open_context_menu(
                                                        ev.global_position.x,
                                                        ev.global_position.y,
                                                    );
                                                    st.notify();
                                                }
                                            }
                                        })
                                        .await;
                                }
                            }),
                        BoxSpec::default(),
                        move || {
                            // Snapshot lightweight desktop layout metadata once; heavy per-app
                            // payloads are borrowed only for windows that are actually visible.
                            let mut rects = [(
                                AppId::Chat,
                                WinRect {
                                    x: 0.0,
                                    y: 0.0,
                                    w: 0.0,
                                    h: 0.0,
                                },
                            ); APP_COUNT];
                            let (
                                rect_count,
                                focused_app,
                                floating,
                                active_input,
                                cursor,
                                win_max,
                                front,
                            ) = {
                                let s = s_ws.borrow();
                                let max_flags =
                                    ALL_APPS.map(|id| s.desktop.windows[id.index()].maximized);
                                let n = {
                                    let mut buf = rects_ws.borrow_mut();
                                    s.desktop.visible_rects_into(&mut buf);
                                    let n = buf.len().min(APP_COUNT);
                                    rects[..n].copy_from_slice(&buf[..n]);
                                    n
                                };
                                (
                                    n,
                                    s.desktop.focused(),
                                    s.desktop.layout == LayoutMode::Floating,
                                    s.desktop.active_input,
                                    s.cursor(),
                                    max_flags,
                                    s.desktop.active_native_window,
                                )
                            };
                            let guest_ends = crate::live_window::common_window_ends();
                            for &(id, rect) in &rects[..rect_count] {
                                if id == AppId::Guest && guest_ends {
                                    continue;
                                }
                                let is_foc = focused_app == Some(id);
                                // Only the field that gets the keys has the text cursor.
                                let typing = move |target| {
                                    (is_foc && active_input == target).then_some(cursor)
                                };
                                let is_max = win_max[id.index()];
                                let (files_disks, subtitle) = match id {
                                    // The toolbar of the chat names the model.
                                    AppId::Chat
                                    | AppId::Web
                                    | AppId::Models
                                    | AppId::Triage
                                    | AppId::Terminal => (None, String::new()),
                                    AppId::Kiwix => {
                                        let s = s_ws.borrow();
                                        let count = s.kiwix.catalog.len();
                                        let total_bytes: u64 =
                                            s.kiwix.catalog.iter().map(|z| z.size_bytes).sum();
                                        let mut h = UiFingerprintHasher::new();
                                        h.write_usize(count);
                                        h.write_u64(total_bytes);
                                        let mut cache = snap_ws.borrow_mut();
                                        let text =
                                            cache.kiwix_subtitle.get_or_write(h.finish(), |out| {
                                                write_kiwix_subtitle_into(out, count, total_bytes)
                                            });
                                        (None, String::from(text))
                                    }
                                    AppId::Files => {
                                        let s = s_ws.borrow();
                                        let disks = crate::files_ui::disks(&s);
                                        let title = crate::files_ui::title(&s.files, disks);
                                        (Some(disks), title)
                                    }
                                    AppId::Editor => {
                                        let s = s_ws.borrow();
                                        let mut h = UiFingerprintHasher::new();
                                        h.write_str(&s.editor.filename);
                                        h.write_bool(s.editor.dirty);
                                        let mut cache = snap_ws.borrow_mut();
                                        let title =
                                            cache.editor_subtitle.get_or_write(h.finish(), |out| {
                                                if s.editor.dirty {
                                                    write_suffixed_str_into(
                                                        out,
                                                        &s.editor.filename,
                                                        " (changed)",
                                                    );
                                                } else {
                                                    out.push_str(&s.editor.filename);
                                                }
                                            });
                                        (None, String::from(title))
                                    }
                                    AppId::Guest => (None, crate::live_window::subtitle()),
                                    AppId::ComposeApp => {
                                        (None, crate::compose_rt::active_app_name())
                                    }
                                    AppId::CranVr => (
                                        None,
                                        String::from(ui_cranvr_subtitle(
                                            crate::vr_runtime::is_connected(),
                                        )),
                                    ),
                                };

                                let s_win = Rc::clone(&s_ws);
                                let sc = win_scrolls[id.index()];
                                key(id.index(), || match id {
                                    AppId::Guest => {
                                        let controls = Rc::clone(&s_win);
                                        WindowFrame(
                                            id,
                                            rect,
                                            subtitle,
                                            is_foc,
                                            floating,
                                            is_max,
                                            s_win,
                                            move || {
                                                crate::live_window::GuestView(
                                                    rev.get(),
                                                    sc,
                                                    Rc::clone(&controls),
                                                );
                                            },
                                        );
                                    }
                                    AppId::Chat => {
                                        let sh = Rc::clone(&s_ws);
                                        let sc_cache = Rc::clone(&snap_ws);
                                        WindowFrame(
                                            id,
                                            rect,
                                            subtitle,
                                            is_foc,
                                            floating,
                                            is_max,
                                            s_win,
                                            move || {
                                                let state = {
                                                    let s = sh.borrow();
                                                    let msg_fp = fp_chat_messages(&s.messages);
                                                    let fp = fp_chat(&s, msg_fp);
                                                    let cur = typing(InputTarget::ChatDraft);
                                                    let mut cache = sc_cache.borrow_mut();
                                                    if let Some((c_fp, c_cur, ref rc)) = cache.chat
                                                        && c_fp == fp
                                                        && c_cur == cur
                                                    {
                                                        Rc::clone(rc)
                                                    } else {
                                                        let messages = cache
                                                            .chat_messages
                                                            .get_or_clone(msg_fp, &s.messages);
                                                        let draft = cache
                                                            .chat_draft
                                                            .get_or_update(&s.draft);
                                                        let scripts =
                                                            cache.ai_scripts.get_or_clone(
                                                                fp_str_slice(&s.ai_scripts),
                                                                &s.ai_scripts,
                                                            );
                                                        let sys = cache
                                                            .sys
                                                            .get_or_build(fp_sys(&s.sys), || {
                                                                s.sys.clone()
                                                            });
                                                        let built = Rc::new(ChatState {
                                                            messages,
                                                            scripts,
                                                            draft,
                                                            phase: s.phase,
                                                            thinking: s.thinking,
                                                            tools_enabled: s.tools_enabled,
                                                            loop_label: s.loopcd_label,
                                                            sys,
                                                            cursor: cur,
                                                        });
                                                        cache.chat =
                                                            Some((fp, cur, Rc::clone(&built)));
                                                        built
                                                    }
                                                };
                                                ChatView(state, sc, Rc::clone(&sh));
                                            },
                                        );
                                    }
                                    AppId::Kiwix => {
                                        let sh = Rc::clone(&s_ws);
                                        let sc_cache = Rc::clone(&snap_ws);
                                        WindowFrame(
                                            id,
                                            rect,
                                            subtitle,
                                            is_foc,
                                            floating,
                                            is_max,
                                            s_win,
                                            move || {
                                                let (kw, hm) = {
                                                    let s = sh.borrow();
                                                    let kw =
                                                        sc_cache.borrow_mut().kiwix.get_or_build(
                                                            fp_kiwix(&s.kiwix),
                                                            || s.kiwix.clone(),
                                                        );
                                                    (kw, s.sys.has_model)
                                                };
                                                KiwixView(
                                                    kw,
                                                    typing(InputTarget::KiwixQuery),
                                                    hm,
                                                    sc,
                                                    Rc::clone(&sh),
                                                );
                                            },
                                        );
                                    }
                                    AppId::Files => {
                                        let sh = Rc::clone(&s_ws);
                                        let disks = files_disks.expect("files disks");
                                        WindowFrame(
                                            id,
                                            rect,
                                            subtitle,
                                            is_foc,
                                            floating,
                                            is_max,
                                            s_win,
                                            move || {
                                                let (fs, hm) = {
                                                    let s = sh.borrow();
                                                    (s.files.clone(), s.sys.has_model)
                                                };
                                                crate::files_ui::FilesView(
                                                    fs,
                                                    disks,
                                                    crate::files_ui::Cursors {
                                                        search: typing(InputTarget::FilesSearch),
                                                        name: typing(InputTarget::FilesName),
                                                    },
                                                    hm,
                                                    rect.w,
                                                    sc_fs_prev,
                                                    UiHandle(Rc::clone(&sh)),
                                                );
                                            },
                                        );
                                    }
                                    AppId::Editor => {
                                        let sh = Rc::clone(&s_ws);
                                        let sc_cache = Rc::clone(&snap_ws);
                                        WindowFrame(
                                            id,
                                            rect,
                                            subtitle,
                                            is_foc,
                                            floating,
                                            is_max,
                                            s_win,
                                            move || {
                                                let (ed, caret_visible, hm) = {
                                                    let s = sh.borrow();
                                                    let ed =
                                                        sc_cache.borrow_mut().editor.get_or_build(
                                                            fp_editor(&s.editor),
                                                            || s.editor.clone(),
                                                        );
                                                    (ed, s.caret_visible, s.sys.has_model)
                                                };
                                                EditorView(
                                                    ed,
                                                    typing(InputTarget::EditorName),
                                                    typing(InputTarget::EditorBody),
                                                    caret_visible,
                                                    hm,
                                                    sc,
                                                    Rc::clone(&sh),
                                                );
                                            },
                                        );
                                    }
                                    AppId::Web => {
                                        let sh = Rc::clone(&s_ws);
                                        let sc_cache = Rc::clone(&snap_ws);
                                        WindowFrame(
                                            id,
                                            rect,
                                            subtitle,
                                            is_foc,
                                            floating,
                                            is_max,
                                            s_win,
                                            move || {
                                                let (wb, hm) = {
                                                    let s = sh.borrow();
                                                    let wb = sc_cache
                                                        .borrow_mut()
                                                        .web
                                                        .get_or_build(fp_web(&s.web), || {
                                                            s.web.clone()
                                                        });
                                                    (wb, s.sys.has_model)
                                                };
                                                WebView(
                                                    wb,
                                                    typing(InputTarget::WebQuery),
                                                    hm,
                                                    sc,
                                                    Rc::clone(&sh),
                                                );
                                            },
                                        );
                                    }
                                    AppId::Models => {
                                        let sh = Rc::clone(&s_ws);
                                        let sc_cache = Rc::clone(&snap_ws);
                                        WindowFrame(
                                            id,
                                            rect,
                                            subtitle,
                                            is_foc,
                                            floating,
                                            is_max,
                                            s_win,
                                            move || {
                                                let state = {
                                                    let s = sh.borrow();
                                                    let mut cache = sc_cache.borrow_mut();
                                                    let fp = fp_models(&s);
                                                    if cache.models.is_valid_for(fp) {
                                                        cache
                                                            .models
                                                            .get_or_build(fp, || unreachable!())
                                                    } else {
                                                        let models =
                                                            cache.discovered_models.get_or_clone(
                                                                fp_discovered_models(
                                                                    &s.discovered_models,
                                                                ),
                                                                &s.discovered_models,
                                                            );
                                                        let gpu_status = cache
                                                            .gpu_status
                                                            .get_or_update(&s.gpu_status);
                                                        cache.models.get_or_build(fp, || {
                                                            ModelsState {
                                                                models,
                                                                active: s.active_model_idx,
                                                                gpu_ready: s.gpu_ready,
                                                                gpu_status,
                                                                loading: s.loading_progress.clone(),
                                                                error: s.load_error.clone(),
                                                                scanned: s.models_scanned,
                                                            }
                                                        })
                                                    }
                                                };
                                                ModelsView(state, sc, Rc::clone(&sh));
                                            },
                                        );
                                    }
                                    AppId::Triage => {
                                        let sh = Rc::clone(&s_ws);
                                        let sc_cache = Rc::clone(&snap_ws);
                                        WindowFrame(
                                            id,
                                            rect,
                                            subtitle,
                                            is_foc,
                                            floating,
                                            is_max,
                                            s_win,
                                            move || {
                                                let props = {
                                                    let sh_b = sh.borrow();
                                                    let mut cache = sc_cache.borrow_mut();
                                                    Rc::new(build_system_view_props(
                                                        &sh_b,
                                                        active_input,
                                                        cursor,
                                                        &mut cache,
                                                    ))
                                                };
                                                crate::system_ui::SystemWindowView(
                                                    props,
                                                    sc,
                                                    Rc::clone(&sh),
                                                );
                                            },
                                        );
                                    }
                                    AppId::Terminal => {
                                        let sh = Rc::clone(&s_ws);
                                        let sc_cache = Rc::clone(&snap_ws);
                                        WindowFrame(
                                            id,
                                            rect,
                                            subtitle,
                                            is_foc,
                                            floating,
                                            is_max,
                                            s_win,
                                            move || {
                                                let tm = {
                                                    let s = sh.borrow();
                                                    sc_cache.borrow_mut().terminal.get_or_build(
                                                        fp_terminal(&s.terminal),
                                                        || s.terminal.clone(),
                                                    )
                                                };
                                                TerminalView(
                                                    tm,
                                                    typing(InputTarget::TerminalCmd),
                                                    sc,
                                                    Rc::clone(&sh),
                                                );
                                            },
                                        );
                                    }
                                    AppId::ComposeApp => {
                                        WindowFrame(
                                            id,
                                            rect,
                                            subtitle,
                                            is_foc,
                                            floating,
                                            is_max,
                                            s_win,
                                            move || {
                                                crate::compose_rt::ComposeAppsView(rev.get());
                                            },
                                        );
                                    }
                                    AppId::CranVr => {
                                        let sh = Rc::clone(&s_ws);
                                        WindowFrame(
                                            id,
                                            rect,
                                            subtitle,
                                            is_foc,
                                            floating,
                                            is_max,
                                            s_win,
                                            move || {
                                                let (vr_snap, page_id) = {
                                                    let sh_b = sh.borrow();
                                                    (
                                                        Rc::clone(&sh_b.vr_menu),
                                                        sh_b.vr_page_id.clone(),
                                                    )
                                                };
                                                crate::cranvr_ui::CranVrWindowView(
                                                    vr_snap,
                                                    page_id,
                                                    sc,
                                                    Rc::clone(&sh),
                                                );
                                            },
                                        );
                                    }
                                });
                            }

                            crate::live_window::V2Windows(rev.get(), Rc::clone(&s_ws));
                            crate::tasks::TaskWindows(crate::tasks::view_revision(), front);
                            crate::compose_rt::ComposeWindows(
                                crate::compose_rt::view_revision(),
                                front,
                            );
                            crate::interactive::Windows(crate::interactive::revision(), front);
                            crate::native::Windows(crate::native::revision(), front);
                            crate::embedded_apps::mount_all();
                        },
                    );

                    if !crate::live_window::has_focused_fullscreen_v2_window()
                        || bar.0.borrow().desktop.has_popover()
                    {
                        crate::dock_ui::DockArea(rev.get(), bar.clone());
                    }
                },
            );
            crate::launcher::LauncherWindow(rev.get(), handle.clone());
            shell_ui::Popovers(rev.get(), handle.clone());
        },
    );
}
