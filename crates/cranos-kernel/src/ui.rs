//! Root of the desktop: state, actions, the windows of the built-in apps and the launcher.
//!
//! `shell_ui` has the menu bar, the menus, the Control Center, the notifications and the dock.

use alloc::format;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranos_runtime::session_end::Goal;
use cranpose::{key, prelude::*};
use cranpose_foundation::PointerButton;

use crate::desktop::{
    ALL_APPS, APP_COUNT, AppId, DOCK_AREA_H, DesktopState, EditorUiState,
    InputTarget, KiwixUiState, LayoutMode, TOP_BAR_H, TerminalUiState, WebUiState,
};

use cranos_runtime::text_edit::{History, TextEdit};
use cranos_shell::files::bytes_text;

use crate::app_views::{ChatState, ChatView, EditorView, KiwixView, ModelsState, ModelsView, TerminalView, WebView};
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

#[derive(Clone, Debug)]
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
    StopFileChanges { guest: cranos_runtime::surface::Binding, grant: u64 },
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
    InstallerInstall { confirmed: bool },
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
    ShowContainers { dock: bool },
    WinClose(AppId),
    StartGuest(Option<usize>, bool),
    OpenOrResumeContainer(usize),
    CloseGuest(u64),
    /// Shows a guest in the common window. A dock click on the guest in front hides the window.
    /// `launch`: the program in a shared guest. `dock`: a second click hides the window.
    ShowGuest { binding: cranos_runtime::surface::Binding, launch: Option<u32>, dock: bool },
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
    OpenLink { question: crate::links::Question, allow: bool },
    /// The answer to the question about saved memory without a key.
    OldMemory { question: cranos_runtime::old_memory::Question, answer: cranos_runtime::old_memory::Answer },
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
        if id == AppId::Guest { Self::ShowContainers { dock: false } } else { Self::WinOpen(id) }
    }

    /// A click on the icon of a built-in app in the dock.
    pub fn dock_click(id: AppId) -> Self {
        if id == AppId::Guest { Self::ShowContainers { dock: true } } else { Self::WinDockClick(id) }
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
        let mut label = String::new();
        let mut chars = program.chars();
        if let Some(first) = chars.next() {
            for up in first.to_uppercase() {
                label.push(up);
            }
            label.push_str(chars.as_str());
        } else {
            label.push_str(&image);
        }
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
            home_dir: None,
            extra: None,
            vr_grant: None,
            keep_memory: true,
        }
    }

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
            .field("passphrase_len", &self.passphrase_input.chars().count())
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
            passphrase_len: self.passphrase_input.chars().count(),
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
            return match (self.files.reading, self.files_preview_scroll, self.files_list_scroll) {
                (true, Some(text), _) => text.dispatch_raw_delta(delta).abs() > 0.1,
                (false, _, Some(list)) => list.dispatch_scroll_delta(-delta).abs() > 0.1,
                _ => false,
            };
        }
        if let Some(st) = self.win_scrolls[id.index()] {
            let moved = st.dispatch_raw_delta(delta).abs() > 0.1;
            if id == AppId::Chat {
                let val = st.value_non_reactive();
                let max = st.max_value();
                self.pin_to_bottom = (max - val) <= 36.0;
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
            if (max - cur).abs() > 0.5 {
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

#[composable]
pub fn CranosApp(handle: UiHandle) {
    let shared = handle.0;
    cranos_shell::theme::FollowLook();
    let rev = rememberMutableStateOf(|| 0u64);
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
    let win_scrolls: [ScrollState; APP_COUNT] = [
        sc0, sc1, sc2, sc3, sc4, sc5, sc6, sc7, sc8, sc9, sc10,
    ];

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

    // Snapshot lightweight shared state in a single short RefCell borrow
    let (
        sys,
        models,
        active_model_idx,
        gpu_ready,
        gpu_status,
        disks,
        triage_report,
        loading_progress,
        load_error,
        messages,
        ai_scripts,
        draft,
        phase,
        thinking,
        tools_enabled,
        ring0_unlocked,
        loopcd_label,
        power_label,
        caret_visible,
        visible_rects,
        focused_app,
        layout_mode,
        active_input,
        cursor,
        win_flags,
        ws_w,
        ws_h,
        kiwix_state,
        files_state,
        editor_state,
        web_state,
        term_state,
    ) = {
        let s = shared.borrow();
        let flags = ALL_APPS.map(|id| {
            let w = s.desktop.windows[id.index()];
            (w.open, w.minimized, w.maximized, w.workspace)
        });
        (
            s.sys.clone(),
            s.discovered_models.clone(),
            s.active_model_idx,
            s.gpu_ready,
            s.gpu_status.clone(),
            crate::files_ui::disks(&s),
            s.triage_report.clone(),
            s.loading_progress.clone(),
            s.load_error.clone(),
            s.messages.clone(),
            s.ai_scripts.clone(),
            s.draft.clone(),
            s.phase,
            s.thinking,
            s.tools_enabled,
            s.ring0_unlocked,
            s.loopcd_label,
            s.power_label.clone(),
            s.caret_visible,
            s.desktop.visible_rects(),
            s.desktop.focused(),
            s.desktop.layout,
            s.desktop.active_input,
            s.cursor(),
            flags,
            s.desktop.workspace_w(),
            s.desktop.workspace_h(),
            s.kiwix.clone(),
            s.files.clone(),
            s.editor.clone(),
            s.web.clone(),
            s.terminal.clone(),
        )
    };

    let kiwix_total_bytes: u64 = kiwix_state.catalog.iter().map(|z| z.size_bytes).sum();
    let kiwix_size_label = if kiwix_total_bytes >= 1024 * 1024 * 1024 {
        format!("{} GiB", kiwix_total_bytes / (1024 * 1024 * 1024))
    } else {
        bytes_text(kiwix_total_bytes)
    };

    let screen_h = ws_h + TOP_BAR_H + DOCK_AREA_H;
    Box(
        Modifier::empty().fill_max_size(),
        BoxSpec::default(),
        move || {
            shell_ui::Wallpaper(ws_w, screen_h);
            let shared = Rc::clone(&shared);
            let sys = sys.clone();
            let visible_rects = visible_rects.clone();
            let models = models.clone();
            let gpu_status = gpu_status.clone();
            let loading_progress = loading_progress.clone();
            let load_error = load_error.clone();
            let triage_report = triage_report.clone();
            let messages = messages.clone();
            let ai_scripts = ai_scripts.clone();
            let draft = draft.clone();
            let power_label = power_label.clone();
            let kiwix_state = kiwix_state.clone();
            let kiwix_size_label = kiwix_size_label.clone();
            let files_state = files_state.clone();
            let editor_state = editor_state.clone();
            let web_state = web_state.clone();
            let term_state = term_state.clone();
            let bar = handle.clone();
            Column(
                Modifier::empty().fill_max_size(),
                ColumnSpec::default(),
                move || {
                    shell_ui::MenuBar(rev.get(), bar.clone());

            // Workspace: windows and the launcher
            let s_ws = Rc::clone(&shared);
            let rects = visible_rects.clone();
            let sys_ws = sys.clone();
            let models_ws = models.clone();
            let gstat_ws = gpu_status.clone();
            let lp_ws = loading_progress.clone();
            let err_ws = load_error.clone();
            let tri_ws = triage_report.clone();
            let msgs_ws = messages.clone();
            let scr_ws = ai_scripts.clone();
            let drf_ws = draft.clone();
            let pwr_ws = power_label.clone();
            let kw_ws = kiwix_state.clone();
            let kw_sz_ws = kiwix_size_label.clone();
            let fs_ws = files_state.clone();
            let ed_ws = editor_state.clone();
            let wb_ws = web_state.clone();
            let tm_ws = term_state.clone();

            let s_bg = Rc::clone(&s_ws);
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
                                        if ev.kind == PointerEventKind::ButtonDown(PointerButton::Secondary) {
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
                    // Render visible windows back-to-front in Z-order
                    let floating = layout_mode == LayoutMode::Floating;
                    let front = s_ws.borrow().desktop.active_native_window;
                    let guest_ends = crate::live_window::common_window_ends();
                    for &(id, rect) in &rects {
                        if id == AppId::Guest && guest_ends {
                            continue;
                        }
                        let is_foc = focused_app == Some(id);
                        // Only the field that gets the keys has the text cursor.
                        let typing = move |target| (is_foc && active_input == target).then_some(cursor);
                        let is_max = win_flags[id.index()].2;
                        let subtitle = match id {
                            // The toolbar of the chat names the model.
                            AppId::Chat => String::new(),
                            AppId::Kiwix => format!(
                                "{}, {}",
                                crate::ui_kit::counted(kw_ws.catalog.len(), "archive", "archives"),
                                kw_sz_ws
                            ),
                            AppId::Files => crate::files_ui::title(&fs_ws, disks),
                            AppId::Editor => {
                                format!("{}{}", ed_ws.filename, if ed_ws.dirty { " (changed)" } else { "" })
                            }
                            AppId::Web | AppId::Models | AppId::Triage | AppId::Terminal => String::new(),
                            AppId::Guest => crate::live_window::subtitle(),
                            AppId::ComposeApp => crate::compose_rt::active_app_name(),
                            AppId::CranVr => {
                                if crate::vr_runtime::is_connected() {
                                    String::from("Headset connected")
                                } else {
                                    String::from("Waits for a headset")
                                }
                            }
                        };

                        let s_win = Rc::clone(&s_ws);
                        let sc = win_scrolls[id.index()];
                        key(id.index(), || match id {
                            AppId::Guest => {
                                let controls = Rc::clone(&s_win);
                                WindowFrame(
                                    id, rect, subtitle, is_foc, floating, is_max, s_win,
                                    move || {
                                        crate::live_window::GuestView(rev.get(), sc, Rc::clone(&controls));
                                    },
                                );
                            }
                            AppId::Chat => {
                                let mc = msgs_ws.clone();
                                let scc = scr_ws.clone();
                                let dr = drf_ws.clone();
                                let sy = sys_ws.clone();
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
                                        ChatView(
                                            ChatState {
                                                messages: mc.clone(),
                                                scripts: scc.clone(),
                                                draft: dr.clone(),
                                                phase,
                                                thinking,
                                                tools_enabled,
                                                loop_label: loopcd_label,
                                                sys: sy.clone(),
                                                cursor: typing(InputTarget::ChatDraft),
                                            },
                                            sc,
                                            Rc::clone(&sh),
                                        );
                                    },
                                );
                            }
                            AppId::Kiwix => {
                                let kw = kw_ws.clone();
                                let hm = sys_ws.has_model;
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
                                        KiwixView(
                                            kw.clone(),
                                            typing(InputTarget::KiwixQuery),
                                            hm,
                                            sc,
                                            Rc::clone(&sh),
                                        );
                                    },
                                );
                            }
                            AppId::Files => {
                                let fs = fs_ws.clone();
                                let hm = sys_ws.has_model;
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
                                        crate::files_ui::FilesView(
                                            fs.clone(),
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
                                let ed = ed_ws.clone();
                                let hm = sys_ws.has_model;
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
                                        EditorView(
                                            ed.clone(),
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
                                let wb = wb_ws.clone();
                                let hm = sys_ws.has_model;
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
                                        WebView(
                                            wb.clone(),
                                            typing(InputTarget::WebQuery),
                                            hm,
                                            sc,
                                            Rc::clone(&sh),
                                        );
                                    },
                                );
                            }
                            AppId::Models => {
                                let md = models_ws.clone();
                                let gs = gstat_ws.clone();
                                let lp = lp_ws.clone();
                                let er = err_ws.clone();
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
                                        ModelsView(
                                            ModelsState {
                                                models: md.clone(),
                                                active: active_model_idx,
                                                gpu_ready,
                                                gpu_status: gs.clone(),
                                                loading: lp.clone(),
                                                error: er.clone(),
                                                scanned: sh.borrow().models_scanned,
                                            },
                                            sc,
                                            Rc::clone(&sh),
                                        );
                                    },
                                );
                            }
                            AppId::Triage => {
                                let tr = tri_ws.clone();
                                let hm = sys_ws.has_model;
                                let pl = pwr_ws.clone();
                                let (sys_tab, stor_snap, cont_ed, inst_q, hk_rec, disp_out, virt_disp, wifi_ui) = {
                                    let sh_b = s_ws.borrow();
                                    (
                                        sh_b.system_tab,
                                        sh_b.storage_snapshot.clone(),
                                        sh_b.container_editor.clone(),
                                        sh_b.installer_query.clone(),
                                        sh_b.hotkey_recording_id.clone(),
                                        sh_b.display_outputs.clone(),
                                        Rc::clone(&sh_b.virtual_displays),
                                        sh_b.wifi.redacted_snapshot(),
                                    )
                                };
                                let props = crate::system_ui::SystemViewProps {
                                    tab: sys_tab,
                                    cfg: crate::system_config::snapshot(),
                                    storage: stor_snap,
                                    container_editor: cont_ed,
                                    installer_query: inst_q,
                                    installer: Rc::new(crate::app_installer::snapshot()),
                                    report: tr,
                                    memory: crate::memory_check::report(),
                                    has_model: hm,
                                    sys: sys_ws.clone(),
                                    power_label: pl,
                                    ring0_unlocked,
                                    vr_connected: crate::vr_runtime::is_connected(),
                                    display_outputs: disp_out,
                                    virtual_displays: virt_disp,
                                    interfaces: crate::net::interface_summaries(),
                                    wifi_info: crate::wifi::status_info(),
                                    wifi_scans: crate::wifi::scan_results(),
                                    wifi_saved: crate::wifi::saved_profiles(),
                                    wifi_ui,
                                    audio: crate::audio::snapshot(),
                                    input: (active_input, cursor),
                                    hotkey_recording_id: hk_rec,
                                };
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
                                        crate::system_ui::SystemWindowView(
                                            props.clone(),
                                            sc,
                                            Rc::clone(&sh),
                                        );
                                    },
                                );
                            }
                            AppId::Terminal => {
                                let tm = tm_ws.clone();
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
                                        TerminalView(
                                            tm.clone(),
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
                                let (vr_snap, page_id) = {
                                    let sh_b = s_ws.borrow();
                                    (Rc::clone(&sh_b.vr_menu), sh_b.vr_page_id.clone())
                                };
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
                                        crate::cranvr_ui::CranVrWindowView(
                                            Rc::clone(&vr_snap),
                                            page_id.clone(),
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
                    crate::compose_rt::ComposeWindows(crate::compose_rt::view_revision(), front);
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
