//! CranOS v0.22 Bare-Metal Desktop Environment Shell rendered natively via Cranpose.
//!
//! Renders a themed ambient dark wallpaper, 38 px top bar (App Launcher, virtual
//! workspace switcher `1`/`2`, active app/model telemetry, Float/Tile toggle, thermal
//! pill, live UTC clock, Quick Settings), Z-ordered draggable/edge-snapping/resizable or
//! tiled windows (`Chat`, `Kiwix`, `Files`, `Code`, `Web`, `Models`, `Triage`, `Terminal`),
//! right-click desktop menu, auto-fading toast banners, and centered glass bottom dock.

use alloc::format;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranpose::{WindowConfig, WindowFocus, WindowLevel, WindowModifierExt, key, prelude::*};
use cranpose_foundation::PointerButton;
use cranpose_ui::{Dp, GlassMaterial};

use crate::desktop::{
    ALL_APPS, APP_COUNT, AppId, DAILY_DOCK_APPS, DOCK_AREA_H, DesktopState, EditorUiState,
    FilesUiState, InputTarget, KiwixUiState, LayoutMode, SYSTEM_APPS, TOOL_APPS,
    TOP_BAR_H, TerminalUiState, WebUiState,
};

const DESKTOP_BG_RGB: (u8, u8, u8) = (6, 10, 18);
const DESKTOP_GLOW_RGBS: [(u8, u8, u8); 3] = [(14, 116, 144), (16, 128, 92), (99, 102, 241)];
use crate::desktop_apps::{
    DeBtn, DeCheckbox, DeChip, DeInput, DePill, EditorView, FilesView, KiwixView, TerminalView,
    WebView, WindowFrame, de_txt, fmt_size_compact,
};
use crate::desktop_md::MarkdownView;
use crate::ext4::DiscoveredModel;
use crate::llm_session::{PerfMetrics, SessionPhase};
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
    InstallerInstall,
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
    WinDockClick(AppId),
    WinClose(AppId),
    StartGuest(Option<usize>, bool),
    OpenOrResumeContainer(usize),
    CloseGuest(u64),
    SelectGuest(u64, u64),
    WinMinimize(AppId),
    WinMaximize(AppId),
    WinMinimizeAll,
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
    FilesSetPage(usize),
    FilesUp,
    FilesOpen(String),
    FilesOpenWith {
        path: String,
        target: cranos_runtime::intent::IntentTarget,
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
    RefreshApps,
    CancelWindowsLaunch(cranos_runtime::win_lifecycle::RunId),
    DismissWindowsTempDiskWarning(cranos_runtime::win_lifecycle::TempDiskOverlayId),
    SetWinRecoveryDesktop(bool),
    WarmBaseContainer(String),
    TriggerScreenshot,
    HotkeyStartRecord(String),
    HotkeyCancelRecord,
    HotkeyToggleGuest(String),
    HotkeyAddApp(String),
    Reboot,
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
        unsafe {
            for b in self.passphrase_input.as_bytes_mut() {
                core::ptr::write_volatile(b, 0);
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
    pub thinking: bool,
    pub tools_enabled: bool,
    pub ring0_unlocked: bool,
    pub accent_rgb: (u8, u8, u8),
    pub max_gen_tokens: usize,
    pub loopcd_label: &'static str,
    pub power_label: String,
    pub thermal_pill: String,
    pub usb_hid_count: usize,
    pub perf: PerfMetrics,
    pub caret_visible: bool,
    pub desktop: DesktopState,
    pub kiwix: KiwixUiState,
    pub files: FilesUiState,
    pub editor: EditorUiState,
    pub web: WebUiState,
    pub terminal: TerminalUiState,
    pub actions: Vec<UiAction>,
    pub rev_state: Option<MutableState<u64>>,
    pub win_scrolls: [Option<ScrollState>; APP_COUNT],
    pub kiwix_list_scroll: Option<ScrollState>,
    pub files_preview_scroll: Option<ScrollState>,
    pub editor_list_scroll: Option<ScrollState>,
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
            gpu_status: String::from("CPU mode"),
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
            thinking: false,
            tools_enabled: default_tools,
            ring0_unlocked: false,
            accent_rgb: (56, 189, 248),
            max_gen_tokens: 1536,
            loopcd_label: "OFF",
            power_label: String::from("Auto"),
            thermal_pill: String::new(),
            usb_hid_count,
            perf: PerfMetrics::default(),
            caret_visible: true,
            desktop: DesktopState::new(screen_w, screen_h, has_model),
            kiwix: KiwixUiState::new(zim_catalog),
            files: FilesUiState::default(),
            editor: EditorUiState::default(),
            web: WebUiState::default(),
            terminal: TerminalUiState::default(),
            actions: Vec::new(),
            rev_state: None,
            win_scrolls: [None; APP_COUNT],
            kiwix_list_scroll: None,
            files_preview_scroll: None,
            editor_list_scroll: None,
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
        if let Some(st) = self.win_scrolls[id.index()] {
            let max = st.max_value();
            st.scroll_to(max);
        }
    }

    pub fn scroll_app_to_top(&mut self, id: AppId) {
        if let Some(st) = self.win_scrolls[id.index()] {
            st.scroll_to(0.0);
        }
    }

    pub fn scroll_to_top(&mut self) -> bool {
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

fn fmt_tenths(x10: u64) -> String {
    format!("{}.{}", x10 / 10, x10 % 10)
}

fn fmt_size_gib(bytes: u64) -> String {
    let mib = bytes / (1024 * 1024);
    if mib >= 1024 {
        let gib_x100 = (bytes * 100) / (1024 * 1024 * 1024);
        format!("{}.{:02} GiB", gib_x100 / 100, gib_x100 % 100)
    } else {
        format!("{} MiB", mib)
    }
}

#[derive(Clone)]
pub struct UiHandle(pub Rc<RefCell<UiShared>>);

impl PartialEq for UiHandle {
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}

#[composable(no_skip)]
fn ChatWindowView(
    messages: Vec<ChatMessage>,
    ai_scripts: Vec<String>,
    draft: String,
    phase: SessionPhase,
    thinking: bool,
    tools_enabled: bool,
    has_model: bool,
    has_tools: bool,
    is_looped: bool,
    loopcd_label: &'static str,
    model_name: String,
    model_detail: String,
    input_focused: bool,
    caret_visible: bool,
    accent: Color,
    scroll: ScrollState,
    shared: Rc<RefCell<UiShared>>,
) {
    let text_primary = Color::from_rgb_u8(238, 244, 252);
    let text_muted = Color::from_rgb_u8(138, 154, 180);
    let accent_green = Color::from_rgb_u8(74, 222, 128);
    let accent_amber = Color::from_rgb_u8(251, 191, 36);

    Column(
        Modifier::empty().fill_max_size().padding(12.0),
        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(8.0)),
        move || {
            let msgs = messages.clone();
            let scripts = ai_scripts.clone();
            let s_body = Rc::clone(&shared);
            let mname = model_name.clone();
            let mdet = model_detail.clone();

            // Scrollable chat transcript
            Column(
                Modifier::empty()
                    .fill_max_width()
                    .weight(1.0)
                    .vertical_scroll(scroll, false)
                    .padding_symmetric(6.0, 4.0),
                ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(10.0)),
                move || {
                    if !has_model {
                        let s_open = Rc::clone(&s_body);
                        Column(
                            Modifier::empty()
                                .fill_max_width()
                                .background(Color::from_rgb_u8(20, 30, 50).with_alpha(0.56))
                                .rounded_corners(12.0)
                                .border(
                                    1.0,
                                    Color::from_rgb_u8(255, 255, 255).with_alpha(0.13),
                                    RoundedCornerShape::uniform(12.0),
                                )
                                .padding(18.0),
                            ColumnSpec::default()
                                .vertical_arrangement(LinearArrangement::spaced_by(10.0)),
                            move || {
                                Text(
                                    "No model loaded yet",
                                    Modifier::empty(),
                                    de_txt(text_primary, 16.0),
                                );
                                Text(
                                    "Open Models & GPU to load a local GGUF model directly from NVMe into bare-metal RAM / VRAM.",
                                    Modifier::empty(),
                                    de_txt(text_muted, 12.5),
                                );
                                let so = Rc::clone(&s_open);
                                DeBtn(
                                    String::from("Open Models & GPU"),
                                    Color::from_rgb_u8(109, 40, 217),
                                    text_primary,
                                    move || {
                                        so.borrow_mut().actions.push(UiAction::WinOpen(AppId::Models));
                                    },
                                );
                            },
                        );
                    } else if msgs.is_empty() {
                        let s_sug = Rc::clone(&s_body);
                        let mn = mname.clone();
                        let md = mdet.clone();
                        Column(
                            Modifier::empty()
                                .fill_max_width()
                                .background(Color::from_rgb_u8(20, 30, 50).with_alpha(0.56))
                                .rounded_corners(12.0)
                                .border(
                                    1.0,
                                    Color::from_rgb_u8(255, 255, 255).with_alpha(0.13),
                                    RoundedCornerShape::uniform(12.0),
                                )
                                .padding(18.0),
                            ColumnSpec::default()
                                .vertical_arrangement(LinearArrangement::spaced_by(10.0)),
                            move || {
                                Text(mn.clone(), Modifier::empty(), de_txt(text_primary, 17.0));
                                if !md.is_empty() {
                                    Text(md.clone(), Modifier::empty(), de_txt(text_muted, 12.0));
                                }
                                Text(
                                    "Quick prompts:",
                                    Modifier::empty(),
                                    de_txt(accent, 11.5),
                                );
                                let ss = Rc::clone(&s_sug);
                                Row(
                                    Modifier::empty().fill_max_width(),
                                    RowSpec::default()
                                        .horizontal_arrangement(LinearArrangement::spaced_by(8.0)),
                                    move || {
                                        for (lbl, prompt) in [
                                            (
                                                "Search Offline Wiki",
                                                "Call zim_search on wikipedia for Turing architecture and summarize the top result.",
                                            ),
                                            (
                                                "Hardware Triage",
                                                "Call triage and summarize disk health, temperatures, and any warnings.",
                                            ),
                                            (
                                                "Ring-3 x86 Sandbox",
                                                "Use exec_sandbox to compute 21 * 2 in x86_64 assembly.",
                                            ),
                                            (
                                                "Rust Code",
                                                "Write a concise zero-copy power-of-two ring buffer in Rust.",
                                            ),
                                        ] {
                                            let ssi = Rc::clone(&ss);
                                            DeChip(String::from(lbl), false, accent, move || {
                                                ssi.borrow_mut()
                                                    .actions
                                                    .push(UiAction::SendPrompt(String::from(prompt)));
                                            });
                                        }
                                    },
                                );
                            },
                        );
                    }

                    for m in &msgs {
                        let is_u = m.is_user;
                        let bg = if is_u {
                            Color::from_rgb_u8(26, 42, 72).with_alpha(0.62)
                        } else {
                            Color::from_rgb_u8(18, 28, 46).with_alpha(0.56)
                        };
                        let border = if is_u {
                            accent_amber.with_alpha(0.38)
                        } else {
                            Color::from_rgb_u8(255, 255, 255).with_alpha(0.12)
                        };
                        let role_lbl = if is_u { "YOU" } else { "CRANOS" };
                        let role_col = if is_u { accent_amber } else { accent };
                        let body = m.text.clone();
                        let meta = m.meta.clone();
                        let s_msg = Rc::clone(&s_body);
                        Column(
                            Modifier::empty()
                                .fill_max_width()
                                .background(bg)
                                .rounded_corners(9.0)
                                .border(1.0, border, RoundedCornerShape::uniform(9.0))
                                .padding_symmetric(14.0, 10.0),
                            ColumnSpec::default()
                                .vertical_arrangement(LinearArrangement::spaced_by(5.0)),
                            move || {
                                let meta_c = meta.clone();
                                Row(
                                    Modifier::empty().fill_max_width(),
                                    RowSpec::default()
                                        .horizontal_arrangement(LinearArrangement::SpaceBetween),
                                    move || {
                                        Text(role_lbl, Modifier::empty(), de_txt(role_col, 10.5));
                                        if !meta_c.is_empty() {
                                            Text(
                                                meta_c.clone(),
                                                Modifier::empty(),
                                                de_txt(text_muted, 10.5),
                                            );
                                        }
                                    },
                                );
                                if is_u {
                                    Text(body.clone(), Modifier::empty(), de_txt(text_primary, 13.5));
                                } else {
                                    MarkdownView(body.clone(), accent, 13.2, Rc::clone(&s_msg));
                                }
                            },
                        );
                    }

                    if !scripts.is_empty() {
                        let s_sc = Rc::clone(&s_body);
                        let scripts_row = scripts.clone();
                        Row(
                            Modifier::empty().fill_max_width(),
                            RowSpec::default()
                                .horizontal_arrangement(LinearArrangement::spaced_by(6.0)),
                            move || {
                                Text("Saved scripts:", Modifier::empty(), de_txt(text_muted, 11.0));
                                for p in &scripts_row {
                                    let pc = p.clone();
                                    let ssc = Rc::clone(&s_sc);
                                    DeChip(format!("Run {}", p), false, accent_green, move || {
                                        ssc.borrow_mut()
                                            .actions
                                            .push(UiAction::RunRamScript(pc.clone()));
                                    });
                                }
                            },
                        );
                    }
                },
            );

            // Composer bar
            let d_in = draft.clone();
            let d_send = draft.clone();
            let s_bar = Rc::clone(&shared);
            Row(
                Modifier::empty()
                    .fill_max_width()
                    .background(Color::from_rgb_u8(18, 28, 46).with_alpha(0.60))
                    .rounded_corners(11.0)
                    .border(
                        1.0,
                        Color::from_rgb_u8(255, 255, 255).with_alpha(0.14),
                        RoundedCornerShape::uniform(11.0),
                    )
                    .padding(7.0),
                RowSpec::default()
                    .horizontal_arrangement(LinearArrangement::spaced_by(6.0))
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    let s_f = Rc::clone(&s_bar);
                    let di = d_in.clone();
                    Box(Modifier::empty().weight(1.0), BoxSpec::default(), move || {
                        let sf2 = Rc::clone(&s_f);
                        DeInput(
                            di.clone(),
                            "Ask anything...",
                            input_focused,
                            caret_visible,
                            accent,
                            move || {
                                let mut sh = sf2.borrow_mut();
                                sh.desktop.active_input = InputTarget::ChatDraft;
                                sh.notify();
                            },
                        );
                    });

                    if phase != SessionPhase::Idle {
                        let ss = Rc::clone(&s_bar);
                        DeBtn(
                            String::from("Stop"),
                            Color::from_rgb_u8(136, 24, 48),
                            text_primary,
                            move || {
                                ss.borrow_mut().actions.push(UiAction::StopGeneration);
                            },
                        );
                    } else {
                        let ss = Rc::clone(&s_bar);
                        let ds = d_send.clone();
                        DeBtn(
                            String::from("Send"),
                            Color::from_rgb_u8(14, 116, 144),
                            text_primary,
                            move || {
                                if !ds.trim().is_empty() {
                                    ss.borrow_mut().actions.push(UiAction::SendPrompt(ds.clone()));
                                }
                            },
                        );
                    }

                    let st = Rc::clone(&s_bar);
                    DeChip(
                        if thinking {
                            String::from("Think: ON")
                        } else {
                            String::from("Think")
                        },
                        thinking,
                        Color::from_rgb_u8(167, 139, 250),
                        move || {
                            st.borrow_mut().actions.push(UiAction::ToggleThinking);
                        },
                    );
                    if has_tools {
                        let stl = Rc::clone(&s_bar);
                        DeChip(
                            if tools_enabled {
                                String::from("Tools: ON")
                            } else {
                                String::from("Tools")
                            },
                            tools_enabled,
                            accent_green,
                            move || {
                                stl.borrow_mut().actions.push(UiAction::ToggleTools);
                            },
                        );
                    }
                    if is_looped {
                        let sl = Rc::clone(&s_bar);
                        DeChip(
                            format!("Loop: {}", loopcd_label),
                            loopcd_label != "OFF",
                            accent_green,
                            move || {
                                sl.borrow_mut().actions.push(UiAction::CycleLoopCd);
                            },
                        );
                    }
                    if has_model && phase == SessionPhase::Idle {
                        let sb = Rc::clone(&s_bar);
                        DeBtn(
                            String::from("Bench"),
                            Color::from_rgb_u8(24, 34, 52),
                            text_muted,
                            move || {
                                sb.borrow_mut().actions.push(UiAction::RunBenchmark);
                            },
                        );
                    }
                    let sc = Rc::clone(&s_bar);
                    DeBtn(
                        String::from("Clear"),
                        Color::from_rgb_u8(24, 34, 52),
                        text_muted,
                        move || {
                            sc.borrow_mut().actions.push(UiAction::ClearChat);
                        },
                    );
                },
            );
        },
    );
}

#[composable(no_skip)]
fn ModelsWindowView(
    sys: SystemSummary,
    models: Vec<DiscoveredModel>,
    active_idx: Option<usize>,
    gpu_ready: bool,
    gpu_status: String,
    loading_progress: Option<ModelLoadProgress>,
    load_error: Option<String>,
    scroll: ScrollState,
    shared: Rc<RefCell<UiShared>>,
) {
    let accent = Color::from_rgb_u8(192, 132, 252);
    let accent_cyan = Color::from_rgb_u8(56, 189, 248);
    let accent_green = Color::from_rgb_u8(74, 222, 128);
    let accent_rose = Color::from_rgb_u8(251, 113, 133);
    let text_primary = Color::from_rgb_u8(238, 244, 252);
    let text_muted = Color::from_rgb_u8(138, 154, 180);

    Column(
        Modifier::empty()
            .fill_max_size()
            .vertical_scroll(scroll, false)
            .padding(14.0),
        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(12.0)),
        move || {
            // Hardware overview + bare-metal GPU control strip
            let sys_c = sys.clone();
            let gs = gpu_status.clone();
            let s_gpu = Rc::clone(&shared);
            Column(
                Modifier::empty()
                    .fill_max_width()
                    .background(Color::from_rgb_u8(20, 30, 50).with_alpha(0.56))
                    .rounded_corners(12.0)
                    .border(
                        1.0,
                        Color::from_rgb_u8(34, 48, 72),
                        RoundedCornerShape::uniform(10.0),
                    )
                    .padding(14.0),
                ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(6.0)),
                move || {
                    let gs2 = gs.clone();
                    let sg = Rc::clone(&s_gpu);
                    Row(
                        Modifier::empty().fill_max_width(),
                        RowSpec::default()
                            .horizontal_arrangement(LinearArrangement::SpaceBetween)
                            .vertical_alignment(VerticalAlignment::CenterVertically),
                        move || {
                            Text(
                                "Bare-Metal Compute & Storage",
                                Modifier::empty(),
                                de_txt(text_primary, 15.0),
                            );
                            let sg3 = Rc::clone(&sg);
                            let gs3 = gs2.clone();
                            Row(
                                Modifier::empty(),
                                RowSpec::default()
                                    .horizontal_arrangement(LinearArrangement::spaced_by(8.0))
                                    .vertical_alignment(VerticalAlignment::CenterVertically),
                                move || {
                                    let is_gpu_active = gpu_ready || gs3.starts_with("RTX");
                                    DePill(
                                        gs3.clone(),
                                        if gpu_ready {
                                            Color::from_rgb_u8(16, 56, 36)
                                        } else if is_gpu_active {
                                            Color::from_rgb_u8(16, 44, 62)
                                        } else {
                                            Color::from_rgb_u8(26, 36, 56)
                                        },
                                        if gpu_ready {
                                            accent_green
                                        } else if is_gpu_active {
                                            accent_cyan
                                        } else {
                                            text_muted
                                        },
                                    );
                                    let sr = Rc::clone(&sg3);
                                    let scanned = sr.borrow().models_scanned;
                                    DeBtn(
                                        String::from(if scanned { "Rescan Disks" } else { "Scan Disks" }),
                                        Color::from_rgb_u8(24, 34, 52),
                                        accent_cyan,
                                        move || {
                                            sr.borrow_mut().actions.push(UiAction::RescanModels);
                                        },
                                    );
                                    let sdg = Rc::clone(&sg3);
                                    DeBtn(
                                        String::from("Diagnostics"),
                                        Color::from_rgb_u8(24, 34, 52),
                                        text_primary,
                                        move || {
                                            sdg.borrow_mut()
                                                .actions
                                                .push(UiAction::WinOpen(AppId::Triage));
                                        },
                                    );
                                },
                            );
                        },
                    );
                    Text(
                        format!(
                            "CPU: {}  |  {} logical / {} physical  |  SIMD: {}  |  SMP: {} ns  |  Boot: {} ms",
                            sys_c.cpu_brand,
                            sys_c.logical_cores,
                            sys_c.physical_cores,
                            sys_c.simd_label,
                            sys_c.barrier_ns,
                            sys_c.boot_ms
                        ),
                        Modifier::empty(),
                        de_txt(text_muted, 12.0),
                    );
                    Text(
                        format!(
                            "RAM: {} MiB{} (Arena: {} MiB)  |  Display: {}  |  Storage: {}  |  Input: {}",
                            sys_c.ram_mib,
                            if sys_c.huge_pages_1g { " 1GiB" } else { "" },
                            sys_c.arena_mib,
                            sys_c.gop_res,
                            sys_c.storage_summary,
                            sys_c.input_summary
                        ),
                        Modifier::empty(),
                        de_txt(text_muted, 12.0),
                    );
                    let ps = crate::fb::ui_present_stats();
                    Text(
                        format!(
                            "UI Present: {}  |  last {} us  |  avg {} us  |  GPU {} / CPU {} blits  |  {} MiB",
                            ps.mode,
                            ps.last_us,
                            ps.avg_us,
                            ps.gpu_blits,
                            ps.cpu_blits,
                            ps.total_bytes >> 20,
                        ),
                        Modifier::empty(),
                        de_txt(if ps.gpu_blits > 0 { accent_cyan } else { text_muted }, 12.0),
                    );
                    Text(
                        format!("Network: {}  |  Audio: {}", sys_c.net_summary, sys_c.audio_summary),
                        Modifier::empty(),
                        de_txt(accent_green, 12.0),
                    );
                },
            );

            // Live DMA progress bar
            if let Some(ref lp) = loading_progress {
                let pct = if lp.total_bytes > 0 {
                    ((lp.done_bytes as f32) / (lp.total_bytes as f32)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let lp_c = lp.clone();
                Column(
                    Modifier::empty()
                        .fill_max_width()
                        .background(Color::from_rgb_u8(14, 28, 46))
                        .rounded_corners(10.0)
                        .border(1.0, accent_cyan, RoundedCornerShape::uniform(10.0))
                        .padding(14.0),
                    ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(8.0)),
                    move || {
                        Text(
                            format!("Loading {} ({}%)", lp_c.title, (pct * 100.0) as u32),
                            Modifier::empty(),
                            de_txt(text_primary, 15.0),
                        );
                        Text(
                            format!(
                                "{}  |  {} / {}  |  {} MB/s  |  {}",
                                lp_c.path,
                                fmt_size_gib(lp_c.done_bytes),
                                fmt_size_gib(lp_c.total_bytes),
                                lp_c.mb_per_sec,
                                lp_c.stage
                            ),
                            Modifier::empty(),
                            de_txt(accent_cyan, 12.0),
                        );
                        Row(
                            Modifier::empty()
                                .fill_max_width()
                                .height(12.0)
                                .background(Color::from_rgb_u8(20, 30, 48))
                                .rounded_corners(6.0),
                            RowSpec::default(),
                            move || {
                                Box(
                                    Modifier::empty()
                                        .weight(pct.max(0.01) * 100.0)
                                        .height(12.0)
                                        .background(accent_cyan)
                                        .rounded_corners(6.0),
                                    BoxSpec::default(),
                                    || {},
                                );
                                if pct < 0.999 {
                                    Box(
                                        Modifier::empty()
                                            .weight((1.0 - pct).max(0.001) * 100.0)
                                            .height(12.0),
                                        BoxSpec::default(),
                                        || {},
                                    );
                                }
                            },
                        );
                    },
                );
            }

            if let Some(ref err) = load_error {
                let es = err.clone();
                Box(
                    Modifier::empty()
                        .fill_max_width()
                        .background(Color::from_rgb_u8(69, 18, 30))
                        .rounded_corners(8.0)
                        .padding(10.0),
                    BoxSpec::default(),
                    move || {
                        Text(format!("Load error: {}", es), Modifier::empty(), de_txt(accent_rose, 12.5));
                    },
                );
            }

            let models_scanned = shared.borrow().models_scanned;
            Text(
                if !models_scanned && models.is_empty() {
                    String::from(
                        "Models not scanned at boot (0 ms) — click Scan Disks to discover .gguf files",
                    )
                } else {
                    format!("Discovered GGUF Models ({})", models.len())
                },
                Modifier::empty(),
                de_txt(text_primary, 13.5),
            );

            for (idx, m) in models.iter().enumerate() {
                let is_active = active_idx == Some(idx);
                let title = if m.title.is_empty() {
                    m.filename.clone()
                } else {
                    m.title.clone()
                };
                let meta = format!(
                    "{}  |  {}  |  arch: {}",
                    m.display_path(),
                    fmt_size_gib(m.size_bytes),
                    if m.arch.is_empty() { "unknown" } else { &m.arch }
                );
                let s_m = Rc::clone(&shared);
                Row(
                    Modifier::empty()
                        .fill_max_width()
                        .background(if is_active {
                            Color::from_rgb_u8(20, 52, 54).with_alpha(0.64)
                        } else {
                            Color::from_rgb_u8(20, 30, 50).with_alpha(0.54)
                        })
                        .rounded_corners(11.0)
                        .border(
                            1.0,
                            if is_active {
                                accent_green.with_alpha(0.75)
                            } else {
                                Color::from_rgb_u8(255, 255, 255).with_alpha(0.12)
                            },
                            RoundedCornerShape::uniform(11.0),
                        )
                        .padding_symmetric(14.0, 10.0),
                    RowSpec::default()
                        .horizontal_arrangement(LinearArrangement::SpaceBetween)
                        .vertical_alignment(VerticalAlignment::CenterVertically),
                    move || {
                        let t_l = title.clone();
                        let mt_l = meta.clone();
                        Column(
                            Modifier::empty().weight(1.0),
                            ColumnSpec::default()
                                .vertical_arrangement(LinearArrangement::spaced_by(2.0)),
                            move || {
                                Text(
                                    format!("{}. {}", idx + 1, t_l),
                                    Modifier::empty(),
                                    de_txt(text_primary, 13.5),
                                );
                                Text(mt_l.clone(), Modifier::empty(), de_txt(text_muted, 11.5));
                            },
                        );
                        let sm = Rc::clone(&s_m);
                        if is_active {
                            Row(
                                Modifier::empty(),
                                RowSpec::default()
                                    .horizontal_arrangement(LinearArrangement::spaced_by(6.0)),
                                move || {
                                    let sm_chat = Rc::clone(&sm);
                                    let sm_ul = Rc::clone(&sm);
                                    DeBtn(
                                        String::from("Open Chat"),
                                        Color::from_rgb_u8(14, 116, 144),
                                        text_primary,
                                        move || {
                                            sm_chat
                                                .borrow_mut()
                                                .actions
                                                .push(UiAction::WinOpen(AppId::Chat));
                                        },
                                    );
                                    DeBtn(
                                        String::from("Unload"),
                                        Color::from_rgb_u8(62, 24, 38),
                                        accent_rose,
                                        move || {
                                            sm_ul.borrow_mut().actions.push(UiAction::UnloadModel);
                                        },
                                    );
                                },
                            );
                        } else {
                            DeBtn(
                                String::from("Load Model"),
                                accent.with_alpha(0.28),
                                text_primary,
                                move || {
                                    sm.borrow_mut().actions.push(UiAction::LoadModel(idx));
                                },
                            );
                        }
                    },
                );
            }
        },
    );
}

fn truncate_label(name: &str, max_chars: usize) -> String {
    if name.chars().count() <= max_chars {
        return String::from(name);
    }
    let keep = max_chars.saturating_sub(1);
    let mut out: String = name.chars().take(keep).collect();
    out.push('…');
    out
}

fn native_dock_labels(
    items: &[crate::applications::Entry],
    max_chars: usize,
) -> Vec<(String, String, bool)> {
    let bases: Vec<String> = items
        .iter()
        .map(|item| truncate_label(&item.name, max_chars))
        .collect();
    items
        .iter()
        .enumerate()
        .map(|(i, item)| {
            let collides = items
                .iter()
                .enumerate()
                .any(|(j, other)| i != j && (other.name == item.name || bases[j] == bases[i]));
            if collides {
                let tag = item.status.run.unwrap_or(item.status.handle);
                let suffix = format!("#{tag}");
                let keep = max_chars.saturating_sub(suffix.len()).max(2);
                let prefix: String = item.name.chars().take(keep).collect();
                (suffix.clone(), format!("{prefix}{suffix}"), true)
            } else {
                let badge = if item.kind == "Monitor" {
                    String::from("MON")
                } else {
                    String::from("APP")
                };
                (badge, bases[i].clone(), false)
            }
        })
        .collect()
}

fn compute_dock_layout(
    screen_w: f32,
    dyn_apps: usize,
    run_native: usize,
    run_v2: usize,
) -> cranos_runtime::focus_contract::DockLayoutPlan {
    cranos_runtime::focus_contract::compute_dock_layout(
        screen_w,
        1 + DAILY_DOCK_APPS.len(),
        dyn_apps,
        run_native,
        run_v2,
    )
}

#[composable]
pub fn CranosApp(handle: UiHandle) {
    let shared = handle.0;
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
    let sc_kw_list = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let sc_fs_prev = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let sc_ed_list = remember(|| ScrollState::new(0.0)).with(|s| *s);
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
        if s.kiwix_list_scroll.is_none() {
            s.kiwix_list_scroll = Some(sc_kw_list);
        }
        if s.files_preview_scroll.is_none() {
            s.files_preview_scroll = Some(sc_fs_prev);
        }
        if s.editor_list_scroll.is_none() {
            s.editor_list_scroll = Some(sc_ed_list);
        }
    }
    let _ = rev.get();
    crate::gpu_compositor::count_ui_composition();
    cranpose::remember(|| {
        crate::clipboard::install_cranpose_clipboard();
    });
    let clip_snap = Rc::new(crate::clipboard::ui_snapshot(
        crate::live_window::active_binding(),
    ));
    let (
        clipboard_open,
        container_menu_open,
        open_tray_id,
        open_menubar_menu,
        active_native_window,
        active_native_title,
        cur_focus_gen,
    ) = {
        let d = &shared.borrow().desktop;
        (
            d.clipboard_open,
            d.container_menu_open,
            d.open_tray_id,
            d.open_menubar_menu,
            d.active_native_window,
            Rc::new(d.active_native_title.clone()),
            d.focus_gen,
        )
    };
    let host_trays = Rc::new(cranpose::menu_host::trays());
    let host_menu_bars = Rc::new(cranpose::menu_host::menu_bars());
    let focused_container = crate::live_window::focused_container_info();

    // Snapshot lightweight shared state in a single short RefCell borrow
    let (
        sys,
        models,
        active_model_idx,
        gpu_ready,
        gpu_status,
        ext4_count,
        ntfs_count,
        esp_count,
        triage_report,
        airgap_mode,
        loading_progress,
        load_error,
        messages,
        ai_scripts,
        draft,
        phase,
        thinking,
        tools_enabled,
        ring0_unlocked,
        accent_rgb,
        loopcd_label,
        power_label,
        thermal_pill,
        perf,
        caret_visible,
        visible_rects,
        focused_app,
        active_ws,
        ws_counts,
        layout_mode,
        launcher_open,
        power_menu_open,
        dock_overflow_open,
        context_menu,
        snap_preview,
        toast_text,
        active_input,
        clock_text,
        gpu,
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
        let wsc = [s.desktop.ws_open_count(0), s.desktop.ws_open_count(1)];
        (
            s.sys.clone(),
            s.discovered_models.clone(),
            s.active_model_idx,
            s.gpu_ready,
            s.gpu_status.clone(),
            s.ext4_count,
            s.ntfs_count,
            s.esp_count,
            s.triage_report.clone(),
            s.airgap_mode,
            s.loading_progress.clone(),
            s.load_error.clone(),
            s.messages.clone(),
            s.ai_scripts.clone(),
            s.draft.clone(),
            s.phase,
            s.thinking,
            s.tools_enabled,
            s.ring0_unlocked,
            s.accent_rgb,
            s.loopcd_label,
            s.power_label.clone(),
            s.thermal_pill.clone(),
            s.perf,
            s.caret_visible,
            s.desktop.visible_rects(),
            s.desktop.focused(),
            s.desktop.active_ws,
            wsc,
            s.desktop.layout,
            s.desktop.launcher_open,
            s.desktop.power_menu_open,
            s.desktop.dock_overflow_open,
            s.desktop.context_menu,
            s.desktop.snap_preview,
            s.desktop.toast_text.clone(),
            s.desktop.active_input,
            s.desktop.clock_text.clone(),
            s.desktop.gpu,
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

    let (bgr, bgg, bgb) = DESKTOP_BG_RGB;
    let bg_wallpaper = Color::from_rgb_u8(bgr, bgg, bgb);
    let bg_bar = Color::from_rgb_u8(14, 20, 34).with_alpha(0.72);
    let text_primary = Color::from_rgb_u8(238, 244, 252);
    let text_muted = Color::from_rgb_u8(138, 154, 180);
    let accent_cyan = Color::from_rgb_u8(accent_rgb.0, accent_rgb.1, accent_rgb.2);
    let accent_green = Color::from_rgb_u8(74, 222, 128);
    let accent_amber = Color::from_rgb_u8(251, 191, 36);
    let accent_rose = Color::from_rgb_u8(251, 113, 133);

    let (status_label, status_bg, status_fg) = if loading_progress.is_some() {
        (
            String::from("LOADING"),
            Color::from_rgb_u8(14, 48, 72),
            accent_cyan,
        )
    } else if !sys.has_model {
        (
            String::from("DESKTOP"),
            Color::from_rgb_u8(26, 36, 56),
            text_muted,
        )
    } else {
        match phase {
            SessionPhase::Idle => (
                String::from("READY"),
                Color::from_rgb_u8(16, 56, 36),
                accent_green,
            ),
            SessionPhase::Prefilling {
                done,
                total,
                kv_base,
                is_tool,
            } => (
                if is_tool {
                    format!("TOOL {}/{}", done, total)
                } else if kv_base > 0 {
                    format!("PREFILL +{}/{}", done, total)
                } else {
                    format!("PREFILL {}/{}", done, total)
                },
                Color::from_rgb_u8(68, 48, 12),
                accent_amber,
            ),
            SessionPhase::Generating => (
                String::from("STREAMING"),
                Color::from_rgb_u8(12, 54, 74),
                accent_cyan,
            ),
        }
    };

    let kiwix_total_bytes: u64 = kiwix_state.catalog.iter().map(|z| z.size_bytes).sum();
    let kiwix_size_label = if kiwix_total_bytes >= 1024 * 1024 * 1024 {
        format!("{} GiB", kiwix_total_bytes / (1024 * 1024 * 1024))
    } else {
        fmt_size_compact(kiwix_total_bytes)
    };

    let mut dynamic_apps: Vec<AppId> = ALL_APPS
        .into_iter()
        .filter(|id| !DAILY_DOCK_APPS.contains(id) && win_flags[id.index()].0)
        .collect();
    if let Some(foc) = focused_app
        && let Some(pos) = dynamic_apps.iter().position(|&id| id == foc)
        && pos > 0
    {
        dynamic_apps.remove(pos);
        dynamic_apps.insert(0, foc);
    }
    let running_native: Vec<_> = crate::applications::entries()
        .into_iter()
        .filter(|item| item.status.run.is_some())
        .collect();
    let v2_task_count = crate::live_window::v2_dock_task_count();
    let dock_layout = compute_dock_layout(
        ws_w,
        dynamic_apps.len(),
        running_native.len(),
        v2_task_count,
    );
    let native_labels = native_dock_labels(&running_native, dock_layout.max_chars);
    let v2_tasks = crate::live_window::v2_dock_tasks(dock_layout.max_chars);
    let vis_v2_len = dock_layout.vis_v2_tasks.min(v2_tasks.len());
    let overflow_apps: Vec<AppId> = dynamic_apps[dock_layout.vis_dynamic_apps..].to_vec();
    let overflow_native: Vec<(u64, String, Option<u64>, bool)> = running_native
        [dock_layout.vis_running_native..]
        .iter()
        .enumerate()
        .map(|(i, item)| {
            let collides = native_labels[dock_layout.vis_running_native + i].2;
            (
                item.status.handle,
                item.name.clone(),
                item.status.run,
                collides,
            )
        })
        .collect();
    let overflow_v2 = v2_tasks[vis_v2_len..].to_vec();
    let overflow_count = overflow_apps.len() + overflow_native.len() + overflow_v2.len();
    let vis_dynamic_apps: Vec<AppId> = dynamic_apps[..dock_layout.vis_dynamic_apps].to_vec();
    let vis_running_native: Vec<(u64, String, String)> = running_native
        [..dock_layout.vis_running_native]
        .iter()
        .enumerate()
        .map(|(i, item)| {
            (
                item.status.handle,
                native_labels[i].0.clone(),
                native_labels[i].1.clone(),
            )
        })
        .collect();
    let vis_v2_tasks = v2_tasks[..vis_v2_len].to_vec();

    let glows = DESKTOP_GLOW_RGBS;
    Box(
        Modifier::empty().fill_max_size().background(bg_wallpaper),
        BoxSpec::default(),
        move || {
            // Full-bleed macOS-inspired luminous aurora glows painted behind Top Bar,
            // Workspace windows, and Floating Glass Dock so real backdrop blur refracts them.
            Box(
                Modifier::empty()
                    .absolute_offset(-120.0, -140.0)
                    .size_points(860.0, 860.0)
                    .background(
                        Color::from_rgb_u8(glows[0].0, glows[0].1, glows[0].2).with_alpha(0.22),
                    )
                    .rounded_corners(430.0),
                BoxSpec::default(),
                || {},
            );
            Box(
                Modifier::empty()
                    .absolute_offset(ws_w - 620.0, ws_h - 460.0)
                    .size_points(860.0, 860.0)
                    .background(
                        Color::from_rgb_u8(glows[1].0, glows[1].1, glows[1].2).with_alpha(0.20),
                    )
                    .rounded_corners(430.0),
                BoxSpec::default(),
                || {},
            );
            Box(
                Modifier::empty()
                    .absolute_offset(ws_w * 0.32, ws_h * 0.16)
                    .size_points(620.0, 620.0)
                    .background(
                        Color::from_rgb_u8(glows[2].0, glows[2].1, glows[2].2).with_alpha(0.15),
                    )
                    .rounded_corners(310.0),
                BoxSpec::default(),
                || {},
            );
            let shared = Rc::clone(&shared);
            let clip_snap = Rc::clone(&clip_snap);
            let host_trays = Rc::clone(&host_trays);
            let host_menu_bars = Rc::clone(&host_menu_bars);
            let focused_container = focused_container.clone();
            let status_label = status_label.clone();
            let sys = sys.clone();
            let thermal_pill = thermal_pill.clone();
            let clock_text = clock_text.clone();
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
            let toast_text = toast_text.clone();
            let overflow_apps = overflow_apps.clone();
            let overflow_native = overflow_native.clone();
            let overflow_v2 = overflow_v2.clone();
            let vis_dynamic_apps = vis_dynamic_apps.clone();
            let vis_running_native = vis_running_native.clone();
            let vis_v2_tasks = vis_v2_tasks.clone();
            let active_native_title_col = Rc::clone(&active_native_title);
            Column(
                Modifier::empty().fill_max_size(),
                ColumnSpec::default(),
                move || {
                    // ===== 1. FROSTED LIQUID GLASS TOP PANEL BAR (38 px) =====
                    let s_top = Rc::clone(&shared);
                    let clip_top_bar = Rc::clone(&clip_snap);
                    let trays_top = Rc::clone(&host_trays);
                    let bars_top = Rc::clone(&host_menu_bars);
                    let nt_top = Rc::clone(&active_native_title_col);
                    let fctr_top = focused_container.clone();
                    let st_lbl = status_label.clone();
                    let model_nm = sys.model_name.clone();
                    let th_pill = thermal_pill.clone();
                    let clk = clock_text.clone();
                    Row(
                        Modifier::empty()
                            .fill_max_width()
                            .height(TOP_BAR_H)
                            .backdrop_blur(Dp(16.0))
                            .background(bg_bar)
                            .padding_symmetric(14.0, 0.0),
                RowSpec::default()
                    .horizontal_arrangement(LinearArrangement::SpaceBetween)
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    // Top-left: Global System Menu Bar (CranOS | Workspaces | Focused App | App MenuBar | Container)
                    let s_l = Rc::clone(&s_top);
                    let bars_l = Rc::clone(&bars_top);
                    let nt_l = Rc::clone(&nt_top);
                    let fctr_l = fctr_top.clone();
                    let stl = st_lbl.clone();
                    let mn = model_nm.clone();
                    Row(
                        Modifier::empty(),
                        RowSpec::default()
                            .horizontal_arrangement(LinearArrangement::spaced_by(8.0))
                            .vertical_alignment(VerticalAlignment::CenterVertically),
                        move || {
                            let s_app = Rc::clone(&s_l);
                            Button(
                                Modifier::empty()
                                    .test_tag("bar:launcher")
                                    .background(if launcher_open {
                                        accent_cyan.with_alpha(0.28)
                                    } else {
                                        Color::from_rgb_u8(20, 30, 50)
                                    })
                                    .rounded_corners(7.0)
                                    .border(
                                        1.0,
                                        if launcher_open {
                                            accent_cyan
                                        } else {
                                            Color::from_rgb_u8(42, 58, 86)
                                        },
                                        RoundedCornerShape::uniform(7.0),
                                    )
                                    .padding_symmetric(10.0, 4.0),
                                ButtonSpec::default(),
                                move || {
                                    let mut sh = s_app.borrow_mut();
                                    let next = !sh.desktop.launcher_open;
                                    sh.desktop.close_popovers();
                                    sh.desktop.launcher_open = next;
                                    sh.notify();
                                },
                                move || {
                                    Text("CranOS", Modifier::empty(), de_txt(text_primary, 13.0));
                                },
                            );
                            // Compact virtual workspace switcher (`1` | `2`)
                            let s_wsw = Rc::clone(&s_l);
                            Row(
                                Modifier::empty()
                                    .background(Color::from_rgb_u8(16, 24, 40))
                                    .rounded_corners(7.0)
                                    .border(
                                        1.0,
                                        Color::from_rgb_u8(36, 50, 74),
                                        RoundedCornerShape::uniform(7.0),
                                    )
                                    .padding_symmetric(3.0, 2.0),
                                RowSpec::default()
                                    .horizontal_arrangement(LinearArrangement::spaced_by(2.0))
                                    .vertical_alignment(VerticalAlignment::CenterVertically),
                                move || {
                                    for ws in 0..2u8 {
                                        let is_cur = active_ws == ws;
                                        let cnt = ws_counts[ws as usize];
                                        let lbl = if cnt > 0 && !is_cur {
                                            format!("{}*", ws + 1)
                                        } else {
                                            format!("{}", ws + 1)
                                        };
                                        let sw = Rc::clone(&s_wsw);
                                        Button(
                                            Modifier::empty()
                                                .background(if is_cur {
                                                    accent_cyan.with_alpha(0.26)
                                                } else {
                                                    Color::from_rgb_u8(0, 0, 0).with_alpha(0.0)
                                                })
                                                .rounded_corners(5.0)
                                                .padding_symmetric(7.0, 2.0),
                                            ButtonSpec::default(),
                                            move || {
                                                sw.borrow_mut()
                                                    .actions
                                                    .push(UiAction::SwitchWorkspace(ws));
                                            },
                                            move || {
                                                Text(
                                                    lbl.clone(),
                                                    Modifier::empty(),
                                                    de_txt(
                                                        if is_cur { text_primary } else { text_muted },
                                                        11.0,
                                                    ),
                                                );
                                            },
                                        );
                                    }
                                },
                            );
                            let v2_foc_lbl = crate::live_window::v2_focused_label();
                            let focused_bar = if focused_app == Some(AppId::Guest) || v2_foc_lbl.is_some() {
                                None
                            } else if let Some(active_win) = active_native_window {
                                bars_l.iter().find(|b| b.window == Some(active_win))
                            } else {
                                None
                            };
                            let nt_opt = nt_l.as_deref();
                            if let Some((_, ref v2_title, _)) = v2_foc_lbl {
                                Text(v2_title.clone(), Modifier::empty(), de_txt(text_primary, 12.5));
                            } else if let Some(fid) = focused_app {
                                let app_title = if fid == AppId::Guest {
                                    fctr_l
                                        .as_ref()
                                        .map(|c| c.label.clone())
                                        .unwrap_or_else(|| String::from(fid.title()))
                                } else if let Some(nt) = nt_opt
                                    && focused_bar.is_some()
                                    && !nt.is_empty()
                                {
                                    String::from(nt)
                                } else {
                                    String::from(fid.title())
                                };
                                Text(app_title, Modifier::empty(), de_txt(text_primary, 12.5));
                            } else if let Some(nt) = nt_opt
                                && focused_bar.is_some()
                                && !nt.is_empty()
                            {
                                Text(String::from(nt), Modifier::empty(), de_txt(text_primary, 12.5));
                            }
                            if let Some(bar) = focused_bar {
                                let owner = bar.owner;
                                for (m_idx, menu) in bar.menus.iter().enumerate() {
                                    let is_open = matches!(
                                        open_menubar_menu,
                                        Some((o, i, fg, _))
                                            if o == owner && i == m_idx && fg == cur_focus_gen
                                    );
                                    let title = menu.title.clone();
                                    let s_mb = Rc::clone(&s_l);
                                    Button(
                                        Modifier::empty()
                                            .background(if is_open {
                                                accent_cyan.with_alpha(0.26)
                                            } else {
                                                Color::from_rgb_u8(0, 0, 0).with_alpha(0.0)
                                            })
                                            .rounded_corners(6.0)
                                            .padding_symmetric(8.0, 3.5),
                                        ButtonSpec::default(),
                                        move || {
                                            let mut sh = s_mb.borrow_mut();
                                            let fg = sh.desktop.focus_gen;
                                            let mrev = cranpose::menu_host::revision();
                                            let already = matches!(
                                                sh.desktop.open_menubar_menu,
                                                Some((o, i, f, _))
                                                    if o == owner && i == m_idx && f == fg
                                            );
                                            let next = if already {
                                                None
                                            } else {
                                                Some((owner, m_idx, fg, mrev))
                                            };
                                            sh.desktop.close_popovers();
                                            sh.desktop.open_menubar_menu = next;
                                            sh.notify();
                                        },
                                        move || {
                                            Text(
                                                title.clone(),
                                                Modifier::empty(),
                                                de_txt(text_primary, 12.0),
                                            );
                                        },
                                    );
                                }
                            }
                            if (focused_app == Some(AppId::Guest) || v2_foc_lbl.is_some())
                                && fctr_l.is_some()
                            {
                                let s_cm = Rc::clone(&s_l);
                                Button(
                                    Modifier::empty()
                                        .background(if container_menu_open {
                                            accent_cyan.with_alpha(0.28)
                                        } else {
                                            Color::from_rgb_u8(20, 30, 50)
                                        })
                                        .rounded_corners(6.0)
                                        .border(
                                            1.0,
                                            if container_menu_open {
                                                accent_cyan
                                            } else {
                                                Color::from_rgb_u8(42, 58, 86)
                                            },
                                            RoundedCornerShape::uniform(6.0),
                                        )
                                        .padding_symmetric(8.0, 3.5),
                                    ButtonSpec::default(),
                                    move || {
                                        let mut sh = s_cm.borrow_mut();
                                        let next = !sh.desktop.container_menu_open;
                                        sh.desktop.close_popovers();
                                        sh.desktop.container_menu_open = next;
                                        sh.notify();
                                    },
                                    move || {
                                        Text(
                                            "Container",
                                            Modifier::empty(),
                                            de_txt(text_primary, 12.0),
                                        );
                                    },
                                );
                            }
                            DePill(stl.clone(), status_bg, status_fg);
                            if airgap_mode {
                                DePill(
                                    String::from("AIR-GAP"),
                                    Color::from_rgb_u8(88, 22, 36),
                                    accent_amber,
                                );
                            }
                            if !mn.is_empty() && sys.has_model {
                                Text(mn.clone(), Modifier::empty(), de_txt(accent_cyan, 12.0));
                            }
                        },
                    );

                    // Top-right: Live App System Tray icons + GPU/Perf + Float/Tile + Audio + Clip + Thermal + Clock
                    let s_r = Rc::clone(&s_top);
                    let clip_r = Rc::clone(&clip_top_bar);
                    let trays_r = Rc::clone(&trays_top);
                    let thp = th_pill.clone();
                    let cl = clk.clone();
                    Row(
                        Modifier::empty(),
                        RowSpec::default()
                            .horizontal_arrangement(LinearArrangement::spaced_by(8.0))
                            .vertical_alignment(VerticalAlignment::CenterVertically),
                        move || {
                            for tray in trays_r.iter() {
                                let owner = tray.owner;
                                let is_open = open_tray_id == Some(owner);
                                let has_menu = !tray.spec.menu.is_empty();
                                let icon = tray.spec.icon.clone();
                                let s_tr = Rc::clone(&s_r);
                                Button(
                                    Modifier::empty()
                                        .background(if is_open {
                                            accent_cyan.with_alpha(0.28)
                                        } else {
                                            Color::from_rgb_u8(18, 28, 46)
                                        })
                                        .rounded_corners(6.0)
                                        .border(
                                            1.0,
                                            if is_open {
                                                accent_cyan
                                            } else {
                                                Color::from_rgb_u8(36, 52, 78)
                                            },
                                            RoundedCornerShape::uniform(6.0),
                                        )
                                        .padding_symmetric(5.0, 3.0),
                                    ButtonSpec::default(),
                                    move || {
                                        if !has_menu {
                                            let _ = cranpose::menu_host::invoke_tray_action(owner);
                                            let mut sh = s_tr.borrow_mut();
                                            sh.desktop.close_popovers();
                                            sh.notify();
                                        } else {
                                            let mut sh = s_tr.borrow_mut();
                                            let next = if sh.desktop.open_tray_id == Some(owner) {
                                                None
                                            } else {
                                                Some(owner)
                                            };
                                            sh.desktop.close_popovers();
                                            sh.desktop.open_tray_id = next;
                                            sh.notify();
                                        }
                                    },
                                    move || {
                                        Image(
                                            Painter::from_bitmap(icon.clone()),
                                            None,
                                            Modifier::empty().size_points(16.0, 16.0),
                                            Alignment::CENTER,
                                            ContentScale::Fit,
                                            1.0,
                                            None,
                                        );
                                    },
                                );
                            }
                            use crate::gpu_status::GpuStatus;
                            if gpu != GpuStatus::Idle {
                                let color = match gpu {
                                    GpuStatus::Failed | GpuStatus::Quarantined => accent_rose,
                                    GpuStatus::Starting | GpuStatus::Stopping => accent_amber,
                                    _ => accent_cyan,
                                };
                                DePill(gpu.label(), Color::from_rgb_u8(14, 42, 60), color);
                            }
                            if perf.last_tok_per_sec_x10 > 0 {
                                DePill(
                                    format!(
                                        "{} tok/s | {} GB/s | CTX {}",
                                        fmt_tenths(perf.last_tok_per_sec_x10),
                                        fmt_tenths(perf.last_gb_per_sec_x10),
                                        perf.kv_pos
                                    ),
                                    Color::from_rgb_u8(14, 42, 60),
                                    accent_cyan,
                                );
                            }
                            let s_lay = Rc::clone(&s_r);
                            DeChip(
                                match layout_mode {
                                    LayoutMode::Floating => String::from("Float"),
                                    LayoutMode::Tiled => String::from("Tile"),
                                },
                                layout_mode == LayoutMode::Tiled,
                                accent_cyan,
                                move || {
                                    s_lay.borrow_mut().actions.push(UiAction::ToggleLayout);
                                },
                            );
                            let s_aud_top = Rc::clone(&s_r);
                            let aud_snap = crate::audio::snapshot();
                            let aud_muted = aud_snap.cfg.muted || aud_snap.cfg.volume_pct == 0;
                            let aud_lbl = aud_snap.top_bar_label();
                            DeChip(
                                aud_lbl,
                                !aud_muted && (aud_snap.speakers_active || aud_snap.headset_active),
                                if aud_muted { accent_amber } else { accent_cyan },
                                move || {
                                    let mut sh = s_aud_top.borrow_mut();
                                    sh.system_tab = crate::system_ui::SystemTab::Audio;
                                    sh.desktop.open_or_focus(AppId::Triage);
                                    sh.desktop.close_popovers();
                                    sh.notify();
                                },
                            );
                            let s_clip_top = Rc::clone(&s_r);
                            let clip_top = Rc::clone(&clip_r);
                            let clip_lbl = if clip_top.focused_needs_approval {
                                format!("Clip ({}) *", clip_top.entry_count)
                            } else if clip_top.entry_count > 0 {
                                format!("Clip ({})", clip_top.entry_count)
                            } else {
                                String::from("Clip")
                            };
                            Button(
                                Modifier::empty()
                                    .background(if clipboard_open {
                                        accent_cyan.with_alpha(0.28)
                                    } else if clip_top.focused_needs_approval {
                                        Color::from_rgb_u8(120, 72, 16)
                                    } else {
                                        Color::from_rgb_u8(18, 28, 46)
                                    })
                                    .rounded_corners(6.0)
                                    .border(
                                        1.0,
                                        if clip_top.focused_needs_approval {
                                            accent_amber
                                        } else if clipboard_open {
                                            accent_cyan
                                        } else {
                                            Color::from_rgb_u8(36, 52, 78)
                                        },
                                        RoundedCornerShape::uniform(6.0),
                                    )
                                    .padding_symmetric(8.0, 3.5),
                                ButtonSpec::default(),
                                move || {
                                    let mut sh = s_clip_top.borrow_mut();
                                    let next = !sh.desktop.clipboard_open;
                                    sh.desktop.close_popovers();
                                    sh.desktop.clipboard_open = next;
                                    sh.notify();
                                },
                                move || {
                                    Text(
                                        clip_lbl.clone(),
                                        Modifier::empty(),
                                        de_txt(
                                            if clip_top.focused_needs_approval {
                                                Color::from_rgb_u8(254, 240, 138)
                                            } else {
                                                text_primary
                                            },
                                            11.5,
                                        ),
                                    );
                                },
                            );
                            if !thp.is_empty() {
                                let s_pw = Rc::clone(&s_r);
                                let thp_btn = thp.clone();
                                Button(
                                    Modifier::empty()
                                        .background(Color::from_rgb_u8(20, 30, 48))
                                        .rounded_corners(6.0)
                                        .padding_symmetric(8.0, 3.5),
                                    ButtonSpec::default(),
                                    move || {
                                        let mut sh = s_pw.borrow_mut();
                                        let next = !sh.desktop.power_menu_open;
                                        sh.desktop.close_popovers();
                                        sh.desktop.power_menu_open = next;
                                        sh.notify();
                                    },
                                    move || {
                                        Text(thp_btn.clone(), Modifier::empty(), de_txt(accent_amber, 11.5));
                                    },
                                );
                            }
                            let s_clk = Rc::clone(&s_r);
                            let cl_btn = cl.clone();
                            Button(
                                Modifier::empty()
                                    .background(if power_menu_open {
                                        accent_cyan.with_alpha(0.24)
                                    } else {
                                        Color::from_rgb_u8(18, 26, 44)
                                    })
                                    .rounded_corners(6.0)
                                    .padding_symmetric(9.0, 3.5),
                                ButtonSpec::default(),
                                move || {
                                    let mut sh = s_clk.borrow_mut();
                                    let next = !sh.desktop.power_menu_open;
                                    sh.desktop.close_popovers();
                                    sh.desktop.power_menu_open = next;
                                    sh.notify();
                                },
                                move || {
                                    Text(cl_btn.clone(), Modifier::empty(), de_txt(text_primary, 12.0));
                                },
                            );
                        },
                    );
                },
            );

            // Top bar specular glass hairline
            Box(
                Modifier::empty()
                    .fill_max_width()
                    .height(1.0)
                    .background(Color::from_rgb_u8(255, 255, 255).with_alpha(0.11)),
                BoxSpec::default(),
                || {},
            );

            // ===== 2. DESKTOP WORKSPACE (WALLPAPER + WINDOWS + POPOVERS) =====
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
            let toast_ws = toast_text.clone();
            let ov_apps_ws = overflow_apps.clone();
            let ov_native_ws = overflow_native.clone();
            let ov_v2_ws = overflow_v2.clone();
            let clip_ws = Rc::clone(&clip_snap);

            let host_trays_ws = Rc::clone(&host_trays);
            let host_menu_bars_ws = Rc::clone(&host_menu_bars);
            let focused_container_ws = focused_container.clone();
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
                    // Subtle bare-metal desktop watermark (visible when floating or desktop shown)
                    let wm_sub = format!(
                        "Workspace {}  |  {} cores  |  {} GiB RAM  |  {} Kiwix ({})  |  Zero Linux",
                        active_ws + 1,
                        sys_ws.physical_cores,
                        sys_ws.ram_mib / 1024,
                        kw_ws.catalog.len(),
                        kw_sz_ws
                    );
                    Column(
                        Modifier::empty()
                            .absolute_offset((ws_w * 0.5 - 260.0).max(20.0), (ws_h * 0.42).max(20.0))
                            .width(520.0),
                        ColumnSpec::default()
                            .horizontal_alignment(HorizontalAlignment::CenterHorizontally)
                            .vertical_arrangement(LinearArrangement::spaced_by(6.0)),
                        move || {
                            Text(
                                "CranOS v0.22",
                                Modifier::empty(),
                                de_txt(Color::from_rgb_u8(148, 163, 184).with_alpha(0.28), 34.0),
                            );
                            Text(
                                wm_sub.clone(),
                                Modifier::empty(),
                                de_txt(Color::from_rgb_u8(148, 163, 184).with_alpha(0.24), 12.5),
                            );
                        },
                    );

                    // Translucent ghost preview while dragging a window into an edge snap zone
                    if let Some(zone) = snap_preview {
                        let sr = zone.rect_for(ws_w, ws_h);
                        let snap_cfg = WindowConfig::borderless("__snap_preview", sr.w, sr.h)
                            .with_position(sr.x, TOP_BAR_H + sr.y)
                            .with_transparent(true)
                            .with_shadow(false)
                            .with_level(WindowLevel::AlwaysOnTop)
                            .with_focus(WindowFocus::Never);
                        Box(
                            Modifier::empty()
                                .window(snap_cfg)
                                .size_points(sr.w, sr.h)
                                .background(accent_cyan.with_alpha(0.14))
                                .rounded_corners(12.0)
                                .border(
                                    2.0,
                                    accent_cyan.with_alpha(0.75),
                                    RoundedCornerShape::uniform(12.0),
                                ),
                            BoxSpec::default().content_alignment(Alignment::CENTER),
                            move || {
                                DePill(
                                    format!("Snap: {}", zone.label()),
                                    Color::from_rgb_u8(12, 34, 54),
                                    accent_cyan,
                                );
                            },
                        );
                    }

                    // Render visible windows back-to-front in Z-order
                    let floating = layout_mode == LayoutMode::Floating;
                    let fg_uses_v2 = crate::live_window::foreground_uses_v2();
                    for &(id, rect) in &rects {
                        if id == AppId::Guest && fg_uses_v2 {
                            continue;
                        }
                        let is_foc = focused_app == Some(id);
                        let is_max = win_flags[id.index()].2;
                        let subtitle = match id {
                            AppId::Chat => {
                                if sys_ws.has_model {
                                    sys_ws.model_name.clone()
                                } else {
                                    String::from("No model loaded")
                                }
                            }
                            AppId::Kiwix => format!(
                                "{} {} | {} offline",
                                kw_ws.catalog.len(),
                                if kw_ws.catalog.len() == 1 { "archive" } else { "archives" },
                                kw_sz_ws
                            ),
                            AppId::Files => fs_ws.current_path.clone(),
                            AppId::Editor => format!(
                                "{}{} | {}",
                                ed_ws.filename,
                                if ed_ws.dirty { "*" } else { "" },
                                if ed_ws.is_asm { "x86_64 Ring-3 W^X" } else { "CranScript" }
                            ),
                            AppId::Web => String::from("TLS 1.3 Mozilla Verified"),
                            AppId::Models => {
                                format!("{} GGUF | {}", models_ws.len(), gstat_ws)
                            }
                            AppId::Triage => String::from("Storage, Network, Displays & Hardware"),
                            AppId::Terminal => String::from("CranScript & Ring-3 Sandbox"),
                            AppId::Guest => crate::live_window::subtitle(),
                            AppId::ComposeApp => crate::compose_rt::active_app_name(),
                            AppId::CranVr => {
                                if crate::vr_runtime::is_connected() {
                                    String::from("Quest Connected")
                                } else {
                                    String::from("Waiting for Headset")
                                }
                            }
                        };

                        let s_win = Rc::clone(&s_ws);
                        let sc = win_scrolls[id.index()];
                        let window_key = if id == AppId::Guest {
                            (crate::live_window::surface() << 8) | id.index() as u64
                        } else { id.index() as u64 };
                        key(window_key, || match id {
                            AppId::Guest => {
                                let controls = Rc::clone(&s_win);
                                WindowFrame(
                                    id, rect, subtitle, is_foc, floating, is_max, s_win,
                                    move || {
                                        let controls = Rc::clone(&controls);
                                        let select = Rc::clone(&controls);
                                        let toggle_boot = Rc::clone(&controls);
                                        let configure = Rc::clone(&controls);
                                        crate::live_window::GuestView(
                                            rev.get(),
                                            sc,
                                            move |entry, temporary| {
                                                controls
                                                    .borrow_mut()
                                                    .actions
                                                    .push(UiAction::StartGuest(entry, temporary));
                                            },
                                            move |from, to| {
                                                select
                                                    .borrow_mut()
                                                    .actions
                                                    .push(UiAction::SelectGuest(from, to));
                                            },
                                            move |key, enabled| {
                                                toggle_boot.borrow_mut().actions.push(
                                                    UiAction::UpdateConfig(
                                                        crate::system_config::ConfigChange::SetBootOnStart {
                                                            app: cranos_runtime::system_config::BootApp::Container(key),
                                                            enabled,
                                                        },
                                                    ),
                                                );
                                            },
                                            move |idx| {
                                                configure
                                                    .borrow_mut()
                                                    .actions
                                                    .push(UiAction::OpenContainerEditor(idx));
                                            },
                                        );
                                    },
                                );
                            }
                            AppId::Chat => {
                                let mc = msgs_ws.clone();
                                let scc = scr_ws.clone();
                                let dr = drf_ws.clone();
                                let mn = sys_ws.model_name.clone();
                                let md = sys_ws.model_detail.clone();
                                let hm = sys_ws.has_model;
                                let ht = sys_ws.has_tools;
                                let il = sys_ws.is_looped;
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
                                        ChatWindowView(
                                            mc.clone(),
                                            scc.clone(),
                                            dr.clone(),
                                            phase,
                                            thinking,
                                            tools_enabled,
                                            hm,
                                            ht,
                                            il,
                                            loopcd_label,
                                            mn.clone(),
                                            md.clone(),
                                            is_foc && active_input == InputTarget::ChatDraft,
                                            caret_visible,
                                            accent_cyan,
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
                                            is_foc && active_input == InputTarget::KiwixQuery,
                                            caret_visible,
                                            hm,
                                            sc_kw_list,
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
                                        FilesView(
                                            fs.clone(),
                                            ext4_count,
                                            ntfs_count,
                                            esp_count,
                                            is_foc && active_input == InputTarget::FilesSearch,
                                            caret_visible,
                                            hm,
                                            sc,
                                            sc_fs_prev,
                                            Rc::clone(&sh),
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
                                            is_foc && active_input == InputTarget::EditorName,
                                            is_foc && active_input == InputTarget::EditorBody,
                                            caret_visible,
                                            hm,
                                            sc_ed_list,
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
                                            is_foc && active_input == InputTarget::WebQuery,
                                            caret_visible,
                                            hm,
                                            sc,
                                            Rc::clone(&sh),
                                        );
                                    },
                                );
                            }
                            AppId::Models => {
                                let sy = sys_ws.clone();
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
                                        ModelsWindowView(
                                            sy.clone(),
                                            md.clone(),
                                            active_model_idx,
                                            gpu_ready,
                                            gs.clone(),
                                            lp.clone(),
                                            er.clone(),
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
                                let (sys_tab, stor_snap, cont_ed, inst_q, hk_rec, disp_out, virt_disp, wifi_ui, cur_input) = {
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
                                        sh_b.desktop.active_input,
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
                                    has_model: hm,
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
                                    active_input: cur_input,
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
                                            is_foc && active_input == InputTarget::TerminalCmd,
                                            caret_visible,
                                            sc,
                                            Rc::clone(&sh),
                                        );
                                    },
                                );
                            }
                            AppId::ComposeApp => {
                                let (ar, ag, ab) = id.accent_rgb();
                                let win_accent = Color::from_rgb_u8(ar, ag, ab);
                                WindowFrame(
                                    id,
                                    rect,
                                    subtitle,
                                    is_foc,
                                    floating,
                                    is_max,
                                    s_win,
                                    move || {
                                        crate::compose_rt::ComposeAppsView(win_accent, rev.get());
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
                    crate::tasks::TaskWindows(crate::tasks::view_revision());
                    crate::interactive::Windows(crate::interactive::revision());
                    crate::native::Windows(crate::native::revision());
                    crate::embedded_apps::mount_all();

                    // Floating App Launcher Popover (top-left, AlwaysOnTop window surface)
                    if launcher_open {
                        let s_menu = Rc::clone(&s_ws);
                        let saved: Vec<_> = crate::applications::entries()
                            .into_iter()
                            .filter(|item| item.pinned)
                            .collect();
                        let container_catalog = crate::live_window::catalog();
                        let container_count = container_catalog
                            .iter()
                            .filter(|e| !cranos_runtime::app_model::is_demo_or_combo_entry(e))
                            .count();
                        let boot_cfg = crate::system_config::snapshot();
                        let container_boot_count = container_catalog
                            .iter()
                            .filter(|e| {
                                !cranos_runtime::app_model::is_demo_or_combo_entry(e)
                                    && boot_cfg.container_boot_on_start(e)
                            })
                            .count();
                        let menu_scroll = remember(|| ScrollState::new(0.0)).with(|s| *s);
                        let height = (620.0
                            + 40.0 * saved.len() as f32
                            + 44.0 * container_count.min(4) as f32)
                            .min(ws_h - 16.0);
                        let launcher_cfg = WindowConfig::borderless("__launcher", 404.0, height)
                            .with_position(12.0, TOP_BAR_H + 8.0)
                            .with_transparent(true)
                            .with_shadow(false)
                            .with_level(WindowLevel::AlwaysOnTop);
                        Column(
                            Modifier::empty()
                                .window(launcher_cfg)
                                .width(404.0)
                                .background(Color::from_rgb_u8(16, 23, 38).with_alpha(0.76))
                                .rounded_corners(15.0)
                                .border(
                                    1.0,
                                    Color::from_rgb_u8(255, 255, 255).with_alpha(0.18),
                                    RoundedCornerShape::uniform(15.0),
                                )
                                .vertical_scroll(menu_scroll, false)
                                .padding(12.0),
                            ColumnSpec::default()
                                .vertical_arrangement(LinearArrangement::spaced_by(5.0)),
                            move || {
                                Text(
                                    "APPLICATIONS",
                                    Modifier::empty().padding_symmetric(4.0, 2.0),
                                    de_txt(text_muted, 10.5),
                                );
                                for item in &saved {
                                    let shared = Rc::clone(&s_menu);
                                    let target = item.status.handle;
                                    let title = item.name.clone();
                                    let kind = item.kind;
                                    Button(
                                        Modifier::empty()
                                            .test_tag(format!("launcher:run:{target}"))
                                            .fill_max_width()
                                            .background(Color::from_rgb_u8(23, 52, 63))
                                            .rounded_corners(8.0)
                                            .padding_symmetric(12.0, 8.0),
                                        ButtonSpec::default(),
                                        move || {
                                            shared
                                                .borrow_mut()
                                                .actions
                                                .push(UiAction::OpenApplication(target));
                                        },
                                        move || {
                                            let title = title.clone();
                                            Row(
                                                Modifier::empty().fill_max_width(),
                                                RowSpec::default().horizontal_arrangement(
                                                    LinearArrangement::SpaceBetween,
                                                ),
                                                move || {
                                                    Text(
                                                        title.clone(),
                                                        Modifier::empty(),
                                                        de_txt(text_primary, 13.0),
                                                    );
                                                    Text(
                                                        kind,
                                                        Modifier::empty(),
                                                        de_txt(accent_cyan, 11.5),
                                                    );
                                                },
                                            );
                                        },
                                    );
                                }

                                // Layer 2: Containerized Linux applications (routes through trusted GuestView launcher)
                                Text(
                                    "CONTAINERS",
                                    Modifier::empty().padding_symmetric(4.0, 3.0),
                                    de_txt(text_muted, 10.0),
                                );
                                {
                                    let id = AppId::Guest;
                                    let (r, g, b) = id.accent_rgb();
                                    let ac = Color::from_rgb_u8(r, g, b);
                                    let is_open = win_flags[id.index()].0;
                                    let sm = Rc::clone(&s_menu);
                                    let sub = if container_count > 0 && container_boot_count > 0 {
                                        format!("{container_count} installed ({container_boot_count} boot on start)")
                                    } else if container_count > 0 {
                                        format!("{container_count} installed — Saved / Temporary sessions")
                                    } else {
                                        String::from("Isolated Linux application launcher")
                                    };
                                    Button(
                                        Modifier::empty()
                                            .test_tag("launcher:containers")
                                            .fill_max_width()
                                            .background(Color::from_rgb_u8(19, 28, 46))
                                            .rounded_corners(8.0)
                                            .padding_symmetric(10.0, 7.0),
                                        ButtonSpec::default(),
                                        move || {
                                            sm.borrow_mut().actions.push(UiAction::WinOpen(id));
                                        },
                                        move || {
                                            let sub = sub.clone();
                                            Row(
                                                Modifier::empty().fill_max_width(),
                                                RowSpec::default()
                                                    .horizontal_arrangement(
                                                        LinearArrangement::SpaceBetween,
                                                    )
                                                    .vertical_alignment(
                                                        VerticalAlignment::CenterVertically,
                                                    ),
                                                move || {
                                                    let sub = sub.clone();
                                                    Row(
                                                        Modifier::empty(),
                                                        RowSpec::default()
                                                            .horizontal_arrangement(
                                                                LinearArrangement::spaced_by(10.0),
                                                            )
                                                            .vertical_alignment(
                                                                VerticalAlignment::CenterVertically,
                                                            ),
                                                        move || {
                                                            let sub = sub.clone();
                                                            Box(
                                                                Modifier::empty()
                                                                    .size_points(28.0, 26.0)
                                                                    .background(ac.with_alpha(0.22))
                                                                    .rounded_corners(6.0)
                                                                    .border(
                                                                        1.0,
                                                                        ac.with_alpha(0.65),
                                                                        RoundedCornerShape::uniform(
                                                                            6.0,
                                                                        ),
                                                                    ),
                                                                BoxSpec::default()
                                                                    .content_alignment(
                                                                        Alignment::CENTER,
                                                                    ),
                                                                move || {
                                                                    Text(
                                                                        id.badge(),
                                                                        Modifier::empty(),
                                                                        de_txt(ac, 10.5),
                                                                    );
                                                                },
                                                            );
                                                            Column(
                                                                Modifier::empty(),
                                                                ColumnSpec::default(),
                                                                move || {
                                                                    Text(
                                                                        "Linux Containers",
                                                                        Modifier::empty(),
                                                                        de_txt(text_primary, 12.5),
                                                                    );
                                                                    Text(
                                                                        sub.clone(),
                                                                        Modifier::empty(),
                                                                        de_txt(text_muted, 10.5),
                                                                    );
                                                                },
                                                            );
                                                        },
                                                    );
                                                    if is_open {
                                                        Box(
                                                            Modifier::empty()
                                                                .size_points(7.0, 7.0)
                                                                .background(ac)
                                                                .rounded_corners(4.0),
                                                            BoxSpec::default(),
                                                            || {},
                                                        );
                                                    }
                                                },
                                            );
                                        },
                                    );
                                }
                                for (idx, entry) in container_catalog.iter().enumerate() {
                                    if cranos_runtime::app_model::is_demo_or_combo_entry(entry) {
                                        continue;
                                    }
                                    let sm = Rc::clone(&s_menu);
                                    let label = entry.label.clone();
                                    let running = crate::live_window::is_app_running(idx);
                                    let status = if running {
                                        String::from("Running — click to resume")
                                    } else {
                                        let mode = if entry.has_persistent_home()
                                            && !boot_cfg.default_temporary(entry)
                                        {
                                            "Saved"
                                        } else {
                                            "Temporary"
                                        };
                                        let gpu = match entry.render {
                                            Some(cranos_runtime::render::Backend::Venus) => "Venus GPU",
                                            Some(cranos_runtime::render::Backend::DirectGpu) => "Direct GPU",
                                            Some(cranos_runtime::render::Backend::Hardware) => "GPU",
                                            _ => "CPU",
                                        };
                                        format!("{gpu} · {mode}")
                                    };
                                    let dot_col = if running {
                                        Color::from_rgb_u8(52, 211, 153)
                                    } else {
                                        Color::from_rgb_u8(56, 189, 248)
                                    };
                                    Button(
                                        Modifier::empty()
                                            .fill_max_width()
                                            .background(if running {
                                                Color::from_rgb_u8(18, 44, 42)
                                            } else {
                                                Color::from_rgb_u8(16, 25, 42)
                                            })
                                            .rounded_corners(8.0)
                                            .padding_symmetric(10.0, 6.0),
                                        ButtonSpec::default(),
                                        move || {
                                            sm.borrow_mut()
                                                .actions
                                                .push(UiAction::OpenOrResumeContainer(idx));
                                        },
                                        move || {
                                            let label = label.clone();
                                            let status = status.clone();
                                            Row(
                                                Modifier::empty().fill_max_width(),
                                                RowSpec::default()
                                                    .horizontal_arrangement(
                                                        LinearArrangement::SpaceBetween,
                                                    )
                                                    .vertical_alignment(
                                                        VerticalAlignment::CenterVertically,
                                                    ),
                                                move || {
                                                    let label = label.clone();
                                                    let status = status.clone();
                                                    Column(
                                                        Modifier::empty(),
                                                        ColumnSpec::default(),
                                                        move || {
                                                            Text(
                                                                label.clone(),
                                                                Modifier::empty(),
                                                                de_txt(text_primary, 12.0),
                                                            );
                                                            Text(
                                                                status.clone(),
                                                                Modifier::empty(),
                                                                de_txt(
                                                                    if running {
                                                                        dot_col
                                                                    } else {
                                                                        text_muted
                                                                    },
                                                                    10.0,
                                                                ),
                                                            );
                                                        },
                                                    );
                                                    if running {
                                                        Box(
                                                            Modifier::empty()
                                                                .size_points(7.0, 7.0)
                                                                .background(dot_col)
                                                                .rounded_corners(4.0),
                                                            BoxSpec::default(),
                                                            || {},
                                                        );
                                                    }
                                                },
                                            );
                                        },
                                    );
                                }
                                {
                                    let s_inst_btn = Rc::clone(&s_menu);
                                    Button(
                                        Modifier::empty()
                                            .fill_max_width()
                                            .background(Color::from_rgb_u8(16, 66, 52))
                                            .rounded_corners(8.0)
                                            .padding_symmetric(12.0, 8.0),
                                        ButtonSpec::default(),
                                        move || {
                                            s_inst_btn
                                                .borrow_mut()
                                                .actions
                                                .push(UiAction::OpenAppInstaller);
                                        },
                                        move || {
                                            Text(
                                                "+ Install Arch / AUR Apps...",
                                                Modifier::empty(),
                                                de_txt(accent_green, 12.0),
                                            );
                                        },
                                    );
                                }

                                // Layer 3: Core system & secondary tools
                                for (section, list) in [
                                    ("SYSTEM", SYSTEM_APPS.as_slice()),
                                    ("TOOLS", TOOL_APPS.as_slice()),
                                ] {
                                    Text(
                                        section,
                                        Modifier::empty().padding_symmetric(4.0, 3.0),
                                        de_txt(text_muted, 10.0),
                                    );
                                    for &id in list {
                                        let (r, g, b) = id.accent_rgb();
                                        let ac = Color::from_rgb_u8(r, g, b);
                                        let is_open = win_flags[id.index()].0;
                                        let boot_app = id.to_builtin_boot_app();
                                        let boot_checked = boot_app.is_some_and(|b| {
                                            boot_cfg.boot_on_start(
                                                &cranos_runtime::system_config::BootApp::Builtin(b),
                                            )
                                        });
                                        let sm = Rc::clone(&s_menu);
                                        let sb = Rc::clone(&s_menu);
                                        Row(
                                            Modifier::empty().fill_max_width(),
                                            RowSpec::default()
                                                .horizontal_arrangement(LinearArrangement::spaced_by(6.0))
                                                .vertical_alignment(VerticalAlignment::CenterVertically),
                                            move || {
                                                let sm = Rc::clone(&sm);
                                                Button(
                                                    Modifier::empty()
                                                        .weight(1.0)
                                                        .background(Color::from_rgb_u8(19, 28, 46))
                                                        .rounded_corners(8.0)
                                                        .padding_symmetric(10.0, 7.0),
                                                    ButtonSpec::default(),
                                                    move || {
                                                        sm.borrow_mut().actions.push(UiAction::WinOpen(id));
                                                    },
                                                    move || {
                                                        Row(
                                                            Modifier::empty().fill_max_width(),
                                                            RowSpec::default()
                                                                .horizontal_arrangement(
                                                                    LinearArrangement::SpaceBetween,
                                                                )
                                                                .vertical_alignment(
                                                                    VerticalAlignment::CenterVertically,
                                                                ),
                                                            move || {
                                                                Row(
                                                                    Modifier::empty(),
                                                                    RowSpec::default()
                                                                        .horizontal_arrangement(
                                                                            LinearArrangement::spaced_by(
                                                                                10.0,
                                                                            ),
                                                                        )
                                                                        .vertical_alignment(
                                                                            VerticalAlignment::CenterVertically,
                                                                        ),
                                                                    move || {
                                                                        Box(
                                                                            Modifier::empty()
                                                                                .size_points(28.0, 26.0)
                                                                                .background(
                                                                                    ac.with_alpha(0.22),
                                                                                )
                                                                                .rounded_corners(6.0)
                                                                                .border(
                                                                                    1.0,
                                                                                    ac.with_alpha(0.65),
                                                                                    RoundedCornerShape::uniform(
                                                                                        6.0,
                                                                                    ),
                                                                                ),
                                                                            BoxSpec::default()
                                                                                .content_alignment(
                                                                                    Alignment::CENTER,
                                                                                ),
                                                                            move || {
                                                                                Text(
                                                                                    id.badge(),
                                                                                    Modifier::empty(),
                                                                                    de_txt(ac, 10.5),
                                                                                );
                                                                            },
                                                                        );
                                                                        Column(
                                                                            Modifier::empty(),
                                                                            ColumnSpec::default(),
                                                                            move || {
                                                                                Text(
                                                                                    id.title(),
                                                                                    Modifier::empty(),
                                                                                    de_txt(
                                                                                        text_primary,
                                                                                        12.5,
                                                                                    ),
                                                                                );
                                                                                Text(
                                                                                    id.summary(),
                                                                                    Modifier::empty(),
                                                                                    de_txt(
                                                                                        text_muted,
                                                                                        10.5,
                                                                                    ),
                                                                                );
                                                                            },
                                                                        );
                                                                    },
                                                                );
                                                                if is_open {
                                                                    Box(
                                                                        Modifier::empty()
                                                                            .size_points(7.0, 7.0)
                                                                            .background(ac)
                                                                            .rounded_corners(4.0),
                                                                        BoxSpec::default(),
                                                                        || {},
                                                                    );
                                                                }
                                                            },
                                                        );
                                                    },
                                                );
                                                if let Some(bapp) = boot_app {
                                                    let sb = Rc::clone(&sb);
                                                    DeCheckbox(
                                                        String::from("Boot"),
                                                        boot_checked,
                                                        ac,
                                                        move || {
                                                            sb.borrow_mut().actions.push(
                                                                UiAction::UpdateConfig(
                                                                    crate::system_config::ConfigChange::SetBootOnStart {
                                                                        app: cranos_runtime::system_config::BootApp::Builtin(bapp),
                                                                        enabled: !boot_checked,
                                                                    },
                                                                ),
                                                            );
                                                        },
                                                    );
                                                }
                                            },
                                        );
                                    }
                                }

                                {
                                    let (_, reg_apps, _) = crate::app_registry::snapshot();
                                    let mut win_apps: Vec<_> = reg_apps
                                        .into_iter()
                                        .filter(|a| a.source == cranos_runtime::app_model::AppSource::Windows)
                                        .collect();
                                    win_apps.sort_by_key(|a| {
                                        u8::from(a.backend != cranos_runtime::app_model::AppBackend::Windows11Vm)
                                    });
                                    win_apps.truncate(8);
                                    if !win_apps.is_empty() {
                                        Text(
                                            "WINDOWS & STEAM APPS",
                                            Modifier::empty().padding_symmetric(4.0, 3.0),
                                            de_txt(text_muted, 10.0),
                                        );
                                        for app in win_apps {
                                            let sm = Rc::clone(&s_menu);
                                            let aid = app.id.clone();
                                            let lbl = app.label.clone();
                                            let b_lbl = String::from(app.backend.label());
                                            Button(
                                                Modifier::empty()
                                                    .fill_max_width()
                                                    .background(Color::from_rgb_u8(18, 26, 44))
                                                    .rounded_corners(8.0)
                                                    .padding_symmetric(10.0, 6.0),
                                                ButtonSpec::default(),
                                                move || {
                                                    sm.borrow_mut().actions.push(UiAction::LaunchAppRecord(aid.clone()));
                                                },
                                                move || {
                                                    let l = lbl.clone();
                                                    let b = b_lbl.clone();
                                                    Row(
                                                        Modifier::empty().fill_max_width(),
                                                        RowSpec::default()
                                                            .horizontal_arrangement(LinearArrangement::SpaceBetween)
                                                            .vertical_alignment(VerticalAlignment::CenterVertically),
                                                        move || {
                                                            Text(l.clone(), Modifier::empty(), de_txt(text_primary, 12.0));
                                                            Text(b.clone(), Modifier::empty(), de_txt(accent_cyan, 10.0));
                                                        },
                                                    );
                                                },
                                            );
                                        }
                                    }
                                }

                                Box(
                                    Modifier::empty()
                                        .fill_max_width()
                                        .height(1.0)
                                        .background(Color::from_rgb_u8(30, 42, 64)),
                                    BoxSpec::default(),
                                    || {},
                                );
                                let sl = Rc::clone(&s_menu);
                                let sd = Rc::clone(&s_menu);
                                Row(
                                    Modifier::empty().fill_max_width(),
                                    RowSpec::default()
                                        .horizontal_arrangement(LinearArrangement::spaced_by(8.0)),
                                    move || {
                                        let sl2 = Rc::clone(&sl);
                                        let sd2 = Rc::clone(&sd);
                                        DeBtn(
                                            match layout_mode {
                                                LayoutMode::Floating => String::from("Tile Windows"),
                                                LayoutMode::Tiled => String::from("Float Windows"),
                                            },
                                            Color::from_rgb_u8(24, 36, 56),
                                            accent_cyan,
                                            move || {
                                                sl2.borrow_mut().actions.push(UiAction::ToggleLayout);
                                            },
                                        );
                                        DeBtn(
                                            String::from("Show Desktop"),
                                            Color::from_rgb_u8(24, 36, 56),
                                            text_muted,
                                            move || {
                                                sd2.borrow_mut().actions.push(UiAction::WinMinimizeAll);
                                            },
                                        );
                                    },
                                );
                            },
                        );
                    }

                    // Floating Clipboard Manager Popover (top-right, AlwaysOnTop window surface)
                    if clipboard_open {
                        let s_cb = Rc::clone(&s_ws);
                        let snap = Rc::clone(&clip_ws);
                        let cb_h = (150.0 + (snap.entries.len().min(8) as f32) * 52.0).min(520.0);
                        let cb_cfg = WindowConfig::borderless("__clipboard_manager", 420.0, cb_h)
                            .with_position((ws_w - 436.0).max(12.0), TOP_BAR_H + 8.0)
                            .with_transparent(true)
                            .with_shadow(false)
                            .with_level(WindowLevel::AlwaysOnTop);
                        Column(
                            Modifier::empty()
                                .window(cb_cfg)
                                .width(420.0)
                                .background(Color::from_rgb_u8(16, 23, 38).with_alpha(0.76))
                                .rounded_corners(15.0)
                                .border(
                                    1.0,
                                    Color::from_rgb_u8(255, 255, 255).with_alpha(0.18),
                                    RoundedCornerShape::uniform(15.0),
                                )
                                .padding(12.0),
                            ColumnSpec::default()
                                .vertical_arrangement(LinearArrangement::spaced_by(8.0)),
                            move || {
                                let s_hdr = Rc::clone(&s_cb);
                                let entry_cnt = snap.entry_count;
                                Row(
                                    Modifier::empty().fill_max_width(),
                                    RowSpec::default()
                                        .horizontal_arrangement(LinearArrangement::SpaceBetween)
                                        .vertical_alignment(VerticalAlignment::CenterVertically),
                                    move || {
                                        Text(
                                            format!("CLIPBOARD MANAGER ({entry_cnt})"),
                                            Modifier::empty(),
                                            de_txt(accent_cyan, 11.0),
                                        );
                                        if entry_cnt > 0 {
                                            let s_clr = Rc::clone(&s_hdr);
                                            DeBtn(
                                                String::from("Clear All"),
                                                Color::from_rgb_u8(74, 24, 34),
                                                accent_rose,
                                                move || {
                                                    s_clr
                                                        .borrow_mut()
                                                        .actions
                                                        .push(UiAction::ClearClipboard);
                                                },
                                            );
                                        }
                                    },
                                );
                                if let Some(binding) = snap.focused_binding {
                                    let s_ctr = Rc::clone(&s_cb);
                                    let lbl = snap.focused_label.clone();
                                    let is_auto = snap.focused_policy
                                        == cranos_runtime::clipboard::ClipboardPolicy::Auto;
                                    let needs = snap.focused_needs_approval;
                                    let shown = snap.current_gen;
                                    Row(
                                        Modifier::empty()
                                            .fill_max_width()
                                            .background(Color::from_rgb_u8(18, 28, 46))
                                            .rounded_corners(8.0)
                                            .padding_symmetric(8.0, 6.0),
                                        RowSpec::default()
                                            .horizontal_arrangement(LinearArrangement::SpaceBetween)
                                            .vertical_alignment(VerticalAlignment::CenterVertically),
                                        move || {
                                            Text(
                                                format!("Container: {lbl}"),
                                                Modifier::empty(),
                                                de_txt(text_primary, 11.5),
                                            );
                                            let s_b = Rc::clone(&s_ctr);
                                            Row(
                                                Modifier::empty(),
                                                RowSpec::default().horizontal_arrangement(
                                                    LinearArrangement::spaced_by(6.0),
                                                ),
                                                move || {
                                                    let s_send = Rc::clone(&s_b);
                                                    DeBtn(
                                                        if needs {
                                                            String::from("Approve & Send")
                                                        } else {
                                                            String::from("Send Now")
                                                        },
                                                        if needs {
                                                            Color::from_rgb_u8(120, 72, 16)
                                                        } else {
                                                            Color::from_rgb_u8(20, 72, 52)
                                                        },
                                                        if needs {
                                                            Color::from_rgb_u8(254, 240, 138)
                                                        } else {
                                                            accent_green
                                                        },
                                                        move || {
                                                            s_send.borrow_mut().actions.push(
                                                                UiAction::ApproveClipboard(binding, shown),
                                                            );
                                                        },
                                                    );
                                                    let s_pol = Rc::clone(&s_b);
                                                    DeBtn(
                                                        if is_auto {
                                                            String::from("Auto")
                                                        } else {
                                                            String::from("Manual")
                                                        },
                                                        Color::from_rgb_u8(28, 40, 62),
                                                        if is_auto { accent_green } else { text_muted },
                                                        move || {
                                                            s_pol.borrow_mut().actions.push(
                                                                UiAction::ToggleContainerClipboardPolicy(
                                                                    binding,
                                                                ),
                                                            );
                                                        },
                                                    );
                                                },
                                            );
                                        },
                                    );
                                }
                                if snap.entries.is_empty() {
                                    Text(
                                        String::from(
                                            "Clipboard is empty. Copies from any container arrive here immediately; CranOS -> container requires manual approval unless set to Auto.",
                                        ),
                                        Modifier::empty(),
                                        de_txt(text_muted, 11.5),
                                    );
                                } else {
                                    for (idx, item) in snap.entries.iter().take(8).enumerate() {
                                        let s_row = Rc::clone(&s_cb);
                                        let gen_id = item.generation;
                                        let active = idx == 0;
                                        let meta = format!(
                                            "{} · {} · {} B",
                                            item.source, item.mime_summary, item.total_bytes
                                        );
                                        let prev = item.preview.clone();
                                        let foc_b = snap.focused_binding;
                                        Row(
                                            Modifier::empty()
                                                .fill_max_width()
                                                .background(if active {
                                                    Color::from_rgb_u8(20, 34, 56)
                                                } else {
                                                    Color::from_rgb_u8(16, 24, 40)
                                                })
                                                .rounded_corners(7.0)
                                                .padding_symmetric(8.0, 6.0),
                                            RowSpec::default()
                                                .horizontal_arrangement(
                                                    LinearArrangement::SpaceBetween,
                                                )
                                                .vertical_alignment(
                                                    VerticalAlignment::CenterVertically,
                                                ),
                                            move || {
                                                let meta_l = meta.clone();
                                                let prev_l = prev.clone();
                                                Column(
                                                    Modifier::empty().weight(1.0),
                                                    ColumnSpec::default().vertical_arrangement(
                                                        LinearArrangement::spaced_by(2.0),
                                                    ),
                                                    move || {
                                                        Text(
                                                            prev_l.clone(),
                                                            Modifier::empty(),
                                                            de_txt(
                                                                if active {
                                                                    text_primary
                                                                } else {
                                                                    Color::from_rgb_u8(190, 204, 224)
                                                                },
                                                                11.5,
                                                            ),
                                                        );
                                                        Text(
                                                            meta_l.clone(),
                                                            Modifier::empty(),
                                                            de_txt(text_muted, 10.0),
                                                        );
                                                    },
                                                );
                                                let s_act = Rc::clone(&s_row);
                                                Row(
                                                    Modifier::empty(),
                                                    RowSpec::default().horizontal_arrangement(
                                                        LinearArrangement::spaced_by(4.0),
                                                    ),
                                                    move || {
                                                        if !active {
                                                            let su = Rc::clone(&s_act);
                                                            DeBtn(
                                                                String::from("Use"),
                                                                Color::from_rgb_u8(24, 38, 60),
                                                                accent_cyan,
                                                                move || {
                                                                    su.borrow_mut().actions.push(
                                                                        UiAction::SelectClipboardEntry(
                                                                            gen_id,
                                                                        ),
                                                                    );
                                                                },
                                                            );
                                                        } else if let Some(b) = foc_b {
                                                            let ss = Rc::clone(&s_act);
                                                            DeBtn(
                                                                String::from("Send"),
                                                                Color::from_rgb_u8(20, 72, 52),
                                                                accent_green,
                                                                move || {
                                                                    ss.borrow_mut().actions.push(
                                                                        UiAction::ApproveClipboard(b, gen_id),
                                                                    );
                                                                },
                                                            );
                                                        }
                                                        let sd = Rc::clone(&s_act);
                                                        DeBtn(
                                                            String::from("x"),
                                                            Color::from_rgb_u8(54, 22, 32),
                                                            accent_rose,
                                                            move || {
                                                                sd.borrow_mut().actions.push(
                                                                    UiAction::DeleteClipboardEntry(
                                                                        gen_id,
                                                                    ),
                                                                );
                                                            },
                                                        );
                                                    },
                                                );
                                            },
                                        );
                                    }
                                }
                            },
                        );
                    }

                    // Floating Quick Settings / Power Popover (top-right, AlwaysOnTop window surface)
                    if power_menu_open {
                        let s_pm = Rc::clone(&s_ws);
                        let pwr_cur = pwr_ws.clone();
                        let net_s = sys_ws.net_summary.clone();
                        let pm_cfg = WindowConfig::borderless("__quick_settings", 306.0, 264.0)
                            .with_position((ws_w - 318.0).max(12.0), TOP_BAR_H + 8.0)
                            .with_transparent(true)
                            .with_shadow(false)
                            .with_level(WindowLevel::AlwaysOnTop);
                        Column(
                            Modifier::empty()
                                .window(pm_cfg)
                                .width(306.0)
                                .background(Color::from_rgb_u8(16, 23, 38).with_alpha(0.76))
                                .rounded_corners(15.0)
                                .border(
                                    1.0,
                                    Color::from_rgb_u8(255, 255, 255).with_alpha(0.18),
                                    RoundedCornerShape::uniform(15.0),
                                )
                                .padding(14.0),
                            ColumnSpec::default()
                                .vertical_arrangement(LinearArrangement::spaced_by(10.0)),
                            move || {
                                Text(
                                    "SYSTEM",
                                    Modifier::empty(),
                                    de_txt(text_muted, 10.5),
                                );
                                let sp = Rc::clone(&s_pm);
                                let pc = pwr_cur.clone();
                                Row(
                                    Modifier::empty().fill_max_width(),
                                    RowSpec::default()
                                        .horizontal_arrangement(LinearArrangement::spaced_by(6.0)),
                                    move || {
                                        for prof in ["Auto", "Quiet", "Turbo"] {
                                            let spi = Rc::clone(&sp);
                                            DeChip(
                                                String::from(prof),
                                                pc.eq_ignore_ascii_case(prof),
                                                accent_amber,
                                                move || {
                                                    spi.borrow_mut()
                                                        .actions
                                                        .push(UiAction::SetPowerProfile(prof));
                                                },
                                            );
                                        }
                                    },
                                );
                                Text(net_s.clone(), Modifier::empty(), de_txt(text_muted, 11.0));
                                let ps_qs = crate::fb::ui_present_stats();
                                Text(
                                    format!(
                                        "{}  |  UI: {} ({}us avg)",
                                        gpu.label(),
                                        ps_qs.mode,
                                        ps_qs.avg_us
                                    ),
                                    Modifier::empty(),
                                    de_txt(
                                        if crate::nvgpu_ui::is_ready() {
                                            accent_cyan
                                        } else {
                                            text_muted
                                        },
                                        10.5,
                                    ),
                                );
                                let s_mod = Rc::clone(&s_pm);
                                let s_tri = Rc::clone(&s_pm);
                                Row(
                                    Modifier::empty().fill_max_width(),
                                    RowSpec::default()
                                        .horizontal_arrangement(LinearArrangement::spaced_by(8.0)),
                                    move || {
                                        let sm = Rc::clone(&s_mod);
                                        let st = Rc::clone(&s_tri);
                                        DeBtn(
                                            String::from("Models & GPU"),
                                            Color::from_rgb_u8(24, 36, 56),
                                            text_primary,
                                            move || {
                                                sm.borrow_mut()
                                                    .actions
                                                    .push(UiAction::WinOpen(AppId::Models));
                                            },
                                        );
                                        DeBtn(
                                            String::from("System & Triage"),
                                            Color::from_rgb_u8(24, 36, 56),
                                            text_primary,
                                            move || {
                                                st.borrow_mut()
                                                    .actions
                                                    .push(UiAction::WinOpen(AppId::Triage));
                                            },
                                        );
                                    },
                                );
                                Box(
                                    Modifier::empty()
                                        .fill_max_width()
                                        .height(1.0)
                                        .background(Color::from_rgb_u8(30, 42, 64)),
                                    BoxSpec::default(),
                                    || {},
                                );
                                let sr = Rc::clone(&s_pm);
                                DeBtn(
                                    String::from("Clean GPU Teardown & Reboot"),
                                    Color::from_rgb_u8(110, 22, 42),
                                    text_primary,
                                    move || {
                                        sr.borrow_mut().actions.push(UiAction::Reboot);
                                    },
                                );
                            },
                        );
                    }

                    // Global System Menu Bar: Container Popover (only when focused app is a container)
                    if container_menu_open
                        && let Some(info) = focused_container_ws.clone()
                    {
                        let s_cm = Rc::clone(&s_ws);
                        let active_sessions = crate::live_window::active_sessions_info();
                        let win_agent_vm_running = crate::svm_uefi::is_running()
                            && crate::svm_uefi::is_agent_mode_enabled();
                        let win_recovery_open = crate::win_agent_host::recovery_desktop_active();
                        let h = (196.0
                            + 34.0 * active_sessions.len().min(6) as f32
                            + if win_agent_vm_running { 40.0 } else { 0.0 })
                            .min(ws_h - 16.0);
                        let cm_cfg = WindowConfig::borderless("__container_menu", 284.0, h)
                            .with_position(210.0, TOP_BAR_H + 8.0)
                            .with_transparent(true)
                            .with_shadow(false)
                            .with_level(WindowLevel::AlwaysOnTop);
                        Column(
                            Modifier::empty()
                                .window(cm_cfg)
                                .width(284.0)
                                .background(Color::from_rgb_u8(16, 23, 38).with_alpha(0.84))
                                .rounded_corners(14.0)
                                .border(
                                    1.0,
                                    Color::from_rgb_u8(255, 255, 255).with_alpha(0.18),
                                    RoundedCornerShape::uniform(14.0),
                                )
                                .padding(10.0),
                            ColumnSpec::default()
                                .vertical_arrangement(LinearArrangement::spaced_by(6.0)),
                            move || {
                                let mode_lbl = if info.saved { "Saved" } else { "Temporary" };
                                let csd_lbl = if info.client_decorations { " · Borderless" } else { "" };
                                let win_lbl = if info.active_windows > 1 {
                                    format!(" · {} windows", info.active_windows)
                                } else {
                                    String::new()
                                };
                                Text(
                                    format!("{}  ({}{}{})", info.label, mode_lbl, csd_lbl, win_lbl),
                                    Modifier::empty().padding_symmetric(4.0, 2.0),
                                    de_txt(accent_cyan, 11.5),
                                );
                                if !info.image.is_empty() {
                                    Text(
                                        format!("Image: {}.img", info.image),
                                        Modifier::empty().padding_symmetric(4.0, 0.0),
                                        de_txt(text_muted, 10.0),
                                    );
                                }
                                if active_sessions.len() >= 2 {
                                    Text(
                                        "ACTIVE CONTAINERS",
                                        Modifier::empty().padding_symmetric(4.0, 1.0),
                                        de_txt(text_muted, 9.5),
                                    );
                                    let cur_surf = info.binding.surface;
                                    for (surf, lbl, is_fg) in active_sessions.iter().take(6) {
                                        let surf = *surf;
                                        let is_fg = *is_fg;
                                        let lbl = lbl.clone();
                                        let s_sel = Rc::clone(&s_cm);
                                        Button(
                                            Modifier::empty()
                                                .fill_max_width()
                                                .background(if is_fg {
                                                    accent_cyan.with_alpha(0.22)
                                                } else {
                                                    Color::from_rgb_u8(20, 30, 48)
                                                })
                                                .rounded_corners(7.0)
                                                .padding_symmetric(9.0, 5.0),
                                            ButtonSpec::default(),
                                            move || {
                                                let mut sh = s_sel.borrow_mut();
                                                sh.desktop.close_popovers();
                                                if !is_fg {
                                                    sh.actions.push(UiAction::SelectGuest(cur_surf, surf));
                                                }
                                                sh.notify();
                                            },
                                            move || {
                                                Text(
                                                    if is_fg {
                                                        format!("● {lbl}")
                                                    } else {
                                                        lbl.clone()
                                                    },
                                                    Modifier::empty(),
                                                    de_txt(text_primary, 11.5),
                                                );
                                            },
                                        );
                                    }
                                }
                                if let Some(app_idx) = info.app_index {
                                    let s_fs = Rc::clone(&s_cm);
                                    DeBtn(
                                        String::from("Filesystem Access & Settings..."),
                                        Color::from_rgb_u8(20, 42, 66),
                                        accent_cyan,
                                        move || {
                                            let mut sh = s_fs.borrow_mut();
                                            sh.desktop.close_popovers();
                                            sh.actions.push(UiAction::OpenContainerEditor(Some(app_idx)));
                                            sh.notify();
                                        },
                                    );
                                    let s_rel = Rc::clone(&s_cm);
                                    let tmp_mode = !info.saved;
                                    DeBtn(
                                        String::from("Relaunch App"),
                                        Color::from_rgb_u8(24, 36, 56),
                                        text_primary,
                                        move || {
                                            let mut sh = s_rel.borrow_mut();
                                            sh.desktop.close_popovers();
                                            sh.actions.push(UiAction::StartGuest(Some(app_idx), tmp_mode));
                                            sh.notify();
                                        },
                                    );
                                }
                                if win_agent_vm_running {
                                    let s_rec = Rc::clone(&s_cm);
                                    let next_open = !win_recovery_open;
                                    DeBtn(
                                        if win_recovery_open {
                                            String::from("Return to App Windows")
                                        } else {
                                            String::from("Open Recovery Desktop")
                                        },
                                        if win_recovery_open {
                                            Color::from_rgb_u8(16, 78, 52)
                                        } else {
                                            Color::from_rgb_u8(78, 56, 16)
                                        },
                                        if win_recovery_open {
                                            accent_green
                                        } else {
                                            accent_amber
                                        },
                                        move || {
                                            let mut sh = s_rec.borrow_mut();
                                            sh.desktop.close_popovers();
                                            sh.actions
                                                .push(UiAction::SetWinRecoveryDesktop(next_open));
                                            sh.notify();
                                        },
                                    );
                                }
                                let s_all = Rc::clone(&s_cm);
                                let cur_surf = info.binding.surface;
                                DeBtn(
                                    String::from("All Containers..."),
                                    Color::from_rgb_u8(24, 36, 56),
                                    text_primary,
                                    move || {
                                        let mut sh = s_all.borrow_mut();
                                        sh.desktop.close_popovers();
                                        sh.actions.push(UiAction::SelectGuest(cur_surf, 0));
                                        sh.notify();
                                    },
                                );
                                let s_cls = Rc::clone(&s_cm);
                                DeBtn(
                                    String::from("Close Container"),
                                    Color::from_rgb_u8(84, 24, 36),
                                    accent_rose,
                                    move || {
                                        let mut sh = s_cls.borrow_mut();
                                        sh.desktop.close_popovers();
                                        sh.actions.push(UiAction::CloseGuest(cur_surf));
                                        sh.notify();
                                    },
                                );
                            },
                        );
                    }

                    // Global System Menu Bar: Live App System Tray Popover (top-right)
                    if let Some(tray_owner) = open_tray_id
                        && let Some(tray) = host_trays_ws.iter().find(|t| t.owner == tray_owner).cloned()
                    {
                        let s_tr = Rc::clone(&s_ws);
                        let row_count = count_menu_entries(&tray.spec.menu);
                        let h = (58.0 + 32.0 * row_count as f32).clamp(110.0, ws_h - 24.0);
                        let tr_cfg = WindowConfig::borderless("__tray_menu", 268.0, h)
                            .with_position((ws_w - 310.0).max(12.0), TOP_BAR_H + 8.0)
                            .with_transparent(true)
                            .with_shadow(false)
                            .with_level(WindowLevel::AlwaysOnTop);
                        Column(
                            Modifier::empty()
                                .window(tr_cfg)
                                .width(268.0)
                                .background(Color::from_rgb_u8(16, 23, 38).with_alpha(0.86))
                                .rounded_corners(14.0)
                                .border(
                                    1.0,
                                    Color::from_rgb_u8(255, 255, 255).with_alpha(0.18),
                                    RoundedCornerShape::uniform(14.0),
                                )
                                .padding(10.0),
                            ColumnSpec::default()
                                .vertical_arrangement(LinearArrangement::spaced_by(4.0)),
                            move || {
                                if !tray.spec.tooltip.is_empty() {
                                    Text(
                                        tray.spec.tooltip.clone(),
                                        Modifier::empty().padding_symmetric(6.0, 2.0),
                                        de_txt(text_muted, 10.5),
                                    );
                                }
                                HostMenuEntriesView(
                                    &tray.spec.menu,
                                    Vec::new(),
                                    HostMenuTarget::Tray(tray_owner),
                                    Rc::clone(&s_tr),
                                );
                            },
                        );
                    }

                    // Global System Menu Bar: Focused App MenuBar Dropdown Popover (top-left)
                    if let Some((mb_owner, m_idx, mb_focus_gen, mb_menu_rev)) = open_menubar_menu
                        && mb_focus_gen == cur_focus_gen
                        && mb_menu_rev == cranpose::menu_host::revision()
                        && let Some(menu) = host_menu_bars_ws
                            .iter()
                            .find(|b| b.owner == mb_owner)
                            .and_then(|b| b.menus.get(m_idx))
                            .cloned()
                    {
                        let s_mb = Rc::clone(&s_ws);
                        let row_count = count_menu_entries(&menu.entries);
                        let h = (32.0 + 32.0 * row_count as f32).clamp(90.0, ws_h - 24.0);
                        let mb_cfg = WindowConfig::borderless("__app_menubar", 260.0, h)
                            .with_position((180.0 + (m_idx as f32) * 64.0).min(ws_w - 270.0), TOP_BAR_H + 8.0)
                            .with_transparent(true)
                            .with_shadow(false)
                            .with_level(WindowLevel::AlwaysOnTop);
                        Column(
                            Modifier::empty()
                                .window(mb_cfg)
                                .width(260.0)
                                .background(Color::from_rgb_u8(16, 23, 38).with_alpha(0.86))
                                .rounded_corners(14.0)
                                .border(
                                    1.0,
                                    Color::from_rgb_u8(255, 255, 255).with_alpha(0.18),
                                    RoundedCornerShape::uniform(14.0),
                                )
                                .padding(10.0),
                            ColumnSpec::default()
                                .vertical_arrangement(LinearArrangement::spaced_by(4.0)),
                            move || {
                                HostMenuEntriesView(
                                    &menu.entries,
                                    Vec::new(),
                                    HostMenuTarget::MenuBar {
                                        owner: mb_owner,
                                        menu_index: m_idx,
                                        focus_gen: mb_focus_gen,
                                        menu_rev: mb_menu_rev,
                                    },
                                    Rc::clone(&s_mb),
                                );
                            },
                        );
                    }

                    // Right-click desktop wallpaper context menu (AlwaysOnTop window surface)
                    if let Some((cx, cy)) = context_menu {
                        let s_ctx = Rc::clone(&s_ws);
                        let ctx_cfg = WindowConfig::borderless("__context_menu", 228.0, 256.0)
                            .with_position(cx, TOP_BAR_H + cy)
                            .with_transparent(true)
                            .with_shadow(false)
                            .with_level(WindowLevel::AlwaysOnTop);
                        Column(
                            Modifier::empty()
                                .window(ctx_cfg)
                                .width(228.0)
                                .background(Color::from_rgb_u8(16, 23, 38).with_alpha(0.78))
                                .rounded_corners(14.0)
                                .border(
                                    1.0,
                                    Color::from_rgb_u8(255, 255, 255).with_alpha(0.18),
                                    RoundedCornerShape::uniform(14.0),
                                )
                                .padding(8.0),
                            ColumnSpec::default()
                                .vertical_arrangement(LinearArrangement::spaced_by(4.0)),
                            move || {
                                Text(
                                    format!("DESKTOP  (WS {})", active_ws + 1),
                                    Modifier::empty().padding_symmetric(6.0, 2.0),
                                    de_txt(text_muted, 10.0),
                                );
                                let s_open_l = Rc::clone(&s_ctx);
                                Button(
                                    Modifier::empty()
                                        .fill_max_width()
                                        .background(Color::from_rgb_u8(19, 28, 46))
                                        .rounded_corners(6.0)
                                        .padding_symmetric(9.0, 5.0),
                                    ButtonSpec::default(),
                                    move || {
                                        let mut sh = s_open_l.borrow_mut();
                                        sh.desktop.context_menu = None;
                                        sh.desktop.launcher_open = true;
                                        sh.desktop.power_menu_open = false;
                                        sh.notify();
                                    },
                                    move || {
                                        Row(
                                            Modifier::empty().fill_max_width(),
                                            RowSpec::default(),
                                            move || {
                                                Text(
                                                    "Applications",
                                                    Modifier::empty(),
                                                    de_txt(text_primary, 11.5),
                                                );
                                            },
                                        );
                                    },
                                );
                                for (lbl, act) in [
                                    ("Models & GPU", UiAction::WinOpen(AppId::Models)),
                                    ("System & Triage", UiAction::WinOpen(AppId::Triage)),
                                    (
                                        if layout_mode == LayoutMode::Tiled {
                                            "Switch to Floating"
                                        } else {
                                            "Tile Workspace Windows"
                                        },
                                        UiAction::ToggleLayout,
                                    ),
                                    ("Minimize All Windows", UiAction::WinMinimizeAll),
                                    (
                                        if active_ws == 0 {
                                            "Switch to Workspace 2"
                                        } else {
                                            "Switch to Workspace 1"
                                        },
                                        UiAction::SwitchWorkspace(1 - active_ws),
                                    ),
                                    ("Clean Reboot", UiAction::Reboot),
                                ] {
                                    let sc = Rc::clone(&s_ctx);
                                    let a = act.clone();
                                    let is_rb = matches!(act, UiAction::Reboot);
                                    Button(
                                        Modifier::empty()
                                            .fill_max_width()
                                            .background(if is_rb {
                                                Color::from_rgb_u8(56, 18, 30)
                                            } else {
                                                Color::from_rgb_u8(19, 28, 46)
                                            })
                                            .rounded_corners(6.0)
                                            .padding_symmetric(9.0, 5.0),
                                        ButtonSpec::default(),
                                        move || {
                                            let mut sh = sc.borrow_mut();
                                            sh.desktop.context_menu = None;
                                            sh.actions.push(a.clone());
                                            sh.notify();
                                        },
                                        move || {
                                            let t = String::from(lbl);
                                            let fg = if is_rb { accent_rose } else { text_primary };
                                            Row(
                                                Modifier::empty().fill_max_width(),
                                                RowSpec::default(),
                                                move || {
                                                    Text(t.clone(), Modifier::empty(), de_txt(fg, 11.5));
                                                },
                                            );
                                        },
                                    );
                                }
                            },
                        );
                    }

                    // Floating Dock Overflow Popover (above bottom dock, AlwaysOnTop)
                    if dock_overflow_open && overflow_count > 0 {
                        let s_ov = Rc::clone(&s_ws);
                        let ov_apps = ov_apps_ws.clone();
                        let ov_native = ov_native_ws.clone();
                        let ov_v2 = ov_v2_ws.clone();
                        let ov_scroll = remember(|| ScrollState::new(0.0)).with(|s| *s);
                        let pop_h = (52.0 + 38.0 * overflow_count as f32).min(ws_h - 24.0);
                        let pop_x = (ws_w - 296.0).max(12.0);
                        let pop_y = (TOP_BAR_H + ws_h - pop_h - 8.0).max(TOP_BAR_H + 8.0);
                        let ov_cfg = WindowConfig::borderless("__dock_overflow", 284.0, pop_h)
                            .with_position(pop_x, pop_y)
                            .with_transparent(true)
                            .with_shadow(false)
                            .with_level(WindowLevel::AlwaysOnTop);
                        Column(
                            Modifier::empty()
                                .window(ov_cfg)
                                .width(284.0)
                                .background(Color::from_rgb_u8(16, 23, 38).with_alpha(0.78))
                                .rounded_corners(15.0)
                                .border(
                                    1.0,
                                    Color::from_rgb_u8(255, 255, 255).with_alpha(0.18),
                                    RoundedCornerShape::uniform(15.0),
                                )
                                .vertical_scroll(ov_scroll, false)
                                .padding(10.0),
                            ColumnSpec::default()
                                .vertical_arrangement(LinearArrangement::spaced_by(5.0)),
                            move || {
                                Text(
                                    format!("MORE RUNNING ({overflow_count})"),
                                    Modifier::empty().padding_symmetric(4.0, 2.0),
                                    de_txt(text_muted, 10.0),
                                );
                                for &id in &ov_apps {
                                    let (r, g, b) = id.accent_rgb();
                                    let ac = Color::from_rgb_u8(r, g, b);
                                    let (_, is_min, _, win_ws) = win_flags[id.index()];
                                    let sov = Rc::clone(&s_ov);
                                    let status = if is_min {
                                        String::from("Minimized")
                                    } else if win_ws != active_ws {
                                        format!("WS {}", win_ws + 1)
                                    } else {
                                        String::from("Open")
                                    };
                                    Button(
                                        Modifier::empty()
                                            .test_tag(format!("more:{}", id.dock_label().to_ascii_lowercase()))
                                            .fill_max_width()
                                            .background(Color::from_rgb_u8(19, 28, 46))
                                            .rounded_corners(8.0)
                                            .padding_symmetric(10.0, 7.0),
                                        ButtonSpec::default(),
                                        move || {
                                            sov.borrow_mut().actions.push(UiAction::WinDockClick(id));
                                        },
                                        move || {
                                            let status = status.clone();
                                            Row(
                                                Modifier::empty().fill_max_width(),
                                                RowSpec::default()
                                                    .horizontal_arrangement(
                                                        LinearArrangement::SpaceBetween,
                                                    )
                                                    .vertical_alignment(
                                                        VerticalAlignment::CenterVertically,
                                                    ),
                                                move || {
                                                    Text(
                                                        if id == AppId::Guest {
                                                            "Linux Containers"
                                                        } else {
                                                            id.title()
                                                        },
                                                        Modifier::empty(),
                                                        de_txt(text_primary, 12.0),
                                                    );
                                                    Text(
                                                        status.clone(),
                                                        Modifier::empty(),
                                                        de_txt(ac, 10.5),
                                                    );
                                                },
                                            );
                                        },
                                    );
                                }
                                for (target, name, run, collides) in &ov_native {
                                    let sov = Rc::clone(&s_ov);
                                    let target = *target;
                                    let title = if *collides {
                                        format!("{} #{}", name, run.unwrap_or(target))
                                    } else {
                                        name.clone()
                                    };
                                    let ac = Color::from_rgb_u8(96, 165, 250);
                                    Button(
                                        Modifier::empty()
                                            .test_tag(format!("more:run:{target}"))
                                            .fill_max_width()
                                            .background(Color::from_rgb_u8(20, 30, 50))
                                            .rounded_corners(8.0)
                                            .padding_symmetric(10.0, 7.0),
                                        ButtonSpec::default(),
                                        move || {
                                            sov.borrow_mut()
                                                .actions
                                                .push(UiAction::OpenApplication(target));
                                        },
                                        move || {
                                            let title = title.clone();
                                            Row(
                                                Modifier::empty().fill_max_width(),
                                                RowSpec::default()
                                                    .horizontal_arrangement(
                                                        LinearArrangement::SpaceBetween,
                                                    )
                                                    .vertical_alignment(
                                                        VerticalAlignment::CenterVertically,
                                                    ),
                                                move || {
                                                    Text(
                                                        title.clone(),
                                                        Modifier::empty(),
                                                        de_txt(text_primary, 12.0),
                                                    );
                                                    Text(
                                                        "App",
                                                        Modifier::empty(),
                                                        de_txt(ac, 10.5),
                                                    );
                                                },
                                            );
                                        },
                                    );
                                }
                                for task in &ov_v2 {
                                    let sov = Rc::clone(&s_ov);
                                    let host_id = task.host_id;
                                    let label = if !task.title.is_empty()
                                        && !task.app_label.is_empty()
                                        && !task.title.eq_ignore_ascii_case(&task.app_label)
                                    {
                                        format!("{} — {}", task.app_label, task.title)
                                    } else if !task.title.is_empty() {
                                        task.title.clone()
                                    } else {
                                        task.app_label.clone()
                                    };
                                    let status = if task.blocked_by_modal {
                                        "Dialog"
                                    } else if task.focused {
                                        "Active"
                                    } else {
                                        "Window"
                                    };
                                    let ac = if task.blocked_by_modal {
                                        accent_amber
                                    } else {
                                        accent_green
                                    };
                                    Button(
                                        Modifier::empty()
                                            .test_tag(format!("more:window:{}", host_id.0))
                                            .fill_max_width()
                                            .background(Color::from_rgb_u8(20, 30, 50))
                                            .rounded_corners(8.0)
                                            .padding_symmetric(10.0, 7.0),
                                        ButtonSpec::default(),
                                        move || {
                                            sov.borrow_mut()
                                                .actions
                                                .push(UiAction::FocusV2Window(host_id));
                                        },
                                        move || {
                                            let label = label.clone();
                                            Row(
                                                Modifier::empty().fill_max_width(),
                                                RowSpec::default()
                                                    .horizontal_arrangement(
                                                        LinearArrangement::SpaceBetween,
                                                    )
                                                    .vertical_alignment(
                                                        VerticalAlignment::CenterVertically,
                                                    ),
                                                move || {
                                                    Text(
                                                        label.clone(),
                                                        Modifier::empty(),
                                                        de_txt(text_primary, 12.0),
                                                    );
                                                    Text(
                                                        status,
                                                        Modifier::empty(),
                                                        de_txt(ac, 10.5),
                                                    );
                                                },
                                            );
                                        },
                                    );
                                }
                            },
                        );
                    }

                    if !power_menu_open && !container_menu_open && open_tray_id.is_none()
                        && !clipboard_open && open_menubar_menu.is_none()
                    {
                        WindowsLaunchView(ws_w, Rc::clone(&s_ws));
                        WindowsTempDiskBanner(ws_w, Rc::clone(&s_ws));
                    }

                    // Auto-fading non-intrusive toast pill (top-right Overlay window surface)
                    if !toast_ws.is_empty() && !power_menu_open {
                        let tw = toast_ws.clone();
                        let toast_w = if tw.len() > 36 { 388.0 } else { 292.0 };
                        let toast_h = if tw.len() > 54 { 56.0 } else { 40.0 };
                        let toast_cfg = WindowConfig::borderless("__toast", toast_w, toast_h)
                            .with_position((ws_w - (toast_w + 18.0)).max(16.0), TOP_BAR_H + 12.0)
                            .with_transparent(true)
                            .with_shadow(false)
                            .with_level(WindowLevel::Overlay)
                            .with_focus(WindowFocus::Never);
                        Box(
                            Modifier::empty()
                                .window(toast_cfg)
                                .width(toast_w)
                                .background(Color::from_rgb_u8(18, 28, 46).with_alpha(0.76))
                                .rounded_corners(12.0)
                                .border(
                                    1.0,
                                    Color::from_rgb_u8(255, 255, 255).with_alpha(0.20),
                                    RoundedCornerShape::uniform(12.0),
                                )
                                .padding_symmetric(12.0, 7.0),
                            BoxSpec::default(),
                            move || {
                                Text(tw.clone(), Modifier::empty(), de_txt(text_primary, 11.5));
                            },
                        );
                    }
                },
            );

            // ===== 3. FLOATING GLASS BOTTOM DOCK (66 px) =====
            let s_dock = Rc::clone(&shared);
            let dock_dyn = vis_dynamic_apps.clone();
            let dock_native = vis_running_native.clone();
            let dock_v2 = vis_v2_tasks.clone();
            let dock_btn_w = dock_layout.btn_w;
            let dock_gap = dock_layout.gap;
            Box(
                Modifier::empty()
                    .fill_max_width()
                    .height(DOCK_AREA_H)
                    .padding_symmetric(0.0, 6.0),
                BoxSpec::default().content_alignment(Alignment::CENTER),
                move || {
                    let sd = Rc::clone(&s_dock);
                    let dock_dyn = dock_dyn.clone();
                    let dock_native = dock_native.clone();
                    let dock_v2 = dock_v2.clone();
                    Row(
                        Modifier::empty()
                            .glass_material(GlassMaterial::new(
                                Dp(18.0),
                                Color::from_rgb_u8(18, 25, 42).with_alpha(0.66),
                                RoundedCornerShape::uniform(18.0),
                            ))
                            .border(
                                1.0,
                                Color::from_rgb_u8(255, 255, 255).with_alpha(0.18),
                                RoundedCornerShape::uniform(18.0),
                            )
                            .padding_symmetric(12.0, 6.0),
                        RowSpec::default()
                            .horizontal_arrangement(LinearArrangement::spaced_by(dock_gap))
                            .vertical_alignment(VerticalAlignment::CenterVertically),
                        move || {
                            // Anchor 1: Unified Applications Launcher
                            let s_al = Rc::clone(&sd);
                            Button(
                                Modifier::empty()
                                    .test_tag("dock:launcher")
                                    .width(dock_btn_w)
                                    .background(if launcher_open {
                                        accent_cyan.with_alpha(0.22)
                                    } else {
                                        Color::from_rgb_u8(16, 23, 39)
                                    })
                                    .rounded_corners(10.0)
                                    .border(
                                        1.0,
                                        if launcher_open {
                                            accent_cyan.with_alpha(0.85)
                                        } else {
                                            Color::from_rgb_u8(32, 44, 68)
                                        },
                                        RoundedCornerShape::uniform(10.0),
                                    )
                                    .padding_symmetric(6.0, 4.0),
                                ButtonSpec::default(),
                                move || {
                                    let mut sh = s_al.borrow_mut();
                                    sh.desktop.launcher_open = !sh.desktop.launcher_open;
                                    sh.desktop.power_menu_open = false;
                                    sh.desktop.clipboard_open = false;
                                    sh.desktop.dock_overflow_open = false;
                                    sh.desktop.context_menu = None;
                                    sh.notify();
                                },
                                move || {
                                    Column(
                                        Modifier::empty().fill_max_width(),
                                        ColumnSpec::default()
                                            .horizontal_alignment(
                                                HorizontalAlignment::CenterHorizontally,
                                            )
                                            .vertical_arrangement(LinearArrangement::spaced_by(2.0)),
                                        move || {
                                            Text("AP", Modifier::empty(), de_txt(accent_cyan, 12.5));
                                            Text(
                                                "Apps",
                                                Modifier::empty(),
                                                de_txt(
                                                    if launcher_open {
                                                        text_primary
                                                    } else {
                                                        text_muted
                                                    },
                                                    10.5,
                                                ),
                                            );
                                            Box(
                                                Modifier::empty()
                                                    .size_points(
                                                        if launcher_open { 18.0 } else { 6.0 },
                                                        3.0,
                                                    )
                                                    .background(if launcher_open {
                                                        accent_cyan
                                                    } else {
                                                        Color::from_rgb_u8(0, 0, 0).with_alpha(0.0)
                                                    })
                                                    .rounded_corners(2.0),
                                                BoxSpec::default(),
                                                || {},
                                            );
                                        },
                                    );
                                },
                            );

                            // Anchors 2-4: Pinned daily apps (Files, AI Chat, Models) + visible dynamic apps
                            let has_dynamic = !dock_dyn.is_empty()
                                || !dock_native.is_empty()
                                || !dock_v2.is_empty()
                                || overflow_count > 0;
                            for (section_idx, list) in [
                                DAILY_DOCK_APPS.as_slice(),
                                dock_dyn.as_slice(),
                            ]
                            .into_iter()
                            .enumerate()
                            {
                                if section_idx == 1 && has_dynamic {
                                    Box(
                                        Modifier::empty()
                                            .size_points(1.0, 34.0)
                                            .background(Color::from_rgb_u8(44, 60, 90)),
                                        BoxSpec::default(),
                                        || {},
                                    );
                                }
                                for &id in list {
                                    let (r, g, b) = id.accent_rgb();
                                    let ac = Color::from_rgb_u8(r, g, b);
                                    let (is_open, is_min, _, win_ws) = win_flags[id.index()];
                                    let in_cur_ws = win_ws == active_ws;
                                    let is_foc = focused_app == Some(id);
                                    let sdi = Rc::clone(&sd);
                                    Button(
                                        Modifier::empty()
                                            .test_tag(format!("dock:{}", id.dock_label().to_ascii_lowercase()))
                                            .width(dock_btn_w)
                                            .background(if is_foc {
                                                ac.with_alpha(0.22)
                                            } else if is_open && in_cur_ws {
                                                Color::from_rgb_u8(20, 30, 50)
                                            } else {
                                                Color::from_rgb_u8(16, 23, 39)
                                            })
                                            .rounded_corners(10.0)
                                            .border(
                                                1.0,
                                                if is_foc {
                                                    ac.with_alpha(0.85)
                                                } else if is_open && in_cur_ws {
                                                    ac.with_alpha(0.36)
                                                } else if is_open {
                                                    ac.with_alpha(0.18)
                                                } else {
                                                    Color::from_rgb_u8(32, 44, 68)
                                                },
                                                RoundedCornerShape::uniform(10.0),
                                            )
                                            .padding_symmetric(6.0, 4.0),
                                        ButtonSpec::default(),
                                        move || {
                                            sdi.borrow_mut().actions.push(UiAction::WinDockClick(id));
                                        },
                                        move || {
                                            Column(
                                                Modifier::empty().fill_max_width(),
                                                ColumnSpec::default()
                                                    .horizontal_alignment(
                                                        HorizontalAlignment::CenterHorizontally,
                                                    )
                                                    .vertical_arrangement(
                                                        LinearArrangement::spaced_by(2.0),
                                                    ),
                                                move || {
                                                    Text(
                                                        id.badge(),
                                                        Modifier::empty(),
                                                        de_txt(ac, 12.5),
                                                    );
                                                    Text(
                                                        id.shell_label(),
                                                        Modifier::empty(),
                                                        de_txt(
                                                            if is_foc {
                                                                text_primary
                                                            } else {
                                                                text_muted
                                                            },
                                                            10.5,
                                                        ),
                                                    );
                                                    Box(
                                                        Modifier::empty()
                                                            .size_points(
                                                                if is_foc { 18.0 } else { 6.0 },
                                                                3.0,
                                                            )
                                                            .background(if is_foc {
                                                                ac
                                                            } else if is_open && !is_min {
                                                                ac.with_alpha(0.65)
                                                            } else if is_min {
                                                                accent_amber.with_alpha(0.75)
                                                            } else {
                                                                Color::from_rgb_u8(0, 0, 0)
                                                                    .with_alpha(0.0)
                                                            })
                                                            .rounded_corners(2.0),
                                                        BoxSpec::default(),
                                                        || {},
                                                    );
                                                },
                                            );
                                        },
                                    );
                                }
                            }

                            // Running isolated native processes (same stable application handle)
                            for (target, badge, label) in &dock_native {
                                let sdn = Rc::clone(&sd);
                                let target = *target;
                                let badge = badge.clone();
                                let label = label.clone();
                                let ac = Color::from_rgb_u8(96, 165, 250);
                                Button(
                                    Modifier::empty()
                                        .test_tag(format!("dock:run:{target}"))
                                        .width(dock_btn_w)
                                        .background(Color::from_rgb_u8(20, 30, 50))
                                        .rounded_corners(10.0)
                                        .border(
                                            1.0,
                                            ac.with_alpha(0.45),
                                            RoundedCornerShape::uniform(10.0),
                                        )
                                        .padding_symmetric(6.0, 4.0),
                                    ButtonSpec::default(),
                                    move || {
                                        sdn.borrow_mut()
                                            .actions
                                            .push(UiAction::OpenApplication(target));
                                    },
                                    move || {
                                        let badge = badge.clone();
                                        let label = label.clone();
                                        Column(
                                            Modifier::empty().fill_max_width(),
                                            ColumnSpec::default()
                                                .horizontal_alignment(
                                                    HorizontalAlignment::CenterHorizontally,
                                                )
                                                .vertical_arrangement(
                                                    LinearArrangement::spaced_by(2.0),
                                                ),
                                            move || {
                                                Text(
                                                    badge.clone(),
                                                    Modifier::empty(),
                                                    de_txt(ac, 11.5),
                                                );
                                                Text(
                                                    label.clone(),
                                                    Modifier::empty(),
                                                    de_txt(text_primary, 10.0),
                                                );
                                                    Box(
                                                        Modifier::empty()
                                                            .size_points(6.0, 3.0)
                                                            .background(ac.with_alpha(0.75))
                                                            .rounded_corners(2.0),
                                                        BoxSpec::default(),
                                                        || {},
                                                    );
                                                },
                                            );
                                        },
                                    );
                                }

                            // Running ordinary top-level v2 guest windows (Linux and Windows)
                            for task in &dock_v2 {
                                let sdv = Rc::clone(&sd);
                                let host_id = task.host_id;
                                let badge = task.dock_badge.clone();
                                let label = task.dock_label.clone();
                                let is_foc = task.focused;
                                let blocked = task.blocked_by_modal;
                                let ac = if blocked { accent_amber } else { accent_green };
                                Button(
                                    Modifier::empty()
                                        .test_tag(format!("dock:window:{}", host_id.0))
                                        .width(dock_btn_w)
                                        .background(if is_foc {
                                            ac.with_alpha(0.22)
                                        } else {
                                            Color::from_rgb_u8(20, 30, 50)
                                        })
                                        .rounded_corners(10.0)
                                        .border(
                                            1.0,
                                            if is_foc {
                                                ac.with_alpha(0.85)
                                            } else {
                                                ac.with_alpha(0.45)
                                            },
                                            RoundedCornerShape::uniform(10.0),
                                        )
                                        .padding_symmetric(6.0, 4.0),
                                    ButtonSpec::default(),
                                    move || {
                                        sdv.borrow_mut()
                                            .actions
                                            .push(UiAction::FocusV2Window(host_id));
                                    },
                                    move || {
                                        let badge = badge.clone();
                                        let label = label.clone();
                                        Column(
                                            Modifier::empty().fill_max_width(),
                                            ColumnSpec::default()
                                                .horizontal_alignment(
                                                    HorizontalAlignment::CenterHorizontally,
                                                )
                                                .vertical_arrangement(
                                                    LinearArrangement::spaced_by(2.0),
                                                ),
                                            move || {
                                                Text(
                                                    badge.clone(),
                                                    Modifier::empty(),
                                                    de_txt(ac, 11.5),
                                                );
                                                Text(
                                                    label.clone(),
                                                    Modifier::empty(),
                                                    de_txt(
                                                        if is_foc {
                                                            text_primary
                                                        } else {
                                                            text_muted
                                                        },
                                                        10.0,
                                                    ),
                                                );
                                                Box(
                                                    Modifier::empty()
                                                        .size_points(
                                                            if is_foc { 18.0 } else { 6.0 },
                                                            3.0,
                                                        )
                                                        .background(if is_foc {
                                                            ac
                                                        } else {
                                                            ac.with_alpha(0.75)
                                                        })
                                                        .rounded_corners(2.0),
                                                    BoxSpec::default(),
                                                    || {},
                                                );
                                            },
                                        );
                                    },
                                );
                            }

                            // Overflow button on narrow displays when more windows are open
                            if overflow_count > 0 {
                                let s_more = Rc::clone(&sd);
                                let badge = format!("+{overflow_count}");
                                Button(
                                    Modifier::empty()
                                        .test_tag("dock:more")
                                        .width(dock_btn_w)
                                        .background(if dock_overflow_open {
                                            accent_cyan.with_alpha(0.22)
                                        } else {
                                            Color::from_rgb_u8(20, 30, 50)
                                        })
                                        .rounded_corners(10.0)
                                        .border(
                                            1.0,
                                            if dock_overflow_open {
                                                accent_cyan.with_alpha(0.85)
                                            } else {
                                                accent_cyan.with_alpha(0.40)
                                            },
                                            RoundedCornerShape::uniform(10.0),
                                        )
                                        .padding_symmetric(6.0, 4.0),
                                    ButtonSpec::default(),
                                    move || {
                                        let mut sh = s_more.borrow_mut();
                                        sh.desktop.dock_overflow_open =
                                            !sh.desktop.dock_overflow_open;
                                        sh.desktop.launcher_open = false;
                                        sh.desktop.power_menu_open = false;
                                        sh.desktop.context_menu = None;
                                        sh.notify();
                                    },
                                    move || {
                                        let badge = badge.clone();
                                        Column(
                                            Modifier::empty().fill_max_width(),
                                            ColumnSpec::default()
                                                .horizontal_alignment(
                                                    HorizontalAlignment::CenterHorizontally,
                                                )
                                                .vertical_arrangement(
                                                    LinearArrangement::spaced_by(2.0),
                                                ),
                                            move || {
                                                Text(
                                                    badge.clone(),
                                                    Modifier::empty(),
                                                    de_txt(accent_cyan, 12.0),
                                                );
                                                Text(
                                                    "More",
                                                    Modifier::empty(),
                                                    de_txt(
                                                        if dock_overflow_open {
                                                            text_primary
                                                        } else {
                                                            text_muted
                                                        },
                                                        10.5,
                                                    ),
                                                );
                                                Box(
                                                    Modifier::empty()
                                                        .size_points(
                                                            if dock_overflow_open {
                                                                18.0
                                                            } else {
                                                                6.0
                                                            },
                                                            3.0,
                                                        )
                                                        .background(if dock_overflow_open {
                                                            accent_cyan
                                                        } else {
                                                            accent_cyan.with_alpha(0.55)
                                                        })
                                                        .rounded_corners(2.0),
                                                    BoxSpec::default(),
                                                    || {},
                                                );
                                            },
                                        );
                                    },
                                );
                            }
                        },
                    );
                },
            );
                },
            );
        },
    );
}

#[derive(Clone, Copy)]
enum HostMenuTarget {
    Tray(u64),
    MenuBar {
        owner: u64,
        menu_index: usize,
        focus_gen: u64,
        menu_rev: u64,
    },
}

fn count_menu_entries(entries: &[cranpose::menu_host::MenuEntry]) -> usize {
    entries
        .iter()
        .map(|e| match e {
            cranpose::menu_host::MenuEntry::Submenu(sub) => 1 + count_menu_entries(&sub.entries),
            cranpose::menu_host::MenuEntry::Separator => 1,
            _ => 1,
        })
        .sum()
}

fn format_shortcut_hint(sc: cranpose::menu_host::KeyShortcut) -> String {
    let mut s = String::new();
    if sc.modifiers.ctrl {
        s.push_str("Ctrl+");
    }
    if sc.modifiers.alt {
        s.push_str("Alt+");
    }
    if sc.modifiers.shift {
        s.push_str("Shift+");
    }
    if sc.modifiers.meta {
        s.push_str("Super+");
    }
    s.push_str(&format!("{:?}", sc.key));
    s
}

#[composable(no_skip)]
fn WindowsLaunchView(ws_w: f32, shared: Rc<RefCell<UiShared>>) {
    let pending = crate::win_agent_host::pending_launches();
    if pending.is_empty() {
        return;
    }
    let scroll = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let height = 46.0 + 38.0 * pending.len().min(4) as f32;
    let cfg = WindowConfig::borderless("__windows_launches", 320.0, height)
        .with_position((ws_w - 338.0).max(12.0), TOP_BAR_H + 62.0)
        .with_transparent(true)
        .with_shadow(false)
        .with_level(WindowLevel::Overlay)
        .with_focus(WindowFocus::Never);
    Column(
        Modifier::empty()
            .window(cfg)
            .width(320.0)
            .background(Color::from_rgb_u8(18, 28, 46).with_alpha(0.96))
            .rounded_corners(12.0)
            .border(
                1.0,
                Color::from_rgb_u8(255, 255, 255).with_alpha(0.20),
                RoundedCornerShape::uniform(12.0),
            )
            .vertical_scroll(scroll, false)
            .padding_symmetric(12.0, 10.0),
        ColumnSpec::default(),
        move || {
            Text(
                String::from("Waiting for Windows"),
                Modifier::empty().height(24.0),
                de_txt(Color::from_rgb_u8(129, 215, 247), 12.0),
            );
            for &(run, ref label) in &pending {
                key(run.0, || {
                    let name = truncate_label(label, 22);
                    let actions = Rc::clone(&shared);
                    Row(
                        Modifier::empty().fill_max_width().height(38.0),
                        RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
                        move || {
                            Text(
                                name.clone(),
                                Modifier::empty().weight(1.0),
                                de_txt(Color::from_rgb_u8(238, 244, 252), 12.0),
                            );
                            let actions = Rc::clone(&actions);
                            DeBtn(
                                String::from("Cancel"),
                                Color::from_rgb_u8(38, 52, 76),
                                Color::from_rgb_u8(238, 244, 252),
                                move || {
                                    let mut s = actions.borrow_mut();
                                    s.actions.push(UiAction::CancelWindowsLaunch(run));
                                    s.notify();
                                },
                            );
                        },
                    );
                });
            }
        },
    );
}

#[composable(no_skip)]
fn WindowsTempDiskBanner(ws_w: f32, shared: Rc<RefCell<UiShared>>) {
    let Some(warn) = crate::svm_uefi::active_temp_disk_warning() else {
        return;
    };
    let pending_len = crate::win_agent_host::pending_launches().len();
    let y_offset = if pending_len == 0 {
        TOP_BAR_H + 74.0
    } else {
        TOP_BAR_H + 74.0 + (46.0 + 38.0 * pending_len.min(4) as f32) + 10.0
    };
    let overlay_id = warn.overlay_id;
    let title = String::from(warn.title());
    let summary = warn.summary_line();
    let scope = warn.scope_line();
    let cfg = WindowConfig::borderless("__windows_temp_disk", 368.0, 124.0)
        .with_position((ws_w - 386.0).max(12.0), y_offset)
        .with_transparent(true)
        .with_shadow(false)
        .with_level(WindowLevel::Overlay)
        .with_focus(WindowFocus::Never);
    Column(
        Modifier::empty()
            .window(cfg)
            .width(368.0)
            .background(Color::from_rgb_u8(28, 24, 18).with_alpha(0.96))
            .rounded_corners(12.0)
            .border(
                1.0,
                Color::from_rgb_u8(245, 179, 66).with_alpha(0.55),
                RoundedCornerShape::uniform(12.0),
            )
            .padding_symmetric(12.0, 10.0),
        ColumnSpec::default(),
        move || {
            let s_dismiss = Rc::clone(&shared);
            let title_c = title.clone();
            Row(
                Modifier::empty().fill_max_width().height(28.0),
                RowSpec::default()
                    .horizontal_arrangement(LinearArrangement::SpaceBetween)
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    Text(
                        title_c.clone(),
                        Modifier::empty().weight(1.0),
                        de_txt(Color::from_rgb_u8(248, 196, 86), 12.5),
                    );
                    let actions = Rc::clone(&s_dismiss);
                    DeBtn(
                        String::from("Dismiss"),
                        Color::from_rgb_u8(54, 42, 24),
                        Color::from_rgb_u8(248, 224, 176),
                        move || {
                            let mut s = actions.borrow_mut();
                            s.actions
                                .push(UiAction::DismissWindowsTempDiskWarning(overlay_id));
                            s.notify();
                        },
                    );
                },
            );
            Text(
                summary.clone(),
                Modifier::empty().fill_max_width().padding(2.0),
                de_txt(Color::from_rgb_u8(242, 244, 248), 11.5),
            );
            Text(
                scope.clone(),
                Modifier::empty().fill_max_width().padding(2.0),
                de_txt(Color::from_rgb_u8(186, 198, 218), 11.0),
            );
        },
    );
}

#[composable]
fn HostMenuEntriesView(
    entries: &[cranpose::menu_host::MenuEntry],
    prefix: Vec<usize>,
    target: HostMenuTarget,
    shared: Rc<RefCell<UiShared>>,
) {
    let text_primary = Color::from_rgb_u8(238, 244, 252);
    let text_muted = Color::from_rgb_u8(138, 154, 180);
    for (idx, entry) in entries.iter().enumerate() {
        let mut path = prefix.clone();
        path.push(idx);
        match entry {
            cranpose::menu_host::MenuEntry::Separator => {
                Box(
                    Modifier::empty()
                        .fill_max_width()
                        .height(1.0)
                        .background(Color::from_rgb_u8(36, 50, 74)),
                    BoxSpec::default(),
                    || {},
                );
            }
            cranpose::menu_host::MenuEntry::Item(item) => {
                let enabled = item.enabled;
                let label = item.label.clone();
                let hint = item.shortcut.map(format_shortcut_hint);
                let s_clk = Rc::clone(&shared);
                let p_clk = path.clone();
                Button(
                    Modifier::empty()
                        .fill_max_width()
                        .background(Color::from_rgb_u8(20, 30, 48))
                        .rounded_corners(7.0)
                        .padding_symmetric(9.0, 5.5),
                    ButtonSpec::default(),
                    move || {
                        if !enabled {
                            return;
                        }
                        match target {
                            HostMenuTarget::Tray(owner) => {
                                let _ = cranpose::menu_host::invoke_tray_entry(owner, &p_clk);
                            }
                            HostMenuTarget::MenuBar {
                                owner,
                                menu_index,
                                focus_gen,
                                menu_rev,
                            } => {
                                let valid = s_clk.borrow().desktop.focus_gen == focus_gen
                                    && cranpose::menu_host::revision() == menu_rev;
                                if valid {
                                    let _ = cranpose::menu_host::invoke_menu_bar_entry(
                                        owner, menu_index, &p_clk,
                                    );
                                }
                            }
                        }
                        let mut sh = s_clk.borrow_mut();
                        sh.desktop.close_popovers();
                        sh.notify();
                    },
                    move || {
                        let label = label.clone();
                        let hint = hint.clone();
                        Row(
                            Modifier::empty().fill_max_width(),
                            RowSpec::default()
                                .horizontal_arrangement(LinearArrangement::SpaceBetween)
                                .vertical_alignment(VerticalAlignment::CenterVertically),
                            move || {
                                Text(
                                    label.clone(),
                                    Modifier::empty(),
                                    de_txt(
                                        if enabled { text_primary } else { text_muted },
                                        11.5,
                                    ),
                                );
                                if let Some(h) = hint.clone() {
                                    Text(h, Modifier::empty(), de_txt(text_muted, 10.0));
                                }
                            },
                        );
                    },
                );
            }
            cranpose::menu_host::MenuEntry::Check(item) => {
                let enabled = item.enabled;
                let label = if item.checked {
                    format!("✓ {}", item.label)
                } else {
                    format!("   {}", item.label)
                };
                let s_clk = Rc::clone(&shared);
                let p_clk = path.clone();
                Button(
                    Modifier::empty()
                        .fill_max_width()
                        .background(Color::from_rgb_u8(20, 30, 48))
                        .rounded_corners(7.0)
                        .padding_symmetric(9.0, 5.5),
                    ButtonSpec::default(),
                    move || {
                        if !enabled {
                            return;
                        }
                        match target {
                            HostMenuTarget::Tray(owner) => {
                                let _ = cranpose::menu_host::invoke_tray_entry(owner, &p_clk);
                            }
                            HostMenuTarget::MenuBar {
                                owner,
                                menu_index,
                                focus_gen,
                                menu_rev,
                            } => {
                                let valid = s_clk.borrow().desktop.focus_gen == focus_gen
                                    && cranpose::menu_host::revision() == menu_rev;
                                if valid {
                                    let _ = cranpose::menu_host::invoke_menu_bar_entry(
                                        owner, menu_index, &p_clk,
                                    );
                                }
                            }
                        }
                        let mut sh = s_clk.borrow_mut();
                        sh.desktop.close_popovers();
                        sh.notify();
                    },
                    move || {
                        Text(
                            label.clone(),
                            Modifier::empty(),
                            de_txt(if enabled { text_primary } else { text_muted }, 11.5),
                        );
                    },
                );
            }
            cranpose::menu_host::MenuEntry::Submenu(sub) => {
                Text(
                    sub.title.clone(),
                    Modifier::empty().padding_symmetric(6.0, 2.0),
                    de_txt(text_muted, 10.0),
                );
                HostMenuEntriesView(&sub.entries, path, target, Rc::clone(&shared));
            }
        }
    }
}
