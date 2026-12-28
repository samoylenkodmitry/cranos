use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::ui_discovered_label_capacity;
use cranos_runtime::session_end::Goal;
use cranos_runtime::ui_apps_drvhost_hotpath::write_discovered_label_into;

use crate::desktop::AppId;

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
