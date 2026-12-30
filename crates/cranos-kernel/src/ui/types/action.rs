use alloc::string::String;

use cranos_runtime::session_end::Goal;

use crate::desktop::AppId;

#[derive(Clone, Debug)]
pub enum UiAction {
    /// The person takes back the right of a program to change an open file.
    StopFileChanges {
        guest: cranos_runtime::surface::Binding,
        grant: u64,
    },
    /// Takes a file of an earlier session away from a program.
    ForgetFile {
        program: String,
        number: u64,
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
