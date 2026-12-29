use alloc::string::String;

use cranos_runtime::session_end::Goal;

/// See [`crate::session_end::remote`].
pub enum RemoteEnd {
    Begin(Goal),
    /// A restart with the test of the graphics card as its last step.
    TestCard(crate::card_test::Request),
    Cancel,
}

pub enum PendingHttpAction {
    EndSession {
        conn_idx: usize,
        request: RemoteEnd,
    },
    Tool {
        conn_idx: usize,
        name: String,
        payload: String,
        as_llm: bool,
    },
    Script {
        conn_idx: usize,
        code: String,
        arg: Option<String>,
    },
    Sandbox {
        conn_idx: usize,
        code: String,
        a0: u64,
        a1: u64,
        a2: u64,
        a3: u64,
        timeout_ms: u64,
    },
    Pcap {
        conn_idx: usize,
        duration_ms: u64,
    },
    Triage {
        conn_idx: usize,
    },
    Bundle {
        conn_idx: usize,
    },
    BootSlots {
        conn_idx: usize,
        op: crate::boot_slots::HttpOp,
    },
    WarmReboot {
        conn_idx: usize,
        req: crate::warm_handoff::WarmRebootRequest,
    },
    DevKernelOp {
        conn_idx: usize,
        caller: cranos_runtime::dev_loop::DevCaller,
        body: String,
    },
    LoadModel {
        conn_idx: usize,
        selector: String,
        backend: Option<String>,
        fallback: Option<String>,
        open_chat: bool,
    },
    UnloadModel {
        conn_idx: usize,
    },
    DemoMode {
        conn_idx: usize,
        open: bool,
        tab: Option<String>,
        gpu: bool,
    },
    RemoteWindow {
        conn_idx: usize,
        cmd: crate::remote_window::RemoteWindowCmd,
    },
    WebSearch {
        conn_idx: usize,
        query: String,
        limit: usize,
        engine: Option<String>,
    },
    WebFetch {
        conn_idx: usize,
        url: String,
        max_chars: usize,
    },
    SearchIndex {
        conn_idx: usize,
        path: String,
        max_files: usize,
        max_mb: usize,
    },
    SaveCaptures {
        conn_idx: usize,
    },
    StopStorageService {
        conn_idx: usize,
    },
    WriteText {
        conn_idx: usize,
        path: String,
        text: String,
    },
    Files {
        conn_idx: usize,
        action: String,
        path: String,
        dst: Option<String>,
    },
    ZimList {
        conn_idx: usize,
        rescan: bool,
    },
    ListModels {
        conn_idx: usize,
        rescan: bool,
    },
    ZimSearch {
        conn_idx: usize,
        query: String,
        archive: Option<String>,
        mode: Option<String>,
        limit: usize,
    },
    ZimRead {
        conn_idx: usize,
        archive: String,
        path: String,
        max_chars: usize,
        offset: usize,
        raw: bool,
    },
    Desktop {
        conn_idx: usize,
        payload: String,
    },
    DesktopControls {
        conn_idx: usize,
    },
    VrPairApprove {
        conn_idx: usize,
        code: Option<u32>,
    },
    VrPairDeny {
        conn_idx: usize,
    },
    VrSetStream {
        conn_idx: usize,
        payload: String,
    },
    VmSnapshotCapture {
        conn_idx: usize,
        payload: String,
    },
    VmSnapshotRestore {
        conn_idx: usize,
        payload: String,
    },
    VmUefiBoot {
        conn_idx: usize,
        payload: String,
    },
    ConfigStatus {
        conn_idx: usize,
    },
    SystemConfig {
        conn_idx: usize,
        payload: String,
    },
    ContainersConfig {
        conn_idx: usize,
        payload: String,
    },
    IntentsDefault {
        conn_idx: usize,
        payload: String,
    },
    FilesOpen {
        conn_idx: usize,
        payload: String,
    },
    AppSearch {
        conn_idx: usize,
        query: String,
    },
    AppInstall {
        conn_idx: usize,
        payload: String,
    },
    AppInstallStatus {
        conn_idx: usize,
    },
    AppInstallCancel {
        conn_idx: usize,
        payload: String,
    },
    DisplaySetMode {
        conn_idx: usize,
        payload: String,
    },
    VrLaunchGame {
        conn_idx: usize,
        payload: String,
    },
    VrMenu {
        conn_idx: usize,
    },
    VrMenuRequest {
        conn_idx: usize,
        payload: String,
    },
}
