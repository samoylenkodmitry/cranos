//! Pure-Rust Win32 FFI surface for `cranos-win-agent.exe` (zero external crates).
//!
//! Uses only inbox Windows DLLs (`kernel32`, `user32`, `gdi32`, `wtsapi32`, `advapi32`, `dwmapi`):
//! - Positive unlocked interactive desktop detection (`OpenInputDesktop` + `WTSRegisterSessionNotification`)
//! - Per-`run_id` Job Objects (`CreateJobObjectW` + `AssignProcessToJobObject`) for child attribution
//! - Top-level & modal window discovery (`EnumWindows`, `GW_OWNER`, `IsWindowEnabled`, `SetPropW`)
//! - Off-thread `PrintWindow(PW_RENDERFULLCONTENT)` BGRA capture into DIB sections
//! - Targeted keyboard/pointer input (`SendInput`) and graceful cancellable `PostMessageW(WM_CLOSE)`

#![cfg(windows)]
#![allow(non_snake_case, non_camel_case_types, dead_code, clippy::upper_case_acronyms)]

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::mem::{size_of, zeroed};
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_win_agent::proto::{
    EV_BUTTON, EV_CLOSE_REQUEST, EV_FOCUS, EV_KEY, EV_MOTION, EV_RESIZE, EV_WHEEL, EncodedFrame,
    FrameSignature, GuestSessionState, MODAL_SCOPE_NONE, MODAL_SCOPE_WINDOW, WIN_KIND_DIALOG,
    WIN_KIND_NORMAL, WindowContinuityProof, encode_changed_frame, fnv1a_64,
    map_motion_to_window_offset, should_refocus_before_key, translate_wheel_event,
};
use cranos_win_agent::seen::{BLACK_TURNS, Edges, cut, is_black, seen_part, whole_size};

pub type BOOL = i32;
pub type DWORD = u32;
pub type UINT = u32;
pub type WORD = u16;
pub type LONG = i32;
pub type WPARAM = usize;
pub type LPARAM = isize;
pub type LRESULT = isize;
pub type HANDLE = *mut c_void;
pub type HWND = *mut c_void;
pub type HDC = *mut c_void;
pub type HBITMAP = *mut c_void;
pub type HGDIOBJ = *mut c_void;
pub type HINSTANCE = *mut c_void;
pub type HDESK = *mut c_void;
pub type ATOM = u16;

const FALSE: BOOL = 0;
const TRUE: BOOL = 1;
const GW_OWNER: UINT = 4;
const GWL_STYLE: i32 = -16;
const GWL_EXSTYLE: i32 = -20;
const WS_VISIBLE: DWORD = 0x1000_0000;
const WS_CHILD: DWORD = 0x4000_0000;
const WS_DISABLED: DWORD = 0x0800_0000;
const WS_THICKFRAME: DWORD = 0x0004_0000;
const WS_EX_TOOLWINDOW: DWORD = 0x0000_0080;
const WS_EX_NOACTIVATE: DWORD = 0x0800_0000;
const DWMWA_EXTENDED_FRAME_BOUNDS: DWORD = 9;
const DWMWA_CLOAKED: DWORD = 14;
const PW_RENDERFULLCONTENT: UINT = 2;
const DIB_RGB_COLORS: UINT = 0;
const BI_RGB: DWORD = 0;
const WM_CLOSE: UINT = 0x0010;
const WM_WTSSESSION_CHANGE: UINT = 0x02B1;
const WTS_SESSION_LOCK: WPARAM = 0x7;
const WTS_SESSION_UNLOCK: WPARAM = 0x8;
const WTS_SESSION_LOGOFF: WPARAM = 0x6;
const NOTIFY_FOR_THIS_SESSION: DWORD = 0;
const HWND_MESSAGE: HWND = (-3isize) as HWND;
const PM_REMOVE: UINT = 0x0001;
const DESKTOP_READOBJECTS: DWORD = 0x0001;
const UOI_NAME: i32 = 2;
const TOKEN_QUERY: DWORD = 0x0008;
const TOKEN_USER_CLASS: DWORD = 1;
const PROCESS_QUERY_LIMITED_INFORMATION: DWORD = 0x1000;
const PROCESS_SET_INFORMATION: DWORD = 0x0200;
const CREATE_SUSPENDED: DWORD = 0x0000_0004;
const NORMAL_PRIORITY_CLASS: DWORD = 0x20;
const ABOVE_NORMAL_PRIORITY_CLASS: DWORD = 0x8000;
const THREAD_PRIORITY_HIGHEST: i32 = 2;
const STILL_ACTIVE: DWORD = 259;
const JOB_OBJECT_BASIC_PROCESS_ID_LIST: DWORD = 3;
const SWP_NOSIZE: UINT = 0x0001;
const SWP_NOMOVE: UINT = 0x0002;
const SWP_NOZORDER: UINT = 0x0004;
const SWP_NOACTIVATE: UINT = 0x0010;
const SWP_SHOWWINDOW: UINT = 0x0040;
const HWND_TOPMOST: HWND = (-1isize) as HWND;
const HWND_NOTOPMOST: HWND = (-2isize) as HWND;
const SW_RESTORE: i32 = 9;
const INPUT_MOUSE: DWORD = 0;
const INPUT_KEYBOARD: DWORD = 1;
const KEYEVENTF_EXTENDEDKEY: DWORD = 0x0001;
const KEYEVENTF_KEYUP: DWORD = 0x0002;
const KEYEVENTF_SCANCODE: DWORD = 0x0008;
const MOUSEEVENTF_MOVE: DWORD = 0x0001;
const MOUSEEVENTF_LEFTDOWN: DWORD = 0x0002;
const MOUSEEVENTF_LEFTUP: DWORD = 0x0004;
const MOUSEEVENTF_RIGHTDOWN: DWORD = 0x0008;
const MOUSEEVENTF_RIGHTUP: DWORD = 0x0010;
const MOUSEEVENTF_MIDDLEDOWN: DWORD = 0x0020;
const MOUSEEVENTF_MIDDLEUP: DWORD = 0x0040;
const MOUSEEVENTF_WHEEL: DWORD = 0x0800;
const MOUSEEVENTF_ABSOLUTE: DWORD = 0x8000;
const SM_CXSCREEN: i32 = 0;
const SM_CYSCREEN: i32 = 1;
const ERROR_ALREADY_EXISTS: DWORD = 183;
const ATTACH_PARENT_PROCESS: DWORD = u32::MAX;

static SESSION_LOCKED: AtomicBool = AtomicBool::new(false);
static SESSION_LOGOFF: AtomicBool = AtomicBool::new(false);
const TOKEN_MAGIC_HI: u64 = 0xC4A0_0000_0000_0000;
static NEXT_TOKEN_SEQ: AtomicU64 = AtomicU64::new(1);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RECT {
    pub left: LONG,
    pub top: LONG,
    pub right: LONG,
    pub bottom: LONG,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct FILETIME {
    dwLowDateTime: DWORD,
    dwHighDateTime: DWORD,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BITMAPINFOHEADER {
    biSize: DWORD,
    biWidth: LONG,
    biHeight: LONG,
    biPlanes: WORD,
    biBitCount: WORD,
    biCompression: DWORD,
    biSizeImage: DWORD,
    biXPelsPerMeter: LONG,
    biYPelsPerMeter: LONG,
    biClrUsed: DWORD,
    biClrImportant: DWORD,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BITMAPINFO {
    bmiHeader: BITMAPINFOHEADER,
    bmiColors: [DWORD; 1],
}

#[repr(C)]
struct WNDCLASSW {
    style: UINT,
    lpfnWndProc: unsafe extern "system" fn(HWND, UINT, WPARAM, LPARAM) -> LRESULT,
    cbClsExtra: i32,
    cbWndExtra: i32,
    hInstance: HINSTANCE,
    hIcon: HANDLE,
    hCursor: HANDLE,
    hbrBackground: HANDLE,
    lpszMenuName: *const u16,
    lpszClassName: *const u16,
}

#[repr(C)]
struct MSG {
    hwnd: HWND,
    message: UINT,
    wParam: WPARAM,
    lParam: LPARAM,
    time: DWORD,
    pt_x: LONG,
    pt_y: LONG,
}

#[repr(C)]
struct STARTUPINFOW {
    cb: DWORD,
    lpReserved: *mut u16,
    lpDesktop: *mut u16,
    lpTitle: *mut u16,
    dwX: DWORD,
    dwY: DWORD,
    dwXSize: DWORD,
    dwYSize: DWORD,
    dwXCountChars: DWORD,
    dwYCountChars: DWORD,
    dwFillAttribute: DWORD,
    dwFlags: DWORD,
    wShowWindow: WORD,
    cbReserved2: WORD,
    lpReserved2: *mut u8,
    hStdInput: HANDLE,
    hStdOutput: HANDLE,
    hStdError: HANDLE,
}

#[repr(C)]
struct PROCESS_INFORMATION {
    hProcess: HANDLE,
    hThread: HANDLE,
    dwProcessId: DWORD,
    dwThreadId: DWORD,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MOUSEINPUT {
    dx: LONG,
    dy: LONG,
    mouseData: DWORD,
    dwFlags: DWORD,
    time: DWORD,
    dwExtraInfo: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct KEYBDINPUT {
    wVk: WORD,
    wScan: WORD,
    dwFlags: DWORD,
    time: DWORD,
    dwExtraInfo: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
union INPUT_UNION {
    mi: MOUSEINPUT,
    ki: KEYBDINPUT,
    _pad: [u8; 32],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct INPUT {
    kind: DWORD,
    u: INPUT_UNION,
}

#[repr(C)]
struct SID_AND_ATTRIBUTES {
    sid: *mut c_void,
    attributes: DWORD,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentProcessId() -> DWORD;
    fn GetCurrentThreadId() -> DWORD;
    fn GetCurrentProcess() -> HANDLE;
    fn GetModuleHandleW(lpModuleName: *const u16) -> HINSTANCE;
    fn ProcessIdToSessionId(dwProcessId: DWORD, pSessionId: *mut DWORD) -> BOOL;
    fn GetCurrentThread() -> HANDLE;
    fn SetThreadPriority(hThread: HANDLE, nPriority: i32) -> BOOL;
    fn GetPriorityClass(hProcess: HANDLE) -> DWORD;
    fn SetPriorityClass(hProcess: HANDLE, dwPriorityClass: DWORD) -> BOOL;
    fn OpenProcess(dwDesiredAccess: DWORD, bInheritHandle: BOOL, dwProcessId: DWORD) -> HANDLE;
    fn CloseHandle(hObject: HANDLE) -> BOOL;
    fn GetProcessTimes(
        hProcess: HANDLE,
        lpCreationTime: *mut FILETIME,
        lpExitTime: *mut FILETIME,
        lpKernelTime: *mut FILETIME,
        lpUserTime: *mut FILETIME,
    ) -> BOOL;
    fn QueryFullProcessImageNameW(
        hProcess: HANDLE,
        dwFlags: DWORD,
        lpExeName: *mut u16,
        lpdwSize: *mut DWORD,
    ) -> BOOL;
    fn CreateJobObjectW(lpJobAttributes: *mut c_void, lpName: *const u16) -> HANDLE;
    fn AssignProcessToJobObject(hJob: HANDLE, hProcess: HANDLE) -> BOOL;
    fn QueryInformationJobObject(
        hJob: HANDLE,
        JobObjectInformationClass: DWORD,
        lpJobObjectInformation: *mut c_void,
        cbJobObjectInformationLength: DWORD,
        lpReturnLength: *mut DWORD,
    ) -> BOOL;
    fn CreateProcessW(
        lpApplicationName: *const u16,
        lpCommandLine: *mut u16,
        lpProcessAttributes: *mut c_void,
        lpThreadAttributes: *mut c_void,
        bInheritHandles: BOOL,
        dwCreationFlags: DWORD,
        lpEnvironment: *mut c_void,
        lpCurrentDirectory: *const u16,
        lpStartupInfo: *mut STARTUPINFOW,
        lpProcessInformation: *mut PROCESS_INFORMATION,
    ) -> BOOL;
    fn ResumeThread(hThread: HANDLE) -> DWORD;
    fn GetExitCodeProcess(hProcess: HANDLE, lpExitCode: *mut DWORD) -> BOOL;
    fn GetLastError() -> DWORD;
    fn CreateMutexW(
        lpMutexAttributes: *mut c_void,
        bInitialOwner: BOOL,
        lpName: *const u16,
    ) -> HANDLE;
    fn AttachConsole(dwProcessId: DWORD) -> BOOL;
}

#[link(name = "advapi32")]
unsafe extern "system" {
    fn OpenProcessToken(
        ProcessHandle: HANDLE,
        DesiredAccess: DWORD,
        TokenHandle: *mut HANDLE,
    ) -> BOOL;
    fn GetTokenInformation(
        TokenHandle: HANDLE,
        TokenInformationClass: DWORD,
        TokenInformation: *mut c_void,
        TokenInformationLength: DWORD,
        ReturnLength: *mut DWORD,
    ) -> BOOL;
    fn GetLengthSid(pSid: *mut c_void) -> DWORD;
}

#[link(name = "user32")]
unsafe extern "system" {
    fn RegisterClassW(lpWndClass: *const WNDCLASSW) -> ATOM;
    fn CreateWindowExW(
        dwExStyle: DWORD,
        lpClassName: *const u16,
        lpWindowName: *const u16,
        dwStyle: DWORD,
        X: i32,
        Y: i32,
        nWidth: i32,
        nHeight: i32,
        hWndParent: HWND,
        hMenu: HANDLE,
        hInstance: HINSTANCE,
        lpParam: *mut c_void,
    ) -> HWND;
    fn DefWindowProcW(hWnd: HWND, Msg: UINT, wParam: WPARAM, lParam: LPARAM) -> LRESULT;
    fn PeekMessageW(
        lpMsg: *mut MSG,
        hWnd: HWND,
        wMsgFilterMin: UINT,
        wMsgFilterMax: UINT,
        wRemoveMsg: UINT,
    ) -> BOOL;
    fn TranslateMessage(lpMsg: *const MSG) -> BOOL;
    fn DispatchMessageW(lpMsg: *const MSG) -> LRESULT;
    fn OpenInputDesktop(dwFlags: DWORD, fInherit: BOOL, dwDesiredAccess: DWORD) -> HDESK;
    fn CloseDesktop(hDesktop: HDESK) -> BOOL;
    fn GetUserObjectInformationW(
        hObj: HANDLE,
        nIndex: i32,
        pvInfo: *mut c_void,
        nLength: DWORD,
        lpnLengthNeeded: *mut DWORD,
    ) -> BOOL;
    fn EnumWindows(
        lpEnumFunc: unsafe extern "system" fn(HWND, LPARAM) -> BOOL,
        lParam: LPARAM,
    ) -> BOOL;
    fn IsWindow(hWnd: HWND) -> BOOL;
    fn IsWindowVisible(hWnd: HWND) -> BOOL;
    fn IsIconic(hWnd: HWND) -> BOOL;
    fn IsWindowEnabled(hWnd: HWND) -> BOOL;
    fn GetWindowLongW(hWnd: HWND, nIndex: i32) -> LONG;
    fn GetWindow(hWnd: HWND, uCmd: UINT) -> HWND;
    fn GetWindowRect(hWnd: HWND, lpRect: *mut RECT) -> BOOL;
    fn GetWindowTextW(hWnd: HWND, lpString: *mut u16, nMaxCount: i32) -> i32;
    fn GetClassNameW(hWnd: HWND, lpClassName: *mut u16, nMaxCount: i32) -> i32;
    fn GetWindowThreadProcessId(hWnd: HWND, lpdwProcessId: *mut DWORD) -> DWORD;
    fn GetPropW(hWnd: HWND, lpString: *const u16) -> HANDLE;
    fn SetPropW(hWnd: HWND, lpString: *const u16, hData: HANDLE) -> BOOL;
    fn PostMessageW(hWnd: HWND, Msg: UINT, wParam: WPARAM, lParam: LPARAM) -> BOOL;
    fn GetForegroundWindow() -> HWND;
    fn AttachThreadInput(idAttach: DWORD, idAttachTo: DWORD, fAttach: BOOL) -> BOOL;
    fn SetForegroundWindow(hWnd: HWND) -> BOOL;
    fn SetActiveWindow(hWnd: HWND) -> HWND;
    fn BringWindowToTop(hWnd: HWND) -> BOOL;
    fn ShowWindow(hWnd: HWND, nCmdShow: i32) -> BOOL;
    fn SetWindowPos(
        hWnd: HWND,
        hWndInsertAfter: HWND,
        X: i32,
        Y: i32,
        cx: i32,
        cy: i32,
        uFlags: UINT,
    ) -> BOOL;
    fn GetSystemMetrics(nIndex: i32) -> i32;
    fn SendInput(cInputs: UINT, pInputs: *const INPUT, cbSize: i32) -> UINT;
    fn PrintWindow(hwnd: HWND, hdcBlt: HDC, nFlags: UINT) -> BOOL;
    fn GetDC(hWnd: HWND) -> HDC;
    fn ReleaseDC(hWnd: HWND, hDC: HDC) -> i32;
}

#[link(name = "gdi32")]
unsafe extern "system" {
    fn CreateCompatibleDC(hdc: HDC) -> HDC;
    fn DeleteDC(hdc: HDC) -> BOOL;
    fn CreateDIBSection(
        hdc: HDC,
        lpbmi: *const BITMAPINFO,
        usage: UINT,
        ppvBits: *mut *mut c_void,
        hSection: HANDLE,
        offset: DWORD,
    ) -> HBITMAP;
    fn SelectObject(hdc: HDC, h: HGDIOBJ) -> HGDIOBJ;
    fn DeleteObject(ho: HGDIOBJ) -> BOOL;
}

#[link(name = "wtsapi32")]
unsafe extern "system" {
    fn WTSRegisterSessionNotification(hWnd: HWND, dwFlags: DWORD) -> BOOL;
}

#[link(name = "dwmapi")]
unsafe extern "system" {
    fn DwmGetWindowAttribute(
        hwnd: HWND,
        dwAttribute: DWORD,
        pvAttribute: *mut c_void,
        cbAttribute: DWORD,
    ) -> LONG;
    fn DwmFlush() -> LONG;
}

/// The edges of the whole window and of its seen part on the screen.
fn window_edges(hwnd: HWND) -> Option<(Edges, Edges)> {
    let edges = |rect: RECT| [rect.left, rect.top, rect.right, rect.bottom];
    let (mut window, mut frame) = (RECT::default(), RECT::default());
    if unsafe { GetWindowRect(hwnd, &mut window) } == 0 {
        return None;
    }
    let known = unsafe {
        DwmGetWindowAttribute(
            hwnd,
            DWMWA_EXTENDED_FRAME_BOUNDS,
            (&raw mut frame).cast(),
            size_of::<RECT>() as DWORD,
        )
    } == 0;
    let window = edges(window);
    Some((window, seen_part(window, known.then(|| edges(frame)))))
}

fn to_wide_nul(s: &str) -> Vec<u16> {
    let mut v: Vec<u16> = s.encode_utf16().collect();
    v.push(0);
    v
}

unsafe extern "system" fn session_wnd_proc(
    hwnd: HWND,
    msg: UINT,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if msg == WM_WTSSESSION_CHANGE {
        match wparam {
            WTS_SESSION_LOCK => SESSION_LOCKED.store(true, Ordering::Release),
            WTS_SESSION_UNLOCK => SESSION_LOCKED.store(false, Ordering::Release),
            WTS_SESSION_LOGOFF => SESSION_LOGOFF.store(true, Ordering::Release),
            _ => {}
        }
        return 0;
    }
    unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
}

pub struct SessionMonitor {
    hwnd: HWND,
}

impl SessionMonitor {
    pub fn new() -> Self {
        let class_name = to_wide_nul("CranOsWinAgentSessionMon");
        unsafe {
            let hinst = GetModuleHandleW(null());
            let wc = WNDCLASSW {
                style: 0,
                lpfnWndProc: session_wnd_proc,
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: hinst,
                hIcon: null_mut(),
                hCursor: null_mut(),
                hbrBackground: null_mut(),
                lpszMenuName: null(),
                lpszClassName: class_name.as_ptr(),
            };
            let _ = RegisterClassW(&wc);
            let hwnd = CreateWindowExW(
                0,
                class_name.as_ptr(),
                class_name.as_ptr(),
                0,
                0,
                0,
                0,
                0,
                HWND_MESSAGE,
                null_mut(),
                hinst,
                null_mut(),
            );
            if !hwnd.is_null() {
                let _ = WTSRegisterSessionNotification(hwnd, NOTIFY_FOR_THIS_SESSION);
            }
            Self { hwnd }
        }
    }

    pub fn pump_messages(&self) {
        unsafe {
            let mut msg: MSG = zeroed();
            for _ in 0..32 {
                if PeekMessageW(&mut msg, self.hwnd, 0, 0, PM_REMOVE) == 0 {
                    break;
                }
                let _ = TranslateMessage(&msg);
                let _ = DispatchMessageW(&msg);
            }
        }
    }

    /// Positively verifies whether the interactive user desktop is unlocked (`Default` desktop).
    pub fn current_state(&self) -> GuestSessionState {
        if SESSION_LOGOFF.load(Ordering::Acquire) {
            return GuestSessionState::SigningOut;
        }
        if SESSION_LOCKED.load(Ordering::Acquire) {
            return GuestSessionState::Locked;
        }
        unsafe {
            let hdesk = OpenInputDesktop(0, FALSE, DESKTOP_READOBJECTS);
            if hdesk.is_null() {
                return GuestSessionState::Locked;
            }
            let mut name_buf = [0u16; 128];
            let mut needed: DWORD = 0;
            let ok = GetUserObjectInformationW(
                hdesk,
                UOI_NAME,
                name_buf.as_mut_ptr().cast(),
                (name_buf.len() * 2) as DWORD,
                &mut needed,
            );
            let _ = CloseDesktop(hdesk);
            if ok == 0 {
                return GuestSessionState::Locked;
            }
            let len = name_buf.iter().position(|&c| c == 0).unwrap_or(0);
            let name = String::from_utf16_lossy(&name_buf[..len]);
            if name.eq_ignore_ascii_case("Default") {
                GuestSessionState::DesktopReadyUnlocked
            } else {
                GuestSessionState::Locked
            }
        }
    }
}

pub fn query_session_identity() -> (u32, u64) {
    unsafe {
        let pid = GetCurrentProcessId();
        let mut session_id: DWORD = 0;
        let _ = ProcessIdToSessionId(pid, &mut session_id);
        let mut sid_hash = 0x51D0_0001u64 ^ u64::from(session_id);
        let mut token: HANDLE = null_mut();
        if OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) != 0 {
            let mut buf = [0u8; 256];
            let mut ret_len: DWORD = 0;
            if GetTokenInformation(
                token,
                TOKEN_USER_CLASS,
                buf.as_mut_ptr().cast(),
                buf.len() as DWORD,
                &mut ret_len,
            ) != 0
                && (ret_len as usize) >= size_of::<SID_AND_ATTRIBUTES>()
            {
                let saa = &*(buf.as_ptr().cast::<SID_AND_ATTRIBUTES>());
                if !saa.sid.is_null() {
                    let sid_len = GetLengthSid(saa.sid) as usize;
                    if sid_len > 0 && sid_len <= 128 {
                        let bytes = std::slice::from_raw_parts(saa.sid.cast::<u8>(), sid_len);
                        sid_hash = fnv1a_64(bytes);
                    }
                }
            }
            let _ = CloseHandle(token);
        }
        (session_id, sid_hash)
    }
}

struct TrackedJob {
    run_id: u64,
    job: HANDLE,
    root_proc: HANDLE,
    root_pid: u32,
}

impl Drop for TrackedJob {
    fn drop(&mut self) {
        unsafe {
            if !self.root_proc.is_null() {
                let _ = CloseHandle(self.root_proc);
            }
            if !self.job.is_null() {
                let _ = CloseHandle(self.job);
            }
        }
    }
}

/// Windows has much work of its own after the clock of a container moved forward by hours, and it has one
/// processor. So a program comes before this work. The agent takes its pictures with the priority of the
/// program, and the thread that serves CranOS comes before both. The clock comes first, see `clock::serve`.
pub fn come_before_programs() {
    unsafe {
        let _ = SetPriorityClass(GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS);
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    }
}

pub struct RunTracker {
    jobs: Vec<TrackedJob>,
    /// The processes of the programs that [`RunTracker::raise`] has seen.
    raised: HashSet<u32>,
}

impl RunTracker {
    pub fn new() -> Self {
        Self { jobs: Vec::new(), raised: HashSet::new() }
    }

    pub fn launch_app(
        &mut self,
        run_id: u64,
        exe_path: &str,
        args: &[String],
        working_dir: &str,
    ) -> Result<u32, (u32, String)> {
        let mut cmdline = String::new();
        if exe_path.contains(' ') && !exe_path.starts_with('"') {
            cmdline.push('"');
            cmdline.push_str(exe_path);
            cmdline.push('"');
        } else {
            cmdline.push_str(exe_path);
        }
        for arg in args {
            cmdline.push(' ');
            if arg.contains(' ') && !arg.starts_with('"') {
                cmdline.push('"');
                cmdline.push_str(arg);
                cmdline.push('"');
            } else {
                cmdline.push_str(arg);
            }
        }
        let mut cmd_w = to_wide_nul(&cmdline);
        let cwd_w = if working_dir.trim().is_empty() {
            None
        } else {
            Some(to_wide_nul(working_dir))
        };

        unsafe {
            let job = CreateJobObjectW(null_mut(), null());
            let mut si: STARTUPINFOW = zeroed();
            si.cb = size_of::<STARTUPINFOW>() as DWORD;
            let mut pi: PROCESS_INFORMATION = zeroed();
            let ok = CreateProcessW(
                null(),
                cmd_w.as_mut_ptr(),
                null_mut(),
                null_mut(),
                FALSE,
                CREATE_SUSPENDED | ABOVE_NORMAL_PRIORITY_CLASS,
                null_mut(),
                cwd_w.as_ref().map_or(null(), |v| v.as_ptr()),
                &mut si,
                &mut pi,
            );
            if ok == 0 {
                let err = GetLastError();
                if !job.is_null() {
                    let _ = CloseHandle(job);
                }
                return Err((err, format!("CreateProcessW failed (win32 error {err})")));
            }
            if !job.is_null() {
                let _ = AssignProcessToJobObject(job, pi.hProcess);
            }
            let _ = ResumeThread(pi.hThread);
            let _ = CloseHandle(pi.hThread);
            let pid = pi.dwProcessId;
            self.jobs.push(TrackedJob {
                run_id,
                job,
                root_proc: pi.hProcess,
                root_pid: pid,
            });
            Ok(pid)
        }
    }

    /// Maps every PID currently inside a tracked per-app Job Object back to its `run_id`.
    pub fn pid_to_run_map(&self) -> HashMap<u32, u64> {
        let mut out = HashMap::new();
        // JOBOBJECT_BASIC_PROCESS_ID_LIST header is two DWORDs + array of usize PIDs.
        let mut raw = [0usize; 258];
        for tj in &self.jobs {
            out.insert(tj.root_pid, tj.run_id);
            if tj.job.is_null() {
                continue;
            }
            unsafe {
                let mut ret_len: DWORD = 0;
                let ok = QueryInformationJobObject(
                    tj.job,
                    JOB_OBJECT_BASIC_PROCESS_ID_LIST,
                    raw.as_mut_ptr().cast(),
                    (raw.len() * size_of::<usize>()) as DWORD,
                    &mut ret_len,
                );
                if ok != 0 && ret_len >= 8 {
                    let hdr = raw.as_ptr().cast::<DWORD>();
                    let count = (*hdr.add(1) as usize).min(256);
                    for i in 0..count {
                        let pid = raw[1 + i] as u32;
                        if pid != 0 {
                            out.insert(pid, tj.run_id);
                        }
                    }
                }
            }
        }
        out
    }

    /// Windows gives a new process of a program the normal priority again. The agent raises each one once, so a
    /// program can choose another priority for its processes.
    pub fn raise(&mut self, pid_to_run: &HashMap<u32, u64>) {
        self.raised.retain(|pid| pid_to_run.contains_key(pid));
        for &pid in pid_to_run.keys() {
            if !self.raised.insert(pid) {
                continue;
            }
            unsafe {
                let process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_SET_INFORMATION, FALSE, pid);
                if process.is_null() {
                    continue;
                }
                if GetPriorityClass(process) == NORMAL_PRIORITY_CLASS {
                    let _ = SetPriorityClass(process, ABOVE_NORMAL_PRIORITY_CLASS);
                }
                let _ = CloseHandle(process);
            }
        }
    }

    /// Reaps exited runs whose root process & Job Object have zero live processes left.
    pub fn reap_exited(&mut self) -> Vec<(u64, i32)> {
        let mut exited = Vec::new();
        let pid_map = self.pid_to_run_map();
        let mut live_runs = HashSet::new();
        for &rid in pid_map.values() {
            live_runs.insert(rid);
        }
        let mut i = 0;
        while i < self.jobs.len() {
            let mut code: DWORD = STILL_ACTIVE;
            let root_done = unsafe {
                GetExitCodeProcess(self.jobs[i].root_proc, &mut code) != 0 && code != STILL_ACTIVE
            };
            let job_empty = self.jobs[i].job.is_null() || {
                let mut raw = [0usize; 16];
                let mut ret_len: DWORD = 0;
                unsafe {
                    QueryInformationJobObject(
                        self.jobs[i].job,
                        JOB_OBJECT_BASIC_PROCESS_ID_LIST,
                        raw.as_mut_ptr().cast(),
                        (raw.len() * size_of::<usize>()) as DWORD,
                        &mut ret_len,
                    ) != 0
                        && *(raw.as_ptr().cast::<DWORD>().add(1)) == 0
                }
            };
            if root_done && job_empty {
                let tj = self.jobs.swap_remove(i);
                exited.push((tj.run_id, code as i32));
            } else {
                i += 1;
            }
        }
        exited
    }
}

#[derive(Clone, Debug)]
pub struct DiscoveredWin {
    pub hwnd: u64,
    pub owner_hwnd: u64,
    pub kind: u32,
    pub modal_scope: u32,
    pub resizable: bool,
    pub title: String,
    pub app_id: String,
    pub rect: RECT,
    pub proof: WindowContinuityProof,
    pub run_id: u64,
}

fn is_ignored_shell_class(cls: &str) -> bool {
    matches!(
        cls,
        "Progman"
            | "WorkerW"
            | "Shell_TrayWnd"
            | "Shell_SecondaryTrayWnd"
            | "DV2ControlHost"
            | "Windows.UI.Core.CoreWindow"
            | "EdgeUiInputTopWndClass"
            | "CranOsWinAgentSessionMon"
    )
}

fn process_create_time_and_name(pid: u32) -> (u64, String) {
    unsafe {
        let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
        if h.is_null() {
            return (0, String::new());
        }
        let mut ct = FILETIME::default();
        let mut et = FILETIME::default();
        let mut kt = FILETIME::default();
        let mut ut = FILETIME::default();
        let create_100ns = if GetProcessTimes(h, &mut ct, &mut et, &mut kt, &mut ut) != 0 {
            u64::from(ct.dwLowDateTime) | (u64::from(ct.dwHighDateTime) << 32)
        } else {
            0
        };
        let mut buf = [0u16; 260];
        let mut len = buf.len() as DWORD;
        let name = if QueryFullProcessImageNameW(h, 0, buf.as_mut_ptr(), &mut len) != 0 {
            let full = String::from_utf16_lossy(&buf[..len as usize]);
            full.rsplit(['\\', '/']).next().unwrap_or("").to_string()
        } else {
            String::new()
        };
        let _ = CloseHandle(h);
        (create_100ns, name)
    }
}

fn get_or_stamp_win_token(hwnd: HWND) -> u64 {
    let prop_name = to_wide_nul("CRANOS_WIN_TOKEN");
    unsafe {
        let existing = GetPropW(hwnd, prop_name.as_ptr()) as usize as u64;
        if existing != 0 && (existing & 0xFFFF_FFFF) != 0 {
            let low = existing & 0xFFFF_FFFF;
            NEXT_TOKEN_SEQ.fetch_max(low.saturating_add(1), Ordering::Relaxed);
            return existing;
        }
        let seq = NEXT_TOKEN_SEQ.fetch_add(1, Ordering::Relaxed) & 0xFFFF_FFFF;
        let tok = TOKEN_MAGIC_HI | seq.max(1);
        let _ = SetPropW(hwnd, prop_name.as_ptr(), tok as usize as HANDLE);
        tok
    }
}

fn get_win_run_id_prop(hwnd: HWND) -> u64 {
    let prop_name = to_wide_nul("CRANOS_RUN_ID");
    unsafe { GetPropW(hwnd, prop_name.as_ptr()) as usize as u64 }
}

fn stamp_win_run_id_prop(hwnd: HWND, run_id: u64) {
    if run_id == 0 {
        return;
    }
    let prop_name = to_wide_nul("CRANOS_RUN_ID");
    unsafe {
        if (GetPropW(hwnd, prop_name.as_ptr()) as usize as u64) != run_id {
            let _ = SetPropW(hwnd, prop_name.as_ptr(), run_id as usize as HANDLE);
        }
    }
}

unsafe extern "system" fn enum_windows_cb(hwnd: HWND, lparam: LPARAM) -> BOOL {
    let out = unsafe { &mut *(lparam as *mut Vec<HWND>) };
    out.push(hwnd);
    TRUE
}

/// Enumerates visible top-level and dialog windows belonging to CranOS-managed runs.
///
/// Attribution order:
/// 1. Live per-`run_id` Job Object PID map (`pid_to_run`).
/// 2. Persisted `CRANOS_RUN_ID` HWND property (survives a fresh helper process restart when
///    `pid_to_run` starts empty!).
/// 3. Owner HWND's live/persisted `run_id` (for owned modal/helper dialogs).
///
/// Unrelated desktop windows (`run_id == 0`) are excluded unless `include_unmanaged` is explicitly
/// requested for diagnostics.
pub fn enumerate_visible_windows(
    pid_to_run: &HashMap<u32, u64>,
    include_unmanaged: bool,
) -> Vec<DiscoveredWin> {
    let mut hwnds: Vec<HWND> = Vec::new();
    unsafe {
        let _ = EnumWindows(enum_windows_cb, (&mut hwnds as *mut Vec<HWND>) as LPARAM);
    }
    let self_pid = unsafe { GetCurrentProcessId() };
    let mut out = Vec::new();
    for hwnd in hwnds {
        unsafe {
            // Keep minimized (`IsIconic`) managed windows enumerated so their Dock task entry
            // stays alive and clicking it can invoke `ShowWindow(SW_RESTORE)` via `EV_FOCUS`;
            // pixel capture skips iconic windows while preserving the last presented frame.
            if IsWindowVisible(hwnd) == 0 {
                continue;
            }
            let iconic = IsIconic(hwnd) != 0;
            let style = GetWindowLongW(hwnd, GWL_STYLE) as DWORD;
            let ex_style = GetWindowLongW(hwnd, GWL_EXSTYLE) as DWORD;
            if (style & WS_VISIBLE) == 0 || (style & WS_CHILD) != 0 {
                continue;
            }
            if (ex_style & WS_EX_NOACTIVATE) != 0 {
                continue;
            }
            let mut cloaked: DWORD = 0;
            let _ = DwmGetWindowAttribute(
                hwnd,
                DWMWA_CLOAKED,
                (&mut cloaked as *mut DWORD).cast(),
                size_of::<DWORD>() as DWORD,
            );
            if cloaked != 0 {
                continue;
            }
            let mut cls_buf = [0u16; 128];
            let cls_len = GetClassNameW(hwnd, cls_buf.as_mut_ptr(), cls_buf.len() as i32);
            let cls = if cls_len > 0 {
                String::from_utf16_lossy(&cls_buf[..cls_len as usize])
            } else {
                String::new()
            };
            if is_ignored_shell_class(&cls) {
                continue;
            }
            let mut pid: DWORD = 0;
            let _ = GetWindowThreadProcessId(hwnd, &mut pid);
            if pid == 0 || pid == self_pid {
                continue;
            }
            let owner = GetWindow(hwnd, GW_OWNER);
            if (ex_style & WS_EX_TOOLWINDOW) != 0 && owner.is_null() {
                continue;
            }
            let mut run_id = pid_to_run
                .get(&pid)
                .copied()
                .unwrap_or_else(|| get_win_run_id_prop(hwnd));
            if run_id == 0 && !owner.is_null() {
                let mut owner_pid: DWORD = 0;
                let _ = GetWindowThreadProcessId(owner, &mut owner_pid);
                run_id = pid_to_run
                    .get(&owner_pid)
                    .copied()
                    .unwrap_or_else(|| get_win_run_id_prop(owner));
            }
            if run_id == 0 && !include_unmanaged {
                continue;
            }
            if run_id != 0 {
                stamp_win_run_id_prop(hwnd, run_id);
            }
            let mut rect = RECT::default();
            if !iconic {
                if GetWindowRect(hwnd, &mut rect) == 0 {
                    continue;
                }
                let w = rect.right - rect.left;
                let h = rect.bottom - rect.top;
                if w < 16 || h < 16 {
                    continue;
                }
            }
            let mut title_buf = [0u16; 128];
            let tlen = GetWindowTextW(hwnd, title_buf.as_mut_ptr(), title_buf.len() as i32);
            let title = if tlen > 0 {
                String::from_utf16_lossy(&title_buf[..tlen as usize])
            } else {
                String::new()
            };
            if title.is_empty() && owner.is_null() {
                continue;
            }

            let owner_hwnd = owner as usize as u64;
            let owner_disabled = !owner.is_null()
                && (IsWindowEnabled(owner) == 0
                    || ((GetWindowLongW(owner, GWL_STYLE) as DWORD) & WS_DISABLED) != 0);
            let (kind, modal_scope) = if !owner.is_null() {
                (
                    WIN_KIND_DIALOG,
                    if owner_disabled {
                        MODAL_SCOPE_WINDOW
                    } else {
                        MODAL_SCOPE_NONE
                    },
                )
            } else {
                (WIN_KIND_NORMAL, MODAL_SCOPE_NONE)
            };

            let (create_100ns, exe_name) = process_create_time_and_name(pid);
            let win_token_prop = get_or_stamp_win_token(hwnd);
            out.push(DiscoveredWin {
                hwnd: hwnd as usize as u64,
                owner_hwnd,
                kind,
                modal_scope,
                resizable: (style & WS_THICKFRAME) != 0,
                title,
                app_id: if exe_name.is_empty() { cls } else { exe_name },
                rect,
                proof: WindowContinuityProof {
                    hwnd: hwnd as usize as u64,
                    pid,
                    process_create_time_100ns: create_100ns,
                    win_token_prop,
                },
                run_id,
            });
        }
    }
    out
}

/// Captures a single HWND synchronously into a top-down 32-bit BGRA DIB section, hashes pixels
/// with raw `(width, height)` directly in place (skipping unchanged frames with zero allocation
/// while preserving equal-area resizes), and runs wire encoding off the main input loop inside
/// [`cranos_win_agent::capture_pool::CapturePool`] worker threads.
pub fn capture_and_encode_window(
    hwnd_raw: u64,
    last_frame_sig: Option<FrameSignature>,
) -> Option<EncodedFrame> {
    let hwnd = hwnd_raw as usize as HWND;
    unsafe {
        if IsWindowVisible(hwnd) == 0 || IsIconic(hwnd) != 0 {
            return None;
        }
        let (window, mut seen) = window_edges(hwnd)?;
        let w = window[2] - window[0];
        let h = window[3] - window[1];
        // The largest picture that the desktop takes.
        seen[2] = seen[2].min(seen[0].saturating_add(3840));
        seen[3] = seen[3].min(seen[1].saturating_add(2160));
        let (seen_w, seen_h) = ((seen[2] - seen[0]) as u32, (seen[3] - seen[1]) as u32);
        if seen_w < 16 || seen_h < 16 {
            return None;
        }
        let screen_dc = GetDC(null_mut());
        if screen_dc.is_null() {
            return None;
        }
        let mem_dc = CreateCompatibleDC(screen_dc);
        if mem_dc.is_null() {
            let _ = ReleaseDC(null_mut(), screen_dc);
            return None;
        }
        let bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: size_of::<BITMAPINFOHEADER>() as DWORD,
                biWidth: w,
                biHeight: -h, // top-down
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB,
                biSizeImage: 0,
                biXPelsPerMeter: 0,
                biYPelsPerMeter: 0,
                biClrUsed: 0,
                biClrImportant: 0,
            },
            bmiColors: [0],
        };
        let mut bits: *mut c_void = null_mut();
        let hbmp = CreateDIBSection(mem_dc, &bmi, DIB_RGB_COLORS, &mut bits, null_mut(), 0);
        if hbmp.is_null() || bits.is_null() {
            let _ = DeleteDC(mem_dc);
            let _ = ReleaseDC(null_mut(), screen_dc);
            return None;
        }
        let old = SelectObject(mem_dc, hbmp);
        let mut ok = PrintWindow(hwnd, mem_dc, PW_RENDERFULLCONTENT) != 0;
        if !ok {
            ok = PrintWindow(hwnd, mem_dc, 0) != 0;
        }
        let byte_len = (w as usize) * (h as usize) * 4;
        let mut turns = if last_frame_sig.is_none() { BLACK_TURNS } else { 0 };
        while ok && turns > 0 && is_black(std::slice::from_raw_parts(bits.cast::<u8>(), byte_len)) && DwmFlush() == 0 {
            ok = PrintWindow(hwnd, mem_dc, PW_RENDERFULLCONTENT) != 0;
            turns -= 1;
        }
        let result = if ok {
            let pixels = std::slice::from_raw_parts_mut(bits.cast::<u8>(), byte_len);
            encode_changed_frame(seen_w, seen_h, cut(pixels, window, seen), last_frame_sig)
        } else {
            None
        };
        let _ = SelectObject(mem_dc, old);
        let _ = DeleteObject(hbmp);
        let _ = DeleteDC(mem_dc);
        let _ = ReleaseDC(null_mut(), screen_dc);
        result
    }
}

fn focus_hwnd(hwnd: HWND) {
    unsafe {
        if hwnd.is_null() || IsWindow(hwnd) == 0 {
            return;
        }
        if IsIconic(hwnd) != 0 {
            let _ = ShowWindow(hwnd, SW_RESTORE);
        }
        if GetForegroundWindow() == hwnd {
            return;
        }
        // Attach input queues across the current foreground thread and target window thread so
        // `SetForegroundWindow` bypasses Windows's cross-process foreground lock without sending
        // synthetic Alt keys (which activate Win32/WinUI menus) or calling `SetFocus(top_hwnd)`
        // (which can move keyboard focus off child edit controls like WinUI RichEdit).
        let cur_tid = GetCurrentThreadId();
        let fg = GetForegroundWindow();
        let fg_tid = if !fg.is_null() {
            GetWindowThreadProcessId(fg, null_mut())
        } else {
            0
        };
        let target_tid = GetWindowThreadProcessId(hwnd, null_mut());
        let attached_fg =
            fg_tid != 0 && fg_tid != cur_tid && AttachThreadInput(cur_tid, fg_tid, TRUE) != 0;
        let attached_target = target_tid != 0
            && target_tid != cur_tid
            && target_tid != fg_tid
            && AttachThreadInput(cur_tid, target_tid, TRUE) != 0;

        let _ = BringWindowToTop(hwnd);
        let _ = SetForegroundWindow(hwnd);
        let _ = SetActiveWindow(hwnd);

        if GetForegroundWindow() != hwnd {
            let _ = SetWindowPos(
                hwnd,
                HWND_TOPMOST,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW,
            );
            let _ = SetWindowPos(
                hwnd,
                HWND_NOTOPMOST,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW,
            );
            let _ = BringWindowToTop(hwnd);
            let _ = SetForegroundWindow(hwnd);
        }

        if attached_target {
            let _ = AttachThreadInput(cur_tid, target_tid, FALSE);
        }
        if attached_fg {
            let _ = AttachThreadInput(cur_tid, fg_tid, FALSE);
        }
    }
}

fn move_cursor_window_local(hwnd: HWND, x: u32, y: u32, sent_w: u32, sent_h: u32) {
    unsafe {
        let Some((_, seen)) = window_edges(hwnd) else {
            return;
        };
        let (win_w, win_h) = (seen[2] - seen[0], seen[3] - seen[1]);
        let (dx, dy) = map_motion_to_window_offset(x, y, sent_w, sent_h, win_w, win_h);
        let sx = seen[0].saturating_add(dx);
        let sy = seen[1].saturating_add(dy);
        let scr_w = GetSystemMetrics(SM_CXSCREEN).max(1);
        let scr_h = GetSystemMetrics(SM_CYSCREEN).max(1);
        let abs_x = ((sx as i64 * 65535) / (scr_w as i64 - 1).max(1)).clamp(0, 65535) as i32;
        let abs_y = ((sy as i64 * 65535) / (scr_h as i64 - 1).max(1)).clamp(0, 65535) as i32;
        let inp = INPUT {
            kind: INPUT_MOUSE,
            u: INPUT_UNION {
                mi: MOUSEINPUT {
                    dx: abs_x,
                    dy: abs_y,
                    mouseData: 0,
                    dwFlags: MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE,
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        };
        let _ = SendInput(1, &inp, size_of::<INPUT>() as i32);
    }
}

/// Maps Linux evdev keycode (used uniformly by CranOS) to IBM AT Set-1 scan code + extended bit.
fn evdev_to_scancode(code: u32) -> Option<(WORD, bool)> {
    match code {
        1..=88 => Some((code as WORD, false)),
        96 => Some((0x1C, true)),  // KP_ENTER
        97 => Some((0x1D, true)),  // RIGHTCTRL
        98 => Some((0x35, true)),  // KPSLASH
        100 => Some((0x38, true)), // RIGHTALT
        102 => Some((0x47, true)), // HOME
        103 => Some((0x48, true)), // UP
        104 => Some((0x49, true)), // PAGEUP
        105 => Some((0x4B, true)), // LEFT
        106 => Some((0x4D, true)), // RIGHT
        107 => Some((0x4F, true)), // END
        108 => Some((0x50, true)), // DOWN
        109 => Some((0x51, true)), // PAGEDOWN
        110 => Some((0x52, true)), // INSERT
        111 => Some((0x53, true)), // DELETE
        125 => Some((0x5B, true)), // LEFTMETA
        126 => Some((0x5C, true)), // RIGHTMETA
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DispatchOutcome {
    pub refocused: bool,
    pub fg_before: u64,
    pub dispatched: bool,
    pub send_input_err: Option<DWORD>,
}

pub fn dispatch_win_event(
    hwnd_raw: u64,
    kind: u16,
    a: u32,
    b: u32,
    sent_w: u32,
    sent_h: u32,
) -> DispatchOutcome {
    let mut outcome = DispatchOutcome::default();
    let hwnd = hwnd_raw as usize as HWND;
    match kind {
        EV_CLOSE_REQUEST => unsafe {
            // Strictly graceful & cancellable close so unsaved-change prompts keep the window alive!
            let _ = PostMessageW(hwnd, WM_CLOSE, 0, 0);
        },
        EV_FOCUS => {
            if a != 0 {
                focus_hwnd(hwnd);
            }
        }
        EV_RESIZE => unsafe {
            let w = (a as i32).clamp(120, 3840);
            let h = (b as i32).clamp(80, 2160);
            let (w, h) = window_edges(hwnd)
                .map_or((w, h), |(window, seen)| whole_size(window, seen, (w, h)));
            let _ = SetWindowPos(
                hwnd,
                null_mut(),
                0,
                0,
                w,
                h,
                SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE,
            );
        },
        EV_MOTION => move_cursor_window_local(hwnd, a, b, sent_w, sent_h),
        EV_BUTTON => {
            focus_hwnd(hwnd);
            let pressed = b != 0;
            let flags = match a {
                1 | 0x110 => {
                    if pressed {
                        MOUSEEVENTF_LEFTDOWN
                    } else {
                        MOUSEEVENTF_LEFTUP
                    }
                }
                2 | 0x111 => {
                    if pressed {
                        MOUSEEVENTF_RIGHTDOWN
                    } else {
                        MOUSEEVENTF_RIGHTUP
                    }
                }
                3 | 0x112 => {
                    if pressed {
                        MOUSEEVENTF_MIDDLEDOWN
                    } else {
                        MOUSEEVENTF_MIDDLEUP
                    }
                }
                _ => return outcome,
            };
            let inp = INPUT {
                kind: INPUT_MOUSE,
                u: INPUT_UNION {
                    mi: MOUSEINPUT {
                        dx: 0,
                        dy: 0,
                        mouseData: 0,
                        dwFlags: flags,
                        time: 0,
                        dwExtraInfo: 0,
                    },
                },
            };
            unsafe {
                if SendInput(1, &inp, size_of::<INPUT>() as i32) == 0 {
                    outcome.send_input_err = Some(GetLastError());
                } else {
                    outcome.dispatched = true;
                }
            }
        }
        EV_WHEEL => {
            let Some((dw_flags, delta)) = translate_wheel_event(a, b) else {
                return outcome;
            };
            let inp = INPUT {
                kind: INPUT_MOUSE,
                u: INPUT_UNION {
                    mi: MOUSEINPUT {
                        dx: 0,
                        dy: 0,
                        mouseData: delta as DWORD,
                        dwFlags: dw_flags,
                        time: 0,
                        dwExtraInfo: 0,
                    },
                },
            };
            unsafe {
                if SendInput(1, &inp, size_of::<INPUT>() as i32) == 0 {
                    outcome.send_input_err = Some(GetLastError());
                } else {
                    outcome.dispatched = true;
                }
            }
        }
        EV_KEY => {
            if let Some((scan, ext)) = evdev_to_scancode(a) {
                if b != 0 {
                    let (fg_raw, fg_owner_raw) = unsafe {
                        let fg = GetForegroundWindow();
                        let fg_owner = if !fg.is_null() {
                            GetWindow(fg, GW_OWNER)
                        } else {
                            null_mut()
                        };
                        (fg as usize as u64, fg_owner as usize as u64)
                    };
                    if should_refocus_before_key(hwnd_raw, fg_raw, fg_owner_raw, true) {
                        outcome.refocused = true;
                        outcome.fg_before = fg_raw;
                        focus_hwnd(hwnd);
                    }
                }
                let mut flags = KEYEVENTF_SCANCODE;
                if ext {
                    flags |= KEYEVENTF_EXTENDEDKEY;
                }
                if b == 0 {
                    flags |= KEYEVENTF_KEYUP;
                }
                let inp = INPUT {
                    kind: INPUT_KEYBOARD,
                    u: INPUT_UNION {
                        ki: KEYBDINPUT {
                            wVk: 0,
                            wScan: scan,
                            dwFlags: flags,
                            time: 0,
                            dwExtraInfo: 0,
                        },
                    },
                };
                unsafe {
                    if SendInput(1, &inp, size_of::<INPUT>() as i32) == 0 {
                        outcome.send_input_err = Some(GetLastError());
                    } else {
                        outcome.dispatched = true;
                    }
                }
            }
        }
        _ => {}
    }
    outcome
}

/// Releases any pending modifier evdev keys globally via `SendInput(KEYEVENTF_KEYUP)` without
/// changing foreground focus (used when a window unmaps or the gateway disconnects mid-burst).
pub fn release_modifier_keys(codes: &[u32]) {
    for &code in codes {
        let Some((scan, ext)) = evdev_to_scancode(code) else {
            continue;
        };
        let mut flags = KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP;
        if ext {
            flags |= KEYEVENTF_EXTENDEDKEY;
        }
        let inp = INPUT {
            kind: INPUT_KEYBOARD,
            u: INPUT_UNION {
                ki: KEYBDINPUT {
                    wVk: 0,
                    wScan: scan,
                    dwFlags: flags,
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        };
        unsafe {
            let _ = SendInput(1, &inp, size_of::<INPUT>() as i32);
        }
    }
}

/// Per-session named Win32 mutex preventing duplicate interactive `cranos-win-agent.exe`
/// instances across logon autostart and manual troubleshooting runs.
pub struct SingleInstanceGuard {
    handle: HANDLE,
}

impl SingleInstanceGuard {
    pub fn acquire(name: &str) -> Result<Option<Self>, DWORD> {
        let wide = to_wide_nul(name);
        let h = unsafe { CreateMutexW(null_mut(), FALSE, wide.as_ptr()) };
        if h.is_null() {
            return Err(unsafe { GetLastError() });
        }
        if unsafe { GetLastError() } == ERROR_ALREADY_EXISTS {
            unsafe {
                CloseHandle(h);
            }
            return Ok(None);
        }
        Ok(Some(Self { handle: h }))
    }
}

impl Drop for SingleInstanceGuard {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                CloseHandle(self.handle);
            }
            self.handle = null_mut();
        }
    }
}

/// Attaches stdout/stderr to the parent console when launched interactively with `--console`.
pub fn attach_parent_console() -> bool {
    unsafe { AttachConsole(ATTACH_PARENT_PROCESS) != 0 }
}
