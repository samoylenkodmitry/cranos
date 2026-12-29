#![cfg(windows)]
#![allow(non_snake_case, non_camel_case_types)]

use std::ffi::c_void;
use std::net::TcpStream;
use std::os::windows::io::AsRawSocket;
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::win32::{BOOL, DWORD, HANDLE, HINSTANCE, HWND, LONG, UINT};

const FALSE: BOOL = 0;
const FD_READ: i32 = 0x01;
const FD_WRITE: i32 = 0x02;
const FD_CLOSE: i32 = 0x20;
const EVENT_OBJECT_SHOW: DWORD = 0x8002;
const WINEVENT_OUTOFCONTEXT: DWORD = 0x0000;
const WINEVENT_SKIPOWNPROCESS: DWORD = 0x0002;
const OBJID_WINDOW: LONG = 0;
const CHILDID_SELF: LONG = 0;
const QS_ALLINPUT: DWORD = 0x04FF;
const MWMO_INPUTAVAILABLE: DWORD = 0x0004;

type WinEventProc = unsafe extern "system" fn(
    hWinEventHook: HANDLE,
    event: DWORD,
    hwnd: HWND,
    idObject: LONG,
    idChild: LONG,
    idEventThread: DWORD,
    dwmsEventTime: DWORD,
);

static WIN_SHOW_EVENT: AtomicBool = AtomicBool::new(false);

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateEventW(
        lpEventAttributes: *mut c_void,
        bManualReset: BOOL,
        bInitialState: BOOL,
        lpName: *const u16,
    ) -> HANDLE;
    fn SetEvent(hEvent: HANDLE) -> BOOL;
    fn CloseHandle(hObject: HANDLE) -> BOOL;
}

#[link(name = "ws2_32")]
unsafe extern "system" {
    fn WSACreateEvent() -> HANDLE;
    fn WSACloseEvent(hEvent: HANDLE) -> BOOL;
    fn WSAResetEvent(hEvent: HANDLE) -> BOOL;
    fn WSAEventSelect(s: usize, hEventObject: HANDLE, lNetworkEvents: i32) -> i32;
}

#[link(name = "user32")]
unsafe extern "system" {
    fn SetWinEventHook(
        eventMin: DWORD,
        eventMax: DWORD,
        hmodWinEventProc: HINSTANCE,
        lpfnWinEventProc: WinEventProc,
        idProcess: DWORD,
        idThread: DWORD,
        dwFlags: DWORD,
    ) -> HANDLE;
    fn UnhookWinEvent(hWinEventHook: HANDLE) -> BOOL;
    fn MsgWaitForMultipleObjectsEx(
        nCount: DWORD,
        pHandles: *const HANDLE,
        dwMilliseconds: DWORD,
        dwWakeMask: DWORD,
        dwFlags: DWORD,
    ) -> DWORD;
}

#[link(name = "winmm")]
unsafe extern "system" {
    fn timeBeginPeriod(uPeriod: UINT) -> UINT;
    fn timeEndPeriod(uPeriod: UINT) -> UINT;
}

pub struct WakeEvent {
    handle: HANDLE,
}

// Win32 Event handles are thread-safe kernel objects that may be signaled from worker threads.
unsafe impl Send for WakeEvent {}
unsafe impl Sync for WakeEvent {}

impl WakeEvent {
    pub fn new() -> Self {
        let handle = unsafe { CreateEventW(null_mut(), FALSE, FALSE, null()) };
        Self { handle }
    }

    pub fn signal(&self) {
        if !self.handle.is_null() {
            unsafe {
                let _ = SetEvent(self.handle);
            }
        }
    }

    pub fn raw(&self) -> HANDLE {
        self.handle
    }
}

impl Drop for WakeEvent {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                let _ = CloseHandle(self.handle);
            }
            self.handle = null_mut();
        }
    }
}

pub struct SocketEvent {
    sock: usize,
    handle: HANDLE,
}

impl SocketEvent {
    pub fn attach(stream: &TcpStream) -> Self {
        let sock = stream.as_raw_socket() as usize;
        let handle = unsafe { WSACreateEvent() };
        if !handle.is_null() {
            let rc = unsafe { WSAEventSelect(sock, handle, FD_READ | FD_WRITE | FD_CLOSE) };
            if rc != 0 {
                unsafe {
                    let _ = WSACloseEvent(handle);
                }
                return Self {
                    sock,
                    handle: null_mut(),
                };
            }
        }
        Self { sock, handle }
    }

    pub fn reset(&self) {
        if !self.handle.is_null() {
            unsafe {
                let _ = WSAResetEvent(self.handle);
            }
        }
    }

    pub fn raw(&self) -> HANDLE {
        self.handle
    }

    pub fn is_valid(&self) -> bool {
        !self.handle.is_null()
    }
}

impl Drop for SocketEvent {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                let _ = WSAEventSelect(self.sock, null_mut(), 0);
                let _ = WSACloseEvent(self.handle);
            }
            self.handle = null_mut();
        }
    }
}

unsafe extern "system" fn win_show_hook_proc(
    _hook: HANDLE,
    _event: DWORD,
    hwnd: HWND,
    id_object: LONG,
    id_child: LONG,
    _thread: DWORD,
    _time: DWORD,
) {
    if id_object == OBJID_WINDOW && id_child == CHILDID_SELF && !hwnd.is_null() {
        WIN_SHOW_EVENT.store(true, Ordering::Release);
    }
}

pub struct WinShowHook {
    hook: HANDLE,
}

impl WinShowHook {
    pub fn install() -> Self {
        let hook = unsafe {
            SetWinEventHook(
                EVENT_OBJECT_SHOW,
                EVENT_OBJECT_SHOW,
                null_mut(),
                win_show_hook_proc,
                0,
                0,
                WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS,
            )
        };
        Self { hook }
    }

    pub fn take_hint(&self) -> bool {
        WIN_SHOW_EVENT.swap(false, Ordering::AcqRel)
    }
}

impl Drop for WinShowHook {
    fn drop(&mut self) {
        if !self.hook.is_null() {
            unsafe {
                let _ = UnhookWinEvent(self.hook);
            }
            self.hook = null_mut();
        }
    }
}

pub struct HighResTimer {
    active: bool,
}

impl HighResTimer {
    pub fn new() -> Self {
        Self { active: false }
    }

    pub fn set_active(&mut self, active: bool) {
        if self.active == active {
            return;
        }
        if active {
            if unsafe { timeBeginPeriod(1) } == 0 {
                self.active = true;
            }
        } else {
            unsafe {
                let _ = timeEndPeriod(1);
            }
            self.active = false;
        }
    }
}

impl Drop for HighResTimer {
    fn drop(&mut self) {
        self.set_active(false);
    }
}

pub fn wait_for_events(sock_event: &SocketEvent, capture_event: &WakeEvent, timeout: Duration) {
    if timeout.is_zero() {
        return;
    }
    let mut handles = [null_mut(); 2];
    let mut count = 0usize;
    if sock_event.is_valid() {
        handles[count] = sock_event.raw();
        count += 1;
    }
    if !capture_event.raw().is_null() {
        handles[count] = capture_event.raw();
        count += 1;
    }
    let millis = timeout.as_millis().min(u32::MAX as u128) as DWORD;
    let timeout_ms = millis.max(1);
    unsafe {
        let _ = MsgWaitForMultipleObjectsEx(
            count as DWORD,
            if count > 0 { handles.as_ptr() } else { null() },
            timeout_ms,
            QS_ALLINPUT,
            MWMO_INPUTAVAILABLE,
        );
    }
}
