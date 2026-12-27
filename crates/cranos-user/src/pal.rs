//! Versioned `cranos-abi` Platform Abstraction Layer (`pal.rs`) for Ring-3 ELFs.
//!
//! Splits the Ring-3 execution boundary cleanly into two mutually exclusive modes:
//! - **Surface/Exchange PAL (`DesktopSurfaceExchange`, `INT 0x80`)**: used by ordinary native
//!   Cranpose UI apps (`shell.rs`). Negotiates `cranos_runtime::process::VERSION` and receives
//!   monotonic timestamps per frame; never invokes `INT 0x81` host syscalls.
//! - **Hosted Syscall PAL (`HostedSyscallInt81`, `INT 0x81`)**: used by isolated Ring-3 workers,
//!   drivers, service probes, and sandboxed `CranScript` live-UI hosts. Negotiates
//!   `CRANOS_ABI_PAL_VERSION` and dispatches Rust `std` PAL hooks plus `SYS_UI_IPC` over `INT 0x81`.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicU8, AtomicU16, AtomicU64, Ordering};

use cranos_runtime::cranos_abi::{
    AbiNegotiationError, CRANOS_ABI_PAL_VERSION, PalAbiDescriptor, PalCaps, PalHandshakeRequest,
    PalTransport, negotiate_pal_abi,
};

const PAL_MODE_UNINIT: u8 = 0;
const PAL_MODE_DESKTOP_SURFACE: u8 = 1;
const PAL_MODE_HOSTED_SYSCALL: u8 = 2;

pub static CLOCK: AtomicU64 = AtomicU64::new(1);
static PAL_MODE: AtomicU8 = AtomicU8::new(PAL_MODE_UNINIT);
static NEGOTIATED_PAL_VERSION: AtomicU16 = AtomicU16::new(0);
static RDRAND_CAP: AtomicU8 = AtomicU8::new(0);

#[inline]
fn is_hosted_syscall_mode() -> bool {
    PAL_MODE.load(Ordering::Acquire) == PAL_MODE_HOSTED_SYSCALL
}

mod surface_pal {
    use super::*;

    #[allow(dead_code)]
    pub fn negotiate(process_abi_version: u64) -> Result<PalAbiDescriptor, AbiNegotiationError> {
        let caps = PalCaps::SURFACE_FRAME
            .union(PalCaps::INPUT_EVENTS)
            .union(PalCaps::LIQUID_CONTROLS)
            .union(PalCaps::SHADER_SESSION)
            .union(PalCaps::SERVICE_IPC);
        let req = PalHandshakeRequest::desktop_surface(process_abi_version, caps);
        let desc = negotiate_pal_abi(&req)?;
        NEGOTIATED_PAL_VERSION.store(desc.pal_version, Ordering::Release);
        PAL_MODE.store(PAL_MODE_DESKTOP_SURFACE, Ordering::Release);
        Ok(desc)
    }

    #[allow(dead_code)]
    #[inline]
    pub fn set_clock(now_nanos: u64) {
        CLOCK.store(now_nanos, Ordering::Relaxed);
    }

    #[inline]
    pub fn clock_nanos() -> u64 {
        CLOCK.load(Ordering::Relaxed)
    }
}

mod syscall_pal {
    use super::*;

    #[inline(always)]
    pub unsafe fn raw_int81(nr: u64, a0: u64, a1: u64, a2: u64, a3: u64) -> i64 {
        let ret: i64;
        unsafe {
            core::arch::asm!(
                "int 0x81",
                inlateout("rax") nr => ret,
                in("rdi") a0,
                in("rsi") a1,
                in("rdx") a2,
                in("r10") a3,
                clobber_abi("C"),
            );
        }
        ret
    }

    #[allow(dead_code)]
    pub fn enter(pal_version: u16) -> Result<PalAbiDescriptor, AbiNegotiationError> {
        let caps = PalCaps::SURFACE_FRAME
            .union(PalCaps::INPUT_EVENTS)
            .union(PalCaps::LIQUID_CONTROLS)
            .union(PalCaps::CRANSCRIPT_LIVE_UI)
            .union(PalCaps::SHADER_SESSION)
            .union(PalCaps::SERVICE_IPC);
        let req = PalHandshakeRequest::hosted_syscall(pal_version, caps);
        let desc = negotiate_pal_abi(&req)?;
        NEGOTIATED_PAL_VERSION.store(desc.pal_version, Ordering::Release);
        PAL_MODE.store(PAL_MODE_HOSTED_SYSCALL, Ordering::Release);
        Ok(desc)
    }

    #[allow(dead_code)]
    pub fn ui_ipc(req: &[u8], reply: &mut [u8]) -> i64 {
        if !is_hosted_syscall_mode() {
            return cranos_runtime::worker::EACCES;
        }
        unsafe {
            raw_int81(
                cranos_runtime::worker::SYS_UI_IPC,
                req.as_ptr() as u64,
                req.len() as u64,
                reply.as_mut_ptr() as u64,
                reply.len() as u64,
            )
        }
    }
}

/// Negotiates and locks the versioned `DesktopSurfaceExchange` (`INT 0x80`) PAL for GUI ELFs.
#[allow(dead_code)]
pub fn negotiate_desktop_surface(
    process_abi_version: u64,
) -> Result<PalAbiDescriptor, AbiNegotiationError> {
    surface_pal::negotiate(process_abi_version)
}

/// Updates the monotonic frame timestamp supplied by the desktop surface exchange PAL.
#[allow(dead_code)]
pub fn set_frame_clock(now_nanos: u64) {
    surface_pal::set_clock(now_nanos);
}

/// Negotiates and locks the versioned `HostedSyscallInt81` (`INT 0x81`) PAL for hosted Ring-3 ELFs.
#[allow(dead_code)]
pub fn enter_hosted_syscall_abi(pal_version: u16) -> Result<PalAbiDescriptor, AbiNegotiationError> {
    syscall_pal::enter(pal_version)
}

/// Enables `INT 0x81` hosted worker syscalls for Rust `std` PAL hooks using the current ABI version.
#[allow(dead_code)]
pub fn enable_headless() {
    let _ = enter_hosted_syscall_abi(CRANOS_ABI_PAL_VERSION);
}

/// Returns the currently negotiated PAL transport (defaults to `DesktopSurfaceExchange` before init).
#[allow(dead_code)]
pub fn active_transport() -> PalTransport {
    if is_hosted_syscall_mode() {
        PalTransport::HostedSyscallInt81
    } else {
        PalTransport::DesktopSurfaceExchange
    }
}

/// Returns the negotiated `cranos-abi` PAL version (`0` before initialization).
#[allow(dead_code)]
pub fn negotiated_pal_version() -> u16 {
    NEGOTIATED_PAL_VERSION.load(Ordering::Acquire)
}

/// Dispatches one versioned `SYS_UI_IPC` request frame in hosted syscall PAL mode.
#[allow(dead_code)]
pub fn ui_ipc(req: &[u8], reply: &mut [u8]) -> i64 {
    syscall_pal::ui_ipc(req, reply)
}

#[unsafe(no_mangle)]
pub extern "C" fn cranos_clock_nanos() -> u64 {
    if is_hosted_syscall_mode() {
        unsafe {
            syscall_pal::raw_int81(cranos_runtime::worker::SYS_CLOCK_NANOS, 0, 0, 0, 0) as u64
        }
    } else {
        surface_pal::clock_nanos()
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_write(fd: u32, ptr: *const u8, len: usize) {
    if is_hosted_syscall_mode() && !ptr.is_null() && len > 0 {
        let _ = unsafe {
            syscall_pal::raw_int81(
                cranos_runtime::worker::SYS_WRITE,
                u64::from(fd),
                ptr as u64,
                len as u64,
                0,
            )
        };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_read(fd: u32, ptr: *mut u8, len: usize) -> usize {
    if !is_hosted_syscall_mode() || ptr.is_null() || len == 0 {
        return 0;
    }
    let ret = unsafe {
        syscall_pal::raw_int81(
            cranos_runtime::worker::SYS_READ,
            u64::from(fd),
            ptr as u64,
            len as u64,
            0,
        )
    };
    if ret > 0 { ret as usize } else { 0 }
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_log(ptr: *const u8, len: usize) {
    sys_write(2, ptr, len);
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_panic(ptr: *const u8, len: usize) -> ! {
    sys_write(2, ptr, len);
    if is_hosted_syscall_mode() {
        let _ = unsafe { syscall_pal::raw_int81(cranos_runtime::worker::SYS_EXIT, 101, 0, 0, 0) };
    }
    sys_halt()
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_halt() -> ! {
    if is_hosted_syscall_mode() {
        let _ = unsafe { syscall_pal::raw_int81(cranos_runtime::worker::SYS_EXIT, 0, 0, 0, 0) };
    }
    unsafe { core::arch::asm!("ud2", options(noreturn)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_rand(dst: *mut u32, words: usize) {
    if unsafe { __getrandom_v03_custom(dst.cast(), words * 4) }.is_err() {
        sys_halt()
    }
}

fn try_rdrand_u64() -> Option<u64> {
    for _ in 0..10 {
        let val: u64;
        let ok: u8;
        unsafe {
            core::arch::asm!(
                "rdrand {val}",
                "setc {ok}",
                val = out(reg) val,
                ok = out(reg_byte) ok,
                options(nomem, nostack),
            );
        }
        if ok != 0 {
            return Some(val);
        }
    }
    None
}

#[inline]
fn has_rdrand() -> bool {
    match RDRAND_CAP.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let ok = (core::arch::x86_64::__cpuid(1).ecx & (1 << 30)) != 0;
            RDRAND_CAP.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
            ok
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "Rust" fn __getrandom_v03_custom(
    dst: *mut u8,
    len: usize,
) -> Result<(), getrandom::Error> {
    if !has_rdrand() {
        return Err(getrandom::Error::UNSUPPORTED);
    }
    let slice = unsafe { core::slice::from_raw_parts_mut(dst, len) };
    let (chunks, rem) = slice.as_chunks_mut::<8>();
    for chunk in chunks {
        let Some(word) = try_rdrand_u64() else {
            return Err(getrandom::Error::UNSUPPORTED);
        };
        *chunk = word.to_ne_bytes();
    }
    if !rem.is_empty() {
        let Some(word) = try_rdrand_u64() else {
            return Err(getrandom::Error::UNSUPPORTED);
        };
        rem.copy_from_slice(&word.to_ne_bytes()[..rem.len()]);
    }
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_alloc_aligned(nbytes: usize, align: usize) -> *mut u8 {
    let align = align.max(8).next_power_of_two();
    let Ok(layout) = Layout::from_size_align(nbytes.max(1), align) else {
        return core::ptr::null_mut();
    };
    unsafe { crate::mem::ALLOCATOR.alloc(layout) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_alloc_words(nwords: usize) -> *mut u32 {
    unsafe { sys_alloc_aligned(nwords.saturating_mul(4), 4).cast::<u32>() }
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_getenv(
    recv_buf: *mut u32,
    words: usize,
    varname: *const u8,
    varname_len: usize,
) -> usize {
    if !is_hosted_syscall_mode() || varname.is_null() {
        return usize::MAX;
    }
    let cap = if recv_buf.is_null() {
        0
    } else {
        words.saturating_mul(4)
    };
    let ret = unsafe {
        syscall_pal::raw_int81(
            cranos_runtime::worker::SYS_GETENV,
            varname as u64,
            varname_len as u64,
            recv_buf as u64,
            cap as u64,
        )
    };
    if ret >= 0 { ret as usize } else { usize::MAX }
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_argc() -> usize {
    if !is_hosted_syscall_mode() {
        return 0;
    }
    let ret = unsafe { syscall_pal::raw_int81(cranos_runtime::worker::SYS_ARGC, 0, 0, 0, 0) };
    if ret > 0 { ret as usize } else { 0 }
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_argv(out_words: *mut u32, out_nwords: usize, arg_index: usize) -> usize {
    if !is_hosted_syscall_mode() {
        return 0;
    }
    let cap = if out_words.is_null() {
        0
    } else {
        out_nwords.saturating_mul(4)
    };
    let ret = unsafe {
        syscall_pal::raw_int81(
            cranos_runtime::worker::SYS_ARGV,
            arg_index as u64,
            out_words as u64,
            cap as u64,
            0,
        )
    };
    if ret >= 0 { ret as usize } else { 0 }
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_cycle_count() -> usize {
    unsafe { core::arch::x86_64::_rdtsc() as usize }
}
