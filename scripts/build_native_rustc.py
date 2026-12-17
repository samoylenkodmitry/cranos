#!/usr/bin/env python3
"""Cross-build a native x86_64-unknown-cranos rustc + Cranelift binary speaking INT 0x81 directly.

Patches a pinned rust-lang/rust checkout (0abfedbc7, matching nightly-2026-10-03) with a minimal
`target_os = "cranos"` std PAL (`pal`, `alloc`, `args`, `env`, `fs`, `paths`, `stdio`, `time`,
`random`, `io/error`, `exit`) routed straight through CranOS's `INT 0x81` host syscall ABI, then
compiles either a `std` smoke binary (`--mode smoke`) or a statically linked `cranos-rustc.elf`
(`rustc_driver_impl` without LLVM + `rustc_codegen_cranelift`, `--mode rustc`).
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from textwrap import indent

PINNED_COMMIT = "0abfedbc7cd4e725f126913880c95800394f7c37"
PINNED_TOOLCHAIN = "nightly-2026-10-03"
WORKER_ABI_VERSION = "0x4352_574B_0001_0001"

TARGET_SPEC = {
    "arch": "x86_64",
    "code-model": "large",
    "cpu": "x86-64",
    "crt-objects-fallback": "false",
    "data-layout": "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128",
    "disable-redzone": False,
    "features": "+sse,+sse2,+fxsr",
    "linker": "rust-lld",
    "linker-flavor": "gnu-lld",
    "llvm-target": "x86_64-unknown-none-elf",
    "max-atomic-width": 64,
    "os": "cranos",
    "panic-strategy": "abort",
    "plt-by-default": False,
    "position-independent-executables": False,
    "relocation-model": "static",
    "singlethread": True,
    "stack-probes": {"kind": "inline"},
    "target-pointer-width": 64,
}

LINKER_SCRIPT = """ENTRY(_start)
PHDRS {
    code PT_LOAD FLAGS(5);
    data PT_LOAD FLAGS(6);
}
SECTIONS {
    . = 0x8000200000;
    .text : ALIGN(4096) { KEEP(*(.text.boot)) *(.text .text.* .ltext .ltext.*) } :code
    .rodata : ALIGN(4096) { *(.rodata .rodata.* .lrodata .lrodata.*) } :code
    . = ALIGN(4096) + 4096;
    .data : ALIGN(4096) { *(.data .data.* .ldata .ldata.* .tdata .tdata.* .got .got.*) } :data
    .bss : ALIGN(4096) { *(.bss .bss.* .lbss .lbss.* .tbss .tbss.*) *(COMMON) } :data
    /DISCARD/ : { *(.eh_frame*) *(.note*) *(.comment*) }
}
"""

PAL_CRANOS_MOD = """#![forbid(unsafe_op_in_unsafe_fn)]
pub mod abi;

use crate::io as std_io;

pub unsafe fn init(_argc: isize, _argv: *const *const u8, _sigpipe: u8) {}
pub unsafe fn cleanup() {}

pub fn unsupported<T>() -> std_io::Result<T> {
    Err(unsupported_err())
}

pub fn unsupported_err() -> std_io::Error {
    std_io::Error::UNSUPPORTED_PLATFORM
}

pub fn abort_internal() -> ! {
    abi::exit(134)
}
"""

PAL_CRANOS_ABI = """#![allow(dead_code)]
use core::arch::asm;

pub const SYS_EXIT: u64 = 1;
pub const SYS_WRITE: u64 = 2;
pub const SYS_READ: u64 = 3;
pub const SYS_OPEN: u64 = 4;
pub const SYS_CLOSE: u64 = 5;
pub const SYS_SEEK: u64 = 6;
pub const SYS_STAT: u64 = 7;
pub const SYS_REMOVE: u64 = 8;
pub const SYS_LIST: u64 = 9;
pub const SYS_ARGC: u64 = 10;
pub const SYS_ARGV: u64 = 11;
pub const SYS_GETENV: u64 = 12;
pub const SYS_CLOCK_NANOS: u64 = 13;
pub const SYS_MMAP: u64 = 14;
pub const SYS_MUNMAP: u64 = 15;
pub const SYS_SET_TLS: u64 = 16;
pub const SYS_SPAWN_WAIT: u64 = 17;
pub const SYS_FSTAT: u64 = 19;
pub const SYS_METADATA: u64 = 20;
pub const SYS_MKDIR: u64 = 21;
pub const SYS_RMDIR: u64 = 22;
pub const SYS_RENAME: u64 = 23;
pub const SYS_GETCWD: u64 = 24;
pub const SYS_CHDIR: u64 = 25;
pub const SYS_ENVIRON: u64 = 26;
pub const SYS_RANDOM: u64 = 27;
pub const SYS_READDIR: u64 = 28;

pub const O_RDONLY: u64 = 0;
pub const O_WRONLY: u64 = 1;
pub const O_RDWR: u64 = 2;
pub const O_CREAT: u64 = 0x40;
pub const O_EXCL: u64 = 0x80;
pub const O_TRUNC: u64 = 0x200;
pub const O_APPEND: u64 = 0x400;

pub const SEEK_SET: u64 = 0;
pub const SEEK_CUR: u64 = 1;
pub const SEEK_END: u64 = 2;

pub const STAT_FLAG_DIR: u32 = 1 << 0;
pub const STAT_FLAG_READONLY: u32 = 1 << 1;

pub const EPERM: i64 = -1;
pub const ENOENT: i64 = -2;
pub const EIO: i64 = -5;
pub const EBADF: i64 = -9;
pub const EAGAIN: i64 = -11;
pub const ENOMEM: i64 = -12;
pub const EACCES: i64 = -13;
pub const EFAULT: i64 = -14;
pub const EEXIST: i64 = -17;
pub const ENOTDIR: i64 = -20;
pub const EISDIR: i64 = -21;
pub const EINVAL: i64 = -22;
pub const EMFILE: i64 = -24;
pub const ENOSPC: i64 = -28;
pub const ENAMETOOLONG: i64 = -36;
pub const ENOSYS: i64 = -38;
pub const ENOTEMPTY: i64 = -39;
pub const ELOOP: i64 = -40;

#[inline(always)]
pub unsafe fn syscall4(nr: u64, a0: u64, a1: u64, a2: u64, a3: u64) -> i64 {
    let ret: i64;
    unsafe {
        asm!(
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

pub fn exit(code: i32) -> ! {
    unsafe {
        let _ = syscall4(SYS_EXIT, (code & 0xff) as u64, 0, 0, 0);
        asm!("ud2", options(noreturn));
    }
}

pub fn cvt(ret: i64) -> crate::io::Result<usize> {
    if ret < 0 {
        Err(crate::io::Error::from_raw_os_error((-ret) as i32))
    } else {
        Ok(ret as usize)
    }
}
"""

ALLOC_CRANOS = """//! O(1) segregated slab + direct SYS_MMAP allocator for hosted CranOS Ring-3 tools.
use crate::alloc::Layout;
use crate::ptr;
use crate::sync::atomic::{AtomicBool, Ordering};
use crate::sys::pal::abi;

const PAGE: usize = 4096;
// Size classes: 16B .. 256 KiB (15 power-of-two classes) so rustc avoids VA churn on medium Vecs.
const NUM_CLASSES: usize = 15;
const MAX_SMALL: usize = 256 * 1024;
const MIN_SLAB_BYTES: usize = 64 * 1024;

struct FreeNode {
    next: *mut FreeNode,
}

struct AllocState {
    free_lists: [*mut FreeNode; NUM_CLASSES],
}

static LOCK: AtomicBool = AtomicBool::new(false);
static mut STATE: AllocState = AllocState {
    free_lists: [ptr::null_mut(); NUM_CLASSES],
};

#[inline]
fn class_index(size: usize, align: usize) -> Option<(usize, usize)> {
    let need = size.max(align).max(16);
    if need > MAX_SMALL {
        return None;
    }
    let rounded = need.next_power_of_two();
    let idx = (rounded.trailing_zeros() - 4) as usize;
    Some((idx, rounded))
}

fn lock() {
    while LOCK
        .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        core::hint::spin_loop();
    }
}

fn unlock() {
    LOCK.store(false, Ordering::Release);
}

#[inline]
pub unsafe fn alloc(layout: Layout) -> *mut u8 {
    if layout.size() == 0 {
        return layout.align() as *mut u8;
    }
    if let Some((idx, slot_size)) = class_index(layout.size(), layout.align()) {
        lock();
        let state = unsafe { &mut *(&raw mut STATE) };
        let head = state.free_lists[idx];
        if !head.is_null() {
            state.free_lists[idx] = unsafe { (*head).next };
            unlock();
            return head.cast::<u8>();
        }
        let slab_bytes = slot_size.max(MIN_SLAB_BYTES);
        let slab_pages = slab_bytes / PAGE;
        let va = unsafe { abi::syscall4(abi::SYS_MMAP, slab_pages as u64, 0, 0, 0) };
        if va <= 0 {
            unlock();
            return ptr::null_mut();
        }
        let base = va as *mut u8;
        let count = slab_bytes / slot_size;
        let mut prev: *mut FreeNode = ptr::null_mut();
        for i in (1..count).rev() {
            let node = unsafe { base.add(i * slot_size).cast::<FreeNode>() };
            unsafe { (*node).next = prev };
            prev = node;
        }
        state.free_lists[idx] = prev;
        unlock();
        return base;
    }
    // Large allocation (> 256 KiB): direct page-aligned SYS_MMAP.
    if layout.align() > PAGE {
        // Rare over-aligned large request: over-allocate and cannot easily free; fall back to aligned span.
        return ptr::null_mut();
    }
    let pages = layout.size().div_ceil(PAGE);
    let va = unsafe { abi::syscall4(abi::SYS_MMAP, pages as u64, 0, 0, 0) };
    if va <= 0 { ptr::null_mut() } else { va as *mut u8 }
}

#[inline]
pub unsafe fn alloc_zeroed(layout: Layout) -> *mut u8 {
    let ptr = unsafe { alloc(layout) };
    if !ptr.is_null() && layout.size() <= MAX_SMALL {
        // Large SYS_MMAP pages are already zeroed by the kernel; small reused slab blocks need zeroing.
        unsafe { ptr.write_bytes(0, layout.size()) };
    }
    ptr
}

#[inline]
pub unsafe fn dealloc(ptr: *mut u8, layout: Layout) {
    if layout.size() == 0 || ptr.is_null() {
        return;
    }
    if let Some((idx, _)) = class_index(layout.size(), layout.align()) {
        lock();
        let state = unsafe { &mut *(&raw mut STATE) };
        let node = ptr.cast::<FreeNode>();
        unsafe { (*node).next = state.free_lists[idx] };
        state.free_lists[idx] = node;
        unlock();
        return;
    }
    let pages = layout.size().div_ceil(PAGE);
    let _ = unsafe { abi::syscall4(abi::SYS_MUNMAP, ptr as u64, pages as u64, 0, 0) };
}

#[inline]
pub unsafe fn realloc(ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
    if let Some((old_idx, _)) = class_index(layout.size(), layout.align()) {
        if let Some((new_idx, _)) = class_index(new_size, layout.align()) {
            if old_idx == new_idx {
                return ptr;
            }
        }
    }
    unsafe { super::realloc_fallback(ptr, layout, new_size) }
}
"""

IO_ERROR_CRANOS = """use crate::fmt;
use crate::io::ErrorKind;

pub fn errno() -> i32 {
    0
}

pub fn is_interrupted(_code: i32) -> bool {
    false
}

pub fn decode_error_kind(code: i32) -> ErrorKind {
    match code {
        1 | 13 => ErrorKind::PermissionDenied,
        2 => ErrorKind::NotFound,
        11 => ErrorKind::WouldBlock,
        12 => ErrorKind::OutOfMemory,
        17 => ErrorKind::AlreadyExists,
        20 => ErrorKind::NotADirectory,
        21 => ErrorKind::IsADirectory,
        22 => ErrorKind::InvalidInput,
        28 => ErrorKind::StorageFull,
        36 => ErrorKind::InvalidFilename,
        38 => ErrorKind::Unsupported,
        39 => ErrorKind::DirectoryNotEmpty,
        _ => ErrorKind::Uncategorized,
    }
}

pub fn format_error(code: i32, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(f, "cranos errno {code}")
}
"""

STDIO_CRANOS = """use crate::io::{self, BorrowedCursor};
use crate::sys::pal::abi;

pub struct Stdin;
pub struct Stdout;
pub struct Stderr;

impl Stdin {
    pub const fn new() -> Stdin { Stdin }
}

impl io::Read for Stdin {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let ret = unsafe { abi::syscall4(abi::SYS_READ, 0, buf.as_mut_ptr() as u64, buf.len() as u64, 0) };
        abi::cvt(ret)
    }
    fn read_buf(&mut self, mut buf: BorrowedCursor<'_, u8>) -> io::Result<()> {
        let ret = unsafe {
            abi::syscall4(abi::SYS_READ, 0, buf.as_mut().as_mut_ptr() as u64, buf.capacity() as u64, 0)
        };
        let n = abi::cvt(ret)?;
        unsafe { buf.advance(n) };
        Ok(())
    }
}

impl Stdout {
    pub const fn new() -> Stdout { Stdout }
}

impl io::Write for Stdout {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let ret = unsafe { abi::syscall4(abi::SYS_WRITE, 1, buf.as_ptr() as u64, buf.len() as u64, 0) };
        abi::cvt(ret)
    }
    fn flush(&mut self) -> io::Result<()> { Ok(()) }
}

impl Stderr {
    pub const fn new() -> Stderr { Stderr }
}

impl io::Write for Stderr {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let ret = unsafe { abi::syscall4(abi::SYS_WRITE, 2, buf.as_ptr() as u64, buf.len() as u64, 0) };
        abi::cvt(ret)
    }
    fn flush(&mut self) -> io::Result<()> { Ok(()) }
}

pub const STDIN_BUF_SIZE: usize = crate::sys::io::DEFAULT_BUF_SIZE;
pub fn is_ebadf(err: &io::Error) -> bool { err.raw_os_error() == Some(9) }
pub fn panic_output() -> Option<impl io::Write> { Some(Stderr::new()) }
"""

ARGS_CRANOS = """use crate::ffi::OsString;
pub use super::common::Args;
use crate::sys::pal::abi;

pub fn args() -> Args {
    let argc = unsafe { abi::syscall4(abi::SYS_ARGC, 0, 0, 0, 0) };
    let count = if argc > 0 { argc as usize } else { 0 };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let len = unsafe { abi::syscall4(abi::SYS_ARGV, i as u64, 0, 0, 0) };
        if len < 0 {
            continue;
        }
        let mut buf = vec![0u8; len as usize];
        let got = unsafe { abi::syscall4(abi::SYS_ARGV, i as u64, buf.as_mut_ptr() as u64, buf.len() as u64, 0) };
        if got >= 0 {
            buf.truncate(got as usize);
            out.push(unsafe { OsString::from_encoded_bytes_unchecked(buf) });
        }
    }
    Args::new(out)
}
"""

ENV_CRANOS = """use crate::collections::BTreeMap;
use crate::ffi::{OsStr, OsString};
use crate::io;
use crate::sync::OnceLock;
use crate::sys::pal::abi;
pub use super::common::Env;

// In-process env map initialized once from SYS_ENVIRON so setenv/unsetenv work cleanly.
static ENV_MAP: OnceLock<crate::sync::Mutex<BTreeMap<Vec<u8>, Vec<u8>>>> = OnceLock::new();

fn env_store() -> &'static crate::sync::Mutex<BTreeMap<Vec<u8>, Vec<u8>>> {
    ENV_MAP.get_or_init(|| {
        let mut map = BTreeMap::new();
        let len = unsafe { abi::syscall4(abi::SYS_ENVIRON, 0, 0, 0, 0) };
        if len > 0 {
            let mut buf = vec![0u8; len as usize];
            let got = unsafe { abi::syscall4(abi::SYS_ENVIRON, buf.as_mut_ptr() as u64, buf.len() as u64, 0, 0) };
            if got > 0 {
                for entry in buf[..got as usize].split(|&b| b == 0) {
                    if let Some(pos) = entry.iter().position(|&b| b == b'=') {
                        map.insert(entry[..pos].to_vec(), entry[pos + 1..].to_vec());
                    }
                }
            }
        }
        crate::sync::Mutex::new(map)
    })
}

fn os_to_bytes(s: &OsStr) -> &[u8] {
    s.as_encoded_bytes()
}

fn bytes_to_os(b: Vec<u8>) -> OsString {
    unsafe { OsString::from_encoded_bytes_unchecked(b) }
}

pub fn env() -> Env {
    let guard = env_store().lock().unwrap_or_else(|e| e.into_inner());
    let pairs: Vec<(OsString, OsString)> = guard
        .iter()
        .map(|(k, v)| (bytes_to_os(k.clone()), bytes_to_os(v.clone())))
        .collect();
    Env::new(pairs)
}

pub fn getenv(k: &OsStr) -> Option<OsString> {
    let guard = env_store().lock().unwrap_or_else(|e| e.into_inner());
    guard.get(os_to_bytes(k)).cloned().map(bytes_to_os)
}

pub unsafe fn setenv(k: &OsStr, v: &OsStr) -> io::Result<()> {
    let mut guard = env_store().lock().unwrap_or_else(|e| e.into_inner());
    guard.insert(os_to_bytes(k).to_vec(), os_to_bytes(v).to_vec());
    Ok(())
}

pub unsafe fn unsetenv(k: &OsStr) -> io::Result<()> {
    let mut guard = env_store().lock().unwrap_or_else(|e| e.into_inner());
    guard.remove(os_to_bytes(k));
    Ok(())
}
"""

TIME_CRANOS = """use crate::time::Duration;
use crate::sys::pal::abi;

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
pub struct Instant(Duration);

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
pub struct SystemTime(Duration);

pub const UNIX_EPOCH: SystemTime = SystemTime(Duration::ZERO);

fn now_ns() -> u64 {
    unsafe { abi::syscall4(abi::SYS_CLOCK_NANOS, 0, 0, 0, 0) as u64 }
}

impl Instant {
    pub fn now() -> Instant {
        Self(Duration::from_nanos(now_ns()))
    }
    pub fn checked_sub_instant(&self, other: &Instant) -> Option<Duration> {
        self.0.checked_sub(other.0)
    }
    pub fn checked_add_duration(&self, other: &Duration) -> Option<Instant> {
        Some(Instant(self.0.checked_add(*other)?))
    }
    pub fn checked_sub_duration(&self, other: &Duration) -> Option<Instant> {
        Some(Instant(self.0.checked_sub(*other)?))
    }
}

impl SystemTime {
    pub const MAX: SystemTime = SystemTime(Duration::MAX);
    pub const MIN: SystemTime = SystemTime(Duration::ZERO);

    pub fn now() -> SystemTime {
        // Monotonic offset from epoch for deterministic timestamps in CranOS builds.
        Self(Duration::from_secs(1_700_000_000).saturating_add(Duration::from_nanos(now_ns())))
    }
    pub fn sub_time(&self, other: &SystemTime) -> Result<Duration, Duration> {
        self.0.checked_sub(other.0).ok_or_else(|| other.0 - self.0)
    }
    pub fn checked_add_duration(&self, other: &Duration) -> Option<SystemTime> {
        Some(SystemTime(self.0.checked_add(*other)?))
    }
    pub fn checked_sub_duration(&self, other: &Duration) -> Option<SystemTime> {
        Some(SystemTime(self.0.checked_sub(*other)?))
    }
}
"""

RANDOM_CRANOS = """use crate::sys::pal::abi;

pub fn fill_bytes(bytes: &mut [u8]) {
    let mut off = 0usize;
    while off < bytes.len() {
        let take = (bytes.len() - off).min(65536);
        let ret = unsafe {
            abi::syscall4(abi::SYS_RANDOM, bytes[off..].as_mut_ptr() as u64, take as u64, 0, 0)
        };
        if ret <= 0 {
            panic!("cranos SYS_RANDOM failed (rc={ret})");
        }
        off += ret as usize;
    }
}
"""

PATHS_CRANOS = """use crate::ffi::{OsStr, OsString};
use crate::path::{Path, PathBuf};
use crate::sys::pal::abi;
use crate::{fmt, io};

pub fn home_dir() -> Option<PathBuf> {
    Some(PathBuf::from("/"))
}

pub struct SplitPaths<'a> {
    inner: core::slice::Split<'a, u8, fn(&u8) -> bool>,
}

pub struct SplitPathsRef<'a> {
    inner: core::slice::Split<'a, u8, fn(&u8) -> bool>,
}

fn is_colon(b: &u8) -> bool {
    *b == b':'
}

pub fn split_paths(unparsed: &OsStr) -> SplitPaths<'_> {
    SplitPaths { inner: unparsed.as_encoded_bytes().split(is_colon as fn(&u8) -> bool) }
}

pub fn split_paths_ref(unparsed: &OsStr) -> Option<SplitPathsRef<'_>> {
    Some(SplitPathsRef { inner: unparsed.as_encoded_bytes().split(is_colon as fn(&u8) -> bool) })
}

impl<'a> Iterator for SplitPaths<'a> {
    type Item = PathBuf;
    fn next(&mut self) -> Option<PathBuf> {
        let part = self.inner.next()?;
        Some(PathBuf::from(unsafe { OsString::from_encoded_bytes_unchecked(part.to_vec()) }))
    }
}

impl<'a> Iterator for SplitPathsRef<'a> {
    type Item = &'a Path;
    fn next(&mut self) -> Option<&'a Path> {
        let part = self.inner.next()?;
        Some(Path::new(unsafe { OsStr::from_encoded_bytes_unchecked(part) }))
    }
}

#[derive(Debug)]
pub struct JoinPathsError;

impl fmt::Display for JoinPathsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("path segment contains ':'")
    }
}

impl crate::error::Error for JoinPathsError {}

pub fn join_paths<I, T>(paths: I) -> Result<OsString, JoinPathsError>
where
    I: Iterator<Item = T>,
    T: AsRef<OsStr>,
{
    let mut out = Vec::new();
    for (i, p) in paths.enumerate() {
        let bytes = p.as_ref().as_encoded_bytes();
        if bytes.contains(&b':') {
            return Err(JoinPathsError);
        }
        if i > 0 {
            out.push(b':');
        }
        out.extend_from_slice(bytes);
    }
    Ok(unsafe { OsString::from_encoded_bytes_unchecked(out) })
}

pub fn getcwd() -> io::Result<PathBuf> {
    let len = abi::cvt(unsafe { abi::syscall4(abi::SYS_GETCWD, 0, 0, 0, 0) })?;
    let mut buf = vec![0u8; len];
    let got = abi::cvt(unsafe {
        abi::syscall4(abi::SYS_GETCWD, buf.as_mut_ptr() as u64, buf.len() as u64, 0, 0)
    })?;
    buf.truncate(got);
    Ok(PathBuf::from(unsafe { OsString::from_encoded_bytes_unchecked(buf) }))
}

pub fn chdir(p: &Path) -> io::Result<()> {
    let b = p.as_os_str().as_encoded_bytes();
    abi::cvt(unsafe { abi::syscall4(abi::SYS_CHDIR, b.as_ptr() as u64, b.len() as u64, 0, 0) })?;
    Ok(())
}

pub fn current_exe() -> io::Result<PathBuf> {
    let len = unsafe { abi::syscall4(abi::SYS_ARGV, 0, 0, 0, 0) };
    if len > 0 {
        let mut buf = vec![0u8; len as usize];
        let got = unsafe {
            abi::syscall4(abi::SYS_ARGV, 0, buf.as_mut_ptr() as u64, buf.len() as u64, 0)
        };
        if got > 0 {
            buf.truncate(got as usize);
            if !buf.starts_with(b"/") {
                buf.insert(0, b'/');
            }
            return Ok(PathBuf::from(unsafe { OsString::from_encoded_bytes_unchecked(buf) }));
        }
    }
    Ok(PathBuf::from("/bin/rustc"))
}

pub fn temp_dir() -> PathBuf {
    let p = b"/tmp";
    let _ = unsafe { abi::syscall4(abi::SYS_MKDIR, p.as_ptr() as u64, p.len() as u64, 0, 0) };
    PathBuf::from("/tmp")
}
"""

FS_CRANOS = """use crate::ffi::OsString;
use crate::fmt;
use crate::fs::TryLockError;
use crate::io::{self, BorrowedCursor, IoSlice, IoSliceMut, SeekFrom};
use crate::path::{Path, PathBuf};
pub use crate::sys::fs::common::{Dir, ExtraHomeDirs, ExtraMediaDirs, copy, exists, remove_dir_all};
use crate::sys::pal::abi;
use crate::sys::time::{SystemTime, UNIX_EPOCH};

pub struct File {
    fd: u64,
}

impl Drop for File {
    fn drop(&mut self) {
        let _ = unsafe { abi::syscall4(abi::SYS_CLOSE, self.fd, 0, 0, 0) };
    }
}

#[derive(Clone, Debug)]
pub struct FileAttr {
    size: u64,
    flags: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct FileType {
    is_dir: bool,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct FilePermissions {
    readonly: bool,
}

#[derive(Copy, Clone, Debug, Default)]
pub struct FileTimes {}

#[derive(Clone, Debug)]
pub struct OpenOptions {
    read: bool,
    write: bool,
    append: bool,
    truncate: bool,
    create: bool,
    create_new: bool,
}

#[derive(Debug)]
pub struct DirBuilder {}

#[derive(Debug)]
pub struct ReadDir {
    root: PathBuf,
    entries: crate::vec::IntoIter<(String, bool)>,
}

pub struct DirEntry {
    root: PathBuf,
    name: String,
    is_dir: bool,
}

impl FileAttr {
    fn from_raw(raw: [u8; 16]) -> Self {
        let size = u64::from_le_bytes(raw[0..8].try_into().unwrap());
        let flags = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        Self { size, flags }
    }
    pub fn size(&self) -> u64 { self.size }
    pub fn perm(&self) -> FilePermissions {
        FilePermissions { readonly: (self.flags & abi::STAT_FLAG_READONLY) != 0 }
    }
    pub fn file_type(&self) -> FileType {
        FileType { is_dir: (self.flags & abi::STAT_FLAG_DIR) != 0 }
    }
    pub fn modified(&self) -> io::Result<SystemTime> { Ok(UNIX_EPOCH) }
    pub fn accessed(&self) -> io::Result<SystemTime> { Ok(UNIX_EPOCH) }
    pub fn created(&self) -> io::Result<SystemTime> { Ok(UNIX_EPOCH) }
}

impl FilePermissions {
    pub fn readonly(&self) -> bool { self.readonly }
    pub fn set_readonly(&mut self, readonly: bool) { self.readonly = readonly; }
}

impl FileTimes {
    pub fn set_accessed(&mut self, _t: SystemTime) {}
    pub fn set_modified(&mut self, _t: SystemTime) {}
}

impl FileType {
    pub fn is_dir(&self) -> bool { self.is_dir }
    pub fn is_file(&self) -> bool { !self.is_dir }
    pub fn is_symlink(&self) -> bool { false }
}

impl Iterator for ReadDir {
    type Item = io::Result<DirEntry>;
    fn next(&mut self) -> Option<io::Result<DirEntry>> {
        let (name, is_dir) = self.entries.next()?;
        Some(Ok(DirEntry { root: self.root.clone(), name, is_dir }))
    }
}

impl DirEntry {
    pub fn path(&self) -> PathBuf { self.root.join(&self.name) }
    pub fn file_name(&self) -> OsString { OsString::from(&self.name) }
    pub fn metadata(&self) -> io::Result<FileAttr> { stat(&self.path()) }
    pub fn file_type(&self) -> io::Result<FileType> { Ok(FileType { is_dir: self.is_dir }) }
}

impl OpenOptions {
    pub fn new() -> OpenOptions {
        OpenOptions { read: false, write: false, append: false, truncate: false, create: false, create_new: false }
    }
    pub fn read(&mut self, read: bool) { self.read = read; }
    pub fn write(&mut self, write: bool) { self.write = write; }
    pub fn append(&mut self, append: bool) { self.append = append; }
    pub fn truncate(&mut self, truncate: bool) { self.truncate = truncate; }
    pub fn create(&mut self, create: bool) { self.create = create; }
    pub fn create_new(&mut self, create_new: bool) { self.create_new = create_new; }
}

impl File {
    pub fn open(path: &Path, opts: &OpenOptions) -> io::Result<File> {
        let write = opts.write || opts.append;
        let acc = match (opts.read, write) {
            (true, true) => abi::O_RDWR,
            (false, true) => abi::O_WRONLY,
            (true, false) | (false, false) => abi::O_RDONLY,
        };
        let mut flags = acc;
        if opts.create || opts.create_new { flags |= abi::O_CREAT; }
        if opts.create_new { flags |= abi::O_EXCL; }
        if opts.truncate { flags |= abi::O_TRUNC; }
        if opts.append { flags |= abi::O_APPEND; }
        let b = path.as_os_str().as_encoded_bytes();
        let fd = abi::cvt(unsafe { abi::syscall4(abi::SYS_OPEN, b.as_ptr() as u64, b.len() as u64, flags, 0) })? as u64;
        Ok(File { fd })
    }

    pub fn file_attr(&self) -> io::Result<FileAttr> {
        let mut raw = [0u8; 16];
        abi::cvt(unsafe { abi::syscall4(abi::SYS_FSTAT, self.fd, raw.as_mut_ptr() as u64, 0, 0) })?;
        Ok(FileAttr::from_raw(raw))
    }

    pub fn fsync(&self) -> io::Result<()> { Ok(()) }
    pub fn datasync(&self) -> io::Result<()> { Ok(()) }
    pub fn lock(&self) -> io::Result<()> { Ok(()) }
    pub fn lock_shared(&self) -> io::Result<()> { Ok(()) }
    pub fn try_lock(&self) -> Result<(), TryLockError> { Ok(()) }
    pub fn try_lock_shared(&self) -> Result<(), TryLockError> { Ok(()) }
    pub fn unlock(&self) -> io::Result<()> { Ok(()) }
    pub fn truncate(&self, _size: u64) -> io::Result<()> { Ok(()) }

    pub fn read(&self, buf: &mut [u8]) -> io::Result<usize> {
        abi::cvt(unsafe { abi::syscall4(abi::SYS_READ, self.fd, buf.as_mut_ptr() as u64, buf.len() as u64, 0) })
    }
    pub fn read_vectored(&self, bufs: &mut [IoSliceMut<'_>]) -> io::Result<usize> {
        crate::io::default_read_vectored(|b| self.read(b), bufs)
    }
    pub fn is_read_vectored(&self) -> bool { false }
    pub fn read_buf(&self, cursor: BorrowedCursor<'_, u8>) -> io::Result<()> {
        crate::io::default_read_buf(|b| self.read(b), cursor)
    }

    pub fn write(&self, buf: &[u8]) -> io::Result<usize> {
        abi::cvt(unsafe { abi::syscall4(abi::SYS_WRITE, self.fd, buf.as_ptr() as u64, buf.len() as u64, 0) })
    }
    pub fn write_vectored(&self, bufs: &[IoSlice<'_>]) -> io::Result<usize> {
        crate::io::default_write_vectored(|b| self.write(b), bufs)
    }
    pub fn is_write_vectored(&self) -> bool { false }
    pub fn flush(&self) -> io::Result<()> { Ok(()) }

    pub fn seek(&self, pos: SeekFrom) -> io::Result<u64> {
        let (off, whence) = match pos {
            SeekFrom::Start(n) => (n as i64, abi::SEEK_SET),
            SeekFrom::Current(n) => (n, abi::SEEK_CUR),
            SeekFrom::End(n) => (n, abi::SEEK_END),
        };
        Ok(abi::cvt(unsafe { abi::syscall4(abi::SYS_SEEK, self.fd, off as u64, whence, 0) })? as u64)
    }
    pub fn size(&self) -> Option<io::Result<u64>> { Some(self.file_attr().map(|a| a.size())) }
    pub fn tell(&self) -> io::Result<u64> { self.seek(SeekFrom::Current(0)) }
    pub fn duplicate(&self) -> io::Result<File> { crate::sys::pal::unsupported() }
    pub fn set_permissions(&self, _perm: FilePermissions) -> io::Result<()> { Ok(()) }
    pub fn set_times(&self, _times: FileTimes) -> io::Result<()> { Ok(()) }
}

impl fmt::Debug for File {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("File").field("fd", &self.fd).finish()
    }
}

impl DirBuilder {
    pub fn new() -> DirBuilder { DirBuilder {} }
    pub fn mkdir(&self, p: &Path) -> io::Result<()> {
        let b = p.as_os_str().as_encoded_bytes();
        abi::cvt(unsafe { abi::syscall4(abi::SYS_MKDIR, b.as_ptr() as u64, b.len() as u64, 0, 0) })?;
        Ok(())
    }
}

pub fn readdir(p: &Path) -> io::Result<ReadDir> {
    let b = p.as_os_str().as_encoded_bytes();
    let len = abi::cvt(unsafe { abi::syscall4(abi::SYS_READDIR, b.as_ptr() as u64, b.len() as u64, 0, 0) })?;
    let mut buf = vec![0u8; len];
    let got = if len > 0 {
        abi::cvt(unsafe {
            abi::syscall4(abi::SYS_READDIR, b.as_ptr() as u64, b.len() as u64, buf.as_mut_ptr() as u64, buf.len() as u64)
        })?
    } else { 0 };
    let mut out = Vec::new();
    for entry in buf[..got].split(|&c| c == 0) {
        if entry.len() >= 2 {
            let is_dir = entry[0] == b'D';
            if let Ok(name) = core::str::from_utf8(&entry[1..]) {
                out.push((String::from(name), is_dir));
            }
        }
    }
    Ok(ReadDir { root: p.to_path_buf(), entries: out.into_iter() })
}

pub fn unlink(p: &Path) -> io::Result<()> {
    let b = p.as_os_str().as_encoded_bytes();
    abi::cvt(unsafe { abi::syscall4(abi::SYS_REMOVE, b.as_ptr() as u64, b.len() as u64, 0, 0) })?;
    Ok(())
}

pub fn rename(old: &Path, new: &Path) -> io::Result<()> {
    let o = old.as_os_str().as_encoded_bytes();
    let n = new.as_os_str().as_encoded_bytes();
    abi::cvt(unsafe {
        abi::syscall4(abi::SYS_RENAME, o.as_ptr() as u64, o.len() as u64, n.as_ptr() as u64, n.len() as u64)
    })?;
    Ok(())
}

pub fn set_perm(_p: &Path, _perm: FilePermissions) -> io::Result<()> { Ok(()) }
pub fn set_perm_nofollow(_p: &Path, _perm: FilePermissions) -> io::Result<()> { Ok(()) }
pub fn set_times(_p: &Path, _times: FileTimes) -> io::Result<()> { Ok(()) }
pub fn set_times_nofollow(_p: &Path, _times: FileTimes) -> io::Result<()> { Ok(()) }

pub fn rmdir(p: &Path) -> io::Result<()> {
    let b = p.as_os_str().as_encoded_bytes();
    abi::cvt(unsafe { abi::syscall4(abi::SYS_RMDIR, b.as_ptr() as u64, b.len() as u64, 0, 0) })?;
    Ok(())
}

pub fn readlink(_p: &Path) -> io::Result<PathBuf> {
    Err(io::Error::from_raw_os_error(22))
}
pub fn symlink(_original: &Path, _link: &Path) -> io::Result<()> { crate::sys::pal::unsupported() }
pub fn link(_src: &Path, _dst: &Path) -> io::Result<()> { crate::sys::pal::unsupported() }

pub fn stat(p: &Path) -> io::Result<FileAttr> {
    let b = p.as_os_str().as_encoded_bytes();
    let mut raw = [0u8; 16];
    abi::cvt(unsafe { abi::syscall4(abi::SYS_METADATA, b.as_ptr() as u64, b.len() as u64, raw.as_mut_ptr() as u64, 0) })?;
    Ok(FileAttr::from_raw(raw))
}

pub fn lstat(p: &Path) -> io::Result<FileAttr> { stat(p) }

pub fn canonicalize(p: &Path) -> io::Result<PathBuf> {
    let _ = stat(p)?;
    let full = if p.is_absolute() {
        p.to_path_buf()
    } else {
        crate::sys::paths::getcwd()?.join(p)
    };
    let mut out = PathBuf::from("/");
    for comp in full.components() {
        match comp {
            crate::path::Component::RootDir | crate::path::Component::CurDir => {}
            crate::path::Component::ParentDir => {
                out.pop();
            }
            crate::path::Component::Normal(seg) => out.push(seg),
            crate::path::Component::Prefix(_) => {}
        }
    }
    Ok(out)
}
"""


def _git_output(rust_dir: Path, *git_args: str) -> bytes:
    proc = subprocess.run(
        ["git", *git_args],
        cwd=rust_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git {' '.join(git_args)} failed in {rust_dir}: {err}")
    return proc.stdout


def _git_show_head(rust_dir: Path, rel: str) -> str:
    return _git_output(rust_dir, "show", f"HEAD:{rel}").decode("utf-8")


def _parse_porcelain_z(raw: bytes) -> list[str]:
    paths: list[str] = []
    entries = raw.split(b"\0")
    i = 0
    while i < len(entries):
        entry = entries[i]
        i += 1
        if not entry:
            continue
        if len(entry) < 4 or entry[2:3] != b" ":
            raise RuntimeError(f"unexpected git status entry: {entry!r}")
        xy = entry[:2].decode("ascii", errors="replace")
        path = entry[3:].decode("utf-8", errors="surrogateescape")
        paths.append(path)
        if "R" in xy or "C" in xy:
            if i < len(entries) and entries[i]:
                paths.append(entries[i].decode("utf-8", errors="surrogateescape"))
                i += 1
    return paths


def _replace_once_str(rel: str, text: str, old: str, new: str) -> str:
    if old not in text:
        raise RuntimeError(f"Expected pattern not found in HEAD:{rel}:\n{old}")
    return text.replace(old, new, 1)


def write_if_changed(path: Path, text: str):
    if path.exists() and path.read_text() == text:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def plan_patches(rust_dir: Path) -> dict[str, str]:
    """Compute the exact post-patch file contents from HEAD without writing to disk."""
    planned: dict[str, str] = {
        "library/std/src/sys/pal/cranos/mod.rs": PAL_CRANOS_MOD,
        "library/std/src/sys/pal/cranos/abi.rs": PAL_CRANOS_ABI,
        "library/std/src/sys/alloc/cranos.rs": ALLOC_CRANOS,
        "library/std/src/sys/io/error/cranos.rs": IO_ERROR_CRANOS,
        "library/std/src/sys/stdio/cranos.rs": STDIO_CRANOS,
        "library/std/src/sys/args/cranos.rs": ARGS_CRANOS,
        "library/std/src/sys/env/cranos.rs": ENV_CRANOS,
        "library/std/src/sys/time/cranos.rs": TIME_CRANOS,
        "library/std/src/sys/random/cranos.rs": RANDOM_CRANOS,
        "library/std/src/sys/paths/cranos.rs": PATHS_CRANOS,
        "library/std/src/sys/fs/cranos.rs": FS_CRANOS,
    }

    def patch_tracked(rel: str, transform):
        orig = _git_show_head(rust_dir, rel)
        planned[rel] = transform(orig)

    def sub(rel: str, *pairs: tuple[str, str]):
        def apply(text: str) -> str:
            for old, new in pairs:
                text = _replace_once_str(rel, text, old, new)
            return text
        patch_tracked(rel, apply)

    # Wire target_os = "cranos" into std::sys dispatchers.
    sub(
        "library/std/src/sys/pal/mod.rs",
        (
            '    target_os = "uefi" => {',
            '    target_os = "cranos" => {\n        mod cranos;\n        pub use self::cranos::*;\n    }\n    target_os = "uefi" => {',
        ),
    )
    sub(
        "library/std/src/sys/alloc/mod.rs",
        (
            '    target_os = "zkvm" => {',
            '    target_os = "cranos" => {\n        mod cranos;\n        use cranos as imp;\n    }\n    target_os = "zkvm" => {',
        ),
    )
    sub(
        "library/std/src/sys/io/error/mod.rs",
        (
            '    target_os = "xous" => {',
            '    target_os = "cranos" => {\n        mod cranos;\n        pub use cranos::*;\n    }\n    target_os = "xous" => {',
        ),
    )
    sub(
        "library/std/src/sys/stdio/mod.rs",
        (
            '    target_os = "zkvm" => {',
            '    target_os = "cranos" => {\n        mod cranos;\n        pub use cranos::*;\n    }\n    target_os = "zkvm" => {',
        ),
    )
    sub(
        "library/std/src/sys/args/mod.rs",
        (
            '    target_os = "xous",',
            '    target_os = "cranos",\n    target_os = "xous",',
        ),
        (
            '    target_os = "uefi" => {',
            '    target_os = "cranos" => {\n        mod cranos;\n        pub use cranos::*;\n    }\n    target_os = "uefi" => {',
        ),
    )
    sub(
        "library/std/src/sys/env/mod.rs",
        (
            '    target_os = "xous",',
            '    target_os = "cranos",\n    target_os = "xous",',
        ),
        (
            '    target_os = "uefi" => {',
            '    target_os = "cranos" => {\n        mod cranos;\n        pub use cranos::*;\n    }\n    target_os = "uefi" => {',
        ),
    )
    sub(
        "library/std/src/sys/time/mod.rs",
        (
            '    target_os = "xous" => {',
            '    target_os = "cranos" => {\n        mod cranos;\n        use cranos as imp;\n    }\n    target_os = "xous" => {',
        ),
    )
    sub(
        "library/std/src/sys/random/mod.rs",
        (
            '    target_os = "zkvm" => {',
            '    target_os = "cranos" => {\n        mod cranos;\n        pub use cranos::fill_bytes;\n    }\n    target_os = "zkvm" => {',
        ),
    )
    sub(
        "library/std/src/sys/paths/mod.rs",
        (
            '    target_os = "uefi" => {',
            '    target_os = "cranos" => {\n        mod cranos;\n        #[expect(dead_code)]\n        mod unsupported;\n        use cranos as imp;\n    }\n    target_os = "uefi" => {',
        ),
    )
    sub(
        "library/std/src/sys/fs/mod.rs",
        (
            '    target_os = "uefi" => {',
            '    target_os = "cranos" => {\n        mod cranos;\n        use cranos as imp;\n    }\n    target_os = "uefi" => {',
        ),
    )
    patch_tracked(
        "library/std/src/sys/thread_local/mod.rs",
        lambda t: t.replace(
            'target_os = "zkvm",',
            'target_os = "cranos",\n        target_os = "zkvm",',
        ),
    )
    sub(
        "library/std/src/sys/exit.rs",
        (
            '        target_os = "motor" => moto_rt::process::exit(code),',
            '        target_os = "cranos" => crate::sys::pal::abi::exit(code),\n        target_os = "motor" => moto_rt::process::exit(code),',
        ),
    )
    # Keep the standard library's Command builder and unsupported asynchronous
    # Process implementation. Only the synchronous output operation maps to
    # SYS_SPAWN_WAIT. Other targets keep their original implementation.
    root = Path(__file__).resolve().parent.parent
    process = "library/std/src/sys/process"
    sub(
        f"{process}/mod.rs",
        (
            '    target_os = "motor" => {',
            '    target_os = "cranos" => {\n        mod cranos;\n        use cranos as imp;\n    }\n'
            '    target_os = "motor" => {',
        ),
    )
    template = f"{process}/unsupported.rs"
    proc = _git_show_head(rust_dir, template)
    proc = _replace_once_str(
        template, proc,
        'pub fn getpid() -> u32 {\n    panic!("no pids on this platform")\n}',
        'pub fn getpid() -> u32 { 1 }',
    )
    proc = _replace_once_str(
        template, proc,
        "pub fn output(_cmd: &mut Command) -> io::Result<(ExitStatus, Vec<u8>, Vec<u8>)> {\n"
        "    unsupported()\n}",
        (root / "tools/native-rustc/command_output.rs").read_text().rstrip(),
    )
    start = proc.index("#[derive(PartialEq, Eq, Clone, Copy, Debug, Default)]\npub struct ExitStatus();")
    end = proc.index("#[derive(PartialEq, Eq, Clone, Copy, Debug)]\npub struct ExitCode(", start)
    planned[f"{process}/cranos.rs"] = proc[:start] + proc[end:]
    planned[f"{process}/spawn_client.rs"] = (
        root / "crates/cranos-runtime/src/spawn_client.rs"
    ).read_text()
    sub(
        "library/std/src/sys/thread/unsupported.rs",
        (
            'pub fn sleep(_dur: Duration) {\n    panic!("can\'t sleep");\n}',
            'pub fn sleep(_dur: Duration) {\n    #[cfg(not(target_os = "cranos"))]\n    panic!("can\'t sleep");\n}',
        ),
    )
    sub(
        "library/std/src/sys/env_consts.rs",
        (
            '#[cfg(target_os = "zkvm")]',
            '#[cfg(target_os = "cranos")]\npub mod os {\n    pub const FAMILY: &str = "";\n    pub const OS: &str = "cranos";\n    pub const DLL_PREFIX: &str = "lib";\n    pub const DLL_SUFFIX: &str = ".so";\n    pub const DLL_EXTENSION: &str = "so";\n    pub const EXE_SUFFIX: &str = ".elf";\n    pub const EXE_EXTENSION: &str = "elf";\n}\n\n#[cfg(target_os = "zkvm")]',
        ),
    )
    sub(
        "library/std/build.rs",
        (
            '    if target_os == "linux"',
            '    if target_os == "cranos"\n        || target_os == "linux"',
        ),
    )

    # Guard compiler crates for static cranos host build (no ctrlc, no memmap2, no dlopen).
    sub(
        "compiler/rustc_data_structures/Cargo.toml",
        (
            '[target.\'cfg(not(target_arch = "wasm32"))\'.dependencies]',
            '[target.\'cfg(not(any(target_arch = "wasm32", target_os = "cranos")))\'.dependencies]',
        ),
    )
    patch_tracked(
        "compiler/rustc_data_structures/src/memmap.rs",
        lambda t: t.replace(
            'any(miri, target_arch = "wasm32")',
            'any(miri, target_arch = "wasm32", target_os = "cranos")',
        ),
    )
    sub(
        "compiler/rustc_driver_impl/Cargo.toml",
        (
            '[target.\'cfg(not(target_family = "wasm"))\'.dependencies]',
            '[target.\'cfg(target_os = "cranos")\'.dependencies]\n'
            'rustc_codegen_cranelift = { path = "../rustc_codegen_cranelift", default-features = false, features = ["inline_asm_sym"] }\n\n'
            '[target.\'cfg(not(any(target_family = "wasm", target_os = "cranos")))\'.dependencies]',
        ),
    )
    # Early queries (-vV and -Cpasses=list) run before Callbacks::config.
    # A worker with only the compiler grant has neither a target JSON file
    # nor a codegen library. Both paths must use the same linked factory.
    driver = "compiler/rustc_driver_impl/src/lib.rs"

    def patch_driver(text: str) -> str:
        text = text.replace(
            '#[cfg(not(target_family = "wasm"))]',
            '#[cfg(not(any(target_family = "wasm", target_os = "cranos")))]',
        ).replace(
            '#[cfg(all(not(miri), not(target_family = "wasm")))]',
            '#[cfg(all(not(miri), not(target_family = "wasm"), not(target_os = "cranos")))]',
        )
        text = _replace_once_str(driver, text, "OutputType, Sysroot,", "OutputType,")
        text = _replace_once_str(driver, text, "nightly_options, parse_target_triple,", "nightly_options,")
        text = _replace_once_str(
            driver, text, "use rustc_interface::util::{self, get_codegen_backend};",
            """use rustc_interface::util;
#[cfg(not(target_os = "cranos"))]
use rustc_interface::util::get_codegen_backend;
#[cfg(not(target_os = "cranos"))]
use rustc_session::config::{Sysroot, parse_target_triple};
#[cfg(target_os = "cranos")]
pub fn cranos_codegen_backend(name: Option<&str>) -> Result<Box<dyn CodegenBackend>, String> {
    if let Some(name) = name && name != "cranelift" {
        return Err(format!("unsupported codegen backend: {name}"));
    }
    Ok(rustc_codegen_cranelift::__rustc_codegen_backend())
}""",
        )
        start = text.index("    let unstable_options =", text.index("fn get_backend_from_raw_matches("))
        end = text.index("\n}", start)
        static = """    #[cfg(target_os = "cranos")]
    {
        cranos_codegen_backend(backend_name).unwrap_or_else(|msg| early_dcx.early_fatal(msg))
    }
    #[cfg(not(target_os = "cranos"))]
    {
"""
        return text[:start] + static + indent(text[start:end], "    ") + "\n    }" + text[end:]

    patch_tracked(driver, patch_driver)
    sub(
        "compiler/rustc_interface/src/util.rs",
        (
            '    // The "thread pool" is a single spawned thread in the non-parallel',
            '    #[cfg(target_os = "cranos")]\n'
            '    #[allow(unreachable_code)]\n'
            '    {\n'
            '        let _ = thread_stack_size;\n'
            '        return rustc_span::create_session_globals_then(\n'
            '            edition,\n'
            '            extra_symbols,\n'
            '            Some(sm_inputs),\n'
            '            || f(CurrentGcx::new()),\n'
            '        );\n'
            '    }\n'
            '    #[allow(unreachable_code)]\n'
            '    // The "thread pool" is a single spawned thread in the non-parallel',
        ),
    )
    sub(
        "compiler/rustc_session/src/filesearch.rs",
        (
            "                if !prefixes.iter().any(|prefix| filename.starts_with(prefix)) {\n"
            "                    return None;\n"
            "                }",
            "                if !prefixes.iter().any(|prefix| filename.starts_with(prefix))\n"
            '                    && !(cfg!(target_os = "cranos") && filename.ends_with(".elf"))\n'
            "                {\n"
            "                    return None;\n"
            "                }",
        ),
        (
            '#[cfg(target_os = "wasi")]\npub unsafe fn dll_path(_function: *mut std::ffi::c_void) -> Result<PathBuf, String> {\n    Err("dll_path is not supported on WASI".to_string())\n}',
            '#[cfg(target_os = "cranos")]\npub unsafe fn dll_path(_function: *mut std::ffi::c_void) -> Result<PathBuf, String> {\n    Ok(PathBuf::from("/lib/librustc_driver.so"))\n}\n\n#[cfg(target_os = "wasi")]\npub unsafe fn dll_path(_function: *mut std::ffi::c_void) -> Result<PathBuf, String> {\n    Err("dll_path is not supported on WASI".to_string())\n}',
        ),
    )
    patch_tracked(
        "compiler/rustc_data_structures/src/marker.rs",
        lambda t: t.replace(
            '    target_os = "wasi",',
            '    target_os = "cranos",\n    target_os = "wasi",',
        ),
    )
    planned["compiler/rustc_expand/src/cranos_proc_macro.rs"] = (
        root / "tools/native-rustc/cranos_proc_macro.rs"
    ).read_text()
    sub(
        "compiler/rustc_expand/src/lib.rs",
        (
            "pub mod proc_macro;",
            '#[cfg(target_os = "cranos")]\npub mod cranos_proc_macro;\npub mod proc_macro;',
        ),
    )
    patch_tracked(
        "compiler/rustc_metadata/Cargo.toml",
        lambda t: _replace_once_str(
            "compiler/rustc_metadata/Cargo.toml", t, 'libloading = "0.9.0"', ""
        )
        + '\n[target.\'cfg(not(target_os = "cranos"))\'.dependencies]\nlibloading = "0.9.0"\n',
    )
    patch_tracked(
        "compiler/rustc_metadata/src/host_dylib.rs",
        lambda hd_orig: (
            '#[cfg(target_os = "cranos")]\n'
            'mod imp {\n'
            '    use std::path::Path;\n'
            '    use rustc_proc_macro::bridge::client::Client as ProcMacroClient;\n'
            '    use rustc_session::StableCrateId;\n'
            '    use crate::locator::CrateError;\n\n'
            '    pub enum DylibError {\n'
            '        DlOpen(String, String),\n'
            '        DlSym(String, String),\n'
            '    }\n\n'
            '    impl From<DylibError> for CrateError {\n'
            '        fn from(err: DylibError) -> CrateError {\n'
            '            match err {\n'
            '                DylibError::DlOpen(path, err) => CrateError::DlOpen(path, err),\n'
            '                DylibError::DlSym(path, err) => CrateError::DlSym(path, err),\n'
            '            }\n'
            '        }\n'
            '    }\n\n'
            '    pub unsafe fn load_symbol_from_dylib<T: Copy>(\n'
            '        path: &Path,\n'
            '        _sym_name: &str,\n'
            '    ) -> Result<T, DylibError> {\n'
            '        Err(DylibError::DlOpen(\n'
            '            path.display().to_string(),\n'
            '            String::from("dynamic dylib loading unsupported on CranOS"),\n'
            '        ))\n'
            '    }\n\n'
            '    pub(crate) fn dlsym_proc_macros(\n'
            '        path: &Path,\n'
            '        _stable_crate_id: StableCrateId,\n'
            '    ) -> Result<&\'static [ProcMacroClient], DylibError> {\n'
            '        if path.is_file() {\n'
            '            Ok(&[])\n'
            '        } else {\n'
            '            Err(DylibError::DlOpen(\n'
            '                path.display().to_string(),\n'
            '                String::from("missing CranOS proc-macro worker binary"),\n'
            '            ))\n'
            '        }\n'
            '    }\n'
            '}\n'
            '#[cfg(not(target_os = "cranos"))]\n'
            'mod imp {\n' + hd_orig + '\n}\n'
            'pub use imp::{DylibError, load_symbol_from_dylib};\n'
            'pub(crate) use imp::dlsym_proc_macros;\n'
        ),
    )
    sub(
        "compiler/rustc_metadata/src/locator.rs",
        (
            "        let mut should_check_staticlibs = true;\n"
            "        for (prefix, suffix, kind) in [\n"
            "            (rlib_prefix.as_str(), rlib_suffix, CrateFlavor::Rlib),\n"
            "            (rmeta_prefix.as_str(), rmeta_suffix, CrateFlavor::Rmeta),\n"
            "            (dylib_prefix, dylib_suffix, CrateFlavor::Dylib),\n"
            "            (interface_prefix, interface_suffix, CrateFlavor::SDylib),\n"
            "        ] {",
            "        let cranos_macro_prefix = format!(\"{}{}\", self.crate_name, extra_prefix);\n"
            "        let mut search_patterns = vec![\n"
            "            (rlib_prefix.as_str(), rlib_suffix, CrateFlavor::Rlib),\n"
            "            (rmeta_prefix.as_str(), rmeta_suffix, CrateFlavor::Rmeta),\n"
            "            (dylib_prefix.as_str(), dylib_suffix.as_ref(), CrateFlavor::Dylib),\n"
            "            (interface_prefix.as_str(), interface_suffix, CrateFlavor::SDylib),\n"
            "        ];\n"
            '        if cfg!(target_os = "cranos") && self.is_proc_macro {\n'
            '            search_patterns.push((cranos_macro_prefix.as_str(), ".elf", CrateFlavor::Dylib));\n'
            "        }\n"
            "        let mut should_check_staticlibs = true;\n"
            "        for (prefix, suffix, kind) in search_patterns {",
        ),
        (
            "            let dll_prefix = self.target.dll_prefix.as_ref();\n"
            "            let dll_suffix = self.target.dll_suffix.as_ref();\n"
            "            if file.starts_with(dll_prefix) && file.ends_with(dll_suffix) {",
            "            let dll_prefix = self.target.dll_prefix.as_ref();\n"
            "            let dll_suffix = self.target.dll_suffix.as_ref();\n"
            "            if (file.starts_with(dll_prefix) && file.ends_with(dll_suffix))\n"
            '                || (cfg!(target_os = "cranos") && self.is_proc_macro && file.ends_with(".elf"))\n'
            "            {",
        ),
        (
            "        if header.triple != self.tuple {",
            "        let triple_mismatch = if cfg!(target_os = \"cranos\") && self.is_proc_macro {\n"
            "            header.triple.tuple() != self.tuple.tuple()\n"
            "        } else {\n"
            "            header.triple != self.tuple\n"
            "        };\n"
            "        if triple_mismatch {",
        ),
    )
    sub(
        "compiler/rustc_metadata/src/rmeta/decoder.rs",
        (
            "use rustc_expand::proc_macro::{AttrProcMacro, BangProcMacro, DeriveProcMacro};",
            '#[cfg(target_os = "cranos")]\n'
            "use rustc_expand::cranos_proc_macro::{CranosAttrProcMacro, CranosBangProcMacro, CranosDeriveProcMacro};\n"
            '#[cfg(not(target_os = "cranos"))]\n'
            "use rustc_expand::proc_macro::{AttrProcMacro, BangProcMacro, DeriveProcMacro};",
        ),
        (
            "    fn raw_proc_macro(&self, tcx: TyCtxt<'_>, id: DefIndex) -> (ProcMacroClient, ProcMacroKind) {",
            '    #[cfg(not(target_os = "cranos"))]\n'
            "    fn raw_proc_macro(&self, tcx: TyCtxt<'_>, id: DefIndex) -> (ProcMacroClient, ProcMacroKind) {",
        ),
        (
            "    fn load_proc_macro<'tcx>(&self, tcx: TyCtxt<'tcx>, id: DefIndex) -> SyntaxExtension {\n"
            "        let (name, kind, helper_attrs) = match self.raw_proc_macro(tcx, id) {\n"
            "            (client, ProcMacroKind::CustomDerive { trait_name, attributes }) => {\n"
            "                let helper_attrs =\n"
            "                    attributes.into_iter().map(|attr| Symbol::intern(&attr)).collect();\n"
            "                (\n"
            "                    trait_name,\n"
            "                    SyntaxExtensionKind::Derive(Arc::new(DeriveProcMacro { client })),\n"
            "                    helper_attrs,\n"
            "                )\n"
            "            }\n"
            "            (client, ProcMacroKind::Attr { name }) => {\n"
            "                (name, SyntaxExtensionKind::Attr(Arc::new(AttrProcMacro { client })), Vec::new())\n"
            "            }\n"
            "            (client, ProcMacroKind::Bang { name }) => {\n"
            "                (name, SyntaxExtensionKind::Bang(Arc::new(BangProcMacro { client })), Vec::new())\n"
            "            }\n"
            "        };",
            "    fn load_proc_macro<'tcx>(&self, tcx: TyCtxt<'tcx>, id: DefIndex) -> SyntaxExtension {\n"
            '        #[cfg(target_os = "cranos")]\n'
            "        let (name, kind, helper_attrs) = {\n"
            "            let _ = self.raw_proc_macros;\n"
            "            let (slot, (_id, raw_kind)) = self\n"
            "                .root\n"
            "                .proc_macro_data\n"
            "                .as_ref()\n"
            "                .unwrap()\n"
            "                .macros\n"
            "                .decode((self, tcx))\n"
            "                .enumerate()\n"
            "                .find(|(_pos, (i, _))| *i == id)\n"
            "                .unwrap();\n"
            "            let worker_path = self\n"
            "                .source\n"
            "                .dylib\n"
            "                .clone()\n"
            '                .expect("no worker binary for a proc-macro crate");\n'
            "            match raw_kind.decode((self, tcx)) {\n"
            "                ProcMacroKind::CustomDerive { trait_name, attributes } => {\n"
            "                    let helper_attrs =\n"
            "                        attributes.into_iter().map(|attr| Symbol::intern(&attr)).collect();\n"
            "                    (\n"
            "                        trait_name,\n"
            "                        SyntaxExtensionKind::Derive(Arc::new(CranosDeriveProcMacro {\n"
            "                            worker_path,\n"
            "                            slot,\n"
            "                        })),\n"
            "                        helper_attrs,\n"
            "                    )\n"
            "                }\n"
            "                ProcMacroKind::Attr { name } => (\n"
            "                    name,\n"
            "                    SyntaxExtensionKind::Attr(Arc::new(CranosAttrProcMacro { worker_path, slot })),\n"
            "                    Vec::new(),\n"
            "                ),\n"
            "                ProcMacroKind::Bang { name } => (\n"
            "                    name,\n"
            "                    SyntaxExtensionKind::Bang(Arc::new(CranosBangProcMacro { worker_path, slot })),\n"
            "                    Vec::new(),\n"
            "                ),\n"
            "            }\n"
            "        };\n"
            '        #[cfg(not(target_os = "cranos"))]\n'
            "        let (name, kind, helper_attrs) = match self.raw_proc_macro(tcx, id) {\n"
            "            (client, ProcMacroKind::CustomDerive { trait_name, attributes }) => {\n"
            "                let helper_attrs =\n"
            "                    attributes.into_iter().map(|attr| Symbol::intern(&attr)).collect();\n"
            "                (\n"
            "                    trait_name,\n"
            "                    SyntaxExtensionKind::Derive(Arc::new(DeriveProcMacro { client })),\n"
            "                    helper_attrs,\n"
            "                )\n"
            "            }\n"
            "            (client, ProcMacroKind::Attr { name }) => {\n"
            "                (name, SyntaxExtensionKind::Attr(Arc::new(AttrProcMacro { client })), Vec::new())\n"
            "            }\n"
            "            (client, ProcMacroKind::Bang { name }) => {\n"
            "                (name, SyntaxExtensionKind::Bang(Arc::new(BangProcMacro { client })), Vec::new())\n"
            "            }\n"
            "        };",
        ),
    )
    clif_deps = "\n".join(
        f'{c} = {{ path = "../{c}" }}'
        for c in [
            "rustc_abi",
            "rustc_ast",
            "rustc_attr_ir",
            "rustc_codegen_ssa",
            "rustc_const_eval",
            "rustc_data_structures",
            "rustc_errors",
            "rustc_hir",
            "rustc_index",
            "rustc_log",
            "rustc_middle",
            "rustc_session",
            "rustc_span",
            "rustc_symbol_mangling",
            "rustc_target",
        ]
    )
    # Keep the standalone assembler tests and the hosted compiler on identical
    # sources. Cargo resolves this private path dependency in rustc's workspace.
    assembler = root / "tools/native-rustc/assembler"
    planned["compiler/cranos_asm/Cargo.toml"] = (
        (assembler / "Cargo.toml").read_text().split("[dev-dependencies]")[0]
    )
    planned["compiler/cranos_asm/src/lib.rs"] = (assembler / "src/lib.rs").read_text()
    clif = "compiler/rustc_codegen_cranelift/src"
    planned[f"{clif}/cranos_global_asm.rs"] = (assembler / "hosted.rs").read_text()
    external = '#[cfg(not(target_os = "cranos"))]\n'
    sub(
        f"{clif}/global_asm.rs",
        ("use std::io::Write;", external + "use std::io::Write;"),
        ("use std::path::{Path, PathBuf};", external + "use std::path::{Path, PathBuf};"),
        ("use std::process::{Command, Stdio};", external + "use std::process::{Command, Stdio};"),
        ("use rustc_session::Session;", external + "use rustc_session::Session;"),
        (
            "#[derive(Debug)]\npub(crate) struct GlobalAsmConfig {",
            '#[cfg(target_os = "cranos")]\n'
            '#[path = "cranos_global_asm.rs"]\nmod hosted;\n'
            '#[cfg(target_os = "cranos")]\n'
            'pub(crate) use hosted::{GlobalAsmConfig, compile_global_asm};\n\n'
            + external + "#[derive(Debug)]\npub(crate) struct GlobalAsmConfig {",
        ),
        ("impl GlobalAsmConfig {", external + "impl GlobalAsmConfig {"),
        ("pub(crate) fn compile_global_asm(", external + "pub(crate) fn compile_global_asm("),
    )
    sub(
        "compiler/rustc_codegen_cranelift/Cargo.toml",
        ('crate-type = ["dylib"]', 'crate-type = ["rlib"]'),
        ('[dependencies]', '[dependencies]\ncranos-asm = { path = "../cranos_asm" }'),
        ('smallvec = "1.8.1"', f'smallvec = "1.8.1"\n{clif_deps}'),
    )
    sub(
        "compiler/rustc_codegen_cranelift/src/lib.rs",
        (
            "extern crate rustc_driver;",
            '#[cfg(not(target_os = "cranos"))]\nextern crate rustc_driver;',
        ),
        (
            "            Box::new(rustc_codegen_ssa::base::codegen_crate(driver::aot::AotDriver, tcx))",
            '            #[cfg(target_os = "cranos")]\n'
            '            {\n'
            '                Box::new(driver::aot::run_aot_sync(tcx))\n'
            '            }\n'
            '            #[cfg(not(target_os = "cranos"))]\n'
            '            {\n'
            '                Box::new(rustc_codegen_ssa::base::codegen_crate(driver::aot::AotDriver, tcx))\n'
            '            }',
        ),
        (
            "        ongoing_codegen\n"
            "            .downcast::<rustc_codegen_ssa::back::write::OngoingCodegen<driver::aot::AotDriver>>()\n"
            "            .unwrap()\n"
            "            .join(sess, incr_comp_session, crate_info)",
            '        #[cfg(target_os = "cranos")]\n'
            '        {\n'
            '            let _ = (sess, incr_comp_session, crate_info);\n'
            '            *ongoing_codegen\n'
            '                .downcast::<(CompiledModules, WorkProductMap)>()\n'
            '                .unwrap()\n'
            '        }\n'
            '        #[cfg(not(target_os = "cranos"))]\n'
            '        ongoing_codegen\n'
            '            .downcast::<rustc_codegen_ssa::back::write::OngoingCodegen<driver::aot::AotDriver>>()\n'
            '            .unwrap()\n'
            '            .join(sess, incr_comp_session, crate_info)',
        ),
    )
    sync_fn = """
#[cfg(target_os = "cranos")]
pub(crate) fn run_aot_sync(
    tcx: TyCtxt<'_>,
) -> (rustc_codegen_ssa::CompiledModules, rustc_middle::dep_graph::WorkProductMap) {
    let cgu_name_builder = &mut rustc_middle::mono::CodegenUnitNameBuilder::new(tcx);
    let codegen_units = tcx.collect_and_partition_mono_items(()).codegen_units;
    let outputs = tcx.output_filenames(());
    let allocator_module = rustc_codegen_ssa::base::allocator_kind_for_codegen(tcx).map(|kind| {
        let llmod_id = cgu_name_builder
            .build_cgu_name(rustc_hir::def_id::LOCAL_CRATE, &["crate"], Some("allocator"))
            .to_string();
        let aot_module = AotDriver.codegen_allocator(
            tcx,
            &llmod_id,
            &rustc_codegen_ssa::base::allocator_shim_contents(tcx, kind),
        );
        compile_cgu(
            &tcx.prof,
            tcx.dcx(),
            outputs,
            false,
            aot_module,
            llmod_id,
            ModuleKind::Allocator,
        )
        .unwrap_or_else(|err| tcx.dcx().fatal(err))
    });
    let mut modules = Vec::with_capacity(codegen_units.len());
    for cgu in codegen_units {
        let (mc, _) = AotDriver.compile_codegen_unit(tcx, cgu.name(), false);
        let compiled = compile_cgu(
            &tcx.prof,
            tcx.dcx(),
            outputs,
            false,
            mc.module_llvm,
            mc.name,
            mc.kind,
        )
        .unwrap_or_else(|err| tcx.dcx().fatal(err));
        modules.push(compiled);
    }
    (
        rustc_codegen_ssa::CompiledModules {
            modules,
            allocator_module,
        },
        Default::default(),
    )
}
"""
    patch_tracked(
        "compiler/rustc_codegen_cranelift/src/driver/aot.rs",
        lambda orig: orig + sync_fn,
    )
    planned["compiler/cranos_rustc/Cargo.toml"] = (
        '[package]\n'
        'name = "cranos_rustc"\n'
        'version = "0.1.0"\n'
        'edition = "2024"\n\n'
        '[dependencies]\n'
        'getrandom = "0.3"\n'
        'rustc_driver_impl = { path = "../rustc_driver_impl", default-features = false }\n'
        'rustc_interface = { path = "../rustc_interface", default-features = false }\n'
    )
    planned["compiler/cranos_rustc/src/main.rs"] = f"""#![no_main]

#[unsafe(no_mangle)]
unsafe extern "Rust" fn __getrandom_v03_custom(
    mut dest: *mut u8,
    mut len: usize,
) -> Result<(), getrandom::Error> {{
    while len > 0 {{
        let chunk = len.min(64 * 1024);
        let ret: i64;
        unsafe {{
            core::arch::asm!(
                "int 0x81",
                inlateout("rax") 27u64 => ret,
                in("rdi") dest as u64,
                in("rsi") chunk as u64,
                in("rdx") 0u64,
                in("r10") 0u64,
                clobber_abi("C"),
            );
        }}
        if ret < 0 {{
            return Err(getrandom::Error::UNSUPPORTED);
        }}
        let n = (ret as usize).min(len);
        if n == 0 {{
            return Err(getrandom::Error::UNSUPPORTED);
        }}
        dest = unsafe {{ dest.add(n) }};
        len -= n;
    }}
    Ok(())
}}

struct CranosCallbacks;

impl rustc_driver_impl::Callbacks for CranosCallbacks {{
    fn config(&mut self, config: &mut rustc_interface::interface::Config) {{
        config.make_codegen_backend = Some(Box::new(|session| {{
            rustc_driver_impl::cranos_codegen_backend(session.opts.unstable_opts.codegen_backend.as_deref())
                .unwrap_or_else(|msg| session.dcx().fatal(msg))
        }}));
    }}
}}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start(version: u64) -> ! {{
    if version != {WORKER_ABI_VERSION} {{
        std::process::exit(2);
    }}
    let mut args: Vec<String> = std::env::args().collect();
    if args.is_empty() {{
        args.push(String::from("/bin/rustc"));
    }}
    let mut callbacks = CranosCallbacks;
    let code = rustc_driver_impl::catch_with_exit_code(|| {{
        rustc_driver_impl::compiler_entrypoint(&args, &mut callbacks);
    }});
    std::process::exit(if code == std::process::ExitCode::SUCCESS {{ 0 }} else {{ 1 }});
}}
"""
    sub(
        "Cargo.toml",
        (
            '  "compiler/rustc",',
            '  "compiler/cranos_rustc",\n  "compiler/rustc",',
        ),
    )
    return planned


def verify_rust_checkout(
    rust_dir: Path,
    expected_commit: str = PINNED_COMMIT,
    planned: dict[str, str] | None = None,
) -> Path:
    """Verify rust_dir is the exact pinned Git root with zero unowned edits before any write."""
    resolved = rust_dir.resolve()
    if not resolved.is_dir():
        raise RuntimeError(f"--rust-dir does not exist or is not a directory: {resolved}")
    toplevel = Path(_git_output(resolved, "rev-parse", "--show-toplevel").decode().strip()).resolve()
    if toplevel != resolved:
        raise RuntimeError(
            f"--rust-dir must be the Git repository root ({toplevel}), got {resolved}"
        )
    head = _git_output(resolved, "rev-parse", "HEAD").decode().strip()
    if head != expected_commit:
        raise RuntimeError(
            f"Refusing to patch {resolved}: HEAD is {head}, expected pinned rust-lang/rust commit {expected_commit}"
        )
    dirty_paths = _parse_porcelain_z(
        _git_output(resolved, "status", "--porcelain=v1", "-z", "-uall")
    )
    if not dirty_paths:
        return resolved

    expected_files = planned if planned is not None else plan_patches(resolved)
    all_already_patched = all(
        (resolved / rel).is_file()
        and (resolved / rel).read_bytes() == content.encode("utf-8")
        for rel, content in expected_files.items()
    )
    mismatched: list[str] = []
    for rel in dirty_paths:
        if rel == "Cargo.lock" and all_already_patched:
            continue
        if rel not in expected_files:
            mismatched.append(rel)
            continue
        disk_path = resolved / rel
        if not disk_path.is_file() or disk_path.read_bytes() != expected_files[rel].encode("utf-8"):
            mismatched.append(rel)
    if mismatched:
        mismatched = sorted(set(mismatched))
        preview = ", ".join(mismatched[:10])
        suffix = f" (+{len(mismatched) - 10} more)" if len(mismatched) > 10 else ""
        raise RuntimeError(
            f"Refusing to patch {resolved}: dirty or unowned file(s) differ from exact script patch: {preview}{suffix}"
        )
    return resolved


def patch_rust_tree(rust_dir: Path):
    resolved = verify_rust_checkout(rust_dir)
    planned = plan_patches(resolved)
    verify_rust_checkout(resolved, planned=planned)
    for rel, content in planned.items():
        write_if_changed(resolved / rel, content)


def build_rustc(work_dir: Path, rust_dir: Path, out_elf: Path):
    spec_path = work_dir / "x86_64-cranos-none-elf.json"
    ld_path = work_dir / "app.ld"
    write_if_changed(spec_path, json.dumps(TARGET_SPEC, indent=2))
    write_if_changed(ld_path, LINKER_SCRIPT)

    env = dict(os.environ)
    env["__CARGO_TESTS_ONLY_SRC_ROOT"] = str(rust_dir / "library")
    env["RUSTC_BOOTSTRAP"] = "1"
    env["RUSTC_BOOTSTRAP_SYNTHETIC_TARGET"] = "1"
    env["CFG_RELEASE"] = "1.101.0-nightly"
    env["CFG_RELEASE_CHANNEL"] = "nightly"
    env["CFG_VERSION"] = "1.101.0-nightly (0abfedbc7 2026-10-02)"
    env["CFG_VER_HASH"] = PINNED_COMMIT
    env["CFG_VER_DATE"] = "2026-10-02"
    env["CFG_COMPILER_HOST_TRIPLE"] = "x86_64-unknown-cranos"
    env["CFG_DEFAULT_CODEGEN_BACKEND"] = "cranelift"
    env["CFG_LIBDIR_RELATIVE"] = "lib"
    env["RUSTC_INSTALL_BINDIR"] = "bin"
    env["REAL_LIBRARY_PATH_VAR"] = "LD_LIBRARY_PATH"
    env["RUSTFLAGS"] = f'-C link-arg=-T{ld_path} -Z unstable-options --cfg getrandom_backend="custom"'
    cmd = [
        "cargo", f"+{PINNED_TOOLCHAIN}", "build", "--release",
        "-p", "cranos_rustc",
        "--target", str(spec_path),
        "-Z", "json-target-spec",
        "-Z", "build-std=std,panic_abort",
        "-Z", "build-std-features=compiler-builtins-mem",
    ]
    subprocess.run(cmd, cwd=rust_dir, env=env, check=True)
    built = rust_dir / "target" / "x86_64-cranos-none-elf" / "release" / "cranos_rustc.elf"
    if not built.exists():
        built = rust_dir / "target" / "x86_64-cranos-none-elf" / "release" / "cranos_rustc"
    out_elf.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built, out_elf)
    print(f"Built {out_elf} ({out_elf.stat().st_size} bytes)")


def build_smoke(work_dir: Path, rust_dir: Path, out_elf: Path):
    work_dir.mkdir(parents=True, exist_ok=True)
    spec_path = work_dir / "x86_64-cranos-none-elf.json"
    ld_path = work_dir / "app.ld"
    write_if_changed(spec_path, json.dumps(TARGET_SPEC, indent=2))
    write_if_changed(ld_path, LINKER_SCRIPT)

    crate_dir = work_dir / "smoke_crate"
    (crate_dir / "src").mkdir(parents=True, exist_ok=True)
    (crate_dir / "Cargo.toml").write_text(
        '[package]\nname = "cranos-std-smoke"\nversion = "0.1.0"\nedition = "2024"\n'
    )
    smoke = Path(__file__).resolve().parents[1] / "tools/native-rustc/smoke.rs"
    write_if_changed(
        crate_dir / "src" / "main.rs",
        f"#![no_main]\nconst WORKER_ABI_VERSION: u64 = {WORKER_ABI_VERSION};\n"
        + smoke.read_text(),
    )
    env = dict(os.environ)
    env["__CARGO_TESTS_ONLY_SRC_ROOT"] = str(rust_dir / "library")
    env["RUSTC_BOOTSTRAP"] = "1"
    env["RUSTC_BOOTSTRAP_SYNTHETIC_TARGET"] = "1"
    env["RUSTFLAGS"] = f"-C link-arg=-T{ld_path} -Z unstable-options"
    cmd = [
        "cargo", f"+{PINNED_TOOLCHAIN}", "build", "--release",
        "--target", str(spec_path),
        "-Z", "json-target-spec",
        "-Z", "build-std=std,panic_abort",
        "-Z", "build-std-features=compiler-builtins-mem",
    ]
    subprocess.run(cmd, cwd=crate_dir, env=env, check=True)
    built = crate_dir / "target" / "x86_64-cranos-none-elf" / "release" / "cranos-std-smoke.elf"
    if not built.exists():
        built = crate_dir / "target" / "x86_64-cranos-none-elf" / "release" / "cranos-std-smoke"
    out_elf.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built, out_elf)
    print(f"Built {out_elf} ({out_elf.stat().st_size} bytes)")


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rust-dir", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=["patch", "smoke", "rustc"], default="smoke")
    args = ap.parse_args(argv)

    rust_dir = args.rust_dir.resolve()
    work_dir = args.work_dir.resolve()
    out_elf = args.out.resolve()

    verify_rust_checkout(rust_dir)
    patch_rust_tree(rust_dir)
    if args.mode == "smoke":
        build_smoke(work_dir, rust_dir, out_elf)
    elif args.mode == "rustc":
        work_dir.mkdir(parents=True, exist_ok=True)
        build_rustc(work_dir, rust_dir, out_elf)


if __name__ == "__main__":
    main()
