use core::ffi::{c_char, c_void};

use cranos_runtime::kernel_naga_net_input_pal_hotpath::{
    PAL_EBADF, PalWritevStep, plan_pal_writev_entry, validate_pal_read_fd, validate_pal_write_fd,
    validate_pal_writev_head,
};

use super::runtime::ENOSYS;
use crate::serial;

const EBADF: i32 = PAL_EBADF;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct IoVec {
    pub iov_base: *mut c_void,
    pub iov_len: usize,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_write(fd: i32, buf: *const u8, len: usize) -> isize {
    let count = match validate_pal_write_fd(fd, len, buf.is_null()) {
        Ok(0) => return 0,
        Ok(n) => n,
        Err(err) => return err,
    };
    let bytes = unsafe { core::slice::from_raw_parts(buf, count) };
    serial::write_bytes(bytes);
    count as isize
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_writev(fd: i32, iov: *const IoVec, iovcnt: usize) -> isize {
    let count = match validate_pal_writev_head(fd, iovcnt, iov.is_null()) {
        Ok(0) => return 0,
        Ok(n) => n,
        Err(err) => return err,
    };
    let mut total = 0usize;
    for i in 0..count {
        let entry = unsafe { iov.add(i).read() };
        match plan_pal_writev_entry(entry.iov_len, entry.iov_base.is_null(), total) {
            PalWritevStep::Skip => continue,
            PalWritevStep::Stop => break,
            PalWritevStep::Fault(res) => return res,
            PalWritevStep::Take(take) => {
                let bytes =
                    unsafe { core::slice::from_raw_parts(entry.iov_base.cast::<u8>(), take) };
                serial::write_bytes(bytes);
                total += take;
            }
        }
    }
    total as isize
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_read(fd: i32, buf: *mut u8, len: usize) -> isize {
    match validate_pal_read_fd(fd, len, buf.is_null()) {
        Ok(()) => 0,
        Err(err) => err,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_readv(fd: i32, iov: *const IoVec, iovcnt: usize) -> isize {
    match validate_pal_read_fd(fd, iovcnt, iov.is_null()) {
        Ok(()) => 0,
        Err(err) => err,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_open(_name: *const c_char, _flags: i32, _mode: i32) -> i32 {
    -ENOSYS
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_close(_fd: i32) -> i32 {
    -EBADF
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_stat(_name: *const c_char, _stat: *mut c_void) -> i32 {
    -ENOSYS
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_lstat(_name: *const c_char, _stat: *mut c_void) -> i32 {
    -ENOSYS
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_fstat(_fd: i32, _stat: *mut c_void) -> i32 {
    -EBADF
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_lseek(_fd: i32, _offset: isize, _whence: i32) -> isize {
    -(EBADF as isize)
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_fsync(_fd: i32) -> i32 {
    -EBADF
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_unlink(_name: *const c_char) -> i32 {
    -ENOSYS
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_rmdir(_name: *const c_char) -> i32 {
    -ENOSYS
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_mkdir(_name: *const i8, _mode: u32) -> i32 {
    -ENOSYS
}

#[unsafe(no_mangle)]
pub extern "C" fn sys_getdents64(_fd: i32, _dirp: *mut c_void, _count: usize) -> i64 {
    -(EBADF as i64)
}
