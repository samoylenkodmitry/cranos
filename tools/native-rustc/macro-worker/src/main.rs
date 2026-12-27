// A fresh worker receives only a bounded token request in its workspace.
#![no_main]
#![feature(proc_macro_internals)]
#![allow(internal_features)]

extern crate proc_macro;

use cranos_hosted::sys;
use cranos_macro_worker::{ExpandedParts, MAX_REQUEST, expand_parts};
use proc_macro::bridge::client::Client;

include!(env!("CRANOS_MACRO_REGISTRY"));

fn request_path(buf: &mut [u8; 240]) -> Result<&str, &'static str> {
    if sys::argc() >= 2 {
        let n = sys::argv(1, buf);
        if n <= 0 || n as usize > buf.len() {
            return Err("invalid request path");
        }
        return core::str::from_utf8(&buf[..n as usize]).map_err(|_| "invalid request path");
    }
    Ok("request")
}

fn write_all(fd: u64, mut data: &[u8]) -> bool {
    while !data.is_empty() {
        let n = sys::write(fd, data);
        if n <= 0 {
            return false;
        }
        data = &data[n as usize..];
    }
    true
}

fn request() -> Result<ExpandedParts, &'static str> {
    let mut path_buf = [0u8; 240];
    let path = request_path(&mut path_buf)?;
    let fd = sys::open(path, 0);
    if fd < 0 {
        return Err("missing request");
    }
    let mut stack_buf = [0u8; 8192];
    let mut stack_len = 0usize;
    let mut bytes = Vec::new();
    let mut using_heap = false;
    let mut chunk = [0u8; 8192];
    loop {
        if !using_heap {
            let avail = stack_buf.len() - stack_len;
            if avail > 0 {
                let n = sys::read(fd as u64, &mut stack_buf[stack_len..]);
                if n < 0 {
                    sys::close(fd as u64);
                    return Err("read failed");
                }
                if n == 0 {
                    break;
                }
                stack_len += n as usize;
                continue;
            }
            let n = sys::read(fd as u64, &mut chunk);
            if n < 0 {
                sys::close(fd as u64);
                return Err("read failed");
            }
            if n == 0 {
                break;
            }
            let n = n as usize;
            if stack_len + n > MAX_REQUEST {
                sys::close(fd as u64);
                return Err("invalid request or registry");
            }
            bytes.reserve(stack_len + n);
            bytes.extend_from_slice(&stack_buf);
            bytes.extend_from_slice(&chunk[..n]);
            using_heap = true;
            continue;
        }
        let n = sys::read(fd as u64, &mut chunk);
        if n < 0 {
            sys::close(fd as u64);
            return Err("read failed");
        }
        if n == 0 {
            break;
        }
        let n = n as usize;
        if bytes.len() + n > MAX_REQUEST {
            sys::close(fd as u64);
            return Err("invalid request or registry");
        }
        bytes.extend_from_slice(&chunk[..n]);
    }
    sys::close(fd as u64);
    let slice = if using_heap {
        bytes.as_slice()
    } else {
        &stack_buf[..stack_len]
    };
    // SAFETY: the pinned compiler exported a slice of Clients for this object.
    // The builder gets its symbol from the metadata of that same compilation.
    expand_parts(slice, SLOTS, unsafe { CLIENTS })
}

fn run() -> i32 {
    match request() {
        Ok(parts) if write_all(1, parts.header_bytes()) && write_all(1, parts.body_bytes()) => 0,
        Ok(_) => 3,
        Err(message) => {
            let _ = write_all(2, message.as_bytes());
            2
        }
    }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start(version: u64) -> ! {
    // SAFETY: the loader invokes this once with the worker ABI version.
    unsafe { cranos_hosted::run(version, run) }
}
