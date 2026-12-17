//! A fresh worker receives only a bounded token request in its workspace.
#![no_main]
#![feature(proc_macro_internals)]
#![allow(internal_features)]

extern crate proc_macro;

use cranos_hosted::sys;
use cranos_macro_worker::{MAX_REQUEST, expand};
use proc_macro::bridge::client::Client;

include!(env!("CRANOS_MACRO_REGISTRY"));

fn request_path() -> Result<String, &'static str> {
    if sys::argc() >= 2 {
        let mut buf = [0u8; 240];
        let n = sys::argv(1, &mut buf);
        if n <= 0 || n as usize > buf.len() {
            return Err("invalid request path");
        }
        let path = core::str::from_utf8(&buf[..n as usize]).map_err(|_| "invalid request path")?;
        return Ok(String::from(path));
    }
    Ok(String::from("request"))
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

fn request() -> Result<String, &'static str> {
    let path = request_path()?;
    let fd = sys::open(&path, 0);
    if fd < 0 {
        return Err("missing request");
    }
    let mut bytes = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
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
    // SAFETY: the pinned compiler exported a slice of Clients for this object.
    // The builder gets its symbol from the metadata of that same compilation.
    expand(&bytes, SLOTS, unsafe { CLIENTS })
}

fn run() -> i32 {
    match request() {
        Ok(s) if write_all(1, s.as_bytes()) => 0,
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
