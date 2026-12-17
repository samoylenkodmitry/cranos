//! A fresh worker receives only a bounded token request in its workspace.
#![no_main]
#![feature(proc_macro_internals)]
#![allow(internal_features)]

extern crate proc_macro;

use cranos_hosted::sys;
use cranos_macro_worker::{MAX_REQUEST, expand};
use proc_macro::bridge::client::Client;

include!(env!("CRANOS_MACRO_REGISTRY"));

fn request() -> Result<String, &'static str> {
    let fd = sys::open("request", 0);
    if fd < 0 {
        return Err("missing request");
    }
    let mut bytes = [0u8; MAX_REQUEST + 1];
    let mut used = 0;
    while used < bytes.len() {
        let n = sys::read(fd as u64, &mut bytes[used..]);
        if n < 0 {
            return Err("read failed");
        }
        if n == 0 {
            break;
        }
        used += n as usize;
    }
    sys::close(fd as u64);
    // SAFETY: the pinned compiler exported a slice of Clients for this object.
    // The builder gets its symbol from the metadata of that same compilation.
    expand(&bytes[..used], SLOTS, unsafe { CLIENTS })
}

fn run() -> i32 {
    match request() {
        Ok(s) if sys::write(1, s.as_bytes()) == s.len() as i64 => 0,
        Ok(_) => 3,
        Err(message) => {
            sys::write(2, message.as_bytes());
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
