//! Calculate a digest from standard input on a desktop or a hosted CranOS worker.
#![cfg_attr(target_os = "zkvm", no_std, no_main)]

extern crate alloc;
use alloc::vec::Vec;

fn digest(input: &[u8]) -> [u8; 65] {
    let mut line = [b'\n'; 65];
    let hex = b"0123456789abcdef";
    for (pair, byte) in line
        .chunks_exact_mut(2)
        .zip(cranos_boot_info::digest::sha256(input))
    {
        pair[0] = hex[(byte >> 4) as usize];
        pair[1] = hex[(byte & 15) as usize];
    }
    line
}

#[cfg(not(target_os = "zkvm"))]
fn main() -> std::io::Result<()> {
    use std::io::{Read, Write};
    let mut input = Vec::new();
    std::io::stdin().read_to_end(&mut input)?;
    std::io::stdout().write_all(&digest(&input))
}

#[cfg(target_os = "zkvm")]
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start(version: u64) -> ! {
    // SAFETY: _start is the only worker entry point.
    unsafe { cranos_hosted::run(version, run) }
}

#[cfg(target_os = "zkvm")]
fn run() -> i32 {
    use cranos_hosted::sys;
    let mut input = Vec::new();
    let mut buf = [0; 4096];
    loop {
        let n = sys::read(0, &mut buf);
        if n < 0 {
            return 1;
        }
        if n == 0 {
            let line = digest(&input);
            return i32::from(sys::write(1, &line) != line.len() as i64);
        }
        input.extend_from_slice(&buf[..n as usize]);
    }
}
