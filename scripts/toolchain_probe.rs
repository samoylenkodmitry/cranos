//! Standalone std consumer of a packaged sysroot and scoped worker inputs.
#![no_main]
use cranos_hosted::sys;

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
unsafe extern "C" fn _start(version: u64) -> ! {
    unsafe { cranos_hosted::run(version, main) }
}

fn main() -> i32 {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [rlib, meta] = args.as_slice() else {
        return 1;
    };
    let fd = sys::open(rlib, sys::O_RDONLY);
    if fd < 0 || sys::stat(meta) <= 16 * 1024 * 1024 {
        return 2;
    }
    let mut header = [0; 8];
    if sys::read(fd as u64, &mut header) != 8
        || &header != b"!<arch>\n"
        || sys::close(fd as u64) != 0
    {
        return 3;
    }
    if sys::open(rlib, sys::O_WRONLY | sys::O_TRUNC) != sys::EACCES
        || sys::remove(meta) != sys::EACCES
        || sys::stat("link/app.ld") != sys::ENOENT
    {
        return 4;
    }
    let size = sys::stat(meta) as usize;
    let mut bytes = Vec::new();
    if bytes.try_reserve_exact(size).is_err() {
        return 5;
    }
    bytes.resize(size, 0);
    let fd = sys::open(meta, sys::O_RDONLY);
    let mut pos = 0;
    while pos < size {
        let n = sys::read(fd as u64, &mut bytes[pos..]);
        if n <= 0 {
            return 6;
        }
        pos += n as usize;
    }
    if sys::close(fd as u64) != 0 {
        return 7;
    }
    println!(
        "metadata read {} first {} last {}",
        pos,
        bytes[0],
        bytes[pos - 1]
    );
    println!(
        "read-only archive {} metadata {}",
        sys::stat(rlib),
        sys::stat(meta)
    );
    23
}
