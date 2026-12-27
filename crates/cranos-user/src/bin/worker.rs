//! Headless Ring-3 worker fixture exercising Track F Stage 1 host ABI & PAL.
#![no_main]
#[path = "../mem.rs"]
mod mem;
#[path = "../pal.rs"]
mod pal;
#[path = "../worker_abi.rs"]
mod sys;

use core::arch::asm;

fn read_arg(index: usize) -> Option<String> {
    let mut buf = [0u8; 256];
    let n = sys::argv(index, &mut buf);
    if n < 0 {
        return None;
    }
    core::str::from_utf8(&buf[..n as usize]).ok().map(String::from)
}

fn read_env(key: &str) -> Option<String> {
    let mut buf = [0u8; 256];
    let n = sys::getenv(key, &mut buf);
    if n < 0 {
        return None;
    }
    core::str::from_utf8(&buf[..n as usize]).ok().map(String::from)
}

fn run_selftest() -> i32 {
    // 1. Verify Rust std args/env wired through hosted pal.rs.
    let arg1 = std::env::args().nth(1);
    if arg1.as_deref() != Some("selftest") {
        eprintln!("bad std_args[1]={arg1:?}");
        return 10;
    }
    let stage = std::env::var("CRANOS_STAGE").unwrap_or_default();
    if stage != "1" {
        eprintln!("bad CRANOS_STAGE={stage:?}");
        return 11;
    }
    if std::env::var("NO_SUCH_VAR").is_ok() {
        eprintln!("unexpected env var");
        return 12;
    }

    // 2. Verify FS_BASE TLS register persistence across syscalls.
    let tls_va = sys::mmap(1);
    if tls_va <= 0 {
        eprintln!("tls mmap failed: {tls_va}");
        return 20;
    }
    let tls_ptr = tls_va as *mut u64;
    unsafe {
        tls_ptr.write(0xCAFE_BABE_1234_5678);
    }
    if sys::set_tls(tls_va as u64) != 0 {
        eprintln!("set_tls failed");
        return 21;
    }
    // Reject kernel-space TLS addresses cleanly.
    if sys::set_tls(0xFFFF_FFFF_8000_0000) != sys::EINVAL {
        eprintln!("kernel TLS not rejected");
        return 22;
    }
    let t0 = sys::clock_nanos();
    let got_tls: u64;
    unsafe {
        asm!("mov {}, fs:[0]", out(reg) got_tls, options(readonly, nostack, preserves_flags));
    }
    if got_tls != 0xCAFE_BABE_1234_5678 {
        eprintln!("tls readback mismatch: {got_tls:#x}");
        return 23;
    }
    let _ = sys::set_tls(0);
    if sys::munmap(tls_va as u64, 1) != 0 {
        eprintln!("tls munmap failed");
        return 24;
    }

    // 3. Verify dynamic anonymous mmap > 16 MiB (20 MiB = 5120 pages), read/write, then munmap.
    let big_pages = 5120usize;
    let big_va = sys::mmap(big_pages);
    if big_va <= 0 {
        eprintln!("big mmap failed: {big_va}");
        return 30;
    }
    let big = unsafe { core::slice::from_raw_parts_mut(big_va as *mut u8, big_pages * 4096) };
    big[0] = 0x5A;
    big[big.len() - 1] = 0xA5;
    big[big.len() / 2] = 0x3C;
    if big[0] != 0x5A || big[big.len() / 2] != 0x3C || big[big.len() - 1] != 0xA5 {
        eprintln!("big mmap verify failed");
        return 31;
    }
    if sys::munmap(big_va as u64, big_pages) != 0 {
        eprintln!("big munmap failed");
        return 32;
    }

    // 4. Verify scoped large workspace file I/O (multi-MiB input.bin -> out/copy.bin) & traversal rejection.
    if sys::open("../escape.txt", sys::O_RDONLY) != sys::EINVAL {
        eprintln!("traversal open not rejected");
        return 40;
    }
    let in_len = sys::stat("input.bin");
    if in_len < 2 * 1024 * 1024 {
        eprintln!("expected >=2 MiB input.bin, got {in_len}");
        return 41;
    }
    let in_fd = sys::open("input.bin", sys::O_RDONLY);
    let out_fd = sys::open("out/copy.bin", sys::O_WRONLY | sys::O_CREAT | sys::O_TRUNC);
    if in_fd < 0 || out_fd < 0 {
        eprintln!("open failed in={in_fd} out={out_fd}");
        return 42;
    }
    let mut chunk = vec![0u8; 256 * 1024];
    let mut total = 0usize;
    let mut checksum = 0u64;
    loop {
        let n = sys::read(in_fd as u64, &mut chunk);
        if n < 0 {
            eprintln!("read failed: {n}");
            return 43;
        }
        if n == 0 {
            break;
        }
        let n = n as usize;
        let (words, tail) = chunk[..n].as_chunks_mut::<8>();
        for word in words {
            let xored = u64::from_ne_bytes(*word) ^ 0x5555_5555_5555_5555;
            let bytes = xored.to_ne_bytes();
            *word = bytes;
            let mut sum = 0u64;
            for b in bytes {
                sum += u64::from(b);
            }
            checksum = checksum.wrapping_add(sum);
        }
        for b in tail {
            *b ^= 0x55;
            checksum = checksum.wrapping_add(u64::from(*b));
        }
        let w = sys::write(out_fd as u64, &chunk[..n]);
        if w != n as i64 {
            eprintln!("write mismatch: {w} != {n}");
            return 44;
        }
        total += n;
    }
    let _ = sys::close(in_fd as u64);
    let _ = sys::close(out_fd as u64);
    if total != in_len as usize {
        eprintln!("copy size mismatch: {total} != {in_len}");
        return 45;
    }

    let mut list_buf = [0u8; 1024];
    let ln = sys::list("out", &mut list_buf);
    if ln <= 0 || !core::str::from_utf8(&list_buf[..ln as usize]).unwrap_or("").contains("out/copy.bin") {
        eprintln!("list out failed: {ln}");
        return 46;
    }

    // 5. Verify isolated child spawn: normal exit, fault recovery (#UD + #PF), and depth limit.
    let mut reply_buf = [0u8; 4096];
    let ok_req = sys::encode_spawn_request(
        "bin/worker.elf",
        &["worker", "child_ok", "alpha"],
        &[("CHILD_KEY", "42")],
    );
    let rn = sys::spawn_wait(&ok_req, &mut reply_buf);
    if rn < 0 {
        eprintln!("child_ok spawn failed: {rn}");
        return 50;
    }
    let rep = match sys::decode_spawn_reply(&reply_buf[..rn as usize]) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("child_ok decode failed: {e}");
            return 51;
        }
    };
    let child_stdout = String::from_utf8_lossy(&rep.stdout);
    if rep.exit_code != 7 || rep.fault_vector != 0 || !child_stdout.contains("CHILD_OK:alpha:42") {
        eprintln!("child_ok mismatch: rc={} vec={} out={child_stdout:?}", rep.exit_code, rep.fault_vector);
        return 52;
    }

    // Faulting child (#UD) must not crash parent.
    let ud_req = sys::encode_spawn_request("bin/worker.elf", &["worker", "fault"], &[]);
    let rn = sys::spawn_wait(&ud_req, &mut reply_buf);
    if rn < 0 {
        eprintln!("fault spawn failed: {rn}");
        return 53;
    }
    let rep = sys::decode_spawn_reply(&reply_buf[..rn as usize]).unwrap();
    if rep.fault_vector != 6 {
        eprintln!("expected #UD (6), got {}", rep.fault_vector);
        return 54;
    }

    // Kernel-write child (#PF) must be isolated and reported as vector 14.
    let pf_req = sys::encode_spawn_request("bin/worker.elf", &["worker", "bad_write"], &[]);
    let rn = sys::spawn_wait(&pf_req, &mut reply_buf);
    if rn < 0 {
        eprintln!("bad_write spawn failed: {rn}");
        return 55;
    }
    let rep = sys::decode_spawn_reply(&reply_buf[..rn as usize]).unwrap();
    if rep.fault_vector != 14 {
        eprintln!("expected #PF (14), got {}", rep.fault_vector);
        return 56;
    }

    // Recursive spawn exceeding MAX_SPAWN_DEPTH must return ELOOP without crashing.
    let depth_req = sys::encode_spawn_request("bin/worker.elf", &["worker", "forkbomb"], &[]);
    let rn = sys::spawn_wait(&depth_req, &mut reply_buf);
    if rn < 0 {
        eprintln!("forkbomb spawn failed: {rn}");
        return 57;
    }
    let rep = sys::decode_spawn_reply(&reply_buf[..rn as usize]).unwrap();
    if rep.exit_code != 99 || rep.fault_vector != 0 {
        eprintln!("expected depth-guard rc=99, got rc={} vec={}", rep.exit_code, rep.fault_vector);
        return 58;
    }

    let t1 = sys::clock_nanos();
    println!(
        "WORKER_SELFTEST_OK bytes={total} checksum={checksum} elapsed_ns={}",
        t1.saturating_sub(t0)
    );
    0
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
unsafe extern "C" fn _start(version: u64) -> ! {
    if version != sys::WORKER_ABI_VERSION {
        sys::exit(2);
    }
    unsafe { mem::init() };
    pal::enable_headless();

    let mode = read_arg(1).unwrap_or_else(|| String::from("selftest"));
    let code = match mode.as_str() {
        "selftest" => run_selftest(),
        "child_ok" => {
            let payload = read_arg(2).unwrap_or_default();
            let val = read_env("CHILD_KEY").unwrap_or_default();
            let fd = sys::open("out/child.txt", sys::O_WRONLY | sys::O_CREAT | sys::O_TRUNC);
            if fd >= 0 {
                let mut stack = [0u8; 520];
                let need = 7 + payload.len() + val.len();
                if need <= stack.len() {
                    stack[..6].copy_from_slice(b"child:");
                    let p_end = 6 + payload.len();
                    stack[6..p_end].copy_from_slice(payload.as_bytes());
                    stack[p_end] = b':';
                    stack[p_end + 1..need].copy_from_slice(val.as_bytes());
                    let _ = sys::write(fd as u64, &stack[..need]);
                } else {
                    let mut msg = String::with_capacity(need);
                    msg.push_str("child:");
                    msg.push_str(&payload);
                    msg.push(':');
                    msg.push_str(&val);
                    let _ = sys::write(fd as u64, msg.as_bytes());
                }
                let _ = sys::close(fd as u64);
            }
            println!("CHILD_OK:{payload}:{val}");
            7
        }
        "fault" => unsafe {
            asm!("ud2", options(noreturn));
        },
        "bad_write" => unsafe {
            let p = 0xFFFF_FFFF_8000_0000u64 as *mut u64;
            p.write_volatile(0xDEAD);
            0
        },
        "spin" => {
            let mut acc = 0u64;
            loop {
                acc = acc.wrapping_add(1);
                core::hint::black_box(acc);
            }
        }
        "forkbomb" => {
            let mut out = [0u8; 64];
            let req = sys::encode_spawn_request("bin/worker.elf", &["worker", "forkbomb"], &[]);
            let rn = sys::spawn_wait(&req, &mut out);
            if rn == sys::ELOOP {
                99
            } else if rn >= 0 {
                sys::decode_spawn_reply(&out[..rn as usize])
                    .map(|r| r.exit_code)
                    .unwrap_or(98)
            } else {
                97
            }
        }
        _ => 3,
    };
    sys::exit(code);
}
