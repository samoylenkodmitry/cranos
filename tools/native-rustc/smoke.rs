use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::process::Command;
use std::time::Instant;

fn command_checks(granted: bool) {
    let fault = Command::new("/bin/worker.elf")
        .arg("divide")
        .output()
        .unwrap_err();
    assert_eq!(fault.kind(), std::io::ErrorKind::Other);
    let mut command = Command::new("/bin/worker.elf");
    command.arg("child").env_clear().env("CHILD_VALUE", "a=b");
    let child = command.output().unwrap();
    assert!(!child.status.success());
    assert_eq!(child.status.code(), Some(17));
    assert_eq!(child.stdout, b"a=b\n");
    assert_eq!(child.stderr, b"child stderr\n");
    assert!(command.current_dir("/elsewhere").output().is_err());

    // version_check uses this invocation from a build script.
    let output = Command::new("/bin/rustc")
        .args(["--verbose", "--version"])
        .output();
    if granted {
        let version = output.unwrap();
        assert!(version.status.success(), "{version:?}");
        assert!(version.stderr.is_empty());
        std::io::stdout().write_all(&version.stdout).unwrap();
    } else {
        assert_eq!(output.unwrap_err().raw_os_error(), Some(2));
    }
    // A grant for the compiler must not include the rest of the toolchain.
    assert_eq!(
        Command::new("/bin/ld").output().unwrap_err().raw_os_error(),
        Some(2)
    );
    println!("CRANOS_COMMAND_OK granted={granted}");
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start(version: u64) -> ! {
    if version != WORKER_ABI_VERSION {
        std::process::exit(2);
    }
    let t0 = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("divide") => {
            // A hardware divide error has vector zero. The parent must still see a fault.
            unsafe { core::arch::asm!("div ecx", in("ecx") 0u32, out("eax") _, out("edx") _) }
            std::process::exit(99);
        }
        Some("child") => {
            assert!(std::env::var_os("CRANOS_TEST").is_none());
            println!("{}", std::env::var("CHILD_VALUE").unwrap());
            eprintln!("child stderr");
            std::process::exit(17);
        }
        Some(mode @ ("granted" | "denied")) => {
            assert_eq!(std::env::var("CRANOS_TEST").unwrap(), "1");
            command_checks(mode == "granted");
            std::process::exit(0);
        }
        _ => {}
    }
    let mut map = HashMap::new();
    map.insert("stage", "2b");
    fs::create_dir_all("/work/sub").unwrap();
    {
        let mut f = fs::File::create("/work/sub/hello.txt").unwrap();
        f.write_all(b"cranos-std-ok").unwrap();
    }
    fs::rename("/work/sub/hello.txt", "/work/final.txt").unwrap();
    let mut text = String::new();
    fs::File::open("/work/final.txt")
        .unwrap()
        .read_to_string(&mut text)
        .unwrap();
    let entries: Vec<String> = fs::read_dir("/work")
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    println!(
        "CRANOS_STD_SMOKE_OK args={} text={} entries={:?} map={} elapsed_us={}",
        args.len(),
        text,
        entries,
        map["stage"],
        t0.elapsed().as_micros(),
    );
    std::process::exit(0);
}
