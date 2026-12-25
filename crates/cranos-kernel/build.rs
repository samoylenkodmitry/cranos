// Finds the archive of the guest tools. `scripts/build.sh` makes it and names it here.
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=CRANOS_GUEST_TOOLS");
    let archive = std::env::var("CRANOS_GUEST_TOOLS").unwrap_or_else(|_| {
        println!("cargo:warning=No guest tools. Linux programs keep the tools of their image.");
        let empty = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("no-tools");
        std::fs::write(&empty, b"").unwrap();
        empty.to_str().unwrap().into()
    });
    println!("cargo:rerun-if-changed={archive}");
    println!("cargo:rustc-env=CRANOS_GUEST_TOOLS_FILE={archive}");
    println!("cargo:rerun-if-env-changed=CRANOS_BUILD_TIME");
    println!("cargo:rustc-env=CRANOS_BUILD_TIME={}", build_time());
}

/// Unix time of the day of the last change. No time server can give an earlier time. A whole day keeps
/// most builds of one day the same. `scripts/build.sh` names the time.
fn build_time() -> u64 {
    let named = std::env::var("CRANOS_BUILD_TIME").ok();
    let time = named.filter(|time| !time.is_empty()).or_else(|| {
        let commit = std::process::Command::new("git").args(["log", "-1", "--format=%ct"]).output().ok()?;
        String::from_utf8(commit.stdout).ok()
    });
    let seconds = time.and_then(|time| time.trim().parse::<u64>().ok()).unwrap_or_else(|| {
        println!("cargo:warning=The time of the last change is unknown. Time servers can give any time after 2020.");
        1_577_836_800
    });
    seconds - seconds % 86_400
}
