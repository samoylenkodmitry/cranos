// Finds the files for the guests. `scripts/build.sh` makes them and names them here.
use std::hash::{DefaultHasher, Hasher};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    embed("CRANOS_GUEST_TOOLS", "No guest tools. Linux programs keep the tools of their image.");
    let kernel = embed("CRANOS_GUEST_KERNEL", "No Linux kernel. This CranOS cannot start a Linux program.");
    // A stored container belongs to one Linux kernel. The name only has to change with the file.
    let mut id = String::new();
    if !kernel.is_empty() {
        let mut hasher = DefaultHasher::new();
        hasher.write(&kernel);
        id = format!("{:016x}", hasher.finish());
    }
    println!("cargo:rustc-env=CRANOS_GUEST_KERNEL_ID={id}");
    embed("CRANOS_WINDOWS_AGENT", "No agent for Windows. No Windows program can open in a container.");
    println!("cargo:rustc-env=CRANOS_PINNED_COMPILER_ID={}", pinned_compiler_id());
    println!("cargo:rerun-if-env-changed=CRANOS_BUILD_TIME");
    println!("cargo:rustc-env=CRANOS_BUILD_TIME={}", build_time());
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

/// Resolves an optional pinned Mesa NAK compiler identity (`0` when unpinned at build time).
/// Sources in priority order: `CRANOS_NAK_COMPILER_ID`, `CRANOS_NAK_COMPILE`, `CRANOS_SHADER_PACK`.
fn pinned_compiler_id() -> u64 {
    println!("cargo:rerun-if-env-changed=CRANOS_NAK_COMPILER_ID");
    println!("cargo:rerun-if-env-changed=CRANOS_NAK_COMPILE");
    println!("cargo:rerun-if-env-changed=CRANOS_SHADER_PACK");
    if let Ok(raw) = std::env::var("CRANOS_NAK_COMPILER_ID") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let parsed = if let Some(hex) = trimmed.strip_prefix("0x").or_else(|| trimmed.strip_prefix("0X")) {
                u64::from_str_radix(hex, 16)
            } else {
                trimmed.parse::<u64>()
            };
            return parsed.unwrap_or_else(|e| panic!("invalid CRANOS_NAK_COMPILER_ID '{trimmed}': {e}"));
        }
    }
    if let Ok(bin_path) = std::env::var("CRANOS_NAK_COMPILE") {
        let trimmed = bin_path.trim();
        if !trimmed.is_empty() && std::path::Path::new(trimmed).is_file() {
            println!("cargo:rerun-if-changed={trimmed}");
            let bytes = std::fs::read(trimmed).unwrap_or_else(|e| panic!("{trimmed}: {e}"));
            if !bytes.is_empty() {
                return fnv1a64(&bytes).max(1);
            }
        }
    }
    if let Ok(pack_path) = std::env::var("CRANOS_SHADER_PACK") {
        let trimmed = pack_path.trim();
        if !trimmed.is_empty() && std::path::Path::new(trimmed).is_file() {
            println!("cargo:rerun-if-changed={trimmed}");
            let bytes = std::fs::read(trimmed).unwrap_or_else(|e| panic!("{trimmed}: {e}"));
            if bytes.len() >= 24
                && bytes[0..4] == 0x504E_5243u32.to_le_bytes()
                && bytes[4..8] == 2u32.to_le_bytes()
            {
                let cid = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
                if cid != 0 {
                    return cid;
                }
            }
        }
    }
    0
}

/// Gives the kernel the path of the file in the variable `name`, or of an empty file.
fn embed(name: &str, missing: &str) -> Vec<u8> {
    println!("cargo:rerun-if-env-changed={name}");
    let file = std::env::var(name).unwrap_or_else(|_| {
        println!("cargo:warning={missing}");
        let empty = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join(name);
        std::fs::write(&empty, b"").unwrap();
        empty.to_str().unwrap().into()
    });
    println!("cargo:rerun-if-changed={file}");
    println!("cargo:rustc-env={name}_FILE={file}");
    std::fs::read(&file).unwrap_or_else(|error| panic!("{file}: {error}"))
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
