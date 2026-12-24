// Finds the files for the Linux guests. `scripts/build.sh` makes them and names them here.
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
