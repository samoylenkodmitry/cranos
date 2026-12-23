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
}
