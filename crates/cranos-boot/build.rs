// Hash the embedded recovery payload once at build time, outside the boot path.
#[path = "../cranos-boot-info/src/digest.rs"]
mod digest;

fn main() {
    println!("cargo:rerun-if-env-changed=CRANOS_KERNEL_ELF");
    println!("cargo:rerun-if-changed=../cranos-boot-info/src/digest.rs");
    println!("cargo:rerun-if-changed=build.rs");
    let input = std::env::var("CRANOS_KERNEL_ELF").expect("run scripts/build.sh");
    println!("cargo:rerun-if-changed={input}");
    let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    let hash = digest::sha256(&std::fs::read(input).unwrap());
    std::fs::write(out.join("recovery.sha256"), hash).unwrap();
}
