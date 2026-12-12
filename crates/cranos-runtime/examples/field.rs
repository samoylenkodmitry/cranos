//! Emit a program that accepts or discards a draft without OS changes.
use cranos_runtime::application::Package;

fn main() {
    let package = Package::parse(
        "Editor",
        "@field 2\nApply: input\nRevert: state\nClear: \"\"",
        "",
    )
    .unwrap();
    print!("{}", package.rust());
}
