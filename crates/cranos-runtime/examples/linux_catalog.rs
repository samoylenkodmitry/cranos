//! Validate a LINUX.CFG and print the guest startup scripts in menu order.
use cranos_runtime::linux_app;
use std::io::{self, Read};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut catalog = Vec::new();
    io::stdin()
        .take(linux_app::MAX_BYTES as u64 + 1)
        .read_to_end(&mut catalog)?;
    for entry in linux_app::parse(&catalog)? {
        print!("{}", entry.script());
    }
    Ok(())
}
