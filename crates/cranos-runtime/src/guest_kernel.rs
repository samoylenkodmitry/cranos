//! The Linux kernel that CranOS brings for its guests (`scripts/guest_kernel`).

use alloc::string::String;

/// The name of this kernel in a request. Each other name is a file.
pub const OWN: &str = "cranos";
pub const MISSING: &str =
    "This CranOS was built without its Linux kernel. Install a CranOS from a release build.";
const DEVICES: &str = " virtio_mmio.device=4K@0xd0001000:5 virtio_mmio.device=4K@0xd0002000:6 \
    virtio_mmio.device=4K@0xd0003000:7 virtio_mmio.device=4K@0xd0004000:3 virtio_mmio.device=4K@0xd0005000:3 \
    virtio_mmio.device=4K@0xd0006000:3 virtio_mmio.device=4K@0xd0007000:3";
/// A guest has this room for the text. A zero byte follows.
pub const MAX_COMMAND_LINE: usize = 1023;

/// The command line for the kernel with the name `kernel`. CranOS adds the devices for its own one.
/// Text after ` -- ` belongs to the first program, so the devices come before it.
/// A line that is too long is an error, because a cut would take away the last devices.
pub fn command_line(kernel: &str, text: &str) -> Result<String, String> {
    let devices = if kernel == OWN && !text.contains("virtio_mmio.device=") {
        DEVICES
    } else {
        ""
    };
    let end = text.find(" -- ").unwrap_or(text.len());
    let total_len = text.len() + devices.len();
    if total_len > MAX_COMMAND_LINE {
        let mut msg = String::with_capacity(88);
        msg.push_str("The command line of the Linux guest has ");
        crate::notices::push_u64_dec(&mut msg, total_len as u64);
        msg.push_str(" bytes. It has room for ");
        crate::notices::push_u64_dec(&mut msg, MAX_COMMAND_LINE as u64);
        msg.push('.');
        return Err(msg);
    }
    let mut line = String::with_capacity(total_len);
    line.push_str(&text[..end]);
    line.push_str(devices);
    line.push_str(&text[end..]);
    Ok(line)
}
