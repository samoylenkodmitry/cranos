//! Standalone process ABI. The user returns a shape, never a host pointer.
pub const VERSION: u64 = 0x4352_5052_4f43_0001;
const TAG: u64 = 0x4352_0001_0000_0000;

pub const fn frame_reply(width: u32, height: u32) -> u64 {
    TAG | ((width as u64) << 16) | height as u64
}

pub fn frame_size(reply: u64) -> Option<(u32, u32, usize)> {
    let w = ((reply >> 16) & 0xffff) as u32;
    let h = (reply & 0xffff) as u32;
    if reply != frame_reply(w, h) || !(1..=1920).contains(&w) || !(1..=1080).contains(&h) {
        return None;
    }
    Some((w, h, (w * h * 4) as usize))
}

use crate::elf;
use alloc::string::String;

pub const BASE: u64 = 0x80_0000_0000;

/// Report whether the kernel can map a device at its physical address. Firmware can place a
/// device above 512 GiB. The bootstrap sandbox owns the first GiB from `BASE`.
pub fn is_device_range(phys: u64, size: u64) -> bool {
    const LOWER_HALF: u64 = 1 << 47;
    phys != 0
        && size != 0
        && phys
            .checked_add(size)
            .is_some_and(|end| end <= LOWER_HALF && (end <= BASE || phys >= BASE + (1 << 30)))
}
pub const IMAGE_START: u64 = BASE + (2 << 20);
pub const IMAGE_END: u64 = BASE + (64 << 20);
pub const IMAGE_LIMIT: usize = 24 << 20;
pub const FRAME_CAP: usize = 1920 * 1080 * 4;

/// Each segment owns whole pages in a private address space. Segment order
/// must match address order. The stack and exchange live above IMAGE_END.
pub fn image(bytes: &[u8]) -> Result<elf::Image, String> {
    if bytes.len() > IMAGE_LIMIT {
        return Err("application image exceeds 24 MiB".into());
    }
    let image = elf::parse(bytes)?;
    if image.dynamic {
        return Err("expected a statically linked application".into());
    }
    let mut next = IMAGE_START;
    let mut found = false;
    for segment in &image.segments {
        let end = segment
            .start
            .checked_add(segment.len as u64)
            .ok_or("application address overflow")?;
        if !segment.start.is_multiple_of(4096) || segment.start < next || end > IMAGE_END {
            return Err("overlapping, unaligned or out-of-range segment".into());
        }
        if segment.executable
            && (segment.start..segment.start + segment.file_len as u64).contains(&image.entry)
        {
            found = true;
        }
        next = end.next_multiple_of(4096);
    }
    if !found {
        return Err("entry must point into executable file bytes".into());
    }
    Ok(image)
}

// An opt-in frame type enables keyboard and resize events. Existing fixed
// producers keep the original type and receive pointer events only.
const ADAPTIVE: u64 = 0x4352_0002_0000_0000;
pub const fn window_reply(width: u32, height: u32) -> u64 {
    ADAPTIVE | ((width as u64) << 16) | height as u64
}
pub fn window_size(reply: u64) -> Option<(u32, u32, usize, bool)> {
    let adaptive = reply >> 32 == ADAPTIVE >> 32 || requests_frame(reply);
    let (w, h, n) = frame_size(if adaptive {
        (reply & 0xffff_ffff) | TAG
    } else {
        reply
    })?;
    Some((w, h, n, adaptive))
}

// The next frame request expires when the view closes. A later window_reply
// stops animation without changing the window's input capabilities.
const ANIMATED: u64 = 0x4352_0003_0000_0000;
pub const fn animation_reply(width: u32, height: u32) -> u64 {
    ANIMATED | ((width as u64) << 16) | height as u64
}
pub fn requests_frame(reply: u64) -> bool {
    reply >> 32 == ANIMATED >> 32
}
