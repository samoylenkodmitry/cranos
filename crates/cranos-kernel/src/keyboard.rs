//! Keyboard layouts of the desktop. The input queue uses the active one.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::kernel_audio_acpi_native_hotpath::format_ext4_vol_link_stack;
use cranos_runtime::keyboard::Layout;

use crate::{ext4, input, kprintln, lock_screen, system_config};

// Files with the keyboard settings of a Linux system.
const FILES: [&str; 3] = [
    "/etc/X11/xorg.conf.d/00-keyboard.conf",
    "/etc/vconsole.conf",
    "/etc/default/keyboard",
];

/// Looks for the layouts after the disks are ready, but only when the settings have none. The result
/// goes into the settings, so CranOS reads the files of a Linux system one time.
pub fn find_layouts() {
    if !system_config::keyboard_layouts().is_empty() {
        apply();
        return;
    }
    let mut path_buf = [0u8; 64];
    let found = (0..ext4::volume_count())
        .map(|vol| {
            let mut texts: [Option<String>; 3] = [None, None, None];
            let mut count = 0usize;
            for file in FILES {
                let Some(path) = format_ext4_vol_link_stack(vol, file, &mut path_buf) else {
                    continue;
                };
                let Ok(bytes) = ext4::read_file_all(path, 64 * 1024) else {
                    continue;
                };
                texts[count] = Some(String::from_utf8_lossy(&bytes).into_owned());
                count += 1;
            }
            let mut refs = [""; 3];
            for (slot, text) in refs.iter_mut().zip(texts[..count].iter()) {
                if let Some(s) = text.as_deref() {
                    *slot = s;
                }
            }
            Layout::guess(&refs[..count])
        })
        .find(|layouts| !layouts.is_empty());
    if let Some(layouts) = found {
        kprintln!(
            "[keyboard] a Linux system on the disk uses the layouts {}",
            ids(&layouts)
        );
        system_config::guess(|config| config.keyboard_layouts = layouts);
        start();
    } else {
        apply();
    }
}

/// Starts with the first layout of the settings.
pub fn start() {
    input::start_layouts(with_us());
}

/// Layouts of the settings, or the US layout.
pub fn layouts() -> Vec<Layout> {
    let chosen = system_config::keyboard_layouts();
    if chosen.is_empty() {
        vec![Layout::us()]
    } else {
        chosen
    }
}

// The lock screen always offers the US layout. A person can have set the password with it.
fn with_us() -> Vec<Layout> {
    let mut list = layouts();
    if lock_screen::is_shown() && !list.contains(&Layout::us()) {
        list.push(Layout::us());
    }
    list
}

/// Gives the list to the input queue after a change of the settings or of the lock.
pub fn apply() {
    input::set_layouts(with_us());
}

/// Names in xkb, as in `us,de`.
pub fn ids(layouts: &[Layout]) -> String {
    let total: usize = layouts
        .iter()
        .map(|layout| layout.id().len())
        .sum::<usize>()
        .saturating_add(layouts.len().saturating_sub(1));
    let mut out = String::with_capacity(total);
    for (idx, layout) in layouts.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(layout.id());
    }
    out
}
