//! Keyboard layouts of the desktop. The input queue uses the active one.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::keyboard::Layout;

use crate::{ext4, input, kprintln, lock_screen, system_config};

/// Files with the keyboard settings of a Linux system.
const FILES: [&str; 3] = ["etc/X11/xorg.conf.d/00-keyboard.conf", "etc/vconsole.conf", "etc/default/keyboard"];

/// Looks for the layouts after the disks are ready, but only when the settings have none. The result
/// goes into the settings, so CranOS reads the files of a Linux system one time.
pub fn find_layouts() {
    if !system_config::keyboard_layouts().is_empty() {
        apply();
        return;
    }
    let found = (0..ext4::volume_count())
        .map(|vol| {
            let files = FILES.iter().filter_map(|file| {
                let bytes = ext4::read_file_all(&format!("vol{vol}:/{file}"), 64 * 1024).ok()?;
                Some(String::from_utf8_lossy(&bytes).into_owned())
            });
            let files: Vec<String> = files.collect();
            Layout::guess(&files.iter().map(String::as_str).collect::<Vec<_>>())
        })
        .find(|layouts| !layouts.is_empty());
    if let Some(layouts) = found {
        kprintln!("[keyboard] a Linux system on the disk uses the layouts {}", ids(&layouts));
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
    if chosen.is_empty() { vec![Layout::us()] } else { chosen }
}

/// The lock screen always offers the US layout. A person can have set the password with it.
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
    layouts.iter().map(|layout| layout.id()).collect::<Vec<_>>().join(",")
}
