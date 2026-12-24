//! Keyboard layouts of the desktop. The input queue uses the active one.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::keyboard::Layout;

use crate::sync::SpinMutex;
use crate::{ext4, input, kprintln, lock_screen, system_config};

/// Layouts of a Linux system on the disks of this computer.
static FOUND: SpinMutex<Vec<Layout>> = SpinMutex::new(Vec::new());

/// Files with the keyboard settings of a Linux system.
const FILES: [&str; 3] = ["etc/X11/xorg.conf.d/00-keyboard.conf", "etc/vconsole.conf", "etc/default/keyboard"];

/// Looks for the layouts after the disks are ready. The result stays out of the settings file, so a
/// change of the Linux system counts at the next start.
pub fn find_layouts() {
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
        *FOUND.lock() = layouts;
    }
    if is_found() {
        input::start_layouts(with_us(), true);
    } else {
        apply();
    }
}

/// Starts with the list of the settings file.
pub fn start() {
    input::start_layouts(with_us(), false);
}

/// The list comes from a Linux system on the disk, because the person chose none.
pub fn is_found() -> bool {
    system_config::keyboard_layouts().is_empty() && !FOUND.lock().is_empty()
}

/// Layouts that the person chose, or the ones of the Linux system, or the US layout.
pub fn layouts() -> Vec<Layout> {
    let chosen = system_config::keyboard_layouts();
    if !chosen.is_empty() {
        return chosen;
    }
    let found = FOUND.lock().clone();
    if found.is_empty() { vec![Layout::us()] } else { found }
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
