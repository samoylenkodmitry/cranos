use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::compose_shell_files_hotpath::{
    resolve_disk_label_and_root_into, volume_display_name, write_volume_numbered_name_into,
    write_volume_root_into,
};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::SidebarRootsCursor;
use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::files_ui_total_volume_slots;
use cranos_runtime::sticks::Row as StickRow;
use cranos_shell::icons::Symbol;

use crate::read_later::read_later;
use crate::sticks;
use crate::ui::UiShared;

use super::super::requests::{Found, REQUEST, ask};

/// The disks of the sidebar.
#[derive(Clone, Copy, PartialEq)]
pub struct Disks {
    pub(in super::super) inside: [usize; 4],
    pub(in super::super) exfat: usize,
    pub(in super::super) iso: usize,
    pub(in super::super) sticks: u32,
}

/// Disks that CranOS has found.
pub fn disks(s: &UiShared) -> Disks {
    Disks {
        inside: [
            s.ext4_count,
            s.ntfs_count,
            crate::fat32::data_count(),
            s.esp_count.min(1),
        ],
        exfat: crate::exfat::volume_count(),
        iso: crate::iso9660::volume_count(),
        sticks: sticks::revision(),
    }
}

pub(in super::super) struct Volume {
    pub(in super::super) root: String,
    pub(in super::super) name: String,
    pub(in super::super) symbol: Symbol,
    pub(in super::super) eject: Option<String>,
}

/// Name of the volume `root`, like `vol0` or `esp0`. A volume without a known kind has the name "Disk".
pub fn volume_name(root: &str) -> &'static str {
    volume_display_name(root)
}

pub(in super::super) fn volumes(disks: Disks, sticks: Vec<StickRow>) -> Vec<Volume> {
    let [linux, windows, data, boot] = disks.inside;
    let mut out = Vec::with_capacity(
        files_ui_total_volume_slots(disks.inside, sticks.len())
            .saturating_add(disks.exfat)
            .saturating_add(disks.iso),
    );
    for (count, kind, symbol) in [
        (linux, "vol", Symbol::Drive),
        (windows, "ntfs", Symbol::Windows),
        (data, "data", Symbol::Box),
        (disks.exfat, "exfat", Symbol::Drive),
        (disks.iso, "iso", Symbol::Box),
        (boot, "esp", Symbol::Bolt),
    ] {
        let base = volume_name(kind);
        for index in 0..count {
            let mut name = String::with_capacity(base.len() + 8);
            write_volume_numbered_name_into(base, count, index, &mut name);
            let mut root = String::with_capacity(kind.len() + 8);
            write_volume_root_into(kind, index, &mut root);
            out.push(Volume {
                root,
                name,
                symbol,
                eject: None,
            });
        }
    }
    for row in sticks {
        let mut root = String::with_capacity(row.vol.len() + 4);
        write_volume_root_into(&row.vol, 0, &mut root);
        out.push(Volume {
            root,
            name: row.title,
            symbol: Symbol::Stick,
            eject: (!row.ends).then_some(row.vol),
        });
    }
    out.push(Volume {
        root: String::from("/ram"),
        name: String::from("Memory"),
        symbol: Symbol::Chip,
        eject: None,
    });
    out
}

/// The name and the folder of the volume `vol`, as the sidebar shows them.
pub fn disk_of(disks: Disks, vol: &str) -> (String, String) {
    let sticks = sticks::rows();
    let mut name = String::with_capacity(24);
    let mut root = String::with_capacity(vol.len() + 4);
    resolve_disk_label_and_root_into(disks.inside, &sticks, vol, &mut name, &mut root);
    (name, root)
}

/// Shows the first disk that has a readable folder. The window opens there after the start.
pub fn load_first(s: &mut UiShared) {
    // The person can open a folder before this.
    if !s.files.is_new() || REQUEST.lock().look.is_running() {
        return;
    }
    // A stick opens only for a person who asks for it.
    let inside = disks(s).inside;
    ask(s, async move {
        let first = || {
            let mut cursor = SidebarRootsCursor::new(inside);
            let mut buf = [0u8; 24];
            while let Some(root) = cursor.next_into(&mut buf) {
                if let Ok(entries) = crate::desktop::list_any_dir(root) {
                    return Some((String::from(root), entries));
                }
            }
            None
        };
        Found::First(read_later(first).await)
    });
}
