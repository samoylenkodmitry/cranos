use alloc::string::String;
use cranos_runtime::linux_app::Entry;

use super::cache::{get_snapshot, get_snapshot_for_slot};

/// Tells the person why a program starts new.
pub fn tell_unreadable(slot: &str) {
    let mut msg = String::with_capacity(96);
    msg.push_str("CranOS cannot read the saved memory of ");
    if program_label_into(slot, &mut msg) {
        msg.push_str(". It starts new.");
        tell(msg);
    }
}

/// Tells the person why a program starts new. The message comes before the first window of the program.
pub fn tell_closed(slot: &str) {
    let mut msg = String::with_capacity(144);
    msg.push_str("CranOS cannot open the saved memory of ");
    let label_start = msg.len();
    if !program_label_into(slot, &mut msg) {
        return;
    }
    let catalog = crate::live_window::catalog();
    let has_home = catalog
        .iter()
        .filter(|entry| crate::session_end::memory_name(entry) == slot)
        .any(Entry::has_persistent_home);
    let label_end = msg.len();
    msg.push_str(". ");
    msg.extend_from_within(label_start..label_end);
    msg.push_str(" starts new.");
    if has_home {
        msg.push_str(" Its files in the home are there.");
    }
    tell(msg);
}

/// The copy of `slot` left the disk for a newer one. A copy in the RAM still exists until a restart.
pub fn tell_removed(slot: &str) {
    if slot == cranos_runtime::linux_base::KEY && get_snapshot(slot).is_none() {
        crate::svm::linux_base::request();
        return;
    }
    if get_snapshot_for_slot(slot).is_none() {
        let mut msg = String::with_capacity(96);
        msg.push_str("The disk was not large enough to keep ");
        if program_label_into(slot, &mut msg) {
            msg.push_str(". It starts new next time.");
            tell(msg);
        }
    }
}

/// Tells the person why a program starts new.
pub fn tell_lost_card(slot: &str) {
    let mut msg = String::with_capacity(96);
    msg.push_str("CranOS could not keep the picture memory of ");
    if program_label_into(slot, &mut msg) {
        msg.push_str(". It starts new.");
        tell(msg);
    }
}

pub(super) fn tell(text: String) {
    crate::kprintln!("[vm-snapshot] {text}");
    crate::zygote_bridge::set_notice(text);
}

pub(super) fn program_label_into(key: &str, out: &mut String) -> bool {
    let catalog = crate::live_window::catalog();
    let start = out.len();
    for entry in catalog.iter() {
        if crate::session_end::memory_name(entry) == key {
            if out.len() > start {
                out.push_str(", ");
            }
            out.push_str(&entry.label);
        }
    }
    out.len() > start
}

/// The name of the program for a person. A template of a container has none.
pub fn program_label(key: &str) -> Option<String> {
    let mut out = String::new();
    program_label_into(key, &mut out).then_some(out)
}
