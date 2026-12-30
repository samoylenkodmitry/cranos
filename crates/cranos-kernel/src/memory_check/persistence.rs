use alloc::vec::Vec;

use cranos_boot_info::bad_memory::{self, BadPages, MAX_BYTES};
use cranos_runtime::kernel_wregs_gsp_nvbg_vrb_hotpath::{
    format_esp_path_stack, write_esp_path_into,
};

use crate::{fat32, kprintln};

pub(super) const TOLD: &str = "CRANMEMU.DAT";

fn with_esp_path<R>(file: &str, f: impl FnOnce(&str) -> R) -> R {
    if let Some(stack) = format_esp_path_stack(file) {
        return f(stack.as_str());
    }
    let mut fallback = alloc::string::String::with_capacity(16 + file.len());
    write_esp_path_into(&mut fallback, file);
    f(fallback.as_str())
}

pub(super) fn read_raw(file: &str) -> Option<Vec<u8>> {
    with_esp_path(file, |path| {
        fat32::read_file(path, MAX_BYTES + 1)
            .ok()
            .filter(|raw| !raw.is_empty())
    })
}

pub(super) fn pages_of(raw: Option<Vec<u8>>, modules: u64) -> Option<BadPages> {
    let raw = raw?;
    let list = BadPages::decode(&raw).filter(|list| list.modules() == modules);
    if list.is_none() {
        kprintln!(
            "[memory] the list of bad pages is damaged or belongs to other modules, so it starts again"
        );
    }
    list
}

pub(super) fn write_pages(file: &str, list: &BadPages) {
    let mut raw = [0; MAX_BYTES];
    let len = list.encode(&mut raw);
    match with_esp_path(file, |path| fat32::save(path, &raw[..len])) {
        Ok(()) => kprintln!(
            "[memory] saves {} pages in {} for the next start",
            list.pages(),
            file
        ),
        Err(error) => kprintln!("[memory] cannot save {}: {}", file, error),
    }
}

pub(super) fn pages(list: &BadPages) -> impl Iterator<Item = u64> {
    list.ranges()
        .iter()
        .flat_map(|range| (range.start()..range.end()).step_by(bad_memory::PAGE as usize))
}
