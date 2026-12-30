use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use cranos_runtime::app_model::{AppRecord, ContainerProfile, ContainerTarget};
use cranos_runtime::program_types::ProgramTypes;

use crate::sync::SpinMutex;

use super::super::discovery::{Found, find};
use super::build::list;

#[derive(Clone, Debug)]
pub(in crate::app_registry) struct RegistryCache {
    pub(in crate::app_registry) found: Option<Arc<Found>>,
    pub(in crate::app_registry) profiles: Vec<ContainerProfile>,
    pub(in crate::app_registry) apps: Vec<AppRecord>,
    pub(in crate::app_registry) win11_vm_available: bool,
    pub(in crate::app_registry) program_types: Vec<ProgramTypes>,
}

pub(in crate::app_registry) static CACHE: SpinMutex<RegistryCache> =
    SpinMutex::new(RegistryCache {
        found: None,
        profiles: Vec::new(),
        apps: Vec::new(),
        win11_vm_available: false,
        program_types: Vec::new(),
    });

pub(in crate::app_registry) fn discover_container_pairs(
    target: &ContainerTarget,
) -> Vec<(String, Vec<String>)> {
    if matches!(target, ContainerTarget::Assigned(_)) {
        return Vec::new();
    }
    known_images()
        .images
        .iter()
        .map(|img| (img.image.clone(), img.programs.clone()))
        .collect()
}

// The last look at the disks. A click reads no image again.
fn known_images() -> Arc<Found> {
    let known = CACHE.lock().found.as_ref().map(Arc::clone);
    known.unwrap_or_else(|| Arc::new(find()))
}

// Returns the start scripts of each image that can run Windows programs.
pub(in crate::app_registry) fn windows_images(
    target: &ContainerTarget,
) -> Vec<(String, Vec<String>)> {
    if matches!(target, ContainerTarget::Assigned(_)) {
        return Vec::new();
    }
    let found = known_images();
    found
        .images
        .iter()
        .chain(&found.installed)
        .filter(|img| img.runs_windows_programs)
        .map(|img| (img.image.clone(), img.programs.clone()))
        .collect()
}

fn show_arc(found: Arc<Found>) -> usize {
    let list = list(&found, &mut |image| {
        found.windows_images.iter().any(|known| known == image)
    });
    let programs = list.apps.len();
    *CACHE.lock() = RegistryCache {
        found: Some(found),
        ..list
    };
    programs
}

/// Shows a new look at the disks. Returns the number of programs.
pub fn show(found: Found) -> usize {
    show_arc(Arc::new(found))
}

/// Takes the changes of the settings and of the catalog over. The programs in the images and on the
/// Windows disks come from the last look at the disks. A new look starts and shows its result later.
pub fn refresh() {
    let known = CACHE.lock().found.as_ref().map(Arc::clone);
    show_arc(known.unwrap_or_else(|| Arc::new(find())));
    crate::disk_look::start();
}

pub(in crate::app_registry) fn look_first() {
    if CACHE.lock().found.is_none() && !crate::read_later::is_reading() {
        show(find());
    }
}
