use alloc::string::String;
use alloc::vec::Vec;
use core::num::NonZeroU64;

use cranos_runtime::venus_bridge::VenusBridge;

use crate::sync::SpinMutex;

use super::super::state::{ServiceState, lock_state_ro};

static CONTAINERS: SpinMutex<Vec<String>> = SpinMutex::new(Vec::new());
pub(in crate::gpu_bridge) static READY_SHADERS: SpinMutex<Vec<(NonZeroU64, Vec<u8>)>> =
    SpinMutex::new(Vec::new());

pub(super) fn container_number(name: &str) -> Option<NonZeroU64> {
    let mut names = CONTAINERS.lock();
    let place = names
        .iter()
        .position(|known| known == name)
        .unwrap_or_else(|| {
            names.push(String::from(name));
            names.len() - 1
        });
    NonZeroU64::new(place as u64 + 1)
}

/// Forgets the numbers of all other containers.
pub fn retain_containers(keeps: impl Fn(&str) -> bool) {
    CONTAINERS
        .lock()
        .iter_mut()
        .filter(|name| !keeps(name))
        .for_each(String::clear);
}

/// The compiled shaders that a container left in the service.
pub fn take_ready_shaders() -> Option<(String, Vec<u8>)> {
    let (number, set) = READY_SHADERS.lock().pop()?;
    let names = CONTAINERS.lock();
    let name = usize::try_from(number.get() - 1)
        .ok()
        .and_then(|place| names.get(place));
    // A container that is gone has an empty name.
    Some((name.cloned().unwrap_or_default(), set))
}

/// A container runs or its compiled shaders are on their way. A service that ends sends them first.
pub fn waits_for_shaders() -> bool {
    let comes = matches!(&*lock_state_ro(), ServiceState::Active(svc)
        if svc.service_vm_alive && svc.failed.is_none()
            && svc.bridge.as_ref().is_some_and(VenusBridge::waits_for_shaders));
    comes || !READY_SHADERS.lock().is_empty()
}
