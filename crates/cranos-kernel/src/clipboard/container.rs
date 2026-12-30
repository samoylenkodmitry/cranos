use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::clipboard::{ClipboardPolicy, ContainerClipboardGate};
use cranos_runtime::surface::Binding;

use super::state::{CLIPBOARD, ContainerSlot, bump_revision};

/// Registers a newly opened Linux container surface with its configured [`ClipboardPolicy`].
pub fn register_container(binding: Binding, label: String, policy: ClipboardPolicy) {
    let mut st = CLIPBOARD.lock();
    if let Some(slot) = st.slot_mut(binding) {
        slot.label = label;
        slot.gate = ContainerClipboardGate::new(policy);
        slot.cached_gen = 0;
        slot.cached_wire.clear();
    } else {
        st.containers.push(ContainerSlot {
            binding,
            label,
            gate: ContainerClipboardGate::new(policy),
            cached_gen: 0,
            cached_wire: Vec::new(),
        });
    }
    drop(st);
    bump_revision();
}

/// Removes clipboard policy and in-flight buffers when a container closes.
pub fn unregister_container(binding: Binding) {
    let mut st = CLIPBOARD.lock();
    let before = st.containers.len();
    st.containers.retain(|c| c.binding != binding);
    let changed = st.containers.len() != before;
    drop(st);
    if changed {
        bump_revision();
    }
}

/// Approves the current host clipboard entry for delivery into `binding`. `shown` is the entry
/// on the screen at the click. Another current entry needs a new click.
pub fn approve_container(
    binding: Binding,
    shown: Option<u64>,
) -> Result<(u64, String), &'static str> {
    let mut st = CLIPBOARD.lock();
    let host_gen = st.history.current_generation();
    let slot = st.slot_mut(binding).ok_or("Container is not running")?;
    slot.gate.approve(shown.unwrap_or(host_gen), host_gen)?;
    slot.cached_gen = 0;
    slot.cached_wire.clear();
    let label = slot.label.clone();
    drop(st);
    bump_revision();
    Ok((host_gen, label))
}

/// Switches a running container's live clipboard policy (`Manual` vs `Auto`).
pub fn set_container_policy(binding: Binding, policy: ClipboardPolicy) -> Option<String> {
    let mut st = CLIPBOARD.lock();
    let slot = st.slot_mut(binding)?;
    slot.gate.set_policy(policy);
    slot.cached_gen = 0;
    slot.cached_wire.clear();
    let label = slot.label.clone();
    drop(st);
    bump_revision();
    Some(label)
}

/// Toggles a running container's live clipboard policy between `Manual` and `Auto`.
pub fn toggle_container_policy(binding: Binding) -> Option<(ClipboardPolicy, String)> {
    let mut st = CLIPBOARD.lock();
    let slot = st.slot_mut(binding)?;
    let next = match slot.gate.policy {
        ClipboardPolicy::Manual => ClipboardPolicy::Auto,
        ClipboardPolicy::Auto => ClipboardPolicy::Manual,
    };
    slot.gate.set_policy(next);
    slot.cached_gen = 0;
    slot.cached_wire.clear();
    let label = slot.label.clone();
    drop(st);
    bump_revision();
    Some((next, label))
}
