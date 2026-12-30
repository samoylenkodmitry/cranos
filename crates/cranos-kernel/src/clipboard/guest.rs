use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::clipboard::{MAX_ENTRY_BYTES, decode_bundle, encode_bundle_into};
use cranos_runtime::kernel_cranpose_clip_search_hotpath::clipboard_chunk_slice;
use cranos_runtime::surface::Binding;

use super::state::{CLIPBOARD, KernelClipboard, bump_revision};

/// Handles `HC_CLIPBOARD_PUT`: container -> CranOS (immediate, all Linux MIME types preserved).
pub fn guest_put_bundle(binding: Binding, raw_wire: &[u8]) -> Result<u64, &'static str> {
    if raw_wire.is_empty() || raw_wire.len() > MAX_ENTRY_BYTES {
        return Err("clipboard bundle out of bounds");
    }
    let offerings = decode_bundle(raw_wire)?;
    let now = crate::cpu::now_nanos();
    let generation = {
        let mut st = CLIPBOARD.lock();
        let idx = st.slot_index(binding);
        let source = idx
            .map(|i| st.containers[i].label.clone())
            .unwrap_or_else(|| String::from("Container"));
        let generation =
            st.history
                .push_offerings(source, Some(binding.surface), now, offerings)?;
        if let Some(i) = idx {
            let slot = &mut st.containers[i];
            slot.gate.note_exported(generation);
            slot.cached_gen = 0;
            slot.cached_wire.clear();
        }
        generation
    };
    bump_revision();
    Ok(generation)
}

/// Handles `HC_CLIPBOARD_POLL`: returns `Some((generation, wire_len))` only when a host
/// clipboard entry is approved for `binding` (automatically under `Auto`, or after explicit
/// user approval under `Manual`).
pub fn guest_poll(binding: Binding) -> Option<(u64, usize)> {
    let mut st = CLIPBOARD.lock();
    let idx = st.slot_index(binding)?;
    let KernelClipboard {
        history,
        containers,
    } = &mut *st;
    let host_gen = history.current_generation();
    let slot = &mut containers[idx];
    let pending_gen = slot.gate.pending_delivery(host_gen)?;
    if slot.cached_gen != pending_gen || slot.cached_wire.is_empty() {
        let entry = history
            .entries()
            .iter()
            .find(|e| e.generation == pending_gen)?;
        encode_bundle_into(&entry.offerings, &mut slot.cached_wire).ok()?;
        slot.cached_gen = pending_gen;
    }
    Some((pending_gen, slot.cached_wire.len()))
}

/// Handles `HC_CLIPBOARD_GET`: streams chunks of the approved `CLP1` bundle into guest RAM,
/// or marks delivery complete when `offset == usize::MAX`.
pub fn guest_read_chunk(binding: Binding, offset: usize, max_len: usize) -> Option<Vec<u8>> {
    let mut st = CLIPBOARD.lock();
    let slot = st.slot_mut(binding)?;
    if offset == usize::MAX {
        let done_gen = slot.cached_gen;
        slot.gate.mark_delivered(done_gen);
        slot.cached_gen = 0;
        slot.cached_wire.clear();
        drop(st);
        bump_revision();
        return Some(Vec::new());
    }
    if slot.cached_gen == 0 {
        return None;
    }
    clipboard_chunk_slice(&slot.cached_wire, offset, max_len).map(<[u8]>::to_vec)
}
