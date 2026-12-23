//! Kernel-side multi-MIME Clipboard Manager & per-container transfer policy bridge.
//!
//! - Container -> CranOS copies arrive immediately via `HC_CLIPBOARD_PUT` (`CLP1` bundle)
//!   preserving all Linux MIME offerings (`text/plain;charset=utf-8`, `text/html`, `image/png`,
//!   `text/uri-list`, custom binary types) and immediately become readable by native CranOS UI
//!   (including `cranpose_ui::clipboard_session::PlatformClipboard`).
//! - CranOS -> Container transfers are gated per live container [`Binding`] by
//!   [`ContainerClipboardGate`]:
//!   - `Manual` (default): held until the user clicks **Paste Clip** on the container window
//!     header or **Send to Container** in the top-bar Clipboard Manager.
//!   - `Auto` (`+clip=auto` or live toggle): automatically exposed on `HC_CLIPBOARD_POLL`.

use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::clipboard::{
    ClipboardHistory, ClipboardPolicy, ContainerClipboardGate, MAX_ENTRY_BYTES, decode_bundle,
    encode_bundle,
};
use cranos_runtime::surface::Binding;

use crate::sync::SpinMutex;

/// Snapshot of one clipboard history item for CranOS desktop UI.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClipboardEntrySummary {
    pub generation: u64,
    pub source: String,
    pub mime_summary: String,
    pub mime_types: Vec<String>,
    pub preview: String,
    pub total_bytes: usize,
    pub has_text: bool,
}

/// Snapshot of clipboard state for the active container header bar & top-bar Clipboard Manager.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClipboardUiSnapshot {
    pub current_gen: u64,
    pub current_preview: String,
    pub current_mimes: String,
    pub entry_count: usize,
    pub entries: Vec<ClipboardEntrySummary>,
    pub focused_binding: Option<Binding>,
    pub focused_label: String,
    pub focused_policy: ClipboardPolicy,
    pub focused_needs_approval: bool,
}

struct ContainerSlot {
    binding: Binding,
    label: String,
    gate: ContainerClipboardGate,
    cached_gen: u64,
    cached_wire: Vec<u8>,
}

struct KernelClipboard {
    history: ClipboardHistory,
    containers: Vec<ContainerSlot>,
}

impl KernelClipboard {
    const fn new() -> Self {
        Self {
            history: ClipboardHistory::new(),
            containers: Vec::new(),
        }
    }

    fn slot_mut(&mut self, binding: Binding) -> Option<&mut ContainerSlot> {
        self.containers.iter_mut().find(|c| c.binding == binding)
    }

    fn slot(&self, binding: Binding) -> Option<&ContainerSlot> {
        self.containers.iter().find(|c| c.binding == binding)
    }
}

static CLIPBOARD: SpinMutex<KernelClipboard> = SpinMutex::new(KernelClipboard::new());
static REVISION: AtomicU64 = AtomicU64::new(0);

fn bump_revision() {
    REVISION.fetch_add(1, Ordering::Release);
    crate::smp::wake_bsp();
}

/// Monotonic revision bumped on every clipboard or container policy change.
pub fn revision() -> u64 {
    REVISION.load(Ordering::Acquire)
}

/// Registers a newly opened Linux container surface with its configured [`ClipboardPolicy`].
pub fn register_container(binding: Binding, label: String, policy: ClipboardPolicy) {
    let mut st = CLIPBOARD.lock();
    st.containers.retain(|c| c.binding != binding);
    st.containers.push(ContainerSlot {
        binding,
        label,
        gate: ContainerClipboardGate::new(policy),
        cached_gen: 0,
        cached_wire: Vec::new(),
    });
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

/// Handles `HC_CLIPBOARD_PUT`: container -> CranOS (immediate, all Linux MIME types preserved).
pub fn guest_put_bundle(binding: Binding, raw_wire: &[u8]) -> Result<u64, &'static str> {
    if raw_wire.is_empty() || raw_wire.len() > MAX_ENTRY_BYTES {
        return Err("clipboard bundle out of bounds");
    }
    let offerings = decode_bundle(raw_wire)?;
    let now = crate::cpu::now_nanos();
    let generation = {
        let mut st = CLIPBOARD.lock();
        let source = st
            .slot(binding)
            .map(|c| c.label.clone())
            .unwrap_or_else(|| String::from("Container"));
        let generation =
            st.history
                .push_offerings(source, Some(binding.surface), now, offerings)?;
        if let Some(slot) = st.slot_mut(binding) {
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
    let host_gen = st.history.current_generation();
    let pending_gen = st.slot(binding)?.gate.pending_delivery(host_gen)?;
    let needs_encode = st
        .slot(binding)
        .is_some_and(|s| s.cached_gen != pending_gen || s.cached_wire.is_empty());
    if needs_encode {
        let wire = st
            .history
            .entries()
            .iter()
            .find(|e| e.generation == pending_gen)
            .and_then(|e| encode_bundle(&e.offerings).ok())?;
        let slot = st.slot_mut(binding)?;
        slot.cached_gen = pending_gen;
        slot.cached_wire = wire;
    }
    let len = st.slot(binding)?.cached_wire.len();
    Some((pending_gen, len))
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
    if slot.cached_gen == 0 || offset > slot.cached_wire.len() {
        return None;
    }
    let end = offset.saturating_add(max_len).min(slot.cached_wire.len());
    Some(slot.cached_wire[offset..end].to_vec())
}

/// Sets plain UTF-8 text on CranOS's clipboard (e.g. from native Cranpose `Ctrl+C` or HTTP API).
pub fn set_host_text(source: &str, text: &str) -> Result<u64, &'static str> {
    let now = crate::cpu::now_nanos();
    let generation = CLIPBOARD
        .lock()
        .history
        .set_text(String::from(source), now, text)?;
    bump_revision();
    Ok(generation)
}

/// Sets a lossless `image/png` entry on CranOS's unified clipboard (e.g. from native `cranshot`).
pub fn set_host_png(source: &str, png_bytes: Vec<u8>) -> Result<u64, &'static str> {
    if png_bytes.is_empty() || png_bytes.len() > MAX_ENTRY_BYTES {
        return Err("clipboard PNG out of bounds");
    }
    let now = crate::cpu::now_nanos();
    let offerings = alloc::vec![cranos_runtime::clipboard::MimeOffering {
        mime: String::from("image/png"),
        data: png_bytes,
    }];
    let generation = CLIPBOARD
        .lock()
        .history
        .push_offerings(String::from(source), None, now, offerings)?;
    bump_revision();
    Ok(generation)
}

/// Returns the current primary UTF-8 text on CranOS's clipboard, if any.
pub fn current_text() -> Option<String> {
    CLIPBOARD
        .lock()
        .history
        .current()
        .and_then(|e| e.primary_text().map(String::from))
}

/// Approves the current host clipboard entry for delivery into `binding`. `shown` is the entry
/// on the screen at the click. Another current entry needs a new click.
pub fn approve_container(binding: Binding, shown: Option<u64>) -> Result<(u64, String), &'static str> {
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

/// Promotes an older history entry to be the active clipboard entry.
pub fn select_history(generation: u64) -> Option<u64> {
    let now = crate::cpu::now_nanos();
    let new_gen = CLIPBOARD.lock().history.select_generation(generation, now)?;
    bump_revision();
    Some(new_gen)
}

/// Removes one entry from clipboard history.
pub fn remove_history(generation: u64) -> bool {
    let removed = CLIPBOARD.lock().history.remove(generation);
    if removed {
        bump_revision();
    }
    removed
}

/// Clears all clipboard history entries.
pub fn clear_history() {
    let mut st = CLIPBOARD.lock();
    st.history.clear();
    for slot in &mut st.containers {
        slot.cached_gen = 0;
        slot.cached_wire.clear();
    }
    drop(st);
    bump_revision();
}

/// Builds a lightweight snapshot for the top bar, Clipboard Manager popover, and container header.
pub fn ui_snapshot(focused_guest: Option<Binding>) -> ClipboardUiSnapshot {
    let st = CLIPBOARD.lock();
    let current_gen = st.history.current_generation();
    let (current_preview, current_mimes) = st.history.current().map_or_else(
        || (String::new(), String::new()),
        |e| (e.preview(36), e.mime_summary()),
    );
    let entries: Vec<ClipboardEntrySummary> = st
        .history
        .entries()
        .iter()
        .map(|e| ClipboardEntrySummary {
            generation: e.generation,
            source: e.source.clone(),
            mime_summary: e.mime_summary(),
            mime_types: e.offerings.iter().map(|o| o.mime.clone()).collect(),
            preview: e.preview(64),
            total_bytes: e.total_bytes(),
            has_text: e.primary_text().is_some(),
        })
        .collect();
    let (focused_binding, focused_label, focused_policy, focused_needs_approval) = focused_guest
        .and_then(|b| st.slot(b))
        .map_or_else(
            || (None, String::new(), ClipboardPolicy::Manual, false),
            |s| {
                (
                    Some(s.binding),
                    s.label.clone(),
                    s.gate.policy,
                    s.gate.needs_manual_approval(current_gen),
                )
            },
        );
    ClipboardUiSnapshot {
        current_gen,
        current_preview,
        current_mimes,
        entry_count: entries.len(),
        entries,
        focused_binding,
        focused_label,
        focused_policy,
        focused_needs_approval,
    }
}

/// Diagnostic & management JSON for `GET /clipboard`.
pub fn status_json() -> String {
    let st = CLIPBOARD.lock();
    let current_gen = st.history.current_generation();
    let entries: Vec<serde_json::Value> = st
        .history
        .entries()
        .iter()
        .map(|e| {
            let mimes: Vec<serde_json::Value> = e
                .offerings
                .iter()
                .map(|o| {
                    serde_json::json!({
                        "mime": o.mime,
                        "bytes": o.data.len(),
                    })
                })
                .collect();
            serde_json::json!({
                "generation": e.generation,
                "source": e.source,
                "preview": e.preview(80),
                "total_bytes": e.total_bytes(),
                "offerings": mimes,
            })
        })
        .collect();
    let containers: Vec<serde_json::Value> = st
        .containers
        .iter()
        .map(|c| {
            serde_json::json!({
                "surface": c.binding.surface,
                "label": c.label,
                "policy": c.gate.policy.as_str(),
                "approved_gen": c.gate.approved_gen,
                "delivered_gen": c.gate.last_delivered_gen,
                "needs_approval": c.gate.needs_manual_approval(current_gen),
            })
        })
        .collect();
    serde_json::json!({
        "current_gen": current_gen,
        "text": st.history.current().and_then(|e| e.primary_text()),
        "entries": entries,
        "containers": containers,
    })
    .to_string()
}

/// Cranpose `PlatformClipboard` adapter bridging every native CranOS widget (`Ctrl+C`/`Ctrl+V`)
/// directly to the shared multi-MIME [`CLIPBOARD`].
struct CranosPlatformClipboard;

impl cranpose_ui::clipboard_session::PlatformClipboard for CranosPlatformClipboard {
    fn write_text(&self, text: &str) {
        let _ = set_host_text("CranOS", text);
    }

    fn read_text(&self) -> Option<String> {
        current_text()
    }
}

/// Installs [`CranosPlatformClipboard`] on the active Cranpose `AppContext`.
pub fn install_cranpose_clipboard() {
    cranpose_ui::clipboard_session::set_platform_clipboard(Rc::new(CranosPlatformClipboard));
}
