//! Independent Linux sessions share a foreground viewport. Only the desktop thread
//! consumes pixels. Dropping the producer retires its input and pending frame.
use crate::desktop::{AppId, DesktopState, TITLE_BAR_H};
use crate::desktop_apps::{DeBtn, DeCheckbox, de_txt};
use crate::input::{InputEvent, KeyCode};
use crate::sync::{SpinMutex, SpinMutexGuard};
use crate::{cpu, ui::UiShared};
use cranos_runtime::linux_app;
use cranos_runtime::render::{Backend, Stats};
use cranos_runtime::surface::{BUTTON, Binding, CTL, Channel, FOCUS, KEY, MOTION, RESIZE, WHEEL};

/// Height of the persistent in-container app icon launcher bar inside `GuestView` (`#14`).
pub const CONTAINER_BAR_H: f32 = 34.0;
use cranos_runtime::system_config::{BootApp, container_key};
use cranpose::prelude::*;
use cranpose_ui::ImageBitmap;
use alloc::collections::VecDeque;
use alloc::sync::Arc;

static CATALOG: SpinMutex<Option<Arc<[linux_app::Entry]>>> = SpinMutex::new(None);

pub fn restore_catalog() {
    let Ok(data) = crate::fat32::read_file("/esp/EFI/cranos/LINUX.CFG", linux_app::MAX_BYTES + 1)
    else {
        return;
    };
    match linux_app::parse(&data) {
        Ok(entries) => {
            *CATALOG.lock() = Some(Arc::from(entries));
        }
        Err(reason) => crate::kprintln!("[guest] {reason}"),
    }
}

pub fn catalog() -> Arc<[linux_app::Entry]> {
    CATALOG
        .lock()
        .as_ref()
        .map(Arc::clone)
        .unwrap_or_else(|| Arc::from(Vec::new()))
}

/// Atomically persists a validated Linux container catalog to `/esp/EFI/cranos/LINUX.CFG`
/// and updates the live in-memory catalog immediately without requiring a reboot.
pub fn save_catalog_edit(
    entries: Vec<linux_app::Entry>,
    removed_index: Option<usize>,
) -> Result<Arc<[linux_app::Entry]>, String> {
    if let Some(rm) = removed_index
        && is_app_running(rm)
    {
        return Err(String::from(
            "Stop the running container before removing it from LINUX.CFG",
        ));
    }
    let formatted = linux_app::format_catalog(&entries).map_err(String::from)?;
    crate::fat32::write_file_safe("/esp/EFI/cranos/LINUX.CFG", formatted.as_bytes())
        .map_err(|e| format!("ESP LINUX.CFG write failed: {e}"))?;
    let next: Arc<[linux_app::Entry]> = Arc::from(entries);
    *CATALOG.lock() = Some(Arc::clone(&next));
    if let Some(rm) = removed_index {
        let mut slots = windows();
        for w in &mut slots.items {
            if let Some(app_idx) = w.app
                && app_idx > rm
            {
                w.app = Some(app_idx - 1);
            }
        }
    }
    Ok(next)
}

pub fn is_app_running(index: usize) -> bool {
    windows().items.iter().any(|w| w.app == Some(index))
}

/// Returns the foreground-most active [`Binding`] for catalog entry `index`, if running.
pub fn running_binding_for_app(index: usize) -> Option<Binding> {
    windows()
        .items
        .iter()
        .rev()
        .find(|w| w.app == Some(index))
        .map(|w| w.channel.id)
}

/// Sentinel `total_len` returned over `HC_OPEN_INBOX_POLL` for zero-copy live VFS grant paths.
pub const OPEN_INBOX_DIRECT_PATH_SENTINEL: u32 = u32::MAX;

enum OpenInboxItem {
    Copied { name: String, bytes: Vec<u8> },
    DirectPath(String),
}

/// Polls the live open-file inbox for `id`, marking this surface as inbox-capable and
/// recording whether the guest supports live `/grants` paths (`caps & 1 != 0`).
pub fn poll_open_inbox_meta(id: Binding, caps: u64) -> Option<(String, u32)> {
    let mut slot = windows();
    let w = slot.find(id)?;
    w.inbox_supported = true;
    if (caps & 1) != 0 {
        w.live_grants_supported = true;
    }
    w.open_inbox.front().map(|item| match item {
        OpenInboxItem::Copied { name, bytes } => (name.clone(), bytes.len() as u32),
        OpenInboxItem::DirectPath(path) => (path.clone(), OPEN_INBOX_DIRECT_PATH_SENTINEL),
    })
}

/// Reads the next chunk of the head live open-file inbox item for `id`, popping it on completion
/// or when `offset == usize::MAX` (guest abort, direct-path ack, or 0-byte acknowledgement).
pub fn read_open_inbox_chunk(id: Binding, offset: usize, max_len: usize) -> Option<(Vec<u8>, bool)> {
    let mut slot = windows();
    let w = slot.find(id)?;
    if offset == usize::MAX {
        w.open_inbox.pop_front();
        return Some((Vec::new(), true));
    }
    let OpenInboxItem::Copied { bytes, .. } = w.open_inbox.front()? else {
        w.open_inbox.pop_front();
        return Some((Vec::new(), true));
    };
    let total = bytes.len();
    if offset >= total {
        w.open_inbox.pop_front();
        return Some((Vec::new(), true));
    }
    let end = offset.saturating_add(max_len).min(total);
    let chunk = bytes[offset..end].to_vec();
    let done = end >= total;
    if done {
        w.open_inbox.pop_front();
    }
    Some((chunk, done))
}

fn push_inbox_item(app_index: usize, require_live_grants: bool, item: OpenInboxItem) -> Result<Binding, OpenInboxItem> {
    let binding = {
        let mut slot = windows();
        let Some(pos) = slot.items.iter().rposition(|w| {
            w.app == Some(app_index)
                && w.inbox_supported
                && (!require_live_grants || w.live_grants_supported)
                && w.open_inbox.len() < 4
        }) else {
            return Err(item);
        };
        let last = slot.items.len() - 1;
        if pos != last {
            slot.blur();
            let mut target = slot.items.remove(pos);
            target.opening = true;
            target.drawn = 0;
            target.open_inbox.push_back(item);
            let binding = target.channel.id;
            slot.items.push(target);
            slot.menu = false;
            binding
        } else {
            let was_menu = slot.menu;
            slot.menu = false;
            let target = &mut slot.items[pos];
            target.open_inbox.push_back(item);
            if was_menu {
                target.opening = true;
                target.drawn = 0;
            }
            target.channel.id
        }
    };
    crate::gpu_bridge::wake_smp_client_vcpu();
    Ok(binding)
}

/// Mints a zero-copy live VFS grant (`/grants/<id>/<name>`) and delivers it directly to
/// an already-running grant-capable container for `app_index` (works for any file size and directories).
pub fn deliver_open_grant_to_running(
    app_index: usize,
    host_path: &str,
    is_dir: bool,
) -> Result<(Binding, String), String> {
    let binding = {
        let slot = windows();
        slot.items
            .iter()
            .rev()
            .find(|w| {
                w.app == Some(app_index)
                    && w.inbox_supported
                    && w.live_grants_supported
                    && w.open_inbox.len() < 4
            })
            .map(|w| w.channel.id)
    }
    .ok_or_else(|| String::from("no running live-grant container"))?;
    let grant_path = crate::vfs_ro::add_live_grant(binding, host_path, is_dir)?;
    match push_inbox_item(app_index, true, OpenInboxItem::DirectPath(grant_path.clone())) {
        Ok(b) => Ok((b, grant_path)),
        Err(_) => Err(String::from("running container closed before delivery")),
    }
}

/// Delivers an open-file payload directly to an already-running inbox-capable container for
/// `app_index` (<50 ms new tab in Chrome) instead of cold-booting a duplicate Linux VM.
pub fn deliver_open_file_to_running(
    app_index: usize,
    rel_path: &str,
    bytes: Vec<u8>,
) -> Result<Binding, Vec<u8>> {
    let name = rel_path.strip_prefix("open/").unwrap_or(rel_path);
    if name.is_empty() || name.len() > 96 || name.contains('/') {
        return Err(bytes);
    }
    match push_inbox_item(
        app_index,
        false,
        OpenInboxItem::Copied {
            name: String::from(name),
            bytes,
        },
    ) {
        Ok(b) => Ok(b),
        Err(OpenInboxItem::Copied { bytes, .. }) => Err(bytes),
        Err(OpenInboxItem::DirectPath(_)) => Err(Vec::new()),
    }
}

struct Windows {
    // Last entry owns the desktop viewport. The other channels keep only
    // their last displayed image and the newest pending frame.
    items: Vec<Window>,
    menu: bool,
    closed: Option<String>,
}

static WINDOWS: SpinMutex<Windows> = SpinMutex::new(Windows {
    items: Vec::new(),
    menu: false,
    closed: None,
});

struct Window {
    saved: bool,
    app: Option<usize>,
    channel: Channel,
    front: Option<ImageBitmap>,
    raw_rgba: Option<Vec<u8>>,
    front_seq: u64,
    size: (u32, u32),
    viewport: (u32, u32),
    opening: bool,
    origin: Option<(u32, u32)>,
    focused: bool,
    modifiers: [bool; 3],
    idle_until: u64,
    active_until: u64,
    seq: u64,
    drawn: u64,
    presented: u64,
    input_ns: Option<u64>,
    latency_us: u64,
    input_frames: u64,
    last_tick: u64,
    max_tick_us: u64,
    gpu_imports: u64,
    cpu_imports: u64,
    venus_imports: u64,
    fast_blits: u64,
    import_us: u64,
    render: Option<(Backend, Stats)>,
    inbox_supported: bool,
    live_grants_supported: bool,
    shared_title: Option<String>,
    open_inbox: VecDeque<OpenInboxItem>,
}

fn windows() -> SpinMutexGuard<'static, Windows> {
    WINDOWS.lock()
}

impl Window {
    fn is_app_window(&self) -> bool {
        self.app.is_some() || self.shared_title.is_some()
    }

    fn focus(&mut self, focused: bool, now: u64) {
        if self.focused == focused { return; }
        self.focused = focused;
        self.modifiers = [false; 3];
        let id = self.channel.id;
        if id.instance != 0 {
            self.channel.push(id, FOCUS, focused as u32, 0, now);
        }
    }
}

impl Windows {
    fn find(&mut self, id: Binding) -> Option<&mut Window> {
        self.items.iter_mut().find(|w| w.channel.id == id)
    }

    fn blur(&mut self) {
        if let Some(w) = self.items.last_mut() {
            w.focus(false, cpu::now_nanos());
        }
    }
}

/// A zero target toggles the session picker. A stale action cannot switch
/// a replacement surface or revive a cancelled instance.
pub fn select(from: u64, to: u64) -> bool {
    let mut slots = windows();
    let Some(w) = slots.items.last() else { return false };
    if w.channel.id.surface != from || !w.is_app_window() { return false; }
    if to == 0 {
        slots.blur();
        slots.menu = !slots.menu;
        if !slots.menu
            && let Some(cur) = slots.items.last_mut()
        {
            cur.drawn = 0;
        }
    } else {
        let Some(i) = slots.items.iter().position(|w| w.channel.id.surface == to) else { return false };
        slots.blur();
        let mut next = slots.items.remove(i);
        next.opening = true;
        next.drawn = 0;
        slots.items.push(next);
        slots.menu = false;
    }
    true
}

pub fn has_apps() -> bool {
    windows().items.last().is_some_and(Window::is_app_window)
}

/// Brings an existing live guest surface (e.g. a shared Zygote group host) to the foreground.
pub fn focus_surface(target_surface: u64) -> bool {
    let mut slots = windows();
    let Some(i) = slots.items.iter().position(|w| w.channel.id.surface == target_surface) else {
        return false;
    };
    slots.blur();
    let mut next = slots.items.remove(i);
    next.opening = true;
    next.drawn = 0;
    slots.items.push(next);
    slots.menu = false;
    true
}

/// Metadata for one live Linux or remote window surface, keyed by its monotonic [`Binding`].
#[derive(Clone, Debug)]
pub struct LiveSurfaceInfo {
    pub binding: Binding,
    pub title: String,
    pub app_index: Option<usize>,
    pub saved: bool,
    pub size: (u32, u32),
}

/// Result of reading one isolated live window surface by its generation-checked [`Binding`].
pub enum LiveSurfaceCapture {
    Missing,
    Unchanged,
    Ready {
        seq: u64,
        width: u32,
        height: u32,
        bitmap: ImageBitmap,
    },
}

/// Lists all active live guest surfaces in front-to-back order (foreground first) with their
/// individual `Binding` identities so distinct apps are never conflated under `AppId::Guest`.
pub fn list_live_surfaces() -> Vec<LiveSurfaceInfo> {
    let slot = windows();
    slot.items
        .iter()
        .rev()
        .map(|w| {
            let title = if w.channel.id.instance == 0 {
                String::from("Remote display")
            } else {
                let cat = catalog();
                w.app
                    .and_then(|i| cat.get(i))
                    .map_or_else(|| String::from("Linux"), |a| a.label.clone())
            };
            LiveSurfaceInfo {
                binding: w.channel.id,
                title,
                app_index: w.app,
                saved: w.saved,
                size: w.size,
            }
        })
        .collect()
}

/// Brings the live surface identified by `binding` to the foreground of the guest viewport.
/// Returns `false` if the surface was closed or its binding is stale.
pub fn focus_live_surface(binding: Binding) -> bool {
    let mut slot = windows();
    let Some(i) = slot.items.iter().position(|w| w.channel.id == binding) else {
        return false;
    };
    let last = slot.items.len() - 1;
    if i != last {
        slot.blur();
        let mut next = slot.items.remove(i);
        next.opening = true;
        next.drawn = 0;
        slot.items.push(next);
    } else {
        let was_menu = slot.menu;
        if let Some(w) = slot.items.last_mut() {
            w.opening = true;
            if was_menu {
                w.drawn = 0;
            }
        }
    }
    slot.menu = false;
    true
}

/// Returns an `Arc`-cloned isolated RGBA8 `ImageBitmap` for `binding` if its frame sequence
/// exceeds `after_seq`, preventing overlapping windows from leaking pixels into lifted VR panels.
pub fn capture_live_surface(binding: Binding, after_seq: u64) -> LiveSurfaceCapture {
    let stale_raw = {
        let slot = windows();
        let Some(w) = slot.items.iter().find(|w| w.channel.id == binding) else {
            return LiveSurfaceCapture::Missing;
        };
        if w.seq == 0 || w.size.0 == 0 || w.size.1 == 0 {
            return LiveSurfaceCapture::Unchanged;
        }
        if w.seq <= after_seq {
            return LiveSurfaceCapture::Unchanged;
        }
        if w.front_seq == w.seq
            && let Some(bitmap) = w.front.clone()
        {
            return LiveSurfaceCapture::Ready {
                seq: w.seq,
                width: w.size.0,
                height: w.size.1,
                bitmap,
            };
        }
        match w.raw_rgba.as_ref() {
            Some(raw) => Some((w.seq, w.size, raw.clone())),
            None => match w.front.clone() {
                Some(bitmap) => {
                    return LiveSurfaceCapture::Ready {
                        seq: w.seq,
                        width: w.size.0,
                        height: w.size.1,
                        bitmap,
                    };
                }
                None => return LiveSurfaceCapture::Unchanged,
            },
        }
    };
    let Some((seq, (width, height), raw)) = stale_raw else {
        return LiveSurfaceCapture::Unchanged;
    };
    let Ok(bitmap) = ImageBitmap::from_rgba8(width, height, raw) else {
        return LiveSurfaceCapture::Unchanged;
    };
    {
        let mut slot = windows();
        if let Some(w) = slot
            .items
            .iter_mut()
            .find(|w| w.channel.id == binding && w.seq == seq)
        {
            w.front = Some(bitmap.clone());
            w.front_seq = seq;
        }
    }
    LiveSurfaceCapture::Ready {
        seq,
        width,
        height,
        bitmap,
    }
}

pub struct Lease(pub Binding, Option<String>);

impl Lease {
    // Instance zero belongs to the CRNW connection. Build and application IDs are nonzero.
    pub fn attach(instance: u64, origin: Option<(u32, u32)>) -> Result<Self, &'static str> {
        Self::open(instance, origin, None, false, None)
    }

    pub fn application(instance: u64, index: usize, saved: bool) -> Result<Self, &'static str> {
        Self::open(instance, None, Some(index), saved, None)
    }

    pub fn shared_group(instance: u64, title: String) -> Result<Self, &'static str> {
        Self::open(instance, None, None, false, Some(title))
    }

    fn open(
        instance: u64,
        origin: Option<(u32, u32)>,
        app: Option<usize>,
        saved: bool,
        shared_title: Option<String>,
    ) -> Result<Self, &'static str> {
        let mut slots = windows();
        let is_multi = app.is_some() || shared_title.is_some();
        if slots.items.iter().any(|w| !w.is_app_window() || !is_multi)
            || slots.items.len() >= crate::tools::APP_SLOTS
        {
            return Err("guest window busy");
        }
        if saved
            && let Some(candidate) = app
            && {
                let cat = catalog();
                slots.items.iter().any(|w| {
                    w.saved
                        && w.app.is_some_and(|running| {
                            linux_app::saved_home_conflict(&cat, running, candidate)
                        })
                })
            }
        {
            return Err("Saved session already running. Use Resume or Temporary.");
        }
        slots.blur();
        slots.menu = false;
        let id = Binding {
            instance,
            surface: cranos_runtime::lifecycle::allocate_id(),
        };
        let (clip_label, clip_policy) = if let Some(idx) = app {
            let cat = catalog();
            cat.get(idx).map_or_else(
                || (String::from("Container"), cranos_runtime::clipboard::ClipboardPolicy::Manual),
                |e| (e.label.clone(), e.clipboard_policy),
            )
        } else {
            (
                shared_title
                    .clone()
                    .unwrap_or_else(|| String::from("Container")),
                cranos_runtime::clipboard::ClipboardPolicy::Manual,
            )
        };
        slots.items.push(Window {
            saved,
            app,
            channel: Channel::new(id),
            front: None,
            raw_rgba: None,
            front_seq: 0,
            size: (0, 0),
            viewport: (0, 0),
            opening: true,
            origin,
            focused: false,
            modifiers: [false; 3],
            idle_until: 0,
            active_until: 0,
            seq: 0,
            drawn: 0,
            presented: 0,
            input_ns: None,
            latency_us: 0,
            input_frames: 0,
            last_tick: cpu::now_nanos(),
            max_tick_us: 0,
            gpu_imports: 0,
            cpu_imports: 0,
            venus_imports: 0,
            fast_blits: 0,
            import_us: 0,
            render: None,
            inbox_supported: false,
            live_grants_supported: false,
            shared_title,
            open_inbox: VecDeque::new(),
        });
        drop(slots);
        crate::clipboard::register_container(id, clip_label, clip_policy);
        Ok(Self(id, None))
    }

    pub fn failed(&mut self, result: &str) {
        self.1 = Some(
            result
                .lines()
                .next()
                .unwrap_or("Linux stopped")
                .chars()
                .take(115)
                .collect(),
        );
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut slots = windows();
        let Some(i) = slots.items.iter().position(|w| w.channel.id == self.0) else { return };
        slots.items.remove(i);
        if i == slots.items.len() {
            slots.menu = false;
            if let Some(next) = slots.items.last_mut() { next.opening = true; }
        }
        slots.closed = Some(self.1.take().unwrap_or_default());
        drop(slots);
        crate::clipboard::unregister_container(self.0);
    }
}

pub fn surface() -> u64 {
    windows().items.last().map_or(0, |w| w.channel.id.surface)
}

/// Returns the active (frontmost) live guest container binding, if any.
pub fn active_binding() -> Option<Binding> {
    windows().items.last().map(|w| w.channel.id)
}

static PENDING_HIBERNATE_CLOSES: crate::sync::SpinMutex<Vec<(u64, u64, bool, u64)>> =
    crate::sync::SpinMutex::new(Vec::new());

/// Force-closes any guest app whose graceful hibernate-on-close snapshot did not complete
/// within its deadline (e.g. legacy images without `cranos_snap_wait`).
pub fn poll_pending_closes(now_ns: u64) {
    let mut expired = Vec::new();
    {
        let mut q = PENDING_HIBERNATE_CLOSES.lock();
        let mut i = 0;
        while i < q.len() {
            let (surface, instance, app, deadline) = q[i];
            let still_alive = windows().items.iter().any(|w| w.channel.id.surface == surface);
            if !still_alive {
                q.swap_remove(i);
            } else if now_ns >= deadline {
                q.swap_remove(i);
                expired.push((instance, app));
            } else {
                i += 1;
            }
        }
    }
    for (instance, app) in expired {
        crate::tools::close_guest(instance, app);
    }
}

pub fn close(surface: u64) {
    let target = windows()
        .items
        .iter()
        .find(|w| w.channel.id.surface == surface)
        .map(|w| (w.channel.id, w.is_app_window(), w.channel.frames));
    if let Some((id, app, frames)) = target {
        if id.instance == 0 {
            crate::remote_window::close_active(true);
        } else if app
            && frames > 0
            && !crate::zygote_bridge::is_zygote_host(id)
            && (crate::svm_smp::request_app_snapshot_by_surface(surface, true)
                || crate::svm::request_single_vcpu_snapshot_by_surface(surface, true))
        {
            let deadline = crate::cpu::now_nanos().saturating_add(2_000_000_000);
            let mut q = PENDING_HIBERNATE_CLOSES.lock();
            if !q.iter().any(|e| e.0 == surface) {
                q.push((surface, id.instance, app, deadline));
            }
        } else {
            crate::tools::close_guest(id.instance, app);
        }
    }
}

/// Closes a live guest surface only if its generation-checked [`Binding`] is still active.
pub fn close_binding(binding: Binding) -> bool {
    let target = windows()
        .items
        .iter()
        .find(|w| w.channel.id == binding)
        .map(Window::is_app_window);
    let Some(app) = target else {
        return false;
    };
    if binding.instance == 0 {
        crate::remote_window::close_active(true);
    } else {
        crate::tools::close_guest(binding.instance, app);
    }
    true
}

pub fn record_render(owner: Binding, backend: Backend, stats: Stats) {
    if let Some(w) = windows().find(owner) {
        w.render = Some((backend, stats));
    }
}

/// This is surface format conversion only. The application owns rendering.
pub fn import_xrgb(id: Binding, width: u32, height: u32, pixels: &mut [u8]) {
    let Some(first_gpu) = windows().find(id).map(|w| w.gpu_imports == 0) else {
        return;
    };
    let start = cpu::now_nanos();
    let gpu = crate::nvgpu_ui::is_ready()
        && crate::vram_arbiter::can_submit_ui_gpu()
        && crate::nvgpu_exec::with_compute(|st| {
            st.import_xrgb(pixels, width, height, first_gpu)
        }).unwrap_or_else(|err| {
            crate::kprintln!("[surface] {err}, switching to CPU conversion");
            false
        });
    if !gpu {
        cranos_runtime::surface::convert_xrgb(pixels);
    }
    let elapsed_us = cpu::now_nanos().saturating_sub(start) / 1000;
    let mut slot = windows();
    if let Some(w) = slot.find(id) {
        if gpu {
            w.gpu_imports += 1;
        } else {
            w.cpu_imports += 1;
        }
        w.import_us = elapsed_us;
    }
}

fn publish_imported(
    id: Binding,
    width: u32,
    height: u32,
    pixels: &mut Vec<u8>,
    start: u64,
    venus: bool,
) -> bool {
    let mut slot = windows();
    let Some(w) = slot.find(id) else { return false };
    let now = cpu::now_nanos();
    if !w.channel.publish(id, width, height, pixels, now) {
        return false;
    }
    w.cpu_imports += 1;
    if venus {
        w.venus_imports += 1;
    }
    w.import_us = now.saturating_sub(start) / 1000;
    true
}

/// A direct Venus import still uses the CPU to snapshot the GPU output.
pub fn publish_venus(id: Binding, width: u32, height: u32, pixels: &mut Vec<u8>, start: u64) -> bool {
    publish_imported(id, width, height, pixels, start, true)
}

/// Publishes an XRGB frame already converted to RGBA on a dedicated SMP AP core.
pub fn publish_cpu_xrgb(id: Binding, width: u32, height: u32, pixels: &mut Vec<u8>, start: u64) -> bool {
    publish_imported(id, width, height, pixels, start, false)
}

pub fn publish(id: Binding, width: u32, height: u32, pixels: &mut Vec<u8>) -> bool {
    windows().find(id)
        .is_some_and(|w| w.channel.publish(id, width, height, pixels, cpu::now_nanos()))
}

pub fn mark(id: Binding, words: [u64; 3]) -> bool {
    windows().find(id)
        .is_some_and(|w| w.channel.mark(id, words, cpu::now_nanos()))
}

pub fn rejected(id: Binding) {
    if let Some(w) = windows().find(id) {
        w.channel.reject();
    }
}

pub fn poll(id: Binding) -> Option<u64> {
    let mut slot = windows();
    let w = slot.find(id)?;
    let now = cpu::now_nanos();
    let ev = w.channel.poll(id, now);
    // Polling an empty input queue only means the bridge is idle. Give
    // the X server and client time to handle a delivered event on this
    // single vCPU. A normal scheduler checkpoint still occurs every poll.
    w.idle_until = cranos_runtime::surface::poll_deadline(
        &mut w.active_until, now, w.channel.frames, ev,
    );
    Some(ev)
}

pub fn sleeping(instance: u64, app: bool) -> bool {
    let id = {
        let slots = windows();
        let Some(w) = slots
            .items
            .iter()
            .find(|w| w.channel.id.instance == instance && w.is_app_window() == app)
        else {
            return false;
        };
        if w.channel.queued() != 0 || !w.open_inbox.is_empty() || cpu::now_nanos() >= w.idle_until {
            return false;
        }
        w.channel.id
    };
    !crate::net::guest::readable(id)
        && !crate::net::usb::readable(id)
        && !crate::gpu_bridge::guest_needs_wakeup(id)
}

fn focused(d: &DesktopState) -> bool {
    d.is_focused(AppId::Guest) && !d.has_popover()
}

/// Sends an in-container control event (`CTL = 8`) to relaunch an app (`app_idx_1based = 0` for
/// primary or `1..=N` for sorted `/mnt/apps/*.sh`) or cycle windows (`cycle_window = true`).
pub fn send_container_ctl(binding: Binding, app_idx_1based: u32, cycle_window: bool) {
    let mut slot = windows();
    let Some(w) = slot.find(binding) else {
        return;
    };
    let now = cpu::now_nanos();
    w.channel
        .push(binding, CTL, app_idx_1based, u32::from(cycle_window), now);
    drop(slot);
    crate::gpu_bridge::wake_smp_client_vcpu();
}

pub fn keyboard(d: &DesktopState, ev: InputEvent) -> bool {
    if !focused(d) {
        return false;
    }
    let (key, down, mut mods) = match ev {
        InputEvent::KeyDown { key, shift, ctrl, alt } => (key, true, [shift, ctrl, alt]),
        InputEvent::KeyUp { key } => (key, false, [false; 3]),
        _ => return false,
    };
    let code = match key {
        KeyCode::Escape => 1,
        KeyCode::Enter => 28,
        KeyCode::Backspace => 14,
        KeyCode::Tab => 15,
        KeyCode::Left => 105,
        KeyCode::Right => 106,
        KeyCode::Up => 103,
        KeyCode::Down => 108,
        KeyCode::Delete => 111,
        KeyCode::Home => 102,
        KeyCode::End => 107,
        KeyCode::PageUp => 104,
        KeyCode::PageDown => 109,
        KeyCode::F1 => 59,
        KeyCode::F2 => 60,
        KeyCode::F3 => 61,
        KeyCode::F4 => 62,
        KeyCode::F5 => 63,
        KeyCode::F6 => 64,
        KeyCode::F7 => 65,
        KeyCode::F8 => 66,
        KeyCode::F9 => 67,
        KeyCode::F10 => 68,
        KeyCode::F11 => 87,
        KeyCode::F12 => 88,
        KeyCode::F13 => 183,
        KeyCode::PrintScreen => 99,
        KeyCode::Char(' ') => 57,
        KeyCode::Char(c) => {
            // Text injection supplies the character, including punctuation.
            // Physical keyboards also supply explicit modifier bits.
            let c = c.to_ascii_lowercase();
            let mut code = None;
            for (plain, shifted, base) in [
                ("1234567890-=", "!@#$%^&*()_+", 2),
                ("qwertyuiop[]", "QWERTYUIOP{}", 16),
                ("asdfghjkl;'`", "ASDFGHJKL:\"~", 30),
                ("\\", "|", 43),
                ("zxcvbnm,./", "ZXCVBNM<>?", 44),
            ] {
                if let Some(i) = plain.find(c) {
                    code = Some(base + i as u32);
                    break;
                }
                if let Some(i) = shifted.find(c) {
                    mods[0] = down;
                    code = Some(base + i as u32);
                    break;
                }
            }
            let Some(code) = code else { return false };
            code
        }
    };
    let mut slot = windows();
    if slot.menu { return false; }
    let Some(w) = slot.items.last_mut() else {
        return false;
    };
    if w.channel.id.instance == 0 {
        // CRNW input requires an explicit /remote/input command.
        return false;
    }
    let id = w.channel.id;
    let now = cpu::now_nanos();
    // Keep each modifier chord balanced even for remote taps with no
    // separate modifier transitions. Blur releases all keys in the guest.
    if !down {
        w.channel.push(id, KEY, code, 0, now);
    }
    for (i, modifier) in [42, 29, 56].into_iter().enumerate() {
        if mods[i] != w.modifiers[i] {
            w.channel.push(id, KEY, modifier, mods[i] as u32, now);
        }
    }
    w.modifiers = mods;
    if down {
        w.channel.push(id, KEY, code, 1, now);
    }
    drop(slot);
    crate::gpu_bridge::wake_smp_client_vcpu();
    true
}

fn pointer(id: Binding, kind: PointerEventKind, pos: Point, scroll: Point) {
    let mut slot = windows();
    if slot.menu { return; }
    let Some(w) = slot.items.last_mut().filter(|w| w.channel.id == id) else {
        return;
    };
    if id.instance == 0 {
        return;
    }
    let (vw, vh) = w.viewport;
    let (fw, fh) = w.size;
    if vw == 0 || vh == 0 || fw == 0 || fh == 0 {
        return;
    }
    let x = ((pos.x * fw as f32 / vw as f32) as u32).min(fw - 1);
    let y = ((pos.y * fh as f32 / vh as f32) as u32).min(fh - 1);
    let now = cpu::now_nanos();
    let button = match kind {
        PointerEventKind::Down => Some(1),
        PointerEventKind::Up | PointerEventKind::Cancel => Some(0),
        PointerEventKind::Move | PointerEventKind::Scroll => None,
        _ => return,
    };
    w.channel.push(id, MOTION, x, y, now);
    if kind == PointerEventKind::Scroll {
        // X11 uses discrete up/down/left/right wheel button pairs.
        for (delta, positive, negative) in [(scroll.y, 4, 5), (scroll.x, 6, 7)] {
            if delta != 0.0 && delta.is_finite() {
                let count = (delta.abs() / crate::cranpose_host::WHEEL_PX_PER_NOTCH).round() as u32;
                let code = if delta > 0.0 { positive } else { negative };
                w.channel.push(id, WHEEL, code, count.clamp(1, 32), now);
            }
        }
    }
    if let Some(pressed) = button {
        w.channel.push(id, BUTTON, 272, pressed, now);
    }
    drop(slot);
    crate::gpu_bridge::wake_smp_client_vcpu();
}

/// Apply lifecycle transitions and consume only the latest complete frame.
/// When the active 1:1 Guest viewport is unobstructed and already mounted in Cranpose,
/// fast-blits the frame directly into the window cache and GOP framebuffer (~0.4 ms),
/// bypassing `ImageBitmap` hashing and Cranpose recomposition.
pub fn sync(
    s: &mut UiShared,
    hw_fb: &mut crate::fb::Framebuffer,
    ui: &mut crate::cranpose_host::CranposeHost,
    show_cursor: bool,
    allow_fast_blit: bool,
) -> bool {
    let mut slot = windows();
    let closed = slot.closed.take();
    if let Some(message) = closed.as_ref().filter(|s| !s.is_empty()) {
        s.desktop.show_toast(message.clone(), cpu::now_nanos());
    }
    let menu = slot.menu;
    let Some(w) = slot.items.last_mut() else {
        if closed.is_none() { return false; }
        s.desktop.close(AppId::Guest);
        s.notify();
        return true;
    };
    let id = w.channel.id;
    let now = cpu::now_nanos();
    w.max_tick_us = w.max_tick_us.max(now.saturating_sub(w.last_tick) / 1000);
    w.last_tick = now;
    let mut changed = w.opening || closed.is_some();
    let d = &mut s.desktop;
    if w.opening {
        d.open_or_focus(AppId::Guest);
        w.opening = false;
    }
    w.focus(!menu && focused(d), now);
    let mut pending_frame = None;
    let mut can_fast_blit = false;
    let prev_size = w.size;
    if !menu && d.is_visible(AppId::Guest) {
        let host = d.windows[AppId::Guest.index()];
        let rect = if d.layout == crate::desktop::LayoutMode::Floating && !host.maximized {
            host.rect
        } else {
            d.visible_rects()
                .into_iter()
                .find(|(app, _)| *app == AppId::Guest)
                .map_or(host.rect, |(_, rect)| rect)
        };
        let size = (
            rect.w as u32,
            (rect.h - TITLE_BAR_H - 1. - CONTAINER_BAR_H).max(64.0) as u32,
        );
        if size != w.viewport {
            w.viewport = size;
            if id.instance != 0 {
                w.channel.push(id, RESIZE, size.0, size.1, now);
            }
        }
        can_fast_blit = allow_fast_blit
            && !changed
            && w.front.is_some()
            && w.drawn > 0
            && w.origin.is_none()
            && w.focused
            && d.is_focused(AppId::Guest)
            && !d.has_popover()
            && d.toast_text.is_empty();
        pending_frame = w.channel.take();
    }
    drop(slot);
    if let Some(frame) = pending_frame {
        if can_fast_blit
            && prev_size == (frame.width, frame.height)
            && ui.fast_blit_window_body(
                AppId::Guest.title(),
                TITLE_BAR_H as u32 + 1 + CONTAINER_BAR_H as u32,
                2,
                14,
                frame.width,
                frame.height,
                &frame.pixels,
                hw_fb,
                show_cursor,
            )
        {
            {
                let mut slot = windows();
                if let Some(w) = slot.items.last_mut().filter(|w| w.channel.id == id) {
                    w.raw_rgba = Some(frame.pixels);
                    w.seq = frame.seq;
                    w.drawn = frame.seq;
                    w.fast_blits = w.fast_blits.saturating_add(1);
                    w.input_ns = w.input_ns.or(frame.input_ns);
                }
            }
            presented();
            return false;
        }
        // Hash and scan the RGBA buffer outside the `WINDOWS` spinlock so AP vCPUs
        // calling `poll`/`publish_*` never contend with bitmap construction on BSP.
        let built = ImageBitmap::from_rgba8(frame.width, frame.height, frame.pixels.clone());
        let mut slot = windows();
        if let Some(w) = slot.items.last_mut().filter(|w| w.channel.id == id) {
            if let Ok(image) = built {
                if let Some((x, y)) = w.origin.take() {
                    s.desktop.set_rect(
                        AppId::Guest,
                        x as f32,
                        y as f32,
                        frame.width as f32,
                        frame.height as f32 + TITLE_BAR_H + 1. + CONTAINER_BAR_H,
                    );
                }
                w.size = (frame.width, frame.height);
                w.raw_rgba = Some(frame.pixels);
                w.front = Some(image);
                w.front_seq = frame.seq;
                w.seq = frame.seq;
                w.input_ns = w.input_ns.or(frame.input_ns);
                changed = true;
            } else {
                w.channel.reject();
            }
        }
    }
    if changed {
        s.notify();
    }
    changed
}

pub fn presented() {
    if let Some(w) = windows().items.last_mut()
        && w.seq != w.presented
        && w.drawn == w.seq
        && w.focused
    {
        w.presented = w.seq;
        w.channel.presented(w.seq, cpu::now_nanos());
        if let Some(t) = w.input_ns.take() {
            w.latency_us = cpu::now_nanos().saturating_sub(t) / 1000;
            w.input_frames += 1;
        }
    }
}

pub fn status_json() -> String {
    let (
        id,
        sessions,
        menu,
        saved,
        focused,
        size,
        viewport,
        frames,
        rejected,
        presented,
        pending,
        queued,
        consumed,
        dropped,
        gpu_imports,
        cpu_imports,
        venus_imports,
        fast_blits,
        inbox_supported,
        import_us,
        render,
        input_frames,
        latency_us,
        max_tick_us,
        timing,
    ) = {
        let slot = windows();
        let Some(w) = slot.items.last() else {
            return String::from(r#"{"active":false,"pending":false,"queued":0,"frame_bytes":0}"#);
        };
        let sessions: Vec<String> = slot
            .items
            .iter()
            .map(|item| {
                format!(
                    r#"{{"surface_id":{},"instance":{},"frames":{},"consumed":{},"focused":{}}}"#,
                    item.channel.id.surface,
                    item.channel.id.instance,
                    item.channel.frames,
                    item.channel.consumed,
                    item.focused,
                )
            })
            .collect();
        let c = &w.channel;
        let timing = c.frame_timing().map_or_else(
            || String::from("null"),
            |t| {
                let us = |time: u64| time.saturating_sub(t.queued) / 1000;
                format!(
                    r#"{{"event":{},"frame":{},"delivered_us":{},"guest_us":{:?},"marked_us":{},"published_us":{},"presented_us":{}}}"#,
                    t.event,
                    t.frame,
                    us(t.delivered),
                    t.stages_us,
                    us(t.marked),
                    us(t.published),
                    us(t.presented),
                )
            },
        );
        let render = match w.render {
            None => String::from("null"),
            Some((backend, stats)) => {
                let name = match backend {
                    Backend::Hardware => "gpu",
                    Backend::Reference => "cpu",
                    Backend::Venus => "venus",
                    Backend::DirectGpu => "direct",
                };
                format!(
                    r#"{{"backend":"{}","clears":{},"readbacks":{},"fences":{},"errors":{}}}"#,
                    name, stats.clears, stats.readbacks, stats.fences, stats.errors,
                )
            }
        };
        (
            c.id,
            sessions,
            slot.menu,
            w.saved,
            w.focused,
            w.size,
            w.viewport,
            c.frames,
            c.rejected,
            w.presented,
            c.pending(),
            c.queued(),
            c.consumed,
            c.dropped,
            w.gpu_imports,
            w.cpu_imports,
            w.venus_imports,
            w.fast_blits,
            w.inbox_supported,
            w.import_us,
            render,
            w.input_frames,
            w.latency_us,
            w.max_tick_us,
            timing,
        )
    };
    let web = crate::net::guest::status(id);
    format!(
        concat!(
            r#"{{"active":true,"sessions":[{}],"menu":{},"saved":{},"instance":{},"surface_id":{},"focused":{},"width":{},"height":{},"viewport":[{},{}],"#,
            r#""frames":{},"rejected":{},"presented":{},"pending":{},"frame_bytes":{},"queued":{},"consumed":{},"dropped":{},"#,
            r#""gpu_imports":{},"cpu_imports":{},"venus_imports":{},"fast_blits":{},"inbox_supported":{},"import_us":{},"render":{},"web":{},"input_frames":{},"input_to_present_us":{},"max_tick_us":{},"frame_timing":{}}}"#
        ),
        sessions.join(","),
        menu,
        saved,
        id.instance,
        id.surface,
        focused,
        size.0,
        size.1,
        viewport.0,
        viewport.1,
        frames,
        rejected,
        presented,
        pending,
        size.0 * size.1 * 4,
        queued,
        consumed,
        dropped,
        gpu_imports,
        cpu_imports,
        venus_imports,
        fast_blits,
        inbox_supported,
        import_us,
        render,
        web,
        input_frames,
        latency_us,
        max_tick_us,
        timing
    )
}

pub fn subtitle() -> String {
    match windows().items.last() {
        None => "Linux applications".into(),
        Some(w) if w.channel.id.instance == 0 => "Remote display".into(),
        Some(w) if w.front.is_none() => "Starting Linux".into(),
        Some(w) => {
            let cat = catalog();
            let label = w
                .shared_title
                .as_deref()
                .or_else(|| w.app.and_then(|i| cat.get(i)).map(|a| a.label.as_str()))
                .unwrap_or("Linux");
            format!("{label}    {}    {} x {}", if w.saved { "Saved" } else { "Temporary" }, w.size.0, w.size.1)
        }
    }
}

#[allow(non_snake_case)]
#[composable(no_skip)]
pub fn GuestView(
    revision: u64,
    scroll: ScrollState,
    start: impl Fn(Option<usize>, bool) + Clone + 'static,
    resume: impl Fn(u64, u64) + Clone + 'static,
    toggle_boot: impl Fn(String, bool) + Clone + 'static,
    configure: impl Fn(Option<usize>) + Clone + 'static,
) {
    let _ = revision;
    let (mut view, running, from, stale_raw) = {
        let slot = windows();
        let current = slot.items.last();
        let from = current.map_or(0, |w| w.channel.id.surface);
        let view = current.filter(|_| !slot.menu).map(|w| (w.channel.id, w.seq, w.front.clone()));
        let stale_raw = current
            .filter(|_| !slot.menu)
            .filter(|w| w.seq > w.front_seq && w.size.0 > 0 && w.size.1 > 0)
            .and_then(|w| w.raw_rgba.as_ref().map(|r| (w.channel.id, w.seq, w.size, r.clone())));
        let running: Vec<_> = slot.items.iter().filter_map(|w| Some((w.app?, w.channel.id.surface, w.saved))).collect();
        (view, running, from, stale_raw)
    };
    if let Some((id, seq, (fw, fh), raw)) = stale_raw
        && let Ok(image) = ImageBitmap::from_rgba8(fw, fh, raw)
    {
        let mut slot = windows();
        if let Some(w) = slot.items.last_mut().filter(|w| w.channel.id == id && w.seq == seq) {
            w.front = Some(image.clone());
            w.front_seq = seq;
        }
        view = Some((id, seq, Some(image)));
    }
    if let Some((id, seq, Some(image))) = view {
        let active_image_name: Option<String> = {
            let slot = windows();
            let cat = catalog();
            slot.items
                .last()
                .and_then(|w| w.app.and_then(|i| cat.get(i)).map(|e| String::from(e.image())))
        };
        let container_apps: Vec<(String, String)> = active_image_name
            .as_deref()
            .map(crate::app_registry::programs_for_image)
            .unwrap_or_default();
        let active_prog: Option<String> = {
            let slot = windows();
            let cat = catalog();
            slot.items
                .last()
                .and_then(|w| w.app.and_then(|i| cat.get(i)).map(|e| String::from(e.program())))
        };
        Column(
            Modifier::empty().fill_max_size(),
            ColumnSpec::default(),
            move || {
                // Persistent frosted in-container app icon bar (#14): prevents fullscreen lock-in
                // and lets users relaunch closed apps or switch apps inside the live container.
                let apps_bar = container_apps.clone();
                let act_p = active_prog.clone();
                Row(
                    Modifier::empty()
                        .fill_max_width()
                        .height(CONTAINER_BAR_H)
                        .background(Color::from_rgb_u8(18, 26, 44).with_alpha(0.76))
                        .padding_symmetric(8.0, 4.0),
                    RowSpec::default()
                        .horizontal_arrangement(LinearArrangement::SpaceBetween)
                        .vertical_alignment(VerticalAlignment::CenterVertically),
                    move || {
                        let apps_l = apps_bar.clone();
                        let ap_l = act_p.clone();
                        Row(
                            Modifier::empty(),
                            RowSpec::default()
                                .horizontal_arrangement(LinearArrangement::spaced_by(6.0))
                                .vertical_alignment(VerticalAlignment::CenterVertically),
                            move || {
                                if apps_l.is_empty() {
                                    DeBtn(
                                        String::from("Relaunch"),
                                        Color::from_rgb_u8(28, 42, 68),
                                        Color::from_rgb_u8(226, 238, 255),
                                        move || {
                                            send_container_ctl(id, 0, false);
                                        },
                                    );
                                } else {
                                    for (idx, (prog, label)) in apps_l.iter().take(8).enumerate() {
                                        let is_cur = ap_l.as_deref() == Some(prog.as_str());
                                        let badge: String = label
                                            .chars()
                                            .take(2)
                                            .collect::<String>()
                                            .to_ascii_uppercase();
                                        let btn_lbl = format!("[{badge}] {label}");
                                        let idx_1 = if is_cur { 0 } else { (idx + 1) as u32 };
                                        DeBtn(
                                            btn_lbl,
                                            if is_cur {
                                                Color::from_rgb_u8(22, 62, 86)
                                            } else {
                                                Color::from_rgb_u8(24, 34, 52)
                                            },
                                            if is_cur {
                                                Color::from_rgb_u8(125, 211, 252)
                                            } else {
                                                Color::from_rgb_u8(216, 228, 246)
                                            },
                                            move || {
                                                send_container_ctl(id, idx_1, false);
                                            },
                                        );
                                    }
                                }
                            },
                        );
                        Row(
                            Modifier::empty(),
                            RowSpec::default()
                                .horizontal_arrangement(LinearArrangement::spaced_by(6.0))
                                .vertical_alignment(VerticalAlignment::CenterVertically),
                            move || {
                                DeBtn(
                                    String::from("Switch Win"),
                                    Color::from_rgb_u8(26, 36, 56),
                                    Color::from_rgb_u8(190, 210, 238),
                                    move || {
                                        send_container_ctl(id, 0, true);
                                    },
                                );
                                DeBtn(
                                    String::from("Apps"),
                                    Color::from_rgb_u8(26, 36, 56),
                                    Color::from_rgb_u8(125, 211, 252),
                                    move || {
                                        select(id.surface, 0);
                                    },
                                );
                            },
                        );
                    },
                );
                let img = image.clone();
                Box(
                    Modifier::empty()
                        .fill_max_width()
                        .weight(1.0)
                        .draw_behind(move |scope| {
                            scope.draw_image(img.clone());
                            if let Some(w) = windows().items.last_mut().filter(|w| w.channel.id == id) {
                                w.drawn = seq;
                            }
                        })
                        .pointer_input(id.surface, move |scope| async move {
                            scope
                                .await_pointer_event_scope(|events| async move {
                                    loop {
                                        let ev = events.await_pointer_event().await;
                                        pointer(id, ev.kind, ev.position, ev.scroll_delta);
                                    }
                                })
                                .await;
                        }),
                    BoxSpec::default(),
                    || {},
                );
            },
        );
        return;
    }
    let ink = Color::from_rgb_u8(219, 236, 253);
    let busy = view.is_some();
    Column(
        Modifier::empty()
            .fill_max_size()
            .vertical_scroll(scroll, false)
            .padding(24.0),
        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(12.)),
        move || {
            let entries = catalog();
            let title = if busy {
                "Starting Linux"
            } else if entries.is_empty() {
                "Linux sketch pad"
            } else {
                "Linux applications"
            };
            let cfg_hdr = configure.clone();
            Row(
                Modifier::empty().fill_max_width(),
                RowSpec::default()
                    .horizontal_arrangement(LinearArrangement::SpaceBetween)
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    Text(title.to_owned(), Modifier::empty(), de_txt(ink, 20.));
                    if !busy {
                        let ch = cfg_hdr.clone();
                        DeBtn(
                            String::from("Manage & Add Containers"),
                            Color::from_rgb_u8(28, 42, 66),
                            Color::from_rgb_u8(56, 189, 248),
                            move || ch(None),
                        );
                    }
                },
            );
            let help = if busy {
                "The application will appear here. Close the window to cancel."
            } else if entries.is_empty() {
                "No Linux containers configured yet. Click Manage & Add Containers to add apps from /cranos/*.img, or start the sketch pad."
            } else {
                "Apps switches sessions. Saved homes persist files after close; click Configure to bind storage, GPU, RAM, or vCPUs."
            };
            Text(help.to_owned(), Modifier::empty(), de_txt(ink, 14.));
            if !busy {
                for &(index, surface, saved) in &running {
                    let select = resume.clone();
                    let run_lbl = entries
                        .get(index)
                        .map_or("Linux", |e| e.label.as_str());
                    DeBtn(
                        format!("Resume {}  #{}  {}", run_lbl, surface, if saved { "Saved" } else { "Temporary" }),
                        Color::from_rgb_u8(24, 103, 86),
                        ink,
                        move || select(from, surface),
                    );
                }
                if running.len() >= crate::tools::APP_SLOTS { return; }
                for (index, entry) in entries.iter().enumerate() {
                    if cranos_runtime::app_model::is_demo_or_combo_entry(entry) {
                        continue;
                    }
                    let launch = start.clone();
                    let saved = entry.has_persistent_home();
                    let label = entry.label.clone();
                    let boot_key = container_key(entry);
                    let boot_checked =
                        crate::system_config::boot_on_start(&BootApp::Container(boot_key.clone()));
                    let boot_cb = toggle_boot.clone();
                    let cfg_cb = configure.clone();
                    let boot_accent = Color::from_rgb_u8(56, 189, 248);
                    // Resume already owns the saved home (including sibling GPU modes of the same
                    // installation). Only offer a fresh session until its writer has closed.
                    if saved
                        && running
                            .iter()
                            .any(|&(app, _, owns)| owns && linux_app::saved_home_conflict(&entries, app, index))
                    {
                        Row(
                            Modifier::empty(),
                            RowSpec::default()
                                .horizontal_arrangement(LinearArrangement::spaced_by(10.))
                                .vertical_alignment(VerticalAlignment::CenterVertically),
                            move || {
                                let open = launch.clone();
                                DeBtn(
                                    format!("{label}    Temporary"),
                                    Color::from_rgb_u8(67, 78, 98),
                                    ink,
                                    move || open(Some(index), true),
                                );
                                let tb = boot_cb.clone();
                                let bk = boot_key.clone();
                                DeCheckbox(
                                    String::from("Boot on start"),
                                    boot_checked,
                                    boot_accent,
                                    move || tb(bk.clone(), !boot_checked),
                                );
                                let cc = cfg_cb.clone();
                                DeBtn(
                                    String::from("Configure"),
                                    Color::from_rgb_u8(28, 42, 66),
                                    boot_accent,
                                    move || cc(Some(index)),
                                );
                            },
                        );
                        continue;
                    }
                    let prefer_temp = saved && crate::system_config::default_temporary(entry);
                    Row(
                        Modifier::empty(),
                        RowSpec::default()
                            .horizontal_arrangement(LinearArrangement::spaced_by(10.))
                            .vertical_alignment(VerticalAlignment::CenterVertically),
                        move || {
                            let open = launch.clone();
                            let primary_label = if saved {
                                if prefer_temp {
                                    format!("{label}    Temporary")
                                } else {
                                    format!("{label}    Saved")
                                }
                            } else {
                                label.clone()
                            };
                            DeBtn(
                                primary_label,
                                Color::from_rgb_u8(33, 88, 149),
                                ink,
                                move || open(Some(index), if saved { prefer_temp } else { false }),
                            );
                            if saved {
                                let alt = launch.clone();
                                DeBtn(
                                    if prefer_temp { "Saved".into() } else { "Temporary".into() },
                                    Color::from_rgb_u8(67, 78, 98),
                                    ink,
                                    move || alt(Some(index), !prefer_temp),
                                );
                            }
                            let tb = boot_cb.clone();
                            let bk = boot_key.clone();
                            DeCheckbox(
                                String::from("Boot on start"),
                                boot_checked,
                                boot_accent,
                                move || tb(bk.clone(), !boot_checked),
                            );
                            let cc = cfg_cb.clone();
                            DeBtn(
                                String::from("Configure"),
                                Color::from_rgb_u8(28, 42, 66),
                                boot_accent,
                                move || cc(Some(index)),
                            );
                        },
                    );
                }
                if entries.is_empty() {
                    let sketch = start.clone();
                    DeBtn(
                        "Start Linux".into(),
                        Color::from_rgb_u8(33, 88, 149),
                        ink,
                        move || sketch(None, true),
                    );
                }
            }
        },
    );
}
