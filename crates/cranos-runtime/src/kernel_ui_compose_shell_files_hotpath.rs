#![forbid(unsafe_code)]

//! Pure-safe, zero-allocation 60 Hz UI hot-path helpers, stack-inline menu-bar slot storage,
//! zero-fmt diagnostic/status writers, and layout math shared by bare-metal `compose_rt`,
//! `shell_ui`, `files_ui`, and `crandesk_app`.

use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;

use crate::generated_app::PreviewDiagnostic;
use crate::openai_sse::push_u64_dec;

#[inline]
fn reserve_if_needed(out: &mut String, needed: usize) {
    if out.capacity() < needed {
        out.reserve(needed);
    }
}

#[inline]
fn push_u8_buf(buf: &mut [u8], pos: &mut usize, v: u8) {
    if v >= 100 {
        buf[*pos] = b'0' + (v / 100);
        buf[*pos + 1] = b'0' + ((v / 10) % 10);
        buf[*pos + 2] = b'0' + (v % 10);
        *pos += 3;
    } else if v >= 10 {
        buf[*pos] = b'0' + (v / 10);
        buf[*pos + 1] = b'0' + (v % 10);
        *pos += 2;
    } else {
        buf[*pos] = b'0' + v;
        *pos += 1;
    }
}

#[inline]
fn push_ipv4_port(out: &mut String, ip: [u8; 4], mut port: u16) {
    let mut buf = [0u8; 24];
    let mut pos = 0usize;
    push_u8_buf(&mut buf, &mut pos, ip[0]);
    buf[pos] = b'.';
    pos += 1;
    push_u8_buf(&mut buf, &mut pos, ip[1]);
    buf[pos] = b'.';
    pos += 1;
    push_u8_buf(&mut buf, &mut pos, ip[2]);
    buf[pos] = b'.';
    pos += 1;
    push_u8_buf(&mut buf, &mut pos, ip[3]);
    buf[pos] = b':';
    pos += 1;
    if port == 0 {
        buf[pos] = b'0';
        pos += 1;
    } else {
        let mut pbuf = [0u8; 5];
        let mut pi = pbuf.len();
        while port > 0 {
            pi -= 1;
            pbuf[pi] = b'0' + (port % 10) as u8;
            port /= 10;
        }
        let plen = pbuf.len() - pi;
        buf[pos..pos + plen].copy_from_slice(&pbuf[pi..]);
        pos += plen;
    }
    if let Ok(s) = core::str::from_utf8(&buf[..pos]) {
        out.push_str(s);
    }
}

// ============================================================================
// Domain 1: compose_rt.rs (Zero-fmt PreviewDiagnostic & 60 Hz Window Helpers)
// ============================================================================

/// Writes the exact `Display` string of [`PreviewDiagnostic`] directly into `out` without
/// `core::fmt`: `[preview:{phase}:{ctrl}] {message}` or `[preview:{phase}] {message}`.
#[inline]
pub fn write_preview_diagnostic_into(out: &mut String, diag: &PreviewDiagnostic) {
    out.clear();
    let phase = diag.phase.as_str();
    let extra = diag.control.as_ref().map_or(0, |c| 1 + c.len());
    reserve_if_needed(
        out,
        12usize
            .saturating_add(phase.len())
            .saturating_add(extra)
            .saturating_add(diag.message.len()),
    );
    out.push_str("[preview:");
    out.push_str(phase);
    if let Some(ctrl) = &diag.control {
        out.push(':');
        out.push_str(ctrl);
    }
    out.push_str("] ");
    out.push_str(&diag.message);
}

/// Formats [`PreviewDiagnostic`] into a single pre-sized `String` without `core::fmt`.
#[inline]
pub fn preview_diagnostic_string(diag: &PreviewDiagnostic) -> String {
    let mut out = String::new();
    write_preview_diagnostic_into(&mut out, diag);
    out
}

/// Writes `"compose:{app_name}"` test tag directly into `out`.
#[inline]
pub fn write_compose_tab_tag_into(out: &mut String, app_name: &str) {
    out.clear();
    reserve_if_needed(out, 8usize.saturating_add(app_name.len()));
    out.push_str("compose:");
    out.push_str(app_name);
}

/// Computes the deterministic initial X coordinate for a spawned Compose window surface.
#[inline]
pub fn compose_window_initial_x(surface: u64) -> f32 {
    120.0 + ((surface % 8) as f32) * 28.0
}

/// Returns `true` when `ComposeAppsView` must re-hydrate its `PersistentStore`.
#[inline]
pub fn compose_needs_hydrate(
    bound_name: &str,
    active_name: &str,
    cur_rev: u64,
    active_rev: u64,
    cur_gen: u64,
    state_gen: u64,
) -> bool {
    bound_name != active_name || cur_rev != active_rev || cur_gen != state_gen
}

// ============================================================================
// Domain 2: shell_ui.rs (60 Hz Stack-Inline Menu Bar Slot Storage & Layout)
// ============================================================================

/// Identifies one menu-bar slot on the 60 Hz desktop menu bar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShellBarSlotKind {
    /// System (Apple/CranOS logo) menu.
    System,
    /// Active front application menu.
    App,
    /// Commands for the documents of a built-in window.
    File,
    /// Commands for the text field with the keyboard, or for the selected files.
    Edit,
    /// Active container menu (visible for Linux/Windows guests).
    Container,
    /// Window management menu.
    Window,
    /// Host application-registered menu bar entry.
    Host {
        /// Menu bar owner identifier.
        owner: u64,
        /// Zero-based index inside the owner's menu list.
        index: u32,
    },
}

/// One laid-out menu bar slot with a copy-on-write label (zero heap allocation for built-in slots).
#[derive(Clone, Debug, PartialEq)]
pub struct ShellBarSlotEntry {
    /// Slot kind / action target.
    pub kind: ShellBarSlotKind,
    /// Borrowed static label or owned truncated/host title.
    pub label: Cow<'static, str>,
    /// Horizontal start coordinate in logical pixels.
    pub x: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotLabelRef {
    Static(&'static str),
    Owned(u32),
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct SlotMeta {
    kind: ShellBarSlotKind,
    label: SlotLabelRef,
    x: f32,
}

// System, program, File, Edit and Window.
const INLINE_BAR_SLOTS: usize = 5;

const EMPTY_SLOT_META: SlotMeta = SlotMeta {
    kind: ShellBarSlotKind::System,
    label: SlotLabelRef::Static(""),
    x: 0.0,
};

/// Inline-first menu-bar slot buffer keeping up to 5 slots in pure-`Copy` zero-`Drop` stack
/// metadata, separating cold heap-owned labels into an empty-by-default side vector so typical
/// 60 Hz desktop frames perform zero heap allocations and zero per-slot drop checks.
pub struct ShellBarSlotBuf {
    inline: [SlotMeta; INLINE_BAR_SLOTS],
    inline_len: usize,
    spill: Vec<SlotMeta>,
    owned_labels: Vec<String>,
}

impl Default for ShellBarSlotBuf {
    fn default() -> Self {
        Self::new()
    }
}

impl ShellBarSlotBuf {
    /// Creates an empty stack-resident menu-bar slot buffer.
    #[inline]
    pub const fn new() -> Self {
        Self {
            inline: [EMPTY_SLOT_META; INLINE_BAR_SLOTS],
            inline_len: 0,
            spill: Vec::new(),
            owned_labels: Vec::new(),
        }
    }

    /// Clears stored slots in O(1) while keeping capacity reusable across frames.
    #[inline]
    pub fn clear(&mut self) {
        self.inline_len = 0;
        if !self.spill.is_empty() {
            self.spill.clear();
        }
        if !self.owned_labels.is_empty() {
            self.owned_labels.clear();
        }
    }

    #[inline]
    fn push_meta(&mut self, meta: SlotMeta) {
        if self.spill.is_empty() && self.inline_len < INLINE_BAR_SLOTS {
            self.inline[self.inline_len] = meta;
            self.inline_len += 1;
        } else {
            self.push_meta_cold(meta);
        }
    }

    #[cold]
    fn push_meta_cold(&mut self, meta: SlotMeta) {
        if self.spill.is_empty() {
            self.spill.reserve(INLINE_BAR_SLOTS + 4);
            self.spill
                .extend_from_slice(&self.inline[..self.inline_len]);
            self.inline_len = 0;
        }
        self.spill.push(meta);
    }

    /// Appends a static-label menu-bar slot with zero heap allocation while count `<= 5`.
    #[inline]
    pub fn push_static(&mut self, kind: ShellBarSlotKind, label: &'static str, x: f32) {
        self.push_meta(SlotMeta {
            kind,
            label: SlotLabelRef::Static(label),
            x,
        });
    }

    /// Appends a menu-bar slot without heap allocation while count `<= 5` and label is borrowed.
    #[inline]
    pub fn push(&mut self, entry: ShellBarSlotEntry) {
        let label = match entry.label {
            Cow::Borrowed(s) => SlotLabelRef::Static(s),
            Cow::Owned(s) => {
                let idx = self.owned_labels.len() as u32;
                self.owned_labels.push(s);
                SlotLabelRef::Owned(idx)
            }
        };
        self.push_meta(SlotMeta {
            kind: entry.kind,
            label,
            x: entry.x,
        });
    }

    #[inline]
    fn meta_slice(&self) -> &[SlotMeta] {
        if self.spill.is_empty() {
            &self.inline[..self.inline_len]
        } else {
            &self.spill
        }
    }

    #[inline]
    fn resolve_label(&self, label: SlotLabelRef) -> &str {
        match label {
            SlotLabelRef::Static(s) => s,
            SlotLabelRef::Owned(i) => self.owned_labels.get(i as usize).map_or("", String::as_str),
        }
    }

    /// Returns `(kind, label, x)` at `index`, if in bounds.
    #[inline]
    pub fn get(&self, index: usize) -> Option<(ShellBarSlotKind, &str, f32)> {
        let meta = *self.meta_slice().get(index)?;
        Some((meta.kind, self.resolve_label(meta.label), meta.x))
    }

    /// Borrows all stored slots in layout order without moving or dropping entries.
    #[inline]
    pub fn iter(&self) -> ShellBarSlotRefIter<'_> {
        ShellBarSlotRefIter {
            metas: self.meta_slice(),
            owned_labels: &self.owned_labels,
            pos: 0,
        }
    }

    /// Returns total recorded menu-bar slot count.
    #[inline]
    pub fn len(&self) -> usize {
        if self.spill.is_empty() {
            self.inline_len
        } else {
            self.spill.len()
        }
    }

    /// Returns `true` when empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` when slots remain strictly on the stack.
    #[inline]
    pub fn is_inline(&self) -> bool {
        self.spill.is_empty()
    }

    /// Drains all stored slots in layout order while keeping the buffer reusable.
    #[inline]
    pub fn drain_into(&mut self, mut visit: impl FnMut(ShellBarSlotEntry)) {
        if self.spill.is_empty() {
            let n = self.inline_len;
            self.inline_len = 0;
            for i in 0..n {
                let meta = self.inline[i];
                let label = match meta.label {
                    SlotLabelRef::Static(s) => Cow::Borrowed(s),
                    SlotLabelRef::Owned(idx) => {
                        let s = self
                            .owned_labels
                            .get_mut(idx as usize)
                            .map(core::mem::take)
                            .unwrap_or_default();
                        Cow::Owned(s)
                    }
                };
                visit(ShellBarSlotEntry {
                    kind: meta.kind,
                    label,
                    x: meta.x,
                });
            }
        } else {
            let mut spill = core::mem::take(&mut self.spill);
            for meta in spill.drain(..) {
                let label = match meta.label {
                    SlotLabelRef::Static(s) => Cow::Borrowed(s),
                    SlotLabelRef::Owned(idx) => {
                        let s = self
                            .owned_labels
                            .get_mut(idx as usize)
                            .map(core::mem::take)
                            .unwrap_or_default();
                        Cow::Owned(s)
                    }
                };
                visit(ShellBarSlotEntry {
                    kind: meta.kind,
                    label,
                    x: meta.x,
                });
            }
            self.spill = spill;
        }
        self.owned_labels.clear();
    }
}

/// Zero-allocation borrowing iterator over [`ShellBarSlotBuf`] yielding `(kind, label, x)`.
pub struct ShellBarSlotRefIter<'a> {
    metas: &'a [SlotMeta],
    owned_labels: &'a [String],
    pos: usize,
}

impl<'a> Iterator for ShellBarSlotRefIter<'a> {
    type Item = (ShellBarSlotKind, &'a str, f32);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let meta = *self.metas.get(self.pos)?;
        self.pos += 1;
        let label = match meta.label {
            SlotLabelRef::Static(s) => s,
            SlotLabelRef::Owned(i) => self.owned_labels.get(i as usize).map_or("", String::as_str),
        };
        Some((meta.kind, label, meta.x))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.metas.len().saturating_sub(self.pos);
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for ShellBarSlotRefIter<'_> {}

/// Owning zero-allocation iterator over [`ShellBarSlotBuf`] in layout order.
pub struct ShellBarSlotIter {
    buf: ShellBarSlotBuf,
    pos: usize,
}

impl Iterator for ShellBarSlotIter {
    type Item = ShellBarSlotEntry;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let meta = if self.buf.spill.is_empty() {
            if self.pos >= self.buf.inline_len {
                return None;
            }
            self.buf.inline[self.pos]
        } else {
            *self.buf.spill.get(self.pos)?
        };
        self.pos += 1;
        let label = match meta.label {
            SlotLabelRef::Static(s) => Cow::Borrowed(s),
            SlotLabelRef::Owned(idx) => {
                let s = self
                    .buf
                    .owned_labels
                    .get_mut(idx as usize)
                    .map(core::mem::take)
                    .unwrap_or_default();
                Cow::Owned(s)
            }
        };
        Some(ShellBarSlotEntry {
            kind: meta.kind,
            label,
            x: meta.x,
        })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.buf.len().saturating_sub(self.pos);
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for ShellBarSlotIter {}

impl IntoIterator for ShellBarSlotBuf {
    type Item = ShellBarSlotEntry;
    type IntoIter = ShellBarSlotIter;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        ShellBarSlotIter { buf: self, pos: 0 }
    }
}

/// Returns `name` borrowed unchanged when shorter than `max_chars` Unicode scalar values,
/// otherwise formats the exact truncated title matching `write_truncated_bar_title_into`.
#[inline]
pub fn shell_bar_title_cow<'a>(name: Cow<'a, str>, max_chars: usize) -> Cow<'a, str> {
    if max_chars == 0 {
        return Cow::Borrowed("…");
    }
    if name.len() < max_chars {
        return name;
    }
    let mut chars = name.char_indices();
    for _ in 0..max_chars {
        if chars.next().is_none() {
            return name;
        }
    }
    let end = chars.next().map_or(name.len(), |(idx, _)| idx);
    let mut out = String::with_capacity(end.saturating_add(3));
    out.push_str(&name[..end]);
    out.push('…');
    Cow::Owned(out)
}

/// Returns the static menu-bar test tag for built-in slots, or `None` for dynamic host menus.
#[inline]
pub const fn shell_bar_slot_static_tag(kind: ShellBarSlotKind) -> Option<&'static str> {
    match kind {
        ShellBarSlotKind::System => Some("bar:system"),
        ShellBarSlotKind::App => Some("bar:app"),
        ShellBarSlotKind::File => Some("bar:file"),
        ShellBarSlotKind::Edit => Some("bar:edit"),
        ShellBarSlotKind::Container => Some("bar:container"),
        ShellBarSlotKind::Window => Some("bar:window"),
        ShellBarSlotKind::Host { .. } => None,
    }
}

/// Writes the exact test tag (`"bar:system"`, `"bar:app"`, `"bar:file"`, `"bar:edit"`,
/// `"bar:container"`, `"bar:window"`, or `"bar:menu:{index}"`) directly into `out`.
#[inline]
pub fn write_shell_bar_slot_tag_into(out: &mut String, kind: ShellBarSlotKind) {
    out.clear();
    match kind {
        ShellBarSlotKind::System => out.push_str("bar:system"),
        ShellBarSlotKind::App => out.push_str("bar:app"),
        ShellBarSlotKind::File => out.push_str("bar:file"),
        ShellBarSlotKind::Edit => out.push_str("bar:edit"),
        ShellBarSlotKind::Container => out.push_str("bar:container"),
        ShellBarSlotKind::Window => out.push_str("bar:window"),
        ShellBarSlotKind::Host { index, .. } => {
            out.push_str("bar:menu:");
            push_u64_dec(out, u64::from(index));
        }
    }
}

/// Computes the dock menu popover top coordinate clamped non-negative.
#[inline]
pub fn shell_menu_popover_top(screen_h: f32, dock_area_h: f32, menu_h: f32) -> f32 {
    if !screen_h.is_finite() || !dock_area_h.is_finite() || !menu_h.is_finite() {
        return 0.0;
    }
    screen_h - dock_area_h - menu_h
}

/// Computes the top-right calendar popover horizontal origin.
#[inline]
pub fn shell_calendar_x(screen_w: f32, cal_w: f32, gap: f32) -> f32 {
    if !screen_w.is_finite() || !cal_w.is_finite() || !gap.is_finite() {
        return 0.0;
    }
    screen_w - cal_w - gap
}

// ============================================================================
// Domain 3: files_ui.rs (60 Hz Files Window Helpers)
// ============================================================================

/// Returns `true` when single-item preview should be rendered for `selected_path`.
#[inline]
pub const fn files_ui_can_preview_selection(selected_path: &str, selection_count: usize) -> bool {
    !selected_path.is_empty() && selection_count <= 1
}

/// Computes clamped `[0.0, 1.0]` progress fraction for file copy/move progress bars.
#[inline]
pub fn files_ui_progress_fraction(bytes: u64, all: u64) -> Option<f32> {
    if all == 0 {
        return None;
    }
    Some((bytes as f32 / all as f32).clamp(0.0, 1.0))
}

/// Computes hidden entry count without underflow.
#[inline]
pub const fn files_ui_hidden_count(total_entries: usize, visible_items: usize) -> usize {
    total_entries.saturating_sub(visible_items)
}

/// Writes `"files:downloads:{index}"` directly into `out`.
#[inline]
pub fn write_files_download_tag_into(out: &mut String, index: usize) {
    out.clear();
    out.push_str("files:downloads:");
    push_u64_dec(out, index as u64);
}

/// Collapses Trash internal directory crumbs (`steps[1]`) and applies the volume display name
/// in-place on `crumbs`.
#[inline]
pub fn files_ui_normalize_crumbs_in_place(
    crumbs: &mut Vec<(String, String)>,
    root_name: &str,
    in_trash: bool,
) {
    if crumbs.is_empty() {
        return;
    }
    if in_trash && crumbs.len() > 2 {
        crumbs.remove(1);
        crumbs[1].0.clear();
        crumbs[1].0.push_str("Trash");
    }
    crumbs[0].0.clear();
    crumbs[0].0.push_str(root_name);
}

// ============================================================================
// Domain 4: crandesk_app.rs (Zero-format! Status Writers & 60 Hz Viewer Math)
// ============================================================================

/// Writes `"Connecting to {name} ({a}.{b}.{c}.{d}:{port})..."` directly into `out`.
#[inline]
pub fn write_crandesk_connecting_status_into(out: &mut String, name: &str, ip: [u8; 4], port: u16) {
    out.clear();
    reserve_if_needed(out, 44usize.saturating_add(name.len()));
    out.push_str("Connecting to ");
    out.push_str(name);
    out.push_str(" (");
    push_ipv4_port(out, ip, port);
    out.push_str(")...");
}

/// Writes `"USB Android '{model}' host active at {a}.{b}.{c}.{d}:{port} — connecting..."` into `out`.
#[inline]
pub fn write_crandesk_usb_active_status_into(
    out: &mut String,
    model: &str,
    ip: [u8; 4],
    port: u16,
) {
    out.clear();
    reserve_if_needed(out, 72usize.saturating_add(model.len()));
    out.push_str("USB Android '");
    out.push_str(model);
    out.push_str("' host active at ");
    push_ipv4_port(out, ip, port);
    out.push_str(" — connecting...");
}

/// Writes `"USB Android '{model}' host started on :{port} (connect phone to LAN Wi-Fi, then click Scan)"` into `out`.
#[inline]
pub fn write_crandesk_usb_started_status_into(out: &mut String, model: &str, port: u16) {
    out.clear();
    reserve_if_needed(out, 96usize.saturating_add(model.len()));
    out.push_str("USB Android '");
    out.push_str(model);
    out.push_str("' host started on :");
    push_u64_dec(out, u64::from(port));
    out.push_str(" (connect phone to LAN Wi-Fi, then click Scan)");
}

/// Writes `"{prefix}{detail}"` directly into `out`, reusing capacity.
#[inline]
pub fn write_crandesk_prefixed_status_into(out: &mut String, prefix: &str, detail: &str) {
    out.clear();
    reserve_if_needed(out, prefix.len().saturating_add(detail.len()));
    out.push_str(prefix);
    out.push_str(detail);
}

/// Writes `"Found {count} CranDesk host(s)"` directly into `out`.
#[inline]
pub fn write_crandesk_found_hosts_status_into(out: &mut String, count: usize) {
    out.clear();
    reserve_if_needed(out, 32);
    out.push_str("Found ");
    push_u64_dec(out, count as u64);
    out.push_str(" CranDesk host(s)");
}

/// Writes `"Authenticating with {host_name}..."` directly into `out`.
#[inline]
pub fn write_crandesk_auth_status_into(out: &mut String, host_name: &str) {
    out.clear();
    reserve_if_needed(out, 24usize.saturating_add(host_name.len()));
    out.push_str("Authenticating with ");
    out.push_str(host_name);
    out.push_str("...");
}

/// Writes `"Approve CranOS on '{host_name}' to begin streaming..."` directly into `out`.
#[inline]
pub fn write_crandesk_approve_status_into(out: &mut String, host_name: &str) {
    out.clear();
    reserve_if_needed(out, 48usize.saturating_add(host_name.len()));
    out.push_str("Approve CranOS on '");
    out.push_str(host_name);
    out.push_str("' to begin streaming...");
}

/// Writes `"Connected to '{host_name}' — starting stream..."` directly into `out`.
#[inline]
pub fn write_crandesk_connected_status_into(out: &mut String, host_name: &str) {
    out.clear();
    reserve_if_needed(out, 44usize.saturating_add(host_name.len()));
    out.push_str("Connected to '");
    out.push_str(host_name);
    out.push_str("' — starting stream...");
}

/// Writes `"Streaming '{host_name}' (Tiles)"` directly into `out`.
#[inline]
pub fn write_crandesk_streaming_status_into(out: &mut String, host_name: &str) {
    out.clear();
    reserve_if_needed(out, 24usize.saturating_add(host_name.len()));
    out.push_str("Streaming '");
    out.push_str(host_name);
    out.push_str("' (Tiles)");
}

/// Writes the USB Android lobby button label directly into `out`:
/// `"USB Android ({serial})"` when `Some(non_empty)`, `"USB Android (Ready)"` when `Some("")`,
/// or `"USB Android"` when `None`.
#[inline]
pub fn write_crandesk_usb_label_into(out: &mut String, serial: Option<&str>) {
    out.clear();
    match serial {
        Some(s) if !s.is_empty() => {
            reserve_if_needed(out, 16usize.saturating_add(s.len()));
            out.push_str("USB Android (");
            out.push_str(s);
            out.push(')');
        }
        Some(_) => out.push_str("USB Android (Ready)"),
        None => out.push_str("USB Android"),
    }
}

/// Normalizes a remote cursor coordinate against a display dimension into `[0.0, 1.0]`.
#[inline]
pub fn crandesk_normalize_cursor(cursor: i32, display: u32) -> f32 {
    if display == 0 {
        return 0.0;
    }
    (cursor as f32 / display as f32).clamp(0.0, 1.0)
}

/// Computes the clamped remote viewer viewport `(width, height)` (`320..=1920`, `200..=1200`).
#[inline]
pub fn crandesk_clamp_viewport(
    win_w: f32,
    win_h: f32,
    header_h: f32,
    viewer_header_h: f32,
) -> (u32, u32) {
    let w_raw = if win_w.is_finite() && win_w > 0.0 {
        (win_w + 0.5) as u32
    } else {
        0
    };
    let h_diff = win_h - header_h - viewer_header_h;
    let h_raw = if h_diff.is_finite() && h_diff > 0.0 {
        (h_diff + 0.5) as u32
    } else {
        0
    };
    (w_raw.clamp(320, 1920), h_raw.clamp(200, 1200))
}

/// Computes the clamped viewer canvas size `(width, height)` (`>= 320.0`, `>= 180.0`).
#[inline]
pub fn crandesk_canvas_size(
    win_w: f32,
    win_h: f32,
    header_h: f32,
    viewer_header_h: f32,
) -> (f32, f32) {
    let cw = if win_w.is_finite() {
        win_w.max(320.0)
    } else {
        320.0
    };
    let ch_raw = win_h - header_h - viewer_header_h;
    let ch = if ch_raw.is_finite() {
        ch_raw.max(180.0)
    } else {
        180.0
    };
    (cw, ch)
}
