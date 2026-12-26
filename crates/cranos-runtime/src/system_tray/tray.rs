use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::{Display, Formatter};

use crate::focus_contract::RunId;

use super::owner::{DesktopOwner, valid_display_text, valid_ident, valid_optional_text};

/// Owner type alias for system tray registrations.
pub type TrayOwner = DesktopOwner;

/// Maximum active tray items a single [`TrayOwner`] may hold simultaneously.
pub const MAX_TRAY_ITEMS_PER_OWNER: usize = 4;
/// Maximum total tray items tracked across all running apps and services.
pub const MAX_GLOBAL_TRAY_ITEMS: usize = 32;
/// Maximum total menu entries (across root and nested submenus) inside one tray item.
pub const MAX_TRAY_MENU_ENTRIES: usize = 32;
/// Maximum submenu nesting depth inside a tray item menu (`root = 0`, nested up to `2`).
pub const MAX_TRAY_SUBMENU_DEPTH: usize = 2;
/// Maximum length in bytes of tray item keys and menu action identifiers.
pub const MAX_TRAY_ID_BYTES: usize = 64;
/// Maximum length in bytes of a tray menu entry label.
pub const MAX_TRAY_LABEL_BYTES: usize = 96;
/// Maximum length in bytes of a tray tooltip string.
pub const MAX_TRAY_TOOLTIP_BYTES: usize = 192;
/// Maximum length in bytes of a compact tray badge string.
pub const MAX_TRAY_BADGE_BYTES: usize = 16;
/// Maximum length in bytes of an entry shortcut hint string.
pub const MAX_TRAY_HINT_BYTES: usize = 48;
/// Bounded recent-invocation history retained for shell diagnostics.
pub const MAX_RECENT_INVOCATIONS: usize = 64;

/// Opaque monotonic identifier assigned by [`SystemTrayRegistry`] for each registered item.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TrayId(pub u64);

/// Visual urgency / presence status reported by a tray item owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum TrayStatus {
    /// Normal visible status icon.
    #[default]
    Active,
    /// Highlighted icon requesting user attention.
    Attention,
    /// Passive / background status (shown muted or folded when crowded).
    Passive,
}

impl TrayStatus {
    /// Returns the lowercase wire label for this status.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Attention => "attention",
            Self::Passive => "passive",
        }
    }

    /// Parses a lowercase status token.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim() {
            "active" => Some(Self::Active),
            "attention" => Some(Self::Attention),
            "passive" => Some(Self::Passive),
            _ => None,
        }
    }
}

/// Icon descriptor supplied generically without pulling pixel-decoding crates into runtime.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TrayIcon {
    /// Theme icon or XDG StatusNotifier icon name (e.g. `"camera-photo"`, `"audio-volume-high"`).
    Named(String),
    /// Built-in OS symbol glyph identifier.
    Glyph(String),
    /// Content-hashed pixel bitmap metadata from a UI toolkit (such as Cranpose `ImageBitmap`).
    PixelHash {
        /// Icon width in pixels.
        width: u16,
        /// Icon height in pixels.
        height: u16,
        /// Content digest of the raster icon.
        hash: u64,
        /// Whether the icon renders as a monochrome template tinted to the top bar foreground.
        template: bool,
    },
}

impl TrayIcon {
    fn validate(&self) -> Result<(), TrayError> {
        match self {
            Self::Named(name) | Self::Glyph(name) => {
                if !valid_ident(name, MAX_TRAY_ID_BYTES) {
                    return Err(TrayError::InvalidIdentifier("invalid tray icon name"));
                }
            }
            Self::PixelHash { width, height, .. } => {
                if *width == 0 || *height == 0 {
                    return Err(TrayError::InvalidIdentifier(
                        "tray icon dimensions must be non-zero",
                    ));
                }
            }
        }
        Ok(())
    }
}

/// One typed entry inside a tray item's dropdown menu.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TrayMenuEntry {
    /// Clickable action command dispatched back to the owning app or service.
    Action {
        /// Unique action identifier within this tray item.
        action_id: String,
        /// Human-readable menu row label.
        label: String,
        /// Optional right-aligned keyboard shortcut hint string.
        shortcut_hint: Option<String>,
        /// Disabled items are rejected if invoked.
        enabled: bool,
    },
    /// Stateful checkbox / toggle row.
    Toggle {
        /// Unique action identifier within this tray item.
        action_id: String,
        /// Human-readable toggle row label.
        label: String,
        /// Current checked state.
        checked: bool,
        /// Disabled toggles are rejected if invoked.
        enabled: bool,
    },
    /// Visual divider between groups of commands.
    Separator,
    /// Nested submenu (allowed up to [`MAX_TRAY_SUBMENU_DEPTH`] levels deep).
    Submenu {
        /// Submenu title shown in parent menu.
        label: String,
        /// Disabled submenus block invoking any nested descendant entries.
        enabled: bool,
        /// Nested child entries.
        entries: Vec<TrayMenuEntry>,
    },
}

/// Caller-supplied specification when registering or updating a system tray item.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrayItemSpec {
    /// Per-owner stable key allowing idempotent updates without duplicate icons.
    pub item_key: String,
    /// Icon descriptor rendered in the Top System Bar.
    pub icon: TrayIcon,
    /// Hover tooltip text.
    pub tooltip: String,
    /// Optional short badge overlay text (such as counts or live indicator).
    pub badge: String,
    /// Current presence/attention status.
    pub status: TrayStatus,
    /// Optional action identifier fired on primary left-click when configured.
    pub primary_action_id: Option<String>,
    /// Bounded dropdown menu entries.
    pub menu: Vec<TrayMenuEntry>,
}

/// Live tray item held by [`SystemTrayRegistry`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrayItem {
    /// Registry-allocated opaque identifier.
    pub id: TrayId,
    /// Registry revision when this item was last created or updated.
    pub revision: u64,
    /// Authoritative application, container guest, or service owner.
    pub owner: TrayOwner,
    /// Per-owner stable item key.
    pub item_key: String,
    /// Current icon descriptor.
    pub icon: TrayIcon,
    /// Current tooltip string.
    pub tooltip: String,
    /// Current compact badge string.
    pub badge: String,
    /// Current item status.
    pub status: TrayStatus,
    /// Optional primary-click action identifier.
    pub primary_action_id: Option<String>,
    /// Validated dropdown menu tree.
    pub menu: Vec<TrayMenuEntry>,
}

/// Validated invocation routed from a tray icon or menu entry back to its [`TrayOwner`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrayInvocation {
    /// Invoked tray item identifier.
    pub tray_id: TrayId,
    /// Authoritative owner responsible for handling this invocation.
    pub owner: TrayOwner,
    /// Per-owner item key.
    pub item_key: String,
    /// Action identifier selected by the user.
    pub action_id: String,
    /// `true` when dispatched from [`SystemTrayRegistry::invoke_primary_action`].
    pub is_primary: bool,
    /// New checked state when a [`TrayMenuEntry::Toggle`] was flipped, otherwise `None`.
    pub toggled_to: Option<bool>,
}

/// Typed validation and routing error returned by [`SystemTrayRegistry`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TrayError {
    /// Single owner already holds [`MAX_TRAY_ITEMS_PER_OWNER`] active tray items.
    OwnerQuotaExceeded,
    /// Global tray registry reached [`MAX_GLOBAL_TRAY_ITEMS`] items.
    GlobalQuotaExceeded,
    /// Tray item menu exceeds [`MAX_TRAY_MENU_ENTRIES`] total entries.
    MenuEntryLimitExceeded,
    /// Submenu nesting exceeds [`MAX_TRAY_SUBMENU_DEPTH`].
    SubmenuDepthExceeded,
    /// Identifier is empty, oversized, or contains disallowed characters.
    InvalidIdentifier(&'static str),
    /// Text field exceeds length bound or contains control characters.
    InvalidText(&'static str),
    /// Two menu entries within one tray item share the same `action_id`.
    DuplicateActionId(String),
    /// Caller attempted to modify another owner's `item_key` collision or foreign item.
    ForeignOwner,
    /// No active tray item exists with this [`TrayId`].
    TrayNotFound(TrayId),
    /// Requested `action_id` does not exist inside this tray item.
    ActionNotFound(String),
    /// Action or one of its enclosing submenus is currently disabled.
    ActionDisabled(String),
}

impl Display for TrayError {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::OwnerQuotaExceeded => write!(f, "per-owner tray item limit exceeded"),
            Self::GlobalQuotaExceeded => write!(f, "global tray item limit exceeded"),
            Self::MenuEntryLimitExceeded => write!(f, "tray menu entry limit exceeded"),
            Self::SubmenuDepthExceeded => write!(f, "tray submenu nesting depth exceeded"),
            Self::InvalidIdentifier(msg) | Self::InvalidText(msg) => write!(f, "{msg}"),
            Self::DuplicateActionId(id) => write!(f, "duplicate tray action_id '{id}'"),
            Self::ForeignOwner => write!(f, "caller does not own target tray item"),
            Self::TrayNotFound(id) => write!(f, "tray item {} not found", id.0),
            Self::ActionNotFound(id) => write!(f, "tray action '{id}' not found"),
            Self::ActionDisabled(id) => write!(f, "tray action '{id}' is disabled"),
        }
    }
}

struct SeenMenuIds<'a> {
    items: [&'a str; MAX_TRAY_MENU_ENTRIES],
    len: usize,
}

impl<'a> SeenMenuIds<'a> {
    const fn new() -> Self {
        Self {
            items: [""; MAX_TRAY_MENU_ENTRIES],
            len: 0,
        }
    }

    fn contains(&self, id: &str) -> bool {
        self.items[..self.len].contains(&id)
    }

    fn insert(&mut self, id: &'a str) {
        if self.len < MAX_TRAY_MENU_ENTRIES {
            self.items[self.len] = id;
            self.len += 1;
        }
    }
}

fn validate_menu_tree<'a>(
    entries: &'a [TrayMenuEntry],
    depth: usize,
    total_count: &mut usize,
    seen_ids: &mut SeenMenuIds<'a>,
) -> Result<(), TrayError> {
    if depth > MAX_TRAY_SUBMENU_DEPTH {
        return Err(TrayError::SubmenuDepthExceeded);
    }
    for entry in entries {
        *total_count += 1;
        if *total_count > MAX_TRAY_MENU_ENTRIES {
            return Err(TrayError::MenuEntryLimitExceeded);
        }
        match entry {
            TrayMenuEntry::Action {
                action_id,
                label,
                shortcut_hint,
                ..
            } => {
                if !valid_ident(action_id, MAX_TRAY_ID_BYTES) {
                    return Err(TrayError::InvalidIdentifier("invalid tray action_id"));
                }
                if !valid_display_text(label, MAX_TRAY_LABEL_BYTES) {
                    return Err(TrayError::InvalidText("invalid tray action label"));
                }
                if let Some(hint) = shortcut_hint
                    && !valid_optional_text(hint, MAX_TRAY_HINT_BYTES)
                {
                    return Err(TrayError::InvalidText("invalid tray shortcut hint"));
                }
                if seen_ids.contains(action_id.as_str()) {
                    return Err(TrayError::DuplicateActionId(action_id.clone()));
                }
                seen_ids.insert(action_id.as_str());
            }
            TrayMenuEntry::Toggle {
                action_id, label, ..
            } => {
                if !valid_ident(action_id, MAX_TRAY_ID_BYTES) {
                    return Err(TrayError::InvalidIdentifier(
                        "invalid tray toggle action_id",
                    ));
                }
                if !valid_display_text(label, MAX_TRAY_LABEL_BYTES) {
                    return Err(TrayError::InvalidText("invalid tray toggle label"));
                }
                if seen_ids.contains(action_id.as_str()) {
                    return Err(TrayError::DuplicateActionId(action_id.clone()));
                }
                seen_ids.insert(action_id.as_str());
            }
            TrayMenuEntry::Separator => {}
            TrayMenuEntry::Submenu { label, entries, .. } => {
                if !valid_display_text(label, MAX_TRAY_LABEL_BYTES) {
                    return Err(TrayError::InvalidText("invalid tray submenu label"));
                }
                validate_menu_tree(entries, depth + 1, total_count, seen_ids)?;
            }
        }
    }
    Ok(())
}

impl TrayItemSpec {
    /// Validates identifiers, bounds, icon dimensions, menu limits, and submenu depth.
    pub fn validate(&self) -> Result<(), TrayError> {
        if !valid_ident(&self.item_key, MAX_TRAY_ID_BYTES) {
            return Err(TrayError::InvalidIdentifier("invalid tray item_key"));
        }
        self.icon.validate()?;
        if !valid_optional_text(&self.tooltip, MAX_TRAY_TOOLTIP_BYTES) {
            return Err(TrayError::InvalidText("invalid tray tooltip"));
        }
        if !valid_optional_text(&self.badge, MAX_TRAY_BADGE_BYTES) {
            return Err(TrayError::InvalidText("invalid tray badge"));
        }
        if let Some(primary) = &self.primary_action_id
            && !valid_ident(primary, MAX_TRAY_ID_BYTES)
        {
            return Err(TrayError::InvalidIdentifier("invalid primary_action_id"));
        }
        let mut total = 0usize;
        let mut seen = SeenMenuIds::new();
        validate_menu_tree(&self.menu, 0, &mut total, &mut seen)
    }
}

fn collect_menu_action_ids<'a>(entries: &'a [TrayMenuEntry], out: &mut SeenMenuIds<'a>) {
    for entry in entries {
        match entry {
            TrayMenuEntry::Action { action_id, .. } | TrayMenuEntry::Toggle { action_id, .. } => {
                if !out.contains(action_id.as_str()) {
                    out.insert(action_id.as_str());
                }
            }
            TrayMenuEntry::Separator => {}
            TrayMenuEntry::Submenu { entries, .. } => collect_menu_action_ids(entries, out),
        }
    }
}

fn count_menu_entries(entries: &[TrayMenuEntry]) -> usize {
    let mut n = 0usize;
    for entry in entries {
        n += 1;
        if let TrayMenuEntry::Submenu { entries, .. } = entry {
            n += count_menu_entries(entries);
        }
    }
    n
}

fn visit_menu_entries(
    entries: &[TrayMenuEntry],
    depth: usize,
    visitor: &mut impl FnMut(usize, &TrayMenuEntry),
) {
    for entry in entries {
        visitor(depth, entry);
        if let TrayMenuEntry::Submenu { entries, .. } = entry {
            visit_menu_entries(entries, depth + 1, visitor);
        }
    }
}

impl TrayItem {
    /// Returns the total count of entries across root and nested submenus with zero allocations.
    pub fn menu_entry_count(&self) -> usize {
        count_menu_entries(&self.menu)
    }

    /// Visits every menu entry in deterministic pre-order `(depth, entry)` with zero allocations.
    pub fn visit_menu(&self, mut visitor: impl FnMut(usize, &TrayMenuEntry)) {
        visit_menu_entries(&self.menu, 0, &mut visitor);
    }

    /// Diffs action/toggle IDs against `other`, calling `on_change(action_id, true)` for IDs
    /// added in `self` and `on_change(action_id, false)` for IDs removed from `other`, using
    /// stack buffers with zero heap allocations.
    pub fn diff_action_ids(&self, other: &Self, mut on_change: impl FnMut(&str, bool)) {
        let mut mine = SeenMenuIds::new();
        let mut theirs = SeenMenuIds::new();
        collect_menu_action_ids(&self.menu, &mut mine);
        collect_menu_action_ids(&other.menu, &mut theirs);
        for &id in &mine.items[..mine.len] {
            if !theirs.contains(id) {
                on_change(id, true);
            }
        }
        for &id in &theirs.items[..theirs.len] {
            if !mine.contains(id) {
                on_change(id, false);
            }
        }
    }
}

enum MenuLookupOutcome {
    NotFound,
    Disabled,
    InvokedAction,
    Toggled(bool),
}

fn invoke_in_menu(
    entries: &mut [TrayMenuEntry],
    action_id: &str,
    ancestors_enabled: bool,
) -> MenuLookupOutcome {
    for entry in entries {
        match entry {
            TrayMenuEntry::Action {
                action_id: id,
                enabled,
                ..
            } if id == action_id => {
                return if ancestors_enabled && *enabled {
                    MenuLookupOutcome::InvokedAction
                } else {
                    MenuLookupOutcome::Disabled
                };
            }
            TrayMenuEntry::Toggle {
                action_id: id,
                checked,
                enabled,
                ..
            } if id == action_id => {
                return if ancestors_enabled && *enabled {
                    *checked = !*checked;
                    MenuLookupOutcome::Toggled(*checked)
                } else {
                    MenuLookupOutcome::Disabled
                };
            }
            TrayMenuEntry::Submenu {
                enabled, entries, ..
            } => {
                let res = invoke_in_menu(entries, action_id, ancestors_enabled && *enabled);
                if !matches!(res, MenuLookupOutcome::NotFound) {
                    return res;
                }
            }
            _ => {}
        }
    }
    MenuLookupOutcome::NotFound
}

fn set_toggle_in_menu(entries: &mut [TrayMenuEntry], action_id: &str, next: bool) -> bool {
    for entry in entries {
        match entry {
            TrayMenuEntry::Toggle {
                action_id: id,
                checked,
                ..
            } if id == action_id => {
                *checked = next;
                return true;
            }
            TrayMenuEntry::Submenu { entries, .. } => {
                if set_toggle_in_menu(entries, action_id, next) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// Generic bounded registry tracking active system tray icons, menus, and invocations.
#[derive(Clone, Debug, Default)]
pub struct SystemTrayRegistry {
    next_id: u64,
    revision: u64,
    items: Vec<TrayItem>,
    recent_invocations: VecDeque<TrayInvocation>,
}

impl SystemTrayRegistry {
    /// Creates an empty system tray registry starting at revision `0`.
    pub const fn new() -> Self {
        Self {
            next_id: 1,
            revision: 0,
            items: Vec::new(),
            recent_invocations: VecDeque::new(),
        }
    }

    /// Monotonic revision bumped on every item add, update, toggle change, or reclamation.
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    /// All currently active tray items in registration order.
    pub fn items(&self) -> &[TrayItem] {
        &self.items
    }

    /// Looks up an active tray item by its [`TrayId`].
    pub fn get(&self, id: TrayId) -> Option<&TrayItem> {
        self.items.iter().find(|item| item.id == id)
    }

    /// Looks up an active tray item by `(owner, item_key)` with zero heap allocations.
    pub fn find_by_owner_key(&self, owner: &TrayOwner, item_key: &str) -> Option<&TrayItem> {
        self.items
            .iter()
            .find(|item| &item.owner == owner && item.item_key == item_key)
    }

    /// Populates `out` with all active tray items owned by `owner` without allocating when reused.
    pub fn items_for_owner_into<'a>(&'a self, owner: &TrayOwner, out: &mut Vec<&'a TrayItem>) {
        out.clear();
        for item in &self.items {
            if &item.owner == owner {
                out.push(item);
            }
        }
    }

    /// Populates `out` with active tray items updated since `min_revision` (exclusive) without
    /// allocating when reused.
    pub fn diff_items_since<'a>(&'a self, min_revision: u64, out: &mut Vec<&'a TrayItem>) {
        out.clear();
        for item in &self.items {
            if item.revision > min_revision {
                out.push(item);
            }
        }
    }

    /// Returns all active tray items owned by `owner`.
    pub fn items_for_owner(&self, owner: &TrayOwner) -> Vec<&TrayItem> {
        let mut out = Vec::new();
        self.items_for_owner_into(owner, &mut out);
        out
    }

    /// Recent validated invocations retained for diagnostics and replay assertions.
    pub fn recent_invocations(&self) -> &VecDeque<TrayInvocation> {
        &self.recent_invocations
    }

    fn bump_revision(&mut self) -> u64 {
        self.revision = self.revision.wrapping_add(1).max(1);
        self.revision
    }

    fn record_invocation_borrowed(
        &mut self,
        tray_id: TrayId,
        pos: usize,
        action_id: &str,
        is_primary: bool,
        toggled_to: Option<bool>,
    ) -> &TrayInvocation {
        if self.recent_invocations.len() >= MAX_RECENT_INVOCATIONS {
            let mut slot = self
                .recent_invocations
                .pop_front()
                .expect("non-empty invocation ring");
            let item = &self.items[pos];
            slot.tray_id = tray_id;
            slot.owner.assign_from(&item.owner);
            slot.item_key.clear();
            slot.item_key.push_str(&item.item_key);
            slot.action_id.clear();
            slot.action_id.push_str(action_id);
            slot.is_primary = is_primary;
            slot.toggled_to = toggled_to;
            self.recent_invocations.push_back(slot);
        } else {
            if self.recent_invocations.capacity() == 0 {
                self.recent_invocations
                    .reserve_exact(MAX_RECENT_INVOCATIONS);
            }
            let item = &self.items[pos];
            self.recent_invocations.push_back(TrayInvocation {
                tray_id,
                owner: item.owner.clone(),
                item_key: item.item_key.clone(),
                action_id: String::from(action_id),
                is_primary,
                toggled_to,
            });
        }
        self.recent_invocations
            .back()
            .expect("pushed invocation must exist")
    }

    /// Registers a new tray item for `owner`, or updates the matching `(owner, item_key)` entry.
    pub fn register(&mut self, owner: TrayOwner, spec: TrayItemSpec) -> Result<TrayId, TrayError> {
        owner.validate().map_err(TrayError::InvalidIdentifier)?;
        spec.validate()?;

        if let Some(pos) = self
            .items
            .iter()
            .position(|item| item.owner == owner && item.item_key == spec.item_key)
        {
            let rev = self.bump_revision();
            let item = &mut self.items[pos];
            item.revision = rev;
            item.icon = spec.icon;
            item.tooltip = spec.tooltip;
            item.badge = spec.badge;
            item.status = spec.status;
            item.primary_action_id = spec.primary_action_id;
            item.menu = spec.menu;
            return Ok(item.id);
        }

        let owner_count = self.items.iter().filter(|i| i.owner == owner).count();
        if owner_count >= MAX_TRAY_ITEMS_PER_OWNER {
            return Err(TrayError::OwnerQuotaExceeded);
        }
        if self.items.len() >= MAX_GLOBAL_TRAY_ITEMS {
            return Err(TrayError::GlobalQuotaExceeded);
        }

        let id = TrayId(self.next_id);
        self.next_id = self.next_id.wrapping_add(1).max(1);
        let rev = self.bump_revision();
        self.items.push(TrayItem {
            id,
            revision: rev,
            owner,
            item_key: spec.item_key,
            icon: spec.icon,
            tooltip: spec.tooltip,
            badge: spec.badge,
            status: spec.status,
            primary_action_id: spec.primary_action_id,
            menu: spec.menu,
        });
        Ok(id)
    }

    /// Updates an existing tray item after verifying `owner` owns `tray_id`.
    pub fn update_item(
        &mut self,
        owner: &TrayOwner,
        tray_id: TrayId,
        spec: TrayItemSpec,
    ) -> Result<(), TrayError> {
        spec.validate()?;
        let Some(pos) = self.items.iter().position(|i| i.id == tray_id) else {
            return Err(TrayError::TrayNotFound(tray_id));
        };
        if &self.items[pos].owner != owner {
            return Err(TrayError::ForeignOwner);
        }
        if self
            .items
            .iter()
            .enumerate()
            .any(|(idx, item)| idx != pos && &item.owner == owner && item.item_key == spec.item_key)
        {
            return Err(TrayError::DuplicateActionId(spec.item_key));
        }
        let rev = self.bump_revision();
        let item = &mut self.items[pos];
        item.revision = rev;
        item.item_key = spec.item_key;
        item.icon = spec.icon;
        item.tooltip = spec.tooltip;
        item.badge = spec.badge;
        item.status = spec.status;
        item.primary_action_id = spec.primary_action_id;
        item.menu = spec.menu;
        Ok(())
    }

    /// Updates the checked state of a [`TrayMenuEntry::Toggle`] owned by `owner`.
    pub fn set_toggle_checked(
        &mut self,
        owner: &TrayOwner,
        tray_id: TrayId,
        action_id: &str,
        checked: bool,
    ) -> Result<(), TrayError> {
        if !valid_ident(action_id, MAX_TRAY_ID_BYTES) {
            return Err(TrayError::InvalidIdentifier("invalid tray action_id"));
        }
        let Some(pos) = self.items.iter().position(|i| i.id == tray_id) else {
            return Err(TrayError::TrayNotFound(tray_id));
        };
        if &self.items[pos].owner != owner {
            return Err(TrayError::ForeignOwner);
        }
        if !set_toggle_in_menu(&mut self.items[pos].menu, action_id, checked) {
            return Err(TrayError::ActionNotFound(String::from(action_id)));
        }
        let rev = self.bump_revision();
        self.items[pos].revision = rev;
        Ok(())
    }

    /// Updates status and badge text on an owned tray item without replacing its full menu.
    pub fn set_status_and_badge(
        &mut self,
        owner: &TrayOwner,
        tray_id: TrayId,
        status: TrayStatus,
        badge: &str,
    ) -> Result<(), TrayError> {
        if !valid_optional_text(badge, MAX_TRAY_BADGE_BYTES) {
            return Err(TrayError::InvalidText("invalid tray badge"));
        }
        let Some(pos) = self.items.iter().position(|i| i.id == tray_id) else {
            return Err(TrayError::TrayNotFound(tray_id));
        };
        if &self.items[pos].owner != owner {
            return Err(TrayError::ForeignOwner);
        }
        let rev = self.bump_revision();
        let item = &mut self.items[pos];
        item.revision = rev;
        item.status = status;
        item.badge.clear();
        item.badge.push_str(badge);
        Ok(())
    }

    /// Unregisters a single tray item owned by `owner`. Rejects cross-owner unregistration.
    pub fn unregister(&mut self, owner: &TrayOwner, tray_id: TrayId) -> Result<(), TrayError> {
        let Some(pos) = self.items.iter().position(|i| i.id == tray_id) else {
            return Err(TrayError::TrayNotFound(tray_id));
        };
        if &self.items[pos].owner != owner {
            return Err(TrayError::ForeignOwner);
        }
        self.items.remove(pos);
        self.bump_revision();
        Ok(())
    }

    /// Validates and routes `action_id` within `tray_id`, returning a borrowed reference into
    /// recent-invocation storage with zero heap allocations once the invocation ring is warm.
    pub fn invoke_menu_action_ref(
        &mut self,
        tray_id: TrayId,
        action_id: &str,
    ) -> Result<&TrayInvocation, TrayError> {
        if !valid_ident(action_id, MAX_TRAY_ID_BYTES) {
            return Err(TrayError::InvalidIdentifier("invalid tray action_id"));
        }
        let Some(pos) = self.items.iter().position(|i| i.id == tray_id) else {
            return Err(TrayError::TrayNotFound(tray_id));
        };
        let outcome = invoke_in_menu(&mut self.items[pos].menu, action_id, true);
        let toggled_to = match outcome {
            MenuLookupOutcome::NotFound => {
                return Err(TrayError::ActionNotFound(String::from(action_id)));
            }
            MenuLookupOutcome::Disabled => {
                return Err(TrayError::ActionDisabled(String::from(action_id)));
            }
            MenuLookupOutcome::InvokedAction => None,
            MenuLookupOutcome::Toggled(state) => {
                let rev = self.bump_revision();
                self.items[pos].revision = rev;
                Some(state)
            }
        };
        Ok(self.record_invocation_borrowed(tray_id, pos, action_id, false, toggled_to))
    }

    /// Validates and routes `action_id` within `tray_id` back to the item's authoritative owner.
    pub fn invoke_menu_action(
        &mut self,
        tray_id: TrayId,
        action_id: &str,
    ) -> Result<TrayInvocation, TrayError> {
        self.invoke_menu_action_ref(tray_id, action_id).cloned()
    }

    /// Same as [`Self::invoke_menu_action`], additionally asserting ownership matches `expected_owner`.
    pub fn invoke_owned_menu_action(
        &mut self,
        expected_owner: &TrayOwner,
        tray_id: TrayId,
        action_id: &str,
    ) -> Result<TrayInvocation, TrayError> {
        let Some(item) = self.get(tray_id) else {
            return Err(TrayError::TrayNotFound(tray_id));
        };
        if &item.owner != expected_owner {
            return Err(TrayError::ForeignOwner);
        }
        self.invoke_menu_action(tray_id, action_id)
    }

    /// Invokes the configured `primary_action_id` on `tray_id` without allocating in steady state.
    pub fn invoke_primary_action_ref(
        &mut self,
        tray_id: TrayId,
    ) -> Result<&TrayInvocation, TrayError> {
        let Some(pos) = self.items.iter().position(|i| i.id == tray_id) else {
            return Err(TrayError::TrayNotFound(tray_id));
        };
        let Some(primary_len) = self.items[pos].primary_action_id.as_deref().map(str::len) else {
            return Err(TrayError::ActionNotFound(String::from("primary")));
        };
        if primary_len <= MAX_TRAY_ID_BYTES {
            let mut action_buf = [0u8; MAX_TRAY_ID_BYTES];
            if let Some(src) = self.items[pos].primary_action_id.as_deref() {
                action_buf[..primary_len].copy_from_slice(src.as_bytes());
            }
            let action_id = core::str::from_utf8(&action_buf[..primary_len])
                .map_err(|_| TrayError::InvalidIdentifier("invalid primary_action_id"))?;
            let toggled_to = match invoke_in_menu(&mut self.items[pos].menu, action_id, true) {
                MenuLookupOutcome::Disabled => {
                    return Err(TrayError::ActionDisabled(String::from(action_id)));
                }
                MenuLookupOutcome::NotFound | MenuLookupOutcome::InvokedAction => None,
                MenuLookupOutcome::Toggled(state) => {
                    let rev = self.bump_revision();
                    self.items[pos].revision = rev;
                    Some(state)
                }
            };
            Ok(self.record_invocation_borrowed(tray_id, pos, action_id, true, toggled_to))
        } else {
            let action_id = self.items[pos]
                .primary_action_id
                .clone()
                .unwrap_or_default();
            let toggled_to = match invoke_in_menu(&mut self.items[pos].menu, &action_id, true) {
                MenuLookupOutcome::Disabled => return Err(TrayError::ActionDisabled(action_id)),
                MenuLookupOutcome::NotFound | MenuLookupOutcome::InvokedAction => None,
                MenuLookupOutcome::Toggled(state) => {
                    let rev = self.bump_revision();
                    self.items[pos].revision = rev;
                    Some(state)
                }
            };
            Ok(self.record_invocation_borrowed(tray_id, pos, &action_id, true, toggled_to))
        }
    }

    /// Invokes the configured `primary_action_id` on `tray_id`.
    pub fn invoke_primary_action(&mut self, tray_id: TrayId) -> Result<TrayInvocation, TrayError> {
        self.invoke_primary_action_ref(tray_id).cloned()
    }

    /// Removes every tray item belonging to `owner` on client exit. Returns removed count.
    pub fn reclaim_owner(&mut self, owner: &TrayOwner) -> usize {
        let before = self.items.len();
        self.items.retain(|item| &item.owner != owner);
        let removed = before - self.items.len();
        if removed > 0 {
            self.bump_revision();
        }
        removed
    }

    /// Removes every tray item belonging to native run `run_id`. Returns removed count.
    pub fn reclaim_run(&mut self, run_id: RunId) -> usize {
        let before = self.items.len();
        self.items.retain(|item| !item.owner.matches_run(run_id));
        let removed = before - self.items.len();
        if removed > 0 {
            self.bump_revision();
        }
        removed
    }

    /// Removes every tray item owned by any program in guest session `binding_id`.
    pub fn reclaim_guest_session(&mut self, binding_id: u64) -> usize {
        let before = self.items.len();
        self.items
            .retain(|item| !item.owner.matches_guest_binding(binding_id));
        let removed = before - self.items.len();
        if removed > 0 {
            self.bump_revision();
        }
        removed
    }
}
