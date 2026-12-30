//! Stacked notification banners, session-end progress panels, and snap-zone preview overlays.

mod banners;
mod end_panels;
mod snap_preview;
mod stack;

pub(super) use snap_preview::SnapPreview;
pub(super) use stack::Notifications;
