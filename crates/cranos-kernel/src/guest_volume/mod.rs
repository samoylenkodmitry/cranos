//! Writable block grant for one provisioned NVMe namespace, verified GPT partition,
//! or verified non-sparse extent-mapped `CRANVOL1` file under `volN:/cranos/homes/*.img`.
//! This path never formats media and never mutates host ext4 filesystem metadata.

mod closing;
mod discover;
mod grant;
mod volume;

pub use closing::{closed, is_closing, poll_closing};
pub use discover::discover_all_homes;
pub use volume::{Volume, ready};
