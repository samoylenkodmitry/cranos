//! The time of the whole computer: [`unix_now`] for the desktop, the guests, the files and the check of
//! certificates, and the local time of the desktop. The hardware clock stays in UTC.

mod clock;
mod format;
mod hardware_clock;
mod zone_discovery;

pub use clock::{
    BUILT, apply_network_sample, follow_hardware_clock, guest_answer, guest_ns, judge,
    record_sntp_rejection, resume_after_s3, set_no_servers, unix_now, unix_now_ns, unix_or_built,
};
pub use format::{
    clock_text, now, source_text, status_json, utc_text, write_clock_text_into, zone_text,
};
pub use zone_discovery::{find_zone, found_zone, poll, zone, zones_differ};
