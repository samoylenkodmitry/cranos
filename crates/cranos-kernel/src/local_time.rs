//! Local time of the desktop and of the Linux guests. The hardware clock stays in UTC.

use alloc::format;
use alloc::string::String;

use cranos_runtime::time_zone::{self, DateTime, Zone, offset_text};

use crate::sync::SpinMutex;
use crate::{ext4, kprintln, openai, power, system_config};

/// Zone of a Linux system on the disks of this computer.
static FOUND: SpinMutex<Option<Zone>> = SpinMutex::new(None);

/// Looks for the zone after the disks are ready. The result stays out of the settings file, so a
/// change of the Linux system counts at the next start.
pub fn find_zone() {
    let found = (0..ext4::volume_count())
        .filter_map(|vol| ext4::link_target(&format!("vol{vol}:/etc/localtime")))
        .find_map(|target| Zone::from_link(&target));
    if let Some(zone) = found {
        kprintln!("[time] a Linux system on the disk uses the zone {}", zone.name());
        *FOUND.lock() = found;
    }
}

pub fn found_zone() -> Option<Zone> {
    *FOUND.lock()
}

/// Zone that the user chose, or the one of the Linux system, or UTC.
pub fn zone() -> Zone {
    system_config::time().zone.or_else(found_zone).unwrap_or(Zone::UTC)
}

/// Unix time of the hardware clock. A clock without a valid date gives `None`.
fn unix_now() -> Option<i64> {
    let r = power::rtc_utc();
    ((1..=12).contains(&r.month) && (1..=31).contains(&r.day))
        .then(|| openai::rtc_to_unix_secs(r.year, r.month, r.day, r.hour, r.minute, r.second) as i64)
}

pub fn now() -> Option<DateTime> {
    unix_now().map(|now| DateTime::local(now, zone()))
}

/// Date and time of the menu bar, as in `Wed Dec 23   14:05`. The word UTC tells a person that no
/// zone is known.
pub fn clock_text() -> String {
    let Some(now) = now() else {
        return String::from("--:--");
    };
    let utc = if zone() == Zone::UTC { " UTC" } else { "" };
    format!("{}   {}{utc}", now.short_date(), system_config::time().clock.time(&now))
}

/// City and offset, as in `Berlin, UTC+1`.
pub fn zone_text() -> String {
    let zone = zone();
    match offset_text(zone.offset(unix_now().unwrap_or(0))) {
        _ if zone == Zone::UTC => String::from("UTC"),
        offset => format!("{}, {offset}", zone.city()),
    }
}

/// Date of a file for a list, as in `Today, 14:05`. The argument is a Unix time.
#[allow(dead_code)] // The Files window uses it next.
pub fn file_date(at: i64) -> String {
    time_zone::file_date(at, unix_now().unwrap_or(at), zone(), system_config::time().clock)
}
