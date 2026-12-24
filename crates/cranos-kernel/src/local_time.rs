//! Local time of the desktop and of the Linux guests. The hardware clock stays in UTC.

use alloc::format;
use alloc::string::String;
use core::sync::atomic::{AtomicU32, Ordering};

use cranos_runtime::sntp::{NetworkClock, SntpSample};
use cranos_runtime::time_zone::{self, DateTime, Zone, offset_text};

use crate::sync::SpinMutex;
use crate::{cpu, ext4, kprintln, openai, power, system_config};

/// Zone of a Linux system on the disks of this computer.
static FOUND: SpinMutex<Option<Zone>> = SpinMutex::new(None);

/// Network-synchronized Unix clock anchored to `cpu::now_nanos()`. Hardware RTC stays in UTC.
static NETWORK_CLOCK: SpinMutex<NetworkClock> = SpinMutex::new(NetworkClock::new());

/// Count of malformed, spoofed, or unsynchronized SNTP replies rejected since boot.
static SNTP_REJECTED: AtomicU32 = AtomicU32::new(0);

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

/// Unix time of the hardware clock in UTC. A clock without a valid date gives `None`.
pub fn rtc_unix_now() -> Option<i64> {
    let r = power::rtc_utc();
    r.is_date()
        .then(|| openai::rtc_to_unix_secs(r.year, r.month, r.day, r.hour, r.minute, r.second) as i64)
}

/// Current Unix time in seconds, preferring synced network time and falling back to hardware RTC.
pub fn unix_now() -> Option<i64> {
    NETWORK_CLOCK
        .lock()
        .unix_secs(cpu::now_nanos())
        .or_else(rtc_unix_now)
}

/// Current Unix time in seconds without touching hardware CMOS ports (safe from any core).
pub fn unix_now_fast() -> Option<i64> {
    NETWORK_CLOCK
        .lock()
        .unix_secs(cpu::now_nanos())
        .or_else(|| power::unix_secs_fast().map(|secs| secs as i64))
}

/// Applies a validated SNTP time sample without modifying the hardware RTC.
pub fn apply_network_sample(sample: SntpSample, server: String) {
    NETWORK_CLOCK.lock().apply_sample(sample, server);
}

/// Records an invalid, unsynchronized, or spoofed SNTP reply datagram.
pub fn record_sntp_rejection() {
    SNTP_REJECTED.fetch_add(1, Ordering::Relaxed);
}

/// Read-only JSON snapshot for `GET /time`.
pub fn status_json() -> String {
    let mono_ns = cpu::now_nanos();
    let rtc_unix = rtc_unix_now();
    let (synced, syncs, stratum, delay_ms, server, net_unix) = {
        let guard = NETWORK_CLOCK.lock();
        let sample = guard.sample();
        (
            sample.is_some(),
            guard.sync_count(),
            sample.map(|s| s.stratum),
            sample.map(|s| s.delay_ns / 1_000_000),
            guard.server().map(String::from),
            guard.unix_secs(mono_ns),
        )
    };
    let unix = net_unix.or(rtc_unix);
    let rejected = SNTP_REJECTED.load(Ordering::Relaxed);
    let z = zone();
    serde_json::json!({
        "ok": true,
        "unix": unix,
        "rtc_unix": rtc_unix,
        "synced": synced,
        "syncs": syncs,
        "rejected": rejected,
        "stratum": stratum,
        "delay_ms": delay_ms,
        "server": server,
        "clock": format_clock_text(unix, z),
        "zone": z.name(),
    })
    .to_string()
}

pub fn now() -> Option<DateTime> {
    unix_now().map(|now| DateTime::local(now, zone()))
}

fn format_clock_text(unix: Option<i64>, z: Zone) -> String {
    let Some(now) = unix.map(|u| DateTime::local(u, z)) else {
        return String::from("--:--");
    };
    let utc = if z == Zone::UTC { " UTC" } else { "" };
    format!("{}   {}{utc}", now.short_date(), system_config::time().clock.time(&now))
}

/// Date and time of the menu bar, as in `Wed Dec 23   14:05`. The word UTC tells a person that no
/// zone is known.
pub fn clock_text() -> String {
    format_clock_text(unix_now(), zone())
}

/// City and offset, as in `Tokyo, UTC+9`.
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
