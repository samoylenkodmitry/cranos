//! Local time of the desktop and of the Linux guests. The hardware clock stays in UTC.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicU32, Ordering};
use core::task::{Context, Poll, Waker};

use cranos_runtime::sntp::{NetworkClock, SntpSample};
use cranos_runtime::time_zone::{self, DateTime, Zone, offset_text};
use cranos_runtime::vfs_bridge::{OP_READDIR, OP_READLINK, STATUS_OK, unpack_readdir_page};
use cranos_runtime::zone_search::{self, Disks, LINK};

use crate::sync::SpinMutex;
use crate::ui_kit::Shared;
use crate::{cpu, ext4, kprintln, lock_screen, openai, power, storage_bridge, system_config, system_ui, tools};

/// Zones of the Linux systems on the disks of this computer.
static FOUND: SpinMutex<Vec<Zone>> = SpinMutex::new(Vec::new());

static SEARCH: SpinMutex<Search> = SpinMutex::new(Search { question: Question::Wait, service: Service::NotAsked });

struct Search {
    question: Question,
    service: Service,
}

/// The question for the city of the person.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Question {
    /// The desktop still looks for the disks.
    Wait,
    Due,
    Asked,
    /// The zone is known.
    Done,
}

enum Service {
    NotAsked,
    Reads(Pin<Box<dyn Future<Output = Vec<Zone>> + Send>>),
    Asked,
}

/// Network-synchronized Unix clock anchored to `cpu::now_nanos()`. Hardware RTC stays in UTC.
static NETWORK_CLOCK: SpinMutex<NetworkClock> = SpinMutex::new(NetworkClock::new());

/// Count of malformed, spoofed, or unsynchronized SNTP replies rejected since boot.
static SNTP_REJECTED: AtomicU32 = AtomicU32::new(0);

/// Looks for the zone after the disks are ready. The result stays out of the settings file, so a
/// change of the Linux system counts at the next start.
pub fn find_zone() {
    let links = (0..ext4::volume_count()).filter_map(|vol| ext4::link_target(&format!("vol{vol}:{LINK}")));
    add_zones(links.filter_map(|target| Zone::from_link(&target)).collect());
    SEARCH.lock().question = Question::Due;
}

fn add_zones(zones: Vec<Zone>) {
    for zone in &zones {
        kprintln!("[time] a Linux system on the disk uses the zone {}", zone.name());
    }
    FOUND.lock().extend(zones);
}

/// The zone of the Linux systems on this computer.
pub fn found_zone() -> Option<Zone> {
    zone_search::common(&FOUND.lock())
}

/// The Linux systems on this computer have different zones, so none of them counts.
pub fn zones_differ() -> bool {
    let found = FOUND.lock();
    !found.is_empty() && zone_search::common(&found).is_none()
}

/// Looks at the disks that only the storage service reads, once it runs. When no disk gives a zone, this
/// asks the person, once at each start. Returns `true` when the desktop changed.
pub fn poll(shared: &Shared) -> bool {
    let mut search = SEARCH.lock();
    if search.question == Question::Wait {
        return false;
    }
    match &mut search.service {
        Service::NotAsked if storage_bridge::is_service_ready() => {
            search.service = Service::Reads(Box::pin(zones_of_service()));
        }
        Service::Reads(work) => {
            if let Poll::Ready(zones) = work.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
                search.service = Service::Asked;
                add_zones(zones);
                // The new zones can differ from the first one.
                if search.question == Question::Done {
                    search.question = Question::Due;
                }
            }
        }
        Service::NotAsked | Service::Asked => {}
    }
    if search.question == Question::Done {
        return false;
    }
    if system_config::time().zone.or_else(found_zone).is_some() {
        search.question = Question::Done;
        let mut s = shared.borrow_mut();
        s.desktop.notices.list.answered(system_ui::TIME_ZONE);
        s.notify();
        return true;
    }
    // The service can still find a zone. Nobody sees a question behind the lock screen.
    let later = matches!(search.service, Service::Reads(_))
        || (tools::is_storage_service_running() && !storage_bridge::is_service_ready());
    if search.question == Question::Asked || later || lock_screen::is_shown() {
        return false;
    }
    search.question = Question::Asked;
    let mut s = shared.borrow_mut();
    s.desktop.notices.list.ask("The clock shows UTC. Choose your city.", system_ui::TIME_ZONE, cpu::now_nanos());
    s.notify();
    true
}

/// Zones on the disks that the storage service mounted.
async fn zones_of_service() -> Vec<Zone> {
    let mut zones = Vec::new();
    for (volume, kind) in storage_bridge::service_volumes() {
        if zone_search::needs_service(kind) {
            zones.extend(zone_search::zones(&ServiceDisks, &volume, kind).await);
        }
    }
    zones
}

struct ServiceDisks;

impl ServiceDisks {
    /// `limit` is the number of bytes in the answer.
    async fn ask(volume: &str, op: u16, limit: u32, path: &str) -> Option<Vec<u8>> {
        let path = format!("/{volume}{path}").into_bytes();
        let reply = storage_bridge::execute_vfs2_rpc_async(volume, false, op, 0, limit, 0, 0, path).await.ok()?;
        (reply.status == STATUS_OK).then_some(reply.payload)
    }
}

impl Disks for ServiceDisks {
    async fn link(&self, volume: &str, path: &str) -> Option<String> {
        String::from_utf8(Self::ask(volume, OP_READLINK, 0, path).await?).ok()
    }

    async fn folders(&self, volume: &str) -> Vec<String> {
        let page = Self::ask(volume, OP_READDIR, 64 * 1024, "").await.unwrap_or_default();
        let entries = unpack_readdir_page(&page).unwrap_or_default();
        entries.into_iter().filter(|entry| entry.is_dir).map(|entry| entry.name).collect()
    }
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
