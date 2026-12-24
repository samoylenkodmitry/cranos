//! The time of the whole computer: [`unix_now`] for the desktop, the guests, the files and the check of
//! certificates, and the local time of the desktop. The hardware clock stays in UTC.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use core::task::{Context, Poll, Waker};

use cranos_runtime::sntp::{self, Judge, NetworkClock, SntpSample};
use cranos_runtime::time_zone::{self, DateTime, Zone, offset_text};
use cranos_runtime::unix_clock::UnixClock;
use cranos_runtime::vfs_bridge::{OP_READDIR, OP_READLINK, STATUS_OK, unpack_readdir_page};
use cranos_runtime::zone_search::{self, Disks, LINK};

use crate::sync::SpinMutex;
use crate::ui_kit::Shared;
use crate::{cpu, ext4, kprintln, lock_screen, storage_bridge, system_config, system_ui, tools};

mod hardware_clock;

/// The one clock. Every core reads it without a lock.
static CLOCK: UnixClock = UnixClock::new();
/// Unix time of the build. A time server cannot give an earlier time.
pub const BUILT: i64 = unix_time(env!("CRANOS_BUILD_TIME"));
/// The rate of the processor and the one of the hardware clock differ by some seconds in a day.
const HARDWARE_CLOCK_STEP_NS: u64 = 600 * 1_000_000_000;
static NEXT_LOOK_NS: AtomicU64 = AtomicU64::new(0);
static NO_SERVERS: AtomicBool = AtomicBool::new(false);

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

/// The last good answer of a time server. [`CLOCK`] has its time.
static NETWORK_CLOCK: SpinMutex<NetworkClock> = SpinMutex::new(NetworkClock::new());

/// Count of malformed, spoofed, or unsynchronized SNTP replies rejected since boot.
static SNTP_REJECTED: AtomicU32 = AtomicU32::new(0);

/// Looks for the zone after the disks are ready, but only when the settings have none. The result goes
/// into the settings, so CranOS reads the files of a Linux system one time.
pub fn find_zone() {
    if system_config::time().zone.is_some() {
        SEARCH.lock().question = Question::Due;
        return;
    }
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
        Service::NotAsked if storage_bridge::is_service_ready() && system_config::time().zone.is_none() => {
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
    // The service can still find a zone.
    let later = matches!(search.service, Service::Reads(_))
        || (tools::is_storage_service_running() && !storage_bridge::is_service_ready());
    let chosen = system_config::time().zone;
    if later && chosen.is_none() {
        return false;
    }
    if let Some(zone) = chosen.or_else(found_zone) {
        search.question = Question::Done;
        if chosen.is_none() {
            system_config::guess(|config| config.time.zone = Some(zone));
        }
        let mut s = shared.borrow_mut();
        s.desktop.notices.list.answered(system_ui::TIME_ZONE);
        s.notify();
        return true;
    }
    // Nobody sees a question behind the lock screen.
    if search.question == Question::Asked || lock_screen::is_shown() {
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

const fn unix_time(digits: &str) -> i64 {
    let (digits, mut time, mut at) = (digits.as_bytes(), 0, 0);
    while at < digits.len() {
        assert!(digits[at].is_ascii_digit(), "CRANOS_BUILD_TIME is no Unix time");
        time = time * 10 + (digits[at] - b'0') as i64;
        at += 1;
    }
    time
}

/// Takes the hardware clock until a time server gives a good answer. The first core calls this at the
/// start and then in each pass of the desktop.
pub fn follow_hardware_clock() {
    let now = cpu::now_nanos();
    if now < NEXT_LOOK_NS.load(Ordering::Relaxed) || NETWORK_CLOCK.lock().sample().is_some() {
        return;
    }
    NEXT_LOOK_NS.store(now + HARDWARE_CLOCK_STEP_NS, Ordering::Relaxed);
    match hardware_clock::read() {
        Some(unix) if CLOCK.follow(unix, cpu::now_nanos()) => kprintln!("[time] the hardware clock gives unix={unix}"),
        Some(_) => {}
        None => kprintln!("[time] the hardware clock has no valid date"),
    }
}

/// Current Unix time in seconds. This is the only source of the time. Every core can call it. It gives
/// `None` while the hardware clock has no valid date and no time server answered.
pub fn unix_now() -> Option<i64> {
    CLOCK.now(cpu::now_nanos())
}

/// [`unix_now`] in nanoseconds.
pub fn unix_now_ns() -> Option<i64> {
    CLOCK.now_ns(cpu::now_nanos())
}

/// Unix time for a guest. A guest cannot run without a time, so it counts from the day of the build
/// while the time is unknown. The network tool of a guest ends after the answer -1 and after a time in 1970.
pub fn unix_or_built() -> u64 {
    unix_now().unwrap_or_else(|| BUILT + (cpu::now_nanos() / 1_000_000_000) as i64) as u64
}

/// The exact time for a guest that corrects its clock while it runs. Zero says that the time is unknown.
/// The guest keeps its clock then.
pub fn guest_ns() -> u64 {
    unix_now_ns().and_then(|now| u64::try_from(now).ok()).unwrap_or(0)
}

/// The answer to `HC_CLOCK`. The guest asks for the exact time with 1, for the look of the desktop with 2
/// and for its scale with 3. It gets the seconds else.
pub fn guest_answer(question: u64) -> u64 {
    match question {
        1 => guest_ns(),
        2 => cranos_shell::theme::guest_answer(),
        3 => crate::fb::scale_120(),
        _ => unix_or_built(),
    }
}

/// Text of the settings about the source of the time.
pub fn source_text() -> String {
    let answer = NETWORK_CLOCK.lock().sample().map(|sample| sample.unix_secs());
    let at = answer.map(|at| system_config::time().clock.time(&DateTime::local(at, zone())));
    sntp::source_text(system_config::time().network, !NO_SERVERS.load(Ordering::Relaxed), at.as_deref())
}

/// `net.cfg` turns the time servers off.
pub fn set_no_servers() {
    NO_SERVERS.store(true, Ordering::Relaxed);
}

/// Date and time in UTC, as in `2026-12-23 14:05:09 UTC`.
pub fn utc_text() -> String {
    unix_now().map(DateTime::from_unix).map_or_else(
        || String::from("unknown"),
        |t| format!("{:04}-{:02}-{:02} {:02}:{:02}:{:02} UTC", t.year, t.month, t.day, t.hour, t.minute, t.second),
    )
}

/// Checks the answers of time servers against the present time and the build of this CranOS.
pub fn judge(one_server: bool) -> Judge {
    Judge::new(CLOCK.at_boot(), BUILT, one_server)
}

/// Takes a good answer. The hardware clock stays as it is.
pub fn apply_network_sample(sample: SntpSample, server: String) {
    let before = unix_now();
    CLOCK.set(sample.unix_ns, sample.mono_ns);
    kprintln!(
        "[time] SNTP synced via {} (stratum {}, rtt {}ms, unix={}, before={:?})",
        server,
        sample.stratum,
        sample.delay_ns / 1_000_000,
        sample.unix_secs(),
        before
    );
    NETWORK_CLOCK.lock().apply_sample(sample, server);
}

/// Records an invalid, unsynchronized, or spoofed SNTP reply datagram.
pub fn record_sntp_rejection() {
    SNTP_REJECTED.fetch_add(1, Ordering::Relaxed);
}

/// Read-only JSON snapshot for `GET /time`.
pub fn status_json() -> String {
    let unix = unix_now();
    let (synced, syncs, stratum, delay_ms, server) = {
        let guard = NETWORK_CLOCK.lock();
        let sample = guard.sample();
        (
            sample.is_some(),
            guard.sync_count(),
            sample.map(|s| s.stratum),
            sample.map(|s| s.delay_ns / 1_000_000),
            guard.server().map(String::from),
        )
    };
    let rejected = SNTP_REJECTED.load(Ordering::Relaxed);
    let z = zone();
    serde_json::json!({
        "ok": true,
        "unix": unix,
        "rtc_unix": hardware_clock::read(),
        "built": BUILT,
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
