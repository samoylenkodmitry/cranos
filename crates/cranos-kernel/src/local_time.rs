//! The time of the whole computer: [`unix_now`] for the desktop, the guests, the files and the check of
//! certificates, and the local time of the desktop. The hardware clock stays in UTC.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use core::task::{Context, Poll, Waker};

use cranos_runtime::guest_tools::PassedImages;
use cranos_runtime::kernel_audio_acpi_native_hotpath::{
    extract_readdir_dir_names_into, format_ext4_vol_link_stack, write_service_vfs_path_bytes_into,
};
use cranos_runtime::kernel_core_loop_hotpath::{
    LocalTimeStatusSnapshot, write_local_time_status_json_into, write_menu_clock_text_into,
    write_utc_datetime_into, write_zone_label_into,
};
use cranos_runtime::kernel_llm_loader_audio_idt_hotpath::append_local_time_source_text_into;
use cranos_runtime::sntp::{Judge, NetworkClock, SntpSample};
use cranos_runtime::time_zone::{self, DateTime, Zone};
use cranos_runtime::unix_clock::UnixClock;
use cranos_runtime::vfs_bridge::{OP_READDIR, OP_READLINK, STATUS_OK};
use cranos_runtime::zone_search::{self, Disks, LINK};

use crate::sync::SpinMutex;
use crate::ui_kit::Shared;
use crate::{cpu, ext4, kprintln, lock_screen, storage_bridge, system_config, system_ui, tools};

mod hardware_clock;

static CLOCK: UnixClock = UnixClock::new();
/// Unix time of the build. A time server cannot give an earlier time.
pub const BUILT: i64 = unix_time(env!("CRANOS_BUILD_TIME"));
const HARDWARE_CLOCK_STEP_NS: u64 = 600 * 1_000_000_000;
static NEXT_LOOK_NS: AtomicU64 = AtomicU64::new(0);
static NO_SERVERS: AtomicBool = AtomicBool::new(false);

static FOUND: SpinMutex<Vec<Zone>> = SpinMutex::new(Vec::new());

static SEARCH: SpinMutex<Search> = SpinMutex::new(Search {
    question: Question::Wait,
    service: Service::NotAsked,
});

struct Search {
    question: Question,
    service: Service,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Question {
    Wait,
    Due,
    Asked,
    Done,
}

enum Service {
    NotAsked,
    Reads(Pin<Box<dyn Future<Output = Vec<Zone>> + Send>>),
    Asked,
}

static NETWORK_CLOCK: SpinMutex<NetworkClock> = SpinMutex::new(NetworkClock::new());

static SNTP_REJECTED: AtomicU32 = AtomicU32::new(0);

/// Looks for the zone after the disks are ready, but only when the settings have none. The result goes
/// into the settings, so CranOS reads the files of a Linux system one time.
pub fn find_zone() {
    if system_config::time().zone.is_some() {
        SEARCH.lock().question = Question::Due;
        return;
    }
    let mut path_buf = [0u8; 64];
    let mut stack_zones = [Zone::UTC; 8];
    let mut stack_len = 0usize;
    let mut overflow: Vec<Zone> = Vec::new();
    for vol in 0..ext4::volume_count() {
        let Some(link_path) = format_ext4_vol_link_stack(vol, LINK, &mut path_buf) else {
            continue;
        };
        if let Some(target) = ext4::link_target(link_path)
            && let Some(zone) = Zone::from_link(&target)
        {
            if stack_len < stack_zones.len() {
                stack_zones[stack_len] = zone;
                stack_len += 1;
            } else {
                overflow.push(zone);
            }
        }
    }
    if stack_len > 0 {
        add_zones(&stack_zones[..stack_len]);
    }
    if !overflow.is_empty() {
        add_zones(&overflow);
    }
    SEARCH.lock().question = Question::Due;
}

fn add_zones(zones: &[Zone]) {
    for zone in zones {
        kprintln!(
            "[time] a Linux system on the disk uses the zone {}",
            zone.name()
        );
    }
    FOUND.lock().extend_from_slice(zones);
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
        Service::NotAsked
            if storage_bridge::is_service_ready() && system_config::time().zone.is_none() =>
        {
            search.service = Service::Reads(Box::pin(zones_of_service()));
        }
        Service::Reads(work) => {
            if let Poll::Ready(zones) = work.as_mut().poll(&mut Context::from_waker(Waker::noop()))
            {
                search.service = Service::Asked;
                add_zones(&zones);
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
    s.desktop.notices.list.ask(
        "The clock shows UTC. Choose your city.",
        system_ui::TIME_ZONE,
        cpu::now_nanos(),
    );
    s.notify();
    true
}

async fn zones_of_service() -> Vec<Zone> {
    let vols = storage_bridge::service_volumes();
    let mut zones = Vec::with_capacity(vols.len());
    for (volume, kind) in vols {
        if zone_search::needs_service(kind) {
            zones.extend(zone_search::zones(&ServiceDisks, &volume, kind).await);
        }
    }
    zones
}

struct ServiceDisks;

impl ServiceDisks {
    async fn ask(volume: &str, op: u16, limit: u32, path: &str) -> Option<Vec<u8>> {
        let mut req_path = Vec::with_capacity(1 + volume.len() + path.len());
        write_service_vfs_path_bytes_into(volume, path, &mut req_path);
        let reply =
            storage_bridge::execute_vfs2_rpc_async(volume, false, op, 0, limit, 0, 0, req_path)
                .await
                .ok()?;
        (reply.status == STATUS_OK).then_some(reply.payload)
    }
}

impl Disks for ServiceDisks {
    async fn link(&self, volume: &str, path: &str) -> Option<String> {
        String::from_utf8(Self::ask(volume, OP_READLINK, 0, path).await?).ok()
    }

    async fn folders(&self, volume: &str) -> Vec<String> {
        let Some(page) = Self::ask(volume, OP_READDIR, 64 * 1024, "").await else {
            return Vec::new();
        };
        let mut dirs = Vec::new();
        if extract_readdir_dir_names_into(&page, &mut dirs).is_err() {
            dirs.clear();
        }
        dirs
    }
}

/// Zone that the user chose, or the one of the Linux system, or UTC.
pub fn zone() -> Zone {
    system_config::time()
        .zone
        .or_else(found_zone)
        .unwrap_or(Zone::UTC)
}

const fn unix_time(digits: &str) -> i64 {
    let (digits, mut time, mut at) = (digits.as_bytes(), 0, 0);
    while at < digits.len() {
        assert!(
            digits[at].is_ascii_digit(),
            "CRANOS_BUILD_TIME is no Unix time"
        );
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
        Some(unix) if CLOCK.follow(unix, cpu::now_nanos()) => {
            kprintln!("[time] the hardware clock gives unix={unix}")
        }
        Some(_) => {}
        None => kprintln!("[time] the hardware clock has no valid date"),
    }
}

/// Re-syncs Unix wall time from the hardware clock immediately after ACPI S3 resume because
/// monotonic uptime pauses during deep sleep while real wall-clock time advances.
pub fn resume_after_s3() {
    let now = cpu::now_nanos();
    NEXT_LOOK_NS.store(
        now.saturating_add(HARDWARE_CLOCK_STEP_NS),
        Ordering::Relaxed,
    );
    *NETWORK_CLOCK.lock() = NetworkClock::new();
    match hardware_clock::read() {
        Some(unix) if CLOCK.follow(unix, cpu::now_nanos()) => {
            kprintln!("[time] S3 resume hardware clock gives unix={unix}")
        }
        Some(_) => {}
        None => kprintln!("[time] S3 resume hardware clock has no valid date"),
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
    unix_now_ns()
        .and_then(|now| u64::try_from(now).ok())
        .unwrap_or(0)
}

static TOOLS_START: SpinMutex<PassedImages> = SpinMutex::new(PassedImages::new());

/// The answer to `HC_CLOCK`. The guest asks for the exact time with 1, for the look of the desktop with 2
/// and for its scale with 3. 4 and 5 in the lowest byte are about the tests of the guest tools. It gets the
/// seconds else.
pub fn guest_answer(question: u64) -> u64 {
    match question {
        1 => guest_ns(),
        2 => cranos_shell::theme::guest_answer(),
        3 => crate::fb::scale_120(),
        _ if matches!(question & 0xff, 4 | 5) => TOOLS_START.lock().answer(question),
        _ => unix_or_built(),
    }
}

/// Text of the settings about the source of the time.
pub fn source_text() -> String {
    let answer = NETWORK_CLOCK
        .lock()
        .sample()
        .map(|sample| sample.unix_secs());
    let cfg = system_config::time();
    let answer_local = answer.map(|at| DateTime::local(at, zone()));
    let mut out = String::with_capacity(80);
    append_local_time_source_text_into(
        cfg.network,
        !NO_SERVERS.load(Ordering::Relaxed),
        answer_local.as_ref(),
        cfg.clock,
        &mut out,
    );
    out
}

/// `net.cfg` turns the time servers off.
pub fn set_no_servers() {
    NO_SERVERS.store(true, Ordering::Relaxed);
}

/// Date and time in UTC, as in `2026-12-23 14:05:09 UTC`.
pub fn utc_text() -> String {
    match unix_now().map(DateTime::from_unix) {
        Some(t) => {
            let mut out = String::with_capacity(24);
            write_utc_datetime_into(&mut out, t);
            out
        }
        None => String::from("unknown"),
    }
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
    let rtc_unix = hardware_clock::read();
    let rejected = SNTP_REJECTED.load(Ordering::Relaxed);
    let z = zone();
    let clock_style = system_config::time().clock;
    let mut out = String::with_capacity(288);
    let guard = NETWORK_CLOCK.lock();
    let sample = guard.sample();
    let snap = LocalTimeStatusSnapshot {
        unix,
        rtc_unix,
        built: BUILT,
        synced: sample.is_some(),
        syncs: guard.sync_count(),
        rejected,
        stratum: sample.map(|s| s.stratum),
        delay_ms: sample.map(|s| s.delay_ns / 1_000_000),
        server: guard.server(),
        zone: z,
        clock_style,
    };
    write_local_time_status_json_into(&mut out, &snap);
    out
}

pub fn now() -> Option<DateTime> {
    unix_now().map(|now| DateTime::local(now, zone()))
}

pub fn write_clock_text_into(out: &mut String) {
    write_menu_clock_text_into(out, unix_now(), zone(), system_config::time().clock);
}

/// Date and time of the menu bar, as in `Wed Dec 23   14:05`. The word UTC tells a person that no
/// zone is known.
pub fn clock_text() -> String {
    let mut out = String::with_capacity(32);
    write_clock_text_into(&mut out);
    out
}

/// City and offset, as in `Tokyo, UTC+9`.
pub fn zone_text() -> String {
    let mut out = String::with_capacity(32);
    write_zone_label_into(&mut out, zone(), unix_now().unwrap_or(0));
    out
}

/// Date of a file for a list, as in `Today, 14:05`. The argument is a Unix time.
#[allow(dead_code)] // The Files window uses it next.
pub fn file_date(at: i64) -> String {
    time_zone::file_date(
        at,
        unix_now().unwrap_or(at),
        zone(),
        system_config::time().clock,
    )
}
