use alloc::string::String;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use cranos_runtime::guest_tools::PassedImages;
use cranos_runtime::sntp::{Judge, NetworkClock, SntpSample};
use cranos_runtime::unix_clock::UnixClock;

use crate::sync::SpinMutex;
use crate::{cpu, kprintln};

use super::hardware_clock;

static CLOCK: UnixClock = UnixClock::new();
/// Unix time of the build. A time server cannot give an earlier time.
pub const BUILT: i64 = unix_time(env!("CRANOS_BUILD_TIME"));
const HARDWARE_CLOCK_STEP_NS: u64 = 600 * 1_000_000_000;
static NEXT_LOOK_NS: AtomicU64 = AtomicU64::new(0);
static NO_SERVERS: AtomicBool = AtomicBool::new(false);
static NETWORK_CLOCK: SpinMutex<NetworkClock> = SpinMutex::new(NetworkClock::new());
static SNTP_REJECTED: AtomicU32 = AtomicU32::new(0);
static TOOLS_START: SpinMutex<PassedImages> = SpinMutex::new(PassedImages::new());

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

pub(super) fn read_hardware_clock() -> Option<i64> {
    hardware_clock::read()
}

pub(super) fn no_servers() -> bool {
    NO_SERVERS.load(Ordering::Relaxed)
}

pub(super) fn sntp_rejected() -> u32 {
    SNTP_REJECTED.load(Ordering::Relaxed)
}

pub(super) fn with_network_clock<R>(f: impl FnOnce(&NetworkClock) -> R) -> R {
    let guard = NETWORK_CLOCK.lock();
    f(&guard)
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

/// `net.cfg` turns the time servers off.
pub fn set_no_servers() {
    NO_SERVERS.store(true, Ordering::Relaxed);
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
