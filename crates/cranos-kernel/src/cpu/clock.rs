use core::arch::x86_64::_rdtsc;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_runtime::clock_rate::{self, Check, Clock, First, Moment, Rate, Reading};

use crate::kprintln;
use crate::sync::SpinMutex;

static CLOCK: [ClockLine; 2] = [ClockLine::new(), ClockLine::new()];
static CORRECTED: AtomicBool = AtomicBool::new(false);
static RATE_ACTIVE: AtomicBool = AtomicBool::new(false);
static RATE: SpinMutex<Measurement> = SpinMutex::new(Measurement {
    source: "",
    agree: true,
    port: 0,
    check: None,
    next_ns: 0,
    timer_hz: 0,
    result: "waits",
});
const RATE_STEP_NS: u64 = 50_000_000;

struct ClockLine {
    tsc: AtomicU64,
    ns: AtomicU64,
    hz: AtomicU64,
}

impl ClockLine {
    const fn new() -> Self {
        Self {
            tsc: AtomicU64::new(0),
            ns: AtomicU64::new(0),
            hz: AtomicU64::new(2_500_000_000),
        }
    }

    #[inline]
    fn get(&self) -> Clock {
        Clock {
            tsc: self.tsc.load(Ordering::Relaxed),
            ns: self.ns.load(Ordering::Relaxed),
            hz: self.hz.load(Ordering::Relaxed),
        }
    }

    fn set(&self, clock: Clock) {
        self.tsc.store(clock.tsc, Ordering::Relaxed);
        self.ns.store(clock.ns, Ordering::Relaxed);
        self.hz.store(clock.hz, Ordering::Relaxed);
    }
}

struct Measurement {
    source: &'static str,
    agree: bool,
    port: u16,
    check: Option<Check>,
    next_ns: u64,
    timer_hz: u64,
    result: &'static str,
}

pub(super) fn init_calibrated_clock(tsc: u64, hz: u64, source: &'static str, agree: bool) {
    CLOCK[0].set(Clock { tsc, ns: 0, hz });
    let mut rate = RATE.lock();
    (rate.source, rate.agree) = (source, agree);
}

#[inline]
fn clock() -> Clock {
    CLOCK[CORRECTED.load(Ordering::Acquire) as usize].get()
}

#[inline]
pub fn tsc_hz() -> u64 {
    clock().hz
}

fn read_timer(port: u16) -> Reading {
    Reading::best(|| {
        let before = unsafe { _rdtsc() };
        let timer = unsafe { crate::pci::inl(port) };
        Reading {
            before,
            timer,
            after: unsafe { _rdtsc() },
        }
    })
}

/// Starts the measurement of the rate. `port` belongs to the timer of ACPI.
pub fn begin_rate(port: Option<u16>) {
    let mut rate = RATE.lock();
    rate.check = port.map(|port| Check::new(tsc_hz(), read_timer(port)));
    rate.port = port.unwrap_or(0);
    rate.next_ns = now_nanos() + RATE_STEP_NS;
    rate.result = if port.is_some() {
        "runs"
    } else {
        "no ACPI timer"
    };
    RATE_ACTIVE.store(rate.check.is_some(), Ordering::Release);
}

/// Corrects the rate as soon as the measurement is good enough. The main loop calls it in each pass.
pub fn poll_rate() {
    if !RATE_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let now = now_nanos();
    let mut rate = RATE.lock();
    let (port, next_ns) = (rate.port, rate.next_ns);
    let Some(check) = rate.check.as_mut().filter(|_| now >= next_ns) else {
        return;
    };
    let result = check.add(read_timer(port));
    rate.next_ns = now + RATE_STEP_NS;
    let first = tsc_hz();
    match result {
        Rate::Early => return,
        Rate::Far(hz) => {
            rate.timer_hz = hz;
            kprintln!(
                "[clock] the ACPI timer gives {:.3} MHz for the TSC, {} gave {:.3} MHz. CranOS measures again",
                hz as f64 / 1e6,
                rate.source,
                first as f64 / 1e6
            );
            return;
        }
        Rate::Found(hz) => {
            rate.timer_hz = hz;
            CLOCK[1].set(clock().with_rate(unsafe { _rdtsc() }, hz));
            CORRECTED.store(true, Ordering::Release);
            crate::smp::correct_timers(first, hz);
            rate.result = "corrected";
            kprintln!(
                "[clock] TSC {:.3} MHz by the ACPI timer after {} ms, {} gave {:.3} MHz, {:+} ppm",
                hz as f64 / 1e6,
                now / 1_000_000,
                rate.source,
                first as f64 / 1e6,
                clock_rate::difference_ppm(first, hz)
            );
        }
        Rate::Unusable(hz) => {
            rate.timer_hz = hz;
            rate.result = "unusable";
            kprintln!(
                "[clock] the ACPI timer gives {hz} Hz for the TSC. CranOS keeps {first} Hz from {}",
                rate.source
            );
        }
    }
    rate.check = None;
    RATE_ACTIVE.store(false, Ordering::Release);
}

/// Waits until the rate is final. A guest keeps the rate of its start.
pub async fn final_rate() {
    while RATE_ACTIVE.load(Ordering::Acquire) {
        poll_rate();
        cranos_runtime::checkpoint().await;
    }
}

/// The rates for Diagnostics. Returns false when the ACPI timer gave no result that counts.
pub fn clock_text() -> (bool, alloc::string::String) {
    let rate = RATE.lock();
    let first = First {
        hz: CLOCK[0].get().hz,
        agree: rate.agree,
    };
    let runs = rate.check.is_some();
    let good = runs || CORRECTED.load(Ordering::Acquire) || rate.timer_hz == 0 && rate.agree;
    (
        good,
        clock_rate::text(rate.source, first, rate.timer_hz, tsc_hz(), runs),
    )
}

/// Name of the active initial TSC clock calibration source.
pub fn clock_source_name() -> &'static str {
    let source = RATE.lock().source;
    if source.is_empty() { "TSC" } else { source }
}

/// The rates for `GET /health`.
pub fn clock_json() -> alloc::string::String {
    let rate = RATE.lock();
    let first = CLOCK[0].get().hz;
    let hz = tsc_hz();
    cranos_runtime::kernel_core_npt_fat32_hotpath::format_clock_json(
        &cranos_runtime::kernel_core_npt_fat32_hotpath::ClockJsonInput {
            now_ns: now_nanos(),
            source: rate.source,
            first_hz: first,
            first_agrees: rate.agree,
            timer_hz: rate.timer_hz,
            hz,
            first_error_ppm: clock_rate::difference_ppm(first, hz),
            state: rate.result,
        },
    )
}

#[inline]
pub fn now_nanos() -> u64 {
    clock().now(unsafe { _rdtsc() })
}

/// The TSC and its time from one reading.
pub fn moment() -> Moment {
    clock().moment(|| unsafe { _rdtsc() })
}

/// Re-anchors the monotonic TSC clock after ACPI S3 resume so `now_nanos()` stays monotonic
/// even when firmware/hardware resets the CPU TSC to 0 across deep sleep.
pub fn reanchor_clock_after_resume(pre_sleep_ns: u64) {
    let cur_hz = clock().hz.max(1);
    let now_tsc = unsafe { _rdtsc() };
    let anchored = Clock {
        tsc: now_tsc,
        ns: pre_sleep_ns,
        hz: cur_hz,
    };
    CLOCK[0].set(anchored);
    CLOCK[1].set(anchored);
    let mut rate = RATE.lock();
    rate.check = None;
    RATE_ACTIVE.store(false, Ordering::Release);
}

pub fn busy_wait_us(us: u64) {
    let target = now_nanos().saturating_add(us * 1_000);
    while now_nanos() < target {
        core::hint::spin_loop();
    }
}
