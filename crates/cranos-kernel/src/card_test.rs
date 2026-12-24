//! The test of a graphics card that a guest saves, resets and brings back.
//!
//! The picture of the computer comes from this card. A reset can leave it dark until the next start. So the
//! test is the last step of a restart: the programs have ended and the disks are saved. The computer starts
//! again in each case. Another core restarts it when the test does not end. The file [`ANSWER`] has the text of
//! the guest after the restart. It is complete up to the last line, also when the test did not end.

use alloc::format;
use alloc::string::String;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_runtime::session_end::{Goal, Origin};

use crate::cpu::{self, now_nanos};
use crate::gpu_status::GpuStatus;
use crate::svm::{self, GPU_SERVICE_LINUX_CMDLINE, GRAPHICS_KERNEL_PATH, TestCard};
use crate::sync::SpinMutex;
use crate::{ext4, fat32, fb, gpu_bridge, iommu, power, session_end, smp};

const ANSWER: &str = "/EFI/cranos/CARDTEST.TXT";
const START_IMAGE: &str = "CRANOSBL.CPO";
/// The restart of the test. Another restart or a power off runs no test.
const RESTART: Goal = Goal::Restart { entry: None };
const TEXT_BYTES: usize = 16 * 1024;
const SECOND: u64 = 1_000_000_000;

pub struct Request {
    pub image: String,
    /// The guest stops after this time.
    pub seconds: u64,
    /// The computer restarts after this time, also when the desktop core hangs.
    pub limit: u64,
    /// Size of a window of memory that the card can read and not write. 0 is no window.
    pub window_mib: u64,
}

static REQUEST: SpinMutex<Option<Request>> = SpinMutex::new(None);
static RUNS: AtomicBool = AtomicBool::new(false);
static RESTART_AT: AtomicU64 = AtomicU64::new(u64::MAX);

/// Requests a restart with the test as its last step. No program ends when the test cannot run.
pub fn ask(request: Request) -> Result<(), &'static str> {
    session_end::may_start()?;
    if !matches!(gpu_bridge::desktop_status(), GpuStatus::Idle | GpuStatus::Native) {
        return Err("The graphics service has the card. Restart the computer first.");
    }
    if iommu::is_quarantined() {
        return Err("The graphics card had an error. Restart the computer first.");
    }
    for file in [GRAPHICS_KERNEL_PATH, &request.image] {
        ext4::OpenFile::open(file)?;
    }
    if !fat32::list_dir("/EFI/cranos")?.iter().any(|(name, _, _)| name.eq_ignore_ascii_case(START_IMAGE)) {
        return Err("The boot disk has no start image for Linux.");
    }
    if smp::available_dedicated_aps() == 0 {
        return Err("No core is free for the restart.");
    }
    *REQUEST.lock() = Some(request);
    session_end::request(RESTART, Origin::Remote).inspect_err(|_| forget())
}

/// The restart does not happen.
pub fn forget() {
    REQUEST.lock().take();
}

/// Runs the test when this restart has one. The caller then restarts the computer.
pub fn run_before(goal: Goal) {
    let Some(request) = REQUEST.lock().take().filter(|_| goal == RESTART) else {
        return;
    };
    RESTART_AT.store(now_nanos().saturating_add(request.limit.saturating_mul(SECOND)), Ordering::Release);
    if unsafe { smp::spawn_dedicated_ap(restart_late, core::ptr::null_mut()) }.is_none() {
        return save("no test: no core is free for the restart");
    }
    save("the test starts");
    fb::diag_panic_banner(
        "CranOS tests the graphics card. The screen can go dark.\nThe computer restarts by itself in some minutes.",
    );
    // This core does nothing else during the test.
    power::restore_auto_fans();
    // The emulator has no card for a guest. The test then shows only its own steps.
    let has_card = iommu::probe_ivrs().is_ok();
    let window = Window::fill(if has_card { request.window_mib } else { 0 });
    let size = window.as_ref().map_or(0, |w| w.0.bytes() >> 20);
    let card = if has_card { TestCard::WithReset(window.as_ref().map(|w| w.0)) } else { TestCard::None };
    // The start of the graphics service, also without a card.
    let command_line =
        format!("{GPU_SERVICE_LINUX_CMDLINE} tsc_early_khz={} cranos.window={size}", cpu::tsc_hz() / 1000);
    let begin = now_nanos();
    RUNS.store(true, Ordering::Release);
    let result = svm::boot_linux_bzimage_from_ext4(
        GRAPHICS_KERNEL_PATH,
        Some(&format!("/EFI/cranos/{START_IMAGE}")),
        Some(&request.image),
        2048,
        40_000_000,
        Some(&command_line),
        card,
        Some(request.seconds),
    );
    RUNS.store(false, Ordering::Release);
    let text = fat32::read_file(ANSWER, 2 * TEXT_BYTES).unwrap_or_default();
    let result = result.unwrap_or_else(|why| format!("no result: {why}"));
    let took = now_nanos().saturating_sub(begin) / 1_000_000;
    let text = format!("{}\nThe test took {took} ms.\n{result}", String::from_utf8_lossy(&text));
    save(&text);
    if let Some(window) = window {
        save(&format!("{text}\nWindow of {size} MiB: {}", window.changes()));
    } else if request.window_mib > 0 {
        save(&format!("{text}\nNo window of {} MiB: no card or no memory.", request.window_mib));
    }
}

/// Memory for the window of the card. It stays reserved until the restart, because a card with an error could
/// still read there. Each number depends on its place, so a wrong entry in the table of the IOMMU shows.
/// `share_compute.c` has the same formula and computes with the numbers.
struct Window(iommu::ReadWindow);

impl Window {
    fn fill(mib: u64) -> Option<Self> {
        let bytes = usize::try_from(mib).ok()? << 20;
        let (hpa, _) = crate::mem::acquire_vm_arena((bytes > 0).then_some(bytes)?).ok()?;
        let window = Self(iommu::ReadWindow::new(hpa, bytes as u64)?);
        for (i, number) in unsafe { core::slice::from_raw_parts_mut(hpa as *mut u16, bytes / 2) }.iter_mut().enumerate() {
            *number = Self::number(i);
        }
        Some(window)
    }

    /// Between -2 and 2, in the format of the weights.
    fn number(place: usize) -> u16 {
        let steps = (place as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40 & 255;
        ((steps as f32 / 64.0 - 2.0).to_bits() >> 16) as u16
    }

    fn changes(&self) -> String {
        let numbers =
            unsafe { core::slice::from_raw_parts(self.0.hpa() as *const u16, (self.0.bytes() / 2) as usize) };
        let mut other = numbers.iter().enumerate().filter(|&(i, &number)| number != Self::number(i));
        match other.next() {
            None => String::from("no number changed."),
            Some((first, &number)) => {
                format!("{} numbers changed, the first at byte {:#x} to {number:#x}.", 1 + other.count(), 2 * first)
            }
        }
    }
}

/// The guest of the test has written a line to its serial port.
pub fn note_line(serial: &[u8]) {
    if RUNS.load(Ordering::Acquire) {
        save(&String::from_utf8_lossy(&serial[serial.len().saturating_sub(TEXT_BYTES)..]));
    }
}

fn save(text: &str) {
    if let Err(why) = fat32::write_file_safe(ANSWER, text.as_bytes()) {
        crate::kprintln!("[card-test] {ANSWER}: {why}");
    }
}

extern "C" fn restart_late(_: *mut ()) {
    while now_nanos() < RESTART_AT.load(Ordering::Acquire) {
        core::hint::spin_loop();
    }
    cpu::reset_now()
}
