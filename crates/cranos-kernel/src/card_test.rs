//! The test of a graphics card that a guest saves, resets and brings back.
//!
//! The picture of the computer comes from this card. A reset can leave it dark until the next start. So the
//! test is the last step of a restart: the programs have ended and the disks are saved. The computer starts
//! again in each case. Another core restarts it when the test does not end. The file [`ANSWER`] has the text of
//! the guest after the restart. It is complete up to the last line, also when the test did not end.

use alloc::string::String;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_runtime::kernel_tail_apps_pol_hotpath::{
    CARD_TEST_START_IMAGE_PATH, tail_serial_bytes, write_card_test_cmdline_into,
    write_card_test_summary_into,
};
use cranos_runtime::session_end::{Goal, Origin};

use crate::cpu::{self, now_nanos};
use crate::gpu_status::GpuStatus;
use crate::svm::{self, GPU_SERVICE_LINUX_CMDLINE, GRAPHICS_KERNEL_PATH, TestCard};
use crate::sync::SpinMutex;
use crate::{ext4, fat32, fb, gpu_bridge, iommu, power, session_end, smp};

const ANSWER: &str = "/EFI/cranos/CARDTEST.TXT";
const START_IMAGE: &str = "CRANOSBL.CPO";
const RESTART: Goal = Goal::Restart { entry: None };
const TEXT_BYTES: usize = 16 * 1024;
const SECOND: u64 = 1_000_000_000;

pub struct Request {
    pub image: String,
    /// The guest stops after this time.
    pub seconds: u64,
    /// The computer restarts after this time, also when the desktop core hangs.
    pub limit: u64,
}

static REQUEST: SpinMutex<Option<Request>> = SpinMutex::new(None);
static HAS_REQUEST: AtomicBool = AtomicBool::new(false);
static RUNS: AtomicBool = AtomicBool::new(false);
static RESTART_AT: AtomicU64 = AtomicU64::new(u64::MAX);

/// Requests a restart with the test as its last step. No program ends when the test cannot run.
pub fn ask(request: Request) -> Result<(), &'static str> {
    session_end::may_start()?;
    if !matches!(
        gpu_bridge::desktop_status(),
        GpuStatus::Idle | GpuStatus::Native
    ) {
        return Err("The graphics service has the card. Restart the computer first.");
    }
    if iommu::is_quarantined() {
        return Err("The graphics card had an error. Restart the computer first.");
    }
    for file in [GRAPHICS_KERNEL_PATH, &request.image] {
        ext4::OpenFile::open(file)?;
    }
    if !fat32::list_dir("/EFI/cranos")?
        .iter()
        .any(|(name, _, _)| name.eq_ignore_ascii_case(START_IMAGE))
    {
        return Err("The boot disk has no start image for Linux.");
    }
    if smp::available_dedicated_aps() == 0 {
        return Err("No core is free for the restart.");
    }
    {
        let mut slot = REQUEST.lock();
        *slot = Some(request);
        HAS_REQUEST.store(true, Ordering::Release);
    }
    session_end::request(RESTART, Origin::Remote).inspect_err(|_| forget())
}

/// The restart does not happen.
pub fn forget() {
    if !HAS_REQUEST.load(Ordering::Acquire) {
        return;
    }
    let mut slot = REQUEST.lock();
    slot.take();
    HAS_REQUEST.store(false, Ordering::Release);
}

/// Runs the test when this restart has one. The caller then restarts the computer.
pub fn run_before(goal: Goal) {
    if !HAS_REQUEST.load(Ordering::Acquire) {
        return;
    }
    let request = {
        let mut slot = REQUEST.lock();
        let req = slot.take();
        HAS_REQUEST.store(false, Ordering::Release);
        req.filter(|_| goal == RESTART)
    };
    let Some(request) = request else {
        return;
    };
    RESTART_AT.store(
        now_nanos().saturating_add(request.limit.saturating_mul(SECOND)),
        Ordering::Release,
    );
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
    let card = if iommu::probe_ivrs().is_ok() {
        TestCard::WithReset
    } else {
        TestCard::None
    };
    // The start of the graphics service, also without a card.
    let mut command_line = String::with_capacity(GPU_SERVICE_LINUX_CMDLINE.len() + 64);
    write_card_test_cmdline_into(GPU_SERVICE_LINUX_CMDLINE, cpu::tsc_hz(), &mut command_line);
    let begin = now_nanos();
    RUNS.store(true, Ordering::Release);
    let result = svm::boot_linux_bzimage_from_ext4(
        GRAPHICS_KERNEL_PATH,
        Some(CARD_TEST_START_IMAGE_PATH),
        Some(&request.image),
        2048,
        40_000_000,
        Some(&command_line),
        card,
        Some(request.seconds),
    );
    RUNS.store(false, Ordering::Release);
    let text = fat32::read_file(ANSWER, 2 * TEXT_BYTES).unwrap_or_default();
    let took = now_nanos().saturating_sub(begin) / 1_000_000;
    let mut summary = String::with_capacity(text.len() + 128);
    write_card_test_summary_into(
        &text,
        took,
        result.as_deref().map_err(String::as_str),
        &mut summary,
    );
    save(&summary);
}

/// The guest of the test has written a line to its serial port.
pub fn note_line(serial: &[u8]) {
    if RUNS.load(Ordering::Acquire) {
        save(&String::from_utf8_lossy(tail_serial_bytes(
            serial, TEXT_BYTES,
        )));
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
