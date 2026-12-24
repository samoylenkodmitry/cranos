//! The test of a graphics card that a guest saves, resets and brings back.
//!
//! The picture of the computer comes from this card. A reset can leave it dark until the next start. So the
//! test is the last step of a restart: the programs have ended and the disks are saved. The computer starts
//! again in each case. Another core restarts it when the test does not end. The file [`ANSWER`] has the text of
//! the guest after the restart. It is complete up to the last line, also when the test did not end.

use alloc::format;
use alloc::string::String;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::cpu::{self, now_nanos};
use crate::gpu_status::GpuStatus;
use crate::svm::{self, TestCard};
use crate::sync::SpinMutex;
use crate::{fat32, fb, gpu_bridge, iommu, power, session_end, smp};

const ANSWER: &str = "/EFI/cranos/CARDTEST.TXT";
const KERNEL: &str = "vol0:/boot/vmlinuz-linux-lts";
const START_IMAGE: &str = "/EFI/cranos/CRANOSBL.CPO";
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
static RUNS: AtomicBool = AtomicBool::new(false);
static RESTART_AT: AtomicU64 = AtomicU64::new(u64::MAX);

/// Keeps the test for the end of the restart that the caller requests now.
pub fn ask(request: Request) -> Result<(), &'static str> {
    session_end::may_start()?;
    if !matches!(gpu_bridge::desktop_status(), GpuStatus::Idle | GpuStatus::Native) {
        return Err("The graphics service has the card. Restart the computer first.");
    }
    *REQUEST.lock() = Some(request);
    Ok(())
}

/// The restart does not happen.
pub fn forget() {
    REQUEST.lock().take();
}

/// Runs the test when somebody asked for one. The caller then restarts the computer.
pub fn run_before_restart() {
    let Some(request) = REQUEST.lock().take() else {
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
    let card = if iommu::probe_ivrs().is_ok() { TestCard::WithReset } else { TestCard::None };
    RUNS.store(true, Ordering::Release);
    let result = svm::boot_linux_bzimage_from_ext4(
        KERNEL,
        Some(START_IMAGE),
        Some(&request.image),
        2048,
        40_000_000,
        None,
        card,
        Some(request.seconds),
    );
    RUNS.store(false, Ordering::Release);
    let text = fat32::read_file(ANSWER, 2 * TEXT_BYTES).unwrap_or_default();
    let result = result.unwrap_or_else(|why| format!("no result: {why}"));
    save(&format!("{}\n{result}", String::from_utf8_lossy(&text)));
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
