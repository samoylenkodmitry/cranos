use alloc::string::String;

use cranos_runtime::guest::Window;

use crate::svm::hw::GuestRunResult;
use crate::svm::vm_exec::GuestLaunch;

use super::run::run_guest_sliced_ex;
use super::types::RunGuestExtras;

pub(in crate::svm) unsafe fn run_guest_64_ex(
    launch: GuestLaunch<'_>,
    setup_hook: impl FnOnce(u64, usize),
    inspect_hook: impl FnOnce(u64, usize),
) -> Result<GuestRunResult, String> {
    // Only workspace jobs can suspend. Keep one implementation of the exit
    // loop for the direct-boot, probe and workspace paths.
    cranos_runtime::drive(
        async {
            unsafe { run_guest_sliced(launch, setup_hook, inspect_hook, false, None) }
                .await
                .map(alloc::boxed::Box::new)
        },
        || Ok(()),
    )
    .map(|r| *r)
}

pub(in crate::svm) async unsafe fn run_guest_sliced(
    launch: GuestLaunch<'_>,
    setup_hook: impl FnOnce(u64, usize),
    inspect_hook: impl FnOnce(u64, usize),
    cooperative: bool,
    window: Option<Window>,
) -> Result<GuestRunResult, String> {
    unsafe {
        run_guest_sliced_ex(
            launch,
            |mem| {
                setup_hook(
                    mem.linear_base().expect("contiguous guest RAM"),
                    mem.ram_bytes(),
                )
            },
            |mem| {
                inspect_hook(
                    mem.linear_base().expect("contiguous guest RAM"),
                    mem.ram_bytes(),
                )
            },
            cooperative,
            window,
            RunGuestExtras::default(),
        )
        .await
    }
}
