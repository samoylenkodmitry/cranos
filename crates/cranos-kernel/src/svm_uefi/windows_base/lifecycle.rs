use alloc::string::String;

use cranos_runtime::kernel_cfg_winbase_hotpath::format_windows_ended_before_ready;
use cranos_runtime::kernel_pass3_svm_uefi_hw_hotpath::is_normal_uefi_shutdown_reason;

use crate::kprintln;

use super::super::api::{NO_COPY, Role, UEFI_PENDING_TOAST_ERR, UEFI_STATUS, request_stop};
use super::super::processors;
use super::super::stored;
use super::state::{AGAIN_NS, Base, EMPTY_NS, FIRST_NS, STANDS_STILL};

const DISK_ERRORS: [&str; 4] = [
    "cow_overlay_full",
    "host_memory_low",
    "alloc_failed",
    "cow_write_failed",
];

fn error_of_last_guest() -> Option<String> {
    let st = UEFI_STATUS.lock();
    (!is_normal_uefi_shutdown_reason(&st.shutdown_reason)).then(|| st.shutdown_reason.clone())
}

impl Base {
    pub(super) fn take_end(&mut self, now: u64) {
        if let Some((role, result)) = self.ended.take() {
            self.after(role, result, now);
        }
    }

    fn after(&mut self, role: Role, result: Result<(), String>, now: u64) {
        self.empty_since_ns = None;
        // The programs wait for one more start. A second one that stands still is a fault.
        let still = role == Role::Preparation
            && result.is_ok()
            && UEFI_STATUS.lock().shutdown_reason == STANDS_STILL;
        let again = still && !self.stood_still && !stored::is_there();
        self.stood_still = again;
        if again {
            kprintln!("[windows-base] Windows stood still, CranOS starts it again");
            self.next_try_ns = now;
            return;
        }
        let why = match (role, result) {
            (Role::Preparation, result) if stored::is_there() => {
                // Without a better copy the early one stays, so a person hears nothing about it.
                let end = result
                    .err()
                    .unwrap_or_else(|| UEFI_STATUS.lock().shutdown_reason.clone());
                let kind = if stored::is_quiet() { "quiet" } else { "early" };
                let count = stored::processors().unwrap_or_default();
                kprintln!(
                    "[windows-base] the stored Windows is {kind} with {count} processors, the preparation ended: {end}"
                );
                self.problem.clear();
                let soon = end == "stored" || self.prepared_for != processors::poll_core_policy().2;
                self.next_try_ns = now + if soon { FIRST_NS } else { AGAIN_NS };
                self.last_end = end;
                return;
            }
            (Role::Programs, Ok(())) => {
                self.refused = false;
                self.next_try_ns = now + FIRST_NS;
                // A program can wait already, because its click came near the end of the container.
                let Some(why) = error_of_last_guest() else {
                    return;
                };
                kprintln!("[windows-base] the container ended: {why}");
                // The next container could end in the same way, so CranOS waits for the next click.
                if crate::win_agent_host::is_waited_for() {
                    let msg = format_windows_ended_before_ready(&why);
                    crate::win_agent_host::drop_waiting(&msg);
                } else if !DISK_ERRORS.contains(&why.as_str()) {
                    *UEFI_PENDING_TOAST_ERR.lock() =
                        Some(String::from(cranos_runtime::user_message::WINDOWS_ENDED));
                }
                return;
            }
            // The programs wait for a new copy. A second refusal in a row is a fault.
            (Role::Programs, Err(why)) if why.starts_with(NO_COPY) && !self.refused => {
                kprintln!("[windows-base] {why}");
                stored::forget();
                self.refused = true;
                return;
            }
            (_, Err(why)) => why,
            (Role::Preparation, Ok(())) => {
                let st = UEFI_STATUS.lock();
                let words = [&st.stop_error, &st.last_error, &st.shutdown_reason];
                let why = words
                    .into_iter()
                    .find(|why| !why.is_empty())
                    .map_or("", String::as_str);
                format_windows_ended_before_ready(why)
            }
            _ => return,
        };
        kprintln!("[windows-base] {why}");
        self.refused = false;
        self.wanted = None;
        self.next_try_ns = now + AGAIN_NS;
        crate::win_agent_host::drop_waiting(&why);
        self.problem = why;
    }

    pub(super) fn end_when_empty(&mut self, now: u64) {
        if crate::win_agent_host::has_work() {
            self.empty_since_ns = None;
            return;
        }
        if now - *self.empty_since_ns.get_or_insert(now) > EMPTY_NS {
            kprintln!("[windows-base] the last program is closed");
            request_stop();
        }
    }
}
