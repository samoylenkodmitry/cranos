use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::Duration;

use cranos_runtime::futex::{FUTEX_RELATIVE_TIMEOUT, Timespec};

use super::tls::read_bsp_tls_sentinel;
use crate::cpu;
use crate::idt;
use crate::pal;

#[derive(Default)]
struct CondState {
    cancelled: bool,
    published: Option<u64>,
}

pub(super) struct CrossCoreProbes {
    cond_pair: (Mutex<CondState>, Condvar),
    cancel_ready: AtomicBool,
    publish_ready: AtomicBool,
    pub(super) cond_timeout_ok: AtomicBool,
    pub(super) cond_cancel_ok: AtomicBool,
    pub(super) cond_publish_ok: AtomicBool,
    futex_word: AtomicU32,
    pub(super) futex_unchanged_ok: AtomicBool,
    pub(super) futex_wake_ret: AtomicU32,
    own_armed: AtomicBool,
    own_ap_done: AtomicBool,
    own_ap_ok: AtomicBool,
    pub(super) ap_msr_ok: AtomicBool,
    pub(super) recovery_ownership_ok: AtomicBool,
}

impl CrossCoreProbes {
    pub(super) fn new() -> Self {
        Self {
            cond_pair: (Mutex::new(CondState::default()), Condvar::new()),
            cancel_ready: AtomicBool::new(false),
            publish_ready: AtomicBool::new(false),
            cond_timeout_ok: AtomicBool::new(false),
            cond_cancel_ok: AtomicBool::new(false),
            cond_publish_ok: AtomicBool::new(false),
            futex_word: AtomicU32::new(7),
            futex_unchanged_ok: AtomicBool::new(false),
            futex_wake_ret: AtomicU32::new(0),
            own_armed: AtomicBool::new(false),
            own_ap_done: AtomicBool::new(false),
            own_ap_ok: AtomicBool::new(false),
            ap_msr_ok: AtomicBool::new(false),
            recovery_ownership_ok: AtomicBool::new(false),
        }
    }

    pub(super) fn run_worker(&self, worker_id: usize, tag: u64) {
        if worker_id == 0 {
            let (lock, cvar) = &self.cond_pair;
            // Phase A: pure timed-out wait (no producer signal).
            let guard = lock.lock().unwrap();
            let (guard, timeout_res) = cvar.wait_timeout(guard, Duration::from_millis(2)).unwrap();
            self.cond_timeout_ok.store(
                timeout_res.timed_out() && !guard.cancelled && guard.published.is_none(),
                Ordering::Release,
            );

            // Phase B: explicit cross-core cancellation wakes waiter before timeout.
            self.cancel_ready.store(true, Ordering::Release);
            let (guard, cancel_res) = cvar
                .wait_timeout_while(guard, Duration::from_millis(2000), |st| !st.cancelled)
                .unwrap();
            self.cond_cancel_ok.store(
                !cancel_res.timed_out() && guard.cancelled && guard.published.is_none(),
                Ordering::Release,
            );

            // Phase C: explicit cross-core publication wakes waiter before timeout.
            self.publish_ready.store(true, Ordering::Release);
            let (guard, pub_res) = cvar
                .wait_timeout_while(guard, Duration::from_millis(2000), |st| {
                    st.published.is_none()
                })
                .unwrap();
            let published = guard.published;
            drop(guard);
            self.cond_publish_ok.store(
                !pub_res.timed_out() && published == Some(0xDEAD_C0DE),
                Ordering::Release,
            );

            // Phase D: park on unchanged futex word 7; Core 1 wakes without mutating word.
            let ts = Timespec {
                tv_sec: 2,
                tv_nsec: 0,
            };
            let ret = unsafe {
                pal::sys_futex_wait(
                    self.futex_word.as_ptr(),
                    7,
                    &ts as *const Timespec,
                    FUTEX_RELATIVE_TIMEOUT,
                )
            };
            self.futex_unchanged_ok.store(
                ret == 0 && self.futex_word.load(Ordering::Acquire) == 7,
                Ordering::Release,
            );

            // Phase E: Cross-core recovery ownership isolation probe.
            // BSP arms both recovery slots; Core 1 tries non-owner claims and must
            // leave both BSP flags intact; BSP then checks Ring-0 vs transition-window
            // separation and claims its own slots cleanly.
            idt::arm_recovery_ownership_probe();
            self.own_armed.store(true, Ordering::Release);
            let own_deadline = cpu::now_nanos() + 2_000_000_000;
            while !self.own_ap_done.load(Ordering::Acquire) && cpu::now_nanos() < own_deadline {
                core::hint::spin_loop();
            }
            let bsp_own_ok = idt::finish_recovery_ownership_probe();
            self.recovery_ownership_ok.store(
                self.own_ap_done.load(Ordering::Acquire)
                    && self.own_ap_ok.load(Ordering::Acquire)
                    && bsp_own_ok,
                Ordering::Release,
            );
        } else if worker_id == 1 {
            let cancel_deadline = cpu::now_nanos() + 2_000_000_000;
            while !self.cancel_ready.load(Ordering::Acquire) && cpu::now_nanos() < cancel_deadline {
                core::hint::spin_loop();
            }
            if self.cancel_ready.load(Ordering::Acquire) {
                cpu::busy_wait_us(2_000);
                let (lock, cvar) = &self.cond_pair;
                let mut guard = lock.lock().unwrap();
                guard.cancelled = true;
                cvar.notify_one();
            }

            let pub_deadline = cpu::now_nanos() + 2_000_000_000;
            while !self.publish_ready.load(Ordering::Acquire) && cpu::now_nanos() < pub_deadline {
                core::hint::spin_loop();
            }
            if self.publish_ready.load(Ordering::Acquire) {
                // Let Core 0 genuinely park in sys_futex_wait before publishing.
                cpu::busy_wait_us(2_000);
                let (lock, cvar) = &self.cond_pair;
                let mut guard = lock.lock().unwrap();
                guard.published = Some(0xDEAD_C0DE);
                cvar.notify_one();
            }

            // Wait for Core 0 to park specifically on `futex_word`, then wake on unchanged word 7.
            let deadline = cpu::now_nanos() + 2_000_000_000;
            while pal::futex_waiting_on(self.futex_word.as_ptr()) == 0
                && cpu::now_nanos() < deadline
            {
                core::hint::spin_loop();
            }
            let woken = pal::sys_futex_wake(self.futex_word.as_ptr(), 1);
            self.futex_wake_ret
                .store(woken.max(0) as u32, Ordering::Release);

            let own_deadline = cpu::now_nanos() + 2_000_000_000;
            while !self.own_armed.load(Ordering::Acquire) && cpu::now_nanos() < own_deadline {
                core::hint::spin_loop();
            }
            if self.own_armed.load(Ordering::Acquire) {
                let (claims_ok, msr_ok) = idt::probe_non_owner_recovery_on_current_core();
                let tls_ok = read_bsp_tls_sentinel() == tag;
                self.own_ap_ok.store(claims_ok && tls_ok, Ordering::Release);
                self.ap_msr_ok.store(msr_ok && tls_ok, Ordering::Release);
                self.own_ap_done.store(true, Ordering::Release);
            }
        }
    }

    pub(super) fn all_ok(&self, ran_cores: usize) -> bool {
        if ran_cores >= 2 {
            self.cond_timeout_ok.load(Ordering::Acquire)
                && self.cond_cancel_ok.load(Ordering::Acquire)
                && self.cond_publish_ok.load(Ordering::Acquire)
                && self.futex_unchanged_ok.load(Ordering::Acquire)
                && self.futex_wake_ret.load(Ordering::Acquire) == 1
                && self.recovery_ownership_ok.load(Ordering::Acquire)
                && self.ap_msr_ok.load(Ordering::Acquire)
        } else {
            true
        }
    }
}
