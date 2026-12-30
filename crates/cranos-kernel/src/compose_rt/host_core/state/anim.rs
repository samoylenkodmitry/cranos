use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::generated_app::PreviewDiagnostic;
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::preview_diagnostic_string;

use super::super::super::registry::HAS_ACTIVE_ANIMS;
use super::super::super::store::AnimSpec;
use super::super::backend::{ComposeHost, HostBackend};

impl ComposeHost<'_> {
    pub(in crate::compose_rt) fn anim_value(&self, idx: usize) -> f64 {
        match &self.backend {
            HostBackend::Live(live) => live
                .store
                .borrow()
                .anims
                .get(idx)
                .map_or(0.0, |a| a.value as f64),
            HostBackend::Headless(h) => h.anims.get(idx).map_or(0.0, |a| a.value as f64),
        }
    }

    pub(in crate::compose_rt) fn anim_target(&self, idx: usize) -> f64 {
        match &self.backend {
            HostBackend::Live(live) => live
                .store
                .borrow()
                .anims
                .get(idx)
                .map_or(0.0, |a| a.target as f64),
            HostBackend::Headless(h) => h.anims.get(idx).map_or(0.0, |a| a.target as f64),
        }
    }

    pub(in crate::compose_rt) fn anim_running(&self, idx: usize) -> bool {
        match &self.backend {
            HostBackend::Live(live) => live
                .store
                .borrow()
                .anims
                .get(idx)
                .is_some_and(|a| a.running),
            HostBackend::Headless(h) => h.anims.get(idx).is_some_and(|a| a.running),
        }
    }

    pub(in crate::compose_rt) fn anim_snap(&mut self, idx: usize, v: f32) {
        match &mut self.backend {
            HostBackend::Live(live) => {
                if let Some(a) = live.store.borrow_mut().anims.get_mut(idx) {
                    a.snap_to(v);
                }
            }
            HostBackend::Headless(h) => {
                if let Some(a) = h.anims.get_mut(idx) {
                    a.snap_to(v);
                }
            }
        }
        self.bump_reactive_state();
    }

    pub(in crate::compose_rt) fn schedule_timer_ms(&mut self, ms: u64) -> Result<(), String> {
        match &mut self.backend {
            HostBackend::Live(live) => {
                if live.meta.rights.allow_timers {
                    Ok(())
                } else {
                    Err(preview_diagnostic_string(&PreviewDiagnostic::rights(
                        "timer permission not granted",
                    )))
                }
            }
            HostBackend::Headless(h) => h
                .host
                .schedule_timer(ms)
                .map(|_| ())
                .map_err(|d| preview_diagnostic_string(&d)),
        }
    }

    pub(in crate::compose_rt) fn anim_to(
        &mut self,
        idx: usize,
        target: f32,
        spec: AnimSpec,
    ) -> Result<(), String> {
        self.schedule_timer_ms(16)?;
        match &mut self.backend {
            HostBackend::Live(live) => {
                if let Some(a) = live.store.borrow_mut().anims.get_mut(idx) {
                    a.animate_to(target, spec);
                }
                HAS_ACTIVE_ANIMS.store(true, Ordering::Release);
            }
            HostBackend::Headless(h) => {
                if let Some(a) = h.anims.get_mut(idx) {
                    a.animate_to(target, spec);
                }
            }
        }
        self.bump_reactive_state();
        Ok(())
    }
}
