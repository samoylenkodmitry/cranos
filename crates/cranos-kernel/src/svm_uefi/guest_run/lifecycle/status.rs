use super::super::super::api::{Boot, DEBUG_SNAPSHOT_INTERVAL_NS, Guest, UEFI_STATUS};
use super::super::super::platform::{UefiDebugView, UefiScalarSnap, sync_temp_disk_tracker};
use super::super::super::processors::Processor;

impl Guest<'_> {
    pub(in crate::svm_uefi) fn report(&mut self, b: &Boot, p: &Processor, now_ns: u64, all: bool) {
        let snap = UefiScalarSnap {
            exits: self.exits,
            elapsed_ms: now_ns.saturating_sub(self.start_ns) / 1_000_000,
            bochs_fb_gpa: b.bochs_fb_gpa,
            frames_presented: self.frames_presented,
            fb_blits_skipped: self.fb_blits_skipped,
            halted: p.hlt.is_halted(),
            hlt_count: self.hlt_count_base.saturating_add(p.hlt.hlt_count()),
            hlt_immediate_wakes: self
                .hlt_imm_base
                .saturating_add(p.hlt.hlt_immediate_wakes()),
            yield_count: self.yield_count,
            yield_wait_us: self.yield_wait_ns / 1000,
            max_yield_gap_us: self.max_yield_gap_ns / 1000,
            warm_resets: self.warm_resets.count(),
            last_reset_source: self.warm_resets.last_source(),
            memory_copies: b.npt.cow_fault_count(),
            memory_copied_bytes: b.npt.copied_bytes(),
            last_exit_code: self.last_exit_code,
            last_rip: self.last_rip,
            net_lease_active: self.net_lease.is_some(),
            net_lease_recoveries: self.net_recovery.recoveries(),
            agent: self.agent_host.telemetry(),
        };
        let view = UefiDebugView {
            vmcb: p.vmcb,
            regs: &p.regs,
            exec: &b.exec,
            disk: &self.disk,
            guest_mem: &b.guest_mem,
            flash_gpa: self.flash_gpa,
            flash_frames: &b.flash_frames,
            nvme_trace: &self.nvme_trace,
            trace_log: &self.trace_log,
            debug_out: &self.debug_out,
            serial_out: &self.serial_out,
        };
        {
            let mut st = UEFI_STATUS.lock();
            view.apply_scalars(&mut st, &snap);
            if all || now_ns.saturating_sub(self.last_debug_snap_ns) >= DEBUG_SNAPSHOT_INTERVAL_NS {
                view.apply_debug(&mut st, self.last_rip);
                st.hypercalls.clone_from(&self.hypercalls);
                st.unseen_events = self.unseen_events;
                self.last_debug_snap_ns = now_ns;
            }
        }
        if !all {
            sync_temp_disk_tracker(
                self.overlay_id,
                self.cfg.agent_mode,
                self.net_binding,
                &self.disk,
            );
        }
    }
}
