use super::super::processors;
use super::super::windows_base;
use super::consts::{UEFI_CLOCK_READS, UEFI_IN_POOL};
use super::control::is_running;
use super::status_state::UEFI_STATUS;
use crate::svm_smp;
use alloc::string::String;
use core::sync::atomic::Ordering;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::{
    UefiCowRejectView, UefiRegsView, UefiStatusJsonView, UefiVbeView, UefiWinAgentView,
    write_uefi_status_json_into,
};
use cranos_runtime::kernel_svmuefi_syscfg_policies_hotpath::{
    InlineFmtBuf, format_uefi_core_waits_inline,
};
use cranos_runtime::vcpu_sched::UEFI_SLOT;
use cranos_runtime::virtual_nvme::CowReject;

pub(in crate::svm_uefi) fn cow_reject_view(r: CowReject) -> UefiCowRejectView<'static> {
    UefiCowRejectView {
        nsid: r.nsid,
        lba: r.lba,
        sectors: r.sectors,
        reason: r.reason.as_str(),
    }
}

/// Returns live JSON telemetry for `GET /vm/uefi/status`.
pub fn status_json() -> String {
    // A guest that waits for its copy from the disk has no state of its own yet.
    let running = is_running();
    let in_pool = UEFI_IN_POOL.load(Ordering::Acquire) != 0;
    let clock_reads = UEFI_CLOCK_READS.load(Ordering::Relaxed);
    let windows_state_val = windows_base::state();
    let windows_state = windows_state_val.name();
    let core_waits_val = svm_smp::core_waits_json(UEFI_SLOT);
    let core_waits_buf = if let Some(obj) = core_waits_val.as_object()
        && obj.len() == 3
        && let (Some(cw_count), Some(longest_us), Some(us)) = (
            obj.get("count").and_then(|v| v.as_u64()),
            obj.get("longest_us").and_then(|v| v.as_u64()),
            obj.get("us").and_then(|v| v.as_u64()),
        ) {
        format_uefi_core_waits_inline(cw_count, longest_us, us)
    } else {
        let mut fallback = InlineFmtBuf::new();
        let _ = core::fmt::write(&mut fallback, format_args!("{core_waits_val}"));
        fallback
    };
    let core_waits = core_waits_buf.as_str();
    let st = UEFI_STATUS.lock();
    let count = (running || st.running)
        .then_some(st.processors)
        .filter(|count| *count > 0);
    processors::with_status_json(count, |processors| {
        let cap = 2048
            + core_waits.len()
            + processors.len()
            + st.nvme_pci_summary.len()
            + st.trace_tail.len()
            + st.debug_tail.len()
            + st.serial_tail.len()
            + st.nvme_trace_tail.len() * 48;
        let mut out = String::with_capacity(cap);
        write_uefi_status_json_into(
            &mut out,
            &UefiStatusJsonView {
                running: running || st.running,
                in_pool,
                core_waits_json: core_waits,
                firmware: &st.firmware,
                disk: &st.disk,
                mem_mib: st.mem_mib,
                exits: st.exits,
                elapsed_ms: st.elapsed_ms,
                vbe: UefiVbeView {
                    enabled: st.vbe_enabled,
                    width: st.vbe_width,
                    height: st.vbe_height,
                    bpp: st.vbe_bpp,
                },
                bochs_fb_gpa: st.bochs_fb_gpa,
                nvme_bar_gpa: st.nvme_bar_gpa,
                nvme_reads: st.nvme_reads,
                nvme_writes: st.nvme_writes,
                nvme_read_us: st.nvme_read_us,
                nvme_write_us: st.nvme_write_us,
                nvme_image_bytes: st.nvme_image_bytes,
                nvme_image_bytes_again: st.nvme_image_bytes_again,
                nvme_doorbells: st.nvme_doorbells.count,
                nvme_requests: st.nvme_doorbells.requests,
                nvme_requests_most: u64::from(st.nvme_doorbells.most),
                cow_pages: st.cow_pages,
                cow_cap_pages: st.cow_cap_pages,
                cow_allocated_bytes: st.cow_allocated_bytes,
                cow_overflows: st.cow_overflows,
                cow_first_reject: st.cow_first_reject.map(cow_reject_view),
                frames_presented: st.frames_presented,
                fb_blits_skipped: st.fb_blits_skipped,
                halted: st.halted,
                hlt_count: st.hlt_count,
                clock_reads,
                hlt_immediate_wakes: st.hlt_immediate_wakes,
                yield_count: st.yield_count,
                yield_wait_us: st.yield_wait_us,
                max_yield_gap_us: st.max_yield_gap_us,
                warm_resets: st.warm_resets,
                last_reset_source: &st.last_reset_source,
                shutdown_reason: &st.shutdown_reason,
                last_error: &st.last_error,
                last_exit_code: st.last_exit_code,
                last_rip: st.last_rip,
                regs: UefiRegsView {
                    rax: st.last_rax,
                    rcx: st.last_rcx,
                    rdx: st.last_rdx,
                    rsp: st.last_rsp,
                    r8: st.last_r8,
                    r9: st.last_r9,
                    rflags: st.last_rflags,
                    cr0: st.last_cr0,
                    cr2: st.last_cr2,
                    cr3: st.last_cr3,
                    cr4: st.last_cr4,
                },
                started_from: st.started_from,
                windows_state,
                copy_refused: &st.copy_refused,
                store_error: &st.store_error,
                waits_for_memory: st.waits_for_memory,
                stop_error: &st.stop_error,
                start_us: st.start_us,
                memory_copies: st.memory_copies,
                memory_copied_mib: st.memory_copied_bytes >> 20,
                last_pre_code_hex: &st.last_pre_code_hex,
                last_code_hex: &st.last_code_hex,
                stack_top: &st.stack_top,
                bugcheck_data: &st.bugcheck_data,
                xhci_bar_gpa: st.xhci_bar_gpa,
                tablet_active: st.tablet_active,
                tablet_reports: st.tablet_reports,
                xhci_cmds: st.xhci_cmds,
                xhci_ep0: st.xhci_ep0,
                xhci_port_resets: u64::from(st.xhci_port_resets),
                e1000_bar_gpa: st.e1000_bar_gpa,
                e1000_io_bar: u32::from(st.e1000_io_bar),
                e1000_link_up: st.e1000_link_up,
                e1000_tx_frames: st.e1000_tx_frames,
                e1000_rx_frames: st.e1000_rx_frames,
                e1000_irqs: st.e1000_irqs,
                e1000_dhcp_acks: st.e1000_dhcp_acks,
                e1000_arp_replies: st.e1000_arp_replies,
                net_lease_active: st.net_lease_active,
                net_lease_recoveries: st.net_lease_recoveries,
                win_agent: UefiWinAgentView {
                    enabled: st.agent.agent_mode,
                    connected: st.agent.agent_connected,
                    phase: &st.agent.agent_phase,
                    input_owner: &st.agent.input_owner,
                    host_file_grants_enabled: st.agent.host_file_grants_enabled,
                    agent_gen: st.agent.agent_gen,
                    session_gen: st.agent.session_gen,
                    mapped_windows: st.agent.mapped_windows,
                    frames_decoded: st.agent.frames_decoded,
                    events_sent: st.agent.events_sent,
                    launches_sent: st.agent.launches_sent,
                    launches_succeeded: st.agent.launches_succeeded,
                    launches_failed: st.agent.launches_failed,
                    clock_off_ms: st.agent.clock_off_ms,
                    forced_resets: st.agent.forced_resets,
                    concurrent_syn_resets: st.agent.concurrent_syn_resets,
                    last_launch_error: &st.agent.last_launch_error,
                },
                nvme_pci: &st.nvme_pci_summary,
                nvme_trace_tail: &st.nvme_trace_tail,
                hypercalls: &st.hypercalls,
                unseen_events: st.unseen_events,
                processors_json: processors,
                trace_tail: &st.trace_tail,
                debug_tail: &st.debug_tail,
                serial_tail: &st.serial_tail,
            },
        );
        out
    })
}
