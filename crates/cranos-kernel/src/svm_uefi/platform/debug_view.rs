use crate::svm::{
    GuestRegs, SAVE_CR0, SAVE_CR3, SAVE_CR4, SAVE_EFER, SAVE_RAX, SAVE_RFLAGS, SAVE_RSP, rd_u64,
};
use crate::win_agent_host::WinAgentTelemetry;
use alloc::string::String;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::kernel_pass3_svm_uefi_hw_hotpath::{
    next_page_chunk_len, write_hex_lower_bytes_into,
};
use cranos_runtime::kernel_svm_smp_uefi_hotpath::{
    join_lines_into, sync_string_vec_in_place, write_utf8_lossy_tail_into,
};
use cranos_runtime::win_platform::WarmResetSource;

use super::super::api::{UefiExecBox, UefiStatus};
use super::super::disks::UefiDiskSet;
use super::memory_bus::{read_phys_u8, translate_any_mode};
use super::storage_diag::write_nvme_pci_summary;

pub(in crate::svm_uefi) struct UefiScalarSnap {
    pub(in crate::svm_uefi) exits: u64,
    pub(in crate::svm_uefi) elapsed_ms: u64,
    pub(in crate::svm_uefi) bochs_fb_gpa: u64,
    pub(in crate::svm_uefi) frames_presented: u64,
    pub(in crate::svm_uefi) fb_blits_skipped: u64,
    pub(in crate::svm_uefi) halted: bool,
    pub(in crate::svm_uefi) hlt_count: u64,
    pub(in crate::svm_uefi) hlt_immediate_wakes: u64,
    pub(in crate::svm_uefi) yield_count: u64,
    pub(in crate::svm_uefi) yield_wait_us: u64,
    pub(in crate::svm_uefi) max_yield_gap_us: u64,
    pub(in crate::svm_uefi) warm_resets: u32,
    pub(in crate::svm_uefi) last_reset_source: Option<WarmResetSource>,
    pub(in crate::svm_uefi) memory_copies: u64,
    pub(in crate::svm_uefi) memory_copied_bytes: u64,
    pub(in crate::svm_uefi) last_exit_code: u64,
    pub(in crate::svm_uefi) last_rip: u64,
    pub(in crate::svm_uefi) net_lease_active: bool,
    pub(in crate::svm_uefi) net_lease_recoveries: u64,
    pub(in crate::svm_uefi) agent: WinAgentTelemetry,
}

pub(in crate::svm_uefi) struct UefiDebugView<'a> {
    pub(in crate::svm_uefi) vmcb: u64,
    pub(in crate::svm_uefi) regs: &'a GuestRegs,
    pub(in crate::svm_uefi) exec: &'a UefiExecBox,
    pub(in crate::svm_uefi) disk: &'a UefiDiskSet,
    pub(in crate::svm_uefi) guest_mem: &'a GuestMemTable,
    pub(in crate::svm_uefi) flash_gpa: u64,
    pub(in crate::svm_uefi) flash_frames: &'a [u64],
    pub(in crate::svm_uefi) nvme_trace: &'a [String],
    pub(in crate::svm_uefi) trace_log: &'a [String],
    pub(in crate::svm_uefi) debug_out: &'a [u8],
    pub(in crate::svm_uefi) serial_out: &'a [u8],
}

impl UefiDebugView<'_> {
    pub(in crate::svm_uefi) fn apply_scalars(&self, st: &mut UefiStatus, snap: &UefiScalarSnap) {
        let (nr, nw) = self.disk.stats();
        let (nr_us, nw_us) = self.disk.io_timing_us();
        st.exits = snap.exits;
        st.elapsed_ms = snap.elapsed_ms;
        st.vbe_enabled = (self.exec.vbe.enable & 1) != 0;
        st.vbe_width = self.exec.vbe.xres;
        st.vbe_height = self.exec.vbe.yres;
        st.vbe_bpp = self.exec.vbe.bpp;
        st.bochs_fb_gpa = snap.bochs_fb_gpa;
        st.nvme_bar_gpa = self.exec.pci.nvme_bar();
        st.xhci_bar_gpa = self.exec.pci.xhci_bar();
        st.tablet_active = self.exec.xhci.tablet_active();
        st.tablet_reports = self.exec.xhci.total_reports();
        st.xhci_cmds = self.exec.xhci.total_commands();
        st.xhci_ep0 = self.exec.xhci.total_ep0_transfers();
        st.xhci_port_resets = self.exec.xhci.port_reset_count();
        let eth_stats = self.exec.eth_bridge.stats();
        st.e1000_bar_gpa = self.exec.pci.e1000_bar();
        st.e1000_io_bar = self.exec.pci.e1000_io_bar();
        st.e1000_link_up = self.exec.e1000.link_up();
        st.e1000_tx_frames = self.exec.e1000.total_tx_frames();
        st.e1000_rx_frames = self.exec.e1000.total_rx_frames();
        st.e1000_irqs = self.exec.e1000.total_irqs();
        st.e1000_dhcp_acks = eth_stats.dhcp_acks;
        st.e1000_arp_replies = eth_stats.arp_replies;
        st.net_lease_active = snap.net_lease_active;
        st.net_lease_recoveries = snap.net_lease_recoveries;
        st.agent.agent_mode = snap.agent.agent_mode;
        st.agent.agent_connected = snap.agent.agent_connected;
        st.agent.agent_phase.clear();
        st.agent.agent_phase.push_str(&snap.agent.agent_phase);
        st.agent.input_owner.clear();
        st.agent.input_owner.push_str(&snap.agent.input_owner);
        st.agent.host_file_grants_enabled = snap.agent.host_file_grants_enabled;
        st.agent.agent_gen = snap.agent.agent_gen;
        st.agent.session_gen = snap.agent.session_gen;
        st.agent.mapped_windows = snap.agent.mapped_windows;
        st.agent.frames_decoded = snap.agent.frames_decoded;
        st.agent.events_sent = snap.agent.events_sent;
        st.agent.launches_sent = snap.agent.launches_sent;
        st.agent.launches_succeeded = snap.agent.launches_succeeded;
        st.agent.launches_failed = snap.agent.launches_failed;
        st.agent.clock_off_ms = snap.agent.clock_off_ms;
        st.agent.forced_resets = snap.agent.forced_resets;
        st.agent.concurrent_syn_resets = snap.agent.concurrent_syn_resets;
        st.agent.last_launch_error.clear();
        st.agent
            .last_launch_error
            .push_str(&snap.agent.last_launch_error);
        st.nvme_reads = nr;
        st.nvme_writes = nw;
        st.nvme_read_us = nr_us;
        st.nvme_write_us = nw_us;
        (st.nvme_image_bytes, st.nvme_image_bytes_again) = self.disk.image_bytes();
        st.nvme_doorbells = self.exec.nvme.doorbells();
        st.cow_pages = self.disk.cow_pages();
        st.cow_cap_pages = self.disk.cow_cap_pages();
        st.cow_allocated_bytes = self.disk.cow_allocated_bytes();
        st.cow_overflows = self.disk.cow_overflows();
        st.cow_first_reject = self.disk.cow_first_reject();
        st.frames_presented = snap.frames_presented;
        st.fb_blits_skipped = snap.fb_blits_skipped;
        st.halted = snap.halted;
        st.hlt_count = snap.hlt_count;
        st.hlt_immediate_wakes = snap.hlt_immediate_wakes;
        st.yield_count = snap.yield_count;
        st.yield_wait_us = snap.yield_wait_us;
        st.max_yield_gap_us = snap.max_yield_gap_us;
        st.warm_resets = snap.warm_resets;
        st.last_reset_source.clear();
        if let Some(src) = snap.last_reset_source {
            st.last_reset_source.push_str(src.as_str());
        }
        st.memory_copies = snap.memory_copies;
        st.memory_copied_bytes = snap.memory_copied_bytes;
        st.last_exit_code = snap.last_exit_code;
        st.last_rip = snap.last_rip;
    }

    pub(in crate::svm_uefi) fn read_linear_prefix(
        &self,
        cr0: u64,
        cr3: u64,
        cr4: u64,
        efer: u64,
        start_va: u64,
        dst: &mut [u8],
    ) -> usize {
        let mut copied = 0usize;
        while copied < dst.len() {
            let cur_va = start_va.wrapping_add(copied as u64);
            let chunk = next_page_chunk_len(cur_va, dst.len() - copied);
            let Some(gpa_base) =
                (unsafe { translate_any_mode(self.guest_mem, cr0, cr3, cr4, efer, cur_va) })
            else {
                break;
            };
            for i in 0..chunk {
                let Some(byte) = (unsafe {
                    read_phys_u8(
                        self.guest_mem,
                        self.flash_gpa,
                        self.flash_frames,
                        gpa_base + i as u64,
                    )
                }) else {
                    return copied;
                };
                dst[copied] = byte;
                copied += 1;
            }
        }
        copied
    }

    pub(in crate::svm_uefi) fn apply_debug(&self, st: &mut UefiStatus, last_rip: u64) {
        let snap_rax = unsafe { rd_u64(self.vmcb, SAVE_RAX) };
        let snap_rsp = unsafe { rd_u64(self.vmcb, SAVE_RSP) };
        let snap_rflags = unsafe { rd_u64(self.vmcb, SAVE_RFLAGS) };
        let snap_cr0 = unsafe { rd_u64(self.vmcb, SAVE_CR0) };
        let snap_cr2 = unsafe { rd_u64(self.vmcb, crate::svm::SAVE_CR2) };
        let snap_cr3 = unsafe { rd_u64(self.vmcb, SAVE_CR3) };
        let snap_cr4 = unsafe { rd_u64(self.vmcb, SAVE_CR4) };
        let snap_efer = unsafe { rd_u64(self.vmcb, SAVE_EFER) };
        st.last_rax = snap_rax;
        st.last_rcx = self.regs.rcx;
        st.last_rdx = self.regs.rdx;
        st.last_rsp = snap_rsp;
        st.last_r8 = self.regs.r8;
        st.last_r9 = self.regs.r9;
        st.last_rflags = snap_rflags;
        st.last_cr0 = snap_cr0;
        st.last_cr2 = snap_cr2;
        st.last_cr3 = snap_cr3;
        st.last_cr4 = snap_cr4;
        let mut pre_bytes = [0u8; 16];
        let pre_len = self.read_linear_prefix(
            snap_cr0,
            snap_cr3,
            snap_cr4,
            snap_efer,
            last_rip.wrapping_sub(16),
            &mut pre_bytes,
        );
        write_hex_lower_bytes_into(&mut st.last_pre_code_hex, &pre_bytes[..pre_len]);
        let mut code_bytes = [0u8; 16];
        let code_len = self.read_linear_prefix(
            snap_cr0,
            snap_cr3,
            snap_cr4,
            snap_efer,
            last_rip,
            &mut code_bytes,
        );
        write_hex_lower_bytes_into(&mut st.last_code_hex, &code_bytes[..code_len]);
        st.stack_top.clear();
        let mut stack_bytes = [0u8; 64];
        let stack_len = self.read_linear_prefix(
            snap_cr0,
            snap_cr3,
            snap_cr4,
            snap_efer,
            snap_rsp,
            &mut stack_bytes,
        );
        let (stack_qwords, _) = stack_bytes[..stack_len].as_chunks::<8>();
        for chunk in stack_qwords {
            st.stack_top.push(u64::from_le_bytes(*chunk));
        }
        st.bugcheck_data.clear();
        if last_rip >= 0xFFFF_8000_0000_0000 {
            let mut ntos_base = None;
            let start_cand = last_rip & !0x1F_FFFF;
            for step in 0u64..16 {
                let cand = start_cand.wrapping_sub(step * 0x20_0000);
                // `cand` is 2 MiB-aligned, so `cand` and `cand + 1` always share one 4 KiB page.
                let Some(gpa) = (unsafe {
                    translate_any_mode(
                        self.guest_mem,
                        snap_cr0,
                        snap_cr3,
                        snap_cr4,
                        snap_efer,
                        cand,
                    )
                }) else {
                    continue;
                };
                let b0 =
                    unsafe { read_phys_u8(self.guest_mem, self.flash_gpa, self.flash_frames, gpa) };
                let b1 = unsafe {
                    read_phys_u8(self.guest_mem, self.flash_gpa, self.flash_frames, gpa + 1)
                };
                if b0 == Some(b'M') && b1 == Some(b'Z') {
                    ntos_base = Some(cand);
                    break;
                }
            }
            if let Some(base) = ntos_base {
                let bc_va = base.wrapping_add(0x00F4_6BE0);
                let mut bc_bytes = [0u8; 40];
                let bc_len = self.read_linear_prefix(
                    snap_cr0,
                    snap_cr3,
                    snap_cr4,
                    snap_efer,
                    bc_va,
                    &mut bc_bytes,
                );
                let mut tmp = [0u64; 5];
                let mut tmp_len = 0usize;
                let (bc_qwords, _) = bc_bytes[..bc_len].as_chunks::<8>();
                for chunk in bc_qwords {
                    tmp[tmp_len] = u64::from_le_bytes(*chunk);
                    tmp_len += 1;
                }
                if tmp_len > 0 && tmp[0] != 0 {
                    st.bugcheck_data.extend_from_slice(&tmp[..tmp_len]);
                }
            }
        }
        write_nvme_pci_summary(&mut st.nvme_pci_summary, &self.exec.pci, &self.exec.nvme);
        sync_string_vec_in_place(&mut st.nvme_trace_tail, self.nvme_trace);
        join_lines_into(&mut st.trace_tail, self.trace_log);
        write_utf8_lossy_tail_into(&mut st.debug_tail, self.debug_out, 2048);
        write_utf8_lossy_tail_into(&mut st.serial_tail, self.serial_out, 1024);
    }
}
