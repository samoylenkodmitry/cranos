use alloc::string::String;

use cranos_runtime::kernel_svm_smp_uefi_hotpath::{
    push_capped_trace_with, write_warm_reset_nvme_trace_into, write_warm_reset_trace_into,
};
use cranos_runtime::win_platform::{BOCHS_FB_GPA, WarmResetSource, ovmf_varstore_header_len};

use crate::cpu;
use crate::kprintln;

use super::super::super::api::{Boot, Guest, MAX_DEBUG_LOG_BYTES, UEFI_STATUS};
use super::super::super::device_events::push_trace;
use super::super::super::platform::read_flash_slice;
use super::super::super::processors::Processor;

impl Guest<'_> {
    pub(in crate::svm_uefi) fn reset(&mut self, b: &Boot, p: &Processor, source: WarmResetSource) {
        let exits = self.exits;
        let mut preserved_nvram_len = 0usize;
        if !self.fw_varstore.is_empty() {
            let mut hdr = [0u8; 256];
            unsafe {
                read_flash_slice(&b.flash_frames, self.fw_start_off, &mut hdr);
            }
            if ovmf_varstore_header_len(&hdr) == Some(self.fw_varstore_len) {
                unsafe {
                    read_flash_slice(&b.flash_frames, self.fw_start_off, &mut self.fw_varstore);
                }
                preserved_nvram_len = self.fw_varstore_len;
            }
        }
        if self.serial_out.len() > MAX_DEBUG_LOG_BYTES {
            let keep = self.serial_out.len() - MAX_DEBUG_LOG_BYTES;
            self.serial_out.drain(..keep);
        }
        self.hlt_count_base = self.hlt_count_base.saturating_add(p.hlt.hlt_count());
        self.hlt_imm_base = self
            .hlt_imm_base
            .saturating_add(p.hlt.hlt_immediate_wakes());
        let reset_ns = cpu::now_nanos();
        let (nr, nw) = self.disk.stats();
        kprintln!(
            "[uefi] guest warm reset #{}/{} (source={}, preserving {} CoW pages / {} MiB, {} KiB OVMF NVRAM, nvme r={} w={}, elapsed={} ms)",
            self.warm_resets.count(),
            self.warm_resets.max_resets(),
            source.as_str(),
            self.disk.cow_pages(),
            self.disk.cow_allocated_bytes() / (1024 * 1024),
            preserved_nvram_len / 1024,
            nr,
            nw,
            reset_ns.saturating_sub(self.start_ns) / 1_000_000
        );
        let mut reset_line = String::with_capacity(48);
        write_warm_reset_trace_into(&mut reset_line, self.warm_resets.count(), source.as_str());
        push_trace(&mut self.trace_log, reset_line);
        push_capped_trace_with(&mut self.nvme_trace, 64, |line| {
            write_warm_reset_nvme_trace_into(
                line,
                exits,
                self.warm_resets.count(),
                source.as_str(),
            );
        });
        {
            let mut st = UEFI_STATUS.lock();
            st.warm_resets = self.warm_resets.count();
            st.last_reset_source.clear();
            st.last_reset_source.push_str(source.as_str());
            st.bochs_fb_gpa = BOCHS_FB_GPA;
            st.vbe_enabled = false;
            st.halted = false;
        }
        // Keep the host `net::guest::Lease` slot reserved across the warm reset, but clear
        // all pre-reset NAT flows and queued RX replies so nothing leaks into the next boot.
        if let Some(lease) = &self.net_lease {
            lease.reset_session();
        }
        self.agent_host.on_warm_reset(self.win_binding);
    }
}
