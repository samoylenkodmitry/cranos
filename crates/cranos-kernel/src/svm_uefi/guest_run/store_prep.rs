use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::format_uefi_cannot_store_reason;
use cranos_runtime::windows_container::{Next, Work};

use crate::cpu;
use crate::kprintln;
use crate::own_core;

use super::super::api::*;
use super::super::platform::*;
use super::super::processors::*;
use super::super::stored;
use super::super::windows_base;
use super::lazy_eoi::sync_lazy_eoi;

impl Guest<'_> {
    pub(super) fn poll_preparation(
        &mut self,
        b: &mut Boot,
        p: &Processor,
        me: usize,
        now_ns: u64,
    ) -> Option<Slice> {
        if self.cfg.role != Role::Preparation || me != 0 {
            return None;
        }
        let (reads, writes) = self.disk.stats();
        // With an early copy the programs do not wait for this one.
        let wanted = crate::win_agent_host::is_waited_for() && !stored::is_there();
        // No program is open, so only the clock service reads this page.
        let asked_ns = UEFI_CLOCK_READ_NS.load(Ordering::Relaxed);
        let work = Work {
            requests: reads + writes,
            halts: b.halts,
            all_rest: b.all_rest,
        };
        match self
            .preparation
            .look(now_ns, self.agent_host.is_ready(), asked_ns, wanted, work)
        {
            Next::Wait => None,
            Next::Store { quiet: now_quiet } => {
                self.quiet = now_quiet;
                if !self.preparation.clock_works(now_ns, asked_ns)
                    && !UEFI_STORE_REQ.load(Ordering::Acquire)
                {
                    kprintln!("[windows-base] Windows did not start the clock service");
                }
                UEFI_STORE_REQ.store(true, Ordering::Release);
                None
            }
            Next::GiveUp => {
                b.shutdown_reason = String::from("the sign-in of Windows did not end");
                Some(Slice::Ended)
            }
            Next::StandsStill => {
                b.shutdown_reason = String::from(windows_base::STANDS_STILL);
                let (last_exit_code, last_rip) = (self.last_exit_code, self.last_rip);
                let (device_uses, lapic_irr) = (self.device_uses, b.apics[me].irr);
                let device_places = &self.device_places;
                kprintln!(
                    "[windows-base] Windows stands still: exit {last_exit_code:#x} at {last_rip:#x}, halted: {}, {device_uses} uses of devices, the last ones at {device_places:x?}, interrupt in work: {:x?}, interrupts that wait: {lapic_irr:x?}",
                    p.hlt.is_halted(),
                    b.apics[me].lapic.highest_isr()
                );
                Some(Slice::Ended)
            }
        }
    }

    pub(super) fn try_store_guest(
        &mut self,
        b: &mut Boot,
        all: &Processors,
        p: &mut Processor,
    ) -> Option<Slice> {
        UEFI_STORE_REQ.store(false, Ordering::Release);
        let fw_bytes = &self.fw_bytes;
        let fw_sha256 = self.fw_sha256;
        let fw_start_off = self.fw_start_off;
        let fw_varstore_len = self.fw_varstore_len;
        let ram_bytes = self.ram_bytes;
        let done = if self.started_from != "firmware" {
            Err(String::from("this guest came from a stored one"))
        } else {
            let mut chunk_buf = [0u8; 4096];
            let mut flash_changed = false;
            let mut off = fw_varstore_len;
            let read_chunk = |at: usize, dst: &mut [u8]| {
                unsafe { read_flash_slice(&b.flash_frames, at, dst) };
            };
            while off < fw_bytes.len() {
                let n = (fw_bytes.len() - off).min(chunk_buf.len());
                read_chunk(fw_start_off + off, &mut chunk_buf[..n]);
                if chunk_buf[..n] != fw_bytes[off..off + n] {
                    flash_changed = true;
                    break;
                }
                off += n;
            }
            if flash_changed {
                Err(String::from("the guest changed its firmware"))
            } else {
                let mut varstore = vec![0u8; fw_varstore_len];
                read_chunk(fw_start_off, &mut varstore);
                let vp0_assist_msr = b.exec.hyperv.vp_assist_page_msr;
                sync_lazy_eoi(
                    &mut b.npt,
                    &b.guest_mem,
                    b.vm_id,
                    vp0_assist_msr,
                    &mut b.apics,
                    p,
                    true,
                );
                for id in 1..all.count() {
                    let other = unsafe { all.at(id) };
                    sync_lazy_eoi(
                        &mut b.npt,
                        &b.guest_mem,
                        b.vm_id,
                        vp0_assist_msr,
                        &mut b.apics,
                        other,
                        true,
                    );
                }
                let quiet = self.quiet;
                let disk = &mut self.disk;
                let stopped = stored::Stopped {
                    vm_id: b.vm_id,
                    npt: &mut b.npt,
                    exec: &mut b.exec,
                    first: p,
                    all,
                    apics: &mut b.apics,
                    picture: &b.fb_frames,
                    picture_gpa: b.bochs_fb_gpa,
                    varstore,
                    now: cpu::moment(),
                    agent: self.agent_host.tcp_opt_mut().map(|tcp| tcp.clone()),
                };
                own_core::on_desktop(|| {
                    stored::source_of(fw_sha256, disk, ram_bytes)
                        .and_then(|source| stored::keep(stopped, disk, source, quiet))
                })
            }
        };
        match done {
            Ok(()) => {
                b.shutdown_reason = String::from("stored");
                Some(Slice::Ended)
            }
            Err(why) => {
                b.wants_still = false;
                b.apics.wake_all();
                kprintln!("[uefi] cannot store this guest: {why}");
                // No later moment helps. The programs that wait get this answer.
                if self.cfg.role == Role::Preparation {
                    b.shutdown_reason = format_uefi_cannot_store_reason(&why);
                    UEFI_STATUS.lock().store_error = why;
                    return Some(Slice::Ended);
                }
                UEFI_STATUS.lock().store_error = why;
                None
            }
        }
    }
}
