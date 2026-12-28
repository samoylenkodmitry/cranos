use core::sync::atomic::Ordering;

use cranos_runtime::guest::Window;

use super::super::hw::*;
use super::super::hypercalls::*;
use super::state::{StepOutcome, VmExecState, YieldReason};

impl VmExecState<'_> {
    pub(super) fn handle_vmmcall_window(&mut self, hc: u64, next_pc: u64) -> StepOutcome {
        let v = self.pages.vmcb_pa;
        match hc {
            HC_WINDOW_PRESENT => {
                let gpa = self.regs.rbx;
                let w = (self.regs.rcx >> 32) as u32;
                let h = self.regs.rcx as u32;
                let stride = self.regs.rdx as usize;
                let row_bytes = (w as usize).saturating_mul(4);
                let span = stride.checked_mul(h as usize);
                let backed = span.is_some_and(|s| self.mem.is_range_backed(gpa, s));
                let valid = (1..=MAX_VM_WINDOW_W).contains(&w)
                    && (1..=MAX_VM_WINDOW_H).contains(&h)
                    && stride >= row_bytes;
                let mut copied = false;
                if valid && backed {
                    self.window_rgba.resize(row_bytes * h as usize, 0);
                    let mut ok_rows = true;
                    for y in 0..h as usize {
                        if !unsafe {
                            self.mem.read_bytes(
                                gpa + (y * stride) as u64,
                                &mut self.window_rgba[y * row_bytes..(y + 1) * row_bytes],
                            )
                        } {
                            ok_rows = false;
                            break;
                        }
                    }
                    copied = ok_rows;
                }
                if copied {
                    if let Some(id) = self.surface {
                        crate::boot_trace::maybe_record_first_app_pixel(id.surface);
                        crate::live_window::publish(id, w, h, &mut self.window_rgba);
                    }
                    self.window_w = w;
                    self.window_h = h;
                    self.window_presents = self.window_presents.saturating_add(1);
                    LAST_WINDOW_W.store(w as u64, Ordering::Relaxed);
                    LAST_WINDOW_H.store(h as u64, Ordering::Relaxed);
                    LAST_WINDOW_PRESENTS.fetch_add(1, Ordering::Relaxed);
                    unsafe { wr_u64(v, SAVE_RAX, 0) };
                } else {
                    if let Some(id) = self.surface {
                        crate::live_window::rejected(id);
                    }
                    self.window_rejected = self.window_rejected.saturating_add(1);
                    unsafe { wr_u64(v, SAVE_RAX, u64::MAX) };
                }
                unsafe { wr_u64(v, SAVE_RIP, next_pc) };
            }
            HC_CANCEL_ON_UNMAP | HC_CANCEL_ON_DISPLAY => {
                let accepted = matches!(self.window, Some(Window::Application(id, _, None))
                    if self.venus_grant.is_some()
                        && crate::gpu_bridge::arm_cancel_probe(id, hc == HC_CANCEL_ON_DISPLAY));
                unsafe {
                    wr_u64(v, SAVE_RAX, if accepted { 0 } else { u64::MAX });
                    wr_u64(v, SAVE_RIP, next_pc);
                }
            }
            HC_WINDOW_MARK => {
                let accepted = matches!(self.window, Some(Window::Application(id, ..))
                    if crate::live_window::mark(id, [self.regs.rbx, self.regs.rcx, self.regs.rdx]));
                unsafe {
                    wr_u64(v, SAVE_RAX, if accepted { 0 } else { u64::MAX });
                    wr_u64(v, SAVE_RIP, next_pc);
                }
            }
            HC_WINDOW_POLL_EVENT => {
                let ev = if let Some(id) = self.surface {
                    let Some(ev) = crate::live_window::poll(id) else {
                        return StepOutcome::Exit;
                    };
                    if ev == 0 {
                        self.yield_reason = YieldReason::Idle;
                    }
                    ev
                } else if self.event_cursor < self.input_events.len() {
                    let e = self.input_events[self.event_cursor];
                    self.event_cursor += 1;
                    e
                } else {
                    0
                };
                unsafe {
                    wr_u64(v, SAVE_RAX, ev);
                    wr_u64(v, SAVE_RIP, next_pc);
                }
            }
            HC_SURFACE_META => {
                let val = if self.regs.rbx == cranos_runtime::window_protocol_v2::WM_V2_PROBE_RBX
                    && self.regs.rcx == cranos_runtime::window_protocol_v2::WM_V2_PROBE_RCX
                {
                    cranos_runtime::window_protocol_v2::WM_V2_MAGIC
                } else if let Some(Window::Application(id, ..)) = self.window {
                    crate::live_window::update_surface_meta(
                        id,
                        self.regs.rbx,
                        self.regs.rcx as u32,
                        self.regs.rdx as u32,
                    );
                    0
                } else {
                    u64::MAX
                };
                unsafe {
                    wr_u64(v, SAVE_RAX, val);
                    wr_u64(v, SAVE_RIP, next_pc);
                }
            }
            HC_WINDOW_META_V2 => {
                let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                let val = if let Some(Window::Application(id, ..)) = self.window {
                    handle_window_meta_v2(id, &self.mem, cr3, self.regs.rbx, self.regs.rcx as usize)
                } else {
                    u64::MAX
                };
                unsafe {
                    wr_u64(v, SAVE_RAX, val);
                    wr_u64(v, SAVE_RIP, next_pc);
                }
            }
            HC_WINDOW_POLL_V2 => {
                let ev = if let Some(Window::Application(id, ..)) = self.window {
                    let Some(ev) = crate::live_window::poll_event_v2(id) else {
                        return StepOutcome::Exit;
                    };
                    if ev.rax == 0 {
                        self.yield_reason = YieldReason::Idle;
                    }
                    ev
                } else {
                    cranos_runtime::window_protocol_v2::PollEventV2::EMPTY
                };
                self.regs.rdx = ev.rdx;
                self.regs.r8 = ev.r8;
                self.regs.r9 = ev.r9;
                self.regs.r10 = ev.r10;
                unsafe {
                    wr_u64(v, SAVE_RAX, ev.rax);
                    wr_u64(v, SAVE_RIP, next_pc);
                }
            }
            HC_WINDOW_PRESENT_V2 => {
                let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                let val = if let Some(Window::Application(id, ..)) = self.window {
                    let res = handle_window_present_v2(
                        id,
                        &self.mem,
                        cr3,
                        self.regs.rbx,
                        self.regs.rcx as usize,
                    );
                    if res == 0 {
                        crate::boot_trace::maybe_record_first_app_pixel(id.surface);
                    }
                    res
                } else {
                    u64::MAX
                };
                if val == 0 {
                    self.window_presents = self.window_presents.saturating_add(1);
                }
                unsafe {
                    wr_u64(v, SAVE_RAX, val);
                    wr_u64(v, SAVE_RIP, next_pc);
                }
            }
            HC_VENUS_PRESENT => {
                let w = (self.regs.rcx >> 32) as u32;
                let h = self.regs.rcx as u32;
                let mut accepted = false;
                if let (Some(Window::Application(id, ..)), Some(info), Some(npt)) =
                    (self.window, self.venus_grant, self.dynamic_npt.as_ref())
                    && (1..=MAX_VM_WINDOW_W).contains(&w)
                    && (1..=MAX_VM_WINDOW_H).contains(&h)
                    && self.regs.rdx <= 1
                {
                    let start = crate::cpu::now_nanos();
                    let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                    self.window_staging.resize((w * h * 4) as usize, 0);
                    if crate::gpu_bridge::copy_frame(
                        info.grant,
                        self.regs.rbx,
                        &mut self.window_staging,
                        |va| {
                            let gpa =
                                unsafe { crate::svm_mmio::user_read_gpa(&self.mem, cr3, va) }?;
                            Some((gpa, npt.dynamic_hpa(gpa)?))
                        },
                    ) {
                        if self.regs.rdx == 0 {
                            cranos_runtime::surface::convert_xrgb(&mut self.window_staging);
                        } else {
                            fill_alpha_opaque_swar(&mut self.window_staging);
                        }
                        accepted = crate::live_window::publish_venus(
                            id,
                            w,
                            h,
                            &mut self.window_staging,
                            start,
                        );
                    }
                }
                if accepted {
                    if let Some(Window::Application(id, ..)) = self.window {
                        crate::boot_trace::maybe_record_first_app_pixel(id.surface);
                    }
                    self.window_w = w;
                    self.window_h = h;
                    self.window_presents = self.window_presents.saturating_add(1);
                    LAST_WINDOW_W.store(w as u64, Ordering::Relaxed);
                    LAST_WINDOW_H.store(h as u64, Ordering::Relaxed);
                    LAST_WINDOW_PRESENTS.fetch_add(1, Ordering::Relaxed);
                }
                // A rejected optional import falls back to the regular canvas.
                unsafe {
                    wr_u64(v, SAVE_RAX, if accepted { 0 } else { u64::MAX });
                    wr_u64(v, SAVE_RIP, next_pc);
                }
            }
            HC_WINDOW_PRESENT_GVA | HC_WINDOW_XRGB_GVA => {
                let base_gva = self.regs.rbx;
                let w = (self.regs.rcx >> 32) as u32;
                let h = self.regs.rcx as u32;
                let stride = self.regs.rdx as usize;
                let row_bytes = (w as usize).saturating_mul(4);
                let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                let dims_ok = (hc != HC_WINDOW_XRGB_GVA
                    || matches!(self.window, Some(Window::Application(..))))
                    && u32::try_from(stride)
                        .ok()
                        .and_then(|s| {
                            crate::ring3_vmm::validate_window_present_ring3(
                                hc == HC_WINDOW_XRGB_GVA,
                                w,
                                h,
                                s,
                                base_gva,
                            )
                        })
                        .unwrap_or_else(|| {
                            (1..=MAX_VM_WINDOW_W).contains(&w)
                                && (1..=MAX_VM_WINDOW_H).contains(&h)
                                && stride >= row_bytes
                                && stride.checked_mul(h as usize).is_some()
                        });
                let mut copied = false;
                if dims_ok {
                    self.window_staging.resize(row_bytes * h as usize, 0);
                    let mut ok_rows = true;
                    'rows: for y in 0..h as usize {
                        let Some(row_gva) = base_gva.checked_add((y * stride) as u64) else {
                            ok_rows = false;
                            break;
                        };
                        let mut off = 0usize;
                        while off < row_bytes {
                            let Some(gva) = row_gva.checked_add(off as u64) else {
                                ok_rows = false;
                                break 'rows;
                            };
                            let page_rem = 0x1000usize - ((gva as usize) & 0xFFF);
                            let chunk = (row_bytes - off).min(page_rem);
                            let Some(gpa) =
                                (unsafe { crate::svm_mmio::translate_gva(&self.mem, cr3, gva) })
                            else {
                                ok_rows = false;
                                break 'rows;
                            };
                            if !unsafe {
                                self.mem.read_bytes(
                                    gpa,
                                    &mut self.window_staging
                                        [y * row_bytes + off..y * row_bytes + off + chunk],
                                )
                            } {
                                ok_rows = false;
                                break 'rows;
                            }
                            off += chunk;
                        }
                    }
                    if ok_rows {
                        if hc == HC_WINDOW_XRGB_GVA
                            && let Some(id) = self.surface
                        {
                            crate::live_window::import_xrgb(id, w, h, &mut self.window_staging);
                        }
                        core::mem::swap(&mut self.window_rgba, &mut self.window_staging);
                        if let Some(id) = self.surface {
                            crate::boot_trace::maybe_record_first_app_pixel(id.surface);
                            crate::live_window::publish(id, w, h, &mut self.window_rgba);
                        }
                        self.window_w = w;
                        self.window_h = h;
                        self.window_presents = self.window_presents.saturating_add(1);
                        LAST_WINDOW_W.store(w as u64, Ordering::Relaxed);
                        LAST_WINDOW_H.store(h as u64, Ordering::Relaxed);
                        LAST_WINDOW_PRESENTS.fetch_add(1, Ordering::Relaxed);
                        copied = true;
                    }
                }
                if !copied && let Some(id) = self.surface {
                    crate::live_window::rejected(id);
                }
                if copied {
                    unsafe { wr_u64(v, SAVE_RAX, 0) };
                } else {
                    self.window_rejected = self.window_rejected.saturating_add(1);
                    unsafe { wr_u64(v, SAVE_RAX, u64::MAX) };
                }
                unsafe { wr_u64(v, SAVE_RIP, next_pc) };
            }
            _ => return StepOutcome::Exit,
        }
        StepOutcome::Continue
    }
}
