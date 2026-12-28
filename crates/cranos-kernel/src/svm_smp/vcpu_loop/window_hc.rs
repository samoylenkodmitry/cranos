use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::start_record::Step;

use super::super::channels::ProxyRequest;
use super::super::vcpu::VcpuSliceResult;
use super::slice::{LoopAction, SliceCtx};
use crate::svm::{
    HC_SURFACE_META, HC_VENUS_PRESENT, HC_WINDOW_MARK, HC_WINDOW_META_V2, HC_WINDOW_POLL_EVENT,
    HC_WINDOW_POLL_V2, HC_WINDOW_PRESENT, HC_WINDOW_PRESENT_GVA, HC_WINDOW_PRESENT_V2,
    HC_WINDOW_XRGB_GVA, LAST_WINDOW_H, LAST_WINDOW_PRESENTS, LAST_WINDOW_W, MAX_VM_WINDOW_H,
    MAX_VM_WINDOW_W, SAVE_CR3, SAVE_RAX, SAVE_RIP, Window, fill_alpha_opaque_swar,
    handle_window_meta_v2, handle_window_present_v2, rd_u64, wr_u64,
};

impl SliceCtx<'_, '_> {
    #[inline(always)]
    pub(super) fn handle_window_vmmcall(&mut self, hc: u64, next_pc: u64) -> LoopAction {
        let v = self.v;
        let shared = self.shared;

        unsafe {
            match hc {
                HC_WINDOW_POLL_EVENT => {
                    let ev = if let Some(id) = shared.surface {
                        let Some(ev) = crate::live_window::poll(id) else {
                            shared.stop.store(true, Ordering::Release);
                            shared.wake_all_aps();
                            return LoopAction::Break(VcpuSliceResult::Exited);
                        };
                        ev
                    } else {
                        let mut dev = shared.devices.lock();
                        if dev.event_cursor < dev.input_events.len() {
                            let e = dev.input_events[dev.event_cursor];
                            dev.event_cursor += 1;
                            e
                        } else {
                            0
                        }
                    };
                    wr_u64(v, SAVE_RAX, ev);
                    wr_u64(v, SAVE_RIP, next_pc);
                }
                HC_WINDOW_MARK => {
                    let val = if let Some(Window::Application(id, ..)) = shared.window {
                        if crate::live_window::mark(
                            id,
                            [self.regs.rbx, self.regs.rcx, self.regs.rdx],
                        ) {
                            0
                        } else {
                            u64::MAX
                        }
                    } else {
                        u64::MAX
                    };
                    wr_u64(v, SAVE_RAX, val);
                    wr_u64(v, SAVE_RIP, next_pc);
                }
                HC_SURFACE_META => {
                    let val = if self.regs.rbx
                        == cranos_runtime::window_protocol_v2::WM_V2_PROBE_RBX
                        && self.regs.rcx == cranos_runtime::window_protocol_v2::WM_V2_PROBE_RCX
                    {
                        cranos_runtime::window_protocol_v2::WM_V2_MAGIC
                    } else if let Some(Window::Application(id, ..)) = shared.window {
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
                    wr_u64(v, SAVE_RAX, val);
                    wr_u64(v, SAVE_RIP, next_pc);
                }
                HC_WINDOW_META_V2 => {
                    let cr3 = rd_u64(v, SAVE_CR3);
                    let val = if let Some(Window::Application(id, ..)) = shared.window {
                        shared.start.mark(Step::Window, crate::cpu::now_nanos);
                        handle_window_meta_v2(
                            id,
                            &shared.mem,
                            cr3,
                            self.regs.rbx,
                            self.regs.rcx as usize,
                        )
                    } else {
                        u64::MAX
                    };
                    wr_u64(v, SAVE_RAX, val);
                    wr_u64(v, SAVE_RIP, next_pc);
                }
                HC_WINDOW_POLL_V2 => {
                    let ev = if let Some(Window::Application(id, ..)) = shared.window {
                        let Some(ev) = crate::live_window::poll_event_v2(id) else {
                            shared.stop.store(true, Ordering::Release);
                            shared.wake_all_aps();
                            return LoopAction::Break(VcpuSliceResult::Exited);
                        };
                        ev
                    } else {
                        cranos_runtime::window_protocol_v2::PollEventV2::EMPTY
                    };
                    self.regs.rdx = ev.rdx;
                    self.regs.r8 = ev.r8;
                    self.regs.r9 = ev.r9;
                    self.regs.r10 = ev.r10;
                    wr_u64(v, SAVE_RAX, ev.rax);
                    wr_u64(v, SAVE_RIP, next_pc);
                }
                HC_WINDOW_PRESENT_V2 => {
                    let cr3 = rd_u64(v, SAVE_CR3);
                    let val = if let Some(Window::Application(id, ..)) = shared.window {
                        let res = handle_window_present_v2(
                            id,
                            &shared.mem,
                            cr3,
                            self.regs.rbx,
                            self.regs.rcx as usize,
                        );
                        if res == 0 {
                            shared.has_picture(id.surface);
                        }
                        res
                    } else {
                        u64::MAX
                    };
                    wr_u64(v, SAVE_RAX, val);
                    wr_u64(v, SAVE_RIP, next_pc);
                }
                HC_VENUS_PRESENT => {
                    let w = (self.regs.rcx >> 32) as u32;
                    let h = self.regs.rcx as u32;
                    let mut accepted = false;
                    if let (Some(Window::Application(id, ..)), Some(info)) =
                        (shared.window, shared.venus_grant)
                        && (1..=MAX_VM_WINDOW_W).contains(&w)
                        && (1..=MAX_VM_WINDOW_H).contains(&h)
                        && self.regs.rdx <= 1
                    {
                        let start = crate::cpu::now_nanos();
                        let cr3 = rd_u64(v, SAVE_CR3);
                        self.present_buf.resize((w * h * 4) as usize, 0);
                        let copied = {
                            let npt_guard = shared.npt.lock();
                            npt_guard.as_ref().is_some_and(|npt| {
                                crate::gpu_bridge::copy_frame(
                                    info.grant,
                                    self.regs.rbx,
                                    self.present_buf,
                                    |va| {
                                        let gpa =
                                            crate::svm_mmio::user_read_gpa(&shared.mem, cr3, va)?;
                                        Some((gpa, npt.dynamic_hpa(gpa)?))
                                    },
                                )
                            })
                        };
                        if copied {
                            if self.regs.rdx == 0 {
                                cranos_runtime::surface::convert_xrgb(self.present_buf);
                            } else {
                                fill_alpha_opaque_swar(self.present_buf);
                            }
                            accepted = crate::live_window::publish_venus(
                                id,
                                w,
                                h,
                                self.present_buf,
                                start,
                            );
                            if accepted {
                                crate::smp::wake_bsp();
                            }
                        }
                    }
                    if accepted {
                        if let Some(Window::Application(id, ..)) = shared.window {
                            shared.has_picture(id.surface);
                        }
                        let mut dev = shared.devices.lock();
                        dev.window_w = w;
                        dev.window_h = h;
                        dev.window_presents = dev.window_presents.saturating_add(1);
                        LAST_WINDOW_W.store(w as u64, Ordering::Relaxed);
                        LAST_WINDOW_H.store(h as u64, Ordering::Relaxed);
                        LAST_WINDOW_PRESENTS.fetch_add(1, Ordering::Relaxed);
                    }
                    wr_u64(v, SAVE_RAX, if accepted { 0 } else { u64::MAX });
                    wr_u64(v, SAVE_RIP, next_pc);
                }
                HC_WINDOW_PRESENT | HC_WINDOW_PRESENT_GVA | HC_WINDOW_XRGB_GVA => {
                    let w = (self.regs.rcx >> 32) as u32;
                    let h = self.regs.rcx as u32;
                    let stride = self.regs.rdx as usize;
                    let row_bytes = (w as usize).saturating_mul(4);
                    let dims_ok = (hc != HC_WINDOW_XRGB_GVA
                        || matches!(shared.window, Some(Window::Application(..))))
                        && (1..=MAX_VM_WINDOW_W).contains(&w)
                        && (1..=MAX_VM_WINDOW_H).contains(&h)
                        && stride >= row_bytes
                        && stride.checked_mul(h as usize).is_some();
                    let mut ok_copy = false;
                    if dims_ok {
                        self.present_buf.resize(row_bytes * h as usize, 0);
                        if hc == HC_WINDOW_PRESENT {
                            if let Some(span) = stride.checked_mul(h as usize)
                                && shared.mem.is_range_backed(self.regs.rbx, span)
                            {
                                let mut ok_rows = true;
                                for y in 0..h as usize {
                                    if !shared.mem.read_bytes(
                                        self.regs.rbx + (y * stride) as u64,
                                        &mut self.present_buf[y * row_bytes..(y + 1) * row_bytes],
                                    ) {
                                        ok_rows = false;
                                        break;
                                    }
                                }
                                ok_copy = ok_rows;
                            }
                        } else {
                            let cr3 = rd_u64(v, SAVE_CR3);
                            let mut ok_rows = true;
                            'rows: for y in 0..h as usize {
                                let Some(row_gva) = self.regs.rbx.checked_add((y * stride) as u64)
                                else {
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
                                        crate::svm_mmio::translate_gva(&shared.mem, cr3, gva)
                                    else {
                                        ok_rows = false;
                                        break 'rows;
                                    };
                                    if !shared.mem.read_bytes(
                                        gpa,
                                        &mut self.present_buf
                                            [y * row_bytes + off..y * row_bytes + off + chunk],
                                    ) {
                                        ok_rows = false;
                                        break 'rows;
                                    }
                                    off += chunk;
                                }
                            }
                            ok_copy = ok_rows;
                        }
                    }
                    if ok_copy {
                        if let Some(id) = shared.surface {
                            shared.has_picture(id.surface);
                            if hc != HC_WINDOW_XRGB_GVA {
                                if crate::live_window::publish(id, w, h, self.present_buf) {
                                    crate::smp::wake_bsp();
                                }
                            } else if crate::nvgpu_ui::is_ready()
                                && crate::vram_arbiter::can_submit_ui_gpu()
                            {
                                let _ = shared.proxy.call(
                                    self.host_apic_id,
                                    ProxyRequest::WindowGpuXrgbPresent {
                                        id,
                                        w,
                                        h,
                                        buf: self.present_buf as *mut Vec<u8>,
                                    },
                                    &shared.stop,
                                );
                            } else {
                                let import_start = crate::cpu::now_nanos();
                                cranos_runtime::surface::convert_xrgb(self.present_buf);
                                if crate::live_window::publish_cpu_xrgb(
                                    id,
                                    w,
                                    h,
                                    self.present_buf,
                                    import_start,
                                ) {
                                    crate::smp::wake_bsp();
                                }
                            }
                        }
                        let mut dev = shared.devices.lock();
                        dev.window_w = w;
                        dev.window_h = h;
                        dev.window_presents = dev.window_presents.saturating_add(1);
                        if shared.surface.is_none() {
                            dev.window_rgba = core::mem::take(self.present_buf);
                        }
                        LAST_WINDOW_W.store(w as u64, Ordering::Relaxed);
                        LAST_WINDOW_H.store(h as u64, Ordering::Relaxed);
                        LAST_WINDOW_PRESENTS.fetch_add(1, Ordering::Relaxed);
                        wr_u64(v, SAVE_RAX, 0);
                    } else {
                        if let Some(id) = shared.surface {
                            crate::live_window::rejected(id);
                        }
                        let mut dev = shared.devices.lock();
                        dev.window_rejected = dev.window_rejected.saturating_add(1);
                        wr_u64(v, SAVE_RAX, u64::MAX);
                    }
                    wr_u64(v, SAVE_RIP, next_pc);
                }
                _ => {}
            }
        }
        LoopAction::Continue
    }
}
