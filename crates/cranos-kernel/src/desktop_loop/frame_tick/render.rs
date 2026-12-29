#[cfg(feature = "desktop-demo")]
use crate::demo_host;
use crate::desktop_host::{
    hold_live_canvas_until_input, render_cranpose_frame, repaint_full_cranpose,
};
use crate::*;

use super::super::{DesktopLoop, PassState};

impl DesktopLoop {
    pub(in crate::desktop_loop) fn tick_inference_and_render(&mut self, pass: &mut PassState) {
        let mut force_render = self.tick_llm_and_idle_status(pass.input_triggered_render);
        self.sync_desktop_polls_and_revisions(pass, &mut force_render);
        let power = self.tick_hardware_power_and_idle(pass, &mut force_render);
        let active_demo = self.has_active_demo();
        self.sync_live_windows_and_apps(pass, &mut force_render, active_demo);
        self.render_frame(pass, force_render, active_demo, power.busy_streaming);
        if self.step_deferred_startup() {
            return;
        }
        self.tick_post_startup_and_idle(pass, power);
    }

    fn has_active_demo(&self) -> bool {
        #[cfg(feature = "desktop-demo")]
        {
            self.demo_ui.is_some()
        }
        #[cfg(not(feature = "desktop-demo"))]
        {
            false
        }
    }

    fn render_frame(
        &mut self,
        pass: &PassState,
        force_render: bool,
        active_demo: bool,
        busy_streaming: bool,
    ) {
        // 5. Tick Cranpose and blit dirty rects to the PAT WC GOP framebuffer
        hda::poll();
        #[cfg(feature = "desktop-demo")]
        demo_host::poll_audio();
        cranpose_platform::poll_audio_input();
        if let Some(cover) = &mut self.cover {
            cover.poll(self.dark);
            if pass.need_full_repaint {
                repaint_full_cranpose(cover.host(), &mut self.hw_fb, self.cursor_moved);
            } else {
                render_cranpose_frame(cover.host(), &mut self.hw_fb, self.cursor_moved);
            }
        } else if active_demo {
            #[cfg(feature = "desktop-demo")]
            if let Some(d_ui) = self.demo_ui.as_mut() {
                match d_ui {
                    demo_host::DemoSession::Cpu(demo_host) => {
                        render_cranpose_frame(demo_host, &mut self.hw_fb, self.cursor_moved);
                    }
                    #[cfg(feature = "wgpu-custom")]
                    demo_host::DemoSession::Gpu(gpu_demo) => {
                        if gpu_demo.tick() && self.cursor_moved {
                            self.hw_fb.draw_cursor_direct(
                                self.cursor_x as u32,
                                self.cursor_y as u32,
                                true,
                            );
                        }
                    }
                }
            }
        } else if pass.need_full_repaint {
            if pass.hold_static_canvas {
                hold_live_canvas_until_input(&mut self.hw_fb);
            }
            if repaint_full_cranpose(&mut self.ui, &mut self.hw_fb, self.cursor_moved) {
                self.trace.presented(pass.response, self.tsc_hz);
            }
        } else if !busy_streaming || force_render {
            if render_cranpose_frame(&mut self.ui, &mut self.hw_fb, self.cursor_moved) {
                self.trace.presented(pass.response, self.tsc_hz);
            }
            let mut post_raise = false;
            if let Some((_, ws)) = live_window::take_v2_pending_raise() {
                post_raise |= self.ui.raise_window_by_state(ws);
            }
            if let Some(ws) = live_window::take_pending_guest_raise() {
                post_raise |= self.ui.raise_window_by_state(ws);
            }
            if post_raise {
                render_cranpose_frame(&mut self.ui, &mut self.hw_fb, self.cursor_moved);
            }
            let need_scroll = {
                let mut s = self.shared.borrow_mut();
                if s.auto_scroll_requested {
                    s.auto_scroll_requested = false;
                    s.pin_to_bottom && s.scroll_to_end()
                } else {
                    false
                }
            };
            if need_scroll {
                render_cranpose_frame(&mut self.ui, &mut self.hw_fb, self.cursor_moved);
            }
            if busy_streaming {
                self.last_stream_render_ns = cpu::now_nanos();
            }
            if power::snapshot().is_hypervisor {
                let diag = self.ui.debug_summary();
                if diag != self.last_host_diag {
                    kprintln!("[cranpose-host] desktop {}", diag);
                    self.last_host_diag = diag;
                }
            }
        }
    }
}
