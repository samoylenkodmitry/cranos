use crate::input::InputEvent;
use crate::{cpu, crandesk_app, fb, i2c_hid, input, net, power, ps2, smp, vr_host, xhci};

pub(crate) fn hold_live_canvas_until_input(hw_fb: &mut fb::Framebuffer) {
    let w = hw_fb.width as i64;
    let h = hw_fb.height as i64;
    let badge_w = 680i64.min(w);
    let badge_h = 38i64;
    let bx = (w - badge_w - 16).max(0);
    let by = (h - badge_h - 16).max(0);
    fb::canvas_rect(bx, by, badge_w, badge_h, 0x0F172A);
    fb::canvas_rect(bx, by, badge_w, 3, 0x38BDF8);
    fb::canvas_text(
        bx + 14,
        by + 13,
        "LIVE CANVAS | PRESS ANY KEY OR CLICK TO RETURN",
        0xF8FAFC,
        2,
    );
    let _ = fb::take_canvas_dirty();

    // Drain any stale pre-canvas keystrokes/clicks first so the canvas stays visible.
    ps2::poll();
    xhci::poll();
    i2c_hid::poll();
    input::poll_serial();
    while input::pop().is_some() {}

    loop {
        ps2::poll();
        xhci::poll();
        i2c_hid::poll();
        input::poll_serial();
        let polled_ns = cpu::now_nanos();
        net::poll();
        vr_host::poll();
        crandesk_app::poll();
        let mut exit = false;
        while let Some(keyed) = input::pop_key(polled_ns) {
            match keyed.event {
                // The key that opened the picture can still be down.
                InputEvent::KeyDown { .. } if keyed.repeat => {}
                InputEvent::KeyDown { .. } | InputEvent::MouseButton { pressed: true, .. } => {
                    exit = true;
                }
                _ => {}
            }
        }
        if exit {
            break;
        }
        power::tick(false);
        if net::arm_rx_irq_for_idle() {
            smp::idle_wait_tick();
            net::on_idle_wake();
        }
    }
}
