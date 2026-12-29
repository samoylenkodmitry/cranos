use cranos_runtime::idle::Idle;
use cranos_runtime::kernel_lib_spine_hotpath::join2;

use crate::cranpose_host::{CranposeHost, PointerButton};
use crate::{cpu, fb, input, keyboard, kprintln, live_window, lock_screen, s3_sleep, shell_ui};

pub(crate) fn render_cranpose_frame(
    ui: &mut CranposeHost,
    hw_fb: &mut fb::Framebuffer,
    show_cursor: bool,
) -> bool {
    let painted = ui.tick_and_present(cpu::now_nanos(), hw_fb, false, show_cursor);
    if painted
        && ui
            .active_window_state()
            .is_some_and(live_window::is_dedicated_guest_window)
    {
        live_window::presented();
    }
    painted
}

pub(crate) fn repaint_full_cranpose(
    ui: &mut CranposeHost,
    hw_fb: &mut fb::Framebuffer,
    show_cursor: bool,
) -> bool {
    ui.tick_and_present(cpu::now_nanos(), hw_fb, true, show_cursor)
}

pub(crate) fn sync_cover(
    cover: &mut Option<lock_screen::Cover>,
    ui: &mut CranposeHost,
    fb: &fb::Framebuffer,
    ui_scale: f32,
    fonts: &[&'static [u8]],
    dark: bool,
) -> bool {
    let shown = dark || lock_screen::is_shown();
    if shown == cover.is_some() {
        return false;
    }
    if shown {
        // A click that began on the desktop ends here. Events from before the lock reach nobody.
        for button in [
            PointerButton::Primary,
            PointerButton::Secondary,
            PointerButton::Middle,
        ] {
            ui.pointer_button(button, false);
        }
        while input::pop().is_some() {}
    }
    input::stop_repeat();
    keyboard::apply();
    *cover = shown.then(|| lock_screen::Cover::new((fb.width, fb.height), ui_scale, fonts, dark));
    ui.set_hidden(shown);
    true
}

pub(crate) fn run_sleep_request(
    shared: &shell_ui::Shared,
    idle: &mut Idle,
    fallback_lock_and_blank: bool,
) {
    {
        let mut s = shared.borrow_mut();
        s.desktop.close_popovers();
        s.notify();
    }
    if let Err(err) = s3_sleep::enter_s3() {
        kprintln!("[s3] Sleep refused: {}", err);
        if fallback_lock_and_blank {
            let _ = lock_screen::lock();
            idle.darken();
        }
        if !lock_screen::is_shown() {
            let mut s = shared.borrow_mut();
            s.desktop
                .show_toast(join2("Cannot sleep: ", &err), cpu::now_nanos());
            s.notify();
        }
    }
}
