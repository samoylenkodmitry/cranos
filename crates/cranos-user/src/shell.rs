use core::cell::RefCell;
use core::sync::atomic::Ordering;
use cranos_runtime::process::{VERSION, frame_reply};
use cranos_runtime::surface::{BUTTON, MOTION};
use cranpose::window_host::WindowHost;
use cranpose_app_shell::{AppShell, default_root_key};
use cranpose_foundation::{PointerButton, PointerSource};
use cranpose_render_common::text_fonts::TextFonts;
use cranpose_render_pixels::{Picture, PixelsRenderer};

const W: u32 = 560;
const H: u32 = 384;

struct Shell {
    app: AppShell<PixelsRenderer>,
    host: WindowHost,
    picture: Picture,
    cursor: (f32, f32),
}

impl Shell {
    fn new(content: fn()) -> Self {
        let host = WindowHost::new();
        let renderer = PixelsRenderer::with_text_fonts(TextFonts::from_fonts_or_default(&[]));
        let app = host.in_scope(|| {
            AppShell::new_with_size_and_density(
                renderer,
                default_root_key(),
                content,
                (W, H),
                (W as f32, H as f32),
                1.0,
            )
        });
        Self {
            app,
            host,
            picture: Picture::default(),
            cursor: (0., 0.),
        }
    }

    fn render(&mut self, now: u64, event: u64, pixels: &mut [u8]) {
        self.host.in_scope(|| {
            let kind = (event >> 48) as u16;
            let a = ((event >> 24) & 0xffffff) as u32;
            let b = (event & 0xffffff) as u32;
            {
                let mut primary = self.app.primary();
                primary.set_pointer_source(PointerSource::Mouse);
                match kind {
                    MOTION => {
                        self.cursor = (a as f32, b as f32);
                        let _ = primary.set_cursor(self.cursor.0, self.cursor.1);
                    }
                    BUTTON if b == 1 => {
                        let _ = primary.mouse_button_pressed(PointerButton::Primary);
                    }
                    BUTTON => {
                        let _ = primary.pointer_released_at_position(self.cursor.0, self.cursor.1);
                    }
                    _ => {}
                }
            }
            self.app.run_pending_tasks();
            let _ = self.app.update_at_frame_time_nanos(now);
            self.app.primary().with_renderer(|renderer| {
                let mut damage = Vec::new();
                renderer.update_picture(&mut self.picture, W, H, 1., &mut damage);
                for area in damage {
                    renderer.draw_picture_area_in_frame(&self.picture, area, pixels, W);
                }
            });
        });
    }
}

thread_local! {
    static STATE:RefCell<Option<Shell>> = const { RefCell::new(None) };
}

pub unsafe fn frame(
    version: u64,
    now: u64,
    event: u64,
    first: u64,
    pixels: *mut u8,
    capacity: usize,
    content: fn(),
) -> u64 {
    let bytes = (W * H * 4) as usize;
    if version != VERSION || pixels.is_null() || bytes > capacity {
        return 0;
    }
    crate::pal::CLOCK.store(now, Ordering::Relaxed);
    if first != 0 {
        unsafe { crate::mem::init() };
    }
    let target = unsafe { core::slice::from_raw_parts_mut(pixels, bytes) };
    STATE.with(|slot| {
        slot.borrow_mut()
            .get_or_insert_with(|| Shell::new(content))
            .render(now, event, target)
    });
    frame_reply(W, H)
}
