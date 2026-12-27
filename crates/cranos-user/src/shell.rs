use core::cell::RefCell;
use cranos_runtime::process::{animation_reply, window_reply};
use cranos_runtime::surface::{BUTTON, KEY, MOTION, RESIZE};
use cranpose::window_host::WindowHost;
use cranpose_app_shell::{AppShell, default_root_key};
use cranpose_foundation::{PointerButton, PointerSource};
use cranpose_render_common::text_fonts::TextFonts;
use cranpose_render_pixels::{Picture, PixelRect, PixelsRenderer};

const W: u32 = 560;
const H: u32 = 384;

struct Shell {
    app: AppShell<PixelsRenderer>,
    host: WindowHost,
    picture: Picture,
    damage: Vec<PixelRect>,
    cursor: (f32, f32),
    size: (u32, u32),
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
            damage: Vec::with_capacity(16),
            cursor: (0., 0.),
            size: (W, H),
        }
    }

    fn render(&mut self, now: u64, event: u64, pixels: &mut [u8]) {
        self.host.in_scope(|| {
            let kind = (event >> 48) as u16;
            let a = ((event >> 24) & 0xffffff) as u32;
            let b = (event & 0xffffff) as u32;
            if kind == RESIZE
                && (1..=1920).contains(&a)
                && (1..=1080).contains(&b)
                && self.size != (a, b)
            {
                self.size = (a, b);
                self.picture = Picture::default();
                self.app.set_buffer_size(a, b);
                self.app.set_viewport(a as f32, b as f32);
            }
            let (w, h) = self.size;
            let pixels = &mut pixels[..w as usize * h as usize * 4];
            {
                let mut primary = self.app.primary();
                primary.set_pointer_source(PointerSource::Mouse);
                match kind {
                    KEY => {
                        if let Some(key) = cranos_window::decode(a, b) {
                            let _ = primary.on_key_event(&key);
                        }
                    }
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
                self.damage.clear();
                renderer.update_picture(&mut self.picture, w, h, 1., &mut self.damage);
                for &area in &self.damage {
                    renderer.draw_picture_area_in_frame(&self.picture, area, pixels, w);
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
    let bytes = cranos_runtime::process::FRAME_CAP;
    if pixels.is_null() || bytes > capacity {
        return 0;
    }
    if crate::pal::negotiate_desktop_surface(version).is_err() {
        return 0;
    }
    crate::pal::set_frame_clock(now);
    if first != 0 {
        unsafe { crate::mem::init() };
    }
    let target = unsafe { core::slice::from_raw_parts_mut(pixels, bytes) };
    STATE.with(|slot| {
        let mut slot = slot.borrow_mut();
        let shell = slot.get_or_insert_with(|| Shell::new(content));
        shell.render(now, event, target);
        if shell.app.has_transient_frame_callbacks() || shell.app.has_active_animations() {
            animation_reply(shell.size.0, shell.size.1)
        } else {
            window_reply(shell.size.0, shell.size.1)
        }
    })
}
