use alloc::string::String;

use cranpose::prelude::*;

use cranos_runtime::cranscript::Val;
use cranos_runtime::generated_app::SemanticRole;
use cranos_runtime::ui_frame_hotpath::write_prefixed_u64_into;

use super::super::host_core::{ComposeHost, HostBackend};

impl ComposeHost<'_> {
    pub(super) fn builtin_canvas(&mut self, args: &[Val]) -> Result<Val, String> {
        self.require_compose("Canvas")?;
        let modifier = args
            .first()
            .and_then(|v| self.arena.borrow().get_mod(v))
            .unwrap_or_else(|| Modifier::empty().fill_max_width().height(120.0));
        let Some(cl) = args.iter().find_map(Val::as_closure) else {
            return Err(String::from("Canvas(modifier, |c| { ... })"));
        };
        if let HostBackend::Headless(h) = &mut self.backend {
            h.node_count += 1;
            h.draws.push((Size::new(320.0, 140.0), cl));
        } else {
            let cb = self.make_draw_callback(cl);
            let nk = self.arena.borrow_mut().next_node_key();
            cranpose::key(nk, move || {
                let draw = cb.clone();
                Box(
                    modifier.clone().draw_behind(move |scope| draw(scope)),
                    BoxSpec::default(),
                    || {},
                );
            });
        }
        Ok(Val::Null)
    }

    pub(super) fn builtin_shader_rect(&mut self, args: &[Val]) -> Result<Val, String> {
        self.require_compose("ShaderRect")?;
        let (modifier, handle_arg) = if args.len() >= 2 {
            let m = args
                .first()
                .and_then(|v| self.arena.borrow().get_mod(v))
                .unwrap_or_else(|| Modifier::empty().fill_max_width().height(120.0));
            (m, args.get(1))
        } else {
            (
                Modifier::empty().fill_max_width().height(120.0),
                args.first(),
            )
        };
        let handle_id = match handle_arg.and_then(|v| v.as_i64().ok()) {
            Some(v) if v > 0 => v as u64,
            _ => {
                return Err(String::from(
                    "ShaderRect(modifier?, handle_id) requires a positive integer shader handle",
                ));
            }
        };
        match &mut self.backend {
            HostBackend::Headless(h) => {
                h.node_count += 1;
                h.shader_handles.push(handle_id);
                let mut label = String::with_capacity(32);
                write_prefixed_u64_into(&mut label, "ShaderRect#", handle_id);
                h.push_semantic(SemanticRole::Canvas, label, 160.0, 120.0, false, None);
            }
            HostBackend::Live(live) => {
                let owner_surface = live.meta.owner_surface.unwrap_or(0);
                #[cfg(feature = "wgpu-custom")]
                {
                    match crate::wgpu_custom::render_session_shader_for_surface(
                        owner_surface,
                        handle_id,
                        64,
                        64,
                    ) {
                        Ok(rendered) => {
                            if let Ok(img) = cranpose_ui::ImageBitmap::from_rgba8(
                                rendered.width,
                                rendered.height,
                                rendered.rgba,
                            ) {
                                let nk = self.arena.borrow_mut().next_node_key();
                                cranpose::key(nk, move || {
                                    let img_draw = img.clone();
                                    Box(
                                        modifier.clone().draw_behind(move |scope| {
                                            scope.draw_image(img_draw.clone());
                                        }),
                                        BoxSpec::default(),
                                        || {},
                                    );
                                });
                            }
                        }
                        Err(err) => {
                            self.arena.borrow_mut().record_error(err);
                        }
                    }
                }
                #[cfg(not(feature = "wgpu-custom"))]
                {
                    let _ = (owner_surface, modifier);
                    self.arena
                        .borrow_mut()
                        .record_error(String::from("ShaderRect requires the wgpu-custom feature"));
                }
            }
        }
        Ok(Val::Null)
    }
}
