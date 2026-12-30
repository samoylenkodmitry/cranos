use alloc::string::String;

use cranos_runtime::cranscript::Val;
use cranpose::{CornerRadii, GraphicsLayer, prelude::*};

use super::super::backend::{ComposeHost, HostBackend};
use super::dispatch::{ModifierMatch, opt_f32, req_f32};

impl ComposeHost<'_> {
    pub(super) fn apply_paint_modifier(
        &mut self,
        base: Modifier,
        name: &str,
        args: &[Val],
    ) -> Result<ModifierMatch, String> {
        let next = match name {
            "background" => {
                let v = args.first().ok_or("Modifier.background(color_or_brush)")?;
                let color = self.arena.borrow().get_color(v);
                if let Some(c) = color {
                    base.background(c)
                } else if let Some(b) = self.arena.borrow().get_brush(v) {
                    base.draw_behind(move |scope| scope.draw_rect(b.clone()))
                } else {
                    return Err(String::from("background expects Color or Brush"));
                }
            }
            "background_brush" => {
                let v = args
                    .first()
                    .ok_or("Modifier.background_brush(brush, radius?)")?;
                let b = self
                    .arena
                    .borrow()
                    .get_brush(v)
                    .ok_or("expected Brush or Color")?;
                let rad = opt_f32(args, 1, 0.0);
                base.draw_behind(move |scope| {
                    if rad > 0.0 {
                        scope.draw_round_rect(b.clone(), CornerRadii::uniform(rad));
                    } else {
                        scope.draw_rect(b.clone());
                    }
                })
            }
            "rounded_corners" => base.rounded_corners(req_f32(args, name, 0)?),
            "rounded_corner_shape" => base.rounded_corner_shape(RoundedCornerShape::new(
                req_f32(args, name, 0)?,
                req_f32(args, name, 1)?,
                req_f32(args, name, 2)?,
                req_f32(args, name, 3)?,
            )),
            "border" => {
                let w = req_f32(args, name, 0)?;
                let v = args
                    .get(1)
                    .ok_or("Modifier.border(width, color_or_brush, radius?)")?;
                let b = self
                    .arena
                    .borrow()
                    .get_brush(v)
                    .ok_or("border expects Color or Brush")?;
                let rad = opt_f32(args, 2, 0.0);
                base.border(w, b, RoundedCornerShape::uniform(rad))
            }
            "clip_to_bounds" => base.clip_to_bounds(),
            "z_index" => base.z_index(req_f32(args, name, 0)?),
            "shadow" => base.shadow(req_f32(args, name, 0)?),
            "alpha" => base.graphics_layer_value(GraphicsLayer {
                alpha: req_f32(args, name, 0)?.clamp(0.0, 1.0),
                ..GraphicsLayer::default()
            }),
            "scale" => base.scale(req_f32(args, name, 0)?),
            "scale_xy" => base.scale_xy(req_f32(args, name, 0)?, req_f32(args, name, 1)?),
            "rotate" => base.rotate(req_f32(args, name, 0)?),
            "graphics_layer" => base.graphics_layer_value(GraphicsLayer {
                scale_x: opt_f32(args, 0, 1.0),
                scale_y: opt_f32(args, 1, 1.0),
                rotation_z: opt_f32(args, 2, 0.0),
                translation_x: opt_f32(args, 3, 0.0),
                translation_y: opt_f32(args, 4, 0.0),
                alpha: opt_f32(args, 5, 1.0).clamp(0.0, 1.0),
                shadow_elevation: opt_f32(args, 6, 0.0),
                ..GraphicsLayer::default()
            }),
            "draw_behind" => {
                let cl = args
                    .first()
                    .and_then(Val::as_closure)
                    .ok_or("draw_behind expects |c| closure")?;
                if let HostBackend::Headless(h) = &mut self.backend {
                    h.draws.push((Size::new(320.0, 140.0), cl));
                    base
                } else {
                    let cb = self.make_draw_callback(cl);
                    base.draw_behind(move |scope| cb(scope))
                }
            }
            "draw_with_content" => {
                let cl = args
                    .first()
                    .and_then(Val::as_closure)
                    .ok_or("draw_with_content expects |c| closure")?;
                if let HostBackend::Headless(h) = &mut self.backend {
                    h.draws.push((Size::new(320.0, 140.0), cl));
                    base
                } else {
                    let cb = self.make_draw_callback(cl);
                    base.draw_with_content(move |scope| cb(scope))
                }
            }
            _ => return Ok(ModifierMatch::Unmatched(base)),
        };
        Ok(ModifierMatch::Applied(next))
    }
}
