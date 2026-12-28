use alloc::string::String;
use alloc::vec::Vec;

use cranpose::prelude::*;

use cranos_runtime::cranscript::Val;
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    write_compose_missing_arg_into, write_compose_missing_brush_arg_into,
    write_compose_unknown_ns_method_into,
};

use super::super::store::{
    ScriptDrawOp, color_rgba, hsv_to_color, parse_hex_color, rect_xywh, val_display_str,
};
use super::backend::{ComposeHost, EvalPhase};

impl ComposeHost<'_> {
    pub(super) fn eval_color_method(&self, name: &str, args: Vec<Val>) -> Result<Val, String> {
        let c = match name {
            "rgb" => color_rgba(
                args.first()
                    .ok_or("Color.rgb(r,g,b)")?
                    .as_i64()?
                    .clamp(0, 255) as u8,
                args.get(1)
                    .ok_or("Color.rgb(r,g,b)")?
                    .as_i64()?
                    .clamp(0, 255) as u8,
                args.get(2)
                    .ok_or("Color.rgb(r,g,b)")?
                    .as_i64()?
                    .clamp(0, 255) as u8,
                1.0,
            ),
            "rgba" => color_rgba(
                args.first()
                    .ok_or("Color.rgba(r,g,b,a)")?
                    .as_i64()?
                    .clamp(0, 255) as u8,
                args.get(1)
                    .ok_or("Color.rgba(r,g,b,a)")?
                    .as_i64()?
                    .clamp(0, 255) as u8,
                args.get(2)
                    .ok_or("Color.rgba(r,g,b,a)")?
                    .as_i64()?
                    .clamp(0, 255) as u8,
                args.get(3).ok_or("Color.rgba(r,g,b,a)")?.as_f32()?,
            ),
            "hex" => {
                let first = args.first().ok_or("Color.hex(str)")?;
                if let Val::Str(s) = first {
                    parse_hex_color(s)?
                } else {
                    let mut buf = self.arena.borrow_mut().take_dep_scratch();
                    let res = parse_hex_color(val_display_str(first, &mut buf));
                    self.arena.borrow_mut().restore_dep_scratch(buf);
                    res?
                }
            }
            "hsv" => hsv_to_color(
                args.first().ok_or("Color.hsv(h,s,v)")?.as_f32()?,
                args.get(1).ok_or("Color.hsv(h,s,v)")?.as_f32()?,
                args.get(2).ok_or("Color.hsv(h,s,v)")?.as_f32()?,
                args.get(3).and_then(|v| v.as_f32().ok()).unwrap_or(1.0),
            ),
            "alpha" => {
                let base = self
                    .arena
                    .borrow()
                    .get_color(args.first().ok_or("Color.alpha(c,a)")?)
                    .ok_or("first arg must be Color")?;
                base.with_alpha(
                    args.get(1)
                        .ok_or("Color.alpha(c,a)")?
                        .as_f32()?
                        .clamp(0.0, 1.0),
                )
            }
            "lerp" => {
                let arena = self.arena.borrow();
                let c1 = arena
                    .get_color(args.first().ok_or("Color.lerp(a,b,t)")?)
                    .ok_or("expected Color")?;
                let c2 = arena
                    .get_color(args.get(1).ok_or("Color.lerp(a,b,t)")?)
                    .ok_or("expected Color")?;
                let t = args
                    .get(2)
                    .ok_or("Color.lerp(a,b,t)")?
                    .as_f32()?
                    .clamp(0.0, 1.0);
                Color::rgba(
                    c1.r() + (c2.r() - c1.r()) * t,
                    c1.g() + (c2.g() - c1.g()) * t,
                    c1.b() + (c2.b() - c1.b()) * t,
                    c1.a() + (c2.a() - c1.a()) * t,
                )
            }
            _ => {
                let mut err = String::with_capacity(20 + name.len());
                write_compose_unknown_ns_method_into(&mut err, "Color", name);
                return Err(err);
            }
        };
        Ok(self.arena.borrow_mut().push_color(c))
    }

    pub(super) fn eval_brush_method(&self, name: &str, args: Vec<Val>) -> Result<Val, String> {
        let brush = match name {
            "solid" => {
                let c = self
                    .arena
                    .borrow()
                    .get_color(args.first().ok_or("Brush.solid(color)")?)
                    .ok_or("expected Color")?;
                Brush::solid(c)
            }
            "linear" => Brush::linear_gradient(
                self.arena
                    .borrow()
                    .get_color_list(args.first().ok_or("Brush.linear(colors)")?)?,
            ),
            "linear_range" => {
                let colors = self.arena.borrow().get_color_list(
                    args.first()
                        .ok_or("Brush.linear_range(colors,x0,y0,x1,y1)")?,
                )?;
                let x0 = args.get(1).ok_or("missing x0")?.as_f32()?;
                let y0 = args.get(2).ok_or("missing y0")?.as_f32()?;
                let x1 = args.get(3).ok_or("missing x1")?.as_f32()?;
                let y1 = args.get(4).ok_or("missing y1")?.as_f32()?;
                Brush::linear_gradient_range(colors, Point::new(x0, y0), Point::new(x1, y1))
            }
            "vertical" => Brush::vertical_gradient_default(
                self.arena
                    .borrow()
                    .get_color_list(args.first().ok_or("Brush.vertical(colors)")?)?,
            ),
            "horizontal" => Brush::horizontal_gradient_default(
                self.arena
                    .borrow()
                    .get_color_list(args.first().ok_or("Brush.horizontal(colors)")?)?,
            ),
            "radial" => {
                let colors = self
                    .arena
                    .borrow()
                    .get_color_list(args.first().ok_or("Brush.radial(colors,cx,cy,r)")?)?;
                let cx = args.get(1).and_then(|v| v.as_f32().ok()).unwrap_or(0.0);
                let cy = args.get(2).and_then(|v| v.as_f32().ok()).unwrap_or(0.0);
                let r = args.get(3).and_then(|v| v.as_f32().ok()).unwrap_or(100.0);
                Brush::radial_gradient(colors, Point::new(cx, cy), r)
            }
            "sweep" => {
                let colors = self
                    .arena
                    .borrow()
                    .get_color_list(args.first().ok_or("Brush.sweep(colors,cx,cy)")?)?;
                let cx = args.get(1).and_then(|v| v.as_f32().ok()).unwrap_or(0.0);
                let cy = args.get(2).and_then(|v| v.as_f32().ok()).unwrap_or(0.0);
                Brush::sweep_gradient(colors, Point::new(cx, cy))
            }
            _ => {
                let mut err = String::with_capacity(20 + name.len());
                write_compose_unknown_ns_method_into(&mut err, "Brush", name);
                return Err(err);
            }
        };
        Ok(self.arena.borrow_mut().push_brush(brush))
    }

    pub(super) fn eval_draw_method(&self, name: &str, args: Vec<Val>) -> Result<Val, String> {
        if self.phase != EvalPhase::Draw {
            return Err(String::from(
                "Canvas draw handle is only valid inside Canvas/draw_behind",
            ));
        }
        let req_f = |i: usize| {
            args.get(i)
                .ok_or_else(|| {
                    let mut err = String::with_capacity(28 + name.len());
                    write_compose_missing_arg_into(&mut err, "canvas", name, i);
                    err
                })?
                .as_f32()
        };
        let req_b = |i: usize| -> Result<Brush, String> {
            let v = args.get(i).ok_or_else(|| {
                let mut err = String::with_capacity(32 + name.len());
                write_compose_missing_brush_arg_into(&mut err, name);
                err
            })?;
            self.arena
                .borrow()
                .get_brush(v)
                .ok_or_else(|| String::from("expected Color or Brush"))
        };
        match name {
            "width" => return Ok(Val::Float(self.arena.borrow().draw_size.width as f64)),
            "height" => return Ok(Val::Float(self.arena.borrow().draw_size.height as f64)),
            "draw_content" => self.arena.borrow_mut().draw_ops.push(ScriptDrawOp::Content),
            "rect" => {
                let op = ScriptDrawOp::Rect(
                    rect_xywh(req_f(0)?, req_f(1)?, req_f(2)?, req_f(3)?),
                    req_b(4)?,
                );
                self.arena.borrow_mut().draw_ops.push(op);
            }
            "round_rect" => {
                let op = ScriptDrawOp::RoundRect(
                    rect_xywh(req_f(0)?, req_f(1)?, req_f(2)?, req_f(3)?),
                    req_f(4)?,
                    req_b(5)?,
                );
                self.arena.borrow_mut().draw_ops.push(op);
            }
            "stroke_rect" => {
                let op = ScriptDrawOp::StrokeRect(
                    rect_xywh(req_f(0)?, req_f(1)?, req_f(2)?, req_f(3)?),
                    req_f(4)?,
                    req_b(5)?,
                );
                self.arena.borrow_mut().draw_ops.push(op);
            }
            "stroke_round_rect" => {
                let op = ScriptDrawOp::StrokeRoundRect(
                    rect_xywh(req_f(0)?, req_f(1)?, req_f(2)?, req_f(3)?),
                    req_f(4)?,
                    req_f(5)?,
                    req_b(6)?,
                );
                self.arena.borrow_mut().draw_ops.push(op);
            }
            "circle" => {
                let op =
                    ScriptDrawOp::Circle(Point::new(req_f(0)?, req_f(1)?), req_f(2)?, req_b(3)?);
                self.arena.borrow_mut().draw_ops.push(op);
            }
            "stroke_circle" => {
                let op = ScriptDrawOp::StrokeCircle(
                    Point::new(req_f(0)?, req_f(1)?),
                    req_f(2)?,
                    req_f(3)?,
                    req_b(4)?,
                );
                self.arena.borrow_mut().draw_ops.push(op);
            }
            "line" => {
                let op = ScriptDrawOp::Line(
                    Point::new(req_f(0)?, req_f(1)?),
                    Point::new(req_f(2)?, req_f(3)?),
                    req_f(4)?,
                    req_b(5)?,
                );
                self.arena.borrow_mut().draw_ops.push(op);
            }
            _ => {
                let mut err = String::with_capacity(24 + name.len());
                write_compose_unknown_ns_method_into(&mut err, "canvas", name);
                return Err(err);
            }
        }
        Ok(Val::Null)
    }
}
