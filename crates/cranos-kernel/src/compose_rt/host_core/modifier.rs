use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranpose::{CornerRadii, GraphicsLayer, WindowModifierExt, WindowResizeDirection, prelude::*};

use cranos_runtime::compose_shell_files_hotpath::{ComposeResizeDir, parse_compose_resize_dir};
use cranos_runtime::cranscript::Val;
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    write_compose_missing_arg_into, write_compose_unknown_ns_method_into,
};

use super::super::store::{IDX_MASK, TAG_MASK, TAG_SCROLL, val_display_str};
use super::backend::{ComposeHost, HeadlessControlKind, HostBackend, take_arg_display};

impl ComposeHost<'_> {
    pub(super) fn apply_modifier(
        &mut self,
        base: Modifier,
        name: &str,
        mut args: Vec<Val>,
    ) -> Result<Val, String> {
        let f = |i: usize, def: f32| args.get(i).and_then(|v| v.as_f32().ok()).unwrap_or(def);
        let req_f = |i: usize| {
            args.get(i)
                .ok_or_else(|| {
                    let mut err = String::with_capacity(28 + name.len());
                    write_compose_missing_arg_into(&mut err, "Modifier", name, i);
                    err
                })?
                .as_f32()
        };
        let next = match name {
            "fill_max_size" => base.fill_max_size(),
            "fill_max_size_fraction" => base.fill_max_size_fraction(req_f(0)?),
            "fill_max_width" => base.fill_max_width(),
            "fill_max_width_fraction" => base.fill_max_width_fraction(req_f(0)?),
            "fill_max_height" => base.fill_max_height(),
            "fill_max_height_fraction" => base.fill_max_height_fraction(req_f(0)?),
            "size" => {
                let w = req_f(0)?;
                let h = args.get(1).and_then(|v| v.as_f32().ok()).unwrap_or(w);
                base.size_points(w, h)
            }
            "size_points" => base.size_points(req_f(0)?, req_f(1)?),
            "width" => base.width(req_f(0)?),
            "height" => base.height(req_f(0)?),
            "required_size" => {
                let w = req_f(0)?;
                let h = args.get(1).and_then(|v| v.as_f32().ok()).unwrap_or(w);
                base.required_size(Size::new(w, h))
            }
            "required_width" => base.required_width(req_f(0)?),
            "required_height" => base.required_height(req_f(0)?),
            "width_in" => base.width_in(req_f(0)?, req_f(1)?),
            "height_in" => base.height_in(req_f(0)?, req_f(1)?),
            "weight" => base.weight(req_f(0)?),
            "weight_fill" => {
                base.weight_with_fill(req_f(0)?, args.get(1).is_none_or(Val::is_truthy))
            }
            "padding" => match args.len() {
                1 => base.padding(req_f(0)?),
                2 => base.padding_symmetric(req_f(0)?, req_f(1)?),
                4 => base.padding_each(req_f(0)?, req_f(1)?, req_f(2)?, req_f(3)?),
                _ => return Err(String::from("padding takes 1, 2, or 4 numbers")),
            },
            "padding_xy" | "padding_symmetric" => base.padding_symmetric(req_f(0)?, req_f(1)?),
            "padding_horizontal" => base.padding_horizontal(req_f(0)?),
            "padding_vertical" => base.padding_vertical(req_f(0)?),
            "padding_each" => base.padding_each(req_f(0)?, req_f(1)?, req_f(2)?, req_f(3)?),
            "offset" => base.offset(req_f(0)?, req_f(1)?),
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
                let rad = f(1, 0.0);
                base.draw_behind(move |scope| {
                    if rad > 0.0 {
                        scope.draw_round_rect(b.clone(), CornerRadii::uniform(rad));
                    } else {
                        scope.draw_rect(b.clone());
                    }
                })
            }
            "rounded_corners" => base.rounded_corners(req_f(0)?),
            "rounded_corner_shape" => base.rounded_corner_shape(RoundedCornerShape::new(
                req_f(0)?,
                req_f(1)?,
                req_f(2)?,
                req_f(3)?,
            )),
            "border" => {
                let w = req_f(0)?;
                let v = args
                    .get(1)
                    .ok_or("Modifier.border(width, color_or_brush, radius?)")?;
                let b = self
                    .arena
                    .borrow()
                    .get_brush(v)
                    .ok_or("border expects Color or Brush")?;
                let rad = f(2, 0.0);
                base.border(w, b, RoundedCornerShape::uniform(rad))
            }
            "clip_to_bounds" => base.clip_to_bounds(),
            "z_index" => base.z_index(req_f(0)?),
            "shadow" => base.shadow(req_f(0)?),
            "alpha" => base.graphics_layer_value(GraphicsLayer {
                alpha: req_f(0)?.clamp(0.0, 1.0),
                ..GraphicsLayer::default()
            }),
            "scale" => base.scale(req_f(0)?),
            "scale_xy" => base.scale_xy(req_f(0)?, req_f(1)?),
            "rotate" => base.rotate(req_f(0)?),
            "graphics_layer" => base.graphics_layer_value(GraphicsLayer {
                scale_x: f(0, 1.0),
                scale_y: f(1, 1.0),
                rotation_z: f(2, 0.0),
                translation_x: f(3, 0.0),
                translation_y: f(4, 0.0),
                alpha: f(5, 1.0).clamp(0.0, 1.0),
                shadow_elevation: f(6, 0.0),
                ..GraphicsLayer::default()
            }),
            "clickable" => {
                let cl = args
                    .first()
                    .and_then(Val::as_closure)
                    .ok_or("clickable expects closure")?;
                if self.is_headless() {
                    let lbl = self.arena.borrow_mut().next_auto_key("click");
                    self.record_headless_control(lbl, HeadlessControlKind::Clickable(cl));
                    base
                } else {
                    let cb = self.make_event_callback(cl);
                    base.clickable(move |_| cb(Vec::new()))
                }
            }
            "clickable_xy" => {
                let cl = args
                    .first()
                    .and_then(Val::as_closure)
                    .ok_or("clickable_xy expects |x, y| closure")?;
                if self.is_headless() {
                    let lbl = self.arena.borrow_mut().next_auto_key("click_xy");
                    self.record_headless_control(lbl, HeadlessControlKind::Clickable(cl));
                    base
                } else {
                    let cb = self.make_event_callback(cl);
                    base.clickable(move |pt| {
                        cb(vec![Val::Float(pt.x as f64), Val::Float(pt.y as f64)])
                    })
                }
            }
            "clickable_on_press" => {
                let cl = args
                    .first()
                    .and_then(Val::as_closure)
                    .ok_or("clickable_on_press expects closure")?;
                if self.is_headless() {
                    let lbl = self.arena.borrow_mut().next_auto_key("press");
                    self.record_headless_control(lbl, HeadlessControlKind::Clickable(cl));
                    base
                } else {
                    let cb = self.make_event_callback(cl);
                    let cb_click = args
                        .get(1)
                        .and_then(Val::as_closure)
                        .map(|c| self.make_event_callback(c));
                    base.clickable_on_press(
                        move |_| cb(Vec::new()),
                        move |_| {
                            if let Some(ref f) = cb_click {
                                f(Vec::new());
                            }
                        },
                    )
                }
            }
            "vertical_scroll" => {
                let id = args
                    .first()
                    .and_then(Val::as_opaque)
                    .ok_or("vertical_scroll expects ScrollState")?;
                if (id & TAG_MASK) != TAG_SCROLL {
                    return Err(String::from("expected ScrollState"));
                }
                let idx = (id & IDX_MASK) as usize;
                match &self.backend {
                    HostBackend::Live(live) => {
                        let st = live
                            .store
                            .borrow()
                            .scrolls
                            .get(idx)
                            .cloned()
                            .ok_or("invalid ScrollState")?;
                        base.vertical_scroll(st, false)
                    }
                    HostBackend::Headless(h) => {
                        if idx >= h.scroll_keys.len() {
                            return Err(String::from("invalid ScrollState"));
                        }
                        base
                    }
                }
            }
            "horizontal_scroll" => {
                let id = args
                    .first()
                    .and_then(Val::as_opaque)
                    .ok_or("horizontal_scroll expects ScrollState")?;
                if (id & TAG_MASK) != TAG_SCROLL {
                    return Err(String::from("expected ScrollState"));
                }
                let idx = (id & IDX_MASK) as usize;
                match &self.backend {
                    HostBackend::Live(live) => {
                        let st = live
                            .store
                            .borrow()
                            .scrolls
                            .get(idx)
                            .cloned()
                            .ok_or("invalid ScrollState")?;
                        base.horizontal_scroll(st, false)
                    }
                    HostBackend::Headless(h) => {
                        if idx >= h.scroll_keys.len() {
                            return Err(String::from("invalid ScrollState"));
                        }
                        base
                    }
                }
            }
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
            "window" => {
                let w = req_f(1)?;
                let h = req_f(2)?;
                let decorated = args.get(3).is_none_or(Val::is_truthy);
                let title =
                    take_arg_display(&mut args, 0).unwrap_or_else(|| String::from("Window"));
                let cfg = if decorated {
                    WindowConfig::new(title, w, h)
                } else {
                    WindowConfig::borderless(title, w, h)
                };
                base.window(cfg)
            }
            "window_drag_area" => base.window_drag_area(|| {}, || {}),
            "window_resize_area" => {
                let parsed_dir = match args.first() {
                    Some(Val::Str(s)) => parse_compose_resize_dir(s),
                    Some(other) => {
                        let mut buf = self.arena.borrow_mut().take_dep_scratch();
                        let d = parse_compose_resize_dir(val_display_str(other, &mut buf));
                        self.arena.borrow_mut().restore_dep_scratch(buf);
                        d
                    }
                    None => parse_compose_resize_dir(""),
                };
                let dir = match parsed_dir {
                    ComposeResizeDir::North => WindowResizeDirection::North,
                    ComposeResizeDir::South => WindowResizeDirection::South,
                    ComposeResizeDir::East => WindowResizeDirection::East,
                    ComposeResizeDir::West => WindowResizeDirection::West,
                    ComposeResizeDir::NorthEast => WindowResizeDirection::NorthEast,
                    ComposeResizeDir::NorthWest => WindowResizeDirection::NorthWest,
                    ComposeResizeDir::SouthWest => WindowResizeDirection::SouthWest,
                    ComposeResizeDir::SouthEast => WindowResizeDirection::SouthEast,
                };
                base.window_resize_area(dir)
            }
            "on_hover" => {
                let cl = args
                    .first()
                    .and_then(Val::as_closure)
                    .ok_or("on_hover expects |hovered| closure")?;
                if self.is_headless() {
                    let lbl = self.arena.borrow_mut().next_auto_key("hover");
                    self.record_headless_control(
                        lbl,
                        HeadlessControlKind::Toggle { cl, next: true },
                    );
                    base
                } else {
                    let cb = self.make_event_callback(cl);
                    base.pointer_input((), move |scope| {
                        let cb = Rc::clone(&cb);
                        async move {
                            scope
                                .await_pointer_event_scope(|await_scope| async move {
                                    loop {
                                        match await_scope.await_pointer_event().await.kind {
                                            PointerEventKind::Enter => cb(vec![Val::Bool(true)]),
                                            PointerEventKind::Exit => cb(vec![Val::Bool(false)]),
                                            _ => {}
                                        }
                                    }
                                })
                                .await;
                        }
                    })
                }
            }
            "on_scroll" => {
                let _cl = args
                    .first()
                    .and_then(Val::as_closure)
                    .ok_or("on_scroll expects |dx, dy| closure")?;
                if self.is_headless() {
                    base
                } else {
                    let cb = self.make_event_callback(_cl);
                    base.pointer_input((), move |scope| {
                        let cb = Rc::clone(&cb);
                        async move {
                            scope
                                .await_pointer_event_scope(|await_scope| async move {
                                    loop {
                                        let ev = await_scope.await_pointer_event().await;
                                        if ev.kind == PointerEventKind::Scroll {
                                            cb(vec![
                                                Val::Float(ev.scroll_delta.x as f64),
                                                Val::Float(ev.scroll_delta.y as f64),
                                            ]);
                                        }
                                    }
                                })
                                .await;
                        }
                    })
                }
            }
            _ => {
                let mut err = String::with_capacity(24 + name.len());
                write_compose_unknown_ns_method_into(&mut err, "Modifier", name);
                return Err(err);
            }
        };
        Ok(self.arena.borrow_mut().push_mod(next))
    }
}
