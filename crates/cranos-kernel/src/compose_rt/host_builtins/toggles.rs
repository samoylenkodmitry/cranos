use alloc::string::String;
use alloc::vec;

use cranpose::{CornerRadii, Stroke, prelude::*};

use cranos_runtime::cranscript::Val;
use cranos_runtime::generated_app::SemanticRole;
use cranos_runtime::ui_frame_hotpath::write_prefixed_u64_into;
use cranos_shell::theme::{palette, size, text};

use super::super::host_core::{ComposeHost, HeadlessControlKind, HostBackend};
use super::super::store::rect_xywh;
use super::super::ui::ink_on;

impl ComposeHost<'_> {
    pub(super) fn builtin_slider(&mut self, args: &[Val]) -> Result<Val, String> {
        self.require_compose("Slider")?;
        let val = args.first().and_then(|v| v.as_f32().ok()).unwrap_or(0.5);
        let on_change_cl = args.iter().find_map(Val::as_closure);
        let mut nums = [0.0f32; 3];
        let mut num_len = 0usize;
        let (mut accent, track) = (palette().accent, palette().control);
        let mut custom_mod: Option<Modifier> = None;
        {
            let a = self.arena.borrow();
            for v in args.iter().skip(1) {
                if let Some(m) = a.get_mod(v) {
                    custom_mod = Some(m);
                } else if let Some(c) = a.get_color(v) {
                    accent = c;
                } else if let Ok(n) = v.as_f32()
                    && num_len < 3
                {
                    nums[num_len] = n;
                    num_len += 1;
                }
            }
        }
        let min_v = if num_len > 0 { nums[0] } else { 0.0 };
        let max_v = if num_len > 1 { nums[1] } else { 1.0 };
        let width = (if num_len > 2 { nums[2] } else { 240.0 }).max(40.0);
        if let HostBackend::Headless(h) = &mut self.backend {
            h.node_count += 1;
            if let Some(cl) = on_change_cl {
                let mut lbl = String::with_capacity(16);
                write_prefixed_u64_into(&mut lbl, "slider#", (h.controls.len() + 1) as u64);
                let mid = ((min_v + max_v) * 0.5) as f64;
                h.push_control(
                    lbl,
                    HeadlessControlKind::Slider { cl, value: mid },
                    SemanticRole::Slider,
                    width,
                    28.0,
                    None,
                );
            }
        } else {
            let on_change = on_change_cl.map(|c| self.make_event_callback(c));
            let span = (max_v - min_v).abs().max(1e-5);
            let frac = ((val - min_v) / span).clamp(0.0, 1.0);
            let base_mod = custom_mod.unwrap_or_else(|| Modifier::empty().width(width));
            let nk = self.arena.borrow_mut().next_node_key();
            cranpose::key(nk, move || {
                let cb = on_change.clone();
                Box(
                    base_mod
                        .clone()
                        .height(24.0)
                        .clickable(move |pt| {
                            let t = (pt.x / width).clamp(0.0, 1.0);
                            let next_val = min_v + t * (max_v - min_v);
                            if let Some(ref f) = cb {
                                f(vec![Val::Float(next_val as f64)]);
                            }
                        })
                        .draw_behind(move |scope| {
                            let sz = scope.size();
                            let cy = sz.height * 0.5;
                            let track_h = 6.0;
                            scope.draw_round_rect_at(
                                rect_xywh(0.0, cy - track_h * 0.5, sz.width, track_h),
                                Brush::solid(track),
                                CornerRadii::uniform(3.0),
                            );
                            let tx = (sz.width * frac).clamp(8.0, (sz.width - 8.0).max(8.0));
                            scope.draw_round_rect_at(
                                rect_xywh(0.0, cy - track_h * 0.5, tx, track_h),
                                Brush::horizontal_gradient_default(vec![
                                    accent.with_alpha(0.75),
                                    accent,
                                ]),
                                CornerRadii::uniform(3.0),
                            );
                            scope.draw_circle(
                                Brush::solid(Color::from_rgb_u8(248, 250, 252)),
                                Point::new(tx, cy),
                                8.5,
                            );
                            scope.draw_circle_stroked(
                                Brush::solid(accent),
                                Point::new(tx, cy),
                                8.5,
                                Stroke::new(2.0),
                            );
                        }),
                    BoxSpec::default(),
                    || {},
                );
            });
        }
        Ok(Val::Null)
    }

    pub(super) fn builtin_switch(&mut self, args: &[Val]) -> Result<Val, String> {
        self.require_compose("Switch")?;
        let checked = args.first().is_some_and(Val::is_truthy);
        let on_change_cl = args.iter().find_map(Val::as_closure);
        if let HostBackend::Headless(h) = &mut self.backend {
            h.node_count += 1;
            if let Some(cl) = on_change_cl {
                let mut lbl = String::with_capacity(16);
                write_prefixed_u64_into(&mut lbl, "switch#", (h.controls.len() + 1) as u64);
                h.push_control(
                    lbl,
                    HeadlessControlKind::Toggle { cl, next: !checked },
                    SemanticRole::Switch,
                    48.0,
                    28.0,
                    Some(String::from(if checked { "on" } else { "off" })),
                );
            }
        } else {
            let on_change = on_change_cl.map(|c| self.make_event_callback(c));
            let accent = args
                .iter()
                .find_map(|v| self.arena.borrow().get_color(v))
                .unwrap_or(palette().green);
            let extra_mod = args
                .iter()
                .find_map(|v| self.arena.borrow().get_mod(v))
                .unwrap_or_else(Modifier::empty);
            let nk = self.arena.borrow_mut().next_node_key();
            cranpose::key(nk, move || {
                let cb = on_change.clone();
                let bg = if checked {
                    accent
                } else {
                    palette().control_pressed
                };
                let knob_x = if checked { 32.0 } else { 12.0 };
                Box(
                    extra_mod
                        .clone()
                        .size_points(44.0, 24.0)
                        .clickable(move |_| {
                            if let Some(ref f) = cb {
                                f(vec![Val::Bool(!checked)]);
                            }
                        })
                        .draw_behind(move |scope| {
                            scope.draw_round_rect_at(
                                rect_xywh(0.0, 0.0, 44.0, 24.0),
                                Brush::solid(bg),
                                CornerRadii::uniform(12.0),
                            );
                            scope.draw_circle(
                                Brush::solid(Color::from_rgb_u8(248, 250, 252)),
                                Point::new(knob_x, 12.0),
                                9.0,
                            );
                        }),
                    BoxSpec::default(),
                    || {},
                );
            });
        }
        Ok(Val::Null)
    }

    pub(super) fn builtin_checkbox(&mut self, args: &mut [Val]) -> Result<Val, String> {
        self.require_compose("Checkbox")?;
        let checked = args.first().is_some_and(Val::is_truthy);
        let on_change_cl = args.iter().find_map(Val::as_closure);
        let label = args.iter_mut().find_map(|v| match v {
            Val::Str(s) => Some(core::mem::take(s)),
            _ => None,
        });
        if let HostBackend::Headless(h) = &mut self.backend {
            h.node_count += 1;
            if let Some(s) = &label {
                h.texts.push(s.clone());
            }
            if let Some(cl) = on_change_cl {
                let lbl = label.clone().unwrap_or_else(|| {
                    let mut out = String::with_capacity(20);
                    write_prefixed_u64_into(&mut out, "checkbox#", (h.controls.len() + 1) as u64);
                    out
                });
                h.push_control(
                    lbl,
                    HeadlessControlKind::Toggle { cl, next: !checked },
                    SemanticRole::Checkbox,
                    120.0,
                    24.0,
                    Some(String::from(if checked { "checked" } else { "unchecked" })),
                );
            }
        } else {
            let on_change = on_change_cl.map(|c| self.make_event_callback(c));
            let accent = args
                .iter()
                .find_map(|v| self.arena.borrow().get_color(v))
                .unwrap_or(palette().accent);
            let (field, edge) = (palette().field, palette().label_tertiary);
            let extra_mod = args
                .iter()
                .find_map(|v| self.arena.borrow().get_mod(v))
                .unwrap_or_else(Modifier::empty);
            let nk = self.arena.borrow_mut().next_node_key();
            cranpose::key(nk, move || {
                let cb = on_change.clone();
                let lbl = label.clone();
                Row(
                    extra_mod.clone().clickable(move |_| {
                        if let Some(ref f) = cb {
                            f(vec![Val::Bool(!checked)]);
                        }
                    }),
                    RowSpec {
                        horizontal_arrangement: LinearArrangement::SpacedBy(8.0),
                        vertical_alignment: VerticalAlignment::CenterVertically,
                    },
                    move || {
                        Box(
                            Modifier::empty()
                                .size_points(20.0, 20.0)
                                .draw_behind(move |scope| {
                                    let r = rect_xywh(0.0, 0.0, 20.0, 20.0);
                                    if checked {
                                        scope.draw_round_rect_at(
                                            r,
                                            Brush::solid(accent),
                                            CornerRadii::uniform(5.0),
                                        );
                                        let w = Brush::solid(ink_on(accent));
                                        scope.draw_line(
                                            w.clone(),
                                            Point::new(4.5, 10.5),
                                            Point::new(8.5, 14.5),
                                            Stroke::new(2.2),
                                        );
                                        scope.draw_line(
                                            w,
                                            Point::new(8.5, 14.5),
                                            Point::new(15.5, 5.5),
                                            Stroke::new(2.2),
                                        );
                                    } else {
                                        scope.draw_round_rect_at(
                                            r,
                                            Brush::solid(field),
                                            CornerRadii::uniform(5.0),
                                        );
                                        scope.draw_round_rect_at_stroked(
                                            r,
                                            Brush::solid(edge),
                                            CornerRadii::uniform(5.0),
                                            Stroke::new(1.5),
                                        );
                                    }
                                }),
                            BoxSpec::default(),
                            || {},
                        );
                        if let Some(ref s) = lbl {
                            Text(
                                s.clone(),
                                Modifier::empty(),
                                text(palette().label, size::BODY),
                            );
                        }
                    },
                );
            });
        }
        Ok(Val::Null)
    }
}
