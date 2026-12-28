use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranpose::{BasicTextField, CornerRadii, prelude::*};

use cranos_runtime::cranscript::{ScriptClosure, Val};
use cranos_runtime::generated_app::SemanticRole;
use cranos_runtime::ui_frame_hotpath::write_prefixed_u64_into;
use cranos_shell::theme::{self, palette, size, text};

use super::super::host_core::{ComposeHost, HeadlessControlKind, HostBackend, take_arg_display};
use super::super::store::{IDX_MASK, TAG_MASK, TAG_TEXT_STATE, rect_xywh};
use super::super::ui::ink_on;

impl ComposeHost<'_> {
    pub(super) fn builtin_text(&mut self, args: &mut [Val]) -> Result<Val, String> {
        self.require_compose("Text")?;
        let Some(text) = take_arg_display(args, 0) else {
            return Err(String::from("Text(str, ...)"));
        };
        let (modifier, style) = {
            let a = self.arena.borrow();
            let mut m = Modifier::empty();
            let mut st: Option<TextStyle> = None;
            let mut col = palette().label;
            let mut sz = 14.0f32;
            for v in args.iter().skip(1) {
                if let Some(mv) = a.get_mod(v) {
                    m = mv;
                } else if let Some(sv) = a.get_style(v) {
                    st = Some(sv);
                } else if let Some(cv) = a.get_color(v) {
                    col = cv;
                } else if let Ok(fv) = v.as_f32() {
                    sz = fv;
                }
            }
            (m, st.unwrap_or_else(|| theme::text(col, sz)))
        };
        if let HostBackend::Headless(h) = &mut self.backend {
            h.node_count += 1;
            let est_w = ((text.len().max(1) as f32) * 8.0).clamp(24.0, 480.0);
            h.push_semantic(
                SemanticRole::Text,
                text.clone(),
                est_w,
                20.0,
                false,
                Some(text.clone()),
            );
            h.texts.push(text);
        } else {
            let nk = self.arena.borrow_mut().next_node_key();
            cranpose::key(nk, move || {
                Text(text.clone(), modifier.clone(), style.clone());
            });
        }
        Ok(Val::Null)
    }

    pub(super) fn builtin_button(&mut self, args: &mut [Val]) -> Result<Val, String> {
        self.require_compose("Button")?;
        let mut on_click_cl: Option<ScriptClosure> = None;
        let mut content_cl: Option<ScriptClosure> = None;
        let mut label: Option<String> = None;
        let mut custom_mod: Option<Modifier> = None;
        let mut bg = palette().accent;
        let mut radius = 8.0f32;
        {
            let a = self.arena.borrow();
            for v in args.iter_mut() {
                if let Some(c) = v.as_closure() {
                    if on_click_cl.is_none() {
                        on_click_cl = Some(c);
                    } else if content_cl.is_none() {
                        content_cl = Some(c);
                    }
                } else if let Some(m) = a.get_mod(v) {
                    custom_mod = Some(m);
                } else if let Some(c) = a.get_color(v) {
                    bg = c;
                } else if let Val::Str(s) = v {
                    label = Some(core::mem::take(s));
                } else if let Ok(r) = v.as_f32() {
                    radius = r;
                }
            }
        }
        if let HostBackend::Headless(h) = &mut self.backend {
            h.node_count += 1;
            let ctrl_label = label.clone().unwrap_or_else(|| {
                let mut out = String::with_capacity(16);
                write_prefixed_u64_into(&mut out, "button#", (h.controls.len() + 1) as u64);
                out
            });
            if let Some(s) = &label {
                h.texts.push(s.clone());
            }
            if let Some(cl) = on_click_cl {
                let est_w = ((ctrl_label.len().max(2) as f32) * 9.0 + 24.0).clamp(56.0, 280.0);
                h.push_control(
                    ctrl_label,
                    HeadlessControlKind::Button(cl),
                    SemanticRole::Button,
                    est_w,
                    32.0,
                    label.clone(),
                );
            }
            if let Some(ref cl) = content_cl {
                self.run_headless_closure(cl, Vec::new()).map(|_| Val::Null)
            } else {
                Ok(Val::Null)
            }
        } else {
            let on_click = on_click_cl.map(|c| self.make_event_callback(c));
            let modifier = custom_mod.unwrap_or_else(|| {
                Modifier::empty()
                    .background(bg)
                    .rounded_corners(radius)
                    .padding_symmetric(14.0, 8.0)
            });
            let ink = ink_on(bg);
            let nk = self.arena.borrow_mut().next_node_key();
            let host = self.live_child();
            cranpose::key(nk, move || {
                let cb = on_click.clone();
                let c_cl = content_cl.clone();
                let lbl = label.clone();
                let h = host.live_child();
                Button(
                    modifier.clone(),
                    ButtonSpec::default(),
                    move || {
                        if let Some(ref f) = cb {
                            f(Vec::new());
                        }
                    },
                    move || {
                        if let Some(ref cl) = c_cl {
                            h.invoke_content_closure(cl.clone());
                        } else if let Some(ref s) = lbl {
                            Text(s.clone(), Modifier::empty(), text(ink, size::BODY));
                        }
                    },
                );
            });
            Ok(Val::Null)
        }
    }

    pub(super) fn builtin_text_field(&mut self, args: &[Val]) -> Result<Val, String> {
        self.require_compose("TextField")?;
        let id = args
            .first()
            .and_then(Val::as_opaque)
            .ok_or("TextField expects TextFieldState");
        let id = match id {
            Ok(v) if (v & TAG_MASK) == TAG_TEXT_STATE => v,
            _ => return Err(String::from("TextField expects remember_text_state(...)")),
        };
        let idx = (id & IDX_MASK) as usize;
        let modifier = args
            .get(1)
            .and_then(|v| self.arena.borrow().get_mod(v))
            .unwrap_or_else(|| {
                Modifier::empty()
                    .fill_max_width()
                    .background(palette().field)
                    .rounded_corners(8.0)
                    .border(1.0, palette().separator, RoundedCornerShape::uniform(8.0))
                    .padding_symmetric(10.0, 8.0)
            });
        let style = args
            .get(2)
            .and_then(|v| self.arena.borrow().get_style(v))
            .unwrap_or_else(|| theme::text(palette().label, size::BODY));
        match &mut self.backend {
            HostBackend::Headless(h) => {
                if idx >= h.text_keys.len() {
                    return Err(String::from("invalid TextFieldState"));
                }
                h.node_count += 1;
                let lbl = h.text_keys[idx].clone();
                let cur = h.snap.text(&lbl).map(String::from);
                h.push_control(
                    lbl,
                    HeadlessControlKind::TextField(idx),
                    SemanticRole::TextField,
                    200.0,
                    32.0,
                    cur,
                );
                Ok(Val::Null)
            }
            HostBackend::Live(live) => {
                let Some(ts) = live.store.borrow().text_states.get(idx).copied() else {
                    return Err(String::from("invalid TextFieldState"));
                };
                let nk = self.arena.borrow_mut().next_node_key();
                cranpose::key(nk, move || {
                    BasicTextField(ts, modifier.clone(), style.clone());
                });
                Ok(Val::Null)
            }
        }
    }

    pub(super) fn builtin_progress_bar(&mut self, args: &[Val]) -> Result<Val, String> {
        self.require_compose("ProgressBar")?;
        let progress = args
            .first()
            .and_then(|v| v.as_f32().ok())
            .unwrap_or(0.0)
            .clamp(0.0, 1.0);
        let (modifier, accent, track, height) = {
            let a = self.arena.borrow();
            let mut m = Modifier::empty().fill_max_width();
            let mut first_col = None;
            let mut second_col = None;
            let mut h = 10.0f32;
            for v in args.iter().skip(1) {
                if let Some(mv) = a.get_mod(v) {
                    m = mv;
                } else if let Some(c) = a.get_color(v) {
                    if first_col.is_none() {
                        first_col = Some(c);
                    } else if second_col.is_none() {
                        second_col = Some(c);
                    }
                } else if let Ok(fv) = v.as_f32() {
                    h = fv.clamp(2.0, 48.0);
                }
            }
            (
                m,
                first_col.unwrap_or(palette().accent),
                second_col.unwrap_or(palette().control),
                h,
            )
        };
        if let HostBackend::Headless(h) = &mut self.backend {
            h.node_count += 1;
        } else {
            let rad = height * 0.5;
            let nk = self.arena.borrow_mut().next_node_key();
            cranpose::key(nk, move || {
                Box(
                    modifier.clone().height(height).draw_behind(move |scope| {
                        let sz = scope.size();
                        scope.draw_round_rect_at(
                            rect_xywh(0.0, 0.0, sz.width, sz.height),
                            Brush::solid(track),
                            CornerRadii::uniform(rad),
                        );
                        let fw = (sz.width * progress).max(if progress > 0.0 { rad } else { 0.0 });
                        if fw > 0.0 {
                            scope.draw_round_rect_at(
                                rect_xywh(0.0, 0.0, fw, sz.height),
                                Brush::horizontal_gradient_default(vec![
                                    accent.with_alpha(0.8),
                                    accent,
                                ]),
                                CornerRadii::uniform(rad),
                            );
                        }
                    }),
                    BoxSpec::default(),
                    || {},
                );
            });
        }
        Ok(Val::Null)
    }
}
