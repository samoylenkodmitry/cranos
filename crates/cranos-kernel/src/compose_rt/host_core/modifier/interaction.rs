use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::cranscript::Val;
use cranpose::prelude::*;

use super::super::super::store::{IDX_MASK, TAG_MASK, TAG_SCROLL};
use super::super::backend::{ComposeHost, HeadlessControlKind, HostBackend};
use super::dispatch::ModifierMatch;

impl ComposeHost<'_> {
    pub(super) fn apply_interaction_modifier(
        &mut self,
        base: Modifier,
        name: &str,
        args: &[Val],
    ) -> Result<ModifierMatch, String> {
        let next = match name {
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
            "vertical_scroll" => self.apply_scroll_modifier(base, args, true)?,
            "horizontal_scroll" => self.apply_scroll_modifier(base, args, false)?,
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
                let cl = args
                    .first()
                    .and_then(Val::as_closure)
                    .ok_or("on_scroll expects |dx, dy| closure")?;
                if self.is_headless() {
                    base
                } else {
                    let cb = self.make_event_callback(cl);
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
            _ => return Ok(ModifierMatch::Unmatched(base)),
        };
        Ok(ModifierMatch::Applied(next))
    }

    fn apply_scroll_modifier(
        &self,
        base: Modifier,
        args: &[Val],
        vertical: bool,
    ) -> Result<Modifier, String> {
        let missing_err = if vertical {
            "vertical_scroll expects ScrollState"
        } else {
            "horizontal_scroll expects ScrollState"
        };
        let id = args.first().and_then(Val::as_opaque).ok_or(missing_err)?;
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
                Ok(if vertical {
                    base.vertical_scroll(st, false)
                } else {
                    base.horizontal_scroll(st, false)
                })
            }
            HostBackend::Headless(h) => {
                if idx >= h.scroll_keys.len() {
                    return Err(String::from("invalid ScrollState"));
                }
                Ok(base)
            }
        }
    }
}
