use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranpose::prelude::*;

use cranos_runtime::compose_shell_files_hotpath::parse_compose_easing;
use cranos_runtime::cranscript::{Val, invoke_closure_hosted};
use cranos_runtime::generated_app::StateValue;

use super::super::host_core::{ComposeHost, HostBackend, take_arg_display};
use super::super::registry::HAS_ACTIVE_ANIMS;
use super::super::store::{
    AnimSpec, AnimTrack, EasingKind, IDX_MASK, TAG_ANIM, TAG_SCROLL, TAG_STATE, TAG_TEXT_STATE,
    tag_id, val_display_str, val_to_state,
};

impl ComposeHost<'_> {
    pub(super) fn builtin_spring(&mut self, args: &[Val]) -> Result<Val, String> {
        let damping_ratio = args.first().and_then(|v| v.as_f32().ok()).unwrap_or(0.75);
        let stiffness = args.get(1).and_then(|v| v.as_f32().ok()).unwrap_or(400.0);
        Ok(self.arena.borrow_mut().push_spec(AnimSpec::Spring {
            damping_ratio,
            stiffness,
        }))
    }

    pub(super) fn builtin_tween(&mut self, args: &[Val]) -> Result<Val, String> {
        let duration_ms = args.first().and_then(|v| v.as_f32().ok()).unwrap_or(300.0);
        let easing = args
            .get(1)
            .map(|v| match v {
                Val::Str(s) => parse_compose_easing(s),
                other => parse_compose_easing(&other.to_display()),
            })
            .unwrap_or(EasingKind::FastOutSlowIn);
        Ok(self.arena.borrow_mut().push_spec(AnimSpec::Tween {
            duration_s: (duration_ms / 1000.0).max(0.0),
            easing,
        }))
    }

    pub(super) fn builtin_mutable_state(&mut self, args: &mut [Val]) -> Result<Val, String> {
        let init = args
            .first_mut()
            .map(|v| core::mem::replace(v, Val::Null))
            .unwrap_or(Val::Null);
        let handle = match &mut self.backend {
            HostBackend::Live(live) => {
                let mut st = live.store.borrow_mut();
                let idx = st.states.len();
                st.states.push(init);
                tag_id(TAG_STATE, idx)
            }
            HostBackend::Headless(h) => {
                let idx = h.cells.len();
                h.cells.push((
                    String::new(),
                    val_to_state(&init).unwrap_or(StateValue::Null),
                ));
                tag_id(TAG_STATE, idx)
            }
        };
        Ok(handle)
    }

    pub(super) fn builtin_animatable(&mut self, args: &[Val]) -> Result<Val, String> {
        let init = args.first().and_then(|v| v.as_f32().ok()).unwrap_or(0.0);
        let handle = match &mut self.backend {
            HostBackend::Live(live) => {
                let mut st = live.store.borrow_mut();
                let idx = st.anims.len();
                st.anims.push(AnimTrack::new(init));
                tag_id(TAG_ANIM, idx)
            }
            HostBackend::Headless(h) => {
                let idx = h.anims.len();
                h.anims.push(AnimTrack::new(init));
                tag_id(TAG_ANIM, idx)
            }
        };
        Ok(handle)
    }

    pub(super) fn builtin_remember(&mut self, args: &[Val]) -> Result<Val, String> {
        let (k_buf, rest) = self.key_and_rest_scratch("rem", args, 1);
        if let Some(existing) = self.lookup_remember(&k_buf) {
            self.arena.borrow_mut().restore_key_scratch(k_buf);
            Ok(existing)
        } else {
            let k_owned = String::from(k_buf.as_str());
            self.arena.borrow_mut().restore_key_scratch(k_buf);
            if let Some(cl) = rest.first().and_then(Val::as_closure) {
                let res = if self.is_headless() {
                    self.run_headless_closure(&cl, Vec::new())
                } else {
                    let mut child = self.live_child();
                    invoke_closure_hosted(&cl, Vec::new(), Rc::clone(&self.budget), &mut child)
                };
                res.inspect(|val| {
                    self.store_remember(k_owned, val.clone());
                })
            } else {
                let val = rest.first().cloned().unwrap_or(Val::Null);
                self.store_remember(k_owned, val.clone());
                Ok(val)
            }
        }
    }

    pub(super) fn builtin_derived_state(&mut self, args: &[Val]) -> Result<Val, String> {
        let (k_buf, rest) = self.key_and_rest_scratch("drv", args, 1);
        self.arena.borrow_mut().restore_key_scratch(k_buf);
        if let Some(cl) = rest.first().and_then(Val::as_closure) {
            if self.is_headless() {
                self.run_headless_closure(&cl, Vec::new())
            } else {
                let mut child = self.live_child();
                invoke_closure_hosted(&cl, Vec::new(), Rc::clone(&self.budget), &mut child)
            }
        } else {
            Ok(rest.first().cloned().unwrap_or(Val::Null))
        }
    }

    pub(super) fn builtin_launched_effect(&mut self, args: &[Val]) -> Result<Val, String> {
        let mut dep_buf = self.arena.borrow_mut().take_dep_scratch();
        let (slot_k, dep_val_ref, cl_opt) = if args.len() >= 3 {
            let k = match &args[0] {
                Val::Str(s) => self.arena.borrow_mut().take_scoped_key_scratch(s),
                Val::Int(i) => self.arena.borrow_mut().take_scoped_i64_key_scratch(*i),
                other => self
                    .arena
                    .borrow_mut()
                    .take_scoped_key_scratch(&other.to_display()),
            };
            (
                k,
                val_display_str(&args[1], &mut dep_buf),
                args[2].as_closure(),
            )
        } else if args.len() == 2 {
            (
                self.arena.borrow_mut().take_auto_key_scratch("eff"),
                val_display_str(&args[0], &mut dep_buf),
                args[1].as_closure(),
            )
        } else {
            self.arena.borrow_mut().restore_dep_scratch(dep_buf);
            return Err(String::from("launched_effect(key, || { ... })"));
        };
        let changed = match &mut self.backend {
            HostBackend::Live(live) => {
                let mut st = live.store.borrow_mut();
                let found = {
                    let effects = &st.effects;
                    st.effect_index.lookup(&slot_k, |i| effects[i].0.as_str())
                };
                if let Some(pos) = found {
                    let prev = &mut st.effects[pos].1;
                    if prev.as_str() != dep_val_ref {
                        prev.clear();
                        prev.push_str(dep_val_ref);
                        true
                    } else {
                        false
                    }
                } else {
                    let idx = st.effects.len();
                    st.effects
                        .push((String::from(slot_k.as_str()), String::from(dep_val_ref)));
                    let st_ref = &mut *st;
                    let effects = &st_ref.effects;
                    st_ref
                        .effect_index
                        .insert_index(idx, |i| effects[i].0.as_str());
                    true
                }
            }
            HostBackend::Headless(h) => {
                let differs = h.snap.effect(&slot_k) != Some(dep_val_ref);
                if differs {
                    h.snap
                        .set_effect(String::from(slot_k.as_str()), String::from(dep_val_ref));
                }
                differs
            }
        };
        self.arena.borrow_mut().restore_key_scratch(slot_k);
        self.arena.borrow_mut().restore_dep_scratch(dep_buf);
        if changed && let Some(cl) = cl_opt {
            if self.is_headless() {
                self.run_headless_closure(&cl, Vec::new())
            } else {
                let mut child = self.live_child();
                invoke_closure_hosted(&cl, Vec::new(), Rc::clone(&self.budget), &mut child)
            }
        } else {
            Ok(Val::Null)
        }
    }

    pub(super) fn builtin_remember_scroll_state(&mut self, args: &[Val]) -> Result<Val, String> {
        let k_buf = match args.first() {
            Some(Val::Str(s)) => self.arena.borrow_mut().take_scoped_key_scratch(s),
            Some(v) => self
                .arena
                .borrow_mut()
                .take_scoped_key_scratch(&v.to_display()),
            None => self.arena.borrow_mut().take_auto_key_scratch("scr"),
        };
        if let Some(existing) = self.lookup_remember(&k_buf) {
            self.arena.borrow_mut().restore_key_scratch(k_buf);
            Ok(existing)
        } else {
            let k = String::from(k_buf.as_str());
            self.arena.borrow_mut().restore_key_scratch(k_buf);
            let handle = match &mut self.backend {
                HostBackend::Live(live) => {
                    let s = ScrollState::new(0.0);
                    let mut st = live.store.borrow_mut();
                    let idx = st.scrolls.len();
                    st.scrolls.push(s);
                    let h = tag_id(TAG_SCROLL, idx);
                    st.put_remember(k, h.clone());
                    h
                }
                HostBackend::Headless(h) => {
                    if h.snap.scroll(&k).is_none() {
                        h.snap.set_scroll(k.clone(), 0.0);
                    }
                    let idx = h.scroll_keys.len();
                    h.scroll_keys.push(k.clone());
                    let handle = tag_id(TAG_SCROLL, idx);
                    h.remembers.push((k, handle.clone()));
                    handle
                }
            };
            Ok(handle)
        }
    }

    pub(super) fn builtin_remember_text_state(&mut self, args: &mut [Val]) -> Result<Val, String> {
        let has_explicit_key = args.len() >= 2;
        let k_buf = if has_explicit_key {
            match &args[0] {
                Val::Str(s) => self.arena.borrow_mut().take_scoped_key_scratch(s),
                other => self
                    .arena
                    .borrow_mut()
                    .take_scoped_key_scratch(&other.to_display()),
            }
        } else {
            self.arena.borrow_mut().take_auto_key_scratch("txt")
        };
        if let Some(existing) = self.lookup_remember(&k_buf) {
            self.arena.borrow_mut().restore_key_scratch(k_buf);
            Ok(existing)
        } else {
            let k = String::from(k_buf.as_str());
            self.arena.borrow_mut().restore_key_scratch(k_buf);
            let initial = take_arg_display(args, usize::from(has_explicit_key)).unwrap_or_default();
            let handle = match &mut self.backend {
                HostBackend::Live(live) => {
                    let ts = TextFieldState::new(initial);
                    let mut st = live.store.borrow_mut();
                    let idx = st.text_states.len();
                    st.text_states.push(ts);
                    let h = tag_id(TAG_TEXT_STATE, idx);
                    st.put_remember(k, h.clone());
                    h
                }
                HostBackend::Headless(h) => {
                    if h.snap.text(&k).is_none() {
                        h.snap.set_text(k.clone(), initial);
                    }
                    let idx = h.text_keys.len();
                    h.text_keys.push(k.clone());
                    let handle = tag_id(TAG_TEXT_STATE, idx);
                    h.remembers.push((k, handle.clone()));
                    handle
                }
            };
            Ok(handle)
        }
    }

    pub(super) fn builtin_animate_float(&mut self, args: &[Val]) -> Result<Val, String> {
        let (k_buf, rest) = if let Some(Val::Str(s)) = args.first() {
            (
                self.arena.borrow_mut().take_scoped_key_scratch(s),
                &args[1..],
            )
        } else {
            (self.arena.borrow_mut().take_auto_key_scratch("af"), args)
        };
        let target = match rest
            .first()
            .ok_or_else(|| String::from("animate_float(target, spec?)"))
            .and_then(Val::as_f32)
        {
            Ok(v) => v,
            Err(e) => {
                self.arena.borrow_mut().restore_key_scratch(k_buf);
                return Err(e);
            }
        };
        let spec = rest
            .get(1)
            .and_then(|v| self.arena.borrow().get_spec(v))
            .unwrap_or_default();
        let (val_out, started_anim) = match &mut self.backend {
            HostBackend::Live(live) => {
                let mut st = live.store.borrow_mut();
                let handle = if let Some(existing) = st.find_remember(&k_buf) {
                    existing
                } else {
                    let idx = st.anims.len();
                    st.anims.push(AnimTrack::new(target));
                    let h = tag_id(TAG_ANIM, idx);
                    st.put_remember(String::from(k_buf.as_str()), h.clone());
                    h
                };
                let idx = (handle.as_opaque().unwrap_or(0) & IDX_MASK) as usize;
                let a = &mut st.anims[idx];
                a.animate_to(target, spec);
                (a.value, a.running)
            }
            HostBackend::Headless(h) => {
                let idx =
                    if let Some((_, existing)) = h.remembers.iter().find(|(rk, _)| rk == &k_buf) {
                        (existing.as_opaque().unwrap_or(0) & IDX_MASK) as usize
                    } else {
                        let idx = h.anims.len();
                        h.anims.push(AnimTrack::new(target));
                        h.remembers
                            .push((String::from(k_buf.as_str()), tag_id(TAG_ANIM, idx)));
                        idx
                    };
                let a = &mut h.anims[idx];
                a.animate_to(target, spec);
                (a.value, a.running)
            }
        };
        self.arena.borrow_mut().restore_key_scratch(k_buf);
        if started_anim {
            self.schedule_timer_ms(16)?;
            if !self.is_headless() {
                HAS_ACTIVE_ANIMS.store(true, Ordering::Release);
            }
        }
        Ok(Val::Float(val_out as f64))
    }

    pub(super) fn builtin_animate_color(&mut self, args: &[Val]) -> Result<Val, String> {
        let (k_buf, rest) = if let Some(Val::Str(s)) = args.first() {
            (
                self.arena.borrow_mut().take_scoped_key_scratch(s),
                &args[1..],
            )
        } else {
            (self.arena.borrow_mut().take_auto_key_scratch("ac"), args)
        };
        let Some(target) = rest.first().and_then(|v| self.arena.borrow().get_color(v)) else {
            self.arena.borrow_mut().restore_key_scratch(k_buf);
            return Err(String::from("animate_color(color, spec?)"));
        };
        let spec = rest
            .get(1)
            .and_then(|v| self.arena.borrow().get_spec(v))
            .unwrap_or(AnimSpec::Tween {
                duration_s: 0.28,
                easing: EasingKind::FastOutSlowIn,
            });
        let tg = [target.r(), target.g(), target.b(), target.a()];
        let mut started_anim = false;
        let cur = match &mut self.backend {
            HostBackend::Live(live) => {
                let mut st = live.store.borrow_mut();
                let pos = {
                    let color_anims = &st.color_anims;
                    st.color_anim_index
                        .lookup(&k_buf, |i| color_anims[i].0.as_str())
                };
                let entry = if let Some(pos) = pos {
                    &mut st.color_anims[pos].1
                } else {
                    let idx = st.color_anims.len();
                    st.color_anims.push((
                        String::from(k_buf.as_str()),
                        [
                            AnimTrack::new(tg[0]),
                            AnimTrack::new(tg[1]),
                            AnimTrack::new(tg[2]),
                            AnimTrack::new(tg[3]),
                        ],
                    ));
                    let st_ref = &mut *st;
                    let color_anims = &st_ref.color_anims;
                    st_ref
                        .color_anim_index
                        .insert_index(idx, |i| color_anims[i].0.as_str());
                    &mut st_ref.color_anims[idx].1
                };
                for i in 0..4 {
                    entry[i].animate_to(tg[i], spec);
                    started_anim |= entry[i].running;
                }
                Color::rgba(
                    entry[0].value.clamp(0.0, 1.0),
                    entry[1].value.clamp(0.0, 1.0),
                    entry[2].value.clamp(0.0, 1.0),
                    entry[3].value.clamp(0.0, 1.0),
                )
            }
            HostBackend::Headless(h) => {
                let entry = if let Some(pos) = h.color_anims.iter().position(|(ek, _)| ek == &k_buf)
                {
                    &mut h.color_anims[pos].1
                } else {
                    h.color_anims.push((
                        String::from(k_buf.as_str()),
                        [
                            AnimTrack::new(tg[0]),
                            AnimTrack::new(tg[1]),
                            AnimTrack::new(tg[2]),
                            AnimTrack::new(tg[3]),
                        ],
                    ));
                    &mut h.color_anims.last_mut().unwrap().1
                };
                for i in 0..4 {
                    entry[i].animate_to(tg[i], spec);
                    started_anim |= entry[i].running;
                }
                Color::rgba(
                    entry[0].value.clamp(0.0, 1.0),
                    entry[1].value.clamp(0.0, 1.0),
                    entry[2].value.clamp(0.0, 1.0),
                    entry[3].value.clamp(0.0, 1.0),
                )
            }
        };
        self.arena.borrow_mut().restore_key_scratch(k_buf);
        if started_anim {
            self.schedule_timer_ms(16)?;
            if !self.is_headless() {
                HAS_ACTIVE_ANIMS.store(true, Ordering::Release);
            }
        }
        Ok(self.arena.borrow_mut().push_color(cur))
    }
}
