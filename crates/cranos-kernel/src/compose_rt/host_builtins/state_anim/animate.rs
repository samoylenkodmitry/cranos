use alloc::string::String;
use core::sync::atomic::Ordering;

use cranpose::prelude::*;

use cranos_runtime::compose_shell_files_hotpath::parse_compose_easing;
use cranos_runtime::cranscript::Val;

use crate::compose_rt::host_core::{ComposeHost, HostBackend};
use crate::compose_rt::registry::HAS_ACTIVE_ANIMS;
use crate::compose_rt::store::{AnimSpec, AnimTrack, EasingKind, IDX_MASK, TAG_ANIM, tag_id};

impl ComposeHost<'_> {
    pub(in crate::compose_rt::host_builtins) fn builtin_spring(
        &mut self,
        args: &[Val],
    ) -> Result<Val, String> {
        let damping_ratio = args.first().and_then(|v| v.as_f32().ok()).unwrap_or(0.75);
        let stiffness = args.get(1).and_then(|v| v.as_f32().ok()).unwrap_or(400.0);
        Ok(self.arena.borrow_mut().push_spec(AnimSpec::Spring {
            damping_ratio,
            stiffness,
        }))
    }

    pub(in crate::compose_rt::host_builtins) fn builtin_tween(
        &mut self,
        args: &[Val],
    ) -> Result<Val, String> {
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

    pub(in crate::compose_rt::host_builtins) fn builtin_animatable(
        &mut self,
        args: &[Val],
    ) -> Result<Val, String> {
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

    pub(in crate::compose_rt::host_builtins) fn builtin_animate_float(
        &mut self,
        args: &[Val],
    ) -> Result<Val, String> {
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

    pub(in crate::compose_rt::host_builtins) fn builtin_animate_color(
        &mut self,
        args: &[Val],
    ) -> Result<Val, String> {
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
