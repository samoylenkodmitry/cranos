use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranpose::{
    BasicTextField, CornerRadii, Stroke,
    prelude::*,
    text::{FontWeight, TextUnit},
};

use cranos_runtime::compose_shell_files_hotpath::parse_compose_easing;
use cranos_runtime::cranscript::{ScriptClosure, Val, invoke_closure_hosted};
use cranos_runtime::generated_app::{PreviewDiagnostic, SemanticRole, StateValue};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    write_compose_action_grant_err_into, write_compose_unknown_sensor_into,
};
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::preview_diagnostic_string;
use cranos_runtime::lifecycle::{ActionId, InstanceId};
use cranos_runtime::tasks::{ActionCaller, Sensor};
use cranos_runtime::ui_frame_hotpath::write_prefixed_u64_into;
use cranos_shell::theme::{self, palette, size, text};

use super::host_core::{
    ComposeHost, HeadlessControlKind, HostBackend, parse_sensor_key, take_arg_display,
};
use super::registry::{
    HAS_ACTIVE_ANIMS, HAS_PERIODIC_TIMERS, MANAGER, invoke_action_by_id, now_ms,
};
use super::store::{
    AnimSpec, AnimTrack, EasingKind, IDX_MASK, TAG_ANIM, TAG_MASK, TAG_SCROLL, TAG_STATE,
    TAG_TEXT_STATE, rect_xywh, tag_id, val_display_str, val_to_state,
};
use super::ui::ink_on;

impl ComposeHost<'_> {
    pub(super) fn eval_effect(
        &mut self,
        name: &str,
        args: &mut Vec<Val>,
    ) -> Option<Result<Val, String>> {
        let res = match name {
            "Modifier" => Ok(self.arena.borrow_mut().push_mod(Modifier::empty())),
            "TextStyle" => {
                let size = args.first().and_then(|v| v.as_f32().ok()).unwrap_or(14.0);
                let color = args
                    .get(1)
                    .and_then(|v| self.arena.borrow().get_color(v))
                    .unwrap_or(palette().label);
                let weight = args
                    .get(2)
                    .and_then(|v| v.as_i64().ok())
                    .map(|w| FontWeight::new(w.clamp(1, 1000) as u16));
                let style = TextStyle {
                    span_style: SpanStyle {
                        color: Some(color),
                        font_size: TextUnit::Sp(size),
                        font_weight: weight,
                        ..SpanStyle::default()
                    },
                    ..TextStyle::default()
                };
                Ok(self.arena.borrow_mut().push_style(style))
            }
            "frame_time_secs" => Ok(Val::Float(self.frame_time_s() as f64)),
            "now_ms" => Ok(Val::Int(self.now_ms_host())),
            "now_us" => Ok(Val::Int(self.now_ms_host().saturating_mul(1000))),
            "state_get" => match args.first() {
                Some(k) => {
                    let key = k.as_str_cow();
                    let default = args.get(1).cloned().unwrap_or(Val::Null);
                    Ok(self.read_shared_slot(&key, default))
                }
                None => Err(String::from("state_get(key[, default])")),
            },
            "state_set" => match (args.first(), args.get(1)) {
                (Some(k), Some(v)) => {
                    let key = String::from(k.as_str_cow().as_ref());
                    let val = v.clone();
                    self.write_shared_slot(&key, val);
                    Ok(Val::Null)
                }
                _ => Err(String::from("state_set(key, value)")),
            },
            "task_value" => match (args.first(), args.get(1)) {
                (Some(n_val), Some(f_val)) => {
                    let mut n_buf = String::new();
                    let mut f_buf = String::new();
                    let n = val_display_str(n_val, &mut n_buf);
                    let f = val_display_str(f_val, &mut f_buf);
                    self.read_task_host(n, f)
                }
                (None, _) => Err(String::from("task_value(name, field)")),
                (_, None) => Err(String::from("expected peak or latest")),
            },
            "sensor_value" => match args.first() {
                Some(k_val) => {
                    let mut k_buf = self.arena.borrow_mut().take_dep_scratch();
                    let k = val_display_str(k_val, &mut k_buf);
                    let res = match parse_sensor_key(k) {
                        Some(sensor) => self.read_sensor_host(sensor),
                        None => {
                            let mut err = String::with_capacity(20 + k.len());
                            write_compose_unknown_sensor_into(&mut err, k);
                            Err(err)
                        }
                    };
                    self.arena.borrow_mut().restore_dep_scratch(k_buf);
                    res
                }
                None => Err(String::from("sensor_value(key)")),
            },
            "temp_cpu" => self.read_sensor_host(Sensor::Cpu),
            "temp_gpu" => self.read_sensor_host(Sensor::Gpu),
            "fan_cpu" => self.read_sensor_host(Sensor::CpuFan),
            "fan_gpu" => self.read_sensor_host(Sensor::GpuFan),
            "cpu_mhz" => self.read_sensor_host(Sensor::Clock),
            "invoke_action" => {
                let id_res = args
                    .first()
                    .ok_or("invoke_action(action_id)")
                    .and_then(|v| {
                        v.as_i64()
                            .map_err(|_| "invoke_action expects integer ActionId")
                    });
                match id_res {
                    Ok(raw) if raw > 0 => {
                        let id = ActionId(raw as u64);
                        let arg = args.get(1).map(Val::to_display);
                        match &mut self.backend {
                            HostBackend::Headless(h) => {
                                let caller = ActionCaller::GeneratedApp(
                                    h.host.caller_instance().unwrap_or(InstanceId(0)),
                                );
                                h.host
                                    .invoke_action_with_arg(id, caller, arg.as_deref())
                                    .map(|_| Val::Bool(true))
                                    .map_err(|d| preview_diagnostic_string(&d))
                            }
                            HostBackend::Live(live) => {
                                if !live.meta.rights.allowed_actions.contains(&id) {
                                    let mut msg = String::with_capacity(64);
                                    write_compose_action_grant_err_into(&mut msg, id.0);
                                    Err(preview_diagnostic_string(&PreviewDiagnostic::rights(msg)))
                                } else {
                                    let inst = InstanceId(live.meta.sync_instance.unwrap_or(0));
                                    invoke_action_by_id(
                                        id,
                                        ActionCaller::GeneratedApp(inst),
                                        arg.as_deref(),
                                    )
                                    .map(|_| Val::Bool(true))
                                }
                            }
                        }
                    }
                    Ok(_) => Err(String::from("invoke_action expects positive ActionId")),
                    Err(e) => Err(String::from(e)),
                }
            }
            "query_set" => {
                let key = take_arg_display(args, 0).unwrap_or_default();
                let val = args
                    .get(1)
                    .and_then(val_to_state)
                    .unwrap_or(StateValue::Null);
                if let HostBackend::Headless(h) = &mut self.backend {
                    h.snap.set_query(key, val);
                }
                Ok(Val::Null)
            }
            "timer_after" => {
                let ms = args
                    .first()
                    .and_then(|v| v.as_i64().ok())
                    .unwrap_or(16)
                    .clamp(1, 60_000) as u64;
                self.schedule_timer_ms(ms).map(|_| Val::Bool(true))
            }
            "timer_every" => match (args.first(), args.get(1)) {
                (Some(ms_v), Some(handler_v)) => {
                    let ms = ms_v.as_i64().unwrap_or(250).clamp(1, 3_600_000) as u64;
                    let handler = handler_v.as_str_cow();
                    let arg = args.get(2).map(Val::to_display);
                    match &mut self.backend {
                        HostBackend::Headless(h) => h
                            .host
                            .schedule_periodic_action(ms, &handler, arg.as_deref())
                            .map(|id| Val::Int(id as i64))
                            .map_err(|d| preview_diagnostic_string(&d)),
                        HostBackend::Live(live) => {
                            if !live.meta.rights.allow_timers {
                                Err(preview_diagnostic_string(&PreviewDiagnostic::rights(
                                    "timer permission not granted",
                                )))
                            } else if let Some(inst) = live.meta.sync_instance {
                                let mut mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
                                mgr.registry
                                    .schedule_instance_timer(
                                        InstanceId(inst),
                                        ms,
                                        &handler,
                                        arg.as_deref(),
                                        now_ms(),
                                    )
                                    .map(|id| {
                                        HAS_PERIODIC_TIMERS.store(true, Ordering::Release);
                                        Val::Int(id as i64)
                                    })
                                    .map_err(|d| preview_diagnostic_string(&d))
                            } else {
                                Ok(Val::Bool(true))
                            }
                        }
                    }
                }
                _ => Err(String::from("timer_every(interval_ms, handler[, arg])")),
            },
            "spring" => {
                let damping_ratio = args.first().and_then(|v| v.as_f32().ok()).unwrap_or(0.75);
                let stiffness = args.get(1).and_then(|v| v.as_f32().ok()).unwrap_or(400.0);
                Ok(self.arena.borrow_mut().push_spec(AnimSpec::Spring {
                    damping_ratio,
                    stiffness,
                }))
            }
            "tween" => {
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
            "mutable_state" => {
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
            "animatable" => {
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
            "remember" => {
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
                            invoke_closure_hosted(
                                &cl,
                                Vec::new(),
                                Rc::clone(&self.budget),
                                &mut child,
                            )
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
            "derived_state" => {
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
            "launched_effect" => {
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
                    return Some(Err(String::from("launched_effect(key, || { ... })")));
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
                            h.snap.set_effect(
                                String::from(slot_k.as_str()),
                                String::from(dep_val_ref),
                            );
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
            "remember_scroll_state" => {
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
            "remember_text_state" => {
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
                    let initial =
                        take_arg_display(args, usize::from(has_explicit_key)).unwrap_or_default();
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
            "animate_float" => {
                let (k_buf, rest) = if let Some(Val::Str(s)) = args.first() {
                    (
                        self.arena.borrow_mut().take_scoped_key_scratch(s),
                        &args[1..],
                    )
                } else {
                    (
                        self.arena.borrow_mut().take_auto_key_scratch("af"),
                        args.as_slice(),
                    )
                };
                let target = match rest
                    .first()
                    .ok_or_else(|| String::from("animate_float(target, spec?)"))
                    .and_then(Val::as_f32)
                {
                    Ok(v) => v,
                    Err(e) => {
                        self.arena.borrow_mut().restore_key_scratch(k_buf);
                        return Some(Err(e));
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
                        let idx = if let Some((_, existing)) =
                            h.remembers.iter().find(|(rk, _)| rk == &k_buf)
                        {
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
                    if let Err(e) = self.schedule_timer_ms(16) {
                        return Some(Err(e));
                    }
                    if !self.is_headless() {
                        HAS_ACTIVE_ANIMS.store(true, Ordering::Release);
                    }
                }
                Ok(Val::Float(val_out as f64))
            }
            "animate_color" => {
                let (k_buf, rest) = if let Some(Val::Str(s)) = args.first() {
                    (
                        self.arena.borrow_mut().take_scoped_key_scratch(s),
                        &args[1..],
                    )
                } else {
                    (
                        self.arena.borrow_mut().take_auto_key_scratch("ac"),
                        args.as_slice(),
                    )
                };
                let Some(target) = rest.first().and_then(|v| self.arena.borrow().get_color(v))
                else {
                    self.arena.borrow_mut().restore_key_scratch(k_buf);
                    return Some(Err(String::from("animate_color(color, spec?)")));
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
                        let entry = if let Some(pos) =
                            h.color_anims.iter().position(|(ek, _)| ek == &k_buf)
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
                    if let Err(e) = self.schedule_timer_ms(16) {
                        return Some(Err(e));
                    }
                    if !self.is_headless() {
                        HAS_ACTIVE_ANIMS.store(true, Ordering::Release);
                    }
                }
                Ok(self.arena.borrow_mut().push_color(cur))
            }
            "key" => {
                if let Err(e) = self.require_compose("key") {
                    return Some(Err(e));
                }
                let Some(cl) = args.get(1).and_then(Val::as_closure) else {
                    return Some(Err(String::from("key(id, || { ... })")));
                };
                match args.first() {
                    Some(Val::Str(s)) => self.arena.borrow_mut().push_key_str(s),
                    Some(Val::Int(i)) => self.arena.borrow_mut().push_key_i64(*i),
                    Some(other) => {
                        let seg = other.to_display();
                        self.arena.borrow_mut().push_key_str(&seg);
                    }
                    None => self.arena.borrow_mut().push_key_str(""),
                }
                let out = if self.is_headless() {
                    self.run_headless_closure(&cl, Vec::new())
                        .map(|_| Val::Null)
                } else {
                    let nk = self.arena.borrow_mut().next_node_key();
                    let host = self.live_child();
                    cranpose::key(nk, move || {
                        host.invoke_content_closure(cl.clone());
                    });
                    Ok(Val::Null)
                };
                self.arena.borrow_mut().pop_key_seg();
                out
            }
            "Column" => {
                if let Err(e) = self.require_compose("Column") {
                    return Some(Err(e));
                }
                let (modifier, arr, align, content) = self.parse_container_args(args);
                if let HostBackend::Headless(h) = &mut self.backend {
                    h.node_count += 1;
                    if let Some(ref cl) = content {
                        self.run_headless_closure(cl, Vec::new()).map(|_| Val::Null)
                    } else {
                        Ok(Val::Null)
                    }
                } else {
                    let spec = ColumnSpec {
                        vertical_arrangement: arr,
                        horizontal_alignment: align.horizontal,
                    };
                    let nk = self.arena.borrow_mut().next_node_key();
                    let host = self.live_child();
                    cranpose::key(nk, move || {
                        Column(modifier.clone(), spec, move || {
                            if let Some(ref cl) = content {
                                host.invoke_content_closure(cl.clone());
                            }
                        });
                    });
                    Ok(Val::Null)
                }
            }
            "Row" => {
                if let Err(e) = self.require_compose("Row") {
                    return Some(Err(e));
                }
                let (modifier, arr, align, content) = self.parse_container_args(args);
                if let HostBackend::Headless(h) = &mut self.backend {
                    h.node_count += 1;
                    if let Some(ref cl) = content {
                        self.run_headless_closure(cl, Vec::new()).map(|_| Val::Null)
                    } else {
                        Ok(Val::Null)
                    }
                } else {
                    let spec = RowSpec {
                        horizontal_arrangement: arr,
                        vertical_alignment: align.vertical,
                    };
                    let nk = self.arena.borrow_mut().next_node_key();
                    let host = self.live_child();
                    cranpose::key(nk, move || {
                        Row(modifier.clone(), spec, move || {
                            if let Some(ref cl) = content {
                                host.invoke_content_closure(cl.clone());
                            }
                        });
                    });
                    Ok(Val::Null)
                }
            }
            "Box" => {
                if let Err(e) = self.require_compose("Box") {
                    return Some(Err(e));
                }
                let (modifier, _, align, content) = self.parse_container_args(args);
                if let HostBackend::Headless(h) = &mut self.backend {
                    h.node_count += 1;
                    if let Some(ref cl) = content {
                        self.run_headless_closure(cl, Vec::new()).map(|_| Val::Null)
                    } else {
                        Ok(Val::Null)
                    }
                } else {
                    let spec = BoxSpec {
                        content_alignment: align,
                        propagate_min_constraints: false,
                    };
                    let nk = self.arena.borrow_mut().next_node_key();
                    let host = self.live_child();
                    cranpose::key(nk, move || {
                        Box(modifier.clone(), spec, move || {
                            if let Some(ref cl) = content {
                                host.invoke_content_closure(cl.clone());
                            }
                        });
                    });
                    Ok(Val::Null)
                }
            }
            "Card" | "Surface" => {
                if let Err(e) = self.require_compose(name) {
                    return Some(Err(e));
                }
                let (mut modifier, bg, border, radius, content) = {
                    let a = self.arena.borrow();
                    let mut m = Modifier::empty();
                    let mut first_col = None;
                    let mut second_col = None;
                    let mut rad = 12.0f32;
                    let mut cl = None;
                    for v in args.iter() {
                        if let Some(mv) = a.get_mod(v) {
                            m = mv;
                        } else if let Some(c) = a.get_color(v) {
                            if first_col.is_none() {
                                first_col = Some(c);
                            } else if second_col.is_none() {
                                second_col = Some(c);
                            }
                        } else if let Some(c) = v.as_closure() {
                            cl = Some(c);
                        } else if let Ok(r) = v.as_f32() {
                            rad = r;
                        }
                    }
                    let bg = first_col.unwrap_or(palette().group);
                    let bd = second_col.unwrap_or(palette().separator);
                    (m, bg, bd, rad, cl)
                };
                if let HostBackend::Headless(h) = &mut self.backend {
                    h.node_count += 1;
                    if let Some(ref cl) = content {
                        self.run_headless_closure(cl, Vec::new()).map(|_| Val::Null)
                    } else {
                        Ok(Val::Null)
                    }
                } else {
                    modifier = modifier
                        .background(bg)
                        .rounded_corners(radius)
                        .border(1.0, border, RoundedCornerShape::uniform(radius))
                        .padding(12.0);
                    let nk = self.arena.borrow_mut().next_node_key();
                    let host = self.live_child();
                    cranpose::key(nk, move || {
                        Box(modifier.clone(), BoxSpec::default(), move || {
                            if let Some(ref cl) = content {
                                host.invoke_content_closure(cl.clone());
                            }
                        });
                    });
                    Ok(Val::Null)
                }
            }
            "Spacer" => {
                if let Err(e) = self.require_compose("Spacer") {
                    return Some(Err(e));
                }
                let modifier = match args.first() {
                    Some(v) => {
                        let m = self.arena.borrow().get_mod(v);
                        match m {
                            Some(mv) => mv,
                            None => {
                                let sz = v.as_f32().unwrap_or(8.0);
                                Modifier::empty().size_points(sz, sz)
                            }
                        }
                    }
                    None => Modifier::empty().size_points(8.0, 8.0),
                };
                if let HostBackend::Headless(h) = &mut self.backend {
                    h.node_count += 1;
                } else {
                    let nk = self.arena.borrow_mut().next_node_key();
                    cranpose::key(nk, move || {
                        Spacer(modifier.clone());
                    });
                }
                Ok(Val::Null)
            }
            "Divider" => {
                if let Err(e) = self.require_compose("Divider") {
                    return Some(Err(e));
                }
                let (mut modifier, color, thick) = {
                    let a = self.arena.borrow();
                    let mut m = Modifier::empty().fill_max_width();
                    let mut col = palette().separator;
                    let mut t = 1.0f32;
                    for v in args.iter() {
                        if let Some(mv) = a.get_mod(v) {
                            m = mv;
                        } else if let Some(c) = a.get_color(v) {
                            col = c;
                        } else if let Ok(tv) = v.as_f32() {
                            t = tv;
                        }
                    }
                    (m, col, t)
                };
                if let HostBackend::Headless(h) = &mut self.backend {
                    h.node_count += 1;
                } else {
                    modifier = modifier.height(thick).background(color);
                    let nk = self.arena.borrow_mut().next_node_key();
                    cranpose::key(nk, move || {
                        Spacer(modifier.clone());
                    });
                }
                Ok(Val::Null)
            }
            "Text" => {
                if let Err(e) = self.require_compose("Text") {
                    return Some(Err(e));
                }
                let Some(text) = take_arg_display(args, 0) else {
                    return Some(Err(String::from("Text(str, ...)")));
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
            "Button" => {
                if let Err(e) = self.require_compose("Button") {
                    return Some(Err(e));
                }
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
                        let est_w =
                            ((ctrl_label.len().max(2) as f32) * 9.0 + 24.0).clamp(56.0, 280.0);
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
            "TextField" => {
                if let Err(e) = self.require_compose("TextField") {
                    return Some(Err(e));
                }
                let id = args
                    .first()
                    .and_then(Val::as_opaque)
                    .ok_or("TextField expects TextFieldState");
                let id = match id {
                    Ok(v) if (v & TAG_MASK) == TAG_TEXT_STATE => v,
                    _ => {
                        return Some(Err(String::from(
                            "TextField expects remember_text_state(...)",
                        )));
                    }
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
                            return Some(Err(String::from("invalid TextFieldState")));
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
                            return Some(Err(String::from("invalid TextFieldState")));
                        };
                        let nk = self.arena.borrow_mut().next_node_key();
                        cranpose::key(nk, move || {
                            BasicTextField(ts, modifier.clone(), style.clone());
                        });
                        Ok(Val::Null)
                    }
                }
            }
            "ProgressBar" => {
                if let Err(e) = self.require_compose("ProgressBar") {
                    return Some(Err(e));
                }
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
                                let fw = (sz.width * progress).max(if progress > 0.0 {
                                    rad
                                } else {
                                    0.0
                                });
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
            "Slider" => {
                if let Err(e) = self.require_compose("Slider") {
                    return Some(Err(e));
                }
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
                                    let tx =
                                        (sz.width * frac).clamp(8.0, (sz.width - 8.0).max(8.0));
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
            "Switch" => {
                if let Err(e) = self.require_compose("Switch") {
                    return Some(Err(e));
                }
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
            "Checkbox" => {
                if let Err(e) = self.require_compose("Checkbox") {
                    return Some(Err(e));
                }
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
                            write_prefixed_u64_into(
                                &mut out,
                                "checkbox#",
                                (h.controls.len() + 1) as u64,
                            );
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
                                    Modifier::empty().size_points(20.0, 20.0).draw_behind(
                                        move |scope| {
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
                                        },
                                    ),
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
            "Canvas" => {
                if let Err(e) = self.require_compose("Canvas") {
                    return Some(Err(e));
                }
                let modifier = args
                    .first()
                    .and_then(|v| self.arena.borrow().get_mod(v))
                    .unwrap_or_else(|| Modifier::empty().fill_max_width().height(120.0));
                let Some(cl) = args.iter().find_map(Val::as_closure) else {
                    return Some(Err(String::from("Canvas(modifier, |c| { ... })")));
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
            "ShaderRect" => {
                if let Err(e) = self.require_compose("ShaderRect") {
                    return Some(Err(e));
                }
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
                        return Some(Err(String::from(
                            "ShaderRect(modifier?, handle_id) requires a positive integer shader handle",
                        )));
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
                            self.arena.borrow_mut().record_error(String::from(
                                "ShaderRect requires the wgpu-custom feature",
                            ));
                        }
                    }
                }
                Ok(Val::Null)
            }
            "LazyColumn" => {
                if let Err(e) = self.require_compose("LazyColumn") {
                    return Some(Err(e));
                }
                let count = args
                    .first()
                    .and_then(|v| v.as_i64().ok())
                    .unwrap_or(0)
                    .clamp(0, 500) as usize;
                let modifier = args
                    .iter()
                    .find_map(|v| self.arena.borrow().get_mod(v))
                    .unwrap_or_else(|| Modifier::empty().fill_max_width());
                let spacing = args
                    .iter()
                    .skip(1)
                    .find_map(|v| v.as_f32().ok())
                    .unwrap_or(6.0);
                let Some(cl) = args.iter().find_map(Val::as_closure) else {
                    return Some(Err(String::from(
                        "LazyColumn(count, modifier?, spacing?, |i| { ... })",
                    )));
                };
                let sk = self.arena.borrow_mut().take_auto_key_scratch("lazy_scr");
                if let HostBackend::Headless(h) = &mut self.backend {
                    h.node_count += 1;
                    if h.snap.scroll(&sk).is_none() {
                        h.snap.set_scroll(String::from(sk.as_str()), 0.0);
                    }
                    self.arena.borrow_mut().restore_key_scratch(sk);
                    let mut loop_res = Ok(Val::Null);
                    for i in 0..count.min(8) {
                        self.arena.borrow_mut().push_key_index(i);
                        let res = self.run_headless_closure(&cl, vec![Val::Int(i as i64)]);
                        self.arena.borrow_mut().pop_key_seg();
                        if let Err(err) = res {
                            loop_res = Err(err);
                            break;
                        }
                    }
                    loop_res
                } else {
                    let HostBackend::Live(live) = &self.backend else {
                        unreachable!();
                    };
                    let scroll = {
                        let mut st = live.store.borrow_mut();
                        if let Some(h) = st.find_remember(&sk).and_then(|v| v.as_opaque()) {
                            st.scrolls[(h & IDX_MASK) as usize]
                        } else {
                            let s = ScrollState::new(0.0);
                            let idx = st.scrolls.len();
                            st.scrolls.push(s);
                            st.put_remember(String::from(sk.as_str()), tag_id(TAG_SCROLL, idx));
                            s
                        }
                    };
                    self.arena.borrow_mut().restore_key_scratch(sk);
                    let nk = self.arena.borrow_mut().next_node_key();
                    let host = self.live_child();
                    cranpose::key(nk, move || {
                        let cl_outer = cl.clone();
                        let h = host.live_child();
                        Column(
                            modifier.clone().vertical_scroll(scroll, false),
                            ColumnSpec {
                                vertical_arrangement: LinearArrangement::SpacedBy(spacing),
                                horizontal_alignment: HorizontalAlignment::Start,
                            },
                            move || {
                                for i in 0..count {
                                    let cl_i = cl_outer.clone();
                                    let mut hi = h.live_child();
                                    cranpose::key(i as u64, move || {
                                        hi.arena.borrow_mut().push_key_index(i);
                                        if let Err(err) = invoke_closure_hosted(
                                            &cl_i,
                                            vec![Val::Int(i as i64)],
                                            Rc::clone(&hi.budget),
                                            &mut hi,
                                        ) {
                                            hi.arena.borrow_mut().record_error(err);
                                        }
                                        hi.arena.borrow_mut().pop_key_seg();
                                    });
                                }
                            },
                        );
                    });
                    Ok(Val::Null)
                }
            }
            _ => return None,
        };
        Some(res)
    }
}
