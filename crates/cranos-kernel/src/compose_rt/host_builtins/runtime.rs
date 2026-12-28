use alloc::string::String;
use core::sync::atomic::Ordering;

use cranpose::{
    prelude::*,
    text::{FontWeight, TextUnit},
};

use cranos_runtime::cranscript::Val;
use cranos_runtime::generated_app::{PreviewDiagnostic, StateValue};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    write_compose_action_grant_err_into, write_compose_unknown_sensor_into,
};
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::preview_diagnostic_string;
use cranos_runtime::lifecycle::{ActionId, InstanceId};
use cranos_runtime::tasks::ActionCaller;
use cranos_shell::theme::palette;

use super::super::host_core::{ComposeHost, HostBackend, parse_sensor_key, take_arg_display};
use super::super::registry::{HAS_PERIODIC_TIMERS, MANAGER, invoke_action_by_id, now_ms};
use super::super::store::{val_display_str, val_to_state};

impl ComposeHost<'_> {
    pub(super) fn builtin_modifier(&mut self) -> Result<Val, String> {
        Ok(self.arena.borrow_mut().push_mod(Modifier::empty()))
    }

    pub(super) fn builtin_text_style(&mut self, args: &[Val]) -> Result<Val, String> {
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

    pub(super) fn builtin_state_get(&mut self, args: &[Val]) -> Result<Val, String> {
        match args.first() {
            Some(k) => {
                let key = k.as_str_cow();
                let default = args.get(1).cloned().unwrap_or(Val::Null);
                Ok(self.read_shared_slot(&key, default))
            }
            None => Err(String::from("state_get(key[, default])")),
        }
    }

    pub(super) fn builtin_state_set(&mut self, args: &[Val]) -> Result<Val, String> {
        match (args.first(), args.get(1)) {
            (Some(k), Some(v)) => {
                let key = String::from(k.as_str_cow().as_ref());
                let val = v.clone();
                self.write_shared_slot(&key, val);
                Ok(Val::Null)
            }
            _ => Err(String::from("state_set(key, value)")),
        }
    }

    pub(super) fn builtin_task_value(&mut self, args: &[Val]) -> Result<Val, String> {
        match (args.first(), args.get(1)) {
            (Some(n_val), Some(f_val)) => {
                let mut n_buf = String::new();
                let mut f_buf = String::new();
                let n = val_display_str(n_val, &mut n_buf);
                let f = val_display_str(f_val, &mut f_buf);
                self.read_task_host(n, f)
            }
            (None, _) => Err(String::from("task_value(name, field)")),
            (_, None) => Err(String::from("expected peak or latest")),
        }
    }

    pub(super) fn builtin_sensor_value(&mut self, args: &[Val]) -> Result<Val, String> {
        match args.first() {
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
        }
    }

    pub(super) fn builtin_invoke_action(&mut self, args: &[Val]) -> Result<Val, String> {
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

    pub(super) fn builtin_query_set(&mut self, args: &mut [Val]) -> Result<Val, String> {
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

    pub(super) fn builtin_timer_after(&mut self, args: &[Val]) -> Result<Val, String> {
        let ms = args
            .first()
            .and_then(|v| v.as_i64().ok())
            .unwrap_or(16)
            .clamp(1, 60_000) as u64;
        self.schedule_timer_ms(ms).map(|_| Val::Bool(true))
    }

    pub(super) fn builtin_timer_every(&mut self, args: &[Val]) -> Result<Val, String> {
        match (args.first(), args.get(1)) {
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
        }
    }
}
