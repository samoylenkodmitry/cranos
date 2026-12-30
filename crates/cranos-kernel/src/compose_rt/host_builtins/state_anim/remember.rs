use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::cranscript::{Val, invoke_closure_hosted};

use crate::compose_rt::host_core::{ComposeHost, HostBackend};
use crate::compose_rt::store::val_display_str;

impl ComposeHost<'_> {
    pub(in crate::compose_rt::host_builtins) fn builtin_remember(
        &mut self,
        args: &[Val],
    ) -> Result<Val, String> {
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

    pub(in crate::compose_rt::host_builtins) fn builtin_derived_state(
        &mut self,
        args: &[Val],
    ) -> Result<Val, String> {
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

    pub(in crate::compose_rt::host_builtins) fn builtin_launched_effect(
        &mut self,
        args: &[Val],
    ) -> Result<Val, String> {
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
}
