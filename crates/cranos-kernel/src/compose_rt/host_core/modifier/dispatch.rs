use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::cranscript::Val;
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    write_compose_missing_arg_into, write_compose_unknown_ns_method_into,
};
use cranpose::prelude::Modifier;

use super::super::backend::ComposeHost;

pub(super) enum ModifierMatch {
    Applied(Modifier),
    Unmatched(Modifier),
}

pub(super) fn opt_f32(args: &[Val], i: usize, def: f32) -> f32 {
    args.get(i).and_then(|v| v.as_f32().ok()).unwrap_or(def)
}

pub(super) fn req_f32(args: &[Val], name: &str, i: usize) -> Result<f32, String> {
    args.get(i)
        .ok_or_else(|| {
            let mut err = String::with_capacity(28 + name.len());
            write_compose_missing_arg_into(&mut err, "Modifier", name, i);
            err
        })?
        .as_f32()
}

impl ComposeHost<'_> {
    pub(in super::super) fn apply_modifier(
        &mut self,
        base: Modifier,
        name: &str,
        args: Vec<Val>,
    ) -> Result<Val, String> {
        let base = match self.apply_layout_modifier(base, name, &args)? {
            ModifierMatch::Applied(next) => return Ok(self.arena.borrow_mut().push_mod(next)),
            ModifierMatch::Unmatched(base) => base,
        };
        let base = match self.apply_paint_modifier(base, name, &args)? {
            ModifierMatch::Applied(next) => return Ok(self.arena.borrow_mut().push_mod(next)),
            ModifierMatch::Unmatched(base) => base,
        };
        let base = match self.apply_interaction_modifier(base, name, &args)? {
            ModifierMatch::Applied(next) => return Ok(self.arena.borrow_mut().push_mod(next)),
            ModifierMatch::Unmatched(base) => base,
        };
        match self.apply_window_modifier(base, name, args)? {
            ModifierMatch::Applied(next) => Ok(self.arena.borrow_mut().push_mod(next)),
            ModifierMatch::Unmatched(_) => {
                let mut err = String::with_capacity(24 + name.len());
                write_compose_unknown_ns_method_into(&mut err, "Modifier", name);
                Err(err)
            }
        }
    }
}
