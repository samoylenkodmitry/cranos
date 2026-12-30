use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::compose_shell_files_hotpath::{ComposeResizeDir, parse_compose_resize_dir};
use cranos_runtime::cranscript::Val;
use cranpose::{WindowModifierExt, WindowResizeDirection, prelude::*};

use super::super::super::store::val_display_str;
use super::super::backend::{ComposeHost, take_arg_display};
use super::dispatch::{ModifierMatch, req_f32};

impl ComposeHost<'_> {
    pub(super) fn apply_window_modifier(
        &mut self,
        base: Modifier,
        name: &str,
        mut args: Vec<Val>,
    ) -> Result<ModifierMatch, String> {
        let next = match name {
            "window" => {
                let w = req_f32(&args, name, 1)?;
                let h = req_f32(&args, name, 2)?;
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
            _ => return Ok(ModifierMatch::Unmatched(base)),
        };
        Ok(ModifierMatch::Applied(next))
    }
}
