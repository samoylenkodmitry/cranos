use alloc::string::String;

use cranos_runtime::cranscript::Val;
use cranpose::prelude::*;

use super::super::backend::ComposeHost;
use super::dispatch::{ModifierMatch, req_f32};

impl ComposeHost<'_> {
    pub(super) fn apply_layout_modifier(
        &self,
        base: Modifier,
        name: &str,
        args: &[Val],
    ) -> Result<ModifierMatch, String> {
        let next = match name {
            "fill_max_size" => base.fill_max_size(),
            "fill_max_size_fraction" => base.fill_max_size_fraction(req_f32(args, name, 0)?),
            "fill_max_width" => base.fill_max_width(),
            "fill_max_width_fraction" => base.fill_max_width_fraction(req_f32(args, name, 0)?),
            "fill_max_height" => base.fill_max_height(),
            "fill_max_height_fraction" => base.fill_max_height_fraction(req_f32(args, name, 0)?),
            "size" => {
                let w = req_f32(args, name, 0)?;
                let h = args.get(1).and_then(|v| v.as_f32().ok()).unwrap_or(w);
                base.size_points(w, h)
            }
            "size_points" => base.size_points(req_f32(args, name, 0)?, req_f32(args, name, 1)?),
            "width" => base.width(req_f32(args, name, 0)?),
            "height" => base.height(req_f32(args, name, 0)?),
            "required_size" => {
                let w = req_f32(args, name, 0)?;
                let h = args.get(1).and_then(|v| v.as_f32().ok()).unwrap_or(w);
                base.required_size(Size::new(w, h))
            }
            "required_width" => base.required_width(req_f32(args, name, 0)?),
            "required_height" => base.required_height(req_f32(args, name, 0)?),
            "width_in" => base.width_in(req_f32(args, name, 0)?, req_f32(args, name, 1)?),
            "height_in" => base.height_in(req_f32(args, name, 0)?, req_f32(args, name, 1)?),
            "weight" => base.weight(req_f32(args, name, 0)?),
            "weight_fill" => base.weight_with_fill(
                req_f32(args, name, 0)?,
                args.get(1).is_none_or(Val::is_truthy),
            ),
            "padding" => match args.len() {
                1 => base.padding(req_f32(args, name, 0)?),
                2 => base.padding_symmetric(req_f32(args, name, 0)?, req_f32(args, name, 1)?),
                4 => base.padding_each(
                    req_f32(args, name, 0)?,
                    req_f32(args, name, 1)?,
                    req_f32(args, name, 2)?,
                    req_f32(args, name, 3)?,
                ),
                _ => return Err(String::from("padding takes 1, 2, or 4 numbers")),
            },
            "padding_xy" | "padding_symmetric" => {
                base.padding_symmetric(req_f32(args, name, 0)?, req_f32(args, name, 1)?)
            }
            "padding_horizontal" => base.padding_horizontal(req_f32(args, name, 0)?),
            "padding_vertical" => base.padding_vertical(req_f32(args, name, 0)?),
            "padding_each" => base.padding_each(
                req_f32(args, name, 0)?,
                req_f32(args, name, 1)?,
                req_f32(args, name, 2)?,
                req_f32(args, name, 3)?,
            ),
            "offset" => base.offset(req_f32(args, name, 0)?, req_f32(args, name, 1)?),
            _ => return Ok(ModifierMatch::Unmatched(base)),
        };
        Ok(ModifierMatch::Applied(next))
    }
}
