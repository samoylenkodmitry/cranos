use alloc::string::String;
use alloc::vec::Vec;

use cranpose::prelude::*;

use cranos_runtime::cranscript::Val;
use cranos_runtime::generated_app::StateValue;
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    compose_hsv_to_rgba, parse_compose_hex_color,
};

pub(in crate::compose_rt) const NS_MODIFIER: u32 = 0xFFFF_0001;
pub(in crate::compose_rt) const NS_COLOR: u32 = 0xFFFF_0002;
pub(in crate::compose_rt) const NS_BRUSH: u32 = 0xFFFF_0003;
pub(in crate::compose_rt) const NS_ARRANGEMENT: u32 = 0xFFFF_0004;
pub(in crate::compose_rt) const NS_ALIGNMENT: u32 = 0xFFFF_0005;

pub(in crate::compose_rt) const TAG_MASK: u32 = 0xFF00_0000;
pub(in crate::compose_rt) const IDX_MASK: u32 = 0x00FF_FFFF;
pub(in crate::compose_rt) const TAG_STATE: u32 = 0x0100_0000;
pub(in crate::compose_rt) const TAG_ANIM: u32 = 0x0200_0000;
pub(in crate::compose_rt) const TAG_SCROLL: u32 = 0x0300_0000;
pub(in crate::compose_rt) const TAG_TEXT_STATE: u32 = 0x0400_0000;
pub(in crate::compose_rt) const TAG_MODIFIER: u32 = 0x1100_0000;
pub(in crate::compose_rt) const TAG_COLOR: u32 = 0x1200_0000;
pub(super) const TAG_BRUSH: u32 = 0x1300_0000;
pub(super) const TAG_STYLE: u32 = 0x1400_0000;
pub(super) const TAG_ARRANGEMENT: u32 = 0x1500_0000;
pub(super) const TAG_ALIGNMENT: u32 = 0x1600_0000;
pub(super) const TAG_SPEC: u32 = 0x1700_0000;
pub(in crate::compose_rt) const TAG_DRAW: u32 = 0x1800_0000;

#[inline]
pub(in crate::compose_rt) fn tag_id(tag: u32, idx: usize) -> Val {
    Val::Opaque(tag | ((idx as u32) & IDX_MASK))
}

#[inline]
pub(in crate::compose_rt) fn color_rgba(r: u8, g: u8, b: u8, a: f32) -> Color {
    Color::from_rgb_u8(r, g, b).with_alpha(a.clamp(0.0, 1.0))
}

#[inline]
pub(in crate::compose_rt) fn rect_xywh(x: f32, y: f32, w: f32, h: f32) -> Rect {
    Rect::from_origin_size(Point::new(x, y), Size::new(w, h))
}

pub(in crate::compose_rt) fn val_to_state(v: &Val) -> Option<StateValue> {
    match v {
        Val::Null => Some(StateValue::Null),
        Val::Bool(b) => Some(StateValue::Bool(*b)),
        Val::Int(i) => Some(StateValue::Int(*i)),
        Val::Float(f) => Some(StateValue::Float(*f)),
        Val::Str(s) => Some(StateValue::Str(s.clone())),
        Val::List(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(val_to_state(item)?);
            }
            Some(StateValue::List(out))
        }
        Val::Opaque(_) | Val::Closure(_) => None,
    }
}

pub(in crate::compose_rt) fn state_to_val(sv: &StateValue) -> Val {
    match sv {
        StateValue::Null => Val::Null,
        StateValue::Bool(b) => Val::Bool(*b),
        StateValue::Int(i) => Val::Int(*i),
        StateValue::Float(f) => Val::Float(*f),
        StateValue::Str(s) => Val::Str(s.clone()),
        StateValue::List(items) => Val::List(items.iter().map(state_to_val).collect()),
    }
}

pub(in crate::compose_rt) fn val_display_str<'a>(val: &'a Val, scratch: &'a mut String) -> &'a str {
    match val {
        Val::Str(s) => s.as_str(),
        Val::Bool(b) => {
            if *b {
                "true"
            } else {
                "false"
            }
        }
        Val::Closure(_) => "<closure>",
        Val::Null => "null",
        other => {
            scratch.clear();
            other.write_display_into(scratch);
            scratch.as_str()
        }
    }
}

pub(in crate::compose_rt) fn parse_hex_color(raw: &str) -> Result<Color, String> {
    let [r, g, b, a] = parse_compose_hex_color(raw).map_err(String::from)?;
    Ok(color_rgba(r, g, b, a as f32 / 255.0))
}

pub(in crate::compose_rt) fn hsv_to_color(h: f32, s: f32, v: f32, a: f32) -> Color {
    let [r, g, b, al] = compose_hsv_to_rgba(h, s, v, a);
    Color::rgba(r, g, b, al)
}
