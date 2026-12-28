use alloc::string::String;
use alloc::vec::Vec;

use cranpose::prelude::*;

use cranos_runtime::cranscript::{EffectDispatch, HostedEffectProvider, Val, format_hosted_denial};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    write_compose_cannot_call_method_into, write_compose_cannot_read_field_into,
    write_compose_unknown_field_into, write_compose_unknown_method_into,
    write_compose_unknown_ns_field_into, write_compose_unknown_ns_method_into,
};
use cranos_shell::theme::palette;

use super::super::store::{
    IDX_MASK, NS_ALIGNMENT, NS_ARRANGEMENT, NS_BRUSH, NS_COLOR, NS_MODIFIER, TAG_ANIM, TAG_COLOR,
    TAG_DRAW, TAG_MASK, TAG_MODIFIER, TAG_SCROLL, TAG_STATE, TAG_TEXT_STATE, color_rgba,
};
use super::backend::{ComposeHost, HostBackend, take_val_display};

impl HostedEffectProvider for ComposeHost<'_> {
    fn deny_unhandled(&self, name: &str) -> String {
        let rights = match &self.backend {
            HostBackend::Live(live) => &live.meta.rights,
            HostBackend::Headless(h) => h.host.rights(),
        };
        format_hosted_denial(name, rights)
    }

    fn resolve_global(&mut self, name: &str) -> Option<Val> {
        match name {
            "Modifier" => Some(Val::Opaque(NS_MODIFIER)),
            "Color" => Some(Val::Opaque(NS_COLOR)),
            "Brush" => Some(Val::Opaque(NS_BRUSH)),
            "Arrangement" => Some(Val::Opaque(NS_ARRANGEMENT)),
            "Alignment" => Some(Val::Opaque(NS_ALIGNMENT)),
            _ => None,
        }
    }

    fn read_field(&mut self, recv: Val, name: &str) -> Result<Val, String> {
        let id = recv.as_opaque().ok_or_else(|| {
            let mut err = String::with_capacity(28 + name.len());
            write_compose_cannot_read_field_into(&mut err, name);
            err
        })?;
        match id {
            NS_MODIFIER if name == "empty" => {
                Ok(self.arena.borrow_mut().push_mod(Modifier::empty()))
            }
            NS_COLOR => {
                let c = match name {
                    "white" => Color::from_rgb_u8(255, 255, 255),
                    "black" => Color::from_rgb_u8(0, 0, 0),
                    "transparent" => color_rgba(0, 0, 0, 0.0),
                    "red" => Color::from_rgb_u8(239, 68, 68),
                    "green" => Color::from_rgb_u8(34, 197, 94),
                    "blue" => Color::from_rgb_u8(59, 130, 246),
                    "cyan" => Color::from_rgb_u8(56, 189, 248),
                    "amber" => Color::from_rgb_u8(251, 191, 36),
                    "violet" => Color::from_rgb_u8(167, 139, 250),
                    "rose" => Color::from_rgb_u8(251, 113, 133),
                    "emerald" => Color::from_rgb_u8(52, 211, 153),
                    "slate" => Color::from_rgb_u8(148, 163, 184),
                    "label" => palette().label,
                    "secondary" => palette().label_secondary,
                    "card" => palette().group,
                    "line" => palette().separator,
                    "control" => palette().control,
                    "accent" => palette().accent,
                    _ => {
                        let mut err = String::with_capacity(20 + name.len());
                        write_compose_unknown_ns_field_into(&mut err, "Color", name);
                        return Err(err);
                    }
                };
                Ok(self.arena.borrow_mut().push_color(c))
            }
            NS_ARRANGEMENT => {
                let arr = match name {
                    "start" | "top" => LinearArrangement::Start,
                    "end" | "bottom" => LinearArrangement::End,
                    "center" => LinearArrangement::Center,
                    "space_between" => LinearArrangement::SpaceBetween,
                    "space_around" => LinearArrangement::SpaceAround,
                    "space_evenly" => LinearArrangement::SpaceEvenly,
                    _ => {
                        let mut err = String::with_capacity(24 + name.len());
                        write_compose_unknown_ns_field_into(&mut err, "Arrangement", name);
                        return Err(err);
                    }
                };
                Ok(self.arena.borrow_mut().push_arr(arr))
            }
            NS_ALIGNMENT => {
                let al = match name {
                    "top_start" => Alignment::TOP_START,
                    "top_center" => Alignment::TOP_CENTER,
                    "top_end" => Alignment::TOP_END,
                    "center_start" => Alignment::CENTER_START,
                    "center" => Alignment::CENTER,
                    "center_end" => Alignment::CENTER_END,
                    "bottom_start" => Alignment::BOTTOM_START,
                    "bottom_center" => Alignment::BOTTOM_CENTER,
                    "bottom_end" => Alignment::BOTTOM_END,
                    "start" => Alignment::new(HorizontalAlignment::Start, VerticalAlignment::Top),
                    "center_horizontally" => Alignment::new(
                        HorizontalAlignment::CenterHorizontally,
                        VerticalAlignment::Top,
                    ),
                    "end" => Alignment::new(HorizontalAlignment::End, VerticalAlignment::Top),
                    "top" => Alignment::new(HorizontalAlignment::Start, VerticalAlignment::Top),
                    "center_vertically" => Alignment::new(
                        HorizontalAlignment::Start,
                        VerticalAlignment::CenterVertically,
                    ),
                    "bottom" => {
                        Alignment::new(HorizontalAlignment::Start, VerticalAlignment::Bottom)
                    }
                    _ => {
                        let mut err = String::with_capacity(24 + name.len());
                        write_compose_unknown_ns_field_into(&mut err, "Alignment", name);
                        return Err(err);
                    }
                };
                Ok(self.arena.borrow_mut().push_align(al))
            }
            x if (x & TAG_MASK) == TAG_STATE && name == "value" => {
                Ok(self.state_get((x & IDX_MASK) as usize))
            }
            x if (x & TAG_MASK) == TAG_ANIM && name == "value" => {
                Ok(Val::Float(self.anim_value((x & IDX_MASK) as usize)))
            }
            x if (x & TAG_MASK) == TAG_DRAW && name == "width" => {
                Ok(Val::Float(self.arena.borrow().draw_size.width as f64))
            }
            x if (x & TAG_MASK) == TAG_DRAW && name == "height" => {
                Ok(Val::Float(self.arena.borrow().draw_size.height as f64))
            }
            _ => {
                let mut err = String::with_capacity(24 + name.len());
                write_compose_unknown_field_into(&mut err, name);
                Err(err)
            }
        }
    }

    fn call_method(&mut self, recv: Val, name: &str, args: Vec<Val>) -> Result<Val, String> {
        let id = recv.as_opaque().ok_or_else(|| {
            let mut err = String::with_capacity(28 + name.len());
            write_compose_cannot_call_method_into(&mut err, name);
            err
        })?;
        match id {
            NS_MODIFIER => self.apply_modifier(Modifier::empty(), name, args),
            NS_COLOR => self.eval_color_method(name, args),
            NS_BRUSH => self.eval_brush_method(name, args),
            NS_ARRANGEMENT if name == "spaced_by" => {
                let dp = args.first().ok_or("Arrangement.spaced_by(dp)")?.as_f32()?;
                Ok(self
                    .arena
                    .borrow_mut()
                    .push_arr(LinearArrangement::SpacedBy(dp)))
            }
            x if (x & TAG_MASK) == TAG_MODIFIER => {
                let base = self
                    .arena
                    .borrow()
                    .get_mod(&recv)
                    .ok_or("invalid Modifier")?;
                self.apply_modifier(base, name, args)
            }
            x if (x & TAG_MASK) == TAG_COLOR && name == "alpha" => {
                let c = self
                    .arena
                    .borrow()
                    .get_color(&recv)
                    .ok_or("invalid Color")?;
                let a = args
                    .first()
                    .ok_or("color.alpha(a)")?
                    .as_f32()?
                    .clamp(0.0, 1.0);
                Ok(self.arena.borrow_mut().push_color(c.with_alpha(a)))
            }
            x if (x & TAG_MASK) == TAG_STATE => {
                let idx = (x & IDX_MASK) as usize;
                match name {
                    "get" => Ok(self.state_get(idx)),
                    "set" => {
                        let v = args.into_iter().next().unwrap_or(Val::Null);
                        self.state_set(idx, v);
                        Ok(Val::Null)
                    }
                    _ => {
                        let mut err = String::with_capacity(20 + name.len());
                        write_compose_unknown_ns_method_into(&mut err, "State", name);
                        Err(err)
                    }
                }
            }
            x if (x & TAG_MASK) == TAG_ANIM => {
                let idx = (x & IDX_MASK) as usize;
                match name {
                    "value" => Ok(Val::Float(self.anim_value(idx))),
                    "target" => Ok(Val::Float(self.anim_target(idx))),
                    "is_running" => Ok(Val::Bool(self.anim_running(idx))),
                    "snap_to" => {
                        let v = args.first().ok_or("animatable.snap_to(v)")?.as_f32()?;
                        self.anim_snap(idx, v);
                        Ok(Val::Null)
                    }
                    "animate_to" => {
                        let target = args
                            .first()
                            .ok_or("animatable.animate_to(target, spec?)")?
                            .as_f32()?;
                        let spec = args
                            .get(1)
                            .and_then(|v| self.arena.borrow().get_spec(v))
                            .unwrap_or_default();
                        self.anim_to(idx, target, spec)?;
                        Ok(Val::Null)
                    }
                    _ => {
                        let mut err = String::with_capacity(24 + name.len());
                        write_compose_unknown_ns_method_into(&mut err, "Animatable", name);
                        Err(err)
                    }
                }
            }
            x if (x & TAG_MASK) == TAG_SCROLL => {
                let idx = (x & IDX_MASK) as usize;
                match name {
                    "value" => self.scroll_get(idx).map(Val::Float),
                    "scroll_to" => {
                        let px = args.first().ok_or("scroll.scroll_to(px)")?.as_f32()?;
                        self.scroll_set(idx, px)?;
                        Ok(Val::Null)
                    }
                    _ => {
                        let mut err = String::with_capacity(24 + name.len());
                        write_compose_unknown_ns_method_into(&mut err, "ScrollState", name);
                        Err(err)
                    }
                }
            }
            x if (x & TAG_MASK) == TAG_TEXT_STATE => {
                let idx = (x & IDX_MASK) as usize;
                match name {
                    "text" => self.text_get(idx).map(Val::Str),
                    "set" => {
                        let txt = args
                            .into_iter()
                            .next()
                            .map(take_val_display)
                            .unwrap_or_default();
                        self.text_set(idx, txt)?;
                        Ok(Val::Null)
                    }
                    _ => {
                        let mut err = String::with_capacity(28 + name.len());
                        write_compose_unknown_ns_method_into(&mut err, "TextFieldState", name);
                        Err(err)
                    }
                }
            }
            x if (x & TAG_MASK) == TAG_DRAW => self.eval_draw_method(name, args),
            _ => {
                let mut err = String::with_capacity(24 + name.len());
                write_compose_unknown_method_into(&mut err, name);
                Err(err)
            }
        }
    }

    fn call_effect(&mut self, name: &str, args: &mut Vec<Val>) -> EffectDispatch {
        match self.eval_effect(name, args) {
            Some(res) => EffectDispatch::Handled(res),
            None => EffectDispatch::NotAnEffect,
        }
    }
}
