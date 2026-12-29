use alloc::vec::Vec;

use cranpose::{CornerRadii, DrawScope, Stroke, prelude::*};

#[derive(Clone)]
pub(in crate::compose_rt) enum ScriptDrawOp {
    Content,
    Rect(Rect, Brush),
    RoundRect(Rect, f32, Brush),
    StrokeRect(Rect, f32, Brush),
    StrokeRoundRect(Rect, f32, f32, Brush),
    Circle(Point, f32, Brush),
    StrokeCircle(Point, f32, f32, Brush),
    Line(Point, Point, f32, Brush),
}

pub(in crate::compose_rt) fn replay_draw_ops(
    ops: &mut Vec<ScriptDrawOp>,
    scope: &mut dyn DrawScope,
) {
    for op in ops.drain(..) {
        match op {
            ScriptDrawOp::Content => scope.draw_content(),
            ScriptDrawOp::Rect(r, b) => scope.draw_rect_at(r, b),
            ScriptDrawOp::RoundRect(r, rad, b) => {
                scope.draw_round_rect_at(r, b, CornerRadii::uniform(rad));
            }
            ScriptDrawOp::StrokeRect(r, w, b) => scope.draw_rect_at_stroked(r, b, Stroke::new(w)),
            ScriptDrawOp::StrokeRoundRect(r, rad, w, b) => {
                scope.draw_round_rect_at_stroked(r, b, CornerRadii::uniform(rad), Stroke::new(w));
            }
            ScriptDrawOp::Circle(c, rad, b) => scope.draw_circle(b, c, rad),
            ScriptDrawOp::StrokeCircle(c, rad, w, b) => {
                scope.draw_circle_stroked(b, c, rad, Stroke::new(w));
            }
            ScriptDrawOp::Line(a, b, w, br) => scope.draw_line(br, a, b, Stroke::new(w)),
        }
    }
}
