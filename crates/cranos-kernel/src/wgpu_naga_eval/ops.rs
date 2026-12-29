use naga::{BinaryOperator, MathFunction};

use super::val::Val;

pub(super) fn apply_binary(op: BinaryOperator, l: Val, r: Val) -> Val {
    let (ln, lv) = l.lanes();
    let (rn, rv) = r.lanes();
    let n = ln.max(rn).max(1);
    let get_l = |i: usize| if ln <= 1 { lv[0] } else { lv[i] };
    let get_r = |i: usize| if rn <= 1 { rv[0] } else { rv[i] };
    match op {
        BinaryOperator::Equal => Val::Bool(get_l(0) == get_r(0)),
        BinaryOperator::NotEqual => Val::Bool(get_l(0) != get_r(0)),
        BinaryOperator::Less => Val::Bool(get_l(0) < get_r(0)),
        BinaryOperator::LessEqual => Val::Bool(get_l(0) <= get_r(0)),
        BinaryOperator::Greater => Val::Bool(get_l(0) > get_r(0)),
        BinaryOperator::GreaterEqual => Val::Bool(get_l(0) >= get_r(0)),
        BinaryOperator::LogicalAnd => Val::Bool(l.as_bool() && r.as_bool()),
        BinaryOperator::LogicalOr => Val::Bool(l.as_bool() || r.as_bool()),
        _ => {
            let mut out = [0.0f32; 4];
            for (i, slot) in out.iter_mut().enumerate().take(n) {
                let a = get_l(i);
                let b = get_r(i);
                *slot = match op {
                    BinaryOperator::Add => a + b,
                    BinaryOperator::Subtract => a - b,
                    BinaryOperator::Multiply => a * b,
                    BinaryOperator::Divide => {
                        if b == 0.0 {
                            0.0
                        } else {
                            a / b
                        }
                    }
                    BinaryOperator::Modulo => {
                        if b == 0.0 {
                            0.0
                        } else {
                            a % b
                        }
                    }
                    _ => 0.0,
                };
            }
            Val::from_lanes(n, out)
        }
    }
}

pub(super) fn apply_math(fun: MathFunction, a: Val, b: Option<Val>, c: Option<Val>) -> Val {
    let (an, av) = a.lanes();
    match fun {
        MathFunction::Dot => {
            let bv = b.map_or([0.0; 4], |v| v.lanes().1);
            let mut sum = 0.0f32;
            for i in 0..an {
                sum += av[i] * bv[i];
            }
            Val::F32(sum)
        }
        MathFunction::Length => {
            let mut sum = 0.0f32;
            for &x in av.iter().take(an) {
                sum += x * x;
            }
            Val::F32(sum.sqrt())
        }
        MathFunction::Distance => {
            let bv = b.map_or([0.0; 4], |v| v.lanes().1);
            let mut sum = 0.0f32;
            for i in 0..an {
                let d = av[i] - bv[i];
                sum += d * d;
            }
            Val::F32(sum.sqrt())
        }
        MathFunction::Normalize => {
            let mut sum = 0.0f32;
            for &x in av.iter().take(an) {
                sum += x * x;
            }
            let len = sum.sqrt();
            let mut out = [0.0f32; 4];
            if len > 0.0 {
                for i in 0..an {
                    out[i] = av[i] / len;
                }
            }
            Val::from_lanes(an, out)
        }
        _ => {
            let (bn, bv) = b.map_or((0, [0.0; 4]), Val::lanes);
            let (cn, cv) = c.map_or((0, [0.0; 4]), Val::lanes);
            let n = an.max(bn).max(cn).max(1);
            let ga = |i: usize| if an <= 1 { av[0] } else { av[i] };
            let gb = |i: usize| if bn <= 1 { bv[0] } else { bv[i] };
            let gc = |i: usize| if cn <= 1 { cv[0] } else { cv[i] };
            let mut out = [0.0f32; 4];
            for (i, slot) in out.iter_mut().enumerate().take(n) {
                let x = ga(i);
                let y = gb(i);
                let z = gc(i);
                *slot = match fun {
                    MathFunction::Abs => x.abs(),
                    MathFunction::Min => x.min(y),
                    MathFunction::Max => x.max(y),
                    MathFunction::Clamp => x.clamp(y, z),
                    MathFunction::Saturate => x.clamp(0.0, 1.0),
                    MathFunction::Mix => x + (y - x) * z,
                    MathFunction::Step => {
                        if y < x {
                            0.0
                        } else {
                            1.0
                        }
                    }
                    MathFunction::SmoothStep => {
                        let denom = y - x;
                        let t = if denom == 0.0 {
                            0.0
                        } else {
                            ((z - x) / denom).clamp(0.0, 1.0)
                        };
                        t * t * (3.0 - 2.0 * t)
                    }
                    MathFunction::Floor => x.floor(),
                    MathFunction::Ceil => x.ceil(),
                    MathFunction::Round => x.round(),
                    MathFunction::Fract => x - x.floor(),
                    MathFunction::Sqrt => x.max(0.0).sqrt(),
                    MathFunction::InverseSqrt => {
                        let s = x.max(1e-12).sqrt();
                        1.0 / s
                    }
                    MathFunction::Sin => x.sin(),
                    MathFunction::Cos => x.cos(),
                    MathFunction::Pow => x.powf(y),
                    _ => x,
                };
            }
            Val::from_lanes(n, out)
        }
    }
}
