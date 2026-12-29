use naga::{
    Expression, Handle, Literal, Module, ScalarKind, SwizzleComponent, TypeInner, VectorSize,
};

#[derive(Clone, Copy, Debug)]
pub(super) enum Val {
    Void,
    Bool(bool),
    F32(f32),
    Vec2([f32; 2]),
    Vec3([f32; 3]),
    Vec4([f32; 4]),
}

impl Val {
    pub(super) fn as_f32(self) -> f32 {
        match self {
            Self::F32(x) => x,
            Self::Vec2(v) => v[0],
            Self::Vec3(v) => v[0],
            Self::Vec4(v) => v[0],
            Self::Bool(b) => {
                if b {
                    1.0
                } else {
                    0.0
                }
            }
            Self::Void => 0.0,
        }
    }

    pub(super) fn as_bool(self) -> bool {
        match self {
            Self::Bool(b) => b,
            Self::F32(x) => x != 0.0,
            _ => false,
        }
    }

    pub(super) fn as_vec4(self) -> [f32; 4] {
        match self {
            Self::Vec4(v) => v,
            Self::Vec3(v) => [v[0], v[1], v[2], 1.0],
            Self::Vec2(v) => [v[0], v[1], 0.0, 1.0],
            Self::F32(x) => [x, x, x, 1.0],
            Self::Bool(b) => {
                let x = if b { 1.0 } else { 0.0 };
                [x, x, x, 1.0]
            }
            Self::Void => [0.0, 0.0, 0.0, 1.0],
        }
    }

    pub(super) fn lanes(self) -> (usize, [f32; 4]) {
        match self {
            Self::F32(x) => (1, [x, x, x, x]),
            Self::Vec2(v) => (2, [v[0], v[1], 0.0, 0.0]),
            Self::Vec3(v) => (3, [v[0], v[1], v[2], 0.0]),
            Self::Vec4(v) => (4, v),
            Self::Bool(b) => {
                let x = if b { 1.0 } else { 0.0 };
                (1, [x, x, x, x])
            }
            Self::Void => (0, [0.0; 4]),
        }
    }

    pub(super) fn from_lanes(n: usize, v: [f32; 4]) -> Self {
        match n {
            1 => Self::F32(v[0]),
            2 => Self::Vec2([v[0], v[1]]),
            3 => Self::Vec3([v[0], v[1], v[2]]),
            4 => Self::Vec4(v),
            _ => Self::Void,
        }
    }

    pub(super) fn component(self, idx: usize) -> f32 {
        match self {
            Self::F32(x) => x,
            Self::Vec2(v) => v.get(idx).copied().unwrap_or(0.0),
            Self::Vec3(v) => v.get(idx).copied().unwrap_or(0.0),
            Self::Vec4(v) => v.get(idx).copied().unwrap_or(0.0),
            _ => 0.0,
        }
    }
}

pub(super) fn swizzle_idx(c: SwizzleComponent) -> usize {
    match c {
        SwizzleComponent::X => 0,
        SwizzleComponent::Y => 1,
        SwizzleComponent::Z => 2,
        SwizzleComponent::W => 3,
    }
}

pub(super) fn eval_literal(lit: Literal) -> Val {
    match lit {
        Literal::F32(x) => Val::F32(x),
        Literal::F64(x) => Val::F32(x as f32),
        Literal::U32(x) => Val::F32(x as f32),
        Literal::I32(x) => Val::F32(x as f32),
        Literal::U64(x) => Val::F32(x as f32),
        Literal::I64(x) => Val::F32(x as f32),
        Literal::Bool(b) => Val::Bool(b),
        Literal::AbstractInt(x) => Val::F32(x as f32),
        Literal::AbstractFloat(x) => Val::F32(x as f32),
        Literal::U16(x) => Val::F32(f32::from(x)),
        Literal::I16(x) => Val::F32(f32::from(x)),
        Literal::F16(x) => Val::F32(f32::from(x)),
    }
}

pub(super) fn zero_for_type(module: &Module, ty: Handle<naga::Type>) -> Val {
    match module.types[ty].inner {
        TypeInner::Scalar(s) if s.kind == ScalarKind::Bool => Val::Bool(false),
        TypeInner::Scalar(_) => Val::F32(0.0),
        TypeInner::Vector { size, .. } => match size {
            VectorSize::Bi => Val::Vec2([0.0; 2]),
            VectorSize::Tri => Val::Vec3([0.0; 3]),
            VectorSize::Quad => Val::Vec4([0.0; 4]),
        },
        _ => Val::F32(0.0),
    }
}

pub(super) fn eval_const_expr(module: &Module, h: Handle<Expression>, depth: usize) -> Val {
    if depth > 16 {
        return Val::Void;
    }
    match &module.global_expressions[h] {
        Expression::Literal(lit) => eval_literal(*lit),
        Expression::ZeroValue(ty) => zero_for_type(module, *ty),
        Expression::Splat { size, value } => {
            let x = eval_const_expr(module, *value, depth + 1).as_f32();
            match size {
                VectorSize::Bi => Val::Vec2([x, x]),
                VectorSize::Tri => Val::Vec3([x, x, x]),
                VectorSize::Quad => Val::Vec4([x, x, x, x]),
            }
        }
        Expression::Compose { components, .. } => {
            let mut buf = [0.0f32; 4];
            let mut n = 0usize;
            for &ch in components {
                let (cn, cv) = eval_const_expr(module, ch, depth + 1).lanes();
                for &lane in cv.iter().take(cn) {
                    if n < 4 {
                        buf[n] = lane;
                        n += 1;
                    }
                }
            }
            Val::from_lanes(n, buf)
        }
        Expression::Constant(c) => {
            let init = module.constants[*c].init;
            eval_const_expr(module, init, depth + 1)
        }
        _ => Val::Void,
    }
}
