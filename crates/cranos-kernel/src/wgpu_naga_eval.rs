use alloc::string::String;
use naga::{
    BinaryOperator, BuiltIn, Expression, Function, Handle, Literal, MathFunction, Module,
    ScalarKind, ShaderStage as NagaStage, Statement, SwizzleComponent, TypeInner, UnaryOperator,
    VectorSize,
};

const MAX_EXPRS: usize = 256;
const MAX_LOCALS: usize = 32;
const MAX_STEPS: usize = 512;

#[derive(Clone, Debug)]
pub(in crate::wgpu_custom) struct CompiledFragmentShadow {
    module: Module,
    entry_index: usize,
    entry: String,
    wgsl_source: String,
}

#[derive(Clone, Copy, Debug)]
enum Val {
    Void,
    Bool(bool),
    F32(f32),
    Vec2([f32; 2]),
    Vec3([f32; 3]),
    Vec4([f32; 4]),
}

impl Val {
    fn as_f32(self) -> f32 {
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

    fn as_bool(self) -> bool {
        match self {
            Self::Bool(b) => b,
            Self::F32(x) => x != 0.0,
            _ => false,
        }
    }

    fn as_vec4(self) -> [f32; 4] {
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

    fn lanes(self) -> (usize, [f32; 4]) {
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

    fn from_lanes(n: usize, v: [f32; 4]) -> Self {
        match n {
            1 => Self::F32(v[0]),
            2 => Self::Vec2([v[0], v[1]]),
            3 => Self::Vec3([v[0], v[1], v[2]]),
            4 => Self::Vec4(v),
            _ => Self::Void,
        }
    }

    fn component(self, idx: usize) -> f32 {
        match self {
            Self::F32(x) => x,
            Self::Vec2(v) => v.get(idx).copied().unwrap_or(0.0),
            Self::Vec3(v) => v.get(idx).copied().unwrap_or(0.0),
            Self::Vec4(v) => v.get(idx).copied().unwrap_or(0.0),
            _ => 0.0,
        }
    }
}

fn swizzle_idx(c: SwizzleComponent) -> usize {
    match c {
        SwizzleComponent::X => 0,
        SwizzleComponent::Y => 1,
        SwizzleComponent::Z => 2,
        SwizzleComponent::W => 3,
    }
}

fn eval_literal(lit: Literal) -> Val {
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

fn zero_for_type(module: &Module, ty: Handle<naga::Type>) -> Val {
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

fn eval_const_expr(module: &Module, h: Handle<Expression>, depth: usize) -> Val {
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

fn apply_binary(op: BinaryOperator, l: Val, r: Val) -> Val {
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

fn apply_math(fun: MathFunction, a: Val, b: Option<Val>, c: Option<Val>) -> Val {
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

struct PixelEval<'a> {
    module: &'a Module,
    func: &'a Function,
    pos: [f32; 4],
    uv: [f32; 2],
    exprs: [Val; MAX_EXPRS],
    expr_set: [bool; MAX_EXPRS],
    locals: [Val; MAX_LOCALS],
    steps: usize,
    ret: Option<Val>,
}

impl<'a> PixelEval<'a> {
    fn new(module: &'a Module, func: &'a Function, pos: [f32; 4], uv: [f32; 2]) -> Self {
        let mut locals = [Val::Void; MAX_LOCALS];
        for (h, lv) in func.local_variables.iter() {
            let idx = h.index();
            if idx < MAX_LOCALS {
                locals[idx] = match lv.init {
                    Some(init_h) => eval_const_expr(module, init_h, 0),
                    None => zero_for_type(module, lv.ty),
                };
            }
        }
        Self {
            module,
            func,
            pos,
            uv,
            exprs: [Val::Void; MAX_EXPRS],
            expr_set: [false; MAX_EXPRS],
            locals,
            steps: 0,
            ret: None,
        }
    }

    fn eval_expr(&mut self, h: Handle<Expression>) -> Val {
        let idx = h.index();
        if idx < MAX_EXPRS && self.expr_set[idx] {
            return self.exprs[idx];
        }
        let val = self.compute_expr(h);
        if idx < MAX_EXPRS {
            self.exprs[idx] = val;
            self.expr_set[idx] = true;
        }
        val
    }

    fn compute_expr(&mut self, h: Handle<Expression>) -> Val {
        if self.steps >= MAX_STEPS {
            return Val::Void;
        }
        self.steps += 1;
        match &self.func.expressions[h] {
            Expression::Literal(lit) => eval_literal(*lit),
            Expression::Constant(c) => {
                let init = self.module.constants[*c].init;
                eval_const_expr(self.module, init, 0)
            }
            Expression::ZeroValue(ty) => zero_for_type(self.module, *ty),
            Expression::FunctionArgument(arg_i) => {
                let arg = self.func.arguments.get(*arg_i as usize);
                match arg.and_then(|a| a.binding.as_ref()) {
                    Some(naga::Binding::BuiltIn(BuiltIn::Position { .. })) => Val::Vec4(self.pos),
                    Some(naga::Binding::Location { .. }) => {
                        match arg.map(|a| &self.module.types[a.ty].inner) {
                            Some(TypeInner::Vector {
                                size: VectorSize::Quad,
                                ..
                            }) => Val::Vec4([self.uv[0], self.uv[1], 0.0, 1.0]),
                            Some(TypeInner::Vector {
                                size: VectorSize::Tri,
                                ..
                            }) => Val::Vec3([self.uv[0], self.uv[1], 0.0]),
                            _ => Val::Vec2(self.uv),
                        }
                    }
                    _ => Val::Vec4(self.pos),
                }
            }
            Expression::Compose { components, .. } => {
                let mut buf = [0.0f32; 4];
                let mut n = 0usize;
                for &ch in components {
                    let (cn, cv) = self.eval_expr(ch).lanes();
                    for &lane in cv.iter().take(cn) {
                        if n < 4 {
                            buf[n] = lane;
                            n += 1;
                        }
                    }
                }
                Val::from_lanes(n, buf)
            }
            Expression::Splat { size, value } => {
                let x = self.eval_expr(*value).as_f32();
                match size {
                    VectorSize::Bi => Val::Vec2([x, x]),
                    VectorSize::Tri => Val::Vec3([x, x, x]),
                    VectorSize::Quad => Val::Vec4([x, x, x, x]),
                }
            }
            Expression::Swizzle {
                size,
                vector,
                pattern,
            } => {
                let base = self.eval_expr(*vector);
                let mut buf = [0.0f32; 4];
                let n = match size {
                    VectorSize::Bi => 2,
                    VectorSize::Tri => 3,
                    VectorSize::Quad => 4,
                };
                for i in 0..n {
                    buf[i] = base.component(swizzle_idx(pattern[i]));
                }
                Val::from_lanes(n, buf)
            }
            Expression::AccessIndex { base, index } => {
                let v = self.eval_expr(*base);
                Val::F32(v.component(*index as usize))
            }
            Expression::Unary { op, expr } => {
                let v = self.eval_expr(*expr);
                match op {
                    UnaryOperator::Negate => {
                        let (n, mut lanes) = v.lanes();
                        for slot in lanes.iter_mut().take(n) {
                            *slot = -*slot;
                        }
                        Val::from_lanes(n, lanes)
                    }
                    UnaryOperator::LogicalNot => Val::Bool(!v.as_bool()),
                    UnaryOperator::BitwiseNot => v,
                }
            }
            Expression::Binary { op, left, right } => {
                let l = self.eval_expr(*left);
                let r = self.eval_expr(*right);
                apply_binary(*op, l, r)
            }
            Expression::Select {
                condition,
                accept,
                reject,
            } => {
                if self.eval_expr(*condition).as_bool() {
                    self.eval_expr(*accept)
                } else {
                    self.eval_expr(*reject)
                }
            }
            Expression::As { expr, target } => {
                let v = self.eval_expr(*expr);
                match target.kind {
                    ScalarKind::Bool => Val::Bool(v.as_bool()),
                    ScalarKind::Sint | ScalarKind::Uint => {
                        let (n, mut lanes) = v.lanes();
                        for slot in lanes.iter_mut().take(n) {
                            *slot = slot.trunc();
                        }
                        Val::from_lanes(n, lanes)
                    }
                    _ => v,
                }
            }
            Expression::Math {
                fun,
                arg,
                arg1,
                arg2,
                ..
            } => {
                let a = self.eval_expr(*arg);
                let b = arg1.map(|h| self.eval_expr(h));
                let c = arg2.map(|h| self.eval_expr(h));
                apply_math(*fun, a, b, c)
            }
            Expression::Load { pointer } => match self.func.expressions[*pointer] {
                Expression::LocalVariable(lv) => self
                    .locals
                    .get(lv.index())
                    .copied()
                    .unwrap_or(Val::F32(0.0)),
                _ => Val::F32(0.0),
            },
            _ => Val::Void,
        }
    }

    fn exec_block(&mut self, block: &naga::Block) {
        for stmt in block.iter() {
            if self.ret.is_some() || self.steps >= MAX_STEPS {
                return;
            }
            self.steps += 1;
            match stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        let val = self.compute_expr(h);
                        let idx = h.index();
                        if idx < MAX_EXPRS {
                            self.exprs[idx] = val;
                            self.expr_set[idx] = true;
                        }
                    }
                }
                Statement::Block(inner) => self.exec_block(inner),
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    if self.eval_expr(*condition).as_bool() {
                        self.exec_block(accept);
                    } else {
                        self.exec_block(reject);
                    }
                }
                Statement::Store { pointer, value } => {
                    let val = self.eval_expr(*value);
                    if let Expression::LocalVariable(lv) = self.func.expressions[*pointer]
                        && lv.index() < MAX_LOCALS
                    {
                        self.locals[lv.index()] = val;
                    }
                }
                Statement::Return { value } => {
                    self.ret = Some(value.map_or(Val::Void, |h| self.eval_expr(h)));
                    return;
                }
                _ => {}
            }
        }
    }
}

impl CompiledFragmentShadow {
    pub(in crate::wgpu_custom) fn from_module(
        module: Module,
        entry: &str,
        wgsl_source: &str,
    ) -> Option<Self> {
        let entry_index = module
            .entry_points
            .iter()
            .position(|ep| ep.stage == NagaStage::Fragment && ep.name == entry)?;
        Some(Self {
            module,
            entry_index,
            entry: String::from(entry),
            wgsl_source: String::from(wgsl_source),
        })
    }

    pub(in crate::wgpu_custom) fn entry(&self) -> &str {
        &self.entry
    }

    pub(in crate::wgpu_custom) fn wgsl_source(&self) -> &str {
        &self.wgsl_source
    }

    pub(in crate::wgpu_custom) fn render_rgba8(
        &self,
        width: u32,
        height: u32,
        out_rgba: &mut [u8],
        pitch_bytes: usize,
    ) {
        let Some(ep) = self.module.entry_points.get(self.entry_index) else {
            return;
        };
        let inv_w = 1.0 / (width.max(1) as f32);
        let inv_h = 1.0 / (height.max(1) as f32);
        for py in 0..height {
            let row_off = (py as usize).saturating_mul(pitch_bytes);
            let fy = py as f32 + 0.5;
            let v = fy * inv_h;
            for px in 0..width {
                let fx = px as f32 + 0.5;
                let u = fx * inv_w;
                let mut eval =
                    PixelEval::new(&self.module, &ep.function, [fx, fy, 0.0, 1.0], [u, v]);
                eval.exec_block(&ep.function.body);
                let c = eval.ret.unwrap_or(Val::Void).as_vec4();
                let off = row_off + (px as usize) * 4;
                if let Some(dst) = out_rgba.get_mut(off..off + 4) {
                    dst[0] = (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    dst[1] = (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    dst[2] = (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    dst[3] = (c[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                }
            }
        }
    }
}
