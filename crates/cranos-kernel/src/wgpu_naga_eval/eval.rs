use naga::{
    BuiltIn, Expression, Function, Handle, Module, ScalarKind, Statement, TypeInner, UnaryOperator,
    VectorSize,
};

use super::ops::{apply_binary, apply_math};
use super::val::{Val, eval_const_expr, eval_literal, swizzle_idx, zero_for_type};

const MAX_EXPRS: usize = 256;
const MAX_LOCALS: usize = 32;
const MAX_STEPS: usize = 512;

pub(super) struct PixelEval<'a> {
    module: &'a Module,
    func: &'a Function,
    pos: [f32; 4],
    uv: [f32; 2],
    exprs: [Val; MAX_EXPRS],
    expr_set: [bool; MAX_EXPRS],
    locals: [Val; MAX_LOCALS],
    steps: usize,
    pub(super) ret: Option<Val>,
}

impl<'a> PixelEval<'a> {
    pub(super) fn new(module: &'a Module, func: &'a Function, pos: [f32; 4], uv: [f32; 2]) -> Self {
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

    pub(super) fn exec_block(&mut self, block: &naga::Block) {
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
