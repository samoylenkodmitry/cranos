use cranos_runtime::kernel_naga_net_input_pal_hotpath::write_naga_f16_bits;
use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::{
    write_naga_access_index, write_naga_binary, write_naga_coop_load, write_naga_derivative,
    write_naga_literal_bool, write_naga_math, write_naga_relational, write_naga_swizzle,
    write_naga_tagged_handle, write_naga_tagged_handle2, write_naga_tagged_handle3,
    write_naga_tagged_u32, write_naga_unary,
};
use cranos_runtime::shader_handles::CanonicalHasher;
use wgpu::naga::{
    BinaryOperator, CooperativeData, DerivativeAxis, DerivativeControl, Expression, Handle,
    HitObjectQuery, ImageQuery, Literal, MathFunction, RelationalFunction, SampleLevel,
    SwizzleComponent, UnaryOperator,
};

use super::types::{coop_role_tag, coop_size_u8, hash_scalar};

fn hash_literal(h: &mut CanonicalHasher, lit: Literal) {
    match lit {
        Literal::F64(v) => {
            h.write_tag(1);
            h.write_f64(v);
        }
        Literal::F32(v) => {
            h.write_tag(2);
            h.write_f32(v);
        }
        Literal::F16(v) => write_naga_f16_bits(h, v.is_nan(), v.to_bits()),
        Literal::U16(v) => {
            h.write_tag(4);
            h.write_u16(v);
        }
        Literal::I16(v) => {
            h.write_tag(5);
            h.write_i16(v);
        }
        Literal::U32(v) => {
            h.write_tag(6);
            h.write_u32(v);
        }
        Literal::I32(v) => {
            h.write_tag(7);
            h.write_i32(v);
        }
        Literal::U64(v) => {
            h.write_tag(8);
            h.write_u64(v);
        }
        Literal::I64(v) => {
            h.write_tag(9);
            h.write_i64(v);
        }
        Literal::Bool(v) => write_naga_literal_bool(h, v),
        Literal::AbstractInt(v) => {
            h.write_tag(11);
            h.write_i64(v);
        }
        Literal::AbstractFloat(v) => {
            h.write_tag(12);
            h.write_f64(v);
        }
    }
}

pub(super) fn hash_expression(h: &mut CanonicalHasher, expr: &Expression) {
    match expr {
        Expression::Literal(lit) => {
            h.write_tag(1);
            hash_literal(h, *lit);
        }
        Expression::Constant(c) => write_naga_tagged_handle(h, 2, c.index()),
        Expression::Override(o) => write_naga_tagged_handle(h, 3, o.index()),
        Expression::ZeroValue(ty) => write_naga_tagged_handle(h, 4, ty.index()),
        Expression::Compose { ty, components } => {
            h.write_tag(5);
            h.write_handle(ty.index());
            h.write_len(components.len());
            for c in components {
                h.write_handle(c.index());
            }
        }
        Expression::Access { base, index } => {
            write_naga_tagged_handle2(h, 6, base.index(), index.index());
        }
        Expression::AccessIndex { base, index } => write_naga_access_index(h, base.index(), *index),
        Expression::Splat { size, value } => {
            h.write_tag(8);
            h.write_u8(*size as u8);
            h.write_handle(value.index());
        }
        Expression::Swizzle {
            size,
            vector,
            pattern,
        } => {
            write_naga_swizzle(h, *size as u8, vector.index(), pattern.map(|c| c as u8));
        }
        Expression::FunctionArgument(idx) => write_naga_tagged_u32(h, 10, *idx),
        Expression::GlobalVariable(gv) => write_naga_tagged_handle(h, 11, gv.index()),
        Expression::LocalVariable(lv) => write_naga_tagged_handle(h, 12, lv.index()),
        Expression::Load { pointer } => write_naga_tagged_handle(h, 13, pointer.index()),
        Expression::ImageSample {
            image,
            sampler,
            gather,
            coordinate,
            array_index,
            offset,
            level,
            depth_ref,
            clamp_to_edge,
        } => {
            h.write_tag(14);
            h.write_handle(image.index());
            h.write_handle(sampler.index());
            match gather {
                Some(SwizzleComponent::X) => h.write_u8(1),
                Some(SwizzleComponent::Y) => h.write_u8(2),
                Some(SwizzleComponent::Z) => h.write_u8(3),
                Some(SwizzleComponent::W) => h.write_u8(4),
                None => h.write_u8(0),
            }
            h.write_handle(coordinate.index());
            h.write_opt_handle(array_index.map(Handle::index));
            h.write_opt_handle(offset.map(Handle::index));
            match *level {
                SampleLevel::Auto => h.write_tag(1),
                SampleLevel::Zero => h.write_tag(2),
                SampleLevel::Exact(e) => {
                    h.write_tag(3);
                    h.write_handle(e.index());
                }
                SampleLevel::Bias(e) => {
                    h.write_tag(4);
                    h.write_handle(e.index());
                }
                SampleLevel::Gradient { x, y } => {
                    h.write_tag(5);
                    h.write_handle(x.index());
                    h.write_handle(y.index());
                }
            }
            h.write_opt_handle(depth_ref.map(Handle::index));
            h.write_bool(*clamp_to_edge);
        }
        Expression::ImageLoad {
            image,
            coordinate,
            array_index,
            sample,
            level,
        } => {
            h.write_tag(15);
            h.write_handle(image.index());
            h.write_handle(coordinate.index());
            h.write_opt_handle(array_index.map(Handle::index));
            h.write_opt_handle(sample.map(Handle::index));
            h.write_opt_handle(level.map(Handle::index));
        }
        Expression::ImageQuery { image, query } => {
            h.write_tag(16);
            h.write_handle(image.index());
            match query {
                ImageQuery::Size { level } => {
                    h.write_tag(1);
                    h.write_opt_handle(level.map(Handle::index));
                }
                ImageQuery::NumLevels => h.write_tag(2),
                ImageQuery::NumLayers => h.write_tag(3),
                ImageQuery::NumSamples => h.write_tag(4),
            }
        }
        Expression::Unary { op, expr } => {
            let op_tag = match op {
                UnaryOperator::Negate => 1,
                UnaryOperator::LogicalNot => 2,
                UnaryOperator::BitwiseNot => 3,
            };
            write_naga_unary(h, op_tag, expr.index());
        }
        Expression::Binary { op, left, right } => {
            let op_tag = match op {
                BinaryOperator::Add => 1,
                BinaryOperator::Subtract => 2,
                BinaryOperator::Multiply => 3,
                BinaryOperator::Divide => 4,
                BinaryOperator::Modulo => 5,
                BinaryOperator::Equal => 6,
                BinaryOperator::NotEqual => 7,
                BinaryOperator::Less => 8,
                BinaryOperator::LessEqual => 9,
                BinaryOperator::Greater => 10,
                BinaryOperator::GreaterEqual => 11,
                BinaryOperator::And => 12,
                BinaryOperator::ExclusiveOr => 13,
                BinaryOperator::InclusiveOr => 14,
                BinaryOperator::LogicalAnd => 15,
                BinaryOperator::LogicalOr => 16,
                BinaryOperator::ShiftLeft => 17,
                BinaryOperator::ShiftRight => 18,
            };
            write_naga_binary(h, op_tag, left.index(), right.index());
        }
        Expression::Select {
            condition,
            accept,
            reject,
        } => write_naga_tagged_handle3(h, 19, condition.index(), accept.index(), reject.index()),
        Expression::Derivative { axis, ctrl, expr } => {
            let axis_tag = match axis {
                DerivativeAxis::X => 1,
                DerivativeAxis::Y => 2,
                DerivativeAxis::Width => 3,
            };
            let ctrl_tag = match ctrl {
                DerivativeControl::Coarse => 1,
                DerivativeControl::Fine => 2,
                DerivativeControl::None => 3,
            };
            write_naga_derivative(h, axis_tag, ctrl_tag, expr.index());
        }
        Expression::Relational { fun, argument } => {
            let fun_tag = match fun {
                RelationalFunction::All => 1,
                RelationalFunction::Any => 2,
                RelationalFunction::IsNan => 3,
                RelationalFunction::IsInf => 4,
            };
            write_naga_relational(h, fun_tag, argument.index());
        }
        Expression::Math {
            fun,
            arg,
            arg1,
            arg2,
            arg3,
        } => {
            let fun_tag = match fun {
                MathFunction::Abs => 1,
                MathFunction::Min => 2,
                MathFunction::Max => 3,
                MathFunction::Clamp => 4,
                MathFunction::Saturate => 5,
                MathFunction::Cos => 6,
                MathFunction::Cosh => 7,
                MathFunction::Sin => 8,
                MathFunction::Sinh => 9,
                MathFunction::Tan => 10,
                MathFunction::Tanh => 11,
                MathFunction::Acos => 12,
                MathFunction::Asin => 13,
                MathFunction::Atan => 14,
                MathFunction::Atan2 => 15,
                MathFunction::Asinh => 16,
                MathFunction::Acosh => 17,
                MathFunction::Atanh => 18,
                MathFunction::Radians => 19,
                MathFunction::Degrees => 20,
                MathFunction::Ceil => 21,
                MathFunction::Floor => 22,
                MathFunction::Round => 23,
                MathFunction::Fract => 24,
                MathFunction::Trunc => 25,
                MathFunction::Modf => 26,
                MathFunction::Frexp => 27,
                MathFunction::Ldexp => 28,
                MathFunction::Exp => 29,
                MathFunction::Exp2 => 30,
                MathFunction::Log => 31,
                MathFunction::Log2 => 32,
                MathFunction::Pow => 33,
                MathFunction::Dot => 34,
                MathFunction::Dot4I8Packed => 35,
                MathFunction::Dot4U8Packed => 36,
                MathFunction::Outer => 37,
                MathFunction::Cross => 38,
                MathFunction::Distance => 39,
                MathFunction::Length => 40,
                MathFunction::Normalize => 41,
                MathFunction::FaceForward => 42,
                MathFunction::Reflect => 43,
                MathFunction::Refract => 44,
                MathFunction::Sign => 45,
                MathFunction::Fma => 46,
                MathFunction::Mix => 47,
                MathFunction::Step => 48,
                MathFunction::SmoothStep => 49,
                MathFunction::Sqrt => 50,
                MathFunction::InverseSqrt => 51,
                MathFunction::Inverse => 52,
                MathFunction::Transpose => 53,
                MathFunction::Determinant => 54,
                MathFunction::QuantizeToF16 => 55,
                MathFunction::CountTrailingZeros => 56,
                MathFunction::CountLeadingZeros => 57,
                MathFunction::CountOneBits => 58,
                MathFunction::ReverseBits => 59,
                MathFunction::ExtractBits => 60,
                MathFunction::InsertBits => 61,
                MathFunction::FirstTrailingBit => 62,
                MathFunction::FirstLeadingBit => 63,
                MathFunction::Pack4x8snorm => 64,
                MathFunction::Pack4x8unorm => 65,
                MathFunction::Pack2x16snorm => 66,
                MathFunction::Pack2x16unorm => 67,
                MathFunction::Pack2x16float => 68,
                MathFunction::Pack4xI8 => 69,
                MathFunction::Pack4xU8 => 70,
                MathFunction::Pack4xI8Clamp => 71,
                MathFunction::Pack4xU8Clamp => 72,
                MathFunction::Unpack4x8snorm => 73,
                MathFunction::Unpack4x8unorm => 74,
                MathFunction::Unpack2x16snorm => 75,
                MathFunction::Unpack2x16unorm => 76,
                MathFunction::Unpack2x16float => 77,
                MathFunction::Unpack4xI8 => 78,
                MathFunction::Unpack4xU8 => 79,
            };
            write_naga_math(
                h,
                fun_tag,
                arg.index(),
                arg1.map(Handle::index),
                arg2.map(Handle::index),
                arg3.map(Handle::index),
            );
        }
        Expression::As { expr, target } => {
            h.write_tag(23);
            h.write_handle(expr.index());
            hash_scalar(h, *target);
        }
        Expression::Bitcast { expr, ty } => {
            write_naga_tagged_handle2(h, 24, expr.index(), ty.index());
        }
        Expression::CallResult(f) => write_naga_tagged_handle(h, 25, f.index()),
        Expression::AtomicResult { ty, comparison } => {
            h.write_tag(26);
            h.write_handle(ty.index());
            h.write_bool(*comparison);
        }
        Expression::WorkGroupUniformLoadResult { ty } => {
            write_naga_tagged_handle(h, 27, ty.index())
        }
        Expression::ArrayLength(e) => write_naga_tagged_handle(h, 28, e.index()),
        Expression::RayQueryVertexPositions { query, committed } => {
            h.write_tag(29);
            h.write_handle(query.index());
            h.write_bool(*committed);
        }
        Expression::RayQueryProceedResult => h.write_tag(30),
        Expression::RayQueryGetIntersection { query, committed } => {
            h.write_tag(31);
            h.write_handle(query.index());
            h.write_bool(*committed);
        }
        Expression::HitObjectQuery { hit_object, query } => {
            h.write_tag(32);
            h.write_handle(hit_object.index());
            h.write_tag(match query {
                HitObjectQuery::IsEmpty => 1,
                HitObjectQuery::IsHit => 2,
                HitObjectQuery::IsMiss => 3,
                HitObjectQuery::Intersection => 4,
            });
        }
        Expression::SubgroupBallotResult => h.write_tag(33),
        Expression::SubgroupOperationResult { ty } => write_naga_tagged_handle(h, 34, ty.index()),
        Expression::CooperativeLoad {
            columns,
            rows,
            role,
            data:
                CooperativeData {
                    pointer,
                    stride,
                    row_major,
                },
        } => write_naga_coop_load(
            h,
            coop_size_u8(*columns),
            coop_size_u8(*rows),
            coop_role_tag(*role),
            pointer.index(),
            stride.index(),
            *row_major,
        ),
        Expression::CooperativeMultiplyAdd { a, b, c } => {
            write_naga_tagged_handle3(h, 36, a.index(), b.index(), c.index());
        }
    }
}
