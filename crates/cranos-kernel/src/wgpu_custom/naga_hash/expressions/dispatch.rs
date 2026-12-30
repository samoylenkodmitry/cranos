use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::{
    write_naga_access_index, write_naga_binary, write_naga_coop_load, write_naga_derivative,
    write_naga_math, write_naga_relational, write_naga_swizzle, write_naga_tagged_handle,
    write_naga_tagged_handle2, write_naga_tagged_handle3, write_naga_tagged_u32, write_naga_unary,
};
use cranos_runtime::shader_handles::CanonicalHasher;
use wgpu::naga::{CooperativeData, Expression, Handle, HitObjectQuery};

use super::super::types::{coop_role_tag, coop_size_u8, hash_scalar};
use super::image::{ImageSampleFields, hash_image_load, hash_image_query, hash_image_sample};
use super::literal::hash_literal;
use super::ops::{
    binary_op_tag, derivative_axis_tag, derivative_ctrl_tag, math_fn_tag, relational_fn_tag,
    unary_op_tag,
};

pub(in super::super) fn hash_expression(h: &mut CanonicalHasher, expr: &Expression) {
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
        } => hash_image_sample(
            h,
            ImageSampleFields {
                image: *image,
                sampler: *sampler,
                gather: *gather,
                coordinate: *coordinate,
                array_index: *array_index,
                offset: *offset,
                level: *level,
                depth_ref: *depth_ref,
                clamp_to_edge: *clamp_to_edge,
            },
        ),
        Expression::ImageLoad {
            image,
            coordinate,
            array_index,
            sample,
            level,
        } => hash_image_load(h, *image, *coordinate, *array_index, *sample, *level),
        Expression::ImageQuery { image, query } => hash_image_query(h, *image, query),
        Expression::Unary { op, expr } => write_naga_unary(h, unary_op_tag(*op), expr.index()),
        Expression::Binary { op, left, right } => {
            write_naga_binary(h, binary_op_tag(*op), left.index(), right.index());
        }
        Expression::Select {
            condition,
            accept,
            reject,
        } => write_naga_tagged_handle3(h, 19, condition.index(), accept.index(), reject.index()),
        Expression::Derivative { axis, ctrl, expr } => write_naga_derivative(
            h,
            derivative_axis_tag(*axis),
            derivative_ctrl_tag(*ctrl),
            expr.index(),
        ),
        Expression::Relational { fun, argument } => {
            write_naga_relational(h, relational_fn_tag(*fun), argument.index());
        }
        Expression::Math {
            fun,
            arg,
            arg1,
            arg2,
            arg3,
        } => write_naga_math(
            h,
            math_fn_tag(*fun),
            arg.index(),
            arg1.map(Handle::index),
            arg2.map(Handle::index),
            arg3.map(Handle::index),
        ),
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
