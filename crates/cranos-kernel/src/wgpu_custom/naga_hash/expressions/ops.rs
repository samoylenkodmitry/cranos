use wgpu::naga::{
    BinaryOperator, DerivativeAxis, DerivativeControl, MathFunction, RelationalFunction,
    UnaryOperator,
};

pub(super) fn unary_op_tag(op: UnaryOperator) -> u8 {
    match op {
        UnaryOperator::Negate => 1,
        UnaryOperator::LogicalNot => 2,
        UnaryOperator::BitwiseNot => 3,
    }
}

pub(super) fn binary_op_tag(op: BinaryOperator) -> u8 {
    match op {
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
    }
}

pub(super) fn derivative_axis_tag(axis: DerivativeAxis) -> u8 {
    match axis {
        DerivativeAxis::X => 1,
        DerivativeAxis::Y => 2,
        DerivativeAxis::Width => 3,
    }
}

pub(super) fn derivative_ctrl_tag(ctrl: DerivativeControl) -> u8 {
    match ctrl {
        DerivativeControl::Coarse => 1,
        DerivativeControl::Fine => 2,
        DerivativeControl::None => 3,
    }
}

pub(super) fn relational_fn_tag(fun: RelationalFunction) -> u8 {
    match fun {
        RelationalFunction::All => 1,
        RelationalFunction::Any => 2,
        RelationalFunction::IsNan => 3,
        RelationalFunction::IsInf => 4,
    }
}

pub(super) fn math_fn_tag(fun: MathFunction) -> u8 {
    match fun {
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
    }
}
