// ---------------------------------------------------------------------------
// C libm math ABI symbols backed by pure-Rust `libm` (no libc needed!)
// ---------------------------------------------------------------------------

macro_rules! export_math_f32_1 {
    ($($c_name:ident => $libm_fn:ident),* $(,)?) => {
        $(
            #[unsafe(no_mangle)]
            pub extern "C" fn $c_name(x: f32) -> f32 {
                libm::$libm_fn(x)
            }
        )*
    };
}

macro_rules! export_math_f32_2 {
    ($($c_name:ident => $libm_fn:ident),* $(,)?) => {
        $(
            #[unsafe(no_mangle)]
            pub extern "C" fn $c_name(x: f32, y: f32) -> f32 {
                libm::$libm_fn(x, y)
            }
        )*
    };
}

macro_rules! export_math_f64_1 {
    ($($c_name:ident => $libm_fn:ident),* $(,)?) => {
        $(
            #[unsafe(no_mangle)]
            pub extern "C" fn $c_name(x: f64) -> f64 {
                libm::$libm_fn(x)
            }
        )*
    };
}

macro_rules! export_math_f64_2 {
    ($($c_name:ident => $libm_fn:ident),* $(,)?) => {
        $(
            #[unsafe(no_mangle)]
            pub extern "C" fn $c_name(x: f64, y: f64) -> f64 {
                libm::$libm_fn(x, y)
            }
        )*
    };
}

export_math_f32_1!(
    sqrtf => sqrtf,
    floorf => floorf,
    ceilf => ceilf,
    roundf => roundf,
    roundevenf => rintf,
    rintf => rintf,
    truncf => truncf,
    fabsf => fabsf,
    sinf => sinf,
    cosf => cosf,
    tanf => tanf,
    asinf => asinf,
    acosf => acosf,
    atanf => atanf,
    sinhf => sinhf,
    coshf => coshf,
    tanhf => tanhf,
    expf => expf,
    exp2f => exp2f,
    expm1f => expm1f,
    logf => logf,
    log2f => log2f,
    log10f => log10f,
    log1pf => log1pf,
    cbrtf => cbrtf,
);

export_math_f32_2!(
    powf => powf,
    atan2f => atan2f,
    fmodf => fmodf,
    hypotf => hypotf,
    copysignf => copysignf,
    fminf => fminf,
    fmaxf => fmaxf,
);

export_math_f64_1!(
    sqrt => sqrt,
    floor => floor,
    ceil => ceil,
    round => round,
    roundeven => rint,
    rint => rint,
    trunc => trunc,
    fabs => fabs,
    sin => sin,
    cos => cos,
    tan => tan,
    asin => asin,
    acos => acos,
    atan => atan,
    sinh => sinh,
    cosh => cosh,
    tanh => tanh,
    exp => exp,
    exp2 => exp2,
    expm1 => expm1,
    log => log,
    log2 => log2,
    log10 => log10,
    log1p => log1p,
    cbrt => cbrt,
);

export_math_f64_2!(
    pow => pow,
    atan2 => atan2,
    fmod => fmod,
    hypot => hypot,
    copysign => copysign,
    fmin => fmin,
    fmax => fmax,
);

#[unsafe(no_mangle)]
pub extern "C" fn fmaf(a: f32, b: f32, c: f32) -> f32 {
    libm::fmaf(a, b, c)
}

#[unsafe(no_mangle)]
pub extern "C" fn fma(a: f64, b: f64, c: f64) -> f64 {
    libm::fma(a, b, c)
}

#[unsafe(no_mangle)]
pub extern "C" fn ldexpf(x: f32, n: i32) -> f32 {
    libm::ldexpf(x, n)
}

#[unsafe(no_mangle)]
pub extern "C" fn ldexp(x: f64, n: i32) -> f64 {
    libm::ldexp(x, n)
}
