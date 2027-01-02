//! Bit-exact RGBA/RGBX alpha-blending row kernels (scalar and AVX2).
//!
//! Uses exact `div255(x) = ((x + 128) + ((x + 128) >> 8)) >> 8`, which matches
//! `(x + 127) / 255` for every `(src, dst, alpha)` triple in `0..=255` without
//! integer division.

#[cfg(all(target_arch = "x86_64", any(feature = "avx2", test)))]
mod avx2;
mod scalar;

#[cfg(all(target_arch = "x86_64", any(feature = "avx2", test)))]
pub use avx2::{blend_solid_row_avx2, composite_rgba_row_transparent_avx2};
#[cfg(test)]
pub use scalar::exact_div255;
#[cfg(any(feature = "avx2", test))]
pub use scalar::pack_rgba_px;
pub use scalar::{
    blend_solid_row_scalar, composite_rgba_row_opaque_scalar,
    composite_rgba_row_transparent_scalar, unpack_rgb_px,
};

#[cfg(test)]
#[path = "../tests/blend.rs"]
mod tests;
