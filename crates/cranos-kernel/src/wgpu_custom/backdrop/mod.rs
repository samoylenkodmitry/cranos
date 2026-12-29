// Compositor-scoped backdrop textures and readback/query/storage-leak isolation checks.

mod checks;
mod denied_vectors;
mod report;
mod texture;
mod wgsl_fixtures;

pub use checks::run_wgpu_backdrop_isolation_checks;
pub use report::WgpuBackdropIsolationReport;
pub use texture::create_scoped_backdrop_texture;
