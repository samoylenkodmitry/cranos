// Canonical domain-separated structural hash for `wgpu::naga::Module` IR.
//
// Ignores source `Span` offsets and `DocComments` while destructuring every semantic
// field and enum variant so identically structured `ShaderSource::Naga` modules produce
// deterministic `CRNP` v2 digests across whitespace, comments, and compiler spans.

mod expressions;
mod module;
mod statements;
mod types;

pub(super) use module::hash_naga_module;
