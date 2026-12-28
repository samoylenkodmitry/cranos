use alloc::string::String;
use core::sync::atomic::Ordering;

use wgpu::custom::DispatchShaderModule;

use crate::nvgpu_3d;
use crate::nvgpu_exec;
use cranos_runtime::shader_handles::{
    ShaderPackScope, ShaderSourceKind, SurfaceScope, TrustedShaderOrigin, UnifiedShaderKey,
    wgsl_source_hash,
};
use cranos_runtime::wgpu_batch::encode_spirv_words_le;

use super::super::naga_hash;
use super::super::resources::CranosShader;
use super::super::shader_pack::{
    PassthroughCapability, RegistryStagePayload, TRUSTED_PASSTHROUGH_NONCE, expected_compiler_id,
    reclaim_uploaded_stage, upload_crnv_blob_parsed, with_shader_registry,
};
use super::super::state::GLOBAL_STATS;
use super::backend::CranosDevice;

impl CranosDevice {
    pub(super) fn build_shader_module(
        &self,
        desc: wgpu::ShaderModuleDescriptor<'_>,
    ) -> DispatchShaderModule {
        GLOBAL_STATS.shaders.fetch_add(1, Ordering::Relaxed);
        let label = String::from(desc.label.unwrap_or("unnamed"));
        let source = match &desc.source {
            wgpu::ShaderSource::Wgsl(src) => Some((ShaderSourceKind::Wgsl, wgsl_source_hash(src))),
            wgpu::ShaderSource::Naga(module) => {
                GLOBAL_STATS.naga_shaders.fetch_add(1, Ordering::Relaxed);
                Some((ShaderSourceKind::Naga, naga_hash::hash_naga_module(module)))
            }
            _ => None,
        };
        DispatchShaderModule::custom(CranosShader {
            label,
            _word_count: 0,
            _is_passthrough: false,
            source,
            handle: None,
        })
    }

    pub(super) fn build_shader_module_passthrough(
        &self,
        desc: &wgpu::ShaderModuleDescriptorPassthrough<'_>,
    ) -> DispatchShaderModule {
        let spirv = desc.spirv.as_deref().unwrap_or(&[]);
        GLOBAL_STATS
            .passthrough_shaders
            .fetch_add(1, Ordering::Relaxed);
        GLOBAL_STATS
            .passthrough_words
            .fetch_add(spirv.len() as u64, Ordering::Relaxed);
        let label = String::from(desc.label.unwrap_or("passthrough"));
        let handle = if !spirv.is_empty()
            && let PassthroughCapability::InternalProbe(probe_nonce) = self.passthrough_cap
            && TRUSTED_PASSTHROUGH_NONCE.load(Ordering::Acquire) == probe_nonce
            && matches!(self.owner_surface, SurfaceScope::Surface(_))
        {
            let raw = encode_spirv_words_le(spirv);
            if let Some(blob) = nvgpu_3d::parse_crnv(&raw) {
                let target_sm = blob.sm;
                let uploaded = if nvgpu_exec::is_compute_ready() {
                    upload_crnv_blob_parsed(&blob)
                } else {
                    None
                };
                let key = UnifiedShaderKey {
                    source_kind: ShaderSourceKind::Wgsl,
                    source_hash: wgsl_source_hash(&label),
                    overrides_hash: 0,
                    entry_hash: nvgpu_3d::fnv1a64(b"main"),
                    compiler_id: expected_compiler_id(),
                    target_sm,
                };
                match with_shader_registry(|reg| {
                    reg.mint_from_trusted_blob(
                        ShaderPackScope::Session,
                        self.owner_surface,
                        TrustedShaderOrigin::InternalKernelProbe,
                        &raw,
                        key,
                        RegistryStagePayload {
                            uploaded,
                            shadow_frag: None,
                            crnv_bytes: raw.len(),
                        },
                    )
                }) {
                    Ok(Ok(h)) => Some(h),
                    _ => {
                        if let Some(st) = uploaded {
                            reclaim_uploaded_stage(st);
                        }
                        None
                    }
                }
            } else {
                GLOBAL_STATS
                    .passthrough_rejected
                    .fetch_add(1, Ordering::Relaxed);
                None
            }
        } else {
            if !spirv.is_empty() {
                GLOBAL_STATS
                    .passthrough_rejected
                    .fetch_add(1, Ordering::Relaxed);
            }
            None
        };
        let source = if handle.is_none() {
            desc.wgsl
                .as_deref()
                .map(|s| (ShaderSourceKind::Wgsl, wgsl_source_hash(s)))
        } else {
            None
        };
        DispatchShaderModule::custom(CranosShader {
            label,
            _word_count: spirv.len(),
            _is_passthrough: true,
            source,
            handle,
        })
    }
}
