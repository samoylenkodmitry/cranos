// `wgpu::custom` queue, device, adapter, and scoped/global instance implementations.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::future::ready;
use core::pin::Pin;
use core::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use wgpu::custom::{
    AdapterInterface, BoxDeviceLostCallback, BoxSubmittedWorkDoneCallback, DeviceInterface,
    DispatchAdapter, DispatchBindGroup, DispatchBindGroupLayout, DispatchBlas, DispatchBuffer,
    DispatchCommandBuffer, DispatchCommandEncoder, DispatchComputePipeline, DispatchDevice,
    DispatchExternalTexture, DispatchPipelineCache, DispatchPipelineLayout, DispatchQuerySet,
    DispatchQueue, DispatchQueueWriteBuffer, DispatchRayTracingPipeline,
    DispatchRenderBundleEncoder, DispatchRenderPipeline, DispatchSampler, DispatchShaderModule,
    DispatchSurface, DispatchSurfaceOutputDetail, DispatchTexture, DispatchTlas,
    EnumerateAdapterFuture, InstanceInterface, PopErrorScopeFuture, QueueInterface,
    RequestAdapterFuture, RequestDeviceFuture,
};

use crate::gpu_hal;
use crate::nvgpu_3d::{
    self, BEGIN_OP_TRIANGLES, BlendState, SamplerAddress, SamplerFilter, TscDesc,
};
use crate::nvgpu_exec;
use crate::vram_arbiter;
use cranos_runtime::kernel_60hz_livewin_gpu_hotpath::resolve_stage_entry_key;
use cranos_runtime::kernel_compose_vr_livewin_wgpu_pass2_hotpath::{
    InlineCopyList, InlineItemList,
};
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::{copy_strided_rows, format_debug_err};
use cranos_runtime::shader_handles::{
    OpaqueShaderHandle, ShaderPackScope, ShaderSourceKind, SurfaceId, SurfaceScope,
    TrustedShaderOrigin, UnifiedShaderKey, wgsl_source_hash,
};
use cranos_runtime::vr_livewin_gpucomp_hotpath::{
    write_nvidia_adapter_name_into, write_nvidia_driver_info_into, write_pci_bus_id_into,
    write_virtio_adapter_name_into,
};
use cranos_runtime::wgpu_batch::encode_spirv_words_le;

use super::encoder::{CranosBundleEncoder, CranosCommandBuffer, CranosCommandEncoder, RecordedOp};
use super::naga_hash;
use super::render_pass::{
    depth_format_info, execute_render_pass_0xc597, map_blend_factor, map_blend_op, map_compare,
    map_vertex_format,
};
use super::resources::{
    BoundResource, BufferInner, CranosBindGroup, CranosBindGroupLayout, CranosBuffer,
    CranosQuerySet, CranosRenderPipeline, CranosSampler, CranosShader, CranosStaging,
    CranosTexture, CranosTextureView, RenderPipelineData, StubHandle, TextureInner, UploadedStage,
    buffer_gpu_span,
};
use super::shader_pack::{
    PassthroughCapability, RegistryStagePayload, TRUSTED_PASSTHROUGH_NONCE, authorize_stage_handle,
    expected_compiler_id, reclaim_uploaded_stage, resolve_packed_stage_with_key_for_surface,
    upload_crnv_blob_parsed, with_shader_registry,
};
use super::state::{
    GLOBAL_STATS, acquire_pass_scratch, block_ready, recycle_byte_scratch, recycle_cmd_vec,
    recycle_ops_vec, take_byte_scratch, take_ops_vec,
};

/// Creates a `wgpu` instance, adapter, device, and queue wired to CranOS's custom backend
/// with `Global` shared base/app shader visibility (raw caller passthrough SASS is disabled).
pub fn create_gpu_context() -> Result<
    (
        wgpu::Instance,
        wgpu::Adapter,
        Arc<wgpu::Device>,
        Arc<wgpu::Queue>,
    ),
    String,
> {
    create_gpu_context_scoped(SurfaceScope::Global, PassthroughCapability::Denied)
}

/// Creates a surface-scoped `wgpu` context so session-compiled shaders and opaque handles
/// remain strictly isolated to `surface_id` until surface teardown.
#[allow(dead_code)]
pub fn create_gpu_context_for_surface(
    surface_id: u64,
) -> Result<
    (
        wgpu::Instance,
        wgpu::Adapter,
        Arc<wgpu::Device>,
        Arc<wgpu::Queue>,
    ),
    String,
> {
    let sid = SurfaceId::new(surface_id)
        .ok_or_else(|| String::from("surface GPU context requires non-zero surface_id"))?;
    create_gpu_context_scoped(SurfaceScope::Surface(sid), PassthroughCapability::Denied)
}

pub(super) fn create_gpu_context_scoped(
    owner_surface: SurfaceScope,
    passthrough_cap: PassthroughCapability,
) -> Result<
    (
        wgpu::Instance,
        wgpu::Adapter,
        Arc<wgpu::Device>,
        Arc<wgpu::Queue>,
    ),
    String,
> {
    let instance = wgpu::Instance::from_custom(CranosScopedInstance {
        owner_surface,
        passthrough_cap,
    });
    let adapter = block_ready(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        .map_err(|e| format_debug_err("request_adapter: ", &e))?;
    let (device, queue) = block_ready(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::PASSTHROUGH_SHADERS,
        ..Default::default()
    }))
    .map_err(|e| format_debug_err("request_device: ", &e))?;
    if nvgpu_exec::is_compute_ready() {
        let _ = acquire_pass_scratch();
    }
    Ok((instance, adapter, Arc::new(device), Arc::new(queue)))
}

#[derive(Debug, Clone)]
struct CranosQueue {
    owner_surface: SurfaceScope,
}

impl QueueInterface for CranosQueue {
    fn write_buffer(&self, buffer: &DispatchBuffer, offset: u64, data: &[u8]) {
        let Some(b) = buffer.as_custom::<CranosBuffer>() else {
            return;
        };
        if let Ok(mut sh) = b.0.shadow.lock() {
            let s = offset as usize;
            let e = (s + data.len()).min(sh.len());
            if e > s {
                sh[s..e].copy_from_slice(&data[..e - s]);
            }
        }
        if let Some(v) = b.0.vram {
            if vram_arbiter::can_submit_ui_gpu() {
                let _ =
                    nvgpu_exec::with_compute(|st| st.upload_bytes_to_vram(v.gpu_va + offset, data));
            } else {
                GLOBAL_STATS.llm_yields.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    fn create_staging_buffer(&self, size: wgpu::BufferSize) -> Option<DispatchQueueWriteBuffer> {
        Some(DispatchQueueWriteBuffer::custom(CranosStaging(
            take_byte_scratch(size.get() as usize, true),
        )))
    }
    fn validate_write_buffer(&self, _: &DispatchBuffer, _: u64, _: wgpu::BufferSize) -> Option<()> {
        Some(())
    }
    fn write_staging_buffer(
        &self,
        buffer: &DispatchBuffer,
        offset: u64,
        staging: DispatchQueueWriteBuffer,
    ) {
        if let Some(s) = staging.as_custom::<CranosStaging>() {
            self.write_buffer(buffer, offset, &s.0);
        }
    }
    fn write_texture(
        &self,
        dst: wgpu::TexelCopyTextureInfo<'_>,
        data: &[u8],
        layout: wgpu::TexelCopyBufferLayout,
        size: wgpu::Extent3d,
    ) {
        let Some(t) = dst.texture.as_custom::<CranosTexture>() else {
            return;
        };
        let bpp = t.inner.bpp as usize;
        let ox = dst.origin.x.min(t.inner.width) as usize;
        let oy = dst.origin.y.min(t.inner.height) as usize;
        let copy_px = size.width.min(t.inner.width.saturating_sub(dst.origin.x)) as usize;
        let rows = size.height.min(t.inner.height.saturating_sub(dst.origin.y)) as usize;
        let copy_w = copy_px * bpp;
        if copy_w == 0 || rows == 0 {
            return;
        }
        let pitch = t.inner.pitch_bytes as usize;
        let src_bpr = layout.bytes_per_row.map_or(copy_w, |v| v as usize);
        let base = layout.offset as usize;
        let span_len = rows * pitch;
        let start_row = oy * pitch;
        let dst_x = ox * bpp;
        let mut uploaded_from_shadow = false;
        if let Ok(mut sh) = t.inner.shadow.lock()
            && start_row + span_len <= sh.len()
        {
            copy_strided_rows(
                &mut sh[start_row..start_row + span_len],
                pitch,
                dst_x,
                data,
                base,
                src_bpr,
                copy_w,
                rows,
            );
            t.inner.active_bl.store(false, Ordering::Release);
            if let Some(v) = t.inner.vram
                && vram_arbiter::can_submit_ui_gpu()
            {
                let voff = start_row as u64;
                let _ = nvgpu_exec::with_compute(|st| {
                    st.upload_bytes_to_vram(v.gpu_va + voff, &sh[start_row..start_row + span_len])
                });
            }
            uploaded_from_shadow = true;
        }
        if !uploaded_from_shadow {
            t.inner.active_bl.store(false, Ordering::Release);
            if let Some(v) = t.inner.vram
                && vram_arbiter::can_submit_ui_gpu()
            {
                let voff = start_row as u64;
                if dst_x == 0
                    && copy_w == pitch
                    && src_bpr == pitch
                    && base.saturating_add(span_len) <= data.len()
                {
                    let _ = nvgpu_exec::with_compute(|st| {
                        st.upload_bytes_to_vram(v.gpu_va + voff, &data[base..base + span_len])
                    });
                } else {
                    let mut span = take_byte_scratch(span_len, true);
                    copy_strided_rows(&mut span, pitch, dst_x, data, base, src_bpr, copy_w, rows);
                    let _ = nvgpu_exec::with_compute(|st| {
                        st.upload_bytes_to_vram(v.gpu_va + voff, &span)
                    });
                    recycle_byte_scratch(span);
                }
            }
        }
    }
    fn submit(
        &self,
        command_buffers: &mut dyn Iterator<Item = DispatchCommandBuffer>,
    ) -> Option<u64> {
        let seq = GLOBAL_STATS.submits.fetch_add(1, Ordering::AcqRel) + 1;
        for cb in command_buffers {
            let Some(ccb) = cb.as_custom::<CranosCommandBuffer>() else {
                continue;
            };
            let mut ops = ccb
                .0
                .lock()
                .map(|mut g| core::mem::take(&mut *g))
                .unwrap_or_default();
            for op in ops.drain(..) {
                match op {
                    RecordedOp::CopyBuf {
                        src,
                        src_off,
                        dst,
                        dst_off,
                        len,
                    } => {
                        let mut used_dma = false;
                        if let (Some(sv), Some(dv)) = (src.vram, dst.vram) {
                            if vram_arbiter::can_submit_ui_gpu() {
                                if nvgpu_exec::with_compute(|st| {
                                    st.dma_copy_sync(dv.gpu_va + dst_off, sv.gpu_va + src_off, len)
                                })
                                .is_ok()
                                {
                                    GLOBAL_STATS.dma_copies.fetch_add(1, Ordering::Relaxed);
                                    used_dma = true;
                                }
                            } else {
                                GLOBAL_STATS.llm_yields.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        // Mirror into shadow RAM so CPU readback works even when yielded or in QEMU.
                        if Arc::ptr_eq(&src, &dst) {
                            if let Ok(mut buf) = src.shadow.lock() {
                                let sa = (src_off as usize).min(buf.len());
                                let da = (dst_off as usize).min(buf.len());
                                let copy_len = len
                                    .min(buf.len().saturating_sub(sa))
                                    .min(buf.len().saturating_sub(da));
                                buf.copy_within(sa..sa + copy_len, da);
                            }
                        } else if (Arc::as_ptr(&src) as usize) < (Arc::as_ptr(&dst) as usize) {
                            if let (Ok(s), Ok(mut d)) = (src.shadow.lock(), dst.shadow.lock()) {
                                let sa = (src_off as usize).min(s.len());
                                let da = (dst_off as usize).min(d.len());
                                let copy_len = len
                                    .min(s.len().saturating_sub(sa))
                                    .min(d.len().saturating_sub(da));
                                d[da..da + copy_len].copy_from_slice(&s[sa..sa + copy_len]);
                            }
                        } else if let (Ok(mut d), Ok(s)) = (dst.shadow.lock(), src.shadow.lock()) {
                            let sa = (src_off as usize).min(s.len());
                            let da = (dst_off as usize).min(d.len());
                            let copy_len = len
                                .min(s.len().saturating_sub(sa))
                                .min(d.len().saturating_sub(da));
                            d[da..da + copy_len].copy_from_slice(&s[sa..sa + copy_len]);
                        }
                        if !used_dma {
                            GLOBAL_STATS.cpu_copies.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    RecordedOp::CopyBufToTex {
                        src,
                        src_off,
                        src_bpr,
                        dst,
                        rows,
                    } => {
                        let line_bytes = dst.width.saturating_mul(dst.bpp).min(src_bpr);
                        if let (Some(sv), Some(dv)) = (src.vram, dst.vram)
                            && vram_arbiter::can_submit_ui_gpu()
                            && nvgpu_exec::with_compute(|st| {
                                st.dma_copy_2d_sync(
                                    dv.gpu_va,
                                    dst.pitch_bytes,
                                    sv.gpu_va + src_off,
                                    src_bpr,
                                    line_bytes,
                                    rows,
                                )
                            })
                            .is_ok()
                        {
                            dst.active_bl.store(false, Ordering::Release);
                            GLOBAL_STATS.dma_copies.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    RecordedOp::CopyTexToBuf {
                        src,
                        dst,
                        dst_off,
                        dst_bpr,
                        rows,
                    } => {
                        let pitch = src.pitch_bytes as usize;
                        let dbpr = dst_bpr as usize;
                        let rows = rows as usize;
                        let total = rows * pitch;
                        let mut copied_vram = false;
                        let src_bl = src.active_bl.load(Ordering::Acquire);
                        let src_bl_slice = if src_bl {
                            src.bl_vram.lock().ok().and_then(|g| *g)
                        } else {
                            None
                        };
                        if let (Some(sv), Some(dv)) = (src_bl_slice.or(src.vram), dst.vram)
                            && vram_arbiter::can_submit_ui_gpu()
                        {
                            let res = nvgpu_exec::with_compute(|st| {
                                if src_bl_slice.is_some() {
                                    st.dma_copy_bl_to_pitch_sync(
                                        dv.gpu_va + dst_off,
                                        sv.gpu_va,
                                        src.bl_row_stride,
                                        dst_bpr,
                                        src.width.saturating_mul(src.bpp),
                                        rows as u32,
                                    )
                                } else if dbpr == pitch {
                                    st.dma_copy_sync(dv.gpu_va + dst_off, sv.gpu_va, total)
                                } else {
                                    let cw = pitch.min(dbpr);
                                    for y in 0..rows {
                                        st.dma_copy_sync(
                                            dv.gpu_va + dst_off + (y * dbpr) as u64,
                                            sv.gpu_va + (y * pitch) as u64,
                                            cw,
                                        )?;
                                    }
                                    Ok(())
                                }
                            });
                            if res.is_ok() {
                                GLOBAL_STATS.dma_copies.fetch_add(1, Ordering::Relaxed);
                                copied_vram = true;
                            }
                        }
                        if !copied_vram {
                            let mut tmp = take_byte_scratch(total, false);
                            let mut filled = false;
                            if let Some(sv) = src.vram
                                && vram_arbiter::can_submit_ui_gpu()
                                && nvgpu_exec::with_compute(|st| {
                                    st.download_bytes_from_vram(sv.gpu_va, &mut tmp)
                                })
                                .is_ok()
                            {
                                GLOBAL_STATS.dma_copies.fetch_add(1, Ordering::Relaxed);
                                filled = true;
                            }
                            if !filled && let Ok(sh) = src.shadow.lock() {
                                let n = total.min(sh.len());
                                tmp[..n].copy_from_slice(&sh[..n]);
                                if n < total {
                                    tmp[n..total].fill(0);
                                }
                                GLOBAL_STATS.cpu_copies.fetch_add(1, Ordering::Relaxed);
                                filled = true;
                            }
                            if !filled {
                                tmp.fill(0);
                            }
                            if let Ok(mut dsh) = dst.shadow.lock() {
                                let cw = pitch.min(dbpr);
                                for y in 0..rows {
                                    let doff = dst_off as usize + y * dbpr;
                                    if doff + cw <= dsh.len() {
                                        dsh[doff..doff + cw]
                                            .copy_from_slice(&tmp[y * pitch..y * pitch + cw]);
                                    }
                                }
                            }
                            recycle_byte_scratch(tmp);
                        }
                    }
                    RecordedOp::CopyTexToTex {
                        src,
                        src_x,
                        src_y,
                        dst,
                        dst_x,
                        dst_y,
                        width,
                        rows,
                    } => {
                        let bpp = src.bpp as u64;
                        let line_bytes = width.saturating_mul(src.bpp);
                        if let (Some(sv), Some(dv)) = (src.vram, dst.vram)
                            && vram_arbiter::can_submit_ui_gpu()
                        {
                            let src_bl = if src.active_bl.load(Ordering::Acquire) {
                                src.bl_vram.lock().ok().and_then(|g| *g)
                            } else {
                                None
                            };
                            let s_va = sv.gpu_va
                                + (src_y as u64) * (src.pitch_bytes as u64)
                                + (src_x as u64) * bpp;
                            let d_va = dv.gpu_va
                                + (dst_y as u64) * (dst.pitch_bytes as u64)
                                + (dst_x as u64) * bpp;
                            if nvgpu_exec::with_compute(|st| {
                                if let Some(bl) = src_bl {
                                    st.dma_copy_bl_to_pitch_sync(
                                        sv.gpu_va,
                                        bl.gpu_va,
                                        src.bl_row_stride,
                                        src.pitch_bytes,
                                        src.width.saturating_mul(src.bpp),
                                        src.height,
                                    )?;
                                }
                                st.dma_copy_2d_sync(
                                    d_va,
                                    dst.pitch_bytes,
                                    s_va,
                                    src.pitch_bytes,
                                    line_bytes,
                                    rows,
                                )
                            })
                            .is_ok()
                            {
                                dst.active_bl.store(false, Ordering::Release);
                                GLOBAL_STATS.dma_copies.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                    RecordedOp::ComputeDispatch => {
                        if !vram_arbiter::can_submit_ui_gpu() && nvgpu_exec::is_compute_ready() {
                            GLOBAL_STATS.llm_yields.fetch_add(1, Ordering::Relaxed);
                        }
                        GLOBAL_STATS
                            .compute_dispatches
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    RecordedOp::RenderPass {
                        target,
                        clear_rgba,
                        depth_target,
                        clear_depth,
                        clear_stencil,
                        cmds,
                        draws,
                    } => {
                        GLOBAL_STATS.render_passes.fetch_add(1, Ordering::Relaxed);
                        GLOBAL_STATS.draws.fetch_add(draws, Ordering::Relaxed);
                        if target.is_some() || depth_target.is_some() {
                            execute_render_pass_0xc597(
                                self.owner_surface,
                                target.as_deref(),
                                clear_rgba,
                                depth_target.as_deref(),
                                clear_depth,
                                clear_stencil,
                                &cmds,
                            );
                        }
                        recycle_cmd_vec(cmds);
                    }
                }
            }
            recycle_ops_vec(ops);
        }
        Some(seq)
    }
    fn get_timestamp_period(&self) -> f32 {
        1.0 // Turing PTIMER RELEASE1 tick = 1.0 ns
    }
    fn on_submitted_work_done(&self, callback: BoxSubmittedWorkDoneCallback) {
        callback();
    }
    fn compact_blas(&self, _: &DispatchBlas) -> (Option<u64>, DispatchBlas) {
        (None, DispatchBlas::custom(StubHandle))
    }
    fn present(&self, _: &DispatchSurfaceOutputDetail) {}
}

#[derive(Debug, Clone)]
pub(super) struct CranosDevice {
    pub(super) info: wgpu::AdapterInfo,
    pub(super) features: wgpu::Features,
    pub(super) owner_surface: SurfaceScope,
    pub(super) passthrough_cap: PassthroughCapability,
}

impl DeviceInterface for CranosDevice {
    fn features(&self) -> wgpu::Features {
        self.features
    }
    fn limits(&self) -> wgpu::Limits {
        wgpu::Limits::default()
    }
    fn adapter_info(&self) -> wgpu::AdapterInfo {
        self.info.clone()
    }
    fn is_surface_supported(&self, _: &DispatchSurface) -> bool {
        false
    }
    fn queue(&self) -> DispatchQueue {
        DispatchQueue::custom(CranosQueue {
            owner_surface: self.owner_surface,
        })
    }
    fn create_shader_module(
        &self,
        desc: wgpu::ShaderModuleDescriptor<'_>,
        _: wgpu::ShaderRuntimeChecks,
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
    unsafe fn create_shader_module_passthrough(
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
    fn create_bind_group_layout(
        &self,
        desc: &wgpu::BindGroupLayoutDescriptor<'_>,
    ) -> DispatchBindGroupLayout {
        let mut dyn_bindings = InlineCopyList::new(0u32);
        for e in desc.entries {
            if let wgpu::BindingType::Buffer {
                has_dynamic_offset: true,
                ..
            } = e.ty
            {
                dyn_bindings.push(e.binding);
            }
        }
        dyn_bindings.sort_unstable();
        DispatchBindGroupLayout::custom(CranosBindGroupLayout(dyn_bindings))
    }
    fn create_bind_group(&self, desc: &wgpu::BindGroupDescriptor<'_>) -> DispatchBindGroup {
        let dyn_bindings = desc
            .layout
            .as_custom::<CranosBindGroupLayout>()
            .map(|l| l.0.as_slice())
            .unwrap_or(&[]);
        const MAX_INLINE_BG_ENTRIES: usize = 16;
        let entry_count = desc.entries.len();
        let mut entries = InlineItemList::new();
        let mut sorted_idx = InlineCopyList::<usize, MAX_INLINE_BG_ENTRIES>::new(0);
        sorted_idx.extend(0..entry_count);
        sorted_idx.sort_unstable_by_key(|&i| desc.entries[i].binding);
        for &idx in sorted_idx.iter() {
            let e = &desc.entries[idx];
            match &e.resource {
                wgpu::BindingResource::Buffer(bb) => {
                    if let Some(b) = bb.buffer.as_custom::<CranosBuffer>() {
                        let (va, buf_end) = buffer_gpu_span(b.0.vram, b.0.size)
                            .map_or((0, 0), |(base_va, span_size)| {
                                (base_va + bb.offset, base_va + span_size)
                            });
                        let sz = bb
                            .size
                            .map_or_else(|| b.0.size.saturating_sub(bb.offset), |s| s.get())
                            as u32;
                        let uniform = b.0.usage.contains(wgpu::BufferUsages::UNIFORM);
                        let storage = b.0.usage.contains(wgpu::BufferUsages::STORAGE);
                        let dynamic_offset = dyn_bindings.binary_search(&e.binding).is_ok();
                        let keep_shadow = uniform
                            && sz as usize
                                >= cranos_runtime::quad_compositor::QUAD_COMPOSITE_UNIFORM_BYTES;
                        if va != 0 || keep_shadow {
                            entries.push(BoundResource::Buffer {
                                binding: e.binding,
                                va,
                                buf_end,
                                size: sz,
                                explicit_size: bb.size.is_some(),
                                uniform: uniform || !storage,
                                storage,
                                dynamic_offset,
                                shadow_buf: keep_shadow.then(|| (Arc::clone(&b.0), bb.offset)),
                            });
                        }
                    }
                }
                wgpu::BindingResource::TextureView(tv) => {
                    if let Some(v) = tv.as_custom::<CranosTextureView>() {
                        entries.push(BoundResource::Texture {
                            binding: e.binding,
                            tex: Arc::clone(&v.0),
                        });
                    }
                }
                wgpu::BindingResource::Sampler(s) => {
                    if let Some(cs) = s.as_custom::<CranosSampler>() {
                        entries.push(BoundResource::Sampler {
                            binding: e.binding,
                            tsc: cs.0,
                        });
                    }
                }
                _ => {}
            }
        }
        DispatchBindGroup::custom(CranosBindGroup(Arc::new(entries)))
    }
    fn create_pipeline_layout(
        &self,
        _: &wgpu::PipelineLayoutDescriptor<'_>,
    ) -> DispatchPipelineLayout {
        DispatchPipelineLayout::custom(StubHandle)
    }
    fn create_render_pipeline(
        &self,
        desc: &wgpu::RenderPipelineDescriptor<'_>,
    ) -> DispatchRenderPipeline {
        GLOBAL_STATS
            .render_pipelines
            .fetch_add(1, Ordering::Relaxed);
        let resolve_and_tag =
            |m: &wgpu::ShaderModule,
             ep: Option<&str>,
             constants: &[(&str, f64)],
             entry_key_buf: &mut String|
             -> (String, Option<(OpaqueShaderHandle, Option<UploadedStage>)>) {
                let s = m.as_custom::<CranosShader>();
                let lbl = s.map_or("?", |sh| sh.label.as_str());
                let entry_key = match ep {
                    Some(entry) => resolve_stage_entry_key(entry, constants, entry_key_buf),
                    None => "?",
                };
                let mut tag = String::with_capacity(lbl.len() + 1 + entry_key.len());
                tag.push_str(lbl);
                tag.push(':');
                tag.push_str(entry_key);
                let resolved = s.and_then(|sh| {
                    if let Some(handle) = sh.handle {
                        return authorize_stage_handle(handle, self.owner_surface)
                            .map(|stage| (handle, stage));
                    }
                    let (kind, source_hash) = sh.source?;
                    resolve_packed_stage_with_key_for_surface(
                        self.owner_surface,
                        &sh.label,
                        kind,
                        source_hash,
                        ep?,
                        entry_key,
                        constants,
                    )
                });
                (tag, resolved)
            };
        let mut entry_key_buf = String::new();
        let (vs_tag, vs_resolved) = resolve_and_tag(
            desc.vertex.module,
            desc.vertex.entry_point,
            desc.vertex.compilation_options.constants,
            &mut entry_key_buf,
        );
        let (fs_tag, fs_resolved) = match desc.fragment.as_ref() {
            Some(f) => resolve_and_tag(
                f.module,
                f.entry_point,
                f.compilation_options.constants,
                &mut entry_key_buf,
            ),
            None => (String::new(), None),
        };
        let (vs_handle, vs) = match vs_resolved {
            Some((h, st)) => (Some(h), st),
            None => (None, None),
        };
        let (fs_handle, fs) = match fs_resolved {
            Some((h, st)) => (Some(h), st),
            None => (None, None),
        };
        let mut vertex_streams = InlineCopyList::new((0u32, false));
        let mut vertex_attrs = InlineCopyList::new((0u32, 0u32));
        for (slot, layout) in desc.vertex.buffers.iter().enumerate() {
            let Some(layout) = layout.as_ref() else {
                vertex_streams.push((0, false));
                continue;
            };
            vertex_streams.push((
                layout.array_stride as u32,
                layout.step_mode == wgpu::VertexStepMode::Instance,
            ));
            for a in layout.attributes {
                if let Some((bw, nt)) = map_vertex_format(a.format) {
                    vertex_attrs.push((
                        a.shader_location,
                        nvgpu_3d::encode_vertex_attr(slot as u32, a.offset as u32, bw, nt),
                    ));
                }
            }
        }
        let blend = desc
            .fragment
            .as_ref()
            .and_then(|f| f.targets.first())
            .and_then(|t| t.as_ref())
            .and_then(|t| t.blend)
            .map(|b| BlendState {
                color_op: map_blend_op(b.color.operation),
                color_src: map_blend_factor(b.color.src_factor),
                color_dst: map_blend_factor(b.color.dst_factor),
                alpha_op: map_blend_op(b.alpha.operation),
                alpha_src: map_blend_factor(b.alpha.src_factor),
                alpha_dst: map_blend_factor(b.alpha.dst_factor),
            });
        let (depth_test, depth_write, depth_func) =
            desc.depth_stencil
                .as_ref()
                .map_or((false, false, 0x0207), |d| {
                    let cmp = d.depth_compare.unwrap_or(wgpu::CompareFunction::Always);
                    (
                        cmp != wgpu::CompareFunction::Always,
                        d.depth_write_enabled.unwrap_or(false),
                        map_compare(cmp),
                    )
                });
        let topology = match desc.primitive.topology {
            wgpu::PrimitiveTopology::PointList => 0,
            wgpu::PrimitiveTopology::LineList => 1,
            wgpu::PrimitiveTopology::LineStrip => 3,
            wgpu::PrimitiveTopology::TriangleStrip => 5,
            _ => BEGIN_OP_TRIANGLES,
        };
        let quad_composite_blend = desc
            .fragment
            .as_ref()
            .and_then(|f| f.module.as_custom::<CranosShader>())
            .filter(|s| s.label == cranos_runtime::quad_compositor::QUAD_COMPOSITE_SHADER_LABEL)
            .map(|_| {
                desc.fragment
                    .as_ref()
                    .and_then(|f| f.targets.first())
                    .and_then(|t| t.as_ref())
                    .and_then(|t| t.blend)
                    .is_some_and(|b| b != wgpu::BlendState::REPLACE)
            });
        DispatchRenderPipeline::custom(CranosRenderPipeline(Arc::new(RenderPipelineData {
            owner_surface: self.owner_surface,
            vs_handle,
            fs_handle,
            vs,
            fs,
            vs_tag,
            fs_tag,
            vertex_streams,
            vertex_attrs,
            blend,
            depth_test,
            depth_write,
            depth_func,
            topology,
            quad_composite_blend,
        })))
    }
    fn create_mesh_pipeline(&self, _: &wgpu::MeshPipelineDescriptor<'_>) -> DispatchRenderPipeline {
        GLOBAL_STATS
            .render_pipelines
            .fetch_add(1, Ordering::Relaxed);
        DispatchRenderPipeline::custom(StubHandle)
    }
    fn create_compute_pipeline(
        &self,
        desc: &wgpu::ComputePipelineDescriptor<'_>,
    ) -> DispatchComputePipeline {
        GLOBAL_STATS
            .compute_pipelines
            .fetch_add(1, Ordering::Relaxed);
        if let Some(sh) = desc.module.as_custom::<CranosShader>()
            && let Some(handle) = sh.handle
        {
            let _ = authorize_stage_handle(handle, self.owner_surface);
        }
        DispatchComputePipeline::custom(StubHandle)
    }
    fn create_ray_tracing_pipeline(
        &self,
        _: &wgpu::RayTracingPipelineDescriptor<'_>,
    ) -> DispatchRayTracingPipeline {
        DispatchRayTracingPipeline::custom(StubHandle)
    }
    unsafe fn create_pipeline_cache(
        &self,
        _: &wgpu::PipelineCacheDescriptor<'_>,
    ) -> DispatchPipelineCache {
        DispatchPipelineCache::custom(StubHandle)
    }
    fn create_buffer(&self, desc: &wgpu::BufferDescriptor<'_>) -> DispatchBuffer {
        GLOBAL_STATS.buffers.fetch_add(1, Ordering::Relaxed);
        let alloc_bytes = desc.size.max(256).div_ceil(256) * 256;
        let vram = if nvgpu_exec::is_compute_ready() {
            vram_arbiter::alloc_ui_vram(alloc_bytes, 256).ok()
        } else {
            None
        };
        if vram.is_some() {
            GLOBAL_STATS.vram_buffers.fetch_add(1, Ordering::Relaxed);
        }
        DispatchBuffer::custom(CranosBuffer(Arc::new(BufferInner {
            size: desc.size,
            usage: desc.usage,
            vram,
            shadow: Mutex::new(vec![0u8; desc.size as usize]),
        })))
    }
    fn create_texture(&self, desc: &wgpu::TextureDescriptor<'_>) -> DispatchTexture {
        GLOBAL_STATS.textures.fetch_add(1, Ordering::Relaxed);
        let depth_info = depth_format_info(desc.format);
        let (depth_format, bpp, pte_kind) = match depth_info {
            Some((f, b, k)) => (Some(f), b, k),
            None => (
                None,
                if matches!(
                    desc.format,
                    wgpu::TextureFormat::R8Unorm
                        | wgpu::TextureFormat::R8Snorm
                        | wgpu::TextureFormat::R8Uint
                        | wgpu::TextureFormat::R8Sint
                ) {
                    1u32
                } else {
                    4u32
                },
                0u8,
            ),
        };
        let (pitch_bytes, bytes) = if depth_format.is_some() {
            let row_b = desc.size.width.saturating_mul(bpp).div_ceil(64) * 64;
            let h_gob = desc.size.height.div_ceil(8) * 8;
            let total = (row_b as u64)
                .saturating_mul(h_gob as u64)
                .saturating_mul(desc.size.depth_or_array_layers as u64);
            (row_b, total)
        } else {
            // Turing `0xC597` linear color targets require 128-byte pitch alignment (Mesa `nil/image.rs`).
            let pitch = desc.size.width.saturating_mul(bpp).div_ceil(128) * 128;
            let total = (pitch as u64)
                .saturating_mul(desc.size.height as u64)
                .saturating_mul(desc.size.depth_or_array_layers as u64);
            (pitch, total)
        };
        let vram = if nvgpu_exec::is_compute_ready() {
            vram_arbiter::alloc_ui_vram_kind(bytes, 4096, pte_kind).ok()
        } else {
            None
        };
        if vram.is_some() {
            GLOBAL_STATS.vram_textures.fetch_add(1, Ordering::Relaxed);
        }
        let bgra = matches!(
            desc.format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        let shadow_len = if depth_format.is_some() {
            0
        } else {
            (pitch_bytes as usize).saturating_mul(desc.size.height as usize)
        };
        DispatchTexture::custom(CranosTexture {
            size: desc.size,
            mip_level_count: desc.mip_level_count,
            sample_count: desc.sample_count,
            dimension: desc.dimension,
            format: desc.format,
            usage: desc.usage,
            view_dim: desc.texture_binding_view_dimension,
            inner: Arc::new(TextureInner {
                width: desc.size.width,
                height: desc.size.height,
                pitch_bytes,
                bl_row_stride: desc.size.width.saturating_mul(bpp).div_ceil(64) * 64,
                bpp,
                bgra,
                depth_format,
                vram,
                bl_vram: Mutex::new(None),
                active_bl: AtomicBool::new(false),
                scoped_backdrop: AtomicBool::new(false),
                shadow: Mutex::new(vec![0u8; shadow_len]),
            }),
        })
    }
    fn create_external_texture(
        &self,
        _: &wgpu::ExternalTextureDescriptor<'_>,
        _: &[&wgpu::TextureView],
    ) -> DispatchExternalTexture {
        DispatchExternalTexture::custom(StubHandle)
    }
    fn create_blas(
        &self,
        _: &wgpu::CreateBlasDescriptor<'_>,
        _: wgpu::BlasGeometrySizeDescriptors,
    ) -> (Option<u64>, DispatchBlas) {
        (None, DispatchBlas::custom(StubHandle))
    }
    fn create_tlas(&self, _: &wgpu::CreateTlasDescriptor<'_>) -> DispatchTlas {
        DispatchTlas::custom(StubHandle)
    }
    fn create_sampler(&self, desc: &wgpu::SamplerDescriptor<'_>) -> DispatchSampler {
        let map_addr = |m: wgpu::AddressMode| match m {
            wgpu::AddressMode::Repeat => SamplerAddress::Wrap,
            wgpu::AddressMode::MirrorRepeat => SamplerAddress::Mirror,
            _ => SamplerAddress::ClampToEdge,
        };
        let map_flt = |f: wgpu::FilterMode| match f {
            wgpu::FilterMode::Linear => SamplerFilter::Linear,
            _ => SamplerFilter::Nearest,
        };
        let mip_linear = desc.mipmap_filter == wgpu::MipmapFilterMode::Linear;
        let mut tsc = TscDesc::new(
            map_addr(desc.address_mode_u),
            map_addr(desc.address_mode_v),
            map_flt(desc.mag_filter),
            map_flt(desc.min_filter),
            mip_linear,
        );
        if let Some(cmp) = desc.compare {
            tsc = tsc.with_depth_compare(map_compare(cmp).saturating_sub(0x0200));
        }
        DispatchSampler::custom(CranosSampler(tsc))
    }
    fn create_query_set(&self, desc: &wgpu::QuerySetDescriptor<'_>) -> DispatchQuerySet {
        DispatchQuerySet::custom(CranosQuerySet {
            ty: desc.ty,
            count: desc.count,
        })
    }
    fn create_command_encoder(
        &self,
        _: &wgpu::CommandEncoderDescriptor<'_>,
    ) -> DispatchCommandEncoder {
        DispatchCommandEncoder::custom(CranosCommandEncoder {
            ops: Arc::new(Mutex::new(take_ops_vec())),
        })
    }
    fn create_render_bundle_encoder(
        &self,
        _: &wgpu::RenderBundleEncoderDescriptor<'_>,
    ) -> DispatchRenderBundleEncoder {
        DispatchRenderBundleEncoder::custom(CranosBundleEncoder)
    }
    fn set_device_lost_callback(&self, _: BoxDeviceLostCallback) {}
    fn on_uncaptured_error(&self, _: Arc<dyn wgpu::UncapturedErrorHandler>) {}
    fn push_error_scope(&self, _: wgpu::ErrorFilter) -> u32 {
        0
    }
    fn pop_error_scope(&self, _: u32) -> Pin<Box<dyn PopErrorScopeFuture>> {
        Box::pin(ready(None))
    }
    unsafe fn start_graphics_debugger_capture(&self) {}
    unsafe fn stop_graphics_debugger_capture(&self) {}
    fn poll(&self, _: wgpu::wgt::PollType<u64>) -> Result<wgpu::PollStatus, wgpu::PollError> {
        Ok(wgpu::PollStatus::QueueEmpty)
    }
    fn get_internal_counters(&self) -> wgpu::InternalCounters {
        Default::default()
    }
    fn generate_allocator_report(&self) -> Option<wgpu::AllocatorReport> {
        None
    }
    fn destroy(&self) {}
}

#[derive(Debug, Clone)]
struct CranosAdapter {
    info: wgpu::AdapterInfo,
    owner_surface: SurfaceScope,
    passthrough_cap: PassthroughCapability,
}

impl AdapterInterface for CranosAdapter {
    fn request_device(
        &self,
        desc: &wgpu::DeviceDescriptor<'_>,
    ) -> Pin<Box<dyn RequestDeviceFuture>> {
        let dev = CranosDevice {
            info: self.info.clone(),
            features: desc.required_features | wgpu::Features::PASSTHROUGH_SHADERS,
            owner_surface: self.owner_surface,
            passthrough_cap: self.passthrough_cap,
        };
        let queue = CranosQueue {
            owner_surface: self.owner_surface,
        };
        Box::pin(ready(Ok((
            DispatchDevice::custom(dev),
            DispatchQueue::custom(queue),
        ))))
    }
    fn is_surface_supported(&self, _: &DispatchSurface) -> bool {
        false
    }
    fn features(&self) -> wgpu::Features {
        wgpu::Features::PASSTHROUGH_SHADERS
    }
    fn limits(&self) -> wgpu::Limits {
        wgpu::Limits::default()
    }
    fn downlevel_capabilities(&self) -> wgpu::DownlevelCapabilities {
        let mut caps = wgpu::DownlevelCapabilities::default();
        // Keep vertex shaders on inline `arc_trig` until `CranosComputePass` dispatches on `0xC5C0`.
        caps.flags.remove(wgpu::DownlevelFlags::COMPUTE_SHADERS);
        caps
    }
    fn get_info(&self) -> wgpu::AdapterInfo {
        self.info.clone()
    }
    fn get_texture_format_features(
        &self,
        format: wgpu::TextureFormat,
    ) -> wgpu::TextureFormatFeatures {
        wgpu::TextureFormatFeatures {
            allowed_usages: format
                .guaranteed_format_features(wgpu::Features::empty())
                .allowed_usages
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            flags: wgpu::TextureFormatFeatureFlags::FILTERABLE,
        }
    }
    fn get_presentation_timestamp(&self) -> wgpu::PresentationTimestamp {
        wgpu::PresentationTimestamp::INVALID_TIMESTAMP
    }
    fn cooperative_matrix_properties(&self) -> Vec<wgpu::wgt::CooperativeMatrixProperties> {
        Vec::new()
    }
    fn ray_tracing_invocation_reorder_mode(&self) -> wgpu::wgt::RayTracingInvocationReorderMode {
        wgpu::wgt::RayTracingInvocationReorderMode::None
    }
}

#[derive(Debug)]
pub struct CranosInstance;

impl CranosInstance {
    fn detect_info() -> wgpu::AdapterInfo {
        let devs = gpu_hal::pci_probe_nvidia();
        if let Some(d) = devs.first() {
            let arch_name = d.arch.name();
            let mut name = String::with_capacity(32 + arch_name.len());
            write_nvidia_adapter_name_into(&mut name, arch_name, d.vendor_id, d.device_id);
            let mut pci_bus_id = String::with_capacity(14);
            write_pci_bus_id_into(&mut pci_bus_id, d.bus, d.dev, d.func);
            let mut driver_info = String::with_capacity(24 + arch_name.len());
            write_nvidia_driver_info_into(&mut driver_info, arch_name);
            wgpu::AdapterInfo {
                name,
                vendor: d.vendor_id as u32,
                device: d.device_id as u32,
                device_type: wgpu::DeviceType::DiscreteGpu,
                device_pci_bus_id: pci_bus_id,
                driver: String::from("cranos-nvgpu-gsp-570.144"),
                driver_info,
                backend: wgpu::Backend::Noop,
                subgroup_min_size: 32,
                subgroup_max_size: 32,
                transient_saves_memory: Some(false),
                limit_bucket: None,
            }
        } else if let Some((bus, dev, func, device_id)) = gpu_hal::pci_probe_virtio_gpu()
            .into_iter()
            .find(|&(b, d, f, _)| !crate::iommu::is_pci_function_reserved_or_quarantined(b, d, f))
        {
            let mut name = String::with_capacity(32);
            write_virtio_adapter_name_into(&mut name, device_id);
            let mut pci_bus_id = String::with_capacity(14);
            write_pci_bus_id_into(&mut pci_bus_id, bus, dev, func);
            wgpu::AdapterInfo {
                name,
                vendor: 0x1AF4,
                device: device_id as u32,
                device_type: wgpu::DeviceType::VirtualGpu,
                device_pci_bus_id: pci_bus_id,
                driver: String::from("cranos-virtio-gpu-shadow"),
                driver_info: String::from("virtio-gpu-pci detected; shadow queue fallback"),
                backend: wgpu::Backend::Noop,
                subgroup_min_size: 1,
                subgroup_max_size: 32,
                transient_saves_memory: Some(false),
                limit_bucket: None,
            }
        } else {
            wgpu::AdapterInfo {
                name: String::from("CranOS Software Shadow Fallback"),
                vendor: 0,
                device: 0,
                device_type: wgpu::DeviceType::Cpu,
                device_pci_bus_id: String::new(),
                driver: String::from("cranos-wgpu-shadow"),
                driver_info: String::from("no Turing PCIe GPU"),
                backend: wgpu::Backend::Noop,
                subgroup_min_size: 1,
                subgroup_max_size: 32,
                transient_saves_memory: Some(false),
                limit_bucket: None,
            }
        }
    }
}

#[derive(Debug)]
pub(super) struct CranosScopedInstance {
    pub(super) owner_surface: SurfaceScope,
    pub(super) passthrough_cap: PassthroughCapability,
}

impl InstanceInterface for CranosScopedInstance {
    fn new(_: wgpu::InstanceDescriptor) -> Self {
        Self {
            owner_surface: SurfaceScope::Global,
            passthrough_cap: PassthroughCapability::Denied,
        }
    }
    unsafe fn create_surface(
        &self,
        _: wgpu::SurfaceTargetUnsafe,
    ) -> Result<DispatchSurface, wgpu::CreateSurfaceError> {
        unreachable!("CranOS uses headless offscreen/GOP targets")
    }
    fn request_adapter(
        &self,
        _: &wgpu::RequestAdapterOptions<'_, '_>,
    ) -> Pin<Box<dyn RequestAdapterFuture>> {
        Box::pin(ready(Ok(DispatchAdapter::custom(CranosAdapter {
            info: CranosInstance::detect_info(),
            owner_surface: self.owner_surface,
            passthrough_cap: self.passthrough_cap,
        }))))
    }
    fn poll_all_devices(&self, _: bool) -> bool {
        true
    }
    fn wgsl_language_features(&self) -> wgpu::WgslLanguageFeatures {
        wgpu::WgslLanguageFeatures::empty()
    }
    fn enumerate_adapters(&self, _: wgpu::Backends) -> Pin<Box<dyn EnumerateAdapterFuture>> {
        Box::pin(ready(vec![DispatchAdapter::custom(CranosAdapter {
            info: CranosInstance::detect_info(),
            owner_surface: self.owner_surface,
            passthrough_cap: self.passthrough_cap,
        })]))
    }
}

impl InstanceInterface for CranosInstance {
    fn new(_: wgpu::InstanceDescriptor) -> Self {
        Self
    }
    unsafe fn create_surface(
        &self,
        _: wgpu::SurfaceTargetUnsafe,
    ) -> Result<DispatchSurface, wgpu::CreateSurfaceError> {
        unreachable!("CranOS uses headless offscreen/GOP targets")
    }
    fn request_adapter(
        &self,
        _: &wgpu::RequestAdapterOptions<'_, '_>,
    ) -> Pin<Box<dyn RequestAdapterFuture>> {
        Box::pin(ready(Ok(DispatchAdapter::custom(CranosAdapter {
            info: Self::detect_info(),
            owner_surface: SurfaceScope::Global,
            passthrough_cap: PassthroughCapability::Denied,
        }))))
    }
    fn poll_all_devices(&self, _: bool) -> bool {
        true
    }
    fn wgsl_language_features(&self) -> wgpu::WgslLanguageFeatures {
        wgpu::WgslLanguageFeatures::empty()
    }
    fn enumerate_adapters(&self, _: wgpu::Backends) -> Pin<Box<dyn EnumerateAdapterFuture>> {
        Box::pin(ready(vec![DispatchAdapter::custom(CranosAdapter {
            info: Self::detect_info(),
            owner_surface: SurfaceScope::Global,
            passthrough_cap: PassthroughCapability::Denied,
        })]))
    }
}
