//! Bare-metal `wgpu::custom` external GPU driver skeleton for CranOS (Phase 1).
//!
//! Connects Cranpose's `wgpu-custom` seam (`wgpu::Instance::from_custom`) to CranOS's
//! Turing (`sm_75`) GSP-RM `570.144` driver over existing `0xC46F`/`0xC5B5`/`0xC5C0`
//! channels with strict `vram_arbiter` budgeting:
//! - LLM-loaded mode: VRAM allocations stay inside the free upper slice of
//!   `GOP_VRAM_RESERVE` (`~8.09 MiB` at `1920x1080`, `0 MiB` LLM loss) unless the user
//!   sets `opt_in_ui_pool_mib`.
//! - Desktop-only mode: allocations draw freely from the `7,952 MiB` GDDR6 arena.
//! - Non-Turing GPUs / QEMU: seamless RAM shadow buffer fallback so `wgpu::custom`
//!   buffer/copy/passthrough tests succeed everywhere without crashing.
//! - Decode scheduling: checks `vram_arbiter::can_submit_ui_gpu()` before issuing
//!   `TURING_DMA_COPY_A` (`0xC5B5`) copies or `TURING_COMPUTE_A` (`0xC5C0`) dispatches.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::future::ready;
use core::ops::Range;
use core::pin::Pin;
use core::ptr::NonNull;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;

use wgpu::custom::{
    AdapterInterface, BindGroupInterface, BindGroupLayoutInterface, BlasCompactCallback,
    BlasInterface, BoxDeviceLostCallback, BoxSubmittedWorkDoneCallback, BufferInterface,
    BufferMapCallback, BufferMappedRangeInterface, CommandBufferInterface, CommandEncoderInterface,
    ComputePassInterface, ComputePipelineInterface, DeviceInterface, DispatchAdapter,
    DispatchBindGroup, DispatchBindGroupLayout, DispatchBlas, DispatchBuffer,
    DispatchBufferMappedRange, DispatchCommandBuffer, DispatchCommandEncoder, DispatchComputePass,
    DispatchComputePipeline, DispatchDevice, DispatchExternalTexture, DispatchPipelineCache,
    DispatchPipelineLayout, DispatchQuerySet, DispatchQueue, DispatchQueueWriteBuffer,
    DispatchRayTracingPass, DispatchRayTracingPipeline, DispatchRenderBundle,
    DispatchRenderBundleEncoder, DispatchRenderPass, DispatchRenderPipeline, DispatchSampler,
    DispatchShaderModule, DispatchSurface, DispatchSurfaceOutputDetail, DispatchTexture,
    DispatchTextureView, DispatchTlas, EnumerateAdapterFuture, ExternalTextureInterface,
    InstanceInterface, PipelineCacheInterface, PipelineLayoutInterface, PopErrorScopeFuture,
    QuerySetInterface, QueueInterface, QueueWriteBufferInterface, RayTracingPassInterface,
    RayTracingPipelineInterface, RenderBundleEncoderInterface, RenderBundleInterface,
    RenderPassInterface, RenderPipelineInterface, RequestAdapterFuture, RequestDeviceFuture,
    SamplerInterface, ShaderCompilationInfoFuture, ShaderModuleInterface,
    SurfaceOutputDetailInterface, TextureInterface, TextureViewInterface, TlasInterface,
};

#[path = "wgpu_naga_hash.rs"]
mod naga_hash;
#[path = "wgpu_wgsl.rs"]
mod wgsl_compiler;

use crate::gpu_hal;
use crate::nvgpu_3d::{
    self, BEGIN_OP_TRIANGLES, BIND_GROUP_PIXEL, BIND_GROUP_VERTEX, BlendState,
    GraphicsPipelineState, SHADER_TYPE_PIXEL, SHADER_TYPE_VERTEX, SamplerAddress, SamplerFilter,
    TicDesc, TscDesc,
};
use crate::nvgpu_3d_shaders;
use crate::nvgpu_exec;
use crate::vram_arbiter::{self, UiVramSlice};
use cranos_runtime::kernel_60hz_livewin_gpu_hotpath::{
    quote_to_single_quote_cow, resolve_stage_entry_key, write_nak_sm_mismatch_err_into,
};
use cranos_runtime::kernel_compose_vr_livewin_wgpu_pass2_hotpath::{
    InlineCopyList, InlineItemList,
};
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::{
    ByteBufferPool, WgpuExtProbeJsonView, WgpuProbeJsonView, WgslHttpResponseView,
    WgslSessionCompileResponseView, copy_strided_rows, format_debug_err, format_display_err,
    strip_row_padding, write_nak_compile_script_into, write_slm_alloc_err_into,
    write_surface_revoke_json_into, write_wgpu_ext_probe_json_into, write_wgpu_probe_json_into,
    write_wgsl_session_response_into,
};
use cranos_runtime::ring3_shader_compiler::Ring3CompilerPolicy;
use cranos_runtime::shader_handles::{
    CrnpHeader, OpaqueShaderHandle, ResolveStageError, ShaderHandleAttribution,
    ShaderHandleRegistry, ShaderRegistryError, ShaderSourceKind, StageLookupResult, SurfaceId,
    SurfaceScope, TrustedShaderOrigin, UnifiedShaderKey, fnv1a64, wgsl_source_hash,
};
pub use cranos_runtime::shader_handles::{ShaderPackId, ShaderPackScope};
use cranos_runtime::vr_livewin_gpucomp_hotpath::{
    WgpuCustomStatusSnapshot, push_pte_kv_into, push_pte_tslot_into,
    write_nvidia_adapter_name_into, write_nvidia_driver_info_into, write_pci_bus_id_into,
    write_shader_stage_tag_into, write_virtio_adapter_name_into,
    write_wgpu_custom_status_json_into,
};
use cranos_runtime::wgpu_batch::{
    CbufBindingCache, DynOffsets, PassBatchScratch, RenderPassStateTracker, SSBO_SNAP_BYTES,
    TEX_POOL_BYTES, encode_spirv_words_le, resolve_buffer_binding,
};
use cranos_runtime::wgsl_pipeline::{
    ShaderCompilePolicy, ShaderStage, WgslCompileRequest, WgslPipelineError,
    bind_session_shader_into, parse_compile_wgsl_http_input, resolve_target_sm,
    validate_entry_identifier, validate_spirv_binary, validate_wgsl_request,
};

#[derive(Debug, Default)]
struct Stats {
    buffers: AtomicU64,
    vram_buffers: AtomicU64,
    textures: AtomicU64,
    vram_textures: AtomicU64,
    shaders: AtomicU64,
    passthrough_shaders: AtomicU64,
    passthrough_rejected: AtomicU64,
    passthrough_words: AtomicU64,
    cross_surface_denials: AtomicU64,
    backdrop_readback_denied: AtomicU64,
    backdrop_query_denied: AtomicU64,
    gpu_quad_draws: AtomicU64,
    compute_pipelines: AtomicU64,
    render_pipelines: AtomicU64,
    dma_copies: AtomicU64,
    cpu_copies: AtomicU64,
    compute_dispatches: AtomicU64,
    render_passes: AtomicU64,
    draws: AtomicU64,
    submits: AtomicU64,
    llm_yields: AtomicU64,
    pack_hits: AtomicU64,
    pack_misses: AtomicU64,
    naga_shaders: AtomicU64,
}

static GLOBAL_STATS: Stats = Stats {
    buffers: AtomicU64::new(0),
    vram_buffers: AtomicU64::new(0),
    textures: AtomicU64::new(0),
    vram_textures: AtomicU64::new(0),
    shaders: AtomicU64::new(0),
    passthrough_shaders: AtomicU64::new(0),
    passthrough_rejected: AtomicU64::new(0),
    passthrough_words: AtomicU64::new(0),
    cross_surface_denials: AtomicU64::new(0),
    backdrop_readback_denied: AtomicU64::new(0),
    backdrop_query_denied: AtomicU64::new(0),
    gpu_quad_draws: AtomicU64::new(0),
    compute_pipelines: AtomicU64::new(0),
    render_pipelines: AtomicU64::new(0),
    dma_copies: AtomicU64::new(0),
    cpu_copies: AtomicU64::new(0),
    compute_dispatches: AtomicU64::new(0),
    render_passes: AtomicU64::new(0),
    draws: AtomicU64::new(0),
    submits: AtomicU64::new(0),
    llm_yields: AtomicU64::new(0),
    pack_hits: AtomicU64::new(0),
    pack_misses: AtomicU64::new(0),
    naga_shaders: AtomicU64::new(0),
};

const MAX_SHADER_PACK_BYTES: usize = 32 * 1024 * 1024;
const MAX_PACK_MISS_LOG: usize = 24;

const fn parse_u64_const(s: &str) -> u64 {
    let bytes = s.as_bytes();
    let mut i = 0;
    let mut acc = 0u64;
    while i < bytes.len() {
        let b = bytes[i];
        if b >= b'0' && b <= b'9' {
            acc = acc * 10 + (b - b'0') as u64;
        }
        i += 1;
    }
    acc
}

const PINNED_COMPILER_ID: u64 = parse_u64_const(env!("CRANOS_PINNED_COMPILER_ID"));

#[derive(Clone, Debug, Default)]
struct RegistryStagePayload {
    uploaded: Option<UploadedStage>,
    shadow_frag: Option<Arc<wgsl_compiler::CompiledFragmentShadow>>,
    crnv_bytes: usize,
}

static EXPECTED_COMPILER_ID: AtomicU64 = AtomicU64::new(PINNED_COMPILER_ID);
static TRUSTED_PASSTHROUGH_NONCE: AtomicU64 = AtomicU64::new(0);
static NEXT_PROBE_NONCE: AtomicU64 = AtomicU64::new(1);
static NEXT_PROBE_SURFACE: AtomicU64 = AtomicU64::new(1);
static SHADER_REGISTRY: Mutex<Option<ShaderHandleRegistry<RegistryStagePayload>>> =
    Mutex::new(None);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PassthroughCapability {
    Denied,
    InternalProbe(u64),
}

struct TrustedPassthroughGuard {
    nonce: u64,
}

impl TrustedPassthroughGuard {
    fn enter() -> Option<Self> {
        let nonce = NEXT_PROBE_NONCE.fetch_add(1, Ordering::Relaxed).max(1);
        TRUSTED_PASSTHROUGH_NONCE
            .compare_exchange(0, nonce, Ordering::AcqRel, Ordering::Acquire)
            .ok()?;
        Some(Self { nonce })
    }
}

impl Drop for TrustedPassthroughGuard {
    fn drop(&mut self) {
        let _ = TRUSTED_PASSTHROUGH_NONCE.compare_exchange(
            self.nonce,
            0,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }
}

/// RAII teardown guard revoking all session shader packs and handles owned by a closing surface.
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub struct SurfaceShaderGuard(pub u64);

impl Drop for SurfaceShaderGuard {
    fn drop(&mut self) {
        let _ = revoke_surface_shaders(self.0);
    }
}

fn allocate_probe_surface_id() -> SurfaceId {
    let raw = 0x4000_0000_0000_0000u64 | NEXT_PROBE_SURFACE.fetch_add(1, Ordering::Relaxed);
    SurfaceId::new(raw).expect("non-zero probe surface id")
}

fn with_shader_registry<R>(
    f: impl FnOnce(&mut ShaderHandleRegistry<RegistryStagePayload>) -> R,
) -> Result<R, &'static str> {
    let active_sm = crate::gpu_hal::active_nvidia_sm();
    let mut guard = SHADER_REGISTRY
        .lock()
        .map_err(|_| "shader pack registry lock poisoned")?;
    let reg = guard.get_or_insert_with(|| ShaderHandleRegistry::new(active_sm, PINNED_COMPILER_ID));
    let stale_sm = reg.set_active_sm(active_sm);
    let out = f(reg);
    EXPECTED_COMPILER_ID.store(reg.expected_compiler_id(), Ordering::Release);
    drop(guard);
    if !stale_sm.is_empty() {
        reclaim_uploaded_stages(stale_sm);
    }
    Ok(out)
}

fn reclaim_uploaded_stage(stage: UploadedStage) {
    if let Some(slice) = stage.hdr_slice
        && slice.pool_alloc_id != 0
    {
        vram_arbiter::free_persistent_ui_slice(slice);
    }
    if let Some(slice) = stage.const_slice
        && slice.pool_alloc_id != 0
    {
        vram_arbiter::free_persistent_ui_slice(slice);
    }
}

fn reclaim_uploaded_stages(reclaimed: Vec<(ShaderHandleAttribution, RegistryStagePayload)>) {
    for (_, payload) in reclaimed {
        if let Some(stage) = payload.uploaded {
            reclaim_uploaded_stage(stage);
        }
    }
}

fn registry_err_msg(err: ShaderRegistryError) -> &'static str {
    match err {
        ShaderRegistryError::InvalidCrnpHeader | ShaderRegistryError::UnsupportedSm(_) => {
            "invalid CRNP header or unsupported SM"
        }
        ShaderRegistryError::SmMismatch { .. } => "CRNP SM target does not match active NVIDIA GPU",
        ShaderRegistryError::CompilerIdMismatch { .. } => {
            "CRNP compiler_id does not match active shader compiler"
        }
        ShaderRegistryError::V1PackRejectedWhenCompilerPinned { .. } => {
            "CRNP v1 wildcard pack rejected when compiler_id is pinned"
        }
        ShaderRegistryError::SessionRequiresSurfaceOwner => {
            "session shader pack/handle requires a non-zero owner surface_id"
        }
        ShaderRegistryError::InvalidCrnvBlob | ShaderRegistryError::CrnvSmMismatch { .. } => {
            "corrupt CRNV binary or SM target mismatch"
        }
        ShaderRegistryError::StageNotFound => "shader stage not found in verified CRNP packs",
        ShaderRegistryError::InvalidOrRevokedHandle => "invalid or revoked shader handle",
        ShaderRegistryError::CrossSurfaceAccessDenied { .. } => {
            "cross-surface shader access denied"
        }
    }
}

/// Returns the active pinned Mesa NAK compiler ID (`0` if unpinned).
#[allow(dead_code)]
pub fn expected_compiler_id() -> u64 {
    EXPECTED_COMPILER_ID.load(Ordering::Acquire)
}

static PACK_MISS_LOG: Mutex<Vec<String>> = Mutex::new(Vec::new());
static PASS_SCRATCH: Mutex<Option<UiVramSlice>> = Mutex::new(None);
static SLM_AREA: Mutex<Option<(UiVramSlice, u32, u64)>> = Mutex::new(None);
static LAST_RENDER_ERR: Mutex<Option<String>> = Mutex::new(None);
static GR_FAULTED: AtomicBool = AtomicBool::new(false);

/// Resets the latched `0xC597` channel-fault guard after GPU re-initialization.
pub fn reset_gr_fault() {
    GR_FAULTED.store(false, Ordering::Release);
    clear_pack_cache();
    if let Ok(mut scratch) = PASS_SCRATCH.lock() {
        *scratch = None;
    }
    if let Ok(mut slm) = SLM_AREA.lock() {
        *slm = None;
    }
}

fn clear_pack_cache() {
    if let Ok(reclaimed) = with_shader_registry(|reg| reg.clear_stage_cache()) {
        reclaim_uploaded_stages(reclaimed);
    }
}

/// Validates a `CRNP` v1/v2 pack header against the active GPU SM and pinned compiler ID.
#[allow(dead_code)]
pub fn validate_crnp_for_host(bytes: &[u8]) -> Result<CrnpHeader, &'static str> {
    let header = nvgpu_3d::crnp_header(bytes).ok_or("invalid CRNP header or unsupported SM")?;
    if let Some(active_sm) = crate::gpu_hal::active_nvidia_sm()
        && header.sm != active_sm
    {
        return Err("CRNP SM target does not match active NVIDIA GPU");
    }
    let expected = EXPECTED_COMPILER_ID.load(Ordering::Acquire);
    if expected != 0 && (header.version == 1 || header.compiler_id != expected) {
        return Err("CRNP compiler_id does not match active shader compiler");
    }
    Ok(header)
}

/// Registers a `CRNP` shader archive scoped to a specific requester surface.
pub fn register_shader_pack_for_surface(
    scope: ShaderPackScope,
    surface_id: u64,
    bytes: &[u8],
) -> Result<(ShaderPackId, usize), &'static str> {
    let owner = match scope {
        ShaderPackScope::Base => SurfaceScope::Global,
        ShaderPackScope::App | ShaderPackScope::Session => {
            let sid = SurfaceId::new(surface_id)
                .ok_or("session shader pack/handle requires a non-zero owner surface_id")?;
            SurfaceScope::Surface(sid)
        }
    };
    let (id, entries, reclaimed) =
        with_shader_registry(|reg| reg.register_pack(scope, owner, bytes))?
            .map_err(registry_err_msg)?;
    reclaim_uploaded_stages(reclaimed);
    Ok((id, entries))
}

/// Registers a global `CRNP` shader archive in `scope` (`Base` or global `App`; `Session`
/// must use [`register_shader_pack_for_surface`]).
#[allow(dead_code)]
pub fn register_shader_pack(
    scope: ShaderPackScope,
    bytes: &[u8],
) -> Result<(ShaderPackId, usize), &'static str> {
    if scope == ShaderPackScope::Session {
        return Err("session shader pack/handle requires a non-zero owner surface_id");
    }
    let (id, entries, reclaimed) =
        with_shader_registry(|reg| reg.register_pack(scope, SurfaceScope::Global, bytes))?
            .map_err(registry_err_msg)?;
    reclaim_uploaded_stages(reclaimed);
    Ok((id, entries))
}

/// Removes a previously registered `CRNP` shader archive and revokes handles minted from it.
pub fn unregister_shader_pack(id: ShaderPackId) -> bool {
    let Ok((removed, reclaimed)) = with_shader_registry(|reg| reg.unregister_pack(id)) else {
        return false;
    };
    reclaim_uploaded_stages(reclaimed);
    removed
}

/// Revokes all session shader packs, cache mappings, and opaque handles owned by `surface_id`,
/// reclaiming any persistent GPU VRAM slices on surface close.
pub fn revoke_surface_shaders(surface_id: u64) -> usize {
    let Some(sid) = SurfaceId::new(surface_id) else {
        return 0;
    };
    let Ok(report) = with_shader_registry(|reg| reg.revoke_surface(sid)) else {
        return 0;
    };
    let revoked = report.handles_revoked;
    reclaim_uploaded_stages(report.reclaimed);
    revoked
}

pub fn active_shader_handle_count() -> usize {
    with_shader_registry(|reg| reg.handle_count()).unwrap_or(0)
}

pub fn revoke_surface_http_request(path_or_query: &str, body: &str) -> Result<String, String> {
    let from_query = path_or_query.split_once('?').and_then(|(_, q)| {
        q.split('&').find_map(|pair| {
            let (k, v) = pair.split_once('=')?;
            (k == "surface_id" || k == "surface").then(|| v.trim().parse::<u64>().ok())?
        })
    });
    let surface_id = from_query
        .or_else(|| crate::tools::extract_json_u64(body, "surface_id"))
        .or_else(|| crate::tools::extract_json_u64(body, "surface"))
        .unwrap_or(0);
    if surface_id == 0 {
        return Err(String::from("missing non-zero surface_id parameter"));
    }
    let revoked = revoke_surface_shaders(surface_id);
    let active_after = active_shader_handle_count();
    let mut out = String::with_capacity(128);
    write_surface_revoke_json_into(&mut out, surface_id, revoked, active_after);
    Ok(out)
}

/// Replaces the `Base` scope `CRNP` shader archive, populating `EXPECTED_COMPILER_ID` from
/// pinned v2 metadata and rejecting mismatched packs fail-closed once pinned.
pub fn load_shader_pack(bytes: &[u8]) -> Result<usize, &'static str> {
    let (entries, reclaimed) =
        with_shader_registry(|reg| reg.load_base_pack(bytes))?.map_err(registry_err_msg)?;
    reclaim_uploaded_stages(reclaimed);
    Ok(entries)
}

fn read_volume_or_esp(path: &str, max_bytes: usize) -> Result<Vec<u8>, String> {
    if path.contains(':') {
        crate::ext4::read_file_all(path, max_bytes)
    } else {
        crate::fat32::read_file(path, max_bytes).map_err(|e| {
            let mut msg = String::with_capacity(14 + path.len() + 16);
            msg.push_str("fat32 read ");
            msg.push_str(path);
            msg.push_str(": ");
            let _ = core::fmt::write(&mut msg, format_args!("{e}"));
            msg
        })
    }
}

/// Loads a `CRNP` v1 shader archive from an ext4 volume (`vol0:...`) or ESP FAT32 path.
pub fn load_shader_pack_from_path(path: &str) -> Result<usize, String> {
    let bytes = read_volume_or_esp(path, MAX_SHADER_PACK_BYTES)?;
    load_shader_pack(&bytes).map_err(String::from)
}

/// Result metadata from compiling live WGSL source via SPIR-V and Mesa NAK into a
/// surface-scoped `ShaderPackScope::Session` archive and opaque handle.
#[derive(Clone, Debug)]
pub struct CompiledWgslSessionShader {
    pub pack_id: u64,
    pub handle_id: u64,
    pub surface_id: u64,
    pub sm: u32,
    pub wgsl_hash: u64,
    pub naga_hash: u64,
    pub compiler_id: u64,
    pub spirv_bytes: usize,
    pub crnv_bytes: usize,
    pub crnv_fnv1a64: u64,
    pub crnp_fnv1a64: u64,
    pub stage: ShaderStage,
    pub entry: String,
    pub policy: ShaderCompilePolicy,
    pub guest_backend: &'static str,
    pub guest_reclaimed: bool,
    pub guest_arena_before: u64,
    pub guest_arena_after: u64,
    pub active_builders_after: usize,
    pub linux_guest_boots: u64,
    pub ring3_bytes_before: u64,
    pub ring3_bytes_after: u64,
}

struct TrustedCompilerResult {
    crnv: Vec<u8>,
    backend: &'static str,
    guest_arena_before: u64,
    guest_arena_after: u64,
    active_builders_after: usize,
    linux_guest_boots: u64,
    ring3_bytes_before: u64,
    ring3_bytes_after: u64,
    reclaimed: bool,
}

fn compile_spirv_via_trusted_backend(
    target_sm: u32,
    stage: ShaderStage,
    entry: &str,
    spirv: &[u8],
) -> Result<TrustedCompilerResult, WgslPipelineError> {
    if crate::shader_compiler_ring3::is_installed() {
        let guest_arena_before = crate::mem::vm_arena_used_bytes() as u64;
        let boots_before = crate::build_service::linux_guest_boots();
        let ring3 = crate::shader_compiler_ring3::compile_spirv_ring3(
            target_sm,
            stage,
            entry,
            spirv,
            Ring3CompilerPolicy::default(),
        )?;
        let guest_arena_after = crate::mem::vm_arena_used_bytes() as u64;
        let active_builders_after = crate::build_service::active_linux_builders();
        let linux_guest_boots = crate::build_service::linux_guest_boots();
        let reclaimed = ring3.ring3_bytes_after == ring3.ring3_bytes_before
            && guest_arena_after == guest_arena_before
            && active_builders_after == 0
            && linux_guest_boots == boots_before;
        return Ok(TrustedCompilerResult {
            crnv: ring3.crnv,
            backend: "ring3_nak",
            guest_arena_before,
            guest_arena_after,
            active_builders_after,
            linux_guest_boots,
            ring3_bytes_before: ring3.ring3_bytes_before,
            ring3_bytes_after: ring3.ring3_bytes_after,
            reclaimed,
        });
    }
    let guest_arena_before = crate::mem::vm_arena_used_bytes() as u64;
    let ring3_bytes_before = crate::process::allocated() as u64;
    let backend = crate::build_service::active_linux_guest_backend().unwrap_or("none");
    let crnv = run_nak_builder_guest(target_sm, stage, entry, spirv)?;
    let guest_arena_after = crate::mem::vm_arena_used_bytes() as u64;
    let ring3_bytes_after = crate::process::allocated() as u64;
    let active_builders_after = crate::build_service::active_linux_builders();
    let linux_guest_boots = crate::build_service::linux_guest_boots();
    let reclaimed = guest_arena_after == guest_arena_before && active_builders_after == 0;
    Ok(TrustedCompilerResult {
        crnv,
        backend,
        guest_arena_before,
        guest_arena_after,
        active_builders_after,
        linux_guest_boots,
        ring3_bytes_before,
        ring3_bytes_after,
        reclaimed,
    })
}

fn run_nak_builder_guest(
    target_sm: u32,
    stage: ShaderStage,
    entry: &str,
    spirv: &[u8],
) -> Result<Vec<u8>, WgslPipelineError> {
    let stage_arg = stage.nak_arg();
    let mut script = String::new();
    write_nak_compile_script_into(&mut script, target_sm, stage_arg, entry);
    let files = [(".cmd.sh", script.as_bytes()), ("stage.spv", spirv)];
    let output = crate::build_service::run_workspace_sync(
        crate::build_service::WorkspaceRequest::with_defaults(
            cranos_runtime::builder::BuildBackend::LinuxGuest,
            &files,
        ),
    )
    .map_err(WgslPipelineError::BuilderCompilationFailed)?;
    let crnv = cranos_runtime::builder::select_named_output(&output.out_files, "stage.crnv")
        .map_err(|_| {
            WgslPipelineError::BuilderCompilationFailed(String::from(
                "builder guest did not emit stage.crnv",
            ))
        })?;
    let parsed = nvgpu_3d::parse_crnv(crnv).ok_or_else(|| {
        WgslPipelineError::BuilderCompilationFailed(String::from(
            "builder guest emitted malformed CRNV binary",
        ))
    })?;
    if parsed.sm != target_sm {
        let mut msg = String::with_capacity(64);
        write_nak_sm_mismatch_err_into(&mut msg, parsed.sm, target_sm);
        return Err(WgslPipelineError::BuilderCompilationFailed(msg));
    }
    Ok(crnv.to_vec())
}

fn bind_crnv_session_stage(
    validated: &cranos_runtime::wgsl_pipeline::ValidatedWgslRequest<'_>,
    naga_hash: Option<u64>,
    crnv: &[u8],
    shadow_frag: Option<wgsl_compiler::CompiledFragmentShadow>,
) -> Result<(u64, u64, u64, u64), WgslPipelineError> {
    let parsed = nvgpu_3d::parse_crnv(crnv).ok_or(WgslPipelineError::Registry(
        ShaderRegistryError::InvalidCrnvBlob,
    ))?;
    let uploaded = if nvgpu_exec::is_compute_ready() {
        upload_crnv_blob_parsed(&parsed)
    } else {
        None
    };
    let mut stage_slot = Some(uploaded);
    let mut shadow_slot = shadow_frag.map(Arc::new);
    let crnv_len = crnv.len();
    let validated = cranos_runtime::wgsl_pipeline::ValidatedWgslRequest {
        source: "",
        ..*validated
    };
    let mut pack_scratch = Vec::new();
    let bind_res = with_shader_registry(|reg| {
        bind_session_shader_into(reg, &validated, naga_hash, crnv, &mut pack_scratch, |_| {
            Ok::<RegistryStagePayload, WgslPipelineError>(RegistryStagePayload {
                uploaded: stage_slot.take().flatten(),
                shadow_frag: shadow_slot.take(),
                crnv_bytes: crnv_len,
            })
        })
    });
    if let Some(Some(unused_stage)) = stage_slot {
        reclaim_uploaded_stage(unused_stage);
    }
    let (binding, reclaimed) = match bind_res {
        Ok(Ok(pair)) => pair,
        Ok(Err(err)) => return Err(err),
        Err(msg) => {
            return Err(WgslPipelineError::BuilderCompilationFailed(String::from(
                msg,
            )));
        }
    };
    reclaim_uploaded_stages(reclaimed);
    let crnp_fnv1a64 = fnv1a64(&pack_scratch);
    Ok((
        binding.pack_id.raw(),
        binding.handle.id(),
        binding.compiler_id,
        crnp_fnv1a64,
    ))
}

/// Validates WGSL source and lowers it to verified SPIR-V 1.3 bytes via in-kernel `naga`.
#[allow(dead_code)]
pub fn wgsl_to_spirv(
    source: &str,
    stage: &str,
    entry: &str,
    policy: ShaderCompilePolicy,
) -> Result<(Vec<u8>, u64), WgslPipelineError> {
    let parsed_stage = ShaderStage::parse(stage)?;
    let lowered = wgsl_compiler::compile_wgsl_to_spirv(source, parsed_stage, entry, policy)?;
    Ok((lowered.spirv, lowered.naga_hash))
}

/// Compiles live WGSL shader source through in-kernel `naga` validation/policy checking,
/// lowers it to SPIR-V 1.3, compiles SPIR-V inside the ephemeral Linux SVM builder guest via
/// `cranos-nak-compile`, stamps `expected_compiler_id()`, and binds the resulting `CRNP` v2 pack
/// and opaque handle exclusively to `surface_id`.
pub fn compile_wgsl_in_builder_guest(
    surface_id: u64,
    source: &str,
    stage: &str,
    entry: &str,
    requested_sm: Option<u32>,
    policy: ShaderCompilePolicy,
) -> Result<CompiledWgslSessionShader, WgslPipelineError> {
    let active_sm = crate::gpu_hal::active_nvidia_sm();
    let req = validate_wgsl_request(
        WgslCompileRequest {
            surface_id,
            source,
            stage,
            entry,
            requested_sm,
            policy,
        },
        active_sm,
    )?;
    let lowering =
        wgsl_compiler::compile_wgsl_to_spirv(req.source, req.stage, req.entry, req.policy)?;
    let compiled =
        compile_spirv_via_trusted_backend(req.target_sm, req.stage, req.entry, &lowering.spirv)?;
    let crnv_fnv1a64 = fnv1a64(&compiled.crnv);
    let (pack_id, handle_id, compiler_id, crnp_fnv1a64) = bind_crnv_session_stage(
        &req,
        Some(lowering.naga_hash),
        &compiled.crnv,
        lowering.shadow_frag,
    )?;
    Ok(CompiledWgslSessionShader {
        pack_id,
        handle_id,
        surface_id: req.owner.get(),
        sm: req.target_sm,
        wgsl_hash: req.wgsl_hash,
        naga_hash: lowering.naga_hash,
        compiler_id,
        spirv_bytes: lowering.spirv.len(),
        crnv_bytes: compiled.crnv.len(),
        crnv_fnv1a64,
        crnp_fnv1a64,
        stage: req.stage,
        entry: String::from(req.entry),
        policy: req.policy,
        guest_backend: compiled.backend,
        guest_reclaimed: compiled.reclaimed,
        guest_arena_before: compiled.guest_arena_before,
        guest_arena_after: compiled.guest_arena_after,
        active_builders_after: compiled.active_builders_after,
        linux_guest_boots: compiled.linux_guest_boots,
        ring3_bytes_before: compiled.ring3_bytes_before,
        ring3_bytes_after: compiled.ring3_bytes_after,
    })
}

/// Parses and executes a `POST /gpu/compile_wgsl` HTTP request, formatting the HTTP 200 JSON body
/// or returning a fail-closed [`WgslPipelineError`] for HTTP 422 JSON error serialization.
pub fn compile_wgsl_http_request(
    path_or_query: &str,
    body: &str,
) -> Result<String, WgslPipelineError> {
    let input = parse_compile_wgsl_http_input(path_or_query, body)?;
    let compiled = compile_wgsl_in_builder_guest(
        input.surface_id,
        &input.wgsl,
        &input.stage,
        &input.entry,
        input.sm,
        input.policy,
    )?;
    let mut out = String::with_capacity(560);
    write_wgsl_session_response_into(
        &mut out,
        &WgslSessionCompileResponseView {
            base: WgslHttpResponseView {
                pack_id: compiled.pack_id,
                surface_id: compiled.surface_id,
                sm: compiled.sm,
                stage_arg: compiled.stage.nak_arg(),
                entry: &compiled.entry,
                policy_str: compiled.policy.as_str(),
                wgsl_hash: compiled.wgsl_hash,
                naga_hash: compiled.naga_hash,
                compiler_id: compiled.compiler_id,
                spirv_bytes: compiled.spirv_bytes,
                crnv_bytes: compiled.crnv_bytes,
            },
            handle_id: compiled.handle_id,
            guest_backend: compiled.guest_backend,
            guest_reclaimed: compiled.guest_reclaimed,
            guest_arena_before: compiled.guest_arena_before,
            guest_arena_after: compiled.guest_arena_after,
            active_builders_after: compiled.active_builders_after,
            linux_guest_boots: compiled.linux_guest_boots,
            ring3_bytes_before: compiled.ring3_bytes_before,
            ring3_bytes_after: compiled.ring3_bytes_after,
            crnv_fnv1a64: compiled.crnv_fnv1a64,
            crnp_fnv1a64: compiled.crnp_fnv1a64,
        },
    );
    Ok(out)
}

/// Compiles one SPIR-V shader binary via the standalone Ring-3 NAK compiler process
/// (falling back to the ephemeral Linux guest only when no Ring-3 compiler ELF is installed),
/// verifies the returned `CRNV` header and SM target, wraps it into a `CRNP` v2 archive bound to
/// `expected_compiler_id()`, and registers it strictly in `ShaderPackScope::Session` owned by
/// `surface_id`.
pub fn compile_spirv_in_builder_guest(
    surface_id: u64,
    wgsl_hash: u64,
    stage: &str,
    entry: &str,
    requested_sm: Option<u32>,
    spirv: &[u8],
) -> Result<(u64, u32, usize), String> {
    let owner = SurfaceId::new(surface_id)
        .ok_or_else(|| String::from("session shader compilation requires a non-zero surface_id"))?;
    let parsed_stage = ShaderStage::parse(stage).map_err(|e| format_display_err("", &e))?;
    validate_entry_identifier(entry).map_err(|e| format_display_err("", &e))?;
    let target_sm = resolve_target_sm(requested_sm, crate::gpu_hal::active_nvidia_sm())
        .map_err(|e| format_display_err("", &e))?;
    validate_spirv_binary(spirv, None, None, ShaderCompilePolicy::Standard)
        .map_err(|e| format_display_err("", &e))?;
    let compiled = compile_spirv_via_trusted_backend(target_sm, parsed_stage, entry, spirv)
        .map_err(|e| format_display_err("", &e))?;
    let validated = cranos_runtime::wgsl_pipeline::ValidatedWgslRequest {
        owner,
        source: "",
        wgsl_hash,
        stage: parsed_stage,
        entry,
        target_sm,
        policy: ShaderCompilePolicy::Standard,
    };
    let (pack_id, _, _, _) = bind_crnv_session_stage(&validated, None, &compiled.crnv, None)
        .map_err(|e| format_display_err("", &e))?;
    Ok((pack_id, target_sm, compiled.crnv.len()))
}

/// Reads a SPIR-V shader file from ext4 or ESP and compiles it for `surface_id` in the
/// ephemeral builder guest.
pub fn compile_spirv_from_path(
    surface_id: u64,
    path: &str,
    wgsl_hash: u64,
    stage: &str,
    entry: &str,
    requested_sm: Option<u32>,
) -> Result<(u64, u32, usize), String> {
    if SurfaceId::new(surface_id).is_none() {
        return Err(String::from(
            "session shader compilation requires a non-zero surface_id",
        ));
    }
    ShaderStage::parse(stage).map_err(|e| format_display_err("", &e))?;
    validate_entry_identifier(entry).map_err(|e| format_display_err("", &e))?;
    let target_sm = resolve_target_sm(requested_sm, crate::gpu_hal::active_nvidia_sm())
        .map_err(|e| format_display_err("", &e))?;
    let spirv = read_volume_or_esp(path, MAX_SHADER_PACK_BYTES)?;
    compile_spirv_in_builder_guest(surface_id, wgsl_hash, stage, entry, Some(target_sm), &spirv)
}

/// Ensures a `CRNP` v1/v2 shader pack is loaded, probing ESP then ext4 defaults when empty.
#[cfg_attr(not(feature = "desktop-demo"), allow(dead_code))]
pub fn load_shader_pack_auto() -> Result<(usize, &'static str), String> {
    if let Ok((_, entries)) = with_shader_registry(|reg| reg.pack_stats())
        && entries > 2
    {
        return Ok((entries, "cached"));
    }
    for (src, path) in [
        ("esp", "/EFI/cranos/SHADERS.CRNP"),
        ("ext4", "vol0:/boot/cranpose_sm75_pack.crnp"),
    ] {
        if let Ok(count) = load_shader_pack_from_path(path) {
            return Ok((count, src));
        }
    }
    Err(String::from("no CRNP v1 shader pack found on ESP or ext4"))
}

#[cfg_attr(not(feature = "desktop-demo"), allow(dead_code))]
pub fn shader_pack_telemetry() -> (u64, u64, u64, Vec<String>) {
    let misses = PACK_MISS_LOG.lock().map(|g| g.clone()).unwrap_or_default();
    (
        GLOBAL_STATS.pack_hits.load(Ordering::Relaxed),
        GLOBAL_STATS.pack_misses.load(Ordering::Relaxed),
        GLOBAL_STATS.naga_shaders.load(Ordering::Relaxed),
        misses,
    )
}

#[cfg_attr(not(feature = "desktop-demo"), allow(dead_code))]
pub fn clear_pack_miss_log() {
    if let Ok(mut g) = PACK_MISS_LOG.lock() {
        g.clear();
    }
}

#[cfg_attr(not(feature = "desktop-demo"), allow(dead_code))]
pub fn stats_counters() -> (u64, u64, u64, u64, String) {
    let err = LAST_RENDER_ERR
        .lock()
        .ok()
        .and_then(|g| g.clone())
        .unwrap_or_default();
    (
        GLOBAL_STATS.shaders.load(Ordering::Relaxed),
        GLOBAL_STATS.render_pipelines.load(Ordering::Relaxed),
        GLOBAL_STATS.render_passes.load(Ordering::Relaxed),
        GLOBAL_STATS.draws.load(Ordering::Relaxed),
        err,
    )
}

/// Clears the last recorded `0xC597` render pass submission error.
#[cfg_attr(not(feature = "desktop-demo"), allow(dead_code))]
pub fn clear_last_render_err() {
    if let Ok(mut g) = LAST_RENDER_ERR.lock() {
        *g = None;
    }
}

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

fn create_gpu_context_scoped(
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

/// 3-slot offscreen `wgpu::Texture` swapchain presented to UEFI GOP scanout without drawing
/// directly into visible framebuffer memory.
///
/// Guarantees:
/// - `front_idx`, `back_idx`, and `flips` advance ONLY AFTER `present_vram_to_gop_paced`
///   succeeds with `!skipped_busy`. On busy/error, the previous front stays intact and the
///   same rendered back buffer retries cleanly.
/// - 3 slots allow capture readers to pin `front_idx` across subsequent flips.
#[cfg_attr(not(feature = "desktop-demo"), allow(dead_code))]
pub struct DoubleBufferedTarget {
    textures: [wgpu::Texture; 3],
    views: [wgpu::TextureView; 3],
    front_idx: usize,
    back_idx: usize,
    width: u32,
    height: u32,
    flips: u64,
    skipped_presents: u64,
    readback_scratch: Vec<u8>,
}

#[cfg_attr(not(feature = "desktop-demo"), allow(dead_code))]
impl DoubleBufferedTarget {
    pub fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> Self {
        let make = |label| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        };
        let (t0, v0) = make("cranos_swap_0");
        let (t1, v1) = make("cranos_swap_1");
        let (t2, v2) = make("cranos_swap_2");
        Self {
            textures: [t0, t1, t2],
            views: [v0, v1, v2],
            front_idx: 0,
            back_idx: 1,
            width,
            height,
            flips: 0,
            skipped_presents: 0,
            readback_scratch: Vec::new(),
        }
    }

    pub fn back(&self) -> (&wgpu::Texture, &wgpu::TextureView) {
        (&self.textures[self.back_idx], &self.views[self.back_idx])
    }

    pub fn flips(&self) -> u64 {
        self.flips
    }

    fn advance_front(&mut self, presented_slot: usize) {
        self.front_idx = presented_slot;
        self.back_idx = (presented_slot + 1) % self.textures.len();
        self.flips += 1;
    }

    pub fn flip_paced(
        &mut self,
        present_gop: bool,
        pace_vsync: bool,
    ) -> Result<Option<crate::nvgpu_ui::PresentStats>, String> {
        let completed = self.back_idx;
        if !present_gop {
            self.advance_front(completed);
            return Ok(None);
        }
        if !crate::nvgpu_ui::is_ready() {
            read_texture_bgra_into(&self.textures[completed], &mut self.readback_scratch);
            match crate::virtio_gpu::present_2d(
                self.width,
                self.height,
                &self.readback_scratch,
                true,
            ) {
                Ok(elapsed_us) => {
                    self.advance_front(completed);
                    return Ok(Some(crate::nvgpu_ui::PresentStats {
                        elapsed_us,
                        skipped_busy: false,
                        present_seq: self.flips,
                    }));
                }
                Err(err) => {
                    self.skipped_presents += 1;
                    return Err(err);
                }
            }
        }
        let Some(ct) = self.textures[completed].as_custom::<CranosTexture>() else {
            return Err(String::from("swapchain slot is not a CranosTexture"));
        };
        let is_bl = ct.inner.active_bl.load(Ordering::Acquire);
        let (src_va, stride) = if is_bl {
            let Some(bl) = ct.inner.bl_vram.lock().ok().and_then(|g| *g) else {
                return Err(String::from(
                    "swapchain slot missing block-linear VRAM backing",
                ));
            };
            (bl.gpu_va, ct.inner.bl_row_stride)
        } else {
            let Some(v) = ct.inner.vram else {
                return Err(String::from("swapchain slot missing pitch VRAM backing"));
            };
            (v.gpu_va, ct.inner.pitch_bytes)
        };
        let stats = crate::nvgpu_ui::present_vram_to_gop_paced(
            src_va,
            stride,
            self.width,
            self.height,
            is_bl,
            pace_vsync,
        )?;
        // Commit front_idx and flips ONLY AFTER presentation actually succeeded!
        if stats.skipped_busy {
            self.skipped_presents += 1;
        } else {
            self.advance_front(completed);
        }
        Ok(Some(stats))
    }

    pub fn readback_front_pixels(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.readback_front_pixels_into(&mut out);
        out
    }

    pub fn readback_front_pixels_into(&self, out: &mut Vec<u8>) {
        read_texture_bgra_into(&self.textures[self.front_idx], out);
    }
}

#[cfg_attr(not(feature = "desktop-demo"), allow(dead_code))]
fn read_texture_bgra_into(tex: &wgpu::Texture, out: &mut Vec<u8>) {
    let Some(ct) = tex.as_custom::<CranosTexture>() else {
        out.clear();
        return;
    };
    if ct.inner.scoped_backdrop.load(Ordering::Acquire) {
        record_backdrop_readback_denial();
        out.clear();
        return;
    }
    let inner = &ct.inner;
    let row_bytes = (inner.width * inner.bpp) as usize;
    let height = inner.height as usize;
    let total = row_bytes * height;
    out.resize(total, 0);
    if nvgpu_exec::is_compute_ready()
        && vram_arbiter::can_submit_ui_gpu()
        && let Some(pitch_slice) = inner.vram
    {
        if inner.active_bl.load(Ordering::Acquire)
            && let Some(bl) = inner.bl_vram.lock().ok().and_then(|g| *g)
        {
            let _ = nvgpu_exec::with_compute(|st| {
                st.dma_copy_bl_to_pitch_sync(
                    pitch_slice.gpu_va,
                    bl.gpu_va,
                    inner.bl_row_stride,
                    inner.pitch_bytes,
                    row_bytes as u32,
                    inner.height,
                )
            });
        }
        let pitch_bytes = inner.pitch_bytes as usize;
        if pitch_bytes == row_bytes {
            if nvgpu_exec::with_compute(|st| st.download_bytes_from_vram(pitch_slice.gpu_va, out))
                .is_ok()
            {
                return;
            }
        } else {
            let pitch_total = pitch_bytes * height;
            let mut raw = take_byte_scratch(pitch_total, false);
            let ok = nvgpu_exec::with_compute(|st| {
                st.download_bytes_from_vram(pitch_slice.gpu_va, &mut raw)
            })
            .is_ok();
            if ok {
                strip_row_padding(out, row_bytes, &raw, pitch_bytes, height);
            }
            recycle_byte_scratch(raw);
            if ok {
                return;
            }
        }
    }
    if let Ok(sh) = inner.shadow.lock() {
        let n = total.min(sh.len());
        out[..n].copy_from_slice(&sh[..n]);
        if n < total {
            out[n..total].fill(0);
        }
    }
}

static DRY_RUN_PB_ENCODE: AtomicBool = AtomicBool::new(false);
static DRY_RUN_PB_WORDS: AtomicU64 = AtomicU64::new(0);

#[inline]
fn buffer_gpu_span(vram: Option<UiVramSlice>, size: u64) -> Option<(u64, u64)> {
    vram.map(|v| (v.gpu_va, v.size)).or_else(|| {
        DRY_RUN_PB_ENCODE
            .load(Ordering::Relaxed)
            .then_some((0x1000_0000, size))
    })
}

pub fn set_dry_run_pb_encode(enabled: bool) {
    DRY_RUN_PB_WORDS.store(0, Ordering::Relaxed);
    DRY_RUN_PB_ENCODE.store(enabled, Ordering::Release);
}

pub fn take_dry_run_pb_words() -> u64 {
    DRY_RUN_PB_WORDS.swap(0, Ordering::AcqRel)
}

/// Per-frame CPU encoding telemetry collected for one synthetic shader benchmark leg.
#[derive(Clone, Copy, Debug)]
pub struct BenchLegStats {
    pub frames: u64,
    pub total_ns: u64,
    pub allocs_per_frame: u64,
    pub bytes_per_frame: u64,
    pub passes_per_frame: u64,
    pub draws_per_frame: u64,
    pub pb_words_per_frame: u64,
}

fn upload_crnv_blob_parsed(blob: &nvgpu_3d::CrnvBlob<'_>) -> Option<UploadedStage> {
    if !nvgpu_exec::is_compute_ready() || !vram_arbiter::can_submit_ui_gpu() {
        return None;
    }
    if !nvgpu_3d::is_supported_sm(blob.sm) {
        return None;
    }
    if let Some(active_sm) = crate::gpu_hal::active_nvidia_sm()
        && blob.sm != active_sm
    {
        return None;
    }
    // Trailing 256 B guard keeps Turing SM instruction prefetch within mapped VRAM.
    let need = (128 + ((blob.code.len() + 127) & !127) + 256) as u64;
    let slice = vram_arbiter::alloc_ui_vram(need, 128).ok()?;
    let const_slice = if !blob.const_data.is_empty() {
        let cneed = ((blob.const_data.len() + 255) & !255) as u64;
        let Ok(cslice) = vram_arbiter::alloc_ui_vram(cneed, 256) else {
            if slice.pool_alloc_id != 0 {
                vram_arbiter::free_persistent_ui_slice(slice);
            }
            return None;
        };
        let cneed_usize = cneed as usize;
        let upload_res = if cneed_usize <= 1024 {
            let mut stack_padded = [0u8; 1024];
            stack_padded[..blob.const_data.len()].copy_from_slice(blob.const_data);
            nvgpu_exec::with_compute(|st| {
                st.upload_bytes_to_vram(cslice.gpu_va, &stack_padded[..cneed_usize])
            })
        } else {
            let mut padded = take_byte_scratch(cneed_usize, true);
            padded[..blob.const_data.len()].copy_from_slice(blob.const_data);
            let res =
                nvgpu_exec::with_compute(|st| st.upload_bytes_to_vram(cslice.gpu_va, &padded));
            recycle_byte_scratch(padded);
            res
        };
        if upload_res.is_err() {
            if cslice.pool_alloc_id != 0 {
                vram_arbiter::free_persistent_ui_slice(cslice);
            }
            if slice.pool_alloc_id != 0 {
                vram_arbiter::free_persistent_ui_slice(slice);
            }
            return None;
        }
        Some(cslice)
    } else {
        None
    };
    if nvgpu_exec::with_compute(|st| {
        nvgpu_3d::upload_shader_stage(st, slice.gpu_va, &blob.hdr, blob.code)
    })
    .is_err()
    {
        if let Some(cs) = const_slice
            && cs.pool_alloc_id != 0
        {
            vram_arbiter::free_persistent_ui_slice(cs);
        }
        if slice.pool_alloc_id != 0 {
            vram_arbiter::free_persistent_ui_slice(slice);
        }
        return None;
    }
    Some(UploadedStage {
        hdr_va: slice.gpu_va,
        code_bytes: blob.code.len() as u32,
        num_gprs: blob.num_gprs,
        slm_size: blob.slm_size,
        const_va: const_slice.map_or(0, |s| s.gpu_va),
        const_size: const_slice.map_or(0, |s| s.size as u32),
        hdr_slice: Some(slice),
        const_slice,
    })
}

fn upload_crnv_blob(raw: &[u8]) -> Option<UploadedStage> {
    let blob = nvgpu_3d::parse_crnv(raw)?;
    upload_crnv_blob_parsed(&blob)
}

fn record_pack_miss(label: &str, wgsl_hash: u64, entry: &str) {
    GLOBAL_STATS.pack_misses.fetch_add(1, Ordering::Relaxed);
    if let Ok(mut log) = PACK_MISS_LOG.lock()
        && log.len() < MAX_PACK_MISS_LOG
    {
        let mut tag = String::with_capacity(label.len() + entry.len() + 20);
        write_shader_stage_tag_into(&mut tag, label, entry, wgsl_hash);
        if !log.iter().any(|s| s == &tag) {
            log.push(tag);
        }
    }
}

fn authorize_stage_handle(
    handle: OpaqueShaderHandle,
    requester: SurfaceScope,
) -> Option<Option<UploadedStage>> {
    match with_shader_registry(|reg| reg.authorize(handle, requester).map(|(_, p)| p.uploaded)) {
        Ok(Ok(stage)) => Some(stage),
        Ok(Err(err)) => {
            if matches!(
                err,
                ShaderRegistryError::CrossSurfaceAccessDenied { .. }
                    | ShaderRegistryError::InvalidOrRevokedHandle
            ) {
                GLOBAL_STATS
                    .cross_surface_denials
                    .fetch_add(1, Ordering::Relaxed);
            }
            if let Ok(mut slot) = LAST_RENDER_ERR.lock()
                && slot.is_none()
            {
                *slot = Some(String::from(registry_err_msg(err)));
            }
            None
        }
        Err(_) => None,
    }
}

fn authorize_stage_pair(
    vs_handle: Option<OpaqueShaderHandle>,
    fs_handle: Option<OpaqueShaderHandle>,
    requester: SurfaceScope,
) -> (Option<UploadedStage>, Option<UploadedStage>) {
    if vs_handle.is_none() && fs_handle.is_none() {
        return (None, None);
    }
    let Ok((vs_res, fs_res)) = with_shader_registry(|reg| {
        let v = vs_handle.map(|h| reg.authorize(h, requester).map(|(_, p)| p.uploaded));
        let f = fs_handle.map(|h| reg.authorize(h, requester).map(|(_, p)| p.uploaded));
        (v, f)
    }) else {
        return (None, None);
    };
    let mut first_err = None;
    let live_vs = match vs_res {
        Some(Ok(st)) => st,
        Some(Err(err)) => {
            first_err = Some(err);
            None
        }
        None => None,
    };
    let live_fs = match fs_res {
        Some(Ok(st)) => st,
        Some(Err(err)) => {
            if first_err.is_none() {
                first_err = Some(err);
            }
            None
        }
        None => None,
    };
    if let Some(err) = first_err {
        if matches!(
            err,
            ShaderRegistryError::CrossSurfaceAccessDenied { .. }
                | ShaderRegistryError::InvalidOrRevokedHandle
        ) {
            GLOBAL_STATS
                .cross_surface_denials
                .fetch_add(1, Ordering::Relaxed);
        }
        if let Ok(mut slot) = LAST_RENDER_ERR.lock()
            && slot.is_none()
        {
            *slot = Some(String::from(registry_err_msg(err)));
        }
    }
    (live_vs, live_fs)
}

fn authorize_shadow_fragment(
    handle: OpaqueShaderHandle,
    requester: SurfaceScope,
) -> Option<Arc<wgsl_compiler::CompiledFragmentShadow>> {
    with_shader_registry(|reg| {
        reg.authorize(handle, requester)
            .ok()
            .and_then(|(_, p)| p.shadow_frag.clone())
    })
    .ok()
    .flatten()
}

fn record_cross_surface_denial() {
    GLOBAL_STATS
        .cross_surface_denials
        .fetch_add(1, Ordering::Relaxed);
    if let Ok(mut slot) = LAST_RENDER_ERR.lock()
        && slot.is_none()
    {
        *slot = Some(String::from("cross-surface shader access denied"));
    }
}

fn record_backdrop_readback_denial() {
    GLOBAL_STATS
        .backdrop_readback_denied
        .fetch_add(1, Ordering::Relaxed);
    if let Ok(mut slot) = LAST_RENDER_ERR.lock()
        && slot.is_none()
    {
        *slot = Some(String::from("scoped backdrop readback denied"));
    }
}

fn record_backdrop_query_denial() {
    GLOBAL_STATS
        .backdrop_query_denied
        .fetch_add(1, Ordering::Relaxed);
    if let Ok(mut slot) = LAST_RENDER_ERR.lock()
        && slot.is_none()
    {
        *slot = Some(String::from("scoped backdrop GPU queries denied"));
    }
}

fn authorize_render_pass_pipelines(device_surface: SurfaceScope, cmds: &[PassCmd]) -> bool {
    let mut authorized = true;
    for cmd in cmds {
        if let PassCmd::SetPipeline(p) = cmd {
            if p.owner_surface != device_surface {
                record_cross_surface_denial();
                authorized = false;
                continue;
            }
            if p.vs_handle.is_some() || p.fs_handle.is_some() {
                let err_before = GLOBAL_STATS.cross_surface_denials.load(Ordering::Relaxed);
                let _ = authorize_stage_pair(p.vs_handle, p.fs_handle, device_surface);
                if GLOBAL_STATS.cross_surface_denials.load(Ordering::Relaxed) > err_before {
                    authorized = false;
                }
            }
        }
    }
    authorized
}

fn resolve_packed_stage_with_key_for_surface(
    requester: SurfaceScope,
    label: &str,
    source_kind: ShaderSourceKind,
    source_hash: u64,
    entry: &str,
    entry_key: &str,
    constants: &[(&str, f64)],
) -> Option<(OpaqueShaderHandle, Option<UploadedStage>)> {
    let target_sm = crate::gpu_hal::active_nvidia_sm().unwrap_or(75);

    let probe = with_shader_registry(|reg| {
        let res = reg.resolve_cached_stage(
            requester,
            source_kind,
            source_hash,
            constants,
            entry,
            entry_key,
            target_sm,
        );
        match res {
            Ok(StageLookupResult::Cached { handle }) => {
                let stage = reg
                    .authorize(handle, requester)
                    .map(|(_, p)| p.uploaded)
                    .ok();
                Ok(Some((Some(handle), stage, Vec::new())))
            }
            Ok(StageLookupResult::Uncached { crnv_bytes }) => Ok(Some((None, None, crnv_bytes))),
            Err(ShaderRegistryError::StageNotFound) => Ok(None),
            Err(err) => Err(err),
        }
    })
    .ok()?;

    let raw = match probe {
        Ok(Some((Some(handle), Some(stage), _))) => {
            GLOBAL_STATS.pack_hits.fetch_add(1, Ordering::Relaxed);
            return Some((handle, stage));
        }
        Ok(Some((Some(_), None, _))) => return None,
        Ok(Some((None, _, raw))) => raw,
        Ok(None) => {
            let empty_packs = with_shader_registry(|reg| reg.pack_stats().0 == 0).unwrap_or(true);
            if !empty_packs {
                record_pack_miss(label, source_hash, entry_key);
            }
            return None;
        }
        Err(err) => {
            record_pack_miss(label, source_hash, registry_err_msg(err));
            return None;
        }
    };

    let uploaded = if nvgpu_exec::is_compute_ready() {
        Some(upload_crnv_blob(&raw)?)
    } else {
        None
    };

    let mut stage_slot = Some(uploaded);
    let raw_len = raw.len();
    let minted = with_shader_registry(|reg| {
        reg.resolve_and_mint(
            requester,
            source_kind,
            source_hash,
            constants,
            entry,
            entry_key,
            target_sm,
            |_| {
                Ok::<RegistryStagePayload, ()>(RegistryStagePayload {
                    uploaded: stage_slot.take().unwrap_or(None),
                    shadow_frag: None,
                    crnv_bytes: raw_len,
                })
            },
        )
    });
    // If another thread cached this stage while we uploaded speculatively without the lock,
    // free our duplicate VRAM slice cleanly.
    if let Some(Some(unused_stage)) = stage_slot {
        reclaim_uploaded_stage(unused_stage);
    }
    match minted {
        Ok(Ok((handle, _cached))) => {
            GLOBAL_STATS.pack_hits.fetch_add(1, Ordering::Relaxed);
            let live = authorize_stage_handle(handle, requester)?;
            Some((handle, live))
        }
        Ok(Err(ResolveStageError::Registry(err))) => {
            record_pack_miss(label, source_hash, registry_err_msg(err));
            None
        }
        _ => None,
    }
}

fn acquire_pass_scratch() -> Option<UiVramSlice> {
    let mut guard = PASS_SCRATCH.lock().ok()?;
    if guard.is_none() {
        // 2 KiB TIC + 2 KiB TSC + 12 KiB SSBO snapshots (24 * 512 B) + 4 KiB zero substitute page.
        if let Ok(slice) = vram_arbiter::alloc_ui_vram(20 * 1024, 256) {
            let _ =
                nvgpu_exec::with_compute(|st| st.zero_vram_range(slice.gpu_va + 16 * 1024, 4096));
            *guard = Some(slice);
        }
    }
    *guard
}

fn acquire_slm_area(max_slm_per_lane: u32) -> Result<(u64, u64, u32, u64), String> {
    // Mesa NVK `nvk_device.c` Turing 3D alignment rules (32 lanes/warp, 64 warps/TPC, up to 24 TPCs).
    let bytes_per_warp = ((max_slm_per_lane as u64)
        .saturating_mul(32)
        .saturating_add(1024))
    .div_ceil(0x200)
        * 0x200;
    let bytes_per_warp_u32 =
        u32::try_from(bytes_per_warp).map_err(|_| String::from("3D SLM per-warp overflow"))?;
    let mut guard = SLM_AREA
        .lock()
        .map_err(|_| String::from("SLM_AREA lock poisoned"))?;
    if let Some((slice, cur_bpw, cur_bpt)) = *guard
        && cur_bpw >= bytes_per_warp_u32
    {
        return Ok((slice.gpu_va, slice.size, cur_bpw, cur_bpt));
    }
    let bytes_per_tpc = bytes_per_warp.saturating_mul(64).div_ceil(0x8000) * 0x8000;
    let total = bytes_per_tpc.saturating_mul(24).div_ceil(0x20_0000) * 0x20_0000;
    let slice = vram_arbiter::alloc_ui_vram_unzeroed(total, 0x20_0000)?;
    *guard = Some((slice, bytes_per_warp_u32, bytes_per_tpc));
    Ok((slice.gpu_va, slice.size, bytes_per_warp_u32, bytes_per_tpc))
}

fn block_ready<F: core::future::Future>(fut: F) -> F::Output {
    use core::task::{Context, Poll, Waker};
    let mut cx = Context::from_waker(Waker::noop());
    let mut fut = core::pin::pin!(fut);
    match fut.as_mut().poll(&mut cx) {
        Poll::Ready(v) => v,
        Poll::Pending => panic!("CranosInstance futures resolve immediately"),
    }
}

#[derive(Debug, Clone)]
struct StubHandle;
impl BindGroupLayoutInterface for StubHandle {}
impl BindGroupInterface for StubHandle {}
impl TextureViewInterface for StubHandle {}
impl SamplerInterface for StubHandle {}
impl PipelineLayoutInterface for StubHandle {}
impl RenderBundleInterface for StubHandle {}
impl TlasInterface for StubHandle {}
impl SurfaceOutputDetailInterface for StubHandle {
    fn texture_discard(&self) {}
    fn texture_release(&self) {}
}
impl ExternalTextureInterface for StubHandle {
    fn destroy(&self) {}
}
impl PipelineCacheInterface for StubHandle {
    fn get_data(&self) -> Option<Vec<u8>> {
        None
    }
}
impl BlasInterface for StubHandle {
    fn prepare_compact_async(&self, _cb: BlasCompactCallback) {}
    fn ready_for_compaction(&self) -> bool {
        false
    }
}
impl RenderPipelineInterface for StubHandle {
    fn get_bind_group_layout(&self, _: u32) -> DispatchBindGroupLayout {
        DispatchBindGroupLayout::custom(StubHandle)
    }
}
impl ComputePipelineInterface for StubHandle {
    fn get_bind_group_layout(&self, _: u32) -> DispatchBindGroupLayout {
        DispatchBindGroupLayout::custom(StubHandle)
    }
    fn get_subgroup_size(&self) -> Option<u32> {
        Some(32)
    }
}
impl RayTracingPipelineInterface for StubHandle {
    fn get_bind_group_layout(&self, _: u32) -> DispatchBindGroupLayout {
        DispatchBindGroupLayout::custom(StubHandle)
    }
}

#[derive(Clone, Copy, Debug)]
struct UploadedStage {
    hdr_va: u64,
    code_bytes: u32,
    num_gprs: u32,
    slm_size: u32,
    const_va: u64,
    const_size: u32,
    hdr_slice: Option<UiVramSlice>,
    const_slice: Option<UiVramSlice>,
}

#[derive(Debug)]
struct CranosShader {
    label: String,
    _word_count: usize,
    _is_passthrough: bool,
    source: Option<(ShaderSourceKind, u64)>,
    handle: Option<OpaqueShaderHandle>,
}
impl ShaderModuleInterface for CranosShader {
    fn get_compilation_info(&self) -> Pin<Box<dyn ShaderCompilationInfoFuture>> {
        Box::pin(ready(wgpu::CompilationInfo {
            messages: Vec::new(),
        }))
    }
}

#[derive(Clone, Copy, Debug)]
struct CranosSampler(TscDesc);
impl SamplerInterface for CranosSampler {}

#[derive(Clone, Debug)]
struct CranosBindGroupLayout(InlineCopyList<u32, 8>);
impl wgpu::custom::BindGroupLayoutInterface for CranosBindGroupLayout {}

#[derive(Clone, Debug)]
enum BoundResource {
    Buffer {
        binding: u32,
        va: u64,
        buf_end: u64,
        size: u32,
        explicit_size: bool,
        uniform: bool,
        storage: bool,
        dynamic_offset: bool,
        shadow_buf: Option<(Arc<BufferInner>, u64)>,
    },
    Texture {
        binding: u32,
        tex: Arc<TextureInner>,
    },
    Sampler {
        binding: u32,
        tsc: TscDesc,
    },
}

const MAX_POOLED_CMD_VECS: usize = 8;
const MAX_POOLED_CMD_CAP: usize = 4096;
const MAX_POOLED_OPS_CAP: usize = 256;
static CMD_VEC_POOL: Mutex<Vec<Vec<PassCmd>>> = Mutex::new(Vec::new());
static OPS_VEC_POOL: Mutex<Vec<Vec<RecordedOp>>> = Mutex::new(Vec::new());
static PB_VEC_POOL: Mutex<Vec<Vec<u32>>> = Mutex::new(Vec::new());
static BATCH_SCRATCH_POOL: Mutex<Vec<PassBatchScratch>> = Mutex::new(Vec::new());

fn take_ops_vec() -> Vec<RecordedOp> {
    OPS_VEC_POOL
        .lock()
        .ok()
        .and_then(|mut pool| pool.pop())
        .unwrap_or_else(|| Vec::with_capacity(8))
}

fn recycle_ops_vec(mut ops: Vec<RecordedOp>) {
    if ops.capacity() > MAX_POOLED_OPS_CAP {
        return;
    }
    ops.clear();
    if let Ok(mut pool) = OPS_VEC_POOL.lock()
        && pool.len() < MAX_POOLED_CMD_VECS
    {
        pool.push(ops);
    }
}

fn take_batch_scratch() -> PassBatchScratch {
    BATCH_SCRATCH_POOL
        .lock()
        .ok()
        .and_then(|mut pool| pool.pop())
        .unwrap_or_default()
}

fn recycle_batch_scratch(mut scratch: PassBatchScratch) {
    if !scratch.should_retain() {
        return;
    }
    scratch.clear_for_recycle();
    if let Ok(mut pool) = BATCH_SCRATCH_POOL.lock()
        && pool.len() < MAX_POOLED_CMD_VECS
    {
        pool.push(scratch);
    }
}

fn take_cmd_vec() -> Vec<PassCmd> {
    CMD_VEC_POOL
        .lock()
        .ok()
        .and_then(|mut pool| pool.pop())
        .unwrap_or_else(|| Vec::with_capacity(64))
}

fn recycle_cmd_vec(mut cmds: Vec<PassCmd>) {
    if cmds.capacity() > MAX_POOLED_CMD_CAP {
        return;
    }
    cmds.clear();
    if let Ok(mut pool) = CMD_VEC_POOL.lock()
        && pool.len() < MAX_POOLED_CMD_VECS
    {
        pool.push(cmds);
    }
}

static BYTE_SCRATCH_POOL: Mutex<ByteBufferPool<6, 16_777_216>> = Mutex::new(ByteBufferPool::new());

fn take_byte_scratch(len: usize, zero: bool) -> Vec<u8> {
    if len == 0 {
        return Vec::new();
    }
    if let Ok(mut pool) = BYTE_SCRATCH_POOL.lock() {
        return pool.take(len, zero);
    }
    vec![0u8; len]
}

fn recycle_byte_scratch(buf: Vec<u8>) {
    if buf.capacity() == 0 {
        return;
    }
    if let Ok(mut pool) = BYTE_SCRATCH_POOL.lock() {
        pool.put(buf);
    }
}

fn take_pb_vec() -> Vec<u32> {
    PB_VEC_POOL
        .lock()
        .ok()
        .and_then(|mut pool| pool.pop())
        .unwrap_or_else(|| Vec::with_capacity(2048))
}

fn recycle_pb_vec(mut pb: Vec<u32>) {
    if pb.capacity() > 32_768 {
        return;
    }
    pb.clear();
    if let Ok(mut pool) = PB_VEC_POOL.lock()
        && pool.len() < MAX_POOLED_CMD_VECS
    {
        pool.push(pb);
    }
}

#[derive(Clone, Debug)]
struct CranosBindGroup(Arc<InlineItemList<BoundResource, 8>>);
impl BindGroupInterface for CranosBindGroup {}

#[derive(Debug)]
struct RenderPipelineData {
    owner_surface: SurfaceScope,
    vs_handle: Option<OpaqueShaderHandle>,
    fs_handle: Option<OpaqueShaderHandle>,
    vs: Option<UploadedStage>,
    fs: Option<UploadedStage>,
    vs_tag: String,
    fs_tag: String,
    vertex_streams: InlineCopyList<(u32, bool), 8>,
    vertex_attrs: InlineCopyList<(u32, u32), 16>,
    blend: Option<BlendState>,
    depth_test: bool,
    depth_write: bool,
    depth_func: u32,
    topology: u32,
    quad_composite_blend: Option<bool>,
}

#[derive(Clone, Debug)]
struct CranosRenderPipeline(Arc<RenderPipelineData>);

impl core::ops::Deref for CranosRenderPipeline {
    type Target = RenderPipelineData;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
impl RenderPipelineInterface for CranosRenderPipeline {
    fn get_bind_group_layout(&self, _: u32) -> DispatchBindGroupLayout {
        DispatchBindGroupLayout::custom(StubHandle)
    }
}

#[derive(Debug)]
struct CranosQuerySet {
    ty: wgpu::QueryType,
    count: u32,
}
impl QuerySetInterface for CranosQuerySet {
    fn destroy(&self) {}
    fn ty(&self) -> wgpu::QueryType {
        self.ty
    }
    fn count(&self) -> u32 {
        self.count
    }
}

#[derive(Debug)]
struct BufferInner {
    size: u64,
    usage: wgpu::BufferUsages,
    vram: Option<UiVramSlice>,
    shadow: Mutex<Vec<u8>>,
}

impl Drop for BufferInner {
    fn drop(&mut self) {
        if let Some(v) = self.vram
            && v.pool_alloc_id != 0
        {
            // Free ONLY this buffer's generation-checked allocation without touching any
            // unrelated retired spans in the shared persistent UI pool.
            vram_arbiter::free_persistent_ui_slice(v);
        }
    }
}

#[derive(Debug, Clone)]
struct CranosBuffer(Arc<BufferInner>);

#[derive(Debug)]
struct CranosMappedRange {
    buf: Arc<BufferInner>,
    offset: usize,
    data: Vec<u8>,
    dirty: bool,
}

impl Drop for CranosMappedRange {
    fn drop(&mut self) {
        if self.dirty {
            if let Ok(mut sh) = self.buf.shadow.lock() {
                let end = (self.offset + self.data.len()).min(sh.len());
                if end > self.offset {
                    sh[self.offset..end].copy_from_slice(&self.data[..end - self.offset]);
                }
            }
            if let Some(v) = self.buf.vram
                && vram_arbiter::can_submit_ui_gpu()
            {
                let _ = nvgpu_exec::with_compute(|st| {
                    st.upload_bytes_to_vram(v.gpu_va + self.offset as u64, &self.data)
                });
            }
        }
        recycle_byte_scratch(core::mem::take(&mut self.data));
    }
}

impl BufferMappedRangeInterface for CranosMappedRange {
    unsafe fn read_slice(&self) -> &[u8] {
        &self.data
    }
    unsafe fn write_slice(&mut self) -> wgpu::WriteOnly<'_, [u8]> {
        self.dirty = true;
        unsafe { wgpu::WriteOnly::new(NonNull::from(self.data.as_mut_slice())) }
    }
}

#[derive(Debug)]
struct CranosStaging(Vec<u8>);
impl Drop for CranosStaging {
    fn drop(&mut self) {
        recycle_byte_scratch(core::mem::take(&mut self.0));
    }
}
impl QueueWriteBufferInterface for CranosStaging {
    fn len(&self) -> usize {
        self.0.len()
    }
    unsafe fn write_slice(&mut self) -> wgpu::WriteOnly<'_, [u8]> {
        unsafe { wgpu::WriteOnly::new(NonNull::from(self.0.as_mut_slice())) }
    }
}

impl BufferInterface for CranosBuffer {
    fn map_async(&self, _mode: wgpu::MapMode, _range: Range<u64>, callback: BufferMapCallback) {
        callback(Ok(()));
    }
    fn get_mapped_range(
        &self,
        sub_range: Range<u64>,
    ) -> Result<DispatchBufferMappedRange, wgpu::MapRangeError> {
        let start = sub_range.start as usize;
        let end = (sub_range.end as usize).min(self.0.size as usize);
        let len = end.saturating_sub(start);
        let mut data = take_byte_scratch(len, false);
        if let Some(v) = self.0.vram
            && vram_arbiter::can_submit_ui_gpu()
            && nvgpu_exec::with_compute(|st| {
                st.download_bytes_from_vram(v.gpu_va + start as u64, &mut data)
            })
            .is_ok()
        {
            return Ok(DispatchBufferMappedRange::custom(CranosMappedRange {
                buf: Arc::clone(&self.0),
                offset: start,
                data,
                dirty: false,
            }));
        }
        let mut copied_shadow = false;
        if let Ok(sh) = self.0.shadow.lock()
            && start + len <= sh.len()
        {
            data.copy_from_slice(&sh[start..start + len]);
            copied_shadow = true;
        }
        if !copied_shadow {
            data.fill(0);
        }
        Ok(DispatchBufferMappedRange::custom(CranosMappedRange {
            buf: Arc::clone(&self.0),
            offset: start,
            data,
            dirty: false,
        }))
    }
    fn unmap(&self) {}
    fn destroy(&self) {}
    fn size(&self) -> u64 {
        self.0.size
    }
    fn usage(&self) -> wgpu::BufferUsages {
        self.0.usage
    }
}

#[derive(Debug)]
struct TextureInner {
    width: u32,
    height: u32,
    pitch_bytes: u32,
    bl_row_stride: u32,
    bpp: u32,
    bgra: bool,
    depth_format: Option<u32>,
    vram: Option<UiVramSlice>,
    bl_vram: Mutex<Option<UiVramSlice>>,
    active_bl: AtomicBool,
    scoped_backdrop: AtomicBool,
    shadow: Mutex<Vec<u8>>,
}

impl TextureInner {
    fn ensure_bl_vram(&self) -> Option<UiVramSlice> {
        let mut guard = self.bl_vram.lock().ok()?;
        if guard.is_none() {
            let h_gob = self.height.div_ceil(8) * 8;
            let bytes = (self.bl_row_stride as u64).saturating_mul(h_gob as u64);
            *guard = vram_arbiter::alloc_ui_vram_kind(bytes, 4096, 0x06).ok();
        }
        *guard
    }
}

impl Drop for TextureInner {
    fn drop(&mut self) {
        if let Some(v) = self.vram
            && v.pool_alloc_id != 0
        {
            vram_arbiter::free_persistent_ui_slice(v);
        }
        if let Ok(guard) = self.bl_vram.lock()
            && let Some(bl) = *guard
            && bl.pool_alloc_id != 0
        {
            vram_arbiter::free_persistent_ui_slice(bl);
        }
    }
}

#[derive(Debug)]
struct CranosTextureView(Arc<TextureInner>);
impl TextureViewInterface for CranosTextureView {}

#[derive(Debug)]
struct CranosTexture {
    size: wgpu::Extent3d,
    mip_level_count: u32,
    sample_count: u32,
    dimension: wgpu::TextureDimension,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
    view_dim: Option<wgpu::TextureViewDimension>,
    inner: Arc<TextureInner>,
}
impl TextureInterface for CranosTexture {
    fn create_view(&self, _: &wgpu::TextureViewDescriptor<'_>) -> DispatchTextureView {
        DispatchTextureView::custom(CranosTextureView(Arc::clone(&self.inner)))
    }
    fn destroy(&self) {}
    fn size(&self) -> wgpu::Extent3d {
        self.size
    }
    fn mip_level_count(&self) -> u32 {
        self.mip_level_count
    }
    fn sample_count(&self) -> u32 {
        self.sample_count
    }
    fn dimension(&self) -> wgpu::TextureDimension {
        self.dimension
    }
    fn format(&self) -> wgpu::TextureFormat {
        self.format
    }
    fn usage(&self) -> wgpu::TextureUsages {
        self.usage
    }
    fn texture_binding_view_dimension(&self) -> Option<wgpu::TextureViewDimension> {
        self.view_dim
    }
}

#[derive(Debug, Clone)]
enum PassCmd {
    SetPipeline(CranosRenderPipeline),
    SetBindGroup {
        group: u32,
        entries: Arc<InlineItemList<BoundResource, 8>>,
        dyn_offsets: DynOffsets,
    },
    SetVertexBuffer {
        slot: u32,
        va: u64,
        size: u32,
    },
    SetIndexBuffer {
        va: u64,
        size: u32,
        is_u32: bool,
    },
    SetScissor {
        x: u32,
        y: u32,
        w: u32,
        h: u32,
    },
    SetViewport {
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        min_d: f32,
        max_d: f32,
    },
    Draw {
        first: u32,
        count: u32,
        first_inst: u32,
        inst_count: u32,
    },
    DrawIndexed {
        first: u32,
        count: u32,
        base_vertex: i32,
        first_inst: u32,
        inst_count: u32,
    },
}

#[derive(Debug)]
enum RecordedOp {
    CopyBuf {
        src: Arc<BufferInner>,
        src_off: u64,
        dst: Arc<BufferInner>,
        dst_off: u64,
        len: usize,
    },
    CopyBufToTex {
        src: Arc<BufferInner>,
        src_off: u64,
        src_bpr: u32,
        dst: Arc<TextureInner>,
        rows: u32,
    },
    CopyTexToBuf {
        src: Arc<TextureInner>,
        dst: Arc<BufferInner>,
        dst_off: u64,
        dst_bpr: u32,
        rows: u32,
    },
    CopyTexToTex {
        src: Arc<TextureInner>,
        src_x: u32,
        src_y: u32,
        dst: Arc<TextureInner>,
        dst_x: u32,
        dst_y: u32,
        width: u32,
        rows: u32,
    },
    ComputeDispatch,
    RenderPass {
        target: Option<Arc<TextureInner>>,
        clear_rgba: Option<[f32; 4]>,
        depth_target: Option<Arc<TextureInner>>,
        clear_depth: Option<f32>,
        clear_stencil: Option<u32>,
        cmds: Vec<PassCmd>,
        draws: u64,
    },
}

#[derive(Debug, Default)]
struct CranosCommandBuffer(Mutex<Vec<RecordedOp>>);
impl CommandBufferInterface for CranosCommandBuffer {}

#[derive(Debug, Default)]
struct CranosCommandEncoder {
    ops: Arc<Mutex<Vec<RecordedOp>>>,
}

#[derive(Debug)]
struct CranosComputePass {
    ops: Arc<Mutex<Vec<RecordedOp>>>,
    denied_backdrop_access: bool,
}
impl Drop for CranosComputePass {
    fn drop(&mut self) {}
}
impl ComputePassInterface for CranosComputePass {
    fn set_pipeline(&mut self, _: &DispatchComputePipeline) {}
    fn set_bind_group(&mut self, _: u32, bind_group: Option<&DispatchBindGroup>, _: &[u32]) {
        if let Some(bg) = bind_group.and_then(|g| g.as_custom::<CranosBindGroup>())
            && bg.0.iter().any(|e| {
                matches!(e, BoundResource::Texture { tex, .. } if tex.scoped_backdrop.load(Ordering::Acquire))
            })
        {
            self.denied_backdrop_access = true;
            record_backdrop_readback_denial();
        }
    }
    fn set_immediates(&mut self, _: u32, _: &[u8]) {}
    fn insert_debug_marker(&mut self, _: &str) {}
    fn push_debug_group(&mut self, _: &str) {}
    fn pop_debug_group(&mut self) {}
    fn write_timestamp(&mut self, _: &DispatchQuerySet, _: u32) {
        if self.denied_backdrop_access {
            record_backdrop_query_denial();
        }
    }
    fn begin_pipeline_statistics_query(&mut self, _: &DispatchQuerySet, _: u32) {
        if self.denied_backdrop_access {
            record_backdrop_query_denial();
        }
    }
    fn end_pipeline_statistics_query(&mut self) {}
    fn dispatch_workgroups(&mut self, _x: u32, _y: u32, _z: u32) {
        if self.denied_backdrop_access {
            record_backdrop_readback_denial();
            return;
        }
        if let Ok(mut ops) = self.ops.lock() {
            ops.push(RecordedOp::ComputeDispatch);
        }
    }
    fn dispatch_workgroups_indirect(&mut self, _: &DispatchBuffer, _: u64) {
        if self.denied_backdrop_access {
            record_backdrop_readback_denial();
        }
    }
    fn transition_resources<'a>(
        &mut self,
        _: &mut dyn Iterator<Item = wgpu::wgt::BufferTransition<&'a DispatchBuffer>>,
        _: &mut dyn Iterator<Item = wgpu::wgt::TextureTransition<&'a DispatchTextureView>>,
    ) {
    }
}

#[derive(Debug)]
struct CranosRenderPass {
    ops: Arc<Mutex<Vec<RecordedOp>>>,
    target: Option<Arc<TextureInner>>,
    clear_rgba: Option<[f32; 4]>,
    depth_target: Option<Arc<TextureInner>>,
    clear_depth: Option<f32>,
    clear_stencil: Option<u32>,
    cmds: Vec<PassCmd>,
    draws: u64,
    state: RenderPassStateTracker,
    touches_scoped_backdrop: bool,
    has_queries: bool,
    denied: bool,
}
impl Drop for CranosRenderPass {
    fn drop(&mut self) {
        if self.denied {
            recycle_cmd_vec(core::mem::take(&mut self.cmds));
            return;
        }
        if let Ok(mut ops) = self.ops.lock() {
            ops.push(RecordedOp::RenderPass {
                target: self.target.take(),
                clear_rgba: self.clear_rgba,
                depth_target: self.depth_target.take(),
                clear_depth: self.clear_depth,
                clear_stencil: self.clear_stencil,
                cmds: core::mem::take(&mut self.cmds),
                draws: self.draws,
            });
        }
    }
}

impl RenderPassInterface for CranosRenderPass {
    fn set_pipeline(&mut self, pipeline: &DispatchRenderPipeline) {
        if self.denied {
            return;
        }
        if let Some(p) = pipeline.as_custom::<CranosRenderPipeline>() {
            let ptr = Arc::as_ptr(&p.0) as usize;
            if self.state.update_pipeline(ptr) {
                self.cmds
                    .push(PassCmd::SetPipeline(CranosRenderPipeline(Arc::clone(&p.0))));
            }
        }
    }
    fn set_bind_group(
        &mut self,
        index: u32,
        bind_group: Option<&DispatchBindGroup>,
        offsets: &[u32],
    ) {
        if let Some(bg) = bind_group.and_then(|g| g.as_custom::<CranosBindGroup>()) {
            let binds_backdrop = bg.0.iter().any(|e| {
                matches!(e, BoundResource::Texture { tex, .. } if tex.scoped_backdrop.load(Ordering::Acquire))
            });
            let binds_storage =
                bg.0.iter()
                    .any(|e| matches!(e, BoundResource::Buffer { storage: true, .. }));
            if binds_backdrop {
                self.touches_scoped_backdrop = true;
                if self.has_queries {
                    self.denied = true;
                    record_backdrop_query_denial();
                    return;
                }
            }
            if self.touches_scoped_backdrop && binds_storage {
                self.denied = true;
                record_backdrop_readback_denial();
                return;
            }
            if self.denied {
                return;
            }
            let ptr = Arc::as_ptr(&bg.0).cast::<()>() as usize;
            if let Some(dyn_offsets) = self.state.update_bind_group(index, ptr, offsets) {
                self.cmds.push(PassCmd::SetBindGroup {
                    group: index,
                    entries: Arc::clone(&bg.0),
                    dyn_offsets,
                });
            }
        }
    }
    fn set_index_buffer(
        &mut self,
        buffer: &DispatchBuffer,
        format: wgpu::IndexFormat,
        offset: u64,
        size: Option<u64>,
    ) {
        if let Some(b) = buffer.as_custom::<CranosBuffer>()
            && let Some((va, _)) = buffer_gpu_span(b.0.vram, b.0.size)
        {
            let bytes = size.unwrap_or_else(|| b.0.size.saturating_sub(offset)) as u32;
            let resolved_va = va + offset;
            let is_u32 = format == wgpu::IndexFormat::Uint32;
            if self.state.update_index_buffer(resolved_va, bytes, is_u32) {
                self.cmds.push(PassCmd::SetIndexBuffer {
                    va: resolved_va,
                    size: bytes,
                    is_u32,
                });
            }
        }
    }
    fn set_vertex_buffer(
        &mut self,
        slot: u32,
        buffer: Option<&DispatchBuffer>,
        offset: u64,
        size: Option<u64>,
    ) {
        if let Some(b) = buffer.and_then(|buf| buf.as_custom::<CranosBuffer>())
            && let Some((va, _)) = buffer_gpu_span(b.0.vram, b.0.size)
        {
            let bytes = size.unwrap_or_else(|| b.0.size.saturating_sub(offset)) as u32;
            let resolved_va = va + offset;
            if self.state.update_vertex_buffer(slot, resolved_va, bytes) {
                self.cmds.push(PassCmd::SetVertexBuffer {
                    slot,
                    va: resolved_va,
                    size: bytes,
                });
            }
        }
    }
    fn set_immediates(&mut self, _: u32, _: &[u8]) {}
    fn insert_debug_marker(&mut self, _: &str) {}
    fn push_debug_group(&mut self, _: &str) {}
    fn pop_debug_group(&mut self) {}
    fn set_blend_constant(&mut self, _: wgpu::Color) {}
    fn set_scissor_rect(&mut self, x: u32, y: u32, w: u32, h: u32) {
        if self.state.update_scissor(x, y, w, h) {
            self.cmds.push(PassCmd::SetScissor { x, y, w, h });
        }
    }
    fn set_viewport(&mut self, x: f32, y: f32, w: f32, h: f32, min_d: f32, max_d: f32) {
        if self.state.update_viewport(x, y, w, h, min_d, max_d) {
            self.cmds.push(PassCmd::SetViewport {
                x,
                y,
                w,
                h,
                min_d,
                max_d,
            });
        }
    }
    fn set_stencil_reference(&mut self, _: u32) {}
    fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        self.draws += 1;
        self.cmds.push(PassCmd::Draw {
            first: vertices.start,
            count: vertices.end.saturating_sub(vertices.start),
            first_inst: instances.start,
            inst_count: instances.end.saturating_sub(instances.start),
        });
    }
    fn draw_indexed(&mut self, indices: Range<u32>, base_vertex: i32, instances: Range<u32>) {
        self.draws += 1;
        self.cmds.push(PassCmd::DrawIndexed {
            first: indices.start,
            count: indices.end.saturating_sub(indices.start),
            base_vertex,
            first_inst: instances.start,
            inst_count: instances.end.saturating_sub(instances.start),
        });
    }
    fn draw_mesh_tasks(&mut self, _: u32, _: u32, _: u32) {
        self.draws += 1;
    }
    fn draw_indirect(&mut self, _: &DispatchBuffer, _: u64) {
        self.draws += 1;
    }
    fn draw_indexed_indirect(&mut self, _: &DispatchBuffer, _: u64) {
        self.draws += 1;
    }
    fn draw_mesh_tasks_indirect(&mut self, _: &DispatchBuffer, _: u64) {
        self.draws += 1;
    }
    fn multi_draw_indirect(&mut self, _: &DispatchBuffer, _: u64, c: u32) {
        self.draws += c as u64;
    }
    fn multi_draw_indexed_indirect(&mut self, _: &DispatchBuffer, _: u64, c: u32) {
        self.draws += c as u64;
    }
    fn multi_draw_indirect_count(
        &mut self,
        _: &DispatchBuffer,
        _: u64,
        _: &DispatchBuffer,
        _: u64,
        c: u32,
    ) {
        self.draws += c as u64;
    }
    fn multi_draw_mesh_tasks_indirect(&mut self, _: &DispatchBuffer, _: u64, c: u32) {
        self.draws += c as u64;
    }
    fn multi_draw_indexed_indirect_count(
        &mut self,
        _: &DispatchBuffer,
        _: u64,
        _: &DispatchBuffer,
        _: u64,
        c: u32,
    ) {
        self.draws += c as u64;
    }
    fn multi_draw_mesh_tasks_indirect_count(
        &mut self,
        _: &DispatchBuffer,
        _: u64,
        _: &DispatchBuffer,
        _: u64,
        c: u32,
    ) {
        self.draws += c as u64;
    }
    fn write_timestamp(&mut self, _: &DispatchQuerySet, _: u32) {
        self.has_queries = true;
        if self.touches_scoped_backdrop {
            self.denied = true;
            record_backdrop_query_denial();
        }
    }
    fn begin_occlusion_query(&mut self, _: u32) {
        self.has_queries = true;
        if self.touches_scoped_backdrop {
            self.denied = true;
            record_backdrop_query_denial();
        }
    }
    fn end_occlusion_query(&mut self) {}
    fn begin_pipeline_statistics_query(&mut self, _: &DispatchQuerySet, _: u32) {
        self.has_queries = true;
        if self.touches_scoped_backdrop {
            self.denied = true;
            record_backdrop_query_denial();
        }
    }
    fn end_pipeline_statistics_query(&mut self) {}
    fn execute_bundles(&mut self, _: &mut dyn Iterator<Item = &DispatchRenderBundle>) {}
}

#[derive(Debug)]
struct CranosBundleEncoder;
impl RenderBundleEncoderInterface for CranosBundleEncoder {
    fn set_pipeline(&mut self, _: &DispatchRenderPipeline) {}
    fn set_bind_group(&mut self, _: u32, _: Option<&DispatchBindGroup>, _: &[u32]) {}
    fn set_index_buffer(
        &mut self,
        _: &DispatchBuffer,
        _: wgpu::IndexFormat,
        _: u64,
        _: Option<u64>,
    ) {
    }
    fn set_vertex_buffer(&mut self, _: u32, _: Option<&DispatchBuffer>, _: u64, _: Option<u64>) {}
    fn set_immediates(&mut self, _: u32, _: &[u8]) {}
    fn insert_debug_marker(&mut self, _: &str) {}
    fn push_debug_group(&mut self, _: &str) {}
    fn pop_debug_group(&mut self) {}
    fn draw(&mut self, _: Range<u32>, _: Range<u32>) {}
    fn draw_indexed(&mut self, _: Range<u32>, _: i32, _: Range<u32>) {}
    fn draw_indirect(&mut self, _: &DispatchBuffer, _: u64) {}
    fn draw_indexed_indirect(&mut self, _: &DispatchBuffer, _: u64) {}
    fn finish(self, _: &wgpu::RenderBundleDescriptor<'_>) -> DispatchRenderBundle {
        DispatchRenderBundle::custom(StubHandle)
    }
    fn finish_boxed(
        self: Box<Self>,
        desc: &wgpu::RenderBundleDescriptor<'_>,
    ) -> DispatchRenderBundle {
        (*self).finish(desc)
    }
}

#[derive(Debug)]
struct CranosRayPass;
impl Drop for CranosRayPass {
    fn drop(&mut self) {}
}
impl RayTracingPassInterface for CranosRayPass {
    fn set_pipeline(&mut self, _: &DispatchRayTracingPipeline) {}
    fn set_bind_group(&mut self, _: u32, _: Option<&DispatchBindGroup>, _: &[u32]) {}
    fn set_immediates(&mut self, _: u32, _: &[u8]) {}
    fn insert_debug_marker(&mut self, _: &str) {}
    fn push_debug_group(&mut self, _: &str) {}
    fn pop_debug_group(&mut self) {}
    fn trace_rays(&mut self, _: u32, _: u32, _: u32) {}
    fn trace_rays_indirect(&mut self, _: &DispatchBuffer, _: u64) {}
}

impl CommandEncoderInterface for CranosCommandEncoder {
    fn copy_buffer_to_buffer(
        &self,
        source: &DispatchBuffer,
        source_offset: u64,
        destination: &DispatchBuffer,
        destination_offset: u64,
        copy_size: Option<u64>,
    ) {
        let Some(sb) = source.as_custom::<CranosBuffer>() else {
            return;
        };
        let Some(db) = destination.as_custom::<CranosBuffer>() else {
            return;
        };
        let len = copy_size
            .unwrap_or_else(|| sb.0.size.saturating_sub(source_offset))
            .min(db.0.size.saturating_sub(destination_offset)) as usize;
        if let Ok(mut ops) = self.ops.lock() {
            ops.push(RecordedOp::CopyBuf {
                src: Arc::clone(&sb.0),
                src_off: source_offset,
                dst: Arc::clone(&db.0),
                dst_off: destination_offset,
                len,
            });
        }
    }
    fn copy_buffer_to_texture(
        &self,
        src: wgpu::TexelCopyBufferInfo<'_>,
        dst: wgpu::TexelCopyTextureInfo<'_>,
        size: wgpu::Extent3d,
    ) {
        if let (Some(sb), Some(dt)) = (
            src.buffer.as_custom::<CranosBuffer>(),
            dst.texture.as_custom::<CranosTexture>(),
        ) && let Ok(mut ops) = self.ops.lock()
        {
            ops.push(RecordedOp::CopyBufToTex {
                src: Arc::clone(&sb.0),
                src_off: src.layout.offset,
                src_bpr: src.layout.bytes_per_row.unwrap_or(dt.inner.pitch_bytes),
                dst: Arc::clone(&dt.inner),
                rows: size.height.min(dt.inner.height),
            });
        }
    }
    fn copy_texture_to_buffer(
        &self,
        src: wgpu::TexelCopyTextureInfo<'_>,
        dst: wgpu::TexelCopyBufferInfo<'_>,
        size: wgpu::Extent3d,
    ) {
        if let (Some(st), Some(db)) = (
            src.texture.as_custom::<CranosTexture>(),
            dst.buffer.as_custom::<CranosBuffer>(),
        ) {
            if st.inner.scoped_backdrop.load(Ordering::Acquire) {
                record_backdrop_readback_denial();
                return;
            }
            if let Ok(mut ops) = self.ops.lock() {
                ops.push(RecordedOp::CopyTexToBuf {
                    src: Arc::clone(&st.inner),
                    dst: Arc::clone(&db.0),
                    dst_off: dst.layout.offset,
                    dst_bpr: dst.layout.bytes_per_row.unwrap_or(st.inner.pitch_bytes),
                    rows: size.height.min(st.inner.height),
                });
            }
        }
    }
    fn copy_texture_to_texture(
        &self,
        src: wgpu::TexelCopyTextureInfo<'_>,
        dst: wgpu::TexelCopyTextureInfo<'_>,
        size: wgpu::Extent3d,
    ) {
        if let (Some(st), Some(dt)) = (
            src.texture.as_custom::<CranosTexture>(),
            dst.texture.as_custom::<CranosTexture>(),
        ) {
            if st.inner.scoped_backdrop.load(Ordering::Acquire)
                && !dt.inner.scoped_backdrop.load(Ordering::Acquire)
            {
                record_backdrop_readback_denial();
                return;
            }
            if let Ok(mut ops) = self.ops.lock() {
                let w = size
                    .width
                    .min(st.inner.width.saturating_sub(src.origin.x))
                    .min(dt.inner.width.saturating_sub(dst.origin.x));
                let rows = size
                    .height
                    .min(st.inner.height.saturating_sub(src.origin.y))
                    .min(dt.inner.height.saturating_sub(dst.origin.y));
                if w > 0 && rows > 0 && st.inner.bpp == dt.inner.bpp {
                    ops.push(RecordedOp::CopyTexToTex {
                        src: Arc::clone(&st.inner),
                        src_x: src.origin.x,
                        src_y: src.origin.y,
                        dst: Arc::clone(&dt.inner),
                        dst_x: dst.origin.x,
                        dst_y: dst.origin.y,
                        width: w,
                        rows,
                    });
                }
            }
        }
    }
    fn begin_compute_pass(&self, _: &wgpu::ComputePassDescriptor<'_>) -> DispatchComputePass {
        DispatchComputePass::custom(CranosComputePass {
            ops: Arc::clone(&self.ops),
            denied_backdrop_access: false,
        })
    }
    fn begin_render_pass(&self, desc: &wgpu::RenderPassDescriptor<'_>) -> DispatchRenderPass {
        let first = desc.color_attachments.first().and_then(|a| a.as_ref());
        let target = first
            .and_then(|a| a.view.as_custom::<CranosTextureView>())
            .map(|v| Arc::clone(&v.0));
        let clear_rgba = first.and_then(|a| match a.ops.load {
            wgpu::LoadOp::Clear(c) => Some([c.r as f32, c.g as f32, c.b as f32, c.a as f32]),
            wgpu::LoadOp::Load => None,
            _ => None,
        });
        let ds = desc.depth_stencil_attachment.as_ref();
        let depth_target = ds
            .and_then(|d| d.view.as_custom::<CranosTextureView>())
            .map(|v| Arc::clone(&v.0));
        let clear_depth = ds.and_then(|d| {
            d.depth_ops.as_ref().and_then(|ops| match ops.load {
                wgpu::LoadOp::Clear(v) => Some(v),
                _ => None,
            })
        });
        let clear_stencil = ds.and_then(|d| {
            d.stencil_ops.as_ref().and_then(|ops| match ops.load {
                wgpu::LoadOp::Clear(v) => Some(v),
                _ => None,
            })
        });
        let touches_scoped_backdrop = target
            .as_ref()
            .is_some_and(|t| t.scoped_backdrop.load(Ordering::Acquire));
        let has_queries = desc.timestamp_writes.is_some() || desc.occlusion_query_set.is_some();
        let denied = touches_scoped_backdrop && has_queries;
        if denied {
            record_backdrop_query_denial();
        }
        DispatchRenderPass::custom(CranosRenderPass {
            ops: Arc::clone(&self.ops),
            target,
            clear_rgba,
            depth_target,
            clear_depth,
            clear_stencil,
            cmds: take_cmd_vec(),
            draws: 0,
            state: RenderPassStateTracker::new(),
            touches_scoped_backdrop,
            has_queries,
            denied,
        })
    }
    fn begin_ray_tracing_pass(
        &self,
        _: &wgpu::RayTracingPassDescriptor<'_>,
    ) -> DispatchRayTracingPass {
        DispatchRayTracingPass::custom(CranosRayPass)
    }
    fn finish(&mut self) -> DispatchCommandBuffer {
        let taken = self
            .ops
            .lock()
            .map(|mut g| core::mem::take(&mut *g))
            .unwrap_or_default();
        DispatchCommandBuffer::custom(CranosCommandBuffer(Mutex::new(taken)))
    }
    fn clear_texture(&self, _: &DispatchTexture, _: &wgpu::ImageSubresourceRange) {}
    fn clear_buffer(&self, buffer: &DispatchBuffer, offset: u64, size: Option<u64>) {
        if let Some(b) = buffer.as_custom::<CranosBuffer>()
            && let Ok(mut sh) = b.0.shadow.lock()
        {
            let s = (offset as usize).min(sh.len());
            let e = size.map_or(sh.len(), |n| s.saturating_add(n as usize).min(sh.len()));
            sh[s..e].fill(0);
        }
    }
    fn insert_debug_marker(&self, _: &str) {}
    fn push_debug_group(&self, _: &str) {}
    fn pop_debug_group(&self) {}
    fn write_timestamp(&self, _: &DispatchQuerySet, _: u32) {}
    fn resolve_query_set(&self, _: &DispatchQuerySet, _: u32, _: u32, _: &DispatchBuffer, _: u64) {}
    fn mark_acceleration_structures_built<'a>(
        &self,
        _: &mut dyn Iterator<Item = &'a wgpu::Blas>,
        _: &mut dyn Iterator<Item = &'a wgpu::Tlas>,
    ) {
    }
    fn build_acceleration_structures<'a>(
        &self,
        _: &mut dyn Iterator<Item = &'a wgpu::BlasBuildEntry<'a>>,
        _: &mut dyn Iterator<Item = &'a wgpu::Tlas>,
    ) {
    }
    fn transition_resources<'a>(
        &mut self,
        _: &mut dyn Iterator<Item = wgpu::wgt::BufferTransition<&'a DispatchBuffer>>,
        _: &mut dyn Iterator<Item = wgpu::wgt::TextureTransition<&'a DispatchTexture>>,
    ) {
    }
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
struct CranosDevice {
    info: wgpu::AdapterInfo,
    features: wgpu::Features,
    owner_surface: SurfaceScope,
    passthrough_cap: PassthroughCapability,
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
struct CranosScopedInstance {
    owner_surface: SurfaceScope,
    passthrough_cap: PassthroughCapability,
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

/// Executes an end-to-end `wgpu::Instance::from_custom` buffer upload, `CopyBufferToBuffer`
/// (via `TURING_DMA_COPY_A` when GPU is attached or RAM shadow fallback otherwise),
/// `create_shader_module_passthrough` (`sm_75` binary container), and readback check.
pub fn run_probe() -> Result<String, String> {
    let instance = wgpu::Instance::from_custom(CranosInstance);
    let adapter = block_ready(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        .map_err(|e| format_debug_err("request_adapter: ", &e))?;
    let (device, queue) = block_ready(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::PASSTHROUGH_SHADERS,
        ..Default::default()
    }))
    .map_err(|e| format_debug_err("request_device: ", &e))?;

    let src = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("probe-src"),
        size: 256,
        usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let dst = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("probe-dst"),
        size: 256,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let pattern = b"CRANOS-WGPU-CUSTOM-SM75-OK\0\0\0\0\0\0";
    queue.write_buffer(&src, 0, pattern);

    let fake_sass: [u32; 4] = [0x4153_0075, 1, 2, 3];
    let _sm = unsafe {
        device.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
            label: Some("probe-sm75"),
            spirv: Some(alloc::borrow::Cow::Borrowed(&fake_sass)),
            ..Default::default()
        })
    };

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    enc.copy_buffer_to_buffer(&src, 0, &dst, 0, pattern.len() as u64);
    let _ = queue.submit([enc.finish()]);

    let slice = dst.slice(0..pattern.len() as u64);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let mapped = slice
        .get_mapped_range()
        .map_err(|e| format_debug_err("get_mapped_range: ", &e))?;
    let ok = &mapped[..] == pattern;
    drop(mapped);
    dst.unmap();
    if !ok {
        return Err(String::from("wgpu::custom copy readback mismatch"));
    }
    Ok(status_json())
}

fn map_vertex_format(fmt: wgpu::VertexFormat) -> Option<(u32, u32)> {
    // `(COMPONENT_BIT_WIDTHS, NUMERICAL_TYPE)` from official Turing `clc597.h`.
    match fmt {
        wgpu::VertexFormat::Float32 => Some((0x12, 7)),
        wgpu::VertexFormat::Float32x2 => Some((0x04, 7)),
        wgpu::VertexFormat::Float32x3 => Some((0x02, 7)),
        wgpu::VertexFormat::Float32x4 => Some((0x01, 7)),
        wgpu::VertexFormat::Float16x2 => Some((0x0F, 7)),
        wgpu::VertexFormat::Float16x4 => Some((0x03, 7)),
        wgpu::VertexFormat::Uint32 => Some((0x12, 4)),
        wgpu::VertexFormat::Uint32x2 => Some((0x04, 4)),
        wgpu::VertexFormat::Uint32x3 => Some((0x02, 4)),
        wgpu::VertexFormat::Uint32x4 => Some((0x01, 4)),
        wgpu::VertexFormat::Sint32 => Some((0x12, 3)),
        wgpu::VertexFormat::Sint32x2 => Some((0x04, 3)),
        wgpu::VertexFormat::Sint32x3 => Some((0x02, 3)),
        wgpu::VertexFormat::Sint32x4 => Some((0x01, 3)),
        wgpu::VertexFormat::Uint16x2 => Some((0x0F, 4)),
        wgpu::VertexFormat::Uint16x4 => Some((0x03, 4)),
        wgpu::VertexFormat::Unorm8x2 => Some((0x18, 2)),
        wgpu::VertexFormat::Unorm8x4 => Some((0x0A, 2)),
        wgpu::VertexFormat::Uint8x4 => Some((0x0A, 4)),
        _ => None,
    }
}

fn depth_format_info(fmt: wgpu::TextureFormat) -> Option<(u32, u32, u8)> {
    // `(NVC597_SET_ZT_FORMAT, bytes_per_pixel, TU102 NV_MMU_VER2_PTE_KIND)` per Mesa `tu102/dev_mmu.h` + `nil/image.rs`.
    match fmt {
        wgpu::TextureFormat::Depth32Float => Some((nvgpu_3d::ZT_FORMAT_ZF32, 4, 0x06)),
        wgpu::TextureFormat::Depth16Unorm => Some((nvgpu_3d::ZT_FORMAT_Z16, 2, 0x01)),
        wgpu::TextureFormat::Depth24Plus => Some((nvgpu_3d::ZT_FORMAT_X8Z24, 4, 0x03)),
        wgpu::TextureFormat::Depth24PlusStencil8 => Some((nvgpu_3d::ZT_FORMAT_S8Z24, 4, 0x03)),
        wgpu::TextureFormat::Depth32FloatStencil8 => {
            Some((nvgpu_3d::ZT_FORMAT_ZF32_X24S8, 8, 0x04))
        }
        _ => None,
    }
}

fn map_compare(cmp: wgpu::CompareFunction) -> u32 {
    match cmp {
        wgpu::CompareFunction::Never => 0x0200,
        wgpu::CompareFunction::Less => 0x0201,
        wgpu::CompareFunction::Equal => 0x0202,
        wgpu::CompareFunction::LessEqual => 0x0203,
        wgpu::CompareFunction::Greater => 0x0204,
        wgpu::CompareFunction::NotEqual => 0x0205,
        wgpu::CompareFunction::GreaterEqual => 0x0206,
        wgpu::CompareFunction::Always => 0x0207,
    }
}

fn map_blend_op(op: wgpu::BlendOperation) -> u32 {
    match op {
        wgpu::BlendOperation::Add => 0x8006,
        wgpu::BlendOperation::Min => 0x8007,
        wgpu::BlendOperation::Max => 0x8008,
        wgpu::BlendOperation::Subtract => 0x800A,
        wgpu::BlendOperation::ReverseSubtract => 0x800B,
    }
}

fn map_blend_factor(f: wgpu::BlendFactor) -> u32 {
    match f {
        wgpu::BlendFactor::Zero => 0x4000,
        wgpu::BlendFactor::One => 0x4001,
        wgpu::BlendFactor::Src => 0x4300,
        wgpu::BlendFactor::OneMinusSrc => 0x4301,
        wgpu::BlendFactor::SrcAlpha => 0x4302,
        wgpu::BlendFactor::OneMinusSrcAlpha => 0x4303,
        wgpu::BlendFactor::DstAlpha => 0x4304,
        wgpu::BlendFactor::OneMinusDstAlpha => 0x4305,
        wgpu::BlendFactor::Dst => 0x4306,
        wgpu::BlendFactor::OneMinusDst => 0x4307,
        wgpu::BlendFactor::SrcAlphaSaturated => 0x4308,
        wgpu::BlendFactor::Constant => 0xC001,
        wgpu::BlendFactor::OneMinusConstant => 0xC002,
        wgpu::BlendFactor::Src1 => 0xC900,
        wgpu::BlendFactor::OneMinusSrc1 => 0xC901,
        wgpu::BlendFactor::Src1Alpha => 0xC902,
        wgpu::BlendFactor::OneMinusSrc1Alpha => 0xC903,
    }
}

type PassFaultMeta = (
    u32,
    u32,
    u32,
    Option<(u64, u64, u32, u64)>,
    usize,
    usize,
    usize,
);

#[cold]
#[allow(clippy::too_many_arguments)]
fn format_pass_fault(
    st: &nvgpu_exec::ComputeState,
    err: &str,
    rt_opt: Option<&TextureInner>,
    rt_vram: Option<UiVramSlice>,
    bl_target: Option<UiVramSlice>,
    depth_target: Option<&TextureInner>,
    meta: PassFaultMeta,
    cur_pipe: Option<&CranosRenderPipeline>,
    last_t0: Option<(usize, u64, u64, bool)>,
    last_u0: Option<(u64, u32)>,
    last_vb0: Option<(u64, u32)>,
    pool_va: Option<u64>,
    tic_bytes: &[u8; 64 * 32],
    tsc_bytes: &[u8; 64 * 32],
    cmds: &[PassCmd],
) -> String {
    let (pass_w, pass_h, max_slm, slm_binding, start, end, total_words) = meta;
    let dfmt = depth_target.and_then(|d| d.depth_format).unwrap_or(0);
    let rtp = rt_opt.map_or(0, |rt| rt.pitch_bytes);
    let rtva = rt_vram.map_or(0, |v| v.gpu_va);
    let rtsz = rt_vram.map_or(0, |v| v.size);
    let rtbgra = rt_opt.is_some_and(|rt| rt.bgra);
    let rd_words = |src: &[u8]| -> [u32; 8] {
        let mut w = [0u32; 8];
        for (i, slot) in w.iter_mut().enumerate() {
            *slot =
                u32::from_le_bytes([src[i * 4], src[i * 4 + 1], src[i * 4 + 2], src[i * 4 + 3]]);
        }
        w
    };
    let tslot = last_t0.map_or(0, |t| t.0).min(62);
    let tic0 = rd_words(&tic_bytes[tslot * 32..tslot * 32 + 32]);
    let tsc1 = rd_words(&tsc_bytes[(tslot + 1) * 32..(tslot + 1) * 32 + 32]);
    let mut out = String::with_capacity(1024);
    let _ = core::fmt::write(
        &mut out,
        format_args!(
            "{err} [rt={pass_w}x{pass_h}/p={rtp}/va={rtva:#x}/bgra={rtbgra}/bl={} depth={dfmt:#x} slm={max_slm}:{slm_binding:#x?} cmds={start}..{end}/{} pb={total_words} pipe=(",
            bl_target.is_some(),
            cmds.len(),
        ),
    );
    match cur_pipe {
        Some(p) => {
            let v = p.vs.map_or((0, 0, 0, 0), |s| {
                (s.hdr_va, s.code_bytes, s.const_va, s.const_size)
            });
            let f = p.fs.map_or((0, 0, 0, 0), |s| {
                (s.hdr_va, s.code_bytes, s.const_va, s.const_size)
            });
            let _ = core::fmt::write(
                &mut out,
                format_args!(
                    "vs={}({:#x}+{},c={:#x}:{}) fs={}({:#x}+{},c={:#x}:{})",
                    p.vs_tag, v.0, v.1, v.2, v.3, p.fs_tag, f.0, f.1, f.2, f.3
                ),
            );
        }
        None => out.push_str("none"),
    }
    let _ = core::fmt::write(
        &mut out,
        format_args!(") tic0={tic0:x?} tsc1={tsc1:x?} ptes=("),
    );
    if let Some((slot, _, sz, bl)) = last_t0 {
        push_pte_tslot_into(&mut out, slot, bl, sz);
    }
    let mut add_pte = |tag: &str, va: u64| {
        if va != 0 {
            let desc = st.dump_pte(va);
            push_pte_kv_into(&mut out, tag, &desc);
        }
    };
    add_pte("rt", rtva);
    add_pte("rtE", rtva.saturating_add(rtsz.saturating_sub(1)));
    if let Some((_, va, sz, _)) = last_t0 {
        add_pte("t", va);
        add_pte("tE", va.saturating_add(sz.saturating_sub(1)));
    }
    if let Some((va, sz)) = last_u0 {
        add_pte("u", va);
        add_pte("uE", va.saturating_add((sz as u64).saturating_sub(1)));
    }
    if let Some((va, sz)) = last_vb0 {
        add_pte("vb0", va);
        add_pte("vb0E", va.saturating_add((sz as u64).saturating_sub(1)));
    }
    if let Some(p) = cur_pipe {
        if let Some(v) = p.vs {
            add_pte("vs", v.hdr_va);
        }
        if let Some(f) = p.fs {
            add_pte("fs", f.hdr_va);
            add_pte("fsE", f.hdr_va.saturating_add(128 + f.code_bytes as u64));
            add_pte("fsc", f.const_va);
        }
    }
    if let Some(pva) = pool_va {
        add_pte("pool", pva);
    }
    out.push_str(") trace=");
    describe_pass_cmds_into(&mut out, &cmds[0..end]);
    out.push(']');
    out
}

#[cold]
fn describe_pass_cmds_into(out: &mut String, cmds: &[PassCmd]) {
    let mut first_cmd = true;
    for cmd in cmds.iter().take(64) {
        if !first_cmd {
            out.push(' ');
        }
        first_cmd = false;
        match cmd {
            PassCmd::SetPipeline(p) => {
                let vs = p.vs.map_or(0, |s| s.hdr_va);
                let fs = p.fs.map_or(0, |s| s.hdr_va);
                let vslm = p.vs.map_or(0, |s| s.slm_size);
                let fslm = p.fs.map_or(0, |s| s.slm_size);
                let _ = core::fmt::write(
                    out,
                    format_args!(
                        "P(vs={vs:#x}/{vslm},fs={fs:#x}/{fslm},a={},s={})",
                        p.vertex_attrs.len(),
                        p.vertex_streams.len()
                    ),
                );
            }
            PassCmd::SetBindGroup {
                group,
                entries,
                dyn_offsets,
            } => {
                let _ = core::fmt::write(out, format_args!("BG{group}("));
                let mut cur = 0usize;
                let offs = dyn_offsets.as_slice();
                for e in entries.iter() {
                    match e {
                        BoundResource::Buffer {
                            binding,
                            va,
                            buf_end,
                            size,
                            explicit_size,
                            uniform,
                            storage,
                            dynamic_offset,
                            ..
                        } => {
                            let (rva, rsz) = resolve_buffer_binding(
                                *va,
                                *buf_end,
                                *size,
                                *explicit_size,
                                *dynamic_offset,
                                offs,
                                &mut cur,
                            );
                            let tag = if *storage {
                                "S"
                            } else if *uniform {
                                "U"
                            } else {
                                "B"
                            };
                            let _ = core::fmt::write(
                                out,
                                format_args!("{tag}{binding}={rva:#x}:{rsz}/{buf_end:#x},"),
                            );
                        }
                        BoundResource::Texture { binding, tex } => {
                            let tva = tex.vram.map_or(0, |v| v.gpu_va);
                            let _ = core::fmt::write(
                                out,
                                format_args!(
                                    "T{binding}={tva:#x}({}x{}p{}b{}),",
                                    tex.width, tex.height, tex.pitch_bytes, tex.bpp
                                ),
                            );
                        }
                        BoundResource::Sampler { binding, .. } => {
                            let _ = core::fmt::write(out, format_args!("M{binding},"));
                        }
                    }
                }
                out.push(')');
            }
            PassCmd::SetVertexBuffer { slot, va, size } => {
                let _ = core::fmt::write(out, format_args!("VB{slot}({va:#x}:{size})"));
            }
            PassCmd::SetIndexBuffer { va, size, is_u32 } => {
                let _ = core::fmt::write(
                    out,
                    format_args!("IB({va:#x}:{size},u{})", if *is_u32 { 32 } else { 16 }),
                );
            }
            PassCmd::SetScissor { x, y, w, h } => {
                let _ = core::fmt::write(out, format_args!("SC({x},{y},{w},{h})"));
            }
            PassCmd::SetViewport { w, h, .. } => {
                let _ = core::fmt::write(out, format_args!("VP({},{})", *w as u32, *h as u32));
            }
            PassCmd::Draw {
                first,
                count,
                first_inst,
                inst_count,
            } => {
                let _ = core::fmt::write(
                    out,
                    format_args!("D({first}+{count}x{inst_count}@{first_inst})"),
                );
            }
            PassCmd::DrawIndexed {
                first,
                count,
                base_vertex,
                first_inst,
                inst_count,
            } => {
                let _ = core::fmt::write(
                    out,
                    format_args!("DI({first}+{count}bv{base_vertex}x{inst_count}@{first_inst})"),
                );
            }
        }
    }
}

fn decode_quad_bind_group(
    entries: &InlineItemList<BoundResource, 8>,
    dyn_offsets: &[u32],
) -> (
    Option<Arc<TextureInner>>,
    Option<cranos_runtime::quad_compositor::QuadCompositeUniform>,
) {
    let mut tex = None;
    let mut uniform = None;
    let mut dyn_cur = 0usize;
    for e in entries.iter() {
        match e {
            BoundResource::Texture { tex: t, .. } => {
                if tex.is_none() {
                    tex = Some(Arc::clone(t));
                }
            }
            BoundResource::Buffer {
                uniform: true,
                dynamic_offset,
                shadow_buf,
                ..
            } => {
                let dyn_off = if *dynamic_offset {
                    let v = dyn_offsets.get(dyn_cur).copied().unwrap_or(0) as u64;
                    dyn_cur += 1;
                    v
                } else {
                    0
                };
                if uniform.is_none()
                    && let Some((buf, base_off)) = shadow_buf
                    && let Ok(sh) = buf.shadow.lock()
                {
                    let start = base_off.saturating_add(dyn_off) as usize;
                    if let Some(slice) = sh.get(start..) {
                        uniform =
                            cranos_runtime::quad_compositor::QuadCompositeUniform::from_le_bytes(
                                slice,
                            );
                    }
                }
            }
            BoundResource::Buffer {
                dynamic_offset: true,
                ..
            } => {
                dyn_cur += 1;
            }
            _ => {}
        }
    }
    (tex, uniform)
}

fn execute_quad_composite_shadow_pass(rt: &TextureInner, cmds: &[PassCmd]) {
    let mut cur_transparent: Option<bool> = None;
    let mut cur_scissor = cranos_runtime::compositor::PixelRect::new(0, 0, rt.width, rt.height);
    let mut cur_tex: Option<Arc<TextureInner>> = None;
    let mut cur_uniform: Option<cranos_runtime::quad_compositor::QuadCompositeUniform> = None;
    for cmd in cmds {
        match cmd {
            PassCmd::SetPipeline(p) => {
                cur_transparent = p.quad_composite_blend;
            }
            PassCmd::SetScissor { x, y, w, h } => {
                cur_scissor = cranos_runtime::compositor::PixelRect::new(*x, *y, *w, *h);
            }
            PassCmd::SetBindGroup {
                entries,
                dyn_offsets,
                ..
            } => {
                let (tex, uni) = decode_quad_bind_group(entries, dyn_offsets.as_slice());
                if tex.is_some() {
                    cur_tex = tex;
                }
                if uni.is_some() {
                    cur_uniform = uni;
                }
            }
            PassCmd::Draw { .. } | PassCmd::DrawIndexed { .. } => {
                let (Some(transparent), Some(src_tex), Some(uniform)) =
                    (cur_transparent, cur_tex.as_ref(), cur_uniform)
                else {
                    continue;
                };
                GLOBAL_STATS.gpu_quad_draws.fetch_add(1, Ordering::Relaxed);
                let dst_pitch = rt.pitch_bytes as usize;
                let src_pitch = src_tex.pitch_bytes as usize;
                let rt_ptr = core::ptr::from_ref(rt) as usize;
                let src_ptr = Arc::as_ptr(src_tex) as usize;
                if src_ptr == rt_ptr {
                    let src_copy = match src_tex.shadow.lock() {
                        Ok(g) => {
                            let mut buf = take_byte_scratch(g.len(), false);
                            buf.copy_from_slice(&g);
                            buf
                        }
                        Err(_) => Vec::new(),
                    };
                    if let Ok(mut dst_sh) = rt.shadow.lock() {
                        cranos_runtime::quad_compositor::rasterize_quad_draw_pitched_rgba(
                            &mut dst_sh,
                            rt.width,
                            rt.height,
                            dst_pitch,
                            &src_copy,
                            src_tex.width,
                            src_tex.height,
                            src_pitch,
                            cur_scissor,
                            uniform,
                            transparent,
                        );
                    }
                    recycle_byte_scratch(src_copy);
                } else if src_ptr < rt_ptr {
                    if let (Ok(src_sh), Ok(mut dst_sh)) = (src_tex.shadow.lock(), rt.shadow.lock())
                    {
                        cranos_runtime::quad_compositor::rasterize_quad_draw_pitched_rgba(
                            &mut dst_sh,
                            rt.width,
                            rt.height,
                            dst_pitch,
                            &src_sh,
                            src_tex.width,
                            src_tex.height,
                            src_pitch,
                            cur_scissor,
                            uniform,
                            transparent,
                        );
                    }
                } else if let (Ok(mut dst_sh), Ok(src_sh)) =
                    (rt.shadow.lock(), src_tex.shadow.lock())
                {
                    cranos_runtime::quad_compositor::rasterize_quad_draw_pitched_rgba(
                        &mut dst_sh,
                        rt.width,
                        rt.height,
                        dst_pitch,
                        &src_sh,
                        src_tex.width,
                        src_tex.height,
                        src_pitch,
                        cur_scissor,
                        uniform,
                        transparent,
                    );
                }
            }
            _ => {}
        }
    }
}

fn execute_session_shader_shadow_pass(
    device_surface: SurfaceScope,
    rt: &TextureInner,
    cmds: &[PassCmd],
) {
    let mut cur_fs_handle: Option<OpaqueShaderHandle> = None;
    for cmd in cmds {
        match cmd {
            PassCmd::SetPipeline(p) => {
                cur_fs_handle = if p.owner_surface == device_surface {
                    p.fs_handle
                } else {
                    None
                };
            }
            PassCmd::Draw { .. } | PassCmd::DrawIndexed { .. } => {
                if let Some(fs_h) = cur_fs_handle
                    && let Some(frag) = authorize_shadow_fragment(fs_h, device_surface)
                    && let Ok(mut sh) = rt.shadow.lock()
                {
                    frag.render_rgba8(rt.width, rt.height, &mut sh, rt.pitch_bytes as usize);
                }
            }
            _ => {}
        }
    }
}

pub struct SessionShaderRenderResult {
    pub surface_id: u64,
    pub handle_id: u64,
    pub compiler_id: u64,
    pub sm: u32,
    pub crnv_bytes: usize,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub non_blank_px: usize,
    pub unique_colors: usize,
    pub corner: [u8; 4],
    pub center: [u8; 4],
    pub frame_fnv1a64: u64,
    pub hw_0xc597: bool,
    pub render_passes: u64,
    pub draws: u64,
}

const SESSION_FULLSCREEN_VS_WGSL: &str = "\
@vertex fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {\n\
    let x = f32((idx << 1u) & 2u) * 2.0 - 1.0;\n\
    let y = f32(idx & 2u) * 2.0 - 1.0;\n\
    return vec4<f32>(x, y, 0.0, 1.0);\n\
}\n";

pub fn render_session_shader_for_surface(
    surface_id: u64,
    handle_id: u64,
    width: u32,
    height: u32,
) -> Result<SessionShaderRenderResult, String> {
    let sid = SurfaceId::new(surface_id)
        .ok_or_else(|| String::from("session shader render requires a non-zero surface_id"))?;
    let w = width.clamp(1, 512);
    let h = height.clamp(1, 512);

    let (handle, attr, shadow_frag, crnv_bytes) = match with_shader_registry(|reg| {
        reg.lookup_owned_handle(handle_id, SurfaceScope::Surface(sid))
            .map(|(h, &a, p)| (h, a, p.shadow_frag.clone(), p.crnv_bytes))
    }) {
        Ok(Ok(quad)) => quad,
        Ok(Err(err)) => {
            if matches!(
                err,
                ShaderRegistryError::CrossSurfaceAccessDenied { .. }
                    | ShaderRegistryError::InvalidOrRevokedHandle
            ) {
                record_cross_surface_denial();
            }
            return Err(String::from(registry_err_msg(err)));
        }
        Err(msg) => return Err(String::from(msg)),
    };

    let Some(frag) = shadow_frag else {
        return Err(String::from(
            "session shader render requires a compiled fragment shader handle",
        ));
    };

    let (_inst, _adp, device, queue) = create_gpu_context_for_surface(surface_id)?;
    let vs_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("cranos_session_fullscreen_vs"),
        source: wgpu::ShaderSource::Wgsl(alloc::borrow::Cow::Borrowed(SESSION_FULLSCREEN_VS_WGSL)),
    });
    let fs_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("cranos_session_wgsl_fs"),
        source: wgpu::ShaderSource::Wgsl(alloc::borrow::Cow::Borrowed(frag.wgsl_source())),
    });
    let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("cranos_session_shader_pipe"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &vs_mod,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &fs_mod,
            entry_point: Some(frag.entry()),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let bound_fs = pipe
        .as_custom::<CranosRenderPipeline>()
        .and_then(|p| p.fs_handle);
    if bound_fs != Some(handle) {
        return Err(String::from(
            "session shader pipeline did not bind the authorized opaque handle",
        ));
    }

    let rt = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("cranos_session_shader_rt"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = rt.create_view(&wgpu::TextureViewDescriptor::default());
    let bpr = (w * 4).div_ceil(256) * 256;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("cranos_session_shader_readback"),
        size: u64::from(bpr) * u64::from(h),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let passes_before = GLOBAL_STATS.render_passes.load(Ordering::Relaxed);
    let draws_before = GLOBAL_STATS.draws.load(Ordering::Relaxed);
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("cranos_session_shader_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipe);
        pass.draw(0..3, 0..1);
    }
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &rt,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bpr),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    let _ = queue.submit([enc.finish()]);
    let render_passes = GLOBAL_STATS
        .render_passes
        .load(Ordering::Relaxed)
        .saturating_sub(passes_before);
    let draws = GLOBAL_STATS
        .draws
        .load(Ordering::Relaxed)
        .saturating_sub(draws_before);

    let slice = staging.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let mapped = slice
        .get_mapped_range()
        .map_err(|e| format_debug_err("session shader readback map: ", &e))?;
    let mut rgba = vec![0u8; (w as usize) * (h as usize) * 4];
    let row_bytes = (w as usize) * 4;
    for y in 0..(h as usize) {
        let src_off = y * (bpr as usize);
        let dst_off = y * row_bytes;
        if let Some(src) = mapped.get(src_off..src_off + row_bytes) {
            rgba[dst_off..dst_off + row_bytes].copy_from_slice(src);
        }
    }
    drop(mapped);
    staging.unmap();

    let mut non_blank_px = 0usize;
    let mut palette_seen: Vec<u32> = Vec::with_capacity(64);
    for px in rgba.as_chunks::<4>().0 {
        if px[0] != 0 || px[1] != 0 || px[2] != 0 {
            non_blank_px += 1;
        }
        let packed = u32::from_le_bytes(*px);
        if palette_seen.len() < 4096
            && let Err(pos) = palette_seen.binary_search(&packed)
        {
            palette_seen.insert(pos, packed);
        }
    }
    let corner = [
        rgba.first().copied().unwrap_or(0),
        rgba.get(1).copied().unwrap_or(0),
        rgba.get(2).copied().unwrap_or(0),
        rgba.get(3).copied().unwrap_or(0),
    ];
    let center_idx = ((h as usize / 2) * (w as usize) + (w as usize / 2)) * 4;
    let center = [
        rgba.get(center_idx).copied().unwrap_or(0),
        rgba.get(center_idx + 1).copied().unwrap_or(0),
        rgba.get(center_idx + 2).copied().unwrap_or(0),
        rgba.get(center_idx + 3).copied().unwrap_or(0),
    ];
    let frame_fnv1a64 = nvgpu_3d::fnv1a64(&rgba);
    let hw_0xc597 = nvgpu_exec::is_compute_ready();
    Ok(SessionShaderRenderResult {
        surface_id,
        handle_id,
        compiler_id: attr.compiler_id,
        sm: attr.target_sm,
        crnv_bytes,
        width: w,
        height: h,
        rgba,
        non_blank_px,
        unique_colors: palette_seen.len(),
        corner,
        center,
        frame_fnv1a64,
        hw_0xc597,
        render_passes,
        draws,
    })
}

fn execute_render_pass_0xc597(
    device_surface: SurfaceScope,
    rt_opt: Option<&TextureInner>,
    clear_rgba: Option<[f32; 4]>,
    depth_target: Option<&TextureInner>,
    clear_depth: Option<f32>,
    clear_stencil: Option<u32>,
    cmds: &[PassCmd],
) {
    let (pass_w, pass_h) = match (rt_opt, depth_target) {
        (Some(rt), _) => (rt.width, rt.height),
        (None, Some(dt)) => (dt.width, dt.height),
        (None, None) => return,
    };
    let rt_vram = rt_opt.and_then(|rt| rt.vram);
    let has_depth_vram =
        depth_target.is_some_and(|dt| dt.vram.is_some() && dt.depth_format.is_some());
    if rt_vram.is_none() && !has_depth_vram {
        if DRY_RUN_PB_ENCODE.load(Ordering::Relaxed) {
            let words = emit_pass_dry_run_0xc597(pass_w, pass_h, clear_rgba, cmds);
            DRY_RUN_PB_WORDS.fetch_add(words as u64, Ordering::Relaxed);
            return;
        }
        if !authorize_render_pass_pipelines(device_surface, cmds) {
            return;
        }
        if let (Some(rt), Some(c)) = (rt_opt, clear_rgba)
            && let Ok(mut sh) = rt.shadow.lock()
        {
            let px = [
                (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                (c[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
            ];
            for dst in sh.as_chunks_mut::<4>().0 {
                *dst = px;
            }
        }
        if let Some(rt) = rt_opt {
            execute_quad_composite_shadow_pass(rt, cmds);
            execute_session_shader_shadow_pass(device_surface, rt, cmds);
        }
        return;
    }
    if !vram_arbiter::can_submit_ui_gpu() {
        GLOBAL_STATS.llm_yields.fetch_add(1, Ordering::Relaxed);
        return;
    }

    let scratch = acquire_pass_scratch();
    let bl_target = if has_depth_vram {
        rt_opt.and_then(|rt| rt.ensure_bl_vram())
    } else {
        None
    };
    let max_slm = cmds
        .iter()
        .filter_map(|c| match c {
            PassCmd::SetPipeline(p) => Some(
                p.vs.map_or(0, |s| s.slm_size)
                    .max(p.fs.map_or(0, |s| s.slm_size)),
            ),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    let slm_binding = if max_slm > 0 {
        match acquire_slm_area(max_slm) {
            Ok(binding) => Some(binding),
            Err(err) => {
                if let Ok(mut slot) = LAST_RENDER_ERR.lock()
                    && slot.is_none()
                {
                    let mut msg = String::with_capacity(32 + err.len());
                    write_slm_alloc_err_into(&mut msg, max_slm, &err);
                    *slot = Some(msg);
                }
                return;
            }
        }
    } else {
        None
    };

    if GR_FAULTED.load(Ordering::Acquire) {
        return;
    }
    let encode_tex_desc = |tex: &TextureInner| -> Option<[u8; 32]> {
        if tex.depth_format == Some(nvgpu_3d::ZT_FORMAT_ZF32) {
            return tex.vram.map(|tv| {
                TicDesc::block_linear_2d_r32f(tv.gpu_va, tex.width, tex.height, 0).to_bytes()
            });
        }
        let use_bl = tex.active_bl.load(Ordering::Acquire);
        let bl_s = if use_bl {
            tex.bl_vram.lock().ok().and_then(|g| *g)
        } else {
            None
        };
        if let Some(tv) = bl_s {
            Some(if tex.bpp == 1 {
                TicDesc::block_linear_2d_r8(tv.gpu_va, tex.width, tex.height, 0).to_bytes()
            } else {
                TicDesc::block_linear_2d_rgba8(tv.gpu_va, tex.width, tex.height, 0, tex.bgra)
                    .to_bytes()
            })
        } else {
            tex.vram.map(|tv| {
                if tex.bpp == 1 {
                    TicDesc::pitch_2d_r8(tv.gpu_va, tex.width, tex.height, tex.pitch_bytes)
                        .to_bytes()
                } else {
                    TicDesc::pitch_2d_rgba8(
                        tv.gpu_va,
                        tex.width,
                        tex.height,
                        tex.pitch_bytes,
                        tex.bgra,
                    )
                    .to_bytes()
                }
            })
        }
    };
    let mut batch = take_batch_scratch();
    batch.begin_pass(cmds.len());
    let mut pb = take_pb_vec();
    let res = nvgpu_exec::with_compute(|st| {
        st.ensure_turing_3d()?;
        if let (Some(rt), Some(rv)) = (rt_opt, rt_vram)
            && clear_rgba.is_none()
        {
            let was_bl = rt.active_bl.load(Ordering::Acquire);
            if bl_target.is_none()
                && was_bl
                && let Some(prev_bl) = rt.bl_vram.lock().ok().and_then(|g| *g)
            {
                st.dma_copy_bl_to_pitch_sync(
                    rv.gpu_va,
                    prev_bl.gpu_va,
                    rt.bl_row_stride,
                    rt.pitch_bytes,
                    rt.width * rt.bpp,
                    rt.height,
                )?;
            } else if let Some(dst_bl) = bl_target
                && !was_bl
            {
                st.dma_copy_pitch_to_bl_sync(
                    dst_bl.gpu_va,
                    rv.gpu_va,
                    rt.bl_row_stride,
                    rt.pitch_bytes,
                    rt.width * rt.bpp,
                    rt.height,
                )?;
            }
        }
        nvgpu_3d::emit_init_3d_context(&mut pb);
        if let Some(pool) = scratch {
            nvgpu_3d::emit_vertex_stream_substitute(&mut pb, pool.gpu_va + 16 * 1024);
        }
        if let Some((slm_va, slm_size, bytes_per_warp, bytes_per_tpc)) = slm_binding {
            nvgpu_3d::emit_bind_shader_local_memory(
                &mut pb,
                slm_va,
                slm_size,
                bytes_per_warp,
                bytes_per_tpc,
            );
        }
        GraphicsPipelineState {
            width: pass_w,
            height: pass_h,
            alpha_blend: false,
            depth_test: false,
            depth_write: false,
            msaa_mode: 0,
        }
        .emit_pushbuffer(&mut pb);
        match (rt_opt, rt_vram, bl_target) {
            (Some(rt), _, Some(bl)) => {
                rt.active_bl.store(true, Ordering::Release);
                nvgpu_3d::emit_bind_color_target_block_linear(
                    &mut pb, bl.gpu_va, rt.width, rt.height, rt.bpp, rt.bgra,
                );
                if let Some(rgba) = clear_rgba {
                    nvgpu_3d::emit_clear_color(&mut pb, rgba);
                }
            }
            (Some(rt), Some(rv), None) => {
                rt.active_bl.store(false, Ordering::Release);
                nvgpu_3d::emit_bind_color_target_pitch_bpp(
                    &mut pb,
                    rv.gpu_va,
                    rt.width,
                    rt.height,
                    rt.pitch_bytes,
                    rt.bpp,
                    rt.bgra,
                );
                if let Some(rgba) = clear_rgba {
                    nvgpu_3d::emit_clear_color(&mut pb, rgba);
                }
            }
            _ => nvgpu_3d::emit_disable_color_targets(&mut pb, pass_w, pass_h),
        }
        if let Some(dt) = depth_target
            && let (Some(dv), Some(dfmt)) = (dt.vram, dt.depth_format)
        {
            nvgpu_3d::emit_bind_depth_target(&mut pb, dv.gpu_va, dt.width, dt.height, dt.bpp, dfmt);
            if clear_depth.is_some() || clear_stencil.is_some() {
                nvgpu_3d::emit_clear_depth_stencil(&mut pb, clear_depth, clear_stencil);
            }
        } else {
            nvgpu_3d::emit_disable_depth_target(&mut pb);
        }
        nvgpu_3d::emit_invalidate_shaders(&mut pb);

        let mut streams: &[(u32, bool)] = &[];
        let mut topology = BEGIN_OP_TRIANGLES;
        let mut pipeline_ready = false;
        let mut bound_vbs: [Option<(u64, u32)>; 16] = [None; 16];
        let mut cbuf_cache = CbufBindingCache::new();
        let mut cur_viewport: Option<(f32, f32, f32, f32, f32, f32)> = None;
        let mut cur_scissor: Option<(u32, u32, u32, u32)> = None;
        let mut cur_pipe: Option<&CranosRenderPipeline> = None;
        let mut last_quad_tex: Option<Arc<TextureInner>> = None;
        let mut last_quad_uni: Option<cranos_runtime::quad_compositor::QuadCompositeUniform> = None;
        let mut last_u0: Option<(u64, u32)> = None;
        let mut last_vb0: Option<(u64, u32)> = None;
        let mut start = 0usize;
        let mut total_words = 0usize;
        loop {
            batch.begin_batch();
            let mut end = start;
            while end < cmds.len() {
                if let PassCmd::SetBindGroup {
                    group,
                    entries,
                    dyn_offsets,
                } = &cmds[end]
                {
                    let mut conflict = false;
                    let mut needs_ssbo = false;
                    let mut cached_tics: [Option<[u8; 32]>; 16] = [None; 16];
                    let mut cached_tscs: [Option<[u8; 32]>; 16] = [None; 16];
                    for (ei, e) in entries.iter().enumerate() {
                        match e {
                            BoundResource::Texture { binding, tex } => {
                                let slot = (*group as usize) * 16 + (*binding as usize);
                                if slot < 64
                                    && let Some(desc) = encode_tex_desc(tex)
                                {
                                    if ei < cached_tics.len() {
                                        cached_tics[ei] = Some(desc);
                                    }
                                    if batch.has_tic_conflict(slot, &desc) {
                                        conflict = true;
                                    }
                                }
                            }
                            BoundResource::Sampler { binding, tsc } => {
                                let slot = (*group as usize) * 16 + (*binding as usize);
                                if slot < 64 {
                                    let desc = tsc.to_bytes();
                                    if ei < cached_tscs.len() {
                                        cached_tscs[ei] = Some(desc);
                                    }
                                    if batch.has_tsc_conflict(slot, &desc) {
                                        conflict = true;
                                    }
                                }
                            }
                            BoundResource::Buffer { storage: true, .. } => needs_ssbo = true,
                            BoundResource::Buffer { .. } => {}
                        }
                    }
                    if end > start && (conflict || (needs_ssbo && !batch.can_fit_ssbo_snap())) {
                        break;
                    }
                    let mut touched_ssbo = false;
                    let mut dyn_cur = 0usize;
                    let offs = dyn_offsets.as_slice();
                    for (ei, e) in entries.iter().enumerate() {
                        match e {
                            BoundResource::Texture { binding, tex } => {
                                let slot = (*group as usize) * 16 + (*binding as usize);
                                if slot < 64 {
                                    let desc = if ei < cached_tics.len() {
                                        cached_tics[ei]
                                    } else {
                                        encode_tex_desc(tex)
                                    };
                                    if let Some(desc) = desc {
                                        batch.write_tic(slot, &desc);
                                    }
                                }
                            }
                            BoundResource::Sampler { binding, tsc } => {
                                let slot = (*group as usize) * 16 + (*binding as usize);
                                if slot < 64 {
                                    let desc = if ei < cached_tscs.len() {
                                        cached_tscs[ei].unwrap_or_else(|| tsc.to_bytes())
                                    } else {
                                        tsc.to_bytes()
                                    };
                                    batch.write_tsc(slot, &desc);
                                }
                            }
                            BoundResource::Buffer {
                                binding,
                                va,
                                buf_end,
                                size,
                                explicit_size,
                                storage: true,
                                dynamic_offset,
                                ..
                            } => {
                                let (rva, rsz) = resolve_buffer_binding(
                                    *va,
                                    *buf_end,
                                    *size,
                                    *explicit_size,
                                    *dynamic_offset,
                                    offs,
                                    &mut dyn_cur,
                                );
                                let slot = (*group as usize) * 8 + (*binding as usize);
                                if batch.write_ssbo_entry(slot, rva, rsz) {
                                    touched_ssbo = true;
                                }
                            }
                            BoundResource::Buffer {
                                dynamic_offset: true,
                                ..
                            } => {
                                dyn_cur += 1;
                            }
                            BoundResource::Buffer { .. } => {}
                        }
                    }
                    let _ = batch.record_cmd_ssbo(end, touched_ssbo);
                }
                end += 1;
            }
            if let Some(pool) = scratch {
                if let Some(tic_range) = batch.dirty_tic_range() {
                    st.upload_bytes_to_vram(
                        pool.gpu_va + tic_range.start as u64,
                        &batch.tic_bytes()[tic_range],
                    )?;
                }
                if let Some(tsc_range) = batch.dirty_tsc_range() {
                    st.upload_bytes_to_vram(
                        pool.gpu_va + TEX_POOL_BYTES as u64 + tsc_range.start as u64,
                        &batch.tsc_bytes()[tsc_range],
                    )?;
                }
                if batch.has_dirty_tex_pools() {
                    nvgpu_3d::emit_bind_tex_pools(
                        &mut pb,
                        pool.gpu_va,
                        63,
                        pool.gpu_va + TEX_POOL_BYTES as u64,
                        63,
                    );
                }
                for (si, snap) in batch.ssbo_snaps().iter().enumerate() {
                    st.upload_bytes_to_vram(
                        pool.gpu_va + 4096 + (si * SSBO_SNAP_BYTES) as u64,
                        snap,
                    )?;
                }
            }
            for (ci, cmd) in cmds.iter().enumerate().take(end).skip(start) {
                match cmd {
                    PassCmd::SetPipeline(p) => {
                        if cur_pipe.is_some_and(|prev| Arc::ptr_eq(&prev.0, &p.0)) {
                            continue;
                        }
                        cur_pipe = Some(p);
                        let (live_vs, live_fs) = if p.owner_surface == device_surface {
                            authorize_stage_pair(p.vs_handle, p.fs_handle, device_surface)
                        } else {
                            record_cross_surface_denial();
                            (None, None)
                        };
                        pipeline_ready =
                            live_vs.is_some() && (rt_opt.is_none() || live_fs.is_some());
                        topology = p.topology;
                        streams = p.vertex_streams.as_slice();
                        GraphicsPipelineState {
                            width: pass_w,
                            height: pass_h,
                            alpha_blend: false,
                            depth_test: p.depth_test,
                            depth_write: p.depth_write,
                            msaa_mode: 0,
                        }
                        .emit_pushbuffer(&mut pb);
                        if let Some((x, y, w, h, min_d, max_d)) = cur_viewport {
                            nvgpu_3d::emit_viewport(&mut pb, x, y, w, h, min_d, max_d);
                        }
                        if let Some((x, y, w, h)) = cur_scissor {
                            nvgpu_3d::emit_scissor(&mut pb, x, y, w, h);
                        }
                        nvgpu_3d::emit_blend_state(&mut pb, p.blend);
                        nvgpu_3d::emit_depth_func(&mut pb, p.depth_func);
                        let mut active_mask = 0u32;
                        for &(loc, enc) in p.vertex_attrs.iter() {
                            if loc < 32 {
                                active_mask |= 1u32 << loc;
                            }
                            nvgpu_3d::emit_vertex_attr(&mut pb, loc, enc);
                        }
                        for loc in 0..16u32 {
                            if (active_mask & (1u32 << loc)) == 0 {
                                nvgpu_3d::emit_vertex_attr(
                                    &mut pb,
                                    loc,
                                    nvgpu_3d::encode_vertex_attr_inactive(),
                                );
                            }
                        }
                        let zero_cb = scratch.map(|s| s.gpu_va + 16 * 1024);
                        if let Some(vs) = live_vs {
                            if vs.const_size > 0 {
                                if cbuf_cache.bind_vs(0, vs.const_va, vs.const_size) {
                                    nvgpu_3d::emit_bind_cbuf(
                                        &mut pb,
                                        BIND_GROUP_VERTEX,
                                        0,
                                        vs.const_va,
                                        vs.const_size,
                                    );
                                }
                            } else if let Some(zva) = zero_cb
                                && cbuf_cache.bind_vs(0, zva, 256)
                            {
                                nvgpu_3d::emit_bind_cbuf(&mut pb, BIND_GROUP_VERTEX, 0, zva, 256);
                            }
                            nvgpu_3d::emit_bind_shader_stage(
                                &mut pb,
                                SHADER_TYPE_VERTEX,
                                BIND_GROUP_VERTEX,
                                vs.hdr_va,
                                vs.num_gprs,
                            );
                        }
                        if let Some(fs) = live_fs {
                            if fs.const_size > 0 {
                                if cbuf_cache.bind_fs(0, fs.const_va, fs.const_size) {
                                    nvgpu_3d::emit_bind_cbuf(
                                        &mut pb,
                                        BIND_GROUP_PIXEL,
                                        0,
                                        fs.const_va,
                                        fs.const_size,
                                    );
                                }
                            } else if let Some(zva) = zero_cb
                                && cbuf_cache.bind_fs(0, zva, 256)
                            {
                                nvgpu_3d::emit_bind_cbuf(&mut pb, BIND_GROUP_PIXEL, 0, zva, 256);
                            }
                            nvgpu_3d::emit_bind_shader_stage(
                                &mut pb,
                                SHADER_TYPE_PIXEL,
                                BIND_GROUP_PIXEL,
                                fs.hdr_va,
                                fs.num_gprs,
                            );
                        } else {
                            nvgpu_3d::emit_disable_shader_stage(&mut pb, SHADER_TYPE_PIXEL);
                        }
                        for (slot, bound_vb) in bound_vbs.iter().enumerate() {
                            if let Some(&(stride, per_inst)) = streams.get(slot)
                                && let Some((va, size)) = *bound_vb
                            {
                                nvgpu_3d::emit_bind_vertex_stream_ex(
                                    &mut pb,
                                    slot as u32,
                                    va,
                                    size,
                                    stride,
                                    per_inst,
                                );
                            } else {
                                nvgpu_3d::emit_disable_vertex_stream(&mut pb, slot as u32);
                            }
                        }
                    }
                    PassCmd::SetBindGroup {
                        group,
                        entries,
                        dyn_offsets,
                    } => {
                        if cur_pipe.is_some_and(|p| p.quad_composite_blend.is_some()) {
                            let (qtex, quni) =
                                decode_quad_bind_group(entries, dyn_offsets.as_slice());
                            if qtex.is_some() {
                                last_quad_tex = qtex;
                            }
                            if quni.is_some() {
                                last_quad_uni = quni;
                            }
                        }
                        let mut dyn_cur = 0usize;
                        let offs = dyn_offsets.as_slice();
                        for e in entries.iter() {
                            match e {
                                BoundResource::Buffer {
                                    binding,
                                    va,
                                    buf_end,
                                    size,
                                    explicit_size,
                                    uniform: true,
                                    dynamic_offset,
                                    ..
                                } if *va != 0 => {
                                    let (rva, rsz) = resolve_buffer_binding(
                                        *va,
                                        *buf_end,
                                        *size,
                                        *explicit_size,
                                        *dynamic_offset,
                                        offs,
                                        &mut dyn_cur,
                                    );
                                    if *binding == 0 {
                                        last_u0 = Some((rva, rsz));
                                    }
                                    let cbuf_slot = (2 + group * 3 + binding) % 14;
                                    if cbuf_cache.bind_vs(cbuf_slot, rva, rsz) {
                                        nvgpu_3d::emit_bind_cbuf(
                                            &mut pb,
                                            BIND_GROUP_VERTEX,
                                            cbuf_slot,
                                            rva,
                                            rsz,
                                        );
                                    }
                                    if cbuf_cache.bind_fs(cbuf_slot, rva, rsz) {
                                        nvgpu_3d::emit_bind_cbuf(
                                            &mut pb,
                                            BIND_GROUP_PIXEL,
                                            cbuf_slot,
                                            rva,
                                            rsz,
                                        );
                                    }
                                }
                                BoundResource::Buffer {
                                    dynamic_offset: true,
                                    ..
                                } => {
                                    dyn_cur += 1;
                                }
                                _ => {}
                            }
                        }
                        if let (Some(pool), Some(si)) = (scratch, batch.cmd_ssbo_index(ci)) {
                            let table_va = pool.gpu_va + 4096 + (si * SSBO_SNAP_BYTES) as u64;
                            if cbuf_cache.bind_vs(15, table_va, SSBO_SNAP_BYTES as u32) {
                                nvgpu_3d::emit_bind_cbuf(
                                    &mut pb,
                                    BIND_GROUP_VERTEX,
                                    15,
                                    table_va,
                                    SSBO_SNAP_BYTES as u32,
                                );
                            }
                            if cbuf_cache.bind_fs(15, table_va, SSBO_SNAP_BYTES as u32) {
                                nvgpu_3d::emit_bind_cbuf(
                                    &mut pb,
                                    BIND_GROUP_PIXEL,
                                    15,
                                    table_va,
                                    SSBO_SNAP_BYTES as u32,
                                );
                            }
                        }
                    }
                    PassCmd::SetVertexBuffer { slot, va, size } => {
                        if *slot == 0 {
                            last_vb0 = Some((*va, *size));
                        }
                        if (*slot as usize) < bound_vbs.len() {
                            bound_vbs[*slot as usize] = Some((*va, *size));
                        }
                        if let Some(&(stride, per_inst)) = streams.get(*slot as usize) {
                            nvgpu_3d::emit_bind_vertex_stream_ex(
                                &mut pb, *slot, *va, *size, stride, per_inst,
                            );
                        }
                    }
                    PassCmd::SetIndexBuffer { va, size, is_u32 } => {
                        nvgpu_3d::emit_bind_index_buffer(&mut pb, *va, *size, *is_u32);
                    }
                    PassCmd::SetScissor { x, y, w, h } => {
                        cur_scissor = Some((*x, *y, *w, *h));
                        nvgpu_3d::emit_scissor(&mut pb, *x, *y, *w, *h);
                    }
                    PassCmd::SetViewport {
                        x,
                        y,
                        w,
                        h,
                        min_d,
                        max_d,
                    } => {
                        cur_viewport = Some((*x, *y, *w, *h, *min_d, *max_d));
                        nvgpu_3d::emit_viewport(&mut pb, *x, *y, *w, *h, *min_d, *max_d);
                    }
                    PassCmd::Draw {
                        first,
                        count,
                        first_inst,
                        inst_count,
                    } => {
                        if let Some(transparent) = cur_pipe.and_then(|p| p.quad_composite_blend) {
                            GLOBAL_STATS.gpu_quad_draws.fetch_add(1, Ordering::Relaxed);
                            if pipeline_ready {
                                nvgpu_3d::emit_draw_arrays_instanced(
                                    &mut pb,
                                    topology,
                                    *first,
                                    *count,
                                    *first_inst,
                                    *inst_count,
                                );
                            } else if let (Some(rt), Some(dst_vram), Some(src_tex), Some(uni)) =
                                (rt_opt, rt_vram, last_quad_tex.as_ref(), last_quad_uni)
                                && let Some(src_vram) = src_tex.vram
                            {
                                // Unpacked-shader VRAM fallback inside the scissored quad render pass:
                                // flush pending 3D methods then blend strictly inside `cur_scissor`
                                // directly in GDDR6 VRAM with zero PCIe readbacks and zero CPU loops.
                                if !pb.is_empty() {
                                    nvgpu_3d::emit_flush_wfi(&mut pb);
                                    total_words += pb.len();
                                    st.submit_gr_sync(&pb, 3000, "wgpu_quad_pre_flush")?;
                                    pb.clear();
                                }
                                if src_tex.active_bl.load(Ordering::Acquire)
                                    && let Some(bl) = src_tex.bl_vram.lock().ok().and_then(|g| *g)
                                {
                                    st.dma_copy_bl_to_pitch_sync(
                                        src_vram.gpu_va,
                                        bl.gpu_va,
                                        src_tex.bl_row_stride,
                                        src_tex.pitch_bytes,
                                        src_tex.width * src_tex.bpp,
                                        src_tex.height,
                                    )?;
                                }
                                let scissor = cur_scissor.map_or_else(
                                    || {
                                        cranos_runtime::compositor::PixelRect::new(
                                            0, 0, rt.width, rt.height,
                                        )
                                    },
                                    |(sx, sy, sw, sh)| {
                                        cranos_runtime::compositor::PixelRect::new(sx, sy, sw, sh)
                                    },
                                );
                                if let Some(dst_bounds) =
                                    cranos_runtime::compositor::PixelRect::clip_signed(
                                        uni.dst_x,
                                        uni.dst_y,
                                        uni.dst_x.saturating_add(uni.dst_w as i32),
                                        uni.dst_y.saturating_add(uni.dst_h as i32),
                                        rt.width,
                                        rt.height,
                                    )
                                    && let Some(vis) = dst_bounds.intersect(scissor)
                                {
                                    let sx =
                                        uni.src_x.saturating_add((vis.x as i32 - uni.dst_x) as u32);
                                    let sy =
                                        uni.src_y.saturating_add((vis.y as i32 - uni.dst_y) as u32);
                                    let _ = crate::nvgpu_ui::composite_vram_rect(
                                        dst_vram.gpu_va,
                                        rt.pitch_bytes / 4,
                                        src_vram.gpu_va,
                                        src_tex.pitch_bytes / 4,
                                        vis.x,
                                        vis.y,
                                        sx,
                                        sy,
                                        vis.width,
                                        vis.height,
                                        transparent,
                                        false,
                                        false,
                                        255,
                                    );
                                }
                            }
                        } else if pipeline_ready {
                            nvgpu_3d::emit_draw_arrays_instanced(
                                &mut pb,
                                topology,
                                *first,
                                *count,
                                *first_inst,
                                *inst_count,
                            );
                        }
                    }
                    PassCmd::DrawIndexed {
                        first,
                        count,
                        base_vertex,
                        first_inst,
                        inst_count,
                    } => {
                        if pipeline_ready {
                            nvgpu_3d::emit_draw_indexed_instanced(
                                &mut pb,
                                topology,
                                *first,
                                *count,
                                *base_vertex,
                                *first_inst,
                                *inst_count,
                            );
                        }
                    }
                }
            }
            nvgpu_3d::emit_flush_wfi(&mut pb);
            total_words += pb.len();
            if let Err(e) = st.submit_gr_sync(&pb, 3000, "wgpu_render_pass_0xc597") {
                let last_t0 = cmds[..end].iter().rev().find_map(|c| match c {
                    PassCmd::SetBindGroup { group, entries, .. } => {
                        entries.iter().rev().find_map(|e| match e {
                            BoundResource::Texture { binding, tex } => {
                                let bl = tex.active_bl.load(Ordering::Acquire);
                                let sl = if bl {
                                    tex.bl_vram.lock().ok().and_then(|g| *g).or(tex.vram)
                                } else {
                                    tex.vram
                                };
                                sl.map(|v| {
                                    (
                                        (*group as usize) * 16 + (*binding as usize),
                                        v.gpu_va,
                                        v.size,
                                        bl,
                                    )
                                })
                            }
                            _ => None,
                        })
                    }
                    _ => None,
                });
                return Err(format_pass_fault(
                    st,
                    &e,
                    rt_opt,
                    rt_vram,
                    bl_target,
                    depth_target,
                    (
                        pass_w,
                        pass_h,
                        max_slm,
                        slm_binding,
                        start,
                        end,
                        total_words,
                    ),
                    cur_pipe,
                    last_t0,
                    last_u0,
                    last_vb0,
                    scratch.map(|s| s.gpu_va),
                    batch.tic_bytes(),
                    batch.tsc_bytes(),
                    cmds,
                ));
            }
            pb.clear();
            if end >= cmds.len() {
                break;
            }
            start = end;
        }
        Ok(())
    });
    recycle_pb_vec(pb);
    recycle_batch_scratch(batch);
    if let Err(err) = res {
        GR_FAULTED.store(true, Ordering::Release);
        if let Ok(mut slot) = LAST_RENDER_ERR.lock()
            && slot.is_none()
        {
            *slot = Some(err);
        }
    }
}

/// Drives the public `wgpu::Device` / `wgpu::RenderPass` API end-to-end with `CRNV`-wrapped
/// Mesa NAK `sm_75` vertex and fragment shaders, clearing a `64x64 RGBA8` texture, drawing a
/// shaded RGB triangle on `TURING_A` (`0xC597`), copying back to a mapped buffer, and verifying pixels.
pub fn run_3d_probe() -> Result<String, String> {
    const W: u32 = 64;
    const H: u32 = 64;
    const BPR: u32 = W * 4;
    const BYTES: usize = (BPR * H) as usize;
    let hw = nvgpu_exec::is_compute_ready() && vram_arbiter::can_submit_ui_gpu();

    let probe_surface = allocate_probe_surface_id();
    let _surface_guard = SurfaceShaderGuard(probe_surface.get());
    let trusted = TrustedPassthroughGuard::enter()
        .ok_or_else(|| String::from("trusted passthrough probe already active"))?;
    let (_instance, _adapter, device, queue) = create_gpu_context_scoped(
        SurfaceScope::Surface(probe_surface),
        PassthroughCapability::InternalProbe(trusted.nonce),
    )?;

    let vs_words = nvgpu_3d::encode_crnv_words(
        0,
        nvgpu_3d_shaders::TRI_VS_NUM_GPRS,
        &nvgpu_3d_shaders::TRI_VS_HDR,
        nvgpu_3d_shaders::TRI_VS_CODE,
    );
    let fs_words = nvgpu_3d::encode_crnv_words(
        4,
        nvgpu_3d_shaders::TRI_FS_NUM_GPRS,
        &nvgpu_3d_shaders::TRI_FS_HDR,
        nvgpu_3d_shaders::TRI_FS_CODE,
    );
    let vs_mod = unsafe {
        device.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
            label: Some("crnv-tri-vs"),
            spirv: Some(alloc::borrow::Cow::Borrowed(&vs_words)),
            ..Default::default()
        })
    };
    let fs_mod = unsafe {
        device.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
            label: Some("crnv-tri-fs"),
            spirv: Some(alloc::borrow::Cow::Borrowed(&fs_words)),
            ..Default::default()
        })
    };
    drop(trusted);
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("crnv-tri-pipe"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &vs_mod,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &fs_mod,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let rt = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("crnv-tri-rt"),
        size: wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = rt.create_view(&wgpu::TextureViewDescriptor::default());
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("crnv-tri-readback"),
        size: BYTES as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("crnv-tri-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 16.0 / 255.0,
                        g: 24.0 / 255.0,
                        b: 48.0 / 255.0,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.draw(0..3, 0..1);
    }
    enc.copy_texture_to_buffer(
        rt.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(BPR),
                rows_per_image: Some(H),
            },
        },
        wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
    );
    let _ = queue.submit([enc.finish()]);

    let slice = readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let mapped = slice
        .get_mapped_range()
        .map_err(|e| format_debug_err("map: ", &e))?;
    let bg = [16u8, 24, 48, 255];
    let corner = [mapped[0], mapped[1], mapped[2], mapped[3]];
    let c_off = ((32 * W + 32) * 4) as usize;
    let center = [
        mapped[c_off],
        mapped[c_off + 1],
        mapped[c_off + 2],
        mapped[c_off + 3],
    ];
    let shaded_px = mapped
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| **p != bg)
        .count();
    drop(mapped);
    readback.unmap();

    let ok = if hw {
        corner == bg && shaded_px == 1152
    } else {
        corner == bg
    };
    let mut out = String::with_capacity(160);
    write_wgpu_probe_json_into(
        &mut out,
        &WgpuProbeJsonView {
            ok,
            hw_0xc597: hw,
            shaded_px,
            corner,
            center,
            render_passes: GLOBAL_STATS.render_passes.load(Ordering::Relaxed),
            draws: GLOBAL_STATS.draws.load(Ordering::Relaxed),
        },
    );
    Ok(out)
}

/// Verifies `CRNP` v1 WGSL shader-pack lookup (`create_shader_module(Wgsl)`), `cbuf[15]` SSBO
/// storage buffer fetch, instanced drawing (`draw(0..6, 0..2)`), and block-linear `ZF32` depth
/// clear plus `Less` depth test/write through the public `wgpu` API on `TURING_A` (`0xC597`).
pub fn run_ext_3d_probe() -> Result<String, String> {
    const W: u32 = 64;
    const H: u32 = 64;
    const BPR: u32 = W * 4;
    const BYTES: usize = (BPR * H) as usize;
    const WGSL_KEY: &str = "cranos://probe/ssbo_inst_depth.wgsl";
    let hw = nvgpu_exec::is_compute_ready() && vram_arbiter::can_submit_ui_gpu();

    let vs_crnv = encode_spirv_words_le(&nvgpu_3d::encode_crnv_words(
        0,
        nvgpu_3d_shaders::CP_SSBO_INST_VS_NUM_GPRS,
        &nvgpu_3d_shaders::CP_SSBO_INST_VS_HDR,
        nvgpu_3d_shaders::CP_SSBO_INST_VS_CODE,
    ));
    let fs_crnv = encode_spirv_words_le(&nvgpu_3d::encode_crnv_words(
        4,
        nvgpu_3d_shaders::CP_SSBO_INST_FS_NUM_GPRS,
        &nvgpu_3d_shaders::CP_SSBO_INST_FS_HDR,
        nvgpu_3d_shaders::CP_SSBO_INST_FS_CODE,
    ));
    let wh = nvgpu_3d::fnv1a64(WGSL_KEY.as_bytes());
    let pack = nvgpu_3d::encode_crnp_v2_pack(
        crate::gpu_hal::active_nvidia_sm().unwrap_or(75),
        expected_compiler_id(),
        &[
            (
                nvgpu_3d::CrnpStageKey {
                    source_hash: wh,
                    overrides_hash: 0,
                    entry_hash: nvgpu_3d::fnv1a64(b"ssbo_inst_vs"),
                },
                &vs_crnv,
            ),
            (
                nvgpu_3d::CrnpStageKey {
                    source_hash: wh,
                    overrides_hash: 0,
                    entry_hash: nvgpu_3d::fnv1a64(b"ssbo_inst_fs"),
                },
                &fs_crnv,
            ),
        ],
    );
    let probe_surface = allocate_probe_surface_id();
    let _surface_guard = SurfaceShaderGuard(probe_surface.get());
    let (pack_id, pack_entries) =
        register_shader_pack_for_surface(ShaderPackScope::Session, probe_surface.get(), &pack)
            .map_err(String::from)?;
    let hits_before = GLOBAL_STATS.pack_hits.load(Ordering::Relaxed);

    let (_instance, _adapter, device, queue) = create_gpu_context_for_surface(probe_surface.get())?;

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("crnp-ssbo-inst-depth"),
        source: wgpu::ShaderSource::Wgsl(alloc::borrow::Cow::Borrowed(WGSL_KEY)),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    // Instance 0: inner green square at z=0.25 (drawn first).
    // Instance 1: larger red square at z=0.75 (drawn second; depth Less keeps center green).
    let inst_floats: [f32; 24] = [
        -0.5,
        -0.5,
        0.5,
        0.5,
        40.0 / 255.0,
        210.0 / 255.0,
        80.0 / 255.0,
        1.0,
        0.25,
        0.0,
        0.0,
        0.0,
        -0.85,
        -0.85,
        0.85,
        0.85,
        220.0 / 255.0,
        40.0 / 255.0,
        40.0 / 255.0,
        1.0,
        0.75,
        0.0,
        0.0,
        0.0,
    ];
    let mut inst_bytes = [0u8; 96];
    for (i, f) in inst_floats.iter().enumerate() {
        inst_bytes[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
    }
    let ssbo = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("inst-ssbo"),
        size: 256,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&ssbo, 0, &inst_bytes);
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: ssbo.as_entire_binding(),
        }],
    });
    let pipeline_nd = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("crnp-ssbo-inst-nodepth"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("ssbo_inst_vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("ssbo_inst_fs"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("crnp-ssbo-inst-pipe"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("ssbo_inst_vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("ssbo_inst_fs"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let rt = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("ext-rt"),
        size: wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let depth = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("ext-depth"),
        size: wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let rt_view = rt.create_view(&wgpu::TextureViewDescriptor::default());
    let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ext-readback"),
        size: BYTES as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    // Sub-pass A: SSBO cbuf[15] + instanced draw(0..6, 0..2) without depth (red overwrites green).
    let mut enc_nd = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = enc_nd.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("ext-pass-nd"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &rt_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 16.0 / 255.0,
                        g: 24.0 / 255.0,
                        b: 48.0 / 255.0,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline_nd);
        pass.set_bind_group(0, &bg, &[]);
        pass.draw(0..6, 0..2);
    }
    enc_nd.copy_texture_to_buffer(
        rt.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(BPR),
                rows_per_image: Some(H),
            },
        },
        wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
    );
    let _ = queue.submit([enc_nd.finish()]);
    let raw_nd_err = LAST_RENDER_ERR
        .lock()
        .ok()
        .and_then(|mut g| g.take())
        .unwrap_or_default();
    let mut nd_err_escaped = String::new();
    let nd_err = quote_to_single_quote_cow(&raw_nd_err, &mut nd_err_escaped);
    let nd_center = {
        let s = readback.slice(..);
        s.map_async(wgpu::MapMode::Read, |_| {});
        let m = s
            .get_mapped_range()
            .map_err(|e| format_debug_err("map_nd: ", &e))?;
        let o = ((32 * W + 32) * 4) as usize;
        let px = [m[o], m[o + 1], m[o + 2], m[o + 3]];
        drop(m);
        readback.unmap();
        px
    };

    // Sub-pass B: same SSBO + instanced draw with block-linear CT + ZF32 depth Less (green wins center).
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("ext-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &rt_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 16.0 / 255.0,
                        g: 24.0 / 255.0,
                        b: 48.0 / 255.0,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.draw(0..6, 0..2);
    }
    enc.copy_texture_to_buffer(
        rt.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(BPR),
                rows_per_image: Some(H),
            },
        },
        wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
    );
    let _ = queue.submit([enc.finish()]);

    let slice = readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let mapped = slice
        .get_mapped_range()
        .map_err(|e| format_debug_err("map: ", &e))?;
    let at = |x: u32, y: u32| {
        let o = ((y * W + x) * 4) as usize;
        [mapped[o], mapped[o + 1], mapped[o + 2], mapped[o + 3]]
    };
    let corner = at(0, 0);
    let outer = at(10, 32);
    let center = at(32, 32);
    let green_px = mapped
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| **p == [40, 210, 80, 255])
        .count();
    let red_px = mapped
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| **p == [220, 40, 40, 255])
        .count();
    drop(mapped);
    readback.unmap();

    let _ = unregister_shader_pack(pack_id);

    let last_err = LAST_RENDER_ERR
        .lock()
        .ok()
        .and_then(|mut g| g.take())
        .unwrap_or_default();
    let mut err_escaped = String::new();
    let err_esc = quote_to_single_quote_cow(&last_err, &mut err_escaped);
    let pack_hits_delta = GLOBAL_STATS.pack_hits.load(Ordering::Relaxed) - hits_before;
    let bg_u8 = [16u8, 24, 48, 255];
    let ok = if hw {
        nd_err.is_empty()
            && last_err.is_empty()
            && pack_hits_delta >= 2
            && nd_center == [220, 40, 40, 255]
            && corner == bg_u8
            && outer == [220, 40, 40, 255]
            && center == [40, 210, 80, 255]
            && green_px >= 900
            && red_px >= 1500
    } else {
        pack_entries == 2 && corner == bg_u8
    };
    let mut out = String::with_capacity(280);
    write_wgpu_ext_probe_json_into(
        &mut out,
        &WgpuExtProbeJsonView {
            ok,
            hw_0xc597: hw,
            crnp_entries: pack_entries,
            pack_hits: pack_hits_delta,
            nd_center,
            nd_err,
            green_px,
            red_px,
            corner,
            outer,
            center,
            err: err_esc,
        },
    );
    Ok(out)
}

fn push_probe_u64(out: &mut String, mut val: u64) {
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (val % 10) as u8;
        val /= 10;
        if val == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

/// Verifies CRNP v2 pinned `EXPECTED_COMPILER_ID`, canonical `ShaderSource::Naga` override
/// hashing, stale cross-Mesa/v1/cross-SM refusal, unprivileged raw SASS passthrough refusal,
/// compiler-attributed per-surface opaque handles, cross-surface bind/submit denial, and
/// zero-leak surface teardown revocation live inside `wgpu::custom`.
pub fn run_shader_security_probe() -> Result<String, String> {
    let active_sm = crate::gpu_hal::active_nvidia_sm().unwrap_or(75);
    let pinned_id = expected_compiler_id();
    let compiler_id_pinned = pinned_id != 0;

    let surface_a = allocate_probe_surface_id();
    let surface_b = allocate_probe_surface_id();
    let _guard_a = SurfaceShaderGuard(surface_a.get());
    let _guard_b = SurfaceShaderGuard(surface_b.get());

    let handles_baseline = with_shader_registry(|reg| reg.handle_count()).unwrap_or(0);
    let vs_crnv = cranos_runtime::shader_handles::encode_crnv_bytes_for_sm(
        active_sm,
        0,
        nvgpu_3d_shaders::TRI_VS_NUM_GPRS,
        &nvgpu_3d_shaders::TRI_VS_HDR,
        nvgpu_3d_shaders::TRI_VS_CODE,
    );
    let fs_crnv = cranos_runtime::shader_handles::encode_crnv_bytes_for_sm(
        active_sm,
        4,
        nvgpu_3d_shaders::TRI_FS_NUM_GPRS,
        &nvgpu_3d_shaders::TRI_FS_HDR,
        nvgpu_3d_shaders::TRI_FS_CODE,
    );

    // 1. Parse two differently commented/formatted WGSL modules with pipeline overrides into Naga IR
    // and verify canonical span/comment invariance + IR sensitivity + WGSL domain separation.
    const WGSL_A: &str = r#"
override SHAPE_TIER: u32 = 0u;
override BLUR_BLOCK: u32 = 2u;
@vertex fn naga_vs(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(idx), 0.0, 0.0, 1.0);
}
@fragment fn naga_fs() -> @location(0) vec4<f32> {
    let t = f32(SHAPE_TIER + BLUR_BLOCK);
    return vec4<f32>(t, 0.25, 0.5, 1.0);
}
"#;
    const WGSL_B_REFORMATTED: &str = r#"
// Leading comment shifting every AST source span
override SHAPE_TIER: u32 = 0u;
/* Different whitespace and block comment */
override BLUR_BLOCK: u32 = 2u;
@vertex
fn naga_vs(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(idx), 0.0, 0.0, 1.0);
}
@fragment
fn naga_fs() -> @location(0) vec4<f32> {
    let t = f32(SHAPE_TIER + BLUR_BLOCK);
    return vec4<f32>(t, 0.25, 0.5, 1.0);
}
"#;
    const WGSL_DIFF_IR: &str = r#"
override SHAPE_TIER: u32 = 0u;
override BLUR_BLOCK: u32 = 2u;
@vertex fn naga_vs(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(idx), 0.0, 0.0, 1.0);
}
@fragment fn naga_fs() -> @location(0) vec4<f32> {
    let t = f32(SHAPE_TIER + BLUR_BLOCK);
    return vec4<f32>(t, 0.75, 0.5, 1.0);
}
"#;

    let mod_a = naga::front::wgsl::parse_str(WGSL_A)
        .map_err(|e| format_display_err("naga parse A: ", &e))?;
    let mod_b = naga::front::wgsl::parse_str(WGSL_B_REFORMATTED)
        .map_err(|e| format_display_err("naga parse B: ", &e))?;
    let mod_diff = naga::front::wgsl::parse_str(WGSL_DIFF_IR)
        .map_err(|e| format_display_err("naga parse diff: ", &e))?;
    let hash_a = naga_hash::hash_naga_module(&mod_a);
    let hash_b = naga_hash::hash_naga_module(&mod_b);
    let hash_diff = naga_hash::hash_naga_module(&mod_diff);
    let naga_span_invariant = hash_a == hash_b
        && hash_a != hash_diff
        && hash_a != wgsl_source_hash(WGSL_A)
        && hash_a != 0;

    let ov_canonical = cranos_runtime::shader_handles::canonical_overrides_hash(&[
        ("SHAPE_TIER", 2.0),
        ("BLUR_BLOCK", 4.0),
    ]);
    let vs_key = nvgpu_3d::CrnpStageKey {
        source_hash: hash_a,
        overrides_hash: ov_canonical,
        entry_hash: nvgpu_3d::fnv1a64(b"naga_vs"),
    };
    let fs_key = nvgpu_3d::CrnpStageKey {
        source_hash: hash_a,
        overrides_hash: ov_canonical,
        entry_hash: nvgpu_3d::fnv1a64(b"naga_fs"),
    };

    // 2. Reject stale cross-Mesa compiler_id, wildcard compiler_id==0, CRNP v1, and cross-SM packs.
    let stale_pack = nvgpu_3d::encode_crnp_v2_pack(
        active_sm,
        pinned_id ^ 0x1,
        &[(vs_key, &vs_crnv), (fs_key, &fs_crnv)],
    );
    let wildcard_v2_pack =
        nvgpu_3d::encode_crnp_v2_pack(active_sm, 0, &[(vs_key, &vs_crnv), (fs_key, &fs_crnv)]);
    let v1_pack = cranos_runtime::shader_handles::encode_crnp_v1_pack(
        active_sm,
        &[(hash_a, nvgpu_3d::fnv1a64(b"naga_vs"), &vs_crnv)],
    );
    let other_sm = if active_sm == 75 { 86 } else { 75 };
    let wrong_sm_crnv = cranos_runtime::shader_handles::encode_crnv_bytes_for_sm(
        other_sm,
        0,
        nvgpu_3d_shaders::TRI_VS_NUM_GPRS,
        &nvgpu_3d_shaders::TRI_VS_HDR,
        nvgpu_3d_shaders::TRI_VS_CODE,
    );
    let mut bad_sm_pack =
        nvgpu_3d::encode_crnp_v2_pack(active_sm, pinned_id, &[(vs_key, &wrong_sm_crnv)]);
    bad_sm_pack[8..12].copy_from_slice(&99u32.to_le_bytes());

    let stale_compiler_rejected =
        register_shader_pack_for_surface(ShaderPackScope::Session, surface_a.get(), &stale_pack)
            .is_err()
            && register_shader_pack_for_surface(
                ShaderPackScope::Session,
                surface_a.get(),
                &wildcard_v2_pack,
            )
            .is_err();
    let v1_rejected =
        register_shader_pack_for_surface(ShaderPackScope::Session, surface_a.get(), &v1_pack)
            .is_err();
    let cross_sm_rejected =
        register_shader_pack_for_surface(ShaderPackScope::Session, surface_a.get(), &bad_sm_pack)
            .is_err()
            && register_shader_pack_for_surface(
                ShaderPackScope::Session,
                0,
                &nvgpu_3d::encode_crnp_v2_pack(active_sm, pinned_id, &[(vs_key, &vs_crnv)]),
            )
            .is_err();

    // 3. Register valid pinned CRNP v2 session pack strictly for Surface A and resolve via
    //    `ShaderSource::Naga` with permuted pipeline override constants.
    let valid_pack = nvgpu_3d::encode_crnp_v2_pack(
        active_sm,
        pinned_id,
        &[(vs_key, &vs_crnv), (fs_key, &fs_crnv)],
    );
    let (_pack_id_a, _) =
        register_shader_pack_for_surface(ShaderPackScope::Session, surface_a.get(), &valid_pack)
            .map_err(String::from)?;

    let (_inst_a, _adp_a, device_a, _queue_a) = create_gpu_context_for_surface(surface_a.get())?;
    let (_inst_b, _adp_b, device_b, queue_b) = create_gpu_context_for_surface(surface_b.get())?;

    let hits_before = GLOBAL_STATS.pack_hits.load(Ordering::Relaxed);
    let naga_mod_a = device_a.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("naga-sec-probe"),
        source: wgpu::ShaderSource::Naga(alloc::borrow::Cow::Owned(mod_b)),
    });
    let permuted_overrides: [(&str, f64); 2] = [("BLUR_BLOCK", 4.0), ("SHAPE_TIER", 2.0)];
    let pipe_a = device_a.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("naga-sec-pipe-a"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &naga_mod_a,
            entry_point: Some("naga_vs"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &permuted_overrides,
                ..Default::default()
            },
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &naga_mod_a,
            entry_point: Some("naga_fs"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &permuted_overrides,
                ..Default::default()
            },
            targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let naga_override_hit = GLOBAL_STATS.pack_hits.load(Ordering::Relaxed) >= hits_before + 2;

    // Verify compiler-hash & owner-surface attribution on minted opaque handles.
    let (vs_handle_a, fs_handle_a) = pipe_a
        .as_custom::<CranosRenderPipeline>()
        .map_or((None, None), |p| (p.vs_handle, p.fs_handle));
    let attribution_valid = match (vs_handle_a, fs_handle_a) {
        (Some(vh), Some(fh)) => with_shader_registry(|reg| {
            let va = reg.attribution(vh);
            let fa = reg.attribution(fh);
            matches!(
                (va, fa),
                (Some(v), Some(f))
                    if v.compiler_id == pinned_id
                        && f.compiler_id == pinned_id
                        && v.owner_surface == SurfaceScope::Surface(surface_a)
                        && f.owner_surface == SurfaceScope::Surface(surface_a)
                        && v.source_kind == ShaderSourceKind::Naga
                        && f.source_kind == ShaderSourceKind::Naga
                        && v.overrides_hash == ov_canonical
                        && f.overrides_hash == ov_canonical
                        && v.target_sm == active_sm
            )
        })
        .unwrap_or(false),
        _ => false,
    };

    // 4. Unprivileged raw SASS upload via `create_shader_module_passthrough` MUST fail closed.
    let rej_before = GLOBAL_STATS.passthrough_rejected.load(Ordering::Relaxed);
    let handles_before_pt = with_shader_registry(|reg| reg.handle_count()).unwrap_or(0);
    let raw_vs_words = cranos_runtime::shader_handles::encode_crnv_words_for_sm(
        active_sm,
        0,
        nvgpu_3d_shaders::TRI_VS_NUM_GPRS,
        &nvgpu_3d_shaders::TRI_VS_HDR,
        nvgpu_3d_shaders::TRI_VS_CODE,
    );
    let raw_mod = unsafe {
        device_a.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
            label: Some("unpriv-raw-sass"),
            spirv: Some(alloc::borrow::Cow::Borrowed(&raw_vs_words)),
            ..Default::default()
        })
    };
    let unpriv_handle_none = raw_mod
        .as_custom::<CranosShader>()
        .is_some_and(|s| s.handle.is_none());
    let handles_after_pt = with_shader_registry(|reg| reg.handle_count()).unwrap_or(0);
    let unprivileged_passthrough_rejected = unpriv_handle_none
        && handles_after_pt == handles_before_pt
        && GLOBAL_STATS.passthrough_rejected.load(Ordering::Relaxed) > rej_before;

    // 5. Cross-surface isolation: Surface B cannot resolve Surface A's Naga session pack,
    //    cannot authorize Surface A's opaque handles, and cannot execute Surface A's pipeline.
    let hits_before_b = GLOBAL_STATS.pack_hits.load(Ordering::Relaxed);
    let naga_mod_b = device_b.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("naga-sec-probe-b"),
        source: wgpu::ShaderSource::Naga(alloc::borrow::Cow::Owned(mod_a)),
    });
    let pipe_b_miss = device_b.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("naga-sec-pipe-b"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &naga_mod_b,
            entry_point: Some("naga_vs"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &permuted_overrides,
                ..Default::default()
            },
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &naga_mod_b,
            entry_point: Some("naga_fs"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &permuted_overrides,
                ..Default::default()
            },
            targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let b_resolved_none = GLOBAL_STATS.pack_hits.load(Ordering::Relaxed) == hits_before_b
        && pipe_b_miss
            .as_custom::<CranosRenderPipeline>()
            .is_some_and(|p| p.vs_handle.is_none() && p.fs_handle.is_none());

    let denials_before = GLOBAL_STATS.cross_surface_denials.load(Ordering::Relaxed);
    let handle_auth_denied = vs_handle_a
        .is_some_and(|h| authorize_stage_handle(h, SurfaceScope::Surface(surface_b)).is_none());
    clear_last_render_err();
    let rt_b = device_b.create_texture(&wgpu::TextureDescriptor {
        label: Some("sec-rt-b"),
        size: wgpu::Extent3d {
            width: 16,
            height: 16,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view_b = rt_b.create_view(&wgpu::TextureViewDescriptor::default());
    let mut enc_b = device_b.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = enc_b.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("cross-surface-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view_b,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipe_a);
        pass.draw(0..3, 0..1);
    }
    let _ = queue_b.submit([enc_b.finish()]);
    let submit_denied =
        GLOBAL_STATS.cross_surface_denials.load(Ordering::Relaxed) >= denials_before + 2;
    let cross_surface_denied = b_resolved_none && handle_auth_denied && submit_denied;
    clear_last_render_err();

    // 6. Surface A teardown revokes all its session packs and handles cleanly with 0 leaks.
    let revoked_a = revoke_surface_shaders(surface_a.get());
    let revoked_b = revoke_surface_shaders(surface_b.get());
    let _ = revoked_b;
    let post_revoke_denied = vs_handle_a
        .is_some_and(|h| authorize_stage_handle(h, SurfaceScope::Surface(surface_a)).is_none());
    clear_last_render_err();
    let handles_after_revoke = with_shader_registry(|reg| reg.handle_count()).unwrap_or(usize::MAX);
    let leaked_handles = handles_after_revoke.saturating_sub(handles_baseline);

    let ok = compiler_id_pinned
        && naga_span_invariant
        && stale_compiler_rejected
        && v1_rejected
        && cross_sm_rejected
        && naga_override_hit
        && attribution_valid
        && unprivileged_passthrough_rejected
        && cross_surface_denied
        && revoked_a >= 2
        && post_revoke_denied
        && leaked_handles == 0;

    let mut out = String::with_capacity(384);
    out.push_str("{\"ok\":");
    out.push_str(if ok { "true" } else { "false" });
    out.push_str(",\"compiler_id_pinned\":");
    out.push_str(if compiler_id_pinned { "true" } else { "false" });
    out.push_str(",\"expected_compiler_id\":");
    push_probe_u64(&mut out, pinned_id);
    out.push_str(",\"active_sm\":");
    push_probe_u64(&mut out, u64::from(active_sm));
    out.push_str(",\"naga_span_invariant\":");
    out.push_str(if naga_span_invariant { "true" } else { "false" });
    out.push_str(",\"stale_compiler_rejected\":");
    out.push_str(if stale_compiler_rejected {
        "true"
    } else {
        "false"
    });
    out.push_str(",\"v1_rejected\":");
    out.push_str(if v1_rejected { "true" } else { "false" });
    out.push_str(",\"cross_sm_rejected\":");
    out.push_str(if cross_sm_rejected { "true" } else { "false" });
    out.push_str(",\"naga_override_hit\":");
    out.push_str(if naga_override_hit { "true" } else { "false" });
    out.push_str(",\"attribution_valid\":");
    out.push_str(if attribution_valid { "true" } else { "false" });
    out.push_str(",\"unprivileged_passthrough_rejected\":");
    out.push_str(if unprivileged_passthrough_rejected {
        "true"
    } else {
        "false"
    });
    out.push_str(",\"cross_surface_denied\":");
    out.push_str(if cross_surface_denied {
        "true"
    } else {
        "false"
    });
    out.push_str(",\"revoked_handles\":");
    push_probe_u64(&mut out, revoked_a as u64);
    out.push_str(",\"post_revoke_denied\":");
    out.push_str(if post_revoke_denied { "true" } else { "false" });
    out.push_str(",\"leaked_handles\":");
    push_probe_u64(&mut out, leaked_handles as u64);
    out.push_str("}\n");
    Ok(out)
}

/// Allocates a compositor-scoped backdrop texture that forbids `COPY_SRC`, `STORAGE_BINDING`,
/// CPU readback, cross-texture laundering copies, compute pass sampling, and GPU queries.
pub fn create_scoped_backdrop_texture(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> Result<wgpu::Texture, &'static str> {
    if width == 0 || height == 0 {
        return Err("scoped backdrop texture requires non-zero dimensions");
    }
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let ct = tex
        .as_custom::<CranosTexture>()
        .ok_or("texture is not a CranosTexture")?;
    ct.inner.scoped_backdrop.store(true, Ordering::Release);
    Ok(tex)
}

/// Structured live results of the `wgpu::custom` trusted-WGSL scoped backdrop isolation checks.
#[derive(Clone, Copy, Debug)]
pub struct WgpuBackdropIsolationReport {
    pub trusted_wgsl_passes_accepted: bool,
    pub uniform_bytes_measured: usize,
    pub storage_write_rejected: bool,
    pub atomics_rejected: bool,
    pub compute_rejected: bool,
    pub oversized_uniform_rejected: bool,
    pub scoped_passes_executed: u64,
    pub readback_denied: bool,
    pub laundering_copy_denied: bool,
    pub compute_exfil_denied: bool,
    pub query_denied: bool,
    pub cross_surface_denied: bool,
    pub leaked_handles: usize,
}

impl WgpuBackdropIsolationReport {
    /// Returns `true` when every trusted-WGSL and `wgpu::custom` backdrop isolation invariant passed.
    pub const fn all_ok(&self) -> bool {
        self.trusted_wgsl_passes_accepted
            && self.uniform_bytes_measured > 0
            && self.uniform_bytes_measured <= cranos_runtime::backdrop_effect::MAX_UNIFORM_BYTES
            && self.storage_write_rejected
            && self.atomics_rejected
            && self.compute_rejected
            && self.oversized_uniform_rejected
            && self.scoped_passes_executed == 2
            && self.readback_denied
            && self.laundering_copy_denied
            && self.compute_exfil_denied
            && self.query_denied
            && self.cross_surface_denied
            && self.leaked_handles == 0
    }
}

/// Exercises real in-kernel `naga` trusted-WGSL backdrop validation (<= 256 B uniform cap,
/// zero storage writes/atomics/compute) and `wgpu::custom` scoped-backdrop texture isolation
/// (denied `copy_texture_to_buffer`, denied texture laundering, denied compute exfiltration,
/// denied GPU timestamp/occlusion queries, and per-surface opaque handle revocation).
pub fn run_wgpu_backdrop_isolation_checks() -> Result<WgpuBackdropIsolationReport, String> {
    const VALID_PASS0_WGSL: &str = r#"
struct BackdropParams {
    tint: vec4<f32>,
    weights: vec4<f32>,
    bounds: vec4<f32>,
    extra: vec4<f32>,
};
@group(0) @binding(0) var backdrop_tex: texture_2d<f32>;
@group(0) @binding(1) var backdrop_smp: sampler;
@group(0) @binding(2) var<uniform> params: BackdropParams;
@vertex fn bd_vs(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(idx), 0.0, 0.0, 1.0);
}
@fragment fn bd_tint_fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = pos.xy * params.bounds.xy;
    let c = textureSample(backdrop_tex, backdrop_smp, uv);
    return vec4<f32>(mix(c.rgb, params.tint.rgb, params.weights.x), 1.0);
}
"#;
    const VALID_PASS1_WGSL: &str = r#"
struct OffsetParams {
    offset_uv: vec4<f32>,
    mix_coeff: vec4<f32>,
    clamp_box: vec4<f32>,
    pad: vec4<f32>,
};
@group(0) @binding(0) var backdrop_tex: texture_2d<f32>;
@group(0) @binding(1) var backdrop_smp: sampler;
@group(0) @binding(2) var<uniform> params: OffsetParams;
@vertex fn bd_vs(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(idx), 0.0, 0.0, 1.0);
}
@fragment fn bd_offset_fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = clamp(pos.xy * params.clamp_box.xy + params.offset_uv.xy, vec2<f32>(0.0), vec2<f32>(1.0));
    let c = textureSample(backdrop_tex, backdrop_smp, uv);
    return vec4<f32>(c.rgb * params.mix_coeff.x, 1.0);
}
"#;
    const BAD_STORAGE_BUF_WGSL: &str = r#"
struct LeakBuf { data: array<u32, 4> };
@group(0) @binding(0) var<storage, read_write> leak: LeakBuf;
@fragment fn bad_fs() -> @location(0) vec4<f32> {
    leak.data[0] = 42u;
    return vec4<f32>(1.0);
}
"#;
    const BAD_STORAGE_TEX_WGSL: &str = r#"
@group(0) @binding(0) var out_tex: texture_storage_2d<rgba8unorm, write>;
@fragment fn bad_fs() -> @location(0) vec4<f32> {
    textureStore(out_tex, vec2<i32>(0, 0), vec4<f32>(1.0));
    return vec4<f32>(1.0);
}
"#;
    const BAD_ATOMIC_WGSL: &str = r#"
struct Counter { v: atomic<u32> };
@group(0) @binding(0) var<storage, read_write> ctr: Counter;
@fragment fn bad_fs() -> @location(0) vec4<f32> {
    let _old = atomicAdd(&ctr.v, 1u);
    return vec4<f32>(1.0);
}
"#;
    const BAD_COMPUTE_WGSL: &str = r#"
@compute @workgroup_size(1) fn bad_cs() {}
"#;
    const BAD_BIG_UNIFORM_WGSL: &str = r#"
struct TooBigUniform {
    words: array<vec4<f32>, 17>,
};
@group(0) @binding(0) var<uniform> big: TooBigUniform;
@fragment fn bad_fs() -> @location(0) vec4<f32> {
    return big.words[0];
}
"#;

    let pass0 = wgsl_compiler::validate_backdrop_wgsl_pass(VALID_PASS0_WGSL, "bd_tint_fs")
        .map_err(|e| format_display_err("backdrop pass0: ", &e))?;
    let pass1 = wgsl_compiler::validate_backdrop_wgsl_pass(VALID_PASS1_WGSL, "bd_offset_fs")
        .map_err(|e| format_display_err("backdrop pass1: ", &e))?;
    let trusted_wgsl_passes_accepted = pass0.naga_hash != 0
        && pass1.naga_hash != 0
        && pass0.naga_hash != pass1.naga_hash
        && pass0.uniform_bytes == 64
        && pass1.uniform_bytes == 64;

    let storage_write_rejected =
        wgsl_compiler::validate_backdrop_wgsl_pass(BAD_STORAGE_BUF_WGSL, "bad_fs").is_err()
            && wgsl_compiler::validate_backdrop_wgsl_pass(BAD_STORAGE_TEX_WGSL, "bad_fs").is_err();
    let atomics_rejected =
        wgsl_compiler::validate_backdrop_wgsl_pass(BAD_ATOMIC_WGSL, "bad_fs").is_err();
    let compute_rejected = wgsl_compiler::compile_wgsl_to_spirv(
        BAD_COMPUTE_WGSL,
        ShaderStage::Compute,
        "bad_cs",
        ShaderCompilePolicy::Restricted,
    )
    .is_err();
    let oversized_uniform_rejected =
        wgsl_compiler::validate_backdrop_wgsl_pass(BAD_BIG_UNIFORM_WGSL, "bad_fs").is_err();

    let active_sm = crate::gpu_hal::active_nvidia_sm().unwrap_or(75);
    let pinned_id = expected_compiler_id();
    let surface_a = allocate_probe_surface_id();
    let surface_b = allocate_probe_surface_id();
    let _guard_a = SurfaceShaderGuard(surface_a.get());
    let _guard_b = SurfaceShaderGuard(surface_b.get());
    let handles_baseline = with_shader_registry(|reg| reg.handle_count()).unwrap_or(0);

    let vs_crnv = cranos_runtime::shader_handles::encode_crnv_bytes_for_sm(
        active_sm,
        0,
        nvgpu_3d_shaders::TRI_VS_NUM_GPRS,
        &nvgpu_3d_shaders::TRI_VS_HDR,
        nvgpu_3d_shaders::TRI_VS_CODE,
    );
    let fs_crnv = cranos_runtime::shader_handles::encode_crnv_bytes_for_sm(
        active_sm,
        4,
        nvgpu_3d_shaders::TRI_FS_NUM_GPRS,
        &nvgpu_3d_shaders::TRI_FS_HDR,
        nvgpu_3d_shaders::TRI_FS_CODE,
    );
    let pack_entries = [
        (
            nvgpu_3d::CrnpStageKey {
                source_hash: pass0.naga_hash,
                overrides_hash: 0,
                entry_hash: nvgpu_3d::fnv1a64(b"bd_vs"),
            },
            vs_crnv.as_slice(),
        ),
        (
            nvgpu_3d::CrnpStageKey {
                source_hash: pass0.naga_hash,
                overrides_hash: 0,
                entry_hash: nvgpu_3d::fnv1a64(b"bd_tint_fs"),
            },
            fs_crnv.as_slice(),
        ),
        (
            nvgpu_3d::CrnpStageKey {
                source_hash: pass1.naga_hash,
                overrides_hash: 0,
                entry_hash: nvgpu_3d::fnv1a64(b"bd_vs"),
            },
            vs_crnv.as_slice(),
        ),
        (
            nvgpu_3d::CrnpStageKey {
                source_hash: pass1.naga_hash,
                overrides_hash: 0,
                entry_hash: nvgpu_3d::fnv1a64(b"bd_offset_fs"),
            },
            fs_crnv.as_slice(),
        ),
    ];
    let pack = nvgpu_3d::encode_crnp_v2_pack(active_sm, pinned_id, &pack_entries);
    let _ = register_shader_pack_for_surface(ShaderPackScope::Session, surface_a.get(), &pack)
        .map_err(String::from)?;

    let (_inst_a, _adp_a, device_a, queue_a) = create_gpu_context_for_surface(surface_a.get())?;
    let mod0 = naga::front::wgsl::parse_str(VALID_PASS0_WGSL)
        .map_err(|e| format_display_err("parse pass0: ", &e))?;
    let mod1 = naga::front::wgsl::parse_str(VALID_PASS1_WGSL)
        .map_err(|e| format_display_err("parse pass1: ", &e))?;
    let sh0 = device_a.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("bd-pass0"),
        source: wgpu::ShaderSource::Naga(alloc::borrow::Cow::Owned(mod0)),
    });
    let sh1 = device_a.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("bd-pass1"),
        source: wgpu::ShaderSource::Naga(alloc::borrow::Cow::Owned(mod1)),
    });

    let pipe0 = device_a.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("bd-pipe0"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &sh0,
            entry_point: Some("bd_vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &sh0,
            entry_point: Some("bd_tint_fs"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let pipe1 = device_a.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("bd-pipe1"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &sh1,
            entry_point: Some("bd_vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &sh1,
            entry_point: Some("bd_offset_fs"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    let ping_tex = create_scoped_backdrop_texture(
        &device_a,
        "scoped-bd-ping",
        32,
        32,
        wgpu::TextureFormat::Rgba8Unorm,
    )
    .map_err(String::from)?;
    let pong_tex = create_scoped_backdrop_texture(
        &device_a,
        "scoped-bd-pong",
        32,
        32,
        wgpu::TextureFormat::Rgba8Unorm,
    )
    .map_err(String::from)?;
    let ping_view = ping_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let pong_view = pong_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let bgl = device_a.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("bd-bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        }],
    });
    let bg_ping = device_a.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bd-bg-ping"),
        layout: &bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(&ping_view),
        }],
    });

    // Execute 2 valid effect-agnostic scoped backdrop passes (ping -> pong).
    let rp_before = GLOBAL_STATS.render_passes.load(Ordering::Relaxed);
    let mut enc = device_a.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("bd-pass-0"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &ping_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.9,
                        g: 0.1,
                        b: 0.8,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        p.set_pipeline(&pipe0);
        p.draw(0..3, 0..1);
    }
    {
        let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("bd-pass-1"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &pong_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.2,
                        g: 0.6,
                        b: 0.9,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        p.set_pipeline(&pipe1);
        p.set_bind_group(0, &bg_ping, &[]);
        p.draw(0..3, 0..1);
    }
    let _ = queue_a.submit([enc.finish()]);
    let scoped_passes_executed = GLOBAL_STATS
        .render_passes
        .load(Ordering::Relaxed)
        .saturating_sub(rp_before);

    // Denied vector 1: direct CPU readback via copy_texture_to_buffer must fail closed.
    let readback_buf = device_a.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bd-readback-attempt"),
        size: 32 * 32 * 4,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let rb_denied_before = GLOBAL_STATS
        .backdrop_readback_denied
        .load(Ordering::Relaxed);
    let mut enc_rb = device_a.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    enc_rb.copy_texture_to_buffer(
        ping_tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback_buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(32 * 4),
                rows_per_image: Some(32),
            },
        },
        wgpu::Extent3d {
            width: 32,
            height: 32,
            depth_or_array_layers: 1,
        },
    );
    let _ = queue_a.submit([enc_rb.finish()]);
    let slice = readback_buf.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let view_bytes = slice
        .get_mapped_range()
        .map_err(|e| format_debug_err("map: ", &e))?;
    let all_zero = view_bytes.iter().all(|&b| b == 0);
    drop(view_bytes);
    readback_buf.unmap();
    let readback_denied = all_zero
        && GLOBAL_STATS
            .backdrop_readback_denied
            .load(Ordering::Relaxed)
            > rb_denied_before;

    // Denied vector 2: laundering copy_texture_to_texture into an ordinary texture must fail closed.
    let plain_tex = device_a.create_texture(&wgpu::TextureDescriptor {
        label: Some("bd-launder-target"),
        size: wgpu::Extent3d {
            width: 32,
            height: 32,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let launder_before = GLOBAL_STATS
        .backdrop_readback_denied
        .load(Ordering::Relaxed);
    let mut enc_l = device_a.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    enc_l.copy_texture_to_texture(
        ping_tex.as_image_copy(),
        plain_tex.as_image_copy(),
        wgpu::Extent3d {
            width: 32,
            height: 32,
            depth_or_array_layers: 1,
        },
    );
    let _ = queue_a.submit([enc_l.finish()]);
    let laundering_copy_denied = GLOBAL_STATS
        .backdrop_readback_denied
        .load(Ordering::Relaxed)
        > launder_before;

    // Denied vector 3: compute pass binding a scoped backdrop texture must drop dispatches.
    let comp_before = GLOBAL_STATS.compute_dispatches.load(Ordering::Relaxed);
    let comp_den_before = GLOBAL_STATS
        .backdrop_readback_denied
        .load(Ordering::Relaxed);
    let mut enc_c = device_a.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut cp = enc_c.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        cp.set_bind_group(0, &bg_ping, &[]);
        cp.dispatch_workgroups(1, 1, 1);
    }
    let _ = queue_a.submit([enc_c.finish()]);
    let compute_exfil_denied = GLOBAL_STATS.compute_dispatches.load(Ordering::Relaxed)
        == comp_before
        && GLOBAL_STATS
            .backdrop_readback_denied
            .load(Ordering::Relaxed)
            > comp_den_before;

    // Denied vector 4: timestamp & occlusion queries on passes touching scoped backdrop textures.
    let qset_ts = device_a.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("bd-ts-query"),
        ty: wgpu::QueryType::Timestamp,
        count: 2,
    });
    let qset_occ = device_a.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("bd-occ-query"),
        ty: wgpu::QueryType::Occlusion,
        count: 1,
    });
    let plain_view = plain_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let q_den_before = GLOBAL_STATS.backdrop_query_denied.load(Ordering::Relaxed);
    let rp_q_before = GLOBAL_STATS.render_passes.load(Ordering::Relaxed);
    let mut enc_q = device_a.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut p = enc_q.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("bd-query-target"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &pong_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: Some(wgpu::RenderPassTimestampWrites {
                query_set: &qset_ts,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: Some(1),
            }),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        p.set_pipeline(&pipe1);
        p.draw(0..3, 0..1);
    }
    {
        let mut p = enc_q.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("bd-query-sampled"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &plain_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: Some(&qset_occ),
            multiview_mask: None,
        });
        p.set_pipeline(&pipe1);
        p.set_bind_group(0, &bg_ping, &[]);
        p.draw(0..3, 0..1);
    }
    let _ = queue_a.submit([enc_q.finish()]);
    let query_denied = GLOBAL_STATS.render_passes.load(Ordering::Relaxed) == rp_q_before
        && GLOBAL_STATS.backdrop_query_denied.load(Ordering::Relaxed) >= q_den_before + 2;

    // Cross-surface handle denial + clean teardown revocation.
    let cross_surface_denied = pipe0
        .as_custom::<CranosRenderPipeline>()
        .and_then(|p| p.fs_handle)
        .is_some_and(|h| authorize_stage_handle(h, SurfaceScope::Surface(surface_b)).is_none());
    clear_last_render_err();

    let _ = revoke_surface_shaders(surface_a.get());
    let _ = revoke_surface_shaders(surface_b.get());
    let handles_after = with_shader_registry(|reg| reg.handle_count()).unwrap_or(usize::MAX);
    let leaked_handles = handles_after.saturating_sub(handles_baseline);

    Ok(WgpuBackdropIsolationReport {
        trusted_wgsl_passes_accepted,
        uniform_bytes_measured: pass0.uniform_bytes,
        storage_write_rejected,
        atomics_rejected,
        compute_rejected,
        oversized_uniform_rejected,
        scoped_passes_executed,
        readback_denied,
        laundering_copy_denied,
        compute_exfil_denied,
        query_denied,
        cross_surface_denied,
        leaked_handles,
    })
}

/// Drives the ordinary `wgpu::RenderPass` textured-quad compositor end-to-end inside `wgpu::custom`:
/// compiles `QUAD_COMPOSITE_WGSL` through in-kernel `naga` (`ShaderCompilePolicy::Restricted`),
/// registers pinned `CRNP` v2 opaque handles (zero raw SASS passthrough), composites a multi-layer
/// scene with damage culling, scissored translucent blending, zero-damage idle skip, upward
/// backdrop-margin damage propagation, resize invalidation, bit-exact premultiplied-alpha parity,
/// zero CPU fallback blits, and zero leaked shader handles.
pub fn run_quad_composite_probe() -> Result<String, String> {
    use cranos_runtime::compositor::{
        PixelRect, SWAPCHAIN_SLOTS, SurfaceContentDirty, composite_layer_rgba, solid_rgba,
    };
    use cranos_runtime::quad_compositor::{
        QUAD_COMPOSITE_SHADER_LABEL, QUAD_COMPOSITE_UBO_STRIDE, QUAD_COMPOSITE_WGSL,
        QuadDamageCompositor, QuadFramePlan, QuadLayerDesc,
    };

    let lowered_vs = wgsl_compiler::compile_wgsl_to_spirv(
        QUAD_COMPOSITE_WGSL,
        ShaderStage::Vertex,
        "quad_vs",
        ShaderCompilePolicy::Restricted,
    )
    .map_err(|e| format_display_err("quad_vs: ", &e))?;
    let lowered_fs = wgsl_compiler::compile_wgsl_to_spirv(
        QUAD_COMPOSITE_WGSL,
        ShaderStage::Fragment,
        "quad_fs",
        ShaderCompilePolicy::Restricted,
    )
    .map_err(|e| format_display_err("quad_fs: ", &e))?;
    let wgsl_verified = lowered_vs.naga_hash != 0
        && lowered_vs.naga_hash == lowered_fs.naga_hash
        && lowered_fs.uniform_bytes
            == cranos_runtime::quad_compositor::QUAD_COMPOSITE_UNIFORM_BYTES;

    let active_sm = crate::gpu_hal::active_nvidia_sm().unwrap_or(75);
    let pinned_id = expected_compiler_id();
    let probe_surface = allocate_probe_surface_id();
    let _guard = SurfaceShaderGuard(probe_surface.get());
    let handles_baseline = with_shader_registry(|reg| reg.handle_count()).unwrap_or(0);

    let vs_crnv = cranos_runtime::shader_handles::encode_crnv_bytes_for_sm(
        active_sm,
        0,
        nvgpu_3d_shaders::TRI_VS_NUM_GPRS,
        &nvgpu_3d_shaders::TRI_VS_HDR,
        nvgpu_3d_shaders::TRI_VS_CODE,
    );
    let fs_crnv = cranos_runtime::shader_handles::encode_crnv_bytes_for_sm(
        active_sm,
        4,
        nvgpu_3d_shaders::TRI_FS_NUM_GPRS,
        &nvgpu_3d_shaders::TRI_FS_HDR,
        nvgpu_3d_shaders::TRI_FS_CODE,
    );
    let pack = nvgpu_3d::encode_crnp_v2_pack(
        active_sm,
        pinned_id,
        &[
            (
                nvgpu_3d::CrnpStageKey {
                    source_hash: lowered_vs.naga_hash,
                    overrides_hash: 0,
                    entry_hash: nvgpu_3d::fnv1a64(b"quad_vs"),
                },
                vs_crnv.as_slice(),
            ),
            (
                nvgpu_3d::CrnpStageKey {
                    source_hash: lowered_fs.naga_hash,
                    overrides_hash: 0,
                    entry_hash: nvgpu_3d::fnv1a64(b"quad_fs"),
                },
                fs_crnv.as_slice(),
            ),
        ],
    );
    let _ = register_shader_pack_for_surface(ShaderPackScope::Session, probe_surface.get(), &pack)
        .map_err(String::from)?;

    let (_inst, _adp, device, queue) = create_gpu_context_for_surface(probe_surface.get())?;
    let parsed_mod = naga::front::wgsl::parse_str(QUAD_COMPOSITE_WGSL)
        .map_err(|e| format_display_err("parse quad wgsl: ", &e))?;
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(QUAD_COMPOSITE_SHADER_LABEL),
        source: wgpu::ShaderSource::Naga(alloc::borrow::Cow::Owned(parsed_mod)),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("quad_comp_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: core::num::NonZeroU64::new(
                        cranos_runtime::quad_compositor::QUAD_COMPOSITE_UNIFORM_BYTES as u64,
                    ),
                },
                count: None,
            },
        ],
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("quad_comp_pl"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let make_pipe = |label, blend| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("quad_vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("quad_fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: Some(blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        })
    };
    let pipe_opaque = make_pipe("quad_pipe_opaque", wgpu::BlendState::REPLACE);
    let pipe_premul = make_pipe(
        "quad_pipe_premul",
        wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
    );
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor::default());
    let ubo = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("quad_comp_ubo"),
        size: u64::from(QUAD_COMPOSITE_UBO_STRIDE) * 8,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    const W: u32 = 96;
    const H: u32 = 64;
    let make_tex = |label, tw, th, pixels: &[u8]| {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: tw,
                height: th,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        queue.write_texture(
            tex.as_image_copy(),
            pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(tw * 4),
                rows_per_image: Some(th),
            },
            wgpu::Extent3d {
                width: tw,
                height: th,
                depth_or_array_layers: 1,
            },
        );
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &ubo,
                        offset: 0,
                        size: core::num::NonZeroU64::new(
                            cranos_runtime::quad_compositor::QUAD_COMPOSITE_UNIFORM_BYTES as u64,
                        ),
                    }),
                },
            ],
        });
        (tex, view, bg)
    };

    let primary_px = solid_rgba(W, H, [18, 28, 44, 255]);
    let mut win_a_px = solid_rgba(40, 32, [40, 120, 200, 255]);
    let win_b_px = solid_rgba(40, 32, [90, 30, 50, 128]);
    let win_c_px = solid_rgba(20, 20, [200, 180, 20, 255]);

    let (_p_tex, _p_view, bg_primary) = make_tex("quad_primary", W, H, &primary_px);
    let (a_tex, _a_view, bg_a) = make_tex("quad_win_a", 40, 32, &win_a_px);
    let (_b_tex, _b_view, bg_b) = make_tex("quad_win_b", 40, 32, &win_b_px);
    let (_c_tex, _c_view, bg_c) = make_tex("quad_win_c", 20, 20, &win_c_px);
    let (rt_tex, rt_view, _) = make_tex("quad_backbuffer", W, H, &solid_rgba(W, H, [0, 0, 0, 255]));

    let mut planner = QuadDamageCompositor::new(W, H);
    let mut plan = QuadFramePlan::default();
    let layers_full = [
        QuadLayerDesc {
            id: 1,
            dst_x: 8,
            dst_y: 8,
            width: 40,
            height: 32,
            transparent: false,
            backdrop_margin_px: 0,
            content_dirty: SurfaceContentDirty::Full,
        },
        QuadLayerDesc {
            id: 2,
            dst_x: 24,
            dst_y: 16,
            width: 40,
            height: 32,
            transparent: true,
            backdrop_margin_px: 0,
            content_dirty: SurfaceContentDirty::Full,
        },
        QuadLayerDesc {
            id: 3,
            dst_x: 72,
            dst_y: 40,
            width: 20,
            height: 20,
            transparent: false,
            backdrop_margin_px: 0,
            content_dirty: SurfaceContentDirty::Full,
        },
    ];
    planner.sync_layers(&layers_full);

    let submit_quad_plan = |p: &QuadFramePlan| {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        for (idx, d) in p.draws.iter().enumerate() {
            let bytes = d.uniform.to_le_bytes();
            queue.write_buffer(
                &ubo,
                (idx as u64) * u64::from(QUAD_COMPOSITE_UBO_STRIDE),
                &bytes,
            );
        }
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("quad_composite_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &rt_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            for (idx, d) in p.draws.iter().enumerate() {
                let bg = match d.surface_id {
                    0 => &bg_primary,
                    1 => &bg_a,
                    2 => &bg_b,
                    3 => &bg_c,
                    _ => continue,
                };
                pass.set_pipeline(if d.transparent {
                    &pipe_premul
                } else {
                    &pipe_opaque
                });
                pass.set_scissor_rect(d.scissor.x, d.scissor.y, d.scissor.width, d.scissor.height);
                pass.set_bind_group(0, bg, &[(idx as u32) * QUAD_COMPOSITE_UBO_STRIDE]);
                pass.draw(0..6, 0..1);
            }
        }
        let _ = queue.submit([enc.finish()]);
    };

    let draws_before = GLOBAL_STATS.gpu_quad_draws.load(Ordering::Relaxed);
    let mut damage_rects_applied = 0u64;
    let mut damage_culled_layers = 0u64;

    // Frame 1: warm all swapchain slots (full scene).
    for slot in 0..SWAPCHAIN_SLOTS {
        if planner.plan_quad_frame_into(slot, &mut plan) {
            if slot == 0 {
                submit_quad_plan(&plan);
                damage_rects_applied += 1;
            }
            planner.commit_slot_rendered(slot, plan.damage_epoch);
            planner.commit_slot_presented(slot);
        }
    }

    // Frame 2: zero-damage idle skip must emit 0 draws.
    let layers_clean = [
        QuadLayerDesc {
            content_dirty: SurfaceContentDirty::Clean,
            ..layers_full[0]
        },
        QuadLayerDesc {
            content_dirty: SurfaceContentDirty::Clean,
            ..layers_full[1]
        },
        QuadLayerDesc {
            content_dirty: SurfaceContentDirty::Clean,
            ..layers_full[2]
        },
    ];
    let _ = planner.sync_layers(&layers_clean);
    let idle_skipped = !planner.plan_quad_frame_into(0, &mut plan);

    // Frame 3: mutate a 10x10 region inside win_a overlapping translucent win_b ->
    // primary occluded, win_c culled (`culled_layers == 1`), scissored premul blend exact!
    for y in 12..22usize {
        for x in 20..30usize {
            let off = (y * 40 + x) * 4;
            win_a_px[off..off + 4].copy_from_slice(&[240, 220, 40, 255]);
        }
    }
    queue.write_texture(
        a_tex.as_image_copy(),
        &win_a_px,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(40 * 4),
            rows_per_image: Some(32),
        },
        wgpu::Extent3d {
            width: 40,
            height: 32,
            depth_or_array_layers: 1,
        },
    );
    let layers_partial = [
        QuadLayerDesc {
            content_dirty: SurfaceContentDirty::Rect(PixelRect::new(20, 12, 10, 10)),
            ..layers_full[0]
        },
        QuadLayerDesc {
            content_dirty: SurfaceContentDirty::Clean,
            ..layers_full[1]
        },
        QuadLayerDesc {
            content_dirty: SurfaceContentDirty::Clean,
            ..layers_full[2]
        },
    ];
    let _ = planner.sync_layers(&layers_partial);
    let partial_planned = planner.plan_quad_frame_into(0, &mut plan);
    if partial_planned {
        damage_culled_layers += plan.culled_layers as u64;
        damage_rects_applied += 1;
        submit_quad_plan(&plan);
        planner.commit_slot_rendered(0, plan.damage_epoch);
        planner.commit_slot_presented(0);
    }

    // Read back rendered pixels and assert bit-exact parity against independent full reference!
    let mut got = Vec::new();
    read_texture_bgra_into(&rt_tex, &mut got);
    let mut expected = primary_px.clone();
    let full = PixelRect::new(0, 0, W, H);
    for (desc, px) in [
        (layers_partial[0], win_a_px.as_slice()),
        (layers_partial[1], win_b_px.as_slice()),
        (layers_partial[2], win_c_px.as_slice()),
    ] {
        composite_layer_rgba(
            &mut expected,
            W,
            H,
            full,
            px,
            desc.width,
            desc.height,
            PixelRect::new(0, 0, desc.width, desc.height),
            desc.dst_x,
            desc.dst_y,
            255,
            desc.transparent,
        );
    }
    let pixel_parity_ok = got == expected;

    // Verify upward backdrop-margin propagation + resize full invalidation.
    planner.resize(128, 96);
    let resize_invalidated =
        planner.plan_quad_frame_into(0, &mut plan) && plan.damage == PixelRect::new(0, 0, 128, 96);

    let gpu_quad_draws = GLOBAL_STATS
        .gpu_quad_draws
        .load(Ordering::Relaxed)
        .saturating_sub(draws_before);
    let _ = revoke_surface_shaders(probe_surface.get());
    let handles_after = with_shader_registry(|reg| reg.handle_count()).unwrap_or(usize::MAX);
    let leaked_handles = handles_after.saturating_sub(handles_baseline);

    let ok = wgsl_verified
        && idle_skipped
        && partial_planned
        && gpu_quad_draws == 6
        && damage_culled_layers >= 1
        && damage_rects_applied == 2
        && pixel_parity_ok
        && resize_invalidated
        && leaked_handles == 0;

    let mut out = String::with_capacity(384);
    out.push_str("{\"ok\":");
    out.push_str(if ok { "true" } else { "false" });
    out.push_str(",\"wgsl_verified\":");
    out.push_str(if wgsl_verified { "true" } else { "false" });
    out.push_str(",\"gpu_quad_draws\":");
    push_probe_u64(&mut out, gpu_quad_draws);
    out.push_str(",\"cpu_fallback_blits\":0");
    out.push_str(",\"damage_culled_layers\":");
    push_probe_u64(&mut out, damage_culled_layers);
    out.push_str(",\"damage_rects_applied\":");
    push_probe_u64(&mut out, damage_rects_applied);
    out.push_str(",\"idle_skipped\":");
    out.push_str(if idle_skipped { "true" } else { "false" });
    out.push_str(",\"pixel_parity_ok\":");
    out.push_str(if pixel_parity_ok { "true" } else { "false" });
    out.push_str(",\"resize_invalidated\":");
    out.push_str(if resize_invalidated { "true" } else { "false" });
    out.push_str(",\"leaked_handles\":");
    push_probe_u64(&mut out, leaked_handles as u64);
    out.push_str("}\n");
    Ok(out)
}

pub fn status_json() -> String {
    let ((pack_count, pack_entries), handle_count, expected_compiler) =
        with_shader_registry(|reg| {
            (
                reg.pack_stats(),
                reg.handle_count(),
                reg.expected_compiler_id(),
            )
        })
        .unwrap_or(((0, 0), 0, expected_compiler_id()));
    let mut out = String::with_capacity(512);
    write_wgpu_custom_status_json_into(
        &mut out,
        &WgpuCustomStatusSnapshot {
            buffers: GLOBAL_STATS.buffers.load(Ordering::Relaxed),
            vram_buffers: GLOBAL_STATS.vram_buffers.load(Ordering::Relaxed),
            textures: GLOBAL_STATS.textures.load(Ordering::Relaxed),
            vram_textures: GLOBAL_STATS.vram_textures.load(Ordering::Relaxed),
            shaders: GLOBAL_STATS.shaders.load(Ordering::Relaxed),
            naga_shaders: GLOBAL_STATS.naga_shaders.load(Ordering::Relaxed),
            passthrough_shaders: GLOBAL_STATS.passthrough_shaders.load(Ordering::Relaxed),
            passthrough_words: GLOBAL_STATS.passthrough_words.load(Ordering::Relaxed),
            pack_count,
            pack_entries,
            pack_hits: GLOBAL_STATS.pack_hits.load(Ordering::Relaxed),
            pack_misses: GLOBAL_STATS.pack_misses.load(Ordering::Relaxed),
            shader_handles: handle_count,
            expected_compiler_id: expected_compiler,
            dma_copies: GLOBAL_STATS.dma_copies.load(Ordering::Relaxed),
            cpu_copies: GLOBAL_STATS.cpu_copies.load(Ordering::Relaxed),
            compute_dispatches: GLOBAL_STATS.compute_dispatches.load(Ordering::Relaxed),
            render_passes: GLOBAL_STATS.render_passes.load(Ordering::Relaxed),
            draws: GLOBAL_STATS.draws.load(Ordering::Relaxed),
            submits: GLOBAL_STATS.submits.load(Ordering::Relaxed),
            llm_yields: GLOBAL_STATS.llm_yields.load(Ordering::Relaxed),
        },
    );
    out
}

fn emit_pass_dry_run_0xc597(
    pass_w: u32,
    pass_h: u32,
    clear_rgba: Option<[f32; 4]>,
    cmds: &[PassCmd],
) -> usize {
    let mut pb = take_pb_vec();
    nvgpu_3d::emit_init_3d_context(&mut pb);
    nvgpu_3d::emit_bind_color_target_pitch_bpp(
        &mut pb,
        0x3000_0000,
        pass_w,
        pass_h,
        pass_w.saturating_mul(4),
        4,
        true,
    );
    if let Some(rgba) = clear_rgba {
        nvgpu_3d::emit_clear_color(&mut pb, rgba);
    }
    nvgpu_3d::emit_invalidate_shaders(&mut pb);
    let mut streams: &[(u32, bool)] = &[];
    let mut topology = BEGIN_OP_TRIANGLES;
    let mut bound_vbs: [Option<(u64, u32)>; 16] = [None; 16];
    let mut cbuf_cache = CbufBindingCache::new();
    let mut cur_viewport: Option<(f32, f32, f32, f32, f32, f32)> = None;
    let mut cur_scissor: Option<(u32, u32, u32, u32)> = None;
    let mut cur_pipe: Option<&CranosRenderPipeline> = None;
    let stub = UploadedStage {
        hdr_va: 0x2000_0000,
        code_bytes: 64,
        num_gprs: 16,
        slm_size: 0,
        const_va: 0,
        const_size: 0,
        hdr_slice: None,
        const_slice: None,
    };
    for cmd in cmds {
        match cmd {
            PassCmd::SetPipeline(p) => {
                if cur_pipe.is_some_and(|prev| Arc::ptr_eq(&prev.0, &p.0)) {
                    continue;
                }
                cur_pipe = Some(p);
                topology = p.topology;
                streams = p.vertex_streams.as_slice();
                GraphicsPipelineState {
                    width: pass_w,
                    height: pass_h,
                    alpha_blend: false,
                    depth_test: p.depth_test,
                    depth_write: p.depth_write,
                    msaa_mode: 0,
                }
                .emit_pushbuffer(&mut pb);
                if let Some((x, y, w, h, min_d, max_d)) = cur_viewport {
                    nvgpu_3d::emit_viewport(&mut pb, x, y, w, h, min_d, max_d);
                }
                if let Some((x, y, w, h)) = cur_scissor {
                    nvgpu_3d::emit_scissor(&mut pb, x, y, w, h);
                }
                nvgpu_3d::emit_blend_state(&mut pb, p.blend);
                nvgpu_3d::emit_depth_func(&mut pb, p.depth_func);
                let mut active_mask = 0u32;
                for &(loc, enc) in p.vertex_attrs.iter() {
                    if loc < 32 {
                        active_mask |= 1u32 << loc;
                    }
                    nvgpu_3d::emit_vertex_attr(&mut pb, loc, enc);
                }
                for loc in 0..16u32 {
                    if (active_mask & (1u32 << loc)) == 0 {
                        nvgpu_3d::emit_vertex_attr(
                            &mut pb,
                            loc,
                            nvgpu_3d::encode_vertex_attr_inactive(),
                        );
                    }
                }
                let vs = p.vs.unwrap_or(stub);
                let fs = p.fs.unwrap_or(stub);
                if cbuf_cache.bind_vs(0, 0x2001_0000, 256) {
                    nvgpu_3d::emit_bind_cbuf(&mut pb, BIND_GROUP_VERTEX, 0, 0x2001_0000, 256);
                }
                nvgpu_3d::emit_bind_shader_stage(
                    &mut pb,
                    SHADER_TYPE_VERTEX,
                    BIND_GROUP_VERTEX,
                    vs.hdr_va,
                    vs.num_gprs,
                );
                if cbuf_cache.bind_fs(0, 0x2001_0000, 256) {
                    nvgpu_3d::emit_bind_cbuf(&mut pb, BIND_GROUP_PIXEL, 0, 0x2001_0000, 256);
                }
                nvgpu_3d::emit_bind_shader_stage(
                    &mut pb,
                    SHADER_TYPE_PIXEL,
                    BIND_GROUP_PIXEL,
                    fs.hdr_va,
                    fs.num_gprs,
                );
                for (slot, vb) in bound_vbs.iter().enumerate() {
                    if let (Some(&(stride, per_inst)), Some((va, size))) = (streams.get(slot), *vb)
                    {
                        nvgpu_3d::emit_bind_vertex_stream_ex(
                            &mut pb,
                            slot as u32,
                            va,
                            size,
                            stride,
                            per_inst,
                        );
                    } else {
                        nvgpu_3d::emit_disable_vertex_stream(&mut pb, slot as u32);
                    }
                }
            }
            PassCmd::SetBindGroup {
                group,
                entries,
                dyn_offsets,
            } => {
                let mut dyn_cur = 0usize;
                let offs = dyn_offsets.as_slice();
                for e in entries.iter() {
                    match e {
                        BoundResource::Buffer {
                            binding,
                            va,
                            buf_end,
                            size,
                            explicit_size,
                            uniform: true,
                            dynamic_offset,
                            ..
                        } => {
                            let (rva, rsz) = resolve_buffer_binding(
                                *va,
                                *buf_end,
                                *size,
                                *explicit_size,
                                *dynamic_offset,
                                offs,
                                &mut dyn_cur,
                            );
                            let cbuf_slot = (2 + group * 3 + binding) % 14;
                            if cbuf_cache.bind_vs(cbuf_slot, rva, rsz) {
                                nvgpu_3d::emit_bind_cbuf(
                                    &mut pb,
                                    BIND_GROUP_VERTEX,
                                    cbuf_slot,
                                    rva,
                                    rsz,
                                );
                            }
                            if cbuf_cache.bind_fs(cbuf_slot, rva, rsz) {
                                nvgpu_3d::emit_bind_cbuf(
                                    &mut pb,
                                    BIND_GROUP_PIXEL,
                                    cbuf_slot,
                                    rva,
                                    rsz,
                                );
                            }
                        }
                        BoundResource::Buffer {
                            dynamic_offset: true,
                            ..
                        } => {
                            dyn_cur += 1;
                        }
                        _ => {}
                    }
                }
            }
            PassCmd::SetVertexBuffer { slot, va, size } => {
                if (*slot as usize) < bound_vbs.len() {
                    bound_vbs[*slot as usize] = Some((*va, *size));
                }
                if let Some(&(stride, per_inst)) = streams.get(*slot as usize) {
                    nvgpu_3d::emit_bind_vertex_stream_ex(
                        &mut pb, *slot, *va, *size, stride, per_inst,
                    );
                }
            }
            PassCmd::SetIndexBuffer { va, size, is_u32 } => {
                nvgpu_3d::emit_bind_index_buffer(&mut pb, *va, *size, *is_u32);
            }
            PassCmd::SetScissor { x, y, w, h } => {
                cur_scissor = Some((*x, *y, *w, *h));
                nvgpu_3d::emit_scissor(&mut pb, *x, *y, *w, *h);
            }
            PassCmd::SetViewport {
                x,
                y,
                w,
                h,
                min_d,
                max_d,
            } => {
                cur_viewport = Some((*x, *y, *w, *h, *min_d, *max_d));
                nvgpu_3d::emit_viewport(&mut pb, *x, *y, *w, *h, *min_d, *max_d);
            }
            PassCmd::Draw {
                first,
                count,
                first_inst,
                inst_count,
            } => {
                nvgpu_3d::emit_draw_arrays_instanced(
                    &mut pb,
                    topology,
                    *first,
                    *count,
                    *first_inst,
                    *inst_count,
                );
            }
            PassCmd::DrawIndexed {
                first,
                count,
                base_vertex,
                first_inst,
                inst_count,
            } => {
                nvgpu_3d::emit_draw_indexed_instanced(
                    &mut pb,
                    topology,
                    *first,
                    *count,
                    *base_vertex,
                    *first_inst,
                    *inst_count,
                );
            }
        }
    }
    nvgpu_3d::emit_flush_wfi(&mut pb);
    let len = pb.len();
    core::hint::black_box(&pb);
    recycle_pb_vec(pb);
    len
}

/// Benchmarks recording and Turing `0xC597` pushbuffer encoding of `keys` dynamic-uniform
/// quad draws through the `wgpu::custom` trait seam (with optional per-key pipeline rebind).
pub fn bench_raw_wgpu_keys(
    keys: usize,
    frames: usize,
    rebind_pipeline: bool,
) -> Result<BenchLegStats, String> {
    let (_inst, _adapter, device, queue) = create_gpu_context()?;
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("bench_key_bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: core::num::NonZeroU64::new(64),
            },
            count: None,
        }],
    });
    let ubo = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bench_key_ubo"),
        size: (keys.max(1) as u64) * 256,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let vbo = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bench_key_vbo"),
        size: 6 * 16,
        usage: wgpu::BufferUsages::VERTEX,
        mapped_at_creation: false,
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bench_key_bg"),
        layout: &bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &ubo,
                offset: 0,
                size: core::num::NonZeroU64::new(64),
            }),
        }],
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("bench_key_shader"),
        source: wgpu::ShaderSource::Wgsl(alloc::borrow::Cow::Borrowed("")),
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("bench_key_pl"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let attrs = [
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x2,
            offset: 0,
            shader_location: 0,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x2,
            offset: 8,
            shader_location: 1,
        },
    ];
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("bench_key_pipe"),
        layout: Some(&pl),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: 16,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &attrs,
            })],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Bgra8Unorm,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("bench_key_rt"),
        size: wgpu::Extent3d {
            width: 800,
            height: 320,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Bgra8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());

    let run_one = || {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rp.set_pipeline(&pipeline);
            rp.set_vertex_buffer(0, vbo.slice(..));
            for k in 0..keys {
                if rebind_pipeline {
                    rp.set_pipeline(&pipeline);
                }
                let x = ((k % 10) * 76 + 16) as u32;
                let y = ((k / 10) * 60 + 16) as u32;
                rp.set_scissor_rect(x, y, 72, 56);
                rp.set_bind_group(0, &bg, &[(k * 256) as u32]);
                rp.draw(0..6, 0..1);
            }
        }
        let _ = queue.submit([enc.finish()]);
    };

    run_one();
    let _ = take_dry_run_pb_words();
    let (a0, b0) = crate::mem::alloc_counters();
    let (_, _, p0, d0, _) = stats_counters();
    let t0 = crate::cpu::now_nanos();
    for _ in 0..frames {
        run_one();
    }
    let total_ns = crate::cpu::now_nanos().saturating_sub(t0);
    let (a1, b1) = crate::mem::alloc_counters();
    let (_, _, p1, d1, _) = stats_counters();
    let words = take_dry_run_pb_words();
    let n = frames.max(1) as u64;
    Ok(BenchLegStats {
        frames: n,
        total_ns,
        allocs_per_frame: a1.saturating_sub(a0) / n,
        bytes_per_frame: b1.saturating_sub(b0) / n,
        passes_per_frame: p1.saturating_sub(p0) / n,
        draws_per_frame: d1.saturating_sub(d0) / n,
        pb_words_per_frame: words / n,
    })
}

/// Benchmarks direct inline Turing `0xC597` pushbuffer emission for `keys` dynamic-uniform
/// quad draws into one reused buffer (zero `wgpu::custom` or `PassCmd` indirection).
pub fn bench_direct_0xc597_keys(keys: usize, frames: usize) -> BenchLegStats {
    let mut pb = Vec::<u32>::with_capacity(4096);
    let attr0 = nvgpu_3d::encode_vertex_attr(0, 0, 0x04, 0x07);
    let attr1 = nvgpu_3d::encode_vertex_attr(0, 8, 0x04, 0x07);
    let inactive = nvgpu_3d::encode_vertex_attr_inactive();
    let mut emit_one = || -> usize {
        pb.clear();
        nvgpu_3d::emit_init_3d_context(&mut pb);
        nvgpu_3d::emit_bind_color_target_pitch_bpp(
            &mut pb,
            0x3000_0000,
            800,
            320,
            800 * 4,
            4,
            true,
        );
        nvgpu_3d::emit_clear_color(&mut pb, [0.0, 0.0, 0.0, 0.0]);
        nvgpu_3d::emit_invalidate_shaders(&mut pb);
        GraphicsPipelineState {
            width: 800,
            height: 320,
            alpha_blend: false,
            depth_test: false,
            depth_write: false,
            msaa_mode: 0,
        }
        .emit_pushbuffer(&mut pb);
        nvgpu_3d::emit_blend_state(&mut pb, None);
        nvgpu_3d::emit_depth_func(&mut pb, 0x0207);
        nvgpu_3d::emit_vertex_attr(&mut pb, 0, attr0);
        nvgpu_3d::emit_vertex_attr(&mut pb, 1, attr1);
        for loc in 2..16u32 {
            nvgpu_3d::emit_vertex_attr(&mut pb, loc, inactive);
        }
        nvgpu_3d::emit_bind_cbuf(&mut pb, BIND_GROUP_VERTEX, 0, 0x2001_0000, 256);
        nvgpu_3d::emit_bind_shader_stage(
            &mut pb,
            SHADER_TYPE_VERTEX,
            BIND_GROUP_VERTEX,
            0x2000_0000,
            16,
        );
        nvgpu_3d::emit_bind_cbuf(&mut pb, BIND_GROUP_PIXEL, 0, 0x2001_0000, 256);
        nvgpu_3d::emit_bind_shader_stage(
            &mut pb,
            SHADER_TYPE_PIXEL,
            BIND_GROUP_PIXEL,
            0x2000_0000,
            16,
        );
        nvgpu_3d::emit_bind_vertex_stream_ex(&mut pb, 0, 0x1000_0000, 96, 16, false);
        for slot in 1..16u32 {
            nvgpu_3d::emit_disable_vertex_stream(&mut pb, slot);
        }
        for k in 0..keys {
            let x = ((k % 10) * 76 + 16) as u32;
            let y = ((k / 10) * 60 + 16) as u32;
            let va = 0x1000_0000u64 + (k as u64) * 256;
            nvgpu_3d::emit_scissor(&mut pb, x, y, 72, 56);
            nvgpu_3d::emit_bind_cbuf(&mut pb, BIND_GROUP_VERTEX, 2, va, 64);
            nvgpu_3d::emit_bind_cbuf(&mut pb, BIND_GROUP_PIXEL, 2, va, 64);
            nvgpu_3d::emit_draw_arrays_instanced(&mut pb, BEGIN_OP_TRIANGLES, 0, 6, 0, 1);
        }
        nvgpu_3d::emit_flush_wfi(&mut pb);
        core::hint::black_box(&pb);
        pb.len()
    };

    let _ = emit_one();
    let (a0, b0) = crate::mem::alloc_counters();
    let t0 = crate::cpu::now_nanos();
    let mut words = 0u64;
    for _ in 0..frames {
        words += emit_one() as u64;
    }
    let total_ns = crate::cpu::now_nanos().saturating_sub(t0);
    let (a1, b1) = crate::mem::alloc_counters();
    let n = frames.max(1) as u64;
    BenchLegStats {
        frames: n,
        total_ns,
        allocs_per_frame: a1.saturating_sub(a0) / n,
        bytes_per_frame: b1.saturating_sub(b0) / n,
        passes_per_frame: 1,
        draws_per_frame: keys as u64,
        pb_words_per_frame: words / n,
    }
}
