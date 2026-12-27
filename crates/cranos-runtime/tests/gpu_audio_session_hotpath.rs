#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_boot_info::digest::sha256;
use cranos_runtime::audio::{
    AudioConfig, MicSource, OutputSink,
    gaps::{Cause, Causes, Gap, GapSource, Moment},
    mixer::Source,
    spare_core::Counts as AudioSpareCounts,
};
use cranos_runtime::gpu_audio_session_hotpath::{
    AudioStatusView, AudioStreamView, ClearProbeView, EspCrnpPackView, GpuDriverSdkStatusView,
    GpuReceiptView, PciDisplayControllerView, TriangleProbeView, TuringClearPitchDesc,
    TuringPipelineDesc, VramArbiterStatusView, WgslProbeView, encode_shader_stage_blob_into,
    encode_turing_clear_color_pitch_into, encode_turing_pipeline_state_into,
    retain_non_ecam_bar_mappings, turing_nvm_hdr, write_audio_status_json_into,
    write_gpu_driver_sdk_probe_json_into, write_gpu_driver_sdk_reset_json_into,
    write_gpu_driver_sdk_status_json_into, write_nvgpu_3d_clear_probe_json_into,
    write_nvgpu_3d_triangle_probe_json_into, write_nvgpu_3d_wgsl_probe_json_into,
    write_session_error_json_into, write_session_remote_answer_json_into,
    write_shader_verify_json_into, write_vram_arbiter_status_json_into,
};
use cranos_runtime::gpu_driver_sdk::{
    GPU_DRIVER_ABI_VERSION, GPU_DRIVER_SDK_VERSION, GpuDriverHarness, GpuDriverId,
    GpuDriverLifecycle, GpuDriverManifest, GpuDriverTelemetry, GpuFaultReason, GpuSdkProbeSummary,
    MAX_BAR0_SIZE, MAX_BAR1_SIZE, MAX_COMMAND_RING_ENTRIES, MAX_DMA_BUDGET_BYTES,
    MAX_FIRMWARE_RPC_PAYLOAD, MAX_INFLIGHT_SUBMISSIONS, MAX_VRAM_BUDGET_BYTES, RecoveryReport,
    SimulatedGpuDevice, run_adversarial_and_recovery_probe,
};
use cranos_runtime::pci_passthrough::{BarMapping, PciAddress};
use cranos_runtime::session_end::{Disks, Goal, Origin, Program, ProgramRef, SessionEnd, Way};
use cranos_runtime::shader_pack_store::ShaderPackStore;
use cranos_runtime::surface::Binding;

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_ALLOCS.with(|flag| {
            if flag.get() {
                ALLOC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
                ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TRACK_ALLOCS.with(|flag| {
            if flag.get() {
                REALLOC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
                ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(new_size)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn measure_allocs<F: FnOnce()>(f: F) -> (usize, usize, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    REALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|flag| flag.set(true));
    f();
    TRACK_ALLOCS.with(|flag| flag.set(false));
    (
        ALLOC_COUNT.with(Cell::get),
        REALLOC_COUNT.with(Cell::get),
        ALLOC_BYTES.with(Cell::get),
    )
}

fn legacy_json_escape_strict(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0C' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn legacy_vram_arbiter_status_json(v: &VramArbiterStatusView<'_>) -> String {
    format!(
        "{{\"mode\":\"{}\",\"llm_loaded\":{},\"gpu_attached\":{},\"backend\":\"{}\",\"startup_policy\":\"{}\",\"gpu_owner\":\"{}\",\"llm_compute_busy\":{},\"scanout_res\":\"{}x{}\",\"display_count\":{},\"ui_reserve_mib\":{},\"model_budget_mib\":{},\"kv_budget_mib\":{},\"chunk_deadline_us\":{},\"compositor_active\":{},\"measured_us_per_token\":{},\"chunks_planned\":{},\"chunks_clamped\":{},\"gop_end_kib\":{},\"gop_scratch_va\":\"{:#x}\",\"gop_scratch_kib\":{},\"gop_scratch_used_kib\":{},\"ui_pool_kib\":{},\"ui_pool_live_kib\":{},\"ui_pool_pending_retire_kib\":{},\"ui_pool_free_kib\":{},\"ui_pool_fragments\":{},\"pt_vram_base_kib\":{},\"arena_base_kib\":{},\"opt_in_ui_pool_mib\":{},\"arena_ui_used_kib\":{},\"arena_free_mib\":{},\"yields_during_llm\":{}}}\n",
        legacy_json_escape_strict(v.mode),
        v.llm_loaded,
        v.gpu_attached,
        legacy_json_escape_strict(v.backend),
        legacy_json_escape_strict(v.startup_policy),
        legacy_json_escape_strict(v.gpu_owner),
        v.llm_compute_busy,
        v.scanout_width,
        v.scanout_height,
        v.display_count,
        v.ui_reserve_mib,
        v.model_budget_mib,
        v.kv_budget_mib,
        v.chunk_deadline_us,
        v.compositor_active,
        v.measured_us_per_token,
        v.chunks_planned,
        v.chunks_clamped,
        v.gop_end_kib,
        v.gop_scratch_va,
        v.gop_scratch_kib,
        v.gop_scratch_used_kib,
        v.ui_pool_kib,
        v.ui_pool_live_kib,
        v.ui_pool_pending_retire_kib,
        v.ui_pool_free_kib,
        v.ui_pool_fragments,
        v.pt_vram_base_kib,
        v.arena_base_kib,
        v.opt_in_ui_pool_mib,
        v.arena_ui_used_kib,
        v.arena_free_mib,
        v.yields_during_llm,
    )
}

fn legacy_turing_pipeline_words(desc: TuringPipelineDesc) -> Vec<u32> {
    let mut pb = Vec::with_capacity(64);
    let half_w = (desc.width as f32) * 0.5;
    let half_h = (desc.height as f32) * 0.5;
    let wi = desc.width & 0xFFFF;
    let hi = desc.height & 0xFFFF;
    pb.extend_from_slice(&[
        turing_nvm_hdr(0, 0x0A00, 3),
        half_w.to_bits(),
        (-half_h).to_bits(),
        1.0f32.to_bits(),
        turing_nvm_hdr(0, 0x0A0C, 3),
        half_w.to_bits(),
        half_h.to_bits(),
        0.0f32.to_bits(),
        turing_nvm_hdr(0, 0x0C00, 2),
        wi << 16,
        hi << 16,
        turing_nvm_hdr(0, 0x0E00, 3),
        1,
        desc.width << 16,
        desc.height << 16,
        turing_nvm_hdr(0, 0x12CC, 1),
        desc.depth_test as u32,
        turing_nvm_hdr(0, 0x12E8, 1),
        desc.depth_write as u32,
        turing_nvm_hdr(0, 0x1360, 1),
        desc.alpha_blend as u32,
        turing_nvm_hdr(0, 0x15D0, 1),
        desc.msaa_mode & 0xF,
    ]);
    if desc.alpha_blend {
        pb.extend_from_slice(&[turing_nvm_hdr(0, 0x1344, 2), 0x4302, 0x4303]);
    }
    pb
}

fn legacy_turing_clear_pitch_words(desc: TuringClearPitchDesc, extra: &[u32]) -> Vec<u32> {
    let mut pb = Vec::with_capacity(64);
    pb.extend_from_slice(extra);
    pb.extend_from_slice(&[
        turing_nvm_hdr(0, 0x0FF4, 2),
        (desc.width & 0xFFFF) << 16,
        (desc.height & 0xFFFF) << 16,
        turing_nvm_hdr(0, 0x0800, 9),
        (desc.dst_va >> 32) as u32,
        desc.dst_va as u32,
        desc.pitch_bytes,
        desc.height,
        0x0000_00D5,
        1 << 12,
        1,
        0,
        0,
        turing_nvm_hdr(0, 0x121C, 1),
        1,
        turing_nvm_hdr(0, 0x10F8, 1),
        0,
        turing_nvm_hdr(0, 0x0D80, 4),
        desc.rgba[0].to_bits(),
        desc.rgba[1].to_bits(),
        desc.rgba[2].to_bits(),
        desc.rgba[3].to_bits(),
        turing_nvm_hdr(0, 0x19D0, 1),
        (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5),
        turing_nvm_hdr(0, 0x1144, 1),
        0,
        turing_nvm_hdr(0, 0x0110, 1),
        0,
    ]);
    pb
}

fn legacy_shader_stage_blob(hdr: &[u32; 32], code: &[u8]) -> Vec<u8> {
    let padded_code = (code.len() + 127) & !127;
    let mut blob = Vec::with_capacity(128 + padded_code);
    for w in hdr {
        blob.extend_from_slice(&w.to_le_bytes());
    }
    blob.extend_from_slice(code);
    blob.resize(128 + padded_code, 0);
    blob
}

fn legacy_probe_summary_json(s: GpuSdkProbeSummary) -> String {
    format!(
        "{{\"adversarial_probes\":{},\"fault_recovery_cycles\":{},\"flr_resets\":{},\"iommu_tlb_flushes\":{},\"leaked_dma_bytes\":{},\"leaked_handles\":{},\"leaked_vram_bytes\":{},\"post_recovery_commands_completed\":{},\"unauthorized_blocked\":{},\"unauthorized_succeeded\":{}}}",
        s.adversarial_probes,
        s.fault_recovery_cycles,
        s.flr_resets,
        s.iommu_tlb_flushes,
        s.leaked_dma_bytes,
        s.leaked_handles,
        s.leaked_vram_bytes,
        s.post_recovery_commands_completed,
        s.unauthorized_blocked,
        s.unauthorized_succeeded,
    )
}

fn legacy_telemetry_json(t: GpuDriverTelemetry) -> String {
    format!(
        "{{\"active_allocations\":{},\"active_doorbells\":{},\"active_grants\":{},\"bar_denied\":{},\"bar_reads\":{},\"bar_writes\":{},\"commands_cancelled\":{},\"commands_completed\":{},\"commands_submitted\":{},\"current_dma_bytes\":{},\"current_vram_bytes\":{},\"fault_count\":{},\"flr_resets\":{},\"inflight_fences\":{},\"iommu_tlb_flushes\":{},\"rpc_completed\":{},\"rpc_sent\":{},\"successful_recoveries\":{},\"total_unauthorized_denied\":{}}}",
        t.active_allocations,
        t.active_doorbells,
        t.active_grants,
        t.bar_denied,
        t.bar_reads,
        t.bar_writes,
        t.commands_cancelled,
        t.commands_completed,
        t.commands_submitted,
        t.current_dma_bytes,
        t.current_vram_bytes,
        t.fault_count,
        t.flr_resets,
        t.inflight_fences,
        t.iommu_tlb_flushes,
        t.rpc_completed,
        t.rpc_sent,
        t.successful_recoveries,
        t.total_unauthorized_denied,
    )
}

fn legacy_gpu_sdk_status_json(
    v: &GpuDriverSdkStatusView,
    gpus: &[PciDisplayControllerView<'_>],
    receipts: &[GpuReceiptView<'_>],
) -> String {
    let gpus_vec: Vec<String> = gpus
        .iter()
        .map(|d| {
            format!(
                "{{\"bdf\":\"{:02x}:{:02x}.{:x}\",\"bus\":{},\"class_name\":\"{}\",\"dev\":{},\"device_id\":{},\"func\":{},\"subclass\":{},\"vendor_id\":{}}}",
                d.bus,
                d.dev,
                d.func,
                d.bus,
                legacy_json_escape_strict(d.class_name),
                d.dev,
                d.device_id,
                d.func,
                d.subclass,
                d.vendor_id
            )
        })
        .collect();
    let receipts_vec: Vec<String> = receipts
        .iter()
        .map(|r| {
            format!(
                "{{\"action\":\"{}\",\"detail\":\"{}\",\"id\":{},\"lifecycle\":\"{}\"}}",
                legacy_json_escape_strict(r.action),
                legacy_json_escape_strict(r.detail),
                r.id,
                legacy_json_escape_strict(r.lifecycle)
            )
        })
        .collect();
    let last_probe = v
        .last_probe
        .map_or_else(|| String::from("null"), legacy_probe_summary_json);
    let tel = v
        .telemetry
        .map_or_else(|| String::from("null"), legacy_telemetry_json);
    format!(
        "{{\"abi_version\":\"0x{GPU_DRIVER_ABI_VERSION:016x}\",\"bounds\":{{\"max_bar0_size\":{MAX_BAR0_SIZE},\"max_bar1_size\":{MAX_BAR1_SIZE},\"max_dma_budget_bytes\":{MAX_DMA_BUDGET_BYTES},\"max_inflight_submissions\":{MAX_INFLIGHT_SUBMISSIONS},\"max_ring_entries\":{MAX_COMMAND_RING_ENTRIES},\"max_rpc_payload_bytes\":{MAX_FIRMWARE_RPC_PAYLOAD},\"max_vram_budget_bytes\":{MAX_VRAM_BUDGET_BYTES}}},\"iommu_driver_domain_active\":{},\"iommu_hw_present\":{},\"iommu_pci_isolatable\":{},\"lifecycle\":\"{}\",\"mediated_ring3_only\":true,\"ok\":true,\"pci_display_controllers\":[{}],\"probe\":{{\"last\":{},\"runs\":{}}},\"recent_receipts\":[{}],\"reset\":{{\"flr_count\":{},\"iommu_tlb_flushes\":{},\"runs\":{}}},\"sdk_version\":{GPU_DRIVER_SDK_VERSION},\"telemetry\":{}}}\n",
        v.iommu_driver_domain_active,
        v.iommu_hw_present,
        v.iommu_pci_isolatable,
        v.lifecycle.as_str(),
        gpus_vec.join(","),
        last_probe,
        v.probe_runs,
        receipts_vec.join(","),
        v.last_reset_flr,
        v.last_reset_tlb_flushes,
        v.reset_runs,
        tel,
    )
}

fn legacy_audio_causes(c: &Causes) -> String {
    format!(
        "{{\"device_empty\":{},\"late_alone\":{},\"late_in_mix\":{}}}",
        c.device_empty, c.late_alone, c.late_in_mix
    )
}

fn legacy_audio_status_json(
    v: &AudioStatusView<'_>,
    gaps: &[Gap],
    namer: impl Fn(Source) -> (&'static str, u64),
    streams: &[AudioStreamView<'_>],
) -> String {
    let opt_u64 = |o: Option<u64>| o.map_or_else(|| String::from("null"), |x| format!("{x}"));
    let opt_i64 = |o: Option<i64>| o.map_or_else(|| String::from("null"), |x| format!("{x}"));
    let stream_rows: Vec<String> = streams
        .iter()
        .map(|s| {
            format!(
                "{{\"causes\":{},\"dropped_frames\":{},\"gain_pct\":{},\"id\":{},\"kind\":\"{}\",\"muted\":{},\"queued_frames\":{},\"underruns\":{}}}",
                legacy_audio_causes(&s.causes),
                s.dropped_frames,
                s.gain_pct,
                s.id,
                legacy_json_escape_strict(s.kind),
                s.muted,
                s.queued_frames,
                s.underruns
            )
        })
        .collect();
    let gap_rows: Vec<String> = gaps
        .iter()
        .map(|g| {
            let srcs: Vec<String> = g
                .sources
                .iter()
                .flatten()
                .map(|s| {
                    let (kind, id) = namer(s.owner);
                    let cause = s.cause.map(Cause::as_str).map_or_else(
                        || String::from("null"),
                        |c| format!("\"{c}\""),
                    );
                    format!(
                        "{{\"cause\":{},\"id\":{},\"kind\":\"{}\",\"pause_us\":{},\"queued_frames\":{},\"since_packet_us\":{}}}",
                        cause,
                        id,
                        legacy_json_escape_strict(kind),
                        opt_u64(s.pause_ns.map(|n| n / 1_000)),
                        s.queued_frames,
                        opt_u64(s.since_packet_ns.map(|n| n / 1_000)),
                    )
                })
                .collect();
            format!(
                "{{\"at_us\":{},\"device_ahead_frames\":{},\"lead_frames\":{},\"number\":{},\"since_step_us\":{},\"sources\":[{}]}}",
                g.moment.now / 1_000,
                opt_i64(g.moment.device_ahead),
                opt_u64(g.moment.lead.map(|n| n as u64)),
                g.number,
                opt_u64(g.moment.since_step_ns.map(|n| n / 1_000)),
                srcs.join(","),
            )
        })
        .collect();
    format!(
        "{{\"active_sources\":{},\"active_streams\":[{}],\"causes\":{},\"dropped_frames\":{},\"effective_headset_volume_pct\":{},\"effective_speakers_volume_pct\":{},\"exit_flushes\":{},\"frames_mixed\":{},\"gaps\":[{}],\"hda_ready\":{},\"hda_summary\":\"{}\",\"headset_active\":{},\"headset_connected\":{},\"headset_muted\":{},\"headset_volume_pct\":{},\"mic_buffered_bytes\":{},\"mic_enabled\":{},\"mic_packets\":{},\"mic_peak_pct\":{},\"mic_source\":\"{}\",\"muted\":{},\"now_us\":{},\"ok\":true,\"out_peak_pct\":{},\"output\":\"{}\",\"output_disconnects\":{},\"output_restarts\":{},\"output_sink\":\"{}\",\"post_exit_silent\":{},\"silence_frames_after_exit\":{},\"spare_core\":{{\"locked\":{},\"longest_packet_us\":{},\"longest_us\":{},\"missed\":{},\"refills\":{},\"turns\":{}}},\"speakers_active\":{},\"speakers_muted\":{},\"speakers_volume_pct\":{},\"start_ahead_frames\":{},\"underruns\":{},\"volume_pct\":{}}}",
        v.active_sources,
        stream_rows.join(","),
        legacy_audio_causes(&v.causes),
        v.dropped_frames,
        v.cfg.effective_headset_volume_pct(),
        v.cfg.effective_speakers_volume_pct(),
        v.exit_flushes,
        v.frames_mixed,
        gap_rows.join(","),
        v.hda_ready,
        legacy_json_escape_strict(v.hda_summary),
        v.headset_active,
        v.headset_connected,
        v.cfg.headset_muted,
        v.cfg.headset_volume_pct,
        v.mic_buffered_bytes,
        v.cfg.mic_enabled,
        v.mic_packets,
        v.mic_peak_pct,
        v.cfg.mic_source.as_str(),
        v.cfg.muted,
        v.now_us,
        v.out_peak_pct,
        legacy_json_escape_strict(v.output),
        v.output_disconnects,
        v.output_restarts,
        v.cfg.output_sink.as_str(),
        v.post_exit_silent,
        v.silence_frames_after_exit,
        v.spare.locked,
        v.spare.longest_packet_ns / 1_000,
        v.spare.longest_ns / 1_000,
        v.spare.missed,
        v.spare.refills,
        v.spare.turns,
        v.speakers_active,
        v.cfg.speakers_muted,
        v.cfg.speakers_volume_pct,
        opt_i64(v.start_ahead),
        v.underruns,
        v.cfg.volume_pct,
    )
}

fn legacy_shader_verify_json(
    esp_banks_present: usize,
    esp_banks_valid: usize,
    esp_pack: Option<EspCrnpPackView>,
    store_json: &str,
) -> String {
    let esp_pack_info = match esp_pack {
        Some(p) => format!(
            "{{\"present\":true,\"version\":{},\"sm\":{},\"entries\":{},\"compiler_id\":\"{:#018x}\",\"pin_aligned\":{}}}",
            p.version, p.sm, p.entries, p.compiler_id, p.pin_aligned
        ),
        None => String::from("{\"present\":false}"),
    };
    let trimmed = store_json.trim_end();
    let store = if trimmed.starts_with('{') && trimmed.ends_with('}') {
        String::from(trimmed)
    } else {
        format!("\"{}\"", legacy_json_escape_strict(trimmed))
    };
    format!(
        "{{\"ok\":true,\"reproducibility_self_check\":true,\"rollback_self_check\":true,\"multi_sm_isolation\":true,\"esp_banks_present\":{},\"esp_banks_valid\":{},\"esp_pack\":{},\"store\":{}}}\n",
        esp_banks_present, esp_banks_valid, esp_pack_info, store
    )
}

fn legacy_session_remote_answer_json(goal: Goal, names: &[&str]) -> String {
    let mut parts = Vec::new();
    if let Goal::Restart { entry: Some(id) } = goal {
        parts.push(format!("\"boot_next\":\"{id:04X}\""));
    }
    parts.push(String::from("\"ok\":true"));
    let key = if goal == Goal::PowerOff {
        "powering_off"
    } else {
        "rebooting"
    };
    parts.push(format!("\"{key}\":{}", names.is_empty()));
    if !names.is_empty() {
        parts.push(String::from("\"status\":\"GET /reboot\""));
        let quoted: Vec<String> = names
            .iter()
            .map(|n| format!("\"{}\"", legacy_json_escape_strict(n)))
            .collect();
        parts.push(format!("\"waiting_for\":[{}]", quoted.join(",")));
    }
    format!("{{{}}}\n", parts.join(","))
}

fn legacy_retain_non_ecam(
    mappings: &[BarMapping],
    ecam_start: u64,
    ecam_end: u64,
) -> Vec<BarMapping> {
    mappings
        .iter()
        .filter(|m| {
            m.guest_base
                .checked_add(m.size)
                .is_some_and(|end| !(m.guest_base < ecam_end && ecam_start < end))
        })
        .cloned()
        .collect()
}

fn test_audio_namer(owner: Source) -> (&'static str, u64) {
    match owner {
        Source::Guest(b) => ("container", b.surface),
        Source::Process(1) => ("vr_game", 0),
        Source::Process(2) => ("system", 0),
        Source::Process(id) => ("native", id),
    }
}

struct XorShift64(u64);

impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

struct SampleFixtures {
    arbiter: VramArbiterStatusView<'static>,
    gpu_sdk: GpuDriverSdkStatusView,
    gpus: Vec<PciDisplayControllerView<'static>>,
    receipts: Vec<GpuReceiptView<'static>>,
    probe_summary: GpuSdkProbeSummary,
    reset_report: RecoveryReport,
    audio: AudioStatusView<'static>,
    gaps: Vec<Gap>,
    streams: Vec<AudioStreamView<'static>>,
}

fn sample_fixtures() -> SampleFixtures {
    let arbiter = VramArbiterStatusView {
        mode: "llm_loaded",
        llm_loaded: true,
        gpu_attached: true,
        backend: "hybrid",
        startup_policy: "shared_gpu_service",
        gpu_owner: "shared_gpu_service",
        llm_compute_busy: false,
        scanout_width: 3840,
        scanout_height: 2160,
        display_count: 2,
        ui_reserve_mib: 96,
        model_budget_mib: 7_424,
        kv_budget_mib: 672,
        chunk_deadline_us: 8_000,
        compositor_active: true,
        measured_us_per_token: 14_250,
        chunks_planned: 1024,
        chunks_clamped: 312,
        gop_end_kib: 32_768,
        gop_scratch_va: 0x0000_0020_4000_0000,
        gop_scratch_kib: 16_384,
        gop_scratch_used_kib: 1_024,
        ui_pool_kib: 65_536,
        ui_pool_live_kib: 24_576,
        ui_pool_pending_retire_kib: 4_096,
        ui_pool_free_kib: 36_864,
        ui_pool_fragments: 3,
        pt_vram_base_kib: 131_072,
        arena_base_kib: 163_840,
        opt_in_ui_pool_mib: 0,
        arena_ui_used_kib: 0,
        arena_free_mib: 512,
        yields_during_llm: 47,
    };

    let digest = sha256(b"cranos-stream-196-test-manifest");
    let manifest = GpuDriverManifest::default_turing("nv_turing_ring3", digest, 1);
    let mut harness = GpuDriverHarness::new(GpuDriverId(1), SimulatedGpuDevice::new_turing());
    harness.start(manifest, 1_000).expect("start harness");
    let probe_summary = run_adversarial_and_recovery_probe(32, 4).expect("probe");
    let reset_report = harness
        .fault_and_recover(GpuFaultReason::OperatorReset, 2_000)
        .expect("reset");
    let gpu_sdk = GpuDriverSdkStatusView {
        iommu_hw_present: true,
        iommu_pci_isolatable: true,
        iommu_driver_domain_active: true,
        lifecycle: harness.lifecycle(),
        telemetry: Some(harness.telemetry()),
        probe_runs: 2,
        last_probe: Some(probe_summary),
        reset_runs: 1,
        last_reset_flr: reset_report.flr_count,
        last_reset_tlb_flushes: reset_report.iommu_tlb_flushes,
    };
    let gpus = vec![
        PciDisplayControllerView {
            bus: 0x07,
            dev: 0x00,
            func: 0,
            vendor_id: 0x10DE,
            device_id: 0x1F02,
            subclass: 0x00,
            class_name: "VGA compatible \"NVIDIA\" controller",
        },
        PciDisplayControllerView {
            bus: 0x00,
            dev: 0x1F,
            func: 0x12,
            vendor_id: 0x8086,
            device_id: 0x9BC8,
            subclass: 0x80,
            class_name: "Display\tother",
        },
    ];
    let receipts = vec![
        GpuReceiptView {
            id: 1,
            lifecycle: "active",
            action: "start",
            detail: "bound \"nv_turing\"\nok",
        },
        GpuReceiptView {
            id: 2,
            lifecycle: "active",
            action: "recover",
            detail: "flr+tlb\x07clean",
        },
    ];

    let mut cfg = AudioConfig::default_const();
    cfg.volume_pct = 82;
    cfg.output_sink = OutputSink::Both;
    cfg.mic_enabled = true;
    cfg.mic_source = MicSource::Headset;
    let audio = AudioStatusView {
        cfg,
        speakers_active: true,
        headset_active: true,
        hda_ready: true,
        hda_summary: "Realtek ALC1220 \"48kHz\"\tready",
        headset_connected: true,
        mic_packets: 4_096,
        mic_buffered_bytes: 1_920,
        out_peak_pct: 64,
        mic_peak_pct: 22,
        underruns: 3,
        causes: Causes {
            late_alone: 1,
            late_in_mix: 1,
            device_empty: 1,
        },
        spare: AudioSpareCounts {
            turns: 1_200,
            refills: 18,
            locked: 2,
            missed: 0,
            longest_ns: 45_000,
            longest_packet_ns: 120_000,
        },
        now_us: 98_765_432,
        dropped_frames: 96,
        start_ahead: Some(-48),
        output: "playing",
        output_disconnects: 1,
        output_restarts: 1,
        active_sources: 2,
        frames_mixed: 144_000,
        silence_frames_after_exit: 0,
        exit_flushes: 1,
        post_exit_silent: false,
    };
    let src0 = Some(GapSource {
        owner: Source::Guest(Binding {
            instance: 1,
            surface: 7,
        }),
        cause: Some(Cause::LateAlone),
        queued_frames: 240,
        since_packet_ns: Some(14_000_000),
        pause_ns: None,
    });
    let src1 = Some(GapSource {
        owner: Source::Process(1),
        cause: None,
        queued_frames: 480,
        since_packet_ns: None,
        pause_ns: Some(6_500_000),
    });
    let gaps = vec![Gap {
        number: 1,
        moment: Moment {
            now: 12_345_000,
            since_step_ns: Some(9_000_000),
            lead: Some(192),
            device_ahead: Some(-128),
        },
        sources: core::array::from_fn(|i| match i {
            0 => src0,
            1 => src1,
            _ => None,
        }),
    }];
    let streams = vec![
        AudioStreamView {
            kind: "container",
            id: 7,
            gain_pct: 90,
            muted: false,
            queued_frames: 480,
            underruns: 1,
            causes: Causes {
                late_alone: 1,
                late_in_mix: 0,
                device_empty: 0,
            },
            dropped_frames: 0,
        },
        AudioStreamView {
            kind: "vr_game",
            id: 0,
            gain_pct: 100,
            muted: false,
            queued_frames: 960,
            underruns: 0,
            causes: Causes {
                late_alone: 0,
                late_in_mix: 0,
                device_empty: 0,
            },
            dropped_frames: 0,
        },
    ];

    SampleFixtures {
        arbiter,
        gpu_sdk,
        gpus,
        receipts,
        probe_summary,
        reset_report,
        audio,
        gaps,
        streams,
    }
}

#[test]
fn byte_exact_parity_all_seven_subsystems() {
    let SampleFixtures {
        arbiter,
        gpu_sdk,
        gpus,
        receipts,
        probe_summary,
        reset_report,
        audio,
        gaps,
        streams,
    } = sample_fixtures();
    let mut out = String::with_capacity(4096);

    // 1. VRAM arbiter JSON parity (non-zero VA and zero VA).
    write_vram_arbiter_status_json_into(&mut out, &arbiter);
    assert_eq!(out, legacy_vram_arbiter_status_json(&arbiter));
    let mut arbiter_zero = arbiter;
    arbiter_zero.mode = "desktop_only";
    arbiter_zero.llm_loaded = false;
    arbiter_zero.gop_scratch_va = 0;
    out.clear();
    write_vram_arbiter_status_json_into(&mut out, &arbiter_zero);
    assert_eq!(out, legacy_vram_arbiter_status_json(&arbiter_zero));

    // 2. Turing 0xC597 3D pushbuffers + shader stage blob + probe JSONs.
    for alpha_blend in [false, true] {
        let pdesc = TuringPipelineDesc {
            width: 1920,
            height: 1080,
            alpha_blend,
            depth_test: true,
            depth_write: !alpha_blend,
            msaa_mode: 2,
        };
        let mut stack_setup = [0u32; 32];
        let setup_len = encode_turing_pipeline_state_into(pdesc, &mut stack_setup).expect("fit");
        let expected_setup = legacy_turing_pipeline_words(pdesc);
        assert_eq!(&stack_setup[..setup_len], expected_setup.as_slice());

        let cdesc = TuringClearPitchDesc {
            dst_va: 0x0000_0020_4001_0000,
            width: 64,
            height: 64,
            pitch_bytes: 256,
            rgba: [0.25, 0.5, 1.0, 1.0],
        };
        let mut stack_pb = [0u32; 128];
        let pb_len =
            encode_turing_clear_color_pitch_into(cdesc, &stack_setup[..setup_len], &mut stack_pb)
                .expect("clear fit");
        let expected_pb = legacy_turing_clear_pitch_words(cdesc, &expected_setup);
        assert_eq!(&stack_pb[..pb_len], expected_pb.as_slice());
    }
    let mut hdr = [0u32; 32];
    for (i, w) in hdr.iter_mut().enumerate() {
        *w = 0xA000_0000 + (i as u32) * 0x1111;
    }
    for code_len in [0usize, 1, 64, 128, 129, 513] {
        let code: Vec<u8> = (0..code_len).map(|i| (i & 0xFF) as u8).collect();
        let mut stack_blob = [0xEEu8; 4096];
        let written = encode_shader_stage_blob_into(&hdr, &code, &mut stack_blob).expect("blob");
        assert_eq!(
            &stack_blob[..written],
            legacy_shader_stage_blob(&hdr, &code).as_slice()
        );
    }

    let cp = ClearProbeView {
        ok: true,
        width: 64,
        height: 64,
        sem: 99,
        first_rgba: [64, 128, 255, 255],
        want_rgba: [64, 128, 255, 255],
        mismatches: 0,
    };
    out.clear();
    write_nvgpu_3d_clear_probe_json_into(&mut out, &cp);
    assert_eq!(
        out,
        "{\"ok\":true,\"class\":\"0xC597\",\"size\":\"64x64\",\"tic_entries\":2,\"tsc_entries\":2,\"sem\":99,\"first_rgba\":[64,128,255,255],\"want_rgba\":[64,128,255,255],\"mismatches\":0,\"llm_vram_mib\":0}\n"
    );

    let tp = TriangleProbeView {
        ok: true,
        width: 64,
        height: 64,
        sem_vid: 101,
        sem_vb_ubo: 102,
        shaded_px: 1234,
        vb_ubo_diffs: 0,
        corner: [16, 24, 48, 255],
        center: [85, 85, 85, 255],
        near_r: [240, 10, 5, 255],
        near_g: [10, 240, 5, 255],
        near_b: [10, 5, 240, 255],
    };
    out.clear();
    write_nvgpu_3d_triangle_probe_json_into(&mut out, &tp);
    assert_eq!(
        out,
        "{\"ok\":true,\"class\":\"0xC597\",\"compiler\":\"mesa-nak-26.0.1\",\"sm\":75,\"size\":\"64x64\",\"sem_vid\":101,\"sem_vb_ubo\":102,\"shaded_px\":1234,\"vb_ubo_diffs\":0,\"corner\":[16,24,48,255],\"center\":[85,85,85,255],\"near_r\":[240,10,5,255],\"near_g\":[10,240,5,255],\"near_b\":[10,5,240,255],\"llm_vram_mib\":0}\n"
    );

    let wp = WgslProbeView {
        ok: true,
        sem: 105,
        opaque_px: 3600,
        masked_px: 280,
        corner_tl: [0, 0, 0, 0],
        corner_br: [0, 0, 0, 0],
        left: [240, 140, 60, 255],
        right: [40, 200, 220, 255],
    };
    out.clear();
    write_nvgpu_3d_wgsl_probe_json_into(&mut out, &wp);
    assert_eq!(
        out,
        "{\"ok\":true,\"shader\":\"cranpose/rounded_alpha_mask.wgsl\",\"indexed\":true,\"txq_and_bindless_tmu\":true,\"sem\":105,\"opaque_px\":3600,\"masked_px\":280,\"corner_tl\":[0,0,0,0],\"corner_br\":[0,0,0,0],\"left\":[240,140,60,255],\"right\":[40,200,220,255],\"llm_vram_mib\":0}\n"
    );

    // 3. GPU Driver SDK JSON parity (status, probe, reset, and unbound/null variant).
    out.clear();
    write_gpu_driver_sdk_status_json_into(
        &mut out,
        &gpu_sdk,
        gpus.iter().copied(),
        receipts.iter().copied(),
    );
    assert_eq!(out, legacy_gpu_sdk_status_json(&gpu_sdk, &gpus, &receipts));
    let unbound_sdk = GpuDriverSdkStatusView {
        lifecycle: GpuDriverLifecycle::Unbound,
        telemetry: None,
        last_probe: None,
        ..gpu_sdk
    };
    out.clear();
    write_gpu_driver_sdk_status_json_into(
        &mut out,
        &unbound_sdk,
        core::iter::empty(),
        core::iter::empty(),
    );
    assert_eq!(out, legacy_gpu_sdk_status_json(&unbound_sdk, &[], &[]));

    out.clear();
    write_gpu_driver_sdk_probe_json_into(&mut out, 3, probe_summary);
    assert_eq!(
        out,
        format!(
            "{{\"ok\":true,\"probe_runs\":3,\"sdk_version\":{GPU_DRIVER_SDK_VERSION},\"summary\":{}}}\n",
            legacy_probe_summary_json(probe_summary)
        )
    );

    out.clear();
    write_gpu_driver_sdk_reset_json_into(&mut out, 4, GpuDriverLifecycle::Active, &reset_report);
    assert_eq!(
        out,
        format!(
            "{{\"cancelled_fences\":{},\"cancelled_rpcs\":{},\"flr_count\":{},\"iommu_tlb_flushes\":{},\"leaked_dma_bytes\":{},\"leaked_handles\":{},\"leaked_vram_bytes\":{},\"lifecycle\":\"active\",\"new_doorbell\":{},\"new_epoch\":{},\"ok\":true,\"reclaimed_vram_bytes\":{},\"reset_runs\":4,\"sdk_version\":{GPU_DRIVER_SDK_VERSION},\"unmapped_dma_bytes\":{}}}\n",
            reset_report.cancelled_fences,
            reset_report.cancelled_rpcs,
            reset_report.flr_count,
            reset_report.iommu_tlb_flushes,
            reset_report.leaked_dma_bytes,
            reset_report.leaked_handles,
            reset_report.leaked_vram_bytes,
            reset_report.new_doorbell.0,
            reset_report.new_token.epoch(),
            reset_report.reclaimed_vram_bytes,
            reset_report.unmapped_dma_bytes,
        )
    );

    // 4. Shader pack store verification JSON + zero-copy decode_ref round-trip.
    let store = ShaderPackStore::new(0x0123_4567_89AB_CDEF);
    let encoded_store = store.encode().expect("encode store");
    let decoded_ref = ShaderPackStore::decode_ref(&encoded_store).expect("decode_ref");
    assert_eq!(decoded_ref.pinned_compiler_id, 0x0123_4567_89AB_CDEF);
    let mut store_json = String::with_capacity(1024);
    store.write_status_json(Some(0), 0, 0, None, &[], &mut store_json);
    let esp_pack = EspCrnpPackView {
        version: 2,
        sm: 75,
        entries: 18,
        compiler_id: 0x0123_4567_89AB_CDEF,
        pin_aligned: true,
    };
    out.clear();
    write_shader_verify_json_into(&mut out, 2, 2, Some(esp_pack), &store_json);
    assert_eq!(
        out,
        legacy_shader_verify_json(2, 2, Some(esp_pack), &store_json)
    );
    out.clear();
    write_shader_verify_json_into(&mut out, 0, 0, None, "raw \"fallback\"");
    assert_eq!(
        out,
        legacy_shader_verify_json(0, 0, None, "raw \"fallback\"")
    );

    // 5. Audio status JSON parity.
    out.clear();
    write_audio_status_json_into(
        &mut out,
        &audio,
        gaps.iter(),
        test_audio_namer,
        streams.iter().copied(),
    );
    assert_eq!(
        out,
        legacy_audio_status_json(&audio, &gaps, test_audio_namer, &streams)
    );

    // 6. Session-end remote answer / error JSON + waiting_names / update_refs_into / write_status_json_into.
    for (goal, names) in [
        (Goal::PowerOff, &[][..]),
        (Goal::Restart { entry: None }, &["Chrome", "Code \"1\""][..]),
        (
            Goal::Restart {
                entry: Some(0x000A),
            },
            &["Firefox"][..],
        ),
        (
            Goal::Restart {
                entry: Some(0x0001),
            },
            &[][..],
        ),
    ] {
        out.clear();
        write_session_remote_answer_json_into(
            &mut out,
            goal,
            names.is_empty(),
            names.iter().copied(),
        );
        assert_eq!(out, legacy_session_remote_answer_json(goal, names));
    }
    out.clear();
    write_session_error_json_into(&mut out, "busy \"now\"\n");
    assert_eq!(out, "{\"error\":\"busy \\\"now\\\"\\n\",\"ok\":false}\n");

    let mut se = SessionEnd::new();
    se.request(Goal::Restart { entry: None }, Origin::Remote, 1_000_000)
        .expect("request");
    let prog = Program {
        id: 1,
        name: String::from("Browser"),
        way: Way::Request,
        alive_ns: 1_000_000,
        open: true,
        ignores_end: false,
        picture: None,
    };
    let mut se_steps = Vec::new();
    se.update_refs_into(
        1_000_000,
        &[ProgramRef::from(&prog)],
        &Disks::InUse,
        &mut se_steps,
    );
    assert_eq!(se.waiting_names().count(), 1);
    se.write_status_json_into(1_000_000, &mut out);
    assert!(out.contains("\"waiting_for\":[\"Browser\"]"));

    // 7. PCI passthrough ECAM overlap & overflow filter parity.
    let ecam_start = 0xF800_0000u64;
    let ecam_end = 0xF810_0000u64;
    let initial_bars = vec![
        BarMapping {
            guest_addr: PciAddress {
                bus: 0,
                dev: 1,
                func: 0,
            },
            bar_index: Some(0),
            guest_base: 0xF700_0000,
            host_base: 0xFC00_0000,
            size: 0x0100_0000,
            prefetchable: false,
            is_rom: false,
            msix_trap_range: None,
        },
        BarMapping {
            guest_addr: PciAddress {
                bus: 0,
                dev: 1,
                func: 0,
            },
            bar_index: Some(1),
            guest_base: 0xF808_0000,
            host_base: 0xFD00_0000,
            size: 0x0010_0000,
            prefetchable: true,
            is_rom: false,
            msix_trap_range: None,
        },
        BarMapping {
            guest_addr: PciAddress {
                bus: 0,
                dev: 1,
                func: 1,
            },
            bar_index: Some(0),
            guest_base: 0xF810_0000,
            host_base: 0xFE00_0000,
            size: 0x4000,
            prefetchable: false,
            is_rom: false,
            msix_trap_range: None,
        },
        BarMapping {
            guest_addr: PciAddress {
                bus: 0,
                dev: 1,
                func: 2,
            },
            bar_index: Some(0),
            guest_base: u64::MAX - 0xFFF,
            host_base: 0xFF00_0000,
            size: 0x2000,
            prefetchable: false,
            is_rom: false,
            msix_trap_range: None,
        },
    ];
    let expected_bars = legacy_retain_non_ecam(&initial_bars, ecam_start, ecam_end);
    let mut got_bars = initial_bars;
    retain_non_ecam_bar_mappings(&mut got_bars, ecam_start, ecam_end);
    assert_eq!(got_bars.len(), 2);
    assert_eq!(got_bars, expected_bars);
}

#[test]
fn zero_alloc_proof_10k_steady_state_cycles() {
    let SampleFixtures {
        arbiter,
        gpu_sdk,
        gpus,
        receipts,
        probe_summary,
        reset_report,
        audio,
        gaps,
        streams,
    } = sample_fixtures();
    let pdesc = TuringPipelineDesc {
        width: 1920,
        height: 1080,
        alpha_blend: true,
        depth_test: true,
        depth_write: false,
        msaa_mode: 0,
    };
    let cdesc = TuringClearPitchDesc {
        dst_va: 0x20_4000_0000,
        width: 64,
        height: 64,
        pitch_bytes: 256,
        rgba: [0.25, 0.5, 1.0, 1.0],
    };
    let hdr = [0x1234_5678u32; 32];
    let code = [0x90u8; 512];
    let cp = ClearProbeView {
        ok: true,
        width: 64,
        height: 64,
        sem: 7,
        first_rgba: [1, 2, 3, 4],
        want_rgba: [1, 2, 3, 4],
        mismatches: 0,
    };
    let tp = TriangleProbeView {
        ok: true,
        width: 64,
        height: 64,
        sem_vid: 8,
        sem_vb_ubo: 9,
        shaded_px: 1000,
        vb_ubo_diffs: 0,
        corner: [0; 4],
        center: [128; 4],
        near_r: [255, 0, 0, 255],
        near_g: [0, 255, 0, 255],
        near_b: [0, 0, 255, 255],
    };
    let wp = WgslProbeView {
        ok: true,
        sem: 10,
        opaque_px: 3500,
        masked_px: 300,
        corner_tl: [0; 4],
        corner_br: [0; 4],
        left: [240, 140, 60, 255],
        right: [40, 200, 220, 255],
    };
    let esp_pack = EspCrnpPackView {
        version: 2,
        sm: 75,
        entries: 12,
        compiler_id: 42,
        pin_aligned: true,
    };
    let store_json = "{\"magic\":\"CRNSHD01\",\"version\":1}\n";
    let wait_names = ["Chrome", "Terminal"];
    let base_bars = [
        BarMapping {
            guest_addr: PciAddress {
                bus: 0,
                dev: 1,
                func: 0,
            },
            bar_index: Some(0),
            guest_base: 0xF700_0000,
            host_base: 0xFC00_0000,
            size: 0x0100_0000,
            prefetchable: false,
            is_rom: false,
            msix_trap_range: None,
        },
        BarMapping {
            guest_addr: PciAddress {
                bus: 0,
                dev: 1,
                func: 0,
            },
            bar_index: Some(1),
            guest_base: 0xF802_0000,
            host_base: 0xFD00_0000,
            size: 0x4000,
            prefetchable: true,
            is_rom: false,
            msix_trap_range: None,
        },
    ];

    let mut out = String::with_capacity(4096);
    let mut setup_pb = [0u32; 32];
    let mut clear_pb = [0u32; 128];
    let mut stage_blob = [0u8; 4096];
    let mut bars_scratch = Vec::with_capacity(8);

    let (allocs, reallocs, bytes) = measure_allocs(|| {
        for _ in 0..10_000 {
            out.clear();
            write_vram_arbiter_status_json_into(&mut out, &arbiter);
            black_box(out.as_str());

            let slen = encode_turing_pipeline_state_into(pdesc, &mut setup_pb).unwrap_or(0);
            let plen =
                encode_turing_clear_color_pitch_into(cdesc, &setup_pb[..slen], &mut clear_pb)
                    .unwrap_or(0);
            black_box(&clear_pb[..plen]);
            let blen = encode_shader_stage_blob_into(&hdr, &code, &mut stage_blob).unwrap_or(0);
            black_box(&stage_blob[..blen]);

            out.clear();
            write_nvgpu_3d_clear_probe_json_into(&mut out, &cp);
            out.clear();
            write_nvgpu_3d_triangle_probe_json_into(&mut out, &tp);
            out.clear();
            write_nvgpu_3d_wgsl_probe_json_into(&mut out, &wp);

            out.clear();
            write_gpu_driver_sdk_status_json_into(
                &mut out,
                &gpu_sdk,
                gpus.iter().copied(),
                receipts.iter().copied(),
            );
            out.clear();
            write_gpu_driver_sdk_probe_json_into(&mut out, 2, probe_summary);
            out.clear();
            write_gpu_driver_sdk_reset_json_into(
                &mut out,
                1,
                GpuDriverLifecycle::Active,
                &reset_report,
            );

            out.clear();
            write_shader_verify_json_into(&mut out, 2, 2, Some(esp_pack), store_json);

            out.clear();
            write_audio_status_json_into(
                &mut out,
                &audio,
                gaps.iter(),
                test_audio_namer,
                streams.iter().copied(),
            );

            out.clear();
            write_session_remote_answer_json_into(
                &mut out,
                Goal::Restart {
                    entry: Some(0x0002),
                },
                false,
                wait_names.iter().copied(),
            );
            out.clear();
            write_session_error_json_into(&mut out, "active restart");

            bars_scratch.clear();
            bars_scratch.extend_from_slice(&base_bars);
            retain_non_ecam_bar_mappings(&mut bars_scratch, 0xF800_0000, 0xF810_0000);
            black_box(bars_scratch.len());
        }
    });
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "expected strictly 0 steady-state allocations across 10,000 multi-subsystem cycles"
    );
}

#[test]
fn adversarial_malformed_probes_600_plus_zero_panics() {
    let mut rng = XorShift64(0xDEAD_BEEF_1960_CAFEu64);
    let SampleFixtures {
        arbiter: base_arbiter,
        gpu_sdk: base_sdk,
        audio: base_audio,
        ..
    } = sample_fixtures();
    let mut out = String::with_capacity(4096);

    // 150 adversarial VRAM arbiter + GPU SDK control-char / extreme u64 probes.
    for case in 0..150 {
        let mut raw = String::new();
        for _ in 0..(1 + (rng.next() as usize % 32)) {
            raw.push(char::from((rng.next() & 0x7F) as u8));
        }
        let mut arb = base_arbiter;
        arb.mode = &raw;
        arb.backend = &raw;
        arb.gop_scratch_va = if case % 3 == 0 { u64::MAX } else { rng.next() };
        arb.arena_free_mib = rng.next();
        out.clear();
        write_vram_arbiter_status_json_into(&mut out, &arb);
        assert_eq!(out, legacy_vram_arbiter_status_json(&arb));

        let gpus = [PciDisplayControllerView {
            bus: (rng.next() & 0xFF) as u8,
            dev: (rng.next() & 0x1F) as u8,
            func: (rng.next() & 0xFF) as u8,
            vendor_id: (rng.next() & 0xFFFF) as u16,
            device_id: (rng.next() & 0xFFFF) as u16,
            subclass: (rng.next() & 0xFF) as u8,
            class_name: &raw,
        }];
        let rcpts = [GpuReceiptView {
            id: rng.next(),
            lifecycle: &raw,
            action: &raw,
            detail: &raw,
        }];
        out.clear();
        write_gpu_driver_sdk_status_json_into(&mut out, &base_sdk, gpus, rcpts);
        assert_eq!(out, legacy_gpu_sdk_status_json(&base_sdk, &gpus, &rcpts));
    }

    // 150 adversarial Turing 3D undersized / overflow / odd-length SASS probes.
    let hdr = [0xFFFF_FFFFu32; 32];
    for case in 0..150 {
        let pdesc = TuringPipelineDesc {
            width: (rng.next() & 0xFFFFF) as u32,
            height: (rng.next() & 0xFFFFF) as u32,
            alpha_blend: case % 2 == 0,
            depth_test: case % 3 == 0,
            depth_write: case % 5 == 0,
            msaa_mode: rng.next() as u32,
        };
        let cap = case % 30;
        let mut small_buf = vec![0u32; cap];
        let need = if pdesc.alpha_blend { 26 } else { 23 };
        let res = encode_turing_pipeline_state_into(pdesc, &mut small_buf);
        if cap < need {
            assert_eq!(res, None);
        } else {
            assert_eq!(res, Some(need));
            assert_eq!(
                &small_buf[..need],
                legacy_turing_pipeline_words(pdesc).as_slice()
            );
        }

        let code_len = case * 3;
        let code = vec![(case & 0xFF) as u8; code_len];
        let mut too_small = vec![0u8; 127 + (case % 64)];
        assert_eq!(
            encode_shader_stage_blob_into(&hdr, &code, &mut too_small),
            None
        );

        let cdesc = TuringClearPitchDesc {
            dst_va: rng.next(),
            width: rng.next() as u32,
            height: rng.next() as u32,
            pitch_bytes: rng.next() as u32,
            rgba: [f32::NAN, f32::INFINITY, -0.0, 1.0],
        };
        let mut short_pb = vec![0u32; case % 28];
        assert_eq!(
            encode_turing_clear_color_pitch_into(cdesc, &[], &mut short_pb),
            None
        );
    }

    // 150 adversarial PCI passthrough ECAM overlap & u64 wraparound BAR probes.
    let mut bars = Vec::with_capacity(8);
    for _ in 0..150 {
        bars.clear();
        for idx in 0..6u8 {
            let base = match rng.next() % 5 {
                0 => u64::MAX - 0x100,
                1 => 0xF800_0000u64.saturating_sub(0x1000 * (u64::from(idx) + 1)),
                2 => 0xF800_0000u64 + 0x1000 * u64::from(idx),
                3 => 0xF810_0000u64,
                _ => rng.next() & !0xFFF,
            };
            let size = 1u64 << (12 + (rng.next() % 16));
            bars.push(BarMapping {
                guest_addr: PciAddress {
                    bus: 0,
                    dev: 1,
                    func: idx & 3,
                },
                bar_index: Some(idx),
                guest_base: base,
                host_base: base,
                size,
                prefetchable: idx % 2 == 0,
                is_rom: false,
                msix_trap_range: None,
            });
        }
        let expected = legacy_retain_non_ecam(&bars, 0xF800_0000, 0xF810_0000);
        retain_non_ecam_bar_mappings(&mut bars, 0xF800_0000, 0xF810_0000);
        assert_eq!(bars, expected);
    }

    // 160 adversarial Audio i64::MIN/MAX + malformed shader-store + session-end probes.
    for case in 0..160 {
        let mut text = String::new();
        for _ in 0..(1 + (rng.next() as usize % 24)) {
            text.push(char::from((rng.next() & 0x7F) as u8));
        }
        let mut aud = base_audio;
        aud.hda_summary = &text;
        aud.start_ahead = match case % 4 {
            0 => None,
            1 => Some(i64::MIN),
            2 => Some(i64::MAX),
            _ => Some(-(case as i64)),
        };
        let first_src = Some(GapSource {
            owner: Source::Process(rng.next()),
            cause: if case % 2 == 0 {
                Some(Cause::DeviceEmpty)
            } else {
                None
            },
            queued_frames: case,
            since_packet_ns: Some(rng.next()),
            pause_ns: if case % 3 == 0 {
                Some(rng.next())
            } else {
                None
            },
        });
        let gaps = [Gap {
            number: case as u64,
            moment: Moment {
                now: rng.next(),
                since_step_ns: Some(rng.next()),
                lead: Some(case),
                device_ahead: aud.start_ahead,
            },
            sources: core::array::from_fn(|i| if i == 0 { first_src } else { None }),
        }];
        out.clear();
        write_audio_status_json_into(
            &mut out,
            &aud,
            gaps.iter(),
            test_audio_namer,
            core::iter::empty(),
        );
        assert_eq!(
            out,
            legacy_audio_status_json(&aud, &gaps, test_audio_namer, &[])
        );

        out.clear();
        write_shader_verify_json_into(&mut out, case % 3, case % 2, None, &text);
        assert_eq!(
            out,
            legacy_shader_verify_json(case % 3, case % 2, None, &text)
        );

        let goal = match case % 3 {
            0 => Goal::PowerOff,
            1 => Goal::Restart { entry: None },
            _ => Goal::Restart {
                entry: Some((rng.next() & 0xFFFF) as u16),
            },
        };
        let names = [text.as_str()];
        out.clear();
        write_session_remote_answer_json_into(&mut out, goal, false, names);
        assert_eq!(out, legacy_session_remote_answer_json(goal, &names));
    }
}

#[test]
fn paired_abab_hotpath_benchmark() {
    let SampleFixtures {
        arbiter,
        gpu_sdk,
        gpus,
        receipts,
        audio,
        gaps,
        streams,
        ..
    } = sample_fixtures();
    let pdesc = TuringPipelineDesc {
        width: 1920,
        height: 1080,
        alpha_blend: true,
        depth_test: true,
        depth_write: false,
        msaa_mode: 0,
    };
    let cdesc = TuringClearPitchDesc {
        dst_va: 0x0000_0020_4001_0000,
        width: 256,
        height: 256,
        pitch_bytes: 1024,
        rgba: [0.25, 0.5, 0.75, 1.0],
    };
    let hdr = [0x1122_3344u32; 32];
    let code = [0x5Au8; 1024];
    let esp_pack = EspCrnpPackView {
        version: 2,
        sm: 75,
        entries: 16,
        compiler_id: 0x0123_4567_89AB_CDEF,
        pin_aligned: true,
    };
    let store_json = "{\"magic\":\"CRNSHD01\",\"version\":1,\"generation\":4,\"matrix\":[]}\n";
    let wait_names = ["Chrome", "Code", "Terminal"];
    let bars_template = vec![
        BarMapping {
            guest_addr: PciAddress {
                bus: 0,
                dev: 1,
                func: 0,
            },
            bar_index: Some(0),
            guest_base: 0xF700_0000,
            host_base: 0xFC00_0000,
            size: 0x0100_0000,
            prefetchable: false,
            is_rom: false,
            msix_trap_range: None,
        },
        BarMapping {
            guest_addr: PciAddress {
                bus: 0,
                dev: 1,
                func: 0,
            },
            bar_index: Some(1),
            guest_base: 0xF802_0000,
            host_base: 0xFD00_0000,
            size: 0x4000,
            prefetchable: true,
            is_rom: false,
            msix_trap_range: None,
        },
        BarMapping {
            guest_addr: PciAddress {
                bus: 0,
                dev: 1,
                func: 1,
            },
            bar_index: Some(0),
            guest_base: 0xF820_0000,
            host_base: 0xFE00_0000,
            size: 0x4000,
            prefetchable: false,
            is_rom: false,
            msix_trap_range: None,
        },
    ];

    let arb_iters = 20_000usize;
    let d3d_iters = 20_000usize;
    let sdk_iters = 10_000usize;
    let aud_iters = 10_000usize;
    let aux_iters = 10_000usize;

    let run_arb_legacy = || -> (u128, usize, usize) {
        let mut sink = 0usize;
        let t0 = Instant::now();
        let (a, r, bytes) = measure_allocs(|| {
            for _ in 0..arb_iters {
                let s = black_box(legacy_vram_arbiter_status_json(black_box(&arbiter)));
                sink ^= s.len();
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, bytes)
    };
    let run_arb_opt = || -> (u128, usize, usize) {
        let mut out = String::with_capacity(1024);
        let mut sink = 0usize;
        let t0 = Instant::now();
        let (a, r, bytes) = measure_allocs(|| {
            for _ in 0..arb_iters {
                out.clear();
                write_vram_arbiter_status_json_into(&mut out, black_box(&arbiter));
                black_box(out.as_str());
                sink ^= out.len();
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, bytes)
    };

    let run_d3d_legacy = || -> (u128, usize, usize) {
        let mut sink = 0usize;
        let t0 = Instant::now();
        let (a, r, bytes) = measure_allocs(|| {
            for _ in 0..d3d_iters {
                let setup = black_box(legacy_turing_pipeline_words(black_box(pdesc)));
                let pb = black_box(legacy_turing_clear_pitch_words(black_box(cdesc), &setup));
                let blob = black_box(legacy_shader_stage_blob(black_box(&hdr), black_box(&code)));
                sink ^= pb.len() ^ blob.len();
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, bytes)
    };
    let run_d3d_opt = || -> (u128, usize, usize) {
        let mut setup = [0u32; 32];
        let mut pb = [0u32; 128];
        let mut blob = [0u8; 4096];
        let slen = encode_turing_pipeline_state_into(pdesc, &mut setup).unwrap();
        let _ = encode_turing_clear_color_pitch_into(cdesc, &setup[..slen], &mut pb);
        let _ = encode_shader_stage_blob_into(&hdr, &code, &mut blob);
        let mut sink = 0usize;
        let t0 = Instant::now();
        let (a, r, bytes) = measure_allocs(|| {
            for _ in 0..d3d_iters {
                let slen = encode_turing_pipeline_state_into(black_box(pdesc), &mut setup).unwrap();
                let plen =
                    encode_turing_clear_color_pitch_into(black_box(cdesc), &setup[..slen], &mut pb)
                        .unwrap();
                let blen =
                    encode_shader_stage_blob_into(black_box(&hdr), black_box(&code), &mut blob)
                        .unwrap();
                black_box(&pb[..plen]);
                black_box(&blob[..blen]);
                sink ^= plen ^ blen;
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, bytes)
    };

    let run_sdk_legacy = || -> (u128, usize, usize) {
        let mut sink = 0usize;
        let t0 = Instant::now();
        let (a, r, bytes) = measure_allocs(|| {
            for _ in 0..sdk_iters {
                let s = black_box(legacy_gpu_sdk_status_json(
                    black_box(&gpu_sdk),
                    black_box(&gpus),
                    black_box(&receipts),
                ));
                sink ^= s.len();
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, bytes)
    };
    let run_sdk_opt = || -> (u128, usize, usize) {
        let mut out = String::with_capacity(2048);
        let mut sink = 0usize;
        let t0 = Instant::now();
        let (a, r, bytes) = measure_allocs(|| {
            for _ in 0..sdk_iters {
                out.clear();
                write_gpu_driver_sdk_status_json_into(
                    &mut out,
                    black_box(&gpu_sdk),
                    gpus.iter().copied(),
                    receipts.iter().copied(),
                );
                black_box(out.as_str());
                sink ^= out.len();
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, bytes)
    };

    let run_aud_legacy = || -> (u128, usize, usize) {
        let mut sink = 0usize;
        let t0 = Instant::now();
        let (a, r, bytes) = measure_allocs(|| {
            for _ in 0..aud_iters {
                let s = black_box(legacy_audio_status_json(
                    black_box(&audio),
                    black_box(&gaps),
                    test_audio_namer,
                    black_box(&streams),
                ));
                sink ^= s.len();
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, bytes)
    };
    let run_aud_opt = || -> (u128, usize, usize) {
        let mut out = String::with_capacity(2048);
        let mut sink = 0usize;
        let t0 = Instant::now();
        let (a, r, bytes) = measure_allocs(|| {
            for _ in 0..aud_iters {
                out.clear();
                write_audio_status_json_into(
                    &mut out,
                    black_box(&audio),
                    gaps.iter(),
                    test_audio_namer,
                    streams.iter().copied(),
                );
                black_box(out.as_str());
                sink ^= out.len();
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, bytes)
    };

    let run_aux_legacy = || -> (u128, usize, usize) {
        let mut sink = 0usize;
        let t0 = Instant::now();
        let (a, r, bytes) = measure_allocs(|| {
            for _ in 0..aux_iters {
                let sh = black_box(legacy_shader_verify_json(
                    2,
                    2,
                    Some(esp_pack),
                    black_box(store_json),
                ));
                let se = black_box(legacy_session_remote_answer_json(
                    Goal::Restart {
                        entry: Some(0x0001),
                    },
                    black_box(&wait_names),
                ));
                let bars = black_box(legacy_retain_non_ecam(
                    black_box(&bars_template),
                    0xF800_0000,
                    0xF810_0000,
                ));
                sink ^= sh.len() ^ se.len() ^ bars.len();
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, bytes)
    };
    let run_aux_opt = || -> (u128, usize, usize) {
        let mut out = String::with_capacity(1024);
        let mut bars = Vec::with_capacity(8);
        let mut sink = 0usize;
        let t0 = Instant::now();
        let (a, r, bytes) = measure_allocs(|| {
            for _ in 0..aux_iters {
                out.clear();
                write_shader_verify_json_into(
                    &mut out,
                    2,
                    2,
                    Some(esp_pack),
                    black_box(store_json),
                );
                black_box(out.as_str());
                sink ^= out.len();
                out.clear();
                write_session_remote_answer_json_into(
                    &mut out,
                    Goal::Restart {
                        entry: Some(0x0001),
                    },
                    false,
                    wait_names.iter().copied(),
                );
                black_box(out.as_str());
                sink ^= out.len();
                bars.clear();
                bars.extend_from_slice(black_box(&bars_template));
                retain_non_ecam_bar_mappings(&mut bars, 0xF800_0000, 0xF810_0000);
                black_box(bars.as_slice());
                sink ^= bars.len();
            }
        });
        black_box(sink);
        (t0.elapsed().as_micros(), a + r, bytes)
    };

    let arb_a1 = run_arb_legacy();
    let arb_b1 = run_arb_opt();
    let arb_a2 = run_arb_legacy();
    let arb_b2 = run_arb_opt();

    let d3d_a1 = run_d3d_legacy();
    let d3d_b1 = run_d3d_opt();
    let d3d_a2 = run_d3d_legacy();
    let d3d_b2 = run_d3d_opt();

    let sdk_a1 = run_sdk_legacy();
    let sdk_b1 = run_sdk_opt();
    let sdk_a2 = run_sdk_legacy();
    let sdk_b2 = run_sdk_opt();

    let aud_a1 = run_aud_legacy();
    let aud_b1 = run_aud_opt();
    let aud_a2 = run_aud_legacy();
    let aud_b2 = run_aud_opt();

    let aux_a1 = run_aux_legacy();
    let aux_b1 = run_aux_opt();
    let aux_a2 = run_aux_legacy();
    let aux_b2 = run_aux_opt();

    let report = |label: &str,
                  a1: (u128, usize, usize),
                  b1: (u128, usize, usize),
                  a2: (u128, usize, usize),
                  b2: (u128, usize, usize)| {
        let a_us = (a1.0 + a2.0) as f64 / 2.0;
        let b_us = ((b1.0 + b2.0) as f64 / 2.0).max(1.0);
        println!(
            "[ABAB {label}] legacy=({}us, {}us; {} allocs, {} B) opt=({}us, {}us; {} allocs, {} B) speedup={:.2}x",
            a1.0,
            a2.0,
            a1.1,
            a1.2,
            b1.0,
            b2.0,
            b1.1,
            b1.2,
            a_us / b_us
        );
        assert_eq!(b1.1, 0, "{label} opt B1 must allocate 0");
        assert_eq!(b2.1, 0, "{label} opt B2 must allocate 0");
        assert!(a1.1 > 0, "{label} legacy must allocate");
    };

    report("vram_arbiter_status_20k", arb_a1, arb_b1, arb_a2, arb_b2);
    report("nvgpu_3d_clear_stage_20k", d3d_a1, d3d_b1, d3d_a2, d3d_b2);
    report("gpu_driver_sdk_status_10k", sdk_a1, sdk_b1, sdk_a2, sdk_b2);
    report(
        "audio_status_gaps_streams_10k",
        aud_a1,
        aud_b1,
        aud_a2,
        aud_b2,
    );
    report("shader_session_pcipt_10k", aux_a1, aux_b1, aux_a2, aux_b2);
}
