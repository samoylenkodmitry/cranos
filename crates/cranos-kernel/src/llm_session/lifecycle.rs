use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_llm::{InferenceState, LoopCdMode, Model, ParallelRunner, RouteCrackEngine, Sampler};
use cranos_runtime::kernel_desk_winhost_llmsess_hotpath::DflashAdaptiveState;
use cranos_runtime::model_load::UploadPriority;
use cranos_runtime::power_policy::ModelPace;

use crate::cpu;
use crate::kprintln;
use crate::llm_worker::{CpuApReclaim, LlmCpuTeam, alloc_free_aps, plan_cpu_pool_budget};
use crate::nvgpu_card::{SharedCardLeaveJob, SharedCardOpenJob};
use crate::nvgpu_llm::UploadStep;
use crate::smp;
use crate::tools;

use super::compute::Compute;
use super::failed_upload::retire_failed_upload;
use super::prompt::Prompt;
use super::types::*;

impl LlmSession {
    /// Parses a GGUF buffer already resident in physical RAM. Safe to run on a dedicated AP core
    /// because it performs only read-only parsing and heap allocation without touching kernel globals.
    ///
    /// # Safety
    /// `phys_addr..phys_addr+size` must remain mapped and immutable for `'static`.
    pub unsafe fn parse_from_phys(
        phys_addr: u64,
        size: u64,
        max_seq_len: usize,
    ) -> Result<ParsedModel, &'static str> {
        let t0 = cpu::now_nanos();
        let bytes: &'static [u8] =
            unsafe { core::slice::from_raw_parts(phys_addr as *const u8, size as usize) };
        let model = Model::load(bytes, max_seq_len)?;
        let dense_kv_elements = model.dense_kv_elements()?;
        // Non-dense models (Qwen4Exp, Inkling2) build their heap state completely off Core 0.
        let state = if dense_kv_elements == 0 {
            Some(Box::new(model.new_state()))
        } else {
            None
        };
        let parse_ms = cpu::now_nanos().saturating_sub(t0) / 1_000_000;
        Ok(ParsedModel {
            model: Box::new(model),
            state,
            dense_kv_elements,
            parse_ms,
        })
    }

    /// Completes session activation from a previously parsed model, initialized state, and GPU
    /// upload outcome without blocking Core 0 on weight upload or synchronous CPU parity passes.
    pub fn from_parts(
        model: Box<Model<'static>>,
        state: Box<InferenceState>,
        parse_ms: u64,
        profile: cranos_runtime::boot_profile::BootProfile,
        compute: Compute,
    ) -> Result<Self, &'static str> {
        let all_phys = smp::physical_cores().min(smp::online_cores()).max(1);
        let prefill_workers = if model.config.is_moe && all_phys > 8 {
            8
        } else {
            all_phys
        };
        let decode_workers = if model.config.is_moe && all_phys > 8 {
            8
        } else {
            all_phys
        };

        let routecrack = if model.supports_batched_spec() {
            let heavy_moe = model.config.total_weight_bytes > 35 * 1024 * 1024 * 1024;
            Some(RouteCrackEngine::new(heavy_moe))
        } else {
            None
        };

        let inference = InferenceInfo {
            supports_tools: model.tokenizer.supports_any_tools(),
            compute,
        };
        let gpu_active = inference.gpu_attached();
        cranos_runtime::boot_profile::enforce_fallback_policy(
            profile,
            gpu_active,
            compute.cpu_reason(),
        )?;

        // In hybrid GPU+CPU MoE offload (qwen4exp), CPU runs at ~45% duty cycle on cold routed
        // experts; engaging both Zen 2 CCDs (16 cores) unlocks both Infinity Fabric read links.
        let decode_workers = if gpu_active && model.qwen4exp().is_some() {
            all_phys
        } else {
            decode_workers
        };

        kprintln!(
            "[llm] Loaded {} ({}) in {}ms: {}P/{}L dim={} ffn={} experts={}/{} heads={}/{} ctx={} bytes/tok={}MiB prefill={}c decode={}c rc2={} tools={} gpu={}",
            model.config.name,
            model.config.arch,
            parse_ms,
            model.config.n_layers,
            model.config.n_logical_layers,
            model.config.embed_dim,
            model.config.ffn_dim,
            model.config.n_experts_used,
            model.config.n_experts,
            model.config.n_heads,
            model.config.n_kv_heads,
            model.config.max_seq_len,
            model.bytes_per_token() / (1024 * 1024),
            prefill_workers,
            decode_workers,
            routecrack.is_some(),
            inference.supports_tools,
            gpu_active,
        );

        let max_seq_len = model.config.max_seq_len;
        Ok(Self {
            model,
            state: Some(state),
            cpu_state_dirty: false,
            cpu_team: None,
            inflight_kind: None,
            inflight_gpu: None,
            cpu_reclaim: None,
            compute_pool_claim: None,
            pace: ModelPace::default(),
            cancelling: None,
            bg_gpu_reupload: None,
            shared_gpu_faulted: false,
            pending_gpu_kv_rebuild: false,
            waiting_busy_cores: false,
            active_api_conn: None,
            prefill_runner: SmpRunner::new(prefill_workers),
            decode_runner: SmpRunner::new(decode_workers),
            routecrack,
            draft_buf: Vec::with_capacity(8),
            verify_batch: Vec::with_capacity(16),
            committed_buf: Vec::with_capacity(8),
            kv_tokens: Vec::with_capacity(max_seq_len),
            active_thinking: false,
            active_loopcd: LoopCdMode::Off,
            active_tools: false,
            active_tools_rev: 0,
            prefill_kv_base: 0,
            prefill_is_tool: false,
            stream_mode: InklingStreamMode::Text,
            header_buf: String::new(),
            tool_name: String::new(),
            tool_json_buf: String::new(),
            xml_json_buf: String::new(),
            pending_tool_call: None,
            pending_build: None,
            external_tools: false,
            emitted_tool_calls: Vec::new(),
            emitted_tc_count: 0,
            tool_call_seq: 1,
            hit_length: false,
            hit_stop_seq: false,
            inference,
            gpu_greedy_tok: None,
            qwen4_spec_logits: Vec::new(),
            df2: DflashAdaptiveState::default(),
            sampler: Sampler::chat(cpu::now_nanos()),
            decode_byte_buf: Vec::with_capacity(64),
            utf8_pending: Vec::with_capacity(16),
            phase: SessionPhase::Idle,
            prompt: Prompt::default(),
            profile,
            generated_tokens: Vec::with_capacity(256),
            max_gen_tokens: 256,
            next_token: 0,
            t_start_ns: 0,
            t_decode_start_ns: 0,
            metrics: PerfMetrics::default(),
            parse_ms,
        })
    }

    /// Parses a GGUF buffer already resident in 1 GiB huge-page physical RAM.
    ///
    /// # Safety
    /// `phys_addr..phys_addr+size` must remain mapped and immutable for `'static`.
    pub unsafe fn load_from_phys_with_profile(
        phys_addr: u64,
        size: u64,
        max_seq_len: usize,
        profile: cranos_runtime::boot_profile::BootProfile,
    ) -> Result<Self, &'static str> {
        let parsed = unsafe { Self::parse_from_phys(phys_addr, size, max_seq_len)? };
        let state = match parsed.state {
            Some(st) => st,
            None => Box::new(parsed.model.new_state_with_dense_kv(|elements| {
                let cache = unsafe { crate::mem::reserve_dense_kv(elements)? };
                kprintln!(
                    "[llm] Dense KV cache in model arena: {} bytes",
                    core::mem::size_of_val(cache)
                );
                Ok(cache)
            })?),
        };
        let compute = match begin_gpu_upload_for_model(&parsed.model, profile) {
            InitialGpuUpload::Immediate(c) => c,
            InitialGpuUpload::Job(mut job) => {
                let outcome = loop {
                    match job.step(&parsed.model, 50_000_000) {
                        Ok(UploadStep::Pending { .. }) => crate::fb::pump_live_mid_inference(),
                        Ok(UploadStep::Done(ok)) => break Ok(ok),
                        Err(e) => break Err(e),
                    }
                };
                compute_from_upload_result(outcome)
            }
        };
        Self::from_parts(parsed.model, state, parsed.parse_ms, profile, compute)
    }

    pub fn model_name(&self) -> &str {
        &self.model.config.name
    }

    pub fn model_arch(&self) -> &str {
        &self.model.config.arch
    }

    pub fn model_size_mib(&self) -> u64 {
        self.model.config.total_weight_bytes / (1024 * 1024)
    }

    pub fn is_looped(&self) -> bool {
        self.model.config.is_looped
    }

    pub fn is_moe(&self) -> bool {
        self.model.config.is_moe
    }

    pub fn inference(&self) -> InferenceInfo {
        self.inference
    }

    pub fn backend(&self) -> &'static str {
        self.inference.current().0
    }

    pub fn supports_tools(&self) -> bool {
        self.inference.supports_tools
    }

    pub fn logical_layers(&self) -> usize {
        self.model.config.n_logical_layers
    }

    pub fn physical_layers(&self) -> usize {
        self.model.config.n_layers
    }

    pub fn experts_info(&self) -> (usize, usize) {
        (
            self.model.config.n_experts_used,
            self.model.config.n_experts,
        )
    }

    pub fn has_routecrack(&self) -> bool {
        self.routecrack.is_some()
    }

    pub fn cycle_loopcd_mode(&mut self) -> LoopCdMode {
        let state = self.state_mut();
        let next = match state.loopcd_mode() {
            LoopCdMode::Off => LoopCdMode::hidden_default(),
            LoopCdMode::Hidden { .. } => LoopCdMode::logits_adaptive_default(),
            _ => LoopCdMode::Off,
        };
        state.set_loopcd_mode(next);
        next
    }

    pub fn set_active_api_conn(&mut self, conn_idx: Option<usize>) {
        self.active_api_conn = conn_idx;
    }

    /// Returns `true` while an off-BSP AP worker team is actively executing a CPU step.
    pub fn has_inflight_cpu_job(&self) -> bool {
        self.inflight_kind.is_some()
    }

    /// Returns `true` when CPU inference is forced onto Core 0 because zero spare APs are free.
    pub fn is_waiting_on_busy_cores(&self) -> bool {
        self.waiting_busy_cores && self.is_busy()
    }

    /// Returns `true` when background GPU weight re-upload can make immediate progress on Core 0
    /// without violating "windows go first" or compute pause.
    pub fn wants_bg_upload_poll(&self) -> bool {
        let Some(ref bg) = self.bg_gpu_reupload else {
            return false;
        };
        if let BgGpuReupload::OpeningCard(job) = bg {
            return job.is_leaving() || job.wants_immediate_poll();
        }
        if matches!(bg, BgGpuReupload::MappingWindow) {
            return false;
        }
        let priority = if self.is_busy() {
            UploadPriority::Foreground
        } else {
            UploadPriority::Background
        };
        let paused = crate::nvgpu_exec::is_compute_paused();
        !paused
            && !priority.should_yield(
                cpu::now_nanos(),
                crate::gpu_bridge::last_venus_present_ns(),
                paused,
            )
    }

    pub(super) fn can_proactively_attach_gpu(&self) -> bool {
        if self.profile.backend == cranos_runtime::boot_profile::PreferredBackend::Cpu
            || crate::nvgpu_llm::is_active()
            || !matches!(
                self.inference.compute,
                Compute::Gpu | Compute::Released | Compute::Unavailable
            )
        {
            return false;
        }
        let native_ok = crate::nvgpu_exec::is_compute_ready()
            && !crate::iommu::is_gpu_assigned()
            && crate::gpu_bridge::desktop_status() == crate::gpu_status::GpuStatus::Native
            && crate::nvgpu_exec::with_compute(|st| Ok(st.model_arena_empty())).unwrap_or(false);
        if native_ok {
            return true;
        }
        if !self.shared_gpu_faulted && crate::nvgpu_exec::is_shared_compute_ready() {
            return crate::nvgpu_exec::with_compute(|st| Ok(st.model_arena_empty()))
                .unwrap_or(false);
        }
        !self.shared_gpu_faulted
            && !crate::nvgpu_exec::is_compute_ready()
            && crate::gpu_bridge::is_card_service_ready()
            && !crate::nvgpu_card::is_shared_card_unsupported()
    }

    pub(super) fn reap_cancelling(&mut self) {
        if let Some(team) = self.cancelling.take() {
            match team.try_finish_shutdown() {
                Ok(state) => {
                    if let Some(state) = state {
                        self.state = Some(state);
                    }
                }
                Err(still_running) => self.cancelling = Some(still_running),
            }
        }
    }

    pub(super) fn retire_cpu_team_nonblocking(&mut self) {
        self.cpu_reclaim = None;
        self.inflight_kind = None;
        if let Some(mut team) = self.cpu_team.take() {
            team.request_shutdown();
            match team.try_finish_shutdown() {
                Ok(state) => {
                    if let Some(state) = state {
                        self.state = Some(state);
                    }
                }
                Err(still_running) => {
                    if let Some(prev) = self.cancelling.take()
                        && let Some(state) = prev.shutdown_and_join()
                    {
                        self.state = Some(state);
                    }
                    self.cancelling = Some(still_running);
                }
            }
        }
    }

    pub(super) fn install_cpu_team(&mut self, handles: Vec<smp::ApHandle>) -> CpuTeamReady {
        let model_ptr: *const Model<'static> = &*self.model;
        match unsafe { LlmCpuTeam::spawn_with_handles(model_ptr, handles) } {
            Some(team) => {
                self.cpu_team = Some(team);
                CpuTeamReady::Ready
            }
            None => CpuTeamReady::FallbackBsp,
        }
    }

    pub(super) fn ensure_cpu_team_for_step(&mut self, desired_workers: usize) -> CpuTeamReady {
        let audio = crate::hda::is_playing();
        if let Some(team) = self.cpu_team.as_ref() {
            let held = team.workers();
            let avail_now = smp::available_dedicated_aps();
            let pool_cap_other = crate::svm_smp::shared_pool_capacity_aps();
            let pool_now = pool_cap_other.saturating_sub(avail_now);
            let total_cap = pool_cap_other.saturating_add(held);
            let free_if_released = avail_now.saturating_add(held);
            let fair = cranos_runtime::llm_worker::choose_cpu_worker_budget_with_pool(
                desired_workers,
                free_if_released,
                total_cap,
                audio,
            );
            let target_pool_keep = (total_cap / 3).clamp(1, 4);
            let pool_starved = pool_now > 0
                && avail_now == 0
                && pool_now < target_pool_keep
                && held > total_cap.saturating_sub(target_pool_keep);
            if held > fair.workers || pool_starved {
                self.retire_cpu_team_nonblocking();
                return CpuTeamReady::Pending;
            }
            return CpuTeamReady::Ready;
        }
        if let Some(reclaim) = self.cpu_reclaim.as_mut() {
            let Some(handles) = reclaim.poll() else {
                return CpuTeamReady::Pending;
            };
            self.cpu_reclaim = None;
            return self.install_cpu_team(handles);
        }
        let budget = plan_cpu_pool_budget(desired_workers, audio);
        if budget.workers == 0 {
            return CpuTeamReady::FallbackBsp;
        }
        if budget.reclaim_needed == 0 {
            let handles = alloc_free_aps(budget.workers);
            return self.install_cpu_team(handles);
        }
        let mut reclaim = CpuApReclaim::start(budget.workers, budget.reclaim_needed);
        if let Some(handles) = reclaim.poll() {
            return self.install_cpu_team(handles);
        }
        self.cpu_reclaim = Some(reclaim);
        CpuTeamReady::Pending
    }

    pub(super) fn advance_bg_gpu_reupload(&mut self, priority: UploadPriority) {
        if crate::nvgpu_exec::is_shared_compute_lost() {
            crate::nvgpu_llm::detach_active_for_async_unload();
            let leave_job = crate::nvgpu_exec::begin_teardown_shared();
            self.bg_gpu_reupload = leave_job.map(BgGpuReupload::LeavingLostCard);
            self.shared_gpu_faulted = true;
            if self.inference.compute == Compute::Gpu {
                self.inference.compute = Compute::Released;
                if !self.kv_tokens.is_empty() {
                    self.pending_gpu_kv_rebuild = true;
                }
                crate::net::set_active_model(Some(self));
            }
        }
        if self.inflight_kind.is_some() || self.cancelling.is_some() {
            return;
        }

        let now = cpu::now_nanos();
        let paused = crate::nvgpu_exec::is_compute_paused();
        let yielded = paused
            || priority.should_yield(now, crate::gpu_bridge::last_venus_present_ns(), paused);

        if self.bg_gpu_reupload.is_none() {
            if yielded || !self.can_proactively_attach_gpu() {
                return;
            }
            if self.inference.compute == Compute::Gpu && !crate::nvgpu_llm::is_active() {
                self.inference.compute = Compute::Released;
                if !self.kv_tokens.is_empty() {
                    self.pending_gpu_kv_rebuild = true;
                }
                crate::net::set_active_model(Some(self));
            }
            if crate::nvgpu_exec::is_llm_compute_ready() {
                self.begin_bg_window_or_upload();
            } else if !self.shared_gpu_faulted
                && !crate::nvgpu_exec::is_compute_ready()
                && crate::gpu_bridge::is_card_service_ready()
                && !crate::nvgpu_card::is_shared_card_unsupported()
            {
                if !crate::gpu_bridge::is_card_link_closed() {
                    self.bg_gpu_reupload = Some(BgGpuReupload::LeavingLostCard(
                        SharedCardLeaveJob::start_link_only(),
                    ));
                } else {
                    self.bg_gpu_reupload = Some(BgGpuReupload::OpeningCard(Box::new(
                        SharedCardOpenJob::start(),
                    )));
                }
            }
        }

        let Some(bg) = self.bg_gpu_reupload.take() else {
            return;
        };
        match bg {
            BgGpuReupload::LeavingLostCard(mut leave_job) => {
                if !leave_job.poll() {
                    self.bg_gpu_reupload = Some(BgGpuReupload::LeavingLostCard(leave_job));
                }
            }
            BgGpuReupload::OpeningCard(mut job) => {
                if yielded && !job.is_leaving() {
                    self.bg_gpu_reupload = Some(BgGpuReupload::OpeningCard(job));
                    return;
                }
                match job.poll(priority.step_budget_ns()) {
                    None => {
                        self.bg_gpu_reupload = Some(BgGpuReupload::OpeningCard(job));
                    }
                    Some(Ok(shared)) => {
                        if crate::nvgpu_exec::install_shared_compute(shared) {
                            self.begin_bg_window_or_upload();
                        }
                    }
                    Some(Err(err)) => {
                        kprintln!(
                            "[nvgpu-card] background shared compute attach skipped: {}",
                            err
                        );
                    }
                }
            }
            BgGpuReupload::MappingWindow => {
                if !crate::nvgpu_exec::is_shared_compute_ready() {
                    return;
                }
                match crate::nvgpu_exec::with_compute(|st| Ok(st.poll_model_arena_ro())) {
                    Ok(None) => {
                        self.bg_gpu_reupload = Some(BgGpuReupload::MappingWindow);
                    }
                    Ok(Some(Ok(_))) => {
                        self.begin_bg_weight_upload();
                    }
                    Ok(Some(Err(err))) => {
                        kprintln!(
                            "[nvgpu-card] async weights ReadWindow skipped ({}); continuing staged upload",
                            err
                        );
                        self.begin_bg_weight_upload();
                    }
                    Err(_) => {}
                }
            }
            BgGpuReupload::Uploading(mut job) => {
                if yielded {
                    self.bg_gpu_reupload = Some(BgGpuReupload::Uploading(job));
                    return;
                }
                if !crate::nvgpu_exec::is_llm_compute_ready() {
                    // Card ownership changed mid-upload; drop job cleanly (closes ReadWindow).
                    return;
                }
                match job.step(&self.model, priority.step_budget_ns()) {
                    Ok(UploadStep::Pending { .. }) => {
                        self.bg_gpu_reupload = Some(BgGpuReupload::Uploading(job));
                    }
                    Ok(UploadStep::Done(ok)) => {
                        drop(job);
                        self.finish_bg_weight_upload(Ok(ok));
                    }
                    Err(err) => {
                        retire_failed_upload(job, Some(self));
                        self.finish_bg_weight_upload(Err(err));
                    }
                }
            }
        }
    }

    /// Non-blockingly reaps any cancelled off-BSP CPU job and, while idle, advances proactive
    /// background shared-card GPU re-upload (yielding whenever Venus windows are actively drawing).
    pub fn poll_background(&mut self) {
        self.reap_cancelling();
        if !self.is_busy() {
            self.advance_bg_gpu_reupload(UploadPriority::Background);
        }
    }

    pub(super) fn begin_bg_window_or_upload(&mut self) {
        if crate::nvgpu_exec::is_shared_compute_ready()
            && let Some(win) = crate::mem::model_weights_window()
        {
            match crate::nvgpu_exec::with_compute(|st| {
                st.start_model_arena_ro(win.hpa(), win.bytes())
            }) {
                Ok(None) => {
                    self.bg_gpu_reupload = Some(BgGpuReupload::MappingWindow);
                    return;
                }
                Ok(Some(_)) => {}
                Err(err) => {
                    kprintln!(
                        "[nvgpu-card] async weights ReadWindow start skipped ({}); continuing staged upload",
                        err
                    );
                }
            }
        }
        self.begin_bg_weight_upload();
    }

    pub(super) fn begin_bg_weight_upload(&mut self) {
        match begin_gpu_upload_for_model(&self.model, self.profile) {
            InitialGpuUpload::Job(job) => {
                self.bg_gpu_reupload = Some(BgGpuReupload::Uploading(job));
            }
            InitialGpuUpload::Immediate(compute) => {
                if self.inference.compute != compute {
                    self.inference.compute = compute;
                    crate::net::set_active_model(Some(self));
                }
            }
        }
    }

    pub(super) fn finish_bg_weight_upload(&mut self, res: Result<bool, String>) {
        let next = compute_from_upload_result(res);
        let prev = self.inference.compute;
        self.inference.compute = next;
        if next == Compute::Gpu {
            self.gpu_greedy_tok = None;
            crate::nvgpu_llm::request_reset_state();
            if !self.kv_tokens.is_empty() {
                self.pending_gpu_kv_rebuild = true;
            }
            kprintln!(
                "[llm] background GPU re-upload ready ({})",
                self.inference.current().0
            );
        }
        if next != prev {
            crate::net::set_active_model(Some(self));
        }
    }

    pub(super) fn abort_inflight_gpu(&mut self) {
        let had = self.inflight_gpu.take().is_some();
        if had {
            // The dense graph writes one uncommitted KV slot. A subsequent
            // request can overwrite that slot only after the fence retires.
            crate::nvgpu_llm::cancel_token();
        }
        if crate::nvgpu_qwen4::abort_active_batch() && had {
            self.reset_cpu_state_if_needed();
            self.kv_tokens.clear();
            self.metrics.kv_pos = 0;
        }
    }

    pub(super) fn reset_cpu_state_if_needed(&mut self) {
        if self.cpu_state_dirty {
            self.state_mut().reset();
            self.cpu_state_dirty = false;
        } else if self.state_pos() != 0 {
            self.state_mut().set_pos(0);
        }
    }

    pub(super) fn desired_hybrid_parallel_aps(&self) -> usize {
        if self.use_cpu_backend()
            || !self.inference.gpu_attached()
            || (!crate::nvgpu_qwen4::is_active() && !self.is_moe())
        {
            return 0;
        }
        let workers = if crate::nvgpu_qwen4::is_active() {
            crate::nvgpu_qwen4::desired_cpu_workers()
        } else {
            self.prefill_runner
                .worker_count()
                .max(self.decode_runner.worker_count())
        };
        workers.saturating_sub(1)
    }

    pub(super) fn ensure_hybrid_compute_claim_ready(&mut self) -> bool {
        let desired_aps = self.desired_hybrid_parallel_aps();
        if desired_aps == 0 {
            self.compute_pool_claim = None;
            return true;
        }
        let claim = self
            .compute_pool_claim
            .get_or_insert_with(|| crate::svm_smp::reclaim_idle_pool_aps_nonblocking(desired_aps));
        if !claim.is_ready_nonblocking() {
            return false;
        }
        claim.refresh_nonblocking();
        true
    }

    pub(super) fn reclaim_any_job(&mut self) {
        self.abort_inflight_gpu();
        self.cpu_reclaim = None;
        self.compute_pool_claim = None;
        self.inflight_kind = None;
        if let Some(team) = self.cpu_team.take()
            && let Some(state) = team.shutdown_and_join()
        {
            self.state = Some(state);
        }
        if let Some(team) = self.cancelling.take()
            && let Some(state) = team.shutdown_and_join()
        {
            self.state = Some(state);
        }
    }

    pub(super) fn state_mut(&mut self) -> &mut InferenceState {
        if self.state.is_none() {
            self.reclaim_any_job();
        }
        self.state
            .as_deref_mut()
            .expect("llm inference state missing")
    }

    pub(super) fn state_pos(&self) -> usize {
        self.state
            .as_deref()
            .map_or(self.metrics.kv_pos, InferenceState::pos)
    }

    pub(super) fn state_loopcd_label(&self) -> &'static str {
        self.state
            .as_deref()
            .map_or(self.active_loopcd.label(), |st| st.loopcd_mode().label())
    }

    pub(super) fn use_cpu_backend(&self) -> bool {
        !(self.inference.gpu_attached()
            && (crate::nvgpu_qwen4::is_active() || crate::nvgpu_llm::is_active()))
    }

    pub fn worker_count(&self) -> usize {
        self.prefill_runner.worker_count()
    }

    pub fn decode_worker_count(&self) -> usize {
        self.decode_runner.worker_count()
    }

    pub fn phase(&self) -> SessionPhase {
        self.phase
    }

    pub fn is_busy(&self) -> bool {
        self.phase != SessionPhase::Idle
    }

    /// Keep the request live during a pause. Card loss still needs teardown and recovery.
    pub fn can_step(&self) -> bool {
        self.is_busy()
            && (!self.inference.gpu_paused() || crate::nvgpu_exec::is_shared_compute_lost())
    }

    pub fn is_hidden_thinking(&self) -> bool {
        self.phase == SessionPhase::Generating
            && self.stream_mode == InklingStreamMode::Thinking
            && !self.active_thinking
    }

    pub(super) fn cancel_pending_build(&mut self) {
        if let Some(ticket) = self.pending_build.take() {
            tools::cancel_build(ticket.inner.id);
        }
    }

    pub fn stop(&mut self) {
        crate::ring3_core_services::cancel_all_qwen_gpu_jobs();
        crate::nvgpu_exec::set_compute_boost(false);
        self.abort_inflight_gpu();
        self.prompt.cancel(&mut self.kv_tokens);
        self.cancel_pending_build();
        self.retire_cpu_team_nonblocking();
        self.compute_pool_claim = None;
        self.waiting_busy_cores = false;
        self.phase = SessionPhase::Idle;
        self.pending_tool_call = None;
    }

    pub fn clear_context(&mut self) {
        self.pending_gpu_kv_rebuild = false;
        self.cancel_pending_build();
        self.reclaim_any_job();
        self.waiting_busy_cores = false;
        self.phase = SessionPhase::Idle;
        self.reset_cpu_state_if_needed();
        if self.inference.gpu_attached() {
            crate::nvgpu_llm::request_reset_state();
        }
        self.kv_tokens.clear();
        if let Some(rc) = &mut self.routecrack {
            rc.clear();
        }
        self.prompt = Prompt::default();
        self.generated_tokens.clear();
        self.utf8_pending.clear();
        self.header_buf.clear();
        self.tool_name.clear();
        self.tool_json_buf.clear();
        self.xml_json_buf.clear();
        self.pending_tool_call = None;
        self.external_tools = false;
        self.emitted_tool_calls.clear();
        self.emitted_tc_count = 0;
        self.hit_length = false;
        self.hit_stop_seq = false;
        self.metrics.kv_pos = 0;
        self.metrics.tool_calls = 0;
        self.df2.reset();
    }

    /// Drains any newly parsed external OpenAI tool calls (for SSE streaming or final JSON).
    pub fn drain_emitted_tool_calls(&mut self) -> Vec<crate::openai::EmittedToolCall> {
        core::mem::take(&mut self.emitted_tool_calls)
    }

    /// Returns whether the completed turn reached `max_gen_tokens` without a stop token.
    pub fn ended_by_length(&self) -> bool {
        self.hit_length && !self.hit_stop_seq
    }

    pub(crate) fn completion_token_ids(&self) -> &[u32] {
        &self.generated_tokens
    }

    /// Marks the active generation stopped due to a client-provided stop sequence.
    pub fn stop_for_sequence(&mut self) {
        self.hit_stop_seq = true;
        self.hit_length = false;
        self.abort_inflight_gpu();
        if self.phase != SessionPhase::Idle {
            self.finish_generation();
        }
    }
}

impl Drop for LlmSession {
    fn drop(&mut self) {
        let shared_active = crate::nvgpu_exec::is_shared_compute_ready()
            || crate::nvgpu_exec::is_shared_compute_lost();
        if let Some(bg) = self.bg_gpu_reupload.take() {
            match bg {
                BgGpuReupload::LeavingLostCard(leave_job) => {
                    crate::mem::adopt_pending_leave_job(leave_job);
                }
                BgGpuReupload::OpeningCard(open_job) => {
                    if let Some(leave_job) = (*open_job).into_leave_job() {
                        crate::mem::adopt_pending_leave_job(leave_job);
                    }
                }
                BgGpuReupload::Uploading(mut job) => {
                    if shared_active {
                        job.detach_for_async_reclaim();
                    }
                    drop(job);
                }
                BgGpuReupload::MappingWindow => {}
            }
        }
        crate::ring3_core_services::cancel_all_qwen_gpu_jobs();
        crate::nvgpu_exec::set_compute_boost(false);
        self.cancel_pending_build();
        self.reclaim_any_job();
        if self.inference.gpu_attached() {
            crate::nvgpu_llm::detach_active_for_async_unload();
        }
    }
}
