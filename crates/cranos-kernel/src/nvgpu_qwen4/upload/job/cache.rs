use alloc::boxed::Box;
use alloc::string::String;
use cranos_llm::Qwen4ExpModel;
use cranos_runtime::vram_layout::{CacheLimit, SHARED_CACHE_HEADROOM_MIB, shared_cache_limit_mib};

use crate::nvgpu_dflash2::DFlash2UploadJob;
use crate::nvgpu_exec::ComputeState;
use crate::nvgpu_qwen4::upload::stages::Q4UploadStage;
use crate::nvgpu_qwen4_cache::{ExpertCacheBuildJob, ExpertCacheResizeJob};
use crate::{cpu, kprintln};

use super::lifecycle::Qwen4UploadJob;

impl Qwen4UploadJob {
    pub(super) fn step_dflash2_start(&mut self, st: &mut ComputeState, m: &Qwen4ExpModel<'_>) {
        let slabs = self.slabs.as_ref().expect("q4 slabs missing");
        let q4k = self.q4k.expect("q4k missing");
        if let Some(job) = DFlash2UploadJob::start(
            st,
            m,
            slabs.a.lm_head,
            slabs.a.logits,
            m.config.max_seq_len,
            self.cfg.dflash_q4,
            q4k.quant_q8_rows,
            q4k.mm,
            q4k.rmsnorm_q_b,
            q4k.swiglu_ilv_q,
        ) {
            self.stage = Q4UploadStage::DFlash2Upload(job);
        } else {
            self.stage = Q4UploadStage::CacheStart;
        }
    }

    pub(super) fn step_dflash2_upload(
        &mut self,
        st: &mut ComputeState,
        m: &Qwen4ExpModel<'_>,
        mut job: Box<DFlash2UploadJob>,
        deadline: u64,
    ) -> bool {
        let slabs = self.slabs.as_mut().expect("q4 slabs missing");
        let stg = slabs.stg.as_mut().expect("q4 upload stage missing");
        let rem = deadline.saturating_sub(cpu::now_nanos()).max(500_000);
        match job.step(st, m, stg, rem) {
            None => {
                self.waiting_card_rpc = job.is_waiting_card_rpc();
                self.stage = Q4UploadStage::DFlash2Upload(job);
                true
            }
            Some(Ok(df)) => {
                self.dflash = Some(df);
                self.stage = Q4UploadStage::CacheStart;
                false
            }
            Some(Err(e)) => {
                kprintln!("[nvgpu-dflash2] upload failed: {}", e);
                self.stage = Q4UploadStage::CacheStart;
                false
            }
        }
    }

    pub(super) fn step_cache_start(
        &mut self,
        st: &mut ComputeState,
        m: &Qwen4ExpModel<'_>,
    ) -> Result<(), String> {
        let slabs = self.slabs.as_mut().expect("q4 slabs missing");
        slabs.stg = None;
        if self.dflash.is_none() {
            st.restore_vram_cursor(slabs.stage_vram_mark);
        }
        if let Some(ref df) = self.dflash {
            for (slot, &lid) in df.target_layers.iter().enumerate() {
                if lid < self.lgpus.len() {
                    self.lgpus[lid].tap_slot = Some(slot);
                }
            }
        }
        self.base_vram_mib = st.vram_used_mib();
        let cache_job = ExpertCacheBuildJob::start(
            st,
            m,
            16,
            self.arena_pa,
            self.arena_cap as u64,
            self.arena_gpu_va,
        )?;
        self.stage = Q4UploadStage::CacheBuild(cache_job);
        Ok(())
    }

    pub(super) fn step_cache_build(
        &mut self,
        st: &mut ComputeState,
        m: &Qwen4ExpModel<'_>,
        mut cache_job: Box<ExpertCacheBuildJob>,
        deadline: u64,
    ) -> Result<bool, String> {
        let rem = deadline.saturating_sub(cpu::now_nanos()).max(500_000);
        match cache_job.step(st, m, rem)? {
            None => {
                self.waiting_card_rpc = cache_job.is_waiting_card_rpc();
                self.stage = Q4UploadStage::CacheBuild(cache_job);
                Ok(true)
            }
            Some(mut cache) => {
                cache.set_tuning(
                    self.cfg.promote_min_freq,
                    self.cfg.max_promote_per_layer,
                    self.cfg.max_inflight_ce,
                );
                let manual_mib = self.cfg.cache_mib as u64;
                let limit = if st.is_shared_card() {
                    let vc = crate::gpu_bridge::active_venus_client_count();
                    self.last_venus_clients = vc;
                    CacheLimit::MaxMib(shared_cache_limit_mib(
                        st.vram_total_mib(),
                        vc,
                        self.base_vram_mib,
                        SHARED_CACHE_HEADROOM_MIB,
                        (manual_mib > 0).then_some(manual_mib),
                    ))
                } else {
                    CacheLimit::from_config_mib(manual_mib)
                };
                if let Some(resize_job) = cache.begin_resize_reclaim(st, limit) {
                    self.cache = Some(cache);
                    self.stage = Q4UploadStage::CacheResize(resize_job);
                } else {
                    cache.last_ce_sem = 0;
                    for (il, lg) in self.lgpus.iter_mut().enumerate() {
                        lg.has_gpu_cache = cache.has_layer(il);
                    }
                    self.cache = Some(cache);
                    self.stage = Q4UploadStage::Finish;
                }
                Ok(false)
            }
        }
    }

    pub(super) fn step_cache_resize(
        &mut self,
        st: &mut ComputeState,
        mut resize_job: ExpertCacheResizeJob,
    ) -> Result<bool, String> {
        let cache = self
            .cache
            .as_mut()
            .ok_or_else(|| String::from("q4 cache missing during resize"))?;
        if cache.step_resize_reclaim(st, &mut resize_job)? {
            cache.last_ce_sem = 0;
            for (il, lg) in self.lgpus.iter_mut().enumerate() {
                lg.has_gpu_cache = cache.has_layer(il);
            }
            self.stage = Q4UploadStage::Finish;
            Ok(false)
        } else {
            let waiting = resize_job.is_waiting_card_rpc();
            self.stage = Q4UploadStage::CacheResize(resize_job);
            if waiting {
                self.waiting_card_rpc = true;
                return Ok(true);
            }
            Ok(false)
        }
    }
}
