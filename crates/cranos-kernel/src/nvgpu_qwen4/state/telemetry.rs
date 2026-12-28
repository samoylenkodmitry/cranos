use alloc::string::String;
use core::sync::atomic::Ordering;
use cranos_runtime::nvgpu_host_hotpath::{
    Qwen4DrafterProf, Qwen4ProfSnapshot, Qwen4StatusSnapshot, write_qmd_prof_json_into,
    write_qwen4_prof_line_into, write_qwen4_status_line_into,
};

use super::super::config::{CFG_DFLASH_DRAFT_MAX, CFG_MTP_DRAFT_MAX, CFG_QMD_PROF};
use super::engine::{ACTIVE_FLAG, ACTIVE_Q4};

#[derive(Default, Clone, Copy)]
pub(in crate::nvgpu_qwen4) struct Qwen4Prof {
    pub(in crate::nvgpu_qwen4) tokens: u64,
    pub(in crate::nvgpu_qwen4) batches: u64,
    pub(in crate::nvgpu_qwen4) emb_ns: u64,
    pub(in crate::nvgpu_qwen4) patch_dma_ns: u64,
    pub(in crate::nvgpu_qwen4) gpu_pre_ns: u64,
    pub(in crate::nvgpu_qwen4) overlap_cpu_ns: u64,
    pub(in crate::nvgpu_qwen4) overlap_wait_ns: u64,
    pub(in crate::nvgpu_qwen4) tail_ns: u64,
    pub(in crate::nvgpu_qwen4) commit_ns: u64,
    pub(in crate::nvgpu_qwen4) gpu_only_layers: u64,
    pub(in crate::nvgpu_qwen4) total_layers: u64,
    pub(in crate::nvgpu_qwen4) sparse_tokens: u64,
    pub(in crate::nvgpu_qwen4) rebuilds: u64,
}

pub fn is_active() -> bool {
    ACTIVE_FLAG.load(Ordering::Acquire)
}

pub fn has_dflash() -> bool {
    unsafe {
        (*core::ptr::addr_of!(ACTIVE_Q4))
            .as_ref()
            .is_some_and(|g| g.dflash_ready() || g.mtp_ready())
    }
}

pub fn dflash_max_draft() -> usize {
    let cfg = CFG_DFLASH_DRAFT_MAX.load(Ordering::Relaxed);
    unsafe {
        (*core::ptr::addr_of!(ACTIVE_Q4)).as_ref().map_or(0, |g| {
            if g.dflash_ready() {
                g.dflash.as_ref().map_or(0, |d| d.max_draft.min(cfg))
            } else if g.mtp_ready() {
                CFG_MTP_DRAFT_MAX.load(Ordering::Relaxed)
            } else {
                0
            }
        })
    }
}

pub fn dflash_win_cap() -> usize {
    unsafe {
        (*core::ptr::addr_of!(ACTIVE_Q4))
            .as_ref()
            .and_then(|g| g.dflash.as_ref())
            .map_or(0, |d| d.win_cap)
    }
}

pub fn reset_prof() {
    if let Some(g) = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() } {
        g.prof = Qwen4Prof::default();
        g.qmd_prof_batches = 0;
        g.qmd_prof_tokens = 0;
        g.qmd_prof_stats.clear();
        if let Some(mtp) = g.mtp.as_mut() {
            mtp.draft_calls = 0;
            mtp.draft_ns = 0;
            mtp.observe_ns = 0;
        }
        g.cache.stats.reset_counters();
        if let Some(df) = g.dflash.as_mut() {
            df.reset_prof();
        }
    }
}

pub fn qmd_prof_json() -> String {
    let enabled = CFG_QMD_PROF.load(Ordering::Relaxed);
    let Some(g) = (unsafe { (*core::ptr::addr_of!(ACTIVE_Q4)).as_ref() }) else {
        let mut out = String::with_capacity(96);
        write_qmd_prof_json_into(&mut out, enabled, false, 0, 0, &[]);
        return out;
    };
    let n = g.qmd_prof_stats.len();
    let mut out = String::with_capacity(128 + n * 96);
    g.qmd_prof_stats.write_json_into(
        &mut out,
        enabled,
        true,
        g.qmd_prof_batches,
        g.qmd_prof_tokens,
    );
    out
}

pub fn prof_line() -> Option<String> {
    let g = unsafe { (*core::ptr::addr_of!(ACTIVE_Q4)).as_ref() }?;
    let t = g.prof.tokens.max(1);
    let hit_x10 = (g.cache.stats.hit_rate_pct() * 10.0) as u32;
    let all_gpu_pct = (g.prof.gpu_only_layers * 100)
        .checked_div(g.prof.total_layers)
        .unwrap_or(0);
    let drafter = if let Some(df) = g.dflash.as_ref() {
        let dc = df.draft_calls.max(1);
        Qwen4DrafterProf::DFlash2 {
            is_q4: df.is_q4,
            inj_us: df.inject_ns / (t * 1000),
            dft_us: df.draft_ns / (dc * 1000),
            calls: df.draft_calls,
        }
    } else if let Some(mtp) = g.mtp.as_ref()
        && (mtp.draft_calls > 0 || mtp.observe_ns > 0)
    {
        let dc = mtp.draft_calls.max(1);
        Qwen4DrafterProf::Mtp {
            k: CFG_MTP_DRAFT_MAX.load(Ordering::Relaxed),
            obs_us: mtp.observe_ns / (t * 1000),
            dft_us: mtp.draft_ns / (dc * 1000),
            calls: mtp.draft_calls,
        }
    } else {
        Qwen4DrafterProf::None
    };
    let snap = Qwen4ProfSnapshot {
        dense_q4: g.dense_q4,
        hits: g.cache.stats.hits,
        misses: g.cache.stats.misses,
        hit_x10,
        promotions: g.cache.stats.promotions,
        inflight_misses: g.cache.stats.inflight_misses,
        all_gpu_pct,
        total_slots: g.cache.stats.total_slots,
        total_mib: g.cache.stats.total_mib,
        emb_us: g.prof.emb_ns / (t * 1000),
        dma_us: g.prof.patch_dma_ns / (t * 1000),
        pre_us: g.prof.gpu_pre_ns / (t * 1000),
        cpu_us: g.prof.overlap_cpu_ns / (t * 1000),
        wait_us: g.prof.overlap_wait_ns / (t * 1000),
        tail_us: g.prof.tail_ns / (t * 1000),
        commit_us: g.prof.commit_ns / (t * 1000),
        batches: g.prof.batches,
        rebuilds: g.prof.rebuilds,
        sparse_tokens: g.prof.sparse_tokens,
        drafter,
    };
    let mut out = String::with_capacity(280);
    write_qwen4_prof_line_into(&mut out, &snap);
    Some(out)
}

pub fn status_line() -> String {
    if let Some(m) = unsafe { (*core::ptr::addr_of!(ACTIVE_Q4)).as_ref() } {
        let hit_x10 = (m.cache.stats.hit_rate_pct() * 10.0) as u32;
        let snap = Qwen4StatusSnapshot {
            n_layers: m.n_layers,
            dense_q4: m.dense_q4,
            total_slots: m.cache.stats.total_slots,
            total_mib: m.cache.stats.total_mib,
            hit_x10,
            dflash2: m.dflash.as_ref().map(|df| (df.is_q4, df.vram_mib)),
            max_seq_len: m.max_seq_len,
            vram_used_mib: m.vram_used_mib,
            upload_ms: m.upload_ms,
        };
        let mut out = String::with_capacity(144);
        write_qwen4_status_line_into(&mut out, &snap);
        out
    } else {
        String::from("inactive")
    }
}
