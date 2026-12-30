use crate::nvgpu_card::GpuSysBuf;

use super::super::super::state::NvGpuQwen4;

#[inline]
fn read_ts_ns(ts_sys: &GpuSysBuf, idx: usize) -> u64 {
    ts_sys.read_u64(idx * 16 + 8).unwrap_or(0)
}

impl NvGpuQwen4 {
    pub(in crate::nvgpu_qwen4) fn record_qmd_prof(
        &mut self,
        slot: usize,
        layer_added: &[bool],
        tail_added: bool,
        b_tok: usize,
    ) {
        let ts_sys = &self.ts_sys;
        let gcap = self.graph_cap;
        let cg = &self.graphs[slot];
        let stats = &mut self.qmd_prof_stats;
        let mut accum_range = |prev: &mut u64,
                               start: usize,
                               end_incl: usize,
                               names: &[&'static str],
                               ts_off: usize| {
            for s in start..=end_incl {
                let ts = read_ts_ns(ts_sys, ts_off + s);
                if ts == 0 {
                    continue;
                }
                if *prev != 0
                    && ts >= *prev
                    && let Some(&name) = names.get(s)
                {
                    stats.record(name, ts - *prev);
                }
                *prev = ts;
            }
        };
        for (i, h) in cg.handoffs.iter().enumerate() {
            let entry = if layer_added[i] {
                h.pre_first_add
            } else {
                h.pre_first_skip
            };
            let mut prev = 0u64;
            accum_range(&mut prev, entry, h.pre_last, &cg.prof_names, 0);
            prev = 0;
            accum_range(
                &mut prev,
                h.shexp_first,
                h.shexp_last_nocache,
                &cg.prof_names,
                0,
            );
            if h.has_gpu_cache {
                let mb = h.layer_idx * 4;
                let end = if h.merged_gu { 2 } else { 3 };
                accum_range(&mut prev, 0, end, &cg.moe_names[mb..mb + 4], gcap + mb);
            }
        }
        let tail_entry = if tail_added {
            cg.tail_first_add
        } else {
            cg.tail_first_skip
        };
        let mut prev = 0u64;
        accum_range(&mut prev, tail_entry, cg.tail_last_slot, &cg.prof_names, 0);
        self.qmd_prof_batches += 1;
        self.qmd_prof_tokens += b_tok as u64;
    }
}
