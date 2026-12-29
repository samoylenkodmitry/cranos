use crate::cpu;
use crate::kprintln;

#[derive(Default)]
pub(in crate::model_loader) struct LoadProfile {
    pub(in crate::model_loader) started_ns: u64,
    pub(in crate::model_loader) max_pass_us: u64,
    pub(in crate::model_loader) max_stage: &'static str,
    pub(in crate::model_loader) gpu_init_us: u64,
    pub(in crate::model_loader) card_open_us: u64,
    pub(in crate::model_loader) stream_us: u64,
    pub(in crate::model_loader) parse_us: u64,
    pub(in crate::model_loader) zkv_us: u64,
    pub(in crate::model_loader) map_win_us: u64,
    pub(in crate::model_loader) upload_us: u64,
}

impl LoadProfile {
    pub(in crate::model_loader) fn new(now_ns: u64) -> Self {
        Self {
            started_ns: now_ns,
            max_stage: "none",
            ..Self::default()
        }
    }

    pub(in crate::model_loader) fn record(&mut self, stage: &'static str, dt_ns: u64) {
        let us = dt_ns / 1_000;
        if us > self.max_pass_us {
            self.max_pass_us = us;
            self.max_stage = stage;
        }
        match stage {
            "init_gsp"
            | "init_gsp_after_parse"
            | "stop_idle_gpu"
            | "probe_gpu_policy"
            | "wait_shared_gpu" => self.gpu_init_us += us,
            "open_card" | "close_lost_card" | "reopen_card" | "drain_prev_arena" => {
                self.card_open_us += us
            }
            "stream_disk" => self.stream_us += us,
            "parse" => self.parse_us += us,
            "zero_kv" => self.zkv_us += us,
            "map_window" => self.map_win_us += us,
            "upload_gpu" => self.upload_us += us,
            _ => {}
        }
    }

    pub(in crate::model_loader) fn log(&self, label: &str, outcome: &str) {
        let wall_ms = cpu::now_nanos().saturating_sub(self.started_ns) / 1_000_000;
        kprintln!(
            "[llm-load-profile] model='{}' outcome={} wall_ms={} max_pass_us={} max_stage={} gpu_init_ms={} card_ms={} stream_ms={} parse_ms={} zkv_ms={} map_ms={} upload_ms={}",
            label,
            outcome,
            wall_ms,
            self.max_pass_us,
            self.max_stage,
            self.gpu_init_us / 1_000,
            self.card_open_us / 1_000,
            self.stream_us / 1_000,
            self.parse_us / 1_000,
            self.zkv_us / 1_000,
            self.map_win_us / 1_000,
            self.upload_us / 1_000,
        );
    }
}
