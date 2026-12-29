use alloc::string::String;

use cranos_runtime::gpu_protocol::{Frame, FrameRef, GpuTelemetry, WireStatus};
use cranos_runtime::live_surface_batch::{GpuTelemetryJsonRow, write_gpu_telemetry_json};

// Minimum interval between on-demand `OP_GPU_TELEMETRY` NVML queries when `/gpu/service/status`
// is polled repeatedly (e.g. 6 Hz probes). Zero requests are sent when status is not read.
const TELEMETRY_MIN_REFRESH_NS: u64 = 250_000_000;
// Timeout after which an unanswered `OP_GPU_TELEMETRY` request is cleared so a later read retries.
const TELEMETRY_TIMEOUT_NS: u64 = 2_000_000_000;

pub(in crate::gpu_bridge) struct TelemetryState {
    pub(in crate::gpu_bridge) next_seq: u64,
    pub(in crate::gpu_bridge) pending_seq: u64,
    pub(in crate::gpu_bridge) sent_ns: u64,
    pub(in crate::gpu_bridge) tx_frame: Option<Frame>,
    pub(in crate::gpu_bridge) last_sample: Option<(GpuTelemetry, u64)>,
    pub(in crate::gpu_bridge) unsupported: bool,
}

impl TelemetryState {
    pub(in crate::gpu_bridge) const fn new() -> Self {
        Self {
            next_seq: 1,
            pending_seq: 0,
            sent_ns: 0,
            tx_frame: None,
            last_sample: None,
            unsupported: false,
        }
    }

    pub(in crate::gpu_bridge) fn clear_inflight(&mut self) {
        self.pending_seq = 0;
        self.tx_frame = None;
    }

    pub(in crate::gpu_bridge) fn has_tx(&self) -> bool {
        self.tx_frame.is_some()
    }

    pub(in crate::gpu_bridge) fn has_pending(&self) -> bool {
        self.tx_frame.is_some() || self.pending_seq != 0
    }

    pub(in crate::gpu_bridge) fn maybe_enqueue(&mut self, now_ns: u64) -> bool {
        if self.unsupported {
            return false;
        }
        if self.pending_seq != 0 && now_ns.saturating_sub(self.sent_ns) >= TELEMETRY_TIMEOUT_NS {
            self.clear_inflight();
        }
        if self.pending_seq != 0 {
            return false;
        }
        let stale = match self.last_sample {
            Some((_, sample_ns)) => now_ns.saturating_sub(sample_ns) >= TELEMETRY_MIN_REFRESH_NS,
            None => true,
        };
        if !stale {
            return false;
        }
        let seq = self.next_seq;
        self.next_seq = seq.checked_add(1).unwrap_or(1);
        let Ok(frame) = Frame::gpu_telemetry(seq) else {
            return false;
        };
        self.pending_seq = seq;
        self.sent_ns = now_ns;
        self.tx_frame = Some(frame);
        true
    }

    pub(in crate::gpu_bridge) fn handle_reply_ref(
        &mut self,
        frame: FrameRef<'_>,
        now_ns: u64,
    ) -> Result<(), String> {
        if frame.header.seq == 0 || frame.header.seq != self.pending_seq {
            return Ok(());
        }
        self.pending_seq = 0;
        match WireStatus::from_u32(frame.header.status_or_flags) {
            Some(WireStatus::Ok) => {
                let sample = GpuTelemetry::decode(frame.payload)?;
                self.last_sample = Some((sample, now_ns));
            }
            Some(WireStatus::Unsupported) => {
                self.unsupported = true;
                self.last_sample = None;
            }
            _ => {}
        }
        Ok(())
    }

    pub(in crate::gpu_bridge) fn state_label(&self) -> &'static str {
        if self.unsupported {
            "unsupported"
        } else if self.last_sample.is_some() {
            "ready"
        } else if self.pending_seq != 0 {
            "pending"
        } else {
            "idle"
        }
    }

    pub(in crate::gpu_bridge) fn write_json(&self, now_ns: u64, out: &mut String) {
        let Some((t, sample_ns)) = self.last_sample else {
            out.push_str("null");
            return;
        };
        let (gpu_util_pct, mem_util_pct) = match t.util {
            Some(u) => (Some(u.gpu_pct), Some(u.mem_pct)),
            None => (None, None),
        };
        let row = GpuTelemetryJsonRow {
            age_ms: now_ns.saturating_sub(sample_ns) / 1_000_000,
            pstate: t.pstate,
            power_mw: t.power_mw,
            temp_c: t.temp_c,
            gpu_util_pct,
            mem_util_pct,
            vram_mib: t
                .vram
                .map(|v| (v.used_bytes >> 20, v.free_bytes >> 20, v.total_bytes >> 20)),
        };
        write_gpu_telemetry_json(out, Some(&row));
    }
}
