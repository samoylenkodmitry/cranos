use alloc::vec::Vec;

use cranos_runtime::kernel_fs_xhci_wgpu_dflash_pass2_hotpath::parse_usb_device_descriptor;

use super::super::probe::ProbeStageTimings;
use super::super::types::{ProbeOutcome, TrbRing, UsbDeviceInfo};

pub(super) const PARALLEL_CMD_TIMEOUT_NS: u64 = 500_000_000;
pub(super) const PARALLEL_EP0_TIMEOUT_NS: u64 = 500_000_000;
// USB 2.0 §9.2.6.3 SetAddress recovery interval (2 ms).
pub(super) const SET_ADDRESS_RECOVERY_NS: u64 = 2_000_000;

#[derive(Clone, Copy)]
pub(super) struct InFlightEp0 {
    pub(super) setup_trb: u64,
    pub(super) data_trb: Option<(u64, usize)>,
    pub(super) status_trb: u64,
    pub(super) data_got: usize,
    pub(super) deadline_ns: u64,
}

#[derive(Clone, Copy)]
pub(super) enum Ep0Op {
    DevDesc18,
    DevDesc8,
    DevDescReread,
    CfgHdr9,
    CfgFull,
}

#[derive(Clone, Copy)]
pub(super) enum AfterEval {
    DevDescReread,
    CfgHdr9,
}

#[derive(Clone, Copy)]
pub(super) enum AfterReset {
    FallbackDevDesc8,
    ProceedCfgHdr9,
    Fail(ProbeOutcome),
}

#[derive(Clone, Copy)]
pub(super) enum PortEp0Stage {
    WaitAddress {
        cmd_trb: u64,
        deadline_ns: u64,
    },
    WaitAddrRecovery {
        until_ns: u64,
    },
    Ep0 {
        op: Ep0Op,
        xfer: InFlightEp0,
    },
    EvalCtx {
        cmd_trb: u64,
        after: AfterEval,
        deadline_ns: u64,
    },
    ResetEp0 {
        cmd_trb: u64,
        after: AfterReset,
        deadline_ns: u64,
    },
    SetDeqEp0 {
        cmd_trb: u64,
        after: AfterReset,
        deadline_ns: u64,
    },
    ReadyToBind,
    Failed(ProbeOutcome),
}

pub(super) struct ParallelPortProbe {
    pub(super) port: u8,
    pub(super) speed: u32,
    pub(super) dev_ctx: u64,
    pub(super) in_ctx: u64,
    pub(super) ep0_phys: u64,
    pub(super) desc_buf: u64,
    pub(super) slot_id: u8,
    pub(super) ep0_ring: TrbRing,
    pub(super) usb_info: UsbDeviceInfo,
    pub(super) serial_str_idx: u8,
    pub(super) raw_total_len: usize,
    pub(super) fetch_len: u16,
    pub(super) cfg_val: u8,
    pub(super) got_cfg_len: usize,
    pub(super) t_dev_ns: u64,
    pub(super) t_cfg_ns: u64,
    pub(super) timing: ProbeStageTimings,
    pub(super) stage: PortEp0Stage,
}

impl ParallelPortProbe {
    pub(super) fn copy_desc(&self, len: usize) -> [u8; 18] {
        let mut buf = [0u8; 18];
        let n = len.min(buf.len());
        buf[..n]
            .copy_from_slice(unsafe { core::slice::from_raw_parts(self.desc_buf as *const u8, n) });
        buf
    }

    pub(super) fn apply_dev_desc(&mut self, dd: [u8; 18]) {
        if let Some(hdr) = parse_usb_device_descriptor(&dd) {
            self.usb_info.bcd_usb = hdr.bcd_usb;
            self.usb_info.dev_class = hdr.dev_class;
            self.usb_info.dev_subclass = hdr.dev_subclass;
            self.usb_info.dev_proto = hdr.dev_proto;
            self.usb_info.vendor = hdr.vendor;
            self.usb_info.product = hdr.product;
            self.serial_str_idx = hdr.serial_str_idx;
        }
    }

    pub(super) fn is_active_ep0(&self) -> bool {
        !matches!(
            self.stage,
            PortEp0Stage::ReadyToBind | PortEp0Stage::Failed(_)
        )
    }

    pub(super) fn next_deadline_ns(&self) -> Option<u64> {
        match self.stage {
            PortEp0Stage::WaitAddress { deadline_ns, .. }
            | PortEp0Stage::EvalCtx { deadline_ns, .. }
            | PortEp0Stage::ResetEp0 { deadline_ns, .. }
            | PortEp0Stage::SetDeqEp0 { deadline_ns, .. } => Some(deadline_ns),
            PortEp0Stage::WaitAddrRecovery { until_ns } => Some(until_ns),
            PortEp0Stage::Ep0 { xfer, .. } => Some(xfer.deadline_ns),
            PortEp0Stage::ReadyToBind | PortEp0Stage::Failed(_) => None,
        }
    }
}

pub(super) enum BatchPhase {
    Enabling {
        cmds: Vec<(usize, u64, bool)>,
        left: usize,
        deadline_ns: u64,
    },
    ActiveEp0,
    Binding {
        next_idx: usize,
    },
}

pub(in crate::xhci) struct ParallelPortBatch {
    pub(super) t_total_ns: u64,
    pub(super) t_addr_ns: u64,
    pub(super) addr_done_ns: u64,
    pub(super) ep0_done_ns: u64,
    pub(super) bind_work_ns: u64,
    pub(super) last_step_ns: u64,
    pub(super) max_step_gap_ns: u64,
    pub(super) probes: Vec<Option<ParallelPortProbe>>,
    pub(super) phase: BatchPhase,
}
