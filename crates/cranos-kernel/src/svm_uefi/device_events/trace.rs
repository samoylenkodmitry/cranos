use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_policy_sdk_arbiter_hotpath::{
    NvmeMmioTraceView, push_capped_trace_line, write_nvme_mmio_write_trace_into,
};
use cranos_runtime::kernel_tail_13mod_hotpath::push_capped_trace_owned;
use cranos_runtime::virtual_nvme::VirtualNvme;

pub(in crate::svm_uefi) fn push_trace(log: &mut Vec<String>, line: String) {
    push_capped_trace_owned(log, 32, line);
}

#[inline]
pub(super) fn push_nvme_trace_with(log: &mut Vec<String>, write_fn: impl FnOnce(&mut String)) {
    push_capped_trace_line(log, 64, write_fn);
}

pub(super) fn trace_nvme_mmio_write(
    nvme_trace: &mut Vec<String>,
    exits: u64,
    off: u64,
    val: u32,
    nvme: &VirtualNvme,
) {
    let tag = match off {
        0x0C => Some("intms"),
        0x10 => Some("intmc"),
        0x14 => Some("cc"),
        0x24 => Some("aqa"),
        0x1000..=0x1027 => Some(if ((off - 0x1000) & 4) == 0 {
            "sq_db"
        } else {
            "cq_db"
        }),
        _ => None,
    };
    if let Some(kind) = tag {
        let view = NvmeMmioTraceView {
            exits,
            kind,
            off,
            val,
            csts: nvme.read32(0x1C),
            intms: nvme.read32(0x0C),
            irq_pending: nvme.irq_pending,
        };
        push_nvme_trace_with(nvme_trace, |out| {
            write_nvme_mmio_write_trace_into(out, view);
        });
    }
}
