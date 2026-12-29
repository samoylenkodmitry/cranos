use cranos_runtime::surface::Binding;

use crate::svm::Window;
use crate::svm_smp::channels::ProxyRequest;
use crate::svm_smp::vcpu_loop::slice::SliceCtx;

use super::dispatch::VmmcallOutcome;

pub(super) enum PacketBuf {
    Mapped { id: Binding, host: u64, len: usize },
    NeedsRam,
    Invalid,
}

impl SliceCtx<'_, '_> {
    pub(super) fn resolve_packet_buf(
        &self,
        max_len: usize,
        is_recv: bool,
        translate_gpa: impl FnOnce() -> Option<u64>,
    ) -> PacketBuf {
        let shared = self.shared;
        let Some(Window::Application(id, ..)) = shared.window else {
            return PacketBuf::Invalid;
        };
        let len = self.regs.rcx as usize;
        if !(1..=max_len).contains(&len) {
            return PacketBuf::Invalid;
        }
        let Some(gpa) = translate_gpa() else {
            return PacketBuf::Invalid;
        };
        let translated = if is_recv {
            let has_room = shared.ensure_ram_mapped(gpa, len);
            if !has_room {
                return PacketBuf::NeedsRam;
            }
            shared.mem.translate_for_write(gpa, len)
        } else {
            shared.mem.translate_chunk(gpa, len)
        };
        let Some((host, avail)) = translated else {
            return PacketBuf::Invalid;
        };
        if avail < len {
            return PacketBuf::Invalid;
        }
        PacketBuf::Mapped { id, host, len }
    }

    pub(super) fn handle_usb_net_vmmcall(
        &self,
        send: bool,
        translate_gpa: impl FnOnce() -> Option<u64>,
    ) -> VmmcallOutcome {
        match self.resolve_packet_buf(cranos_runtime::usb_ncm::MAX_ETH_FRAME, !send, translate_gpa)
        {
            PacketBuf::NeedsRam => VmmcallOutcome::ContinueNoAdvance,
            PacketBuf::Invalid => VmmcallOutcome::Reply(u64::MAX),
            PacketBuf::Mapped { id, host, len } => {
                let val = self
                    .shared
                    .proxy
                    .call(
                        self.host_apic_id,
                        ProxyRequest::UsbNetTransfer {
                            id,
                            buf: host as *mut u8,
                            len,
                            send,
                        },
                        &self.shared.stop,
                    )
                    .filter(|&v| v != u64::MAX)
                    .unwrap_or(u64::MAX);
                VmmcallOutcome::Reply(val)
            }
        }
    }
}
