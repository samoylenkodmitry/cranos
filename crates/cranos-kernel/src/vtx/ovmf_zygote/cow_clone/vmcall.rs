use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::virtual_nvme::NvmeBackend;
use cranos_runtime::vtx_ovmf_platform::{
    build_vtx_e1000_echo_reply, build_vtx_e1000_frame, verify_vtx_e1000_frame,
};
use cranos_runtime::vtx_ovmf_zygote::{
    VTX_ZYG2_CLONE_A_ETH_TAG, VTX_ZYG2_CLONE_A_ID, VTX_ZYG2_CLONE_A_NVME_MAGIC,
    VTX_ZYG2_CLONE_B_ETH_TAG, VTX_ZYG2_CLONE_B_NVME_MAGIC, VTX_ZYG2_CLONE_NVME_LBA,
    VTX_ZYG2_VMCALL_CLONE_DONE, VTX_ZYG2_VMCALL_CLONE_LAUNCH, VtxAgentBridge, VtxCloneAgentVerdict,
    VtxCloneLaunchSpec,
};

use super::super::super::ovmf_platform::VtxOvmfDevices;
use super::super::super::vcpu::VtxVcpu;

pub(super) struct CloneProbeState {
    pub(super) launch_buf: Vec<u8>,
    pub(super) launch_spec: Option<VtxCloneLaunchSpec>,
    pub(super) agent_verdict: Option<VtxCloneAgentVerdict>,
    pub(super) xhci_coords: (u16, u16, u8),
    pub(super) eth_echo_tag: u32,
    pub(super) nvme_readback: u64,
}

impl CloneProbeState {
    pub(super) fn new() -> Self {
        Self {
            launch_buf: Vec::with_capacity(128),
            launch_spec: None,
            agent_verdict: None,
            xhci_coords: (0, 0, 0),
            eth_echo_tag: 0,
            nvme_readback: 0,
        }
    }
}

pub(super) enum VmcallFlow {
    Continue,
    Done,
}

pub(super) fn handle_clone_vmcall(
    clone_id: u64,
    guest_rip: u64,
    vcpu: &mut VtxVcpu,
    dev: &mut VtxOvmfDevices,
    agent_bridge: &mut VtxAgentBridge,
    probe: &mut CloneProbeState,
) -> Result<VmcallFlow, String> {
    match vcpu.regs.rax {
        VTX_ZYG2_VMCALL_CLONE_LAUNCH => {
            let wire_gpa = vcpu.regs.rdi;
            let spec = agent_bridge.encode_clone_launch_into(clone_id, &mut probe.launch_buf);
            if !vcpu.write_guest_gpa_slice_cow(wire_gpa, &probe.launch_buf, true) {
                return Err(format!(
                    "Clone {clone_id} failed writing LaunchApp to {wire_gpa:#x}"
                ));
            }
            vcpu.regs.rax = probe.launch_buf.len() as u64;
            vcpu.regs.rdi = spec.req_id;
            vcpu.regs.rsi = spec.run_id;
            probe.launch_spec = Some(spec);

            // Exercise clone-isolated xHCI tablet, E1000 authenticated echo, and NVMe LBA 2100!
            if clone_id == VTX_ZYG2_CLONE_A_ID {
                dev.xhci.push_abs_motion(300, 200, 1280, 800);
                dev.xhci.push_button(272, true);
            } else {
                dev.xhci.push_abs_motion(980, 620, 1280, 800);
                dev.xhci.push_button(273, true);
            }
            probe.xhci_coords = dev.xhci.current_pointer_state();

            let eth_tag = if clone_id == VTX_ZYG2_CLONE_A_ID {
                VTX_ZYG2_CLONE_A_ETH_TAG
            } else {
                VTX_ZYG2_CLONE_B_ETH_TAG
            };
            let host_mac = [0x02, 0x43, 0x52, 0x41, 0x4E, 0x18];
            let tx_frame = build_vtx_e1000_frame(host_mac, dev.e1000.mac(), eth_tag);
            if let Some(reply) = build_vtx_e1000_echo_reply(&tx_frame)
                && let Some(tag) = verify_vtx_e1000_frame(&reply)
            {
                probe.eth_echo_tag = tag;
            }

            let nvme_magic = if clone_id == VTX_ZYG2_CLONE_A_ID {
                VTX_ZYG2_CLONE_A_NVME_MAGIC
            } else {
                VTX_ZYG2_CLONE_B_NVME_MAGIC
            };
            let mut sec = [0u8; 512];
            sec[0..8].copy_from_slice(&nvme_magic.to_le_bytes());
            let _ = dev.disk.write_sectors(VTX_ZYG2_CLONE_NVME_LBA, &sec);
            let mut back = [0u8; 512];
            if dev.disk.read_sectors(VTX_ZYG2_CLONE_NVME_LBA, &mut back) {
                probe.nvme_readback = u64::from_le_bytes(back[0..8].try_into().unwrap());
            }
            Ok(VmcallFlow::Continue)
        }
        VTX_ZYG2_VMCALL_CLONE_DONE => {
            let wire_gpa = vcpu.regs.rdi;
            let reply_len = (vcpu.regs.rsi as usize).min(256);
            let mut reply = [0u8; 256];
            if reply_len == 0 || !vcpu.read_guest_gpa_slice(wire_gpa, &mut reply[..reply_len]) {
                return Err(format!("Clone {clone_id} failed reading reply wire"));
            }
            let spec = probe
                .launch_spec
                .ok_or_else(|| format!("Clone {clone_id} hit CLONE_DONE without CLONE_LAUNCH"))?;
            let verdict = agent_bridge
                .verify_clone_reply(spec, &reply[..reply_len])
                .map_err(|e| format!("Clone {clone_id} win_agent_proto verify failed: {e:?}"))?;
            probe.agent_verdict = Some(verdict);
            Ok(VmcallFlow::Done)
        }
        other => Err(format!(
            "Clone {clone_id} unexpected VMCALL {other:#x} rip={guest_rip:#x}"
        )),
    }
}
