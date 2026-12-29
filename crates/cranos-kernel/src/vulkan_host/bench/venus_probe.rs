use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use crate::cpu;
use cranos_runtime::live_surface_batch::{decode_hex_into, write_hex_lower};
use cranos_runtime::vr_livewin_gpucomp_hotpath::write_venus_exec_json_prefix_into;
use cranos_runtime::vulkan::{
    VK_API_VERSION_1_2, VK_BUFFER_USAGE_VERTEX_BUFFER, VN_CMD_FLAG_GENERATE_REPLY, VenusCommand,
    VenusSession, VkResult, decode_venus_replies, encode_venus_command,
};

use super::super::state::{LAST_VENUS_US, NativeVulkanDevice, ensure_turing_ready};

pub(super) struct VenusRoundtripOutcome {
    pub(super) venus_all_success: bool,
    pub(super) venus_cmds: usize,
    pub(super) venus_replies_len: usize,
    pub(super) venus_us: u64,
}

pub(super) fn run_venus_roundtrip(
    dev: &mut NativeVulkanDevice,
) -> Result<VenusRoundtripOutcome, String> {
    // ---- 5. Native Bare-Metal VirtIO-GPU Venus Wire Roundtrip (0 Linux VMs!) ----
    let mut venus_cs = Vec::with_capacity(256);
    for cmd in [
        VenusCommand::CreateInstance {
            instance_id: 1,
            api_version: VK_API_VERSION_1_2,
        },
        VenusCommand::EnumeratePhysicalDevices { instance_id: 1 },
        VenusCommand::GetPhysicalDeviceProperties { phys_dev_id: 1 },
        VenusCommand::GetPhysicalDeviceMemoryProperties { phys_dev_id: 1 },
        VenusCommand::CreateDevice {
            phys_dev_id: 1,
            device_id: 10,
        },
        VenusCommand::AllocateMemory {
            device_id: 10,
            memory_id: 20,
            size_bytes: 65536,
            memory_type_index: 0,
        },
        VenusCommand::CreateBuffer {
            device_id: 10,
            buffer_id: 30,
            size_bytes: 4096,
            usage: VK_BUFFER_USAGE_VERTEX_BUFFER,
        },
        VenusCommand::BindBufferMemory {
            device_id: 10,
            buffer_id: 30,
            memory_id: 20,
            offset: 0,
        },
        VenusCommand::CreateSemaphore {
            device_id: 10,
            semaphore_id: 40,
            initial_value: 0,
        },
        VenusCommand::CreateFence {
            device_id: 10,
            fence_id: 50,
            signaled: false,
        },
        VenusCommand::QueueSubmit {
            queue_id: 1,
            fence_id: 50,
            signal_semaphore_id: 40,
            signal_value: 7,
        },
        VenusCommand::WaitForFences {
            device_id: 10,
            fence_id: 50,
        },
        VenusCommand::DeviceWaitIdle { device_id: 10 },
    ] {
        encode_venus_command(&mut venus_cs, VN_CMD_FLAG_GENERATE_REPLY, cmd);
    }
    let t_v0 = cpu::now_nanos();
    let (venus_cmds, venus_reply_bytes) = dev.execute_venus_stream(&venus_cs)?;
    let venus_us = cpu::now_nanos().saturating_sub(t_v0) / 1000;
    LAST_VENUS_US.store(venus_us, Ordering::Relaxed);
    let venus_replies = decode_venus_replies(&venus_reply_bytes).map_err(String::from)?;
    let venus_all_success = venus_replies.len() == venus_cmds
        && venus_replies
            .iter()
            .all(|&(_, res, _)| res == VkResult::Success.as_i32());

    Ok(VenusRoundtripOutcome {
        venus_all_success,
        venus_cmds,
        venus_replies_len: venus_replies.len(),
        venus_us,
    })
}

/// Decodes a hex-encoded VirtIO-GPU Venus wire stream and executes it natively on bare-metal
/// CranOS Vulkan (`NativeVulkanDevice`) with zero Linux `gpu-service` VM.
pub fn execute_venus_hex(hex: &str) -> Result<String, String> {
    let mut bytes = Vec::with_capacity(hex.len() / 2);
    decode_hex_into(hex, 131_072, &mut bytes).map_err(String::from)?;
    let _ = ensure_turing_ready()?;
    let mut dev = NativeVulkanDevice::create()?;
    let mut session = VenusSession::new();
    let mut reply_bytes = core::mem::take(&mut dev.venus_replies_scratch);
    let t0 = cpu::now_nanos();
    let res = dev.execute_venus_session_stream_into(&mut session, &bytes, None, &mut reply_bytes);
    dev.teardown_venus_session(&mut session);
    let cmds = res?;
    let us = cpu::now_nanos().saturating_sub(t0) / 1000;
    let mut out = String::with_capacity(112 + reply_bytes.len().saturating_mul(2));
    write_venus_exec_json_prefix_into(&mut out, cmds, reply_bytes.len(), us);
    write_hex_lower(&mut out, &reply_bytes);
    out.push_str("\"}\n");
    Ok(out)
}
