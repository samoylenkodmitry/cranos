use alloc::string::String;
use alloc::vec::Vec;

use crate::nvgpu_exec;
use crate::vram_arbiter;
use cranos_runtime::kernel_60hz_livewin_gpu_hotpath::write_vulkan_slab_oom_into;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::format_debug_err;
use cranos_runtime::live_surface_batch::FlatHandleMap;
use cranos_runtime::vulkan::{
    PhysicalDeviceProperties, VkDeviceMemory, VramSlab, VulkanDeviceState,
};

use super::super::state::{NativeVulkanDevice, ensure_vulkan_slab};

impl NativeVulkanDevice {
    pub fn create() -> Result<Self, String> {
        let slab = ensure_vulkan_slab()?;
        let vram_bytes = if vram_arbiter::mode() == vram_arbiter::VramPoolMode::DesktopOnly {
            7952u64 << 20
        } else {
            slab.size
        };
        Ok(Self {
            props: PhysicalDeviceProperties::turing_tu106m(vram_bytes, 256u64 << 20),
            state: VulkanDeviceState::new(),
            vram: VramSlab::new(slab.gpu_va, slab.size),
            pipelines: FlatHandleMap::with_capacity(16),
            next_pipeline: 1,
            submit_pb: Vec::with_capacity(192),
            submit_transient_vram: Vec::new(),
            present_calls_scratch: Vec::new(),
            composite_calls_scratch: Vec::new(),
            venus_replies_scratch: Vec::new(),
        })
    }

    pub fn vram_used_bytes(&self) -> u64 {
        self.vram.used_bytes()
    }

    pub fn alloc_vram(&mut self, size_bytes: u64, align: u64) -> Result<VkDeviceMemory, String> {
        self.vram
            .alloc(&mut self.state, size_bytes, align)
            .map_err(|_| {
                let mut out = String::with_capacity(80);
                write_vulkan_slab_oom_into(
                    &mut out,
                    size_bytes >> 10,
                    self.vram.free_bytes() >> 10,
                    self.vram.largest_free_block() >> 10,
                );
                out
            })
    }

    pub fn free_vram(&mut self, mem: VkDeviceMemory) -> Result<(), String> {
        self.vram
            .free(&mut self.state, mem)
            .map_err(|r| format_debug_err("VRAM sub-allocator free failed: ", &r))
    }

    pub fn upload_memory(
        &self,
        mem: VkDeviceMemory,
        offset: u64,
        bytes: &[u8],
    ) -> Result<(), String> {
        let alloc = self
            .state
            .memories
            .get(&mem)
            .ok_or_else(|| String::from("invalid VkDeviceMemory"))?;
        let end = offset
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| String::from("upload range overflow"))?;
        if end > alloc.size_bytes {
            return Err(String::from("upload exceeds VkDeviceMemory size"));
        }
        nvgpu_exec::with_compute(|st| st.upload_bytes_to_vram(alloc.gpu_va + offset, bytes))
    }

    pub fn download_memory(
        &self,
        mem: VkDeviceMemory,
        offset: u64,
        out: &mut [u8],
    ) -> Result<(), String> {
        let alloc = self
            .state
            .memories
            .get(&mem)
            .ok_or_else(|| String::from("invalid VkDeviceMemory"))?;
        let end = offset
            .checked_add(out.len() as u64)
            .ok_or_else(|| String::from("download range overflow"))?;
        if end > alloc.size_bytes {
            return Err(String::from("download exceeds VkDeviceMemory size"));
        }
        nvgpu_exec::with_compute(|st| st.download_bytes_from_vram(alloc.gpu_va + offset, out))
    }
}
