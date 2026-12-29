use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::format_debug_err;
use cranos_runtime::vulkan::{
    AcquiredStereoEyePair, StereoSwapchain, SubmittedStereoFrame, VK_IMAGE_USAGE_COLOR_ATTACHMENT,
    VK_IMAGE_USAGE_SAMPLED, VK_IMAGE_USAGE_STORAGE, VK_IMAGE_USAGE_TRANSFER_SRC, VkDeviceMemory,
    VkFormat, VkImage, VkSwapchain,
};

use super::super::state::{NativeVulkanDevice, TOTAL_ZERO_COPY_PRESENTS};

impl NativeVulkanDevice {
    /// Allocates a multi-buffered `DEVICE_LOCAL` VRAM swapchain ready for zero-copy PDISP scanout.
    /// Rolls back all previously allocated buffers if any image allocation fails.
    pub fn create_swapchain_vram(
        &mut self,
        width: u32,
        height: u32,
        format: VkFormat,
        image_count: usize,
    ) -> Result<(VkSwapchain, Vec<(VkImage, VkDeviceMemory)>), String> {
        self.create_swapchain_vram_with_pitch(width, height, format, image_count, None)
    }

    /// Allocates a multi-buffered `DEVICE_LOCAL` VRAM swapchain with an optional explicit padded
    /// row pitch in bytes, rolling back all allocated buffers on any failure.
    pub fn create_swapchain_vram_with_pitch(
        &mut self,
        width: u32,
        height: u32,
        format: VkFormat,
        image_count: usize,
        explicit_pitch_bytes: Option<u32>,
    ) -> Result<(VkSwapchain, Vec<(VkImage, VkDeviceMemory)>), String> {
        let count = image_count.clamp(2, 4);
        let mut pairs: Vec<(VkImage, VkDeviceMemory)> = Vec::with_capacity(count);
        let mut handles: Vec<VkImage> = Vec::with_capacity(count);
        let usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT
            | VK_IMAGE_USAGE_STORAGE
            | VK_IMAGE_USAGE_SAMPLED
            | VK_IMAGE_USAGE_TRANSFER_SRC;
        let rollback = |this: &mut Self, allocated: Vec<(VkImage, VkDeviceMemory)>| {
            for (img, mem) in allocated {
                let _ = this.state.destroy_image(img);
                let _ = this.free_vram(mem);
            }
        };
        for _ in 0..count {
            let img_res = match explicit_pitch_bytes {
                Some(pitch) => self
                    .state
                    .create_image_with_pitch(width, height, format, usage, pitch),
                None => self.state.create_image(width, height, format, usage),
            };
            let img = match img_res {
                Ok(img) => img,
                Err(r) => {
                    rollback(self, pairs);
                    return Err(format_debug_err("swapchain create_image failed: ", &r));
                }
            };
            let bytes = self.state.image_byte_size(img).unwrap_or(0);
            let mem = match self.alloc_vram(bytes, 4096) {
                Ok(mem) => mem,
                Err(e) => {
                    let _ = self.state.destroy_image(img);
                    rollback(self, pairs);
                    return Err(e);
                }
            };
            if let Err(r) = self.state.bind_image_memory(img, mem, 0) {
                let _ = self.state.destroy_image(img);
                let _ = self.free_vram(mem);
                rollback(self, pairs);
                return Err(format_debug_err("swapchain bind_image_memory failed: ", &r));
            }
            handles.push(img);
            pairs.push((img, mem));
        }
        match self.state.create_swapchain(width, height, format, handles) {
            Ok(sc) => Ok((sc, pairs)),
            Err(r) => {
                rollback(self, pairs);
                Err(format_debug_err("create_swapchain failed: ", &r))
            }
        }
    }

    /// Destroys a VRAM-backed swapchain and reclaims all of its images and VRAM blocks.
    pub fn destroy_swapchain_vram(
        &mut self,
        swapchain: VkSwapchain,
        backing: &[(VkImage, VkDeviceMemory)],
    ) {
        let _ = self.state.destroy_swapchain(swapchain);
        for &(img, mem) in backing {
            let _ = self.state.destroy_image(img);
            let _ = self.free_vram(mem);
        }
    }

    /// Pairs left + right eye VRAM swapchains for direct bare-metal stereo VR submission.
    pub fn create_stereo_swapchain(
        &self,
        left: VkSwapchain,
        right: VkSwapchain,
    ) -> Result<StereoSwapchain, String> {
        StereoSwapchain::new(&self.state, left, right)
            .map_err(|r| format_debug_err("create_stereo_swapchain failed: ", &r))
    }

    pub fn acquire_stereo_pair(
        &mut self,
        stereo: &mut StereoSwapchain,
    ) -> Result<AcquiredStereoEyePair, String> {
        stereo
            .acquire_pair(&mut self.state)
            .map_err(|r| format_debug_err("acquire_stereo_pair failed: ", &r))
    }

    pub fn submit_stereo_pair(
        &mut self,
        stereo: &mut StereoSwapchain,
        left_index: u32,
        right_index: u32,
    ) -> Result<SubmittedStereoFrame, String> {
        let frame = stereo
            .submit_pair(&mut self.state, left_index, right_index)
            .map_err(|r| format_debug_err("submit_stereo_pair failed: ", &r))?;
        TOTAL_ZERO_COPY_PRESENTS.fetch_add(2, Ordering::Relaxed);
        Ok(frame)
    }
}
