use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use crate::nvgpu_ui;
use cranos_runtime::vulkan::{
    CompositeDestination, VenusSession, VkImage, execute_venus_session_into, teardown_venus_session,
};

use super::super::state::{
    KernelVenusBackend, NativeVulkanDevice, TOTAL_SUBMITS, TOTAL_VENUS_CMDS,
    TOTAL_ZERO_COPY_PRESENTS,
};

impl NativeVulkanDevice {
    /// Zero-copy `vkQueuePresentKHR`: copies a `DEVICE_LOCAL` VRAM `VkImage` directly into the
    /// live UEFI GOP scanout framebuffer rectangle `(dst_x, dst_y)` over `0xC5B5` DMA.
    pub fn queue_present_khr(
        &mut self,
        image: VkImage,
        dst_x: u32,
        dst_y: u32,
        pace_vsync: bool,
    ) -> Result<nvgpu_ui::PresentStats, String> {
        let (src_va, img) = self
            .state
            .image_gpu_va(image)
            .ok_or_else(|| String::from("unbound swapchain VkImage"))?;
        let stats = nvgpu_ui::present_vram_rect(
            src_va,
            img.pitch_bytes,
            dst_x,
            dst_y,
            img.width,
            img.height,
            pace_vsync,
        )?;
        self.state.total_presents += 1;
        TOTAL_ZERO_COPY_PRESENTS.fetch_add(1, Ordering::Relaxed);
        Ok(stats)
    }

    /// Executes a VirtIO-GPU Venus wire command stream against a persistent [`VenusSession`]
    /// on bare-metal CranOS Vulkan, writing encoded reply bytes directly into `replies_out`.
    pub fn execute_venus_session_stream_into(
        &mut self,
        session: &mut VenusSession,
        stream: &[u8],
        composite_dst: Option<CompositeDestination>,
        replies_out: &mut Vec<u8>,
    ) -> Result<usize, String> {
        let prev_submits = self.state.total_submits;
        let mut backend = KernelVenusBackend {
            vram: &mut self.vram,
            composite_dst,
            actual_presents: 0,
        };
        let cmds = execute_venus_session_into(
            &self.props,
            &mut self.state,
            session,
            stream,
            &mut backend,
            replies_out,
        )
        .map_err(String::from)?;

        TOTAL_SUBMITS.fetch_add(
            self.state.total_submits.saturating_sub(prev_submits),
            Ordering::Relaxed,
        );
        TOTAL_ZERO_COPY_PRESENTS.fetch_add(backend.actual_presents, Ordering::Relaxed);
        TOTAL_VENUS_CMDS.fetch_add(cmds as u64, Ordering::Relaxed);
        Ok(cmds)
    }

    /// Executes a VirtIO-GPU Venus wire command stream against a persistent [`VenusSession`]
    /// on bare-metal CranOS Vulkan (retaining handles and VRAM across batches, supporting
    /// `SwapchainKHR` creation, acquire, and zero-copy clipped VRAM-to-PDISP present).
    pub fn execute_venus_session_stream(
        &mut self,
        session: &mut VenusSession,
        stream: &[u8],
        composite_dst: Option<CompositeDestination>,
    ) -> Result<(usize, Vec<u8>), String> {
        let mut out = Vec::new();
        let cmds =
            self.execute_venus_session_stream_into(session, stream, composite_dst, &mut out)?;
        Ok((cmds, out))
    }

    /// Reclaims every Vulkan handle and VRAM block owned by `session`.
    pub fn teardown_venus_session(&mut self, session: &mut VenusSession) {
        let mut backend = KernelVenusBackend {
            vram: &mut self.vram,
            composite_dst: None,
            actual_presents: 0,
        };
        teardown_venus_session(&mut self.state, session, &mut backend);
    }

    /// Decodes and executes a one-shot VirtIO-GPU Venus binary command stream natively on
    /// bare-metal CranOS Vulkan with ZERO Linux `gpu-service` micro-VM, reclaiming all
    /// temporary handles and VRAM on completion.
    pub fn execute_venus_stream(&mut self, stream: &[u8]) -> Result<(usize, Vec<u8>), String> {
        let mut session = VenusSession::new();
        let res = self.execute_venus_session_stream(&mut session, stream, None);
        self.teardown_venus_session(&mut session);
        res
    }
}
