use alloc::string::String;
use alloc::vec::Vec;

use crate::nvgpu_3d::emit_flush_wfi;
use crate::nvgpu_exec;
use cranos_runtime::vulkan::{VkBuffer, VkImage};

use super::super::state::{NativePipeline, NativeVulkanDevice};
use super::queue::SubmitState;

pub(super) fn flush_pb(pb: &mut Vec<u32>, tag: &str) -> Result<(), String> {
    if pb.is_empty() {
        return Ok(());
    }
    emit_flush_wfi(pb);
    nvgpu_exec::with_compute(|st| {
        let _ = st.submit_gr_sync(pb, 2000, tag)?;
        st.fb_flush();
        Ok(())
    })?;
    pb.clear();
    Ok(())
}

impl NativeVulkanDevice {
    pub(super) fn exec_dispatch(
        &self,
        submit: &mut SubmitState,
        group_x: u32,
    ) -> Result<(), String> {
        flush_pb(&mut submit.pb, "cranos_vk_pre_compute")?;
        let Some(NativePipeline::Compute {
            prog_va,
            kernel,
            param_bytes,
            param_len,
            block_x,
            ..
        }) = submit.active_compute
        else {
            return Err(String::from("no compute pipeline bound"));
        };
        nvgpu_exec::with_compute(|st| {
            st.launch_single_sync(
                kernel,
                prog_va,
                group_x.max(1),
                block_x.max(1),
                &param_bytes[..param_len],
            )?;
            st.fb_flush();
            Ok(())
        })?;
        submit.dispatches += 1;
        Ok(())
    }

    pub(super) fn exec_copy_buffer(
        &self,
        submit: &mut SubmitState,
        src: VkBuffer,
        src_offset: u64,
        dst: VkBuffer,
        dst_offset: u64,
        size: u64,
    ) -> Result<(), String> {
        flush_pb(&mut submit.pb, "cranos_vk_pre_copy")?;
        let (src_va, _) = self
            .state
            .buffer_gpu_va(src)
            .ok_or_else(|| String::from("unbound src VkBuffer"))?;
        let (dst_va, _) = self
            .state
            .buffer_gpu_va(dst)
            .ok_or_else(|| String::from("unbound dst VkBuffer"))?;
        nvgpu_exec::with_compute(|st| {
            st.dma_copy_sync(dst_va + dst_offset, src_va + src_offset, size as usize)?;
            st.fb_flush();
            Ok(())
        })?;
        submit.dma_copies += 1;
        Ok(())
    }

    pub(super) fn exec_copy_image_to_buffer(
        &self,
        submit: &mut SubmitState,
        src_image: VkImage,
        dst_buffer: VkBuffer,
        dst_offset: u64,
    ) -> Result<(), String> {
        flush_pb(&mut submit.pb, "cranos_vk_pre_img_copy")?;
        let (src_va, img) = self
            .state
            .image_gpu_va(src_image)
            .ok_or_else(|| String::from("unbound src VkImage"))?;
        let (dst_va, _) = self
            .state
            .buffer_gpu_va(dst_buffer)
            .ok_or_else(|| String::from("unbound dst VkBuffer"))?;
        let bytes = (img.pitch_bytes as usize).saturating_mul(img.height as usize);
        nvgpu_exec::with_compute(|st| {
            st.dma_copy_sync(dst_va + dst_offset, src_va, bytes)?;
            st.fb_flush();
            Ok(())
        })?;
        submit.dma_copies += 1;
        Ok(())
    }
}
