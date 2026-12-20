//! Native `no_std` CranOS Vulkan 1.2 core object model, command buffer recorder, timeline
//! semaphores, memory/heap model, and VirtIO-GPU Venus (`vn_protocol`) wire codec (Phase 6).
//!
//! Eliminates the Linux `gpu-service` VM cold-boot tax for bare-metal Turing (`sm_75`) graphics,
//! compute, and direct VRAM-to-PDISP scanout while sharing one strongly-typed command/protocol
//! core between the kernel executor (`vulkan_host.rs`) and host tests.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

pub const VK_API_VERSION_1_2: u32 = (1 << 22) | (2 << 12);
pub const VK_VENDOR_NVIDIA: u32 = 0x10DE;
pub const VK_DEVICE_TU106M: u32 = 0x1F10;

/// Vulkan `VkResult` status codes (Khronos spec §2.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum VkResult {
    Success = 0,
    NotReady = 1,
    Timeout = 2,
    SuboptimalKhr = 1000001003,
    ErrorOutOfHostMemory = -1,
    ErrorOutOfDeviceMemory = -2,
    ErrorInitializationFailed = -3,
    ErrorDeviceLost = -4,
    ErrorMemoryMapFailed = -5,
    ErrorFeatureNotPresent = -8,
    ErrorFormatNotSupported = -11,
    ErrorInvalidShader = -1000012000,
}

impl VkResult {
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

/// Core Vulkan `VkFormat` values natively accelerated by Turing `0xC597`/`0xC5B5`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum VkFormat {
    Undefined = 0,
    R8Unorm = 9,
    R8G8B8A8Unorm = 37,
    R8G8B8A8Srgb = 43,
    B8G8R8A8Unorm = 44,
    B8G8R8A8Srgb = 50,
    R32G32Sfloat = 103,
    R32G32B32A32Sfloat = 109,
    D32Sfloat = 126,
}

impl VkFormat {
    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Undefined),
            9 => Some(Self::R8Unorm),
            37 => Some(Self::R8G8B8A8Unorm),
            43 => Some(Self::R8G8B8A8Srgb),
            44 => Some(Self::B8G8R8A8Unorm),
            50 => Some(Self::B8G8R8A8Srgb),
            103 => Some(Self::R32G32Sfloat),
            109 => Some(Self::R32G32B32A32Sfloat),
            126 => Some(Self::D32Sfloat),
            _ => None,
        }
    }

    pub const fn bytes_per_pixel(self) -> u32 {
        match self {
            Self::Undefined => 0,
            Self::R8Unorm => 1,
            Self::R8G8B8A8Unorm
            | Self::R8G8B8A8Srgb
            | Self::B8G8R8A8Unorm
            | Self::B8G8R8A8Srgb
            | Self::D32Sfloat => 4,
            Self::R32G32Sfloat => 8,
            Self::R32G32B32A32Sfloat => 16,
        }
    }
}

pub const VK_MEMORY_PROPERTY_DEVICE_LOCAL: u32 = 1 << 0;
pub const VK_MEMORY_PROPERTY_HOST_VISIBLE: u32 = 1 << 1;
pub const VK_MEMORY_PROPERTY_HOST_COHERENT: u32 = 1 << 2;
pub const VK_MEMORY_PROPERTY_HOST_CACHED: u32 = 1 << 3;

pub const VK_BUFFER_USAGE_TRANSFER_SRC: u32 = 1 << 0;
pub const VK_BUFFER_USAGE_TRANSFER_DST: u32 = 1 << 1;
pub const VK_BUFFER_USAGE_UNIFORM_BUFFER: u32 = 1 << 4;
pub const VK_BUFFER_USAGE_STORAGE_BUFFER: u32 = 1 << 5;
pub const VK_BUFFER_USAGE_INDEX_BUFFER: u32 = 1 << 6;
pub const VK_BUFFER_USAGE_VERTEX_BUFFER: u32 = 1 << 7;

pub const VK_IMAGE_USAGE_TRANSFER_SRC: u32 = 1 << 0;
pub const VK_IMAGE_USAGE_TRANSFER_DST: u32 = 1 << 1;
pub const VK_IMAGE_USAGE_SAMPLED: u32 = 1 << 2;
pub const VK_IMAGE_USAGE_STORAGE: u32 = 1 << 3;
pub const VK_IMAGE_USAGE_COLOR_ATTACHMENT: u32 = 1 << 4;
pub const VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT: u32 = 1 << 5;

pub const VK_QUEUE_GRAPHICS_BIT: u32 = 1 << 0;
pub const VK_QUEUE_COMPUTE_BIT: u32 = 1 << 1;
pub const VK_QUEUE_TRANSFER_BIT: u32 = 1 << 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum VkPipelineBindPoint {
    Graphics = 0,
    Compute = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum VkPrimitiveTopology {
    TriangleList = 3,
    TriangleStrip = 4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum VkAttachmentLoadOp {
    Load = 0,
    Clear = 1,
    DontCare = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum VkImageLayout {
    Undefined = 0,
    General = 1,
    ColorAttachmentOptimal = 2,
    ShaderReadOnlyOptimal = 5,
    TransferSrcOptimal = 6,
    TransferDstOptimal = 7,
    PresentSrcKhr = 1000001002,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VkDeviceMemory(pub u64);
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VkBuffer(pub u64);
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VkImage(pub u64);
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VkPipeline(pub u64);
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VkSemaphore(pub u64);
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VkFence(pub u64);
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VkSampler(pub u64);
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VkDescriptorSet(pub u64);
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VkSwapchain(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SamplerDesc {
    pub handle: VkSampler,
    pub linear_filter: bool,
    pub clamp_to_edge: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DescriptorSetDesc {
    pub handle: VkDescriptorSet,
    pub uniform_buffer: Option<(u32, VkBuffer, u64, u32)>,
    pub sampled_image: Option<(VkImage, VkSampler)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SwapchainDesc {
    pub handle: VkSwapchain,
    pub width: u32,
    pub height: u32,
    pub format: VkFormat,
    pub images: Vec<VkImage>,
    pub next_acquire: usize,
    pub presents: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryHeap {
    pub size_bytes: u64,
    pub device_local: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryType {
    pub property_flags: u32,
    pub heap_index: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueueFamilyProperties {
    pub queue_flags: u32,
    pub queue_count: u32,
    pub timestamp_valid_bits: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhysicalDeviceProperties {
    pub api_version: u32,
    pub driver_version: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub sm_version: u32,
    pub device_name: String,
    pub max_image_dimension_2d: u32,
    pub max_compute_work_group_invocations: u32,
    pub memory_heaps: [MemoryHeap; 2],
    pub memory_types: [MemoryType; 2],
    pub queue_family: QueueFamilyProperties,
}

impl PhysicalDeviceProperties {
    pub fn turing_tu106m(vram_bytes: u64, host_staging_bytes: u64) -> Self {
        Self {
            api_version: VK_API_VERSION_1_2,
            driver_version: 1,
            vendor_id: VK_VENDOR_NVIDIA,
            device_id: VK_DEVICE_TU106M,
            sm_version: 75,
            device_name: String::from("CranOS Native Vulkan (Turing TU106M sm_75)"),
            max_image_dimension_2d: 16384,
            max_compute_work_group_invocations: 1024,
            memory_heaps: [
                MemoryHeap {
                    size_bytes: vram_bytes,
                    device_local: true,
                },
                MemoryHeap {
                    size_bytes: host_staging_bytes,
                    device_local: false,
                },
            ],
            memory_types: [
                MemoryType {
                    property_flags: VK_MEMORY_PROPERTY_DEVICE_LOCAL,
                    heap_index: 0,
                },
                MemoryType {
                    property_flags: VK_MEMORY_PROPERTY_HOST_VISIBLE
                        | VK_MEMORY_PROPERTY_HOST_COHERENT
                        | VK_MEMORY_PROPERTY_HOST_CACHED,
                    heap_index: 1,
                },
            ],
            queue_family: QueueFamilyProperties {
                queue_flags: VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT,
                queue_count: 1,
                timestamp_valid_bits: 64,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryAllocation {
    pub handle: VkDeviceMemory,
    pub size_bytes: u64,
    pub memory_type_index: u32,
    pub gpu_va: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferDesc {
    pub handle: VkBuffer,
    pub size_bytes: u64,
    pub usage: u32,
    pub bound_memory: Option<(VkDeviceMemory, u64)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageDesc {
    pub handle: VkImage,
    pub width: u32,
    pub height: u32,
    pub format: VkFormat,
    pub usage: u32,
    pub pitch_bytes: u32,
    pub layout: VkImageLayout,
    pub bound_memory: Option<(VkDeviceMemory, u64)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimelineSemaphore {
    pub handle: VkSemaphore,
    pub value: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FenceState {
    pub handle: VkFence,
    pub signaled: bool,
}

/// One recorded Vulkan command buffer instruction executed by the Turing backend.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RecordedCmd {
    BeginRenderPass {
        color_image: VkImage,
        load_op: VkAttachmentLoadOp,
        clear_rgba: [f32; 4],
        width: u32,
        height: u32,
        depth_image: Option<VkImage>,
        clear_depth: Option<f32>,
    },
    EndRenderPass,
    BindPipeline {
        bind_point: VkPipelineBindPoint,
        pipeline: VkPipeline,
    },
    SetViewport {
        x: f32,
        y: f32,
        width: f32,
        height: f32,
    },
    SetScissor {
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    },
    BindVertexBuffer {
        binding: u32,
        buffer: VkBuffer,
        offset: u64,
        stride: u32,
    },
    BindIndexBuffer {
        buffer: VkBuffer,
        offset: u64,
        is_u32: bool,
    },
    BindUniformBuffer {
        pixel_stage: bool,
        slot: u32,
        buffer: VkBuffer,
        offset: u64,
        size: u32,
    },
    BindDescriptorSet {
        pixel_stage: bool,
        descriptor_set: VkDescriptorSet,
    },
    Draw {
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    DrawIndexed {
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    },
    Dispatch {
        group_x: u32,
        group_y: u32,
        group_z: u32,
    },
    CopyBuffer {
        src: VkBuffer,
        src_offset: u64,
        dst: VkBuffer,
        dst_offset: u64,
        size: u64,
    },
    CopyImageToBuffer {
        src_image: VkImage,
        dst_buffer: VkBuffer,
        dst_offset: u64,
    },
    PipelineBarrier {
        src_stage_mask: u32,
        dst_stage_mask: u32,
    },
}

/// Reusable recorded Vulkan command buffer.
#[derive(Clone, Debug, Default)]
pub struct CommandBuffer {
    pub cmds: Vec<RecordedCmd>,
    pub recording: bool,
}

impl CommandBuffer {
    pub fn new() -> Self {
        Self {
            cmds: Vec::new(),
            recording: false,
        }
    }

    pub fn begin(&mut self) {
        self.cmds.clear();
        self.recording = true;
    }

    pub fn push(&mut self, cmd: RecordedCmd) -> Result<(), VkResult> {
        if !self.recording {
            return Err(VkResult::ErrorInitializationFailed);
        }
        self.cmds.push(cmd);
        Ok(())
    }

    pub fn end(&mut self) -> Result<(), VkResult> {
        if !self.recording {
            return Err(VkResult::ErrorInitializationFailed);
        }
        self.recording = false;
        Ok(())
    }
}

/// Pure `no_std` Vulkan logical device object registry & lifetime validator.
pub struct VulkanDeviceState {
    next_handle: u64,
    pub memories: BTreeMap<VkDeviceMemory, MemoryAllocation>,
    pub buffers: BTreeMap<VkBuffer, BufferDesc>,
    pub images: BTreeMap<VkImage, ImageDesc>,
    pub semaphores: BTreeMap<VkSemaphore, TimelineSemaphore>,
    pub fences: BTreeMap<VkFence, FenceState>,
    pub samplers: BTreeMap<VkSampler, SamplerDesc>,
    pub descriptor_sets: BTreeMap<VkDescriptorSet, DescriptorSetDesc>,
    pub swapchains: BTreeMap<VkSwapchain, SwapchainDesc>,
    pub total_submits: u64,
    pub total_presents: u64,
    pub total_venus_cmds: u64,
}

impl VulkanDeviceState {
    pub fn new() -> Self {
        Self {
            next_handle: 1,
            memories: BTreeMap::new(),
            buffers: BTreeMap::new(),
            images: BTreeMap::new(),
            semaphores: BTreeMap::new(),
            fences: BTreeMap::new(),
            samplers: BTreeMap::new(),
            descriptor_sets: BTreeMap::new(),
            swapchains: BTreeMap::new(),
            total_submits: 0,
            total_presents: 0,
            total_venus_cmds: 0,
        }
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(1).max(1);
        id
    }

    pub fn register_memory(
        &mut self,
        size_bytes: u64,
        memory_type_index: u32,
        gpu_va: u64,
    ) -> Result<VkDeviceMemory, VkResult> {
        if size_bytes == 0 || memory_type_index >= 2 {
            return Err(VkResult::ErrorOutOfDeviceMemory);
        }
        let handle = VkDeviceMemory(self.alloc_id());
        self.memories.insert(
            handle,
            MemoryAllocation {
                handle,
                size_bytes,
                memory_type_index,
                gpu_va,
            },
        );
        Ok(handle)
    }

    pub fn free_memory(&mut self, handle: VkDeviceMemory) -> bool {
        self.memories.remove(&handle).is_some()
    }

    pub fn create_buffer(&mut self, size_bytes: u64, usage: u32) -> Result<VkBuffer, VkResult> {
        if size_bytes == 0 {
            return Err(VkResult::ErrorOutOfDeviceMemory);
        }
        let handle = VkBuffer(self.alloc_id());
        self.buffers.insert(
            handle,
            BufferDesc {
                handle,
                size_bytes,
                usage,
                bound_memory: None,
            },
        );
        Ok(handle)
    }

    pub fn bind_buffer_memory(
        &mut self,
        buffer: VkBuffer,
        memory: VkDeviceMemory,
        offset: u64,
    ) -> Result<u64, VkResult> {
        let mem = *self
            .memories
            .get(&memory)
            .ok_or(VkResult::ErrorOutOfDeviceMemory)?;
        let buf = self
            .buffers
            .get_mut(&buffer)
            .ok_or(VkResult::ErrorInitializationFailed)?;
        let end = offset
            .checked_add(buf.size_bytes)
            .ok_or(VkResult::ErrorOutOfDeviceMemory)?;
        if end > mem.size_bytes {
            return Err(VkResult::ErrorOutOfDeviceMemory);
        }
        buf.bound_memory = Some((memory, offset));
        Ok(mem.gpu_va + offset)
    }

    pub fn buffer_gpu_va(&self, buffer: VkBuffer) -> Option<(u64, u64)> {
        let buf = self.buffers.get(&buffer)?;
        let (mem_h, off) = buf.bound_memory?;
        let mem = self.memories.get(&mem_h)?;
        Some((mem.gpu_va + off, buf.size_bytes))
    }

    pub fn destroy_buffer(&mut self, handle: VkBuffer) -> bool {
        self.buffers.remove(&handle).is_some()
    }

    pub fn create_image(
        &mut self,
        width: u32,
        height: u32,
        format: VkFormat,
        usage: u32,
    ) -> Result<VkImage, VkResult> {
        let bpp = format.bytes_per_pixel();
        if width == 0 || height == 0 || bpp == 0 {
            return Err(VkResult::ErrorFormatNotSupported);
        }
        // 256-byte row pitch alignment required by Turing `0xC597` color target & `0xC5B5` DMA.
        let raw_pitch = width.checked_mul(bpp).ok_or(VkResult::ErrorOutOfDeviceMemory)?;
        let pitch_bytes = (raw_pitch + 255) & !255;
        let handle = VkImage(self.alloc_id());
        self.images.insert(
            handle,
            ImageDesc {
                handle,
                width,
                height,
                format,
                usage,
                pitch_bytes,
                layout: VkImageLayout::Undefined,
                bound_memory: None,
            },
        );
        Ok(handle)
    }

    pub fn image_byte_size(&self, image: VkImage) -> Option<u64> {
        let img = self.images.get(&image)?;
        Some((img.pitch_bytes as u64).saturating_mul(img.height as u64))
    }

    pub fn bind_image_memory(
        &mut self,
        image: VkImage,
        memory: VkDeviceMemory,
        offset: u64,
    ) -> Result<u64, VkResult> {
        let mem = *self
            .memories
            .get(&memory)
            .ok_or(VkResult::ErrorOutOfDeviceMemory)?;
        let img = self
            .images
            .get_mut(&image)
            .ok_or(VkResult::ErrorInitializationFailed)?;
        let need = (img.pitch_bytes as u64).saturating_mul(img.height as u64);
        let end = offset.checked_add(need).ok_or(VkResult::ErrorOutOfDeviceMemory)?;
        if end > mem.size_bytes {
            return Err(VkResult::ErrorOutOfDeviceMemory);
        }
        img.bound_memory = Some((memory, offset));
        Ok(mem.gpu_va + offset)
    }

    pub fn image_gpu_va(&self, image: VkImage) -> Option<(u64, ImageDesc)> {
        let img = *self.images.get(&image)?;
        let (mem_h, off) = img.bound_memory?;
        let mem = self.memories.get(&mem_h)?;
        Some((mem.gpu_va + off, img))
    }

    pub fn destroy_image(&mut self, handle: VkImage) -> bool {
        self.images.remove(&handle).is_some()
    }

    pub fn create_semaphore(&mut self, initial_value: u64) -> VkSemaphore {
        let handle = VkSemaphore(self.alloc_id());
        self.semaphores.insert(
            handle,
            TimelineSemaphore {
                handle,
                value: initial_value,
            },
        );
        handle
    }

    pub fn signal_semaphore(&mut self, handle: VkSemaphore, value: u64) -> Result<(), VkResult> {
        let sem = self
            .semaphores
            .get_mut(&handle)
            .ok_or(VkResult::ErrorInitializationFailed)?;
        if value < sem.value {
            return Err(VkResult::ErrorDeviceLost);
        }
        sem.value = value;
        Ok(())
    }

    pub fn semaphore_value(&self, handle: VkSemaphore) -> Option<u64> {
        self.semaphores.get(&handle).map(|s| s.value)
    }

    pub fn destroy_semaphore(&mut self, handle: VkSemaphore) -> bool {
        self.semaphores.remove(&handle).is_some()
    }

    pub fn create_fence(&mut self, signaled: bool) -> VkFence {
        let handle = VkFence(self.alloc_id());
        self.fences.insert(handle, FenceState { handle, signaled });
        handle
    }

    pub fn signal_fence(&mut self, handle: VkFence) -> Result<(), VkResult> {
        let f = self
            .fences
            .get_mut(&handle)
            .ok_or(VkResult::ErrorInitializationFailed)?;
        f.signaled = true;
        Ok(())
    }

    pub fn destroy_fence(&mut self, handle: VkFence) -> bool {
        self.fences.remove(&handle).is_some()
    }

    pub fn create_sampler(&mut self, linear_filter: bool, clamp_to_edge: bool) -> VkSampler {
        let handle = VkSampler(self.alloc_id());
        self.samplers.insert(
            handle,
            SamplerDesc {
                handle,
                linear_filter,
                clamp_to_edge,
            },
        );
        handle
    }

    pub fn destroy_sampler(&mut self, handle: VkSampler) -> bool {
        self.samplers.remove(&handle).is_some()
    }

    pub fn create_descriptor_set(
        &mut self,
        uniform_buffer: Option<(u32, VkBuffer, u64, u32)>,
        sampled_image: Option<(VkImage, VkSampler)>,
    ) -> VkDescriptorSet {
        let handle = VkDescriptorSet(self.alloc_id());
        self.descriptor_sets.insert(
            handle,
            DescriptorSetDesc {
                handle,
                uniform_buffer,
                sampled_image,
            },
        );
        handle
    }

    pub fn destroy_descriptor_set(&mut self, handle: VkDescriptorSet) -> bool {
        self.descriptor_sets.remove(&handle).is_some()
    }

    pub fn create_swapchain(
        &mut self,
        width: u32,
        height: u32,
        format: VkFormat,
        images: Vec<VkImage>,
    ) -> Result<VkSwapchain, VkResult> {
        if width == 0 || height == 0 || images.is_empty() {
            return Err(VkResult::ErrorInitializationFailed);
        }
        for &img in &images {
            if !self.images.contains_key(&img) {
                return Err(VkResult::ErrorInitializationFailed);
            }
        }
        let handle = VkSwapchain(self.alloc_id());
        self.swapchains.insert(
            handle,
            SwapchainDesc {
                handle,
                width,
                height,
                format,
                images,
                next_acquire: 0,
                presents: 0,
            },
        );
        Ok(handle)
    }

    pub fn acquire_next_image(&mut self, handle: VkSwapchain) -> Result<(u32, VkImage), VkResult> {
        let sc = self
            .swapchains
            .get_mut(&handle)
            .ok_or(VkResult::ErrorDeviceLost)?;
        let idx = sc.next_acquire % sc.images.len();
        sc.next_acquire = (idx + 1) % sc.images.len();
        Ok((idx as u32, sc.images[idx]))
    }

    pub fn record_swapchain_present(&mut self, handle: VkSwapchain, image_index: u32) -> Result<VkImage, VkResult> {
        let sc = self
            .swapchains
            .get_mut(&handle)
            .ok_or(VkResult::ErrorDeviceLost)?;
        let img = *sc
            .images
            .get(image_index as usize)
            .ok_or(VkResult::ErrorInitializationFailed)?;
        sc.presents = sc.presents.saturating_add(1);
        Ok(img)
    }

    pub fn destroy_swapchain(&mut self, handle: VkSwapchain) -> bool {
        self.swapchains.remove(&handle).is_some()
    }

    pub fn live_object_count(&self) -> usize {
        self.memories.len()
            + self.buffers.len()
            + self.images.len()
            + self.semaphores.len()
            + self.fences.len()
            + self.samplers.len()
            + self.descriptor_sets.len()
            + self.swapchains.len()
    }
}

impl Default for VulkanDeviceState {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// VirtIO-GPU Venus (`vn_protocol`) Binary Wire Command Stream Codec
// ============================================================================
//
// Command framing matches Mesa `vn_cs` (`u32 cmd_type`, `u32 cmd_flags`, followed by
// 4-byte-aligned command payload words). Command type IDs match upstream Mesa
// `vn_protocol_renderer_defines.h`.

pub const VN_CMD_FLAG_GENERATE_REPLY: u32 = 1 << 0;

pub const VN_CMD_CREATE_INSTANCE: u32 = 0;
pub const VN_CMD_DESTROY_INSTANCE: u32 = 1;
pub const VN_CMD_ENUMERATE_PHYSICAL_DEVICES: u32 = 2;
pub const VN_CMD_GET_PHYSICAL_DEVICE_PROPERTIES: u32 = 4;
pub const VN_CMD_GET_PHYSICAL_DEVICE_MEMORY_PROPERTIES: u32 = 6;
pub const VN_CMD_CREATE_DEVICE: u32 = 7;
pub const VN_CMD_DESTROY_DEVICE: u32 = 8;
pub const VN_CMD_QUEUE_SUBMIT: u32 = 11;
pub const VN_CMD_DEVICE_WAIT_IDLE: u32 = 13;
pub const VN_CMD_ALLOCATE_MEMORY: u32 = 14;
pub const VN_CMD_FREE_MEMORY: u32 = 15;
pub const VN_CMD_CREATE_FENCE: u32 = 18;
pub const VN_CMD_WAIT_FOR_FENCES: u32 = 21;
pub const VN_CMD_CREATE_SEMAPHORE: u32 = 22;
pub const VN_CMD_CREATE_BUFFER: u32 = 27;
pub const VN_CMD_BIND_BUFFER_MEMORY: u32 = 29;
pub const VN_CMD_CREATE_IMAGE: u32 = 31;
pub const VN_CMD_BIND_IMAGE_MEMORY: u32 = 33;
pub const VN_CMD_SIGNAL_SEMAPHORE: u32 = 199;
pub const VN_CMD_SET_REPLY_COMMAND_STREAM_MESA: u32 = 209;
pub const VN_CMD_GET_VENUS_EXPERIMENTAL_FEATURE_DATA: u32 = 218;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VenusCommand {
    CreateInstance {
        instance_id: u64,
        api_version: u32,
    },
    DestroyInstance {
        instance_id: u64,
    },
    EnumeratePhysicalDevices {
        instance_id: u64,
    },
    GetPhysicalDeviceProperties {
        phys_dev_id: u64,
    },
    GetPhysicalDeviceMemoryProperties {
        phys_dev_id: u64,
    },
    CreateDevice {
        phys_dev_id: u64,
        device_id: u64,
    },
    DestroyDevice {
        device_id: u64,
    },
    AllocateMemory {
        device_id: u64,
        memory_id: u64,
        size_bytes: u64,
        memory_type_index: u32,
    },
    FreeMemory {
        device_id: u64,
        memory_id: u64,
    },
    CreateBuffer {
        device_id: u64,
        buffer_id: u64,
        size_bytes: u64,
        usage: u32,
    },
    BindBufferMemory {
        device_id: u64,
        buffer_id: u64,
        memory_id: u64,
        offset: u64,
    },
    CreateImage {
        device_id: u64,
        image_id: u64,
        width: u32,
        height: u32,
        format: u32,
        usage: u32,
    },
    BindImageMemory {
        device_id: u64,
        image_id: u64,
        memory_id: u64,
        offset: u64,
    },
    CreateSemaphore {
        device_id: u64,
        semaphore_id: u64,
        initial_value: u64,
    },
    SignalSemaphore {
        device_id: u64,
        semaphore_id: u64,
        value: u64,
    },
    CreateFence {
        device_id: u64,
        fence_id: u64,
        signaled: bool,
    },
    WaitForFences {
        device_id: u64,
        fence_id: u64,
    },
    QueueSubmit {
        queue_id: u64,
        fence_id: u64,
        signal_semaphore_id: u64,
        signal_value: u64,
    },
    DeviceWaitIdle {
        device_id: u64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VenusEnvelope {
    pub cmd_type: u32,
    pub flags: u32,
    pub cmd: VenusCommand,
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn rd_u32(b: &[u8], pos: &mut usize) -> Result<u32, &'static str> {
    if *pos + 4 > b.len() {
        return Err("truncated venus u32");
    }
    let v = u32::from_le_bytes([b[*pos], b[*pos + 1], b[*pos + 2], b[*pos + 3]]);
    *pos += 4;
    Ok(v)
}

fn rd_u64(b: &[u8], pos: &mut usize) -> Result<u64, &'static str> {
    let lo = rd_u32(b, pos)? as u64;
    let hi = rd_u32(b, pos)? as u64;
    Ok(lo | (hi << 32))
}

/// Encodes one Venus command into the wire command stream.
pub fn encode_venus_command(out: &mut Vec<u8>, flags: u32, cmd: VenusCommand) {
    match cmd {
        VenusCommand::CreateInstance {
            instance_id,
            api_version,
        } => {
            push_u32(out, VN_CMD_CREATE_INSTANCE);
            push_u32(out, flags);
            push_u64(out, instance_id);
            push_u32(out, api_version);
        }
        VenusCommand::DestroyInstance { instance_id } => {
            push_u32(out, VN_CMD_DESTROY_INSTANCE);
            push_u32(out, flags);
            push_u64(out, instance_id);
        }
        VenusCommand::EnumeratePhysicalDevices { instance_id } => {
            push_u32(out, VN_CMD_ENUMERATE_PHYSICAL_DEVICES);
            push_u32(out, flags);
            push_u64(out, instance_id);
        }
        VenusCommand::GetPhysicalDeviceProperties { phys_dev_id } => {
            push_u32(out, VN_CMD_GET_PHYSICAL_DEVICE_PROPERTIES);
            push_u32(out, flags);
            push_u64(out, phys_dev_id);
        }
        VenusCommand::GetPhysicalDeviceMemoryProperties { phys_dev_id } => {
            push_u32(out, VN_CMD_GET_PHYSICAL_DEVICE_MEMORY_PROPERTIES);
            push_u32(out, flags);
            push_u64(out, phys_dev_id);
        }
        VenusCommand::CreateDevice {
            phys_dev_id,
            device_id,
        } => {
            push_u32(out, VN_CMD_CREATE_DEVICE);
            push_u32(out, flags);
            push_u64(out, phys_dev_id);
            push_u64(out, device_id);
        }
        VenusCommand::DestroyDevice { device_id } => {
            push_u32(out, VN_CMD_DESTROY_DEVICE);
            push_u32(out, flags);
            push_u64(out, device_id);
        }
        VenusCommand::AllocateMemory {
            device_id,
            memory_id,
            size_bytes,
            memory_type_index,
        } => {
            push_u32(out, VN_CMD_ALLOCATE_MEMORY);
            push_u32(out, flags);
            push_u64(out, device_id);
            push_u64(out, memory_id);
            push_u64(out, size_bytes);
            push_u32(out, memory_type_index);
        }
        VenusCommand::FreeMemory {
            device_id,
            memory_id,
        } => {
            push_u32(out, VN_CMD_FREE_MEMORY);
            push_u32(out, flags);
            push_u64(out, device_id);
            push_u64(out, memory_id);
        }
        VenusCommand::CreateBuffer {
            device_id,
            buffer_id,
            size_bytes,
            usage,
        } => {
            push_u32(out, VN_CMD_CREATE_BUFFER);
            push_u32(out, flags);
            push_u64(out, device_id);
            push_u64(out, buffer_id);
            push_u64(out, size_bytes);
            push_u32(out, usage);
        }
        VenusCommand::BindBufferMemory {
            device_id,
            buffer_id,
            memory_id,
            offset,
        } => {
            push_u32(out, VN_CMD_BIND_BUFFER_MEMORY);
            push_u32(out, flags);
            push_u64(out, device_id);
            push_u64(out, buffer_id);
            push_u64(out, memory_id);
            push_u64(out, offset);
        }
        VenusCommand::CreateImage {
            device_id,
            image_id,
            width,
            height,
            format,
            usage,
        } => {
            push_u32(out, VN_CMD_CREATE_IMAGE);
            push_u32(out, flags);
            push_u64(out, device_id);
            push_u64(out, image_id);
            push_u32(out, width);
            push_u32(out, height);
            push_u32(out, format);
            push_u32(out, usage);
        }
        VenusCommand::BindImageMemory {
            device_id,
            image_id,
            memory_id,
            offset,
        } => {
            push_u32(out, VN_CMD_BIND_IMAGE_MEMORY);
            push_u32(out, flags);
            push_u64(out, device_id);
            push_u64(out, image_id);
            push_u64(out, memory_id);
            push_u64(out, offset);
        }
        VenusCommand::CreateSemaphore {
            device_id,
            semaphore_id,
            initial_value,
        } => {
            push_u32(out, VN_CMD_CREATE_SEMAPHORE);
            push_u32(out, flags);
            push_u64(out, device_id);
            push_u64(out, semaphore_id);
            push_u64(out, initial_value);
        }
        VenusCommand::SignalSemaphore {
            device_id,
            semaphore_id,
            value,
        } => {
            push_u32(out, VN_CMD_SIGNAL_SEMAPHORE);
            push_u32(out, flags);
            push_u64(out, device_id);
            push_u64(out, semaphore_id);
            push_u64(out, value);
        }
        VenusCommand::CreateFence {
            device_id,
            fence_id,
            signaled,
        } => {
            push_u32(out, VN_CMD_CREATE_FENCE);
            push_u32(out, flags);
            push_u64(out, device_id);
            push_u64(out, fence_id);
            push_u32(out, u32::from(signaled));
        }
        VenusCommand::WaitForFences {
            device_id,
            fence_id,
        } => {
            push_u32(out, VN_CMD_WAIT_FOR_FENCES);
            push_u32(out, flags);
            push_u64(out, device_id);
            push_u64(out, fence_id);
        }
        VenusCommand::QueueSubmit {
            queue_id,
            fence_id,
            signal_semaphore_id,
            signal_value,
        } => {
            push_u32(out, VN_CMD_QUEUE_SUBMIT);
            push_u32(out, flags);
            push_u64(out, queue_id);
            push_u64(out, fence_id);
            push_u64(out, signal_semaphore_id);
            push_u64(out, signal_value);
        }
        VenusCommand::DeviceWaitIdle { device_id } => {
            push_u32(out, VN_CMD_DEVICE_WAIT_IDLE);
            push_u32(out, flags);
            push_u64(out, device_id);
        }
    }
}

/// Decodes a batch of VirtIO-GPU Venus commands from a binary wire command stream.
pub fn decode_venus_stream(bytes: &[u8]) -> Result<Vec<VenusEnvelope>, &'static str> {
    if !bytes.len().is_multiple_of(4) {
        return Err("venus command stream not 4-byte aligned");
    }
    let mut pos = 0usize;
    let mut out = Vec::new();
    while pos < bytes.len() {
        let cmd_type = rd_u32(bytes, &mut pos)?;
        let flags = rd_u32(bytes, &mut pos)?;
        let cmd = match cmd_type {
            VN_CMD_CREATE_INSTANCE => VenusCommand::CreateInstance {
                instance_id: rd_u64(bytes, &mut pos)?,
                api_version: rd_u32(bytes, &mut pos)?,
            },
            VN_CMD_DESTROY_INSTANCE => VenusCommand::DestroyInstance {
                instance_id: rd_u64(bytes, &mut pos)?,
            },
            VN_CMD_ENUMERATE_PHYSICAL_DEVICES => VenusCommand::EnumeratePhysicalDevices {
                instance_id: rd_u64(bytes, &mut pos)?,
            },
            VN_CMD_GET_PHYSICAL_DEVICE_PROPERTIES => VenusCommand::GetPhysicalDeviceProperties {
                phys_dev_id: rd_u64(bytes, &mut pos)?,
            },
            VN_CMD_GET_PHYSICAL_DEVICE_MEMORY_PROPERTIES => {
                VenusCommand::GetPhysicalDeviceMemoryProperties {
                    phys_dev_id: rd_u64(bytes, &mut pos)?,
                }
            }
            VN_CMD_CREATE_DEVICE => VenusCommand::CreateDevice {
                phys_dev_id: rd_u64(bytes, &mut pos)?,
                device_id: rd_u64(bytes, &mut pos)?,
            },
            VN_CMD_DESTROY_DEVICE => VenusCommand::DestroyDevice {
                device_id: rd_u64(bytes, &mut pos)?,
            },
            VN_CMD_ALLOCATE_MEMORY => VenusCommand::AllocateMemory {
                device_id: rd_u64(bytes, &mut pos)?,
                memory_id: rd_u64(bytes, &mut pos)?,
                size_bytes: rd_u64(bytes, &mut pos)?,
                memory_type_index: rd_u32(bytes, &mut pos)?,
            },
            VN_CMD_FREE_MEMORY => VenusCommand::FreeMemory {
                device_id: rd_u64(bytes, &mut pos)?,
                memory_id: rd_u64(bytes, &mut pos)?,
            },
            VN_CMD_CREATE_BUFFER => VenusCommand::CreateBuffer {
                device_id: rd_u64(bytes, &mut pos)?,
                buffer_id: rd_u64(bytes, &mut pos)?,
                size_bytes: rd_u64(bytes, &mut pos)?,
                usage: rd_u32(bytes, &mut pos)?,
            },
            VN_CMD_BIND_BUFFER_MEMORY => VenusCommand::BindBufferMemory {
                device_id: rd_u64(bytes, &mut pos)?,
                buffer_id: rd_u64(bytes, &mut pos)?,
                memory_id: rd_u64(bytes, &mut pos)?,
                offset: rd_u64(bytes, &mut pos)?,
            },
            VN_CMD_CREATE_IMAGE => VenusCommand::CreateImage {
                device_id: rd_u64(bytes, &mut pos)?,
                image_id: rd_u64(bytes, &mut pos)?,
                width: rd_u32(bytes, &mut pos)?,
                height: rd_u32(bytes, &mut pos)?,
                format: rd_u32(bytes, &mut pos)?,
                usage: rd_u32(bytes, &mut pos)?,
            },
            VN_CMD_BIND_IMAGE_MEMORY => VenusCommand::BindImageMemory {
                device_id: rd_u64(bytes, &mut pos)?,
                image_id: rd_u64(bytes, &mut pos)?,
                memory_id: rd_u64(bytes, &mut pos)?,
                offset: rd_u64(bytes, &mut pos)?,
            },
            VN_CMD_CREATE_SEMAPHORE => VenusCommand::CreateSemaphore {
                device_id: rd_u64(bytes, &mut pos)?,
                semaphore_id: rd_u64(bytes, &mut pos)?,
                initial_value: rd_u64(bytes, &mut pos)?,
            },
            VN_CMD_SIGNAL_SEMAPHORE => VenusCommand::SignalSemaphore {
                device_id: rd_u64(bytes, &mut pos)?,
                semaphore_id: rd_u64(bytes, &mut pos)?,
                value: rd_u64(bytes, &mut pos)?,
            },
            VN_CMD_CREATE_FENCE => VenusCommand::CreateFence {
                device_id: rd_u64(bytes, &mut pos)?,
                fence_id: rd_u64(bytes, &mut pos)?,
                signaled: rd_u32(bytes, &mut pos)? != 0,
            },
            VN_CMD_WAIT_FOR_FENCES => VenusCommand::WaitForFences {
                device_id: rd_u64(bytes, &mut pos)?,
                fence_id: rd_u64(bytes, &mut pos)?,
            },
            VN_CMD_QUEUE_SUBMIT => VenusCommand::QueueSubmit {
                queue_id: rd_u64(bytes, &mut pos)?,
                fence_id: rd_u64(bytes, &mut pos)?,
                signal_semaphore_id: rd_u64(bytes, &mut pos)?,
                signal_value: rd_u64(bytes, &mut pos)?,
            },
            VN_CMD_DEVICE_WAIT_IDLE => VenusCommand::DeviceWaitIdle {
                device_id: rd_u64(bytes, &mut pos)?,
            },
            _ => return Err("unknown venus command opcode"),
        };
        out.push(VenusEnvelope {
            cmd_type,
            flags,
            cmd,
        });
    }
    Ok(out)
}

/// Encodes one Venus reply packet (`cmd_type`, `VkResult`, optional `u32` payload words).
pub fn encode_venus_reply(out: &mut Vec<u8>, cmd_type: u32, result: VkResult, words: &[u32]) {
    push_u32(out, cmd_type);
    push_u32(out, result.as_i32() as u32);
    push_u32(out, words.len() as u32);
    for &w in words {
        push_u32(out, w);
    }
}

/// Decodes all Venus reply packets produced by a native decoder pass.
pub fn decode_venus_replies(bytes: &[u8]) -> Result<Vec<(u32, i32, Vec<u32>)>, &'static str> {
    if !bytes.len().is_multiple_of(4) {
        return Err("venus reply stream not 4-byte aligned");
    }
    let mut pos = 0usize;
    let mut out = Vec::new();
    while pos < bytes.len() {
        let cmd_type = rd_u32(bytes, &mut pos)?;
        let res = rd_u32(bytes, &mut pos)? as i32;
        let word_count = rd_u32(bytes, &mut pos)? as usize;
        if word_count > 1024 {
            return Err("venus reply payload too large");
        }
        let mut words = Vec::with_capacity(word_count);
        for _ in 0..word_count {
            words.push(rd_u32(bytes, &mut pos)?);
        }
        out.push((cmd_type, res, words));
    }
    Ok(out)
}
