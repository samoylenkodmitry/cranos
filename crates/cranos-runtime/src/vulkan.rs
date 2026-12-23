//! Native `no_std` CranOS Vulkan 1.2 core object model, command buffer recorder, timeline
//! semaphores, memory/heap model, and VirtIO-GPU Venus (`vn_protocol`) wire codec (Phase 6).
//!
//! Eliminates the Linux `gpu-service` VM cold-boot tax for bare-metal Turing (`sm_75`) graphics,
//! compute, and direct VRAM-to-PDISP scanout while sharing one strongly-typed command/protocol
//! core between the kernel executor (`vulkan_host.rs`) and host tests.

use alloc::collections::btree_map::Entry;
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
    ErrorSurfaceLostKhr = -1000000000,
    ErrorOutOfDateKhr = -1000001004,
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

impl ImageDesc {
    /// Row stride in pixels (`pitch_bytes / bpp`), used by pixel-addressed GPU composite kernels.
    pub const fn pitch_pixels(self) -> Option<u32> {
        let bpp = self.format.bytes_per_pixel();
        if bpp == 0 || !self.pitch_bytes.is_multiple_of(bpp) {
            None
        } else {
            Some(self.pitch_bytes / bpp)
        }
    }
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
        let raw_pitch = width
            .checked_mul(bpp)
            .ok_or(VkResult::ErrorOutOfDeviceMemory)?;
        let pitch_bytes = raw_pitch
            .checked_add(255)
            .ok_or(VkResult::ErrorOutOfDeviceMemory)?
            & !255;
        self.create_image_with_pitch(width, height, format, usage, pitch_bytes)
    }

    /// Creates an image with an explicit padded row stride in bytes (e.g. an imported/external
    /// swapchain surface whose row pitch exceeds `width * bpp`).
    pub fn create_image_with_pitch(
        &mut self,
        width: u32,
        height: u32,
        format: VkFormat,
        usage: u32,
        pitch_bytes: u32,
    ) -> Result<VkImage, VkResult> {
        let bpp = format.bytes_per_pixel();
        if width == 0 || height == 0 || bpp == 0 {
            return Err(VkResult::ErrorFormatNotSupported);
        }
        let min_pitch = width
            .checked_mul(bpp)
            .ok_or(VkResult::ErrorOutOfDeviceMemory)?;
        if pitch_bytes < min_pitch || !pitch_bytes.is_multiple_of(bpp) {
            return Err(VkResult::ErrorFormatNotSupported);
        }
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
pub const VN_CMD_DESTROY_FENCE: u32 = 19;
pub const VN_CMD_WAIT_FOR_FENCES: u32 = 21;
pub const VN_CMD_CREATE_SEMAPHORE: u32 = 22;
pub const VN_CMD_DESTROY_SEMAPHORE: u32 = 23;
pub const VN_CMD_CREATE_BUFFER: u32 = 27;
pub const VN_CMD_DESTROY_BUFFER: u32 = 28;
pub const VN_CMD_BIND_BUFFER_MEMORY: u32 = 29;
pub const VN_CMD_CREATE_IMAGE: u32 = 31;
pub const VN_CMD_DESTROY_IMAGE: u32 = 32;
pub const VN_CMD_BIND_IMAGE_MEMORY: u32 = 33;
pub const VN_CMD_CREATE_SWAPCHAIN_KHR: u32 = 136;
pub const VN_CMD_DESTROY_SWAPCHAIN_KHR: u32 = 137;
pub const VN_CMD_ACQUIRE_NEXT_IMAGE_KHR: u32 = 139;
pub const VN_CMD_QUEUE_PRESENT_KHR: u32 = 140;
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
    DestroyBuffer {
        device_id: u64,
        buffer_id: u64,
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
    DestroyImage {
        device_id: u64,
        image_id: u64,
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
    DestroySemaphore {
        device_id: u64,
        semaphore_id: u64,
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
    DestroyFence {
        device_id: u64,
        fence_id: u64,
    },
    WaitForFences {
        device_id: u64,
        fence_id: u64,
    },
    CreateSwapchainKhr {
        device_id: u64,
        swapchain_id: u64,
        width: u32,
        height: u32,
        format: u32,
        image_count: u32,
    },
    DestroySwapchainKhr {
        device_id: u64,
        swapchain_id: u64,
    },
    AcquireNextImageKhr {
        device_id: u64,
        swapchain_id: u64,
        signal_semaphore_id: u64,
        signal_fence_id: u64,
    },
    QueuePresentKhr {
        queue_id: u64,
        swapchain_id: u64,
        image_index: u32,
        wait_semaphore_id: u64,
        wait_value: u64,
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
        VenusCommand::DestroyBuffer {
            device_id,
            buffer_id,
        } => {
            push_u32(out, VN_CMD_DESTROY_BUFFER);
            push_u32(out, flags);
            push_u64(out, device_id);
            push_u64(out, buffer_id);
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
        VenusCommand::DestroyImage {
            device_id,
            image_id,
        } => {
            push_u32(out, VN_CMD_DESTROY_IMAGE);
            push_u32(out, flags);
            push_u64(out, device_id);
            push_u64(out, image_id);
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
        VenusCommand::DestroySemaphore {
            device_id,
            semaphore_id,
        } => {
            push_u32(out, VN_CMD_DESTROY_SEMAPHORE);
            push_u32(out, flags);
            push_u64(out, device_id);
            push_u64(out, semaphore_id);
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
        VenusCommand::DestroyFence {
            device_id,
            fence_id,
        } => {
            push_u32(out, VN_CMD_DESTROY_FENCE);
            push_u32(out, flags);
            push_u64(out, device_id);
            push_u64(out, fence_id);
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
        VenusCommand::CreateSwapchainKhr {
            device_id,
            swapchain_id,
            width,
            height,
            format,
            image_count,
        } => {
            push_u32(out, VN_CMD_CREATE_SWAPCHAIN_KHR);
            push_u32(out, flags);
            push_u64(out, device_id);
            push_u64(out, swapchain_id);
            push_u32(out, width);
            push_u32(out, height);
            push_u32(out, format);
            push_u32(out, image_count);
        }
        VenusCommand::DestroySwapchainKhr {
            device_id,
            swapchain_id,
        } => {
            push_u32(out, VN_CMD_DESTROY_SWAPCHAIN_KHR);
            push_u32(out, flags);
            push_u64(out, device_id);
            push_u64(out, swapchain_id);
        }
        VenusCommand::AcquireNextImageKhr {
            device_id,
            swapchain_id,
            signal_semaphore_id,
            signal_fence_id,
        } => {
            push_u32(out, VN_CMD_ACQUIRE_NEXT_IMAGE_KHR);
            push_u32(out, flags);
            push_u64(out, device_id);
            push_u64(out, swapchain_id);
            push_u64(out, signal_semaphore_id);
            push_u64(out, signal_fence_id);
        }
        VenusCommand::QueuePresentKhr {
            queue_id,
            swapchain_id,
            image_index,
            wait_semaphore_id,
            wait_value,
        } => {
            push_u32(out, VN_CMD_QUEUE_PRESENT_KHR);
            push_u32(out, flags);
            push_u64(out, queue_id);
            push_u64(out, swapchain_id);
            push_u32(out, image_index);
            push_u64(out, wait_semaphore_id);
            push_u64(out, wait_value);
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
            VN_CMD_DESTROY_BUFFER => VenusCommand::DestroyBuffer {
                device_id: rd_u64(bytes, &mut pos)?,
                buffer_id: rd_u64(bytes, &mut pos)?,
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
            VN_CMD_DESTROY_IMAGE => VenusCommand::DestroyImage {
                device_id: rd_u64(bytes, &mut pos)?,
                image_id: rd_u64(bytes, &mut pos)?,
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
            VN_CMD_DESTROY_SEMAPHORE => VenusCommand::DestroySemaphore {
                device_id: rd_u64(bytes, &mut pos)?,
                semaphore_id: rd_u64(bytes, &mut pos)?,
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
            VN_CMD_DESTROY_FENCE => VenusCommand::DestroyFence {
                device_id: rd_u64(bytes, &mut pos)?,
                fence_id: rd_u64(bytes, &mut pos)?,
            },
            VN_CMD_WAIT_FOR_FENCES => VenusCommand::WaitForFences {
                device_id: rd_u64(bytes, &mut pos)?,
                fence_id: rd_u64(bytes, &mut pos)?,
            },
            VN_CMD_CREATE_SWAPCHAIN_KHR => VenusCommand::CreateSwapchainKhr {
                device_id: rd_u64(bytes, &mut pos)?,
                swapchain_id: rd_u64(bytes, &mut pos)?,
                width: rd_u32(bytes, &mut pos)?,
                height: rd_u32(bytes, &mut pos)?,
                format: rd_u32(bytes, &mut pos)?,
                image_count: rd_u32(bytes, &mut pos)?,
            },
            VN_CMD_DESTROY_SWAPCHAIN_KHR => VenusCommand::DestroySwapchainKhr {
                device_id: rd_u64(bytes, &mut pos)?,
                swapchain_id: rd_u64(bytes, &mut pos)?,
            },
            VN_CMD_ACQUIRE_NEXT_IMAGE_KHR => VenusCommand::AcquireNextImageKhr {
                device_id: rd_u64(bytes, &mut pos)?,
                swapchain_id: rd_u64(bytes, &mut pos)?,
                signal_semaphore_id: rd_u64(bytes, &mut pos)?,
                signal_fence_id: rd_u64(bytes, &mut pos)?,
            },
            VN_CMD_QUEUE_PRESENT_KHR => VenusCommand::QueuePresentKhr {
                queue_id: rd_u64(bytes, &mut pos)?,
                swapchain_id: rd_u64(bytes, &mut pos)?,
                image_index: rd_u32(bytes, &mut pos)?,
                wait_semaphore_id: rd_u64(bytes, &mut pos)?,
                wait_value: rd_u64(bytes, &mut pos)?,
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

// ============================================================================
// Coalescing Free-List VRAM Sub-Allocator, Clipped Surface Present,
// Persistent Venus Session & Direct Stereo Swapchain Submission
// ============================================================================

/// Minimum byte alignment and allocation granularity inside a VRAM slab.
pub const MIN_VRAM_ALLOC_ALIGN: u64 = 256;

/// One allocated byte range inside a VRAM slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramBlock {
    pub offset: u64,
    pub size: u64,
}

/// Coalescing first-fit free-list allocator over a contiguous VRAM slab `[0, capacity)`.
/// Reclaims freed memory immediately and rejects double-frees or overlapping frees.
#[derive(Clone, Debug)]
pub struct VramSubAllocator {
    capacity: u64,
    used: u64,
    free: Vec<(u64, u64)>,
}

impl VramSubAllocator {
    pub fn new(capacity: u64) -> Self {
        let mut free = Vec::new();
        if capacity > 0 {
            free.push((0, capacity));
        }
        Self {
            capacity,
            used: 0,
            free,
        }
    }

    pub const fn capacity(&self) -> u64 {
        self.capacity
    }

    pub const fn used_bytes(&self) -> u64 {
        self.used
    }

    pub const fn free_bytes(&self) -> u64 {
        self.capacity.saturating_sub(self.used)
    }

    pub fn free_block_count(&self) -> usize {
        self.free.len()
    }

    pub fn largest_free_block(&self) -> u64 {
        self.free.iter().map(|&(_, len)| len).max().unwrap_or(0)
    }

    pub fn alloc(&mut self, size_bytes: u64, align: u64) -> Option<VramBlock> {
        if size_bytes == 0 {
            return None;
        }
        let align = align.max(MIN_VRAM_ALLOC_ALIGN).checked_next_power_of_two()?;
        let gran = MIN_VRAM_ALLOC_ALIGN;
        let size = size_bytes.checked_add(gran - 1)? & !(gran - 1);
        let mask = align - 1;
        for idx in 0..self.free.len() {
            let (f_start, f_len) = self.free[idx];
            let aligned = f_start.checked_add(mask)? & !mask;
            let pad = aligned - f_start;
            let needed = pad.checked_add(size)?;
            if needed <= f_len {
                self.free.remove(idx);
                let tail_len = f_len - needed;
                let mut insert_at = idx;
                if pad > 0 {
                    self.free.insert(insert_at, (f_start, pad));
                    insert_at += 1;
                }
                if tail_len > 0 {
                    self.free.insert(insert_at, (aligned + size, tail_len));
                }
                self.used = self.used.checked_add(size)?;
                return Some(VramBlock {
                    offset: aligned,
                    size,
                });
            }
        }
        None
    }

    pub fn free(&mut self, block: VramBlock) -> Result<(), VkResult> {
        if block.size == 0 {
            return Err(VkResult::ErrorOutOfDeviceMemory);
        }
        let end = block
            .offset
            .checked_add(block.size)
            .ok_or(VkResult::ErrorOutOfDeviceMemory)?;
        if end > self.capacity {
            return Err(VkResult::ErrorOutOfDeviceMemory);
        }
        let pos = self.free.partition_point(|&(start, _)| start < block.offset);
        if pos > 0 {
            let (prev_start, prev_len) = self.free[pos - 1];
            if prev_start.saturating_add(prev_len) > block.offset {
                return Err(VkResult::ErrorDeviceLost);
            }
        }
        if pos < self.free.len() && end > self.free[pos].0 {
            return Err(VkResult::ErrorDeviceLost);
        }
        let merge_prev =
            pos > 0 && self.free[pos - 1].0.saturating_add(self.free[pos - 1].1) == block.offset;
        let merge_next = pos < self.free.len() && end == self.free[pos].0;
        match (merge_prev, merge_next) {
            (true, true) => {
                let next_len = self.free[pos].1;
                self.free[pos - 1].1 += block.size + next_len;
                self.free.remove(pos);
            }
            (true, false) => {
                self.free[pos - 1].1 += block.size;
            }
            (false, true) => {
                self.free[pos].0 = block.offset;
                self.free[pos].1 += block.size;
            }
            (false, false) => {
                self.free.insert(pos, (block.offset, block.size));
            }
        }
        self.used = self.used.saturating_sub(block.size);
        Ok(())
    }
}

/// Managed `DEVICE_LOCAL` VRAM slab pairing a coalescing [`VramSubAllocator`] with
/// `VkDeviceMemory` handle ownership, guaranteeing rollback on registration failure and full
/// reclamation on free.
#[derive(Clone, Debug)]
pub struct VramSlab {
    base_gpu_va: u64,
    allocator: VramSubAllocator,
    blocks: BTreeMap<VkDeviceMemory, VramBlock>,
}

impl VramSlab {
    pub fn new(base_gpu_va: u64, capacity: u64) -> Self {
        Self {
            base_gpu_va,
            allocator: VramSubAllocator::new(capacity),
            blocks: BTreeMap::new(),
        }
    }

    pub const fn capacity(&self) -> u64 {
        self.allocator.capacity()
    }

    pub const fn used_bytes(&self) -> u64 {
        self.allocator.used_bytes()
    }

    pub const fn free_bytes(&self) -> u64 {
        self.allocator.free_bytes()
    }

    pub fn free_block_count(&self) -> usize {
        self.allocator.free_block_count()
    }

    pub fn largest_free_block(&self) -> u64 {
        self.allocator.largest_free_block()
    }

    pub fn alloc(
        &mut self,
        state: &mut VulkanDeviceState,
        size_bytes: u64,
        align: u64,
    ) -> Result<VkDeviceMemory, VkResult> {
        let block = self
            .allocator
            .alloc(size_bytes, align)
            .ok_or(VkResult::ErrorOutOfDeviceMemory)?;
        let gpu_va = self
            .base_gpu_va
            .checked_add(block.offset)
            .ok_or(VkResult::ErrorOutOfDeviceMemory)?;
        match state.register_memory(block.size, 0, gpu_va) {
            Ok(handle) => {
                self.blocks.insert(handle, block);
                Ok(handle)
            }
            Err(e) => {
                let _ = self.allocator.free(block);
                Err(e)
            }
        }
    }

    pub fn free(
        &mut self,
        state: &mut VulkanDeviceState,
        memory: VkDeviceMemory,
    ) -> Result<(), VkResult> {
        let block = self
            .blocks
            .remove(&memory)
            .ok_or(VkResult::ErrorDeviceLost)?;
        self.allocator.free(block)?;
        let _ = state.free_memory(memory);
        Ok(())
    }
}

/// Screen-space rectangle in display pixels (origin may be negative before clamping).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DisplayRect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

/// Generation-scoped token identifying one window lifetime inside a compositor surface slot.
/// Reusing `slot_id` for a new window bumps `generation`, invalidating stale swapchain bindings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SurfaceBinding {
    pub slot_id: u64,
    pub generation: u64,
}

/// Target window rectangle, foreground occluders, and composition flags for zero-copy VRAM
/// swapchain presentation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SwapchainSurfaceTarget {
    /// Compositor window slot and monotonic lifetime generation (`0` = unbound/direct).
    pub slot_id: u64,
    pub surface_generation: u64,
    /// Window content origin on the display (may be negative if dragged partially off-screen).
    pub dst_x: i32,
    pub dst_y: i32,
    /// Visible clip rectangle on the display (e.g. desktop work area).
    pub clip_x: i32,
    pub clip_y: i32,
    pub clip_w: u32,
    pub clip_h: u32,
    /// Physical display dimensions.
    pub display_w: u32,
    pub display_h: u32,
    /// Opaque foreground windows stacked above this surface; subtracted from the visible region
    /// so lower-window zero-copy DMA/composite never overwrites foreground apps.
    pub occluders: Vec<DisplayRect>,
    pub visible: bool,
    pub opacity: u8,
    pub blend: bool,
    pub swap_rb: bool,
    pub straight_alpha: bool,
}

impl SwapchainSurfaceTarget {
    /// Full-display unclipped opaque direct-scanout target at `(dst_x, dst_y)`.
    pub const fn direct(dst_x: i32, dst_y: i32, display_w: u32, display_h: u32) -> Self {
        Self {
            slot_id: 0,
            surface_generation: 0,
            dst_x,
            dst_y,
            clip_x: 0,
            clip_y: 0,
            clip_w: display_w,
            clip_h: display_h,
            display_w,
            display_h,
            occluders: Vec::new(),
            visible: true,
            opacity: 255,
            blend: false,
            swap_rb: false,
            straight_alpha: false,
        }
    }

    /// Attaches opaque foreground occluder rectangles stacked above this surface.
    pub fn with_occluders(mut self, occluders: Vec<DisplayRect>) -> Self {
        self.occluders = occluders;
        self
    }

    /// Returns `true` when this surface can be presented via raw 2D VRAM DMA copy
    /// (`nvgpu_ui::present_vram_subrect`) without blending, translucency, or channel swizzle.
    pub const fn supports_direct_dma(&self) -> bool {
        self.opacity == 255 && !self.blend && !self.swap_rb && !self.straight_alpha
    }
}

/// Authoritative compositor slot registry mapping each active `slot_id` to a live
/// [`SwapchainSurfaceTarget`] stamped with a strictly monotonic non-zero `surface_generation`.
#[derive(Clone, Debug, Default)]
pub struct SurfaceSlotTable {
    next_generation: u64,
    slots: BTreeMap<u64, SwapchainSurfaceTarget>,
}

impl SurfaceSlotTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Opens or replaces `slot_id` with a fresh strictly-monotonic generation token, immediately
    /// invalidating any swapchain still bound to an earlier window that occupied `slot_id`.
    pub fn open_slot(
        &mut self,
        slot_id: u64,
        mut target: SwapchainSurfaceTarget,
    ) -> SurfaceBinding {
        let generation = self.next_generation.checked_add(1).unwrap_or(1);
        self.next_generation = generation;
        target.slot_id = slot_id;
        target.surface_generation = generation;
        self.slots.insert(slot_id, target);
        SurfaceBinding {
            slot_id,
            generation,
        }
    }

    /// Updates geometry, visibility, or foreground occluders for an active window without changing
    /// its lifetime generation. Returns `false` if the window was closed or the slot was reused.
    pub fn update_slot(
        &mut self,
        binding: SurfaceBinding,
        mut target: SwapchainSurfaceTarget,
    ) -> bool {
        if binding.generation == 0 {
            return false;
        }
        let Some(existing) = self.slots.get_mut(&binding.slot_id) else {
            return false;
        };
        if existing.surface_generation != binding.generation {
            return false;
        }
        target.slot_id = binding.slot_id;
        target.surface_generation = binding.generation;
        *existing = target;
        true
    }

    /// Closes whatever window currently occupies `slot_id`.
    pub fn close_slot(&mut self, slot_id: u64) -> bool {
        self.slots.remove(&slot_id).is_some()
    }

    /// Closes `binding.slot_id` only if its live generation matches `binding.generation`.
    pub fn close_binding(&mut self, binding: SurfaceBinding) -> bool {
        if binding.generation == 0 {
            return false;
        }
        if self
            .slots
            .get(&binding.slot_id)
            .is_some_and(|t| t.surface_generation == binding.generation)
        {
            self.slots.remove(&binding.slot_id);
            true
        } else {
            false
        }
    }

    /// Resolves `binding` to its live surface target only if the slot is still open and matches
    /// the exact window generation.
    pub fn resolve(&self, binding: SurfaceBinding) -> Option<&SwapchainSurfaceTarget> {
        if binding.generation == 0 {
            return None;
        }
        self.slots
            .get(&binding.slot_id)
            .filter(|t| t.surface_generation == binding.generation)
    }

    pub fn clear(&mut self) {
        self.slots.clear();
    }
}

/// Clipped source sub-rectangle and destination display rectangle for zero-copy VRAM DMA/blend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClippedPresentRect {
    pub src_x: u32,
    pub src_y: u32,
    pub dst_x: u32,
    pub dst_y: u32,
    pub width: u32,
    pub height: u32,
}

/// Exact parameter bundle for `nvgpu_ui::present_vram_subrect` (stride in **bytes**).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PresentSubrectCall {
    pub src_va: u64,
    pub src_stride_bytes: u32,
    pub src_x: u32,
    pub src_y: u32,
    pub dst_x: u32,
    pub dst_y: u32,
    pub width: u32,
    pub height: u32,
}

impl PresentSubrectCall {
    /// Effective byte address of pixel `(src_x, src_y)` in VRAM, matching
    /// `nvgpu_ui::present_vram_subrect`.
    pub const fn sub_src_va(self) -> u64 {
        self.src_va
            .saturating_add((self.src_y as u64).saturating_mul(self.src_stride_bytes as u64))
            .saturating_add((self.src_x as u64).saturating_mul(4))
    }
}

/// Exact parameter bundle for `nvgpu_ui::composite_vram_rect` (stride in **pixels**).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompositeRectCall {
    pub src_va: u64,
    pub src_pitch_px: u32,
    pub dst_x: u32,
    pub dst_y: u32,
    pub src_x: u32,
    pub src_y: u32,
    pub width: u32,
    pub height: u32,
    pub blend: bool,
    pub swap_rb: bool,
    pub straight_alpha: bool,
    pub opacity: u8,
}

/// Computes the base clipped sub-rectangle of an `(img_w, img_h)` swapchain image against
/// `target`'s window origin, clip box, and physical display bounds (ignoring `occluders`).
/// Returns `None` when hidden, zero-opacity, or completely clipped out.
pub fn compute_clipped_present_rect(
    img_w: u32,
    img_h: u32,
    target: &SwapchainSurfaceTarget,
) -> Option<ClippedPresentRect> {
    if !target.visible
        || target.opacity == 0
        || img_w == 0
        || img_h == 0
        || target.clip_w == 0
        || target.clip_h == 0
        || target.display_w == 0
        || target.display_h == 0
    {
        return None;
    }
    let dst_x0 = i64::from(target.dst_x);
    let dst_y0 = i64::from(target.dst_y);
    let dst_x1 = dst_x0 + i64::from(img_w);
    let dst_y1 = dst_y0 + i64::from(img_h);

    let clip_x0 = i64::from(target.clip_x).max(0);
    let clip_y0 = i64::from(target.clip_y).max(0);
    let clip_x1 =
        (i64::from(target.clip_x) + i64::from(target.clip_w)).min(i64::from(target.display_w));
    let clip_y1 =
        (i64::from(target.clip_y) + i64::from(target.clip_h)).min(i64::from(target.display_h));

    let x0 = dst_x0.max(clip_x0);
    let y0 = dst_y0.max(clip_y0);
    let x1 = dst_x1.min(clip_x1);
    let y1 = dst_y1.min(clip_y1);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    Some(ClippedPresentRect {
        src_x: (x0 - dst_x0) as u32,
        src_y: (y0 - dst_y0) as u32,
        dst_x: x0 as u32,
        dst_y: y0 as u32,
        width: (x1 - x0) as u32,
        height: (y1 - y0) as u32,
    })
}

/// Computes the exact set of disjoint visible sub-rectangles for `(img_w, img_h)` after clipping
/// against `target`'s window origin, clip box, display bounds, and subtracting every opaque
/// foreground rectangle in `target.occluders`.
pub fn compute_clipped_present_rects(
    img_w: u32,
    img_h: u32,
    target: &SwapchainSurfaceTarget,
) -> Vec<ClippedPresentRect> {
    let Some(base) = compute_clipped_present_rect(img_w, img_h, target) else {
        return Vec::new();
    };
    if target.occluders.is_empty() {
        return alloc::vec![base];
    }
    let dst_origin_x = i64::from(target.dst_x);
    let dst_origin_y = i64::from(target.dst_y);
    let mut regions: Vec<(i64, i64, i64, i64)> = alloc::vec![(
        i64::from(base.dst_x),
        i64::from(base.dst_y),
        i64::from(base.dst_x) + i64::from(base.width),
        i64::from(base.dst_y) + i64::from(base.height),
    )];
    let mut next_regions: Vec<(i64, i64, i64, i64)> = Vec::new();

    for occ in &target.occluders {
        if occ.width == 0 || occ.height == 0 || regions.is_empty() {
            continue;
        }
        let ox0 = i64::from(occ.x);
        let oy0 = i64::from(occ.y);
        let ox1 = ox0 + i64::from(occ.width);
        let oy1 = oy0 + i64::from(occ.height);
        next_regions.clear();
        for &(rx0, ry0, rx1, ry1) in &regions {
            let ix0 = rx0.max(ox0);
            let iy0 = ry0.max(oy0);
            let ix1 = rx1.min(ox1);
            let iy1 = ry1.min(oy1);
            if ix1 <= ix0 || iy1 <= iy0 {
                next_regions.push((rx0, ry0, rx1, ry1));
                continue;
            }
            if ry0 < iy0 {
                next_regions.push((rx0, ry0, rx1, iy0));
            }
            if rx0 < ix0 {
                next_regions.push((rx0, iy0, ix0, iy1));
            }
            if ix1 < rx1 {
                next_regions.push((ix1, iy0, rx1, iy1));
            }
            if iy1 < ry1 {
                next_regions.push((rx0, iy1, rx1, ry1));
            }
        }
        core::mem::swap(&mut regions, &mut next_regions);
    }

    regions
        .into_iter()
        .map(|(rx0, ry0, rx1, ry1)| ClippedPresentRect {
            src_x: (rx0 - dst_origin_x) as u32,
            src_y: (ry0 - dst_origin_y) as u32,
            dst_x: rx0 as u32,
            dst_y: ry0 as u32,
            width: (rx1 - rx0) as u32,
            height: (ry1 - ry0) as u32,
        })
        .collect()
}

fn validate_32bpp_present_image(desc: ImageDesc) -> Result<u32, VkResult> {
    if desc.format.bytes_per_pixel() != 4 {
        return Err(VkResult::ErrorFormatNotSupported);
    }
    let min_pitch = desc
        .width
        .checked_mul(4)
        .ok_or(VkResult::ErrorFormatNotSupported)?;
    if desc.pitch_bytes < min_pitch {
        return Err(VkResult::ErrorFormatNotSupported);
    }
    desc.pitch_pixels().ok_or(VkResult::ErrorFormatNotSupported)
}

/// Destination VRAM backbuffer for compositor-routed GPU blend/swizzle presents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompositeDestination {
    pub dst_va: u64,
    pub dst_pitch_px: u32,
}

/// Authoritative GPU execution plan for presenting one swapchain image onto a surface target.
/// Separates raw direct-scanout DMA (`DirectDma`, stride in **bytes**) from shader composition
/// (`Composite`, stride in **pixels**) so translucent, alpha-blended, or RB-swizzled targets can
/// never degrade silently into a raw DMA copy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SurfacePresentPlan {
    NoOp,
    DirectDma(Vec<PresentSubrectCall>),
    Composite(Vec<CompositeRectCall>),
}

/// Outcome of presenting one direct-DMA band (`nvgpu_ui::present_vram_subrect`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BandPresentOutcome {
    pub elapsed_us: u64,
    pub skipped_busy: bool,
    pub present_seq: u64,
}

/// Aggregate result across all bands of [`execute_direct_dma_bands`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MultiBandPresentStats {
    pub completed_bands: usize,
    pub total_bands: usize,
    pub elapsed_us: u64,
    pub skipped_busy: bool,
    pub present_seq: u64,
}

/// Executes a sequence of direct-DMA bands, pacing vsync on band `0` only and aborting immediately
/// on the first `skipped_busy` or device error. Any skipped band (whether band `0` or a later band)
/// returns `Err((VkResult::NotReady, partial_stats))` so callers never record a skipped or partial
/// frame as a completed present.
pub fn execute_direct_dma_bands(
    calls: &[PresentSubrectCall],
    pace_vsync: bool,
    initial_seq: u64,
    mut emit: impl FnMut(&PresentSubrectCall, bool) -> Result<BandPresentOutcome, VkResult>,
) -> Result<MultiBandPresentStats, (VkResult, MultiBandPresentStats)> {
    let mut stats = MultiBandPresentStats {
        completed_bands: 0,
        total_bands: calls.len(),
        elapsed_us: 0,
        skipped_busy: false,
        present_seq: initial_seq,
    };
    for (idx, call) in calls.iter().enumerate() {
        match emit(call, pace_vsync && idx == 0) {
            Ok(outcome) => {
                stats.elapsed_us = stats.elapsed_us.saturating_add(outcome.elapsed_us);
                stats.present_seq = outcome.present_seq;
                if outcome.skipped_busy {
                    stats.skipped_busy = true;
                    return Err((VkResult::NotReady, stats));
                }
                stats.completed_bands += 1;
            }
            Err(err) => return Err((err, stats)),
        }
    }
    Ok(stats)
}

/// Builds the exact `nvgpu_ui::present_vram_subrect` call sequence (row stride in **bytes**)
/// for all visible, unoccluded sub-rectangles of `desc` on `target`.
/// Rejects targets that require blending, translucency (`opacity < 255`), or RB swap before any
/// draw so unsupported direct DMA copies never corrupt pixels.
pub fn plan_present_subrects(
    src_va: u64,
    desc: ImageDesc,
    target: &SwapchainSurfaceTarget,
) -> Result<Vec<PresentSubrectCall>, VkResult> {
    let _ = validate_32bpp_present_image(desc)?;
    let rects = compute_clipped_present_rects(desc.width, desc.height, target);
    if rects.is_empty() {
        return Ok(Vec::new());
    }
    if !target.supports_direct_dma() {
        return Err(VkResult::ErrorFormatNotSupported);
    }
    Ok(rects
        .into_iter()
        .map(|r| PresentSubrectCall {
            src_va,
            src_stride_bytes: desc.pitch_bytes,
            src_x: r.src_x,
            src_y: r.src_y,
            dst_x: r.dst_x,
            dst_y: r.dst_y,
            width: r.width,
            height: r.height,
        })
        .collect())
}

/// Builds the exact `nvgpu_ui::composite_vram_rect` call sequence (row stride in **pixels**)
/// for all visible, unoccluded sub-rectangles of `desc` on `target`.
pub fn plan_composite_rects(
    src_va: u64,
    desc: ImageDesc,
    target: &SwapchainSurfaceTarget,
) -> Result<Vec<CompositeRectCall>, VkResult> {
    let src_pitch_px = validate_32bpp_present_image(desc)?;
    Ok(compute_clipped_present_rects(desc.width, desc.height, target)
        .into_iter()
        .map(|r| CompositeRectCall {
            src_va,
            src_pitch_px,
            dst_x: r.dst_x,
            dst_y: r.dst_y,
            src_x: r.src_x,
            src_y: r.src_y,
            width: r.width,
            height: r.height,
            blend: target.blend,
            swap_rb: target.swap_rb,
            straight_alpha: target.straight_alpha,
            opacity: target.opacity,
        })
        .collect())
}

/// Selects the exact GPU present path (`NoOp`, `DirectDma`, or `Composite`) for `desc` on `target`.
pub fn plan_surface_present(
    src_va: u64,
    desc: ImageDesc,
    target: &SwapchainSurfaceTarget,
) -> Result<SurfacePresentPlan, VkResult> {
    let src_pitch_px = validate_32bpp_present_image(desc)?;
    let rects = compute_clipped_present_rects(desc.width, desc.height, target);
    if rects.is_empty() {
        return Ok(SurfacePresentPlan::NoOp);
    }
    if target.supports_direct_dma() {
        Ok(SurfacePresentPlan::DirectDma(
            rects
                .into_iter()
                .map(|r| PresentSubrectCall {
                    src_va,
                    src_stride_bytes: desc.pitch_bytes,
                    src_x: r.src_x,
                    src_y: r.src_y,
                    dst_x: r.dst_x,
                    dst_y: r.dst_y,
                    width: r.width,
                    height: r.height,
                })
                .collect(),
        ))
    } else {
        Ok(SurfacePresentPlan::Composite(
            rects
                .into_iter()
                .map(|r| CompositeRectCall {
                    src_va,
                    src_pitch_px,
                    dst_x: r.dst_x,
                    dst_y: r.dst_y,
                    src_x: r.src_x,
                    src_y: r.src_y,
                    width: r.width,
                    height: r.height,
                    blend: target.blend,
                    swap_rb: target.swap_rb,
                    straight_alpha: target.straight_alpha,
                    opacity: target.opacity,
                })
                .collect(),
        ))
    }
}

/// Swapchain resources owned by a persistent [`VenusSession`].
#[derive(Clone, Debug)]
pub struct VenusSwapchainBinding {
    pub swapchain: VkSwapchain,
    pub backing: Vec<(VkImage, VkDeviceMemory)>,
    pub binding: Option<SurfaceBinding>,
}

/// Persistent per-client VirtIO-GPU Venus handle table surviving across command stream batches.
/// Guarantees complete handle and VRAM reclamation on explicit destroy or abrupt client teardown.
#[derive(Default)]
pub struct VenusSession {
    pub memories: BTreeMap<u64, VkDeviceMemory>,
    pub buffers: BTreeMap<u64, VkBuffer>,
    pub images: BTreeMap<u64, VkImage>,
    pub semaphores: BTreeMap<u64, VkSemaphore>,
    pub fences: BTreeMap<u64, VkFence>,
    pub swapchains: BTreeMap<u64, VenusSwapchainBinding>,
    pub surface_slots: SurfaceSlotTable,
    pub swapchain_bindings: BTreeMap<u64, SurfaceBinding>,
}

impl VenusSession {
    pub fn new() -> Self {
        Self::default()
    }

    /// Opens (or replaces) compositor slot `slot_id` with a fresh monotonic generation token.
    pub fn open_surface_slot(
        &mut self,
        slot_id: u64,
        target: SwapchainSurfaceTarget,
    ) -> SurfaceBinding {
        self.surface_slots.open_slot(slot_id, target)
    }

    /// Updates geometry/occluders/visibility for an active slot without advancing its generation.
    pub fn update_surface_slot(
        &mut self,
        binding: SurfaceBinding,
        target: SwapchainSurfaceTarget,
    ) -> bool {
        self.surface_slots.update_slot(binding, target)
    }

    /// Closes compositor slot `slot_id`, causing any subsequent acquire/present on swapchains
    /// bound to it to fail cleanly with `VkResult::ErrorSurfaceLostKhr` and zero DMA.
    pub fn close_surface_slot(&mut self, slot_id: u64) -> bool {
        self.surface_slots.close_slot(slot_id)
    }

    /// Closes a compositor slot only if its live generation matches `binding.generation`.
    pub fn close_surface_binding(&mut self, binding: SurfaceBinding) -> bool {
        self.surface_slots.close_binding(binding)
    }

    /// Associates a generation-scoped compositor surface binding with guest `swapchain_id`
    /// (may be called before or after `CreateSwapchainKhr`).
    pub fn bind_swapchain_surface(&mut self, swapchain_id: u64, binding: SurfaceBinding) {
        self.swapchain_bindings.insert(swapchain_id, binding);
        if let Some(sc) = self.swapchains.get_mut(&swapchain_id) {
            sc.binding = Some(binding);
        }
    }

    /// Detaches guest `swapchain_id` from its compositor surface slot (headless no-op presents).
    pub fn unbind_swapchain_surface(&mut self, swapchain_id: u64) {
        self.swapchain_bindings.remove(&swapchain_id);
        if let Some(sc) = self.swapchains.get_mut(&swapchain_id) {
            sc.binding = None;
        }
    }

    pub fn live_handle_count(&self) -> usize {
        self.memories.len()
            + self.buffers.len()
            + self.images.len()
            + self.semaphores.len()
            + self.fences.len()
            + self.swapchains.len()
    }
}

/// Present request handed from [`execute_venus_session`] to the host scanout/compositor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VenusPresentOp {
    pub swapchain_id: u64,
    pub binding: Option<SurfaceBinding>,
    pub image: VkImage,
    pub src_va: u64,
    pub pitch_bytes: u32,
    pub pitch_pixels: u32,
    pub width: u32,
    pub height: u32,
    pub target: Option<SwapchainSurfaceTarget>,
    pub plan: SurfacePresentPlan,
}

/// Host backend for [`execute_venus_session`] and [`teardown_venus_session`]: owns VRAM
/// allocation/reclamation and executes zero-copy scanout/composition presents.
pub trait VenusBackend {
    fn alloc_vram(
        &mut self,
        state: &mut VulkanDeviceState,
        size_bytes: u64,
        align: u64,
    ) -> Result<VkDeviceMemory, VkResult>;

    fn free_vram(&mut self, state: &mut VulkanDeviceState, memory: VkDeviceMemory);

    fn on_present(&mut self, op: VenusPresentOp) -> Result<u64, VkResult>;
}

/// Executes a decoded Venus wire stream against a persistent [`VenusSession`] and
/// [`VulkanDeviceState`], delegating VRAM alloc/free and zero-copy present to `backend`.
/// Shared by bare-metal `vulkan_host.rs` and host integration tests.
pub fn execute_venus_session<B: VenusBackend>(
    props: &PhysicalDeviceProperties,
    state: &mut VulkanDeviceState,
    session: &mut VenusSession,
    stream: &[u8],
    backend: &mut B,
) -> Result<(usize, Vec<u8>), &'static str> {
    let envelopes = decode_venus_stream(stream)?;
    let mut replies = Vec::with_capacity(envelopes.len() * 24);

    for env in &envelopes {
        let reply_needed = (env.flags & VN_CMD_FLAG_GENERATE_REPLY) != 0;
        let mut words: Vec<u32> = Vec::new();
        let res = match env.cmd {
            VenusCommand::CreateInstance { .. }
            | VenusCommand::DestroyInstance { .. }
            | VenusCommand::CreateDevice { .. }
            | VenusCommand::DestroyDevice { .. }
            | VenusCommand::DeviceWaitIdle { .. } => VkResult::Success,
            VenusCommand::EnumeratePhysicalDevices { .. } => {
                words.push(1);
                words.push(1);
                words.push(0);
                VkResult::Success
            }
            VenusCommand::GetPhysicalDeviceProperties { .. } => {
                words.push(props.api_version);
                words.push(props.vendor_id);
                words.push(props.device_id);
                words.push(props.sm_version);
                words.push(props.max_image_dimension_2d);
                VkResult::Success
            }
            VenusCommand::GetPhysicalDeviceMemoryProperties { .. } => {
                words.push(props.memory_heaps.len() as u32);
                words.push((props.memory_heaps[0].size_bytes >> 20) as u32);
                words.push((props.memory_heaps[1].size_bytes >> 20) as u32);
                VkResult::Success
            }
            VenusCommand::AllocateMemory {
                memory_id,
                size_bytes,
                memory_type_index,
                ..
            } => {
                if size_bytes == 0 || memory_type_index >= 2 {
                    VkResult::ErrorOutOfDeviceMemory
                } else {
                    match session.memories.entry(memory_id) {
                        Entry::Occupied(_) => VkResult::ErrorInitializationFailed,
                        Entry::Vacant(slot) => {
                            match backend.alloc_vram(state, size_bytes, MIN_VRAM_ALLOC_ALIGN) {
                                Ok(h) => {
                                    slot.insert(h);
                                    VkResult::Success
                                }
                                Err(e) => e,
                            }
                        }
                    }
                }
            }
            VenusCommand::FreeMemory { memory_id, .. } => {
                if let Some(h) = session.memories.remove(&memory_id) {
                    backend.free_vram(state, h);
                }
                VkResult::Success
            }
            VenusCommand::CreateBuffer {
                buffer_id,
                size_bytes,
                usage,
                ..
            } => match session.buffers.entry(buffer_id) {
                Entry::Occupied(_) => VkResult::ErrorInitializationFailed,
                Entry::Vacant(slot) => match state.create_buffer(size_bytes, usage) {
                    Ok(h) => {
                        slot.insert(h);
                        VkResult::Success
                    }
                    Err(e) => e,
                },
            },
            VenusCommand::DestroyBuffer { buffer_id, .. } => {
                if let Some(h) = session.buffers.remove(&buffer_id) {
                    let _ = state.destroy_buffer(h);
                }
                VkResult::Success
            }
            VenusCommand::BindBufferMemory {
                buffer_id,
                memory_id,
                offset,
                ..
            } => match (
                session.buffers.get(&buffer_id).copied(),
                session.memories.get(&memory_id).copied(),
            ) {
                (Some(b), Some(m)) => state
                    .bind_buffer_memory(b, m, offset)
                    .map(|_| VkResult::Success)
                    .unwrap_or_else(|e| e),
                _ => VkResult::ErrorOutOfDeviceMemory,
            },
            VenusCommand::CreateImage {
                image_id,
                width,
                height,
                format,
                usage,
                ..
            } => match session.images.entry(image_id) {
                Entry::Occupied(_) => VkResult::ErrorInitializationFailed,
                Entry::Vacant(slot) => match VkFormat::from_raw(format) {
                    Some(fmt) => match state.create_image(width, height, fmt, usage) {
                        Ok(h) => {
                            slot.insert(h);
                            VkResult::Success
                        }
                        Err(e) => e,
                    },
                    None => VkResult::ErrorFormatNotSupported,
                },
            },
            VenusCommand::DestroyImage { image_id, .. } => {
                if let Some(h) = session.images.remove(&image_id) {
                    let _ = state.destroy_image(h);
                }
                VkResult::Success
            }
            VenusCommand::BindImageMemory {
                image_id,
                memory_id,
                offset,
                ..
            } => match (
                session.images.get(&image_id).copied(),
                session.memories.get(&memory_id).copied(),
            ) {
                (Some(i), Some(m)) => state
                    .bind_image_memory(i, m, offset)
                    .map(|_| VkResult::Success)
                    .unwrap_or_else(|e| e),
                _ => VkResult::ErrorOutOfDeviceMemory,
            },
            VenusCommand::CreateSemaphore {
                semaphore_id,
                initial_value,
                ..
            } => match session.semaphores.entry(semaphore_id) {
                Entry::Occupied(_) => VkResult::ErrorInitializationFailed,
                Entry::Vacant(slot) => {
                    let h = state.create_semaphore(initial_value);
                    slot.insert(h);
                    VkResult::Success
                }
            },
            VenusCommand::DestroySemaphore { semaphore_id, .. } => {
                if let Some(h) = session.semaphores.remove(&semaphore_id) {
                    let _ = state.destroy_semaphore(h);
                }
                VkResult::Success
            }
            VenusCommand::SignalSemaphore {
                semaphore_id,
                value,
                ..
            } => match session.semaphores.get(&semaphore_id).copied() {
                Some(s) => state
                    .signal_semaphore(s, value)
                    .map(|()| VkResult::Success)
                    .unwrap_or_else(|e| e),
                None => VkResult::ErrorDeviceLost,
            },
            VenusCommand::CreateFence {
                fence_id, signaled, ..
            } => match session.fences.entry(fence_id) {
                Entry::Occupied(_) => VkResult::ErrorInitializationFailed,
                Entry::Vacant(slot) => {
                    let h = state.create_fence(signaled);
                    slot.insert(h);
                    VkResult::Success
                }
            },
            VenusCommand::DestroyFence { fence_id, .. } => {
                if let Some(h) = session.fences.remove(&fence_id) {
                    let _ = state.destroy_fence(h);
                }
                VkResult::Success
            }
            VenusCommand::WaitForFences { fence_id, .. } => {
                match session.fences.get(&fence_id).and_then(|f| state.fences.get(f)) {
                    Some(fs) if fs.signaled => VkResult::Success,
                    Some(_) => VkResult::NotReady,
                    None => VkResult::ErrorDeviceLost,
                }
            }
            VenusCommand::CreateSwapchainKhr {
                swapchain_id,
                width,
                height,
                format,
                image_count,
                ..
            } => {
                if session.swapchains.contains_key(&swapchain_id) || image_count == 0 {
                    VkResult::ErrorInitializationFailed
                } else if let Some(fmt) = VkFormat::from_raw(format) {
                    let count = (image_count as usize).clamp(2, 4);
                    let mut backing: Vec<(VkImage, VkDeviceMemory)> = Vec::with_capacity(count);
                    let mut handles: Vec<VkImage> = Vec::with_capacity(count);
                    let mut err = None;
                    for _ in 0..count {
                        let img = match state.create_image(
                            width,
                            height,
                            fmt,
                            VK_IMAGE_USAGE_COLOR_ATTACHMENT
                                | VK_IMAGE_USAGE_STORAGE
                                | VK_IMAGE_USAGE_SAMPLED
                                | VK_IMAGE_USAGE_TRANSFER_SRC,
                        ) {
                            Ok(img) => img,
                            Err(e) => {
                                err = Some(e);
                                break;
                            }
                        };
                        let bytes = state.image_byte_size(img).unwrap_or(0);
                        let mem = match backend.alloc_vram(state, bytes, 4096) {
                            Ok(mem) => mem,
                            Err(e) => {
                                let _ = state.destroy_image(img);
                                err = Some(e);
                                break;
                            }
                        };
                        if let Err(e) = state.bind_image_memory(img, mem, 0) {
                            let _ = state.destroy_image(img);
                            backend.free_vram(state, mem);
                            err = Some(e);
                            break;
                        }
                        backing.push((img, mem));
                        handles.push(img);
                    }
                    if let Some(e) = err {
                        for (img, mem) in backing {
                            let _ = state.destroy_image(img);
                            backend.free_vram(state, mem);
                        }
                        e
                    } else {
                        match state.create_swapchain(width, height, fmt, handles) {
                            Ok(sc) => {
                                let binding = session.swapchain_bindings.get(&swapchain_id).copied();
                                session.swapchains.insert(
                                    swapchain_id,
                                    VenusSwapchainBinding {
                                        swapchain: sc,
                                        backing,
                                        binding,
                                    },
                                );
                                words.push(count as u32);
                                VkResult::Success
                            }
                            Err(e) => {
                                for (img, mem) in backing {
                                    let _ = state.destroy_image(img);
                                    backend.free_vram(state, mem);
                                }
                                e
                            }
                        }
                    }
                } else {
                    VkResult::ErrorFormatNotSupported
                }
            }
            VenusCommand::DestroySwapchainKhr { swapchain_id, .. } => {
                session.swapchain_bindings.remove(&swapchain_id);
                if let Some(sc) = session.swapchains.remove(&swapchain_id) {
                    let _ = state.destroy_swapchain(sc.swapchain);
                    for (img, mem) in sc.backing {
                        let _ = state.destroy_image(img);
                        backend.free_vram(state, mem);
                    }
                }
                VkResult::Success
            }
            VenusCommand::AcquireNextImageKhr {
                swapchain_id,
                signal_semaphore_id,
                signal_fence_id,
                ..
            } => match session
                .swapchains
                .get(&swapchain_id)
                .map(|b| (b.swapchain, b.binding))
            {
                Some((sc, binding)) => {
                    if let Some(bind) = binding
                        && session.surface_slots.resolve(bind).is_none()
                    {
                        VkResult::ErrorSurfaceLostKhr
                    } else {
                        match state.acquire_next_image(sc) {
                            Ok((idx, _img)) => {
                                if signal_semaphore_id != 0
                                    && let Some(sem) =
                                        session.semaphores.get(&signal_semaphore_id).copied()
                                    && let Some(cur) = state.semaphore_value(sem)
                                {
                                    let _ = state.signal_semaphore(sem, cur.saturating_add(1));
                                }
                                if signal_fence_id != 0
                                    && let Some(fence) =
                                        session.fences.get(&signal_fence_id).copied()
                                {
                                    let _ = state.signal_fence(fence);
                                }
                                words.push(idx);
                                VkResult::Success
                            }
                            Err(e) => e,
                        }
                    }
                }
                None => VkResult::ErrorDeviceLost,
            },
            VenusCommand::QueuePresentKhr {
                swapchain_id,
                image_index,
                wait_semaphore_id,
                wait_value,
                ..
            } => {
                let sem_ready = if wait_semaphore_id == 0 {
                    Ok(())
                } else {
                    match session
                        .semaphores
                        .get(&wait_semaphore_id)
                        .and_then(|s| state.semaphore_value(*s))
                    {
                        Some(cur) if cur >= wait_value => Ok(()),
                        Some(_) => Err(VkResult::NotReady),
                        None => Err(VkResult::ErrorDeviceLost),
                    }
                };
                match sem_ready {
                    Err(e) => e,
                    Ok(()) => match session
                        .swapchains
                        .get(&swapchain_id)
                        .map(|b| (b.swapchain, b.binding))
                    {
                        Some((sc, binding)) => {
                            let resolved_target = match binding {
                                Some(bind) => match session.surface_slots.resolve(bind) {
                                    Some(live) => Ok(Some(live.clone())),
                                    None => Err(VkResult::ErrorSurfaceLostKhr),
                                },
                                None => Ok(None),
                            };
                            match resolved_target {
                                Err(e) => e,
                                Ok(target) => {
                                    let img = state
                                        .swapchains
                                        .get(&sc)
                                        .and_then(|d| d.images.get(image_index as usize).copied())
                                        .ok_or(VkResult::ErrorInitializationFailed);
                                    match img {
                                        Err(e) => e,
                                        Ok(img) => match state.image_gpu_va(img) {
                                            Some((src_va, desc)) => {
                                                let plan = match &target {
                                                    Some(live) => {
                                                        plan_surface_present(src_va, desc, live)
                                                    }
                                                    None => Ok(SurfacePresentPlan::NoOp),
                                                };
                                                match plan {
                                                    Err(e) => e,
                                                    Ok(plan) => {
                                                        let pitch_pixels =
                                                            desc.pitch_pixels().unwrap_or(0);
                                                        match backend.on_present(VenusPresentOp {
                                                            swapchain_id,
                                                            binding,
                                                            image: img,
                                                            src_va,
                                                            pitch_bytes: desc.pitch_bytes,
                                                            pitch_pixels,
                                                            width: desc.width,
                                                            height: desc.height,
                                                            target,
                                                            plan,
                                                        }) {
                                                            Ok(seq) => {
                                                                let _ = state
                                                                    .record_swapchain_present(
                                                                        sc,
                                                                        image_index,
                                                                    );
                                                                state.total_presents = state
                                                                    .total_presents
                                                                    .saturating_add(1);
                                                                words.push(seq as u32);
                                                                words.push((seq >> 32) as u32);
                                                                VkResult::Success
                                                            }
                                                            Err(e) => e,
                                                        }
                                                    }
                                                }
                                            }
                                            None => VkResult::ErrorOutOfDeviceMemory,
                                        },
                                    }
                                }
                            }
                        }
                        None => VkResult::ErrorDeviceLost,
                    },
                }
            }
            VenusCommand::QueueSubmit {
                fence_id,
                signal_semaphore_id,
                signal_value,
                ..
            } => {
                if let Some(s) = session.semaphores.get(&signal_semaphore_id).copied() {
                    let _ = state.signal_semaphore(s, signal_value);
                }
                if let Some(f) = session.fences.get(&fence_id).copied() {
                    let _ = state.signal_fence(f);
                }
                state.total_submits += 1;
                VkResult::Success
            }
        };
        if reply_needed {
            encode_venus_reply(&mut replies, env.cmd_type, res, &words);
        }
        state.total_venus_cmds += 1;
    }
    Ok((envelopes.len(), replies))
}

/// Reclaims every Vulkan handle and VRAM block owned by `session` (safe on crash or disconnect).
pub fn teardown_venus_session<B: VenusBackend>(
    state: &mut VulkanDeviceState,
    session: &mut VenusSession,
    backend: &mut B,
) {
    let swapchains = core::mem::take(&mut session.swapchains);
    for (_, sc) in swapchains {
        let _ = state.destroy_swapchain(sc.swapchain);
        for (img, mem) in sc.backing {
            let _ = state.destroy_image(img);
            backend.free_vram(state, mem);
        }
    }
    for (_, h) in core::mem::take(&mut session.buffers) {
        let _ = state.destroy_buffer(h);
    }
    for (_, h) in core::mem::take(&mut session.images) {
        let _ = state.destroy_image(h);
    }
    for (_, h) in core::mem::take(&mut session.semaphores) {
        let _ = state.destroy_semaphore(h);
    }
    for (_, h) in core::mem::take(&mut session.fences) {
        let _ = state.destroy_fence(h);
    }
    for (_, h) in core::mem::take(&mut session.memories) {
        backend.free_vram(state, h);
    }
    session.swapchain_bindings.clear();
    session.surface_slots.clear();
}

/// Direct stereo swapchain pair (left + right eye `DEVICE_LOCAL` VRAM swapchains) for zero-copy
/// bare-metal CranVR stereo submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StereoSwapchain {
    pub left: VkSwapchain,
    pub right: VkSwapchain,
    pub eye_width: u32,
    pub eye_height: u32,
    pub format: VkFormat,
    pub next_seq: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AcquiredStereoEyePair {
    pub left_index: u32,
    pub left_image: VkImage,
    pub right_index: u32,
    pub right_image: VkImage,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubmittedStereoFrame {
    pub seq: u64,
    pub left_va: u64,
    pub right_va: u64,
    pub width: u32,
    pub height: u32,
    pub pitch_bytes: u32,
    pub format: VkFormat,
}

impl StereoSwapchain {
    /// Pairs two distinct swapchains of matching eye geometry and pixel format.
    pub fn new(
        state: &VulkanDeviceState,
        left: VkSwapchain,
        right: VkSwapchain,
    ) -> Result<Self, VkResult> {
        if left == right {
            return Err(VkResult::ErrorInitializationFailed);
        }
        let l = state
            .swapchains
            .get(&left)
            .ok_or(VkResult::ErrorDeviceLost)?;
        let r = state
            .swapchains
            .get(&right)
            .ok_or(VkResult::ErrorDeviceLost)?;
        if l.width != r.width || l.height != r.height || l.format != r.format {
            return Err(VkResult::ErrorFormatNotSupported);
        }
        Ok(Self {
            left,
            right,
            eye_width: l.width,
            eye_height: l.height,
            format: l.format,
            next_seq: 1,
        })
    }

    /// Atomically acquires the next left and right eye swapchain images.
    pub fn acquire_pair(
        &mut self,
        state: &mut VulkanDeviceState,
    ) -> Result<AcquiredStereoEyePair, VkResult> {
        if !state.swapchains.contains_key(&self.left) || !state.swapchains.contains_key(&self.right)
        {
            return Err(VkResult::ErrorDeviceLost);
        }
        let (left_index, left_image) = state.acquire_next_image(self.left)?;
        let (right_index, right_image) = state.acquire_next_image(self.right)?;
        Ok(AcquiredStereoEyePair {
            left_index,
            left_image,
            right_index,
            right_image,
        })
    }

    /// Validates both VRAM-bound eye images and records an atomic stereo submission without
    /// mutating state if either eye is invalid or unbound.
    pub fn submit_pair(
        &mut self,
        state: &mut VulkanDeviceState,
        left_index: u32,
        right_index: u32,
    ) -> Result<SubmittedStereoFrame, VkResult> {
        let left_img = state
            .swapchains
            .get(&self.left)
            .ok_or(VkResult::ErrorDeviceLost)?
            .images
            .get(left_index as usize)
            .copied()
            .ok_or(VkResult::ErrorInitializationFailed)?;
        let right_img = state
            .swapchains
            .get(&self.right)
            .ok_or(VkResult::ErrorDeviceLost)?
            .images
            .get(right_index as usize)
            .copied()
            .ok_or(VkResult::ErrorInitializationFailed)?;
        let (left_va, left_desc) = state
            .image_gpu_va(left_img)
            .ok_or(VkResult::ErrorOutOfDeviceMemory)?;
        let (right_va, right_desc) = state
            .image_gpu_va(right_img)
            .ok_or(VkResult::ErrorOutOfDeviceMemory)?;
        if left_desc.width != self.eye_width
            || left_desc.height != self.eye_height
            || right_desc.width != self.eye_width
            || right_desc.height != self.eye_height
            || left_desc.pitch_bytes != right_desc.pitch_bytes
        {
            return Err(VkResult::ErrorFormatNotSupported);
        }
        let _ = state.record_swapchain_present(self.left, left_index)?;
        let _ = state.record_swapchain_present(self.right, right_index)?;
        state.total_presents = state.total_presents.saturating_add(2);
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        Ok(SubmittedStereoFrame {
            seq,
            left_va,
            right_va,
            width: self.eye_width,
            height: self.eye_height,
            pitch_bytes: left_desc.pitch_bytes,
            format: self.format,
        })
    }
}
