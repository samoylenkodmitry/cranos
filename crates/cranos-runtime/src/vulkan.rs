//! Native `no_std` CranOS Vulkan 1.2 core object model, command buffer recorder, timeline
//! semaphores, memory/heap model, and VirtIO-GPU Venus (`vn_protocol`) wire codec (Phase 6).
//!
//! Eliminates the Linux `gpu-service` VM cold-boot tax for bare-metal Turing (`sm_75`) graphics,
//! compute, and direct VRAM-to-PDISP scanout while sharing one strongly-typed command/protocol
//! core between the kernel executor (`vulkan_host.rs`) and host tests.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;
use core::marker::PhantomData;

/// Raw 64-bit Vulkan or Venus handle identifier used as a flat table key.
pub trait HandleKey: Copy + Eq {
    /// Returns the raw 64-bit handle bits.
    fn raw_handle(self) -> u64;
    /// Reconstructs a typed handle from raw 64-bit bits.
    fn from_raw_handle(raw: u64) -> Self;
}

impl HandleKey for u64 {
    #[inline]
    fn raw_handle(self) -> u64 {
        self
    }

    #[inline]
    fn from_raw_handle(raw: u64) -> Self {
        raw
    }
}

#[inline]
const fn hash_u64(k: u64) -> u64 {
    let x = (k ^ (k >> 33)).wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    x ^ (x >> 33)
}

#[inline]
const fn meta_tag(h: u64) -> u8 {
    ((h >> 57) as u8) | 0x80
}

/// Cache-friendly power-of-two open-addressed map for arbitrary 64-bit handle keys.
/// Uses backward-shift deletion (zero tombstones) so steady-state create/destroy churn
/// performs zero heap allocations and zero rehashes.
#[derive(Clone, Debug)]
pub struct FlatHandleMap<K, V> {
    meta: Vec<u8>,
    keys: Vec<u64>,
    vals: Vec<Option<V>>,
    len: usize,
    _marker: PhantomData<K>,
}

impl<K, V> Default for FlatHandleMap<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K, V> FlatHandleMap<K, V> {
    /// Creates an empty map with zero heap allocations.
    pub const fn new() -> Self {
        Self {
            meta: Vec::new(),
            keys: Vec::new(),
            vals: Vec::new(),
            len: 0,
            _marker: PhantomData,
        }
    }

    /// Returns the number of live entries.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the map contains no entries.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Removes all entries while retaining backing capacity for reuse.
    pub fn clear(&mut self) {
        if self.len > 0 {
            self.meta.fill(0);
            for v in &mut self.vals {
                *v = None;
            }
            self.len = 0;
        }
    }

    /// Iterates over all live values.
    pub fn values(&self) -> impl Iterator<Item = &V> {
        self.vals.iter().filter_map(Option::as_ref)
    }
}

impl<K: HandleKey, V> FlatHandleMap<K, V> {
    #[inline]
    fn find_slot(&self, raw: u64) -> Option<usize> {
        let cap = self.meta.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let h = hash_u64(raw);
        let tag = meta_tag(h);
        let mut idx = (h as usize) & mask;
        loop {
            let m = self.meta[idx];
            if m == 0 {
                return None;
            }
            if m == tag && self.keys[idx] == raw {
                return Some(idx);
            }
            idx = (idx + 1) & mask;
        }
    }

    fn grow(&mut self) {
        let new_cap = if self.meta.is_empty() {
            16
        } else {
            self.meta.len() * 2
        };
        let mask = new_cap - 1;
        let mut new_meta = alloc::vec![0u8; new_cap];
        let mut new_keys = alloc::vec![0u64; new_cap];
        let mut new_vals: Vec<Option<V>> = Vec::with_capacity(new_cap);
        new_vals.resize_with(new_cap, || None);

        let old_meta = core::mem::take(&mut self.meta);
        let old_keys = core::mem::take(&mut self.keys);
        let mut old_vals = core::mem::take(&mut self.vals);

        for i in 0..old_meta.len() {
            let tag = old_meta[i];
            if tag == 0 {
                continue;
            }
            let raw = old_keys[i];
            let mut idx = (hash_u64(raw) as usize) & mask;
            while new_meta[idx] != 0 {
                idx = (idx + 1) & mask;
            }
            new_meta[idx] = tag;
            new_keys[idx] = raw;
            new_vals[idx] = old_vals[i].take();
        }

        self.meta = new_meta;
        self.keys = new_keys;
        self.vals = new_vals;
    }

    /// Returns `true` if `key` is present.
    #[inline]
    pub fn contains_key(&self, key: &K) -> bool {
        self.find_slot(key.raw_handle()).is_some()
    }

    /// Returns a shared reference to the value stored under `key`.
    #[inline]
    pub fn get(&self, key: &K) -> Option<&V> {
        let idx = self.find_slot(key.raw_handle())?;
        self.vals[idx].as_ref()
    }

    /// Returns a mutable reference to the value stored under `key`.
    #[inline]
    pub fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        let idx = self.find_slot(key.raw_handle())?;
        self.vals[idx].as_mut()
    }

    /// Inserts `value` under `key`, returning the previous value if `key` existed.
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        let raw = key.raw_handle();
        if self.meta.is_empty() {
            self.grow();
        } else if (self.len + 1) * 4 > self.meta.len() * 3 {
            if let Some(idx) = self.find_slot(raw) {
                return self.vals[idx].replace(value);
            }
            self.grow();
        }
        let mask = self.meta.len() - 1;
        let h = hash_u64(raw);
        let tag = meta_tag(h);
        let mut idx = (h as usize) & mask;
        loop {
            let m = self.meta[idx];
            if m == 0 {
                self.meta[idx] = tag;
                self.keys[idx] = raw;
                self.vals[idx] = Some(value);
                self.len += 1;
                return None;
            }
            if m == tag && self.keys[idx] == raw {
                return self.vals[idx].replace(value);
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Removes `key` from the map using tombstone-free backward-shift deletion.
    pub fn remove(&mut self, key: &K) -> Option<V> {
        let raw = key.raw_handle();
        let mut hole = self.find_slot(raw)?;
        let removed = self.vals[hole].take();
        self.len -= 1;
        let mask = self.meta.len() - 1;
        let mut cur = (hole + 1) & mask;
        loop {
            let m = self.meta[cur];
            if m == 0 {
                self.meta[hole] = 0;
                break;
            }
            let cur_key = self.keys[cur];
            let ideal = (hash_u64(cur_key) as usize) & mask;
            let dist_cur = cur.wrapping_sub(ideal) & mask;
            let dist_hole = hole.wrapping_sub(ideal) & mask;
            if dist_hole < dist_cur {
                self.meta[hole] = m;
                self.keys[hole] = cur_key;
                self.vals[hole] = self.vals[cur].take();
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
        removed
    }

    /// Iterates over all live `(key, &value)` pairs.
    pub fn iter(&self) -> impl Iterator<Item = (K, &V)> {
        self.keys
            .iter()
            .zip(self.vals.iter())
            .filter_map(|(&k, v)| v.as_ref().map(|val| (K::from_raw_handle(k), val)))
    }
}

impl<K: HandleKey, V> IntoIterator for FlatHandleMap<K, V> {
    type Item = (K, V);
    type IntoIter = FlatHandleMapIntoIter<K, V>;

    fn into_iter(self) -> Self::IntoIter {
        FlatHandleMapIntoIter {
            iter: self.keys.into_iter().zip(self.vals),
            _marker: PhantomData,
        }
    }
}

/// Consuming iterator over live `(key, value)` pairs of a [`FlatHandleMap`].
pub struct FlatHandleMapIntoIter<K, V> {
    iter: core::iter::Zip<alloc::vec::IntoIter<u64>, alloc::vec::IntoIter<Option<V>>>,
    _marker: PhantomData<K>,
}

impl<K: HandleKey, V> Iterator for FlatHandleMapIntoIter<K, V> {
    type Item = (K, V);

    fn next(&mut self) -> Option<Self::Item> {
        for (raw, val) in self.iter.by_ref() {
            if let Some(v) = val {
                return Some((K::from_raw_handle(raw), v));
            }
        }
        None
    }
}

const SLOT_GEN_MASK: u32 = 0x00FF_FFFF;

#[inline]
const fn pack_slot_handle(type_tag: u8, generation: u32, idx: usize) -> u64 {
    ((type_tag as u64) << 56) | (((generation & SLOT_GEN_MASK) as u64) << 32) | ((idx as u64) + 1)
}

#[inline]
const fn unpack_slot_handle(type_tag: u8, raw: u64) -> Option<(usize, u32)> {
    let tag = (raw >> 56) as u8;
    let generation = ((raw >> 32) as u32) & SLOT_GEN_MASK;
    let lo = raw as u32;
    if tag != type_tag || generation == 0 || lo == 0 {
        return None;
    }
    Some(((lo - 1) as usize, generation))
}

#[inline]
const fn next_slot_gen(cur: u32) -> u32 {
    let n = (cur + 1) & SLOT_GEN_MASK;
    if n == 0 { 1 } else { n }
}

#[derive(Clone, Debug)]
struct HandleSlot<V> {
    generation: u32,
    value: Option<V>,
}

/// Direct-indexed O(1) generational Vulkan object handle table with free-list slot reuse.
///
/// Device-allocated handles resolve with a single bounds check and generation comparison
/// (zero hashing, zero tree traversal, zero steady-state allocations). Arbitrary externally
/// inserted keys fall back transparently to a lazy overflow map.
#[derive(Clone, Debug)]
pub struct HandleTable<K, V> {
    type_tag: u8,
    slots: Vec<HandleSlot<V>>,
    free_list: Vec<u32>,
    slot_len: usize,
    overflow: FlatHandleMap<K, V>,
}

impl<K, V> Default for HandleTable<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K, V> HandleTable<K, V> {
    /// Creates an empty handle table with zero heap allocations.
    pub const fn new() -> Self {
        Self::new_tagged(0xFF)
    }

    const fn new_tagged(type_tag: u8) -> Self {
        Self {
            type_tag,
            slots: Vec::new(),
            free_list: Vec::new(),
            slot_len: 0,
            overflow: FlatHandleMap::new(),
        }
    }

    /// Returns the total number of live entries.
    #[inline]
    pub const fn len(&self) -> usize {
        self.slot_len + self.overflow.len()
    }

    /// Returns `true` if no entries are currently stored.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Clears all entries while retaining backing capacity.
    pub fn clear(&mut self) {
        self.slots.clear();
        self.free_list.clear();
        self.slot_len = 0;
        self.overflow.clear();
    }

    /// Iterates over all live values.
    pub fn values(&self) -> impl Iterator<Item = &V> {
        self.slots
            .iter()
            .filter_map(|s| s.value.as_ref())
            .chain(self.overflow.values())
    }
}

impl<K: HandleKey, V> HandleTable<K, V> {
    fn alloc_with(&mut self, build: impl FnOnce(K) -> V) -> K {
        if let Some(idx_u32) = self.free_list.pop() {
            let idx = idx_u32 as usize;
            let mut generation = self.slots[idx].generation;
            let mut handle = K::from_raw_handle(pack_slot_handle(self.type_tag, generation, idx));
            if !self.overflow.is_empty() {
                while self.overflow.contains_key(&handle) {
                    generation = next_slot_gen(generation);
                    handle = K::from_raw_handle(pack_slot_handle(self.type_tag, generation, idx));
                }
                self.slots[idx].generation = generation;
            }
            self.slots[idx].value = Some(build(handle));
            self.slot_len += 1;
            return handle;
        }
        let idx = self.slots.len();
        let mut generation = 1u32;
        let mut handle = K::from_raw_handle(pack_slot_handle(self.type_tag, generation, idx));
        if !self.overflow.is_empty() {
            while self.overflow.contains_key(&handle) {
                generation = next_slot_gen(generation);
                handle = K::from_raw_handle(pack_slot_handle(self.type_tag, generation, idx));
            }
        }
        self.slots.push(HandleSlot {
            generation,
            value: Some(build(handle)),
        });
        self.slot_len += 1;
        handle
    }

    /// Returns `true` if `key` currently refers to a live object.
    #[inline]
    pub fn contains_key(&self, key: &K) -> bool {
        self.get(key).is_some()
    }

    /// Returns a shared reference to the live object for `key`, rejecting stale handles.
    #[inline]
    pub fn get(&self, key: &K) -> Option<&V> {
        let raw = key.raw_handle();
        if let Some((idx, generation)) = unpack_slot_handle(self.type_tag, raw)
            && let Some(slot) = self.slots.get(idx)
            && slot.generation == generation
        {
            return slot.value.as_ref();
        }
        if self.overflow.is_empty() {
            None
        } else {
            self.overflow.get(key)
        }
    }

    /// Returns a mutable reference to the live object for `key`, rejecting stale handles.
    #[inline]
    pub fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        let raw = key.raw_handle();
        if let Some((idx, generation)) = unpack_slot_handle(self.type_tag, raw)
            && let Some(slot) = self.slots.get_mut(idx)
            && slot.generation == generation
        {
            return slot.value.as_mut();
        }
        if self.overflow.is_empty() {
            None
        } else {
            self.overflow.get_mut(key)
        }
    }

    /// Inserts or replaces an entry for `key`.
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        let raw = key.raw_handle();
        if let Some((idx, generation)) = unpack_slot_handle(self.type_tag, raw)
            && let Some(slot) = self.slots.get_mut(idx)
            && slot.generation == generation
            && slot.value.is_some()
        {
            return slot.value.replace(value);
        }
        self.overflow.insert(key, value)
    }

    /// Removes `key`, advancing its slot generation so any stale copy of `key` is rejected.
    pub fn remove(&mut self, key: &K) -> Option<V> {
        let raw = key.raw_handle();
        if let Some((idx, generation)) = unpack_slot_handle(self.type_tag, raw)
            && let Some(slot) = self.slots.get_mut(idx)
            && slot.generation == generation
            && slot.value.is_some()
        {
            let val = slot.value.take();
            slot.generation = next_slot_gen(slot.generation);
            if let Ok(idx_u32) = u32::try_from(idx) {
                self.free_list.push(idx_u32);
            }
            self.slot_len -= 1;
            return val;
        }
        if self.overflow.is_empty() {
            None
        } else {
            self.overflow.remove(key)
        }
    }

    /// Iterates over all live `(key, &value)` pairs.
    pub fn iter(&self) -> impl Iterator<Item = (K, &V)> {
        let tag = self.type_tag;
        self.slots
            .iter()
            .enumerate()
            .filter_map(move |(idx, slot)| {
                slot.value.as_ref().map(|v| {
                    (
                        K::from_raw_handle(pack_slot_handle(tag, slot.generation, idx)),
                        v,
                    )
                })
            })
            .chain(self.overflow.iter())
    }
}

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

macro_rules! impl_handle_key {
    ($($ty:ident),* $(,)?) => {
        $(
            impl HandleKey for $ty {
                #[inline]
                fn raw_handle(self) -> u64 {
                    self.0
                }

                #[inline]
                fn from_raw_handle(raw: u64) -> Self {
                    Self(raw)
                }
            }
        )*
    };
}

impl_handle_key!(
    VkDeviceMemory,
    VkBuffer,
    VkImage,
    VkPipeline,
    VkSemaphore,
    VkFence,
    VkSampler,
    VkDescriptorSet,
    VkSwapchain,
);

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
    pub memories: HandleTable<VkDeviceMemory, MemoryAllocation>,
    pub buffers: HandleTable<VkBuffer, BufferDesc>,
    pub images: HandleTable<VkImage, ImageDesc>,
    pub semaphores: HandleTable<VkSemaphore, TimelineSemaphore>,
    pub fences: HandleTable<VkFence, FenceState>,
    pub samplers: HandleTable<VkSampler, SamplerDesc>,
    pub descriptor_sets: HandleTable<VkDescriptorSet, DescriptorSetDesc>,
    pub swapchains: HandleTable<VkSwapchain, SwapchainDesc>,
    pub total_submits: u64,
    pub total_presents: u64,
    pub total_venus_cmds: u64,
}

impl VulkanDeviceState {
    pub fn new() -> Self {
        Self {
            memories: HandleTable::new_tagged(1),
            buffers: HandleTable::new_tagged(2),
            images: HandleTable::new_tagged(3),
            semaphores: HandleTable::new_tagged(4),
            fences: HandleTable::new_tagged(5),
            samplers: HandleTable::new_tagged(6),
            descriptor_sets: HandleTable::new_tagged(7),
            swapchains: HandleTable::new_tagged(8),
            total_submits: 0,
            total_presents: 0,
            total_venus_cmds: 0,
        }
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
        let handle = self.memories.alloc_with(|handle| MemoryAllocation {
            handle,
            size_bytes,
            memory_type_index,
            gpu_va,
        });
        Ok(handle)
    }

    pub fn free_memory(&mut self, handle: VkDeviceMemory) -> bool {
        self.memories.remove(&handle).is_some()
    }

    pub fn create_buffer(&mut self, size_bytes: u64, usage: u32) -> Result<VkBuffer, VkResult> {
        if size_bytes == 0 {
            return Err(VkResult::ErrorOutOfDeviceMemory);
        }
        let handle = self.buffers.alloc_with(|handle| BufferDesc {
            handle,
            size_bytes,
            usage,
            bound_memory: None,
        });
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
        let handle = self.images.alloc_with(|handle| ImageDesc {
            handle,
            width,
            height,
            format,
            usage,
            pitch_bytes,
            layout: VkImageLayout::Undefined,
            bound_memory: None,
        });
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
        let end = offset
            .checked_add(need)
            .ok_or(VkResult::ErrorOutOfDeviceMemory)?;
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
        self.semaphores.alloc_with(|handle| TimelineSemaphore {
            handle,
            value: initial_value,
        })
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
        self.fences
            .alloc_with(|handle| FenceState { handle, signaled })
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
        self.samplers.alloc_with(|handle| SamplerDesc {
            handle,
            linear_filter,
            clamp_to_edge,
        })
    }

    pub fn destroy_sampler(&mut self, handle: VkSampler) -> bool {
        self.samplers.remove(&handle).is_some()
    }

    pub fn create_descriptor_set(
        &mut self,
        uniform_buffer: Option<(u32, VkBuffer, u64, u32)>,
        sampled_image: Option<(VkImage, VkSampler)>,
    ) -> VkDescriptorSet {
        self.descriptor_sets.alloc_with(|handle| DescriptorSetDesc {
            handle,
            uniform_buffer,
            sampled_image,
        })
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
        let handle = self.swapchains.alloc_with(|handle| SwapchainDesc {
            handle,
            width,
            height,
            format,
            images,
            next_acquire: 0,
            presents: 0,
        });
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

    pub fn record_swapchain_present(
        &mut self,
        handle: VkSwapchain,
        image_index: u32,
    ) -> Result<VkImage, VkResult> {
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

#[inline]
fn put_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn put_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn le_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn le_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

#[inline]
const fn venus_payload_len(cmd_type: u32) -> Option<usize> {
    match cmd_type {
        VN_CMD_CREATE_INSTANCE => Some(12),
        VN_CMD_DESTROY_INSTANCE
        | VN_CMD_ENUMERATE_PHYSICAL_DEVICES
        | VN_CMD_GET_PHYSICAL_DEVICE_PROPERTIES
        | VN_CMD_GET_PHYSICAL_DEVICE_MEMORY_PROPERTIES
        | VN_CMD_DESTROY_DEVICE
        | VN_CMD_DEVICE_WAIT_IDLE => Some(8),
        VN_CMD_CREATE_DEVICE
        | VN_CMD_FREE_MEMORY
        | VN_CMD_DESTROY_BUFFER
        | VN_CMD_DESTROY_IMAGE
        | VN_CMD_DESTROY_SEMAPHORE
        | VN_CMD_DESTROY_FENCE
        | VN_CMD_WAIT_FOR_FENCES
        | VN_CMD_DESTROY_SWAPCHAIN_KHR => Some(16),
        VN_CMD_CREATE_FENCE => Some(20),
        VN_CMD_CREATE_SEMAPHORE | VN_CMD_SIGNAL_SEMAPHORE => Some(24),
        VN_CMD_ALLOCATE_MEMORY | VN_CMD_CREATE_BUFFER => Some(28),
        VN_CMD_BIND_BUFFER_MEMORY
        | VN_CMD_CREATE_IMAGE
        | VN_CMD_BIND_IMAGE_MEMORY
        | VN_CMD_CREATE_SWAPCHAIN_KHR
        | VN_CMD_ACQUIRE_NEXT_IMAGE_KHR
        | VN_CMD_QUEUE_SUBMIT => Some(32),
        VN_CMD_QUEUE_PRESENT_KHR => Some(36),
        _ => None,
    }
}

#[inline]
const fn venus_reply_max_bytes(cmd_type: u32, flags: u32) -> usize {
    if (flags & VN_CMD_FLAG_GENERATE_REPLY) == 0 {
        return 0;
    }
    let words = match cmd_type {
        VN_CMD_GET_PHYSICAL_DEVICE_PROPERTIES => 5,
        VN_CMD_ENUMERATE_PHYSICAL_DEVICES | VN_CMD_GET_PHYSICAL_DEVICE_MEMORY_PROPERTIES => 3,
        VN_CMD_QUEUE_PRESENT_KHR => 2,
        VN_CMD_CREATE_SWAPCHAIN_KHR | VN_CMD_ACQUIRE_NEXT_IMAGE_KHR => 1,
        _ => 0,
    };
    12 + words * 4
}

fn validate_venus_stream(bytes: &[u8]) -> Result<(usize, usize), &'static str> {
    if !bytes.len().is_multiple_of(4) {
        return Err("venus command stream not 4-byte aligned");
    }
    let mut pos = 0usize;
    let mut count = 0usize;
    let mut reply_bytes = 0usize;
    while pos < bytes.len() {
        let hdr = bytes.get(pos..pos + 8).ok_or("truncated venus u32")?;
        let cmd_type = le_u32(hdr, 0);
        let flags = le_u32(hdr, 4);
        pos += 8;
        let payload = venus_payload_len(cmd_type).ok_or("unknown venus command opcode")?;
        let next = pos.checked_add(payload).ok_or("truncated venus u32")?;
        if next > bytes.len() {
            return Err("truncated venus u32");
        }
        pos = next;
        count += 1;
        reply_bytes += venus_reply_max_bytes(cmd_type, flags);
    }
    Ok((count, reply_bytes))
}

/// Returns the exact encoded wire length in bytes of one [`VenusCommand`] (including its 8-byte header).
pub const fn venus_command_encoded_len(cmd: VenusCommand) -> usize {
    match cmd {
        VenusCommand::DestroyInstance { .. }
        | VenusCommand::EnumeratePhysicalDevices { .. }
        | VenusCommand::GetPhysicalDeviceProperties { .. }
        | VenusCommand::GetPhysicalDeviceMemoryProperties { .. }
        | VenusCommand::DestroyDevice { .. }
        | VenusCommand::DeviceWaitIdle { .. } => 16,
        VenusCommand::CreateInstance { .. } => 20,
        VenusCommand::CreateDevice { .. }
        | VenusCommand::FreeMemory { .. }
        | VenusCommand::DestroyBuffer { .. }
        | VenusCommand::DestroyImage { .. }
        | VenusCommand::DestroySemaphore { .. }
        | VenusCommand::DestroyFence { .. }
        | VenusCommand::WaitForFences { .. }
        | VenusCommand::DestroySwapchainKhr { .. } => 24,
        VenusCommand::CreateFence { .. } => 28,
        VenusCommand::CreateSemaphore { .. } | VenusCommand::SignalSemaphore { .. } => 32,
        VenusCommand::AllocateMemory { .. } | VenusCommand::CreateBuffer { .. } => 36,
        VenusCommand::BindBufferMemory { .. }
        | VenusCommand::CreateImage { .. }
        | VenusCommand::BindImageMemory { .. }
        | VenusCommand::CreateSwapchainKhr { .. }
        | VenusCommand::AcquireNextImageKhr { .. }
        | VenusCommand::QueueSubmit { .. } => 40,
        VenusCommand::QueuePresentKhr { .. } => 44,
    }
}

/// Encodes one Venus command into the wire command stream using a single contiguous append.
pub fn encode_venus_command(out: &mut Vec<u8>, flags: u32, cmd: VenusCommand) {
    let mut buf = [0u8; 44];
    put_u32(&mut buf, 4, flags);
    let len = match cmd {
        VenusCommand::CreateInstance {
            instance_id,
            api_version,
        } => {
            put_u32(&mut buf, 0, VN_CMD_CREATE_INSTANCE);
            put_u64(&mut buf, 8, instance_id);
            put_u32(&mut buf, 16, api_version);
            20
        }
        VenusCommand::DestroyInstance { instance_id } => {
            put_u32(&mut buf, 0, VN_CMD_DESTROY_INSTANCE);
            put_u64(&mut buf, 8, instance_id);
            16
        }
        VenusCommand::EnumeratePhysicalDevices { instance_id } => {
            put_u32(&mut buf, 0, VN_CMD_ENUMERATE_PHYSICAL_DEVICES);
            put_u64(&mut buf, 8, instance_id);
            16
        }
        VenusCommand::GetPhysicalDeviceProperties { phys_dev_id } => {
            put_u32(&mut buf, 0, VN_CMD_GET_PHYSICAL_DEVICE_PROPERTIES);
            put_u64(&mut buf, 8, phys_dev_id);
            16
        }
        VenusCommand::GetPhysicalDeviceMemoryProperties { phys_dev_id } => {
            put_u32(&mut buf, 0, VN_CMD_GET_PHYSICAL_DEVICE_MEMORY_PROPERTIES);
            put_u64(&mut buf, 8, phys_dev_id);
            16
        }
        VenusCommand::CreateDevice {
            phys_dev_id,
            device_id,
        } => {
            put_u32(&mut buf, 0, VN_CMD_CREATE_DEVICE);
            put_u64(&mut buf, 8, phys_dev_id);
            put_u64(&mut buf, 16, device_id);
            24
        }
        VenusCommand::DestroyDevice { device_id } => {
            put_u32(&mut buf, 0, VN_CMD_DESTROY_DEVICE);
            put_u64(&mut buf, 8, device_id);
            16
        }
        VenusCommand::AllocateMemory {
            device_id,
            memory_id,
            size_bytes,
            memory_type_index,
        } => {
            put_u32(&mut buf, 0, VN_CMD_ALLOCATE_MEMORY);
            put_u64(&mut buf, 8, device_id);
            put_u64(&mut buf, 16, memory_id);
            put_u64(&mut buf, 24, size_bytes);
            put_u32(&mut buf, 32, memory_type_index);
            36
        }
        VenusCommand::FreeMemory {
            device_id,
            memory_id,
        } => {
            put_u32(&mut buf, 0, VN_CMD_FREE_MEMORY);
            put_u64(&mut buf, 8, device_id);
            put_u64(&mut buf, 16, memory_id);
            24
        }
        VenusCommand::CreateBuffer {
            device_id,
            buffer_id,
            size_bytes,
            usage,
        } => {
            put_u32(&mut buf, 0, VN_CMD_CREATE_BUFFER);
            put_u64(&mut buf, 8, device_id);
            put_u64(&mut buf, 16, buffer_id);
            put_u64(&mut buf, 24, size_bytes);
            put_u32(&mut buf, 32, usage);
            36
        }
        VenusCommand::DestroyBuffer {
            device_id,
            buffer_id,
        } => {
            put_u32(&mut buf, 0, VN_CMD_DESTROY_BUFFER);
            put_u64(&mut buf, 8, device_id);
            put_u64(&mut buf, 16, buffer_id);
            24
        }
        VenusCommand::BindBufferMemory {
            device_id,
            buffer_id,
            memory_id,
            offset,
        } => {
            put_u32(&mut buf, 0, VN_CMD_BIND_BUFFER_MEMORY);
            put_u64(&mut buf, 8, device_id);
            put_u64(&mut buf, 16, buffer_id);
            put_u64(&mut buf, 24, memory_id);
            put_u64(&mut buf, 32, offset);
            40
        }
        VenusCommand::CreateImage {
            device_id,
            image_id,
            width,
            height,
            format,
            usage,
        } => {
            put_u32(&mut buf, 0, VN_CMD_CREATE_IMAGE);
            put_u64(&mut buf, 8, device_id);
            put_u64(&mut buf, 16, image_id);
            put_u32(&mut buf, 24, width);
            put_u32(&mut buf, 28, height);
            put_u32(&mut buf, 32, format);
            put_u32(&mut buf, 36, usage);
            40
        }
        VenusCommand::DestroyImage {
            device_id,
            image_id,
        } => {
            put_u32(&mut buf, 0, VN_CMD_DESTROY_IMAGE);
            put_u64(&mut buf, 8, device_id);
            put_u64(&mut buf, 16, image_id);
            24
        }
        VenusCommand::BindImageMemory {
            device_id,
            image_id,
            memory_id,
            offset,
        } => {
            put_u32(&mut buf, 0, VN_CMD_BIND_IMAGE_MEMORY);
            put_u64(&mut buf, 8, device_id);
            put_u64(&mut buf, 16, image_id);
            put_u64(&mut buf, 24, memory_id);
            put_u64(&mut buf, 32, offset);
            40
        }
        VenusCommand::CreateSemaphore {
            device_id,
            semaphore_id,
            initial_value,
        } => {
            put_u32(&mut buf, 0, VN_CMD_CREATE_SEMAPHORE);
            put_u64(&mut buf, 8, device_id);
            put_u64(&mut buf, 16, semaphore_id);
            put_u64(&mut buf, 24, initial_value);
            32
        }
        VenusCommand::DestroySemaphore {
            device_id,
            semaphore_id,
        } => {
            put_u32(&mut buf, 0, VN_CMD_DESTROY_SEMAPHORE);
            put_u64(&mut buf, 8, device_id);
            put_u64(&mut buf, 16, semaphore_id);
            24
        }
        VenusCommand::SignalSemaphore {
            device_id,
            semaphore_id,
            value,
        } => {
            put_u32(&mut buf, 0, VN_CMD_SIGNAL_SEMAPHORE);
            put_u64(&mut buf, 8, device_id);
            put_u64(&mut buf, 16, semaphore_id);
            put_u64(&mut buf, 24, value);
            32
        }
        VenusCommand::CreateFence {
            device_id,
            fence_id,
            signaled,
        } => {
            put_u32(&mut buf, 0, VN_CMD_CREATE_FENCE);
            put_u64(&mut buf, 8, device_id);
            put_u64(&mut buf, 16, fence_id);
            put_u32(&mut buf, 24, u32::from(signaled));
            28
        }
        VenusCommand::DestroyFence {
            device_id,
            fence_id,
        } => {
            put_u32(&mut buf, 0, VN_CMD_DESTROY_FENCE);
            put_u64(&mut buf, 8, device_id);
            put_u64(&mut buf, 16, fence_id);
            24
        }
        VenusCommand::WaitForFences {
            device_id,
            fence_id,
        } => {
            put_u32(&mut buf, 0, VN_CMD_WAIT_FOR_FENCES);
            put_u64(&mut buf, 8, device_id);
            put_u64(&mut buf, 16, fence_id);
            24
        }
        VenusCommand::CreateSwapchainKhr {
            device_id,
            swapchain_id,
            width,
            height,
            format,
            image_count,
        } => {
            put_u32(&mut buf, 0, VN_CMD_CREATE_SWAPCHAIN_KHR);
            put_u64(&mut buf, 8, device_id);
            put_u64(&mut buf, 16, swapchain_id);
            put_u32(&mut buf, 24, width);
            put_u32(&mut buf, 28, height);
            put_u32(&mut buf, 32, format);
            put_u32(&mut buf, 36, image_count);
            40
        }
        VenusCommand::DestroySwapchainKhr {
            device_id,
            swapchain_id,
        } => {
            put_u32(&mut buf, 0, VN_CMD_DESTROY_SWAPCHAIN_KHR);
            put_u64(&mut buf, 8, device_id);
            put_u64(&mut buf, 16, swapchain_id);
            24
        }
        VenusCommand::AcquireNextImageKhr {
            device_id,
            swapchain_id,
            signal_semaphore_id,
            signal_fence_id,
        } => {
            put_u32(&mut buf, 0, VN_CMD_ACQUIRE_NEXT_IMAGE_KHR);
            put_u64(&mut buf, 8, device_id);
            put_u64(&mut buf, 16, swapchain_id);
            put_u64(&mut buf, 24, signal_semaphore_id);
            put_u64(&mut buf, 32, signal_fence_id);
            40
        }
        VenusCommand::QueuePresentKhr {
            queue_id,
            swapchain_id,
            image_index,
            wait_semaphore_id,
            wait_value,
        } => {
            put_u32(&mut buf, 0, VN_CMD_QUEUE_PRESENT_KHR);
            put_u64(&mut buf, 8, queue_id);
            put_u64(&mut buf, 16, swapchain_id);
            put_u32(&mut buf, 24, image_index);
            put_u64(&mut buf, 28, wait_semaphore_id);
            put_u64(&mut buf, 36, wait_value);
            44
        }
        VenusCommand::QueueSubmit {
            queue_id,
            fence_id,
            signal_semaphore_id,
            signal_value,
        } => {
            put_u32(&mut buf, 0, VN_CMD_QUEUE_SUBMIT);
            put_u64(&mut buf, 8, queue_id);
            put_u64(&mut buf, 16, fence_id);
            put_u64(&mut buf, 24, signal_semaphore_id);
            put_u64(&mut buf, 32, signal_value);
            40
        }
        VenusCommand::DeviceWaitIdle { device_id } => {
            put_u32(&mut buf, 0, VN_CMD_DEVICE_WAIT_IDLE);
            put_u64(&mut buf, 8, device_id);
            16
        }
    };
    out.extend_from_slice(&buf[..len]);
}

/// Zero-allocation streaming decoder for a VirtIO-GPU Venus binary command stream.
/// Invokes `f` once per decoded [`VenusEnvelope`] and returns the total command count.
pub fn decode_venus_stream_with<F>(bytes: &[u8], mut f: F) -> Result<usize, &'static str>
where
    F: FnMut(VenusEnvelope) -> Result<(), &'static str>,
{
    if !bytes.len().is_multiple_of(4) {
        return Err("venus command stream not 4-byte aligned");
    }
    let mut pos = 0usize;
    let mut count = 0usize;
    while pos < bytes.len() {
        let hdr = bytes.get(pos..pos + 8).ok_or("truncated venus u32")?;
        let cmd_type = le_u32(hdr, 0);
        let flags = le_u32(hdr, 4);
        pos += 8;
        let cmd = match cmd_type {
            VN_CMD_CREATE_INSTANCE => {
                let p = bytes.get(pos..pos + 12).ok_or("truncated venus u32")?;
                pos += 12;
                VenusCommand::CreateInstance {
                    instance_id: le_u64(p, 0),
                    api_version: le_u32(p, 8),
                }
            }
            VN_CMD_DESTROY_INSTANCE => {
                let p = bytes.get(pos..pos + 8).ok_or("truncated venus u32")?;
                pos += 8;
                VenusCommand::DestroyInstance {
                    instance_id: le_u64(p, 0),
                }
            }
            VN_CMD_ENUMERATE_PHYSICAL_DEVICES => {
                let p = bytes.get(pos..pos + 8).ok_or("truncated venus u32")?;
                pos += 8;
                VenusCommand::EnumeratePhysicalDevices {
                    instance_id: le_u64(p, 0),
                }
            }
            VN_CMD_GET_PHYSICAL_DEVICE_PROPERTIES => {
                let p = bytes.get(pos..pos + 8).ok_or("truncated venus u32")?;
                pos += 8;
                VenusCommand::GetPhysicalDeviceProperties {
                    phys_dev_id: le_u64(p, 0),
                }
            }
            VN_CMD_GET_PHYSICAL_DEVICE_MEMORY_PROPERTIES => {
                let p = bytes.get(pos..pos + 8).ok_or("truncated venus u32")?;
                pos += 8;
                VenusCommand::GetPhysicalDeviceMemoryProperties {
                    phys_dev_id: le_u64(p, 0),
                }
            }
            VN_CMD_CREATE_DEVICE => {
                let p = bytes.get(pos..pos + 16).ok_or("truncated venus u32")?;
                pos += 16;
                VenusCommand::CreateDevice {
                    phys_dev_id: le_u64(p, 0),
                    device_id: le_u64(p, 8),
                }
            }
            VN_CMD_DESTROY_DEVICE => {
                let p = bytes.get(pos..pos + 8).ok_or("truncated venus u32")?;
                pos += 8;
                VenusCommand::DestroyDevice {
                    device_id: le_u64(p, 0),
                }
            }
            VN_CMD_ALLOCATE_MEMORY => {
                let p = bytes.get(pos..pos + 28).ok_or("truncated venus u32")?;
                pos += 28;
                VenusCommand::AllocateMemory {
                    device_id: le_u64(p, 0),
                    memory_id: le_u64(p, 8),
                    size_bytes: le_u64(p, 16),
                    memory_type_index: le_u32(p, 24),
                }
            }
            VN_CMD_FREE_MEMORY => {
                let p = bytes.get(pos..pos + 16).ok_or("truncated venus u32")?;
                pos += 16;
                VenusCommand::FreeMemory {
                    device_id: le_u64(p, 0),
                    memory_id: le_u64(p, 8),
                }
            }
            VN_CMD_CREATE_BUFFER => {
                let p = bytes.get(pos..pos + 28).ok_or("truncated venus u32")?;
                pos += 28;
                VenusCommand::CreateBuffer {
                    device_id: le_u64(p, 0),
                    buffer_id: le_u64(p, 8),
                    size_bytes: le_u64(p, 16),
                    usage: le_u32(p, 24),
                }
            }
            VN_CMD_DESTROY_BUFFER => {
                let p = bytes.get(pos..pos + 16).ok_or("truncated venus u32")?;
                pos += 16;
                VenusCommand::DestroyBuffer {
                    device_id: le_u64(p, 0),
                    buffer_id: le_u64(p, 8),
                }
            }
            VN_CMD_BIND_BUFFER_MEMORY => {
                let p = bytes.get(pos..pos + 32).ok_or("truncated venus u32")?;
                pos += 32;
                VenusCommand::BindBufferMemory {
                    device_id: le_u64(p, 0),
                    buffer_id: le_u64(p, 8),
                    memory_id: le_u64(p, 16),
                    offset: le_u64(p, 24),
                }
            }
            VN_CMD_CREATE_IMAGE => {
                let p = bytes.get(pos..pos + 32).ok_or("truncated venus u32")?;
                pos += 32;
                VenusCommand::CreateImage {
                    device_id: le_u64(p, 0),
                    image_id: le_u64(p, 8),
                    width: le_u32(p, 16),
                    height: le_u32(p, 20),
                    format: le_u32(p, 24),
                    usage: le_u32(p, 28),
                }
            }
            VN_CMD_DESTROY_IMAGE => {
                let p = bytes.get(pos..pos + 16).ok_or("truncated venus u32")?;
                pos += 16;
                VenusCommand::DestroyImage {
                    device_id: le_u64(p, 0),
                    image_id: le_u64(p, 8),
                }
            }
            VN_CMD_BIND_IMAGE_MEMORY => {
                let p = bytes.get(pos..pos + 32).ok_or("truncated venus u32")?;
                pos += 32;
                VenusCommand::BindImageMemory {
                    device_id: le_u64(p, 0),
                    image_id: le_u64(p, 8),
                    memory_id: le_u64(p, 16),
                    offset: le_u64(p, 24),
                }
            }
            VN_CMD_CREATE_SEMAPHORE => {
                let p = bytes.get(pos..pos + 24).ok_or("truncated venus u32")?;
                pos += 24;
                VenusCommand::CreateSemaphore {
                    device_id: le_u64(p, 0),
                    semaphore_id: le_u64(p, 8),
                    initial_value: le_u64(p, 16),
                }
            }
            VN_CMD_DESTROY_SEMAPHORE => {
                let p = bytes.get(pos..pos + 16).ok_or("truncated venus u32")?;
                pos += 16;
                VenusCommand::DestroySemaphore {
                    device_id: le_u64(p, 0),
                    semaphore_id: le_u64(p, 8),
                }
            }
            VN_CMD_SIGNAL_SEMAPHORE => {
                let p = bytes.get(pos..pos + 24).ok_or("truncated venus u32")?;
                pos += 24;
                VenusCommand::SignalSemaphore {
                    device_id: le_u64(p, 0),
                    semaphore_id: le_u64(p, 8),
                    value: le_u64(p, 16),
                }
            }
            VN_CMD_CREATE_FENCE => {
                let p = bytes.get(pos..pos + 20).ok_or("truncated venus u32")?;
                pos += 20;
                VenusCommand::CreateFence {
                    device_id: le_u64(p, 0),
                    fence_id: le_u64(p, 8),
                    signaled: le_u32(p, 16) != 0,
                }
            }
            VN_CMD_DESTROY_FENCE => {
                let p = bytes.get(pos..pos + 16).ok_or("truncated venus u32")?;
                pos += 16;
                VenusCommand::DestroyFence {
                    device_id: le_u64(p, 0),
                    fence_id: le_u64(p, 8),
                }
            }
            VN_CMD_WAIT_FOR_FENCES => {
                let p = bytes.get(pos..pos + 16).ok_or("truncated venus u32")?;
                pos += 16;
                VenusCommand::WaitForFences {
                    device_id: le_u64(p, 0),
                    fence_id: le_u64(p, 8),
                }
            }
            VN_CMD_CREATE_SWAPCHAIN_KHR => {
                let p = bytes.get(pos..pos + 32).ok_or("truncated venus u32")?;
                pos += 32;
                VenusCommand::CreateSwapchainKhr {
                    device_id: le_u64(p, 0),
                    swapchain_id: le_u64(p, 8),
                    width: le_u32(p, 16),
                    height: le_u32(p, 20),
                    format: le_u32(p, 24),
                    image_count: le_u32(p, 28),
                }
            }
            VN_CMD_DESTROY_SWAPCHAIN_KHR => {
                let p = bytes.get(pos..pos + 16).ok_or("truncated venus u32")?;
                pos += 16;
                VenusCommand::DestroySwapchainKhr {
                    device_id: le_u64(p, 0),
                    swapchain_id: le_u64(p, 8),
                }
            }
            VN_CMD_ACQUIRE_NEXT_IMAGE_KHR => {
                let p = bytes.get(pos..pos + 32).ok_or("truncated venus u32")?;
                pos += 32;
                VenusCommand::AcquireNextImageKhr {
                    device_id: le_u64(p, 0),
                    swapchain_id: le_u64(p, 8),
                    signal_semaphore_id: le_u64(p, 16),
                    signal_fence_id: le_u64(p, 24),
                }
            }
            VN_CMD_QUEUE_PRESENT_KHR => {
                let p = bytes.get(pos..pos + 36).ok_or("truncated venus u32")?;
                pos += 36;
                VenusCommand::QueuePresentKhr {
                    queue_id: le_u64(p, 0),
                    swapchain_id: le_u64(p, 8),
                    image_index: le_u32(p, 16),
                    wait_semaphore_id: le_u64(p, 20),
                    wait_value: le_u64(p, 28),
                }
            }
            VN_CMD_QUEUE_SUBMIT => {
                let p = bytes.get(pos..pos + 32).ok_or("truncated venus u32")?;
                pos += 32;
                VenusCommand::QueueSubmit {
                    queue_id: le_u64(p, 0),
                    fence_id: le_u64(p, 8),
                    signal_semaphore_id: le_u64(p, 16),
                    signal_value: le_u64(p, 24),
                }
            }
            VN_CMD_DEVICE_WAIT_IDLE => {
                let p = bytes.get(pos..pos + 8).ok_or("truncated venus u32")?;
                pos += 8;
                VenusCommand::DeviceWaitIdle {
                    device_id: le_u64(p, 0),
                }
            }
            _ => return Err("unknown venus command opcode"),
        };
        f(VenusEnvelope {
            cmd_type,
            flags,
            cmd,
        })?;
        count += 1;
    }
    Ok(count)
}

/// Clears `out` and decodes a VirtIO-GPU Venus binary command stream into it, reusing its capacity.
pub fn decode_venus_stream_into(
    bytes: &[u8],
    out: &mut Vec<VenusEnvelope>,
) -> Result<usize, &'static str> {
    out.clear();
    let reserve_target = if out.capacity() == 0 {
        bytes.len() / 28
    } else {
        bytes.len() / 44
    };
    if out.capacity() < reserve_target {
        out.reserve(reserve_target);
    }
    match decode_venus_stream_with(bytes, |env| {
        out.push(env);
        Ok(())
    }) {
        Ok(n) => Ok(n),
        Err(e) => {
            out.clear();
            Err(e)
        }
    }
}

/// Decodes a batch of VirtIO-GPU Venus commands from a binary wire command stream.
pub fn decode_venus_stream(bytes: &[u8]) -> Result<Vec<VenusEnvelope>, &'static str> {
    let mut out = Vec::with_capacity(bytes.len() / 24);
    decode_venus_stream_into(bytes, &mut out)?;
    Ok(out)
}

/// Encodes one Venus reply packet (`cmd_type`, `VkResult`, optional `u32` payload words).
pub fn encode_venus_reply(out: &mut Vec<u8>, cmd_type: u32, result: VkResult, words: &[u32]) {
    let total = 12 + words.len() * 4;
    if words.len() <= 8 {
        let mut buf = [0u8; 44];
        put_u32(&mut buf, 0, cmd_type);
        put_u32(&mut buf, 4, result.as_i32() as u32);
        put_u32(&mut buf, 8, words.len() as u32);
        for (i, &w) in words.iter().enumerate() {
            put_u32(&mut buf, 12 + i * 4, w);
        }
        out.extend_from_slice(&buf[..total]);
        return;
    }
    out.reserve(total);
    let mut hdr = [0u8; 12];
    put_u32(&mut hdr, 0, cmd_type);
    put_u32(&mut hdr, 4, result.as_i32() as u32);
    put_u32(&mut hdr, 8, words.len() as u32);
    out.extend_from_slice(&hdr);
    let mut chunk_buf = [0u8; 64];
    for chunk in words.chunks(16) {
        for (i, &w) in chunk.iter().enumerate() {
            put_u32(&mut chunk_buf, i * 4, w);
        }
        out.extend_from_slice(&chunk_buf[..chunk.len() * 4]);
    }
}

/// Zero-copy view of one decoded Venus reply packet in a wire reply stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VenusReplyRef<'a> {
    pub cmd_type: u32,
    pub result: i32,
    payload_le: &'a [u8],
}

impl<'a> VenusReplyRef<'a> {
    /// Returns the number of 32-bit payload words in this reply.
    #[inline]
    pub const fn word_count(&self) -> usize {
        self.payload_le.len() / 4
    }

    /// Reads payload word `index` in little-endian order.
    #[inline]
    pub fn word(&self, index: usize) -> Option<u32> {
        let off = index.checked_mul(4)?;
        let chunk = self.payload_le.get(off..off + 4)?;
        Some(le_u32(chunk, 0))
    }

    /// Iterates over all payload words in little-endian order with zero heap allocations.
    #[inline]
    pub fn words(&self) -> impl ExactSizeIterator<Item = u32> + 'a {
        self.payload_le
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
    }
}

/// Zero-allocation streaming decoder for a Venus wire reply stream.
/// Invokes `f` once per reply packet and returns the total reply count.
pub fn decode_venus_replies_with<'a, F>(bytes: &'a [u8], mut f: F) -> Result<usize, &'static str>
where
    F: FnMut(VenusReplyRef<'a>) -> Result<(), &'static str>,
{
    if !bytes.len().is_multiple_of(4) {
        return Err("venus reply stream not 4-byte aligned");
    }
    let mut pos = 0usize;
    let mut count = 0usize;
    while pos < bytes.len() {
        let hdr = bytes.get(pos..pos + 12).ok_or("truncated venus u32")?;
        let cmd_type = le_u32(hdr, 0);
        let result = le_u32(hdr, 4) as i32;
        let word_count = le_u32(hdr, 8) as usize;
        if word_count > 1024 {
            return Err("venus reply payload too large");
        }
        pos += 12;
        let byte_len = word_count * 4;
        let payload_le = bytes
            .get(pos..pos + byte_len)
            .ok_or("truncated venus u32")?;
        pos += byte_len;
        f(VenusReplyRef {
            cmd_type,
            result,
            payload_le,
        })?;
        count += 1;
    }
    Ok(count)
}

/// Zero-allocation streaming decoder for a Venus wire reply stream, storing [`VenusReplyRef`]
/// views directly inside `out` with zero heap allocations once `out` has sufficient capacity.
pub fn decode_venus_replies_ref_into<'a>(
    bytes: &'a [u8],
    out: &mut Vec<VenusReplyRef<'a>>,
) -> Result<usize, &'static str> {
    out.clear();
    let count = decode_venus_replies_with(bytes, |rep| {
        out.push(rep);
        Ok(())
    });
    if count.is_err() {
        out.clear();
    }
    count
}

/// One decoded Venus reply packet `(cmd_type, VkResult, payload_words)`.
pub type DecodedVenusReply = (u32, i32, Vec<u32>);

/// Decodes all Venus reply packets into caller-owned `out`, reusing both `out` and each existing
/// reply's payload `Vec<u32>` capacity (`0` steady-state heap allocations).
pub fn decode_venus_replies_into(
    bytes: &[u8],
    out: &mut Vec<DecodedVenusReply>,
) -> Result<usize, &'static str> {
    let mut count = 0usize;
    let res = decode_venus_replies_with(bytes, |rep| {
        if let Some(slot) = out.get_mut(count) {
            slot.0 = rep.cmd_type;
            slot.1 = rep.result;
            slot.2.clear();
            slot.2.extend(rep.words());
        } else {
            let mut words = Vec::with_capacity(rep.word_count());
            words.extend(rep.words());
            out.push((rep.cmd_type, rep.result, words));
        }
        count += 1;
        Ok(())
    });
    match res {
        Ok(n) => {
            out.truncate(count);
            Ok(n)
        }
        Err(e) => {
            out.clear();
            Err(e)
        }
    }
}

/// Decodes all Venus reply packets produced by a native decoder pass.
pub fn decode_venus_replies(bytes: &[u8]) -> Result<Vec<DecodedVenusReply>, &'static str> {
    let mut out = Vec::with_capacity(bytes.len() / 16);
    decode_venus_replies_into(bytes, &mut out)?;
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
        let mut free = Vec::with_capacity(usize::from(capacity > 0));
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
        let align = align
            .max(MIN_VRAM_ALLOC_ALIGN)
            .checked_next_power_of_two()?;
        let gran = MIN_VRAM_ALLOC_ALIGN;
        let size = size_bytes.checked_add(gran - 1)? & !(gran - 1);
        let mask = align - 1;
        for idx in 0..self.free.len() {
            let (f_start, f_len) = self.free[idx];
            let aligned = f_start.checked_add(mask)? & !mask;
            let pad = aligned - f_start;
            let needed = pad.checked_add(size)?;
            if needed <= f_len {
                let tail_len = f_len - needed;
                match (pad > 0, tail_len > 0) {
                    (false, false) => {
                        self.free.remove(idx);
                    }
                    (false, true) => {
                        self.free[idx] = (aligned + size, tail_len);
                    }
                    (true, false) => {
                        self.free[idx] = (f_start, pad);
                    }
                    (true, true) => {
                        self.free[idx] = (f_start, pad);
                        self.free.insert(idx + 1, (aligned + size, tail_len));
                    }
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
        let pos = self
            .free
            .partition_point(|&(start, _)| start < block.offset);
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
    blocks: FlatHandleMap<VkDeviceMemory, VramBlock>,
}

impl VramSlab {
    pub fn new(base_gpu_va: u64, capacity: u64) -> Self {
        Self {
            base_gpu_va,
            allocator: VramSubAllocator::new(capacity),
            blocks: FlatHandleMap::new(),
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
    slots: FlatHandleMap<u64, SwapchainSurfaceTarget>,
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

struct ClipRegionBuf {
    stack: [(i64, i64, i64, i64); 32],
    stack_len: usize,
    heap: Vec<(i64, i64, i64, i64)>,
    on_heap: bool,
}

impl ClipRegionBuf {
    const fn empty() -> Self {
        Self {
            stack: [(0, 0, 0, 0); 32],
            stack_len: 0,
            heap: Vec::new(),
            on_heap: false,
        }
    }

    #[inline]
    fn as_slice(&self) -> &[(i64, i64, i64, i64)] {
        if self.on_heap {
            self.heap.as_slice()
        } else {
            &self.stack[..self.stack_len]
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        if self.on_heap {
            self.heap.is_empty()
        } else {
            self.stack_len == 0
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.stack_len = 0;
        self.heap.clear();
        self.on_heap = false;
    }

    #[inline]
    fn push(&mut self, rect: (i64, i64, i64, i64)) {
        if self.on_heap {
            self.heap.push(rect);
        } else if self.stack_len < self.stack.len() {
            self.stack[self.stack_len] = rect;
            self.stack_len += 1;
        } else {
            self.heap.reserve(64);
            self.heap.extend_from_slice(&self.stack);
            self.heap.push(rect);
            self.on_heap = true;
        }
    }
}

fn visit_clipped_present_rects(
    img_w: u32,
    img_h: u32,
    target: &SwapchainSurfaceTarget,
    mut emit: impl FnMut(ClippedPresentRect),
) {
    let Some(base) = compute_clipped_present_rect(img_w, img_h, target) else {
        return;
    };
    if target.occluders.is_empty() {
        emit(base);
        return;
    }
    let dst_origin_x = i64::from(target.dst_x);
    let dst_origin_y = i64::from(target.dst_y);
    let mut regions = ClipRegionBuf::empty();
    regions.push((
        i64::from(base.dst_x),
        i64::from(base.dst_y),
        i64::from(base.dst_x) + i64::from(base.width),
        i64::from(base.dst_y) + i64::from(base.height),
    ));
    let mut next_regions = ClipRegionBuf::empty();

    for occ in &target.occluders {
        if occ.width == 0 || occ.height == 0 || regions.is_empty() {
            continue;
        }
        let ox0 = i64::from(occ.x);
        let oy0 = i64::from(occ.y);
        let ox1 = ox0 + i64::from(occ.width);
        let oy1 = oy0 + i64::from(occ.height);
        next_regions.clear();
        for &(rx0, ry0, rx1, ry1) in regions.as_slice() {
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

    for &(rx0, ry0, rx1, ry1) in regions.as_slice() {
        emit(ClippedPresentRect {
            src_x: (rx0 - dst_origin_x) as u32,
            src_y: (ry0 - dst_origin_y) as u32,
            dst_x: rx0 as u32,
            dst_y: ry0 as u32,
            width: (rx1 - rx0) as u32,
            height: (ry1 - ry0) as u32,
        });
    }
}

/// Computes the exact set of disjoint visible sub-rectangles for `(img_w, img_h)` into `out`
/// with zero heap allocations for normal occluder band counts (`<= 32`) once `out` has capacity.
pub fn compute_clipped_present_rects_into(
    img_w: u32,
    img_h: u32,
    target: &SwapchainSurfaceTarget,
    out: &mut Vec<ClippedPresentRect>,
) {
    out.clear();
    visit_clipped_present_rects(img_w, img_h, target, |rect| out.push(rect));
}

/// Computes the exact set of disjoint visible sub-rectangles for `(img_w, img_h)` after clipping
/// against `target`'s window origin, clip box, display bounds, and subtracting every opaque
/// foreground rectangle in `target.occluders`.
pub fn compute_clipped_present_rects(
    img_w: u32,
    img_h: u32,
    target: &SwapchainSurfaceTarget,
) -> Vec<ClippedPresentRect> {
    let mut out = Vec::new();
    compute_clipped_present_rects_into(img_w, img_h, target, &mut out);
    out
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

fn fill_present_subrects_into(
    src_va: u64,
    desc: ImageDesc,
    target: &SwapchainSurfaceTarget,
    out: &mut Vec<PresentSubrectCall>,
) -> Result<(), VkResult> {
    out.clear();
    let direct_dma = target.supports_direct_dma();
    let mut unsupported = false;
    visit_clipped_present_rects(desc.width, desc.height, target, |r| {
        if !direct_dma {
            unsupported = true;
            return;
        }
        out.push(PresentSubrectCall {
            src_va,
            src_stride_bytes: desc.pitch_bytes,
            src_x: r.src_x,
            src_y: r.src_y,
            dst_x: r.dst_x,
            dst_y: r.dst_y,
            width: r.width,
            height: r.height,
        });
    });
    if unsupported {
        out.clear();
        return Err(VkResult::ErrorFormatNotSupported);
    }
    Ok(())
}

fn fill_composite_rects_into(
    src_va: u64,
    src_pitch_px: u32,
    desc: ImageDesc,
    target: &SwapchainSurfaceTarget,
    out: &mut Vec<CompositeRectCall>,
) {
    out.clear();
    visit_clipped_present_rects(desc.width, desc.height, target, |r| {
        out.push(CompositeRectCall {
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
        });
    });
}

/// Reusable-buffer variant of [`plan_present_subrects`], clearing `out` first with zero heap
/// allocations when `out` has capacity and occluder count produces `<= 32` visible bands.
pub fn plan_present_subrects_into(
    src_va: u64,
    desc: ImageDesc,
    target: &SwapchainSurfaceTarget,
    out: &mut Vec<PresentSubrectCall>,
) -> Result<(), VkResult> {
    let _ = validate_32bpp_present_image(desc)?;
    fill_present_subrects_into(src_va, desc, target, out)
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
    let mut out = Vec::new();
    plan_present_subrects_into(src_va, desc, target, &mut out)?;
    Ok(out)
}

/// Reusable-buffer variant of [`plan_composite_rects`].
pub fn plan_composite_rects_into(
    src_va: u64,
    desc: ImageDesc,
    target: &SwapchainSurfaceTarget,
    out: &mut Vec<CompositeRectCall>,
) -> Result<(), VkResult> {
    let src_pitch_px = validate_32bpp_present_image(desc)?;
    fill_composite_rects_into(src_va, src_pitch_px, desc, target, out);
    Ok(())
}

/// Builds the exact `nvgpu_ui::composite_vram_rect` call sequence (row stride in **pixels**)
/// for all visible, unoccluded sub-rectangles of `desc` on `target`.
pub fn plan_composite_rects(
    src_va: u64,
    desc: ImageDesc,
    target: &SwapchainSurfaceTarget,
) -> Result<Vec<CompositeRectCall>, VkResult> {
    let mut out = Vec::new();
    plan_composite_rects_into(src_va, desc, target, &mut out)?;
    Ok(out)
}

/// Selects the exact GPU present path (`NoOp`, `DirectDma`, or `Composite`) into `plan_out`,
/// reusing any already-allocated call vector capacity when matching the same plan variant.
pub fn plan_surface_present_into(
    src_va: u64,
    desc: ImageDesc,
    target: &SwapchainSurfaceTarget,
    plan_out: &mut SurfacePresentPlan,
) -> Result<(), VkResult> {
    let src_pitch_px = validate_32bpp_present_image(desc)?;
    if target.supports_direct_dma() {
        let mut calls = match core::mem::replace(plan_out, SurfacePresentPlan::NoOp) {
            SurfacePresentPlan::DirectDma(v) => v,
            _ => Vec::new(),
        };
        fill_present_subrects_into(src_va, desc, target, &mut calls)?;
        if !calls.is_empty() {
            *plan_out = SurfacePresentPlan::DirectDma(calls);
        }
        Ok(())
    } else {
        let mut calls = match core::mem::replace(plan_out, SurfacePresentPlan::NoOp) {
            SurfacePresentPlan::Composite(v) => v,
            _ => Vec::new(),
        };
        fill_composite_rects_into(src_va, src_pitch_px, desc, target, &mut calls);
        if !calls.is_empty() {
            *plan_out = SurfacePresentPlan::Composite(calls);
        }
        Ok(())
    }
}

/// Selects the exact GPU present path (`NoOp`, `DirectDma`, or `Composite`) for `desc` on `target`.
pub fn plan_surface_present(
    src_va: u64,
    desc: ImageDesc,
    target: &SwapchainSurfaceTarget,
) -> Result<SurfacePresentPlan, VkResult> {
    let mut plan = SurfacePresentPlan::NoOp;
    plan_surface_present_into(src_va, desc, target, &mut plan)?;
    Ok(plan)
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
    pub memories: FlatHandleMap<u64, VkDeviceMemory>,
    pub buffers: FlatHandleMap<u64, VkBuffer>,
    pub images: FlatHandleMap<u64, VkImage>,
    pub semaphores: FlatHandleMap<u64, VkSemaphore>,
    pub fences: FlatHandleMap<u64, VkFence>,
    pub swapchains: FlatHandleMap<u64, VenusSwapchainBinding>,
    pub surface_slots: SurfaceSlotTable,
    pub swapchain_bindings: FlatHandleMap<u64, SurfaceBinding>,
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

/// Executes a Venus wire stream against a persistent [`VenusSession`] and [`VulkanDeviceState`],
/// appending replies into `replies_out` (cleared first, reusing its capacity) with zero
/// intermediate envelope or reply-word heap allocations.
///
/// Validates the entire wire stream atomically before mutating `state`, `session`, or `backend`.
pub fn execute_venus_session_into<B: VenusBackend>(
    props: &PhysicalDeviceProperties,
    state: &mut VulkanDeviceState,
    session: &mut VenusSession,
    stream: &[u8],
    backend: &mut B,
    replies_out: &mut Vec<u8>,
) -> Result<usize, &'static str> {
    let (cmd_count, max_reply_bytes) = validate_venus_stream(stream)?;
    replies_out.clear();
    if replies_out.capacity() < max_reply_bytes {
        replies_out.reserve(max_reply_bytes);
    }

    decode_venus_stream_with(stream, |env| {
        let reply_needed = (env.flags & VN_CMD_FLAG_GENERATE_REPLY) != 0;
        let mut word_buf = [0u32; 8];
        let mut word_len = 0usize;
        let res = match env.cmd {
            VenusCommand::CreateInstance { .. }
            | VenusCommand::DestroyInstance { .. }
            | VenusCommand::CreateDevice { .. }
            | VenusCommand::DestroyDevice { .. }
            | VenusCommand::DeviceWaitIdle { .. } => VkResult::Success,
            VenusCommand::EnumeratePhysicalDevices { .. } => {
                word_buf[0] = 1;
                word_buf[1] = 1;
                word_buf[2] = 0;
                word_len = 3;
                VkResult::Success
            }
            VenusCommand::GetPhysicalDeviceProperties { .. } => {
                word_buf[0] = props.api_version;
                word_buf[1] = props.vendor_id;
                word_buf[2] = props.device_id;
                word_buf[3] = props.sm_version;
                word_buf[4] = props.max_image_dimension_2d;
                word_len = 5;
                VkResult::Success
            }
            VenusCommand::GetPhysicalDeviceMemoryProperties { .. } => {
                word_buf[0] = props.memory_heaps.len() as u32;
                word_buf[1] = (props.memory_heaps[0].size_bytes >> 20) as u32;
                word_buf[2] = (props.memory_heaps[1].size_bytes >> 20) as u32;
                word_len = 3;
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
                } else if session.memories.contains_key(&memory_id) {
                    VkResult::ErrorInitializationFailed
                } else {
                    match backend.alloc_vram(state, size_bytes, MIN_VRAM_ALLOC_ALIGN) {
                        Ok(h) => {
                            session.memories.insert(memory_id, h);
                            VkResult::Success
                        }
                        Err(e) => e,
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
            } => {
                if session.buffers.contains_key(&buffer_id) {
                    VkResult::ErrorInitializationFailed
                } else {
                    match state.create_buffer(size_bytes, usage) {
                        Ok(h) => {
                            session.buffers.insert(buffer_id, h);
                            VkResult::Success
                        }
                        Err(e) => e,
                    }
                }
            }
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
            } => {
                if session.images.contains_key(&image_id) {
                    VkResult::ErrorInitializationFailed
                } else {
                    match VkFormat::from_raw(format) {
                        Some(fmt) => match state.create_image(width, height, fmt, usage) {
                            Ok(h) => {
                                session.images.insert(image_id, h);
                                VkResult::Success
                            }
                            Err(e) => e,
                        },
                        None => VkResult::ErrorFormatNotSupported,
                    }
                }
            }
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
            } => {
                if session.semaphores.contains_key(&semaphore_id) {
                    VkResult::ErrorInitializationFailed
                } else {
                    let h = state.create_semaphore(initial_value);
                    session.semaphores.insert(semaphore_id, h);
                    VkResult::Success
                }
            }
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
            } => {
                if session.fences.contains_key(&fence_id) {
                    VkResult::ErrorInitializationFailed
                } else {
                    let h = state.create_fence(signaled);
                    session.fences.insert(fence_id, h);
                    VkResult::Success
                }
            }
            VenusCommand::DestroyFence { fence_id, .. } => {
                if let Some(h) = session.fences.remove(&fence_id) {
                    let _ = state.destroy_fence(h);
                }
                VkResult::Success
            }
            VenusCommand::WaitForFences { fence_id, .. } => {
                match session
                    .fences
                    .get(&fence_id)
                    .and_then(|f| state.fences.get(f))
                {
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
                                let binding =
                                    session.swapchain_bindings.get(&swapchain_id).copied();
                                session.swapchains.insert(
                                    swapchain_id,
                                    VenusSwapchainBinding {
                                        swapchain: sc,
                                        backing,
                                        binding,
                                    },
                                );
                                word_buf[0] = count as u32;
                                word_len = 1;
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
                                word_buf[0] = idx;
                                word_len = 1;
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
                                    Some(live) => Ok(Some(live)),
                                    None => Err(VkResult::ErrorSurfaceLostKhr),
                                },
                                None => Ok(None),
                            };
                            match resolved_target {
                                Err(e) => e,
                                Ok(target_ref) => {
                                    let img = state
                                        .swapchains
                                        .get(&sc)
                                        .and_then(|d| d.images.get(image_index as usize).copied())
                                        .ok_or(VkResult::ErrorInitializationFailed);
                                    match img {
                                        Err(e) => e,
                                        Ok(img) => match state.image_gpu_va(img) {
                                            Some((src_va, desc)) => {
                                                let plan = match target_ref {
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
                                                        let target = target_ref.cloned();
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
                                                                word_buf[0] = seq as u32;
                                                                word_buf[1] = (seq >> 32) as u32;
                                                                word_len = 2;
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
            encode_venus_reply(replies_out, env.cmd_type, res, &word_buf[..word_len]);
        }
        state.total_venus_cmds += 1;
        Ok(())
    })?;
    Ok(cmd_count)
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
    let mut replies = Vec::new();
    let count = execute_venus_session_into(props, state, session, stream, backend, &mut replies)?;
    Ok((count, replies))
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
