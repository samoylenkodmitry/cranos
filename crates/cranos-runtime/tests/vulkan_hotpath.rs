use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use std::alloc::System;
use std::collections::BTreeMap;
use std::time::Instant;

use cranos_runtime::vulkan::{
    FlatHandleMap, HandleTable, PhysicalDeviceProperties, SurfaceSlotTable, SwapchainSurfaceTarget,
    VK_API_VERSION_1_2, VK_BUFFER_USAGE_TRANSFER_DST, VK_BUFFER_USAGE_TRANSFER_SRC,
    VK_BUFFER_USAGE_VERTEX_BUFFER, VK_IMAGE_USAGE_COLOR_ATTACHMENT, VK_IMAGE_USAGE_TRANSFER_SRC,
    VN_CMD_ACQUIRE_NEXT_IMAGE_KHR, VN_CMD_ALLOCATE_MEMORY, VN_CMD_BIND_BUFFER_MEMORY,
    VN_CMD_BIND_IMAGE_MEMORY, VN_CMD_CREATE_BUFFER, VN_CMD_CREATE_DEVICE, VN_CMD_CREATE_FENCE,
    VN_CMD_CREATE_IMAGE, VN_CMD_CREATE_INSTANCE, VN_CMD_CREATE_SEMAPHORE,
    VN_CMD_CREATE_SWAPCHAIN_KHR, VN_CMD_DESTROY_BUFFER, VN_CMD_DESTROY_DEVICE,
    VN_CMD_DESTROY_FENCE, VN_CMD_DESTROY_IMAGE, VN_CMD_DESTROY_INSTANCE, VN_CMD_DESTROY_SEMAPHORE,
    VN_CMD_DESTROY_SWAPCHAIN_KHR, VN_CMD_DEVICE_WAIT_IDLE, VN_CMD_ENUMERATE_PHYSICAL_DEVICES,
    VN_CMD_FLAG_GENERATE_REPLY, VN_CMD_FREE_MEMORY, VN_CMD_GET_PHYSICAL_DEVICE_MEMORY_PROPERTIES,
    VN_CMD_GET_PHYSICAL_DEVICE_PROPERTIES, VN_CMD_QUEUE_PRESENT_KHR, VN_CMD_QUEUE_SUBMIT,
    VN_CMD_SIGNAL_SEMAPHORE, VN_CMD_WAIT_FOR_FENCES, VenusBackend, VenusCommand, VenusEnvelope,
    VenusPresentOp, VenusSession, VkBuffer, VkDeviceMemory, VkFormat, VkResult, VramSlab,
    VulkanDeviceState, decode_venus_replies, decode_venus_replies_with, decode_venus_stream,
    decode_venus_stream_into, decode_venus_stream_with, encode_venus_command, encode_venus_reply,
    execute_venus_session, execute_venus_session_into, teardown_venus_session,
    venus_command_encoded_len,
};

const GOLDEN_ALL27_SHA256: &str =
    "29d51f10f44864233c2495bfabce64c30038a8422bad71dfdd6d60ce4ce768cc";
const GOLDEN_REPLIES_SHA256: &str =
    "0020f9ffa99603447ab012a9e752c573c88196e48e1c9d13f147c334f35c7935";
const GOLDEN_10K_CMD_SHA256: &str =
    "b792ae7a91ca8f6e521b856efc2a2a22e36a35ae2a64b52e4f03df6ad6c86d92";
const GOLDEN_10K_REP_SHA256: &str =
    "b62baae68bc6859a5f6ca38d64d4c977d23dc1689c0dcb4abccd68b9b9ecbaf2";
const GOLDEN_5K_SESSION_SHA256: &str =
    "16ab65cf4b56c2a308aad16281caba254c54cdebdf77497ebf078d2ac844d952";
const GOLDEN_10K_DEVICE_CHECKSUM: u64 = 0x0003_b80b_4bd5_ac5c;

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|flag| {
            if flag.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|flag| {
            if flag.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|flag| flag.set(true));
    let out = f();
    TRACK_ALLOCS.with(|flag| flag.set(false));
    let count = ALLOC_COUNT.with(Cell::get);
    let bytes = ALLOC_BYTES.with(Cell::get);
    (out, count, bytes)
}

fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (dst, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *dst = dst.wrapping_add(add);
        }
    }
    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write;
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}

fn all_27_venus_envelopes() -> Vec<VenusEnvelope> {
    vec![
        VenusEnvelope {
            cmd_type: VN_CMD_CREATE_INSTANCE,
            flags: VN_CMD_FLAG_GENERATE_REPLY,
            cmd: VenusCommand::CreateInstance {
                instance_id: 0x0102_0304_0506_0708,
                api_version: VK_API_VERSION_1_2,
            },
        },
        VenusEnvelope {
            cmd_type: VN_CMD_DESTROY_INSTANCE,
            flags: 0,
            cmd: VenusCommand::DestroyInstance {
                instance_id: 0x0102_0304_0506_0708,
            },
        },
        VenusEnvelope {
            cmd_type: VN_CMD_ENUMERATE_PHYSICAL_DEVICES,
            flags: VN_CMD_FLAG_GENERATE_REPLY,
            cmd: VenusCommand::EnumeratePhysicalDevices { instance_id: 11 },
        },
        VenusEnvelope {
            cmd_type: VN_CMD_GET_PHYSICAL_DEVICE_PROPERTIES,
            flags: VN_CMD_FLAG_GENERATE_REPLY,
            cmd: VenusCommand::GetPhysicalDeviceProperties {
                phys_dev_id: 0xAABB_CCDD_EEFF_0011,
            },
        },
        VenusEnvelope {
            cmd_type: VN_CMD_GET_PHYSICAL_DEVICE_MEMORY_PROPERTIES,
            flags: VN_CMD_FLAG_GENERATE_REPLY,
            cmd: VenusCommand::GetPhysicalDeviceMemoryProperties { phys_dev_id: 22 },
        },
        VenusEnvelope {
            cmd_type: VN_CMD_CREATE_DEVICE,
            flags: VN_CMD_FLAG_GENERATE_REPLY,
            cmd: VenusCommand::CreateDevice {
                phys_dev_id: 22,
                device_id: 33,
            },
        },
        VenusEnvelope {
            cmd_type: VN_CMD_DESTROY_DEVICE,
            flags: 0,
            cmd: VenusCommand::DestroyDevice { device_id: 33 },
        },
        VenusEnvelope {
            cmd_type: VN_CMD_ALLOCATE_MEMORY,
            flags: VN_CMD_FLAG_GENERATE_REPLY,
            cmd: VenusCommand::AllocateMemory {
                device_id: 33,
                memory_id: 44,
                size_bytes: 0x1234_5678_9ABC_DEF0,
                memory_type_index: 1,
            },
        },
        VenusEnvelope {
            cmd_type: VN_CMD_FREE_MEMORY,
            flags: VN_CMD_FLAG_GENERATE_REPLY,
            cmd: VenusCommand::FreeMemory {
                device_id: 33,
                memory_id: 44,
            },
        },
        VenusEnvelope {
            cmd_type: VN_CMD_CREATE_BUFFER,
            flags: VN_CMD_FLAG_GENERATE_REPLY,
            cmd: VenusCommand::CreateBuffer {
                device_id: 33,
                buffer_id: 55,
                size_bytes: 65536,
                usage: VK_BUFFER_USAGE_VERTEX_BUFFER | VK_BUFFER_USAGE_TRANSFER_SRC,
            },
        },
        VenusEnvelope {
            cmd_type: VN_CMD_DESTROY_BUFFER,
            flags: 0,
            cmd: VenusCommand::DestroyBuffer {
                device_id: 33,
                buffer_id: 55,
            },
        },
        VenusEnvelope {
            cmd_type: VN_CMD_BIND_BUFFER_MEMORY,
            flags: VN_CMD_FLAG_GENERATE_REPLY,
            cmd: VenusCommand::BindBufferMemory {
                device_id: 33,
                buffer_id: 55,
                memory_id: 44,
                offset: 0x4000,
            },
        },
        VenusEnvelope {
            cmd_type: VN_CMD_CREATE_IMAGE,
            flags: VN_CMD_FLAG_GENERATE_REPLY,
            cmd: VenusCommand::CreateImage {
                device_id: 33,
                image_id: 66,
                width: 1920,
                height: 1080,
                format: VkFormat::B8G8R8A8Unorm as u32,
                usage: VK_IMAGE_USAGE_COLOR_ATTACHMENT | VK_IMAGE_USAGE_TRANSFER_SRC,
            },
        },
        VenusEnvelope {
            cmd_type: VN_CMD_DESTROY_IMAGE,
            flags: 0,
            cmd: VenusCommand::DestroyImage {
                device_id: 33,
                image_id: 66,
            },
        },
        VenusEnvelope {
            cmd_type: VN_CMD_BIND_IMAGE_MEMORY,
            flags: VN_CMD_FLAG_GENERATE_REPLY,
            cmd: VenusCommand::BindImageMemory {
                device_id: 33,
                image_id: 66,
                memory_id: 44,
                offset: 0x8000,
            },
        },
        VenusEnvelope {
            cmd_type: VN_CMD_CREATE_SEMAPHORE,
            flags: VN_CMD_FLAG_GENERATE_REPLY,
            cmd: VenusCommand::CreateSemaphore {
                device_id: 33,
                semaphore_id: 77,
                initial_value: 0xDEAD_BEEF_CAFE_BABE,
            },
        },
        VenusEnvelope {
            cmd_type: VN_CMD_DESTROY_SEMAPHORE,
            flags: 0,
            cmd: VenusCommand::DestroySemaphore {
                device_id: 33,
                semaphore_id: 77,
            },
        },
        VenusEnvelope {
            cmd_type: VN_CMD_SIGNAL_SEMAPHORE,
            flags: VN_CMD_FLAG_GENERATE_REPLY,
            cmd: VenusCommand::SignalSemaphore {
                device_id: 33,
                semaphore_id: 77,
                value: u64::MAX,
            },
        },
        VenusEnvelope {
            cmd_type: VN_CMD_CREATE_FENCE,
            flags: VN_CMD_FLAG_GENERATE_REPLY,
            cmd: VenusCommand::CreateFence {
                device_id: 33,
                fence_id: 88,
                signaled: true,
            },
        },
        VenusEnvelope {
            cmd_type: VN_CMD_DESTROY_FENCE,
            flags: 0,
            cmd: VenusCommand::DestroyFence {
                device_id: 33,
                fence_id: 88,
            },
        },
        VenusEnvelope {
            cmd_type: VN_CMD_WAIT_FOR_FENCES,
            flags: VN_CMD_FLAG_GENERATE_REPLY,
            cmd: VenusCommand::WaitForFences {
                device_id: 33,
                fence_id: 88,
            },
        },
        VenusEnvelope {
            cmd_type: VN_CMD_CREATE_SWAPCHAIN_KHR,
            flags: VN_CMD_FLAG_GENERATE_REPLY,
            cmd: VenusCommand::CreateSwapchainKhr {
                device_id: 33,
                swapchain_id: 99,
                width: 3840,
                height: 2160,
                format: VkFormat::R8G8B8A8Unorm as u32,
                image_count: 3,
            },
        },
        VenusEnvelope {
            cmd_type: VN_CMD_DESTROY_SWAPCHAIN_KHR,
            flags: 0,
            cmd: VenusCommand::DestroySwapchainKhr {
                device_id: 33,
                swapchain_id: 99,
            },
        },
        VenusEnvelope {
            cmd_type: VN_CMD_ACQUIRE_NEXT_IMAGE_KHR,
            flags: VN_CMD_FLAG_GENERATE_REPLY,
            cmd: VenusCommand::AcquireNextImageKhr {
                device_id: 33,
                swapchain_id: 99,
                signal_semaphore_id: 77,
                signal_fence_id: 88,
            },
        },
        VenusEnvelope {
            cmd_type: VN_CMD_QUEUE_PRESENT_KHR,
            flags: VN_CMD_FLAG_GENERATE_REPLY,
            cmd: VenusCommand::QueuePresentKhr {
                queue_id: 1,
                swapchain_id: 99,
                image_index: 2,
                wait_semaphore_id: 77,
                wait_value: 123456789,
            },
        },
        VenusEnvelope {
            cmd_type: VN_CMD_QUEUE_SUBMIT,
            flags: VN_CMD_FLAG_GENERATE_REPLY,
            cmd: VenusCommand::QueueSubmit {
                queue_id: 1,
                fence_id: 88,
                signal_semaphore_id: 77,
                signal_value: 987654321,
            },
        },
        VenusEnvelope {
            cmd_type: VN_CMD_DEVICE_WAIT_IDLE,
            flags: VN_CMD_FLAG_GENERATE_REPLY,
            cmd: VenusCommand::DeviceWaitIdle { device_id: 33 },
        },
    ]
}

struct BenchBackend<'a> {
    vram: &'a mut VramSlab,
    presents: u64,
}

impl VenusBackend for BenchBackend<'_> {
    fn alloc_vram(
        &mut self,
        state: &mut VulkanDeviceState,
        size_bytes: u64,
        align: u64,
    ) -> Result<VkDeviceMemory, VkResult> {
        self.vram.alloc(state, size_bytes, align)
    }

    fn free_vram(&mut self, state: &mut VulkanDeviceState, memory: VkDeviceMemory) {
        let _ = self.vram.free(state, memory);
    }

    fn on_present(&mut self, _op: VenusPresentOp) -> Result<u64, VkResult> {
        self.presents += 1;
        Ok(self.presents)
    }
}

#[test]
fn venus_all_27_commands_and_replies_bit_exact_and_error_parity() {
    let envs = all_27_venus_envelopes();
    assert_eq!(envs.len(), 27);

    let mut wire = Vec::new();
    let mut expected_total_len = 0usize;
    for env in &envs {
        let before = wire.len();
        encode_venus_command(&mut wire, env.flags, env.cmd);
        let written = wire.len() - before;
        assert_eq!(written, venus_command_encoded_len(env.cmd));
        expected_total_len += written;
    }
    assert_eq!(wire.len(), expected_total_len);
    assert_eq!(wire.len(), 756);
    assert_eq!(sha256_hex(&wire), GOLDEN_ALL27_SHA256);

    let decoded = decode_venus_stream(&wire).unwrap();
    assert_eq!(decoded, envs);

    // Streaming callback & buffer-reusing decoder match decode_venus_stream identically.
    let mut streamed = Vec::with_capacity(27);
    let n = decode_venus_stream_with(&wire, |env| {
        streamed.push(env);
        Ok(())
    })
    .unwrap();
    assert_eq!(n, 27);
    assert_eq!(streamed, envs);

    let mut reused = Vec::with_capacity(32);
    assert_eq!(decode_venus_stream_into(&wire, &mut reused).unwrap(), 27);
    assert_eq!(reused, envs);
    // Error mid-stream clears `reused` and propagates cleanly.
    assert!(decode_venus_stream_into(&wire[..wire.len() - 4], &mut reused).is_err());
    assert!(reused.is_empty());
    // Early callback error aborts stream cleanly.
    let mut seen = 0usize;
    let err = decode_venus_stream_with(&wire, |_| {
        seen += 1;
        if seen == 5 {
            Err("callback stop")
        } else {
            Ok(())
        }
    });
    assert_eq!(err, Err("callback stop"));
    assert_eq!(seen, 5);

    let mut reencoded = Vec::with_capacity(wire.len());
    for env in &decoded {
        encode_venus_command(&mut reencoded, env.flags, env.cmd);
    }
    assert_eq!(reencoded, wire);

    // Every malformed/truncated boundary must fail cleanly.
    for cut in [1usize, 2, 3, 4] {
        assert!(decode_venus_stream(&wire[..wire.len() - cut]).is_err());
        assert!(decode_venus_stream_with(&wire[..wire.len() - cut], |_| Ok(())).is_err());
    }
    assert!(decode_venus_stream(&wire[..4]).is_err());

    // Truncate each single command by 4 bytes and verify rejection.
    for env in &envs {
        let mut one = Vec::new();
        encode_venus_command(&mut one, env.flags, env.cmd);
        assert!(decode_venus_stream(&one[..one.len() - 4]).is_err());
    }

    // Unknown opcode rejected.
    let mut bad_op = Vec::new();
    bad_op.extend_from_slice(&0xBEEF_0001u32.to_le_bytes());
    bad_op.extend_from_slice(&0u32.to_le_bytes());
    assert!(decode_venus_stream(&bad_op).is_err());

    // Replies parity (empty, small, medium, max 1024 words, negative VkResult).
    let max_words: Vec<u32> = (0..1024u32).map(|i| i.wrapping_mul(2654435761)).collect();
    let expected_replies: Vec<(u32, VkResult, Vec<u32>)> = vec![
        (VN_CMD_CREATE_INSTANCE, VkResult::Success, vec![]),
        (VN_CMD_ACQUIRE_NEXT_IMAGE_KHR, VkResult::Success, vec![2]),
        (
            VN_CMD_GET_PHYSICAL_DEVICE_PROPERTIES,
            VkResult::Success,
            vec![VK_API_VERSION_1_2, 0x10DE, 0x1F10, 75, 16384],
        ),
        (
            VN_CMD_QUEUE_PRESENT_KHR,
            VkResult::ErrorSurfaceLostKhr,
            vec![0x1122_3344, 0x5566_7788],
        ),
        (
            VN_CMD_ALLOCATE_MEMORY,
            VkResult::ErrorOutOfDeviceMemory,
            (0..24u32).collect(),
        ),
        (VN_CMD_DEVICE_WAIT_IDLE, VkResult::NotReady, max_words),
    ];
    let mut rep_wire = Vec::new();
    for (ct, res, words) in &expected_replies {
        encode_venus_reply(&mut rep_wire, *ct, *res, words);
    }
    assert_eq!(rep_wire.len(), 4296);
    assert_eq!(sha256_hex(&rep_wire), GOLDEN_REPLIES_SHA256);

    let parsed = decode_venus_replies(&rep_wire).unwrap();
    assert_eq!(parsed.len(), expected_replies.len());
    for ((ct, res, words), (got_ct, got_res, got_words)) in
        expected_replies.iter().zip(parsed.iter())
    {
        assert_eq!(*got_ct, *ct);
        assert_eq!(*got_res, res.as_i32());
        assert_eq!(got_words, words);
    }

    // Zero-copy streaming reply decoder parity.
    let mut idx = 0usize;
    let rep_count = decode_venus_replies_with(&rep_wire, |rep| {
        let (ct, res, ref words) = expected_replies[idx];
        assert_eq!(rep.cmd_type, ct);
        assert_eq!(rep.result, res.as_i32());
        assert_eq!(rep.word_count(), words.len());
        assert_eq!(rep.word(words.len()), None);
        for (wi, &w) in words.iter().enumerate() {
            assert_eq!(rep.word(wi), Some(w));
        }
        assert!(rep.words().eq(words.iter().copied()));
        idx += 1;
        Ok(())
    })
    .unwrap();
    assert_eq!(rep_count, expected_replies.len());

    // Corrupt replies rejected: unaligned, truncated header, truncated payload, >1024 words.
    assert!(decode_venus_replies(&rep_wire[..rep_wire.len() - 1]).is_err());
    assert!(decode_venus_replies(&rep_wire[..8]).is_err());
    assert!(decode_venus_replies(&rep_wire[..rep_wire.len() - 4]).is_err());
    assert!(decode_venus_replies_with(&rep_wire[..rep_wire.len() - 4], |_| Ok(())).is_err());
    let mut oversized = Vec::new();
    oversized.extend_from_slice(&VN_CMD_CREATE_INSTANCE.to_le_bytes());
    oversized.extend_from_slice(&0u32.to_le_bytes());
    oversized.extend_from_slice(&1025u32.to_le_bytes());
    assert!(decode_venus_replies(&oversized).is_err());
    assert!(decode_venus_replies_with(&oversized, |_| Ok(())).is_err());

    // Atomic stream validation in execute_venus_session: corrupt trailing command must NOT mutate state!
    let props = PhysicalDeviceProperties::turing_tu106m(16 << 20, 16 << 20);
    let mut state = VulkanDeviceState::new();
    let mut vram = VramSlab::new(0x1_0000_0000, 16 << 20);
    let mut session = VenusSession::new();
    let mut partial_bad = Vec::new();
    encode_venus_command(
        &mut partial_bad,
        VN_CMD_FLAG_GENERATE_REPLY,
        VenusCommand::CreateBuffer {
            device_id: 1,
            buffer_id: 100,
            size_bytes: 4096,
            usage: VK_BUFFER_USAGE_VERTEX_BUFFER,
        },
    );
    encode_venus_command(
        &mut partial_bad,
        VN_CMD_FLAG_GENERATE_REPLY,
        VenusCommand::CreateSemaphore {
            device_id: 1,
            semaphore_id: 200,
            initial_value: 0,
        },
    );
    partial_bad.extend_from_slice(&0xFFFF_9999u32.to_le_bytes());
    partial_bad.extend_from_slice(&0u32.to_le_bytes());

    let mut backend = BenchBackend {
        vram: &mut vram,
        presents: 0,
    };
    assert!(
        execute_venus_session(&props, &mut state, &mut session, &partial_bad, &mut backend)
            .is_err()
    );
    assert_eq!(state.live_object_count(), 0);
    assert_eq!(session.live_handle_count(), 0);
}

#[test]
fn flat_handle_map_and_handle_table_match_btreemap_across_50k_random_ops() {
    let mut flat: FlatHandleMap<u64, u64> = FlatHandleMap::new();
    let mut ref_map: BTreeMap<u64, u64> = BTreeMap::new();

    // Exercise edge keys first: 0, 1, u64::MAX, power-of-two multiples, high-bit keys.
    let edge_keys = [
        0u64,
        1,
        2,
        15,
        16,
        32,
        4096,
        1 << 32,
        (1 << 56) | 1,
        u64::MAX - 1,
        u64::MAX,
    ];
    for (i, &k) in edge_keys.iter().enumerate() {
        let v = (i as u64) * 17 + 3;
        assert_eq!(flat.insert(k, v), ref_map.insert(k, v));
    }
    for &k in &edge_keys {
        assert_eq!(flat.get(&k), ref_map.get(&k));
        assert_eq!(flat.contains_key(&k), ref_map.contains_key(&k));
    }
    for &k in &edge_keys {
        assert_eq!(flat.remove(&k), ref_map.remove(&k));
        assert_eq!(flat.get(&k), None);
    }
    assert_eq!(flat.len(), 0);
    assert!(flat.is_empty());

    // 50,000 adversarial PRNG insert/overwrite/lookup/remove/clear steps across varying key domains.
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let next_rng = |s: &mut u64| -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    };

    for step in 0..50_000u64 {
        let r = next_rng(&mut rng);
        // Key space shifts between small dense keys (forcing heavy collisions & backward shifts)
        // and sparse high-bit keys.
        let key = match r & 3 {
            0 => (r >> 8) & 0x7F,
            1 => ((r >> 8) & 0xFF) << 12,
            2 => ((r >> 8) & 0x3F) << 32,
            _ => (r >> 8) & 0x1FF,
        };
        match (r >> 2) % 10 {
            0..=3 => {
                let val = step.wrapping_mul(31) ^ key;
                assert_eq!(flat.insert(key, val), ref_map.insert(key, val));
            }
            4..=6 => {
                assert_eq!(flat.remove(&key), ref_map.remove(&key));
            }
            7..=8 => {
                assert_eq!(flat.get(&key), ref_map.get(&key));
                if let Some(v) = flat.get_mut(&key) {
                    *v = v.wrapping_add(1);
                }
                if let Some(v) = ref_map.get_mut(&key) {
                    *v = v.wrapping_add(1);
                }
            }
            _ => {
                if step % 5000 == 0 {
                    flat.clear();
                    ref_map.clear();
                } else {
                    assert_eq!(flat.contains_key(&key), ref_map.contains_key(&key));
                }
            }
        }
        assert_eq!(flat.len(), ref_map.len());
    }

    // Verify full entry equivalence via iter() and into_iter().
    let collected: BTreeMap<u64, u64> = flat.iter().map(|(k, &v)| (k, v)).collect();
    assert_eq!(collected, ref_map);
    let consumed: BTreeMap<u64, u64> = flat.into_iter().collect();
    assert_eq!(consumed, ref_map);

    // Verify HandleTable external overflow key coexistence alongside direct-indexed slots.
    let mut table: HandleTable<VkBuffer, u64> = HandleTable::new();
    let ext_a = VkBuffer(0);
    let ext_b = VkBuffer(0x1234_5678_9ABC_DEF0);
    assert_eq!(table.insert(ext_a, 111), None);
    assert_eq!(table.insert(ext_b, 222), None);
    assert_eq!(table.len(), 2);
    assert_eq!(table.get(&ext_a), Some(&111));
    assert_eq!(table.get(&ext_b), Some(&222));
    assert_eq!(table.insert(ext_a, 333), Some(111));
    assert_eq!(table.get(&ext_a), Some(&333));
    assert_eq!(table.remove(&ext_a), Some(333));
    assert_eq!(table.get(&ext_a), None);
    assert_eq!(table.len(), 1);
    table.clear();
    assert!(table.is_empty());
}

#[test]
fn vulkan_device_lifecycle_stale_handles_and_double_destroy_rejected() {
    let mut dev = VulkanDeviceState::new();
    let mem1 = dev.register_memory(1 << 20, 0, 0x1000_0000).unwrap();
    let buf1 = dev
        .create_buffer(4096, VK_BUFFER_USAGE_VERTEX_BUFFER)
        .unwrap();
    let img1 = dev
        .create_image(
            64,
            64,
            VkFormat::R8G8B8A8Unorm,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT,
        )
        .unwrap();
    let img2 = dev
        .create_image(
            64,
            64,
            VkFormat::R8G8B8A8Unorm,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT,
        )
        .unwrap();
    let sem1 = dev.create_semaphore(10);
    let fence1 = dev.create_fence(false);
    let samp1 = dev.create_sampler(true, false);
    let ds1 = dev.create_descriptor_set(Some((0, buf1, 0, 256)), Some((img1, samp1)));
    let sc1 = dev
        .create_swapchain(64, 64, VkFormat::R8G8B8A8Unorm, vec![img1, img2])
        .unwrap();

    assert_eq!(dev.live_object_count(), 9);
    assert_eq!(dev.bind_buffer_memory(buf1, mem1, 512), Ok(0x1000_0200));
    assert_eq!(dev.bind_image_memory(img1, mem1, 0x1000), Ok(0x1000_1000));
    assert_eq!(dev.buffer_gpu_va(buf1), Some((0x1000_0200, 4096)));
    assert_eq!(dev.image_gpu_va(img1).map(|(va, _)| va), Some(0x1000_1000));
    assert_eq!(dev.signal_semaphore(sem1, 15), Ok(()));
    assert_eq!(dev.semaphore_value(sem1), Some(15));
    assert_eq!(dev.signal_fence(fence1), Ok(()));
    assert_eq!(dev.acquire_next_image(sc1), Ok((0, img1)));
    assert_eq!(dev.record_swapchain_present(sc1, 0), Ok(img1));

    // Destroy every object once, confirm double-destroy returns false.
    assert!(dev.destroy_swapchain(sc1));
    assert!(!dev.destroy_swapchain(sc1));
    assert!(dev.destroy_descriptor_set(ds1));
    assert!(!dev.destroy_descriptor_set(ds1));
    assert!(dev.destroy_sampler(samp1));
    assert!(!dev.destroy_sampler(samp1));
    assert!(dev.destroy_fence(fence1));
    assert!(!dev.destroy_fence(fence1));
    assert!(dev.destroy_semaphore(sem1));
    assert!(!dev.destroy_semaphore(sem1));
    assert!(dev.destroy_image(img2));
    assert!(!dev.destroy_image(img2));
    assert!(dev.destroy_image(img1));
    assert!(!dev.destroy_image(img1));
    assert!(dev.destroy_buffer(buf1));
    assert!(!dev.destroy_buffer(buf1));
    assert!(dev.free_memory(mem1));
    assert!(!dev.free_memory(mem1));
    assert_eq!(dev.live_object_count(), 0);

    // Re-create brand-new objects (reusing internal slots) and prove ALL old stale handles fail!
    let mem_new = dev.register_memory(1 << 20, 0, 0x2000_0000).unwrap();
    let buf_new = dev
        .create_buffer(8192, VK_BUFFER_USAGE_TRANSFER_DST)
        .unwrap();
    let img_new = dev
        .create_image(
            128,
            128,
            VkFormat::R8G8B8A8Unorm,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT,
        )
        .unwrap();
    let sem_new = dev.create_semaphore(0);
    let fence_new = dev.create_fence(false);
    let samp_new = dev.create_sampler(false, true);
    let ds_new = dev.create_descriptor_set(None, None);
    let sc_new = dev
        .create_swapchain(128, 128, VkFormat::R8G8B8A8Unorm, vec![img_new])
        .unwrap();

    assert_ne!(mem_new, mem1);
    assert_ne!(buf_new, buf1);
    assert_ne!(img_new, img1);
    assert_ne!(sem_new, sem1);
    assert_ne!(fence_new, fence1);
    assert_ne!(samp_new, samp1);
    assert_ne!(ds_new, ds1);
    assert_ne!(sc_new, sc1);

    assert_eq!(dev.buffer_gpu_va(buf1), None);
    assert_eq!(dev.image_gpu_va(img1), None);
    assert_eq!(dev.semaphore_value(sem1), None);
    assert!(dev.signal_semaphore(sem1, 99).is_err());
    assert!(dev.signal_fence(fence1).is_err());
    assert!(dev.acquire_next_image(sc1).is_err());
    assert!(dev.record_swapchain_present(sc1, 0).is_err());
    assert!(dev.bind_buffer_memory(buf1, mem_new, 0).is_err());
    assert!(dev.bind_buffer_memory(buf_new, mem1, 0).is_err());
    assert!(!dev.destroy_buffer(buf1));
    assert!(!dev.destroy_image(img1));
    assert!(!dev.destroy_semaphore(sem1));
    assert!(!dev.destroy_fence(fence1));
    assert!(!dev.destroy_sampler(samp1));
    assert!(!dev.destroy_descriptor_set(ds1));
    assert!(!dev.destroy_swapchain(sc1));
    assert!(!dev.free_memory(mem1));
    assert_eq!(dev.live_object_count(), 8);

    // SurfaceSlotTable churn & generation rejection across 64 slots.
    let mut slots = SurfaceSlotTable::new();
    let mut stale_bindings = Vec::new();
    for s in 0..64u64 {
        let b1 = slots.open_slot(s, SwapchainSurfaceTarget::direct(0, 0, 1920, 1080));
        stale_bindings.push(b1);
        assert!(slots.close_binding(b1));
        let b2 = slots.open_slot(s, SwapchainSurfaceTarget::direct(10, 20, 1920, 1080));
        assert!(slots.resolve(b1).is_none());
        assert_eq!(
            slots.resolve(b2).map(|t| (t.dst_x, t.dst_y)),
            Some((10, 20))
        );
    }
    for b in stale_bindings {
        assert!(slots.resolve(b).is_none());
        assert!(!slots.close_binding(b));
    }
}

#[test]
fn zero_allocation_proofs_for_device_hotpath_codec_and_venus_session() {
    // ---- Proof 1: Zero heap allocations for steady-state Venus wire streaming codec ----
    let envs = all_27_venus_envelopes();
    let total_cmd_bytes: usize = envs.iter().map(|e| venus_command_encoded_len(e.cmd)).sum();
    let mut wire = Vec::with_capacity(total_cmd_bytes * 100);
    let mut env_buf: Vec<VenusEnvelope> = Vec::with_capacity(envs.len() * 100);
    let mut rep_wire = Vec::with_capacity(100 * envs.len() * 32);

    let (summary, allocs, bytes) = measure_allocs(|| {
        wire.clear();
        for _ in 0..100 {
            for env in &envs {
                encode_venus_command(&mut wire, env.flags, env.cmd);
            }
        }
        let mut cmd_sum = 0u64;
        let streamed_cmds = decode_venus_stream_with(&wire, |env| {
            cmd_sum = cmd_sum.wrapping_add(u64::from(env.cmd_type) ^ u64::from(env.flags));
            Ok(())
        })
        .unwrap();
        let into_cmds = decode_venus_stream_into(&wire, &mut env_buf).unwrap();

        rep_wire.clear();
        for (i, env) in env_buf.iter().enumerate() {
            encode_venus_reply(
                &mut rep_wire,
                env.cmd_type,
                VkResult::Success,
                &[i as u32, env.cmd_type, 75],
            );
        }
        let mut rep_sum = 0u64;
        let streamed_reps = decode_venus_replies_with(&rep_wire, |rep| {
            rep_sum = rep_sum.wrapping_add(u64::from(rep.cmd_type));
            for w in rep.words() {
                rep_sum = rep_sum.wrapping_add(u64::from(w));
            }
            Ok(())
        })
        .unwrap();
        (streamed_cmds, into_cmds, streamed_reps, cmd_sum, rep_sum)
    });
    assert_eq!(summary.0, 2700);
    assert_eq!(summary.1, 2700);
    assert_eq!(summary.2, 2700);
    assert_eq!(
        allocs, 0,
        "streaming Venus codec must perform 0 allocations"
    );
    assert_eq!(bytes, 0);

    // ---- Proof 2: Zero heap allocations for steady-state execute_venus_session_into ----
    let props = PhysicalDeviceProperties::turing_tu106m(32 << 20, 32 << 20);
    let mut state = VulkanDeviceState::new();
    let mut vram = VramSlab::new(0x1_0000_0000, 32 << 20);
    let mut session = VenusSession::new();
    let mut backend = BenchBackend {
        vram: &mut vram,
        presents: 0,
    };

    let mut setup = Vec::new();
    for cmd in [
        VenusCommand::CreateSemaphore {
            device_id: 10,
            semaphore_id: 20,
            initial_value: 0,
        },
        VenusCommand::CreateFence {
            device_id: 10,
            fence_id: 21,
            signaled: false,
        },
        VenusCommand::CreateSwapchainKhr {
            device_id: 10,
            swapchain_id: 30,
            width: 128,
            height: 128,
            format: VkFormat::R8G8B8A8Unorm as u32,
            image_count: 3,
        },
    ] {
        encode_venus_command(&mut setup, VN_CMD_FLAG_GENERATE_REPLY, cmd);
    }
    let mut reply_buf = Vec::with_capacity(512);
    execute_venus_session_into(
        &props,
        &mut state,
        &mut session,
        &setup,
        &mut backend,
        &mut reply_buf,
    )
    .unwrap();

    // Prime 1 transient alloc/free cycle so free_list & FlatHandleMap reach steady-state capacity.
    let mut prime = Vec::new();
    for cmd in [
        VenusCommand::AllocateMemory {
            device_id: 10,
            memory_id: 500,
            size_bytes: 4096,
            memory_type_index: 0,
        },
        VenusCommand::CreateBuffer {
            device_id: 10,
            buffer_id: 501,
            size_bytes: 2048,
            usage: VK_BUFFER_USAGE_TRANSFER_SRC,
        },
        VenusCommand::BindBufferMemory {
            device_id: 10,
            buffer_id: 501,
            memory_id: 500,
            offset: 0,
        },
        VenusCommand::DestroyBuffer {
            device_id: 10,
            buffer_id: 501,
        },
        VenusCommand::FreeMemory {
            device_id: 10,
            memory_id: 500,
        },
    ] {
        encode_venus_command(&mut prime, VN_CMD_FLAG_GENERATE_REPLY, cmd);
    }
    execute_venus_session_into(
        &props,
        &mut state,
        &mut session,
        &prime,
        &mut backend,
        &mut reply_buf,
    )
    .unwrap();

    let mut frame_batch = Vec::with_capacity(512);
    let (frames_ok, sess_allocs, sess_bytes) = measure_allocs(|| {
        let mut total_cmds = 0usize;
        for frame in 1u64..=1_000 {
            frame_batch.clear();
            for cmd in [
                VenusCommand::AllocateMemory {
                    device_id: 10,
                    memory_id: 500,
                    size_bytes: 4096,
                    memory_type_index: 0,
                },
                VenusCommand::CreateBuffer {
                    device_id: 10,
                    buffer_id: 501,
                    size_bytes: 2048,
                    usage: VK_BUFFER_USAGE_TRANSFER_SRC,
                },
                VenusCommand::BindBufferMemory {
                    device_id: 10,
                    buffer_id: 501,
                    memory_id: 500,
                    offset: 0,
                },
                VenusCommand::AcquireNextImageKhr {
                    device_id: 10,
                    swapchain_id: 30,
                    signal_semaphore_id: 0,
                    signal_fence_id: 0,
                },
                VenusCommand::QueueSubmit {
                    queue_id: 1,
                    fence_id: 21,
                    signal_semaphore_id: 20,
                    signal_value: frame,
                },
                VenusCommand::WaitForFences {
                    device_id: 10,
                    fence_id: 21,
                },
                VenusCommand::QueuePresentKhr {
                    queue_id: 1,
                    swapchain_id: 30,
                    image_index: ((frame - 1) % 3) as u32,
                    wait_semaphore_id: 20,
                    wait_value: frame,
                },
                VenusCommand::DestroyBuffer {
                    device_id: 10,
                    buffer_id: 501,
                },
                VenusCommand::FreeMemory {
                    device_id: 10,
                    memory_id: 500,
                },
            ] {
                encode_venus_command(&mut frame_batch, VN_CMD_FLAG_GENERATE_REPLY, cmd);
            }
            total_cmds += execute_venus_session_into(
                &props,
                &mut state,
                &mut session,
                &frame_batch,
                &mut backend,
                &mut reply_buf,
            )
            .unwrap();
        }
        total_cmds
    });
    assert_eq!(frames_ok, 9_000);
    assert_eq!(backend.presents, 1_000);
    assert_eq!(
        sess_allocs, 0,
        "steady-state execute_venus_session_into must perform 0 heap allocations"
    );
    assert_eq!(sess_bytes, 0);

    teardown_venus_session(&mut state, &mut session, &mut backend);
    assert_eq!(state.live_object_count(), 0);
    assert_eq!(vram.used_bytes(), 0);
}

#[test]
fn benchmark_vulkan_device_and_venus_codec_hotpaths() {
    // ---- Bench A: 10,000-frame VulkanDeviceState handle bind/lookup/signal/present churn ----
    let run_device_bench = || -> (u64, u128, usize, usize) {
        let mut dev = VulkanDeviceState::new();
        let mut mems = Vec::with_capacity(128);
        for i in 0..128u64 {
            mems.push(
                dev.register_memory(1 << 20, 0, 0x1_0000_0000 + (i << 20))
                    .unwrap(),
            );
        }
        let mut bufs = Vec::with_capacity(256);
        for i in 0..256usize {
            let b = dev
                .create_buffer(
                    4096,
                    VK_BUFFER_USAGE_VERTEX_BUFFER | VK_BUFFER_USAGE_TRANSFER_SRC,
                )
                .unwrap();
            dev.bind_buffer_memory(b, mems[i % 128], ((i % 16) as u64) * 4096)
                .unwrap();
            bufs.push(b);
        }
        let mut imgs = Vec::with_capacity(128);
        for &mem in &mems {
            let im = dev
                .create_image(
                    128,
                    128,
                    VkFormat::R8G8B8A8Unorm,
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT | VK_IMAGE_USAGE_TRANSFER_SRC,
                )
                .unwrap();
            dev.bind_image_memory(im, mem, 0x10000).unwrap();
            imgs.push(im);
        }
        let mut sems = Vec::with_capacity(32);
        for _ in 0..32 {
            sems.push(dev.create_semaphore(0));
        }
        let mut fences = Vec::with_capacity(32);
        for _ in 0..32 {
            fences.push(dev.create_fence(false));
        }
        let mut scs = Vec::with_capacity(4);
        for s in 0..4usize {
            scs.push(
                dev.create_swapchain(
                    128,
                    128,
                    VkFormat::R8G8B8A8Unorm,
                    vec![imgs[s * 3], imgs[s * 3 + 1], imgs[s * 3 + 2]],
                )
                .unwrap(),
            );
        }

        // Prime transient slot capacity before timing steady-state churn.
        let prime_b1 = dev
            .create_buffer(2048, VK_BUFFER_USAGE_TRANSFER_DST)
            .unwrap();
        let prime_b2 = dev
            .create_buffer(2048, VK_BUFFER_USAGE_TRANSFER_DST)
            .unwrap();
        let prime_f = dev.create_fence(false);
        dev.destroy_buffer(prime_b1);
        dev.destroy_buffer(prime_b2);
        dev.destroy_fence(prime_f);

        let t0 = Instant::now();
        let (checksum, allocs, bytes) = measure_allocs(|| {
            let mut acc = 0u64;
            for frame in 1u64..=10_000 {
                let base = (frame as usize) * 7;
                for k in 0..16usize {
                    let b = bufs[(base + k * 13) & 255];
                    let (va, sz) = dev.buffer_gpu_va(b).unwrap();
                    acc = acc.wrapping_add(va ^ sz);
                }
                for k in 0..8usize {
                    let im = imgs[(base + k * 11) & 127];
                    let (va, desc) = dev.image_gpu_va(im).unwrap();
                    acc = acc.wrapping_add(va ^ u64::from(desc.pitch_bytes));
                }
                for k in 0..4usize {
                    let sem = sems[(base + k * 5) & 31];
                    dev.signal_semaphore(sem, frame).unwrap();
                    acc = acc.wrapping_add(dev.semaphore_value(sem).unwrap());
                    let fence = fences[(base + k * 3) & 31];
                    dev.signal_fence(fence).unwrap();
                }
                for sc in &scs {
                    let (idx, _) = dev.acquire_next_image(*sc).unwrap();
                    let _ = dev.record_swapchain_present(*sc, idx).unwrap();
                    acc = acc.wrapping_add(u64::from(idx));
                }
                for k in 0..2usize {
                    let tb = dev
                        .create_buffer(2048, VK_BUFFER_USAGE_TRANSFER_SRC)
                        .unwrap();
                    let m = mems[(base + k) & 127];
                    let va = dev.bind_buffer_memory(tb, m, 0x80000).unwrap();
                    let (va2, _) = dev.buffer_gpu_va(tb).unwrap();
                    acc = acc.wrapping_add(va ^ va2);
                    assert!(dev.destroy_buffer(tb));
                }
                let tf = dev.create_fence(false);
                dev.signal_fence(tf).unwrap();
                assert!(dev.destroy_fence(tf));
            }
            acc
        });
        let us = t0.elapsed().as_micros();
        (checksum, us, allocs, bytes)
    };

    let mut dev_times = Vec::new();
    let mut dev_check = 0u64;
    let mut dev_allocs = 0usize;
    let mut dev_bytes = 0usize;
    for _ in 0..5 {
        let (c, us, a, b) = run_device_bench();
        dev_check = c;
        dev_allocs = a;
        dev_bytes = b;
        dev_times.push(us);
    }
    dev_times.sort_unstable();
    assert_eq!(dev_check, GOLDEN_10K_DEVICE_CHECKSUM);
    assert_eq!(dev_allocs, 0);
    assert_eq!(dev_bytes, 0);
    println!(
        "[BENCH] device_10k_frames median_us={} all_us={:?} allocs={} bytes={} checksum={:#018x}",
        dev_times[2], dev_times, dev_allocs, dev_bytes, dev_check
    );

    // ---- Bench B1: 10,000-command Venus wire encode+decode (legacy allocating API) ----
    let template_cmds = [
        VenusCommand::AllocateMemory {
            device_id: 10,
            memory_id: 100,
            size_bytes: 65536,
            memory_type_index: 0,
        },
        VenusCommand::CreateBuffer {
            device_id: 10,
            buffer_id: 200,
            size_bytes: 4096,
            usage: VK_BUFFER_USAGE_VERTEX_BUFFER,
        },
        VenusCommand::BindBufferMemory {
            device_id: 10,
            buffer_id: 200,
            memory_id: 100,
            offset: 0,
        },
        VenusCommand::CreateSemaphore {
            device_id: 10,
            semaphore_id: 300,
            initial_value: 0,
        },
        VenusCommand::SignalSemaphore {
            device_id: 10,
            semaphore_id: 300,
            value: 42,
        },
        VenusCommand::QueueSubmit {
            queue_id: 1,
            fence_id: 400,
            signal_semaphore_id: 300,
            signal_value: 43,
        },
        VenusCommand::AcquireNextImageKhr {
            device_id: 10,
            swapchain_id: 500,
            signal_semaphore_id: 300,
            signal_fence_id: 400,
        },
        VenusCommand::QueuePresentKhr {
            queue_id: 1,
            swapchain_id: 500,
            image_index: 1,
            wait_semaphore_id: 300,
            wait_value: 43,
        },
        VenusCommand::WaitForFences {
            device_id: 10,
            fence_id: 400,
        },
        VenusCommand::GetPhysicalDeviceProperties { phys_dev_id: 1 },
    ];
    let mut cmds_10k = Vec::with_capacity(10_000);
    for i in 0..10_000usize {
        cmds_10k.push(template_cmds[i % template_cmds.len()]);
    }

    let mut codec_times = Vec::new();
    let mut codec_allocs = 0usize;
    let mut codec_bytes = 0usize;
    for _ in 0..5 {
        let t0 = Instant::now();
        let ((wire, rep_wire, dec_len, rep_len), allocs, bytes) = measure_allocs(|| {
            let mut wire = Vec::new();
            for &cmd in &cmds_10k {
                encode_venus_command(&mut wire, VN_CMD_FLAG_GENERATE_REPLY, cmd);
            }
            let decoded = decode_venus_stream(&wire).unwrap();
            let mut rep_wire = Vec::new();
            for (i, env) in decoded.iter().enumerate() {
                match i % 4 {
                    0 => encode_venus_reply(&mut rep_wire, env.cmd_type, VkResult::Success, &[]),
                    1 => encode_venus_reply(
                        &mut rep_wire,
                        env.cmd_type,
                        VkResult::Success,
                        &[i as u32],
                    ),
                    2 => encode_venus_reply(
                        &mut rep_wire,
                        env.cmd_type,
                        VkResult::Success,
                        &[i as u32, (i as u32).wrapping_mul(3)],
                    ),
                    _ => encode_venus_reply(
                        &mut rep_wire,
                        env.cmd_type,
                        VkResult::Success,
                        &[VK_API_VERSION_1_2, 0x10DE, 0x1F10, 75, 16384],
                    ),
                }
            }
            let replies = decode_venus_replies(&rep_wire).unwrap();
            (wire, rep_wire, decoded.len(), replies.len())
        });
        let us = t0.elapsed().as_micros();
        assert_eq!(dec_len, 10_000);
        assert_eq!(rep_len, 10_000);
        assert_eq!(sha256_hex(&wire), GOLDEN_10K_CMD_SHA256);
        assert_eq!(sha256_hex(&rep_wire), GOLDEN_10K_REP_SHA256);
        codec_allocs = allocs;
        codec_bytes = bytes;
        codec_times.push(us);
    }
    codec_times.sort_unstable();
    println!(
        "[BENCH] venus_10k_codec_legacy median_us={} all_us={:?} allocs={} bytes={}",
        codec_times[2], codec_times, codec_allocs, codec_bytes
    );

    // ---- Bench B2: 10,000-command zero-alloc streaming Venus wire codec ----
    let cmd_wire_cap: usize = cmds_10k.iter().map(|&c| venus_command_encoded_len(c)).sum();
    let mut wire_buf = Vec::with_capacity(cmd_wire_cap);
    let mut rep_buf = Vec::with_capacity(10_000 * 32);
    let mut stream_times = Vec::new();
    let mut stream_allocs = 0usize;
    let mut stream_bytes = 0usize;
    for _ in 0..5 {
        let t0 = Instant::now();
        let ((dec_n, rep_n, word_sum), allocs, bytes) = measure_allocs(|| {
            wire_buf.clear();
            for &cmd in &cmds_10k {
                encode_venus_command(&mut wire_buf, VN_CMD_FLAG_GENERATE_REPLY, cmd);
            }
            rep_buf.clear();
            let mut idx = 0usize;
            let dec_n = decode_venus_stream_with(&wire_buf, |env| {
                match idx % 4 {
                    0 => encode_venus_reply(&mut rep_buf, env.cmd_type, VkResult::Success, &[]),
                    1 => encode_venus_reply(
                        &mut rep_buf,
                        env.cmd_type,
                        VkResult::Success,
                        &[idx as u32],
                    ),
                    2 => encode_venus_reply(
                        &mut rep_buf,
                        env.cmd_type,
                        VkResult::Success,
                        &[idx as u32, (idx as u32).wrapping_mul(3)],
                    ),
                    _ => encode_venus_reply(
                        &mut rep_buf,
                        env.cmd_type,
                        VkResult::Success,
                        &[VK_API_VERSION_1_2, 0x10DE, 0x1F10, 75, 16384],
                    ),
                }
                idx += 1;
                Ok(())
            })
            .unwrap();
            let mut word_sum = 0u64;
            let rep_n = decode_venus_replies_with(&rep_buf, |rep| {
                for w in rep.words() {
                    word_sum = word_sum.wrapping_add(u64::from(w));
                }
                Ok(())
            })
            .unwrap();
            (dec_n, rep_n, word_sum)
        });
        let us = t0.elapsed().as_micros();
        assert_eq!(dec_n, 10_000);
        assert_eq!(rep_n, 10_000);
        assert!(word_sum > 0);
        assert_eq!(sha256_hex(&wire_buf), GOLDEN_10K_CMD_SHA256);
        assert_eq!(sha256_hex(&rep_buf), GOLDEN_10K_REP_SHA256);
        assert_eq!(allocs, 0);
        assert_eq!(bytes, 0);
        stream_allocs = allocs;
        stream_bytes = bytes;
        stream_times.push(us);
    }
    stream_times.sort_unstable();
    println!(
        "[BENCH] venus_10k_codec_streaming median_us={} all_us={:?} allocs={} bytes={}",
        stream_times[2], stream_times, stream_allocs, stream_bytes
    );

    // ---- Bench C: 5,000-frame execute_venus_session vs execute_venus_session_into ----
    let props = PhysicalDeviceProperties::turing_tu106m(32 << 20, 32 << 20);
    let mut setup_stream = Vec::new();
    for cmd in [
        VenusCommand::CreateInstance {
            instance_id: 1,
            api_version: VK_API_VERSION_1_2,
        },
        VenusCommand::CreateDevice {
            phys_dev_id: 1,
            device_id: 10,
        },
        VenusCommand::CreateSemaphore {
            device_id: 10,
            semaphore_id: 20,
            initial_value: 0,
        },
        VenusCommand::CreateFence {
            device_id: 10,
            fence_id: 21,
            signaled: false,
        },
        VenusCommand::CreateSwapchainKhr {
            device_id: 10,
            swapchain_id: 30,
            width: 128,
            height: 128,
            format: VkFormat::R8G8B8A8Unorm as u32,
            image_count: 3,
        },
    ] {
        encode_venus_command(&mut setup_stream, VN_CMD_FLAG_GENERATE_REPLY, cmd);
    }
    for i in 0..64u64 {
        encode_venus_command(
            &mut setup_stream,
            0,
            VenusCommand::AllocateMemory {
                device_id: 10,
                memory_id: 1000 + i,
                size_bytes: 8192,
                memory_type_index: 0,
            },
        );
        encode_venus_command(
            &mut setup_stream,
            0,
            VenusCommand::CreateBuffer {
                device_id: 10,
                buffer_id: 2000 + i,
                size_bytes: 4096,
                usage: VK_BUFFER_USAGE_VERTEX_BUFFER,
            },
        );
        encode_venus_command(
            &mut setup_stream,
            0,
            VenusCommand::BindBufferMemory {
                device_id: 10,
                buffer_id: 2000 + i,
                memory_id: 1000 + i,
                offset: 0,
            },
        );
    }

    let mut frame_streams: Vec<Vec<u8>> = Vec::with_capacity(5_000);
    for frame in 1u64..=5_000 {
        let mut s = Vec::with_capacity(256);
        let tmp_mem = 10_000 + (frame % 16);
        let tmp_buf = 20_000 + (frame % 16);
        for cmd in [
            VenusCommand::AllocateMemory {
                device_id: 10,
                memory_id: tmp_mem,
                size_bytes: 4096,
                memory_type_index: 0,
            },
            VenusCommand::CreateBuffer {
                device_id: 10,
                buffer_id: tmp_buf,
                size_bytes: 2048,
                usage: VK_BUFFER_USAGE_TRANSFER_SRC,
            },
            VenusCommand::BindBufferMemory {
                device_id: 10,
                buffer_id: tmp_buf,
                memory_id: tmp_mem,
                offset: 0,
            },
            VenusCommand::AcquireNextImageKhr {
                device_id: 10,
                swapchain_id: 30,
                signal_semaphore_id: 0,
                signal_fence_id: 0,
            },
            VenusCommand::QueueSubmit {
                queue_id: 1,
                fence_id: 21,
                signal_semaphore_id: 20,
                signal_value: frame,
            },
            VenusCommand::WaitForFences {
                device_id: 10,
                fence_id: 21,
            },
            VenusCommand::QueuePresentKhr {
                queue_id: 1,
                swapchain_id: 30,
                image_index: ((frame - 1) % 3) as u32,
                wait_semaphore_id: 20,
                wait_value: frame,
            },
            VenusCommand::GetPhysicalDeviceProperties { phys_dev_id: 1 },
            VenusCommand::DestroyBuffer {
                device_id: 10,
                buffer_id: tmp_buf,
            },
            VenusCommand::FreeMemory {
                device_id: 10,
                memory_id: tmp_mem,
            },
        ] {
            encode_venus_command(&mut s, VN_CMD_FLAG_GENERATE_REPLY, cmd);
        }
        frame_streams.push(s);
    }

    // Legacy allocating `execute_venus_session`
    let mut sess_times = Vec::new();
    let mut sess_allocs = 0usize;
    let mut sess_bytes = 0usize;
    for _ in 0..5 {
        let mut state = VulkanDeviceState::new();
        let mut vram = VramSlab::new(0x1_0000_0000, 32 << 20);
        let mut session = VenusSession::new();
        let mut backend = BenchBackend {
            vram: &mut vram,
            presents: 0,
        };
        execute_venus_session(
            &props,
            &mut state,
            &mut session,
            &setup_stream,
            &mut backend,
        )
        .unwrap();

        let mut all_replies = Vec::with_capacity(5_000 * 256);
        let t0 = Instant::now();
        let (total_cmds, allocs, bytes) = measure_allocs(|| {
            let mut total = 0usize;
            for stream in &frame_streams {
                let (n, rep) =
                    execute_venus_session(&props, &mut state, &mut session, stream, &mut backend)
                        .unwrap();
                total += n;
                all_replies.extend_from_slice(&rep);
            }
            total
        });
        let us = t0.elapsed().as_micros();
        assert_eq!(total_cmds, 50_000);
        assert_eq!(backend.presents, 5_000);
        assert_eq!(sha256_hex(&all_replies), GOLDEN_5K_SESSION_SHA256);
        sess_allocs = allocs;
        sess_bytes = bytes;
        sess_times.push(us);
        teardown_venus_session(&mut state, &mut session, &mut backend);
        assert_eq!(state.live_object_count(), 0);
        assert_eq!(vram.used_bytes(), 0);
    }
    sess_times.sort_unstable();
    println!(
        "[BENCH] venus_session_5k_legacy median_us={} all_us={:?} allocs={} bytes={}",
        sess_times[2], sess_times, sess_allocs, sess_bytes
    );

    // Zero-alloc buffer-reusing `execute_venus_session_into`
    let mut into_times = Vec::new();
    let mut into_allocs = 0usize;
    let mut into_bytes = 0usize;
    for _ in 0..5 {
        let mut state = VulkanDeviceState::new();
        let mut vram = VramSlab::new(0x1_0000_0000, 32 << 20);
        let mut session = VenusSession::new();
        let mut backend = BenchBackend {
            vram: &mut vram,
            presents: 0,
        };
        execute_venus_session(
            &props,
            &mut state,
            &mut session,
            &setup_stream,
            &mut backend,
        )
        .unwrap();

        // Prime 1 transient buffer/memory cycle so free_list capacity is warm.
        let mut prime = Vec::new();
        for cmd in [
            VenusCommand::AllocateMemory {
                device_id: 10,
                memory_id: 99_999,
                size_bytes: 4096,
                memory_type_index: 0,
            },
            VenusCommand::CreateBuffer {
                device_id: 10,
                buffer_id: 99_998,
                size_bytes: 2048,
                usage: VK_BUFFER_USAGE_TRANSFER_SRC,
            },
            VenusCommand::DestroyBuffer {
                device_id: 10,
                buffer_id: 99_998,
            },
            VenusCommand::FreeMemory {
                device_id: 10,
                memory_id: 99_999,
            },
        ] {
            encode_venus_command(&mut prime, 0, cmd);
        }
        let mut reply_buf = Vec::with_capacity(512);
        execute_venus_session_into(
            &props,
            &mut state,
            &mut session,
            &prime,
            &mut backend,
            &mut reply_buf,
        )
        .unwrap();

        let mut all_replies = Vec::with_capacity(5_000 * 256);
        let t0 = Instant::now();
        let (total_cmds, allocs, bytes) = measure_allocs(|| {
            let mut total = 0usize;
            for stream in &frame_streams {
                total += execute_venus_session_into(
                    &props,
                    &mut state,
                    &mut session,
                    stream,
                    &mut backend,
                    &mut reply_buf,
                )
                .unwrap();
                all_replies.extend_from_slice(&reply_buf);
            }
            total
        });
        let us = t0.elapsed().as_micros();
        assert_eq!(total_cmds, 50_000);
        assert_eq!(backend.presents, 5_000);
        assert_eq!(sha256_hex(&all_replies), GOLDEN_5K_SESSION_SHA256);
        assert_eq!(allocs, 0);
        assert_eq!(bytes, 0);
        into_allocs = allocs;
        into_bytes = bytes;
        into_times.push(us);
        teardown_venus_session(&mut state, &mut session, &mut backend);
        assert_eq!(state.live_object_count(), 0);
        assert_eq!(vram.used_bytes(), 0);
    }
    into_times.sort_unstable();
    println!(
        "[BENCH] venus_session_5k_into median_us={} all_us={:?} allocs={} bytes={}",
        into_times[2], into_times, into_allocs, into_bytes
    );
}
