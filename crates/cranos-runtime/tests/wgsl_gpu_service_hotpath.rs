use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::atomic::AtomicU32;
use std::time::Instant;

use cranos_runtime::card_link::{CardAnswer, CardError, CardLink, MemoryKind, OPEN_BYTES, PageOp};
use cranos_runtime::gpu_protocol::{
    Frame, FrameHeader, FrameRef, HEADER_BYTES, Opcode, ServiceBackingRegions, WireStatus,
};
use cranos_runtime::gpu_service::{
    BLOB_PAGE_SIZE, BlobCacheMode, BlobMapping, BlobQuarantineReason, BlobSpec, BlobUnmap,
    ClientGrant, GpuServiceBroker, HOST_CARD_GEN, MAX_BLOBS_PER_CLIENT, MAX_CONTEXTS_PER_CLIENT,
    PresentSurface, QuarantinedSlab, RevocationId, ShmWindow, VIRTIO_GPU_CAPSET_VENUS,
};
use cranos_runtime::shader_handles::wgsl_source_hash;
use cranos_runtime::wgsl_pipeline::{
    MAX_JSON_REQUEST_BYTES, ParsedWgslHttpInput, SPIRV_EXECUTION_MODEL_FRAGMENT,
    SPIRV_EXECUTION_MODEL_VERTEX, SPIRV_MAGIC, SPIRV_OP_CAPABILITY, SPIRV_OP_ENTRY_POINT,
    ShaderCompilePolicy, ShaderStage, WgslCompileRequest, json_escape, json_escape_into,
    parse_compile_wgsl_http_input, parse_compile_wgsl_http_input_into, validate_spirv_binary,
    validate_wgsl_request, validate_wgsl_source,
};

struct CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACKING.try_with(|t| {
            if t.get() {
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
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACKING.with(|t| t.set(true));
    let out = f();
    TRACKING.with(|t| t.set(false));
    let count = ALLOC_COUNT.with(Cell::get);
    let bytes = ALLOC_BYTES.with(Cell::get);
    (out, count, bytes)
}

fn build_realistic_spirv(extra_nops: usize) -> Vec<u8> {
    let mut words = vec![SPIRV_MAGIC, 0x0001_0300, 0x0001_0000, 128, 0];
    for cap in [1u32, 0u32, 50u32] {
        words.push((2u32 << 16) | u32::from(SPIRV_OP_CAPABILITY));
        words.push(cap);
    }
    for (model, fn_id, name) in [
        (SPIRV_EXECUTION_MODEL_VERTEX, 4u32, "vs_main"),
        (SPIRV_EXECUTION_MODEL_FRAGMENT, 7u32, "fs_backdrop_main"),
    ] {
        let mut nb = name.as_bytes().to_vec();
        nb.push(0);
        while !nb.len().is_multiple_of(4) {
            nb.push(0);
        }
        let wc = (3 + nb.len() / 4) as u32;
        words.push((wc << 16) | u32::from(SPIRV_OP_ENTRY_POINT));
        words.push(model);
        words.push(fn_id);
        for chunk in nb.as_chunks::<4>().0 {
            words.push(u32::from_le_bytes(*chunk));
        }
    }
    for i in 0..extra_nops {
        let op = 43u32;
        words.push((4u32 << 16) | op);
        words.push(2);
        words.push(10 + (i as u32 % 100));
        words.push(i as u32);
    }
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

fn build_realistic_wgsl_json() -> (String, String) {
    let mut wgsl = String::from(
        "@group(0) @binding(0) var<uniform> params: vec4<f32>;\n\
         @fragment fn fs_backdrop_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {\n\
         var acc = vec4<f32>(uv, 0.0, 1.0);\n",
    );
    for i in 0..36 {
        wgsl.push_str(&format!(
            "  acc = acc + params * vec4<f32>(0.01 * {i}.0, 0.02, 0.03, 1.0); // \"step {i}\"\n"
        ));
    }
    wgsl.push_str("  return acc;\n}\n");
    let escaped = json_escape(&wgsl);
    let json = format!(
        "{{\
        \"debug_meta\":{{\"app\":\"cranpose\",\"nested\":[1,2,{{\"k\":\"v \\\"q\\\"\"}}]}},\
        \"wgsl\":\"{escaped}\",\
        \"surface_id\":42,\
        \"stage\":\"fragment\",\
        \"entry\":\"fs_backdrop_main\",\
        \"sm\":75,\
        \"policy\":\"restricted\"\
        }}"
    );
    (wgsl, json)
}

#[repr(C, align(4096))]
struct Page([AtomicU32; 1024]);

fn words(numbers: &[u64]) -> Vec<u8> {
    numbers.iter().flat_map(|n| n.to_le_bytes()).collect()
}

fn pages_payload(first: u64, count: u64) -> [u64; 4] {
    [count * 4096, 1 | (1 << 32), first, count]
}

fn open_answer(tokens: u64, address: u64, flags: u64, first: u64, count: u64) -> Vec<u8> {
    words(
        &[
            &[tokens, address, flags],
            pages_payload(first, count).as_slice(),
        ]
        .concat(),
    )
}

fn share_answer(id: u64, address: u64, first: u64, count: u64) -> Vec<u8> {
    words(&[&[id, address], pages_payload(first, count).as_slice()].concat())
}

#[test]
fn wgsl_pipeline_bit_exact_json_query_spirv_and_escape_parity() {
    // 1. Source hash parity across ASCII, UTF-8, NUL, and whitespace edge cases.
    let samples = [
        "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }",
        "// unicode: café 日本語 🚀\n@vertex fn vs_0() {}",
        "  @compute @workgroup_size(8) fn cs() {}  ",
    ];
    for s in samples {
        assert_eq!(validate_wgsl_source(s).unwrap(), wgsl_source_hash(s));
    }
    assert_eq!(
        validate_wgsl_source(" \t\r\n ").unwrap_err().code(),
        "wgsl_empty"
    );
    assert_eq!(
        validate_wgsl_source("\0").unwrap_err().code(),
        "wgsl_nul_byte"
    );
    assert_eq!(
        validate_wgsl_source("fn a() {}\0").unwrap_err().code(),
        "wgsl_nul_byte"
    );

    // 2. JSON field precedence: wgsl wins over source even when source appears first;
    //    duplicate keys use first occurrence; escaped keys & surrogate pairs decode identically.
    let body = r#"{
        "ignored": [1, {"brace": "} \" \\"}, [2, 3]],
        "source": "from_source",
        "sur\u0066ace_id": "0x2A",
        "surface_id": 999,
        "stage": "frag",
        "stage": "vertex",
        "entry": "fs_\u006dain",
        "sm": null,
        "policy": "backdrop",
        "wgsl": "line1\n\"quoted\"\t\\slash\/\b\f\uD83D\uDE00"
    }"#;
    let parsed = parse_compile_wgsl_http_input("/gpu/compile_wgsl", body).unwrap();
    assert_eq!(parsed.surface_id, 0x2A);
    assert_eq!(parsed.stage, "frag");
    assert_eq!(parsed.entry, "fs_main");
    assert_eq!(parsed.sm, None);
    assert_eq!(parsed.policy, ShaderCompilePolicy::Restricted);
    assert_eq!(parsed.wgsl, "line1\n\"quoted\"\t\\slash/\x08\x0c😀");

    // Verify parse_compile_wgsl_http_input_into matches parse_compile_wgsl_http_input identically.
    let mut reused = ParsedWgslHttpInput {
        surface_id: 999,
        wgsl: String::from("stale"),
        stage: String::from("stale"),
        entry: String::from("stale"),
        sm: Some(89),
        policy: ShaderCompilePolicy::Standard,
    };
    parse_compile_wgsl_http_input_into("/gpu/compile_wgsl", body, &mut reused).unwrap();
    assert_eq!(reused, parsed);

    // Fallback to "source" when "wgsl" is absent + query param overrides + URL decoding.
    let src_only = r#"{"surface_id":7,"source":"fn s() {}","sm":"86","policy":null}"#;
    let p_src = parse_compile_wgsl_http_input(
        "/gpu/compile_wgsl?stage=vs&entry=my%5Fentry&policy=standard",
        src_only,
    )
    .unwrap();
    assert_eq!(p_src.surface_id, 7);
    assert_eq!(p_src.stage, "vs");
    assert_eq!(p_src.entry, "my_entry");
    assert_eq!(p_src.sm, Some(86));
    assert_eq!(p_src.policy, ShaderCompilePolicy::Standard);
    assert_eq!(p_src.wgsl, "fn s() {}");

    // 3. Fail-closed JSON rejections.
    let bad_jsons = [
        (
            "{\"surface_id\":1,\"wgsl\":\"x\"} trailing",
            "invalid_request",
        ),
        ("{unquoted:1}", "invalid_request"),
        ("{\"surface_id\" 1}", "invalid_request"),
        ("{\"surface_id\":1,\"wgsl\":\"bad\\x\"}", "invalid_request"),
        ("{\"surface_id\":1,\"wgsl\":\"\\uD83D\"}", "invalid_request"),
        (
            "{\"surface_id\":1,\"wgsl\":\"\\uD83D\\u0041\"}",
            "invalid_request",
        ),
        ("{\"surface_id\":1,\"wgsl\":123}", "invalid_request"),
        ("{\"surface_id\":[1],\"wgsl\":\"x\"}", "invalid_request"),
        (
            "{\"surface_id\":1,\"stage\":9,\"wgsl\":\"x\"}",
            "invalid_request",
        ),
        (
            "{\"surface_id\":1,\"entry\":9,\"wgsl\":\"x\"}",
            "invalid_request",
        ),
        (
            "{\"surface_id\":1,\"sm\":{},\"wgsl\":\"x\"}",
            "invalid_request",
        ),
        (
            "{\"surface_id\":1,\"policy\":9,\"wgsl\":\"x\"}",
            "invalid_request",
        ),
        ("{\"a\":[{]}", "invalid_request"),
    ];
    for (bad, expected_code) in bad_jsons {
        let err = parse_compile_wgsl_http_input("/gpu/compile_wgsl", bad).unwrap_err();
        assert_eq!(err.code(), expected_code, "input: {bad}");
    }
    let oversized_json = format!(
        "{{\"surface_id\":1,\"wgsl\":\"{}\"}}",
        "a".repeat(MAX_JSON_REQUEST_BYTES)
    );
    assert_eq!(
        parse_compile_wgsl_http_input("/gpu/compile_wgsl", &oversized_json)
            .unwrap_err()
            .code(),
        "wgsl_too_large"
    );

    // 4. json_escape / json_escape_into exact parity over all ASCII 0..128 + UTF-8.
    let mut all_ascii = String::new();
    for b in 0u8..128u8 {
        all_ascii.push(b as char);
    }
    all_ascii.push_str("café 🚀");
    let escaped = json_escape(&all_ascii);
    let mut into_buf = String::from("prefix:");
    json_escape_into(&all_ascii, &mut into_buf);
    assert_eq!(&into_buf["prefix:".len()..], escaped.as_str());
    assert!(escaped.contains("\\u0000"));
    assert!(escaped.contains("\\u001f"));
    assert!(escaped.contains("\\\""));
    assert!(escaped.contains("\\\\"));
    assert!(escaped.contains("\\n"));
    assert!(escaped.contains("\\r"));
    assert!(escaped.contains("\\t"));

    // 5. write_http_422_json_into exact byte parity with to_http_422_json.
    let spirv = build_realistic_spirv(16);
    let err = validate_spirv_binary(
        &spirv,
        Some(ShaderStage::Compute),
        Some("bad\"entry\\name\n"),
        ShaderCompilePolicy::Restricted,
    )
    .unwrap_err();
    let owned = err.to_http_422_json();
    let mut reuse = String::from("dirty");
    err.write_http_422_json_into(&mut reuse);
    assert_eq!(reuse, owned);
}

// Simple brute-force reference oracle for differential verification of GpuServiceBroker.
struct OracleBlob {
    resource_id: u32,
    context_id: u32,
    guest_offset: u64,
    service_offset: u64,
    size: u64,
    mapped_after_fence: u64,
}

struct OracleClient {
    grant: ClientGrant,
    shm: ShmWindow,
    quota_bytes: u64,
    used_bytes: u64,
    contexts: Vec<u32>,
    blobs: Vec<OracleBlob>,
    last_fence: u64,
}

struct OraclePending {
    revocation_id: RevocationId,
    grant: ClientGrant,
    guest_range: Range<u64>,
    service_range: Range<u64>,
}

struct OracleBroker {
    max_clients: usize,
    slab_bytes: u64,
    service_generation: u64,
    next_client_generation: u64,
    next_revocation_id: u64,
    clients: Vec<OracleClient>,
    pending: Vec<OraclePending>,
    quarantined: Vec<QuarantinedSlab>,
}

fn overlaps(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

impl OracleBroker {
    fn new(slab_bytes: u64, max_clients: usize) -> Self {
        Self {
            max_clients,
            slab_bytes,
            service_generation: 1,
            next_client_generation: 1,
            next_revocation_id: 1,
            clients: Vec::new(),
            pending: Vec::new(),
            quarantined: Vec::new(),
        }
    }

    fn register_client(&mut self, shm: ShmWindow, quota: u64) -> Result<ClientGrant, ()> {
        if self.clients.len() >= self.max_clients
            || quota == 0
            || !quota.is_multiple_of(BLOB_PAGE_SIZE)
            || quota > shm.len
            || quota > self.slab_bytes
        {
            return Err(());
        }
        let cg = self.next_client_generation;
        self.next_client_generation += 1;
        let grant = ClientGrant {
            service_generation: self.service_generation,
            client_generation: cg,
        };
        self.clients.push(OracleClient {
            grant,
            shm,
            quota_bytes: quota,
            used_bytes: 0,
            contexts: Vec::new(),
            blobs: Vec::new(),
            last_fence: 0,
        });
        Ok(grant)
    }

    fn client_mut(&mut self, grant: ClientGrant) -> Result<&mut OracleClient, ()> {
        if grant.service_generation != self.service_generation {
            return Err(());
        }
        self.clients.iter_mut().find(|c| c.grant == grant).ok_or(())
    }

    fn create_ctx(&mut self, grant: ClientGrant, ctx: u32, cap: u32) -> Result<(), ()> {
        if cap != VIRTIO_GPU_CAPSET_VENUS || ctx == 0 {
            return Err(());
        }
        let c = self.client_mut(grant)?;
        if c.contexts.len() >= MAX_CONTEXTS_PER_CLIENT || c.contexts.contains(&ctx) {
            return Err(());
        }
        c.contexts.push(ctx);
        Ok(())
    }

    fn destroy_ctx(&mut self, grant: ClientGrant, ctx: u32) -> Result<(), ()> {
        let c = self.client_mut(grant)?;
        if c.blobs.iter().any(|b| b.context_id == ctx) {
            return Err(());
        }
        let pos = c.contexts.iter().position(|&x| x == ctx).ok_or(())?;
        c.contexts.swap_remove(pos);
        Ok(())
    }

    fn map_blob(&mut self, grant: ClientGrant, spec: BlobSpec) -> Result<BlobMapping, ()> {
        if spec.resource_id == 0
            || spec.size == 0
            || !spec.size.is_multiple_of(BLOB_PAGE_SIZE)
            || !spec.guest_offset.is_multiple_of(BLOB_PAGE_SIZE)
            || !spec.service_offset.is_multiple_of(BLOB_PAGE_SIZE)
        {
            return Err(());
        }
        let ge = spec.guest_offset.checked_add(spec.size).ok_or(())?;
        let se = spec.service_offset.checked_add(spec.size).ok_or(())?;
        if se > self.slab_bytes {
            return Err(());
        }
        let gr = spec.guest_offset..ge;
        let sr = spec.service_offset..se;
        if self.clients.iter().any(|c| {
            c.blobs
                .iter()
                .any(|b| overlaps(&sr, &(b.service_offset..b.service_offset + b.size)))
        }) || self.pending.iter().any(|p| overlaps(&sr, &p.service_range))
            || self
                .quarantined
                .iter()
                .any(|q| overlaps(&sr, &(q.service_offset..q.service_offset + q.size)))
        {
            return Err(());
        }
        if self
            .pending
            .iter()
            .any(|p| p.grant == grant && overlaps(&gr, &p.guest_range))
            || self.quarantined.iter().any(|q| {
                q.grant == grant && overlaps(&gr, &(q.guest_offset..q.guest_offset + q.size))
            })
        {
            return Err(());
        }
        let c = self.client_mut(grant)?;
        if !c.contexts.contains(&spec.context_id)
            || c.blobs.len() >= MAX_BLOBS_PER_CLIENT
            || ge > c.shm.len
        {
            return Err(());
        }
        let new_used = c.used_bytes.checked_add(spec.size).ok_or(())?;
        if new_used > c.quota_bytes
            || c.blobs.iter().any(|b| b.resource_id == spec.resource_id)
            || c.blobs
                .iter()
                .any(|b| overlaps(&gr, &(b.guest_offset..b.guest_offset + b.size)))
        {
            return Err(());
        }
        let guest_gpa = c.shm.guest_base.checked_add(spec.guest_offset).ok_or(())?;
        let mapped_after_fence = c.last_fence;
        c.used_bytes = new_used;
        c.blobs.push(OracleBlob {
            resource_id: spec.resource_id,
            context_id: spec.context_id,
            guest_offset: spec.guest_offset,
            service_offset: spec.service_offset,
            size: spec.size,
            mapped_after_fence,
        });
        Ok(BlobMapping {
            grant,
            resource_id: spec.resource_id,
            guest_gpa,
            guest_offset: spec.guest_offset,
            service_offset: spec.service_offset,
            size: spec.size,
            cache_mode: spec.cache_mode,
        })
    }

    fn unmap_blob(&mut self, grant: ClientGrant, rid: u32) -> Result<BlobUnmap, ()> {
        let c = self.client_mut(grant)?;
        let pos = c
            .blobs
            .iter()
            .position(|b| b.resource_id == rid)
            .ok_or(())?;
        let b = c.blobs.swap_remove(pos);
        c.used_bytes -= b.size;
        let guest_gpa = c.shm.guest_base + b.guest_offset;
        let rev_id = RevocationId(self.next_revocation_id);
        self.next_revocation_id += 1;
        self.pending.push(OraclePending {
            revocation_id: rev_id,
            grant,
            guest_range: b.guest_offset..(b.guest_offset + b.size),
            service_range: b.service_offset..(b.service_offset + b.size),
        });
        Ok(BlobUnmap {
            revocation_id: rev_id,
            grant,
            resource_id: b.resource_id,
            guest_gpa,
            service_offset: b.service_offset,
            size: b.size,
        })
    }

    fn complete_fence(&mut self, grant: ClientGrant, fence: u64) -> Result<(), ()> {
        let c = self.client_mut(grant)?;
        if fence <= c.last_fence {
            return Err(());
        }
        c.last_fence = fence;
        Ok(())
    }

    fn export_present(
        &self,
        grant: ClientGrant,
        rid: u32,
        w: u32,
        h: u32,
        stride: u32,
        fence: u64,
    ) -> Result<PresentSurface, ()> {
        if w == 0 || h == 0 {
            return Err(());
        }
        let min_s = w.checked_mul(4).ok_or(())?;
        if stride < min_s {
            return Err(());
        }
        let frame_bytes = (stride as u64).checked_mul(h as u64).ok_or(())?;
        if grant.service_generation != self.service_generation {
            return Err(());
        }
        let c = self.clients.iter().find(|c| c.grant == grant).ok_or(())?;
        if fence == 0 || fence > c.last_fence {
            return Err(());
        }
        let b = c.blobs.iter().find(|b| b.resource_id == rid).ok_or(())?;
        if fence <= b.mapped_after_fence || frame_bytes > b.size {
            return Err(());
        }
        Ok(PresentSurface {
            grant,
            resource_id: rid,
            service_offset: b.service_offset,
            size: frame_bytes,
            width: w,
            height: h,
            stride,
            fence_id: fence,
        })
    }

    fn confirm(&mut self, rev: RevocationId) -> Result<(), ()> {
        let pos = self
            .pending
            .iter()
            .position(|p| p.revocation_id == rev)
            .ok_or(())?;
        self.pending.swap_remove(pos);
        Ok(())
    }

    fn quarantine(
        &mut self,
        rev: RevocationId,
        reason: BlobQuarantineReason,
    ) -> Result<QuarantinedSlab, ()> {
        let pos = self
            .pending
            .iter()
            .position(|p| p.revocation_id == rev)
            .ok_or(())?;
        let p = self.pending.swap_remove(pos);
        let q = QuarantinedSlab {
            grant: p.grant,
            guest_offset: p.guest_range.start,
            service_offset: p.service_range.start,
            size: p.service_range.end - p.service_range.start,
            reason,
        };
        self.quarantined.push(q);
        Ok(q)
    }

    fn revoke_client(&mut self, grant: ClientGrant) -> Result<Vec<BlobUnmap>, ()> {
        let pos = self
            .clients
            .iter()
            .position(|c| c.grant == grant)
            .ok_or(())?;
        let c = self.clients.swap_remove(pos);
        let mut out = Vec::with_capacity(c.blobs.len());
        for b in c.blobs {
            let rev = RevocationId(self.next_revocation_id);
            self.next_revocation_id += 1;
            self.pending.push(OraclePending {
                revocation_id: rev,
                grant: c.grant,
                guest_range: b.guest_offset..(b.guest_offset + b.size),
                service_range: b.service_offset..(b.service_offset + b.size),
            });
            out.push(BlobUnmap {
                revocation_id: rev,
                grant: c.grant,
                resource_id: b.resource_id,
                guest_gpa: c.shm.guest_base + b.guest_offset,
                service_offset: b.service_offset,
                size: b.size,
            });
        }
        Ok(out)
    }

    fn restart(&mut self) -> Vec<BlobUnmap> {
        self.service_generation += 1;
        let drained = std::mem::take(&mut self.clients);
        let mut out = Vec::new();
        for c in drained {
            for b in c.blobs {
                let rev = RevocationId(self.next_revocation_id);
                self.next_revocation_id += 1;
                self.pending.push(OraclePending {
                    revocation_id: rev,
                    grant: c.grant,
                    guest_range: b.guest_offset..(b.guest_offset + b.size),
                    service_range: b.service_offset..(b.service_offset + b.size),
                });
                out.push(BlobUnmap {
                    revocation_id: rev,
                    grant: c.grant,
                    resource_id: b.resource_id,
                    guest_gpa: c.shm.guest_base + b.guest_offset,
                    service_offset: b.service_offset,
                    size: b.size,
                });
            }
        }
        out
    }
}

#[test]
fn gpu_service_randomized_2000_step_oracle_parity() {
    let slab_bytes = 64 << 20;
    let shm = ShmWindow::new(0x1_0000_0000, 16 << 20).unwrap();
    let mut dut = GpuServiceBroker::new(slab_bytes, 4).unwrap();
    let mut oracle = OracleBroker::new(slab_bytes, 4);

    let mut known_grants: Vec<ClientGrant> = Vec::new();
    let mut known_revs: Vec<RevocationId> = Vec::new();
    let mut unmap_scratch: Vec<BlobUnmap> = Vec::new();
    let mut rng: u64 = 0x5EED_CAFE_1234_5678;
    let mut next_u64 = || {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        rng
    };

    for step in 0..2_000u64 {
        let op = next_u64() % 100;
        if known_grants.is_empty() || op < 8 {
            let quota = ((next_u64() % 4) + 1) * (4 << 20);
            let r_dut = dut.register_client(shm, quota);
            let r_ora = oracle.register_client(shm, quota);
            assert_eq!(r_dut.is_ok(), r_ora.is_ok(), "step {step} register");
            if let (Ok(gd), Ok(go)) = (r_dut, r_ora) {
                assert_eq!(gd, go);
                known_grants.push(gd);
            }
        } else if op < 18 {
            let g = known_grants[(next_u64() as usize) % known_grants.len()];
            let ctx = (next_u64() % 8) as u32;
            let cap = if next_u64().is_multiple_of(5) {
                1
            } else {
                VIRTIO_GPU_CAPSET_VENUS
            };
            assert_eq!(
                dut.create_venus_context(g, ctx, cap).is_ok(),
                oracle.create_ctx(g, ctx, cap).is_ok(),
                "step {step} create_ctx"
            );
        } else if op < 24 {
            let g = known_grants[(next_u64() as usize) % known_grants.len()];
            let ctx = ((next_u64() % 8) + 1) as u32;
            assert_eq!(
                dut.destroy_venus_context(g, ctx).is_ok(),
                oracle.destroy_ctx(g, ctx).is_ok(),
                "step {step} destroy_ctx"
            );
        } else if op < 58 {
            let g = known_grants[(next_u64() as usize) % known_grants.len()];
            let spec = BlobSpec {
                resource_id: (next_u64() % 32) as u32,
                context_id: ((next_u64() % 8) + 1) as u32,
                guest_offset: (next_u64() % 64) * (256 << 10),
                service_offset: (next_u64() % 256) * (256 << 10),
                size: ((next_u64() % 4) + 1) * (256 << 10),
                cache_mode: BlobCacheMode::WriteCombining,
            };
            let rd = dut.map_blob(g, spec);
            let ro = oracle.map_blob(g, spec);
            assert_eq!(rd.is_ok(), ro.is_ok(), "step {step} map_blob {spec:?}");
            if let (Ok(md), Ok(mo)) = (rd, ro) {
                assert_eq!(md, mo, "step {step} map_blob value");
            }
        } else if op < 72 {
            let g = known_grants[(next_u64() as usize) % known_grants.len()];
            let rid = ((next_u64() % 32) + 1) as u32;
            let rd = dut.unmap_blob(g, rid);
            let ro = oracle.unmap_blob(g, rid);
            assert_eq!(rd.is_ok(), ro.is_ok(), "step {step} unmap");
            if let (Ok(ud), Ok(uo)) = (rd, ro) {
                assert_eq!(ud, uo, "step {step} unmap value");
                known_revs.push(ud.revocation_id);
            }
        } else if op < 80 {
            let g = known_grants[(next_u64() as usize) % known_grants.len()];
            let fence = (next_u64() % 50) + 1;
            assert_eq!(
                dut.complete_fence(g, fence).is_ok(),
                oracle.complete_fence(g, fence).is_ok(),
                "step {step} fence"
            );
        } else if op < 88 {
            let g = known_grants[(next_u64() as usize) % known_grants.len()];
            let rid = ((next_u64() % 32) + 1) as u32;
            let fence = next_u64() % 55;
            let rd = dut.export_present_surface(g, rid, 64, 64, 256, fence);
            let ro = oracle.export_present(g, rid, 64, 64, 256, fence);
            assert_eq!(rd.is_ok(), ro.is_ok(), "step {step} present");
            if let (Ok(pd), Ok(po)) = (rd, ro) {
                assert_eq!(pd, po);
            }
        } else if op < 95 && !known_revs.is_empty() {
            let rev = known_revs[(next_u64() as usize) % known_revs.len()];
            if next_u64().is_multiple_of(8) {
                let rd = dut.quarantine_revocation(rev, BlobQuarantineReason::DmaDrainFailed);
                let ro = oracle.quarantine(rev, BlobQuarantineReason::DmaDrainFailed);
                assert_eq!(rd.is_ok(), ro.is_ok(), "step {step} quarantine");
                if let (Ok(qd), Ok(qo)) = (rd, ro) {
                    assert_eq!(qd, qo);
                }
            } else {
                assert_eq!(
                    dut.confirm_revocation_flushed(rev).is_ok(),
                    oracle.confirm(rev).is_ok(),
                    "step {step} confirm"
                );
            }
        } else if op < 98 {
            let g = known_grants[(next_u64() as usize) % known_grants.len()];
            let rd = dut.revoke_client_into(g, &mut unmap_scratch);
            let ro = oracle.revoke_client(g);
            assert_eq!(rd.is_ok(), ro.is_ok(), "step {step} revoke_client");
            if let Ok(mut uo) = ro {
                let mut ud = unmap_scratch.clone();
                ud.sort_by_key(|u| (u.resource_id, u.revocation_id.0));
                uo.sort_by_key(|u| (u.resource_id, u.revocation_id.0));
                assert_eq!(ud.len(), uo.len());
                for (a, b) in ud.iter().zip(uo.iter()) {
                    assert_eq!(
                        (
                            a.grant,
                            a.resource_id,
                            a.guest_gpa,
                            a.service_offset,
                            a.size
                        ),
                        (
                            b.grant,
                            b.resource_id,
                            b.guest_gpa,
                            b.service_offset,
                            b.size
                        )
                    );
                    known_revs.push(a.revocation_id);
                }
            }
        } else {
            dut.restart_service_into(&mut unmap_scratch).unwrap();
            let uo = oracle.restart();
            assert_eq!(unmap_scratch.len(), uo.len(), "step {step} restart len");
            for u in &unmap_scratch {
                known_revs.push(u.revocation_id);
            }
        }

        assert_eq!(dut.service_generation(), oracle.service_generation);
        assert_eq!(dut.active_client_count(), oracle.clients.len());
        assert_eq!(dut.pending_flush_count(), oracle.pending.len());
        assert_eq!(dut.quarantined_slabs(), oracle.quarantined.as_slice());
    }
}

#[test]
fn card_link_wire_and_lifecycle_parity() {
    let pages: Vec<Page> = (0..128)
        .map(|_| Page([const { AtomicU32::new(0) }; 1024]))
        .collect();
    let ram = pages.as_ptr() as u64;
    let regions = ServiceBackingRegions {
        service_ram_hpa: ram,
        service_ram_bytes: 128 * 4096,
        gpu_bar1: None,
    };

    // Compare legacy message() + handle(Frame) vs encode_message_into() + handle_ref(FrameRef)
    let mut legacy = CardLink::new();
    let mut fast = CardLink::new();
    legacy.attach(regions.clone());
    fast.attach(regions);

    // 1. Open wire bytes identical; short dst leaves message queued.
    legacy.open().unwrap();
    fast.open().unwrap();
    let leg_open = legacy.message().unwrap();
    let mut short_buf = [0u8; HEADER_BYTES - 1];
    assert!(fast.encode_message_into(&mut short_buf).is_none());
    assert!(fast.pending_message());
    let mut wire = [0u8; 64];
    let n = fast.encode_message_into(&mut wire).unwrap();
    assert_eq!(&wire[..n], leg_open.encode().unwrap().as_slice());

    let open_payload = open_answer(
        0x0001_0008_0001_0007,
        0x20_0000_0000,
        1,
        0,
        OPEN_BYTES / 4096,
    );
    let open_hdr = FrameHeader {
        opcode: Opcode::CardOpen,
        status_or_flags: WireStatus::Ok as u32,
        payload_len: open_payload.len() as u32,
        client_generation: HOST_CARD_GEN,
        seq: leg_open.header.seq,
    };
    let mut leg_res = Vec::new();
    let mut fast_res = Vec::new();
    legacy
        .handle(
            Frame {
                header: open_hdr,
                payload: open_payload.clone(),
            },
            |op| {
                if let PageOp::Reserve(id, _) = op {
                    leg_res.push(id);
                }
                Ok(())
            },
        )
        .unwrap();
    fast.handle_ref(
        FrameRef {
            header: open_hdr,
            payload: &open_payload,
        },
        |op| {
            if let PageOp::Reserve(id, _) = op {
                fast_res.push(id);
            }
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(leg_res, fast_res);
    let _leg_card = legacy.answer().unwrap().unwrap();
    let _fast_card = fast.answer().unwrap().unwrap();

    // 2. Take(Card), Take(Window), Take(Shared), Give wire bytes & write_message_to_deque parity.
    for (kind, bytes, id) in [
        (MemoryKind::Card, 5000u64, 11u32),
        (MemoryKind::Window, 4 << 20, 12u32),
        (MemoryKind::Shared, 4096u64, 13u32),
    ] {
        legacy.take(kind, bytes).unwrap();
        fast.take(kind, bytes).unwrap();
        let lf = legacy.message().unwrap();
        let mut dq = VecDeque::new();
        assert!(fast.write_message_to_deque(&mut dq));
        let fast_bytes: Vec<u8> = dq.into_iter().collect();
        assert_eq!(fast_bytes, lf.encode().unwrap());

        let payload = if kind == MemoryKind::Shared {
            share_answer(id as u64, 0x22_0000_0000 + (id as u64) * 4096, 100, 1)
        } else {
            words(&[id as u64, 0x21_0000_0000 + (id as u64) * (4 << 20)])
        };
        let hdr = FrameHeader {
            opcode: Opcode::CardTake,
            status_or_flags: WireStatus::Ok as u32,
            payload_len: payload.len() as u32,
            client_generation: HOST_CARD_GEN,
            seq: lf.header.seq,
        };
        legacy
            .handle(
                Frame {
                    header: hdr,
                    payload: payload.clone(),
                },
                |_| Ok(()),
            )
            .unwrap();
        fast.handle_ref(
            FrameRef {
                header: hdr,
                payload: &payload,
            },
            |_| Ok(()),
        )
        .unwrap();
        let _ = legacy.answer().unwrap().unwrap();
        let _ = fast.answer().unwrap().unwrap();

        // Give back
        legacy.give(id).unwrap();
        fast.give(id).unwrap();
        let lg = legacy.message().unwrap();
        let gn = fast.encode_message_into(&mut wire).unwrap();
        assert_eq!(&wire[..gn], lg.encode().unwrap().as_slice());

        let ghdr = FrameHeader {
            opcode: Opcode::CardGive,
            status_or_flags: WireStatus::Ok as u32,
            payload_len: 0,
            client_generation: HOST_CARD_GEN,
            seq: lg.header.seq,
        };
        let mut leg_rel = Vec::new();
        let mut fast_rel = Vec::new();
        legacy
            .handle(
                Frame {
                    header: ghdr,
                    payload: Vec::new(),
                },
                |op| {
                    if let PageOp::Release(r) = op {
                        leg_rel.push(r);
                    }
                    Ok(())
                },
            )
            .unwrap();
        fast.handle_ref(
            FrameRef {
                header: ghdr,
                payload: &[],
            },
            |op| {
                if let PageOp::Release(r) = op {
                    fast_rel.push(r);
                }
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(leg_rel, fast_rel);
        assert!(matches!(legacy.answer(), Some(Ok(CardAnswer::Given))));
        assert!(matches!(fast.answer(), Some(Ok(CardAnswer::Given))));
        assert_eq!(fast.give(id), Err(CardError::Lost));
    }

    // 3. service_dead_into drains live SharedMemory cleanly.
    let mut dead_out = Vec::with_capacity(4);
    fast.service_dead_into(&mut dead_out);
    assert_eq!(dead_out.len(), 1);
    assert!(fast.is_closed() && fast.is_lost());
    drop(pages);
}

#[test]
fn steady_state_zero_allocation_proofs() {
    // 1. wgsl_pipeline: 10,000 cycles with 0 allocations.
    let (wgsl, json) = build_realistic_wgsl_json();
    let spirv = build_realistic_spirv(64);
    let err_sample = validate_spirv_binary(
        &spirv,
        Some(ShaderStage::Compute),
        Some("missing_entry"),
        ShaderCompilePolicy::Restricted,
    )
    .unwrap_err();
    let mut parsed_buf = ParsedWgslHttpInput {
        surface_id: 0,
        wgsl: String::with_capacity(wgsl.len() + 64),
        stage: String::with_capacity(32),
        entry: String::with_capacity(64),
        sm: None,
        policy: ShaderCompilePolicy::Standard,
    };
    let mut esc_buf = String::with_capacity(wgsl.len() * 2);
    let mut err_buf = String::with_capacity(256);

    // Warm up once
    parse_compile_wgsl_http_input_into("/gpu/compile_wgsl", &json, &mut parsed_buf).unwrap();
    json_escape_into(&parsed_buf.wgsl, &mut esc_buf);
    err_sample.write_http_422_json_into(&mut err_buf);

    let (wgsl_sum, wgsl_allocs, wgsl_bytes) = measure_allocs(|| {
        let mut acc = 0u64;
        for _ in 0..10_000 {
            parse_compile_wgsl_http_input_into("/gpu/compile_wgsl", &json, &mut parsed_buf)
                .unwrap();
            let req = validate_wgsl_request(
                WgslCompileRequest {
                    surface_id: parsed_buf.surface_id,
                    source: &parsed_buf.wgsl,
                    stage: &parsed_buf.stage,
                    entry: &parsed_buf.entry,
                    requested_sm: parsed_buf.sm,
                    policy: parsed_buf.policy,
                },
                Some(75),
            )
            .unwrap();
            let info = validate_spirv_binary(&spirv, Some(req.stage), Some(req.entry), req.policy)
                .unwrap();
            esc_buf.clear();
            json_escape_into(&parsed_buf.wgsl, &mut esc_buf);
            err_sample.write_http_422_json_into(&mut err_buf);
            acc = acc
                .wrapping_add(req.wgsl_hash)
                .wrapping_add(info.word_count as u64)
                .wrapping_add(esc_buf.len() as u64)
                .wrapping_add(err_buf.len() as u64);
        }
        acc
    });
    assert_ne!(wgsl_sum, 0);
    assert_eq!(
        (wgsl_allocs, wgsl_bytes),
        (0, 0),
        "wgsl_pipeline steady-state allocated {wgsl_allocs} times ({wgsl_bytes} B)"
    );

    // 2. gpu_service::GpuServiceBroker: 10,000 cycles with 512 live blobs -> 0 allocations.
    let mut broker = GpuServiceBroker::new(4096 << 20, 8).unwrap();
    let shm = ShmWindow::new(0x1_0000_0000, 512 << 20).unwrap();
    let mut grants = Vec::new();
    for c in 0..4u64 {
        let g = broker.register_client(shm, 512 << 20).unwrap();
        for ctx in 1..=8u32 {
            broker
                .create_venus_context(g, ctx, VIRTIO_GPU_CAPSET_VENUS)
                .unwrap();
        }
        let base_svc = c * (512 << 20);
        for b in 0..128u32 {
            let off = (b as u64) * (2 << 20);
            broker
                .map_blob(
                    g,
                    BlobSpec {
                        resource_id: b + 1,
                        context_id: (b % 8) + 1,
                        guest_offset: off,
                        service_offset: base_svc + off,
                        size: 1 << 20,
                        cache_mode: BlobCacheMode::WriteCombining,
                    },
                )
                .unwrap();
        }
        broker.complete_fence(g, 1).unwrap();
        grants.push(g);
    }
    // Warm one unmap+confirm+remap per client so pending/freelist pools reach steady capacity.
    for (ci, &g) in grants.iter().enumerate() {
        let base_svc = (ci as u64) * (512 << 20);
        let u = broker.unmap_blob(g, 1).unwrap();
        broker.confirm_revocation_flushed(u.revocation_id).unwrap();
        broker
            .map_blob(
                g,
                BlobSpec {
                    resource_id: 1,
                    context_id: 1,
                    guest_offset: 0,
                    service_offset: base_svc,
                    size: 1 << 20,
                    cache_mode: BlobCacheMode::WriteCombining,
                },
            )
            .unwrap();
    }

    let mut fences = [1u64; 4];
    let (gpu_sum, gpu_allocs, gpu_bytes) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..10_000u64 {
            let ci = (i as usize) & 3;
            let g = grants[ci];
            let rid = ((i as u32) & 127) + 1;
            let off = ((rid - 1) as u64) * (2 << 20);
            let base_svc = (ci as u64) * (512 << 20);
            fences[ci] += 1;
            broker.complete_fence(g, fences[ci]).unwrap();
            let p = broker
                .export_present_surface(g, rid, 512, 256, 512 * 4, fences[ci])
                .unwrap();
            let u = broker.unmap_blob(g, rid).unwrap();
            broker.confirm_revocation_flushed(u.revocation_id).unwrap();
            let m = broker
                .map_blob(
                    g,
                    BlobSpec {
                        resource_id: rid,
                        context_id: ((rid - 1) % 8) + 1,
                        guest_offset: off,
                        service_offset: base_svc + off,
                        size: 1 << 20,
                        cache_mode: BlobCacheMode::WriteCombining,
                    },
                )
                .unwrap();
            acc = acc.wrapping_add(p.service_offset).wrapping_add(m.guest_gpa);
        }
        acc
    });
    assert_ne!(gpu_sum, 0);
    assert_eq!(
        (gpu_allocs, gpu_bytes),
        (0, 0),
        "GpuServiceBroker steady-state allocated {gpu_allocs} times ({gpu_bytes} B)"
    );

    // 3. card_link::CardLink: 10,000 take/give cycles with 235 live Card allocs -> 0 allocations.
    let pages: Vec<Page> = (0..128)
        .map(|_| Page([const { AtomicU32::new(0) }; 1024]))
        .collect();
    let ram = pages.as_ptr() as u64;
    let regions = ServiceBackingRegions {
        service_ram_hpa: ram,
        service_ram_bytes: 128 * 4096,
        gpu_bar1: None,
    };
    let mut link = CardLink::new();
    link.attach(regions);
    link.open().unwrap();
    let seq = link.message().unwrap().header.seq;
    let open_pay = open_answer(
        0x0001_0008_0001_0007,
        0x20_0000_0000,
        1,
        0,
        OPEN_BYTES / 4096,
    );
    link.handle_ref(
        FrameRef {
            header: FrameHeader {
                opcode: Opcode::CardOpen,
                status_or_flags: WireStatus::Ok as u32,
                payload_len: open_pay.len() as u32,
                client_generation: HOST_CARD_GEN,
                seq,
            },
            payload: &open_pay,
        },
        |_| Ok(()),
    )
    .unwrap();
    let _card = link.answer().unwrap().unwrap();
    for id in 1..=235u32 {
        link.take(MemoryKind::Card, 4096).unwrap();
        let seq = link.message().unwrap().header.seq;
        let pay = words(&[id as u64, 0x21_0000_0000 + (id as u64) * 4096]);
        link.handle_ref(
            FrameRef {
                header: FrameHeader {
                    opcode: Opcode::CardTake,
                    status_or_flags: WireStatus::Ok as u32,
                    payload_len: pay.len() as u32,
                    client_generation: HOST_CARD_GEN,
                    seq,
                },
                payload: &pay,
            },
            |_| Ok(()),
        )
        .unwrap();
        let _ = link.answer().unwrap().unwrap();
    }
    let take_replies: Vec<[u8; 16]> = (0..64u32)
        .map(|k| {
            let id = 2000 + k;
            let mut b = [0u8; 16];
            b[0..8].copy_from_slice(&(id as u64).to_le_bytes());
            b[8..16].copy_from_slice(&(0x25_0000_0000u64 + (id as u64) * 8192).to_le_bytes());
            b
        })
        .collect();
    // Warm 1 take+give so memory_ids & memory_index reach high-water capacity.
    let mut wire = [0u8; 64];
    link.take(MemoryKind::Card, 8192).unwrap();
    let _ = link.encode_message_into(&mut wire).unwrap();
    let seq = FrameHeader::decode(&wire).unwrap().seq;
    link.handle_ref(
        FrameRef {
            header: FrameHeader {
                opcode: Opcode::CardTake,
                status_or_flags: WireStatus::Ok as u32,
                payload_len: 16,
                client_generation: HOST_CARD_GEN,
                seq,
            },
            payload: &take_replies[0],
        },
        |_| Ok(()),
    )
    .unwrap();
    let _ = link.answer().unwrap().unwrap();
    link.give(2000).unwrap();
    let _ = link.encode_message_into(&mut wire).unwrap();
    let gseq = FrameHeader::decode(&wire).unwrap().seq;
    link.handle_ref(
        FrameRef {
            header: FrameHeader {
                opcode: Opcode::CardGive,
                status_or_flags: WireStatus::Ok as u32,
                payload_len: 0,
                client_generation: HOST_CARD_GEN,
                seq: gseq,
            },
            payload: &[],
        },
        |_| Ok(()),
    )
    .unwrap();
    let _ = link.answer().unwrap().unwrap();

    let (cl_sum, cl_allocs, cl_bytes) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..10_000u64 {
            let k = (i as usize) & 63;
            let id = 2000 + (k as u32);
            link.take(MemoryKind::Card, 8192).unwrap();
            let _ = link.encode_message_into(&mut wire).unwrap();
            let seq = u64::from_le_bytes(wire[24..32].try_into().unwrap());
            link.handle_ref(
                FrameRef {
                    header: FrameHeader {
                        opcode: Opcode::CardTake,
                        status_or_flags: WireStatus::Ok as u32,
                        payload_len: 16,
                        client_generation: HOST_CARD_GEN,
                        seq,
                    },
                    payload: &take_replies[k],
                },
                |_| Ok(()),
            )
            .unwrap();
            if let Some(Ok(CardAnswer::Taken(m))) = link.answer() {
                acc = acc.wrapping_add(m.address).wrapping_add(m.id as u64);
            }

            link.give(id).unwrap();
            let _ = link.encode_message_into(&mut wire).unwrap();
            let gseq = u64::from_le_bytes(wire[24..32].try_into().unwrap());
            link.handle_ref(
                FrameRef {
                    header: FrameHeader {
                        opcode: Opcode::CardGive,
                        status_or_flags: WireStatus::Ok as u32,
                        payload_len: 0,
                        client_generation: HOST_CARD_GEN,
                        seq: gseq,
                    },
                    payload: &[],
                },
                |_| Ok(()),
            )
            .unwrap();
            if let Some(Ok(CardAnswer::Given)) = link.answer() {
                acc = acc.wrapping_add(1);
            }
        }
        acc
    });
    assert_ne!(cl_sum, 0);
    assert_eq!(
        (cl_allocs, cl_bytes),
        (0, 0),
        "CardLink steady-state allocated {cl_allocs} times ({cl_bytes} B)"
    );
    drop(pages);
}

#[test]
fn paired_hotpath_benchmarks() {
    #[cfg(debug_assertions)]
    const RUNS: usize = 1;
    #[cfg(not(debug_assertions))]
    const RUNS: usize = 5;

    #[cfg(debug_assertions)]
    const WGSL_JSON_ITERS: usize = 200;
    #[cfg(not(debug_assertions))]
    const WGSL_JSON_ITERS: usize = 20_000;

    #[cfg(debug_assertions)]
    const WGSL_VAL_ITERS: usize = 500;
    #[cfg(not(debug_assertions))]
    const WGSL_VAL_ITERS: usize = 100_000;

    #[cfg(debug_assertions)]
    const GPU_SVC_ITERS: u64 = 500;
    #[cfg(not(debug_assertions))]
    const GPU_SVC_ITERS: u64 = 25_000;

    #[cfg(debug_assertions)]
    const CARD_LINK_ITERS: u64 = 500;
    #[cfg(not(debug_assertions))]
    const CARD_LINK_ITERS: u64 = 50_000;

    let (wgsl, json) = build_realistic_wgsl_json();
    let spirv = build_realistic_spirv(64);
    let err_sample = validate_spirv_binary(
        &spirv,
        Some(ShaderStage::Compute),
        Some("missing_entry"),
        ShaderCompilePolicy::Restricted,
    )
    .unwrap_err();

    let mut times = Vec::with_capacity(RUNS);
    let mut chk_1a = 0u64;
    let mut a1a = 0usize;
    let mut b1a = 0usize;
    for run in 0..RUNS {
        let t0 = Instant::now();
        let (sum, allocs, bytes) = measure_allocs(|| {
            let mut acc = 0u64;
            for _ in 0..WGSL_JSON_ITERS {
                let parsed = parse_compile_wgsl_http_input("/gpu/compile_wgsl", &json).unwrap();
                acc = acc
                    .wrapping_add(parsed.surface_id)
                    .wrapping_add(parsed.wgsl.len() as u64)
                    .wrapping_add(parsed.entry.len() as u64)
                    .wrapping_add(parsed.stage.len() as u64)
                    .wrapping_add(parsed.sm.unwrap_or(0) as u64);
            }
            acc
        });
        times.push(t0.elapsed().as_micros());
        chk_1a = sum;
        if run == 0 {
            a1a = allocs;
            b1a = bytes;
        }
    }
    times.sort();
    println!(
        "BENCH wgsl_json_parse_legacy median={}us all={:?} allocs={} bytes={} chk={:#018x}",
        times[RUNS / 2],
        times,
        a1a,
        b1a,
        chk_1a
    );

    times.clear();
    let mut chk_1a_into = 0u64;
    let mut a1a_into = 0usize;
    let mut b1a_into = 0usize;
    for run in 0..RUNS {
        let mut out = ParsedWgslHttpInput {
            surface_id: 0,
            wgsl: String::with_capacity(wgsl.len() + 64),
            stage: String::with_capacity(32),
            entry: String::with_capacity(64),
            sm: None,
            policy: ShaderCompilePolicy::Standard,
        };
        let t0 = Instant::now();
        let (sum, allocs, bytes) = measure_allocs(|| {
            let mut acc = 0u64;
            for _ in 0..WGSL_JSON_ITERS {
                parse_compile_wgsl_http_input_into("/gpu/compile_wgsl", &json, &mut out).unwrap();
                acc = acc
                    .wrapping_add(out.surface_id)
                    .wrapping_add(out.wgsl.len() as u64)
                    .wrapping_add(out.entry.len() as u64)
                    .wrapping_add(out.stage.len() as u64)
                    .wrapping_add(out.sm.unwrap_or(0) as u64);
            }
            acc
        });
        times.push(t0.elapsed().as_micros());
        chk_1a_into = sum;
        if run == 0 {
            a1a_into = allocs;
            b1a_into = bytes;
        }
    }
    times.sort();
    assert_eq!(chk_1a_into, chk_1a);
    assert_eq!((a1a_into, b1a_into), (0, 0));
    println!(
        "BENCH wgsl_json_parse_into median={}us all={:?} allocs={} bytes={} chk={:#018x}",
        times[RUNS / 2],
        times,
        a1a_into,
        b1a_into,
        chk_1a_into
    );

    times.clear();
    let mut chk_1b = 0u64;
    let mut a1b = 0usize;
    let mut b1b = 0usize;
    for run in 0..RUNS {
        let t0 = Instant::now();
        let (sum, allocs, bytes) = measure_allocs(|| {
            let mut acc = 0u64;
            for _ in 0..WGSL_VAL_ITERS {
                let req = validate_wgsl_request(
                    WgslCompileRequest {
                        surface_id: 42,
                        source: &wgsl,
                        stage: "fragment",
                        entry: "fs_backdrop_main",
                        requested_sm: Some(75),
                        policy: ShaderCompilePolicy::Restricted,
                    },
                    Some(75),
                )
                .unwrap();
                let info =
                    validate_spirv_binary(&spirv, Some(req.stage), Some(req.entry), req.policy)
                        .unwrap();
                let j422 = err_sample.to_http_422_json();
                acc = acc
                    .wrapping_add(req.wgsl_hash)
                    .wrapping_add(info.word_count as u64)
                    .wrapping_add(info.entry_point_count as u64)
                    .wrapping_add(j422.len() as u64);
            }
            acc
        });
        times.push(t0.elapsed().as_micros());
        chk_1b = sum;
        if run == 0 {
            a1b = allocs;
            b1b = bytes;
        }
    }
    times.sort();
    println!(
        "BENCH wgsl_validate_spirv_legacy median={}us all={:?} allocs={} bytes={} chk={:#018x}",
        times[RUNS / 2],
        times,
        a1b,
        b1b,
        chk_1b
    );

    times.clear();
    let mut chk_1b_into = 0u64;
    let mut a1b_into = 0usize;
    let mut b1b_into = 0usize;
    for run in 0..RUNS {
        let mut err_buf = String::with_capacity(256);
        let t0 = Instant::now();
        let (sum, allocs, bytes) = measure_allocs(|| {
            let mut acc = 0u64;
            for _ in 0..WGSL_VAL_ITERS {
                let req = validate_wgsl_request(
                    WgslCompileRequest {
                        surface_id: 42,
                        source: &wgsl,
                        stage: "fragment",
                        entry: "fs_backdrop_main",
                        requested_sm: Some(75),
                        policy: ShaderCompilePolicy::Restricted,
                    },
                    Some(75),
                )
                .unwrap();
                let info =
                    validate_spirv_binary(&spirv, Some(req.stage), Some(req.entry), req.policy)
                        .unwrap();
                err_sample.write_http_422_json_into(&mut err_buf);
                acc = acc
                    .wrapping_add(req.wgsl_hash)
                    .wrapping_add(info.word_count as u64)
                    .wrapping_add(info.entry_point_count as u64)
                    .wrapping_add(err_buf.len() as u64);
            }
            acc
        });
        times.push(t0.elapsed().as_micros());
        chk_1b_into = sum;
        if run == 0 {
            a1b_into = allocs;
            b1b_into = bytes;
        }
    }
    times.sort();
    assert_eq!(chk_1b_into, chk_1b);
    assert_eq!((a1b_into, b1b_into), (0, 0));
    println!(
        "BENCH wgsl_validate_spirv_into median={}us all={:?} allocs={} bytes={} chk={:#018x}",
        times[RUNS / 2],
        times,
        a1b_into,
        b1b_into,
        chk_1b_into
    );

    let setup_broker = || {
        let mut broker = GpuServiceBroker::new(4096 << 20, 8).unwrap();
        let shm = ShmWindow::new(0x1_0000_0000, 512 << 20).unwrap();
        let mut grants = Vec::new();
        for c in 0..4u64 {
            let g = broker.register_client(shm, 512 << 20).unwrap();
            for ctx in 1..=8u32 {
                broker
                    .create_venus_context(g, ctx, VIRTIO_GPU_CAPSET_VENUS)
                    .unwrap();
            }
            let base_svc = c * (512 << 20);
            for b in 0..128u32 {
                let off = (b as u64) * (2 << 20);
                broker
                    .map_blob(
                        g,
                        BlobSpec {
                            resource_id: b + 1,
                            context_id: (b % 8) + 1,
                            guest_offset: off,
                            service_offset: base_svc + off,
                            size: 1 << 20,
                            cache_mode: BlobCacheMode::WriteCombining,
                        },
                    )
                    .unwrap();
            }
            for extra in 0..4u32 {
                let rid = 500 + extra;
                let off = (300 + extra as u64) * (1 << 20);
                broker
                    .map_blob(
                        g,
                        BlobSpec {
                            resource_id: rid,
                            context_id: 1,
                            guest_offset: off,
                            service_offset: base_svc + off,
                            size: BLOB_PAGE_SIZE,
                            cache_mode: BlobCacheMode::Cached,
                        },
                    )
                    .unwrap();
                let u = broker.unmap_blob(g, rid).unwrap();
                broker
                    .quarantine_revocation(
                        u.revocation_id,
                        BlobQuarantineReason::UnconfirmedNptFlush,
                    )
                    .unwrap();
            }
            for extra in 0..4u32 {
                let rid = 600 + extra;
                let off = (320 + extra as u64) * (1 << 20);
                broker
                    .map_blob(
                        g,
                        BlobSpec {
                            resource_id: rid,
                            context_id: 1,
                            guest_offset: off,
                            service_offset: base_svc + off,
                            size: BLOB_PAGE_SIZE,
                            cache_mode: BlobCacheMode::Cached,
                        },
                    )
                    .unwrap();
                let _ = broker.unmap_blob(g, rid).unwrap();
            }
            broker.complete_fence(g, 1).unwrap();
            grants.push(g);
        }
        (broker, grants)
    };

    times.clear();
    let mut chk_2 = 0u64;
    let mut a2 = 0usize;
    let mut b2 = 0usize;
    for run in 0..RUNS {
        let (mut broker, grants) = setup_broker();
        let mut fences = [1u64; 4];
        let t0 = Instant::now();
        let (sum, allocs, bytes) = measure_allocs(|| {
            let mut acc = 0u64;
            for i in 0..GPU_SVC_ITERS {
                let ci = (i as usize) & 3;
                let g = grants[ci];
                let rid = ((i as u32) & 127) + 1;
                let off = ((rid - 1) as u64) * (2 << 20);
                let base_svc = (ci as u64) * (512 << 20);
                fences[ci] += 1;
                broker.complete_fence(g, fences[ci]).unwrap();
                let p = broker
                    .export_present_surface(g, rid, 512, 256, 512 * 4, fences[ci])
                    .unwrap();
                acc = acc.wrapping_add(p.service_offset).wrapping_add(p.size);
                let u = broker.unmap_blob(g, rid).unwrap();
                broker.confirm_revocation_flushed(u.revocation_id).unwrap();
                let m = broker
                    .map_blob(
                        g,
                        BlobSpec {
                            resource_id: rid,
                            context_id: ((rid - 1) % 8) + 1,
                            guest_offset: off,
                            service_offset: base_svc + off,
                            size: 1 << 20,
                            cache_mode: BlobCacheMode::WriteCombining,
                        },
                    )
                    .unwrap();
                acc = acc.wrapping_add(m.guest_gpa).wrapping_add(m.service_offset);
            }
            acc
        });
        times.push(t0.elapsed().as_micros());
        chk_2 = sum;
        if run == 0 {
            a2 = allocs;
            b2 = bytes;
        }
    }
    times.sort();
    println!(
        "BENCH gpu_service_100k_ops median={}us all={:?} allocs={} bytes={} chk={:#018x}",
        times[RUNS / 2],
        times,
        a2,
        b2,
        chk_2
    );

    let pages: Vec<Page> = (0..128)
        .map(|_| Page([const { AtomicU32::new(0) }; 1024]))
        .collect();
    let ram = pages.as_ptr() as u64;
    let regions = ServiceBackingRegions {
        service_ram_hpa: ram,
        service_ram_bytes: 128 * 4096,
        gpu_bar1: None,
    };
    let setup_link = || {
        let mut link = CardLink::new();
        link.attach(regions.clone());
        link.open().unwrap();
        let seq = link.message().unwrap().header.seq;
        link.handle(
            Frame {
                header: FrameHeader {
                    opcode: Opcode::CardOpen,
                    status_or_flags: WireStatus::Ok as u32,
                    payload_len: (24 + 32) as u32,
                    client_generation: HOST_CARD_GEN,
                    seq,
                },
                payload: open_answer(
                    0x0001_0008_0001_0007,
                    0x20_0000_0000,
                    1,
                    0,
                    OPEN_BYTES / 4096,
                ),
            },
            |_| Ok(()),
        )
        .unwrap();
        let card = link.answer().unwrap().unwrap();
        for id in 1..=235u32 {
            link.take(MemoryKind::Card, 4096).unwrap();
            let seq = link.message().unwrap().header.seq;
            let payload = words(&[id as u64, 0x21_0000_0000 + (id as u64) * 4096]);
            link.handle(
                Frame {
                    header: FrameHeader {
                        opcode: Opcode::CardTake,
                        status_or_flags: WireStatus::Ok as u32,
                        payload_len: payload.len() as u32,
                        client_generation: HOST_CARD_GEN,
                        seq,
                    },
                    payload,
                },
                |_| Ok(()),
            )
            .unwrap();
            let _ = link.answer().unwrap().unwrap();
        }
        let mut shared_refs = Vec::new();
        for s in 0..4u32 {
            let id = 1000 + s;
            link.take(MemoryKind::Shared, 4096).unwrap();
            let seq = link.message().unwrap().header.seq;
            let payload = share_answer(
                id as u64,
                0x22_0000_0000 + (s as u64) * 4096,
                100 + s as u64,
                1,
            );
            link.handle(
                Frame {
                    header: FrameHeader {
                        opcode: Opcode::CardTake,
                        status_or_flags: WireStatus::Ok as u32,
                        payload_len: payload.len() as u32,
                        client_generation: HOST_CARD_GEN,
                        seq,
                    },
                    payload,
                },
                |_| Ok(()),
            )
            .unwrap();
            if let Some(Ok(CardAnswer::Taken(m))) = link.answer() {
                shared_refs.push(m);
            }
        }
        (link, card, shared_refs)
    };

    let take_replies_vec: Vec<Vec<u8>> = (0..64u32)
        .map(|k| {
            let id = 2000 + k;
            words(&[id as u64, 0x25_0000_0000 + (id as u64) * 8192])
        })
        .collect();

    times.clear();
    let mut chk_3_leg = 0u64;
    let mut a3_leg = 0usize;
    let mut b3_leg = 0usize;
    for run in 0..RUNS {
        let (mut link, _card, _shared) = setup_link();
        let t0 = Instant::now();
        let (sum, allocs, bytes) = measure_allocs(|| {
            let mut acc = 0u64;
            for i in 0..CARD_LINK_ITERS {
                let k = (i as usize) & 63;
                let id = 2000 + (k as u32);
                link.take(MemoryKind::Card, 8192).unwrap();
                let seq = link.message().unwrap().header.seq;
                let payload = take_replies_vec[k].clone();
                link.handle(
                    Frame {
                        header: FrameHeader {
                            opcode: Opcode::CardTake,
                            status_or_flags: WireStatus::Ok as u32,
                            payload_len: payload.len() as u32,
                            client_generation: HOST_CARD_GEN,
                            seq,
                        },
                        payload,
                    },
                    |_| Ok(()),
                )
                .unwrap();
                if let Some(Ok(CardAnswer::Taken(m))) = link.answer() {
                    acc = acc.wrapping_add(m.address).wrapping_add(m.id as u64);
                }
                link.give(id).unwrap();
                let gseq = link.message().unwrap().header.seq;
                link.handle(
                    Frame {
                        header: FrameHeader {
                            opcode: Opcode::CardGive,
                            status_or_flags: WireStatus::Ok as u32,
                            payload_len: 0,
                            client_generation: HOST_CARD_GEN,
                            seq: gseq,
                        },
                        payload: Vec::new(),
                    },
                    |_| Ok(()),
                )
                .unwrap();
                if let Some(Ok(CardAnswer::Given)) = link.answer() {
                    acc = acc.wrapping_add(1);
                }
            }
            acc
        });
        times.push(t0.elapsed().as_micros());
        chk_3_leg = sum;
        if run == 0 {
            a3_leg = allocs;
            b3_leg = bytes;
        }
    }
    times.sort();
    println!(
        "BENCH card_link_100k_legacy median={}us all={:?} allocs={} bytes={} chk={:#018x}",
        times[RUNS / 2],
        times,
        a3_leg,
        b3_leg,
        chk_3_leg
    );

    times.clear();
    let mut chk_3_zero = 0u64;
    let mut a3_zero = 0usize;
    let mut b3_zero = 0usize;
    for run in 0..RUNS {
        let (mut link, _card, _shared) = setup_link();
        let mut wire = [0u8; 64];
        let t0 = Instant::now();
        let (sum, allocs, bytes) = measure_allocs(|| {
            let mut acc = 0u64;
            for i in 0..CARD_LINK_ITERS {
                let k = (i as usize) & 63;
                let id = 2000 + (k as u32);
                link.take(MemoryKind::Card, 8192).unwrap();
                let _ = link.encode_message_into(&mut wire).unwrap();
                let seq = u64::from_le_bytes(wire[24..32].try_into().unwrap());
                link.handle_ref(
                    FrameRef {
                        header: FrameHeader {
                            opcode: Opcode::CardTake,
                            status_or_flags: WireStatus::Ok as u32,
                            payload_len: take_replies_vec[k].len() as u32,
                            client_generation: HOST_CARD_GEN,
                            seq,
                        },
                        payload: &take_replies_vec[k],
                    },
                    |_| Ok(()),
                )
                .unwrap();
                if let Some(Ok(CardAnswer::Taken(m))) = link.answer() {
                    acc = acc.wrapping_add(m.address).wrapping_add(m.id as u64);
                }
                link.give(id).unwrap();
                let _ = link.encode_message_into(&mut wire).unwrap();
                let gseq = u64::from_le_bytes(wire[24..32].try_into().unwrap());
                link.handle_ref(
                    FrameRef {
                        header: FrameHeader {
                            opcode: Opcode::CardGive,
                            status_or_flags: WireStatus::Ok as u32,
                            payload_len: 0,
                            client_generation: HOST_CARD_GEN,
                            seq: gseq,
                        },
                        payload: &[],
                    },
                    |_| Ok(()),
                )
                .unwrap();
                if let Some(Ok(CardAnswer::Given)) = link.answer() {
                    acc = acc.wrapping_add(1);
                }
            }
            acc
        });
        times.push(t0.elapsed().as_micros());
        chk_3_zero = sum;
        if run == 0 {
            a3_zero = allocs;
            b3_zero = bytes;
        }
    }
    times.sort();
    assert_eq!(chk_3_zero, chk_3_leg);
    assert_eq!((a3_zero, b3_zero), (0, 0));
    println!(
        "BENCH card_link_100k_streaming median={}us all={:?} allocs={} bytes={} chk={:#018x}",
        times[RUNS / 2],
        times,
        a3_zero,
        b3_zero,
        chk_3_zero
    );
    drop(pages);
}
