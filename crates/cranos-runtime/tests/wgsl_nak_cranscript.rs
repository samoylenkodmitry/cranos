#![forbid(unsafe_code)]

use std::cell::RefCell;
use std::sync::Mutex;

use cranos_runtime::builder::{decode_output, pack_workspace_into, select_named_output};
use cranos_runtime::cranscript::{COMPOSE_CONTROL_CONSTRUCTORS, HostedCranScriptEvaluator};
use cranos_runtime::generated_app::{
    AppEvaluator, AppRights, AppStateSnapshot, FakeClock, PreviewServices, RecordedTelemetry,
    SemanticRole,
};
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::{
    SessionShaderRenderJsonView, WgslHttpResponseView, WgslSessionCompileResponseView,
    write_nak_compile_script_into, write_session_shader_render_json_into,
    write_surface_revoke_json_into, write_wgsl_session_response_into,
};
use cranos_runtime::shader_handles::{
    ShaderHandleRegistry, ShaderRegistryError, SurfaceId, SurfaceScope, encode_crnv_bytes_for_sm,
    pinned_nak_provenance_compiler_id,
};
use cranos_runtime::vtx_virtio::{
    VIRTIO_BLK_F_RO, VIRTIO_BLK_S_OK, VIRTIO_BLK_SECTOR_BYTES, VIRTIO_BLK_T_GET_ID,
    VIRTIO_BLK_T_IN, VIRTIO_BLK_T_OUT, VtxBlkStorage, VtxMemDisk, VtxVirtioBlk,
};
use cranos_runtime::wgsl_pipeline::{
    SPIRV_EXECUTION_MODEL_FRAGMENT, SPIRV_MAGIC, SPIRV_OP_CAPABILITY, SPIRV_OP_ENTRY_POINT,
    ShaderCompilePolicy, ShaderStage, WgslCompileRequest, WgslPipelineError, bind_session_shader,
    parse_compile_wgsl_http_input, validate_spirv_binary, validate_wgsl_request,
};

const TEST_COMPILER_ID: u64 = 0x1234_5678_9ABC_DEF0;
const TEST_HDR: [u32; 32] = [0x0001_0000; 32];
const TEST_CODE: [u8; 32] = [
    0x4D, 0x79, 0, 0, 0, 0, 0, 0, 0x18, 0x79, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0,
];

fn valid_spirv_fragment(entry: &str, extra_caps: &[u32]) -> Vec<u8> {
    let mut words = vec![SPIRV_MAGIC, 0x0001_0300, 0, 16, 0];
    for &cap in extra_caps {
        words.push((2u32 << 16) | u32::from(SPIRV_OP_CAPABILITY));
        words.push(cap);
    }
    let name_bytes = entry.as_bytes();
    let name_words = (name_bytes.len() + 1).div_ceil(4);
    let ep_len = (3 + name_words) as u32;
    words.push((ep_len << 16) | u32::from(SPIRV_OP_ENTRY_POINT));
    words.push(SPIRV_EXECUTION_MODEL_FRAGMENT);
    words.push(1);
    let mut padded = vec![0u8; name_words * 4];
    padded[..name_bytes.len()].copy_from_slice(name_bytes);
    for &chunk in padded.as_chunks::<4>().0 {
        words.push(u32::from_le_bytes(chunk));
    }
    let mut out = Vec::with_capacity(words.len() * 4);
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

#[test]
fn crws0001_pack_and_decode_roundtrip_and_adversarial_rejections() {
    let mut script = String::new();
    write_nak_compile_script_into(&mut script, 75, "fs", "fs_unseen");
    assert!(script.contains("cranos-nak-compile --sm 75 --stage fs --entry fs_unseen"));
    assert!(script.contains("--crnv /work/out/stage.crnv /work/stage.spv"));

    let spv = valid_spirv_fragment("fs_unseen", &[]);
    let mut disk = vec![0u8; 64 * 1024];
    let written = pack_workspace_into(
        &[(".cmd.sh", script.as_bytes()), ("stage.spv", &spv)],
        &mut disk,
    )
    .expect("pack valid CRWS0001 inputs");
    assert!(written > 12);

    // Pack simulated builder output archive with status=0, log, and compiled CRNV.
    let crnv = encode_crnv_bytes_for_sm(75, 4, 16, &TEST_HDR, &TEST_CODE);
    let mut out_disk = vec![0u8; 64 * 1024];
    pack_workspace_into(
        &[
            (".vm_status.txt", b"0\n"),
            (".vm_log.txt", b"nak ok\n"),
            ("stage.crnv", &crnv),
        ],
        &mut out_disk,
    )
    .expect("pack CRWS0001 output");

    let decoded = decode_output(&out_disk, Some(0)).expect("decode valid CRWS0001 output");
    let got_crnv = select_named_output(&decoded, "stage.crnv").expect("select stage.crnv");
    assert_eq!(got_crnv, crnv.as_slice());

    // Adversarial workspace inputs must fail closed.
    assert!(pack_workspace_into(&[("../escape", b"x")], &mut disk).is_err());
    assert!(pack_workspace_into(&[("/abs/path", b"x")], &mut disk).is_err());
    assert!(pack_workspace_into(&[("", b"x")], &mut disk).is_err());
    let mut tiny = [0u8; 8];
    assert!(pack_workspace_into(&[("a", b"1")], &mut tiny).is_err());

    // Non-zero guest exit or missing shutdown fails closed and never leaks partial outputs.
    assert!(decode_output(&out_disk, Some(2)).is_err());
    assert!(decode_output(&out_disk, None).is_err());
    out_disk[0] ^= 0xFF;
    assert!(decode_output(&out_disk, Some(0)).is_err());
}

struct MockRoBacking {
    bytes: Vec<u8>,
    device_id: [u8; 20],
    reads: usize,
}

impl VtxBlkStorage for MockRoBacking {
    fn byte_len(&self) -> u64 {
        self.bytes.len() as u64
    }

    fn is_read_only(&self) -> bool {
        true
    }

    fn device_id(&self) -> &[u8; 20] {
        &self.device_id
    }

    fn read_range(&mut self, offset: u64, dst: &mut [u8]) -> bool {
        self.reads += 1;
        let Ok(start) = usize::try_from(offset) else {
            return false;
        };
        let Some(end) = start.checked_add(dst.len()) else {
            return false;
        };
        let Some(src) = self.bytes.get(start..end) else {
            return false;
        };
        dst.copy_from_slice(src);
        true
    }

    fn write_range(&mut self, _offset: u64, _src: &[u8]) -> bool {
        false
    }
}

fn setup_virtio_queue<S: VtxBlkStorage>(blk: &mut VtxVirtioBlk<S>, mem: &mut [u8]) {
    // Minimal modern VirtIO 1.2 init: reset -> ACK|DRIVER -> features -> FEATURES_OK -> queue 0 -> DRIVER_OK.
    blk.mmio_write(0x070, 4, 0);
    blk.mmio_write(0x070, 4, 3);
    blk.mmio_write(0x020, 4, 0);
    blk.mmio_write(0x024, 4, 0);
    blk.mmio_write(0x020, 4, 1);
    blk.mmio_write(0x024, 4, 1); // VIRTIO_F_VERSION_1
    blk.mmio_write(0x070, 4, 11);
    blk.mmio_write(0x030, 4, 0);
    blk.mmio_write(0x038, 4, 8);
    blk.mmio_write(0x080, 4, 0x1000);
    blk.mmio_write(0x084, 4, 0);
    blk.mmio_write(0x090, 4, 0x2000);
    blk.mmio_write(0x094, 4, 0);
    blk.mmio_write(0x0A0, 4, 0x3000);
    blk.mmio_write(0x0A4, 4, 0);
    blk.mmio_write(0x044, 4, 1);
    blk.mmio_write(0x070, 4, 15);
    mem[0x2000..0x2040].fill(0);
    mem[0x3000..0x3080].fill(0);
}

fn issue_blk_req<S: VtxBlkStorage>(
    blk: &mut VtxVirtioBlk<S>,
    mem: &mut [u8],
    avail_idx: u16,
    req_type: u32,
    sector: u64,
    data_len: u32,
    writable_data: bool,
) -> u8 {
    let hdr_gpa = 0x4000u64;
    let data_gpa = 0x5000u64;
    let status_gpa = 0x6000u64;
    mem[hdr_gpa as usize..hdr_gpa as usize + 4].copy_from_slice(&req_type.to_le_bytes());
    mem[hdr_gpa as usize + 4..hdr_gpa as usize + 8].copy_from_slice(&0u32.to_le_bytes());
    mem[hdr_gpa as usize + 8..hdr_gpa as usize + 16].copy_from_slice(&sector.to_le_bytes());
    mem[status_gpa as usize] = 0xFF;

    let write_desc = |m: &mut [u8], idx: usize, addr: u64, len: u32, flags: u16, next: u16| {
        let off = 0x1000 + idx * 16;
        m[off..off + 8].copy_from_slice(&addr.to_le_bytes());
        m[off + 8..off + 12].copy_from_slice(&len.to_le_bytes());
        m[off + 12..off + 14].copy_from_slice(&flags.to_le_bytes());
        m[off + 14..off + 16].copy_from_slice(&next.to_le_bytes());
    };
    // VIRTQ_DESC_F_NEXT=1, VIRTQ_DESC_F_WRITE=2
    write_desc(mem, 0, hdr_gpa, 16, 1, 1);
    write_desc(
        mem,
        1,
        data_gpa,
        data_len,
        1 | if writable_data { 2 } else { 0 },
        2,
    );
    write_desc(mem, 2, status_gpa, 1, 2, 0);

    let ring_slot = (avail_idx as usize) % 8;
    mem[0x2004 + ring_slot * 2..0x2006 + ring_slot * 2].copy_from_slice(&0u16.to_le_bytes());
    mem[0x2002..0x2004].copy_from_slice(&avail_idx.wrapping_add(1).to_le_bytes());

    let cell = RefCell::new(mem);
    blk.process_queue(
        |g, dst| {
            let m = cell.borrow();
            let s = g as usize;
            if s + dst.len() <= m.len() {
                dst.copy_from_slice(&m[s..s + dst.len()]);
                true
            } else {
                false
            }
        },
        |g, src| {
            let mut m = cell.borrow_mut();
            let s = g as usize;
            if s + src.len() <= m.len() {
                m[s..s + src.len()].copy_from_slice(src);
                true
            } else {
                false
            }
        },
    );
    cell.borrow()[status_gpa as usize]
}

#[test]
fn vtx_virtio_streaming_ro_and_rw_workspace_serial_and_io() {
    let mut ro_id = [0u8; 20];
    ro_id[..17].copy_from_slice(b"cranos-virtio-blk");
    let mut ro_bytes = vec![0u8; 4 * VIRTIO_BLK_SECTOR_BYTES];
    ro_bytes[..16].copy_from_slice(b"RO_IMAGE_PAYLOAD");
    let mut blk_ro = VtxVirtioBlk::with_storage(
        0xD000_1000,
        5,
        MockRoBacking {
            bytes: ro_bytes,
            device_id: ro_id,
            reads: 0,
        },
    );
    assert_ne!(blk_ro.device_features() & VIRTIO_BLK_F_RO, 0);

    let mut rw_disk = vec![0u8; 4 * VIRTIO_BLK_SECTOR_BYTES];
    pack_workspace_into(&[(".cmd.sh", b"echo hi\n")], &mut rw_disk).unwrap();
    let mut blk_rw = VtxVirtioBlk::new(
        0xD000_2000,
        6,
        VtxMemDisk::from_bytes(rw_disk, false).with_device_id("cranos-blk-rw"),
    );
    assert_eq!(blk_rw.device_features() & VIRTIO_BLK_F_RO, 0);

    let mut mem = vec![0u8; 0x8000];
    setup_virtio_queue(&mut blk_ro, &mut mem);
    assert_eq!(
        issue_blk_req(&mut blk_ro, &mut mem, 0, VIRTIO_BLK_T_GET_ID, 0, 20, true),
        VIRTIO_BLK_S_OK
    );
    assert_eq!(&mem[0x5000..0x5011], b"cranos-virtio-blk");
    assert_eq!(
        issue_blk_req(&mut blk_ro, &mut mem, 1, VIRTIO_BLK_T_IN, 0, 512, true),
        VIRTIO_BLK_S_OK
    );
    assert_eq!(&mem[0x5000..0x5010], b"RO_IMAGE_PAYLOAD");
    assert!(blk_ro.storage().reads >= 1);
    // Write to read-only backing must fail closed (non-OK).
    assert_ne!(
        issue_blk_req(&mut blk_ro, &mut mem, 2, VIRTIO_BLK_T_OUT, 0, 512, false),
        VIRTIO_BLK_S_OK
    );

    let mut rw_mem = vec![0u8; 0x8000];
    setup_virtio_queue(&mut blk_rw, &mut rw_mem);
    assert_eq!(
        issue_blk_req(
            &mut blk_rw,
            &mut rw_mem,
            0,
            VIRTIO_BLK_T_GET_ID,
            0,
            20,
            true
        ),
        VIRTIO_BLK_S_OK
    );
    assert_eq!(&rw_mem[0x5000..0x500D], b"cranos-blk-rw");
    rw_mem[0x5000..0x5008].copy_from_slice(b"CRWS0001");
    assert_eq!(
        issue_blk_req(&mut blk_rw, &mut rw_mem, 1, VIRTIO_BLK_T_OUT, 0, 512, false),
        VIRTIO_BLK_S_OK
    );
    assert_eq!(&blk_rw.disk().as_bytes()[..8], b"CRWS0001");
}

#[test]
fn wgsl_pipeline_session_binding_isolation_teardown_and_422_rejections() {
    let surface_a = SurfaceId::new(101).unwrap();
    let surface_b = SurfaceId::new(202).unwrap();
    let mut reg: ShaderHandleRegistry<u32> = ShaderHandleRegistry::new(Some(75), TEST_COMPILER_ID);
    assert_eq!(reg.handle_count(), 0);

    // 1. Valid unseen WGSL request + SPIR-V validation + CRNV session binding.
    let unseen_wgsl = "@fragment fn fs_unseen(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> { return vec4<f32>(0.2, 0.8, 0.5, 1.0); }";
    let http_in = parse_compile_wgsl_http_input(
        "/gpu/compile_wgsl?surface_id=101&stage=fs&entry=fs_unseen&policy=restricted&sm=75",
        unseen_wgsl,
    )
    .expect("parse valid compile_wgsl request");
    let validated = validate_wgsl_request(
        WgslCompileRequest {
            surface_id: http_in.surface_id,
            source: &http_in.wgsl,
            stage: &http_in.stage,
            entry: &http_in.entry,
            requested_sm: http_in.sm,
            policy: http_in.policy,
        },
        Some(75),
    )
    .expect("validate unseen WGSL request");

    let spv = valid_spirv_fragment("fs_unseen", &[]);
    let spv_info = validate_spirv_binary(
        &spv,
        Some(ShaderStage::Fragment),
        Some("fs_unseen"),
        ShaderCompilePolicy::Restricted,
    )
    .expect("validate SPIR-V 1.3");
    assert_eq!(spv_info.entry_point_count, 1);

    // Wrong-SM CRNV returned by builder guest must fail closed before minting any handle.
    let wrong_sm_crnv = encode_crnv_bytes_for_sm(86, 4, 16, &TEST_HDR, &TEST_CODE);
    assert!(matches!(
        bind_session_shader(&mut reg, &validated, Some(0xABCD), &wrong_sm_crnv, |_| Ok(
            1u32
        )),
        Err(WgslPipelineError::Registry(
            ShaderRegistryError::CrnvSmMismatch {
                expected: 75,
                got: 86
            }
        ))
    ));
    assert_eq!(reg.handle_count(), 0);

    // Valid SM-75 CRNV binds strictly to Surface A with pinned compiler_id.
    let valid_crnv = encode_crnv_bytes_for_sm(75, 4, 16, &TEST_HDR, &TEST_CODE);
    let (binding, reclaimed) =
        bind_session_shader(&mut reg, &validated, Some(0xABCD_1234), &valid_crnv, |_| {
            Ok(777u32)
        })
        .expect("bind session shader A");
    assert!(reclaimed.is_empty());
    assert_eq!(binding.owner, surface_a);
    assert_eq!(binding.compiler_id, TEST_COMPILER_ID);
    assert_eq!(reg.handle_count(), 1);

    // Compiling a second distinct unseen shader for the SAME Surface A must NOT evict handle A.
    let unseen_wgsl_b = "@fragment fn fs_unseen_b(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> { return vec4<f32>(0.9, 0.1, 0.3, 1.0); }";
    let validated_b = validate_wgsl_request(
        WgslCompileRequest {
            surface_id: surface_a.get(),
            source: unseen_wgsl_b,
            stage: "fs",
            entry: "fs_unseen_b",
            requested_sm: Some(75),
            policy: ShaderCompilePolicy::Restricted,
        },
        Some(75),
    )
    .expect("validate unseen WGSL B");
    let (binding_b, reclaimed_b) = bind_session_shader(
        &mut reg,
        &validated_b,
        Some(0xABCD_5678),
        &valid_crnv,
        |_| Ok(888u32),
    )
    .expect("bind session shader B on same surface");
    assert!(reclaimed_b.is_empty());
    assert_ne!(binding.handle.id(), binding_b.handle.id());
    assert_eq!(reg.handle_count(), 2);

    // Surface A authorized for BOTH handles via OpaqueShaderHandle and O(1) lookup_owned_handle;
    // Surface B denied; unknown/forged ID denied.
    let (attr, &payload) = reg
        .authorize(binding.handle, SurfaceScope::Surface(surface_a))
        .expect("Surface A handle A remains authorized");
    assert_eq!(payload, 777);
    assert_eq!(attr.compiler_id, TEST_COMPILER_ID);
    assert_eq!(attr.target_sm, 75);
    let (looked_up, _, &p2) = reg
        .lookup_owned_handle(binding.handle.id(), SurfaceScope::Surface(surface_a))
        .expect("Surface A lookup_owned_handle A");
    assert_eq!(looked_up, binding.handle);
    assert_eq!(p2, 777);
    let (looked_up_b, _, &pb) = reg
        .lookup_owned_handle(binding_b.handle.id(), SurfaceScope::Surface(surface_a))
        .expect("Surface A lookup_owned_handle B");
    assert_eq!(looked_up_b, binding_b.handle);
    assert_eq!(pb, 888);
    assert!(matches!(
        reg.authorize(binding.handle, SurfaceScope::Surface(surface_b)),
        Err(ShaderRegistryError::CrossSurfaceAccessDenied { .. })
    ));
    assert!(matches!(
        reg.lookup_owned_handle(binding.handle.id(), SurfaceScope::Surface(surface_b)),
        Err(ShaderRegistryError::CrossSurfaceAccessDenied { .. })
    ));
    assert!(matches!(
        reg.lookup_owned_handle(binding_b.handle.id(), SurfaceScope::Surface(surface_b)),
        Err(ShaderRegistryError::CrossSurfaceAccessDenied { .. })
    ));
    assert!(matches!(
        reg.lookup_owned_handle(
            binding.handle.id() ^ 0x100,
            SurfaceScope::Surface(surface_a)
        ),
        Err(ShaderRegistryError::InvalidOrRevokedHandle)
    ));

    // Re-registering the SAME key for Shader A selectively replaces A without evicting B.
    let (binding_a2, reclaimed_a2) =
        bind_session_shader(&mut reg, &validated, Some(0xABCD_1234), &valid_crnv, |_| {
            Ok(779u32)
        })
        .expect("re-bind shader A");
    assert_eq!(reclaimed_a2.len(), 1);
    assert_eq!(reg.handle_count(), 2);
    assert!(matches!(
        reg.authorize(binding.handle, SurfaceScope::Surface(surface_a)),
        Err(ShaderRegistryError::InvalidOrRevokedHandle)
    ));
    assert_eq!(
        *reg.authorize(binding_a2.handle, SurfaceScope::Surface(surface_a))
            .unwrap()
            .1,
        779
    );
    assert_eq!(
        *reg.authorize(binding_b.handle, SurfaceScope::Surface(surface_a))
            .unwrap()
            .1,
        888
    );

    // Surface A teardown revokes BOTH handles cleanly with 0 leaks.
    let rev = reg.revoke_surface(surface_a);
    assert_eq!(rev.handles_revoked, 2);
    assert_eq!(rev.reclaimed.len(), 2);
    assert_eq!(reg.handle_count(), 0);
    assert!(matches!(
        reg.authorize(binding_a2.handle, SurfaceScope::Surface(surface_a)),
        Err(ShaderRegistryError::InvalidOrRevokedHandle)
    ));
    assert!(matches!(
        reg.authorize(binding_b.handle, SurfaceScope::Surface(surface_a)),
        Err(ShaderRegistryError::InvalidOrRevokedHandle)
    ));

    // 2. Exhaustive malformed / adversarial input HTTP 422 rejections.
    let bad_http_cases = [
        ("/gpu/compile_wgsl?stage=fs&entry=main", unseen_wgsl),
        (
            "/gpu/compile_wgsl?surface_id=0&stage=fs&entry=main",
            unseen_wgsl,
        ),
        (
            "/gpu/compile_wgsl?surface_id=101&stage=geom&entry=main",
            unseen_wgsl,
        ),
        (
            "/gpu/compile_wgsl?surface_id=101&stage=fs&entry=fs_bad;rm",
            unseen_wgsl,
        ),
        (
            "/gpu/compile_wgsl?surface_id=101&stage=cs&entry=main&policy=restricted",
            unseen_wgsl,
        ),
        (
            "/gpu/compile_wgsl?surface_id=101&stage=fs&entry=main&sm=50",
            unseen_wgsl,
        ),
        ("/gpu/compile_wgsl?surface_id=101&stage=fs&entry=main", ""),
        (
            "/gpu/compile_wgsl?surface_id=101&stage=fs&entry=main",
            "fn main() {}\0",
        ),
    ];
    for (url, body) in bad_http_cases {
        let err = match parse_compile_wgsl_http_input(url, body) {
            Err(e) => e,
            Ok(parsed) => validate_wgsl_request(
                WgslCompileRequest {
                    surface_id: parsed.surface_id,
                    source: &parsed.wgsl,
                    stage: &parsed.stage,
                    entry: &parsed.entry,
                    requested_sm: parsed.sm,
                    policy: parsed.policy,
                },
                Some(75),
            )
            .expect_err("malformed request must fail closed"),
        };
        assert_eq!(err.http_status(), "422 Unprocessable Entity");
        let json = err.to_http_422_json();
        assert!(json.contains("\"ok\":false"));
    }

    // Forbidden SPIR-V capabilities under Restricted policy (Float64=10, AtomicStorageOps=4445, RayQueryKHR=4472).
    for forbidden_cap in [10u32, 12, 61, 4445, 4472] {
        let bad_spv = valid_spirv_fragment("fs_unseen", &[forbidden_cap]);
        let err = validate_spirv_binary(
            &bad_spv,
            Some(ShaderStage::Fragment),
            Some("fs_unseen"),
            ShaderCompilePolicy::Restricted,
        )
        .expect_err("forbidden SPIR-V capability must fail closed");
        assert_eq!(err.http_status(), "422 Unprocessable Entity");
    }
    // Truncated & bad-magic SPIR-V.
    assert!(validate_spirv_binary(&[0u8; 8], None, None, ShaderCompilePolicy::Standard).is_err());
    assert!(validate_spirv_binary(&[0u8; 20], None, None, ShaderCompilePolicy::Standard).is_err());
}

#[test]
fn cranscript_shader_rect_validation_and_hosted_preview() {
    assert!(COMPOSE_CONTROL_CONSTRUCTORS.contains(&"ShaderRect"));

    let mut eval = HostedCranScriptEvaluator::for_preview();
    let mut state = AppStateSnapshot::default();
    let mut services = PreviewServices::new(
        AppRights::standard_ui(),
        FakeClock::new(1000),
        RecordedTelemetry::default(),
    );

    let good_script = r#"
        fn App() {
            Column(Modifier.fill_max_width(), || {
                Text("Live Unseen Shader");
                ShaderRect(Modifier.fill_max_width().height(120.0), 42);
            });
        }
    "#;
    let frame = eval
        .eval_frame(good_script, &mut state, &mut services)
        .expect("ShaderRect with positive handle evaluates cleanly in preview");
    assert!(frame.node_count >= 3);
    assert!(
        eval.placed_semantics()
            .iter()
            .any(|n| { n.role == SemanticRole::Canvas && n.label == "ShaderRect#42" })
    );

    // Zero, negative, or non-integer handle IDs must fail closed.
    for bad_script in [
        "fn App() { ShaderRect(Modifier.fill_max_width(), 0) }",
        "fn App() { ShaderRect(Modifier.fill_max_width(), -7) }",
        "fn App() { ShaderRect(Modifier.fill_max_width(), \"bad\") }",
    ] {
        assert!(
            eval.eval_frame(bad_script, &mut state, &mut services)
                .is_err(),
            "bad ShaderRect must fail closed: {bad_script}"
        );
    }
}

#[test]
fn pinned_compiler_id_matches_build_script_and_json_formatters_reuse_buffers() {
    let build_sh = include_str!("../../../scripts/build_nak_compiler.sh");
    let nak_c = include_bytes!("../../../scripts/cranos_nak_compile.c");
    let mesa_ver =
        cranos_runtime::shader_handles::parse_pinned_mesa_version(build_sh).expect("MESA_VER");
    assert_eq!(mesa_ver, "26.0.1");
    let cid = pinned_nak_provenance_compiler_id(mesa_ver, nak_c);
    assert_ne!(cid, 0);

    // Formatting helpers produce complete structured JSON without format! allocations.
    static LOCK: Mutex<()> = Mutex::new(());
    let _g = LOCK.lock().unwrap();
    let mut buf = String::with_capacity(512);
    let resp_view = WgslSessionCompileResponseView {
        base: WgslHttpResponseView {
            pack_id: 7,
            surface_id: 101,
            sm: 75,
            stage_arg: "fs",
            entry: "fs_unseen",
            policy_str: "restricted",
            wgsl_hash: 0x1111_2222_3333_4444,
            naga_hash: 0x5555_6666_7777_8888,
            compiler_id: cid,
            spirv_bytes: 512,
            crnv_bytes: 256,
        },
        handle_id: 9001,
        guest_backend: "ring3_nak",
        guest_reclaimed: true,
        guest_arena_before: 0,
        guest_arena_after: 0,
        active_builders_after: 0,
        linux_guest_boots: 0,
        ring3_bytes_before: 0,
        ring3_bytes_after: 0,
        crnv_fnv1a64: 0x1234_5678_9ABC_DEF0,
        crnp_fnv1a64: 0x0FED_CBA9_8765_4321,
    };
    write_wgsl_session_response_into(&mut buf, &resp_view);
    assert!(buf.contains("\"handle_id\":9001"));
    assert!(buf.contains("\"guest_backend\":\"ring3_nak\""));
    assert!(buf.contains("\"guest_reclaimed\":true"));
    assert!(buf.contains("\"active_builders_after\":0"));
    assert!(buf.contains("\"linux_guest_boots\":0"));
    assert!(buf.contains("\"crnv_fnv1a64\":\"0x123456789abcdef0\""));
    assert!(buf.contains("\"crnp_fnv1a64\":\"0x0fedcba987654321\""));

    let render_view = SessionShaderRenderJsonView {
        app: "unseen_demo",
        instance_id: 1,
        surface_id: 101,
        handle_id: 9001,
        compiler_id: cid,
        sm: 75,
        crnv_bytes: 256,
        width: 64,
        height: 64,
        non_blank_px: 4096,
        unique_colors: 64,
        corner: [10, 20, 30, 255],
        center: [120, 180, 90, 255],
        frame_fnv1a64: 0xCAFE_BABE_DEAD_BEEF,
        hw_0xc597: false,
        render_passes: 1,
        draws: 1,
        shader_nodes: 1,
    };
    write_session_shader_render_json_into(&mut buf, &render_view);
    assert!(buf.contains("\"non_blank_px\":4096"));
    assert!(buf.contains("\"unique_colors\":64"));
    assert!(buf.contains("\"shader_nodes\":1"));

    write_surface_revoke_json_into(&mut buf, 101, 2, 0);
    assert_eq!(
        buf,
        "{\"ok\":true,\"surface_id\":101,\"handles_revoked\":2,\"active_handles_after\":0}\n"
    );
}
