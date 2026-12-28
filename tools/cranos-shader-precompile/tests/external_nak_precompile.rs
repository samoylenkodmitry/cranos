#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::shader_handles::{
    CRNV_MAGIC, CrnpStageKey, canonical_overrides_hash, crnp_header, fnv1a64, lookup_crnp_key,
    parse_crnv, parse_pinned_mesa_version, pinned_nak_provenance_compiler_id, wgsl_source_hash,
};
use cranos_shader_precompile::{
    NakBackend, NakCompileConfig, NakCompiledStage, build_bundle_rust_with_external,
    build_framework_bundle, compile_bundle_to_crnp_v2, compile_manifest_to_crnp_v2,
    expected_mesa_stage, resolve_compiler_id, validate_crnv_bytes,
};
use cranpose_shader_precompile::{CompiledStageKind, PrecompileTarget, ShaderModuleBundle};
use cranpose_ui_graphics::{GRADIENT_BLUR_WGSL, framework_shaders};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("tools/cranos-shader-precompile lives two levels under repo root")
        .to_path_buf()
}

fn fresh_temp_dir(tag: &str) -> PathBuf {
    let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "cranos-shader-precompile-test-{}-{}-{seq}",
        tag,
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

/// Deterministic synthetic NAK backend verifying SPIR-V magic/alignment and emitting
/// valid `CRNV` v1 headers + 16-byte-aligned SASS digests keyed to the SPIR-V input.
struct DeterministicCrnvBackend {
    invocations: usize,
    corrupt_sm: Option<u32>,
}

impl DeterministicCrnvBackend {
    fn new() -> Self {
        Self {
            invocations: 0,
            corrupt_sm: None,
        }
    }
}

impl NakBackend for DeterministicCrnvBackend {
    fn compile_spirv(
        &mut self,
        sm: u32,
        stage: CompiledStageKind,
        entry: &str,
        spv_bytes: &[u8],
    ) -> Result<NakCompiledStage, String> {
        // Confirm real SPIR-V 1.3 words arrived from `cranpose-shader-precompile::external`.
        if spv_bytes.len() < 20 || !spv_bytes.len().is_multiple_of(4) {
            return Err(format!(
                "invalid SPIR-V length {} for `{entry}`",
                spv_bytes.len()
            ));
        }
        let spv_magic = u32::from_le_bytes(spv_bytes[0..4].try_into().unwrap());
        if spv_magic != 0x0723_0203 {
            return Err(format!(
                "invalid SPIR-V magic {spv_magic:#010x} for `{entry}`"
            ));
        }

        self.invocations += 1;
        let out_sm = self.corrupt_sm.unwrap_or(sm);
        let mesa_stage = expected_mesa_stage(stage);
        let hdr_bytes: u32 = if matches!(stage, CompiledStageKind::Compute) {
            0
        } else {
            128
        };
        let code_bytes: u32 = 32;
        let meta: [u32; 10] = [
            CRNV_MAGIC, 1, out_sm, mesa_stage, 24, 0, hdr_bytes, code_bytes, 0, 0,
        ];
        let mut out = Vec::with_capacity(40 + hdr_bytes as usize + code_bytes as usize);
        for word in meta {
            out.extend_from_slice(&word.to_le_bytes());
        }
        if hdr_bytes > 0 {
            out.resize(40 + hdr_bytes as usize, 0);
        }
        let spv_digest = fnv1a64(spv_bytes);
        let entry_digest = fnv1a64(entry.as_bytes());
        out.extend_from_slice(&spv_digest.to_le_bytes());
        out.extend_from_slice(&entry_digest.to_le_bytes());
        out.extend_from_slice(&out_sm.to_le_bytes());
        out.extend_from_slice(&mesa_stage.to_le_bytes());
        out.extend_from_slice(&[0xA5; 8]);
        Ok(NakCompiledStage {
            crnv_bytes: out,
            spills_mem: 0,
        })
    }
}

#[test]
fn framework_bundle_compiles_via_external_callback_to_verified_crnp_v2() {
    let root = repo_root();
    let compiler_id = resolve_compiler_id(None, None, &root).expect("resolve pinned compiler_id");
    let build_sh = fs::read_to_string(root.join("scripts/build_nak_compiler.sh")).unwrap();
    let nak_c = fs::read(root.join("scripts/cranos_nak_compile.c")).unwrap();
    let expected_cid =
        pinned_nak_provenance_compiler_id(parse_pinned_mesa_version(&build_sh).unwrap(), &nak_c);
    assert_eq!(compiler_id, expected_cid);

    let out_dir = fresh_temp_dir("fw");
    let config = NakCompileConfig {
        sm: 75,
        compiler_id,
        out_dir: Some(out_dir.clone()),
    };
    let bundle = build_framework_bundle(true);
    let mut backend = DeterministicCrnvBackend::new();

    let (pack, summary) = compile_bundle_to_crnp_v2(&bundle, &config, &mut backend)
        .expect("compile framework bundle");

    assert!(
        summary.stage_count >= 50,
        "expected full Cranpose framework + specialized override stages, got {}",
        summary.stage_count
    );
    assert_eq!(backend.invocations, summary.stage_count);
    assert_eq!(summary.sm, 75);
    assert_eq!(summary.compiler_id, expected_cid);
    assert!(out_dir.join("manifest.json").is_file());

    let hdr = crnp_header(&pack).expect("valid CRNP v2 header");
    assert_eq!(hdr.version, 2);
    assert_eq!(hdr.sm, 75);
    assert_eq!(hdr.compiler_id, expected_cid);
    assert_eq!(hdr.entry_count, summary.stage_count);

    // Spot-check key framework shaders (unspecialized AND override-specialized) resolve cleanly.
    let image_vs = CrnpStageKey {
        source_hash: wgsl_source_hash(framework_shaders::IMAGE_WGSL),
        overrides_hash: 0,
        entry_hash: fnv1a64(b"image_vs_main"),
    };
    let image_blob = lookup_crnp_key(&pack, image_vs).expect("IMAGE::image_vs_main in CRNP v2");
    assert!(parse_crnv(image_blob).is_some());

    let blur_dim_fs = CrnpStageKey {
        source_hash: wgsl_source_hash(GRADIENT_BLUR_WGSL),
        overrides_hash: canonical_overrides_hash(&[("HAS_DIM", 1.0)]),
        entry_hash: fnv1a64(b"effect_fs"),
    };
    let blur_dim_blob = lookup_crnp_key(&pack, blur_dim_fs)
        .expect("GRADIENT_BLUR(HAS_DIM=1)::effect_fs in CRNP v2");
    let blur_hdr =
        validate_crnv_bytes(blur_dim_blob, 75, CompiledStageKind::Fragment).expect("valid CRNV");
    assert_eq!(blur_hdr.sm, 75);

    let blur_base_fs = CrnpStageKey {
        source_hash: wgsl_source_hash(GRADIENT_BLUR_WGSL),
        overrides_hash: 0,
        entry_hash: fnv1a64(b"effect_fs"),
    };
    let blur_base_blob =
        lookup_crnp_key(&pack, blur_base_fs).expect("GRADIENT_BLUR(base)::effect_fs in CRNP v2");
    // Override specialization must produce distinct SPIR-V/CRNV bytes from unspecialized base.
    assert_ne!(blur_base_blob, blur_dim_blob);

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn manifest_and_build_into_with_external_emit_verified_artifacts() {
    let dir = fresh_temp_dir("manifest");
    let wgsl_path = dir.join("custom_effect.wgsl");
    let custom_wgsl = r#"
override GAIN: f32 = 1.0;

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    let x = f32(idx & 1u) * 2.0 - 1.0;
    let y = f32((idx >> 1u) & 1u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(0.25 * GAIN, 0.5, 0.75, 1.0);
}
"#;
    fs::write(&wgsl_path, custom_wgsl).unwrap();

    let manifest_path = dir.join("shaders.json");
    let manifest_json = serde_json::json!({
        "version": 1,
        "modules": [
            {
                "source_hash": wgsl_source_hash(custom_wgsl),
                "source": custom_wgsl
            }
        ]
    });
    fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&manifest_json).unwrap(),
    )
    .unwrap();

    let config = NakCompileConfig {
        sm: 89,
        compiler_id: 0x1122_3344_5566_7788,
        out_dir: None,
    };
    let mut backend = DeterministicCrnvBackend::new();
    let (pack, summary) = compile_manifest_to_crnp_v2(&manifest_path, false, &config, &mut backend)
        .expect("manifest precompile");
    assert_eq!(summary.sm, 89);
    assert_eq!(summary.stage_count, 2);
    let vs_key = CrnpStageKey {
        source_hash: wgsl_source_hash(custom_wgsl),
        overrides_hash: 0,
        entry_hash: fnv1a64(b"vs_main"),
    };
    assert!(lookup_crnp_key(&pack, vs_key).is_some());

    // Also verify build_into_with_external generates Rust module + binary files.
    let rs_dir = dir.join("out_rs");
    let mut bundle = ShaderModuleBundle::new("custom_mod").with_target(PrecompileTarget::External);
    bundle.add("CUSTOM_EFFECT", custom_wgsl);
    let report =
        build_bundle_rust_with_external(&bundle, &rs_dir, &config, &mut backend).expect("build_rs");
    assert!(report.generated_rs.is_file());
    assert_eq!(report.module_count, 1);
    assert_eq!(report.stage_count, 2);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn fail_closed_on_wrong_sm_and_unsupported_target() {
    let simple_wgsl = r#"
@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}
"#;
    let mut bundle = ShaderModuleBundle::new("bad").with_target(PrecompileTarget::External);
    bundle.add("SIMPLE", simple_wgsl);

    let unsupported = NakCompileConfig {
        sm: 50,
        compiler_id: 42,
        out_dir: None,
    };
    let mut backend = DeterministicCrnvBackend::new();
    assert!(compile_bundle_to_crnp_v2(&bundle, &unsupported, &mut backend).is_err());

    let valid = NakCompileConfig {
        sm: 75,
        compiler_id: 42,
        out_dir: None,
    };
    let mut bad_backend = DeterministicCrnvBackend {
        invocations: 0,
        corrupt_sm: Some(89),
    };
    let err = compile_bundle_to_crnp_v2(&bundle, &valid, &mut bad_backend).unwrap_err();
    assert!(err.contains("SM mismatch"), "unexpected err: {err}");
}
