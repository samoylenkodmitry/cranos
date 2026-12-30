use alloc::string::String;
use alloc::vec::Vec;
use std::sync::Mutex;

use cranos_runtime::kernel_comp_fb_nvgpu_vr_hotpath::format_display_err;
use cranos_runtime::shader_handles::{
    CrnpStageKey, encode_crnp_v2_pack, encode_crnv_bytes_for_sm, fnv1a64,
};
use cranos_runtime::shader_pack_store::{
    ActivePackSlot, PackBuildCapture, ShaderPackInput, ShaderPackStore, ShaderSmArch,
    ShaderStoreIo, build_provenance_manifest, install_recovery_tx, promote_candidate_tx,
    rollback_sm_tx, sha256_bytes, stage_candidate_tx, verify_reproducible_pack_builds,
};
use cranos_runtime::wgsl_pipeline::ShaderStage;

use super::store::PINNED_COMPILER_ID;

#[derive(Default)]
struct InMemoryStoreIo {
    banks: Mutex<Vec<(String, Vec<u8>)>>,
}

impl ShaderStoreIo for InMemoryStoreIo {
    fn read_bank(&self, path: &str) -> Result<Option<Vec<u8>>, String> {
        let g = self
            .banks
            .lock()
            .map_err(|_| String::from("lock poisoned"))?;
        Ok(g.iter().find(|(k, _)| k == path).map(|(_, v)| v.clone()))
    }

    fn write_bank(&self, path: &str, data: &[u8]) -> Result<(), String> {
        let mut g = self
            .banks
            .lock()
            .map_err(|_| String::from("lock poisoned"))?;
        if let Some((_, slot)) = g.iter_mut().find(|(k, _)| k == path) {
            slot.clear();
            slot.extend_from_slice(data);
        } else {
            g.push((String::from(path), data.to_vec()));
        }
        Ok(())
    }
}

pub(super) fn run_in_memory_matrix_self_check() -> Result<(), String> {
    const SELF_CHECK_COMPILER_ID: u64 = if PINNED_COMPILER_ID != 0 {
        PINNED_COMPILER_ID
    } else {
        0x5348_4452_5041_434Bu64
    };
    let toolchain_sha = sha256_bytes(b"cranos-nak+naga-offline-toolchain-selfcheck");
    let build_fixture = |sm: u32, sass_byte: u8| -> Result<(_, Vec<u8>), String> {
        let wgsl =
            b"@fragment fn selfcheck_fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }";
        let naga_ir = b"CRNP_NAGA_V1_SELFCHECK";
        let mut hdr = [0u32; 32];
        hdr[0] = sm;
        hdr[1] = 4;
        let crnv = encode_crnv_bytes_for_sm(sm, 4, 8, &hdr, &[sass_byte; 32]);
        let source_hash = fnv1a64(wgsl);
        let key = CrnpStageKey {
            source_hash,
            overrides_hash: 0,
            entry_hash: fnv1a64(b"selfcheck_fs"),
        };
        let pack = encode_crnp_v2_pack(sm, SELF_CHECK_COMPILER_ID, &[(key, &crnv)]);
        let arch = ShaderSmArch::from_u32(sm).map_err(format_display_err)?;
        let input = [ShaderPackInput {
            wgsl_sha256: sha256_bytes(wgsl),
            naga_ir_sha256: sha256_bytes(naga_ir),
            source_hash,
            overrides_hash: 0,
            stage: ShaderStage::Fragment,
            entry_point: "selfcheck_fs",
        }];
        let manifest = build_provenance_manifest(
            arch,
            SELF_CHECK_COMPILER_ID,
            toolchain_sha,
            true,
            &input,
            &pack,
        )
        .map_err(format_display_err)?;
        Ok((manifest, pack))
    };

    let (m0, p0) = build_fixture(75, 0x11)?;
    let (m1, p1) = build_fixture(75, 0x11)?;
    let (m2, p2) = build_fixture(75, 0x11)?;
    let captures = [
        PackBuildCapture {
            manifest: &m0,
            pack_bytes: &p0,
        },
        PackBuildCapture {
            manifest: &m1,
            pack_bytes: &p1,
        },
        PackBuildCapture {
            manifest: &m2,
            pack_bytes: &p2,
        },
    ];
    verify_reproducible_pack_builds(&captures).map_err(format_display_err)?;

    let (m_drift, p_drift) = build_fixture(75, 0x22)?;
    let drifted = [
        captures[0],
        captures[1],
        PackBuildCapture {
            manifest: &m_drift,
            pack_bytes: &p_drift,
        },
    ];
    if verify_reproducible_pack_builds(&drifted).is_ok() {
        return Err(String::from(
            "reproducibility self-check failed to reject SASS drift",
        ));
    }

    let io = InMemoryStoreIo::default();
    let mut store = ShaderPackStore::new(SELF_CHECK_COMPILER_ID);
    let mut active_bank = None;
    install_recovery_tx(
        &io,
        &mut store,
        &mut active_bank,
        ShaderSmArch::Sm75,
        m0,
        &p0,
    )
    .map_err(format_display_err)?;
    let (m86, p86) = build_fixture(86, 0x33)?;
    install_recovery_tx(
        &io,
        &mut store,
        &mut active_bank,
        ShaderSmArch::Sm86,
        m86,
        &p86,
    )
    .map_err(format_display_err)?;
    stage_candidate_tx(
        &io,
        &mut store,
        &mut active_bank,
        ShaderSmArch::Sm75,
        m_drift,
        &p_drift,
        true,
    )
    .map_err(format_display_err)?;
    promote_candidate_tx(
        &io,
        &mut store,
        &mut active_bank,
        ShaderSmArch::Sm75,
        &p_drift,
        None,
    )
    .map_err(format_display_err)?;
    let (slot, _) = rollback_sm_tx(&io, &mut store, &mut active_bank, ShaderSmArch::Sm75)
        .map_err(format_display_err)?;
    if slot != ActivePackSlot::Recovery {
        return Err(String::from("rollback self-check did not restore Recovery"));
    }
    if store.slot(ShaderSmArch::Sm86).active_slot != ActivePackSlot::Recovery {
        return Err(String::from(
            "sm_75 mutation affected sm_86 compatibility slot",
        ));
    }
    Ok(())
}
