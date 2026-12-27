//! Kernel host wrapper for [`cranos_runtime::shader_pack_store`]: ESP FAT32 two-bank
//! persistence (`CRANSHD0.DAT` / `CRANSHD1.DAT`), boot recovery, and HTTP diagnostics.

use alloc::string::String;
use alloc::vec::Vec;
use std::sync::Mutex;

use cranos_runtime::gpu_audio_session_hotpath::{EspCrnpPackView, write_shader_verify_json_into};
use cranos_runtime::kernel_comp_fb_nvgpu_vr_hotpath::{
    format_display_err, format_path_colon_display_err, format_prefixed_display_err, join_strs_into,
};
use cranos_runtime::shader_handles::{
    CrnpStageKey, crnp_header, encode_crnp_v2_pack, encode_crnv_bytes_for_sm, fnv1a64,
};
use cranos_runtime::shader_pack_store::{
    ActivePackSlot, MAX_SHADER_STORE_BYTES, PackBuildCapture, SHADER_STORE_BANKS, ShaderPackInput,
    ShaderPackStore, ShaderSmArch, ShaderStoreIo, build_provenance_manifest, install_recovery_tx,
    promote_candidate_tx, restore_store_from, rollback_sm_tx, sha256_bytes, stage_candidate_tx,
    verify_reproducible_pack_builds,
};
use cranos_runtime::wgsl_pipeline::ShaderStage;

use crate::fat32;
use crate::kprintln;

const fn parse_u64_const(s: &str) -> u64 {
    let bytes = s.as_bytes();
    let mut i = 0;
    let mut acc = 0u64;
    while i < bytes.len() {
        let b = bytes[i];
        if b >= b'0' && b <= b'9' {
            acc = acc * 10 + (b - b'0') as u64;
        }
        i += 1;
    }
    acc
}

const PINNED_COMPILER_ID: u64 = parse_u64_const(env!("CRANOS_PINNED_COMPILER_ID"));

struct Fat32ShaderStoreIo;

impl ShaderStoreIo for Fat32ShaderStoreIo {
    fn read_bank(&self, path: &str) -> Result<Option<Vec<u8>>, String> {
        match fat32::read_complete(path, MAX_SHADER_STORE_BYTES) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(fat32::NOT_FOUND) => Ok(None),
            Err(err) => Err(String::from(err)),
        }
    }

    fn write_bank(&self, path: &str, data: &[u8]) -> Result<(), String> {
        fat32::write_file_safe(path, data)
            .map(|_| ())
            .map_err(String::from)
    }
}

struct KernelStoreState {
    store: ShaderPackStore,
    active_bank: Option<usize>,
    unreadable_banks: usize,
    corrupt_banks: usize,
    store_unavailable: Option<String>,
    warnings: Vec<String>,
}

impl KernelStoreState {
    const fn new() -> Self {
        Self {
            store: ShaderPackStore::new(PINNED_COMPILER_ID),
            active_bank: None,
            unreadable_banks: 0,
            corrupt_banks: 0,
            store_unavailable: None,
            warnings: Vec::new(),
        }
    }
}

static STORE_STATE: Mutex<KernelStoreState> = Mutex::new(KernelStoreState::new());
static STORE_IO_LOCK: Mutex<()> = Mutex::new(());

/// Restores the persistent two-bank shader pack provenance store from ESP FAT32 at boot.
pub fn restore() {
    let _io_guard = STORE_IO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let restored = restore_store_from(&Fat32ShaderStoreIo, PINNED_COMPILER_ID);
    for warn in &restored.warnings {
        kprintln!("[shader-store] warning: {warn}");
    }
    if let Some(bank) = restored.active_bank {
        kprintln!(
            "[shader-store] restored CRANSHD bank={bank} gen={} entries={} compiler={:#018x}",
            restored.store.generation,
            restored.store.total_provenance_entries(),
            restored.store.pinned_compiler_id
        );
    }
    let suspend = restored.should_suspend_store();
    let mut st = STORE_STATE.lock().unwrap_or_else(|e| e.into_inner());
    st.store = restored.store;
    st.active_bank = restored.active_bank;
    st.unreadable_banks = restored.unreadable_banks;
    st.corrupt_banks = restored.corrupt_banks;
    st.warnings = restored.warnings;
    st.store_unavailable = if suspend {
        let cap: usize = st.warnings.iter().map(|w| w.len() + 2).sum();
        let mut s = String::with_capacity(cap);
        join_strs_into(&mut s, &st.warnings, "; ");
        Some(s)
    } else {
        None
    };
}

/// Returns compact JSON describing the multi-SM shader pack matrix and provenance store state.
pub fn status_json() -> String {
    let st = STORE_STATE.lock().unwrap_or_else(|e| e.into_inner());
    let mut out = String::with_capacity(1024);
    st.store.write_status_json(
        st.active_bank,
        st.unreadable_banks,
        st.corrupt_banks,
        st.store_unavailable.as_deref(),
        &st.warnings,
        &mut out,
    );
    out
}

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

fn run_in_memory_matrix_self_check() -> Result<(), String> {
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

/// Verifies ESP bank consistency (when formatted/present), inspects optional `/EFI/cranos/SHADERS.CRNP`
/// pack headers, and runs an isolated in-memory 3-build reproducibility & rollback self-check.
pub fn verify_self_check_json() -> Result<String, String> {
    {
        let st = STORE_STATE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = &st.store_unavailable {
            return Err(format_prefixed_display_err(
                "shader pack store unavailable: ",
                err,
            ));
        }
    }

    let mut esp_banks_present = 0usize;
    let mut esp_banks_valid = 0usize;
    let esp_pack = {
        let _io_guard = STORE_IO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for path in SHADER_STORE_BANKS {
            match Fat32ShaderStoreIo.read_bank(path) {
                Ok(Some(bytes)) => {
                    esp_banks_present += 1;
                    ShaderPackStore::decode_ref(&bytes)
                        .map_err(|e| format_path_colon_display_err(path, e))?;
                    esp_banks_valid += 1;
                }
                Ok(None) => {}
                Err(err) => {
                    if !err.contains("no ESP") && !err.contains("not mounted") {
                        return Err(format_path_colon_display_err(path, err));
                    }
                }
            }
        }
        match fat32::read_complete("/EFI/cranos/SHADERS.CRNP", 32 * 1024 * 1024) {
            Ok(bytes) => match crnp_header(&bytes) {
                Some(hdr) => {
                    let pin_ok = PINNED_COMPILER_ID == 0
                        || (hdr.version == 2 && hdr.compiler_id == PINNED_COMPILER_ID);
                    Some(EspCrnpPackView {
                        version: hdr.version,
                        sm: hdr.sm,
                        entries: hdr.entry_count as u32,
                        compiler_id: hdr.compiler_id,
                        pin_aligned: pin_ok,
                    })
                }
                None => {
                    return Err(String::from(
                        "/EFI/cranos/SHADERS.CRNP has invalid CRNP header",
                    ));
                }
            },
            Err(_) => None,
        }
    };

    run_in_memory_matrix_self_check()?;

    let store_json = status_json();
    let mut out = String::with_capacity(256 + store_json.len());
    write_shader_verify_json_into(
        &mut out,
        esp_banks_present,
        esp_banks_valid,
        esp_pack,
        &store_json,
    );
    Ok(out)
}
