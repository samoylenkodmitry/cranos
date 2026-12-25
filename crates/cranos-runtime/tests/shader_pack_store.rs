use std::cell::RefCell;
use std::collections::BTreeMap;

use cranos_runtime::shader_handles::{
    CRNP_MAGIC, CrnpStageKey, encode_crnp_v1_pack, encode_crnp_v2_pack, encode_crnv_bytes_for_sm,
    fnv1a64,
};
use cranos_runtime::shader_pack_store::{
    ActivePackSlot, PackBuildCapture, ReproducibilityMismatch, SHADER_STORE_BANKS, ShaderPackInput,
    ShaderPackManifest, ShaderPackStore, ShaderPackStoreError, ShaderSmArch, ShaderStoreIo,
    ShaderStorePersistError, build_provenance_manifest, commit_store_to, install_recovery_tx,
    promote_candidate_tx, restore_store_from, rollback_sm_tx, sha256_bytes, stage_candidate_tx,
    verify_pack_manifest_and_archive, verify_reproducible_pack_builds,
};
use cranos_runtime::wgsl_pipeline::ShaderStage;

const COMPILER_A: u64 = 0xA11C_E001_5700_0001;
const COMPILER_B: u64 = 0xB22D_F002_5700_0002;

fn stage_code(stage: ShaderStage) -> u32 {
    match stage {
        ShaderStage::Vertex => 0,
        ShaderStage::Fragment => 4,
        ShaderStage::Compute => 5,
    }
}

fn make_crnv(sm: u32, stage: ShaderStage, sass_fill: u8, tweak_offset: Option<usize>) -> Vec<u8> {
    let mut hdr = [0u32; 32];
    hdr[0] = sm;
    hdr[1] = stage_code(stage);
    let mut code = [sass_fill; 48];
    if let Some(off) = tweak_offset {
        code[off] ^= 0x01;
    }
    encode_crnv_bytes_for_sm(sm, stage_code(stage), 16, &hdr, &code)
}

fn make_sample_pack(
    sm: ShaderSmArch,
    compiler_id: u64,
    toolchain_tag: &[u8],
    sass_tag: u8,
    flip_sass_byte: bool,
    reverse_entries: bool,
) -> (ShaderPackManifest, Vec<u8>) {
    let vs_src = b"@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }";
    let fs_src = b"@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }";
    let cs_src = b"@compute @workgroup_size(8) fn cs_main() {}";

    let vs_crnv = make_crnv(sm.as_u32(), ShaderStage::Vertex, sass_tag, None);
    let fs_crnv = make_crnv(
        sm.as_u32(),
        ShaderStage::Fragment,
        sass_tag.wrapping_add(1),
        flip_sass_byte.then_some(7),
    );
    let cs_crnv = make_crnv(
        sm.as_u32(),
        ShaderStage::Compute,
        sass_tag.wrapping_add(2),
        None,
    );

    let vs_hash = fnv1a64(vs_src);
    let fs_hash = fnv1a64(fs_src);
    let cs_hash = fnv1a64(cs_src);

    let mut specs = [
        (
            ShaderPackInput {
                wgsl_sha256: sha256_bytes(vs_src),
                naga_ir_sha256: sha256_bytes(b"NAGA_VS_V1"),
                source_hash: vs_hash,
                overrides_hash: 0,
                stage: ShaderStage::Vertex,
                entry_point: "vs_main",
            },
            vs_crnv,
        ),
        (
            ShaderPackInput {
                wgsl_sha256: sha256_bytes(fs_src),
                naga_ir_sha256: sha256_bytes(b"NAGA_FS_V1"),
                source_hash: fs_hash,
                overrides_hash: 0x5555,
                stage: ShaderStage::Fragment,
                entry_point: "fs_main",
            },
            fs_crnv,
        ),
        (
            ShaderPackInput {
                wgsl_sha256: sha256_bytes(cs_src),
                naga_ir_sha256: sha256_bytes(b"NAGA_CS_V1"),
                source_hash: cs_hash,
                overrides_hash: 0,
                stage: ShaderStage::Compute,
                entry_point: "cs_main",
            },
            cs_crnv,
        ),
    ];
    if reverse_entries {
        specs.swap(0, 1);
    }

    let archive_entries: Vec<(CrnpStageKey, &[u8])> = specs
        .iter()
        .map(|(inp, blob)| {
            (
                CrnpStageKey {
                    source_hash: inp.source_hash,
                    overrides_hash: inp.overrides_hash,
                    entry_hash: fnv1a64(inp.entry_point.as_bytes()),
                },
                blob.as_slice(),
            )
        })
        .collect();
    let pack = encode_crnp_v2_pack(sm.as_u32(), compiler_id, &archive_entries);
    let inputs: Vec<ShaderPackInput<'_>> = specs.iter().map(|(inp, _)| *inp).collect();
    let manifest = build_provenance_manifest(
        sm,
        compiler_id,
        sha256_bytes(toolchain_tag),
        true,
        &inputs,
        &pack,
    )
    .expect("valid CRNP v2 manifest");
    (manifest, pack)
}

#[derive(Clone, Debug, Default)]
enum FaultMode {
    #[default]
    None,
    FailWrite(&'static str),
    DropWrite,
    CorruptWrite {
        flip_byte: usize,
    },
    CorruptReadback {
        flip_byte: usize,
    },
    CorruptNextRead {
        flip_byte: usize,
    },
    TruncateWrite {
        keep_bytes: usize,
    },
    PartialWriteError {
        keep_bytes: usize,
    },
    FailRead(&'static str),
}

#[derive(Default)]
struct SimulatedEspIo {
    banks: RefCell<BTreeMap<String, Vec<u8>>>,
    next_fault: RefCell<FaultMode>,
}

impl SimulatedEspIo {
    fn set_fault(&self, mode: FaultMode) {
        *self.next_fault.borrow_mut() = mode;
    }

    fn corrupt_bank(&self, path: &str, mode: CorruptKind) {
        let mut map = self.banks.borrow_mut();
        match mode {
            CorruptKind::FlipCrcBit => {
                if let Some(buf) = map.get_mut(path)
                    && let Some(last) = buf.last_mut()
                {
                    *last ^= 0x80;
                }
            }
            CorruptKind::Truncate(n) => {
                if let Some(buf) = map.get_mut(path) {
                    buf.truncate(n.min(buf.len().saturating_sub(1)));
                }
            }
            CorruptKind::CorruptMagic => {
                if let Some(buf) = map.get_mut(path)
                    && !buf.is_empty()
                {
                    buf[0] ^= 0xFF;
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
enum CorruptKind {
    FlipCrcBit,
    Truncate(usize),
    CorruptMagic,
}

impl ShaderStoreIo for SimulatedEspIo {
    fn read_bank(&self, path: &str) -> Result<Option<Vec<u8>>, String> {
        let mode = std::mem::take(&mut *self.next_fault.borrow_mut());
        match mode {
            FaultMode::FailRead(msg) => Err(String::from(msg)),
            FaultMode::CorruptNextRead { flip_byte } => {
                let mut data = self.banks.borrow().get(path).cloned();
                if let Some(buf) = data.as_mut()
                    && let Some(b) = buf.get_mut(flip_byte)
                {
                    *b ^= 0x55;
                }
                Ok(data)
            }
            other => {
                *self.next_fault.borrow_mut() = other;
                Ok(self.banks.borrow().get(path).cloned())
            }
        }
    }

    fn write_bank(&self, path: &str, data: &[u8]) -> Result<(), String> {
        let mode = std::mem::take(&mut *self.next_fault.borrow_mut());
        match mode {
            FaultMode::FailWrite(msg) => Err(String::from(msg)),
            FaultMode::DropWrite => Ok(()),
            FaultMode::CorruptWrite { flip_byte } => {
                let mut buf = data.to_vec();
                if let Some(b) = buf.get_mut(flip_byte) {
                    *b ^= 0x55;
                }
                self.banks.borrow_mut().insert(String::from(path), buf);
                Ok(())
            }
            FaultMode::TruncateWrite { keep_bytes } => {
                let n = keep_bytes.min(data.len().saturating_sub(1));
                self.banks
                    .borrow_mut()
                    .insert(String::from(path), data[..n].to_vec());
                Ok(())
            }
            FaultMode::PartialWriteError { keep_bytes } => {
                let n = keep_bytes.min(data.len().saturating_sub(1));
                self.banks
                    .borrow_mut()
                    .insert(String::from(path), data[..n].to_vec());
                Err(String::from("simulated power loss mid-write"))
            }
            FaultMode::CorruptReadback { flip_byte } => {
                self.banks
                    .borrow_mut()
                    .insert(String::from(path), data.to_vec());
                *self.next_fault.borrow_mut() = FaultMode::CorruptNextRead { flip_byte };
                Ok(())
            }
            FaultMode::CorruptNextRead { .. } | FaultMode::FailRead(_) | FaultMode::None => {
                self.banks
                    .borrow_mut()
                    .insert(String::from(path), data.to_vec());
                Ok(())
            }
        }
    }
}

#[test]
fn three_build_reproducibility_passes_and_detects_sass_compiler_and_order_drift() {
    let toolchain = b"cranos-nak-570.144-naga-31.0.1";
    let (m0, p0) = make_sample_pack(
        ShaderSmArch::Sm75,
        COMPILER_A,
        toolchain,
        0x10,
        false,
        false,
    );
    let (m1, p1) = make_sample_pack(
        ShaderSmArch::Sm75,
        COMPILER_A,
        toolchain,
        0x10,
        false,
        false,
    );
    let (m2, p2) = make_sample_pack(
        ShaderSmArch::Sm75,
        COMPILER_A,
        toolchain,
        0x10,
        false,
        false,
    );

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
    let report = verify_reproducible_pack_builds(&captures)
        .expect("3 identical offline CRNP v2 captures pass");
    assert_eq!(report.verified_builds, 3);
    assert_eq!(report.entry_count, 3);
    assert_eq!(report.target_sm, ShaderSmArch::Sm75);
    assert_eq!(report.compiler_id, COMPILER_A);
    assert_eq!(report.pack_sha256, m0.pack_sha256);

    // Wrong capture count fails closed.
    assert!(matches!(
        verify_reproducible_pack_builds(&captures[..2]),
        Err(ReproducibilityMismatch::InvalidBuildCount {
            expected: 3,
            got: 2
        })
    ));

    // Single-byte SASS drift fails closed with exact entry point diagnosis.
    let (m_sass_drift, p_sass_drift) =
        make_sample_pack(ShaderSmArch::Sm75, COMPILER_A, toolchain, 0x10, true, false);
    let sass_err = verify_reproducible_pack_builds(&[
        captures[0],
        captures[1],
        PackBuildCapture {
            manifest: &m_sass_drift,
            pack_bytes: &p_sass_drift,
        },
    ])
    .unwrap_err();
    assert!(matches!(
        sass_err,
        ReproducibilityMismatch::SassDigestDrift {
            build_index: 2,
            index: 1,
            ref entry_point,
            ..
        } if entry_point == "fs_main"
    ));

    // Compiler-ID drift fails closed.
    let (m_cid_drift, p_cid_drift) = make_sample_pack(
        ShaderSmArch::Sm75,
        COMPILER_B,
        toolchain,
        0x10,
        false,
        false,
    );
    let cid_err = verify_reproducible_pack_builds(&[
        captures[0],
        captures[1],
        PackBuildCapture {
            manifest: &m_cid_drift,
            pack_bytes: &p_cid_drift,
        },
    ])
    .unwrap_err();
    assert_eq!(
        cid_err,
        ReproducibilityMismatch::CompilerIdDrift {
            build_index: 2,
            expected: COMPILER_A,
            got: COMPILER_B,
        }
    );

    // Entry-order drift fails closed even when underlying shader blobs match individually.
    let (m_order_drift, p_order_drift) =
        make_sample_pack(ShaderSmArch::Sm75, COMPILER_A, toolchain, 0x10, false, true);
    let order_err = verify_reproducible_pack_builds(&[
        captures[0],
        captures[1],
        PackBuildCapture {
            manifest: &m_order_drift,
            pack_bytes: &p_order_drift,
        },
    ])
    .unwrap_err();
    assert!(matches!(
        order_err,
        ReproducibilityMismatch::EntryOrderDrift {
            build_index: 2,
            index: 0,
            ..
        }
    ));

    // CRNP v1 or offline_linux_free=false or compiler_id=0 packs must reject fail-closed.
    let raw_v1 = encode_crnp_v1_pack(
        75,
        &[(
            m0.entries[0].source_hash,
            m0.entries[0].entry_hash,
            &make_crnv(75, ShaderStage::Vertex, 0x10, None),
        )],
    );
    assert_eq!(raw_v1[0..4], CRNP_MAGIC.to_le_bytes());
    let mut bad_ver = m0.clone();
    bad_ver.format_version = 1;
    assert_eq!(
        verify_pack_manifest_and_archive(&bad_ver, &p0),
        Err(ShaderPackStoreError::InvalidFormatVersion {
            expected: 2,
            got: 1
        })
    );
    let mut linux_dep = m0.clone();
    linux_dep.offline_linux_free = false;
    assert_eq!(
        verify_pack_manifest_and_archive(&linux_dep, &p0),
        Err(ShaderPackStoreError::LinuxDependencyPresent)
    );
}

#[test]
fn multi_sm_isolation_and_cross_sm_compiler_rejections() {
    let io = SimulatedEspIo::default();
    let mut store = ShaderPackStore::new(COMPILER_A);
    let mut active_bank = None;

    let (m75, p75) = make_sample_pack(ShaderSmArch::Sm75, COMPILER_A, b"tc-v1", 0x10, false, false);
    let (m86, p86) = make_sample_pack(ShaderSmArch::Sm86, COMPILER_A, b"tc-v1", 0x20, false, false);
    let (m89, p89) = make_sample_pack(ShaderSmArch::Sm89, COMPILER_A, b"tc-v1", 0x30, false, false);

    install_recovery_tx(
        &io,
        &mut store,
        &mut active_bank,
        ShaderSmArch::Sm75,
        m75.clone(),
        &p75,
    )
    .expect("sm_75 recovery");
    install_recovery_tx(
        &io,
        &mut store,
        &mut active_bank,
        ShaderSmArch::Sm86,
        m86.clone(),
        &p86,
    )
    .expect("sm_86 recovery");
    install_recovery_tx(
        &io,
        &mut store,
        &mut active_bank,
        ShaderSmArch::Sm89,
        m89.clone(),
        &p89,
    )
    .expect("sm_89 recovery");

    // Promote a newer sm_86 Stable pack: sm_75 and sm_89 must stay isolated at Recovery!
    let (m86_v2, p86_v2) =
        make_sample_pack(ShaderSmArch::Sm86, COMPILER_A, b"tc-v2", 0x40, false, false);
    stage_candidate_tx(
        &io,
        &mut store,
        &mut active_bank,
        ShaderSmArch::Sm86,
        m86_v2.clone(),
        &p86_v2,
        false,
    )
    .expect("stage sm_86 candidate");
    promote_candidate_tx(
        &io,
        &mut store,
        &mut active_bank,
        ShaderSmArch::Sm86,
        &p86_v2,
        None,
    )
    .expect("promote sm_86 candidate");

    assert_eq!(
        store.slot(ShaderSmArch::Sm75).active_slot,
        ActivePackSlot::Recovery
    );
    assert_eq!(store.slot(ShaderSmArch::Sm75).active_manifest(), Some(&m75));
    assert_eq!(
        store.slot(ShaderSmArch::Sm86).active_slot,
        ActivePackSlot::Stable
    );
    assert_eq!(
        store.slot(ShaderSmArch::Sm86).active_manifest(),
        Some(&m86_v2)
    );
    assert_eq!(
        store.slot(ShaderSmArch::Sm89).active_slot,
        ActivePackSlot::Recovery
    );
    assert_eq!(store.slot(ShaderSmArch::Sm89).active_manifest(), Some(&m89));

    // Cross-SM activation/staging rejected fail-closed without mutating store.
    let gen_before = store.generation;
    assert_eq!(
        stage_candidate_tx(
            &io,
            &mut store,
            &mut active_bank,
            ShaderSmArch::Sm75,
            m86_v2.clone(),
            &p86_v2,
            true,
        ),
        Err(ShaderPackStoreError::SmMismatch {
            expected: 75,
            got: 86
        })
    );
    assert_eq!(store.generation, gen_before);
    assert_eq!(
        ShaderSmArch::from_u32(70),
        Err(ShaderPackStoreError::UnsupportedSm(70))
    );

    // Cross-compiler_id rejected fail-closed; Recovery remains immutable.
    let (m75_bad_cid, p75_bad_cid) = make_sample_pack(
        ShaderSmArch::Sm75,
        COMPILER_B,
        b"tc-other",
        0x50,
        false,
        false,
    );
    assert_eq!(
        stage_candidate_tx(
            &io,
            &mut store,
            &mut active_bank,
            ShaderSmArch::Sm75,
            m75_bad_cid,
            &p75_bad_cid,
            false,
        ),
        Err(ShaderPackStoreError::CompilerIdMismatch {
            expected: COMPILER_A,
            got: COMPILER_B
        })
    );
    assert_eq!(
        install_recovery_tx(
            &io,
            &mut store,
            &mut active_bank,
            ShaderSmArch::Sm75,
            m75,
            &p75
        ),
        Err(ShaderPackStoreError::RecoveryAlreadyPinned(
            ShaderSmArch::Sm75
        ))
    );
}

#[test]
fn promotion_requires_durable_confirmation_and_rolls_back_candidate_stable_recovery() {
    let io = SimulatedEspIo::default();
    let mut store = ShaderPackStore::new(COMPILER_A);
    let mut active_bank = None;

    let (m_rec, p_rec) = make_sample_pack(
        ShaderSmArch::Sm75,
        COMPILER_A,
        b"tc-rec",
        0x10,
        false,
        false,
    );
    let (m_stb, p_stb) = make_sample_pack(
        ShaderSmArch::Sm75,
        COMPILER_A,
        b"tc-stb",
        0x20,
        false,
        false,
    );
    let (m_cand, p_cand) = make_sample_pack(
        ShaderSmArch::Sm75,
        COMPILER_A,
        b"tc-cand",
        0x30,
        false,
        false,
    );

    install_recovery_tx(
        &io,
        &mut store,
        &mut active_bank,
        ShaderSmArch::Sm75,
        m_rec.clone(),
        &p_rec,
    )
    .unwrap();
    stage_candidate_tx(
        &io,
        &mut store,
        &mut active_bank,
        ShaderSmArch::Sm75,
        m_stb.clone(),
        &p_stb,
        false,
    )
    .unwrap();
    promote_candidate_tx(
        &io,
        &mut store,
        &mut active_bank,
        ShaderSmArch::Sm75,
        &p_stb,
        None,
    )
    .unwrap();
    assert_eq!(
        store.slot(ShaderSmArch::Sm75).active_slot,
        ActivePackSlot::Stable
    );
    assert_eq!(store.promotions, 1);

    // Stage candidate as trial active.
    stage_candidate_tx(
        &io,
        &mut store,
        &mut active_bank,
        ShaderSmArch::Sm75,
        m_cand.clone(),
        &p_cand,
        true,
    )
    .unwrap();
    assert_eq!(
        store.slot(ShaderSmArch::Sm75).active_slot,
        ActivePackSlot::Candidate
    );

    // 1a. Silent dropped write (unconfirmed durable write) during promotion MUST NOT promote!
    io.set_fault(FaultMode::DropWrite);
    let gen_before_fail = store.generation;
    let err = promote_candidate_tx(
        &io,
        &mut store,
        &mut active_bank,
        ShaderSmArch::Sm75,
        &p_cand,
        None,
    )
    .unwrap_err();
    assert!(matches!(
        err,
        ShaderPackStoreError::Persist(ShaderStorePersistError::AbortedClean(_))
    ));
    assert_eq!(store.generation, gen_before_fail);
    assert_eq!(store.promotions, 1);
    assert_eq!(store.slot(ShaderSmArch::Sm75).stable.as_ref(), Some(&m_stb));

    // 1b. Readback mismatch when write landed with unconfirmed readback MUST NOT promote either!
    io.set_fault(FaultMode::CorruptReadback { flip_byte: 4 });
    let rb_err = promote_candidate_tx(
        &io,
        &mut store,
        &mut active_bank,
        ShaderSmArch::Sm75,
        &p_cand,
        None,
    )
    .unwrap_err();
    assert!(matches!(
        rb_err,
        ShaderPackStoreError::Persist(ShaderStorePersistError::Ambiguous(_))
    ));
    assert_eq!(store.generation, gen_before_fail);
    assert_eq!(store.promotions, 1);
    assert_eq!(store.slot(ShaderSmArch::Sm75).stable.as_ref(), Some(&m_stb));
    // Realign media state to clean current generation before continuing with rollback checks.
    commit_store_to(&io, &store, gen_before_fail.saturating_add(1), Some(0)).unwrap();
    store.generation = gen_before_fail + 2;
    active_bank = Some(1);

    // 2. Defective candidate verification (archive mismatch) auto-rolls back Candidate -> Stable!
    let bad_err = promote_candidate_tx(
        &io,
        &mut store,
        &mut active_bank,
        ShaderSmArch::Sm75,
        &p_stb, // wrong pack for staged candidate!
        None,
    )
    .unwrap_err();
    assert_eq!(bad_err, ShaderPackStoreError::ArchiveDigestMismatch);
    assert_eq!(store.slot(ShaderSmArch::Sm75).candidate, None);
    assert_eq!(
        store.slot(ShaderSmArch::Sm75).active_slot,
        ActivePackSlot::Stable
    );
    assert_eq!(
        store.slot(ShaderSmArch::Sm75).active_manifest(),
        Some(&m_stb)
    );
    assert_eq!(store.rollbacks, 1);

    // 3. Explicit rollback from Stable -> Recovery preserves immutable Recovery; further rollback fails cleanly.
    let (slot, _) = rollback_sm_tx(&io, &mut store, &mut active_bank, ShaderSmArch::Sm75)
        .expect("Stable -> Recovery rollback succeeds");
    assert_eq!(slot, ActivePackSlot::Recovery);
    assert_eq!(store.slot(ShaderSmArch::Sm75).stable, None);
    assert_eq!(
        store.slot(ShaderSmArch::Sm75).active_manifest(),
        Some(&m_rec)
    );
    assert_eq!(store.rollbacks, 2);
    assert_eq!(
        rollback_sm_tx(&io, &mut store, &mut active_bank, ShaderSmArch::Sm75),
        Err(ShaderPackStoreError::NoRollbackTarget(ShaderSmArch::Sm75))
    );

    // 4. Clean 3-build reproducibility-gated promotion succeeds.
    stage_candidate_tx(
        &io,
        &mut store,
        &mut active_bank,
        ShaderSmArch::Sm75,
        m_cand.clone(),
        &p_cand,
        false,
    )
    .unwrap();
    let captures = [
        PackBuildCapture {
            manifest: &m_cand,
            pack_bytes: &p_cand,
        },
        PackBuildCapture {
            manifest: &m_cand,
            pack_bytes: &p_cand,
        },
        PackBuildCapture {
            manifest: &m_cand,
            pack_bytes: &p_cand,
        },
    ];
    promote_candidate_tx(
        &io,
        &mut store,
        &mut active_bank,
        ShaderSmArch::Sm75,
        &p_cand,
        Some(&captures),
    )
    .expect("reproducibility-verified promotion succeeds");
    assert_eq!(
        store.slot(ShaderSmArch::Sm75).active_slot,
        ActivePackSlot::Stable
    );
    assert_eq!(
        store.slot(ShaderSmArch::Sm75).active_manifest(),
        Some(&m_cand)
    );
    assert_eq!(store.promotions, 2);
}

#[test]
fn hundred_cycle_power_loss_and_torn_crc_recovery_preserves_provenance() {
    let io = SimulatedEspIo::default();
    let mut store = ShaderPackStore::new(COMPILER_A);
    let mut active_bank = None;

    let (m75_rec, p75_rec) = make_sample_pack(
        ShaderSmArch::Sm75,
        COMPILER_A,
        b"baseline-75",
        0x01,
        false,
        false,
    );
    install_recovery_tx(
        &io,
        &mut store,
        &mut active_bank,
        ShaderSmArch::Sm75,
        m75_rec.clone(),
        &p75_rec,
    )
    .unwrap();
    stage_candidate_tx(
        &io,
        &mut store,
        &mut active_bank,
        ShaderSmArch::Sm75,
        m75_rec.clone(),
        &p75_rec,
        false,
    )
    .unwrap();
    promote_candidate_tx(
        &io,
        &mut store,
        &mut active_bank,
        ShaderSmArch::Sm75,
        &p75_rec,
        None,
    )
    .unwrap();

    for cycle in 0u8..100 {
        let sm = match cycle % 3 {
            0 => ShaderSmArch::Sm75,
            1 => ShaderSmArch::Sm86,
            _ => ShaderSmArch::Sm89,
        };
        let (m, p) = make_sample_pack(
            sm,
            COMPILER_A,
            &[b'c', cycle],
            cycle.wrapping_add(0x10),
            false,
            false,
        );
        if sm != ShaderSmArch::Sm75 && store.slot(sm).recovery.is_none() {
            install_recovery_tx(&io, &mut store, &mut active_bank, sm, m.clone(), &p).unwrap();
        }

        let prev_gen = store.generation;
        let prev_bank = active_bank.expect("active bank initialized");
        let prev_snapshot = store.clone();

        // Every 3rd cycle injects a torn write / partial power loss on the INACTIVE destination bank.
        if cycle % 3 == 0 {
            let fault = match (cycle / 3) % 5 {
                0 => FaultMode::PartialWriteError { keep_bytes: 27 },
                1 => FaultMode::TruncateWrite { keep_bytes: 63 },
                2 => FaultMode::CorruptWrite { flip_byte: 12 },
                3 => FaultMode::DropWrite,
                _ => FaultMode::FailWrite("NVMe write interrupted"),
            };
            io.set_fault(fault);
            let err = stage_candidate_tx(&io, &mut store, &mut active_bank, sm, m, &p, false)
                .unwrap_err();
            assert!(
                matches!(
                    err,
                    ShaderPackStoreError::Persist(ShaderStorePersistError::AbortedClean(_))
                ),
                "cycle {cycle}: expected clean abort, got {err}"
            );
            assert_eq!(store, prev_snapshot);
            assert_eq!(active_bank, Some(prev_bank));
        } else {
            stage_candidate_tx(&io, &mut store, &mut active_bank, sm, m, &p, false).unwrap();
            promote_candidate_tx(&io, &mut store, &mut active_bank, sm, &p, None).unwrap();
            assert!(store.generation > prev_gen);

            // Corrupt the INACTIVE sibling bank after commit (simulating stale torn half-sector) and reboot-restore!
            let inactive_bank = 1 - active_bank.unwrap();
            let corrupt_mode = match cycle % 3 {
                1 => CorruptKind::FlipCrcBit,
                2 => CorruptKind::Truncate(18),
                _ => CorruptKind::CorruptMagic,
            };
            io.corrupt_bank(SHADER_STORE_BANKS[inactive_bank], corrupt_mode);
        }

        // Reboot recovery must preserve exact committed state & never lose Recovery/Stable provenance.
        let restored = restore_store_from(&io, COMPILER_A);
        assert!(!restored.should_suspend_store());
        assert_eq!(restored.active_bank, active_bank);
        assert_eq!(restored.store, store);
        assert_eq!(
            restored.store.slot(ShaderSmArch::Sm75).recovery.as_ref(),
            Some(&m75_rec)
        );
        assert!(restored.store.slot(ShaderSmArch::Sm75).stable.is_some());
        // Check status JSON encodes cleanly on every cycle.
        let status = restored.store.to_status_json(
            restored.active_bank,
            restored.unreadable_banks,
            restored.corrupt_banks,
            None,
            &restored.warnings,
        );
        assert!(status.contains("\"magic\":\"CRNSHD01\""));
        assert!(status.contains("\"sm\":75"));
        assert!(status.contains("\"sm\":86"));
        assert!(status.contains("\"sm\":89"));
    }

    // Dual-bank total corruption MUST suspend fail-closed instead of silently resetting.
    io.set_fault(FaultMode::FailRead("simulated I/O read fault on bank 0"));
    let io_fault = restore_store_from(&io, COMPILER_A);
    assert!(io_fault.should_suspend_store());
    assert_eq!(io_fault.unreadable_banks, 1);

    io.corrupt_bank(SHADER_STORE_BANKS[0], CorruptKind::FlipCrcBit);
    io.corrupt_bank(SHADER_STORE_BANKS[1], CorruptKind::CorruptMagic);
    let dual_corrupt = restore_store_from(&io, COMPILER_A);
    assert!(dual_corrupt.should_suspend_store());
    assert_eq!(dual_corrupt.active_bank, None);
    assert_eq!(dual_corrupt.corrupt_banks, 2);

    // Direct preflight check: destination holding newer generation aborts cleanly without mutating.
    let clean_io = SimulatedEspIo::default();
    let mut newer_store = ShaderPackStore::new(COMPILER_A);
    newer_store.generation = 10;
    let (_, _) = commit_store_to(&clean_io, &newer_store, 9, None).unwrap(); // writes bank 0 gen=10
    let mut older = ShaderPackStore::new(COMPILER_A);
    older.generation = 1;
    let preflight_err = commit_store_to(&clean_io, &older, 1, Some(1)).unwrap_err();
    assert!(matches!(
        preflight_err,
        ShaderStorePersistError::AbortedClean(_)
    ));
}
