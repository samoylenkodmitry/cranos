#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::block_volume::PhysicalExtent;
use cranos_runtime::cargo_pipeline::{
    ArtifactKind, ArtifactStore, MemoryArtifactStore, StoredArtifact, ValidatedBuildScriptOutput,
    parse_build_script_stdout, parse_build_script_stdout_into,
};
use cranos_runtime::container_mount_policy::{
    AccessOp, BindMountRule, ContainerId, ContainerIsolationSpec, ContainerMountBroker,
    MAX_AUDIT_ENTRIES, MountAccess, MountPathScratch, PortalGrantRequest, PortalLifetime,
    PortalScope, VolumeId,
};
use cranos_runtime::ddc_bootstrap::{
    BootstrapChainLink, BootstrapChainStage, DdcCertificateLedger, DdcCorpusCase, DdcRunArtifact,
    DdcSeedToolchain, DdcStageOutput, MAX_DDC_CERTIFICATES, MinimalSeedSpec, SeedAuditReport,
    SeedIsaSubset, audit_bootstrap_chain, audit_minimal_seed, audit_minimal_seed_into,
    build_minimal_static_seed_elf, compute_seed_transcript_hash, sha256_bytes, verify_ddc_proof,
};
use cranos_runtime::display_topology::{
    ConnectedOutput, ConnectorMode, DisplayProfileStore, DisplayTopology, LayoutArrangement,
    MonitorConfigPatch, TopologyUpdate,
};
use cranos_runtime::lock::{File as LockFile, Protection as LockProtection};
use cranos_runtime::registry::{File as RegFile, Registry, Value as RegValue};
use cranos_runtime::session_end::{Disks, Goal, Origin, Program, ProgramRef, SessionEnd, Way};
use cranos_runtime::storage_service::{FsKind, PartitionDesc, StorageLeaseTable};
use cranos_runtime::store_keys::{Keys as StoreKeys, Outside as StoreOutside};
use cranos_runtime::windows_disk::WindowsDisk;

struct CountingAlloc;

thread_local! {
    static TRACK: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static BYTES: Cell<usize> = const { Cell::new(0) };
    static REALLOCS: Cell<usize> = const { Cell::new(0) };
}

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK.with(|t| {
            if t.get() {
                ALLOCS.with(|c| c.set(c.get() + 1));
                BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TRACK.with(|t| {
            if t.get() {
                ALLOCS.with(|c| c.set(c.get() + 1));
                REALLOCS.with(|r| r.set(r.get() + 1));
                BYTES.with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    ALLOCS.with(|c| c.set(0));
    BYTES.with(|b| b.set(0));
    REALLOCS.with(|r| r.set(0));
    TRACK.with(|t| t.set(true));
    let res = f();
    TRACK.with(|t| t.set(false));
    (
        res,
        ALLOCS.with(Cell::get),
        BYTES.with(Cell::get),
        REALLOCS.with(Cell::get),
    )
}

fn verify_allocator_canary() {
    let (bx, allocs, bytes, _) = measure_allocs(|| black_box(Box::new([0xA5u8; 64])));
    assert!(allocs >= 1, "canary allocation was not observed");
    assert!(bytes >= 64, "canary bytes too small: {bytes}");
    assert_eq!(bx[0], 0xA5);
    drop(bx);
}

// ---------- Helpers: Registry ----------

struct MemRegFile(Vec<u8>);

impl RegFile for &mut MemRegFile {
    fn read(&mut self, at: u64, to: &mut [u8]) -> Result<(), &'static str> {
        let off = at as usize;
        to.copy_from_slice(self.0.get(off..off + to.len()).ok_or("outside")?);
        Ok(())
    }

    fn write(&mut self, at: u64, from: &[u8]) -> Result<(), &'static str> {
        let off = at as usize;
        self.0
            .get_mut(off..off + from.len())
            .ok_or("outside")?
            .copy_from_slice(from);
        Ok(())
    }
}

fn build_empty_regf(bins: u32) -> MemRegFile {
    let size = bins * 4096;
    let mut file = vec![0u8; 4096 + size as usize];
    file[..4].copy_from_slice(b"regf");
    file[4..8].copy_from_slice(&1u32.to_le_bytes());
    file[8..12].copy_from_slice(&1u32.to_le_bytes());
    file[20..24].copy_from_slice(&1u32.to_le_bytes());
    file[36..40].copy_from_slice(&32u32.to_le_bytes());
    file[40..44].copy_from_slice(&size.to_le_bytes());
    let sum = file[..508]
        .as_chunks::<4>()
        .0
        .iter()
        .fold(0u32, |acc, &w| acc ^ u32::from_le_bytes(w));
    file[508..512].copy_from_slice(&sum.to_le_bytes());

    for bin in 0..bins {
        let off = 4096 + (bin * 4096) as usize;
        file[off..off + 4].copy_from_slice(b"hbin");
        file[off + 4..off + 8].copy_from_slice(&(bin * 4096).to_le_bytes());
        file[off + 8..off + 12].copy_from_slice(&4096u32.to_le_bytes());
        if bin == 0 {
            let mut root = vec![0u8; 76 + 4];
            root[..2].copy_from_slice(b"nk");
            root[2..4].copy_from_slice(&0x002Cu16.to_le_bytes());
            root[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
            root[28..32].copy_from_slice(&u32::MAX.to_le_bytes());
            root[32..36].copy_from_slice(&u32::MAX.to_le_bytes());
            root[40..44].copy_from_slice(&u32::MAX.to_le_bytes());
            root[44..48].copy_from_slice(&120u32.to_le_bytes());
            root[48..52].copy_from_slice(&u32::MAX.to_le_bytes());
            root[72..74].copy_from_slice(&4u16.to_le_bytes());
            root[76..80].copy_from_slice(b"Root");
            let root_cell = (-(88i32) as u32).to_le_bytes();
            file[off + 32..off + 36].copy_from_slice(&root_cell);
            file[off + 36..off + 36 + root.len()].copy_from_slice(&root);

            let mut sk = vec![0u8; 40];
            sk[..2].copy_from_slice(b"sk");
            sk[4..8].copy_from_slice(&120u32.to_le_bytes());
            sk[8..12].copy_from_slice(&120u32.to_le_bytes());
            sk[12..16].copy_from_slice(&1u32.to_le_bytes());
            sk[16..20].copy_from_slice(&20u32.to_le_bytes());
            let sk_cell = (-(48i32) as u32).to_le_bytes();
            file[off + 120..off + 124].copy_from_slice(&sk_cell);
            file[off + 124..off + 124 + sk.len()].copy_from_slice(&sk);

            let free_sz = (4096 - 168) as u32;
            file[off + 168..off + 172].copy_from_slice(&free_sz.to_le_bytes());
        } else {
            let free_sz = (4096 - 32) as u32;
            file[off + 32..off + 36].copy_from_slice(&free_sz.to_le_bytes());
        }
    }
    MemRegFile(file)
}

// ---------- Helpers: container_mount_policy ----------

fn make_mount_broker() -> (ContainerMountBroker, ContainerId) {
    let mut broker = ContainerMountBroker::new();
    let cid = ContainerId::new("box-app").unwrap();
    let mut spec = ContainerIsolationSpec::minimal(cid.clone());
    spec.shared_group = Some(String::from("grp-main"));
    spec.allow_gpu = true;
    spec.persist_home = true;
    spec.mounts = vec![
        BindMountRule {
            volume: VolumeId::new("proj0").unwrap(),
            host_subpath: String::from("/work/repo"),
            guest_mount_path: String::from("/mnt/work"),
            access: MountAccess::ReadWrite,
            follow_symlinks_within_root: true,
        },
        BindMountRule {
            volume: VolumeId::new("proj0").unwrap(),
            host_subpath: String::from("/work/repo/secrets"),
            guest_mount_path: String::from("/mnt/work/secrets"),
            access: MountAccess::Hidden,
            follow_symlinks_within_root: false,
        },
        BindMountRule {
            volume: VolumeId::new("media0").unwrap(),
            host_subpath: String::from("/shared"),
            guest_mount_path: String::from("/mnt/media"),
            access: MountAccess::ReadOnly,
            follow_symlinks_within_root: false,
        },
    ];
    broker.register_container(spec).unwrap();
    let _ = broker
        .grant_portal(PortalGrantRequest {
            container_id: cid.clone(),
            volume: VolumeId::new("proj0").unwrap(),
            host_path: String::from("/docs/report.pdf"),
            scope: PortalScope::SingleFile,
            access: MountAccess::ReadOnly,
            lifetime: PortalLifetime::Persistent,
            now_ms: 1000,
        })
        .unwrap();
    (broker, cid)
}

// ---------- Helpers: ddc_bootstrap ----------

fn make_ddc_fixture() -> (
    MinimalSeedSpec,
    Vec<u8>,
    DdcRunArtifact,
    Vec<BootstrapChainLink>,
) {
    let source = b"; minimal auditable x86_64 stage0 seed\nxor eax, eax\nret\n";
    let transcript = b"human-audit:hex0-v1:pass3";
    let elf = build_minimal_static_seed_elf(&[0x31, 0xC0, 0xC3], 0x40_1000);
    let src_sha = sha256_bytes(source);
    let bin_sha = sha256_bytes(&elf);
    let tx_sha =
        compute_seed_transcript_hash(src_sha, bin_sha, SeedIsaSubset::Hex0Minimal, transcript);
    let spec = MinimalSeedSpec {
        seed_name: String::from("cranos-hex0-seed"),
        origin_lineage: String::from("manual-audit-hex0"),
        isa_subset: SeedIsaSubset::Hex0Minimal,
        source_sha256: src_sha,
        expected_binary_sha256: bin_sha,
        transcript_sha256: tx_sha,
        binary_bytes: elf,
    };

    let s_a = sha256_bytes(b"cranos-rustc-source-v1");
    let t_sha = sha256_bytes(b"seed-trusted-bin");
    let u_sha = sha256_bytes(b"seed-untrusted-bin");
    let c_t_sha = sha256_bytes(b"stage1-trusted");
    let c_u_sha = sha256_bytes(b"stage1-untrusted");
    let c_conv_bytes = b"stage2-converged-compiler-binary-v1".to_vec();
    let c_conv_sha = sha256_bytes(&c_conv_bytes);
    let prod_sha = sha256_bytes(b"production-cranos-rustc");
    let corpus = vec![DdcCorpusCase {
        name: String::from("kernel_arith"),
        input_sha256: sha256_bytes(b"fn add(a: u64, b: u64) -> u64 { a + b }"),
        output_sha256: sha256_bytes(b"kernel_arith_elf"),
    }];
    let run = DdcRunArtifact {
        source_tree_sha256: s_a,
        seed_trusted: DdcSeedToolchain {
            name: String::from("mrustc-seed"),
            origin_lineage: String::from("cpp-mrustc-lineage"),
            target_triple: String::from("x86_64-unknown-cranos"),
            compiler_sha256: t_sha,
        },
        seed_untrusted: DdcSeedToolchain {
            name: String::from("rustc-upstream"),
            origin_lineage: String::from("llvm-rust-lineage"),
            target_triple: String::from("x86_64-unknown-cranos"),
            compiler_sha256: u_sha,
        },
        stage1_trusted: DdcStageOutput {
            parent_compiler_sha256: t_sha,
            source_tree_sha256: s_a,
            compiler_sha256: c_t_sha,
            compiler_size_bytes: 1024,
            binary_sample: b"c_t_sample".to_vec(),
            corpus_cases: corpus.clone(),
        },
        stage1_untrusted: DdcStageOutput {
            parent_compiler_sha256: u_sha,
            source_tree_sha256: s_a,
            compiler_sha256: c_u_sha,
            compiler_size_bytes: 1028,
            binary_sample: b"c_u_sample".to_vec(),
            corpus_cases: corpus.clone(),
        },
        stage2_trusted: DdcStageOutput {
            parent_compiler_sha256: c_t_sha,
            source_tree_sha256: s_a,
            compiler_sha256: c_conv_sha,
            compiler_size_bytes: c_conv_bytes.len() as u64,
            binary_sample: c_conv_bytes.clone(),
            corpus_cases: corpus.clone(),
        },
        stage2_untrusted: DdcStageOutput {
            parent_compiler_sha256: c_u_sha,
            source_tree_sha256: s_a,
            compiler_sha256: c_conv_sha,
            compiler_size_bytes: c_conv_bytes.len() as u64,
            binary_sample: c_conv_bytes,
            corpus_cases: corpus,
        },
    };
    let links = vec![
        BootstrapChainLink {
            stage: BootstrapChainStage::Stage0MinimalSeed,
            label: String::from("stage0"),
            parent_compiler_sha256: tx_sha,
            source_sha256: src_sha,
            output_compiler_sha256: bin_sha,
        },
        BootstrapChainLink {
            stage: BootstrapChainStage::Stage1Intermediate,
            label: String::from("stage1"),
            parent_compiler_sha256: bin_sha,
            source_sha256: sha256_bytes(b"stage1-src"),
            output_compiler_sha256: c_t_sha,
        },
        BootstrapChainLink {
            stage: BootstrapChainStage::Stage2DdcVerified,
            label: String::from("stage2-ddc"),
            parent_compiler_sha256: c_t_sha,
            source_sha256: s_a,
            output_compiler_sha256: c_conv_sha,
        },
        BootstrapChainLink {
            stage: BootstrapChainStage::ProductionRustc,
            label: String::from("prod-rustc"),
            parent_compiler_sha256: c_conv_sha,
            source_sha256: s_a,
            output_compiler_sha256: prod_sha,
        },
    ];
    (spec, transcript.to_vec(), run, links)
}

// ---------- Helpers: display_topology ----------

fn make_dual_outputs() -> Vec<ConnectedOutput> {
    vec![
        ConnectedOutput {
            connector_id: 1,
            name: String::from("eDP-1"),
            crtc: 10,
            current_mode: Some(ConnectorMode {
                width: 1920,
                height: 1080,
                refresh_mhz: 144_000,
                preferred: true,
            }),
            modes: vec![
                ConnectorMode {
                    width: 1920,
                    height: 1080,
                    refresh_mhz: 144_000,
                    preferred: true,
                },
                ConnectorMode {
                    width: 1920,
                    height: 1080,
                    refresh_mhz: 60_000,
                    preferred: false,
                },
            ],
        },
        ConnectedOutput {
            connector_id: 2,
            name: String::from("HDMI-A-1"),
            crtc: 11,
            current_mode: Some(ConnectorMode {
                width: 3840,
                height: 2160,
                refresh_mhz: 60_000,
                preferred: true,
            }),
            modes: vec![
                ConnectorMode {
                    width: 3840,
                    height: 2160,
                    refresh_mhz: 60_000,
                    preferred: true,
                },
                ConnectorMode {
                    width: 2560,
                    height: 1440,
                    refresh_mhz: 120_000,
                    preferred: false,
                },
            ],
        },
    ]
}

struct DummyOutside;
impl StoreOutside for DummyOutside {
    fn write(
        &mut self,
        _name: cranos_runtime::store_keys::Name,
        _bytes: &[u8],
    ) -> Result<(), String> {
        Ok(())
    }
    fn retire(&mut self, _id: &cranos_runtime::store_keys::Id) -> Result<(), String> {
        Ok(())
    }
}

#[test]
fn equivalence_all_eight_modules() {
    // 1. container_mount_policy
    let (mut broker, cid) = make_mount_broker();
    let mut mscratch = MountPathScratch::new();
    let owned_auth = broker
        .authorize_guest_path(&cid, "/mnt/work/src/main.rs", AccessOp::Write, 2000, None)
        .unwrap();
    let bor_auth = broker
        .authorize_guest_path_borrowed(
            cid.as_str(),
            "/mnt/work/src/main.rs",
            AccessOp::Write,
            2001,
            None,
            &mut mscratch,
        )
        .unwrap();
    assert_eq!(owned_auth.host_path, bor_auth.host_path);
    assert_eq!(owned_auth.volume.as_str(), bor_auth.volume);
    let vis_owned = broker.list_visible_mounts(&cid, 2001).unwrap();
    let mut vis_buf = Vec::new();
    let spec_ref = broker
        .list_visible_mounts_into(cid.as_str(), 2001, &mut vis_buf)
        .unwrap();
    assert_eq!(spec_ref.container_id, vis_owned.spec.container_id);
    assert_eq!(vis_buf, vis_owned.visible_mounts);
    let encoded_pol = broker.encode_policy();
    let decoded_pol = ContainerMountBroker::decode_policy(&encoded_pol).unwrap();
    assert_eq!(decoded_pol.encode_policy(), encoded_pol);

    // 2. store_keys: fail-closed write when table unreadable + encode_table_into
    let mut keys = StoreKeys::at_start(
        LockFile::Unreadable,
        LockFile::Missing,
        &LockProtection::Open,
        None,
    );
    let mut out_io = DummyOutside;
    let mut tbl_buf = Vec::new();
    assert!(!keys.encode_table_into(&mut tbl_buf));
    let rng = |buf: &mut [u8]| -> Result<(), &'static str> {
        buf.fill(0x55);
        Ok(())
    };
    assert!(keys.write(None, &rng, &mut out_io).is_err());
    // Ready table encodes cleanly into reused buffer
    let ready_keys = StoreKeys::new();
    assert!(ready_keys.encode_table_into(&mut tbl_buf));
    assert!(!tbl_buf.is_empty());

    // 3. registry: for_each_name matches names() bit-for-bit
    let mut reg_mem = build_empty_regf(4);
    {
        let mut reg = Registry::open(&mut reg_mem).unwrap();
        let k = reg.find_or_create(r"Software\CranOS").unwrap();
        for i in 0..16u32 {
            let vname = format!("KeyVal_{i:02}");
            reg.set(k, &vname, &RegValue::Number(i)).unwrap();
        }
        let owned_names = reg.names(k).unwrap();
        let mut visited = Vec::new();
        reg.for_each_name(k, |s| visited.push(String::from(s)))
            .unwrap();
        assert_eq!(owned_names, visited);
    }

    // 4. cargo_pipeline: >20 cfgs/envs sort_unstable parity + enforce_budget_bytes + encode_crnart01_into
    let mut bs_stdout = String::new();
    for i in (0..32).rev() {
        bs_stdout.push_str(&format!("cargo:rustc-cfg=feat_{i:02}\n"));
        bs_stdout.push_str(&format!("cargo:rustc-env=VAR_{i:02}=val_{i:02}\n"));
        bs_stdout.push_str(&format!("cargo:rerun-if-changed=src/mod_{i:02}.rs\n"));
    }
    let parsed_owned = parse_build_script_stdout(&bs_stdout, None).unwrap();
    let mut parsed_reused = ValidatedBuildScriptOutput::default();
    let mut dir_scratch = String::new();
    parse_build_script_stdout_into(&bs_stdout, None, &mut parsed_reused, &mut dir_scratch).unwrap();
    assert_eq!(parsed_owned, parsed_reused);
    assert_eq!(parsed_owned.cfgs.len(), 32);
    assert_eq!(parsed_owned.envs.len(), 32);

    let mut store = MemoryArtifactStore::with_capacity(64);
    for i in 0..40u8 {
        store.put(
            [i; 32],
            StoredArtifact::new(ArtifactKind::Object, vec![i; 64], None),
        );
    }
    let mut snap = Vec::new();
    store.encode_crnart01_into(&mut snap).unwrap();
    let decoded = MemoryArtifactStore::decode_crnart01(&snap).unwrap();
    assert_eq!(decoded.entry_count(), 40);
    let evicted = store.enforce_budget_bytes(640);
    assert_eq!(evicted, 30);
    assert_eq!(store.entry_count(), 10);

    // 5. storage_service: files_of_service_into, looked_at_into, snapshot_into, open_late_into
    let mut lease = StorageLeaseTable::new();
    assert!(lease.register_partition(PartitionDesc {
        vol_name: String::from("vol0"),
        disk_idx: 0,
        part_num: 1,
        byte_start: 4096 * 16,
        byte_len: 4096 * 1024,
        sector_size: 512,
        fs_kind: FsKind::Ext4,
        is_esp: false,
        writable_backing: true,
        volume_id: vec![1, 2, 3, 4],
    }));
    assert!(lease.register_partition(PartitionDesc {
        vol_name: String::from("ntfs0"),
        disk_idx: 0,
        part_num: 2,
        byte_start: 4096 * 2048,
        byte_len: 4096 * 1024,
        sector_size: 512,
        fs_kind: FsKind::Ntfs,
        is_esp: false,
        writable_backing: true,
        volume_id: vec![5, 6, 7, 8],
    }));
    let _cid_file = lease
        .claim_file(
            0,
            "/vol0/swap.img",
            vec![PhysicalExtent {
                log_start: 0,
                phys_start: 4096 * 32,
                len: 4096 * 8,
            }],
        )
        .unwrap();
    let (lease_gen, slots) = lease.claim_partitions_for_service(|_| true);
    assert_eq!(slots.len(), 2);
    let mut f_into = Vec::new();
    lease.files_of_service_into(lease_gen, &mut f_into);
    assert_eq!(f_into, lease.files_of_service(lease_gen));
    let mut snap_into = Vec::new();
    lease.snapshot_into(&mut snap_into);
    assert_eq!(snap_into, lease.snapshot());
    let mut vol_buf = String::new();
    let mut ser_buf = String::new();
    assert!(lease.open_late_into(lease_gen, 0, &mut vol_buf, &mut ser_buf));
    assert_eq!(vol_buf, "vol0");
    assert!(!ser_buf.is_empty());
    let mut looked = Vec::new();
    lease.looked_at_into(0, None, &[(4096 * 2048, WindowsDisk::Asleep)], &mut looked);
    assert_eq!(looked.len(), 1);
    assert_eq!(looked[0].0, "ntfs0");

    // 6. ddc_bootstrap: audit_minimal_seed_into + ledger ring recycling
    let (seed_spec, transcript, ddc_run, links) = make_ddc_fixture();
    let rep_owned = audit_minimal_seed(&seed_spec, &transcript).unwrap();
    let mut rep_reused = SeedAuditReport {
        seed_name: String::new(),
        origin_lineage: String::new(),
        isa_subset: SeedIsaSubset::Hex0Minimal,
        binary_bytes_len: 0,
        load_segment_count: 0,
        entry_vaddr: 0,
        source_sha256: [0; 32],
        binary_sha256: [0; 32],
        transcript_sha256: [0; 32],
    };
    audit_minimal_seed_into(&seed_spec, &transcript, &mut rep_reused).unwrap();
    assert_eq!(rep_owned, rep_reused);
    let verdict = verify_ddc_proof(&ddc_run).unwrap();
    let chain = audit_bootstrap_chain(&rep_owned, &verdict, &links).unwrap();
    let mut ledger = DdcCertificateLedger::new();
    for i in 0..(MAX_DDC_CERTIFICATES + 8) {
        let cert = ledger
            .record_verified_ref(1_000 + i as u64, &ddc_run, &verdict, &chain)
            .unwrap();
        assert_eq!(cert.cert_seq, (i + 1) as u64);
    }
    assert_eq!(ledger.certificates().len(), MAX_DDC_CERTIFICATES);
    assert_eq!(
        ledger.latest().unwrap().cert_seq,
        (MAX_DDC_CERTIFICATES + 8) as u64
    );

    // 7. session_end: zero-fmt write_status_json_into with control char escaping
    let mut end = SessionEnd::new();
    end.request(Goal::PowerOff, Origin::Person, 100_000_000_000)
        .unwrap();
    let progs = vec![
        Program {
            id: 1,
            name: String::from("App\x07One"),
            way: Way::Request,
            alive_ns: 100_000_000_000,
            open: true,
            ignores_end: false,
            picture: None,
        },
        Program {
            id: 2,
            name: String::from("App\"Two"),
            way: Way::Request,
            alive_ns: 100_000_000_000,
            open: true,
            ignores_end: false,
            picture: None,
        },
    ];
    let _ = end.update(100_000_000_000, progs, Disks::InUse);
    let mut json = String::new();
    end.write_status_json_into(100_000_000_000, &mut json);
    assert!(json.contains("\"App\\u0007One\""));
    assert!(json.contains("\"App\\\"Two\""));
    assert!(json.ends_with("}\n"));

    // 8. display_topology: apply_update_into matches apply_update bit-for-bit
    let outputs = make_dual_outputs();
    let mut store_a = DisplayProfileStore::new();
    let mut store_b = DisplayProfileStore::new();
    let upd = TopologyUpdate {
        arrangement: Some(LayoutArrangement::ExtendRight),
        primary: Some(String::from("HDMI-A-1")),
        reset_auto: false,
        monitors: vec![MonitorConfigPatch {
            name: String::from("HDMI-A-1"),
            width: Some(2560),
            height: Some(1440),
            refresh_mhz: Some(120_000),
            scale_pct: Some(125),
            x: None,
            y: None,
            enabled: Some(true),
            primary: Some(true),
        }],
    };
    let topo_a = DisplayTopology::apply_update(&outputs, &mut store_a, &upd, None).unwrap();
    let mut topo_b = DisplayTopology::reconcile(&outputs, &store_b, None).unwrap();
    DisplayTopology::apply_update_into(&outputs, &mut store_b, &upd, None, &mut topo_b).unwrap();
    assert_eq!(topo_a, topo_b);
    assert_eq!(store_a, store_b);
}

#[test]
fn adversarial_probes_fail_closed() {
    let mut probes = 0usize;

    // 1. container_mount_policy (100 probes)
    let (mut broker, cid) = make_mount_broker();
    let mut mscratch = MountPathScratch::new();
    for i in 0..50 {
        let bad_path = format!("/mnt/work/../../etc/shadow_{i}");
        assert!(
            broker
                .authorize_guest_path_borrowed(
                    cid.as_str(),
                    &bad_path,
                    AccessOp::Read,
                    2000,
                    None,
                    &mut mscratch
                )
                .is_err()
        );
        probes += 1;
    }
    for i in 0..50 {
        let hidden = format!("/mnt/work/secrets/key_{i}.pem");
        assert!(
            broker
                .authorize_guest_path_borrowed(
                    cid.as_str(),
                    &hidden,
                    AccessOp::Read,
                    2000,
                    None,
                    &mut mscratch
                )
                .is_err()
        );
        probes += 1;
    }

    // 2. store_keys (60 probes: unreadable table always fails closed)
    let mut keys = StoreKeys::at_start(
        LockFile::Unreadable,
        LockFile::Missing,
        &LockProtection::Open,
        None,
    );
    let mut out_io = DummyOutside;
    for i in 0..60u8 {
        let rng = |buf: &mut [u8]| -> Result<(), &'static str> {
            buf.fill(i);
            Ok(())
        };
        assert!(keys.write(None, &rng, &mut out_io).is_err());
        probes += 1;
    }

    // 3. registry (60 probes)
    for i in 0..60u8 {
        let mut corrupt = MemRegFile(vec![i; 512]);
        assert!(Registry::open(&mut corrupt).is_err());
        probes += 1;
    }

    // 4. cargo_pipeline (100 probes)
    let mut bs_out = ValidatedBuildScriptOutput::default();
    let mut dscratch = String::new();
    for i in 0..50 {
        let bad = format!("cargo:rustc-flags=-C link-arg=-Wl,{i}\n");
        assert!(parse_build_script_stdout_into(&bad, None, &mut bs_out, &mut dscratch).is_err());
        probes += 1;
    }
    for i in 0..50u8 {
        let bad_blob = vec![i; 64];
        assert!(MemoryArtifactStore::decode_crnart01(&bad_blob).is_err());
        probes += 1;
    }

    // 5. storage_service (80 probes)
    let mut lease = StorageLeaseTable::new();
    for i in 0..40 {
        let p = format!("/vol0/empty_{i}.img");
        assert!(lease.claim_file(0, &p, Vec::new()).is_err());
        probes += 1;
    }
    lease
        .claim_file(
            0,
            "/vol0/live.img",
            vec![PhysicalExtent {
                log_start: 0,
                phys_start: 4096 * 10,
                len: 4096 * 4,
            }],
        )
        .unwrap();
    for i in 0..40 {
        let p = format!("/vol0/overlap_{i}.img");
        assert!(
            lease
                .claim_file(
                    0,
                    &p,
                    vec![PhysicalExtent {
                        log_start: 0,
                        phys_start: 4096 * 11,
                        len: 4096 * 2,
                    }]
                )
                .is_err()
        );
        probes += 1;
    }

    // 6. ddc_bootstrap (80 probes)
    let (seed_spec, transcript, ddc_run, _) = make_ddc_fixture();
    let mut rep = SeedAuditReport {
        seed_name: String::new(),
        origin_lineage: String::new(),
        isa_subset: SeedIsaSubset::Hex0Minimal,
        binary_bytes_len: 0,
        load_segment_count: 0,
        entry_vaddr: 0,
        source_sha256: [0; 32],
        binary_sha256: [0; 32],
        transcript_sha256: [0; 32],
    };
    for i in 0..40u8 {
        let mut bad_tx = transcript.clone();
        bad_tx[0] ^= i.wrapping_add(1);
        assert!(audit_minimal_seed_into(&seed_spec, &bad_tx, &mut rep).is_err());
        probes += 1;
    }
    for i in 0..40u8 {
        let mut bad_run = ddc_run.clone();
        bad_run.seed_untrusted.compiler_sha256 = bad_run.seed_trusted.compiler_sha256;
        bad_run.stage1_untrusted.compiler_size_bytes += u64::from(i);
        assert!(verify_ddc_proof(&bad_run).is_err());
        probes += 1;
    }

    // 7. display_topology (80 probes — includes transactional in-place rollback verification)
    let outputs = make_dual_outputs();
    let mut store = DisplayProfileStore::new();
    let mut topo = DisplayTopology::reconcile(&outputs, &store, None).unwrap();
    let seed_upd = TopologyUpdate {
        arrangement: Some(LayoutArrangement::ExtendRight),
        primary: Some(String::from("eDP-1")),
        reset_auto: false,
        monitors: Vec::new(),
    };
    DisplayTopology::apply_update_into(&outputs, &mut store, &seed_upd, None, &mut topo).unwrap();
    let store_snapshot = store.clone();
    for i in 0..40 {
        let bad = TopologyUpdate {
            arrangement: Some(LayoutArrangement::Single(format!("DP-GHOST-{i}"))),
            primary: None,
            reset_auto: false,
            monitors: Vec::new(),
        };
        assert!(
            DisplayTopology::apply_update_into(&outputs, &mut store, &bad, None, &mut topo)
                .is_err()
        );
        assert_eq!(store, store_snapshot);
        probes += 1;
    }
    for i in 0..40u16 {
        let bad = TopologyUpdate {
            arrangement: Some(LayoutArrangement::Mirror),
            primary: Some(String::from("HDMI-A-1")),
            reset_auto: false,
            monitors: vec![
                MonitorConfigPatch {
                    name: String::from("HDMI-A-1"),
                    width: None,
                    height: None,
                    refresh_mhz: None,
                    scale_pct: Some(150),
                    x: None,
                    y: None,
                    enabled: None,
                    primary: None,
                },
                MonitorConfigPatch {
                    name: String::from("eDP-1"),
                    width: None,
                    height: None,
                    refresh_mhz: None,
                    scale_pct: Some(500 + i),
                    x: None,
                    y: None,
                    enabled: None,
                    primary: None,
                },
            ],
        };
        assert!(
            DisplayTopology::apply_update_into(&outputs, &mut store, &bad, None, &mut topo)
                .is_err()
        );
        assert_eq!(store, store_snapshot);
        probes += 1;
    }

    assert!(probes >= 550, "expected >= 550 probes, got {probes}");
}

#[test]
fn steady_state_zero_alloc_proof() {
    verify_allocator_canary();

    // 1. container_mount_policy: recycled audit ring + borrowed auth + list_visible_mounts_into + encode_policy_into
    let (mut broker, cid) = make_mount_broker();
    let mut mscratch = MountPathScratch::new();
    // Fill the 512-entry audit ring so steady-state recycles existing entries cleanly
    for i in 0..(MAX_AUDIT_ENTRIES + 4) {
        let _ = broker
            .authorize_guest_path_borrowed(
                cid.as_str(),
                "/mnt/work/src/main.rs",
                AccessOp::Write,
                10_000 + i as u64,
                None,
                &mut mscratch,
            )
            .unwrap();
    }
    let mut vis_buf = Vec::new();
    let _ = broker
        .list_visible_mounts_into(cid.as_str(), 20_000, &mut vis_buf)
        .unwrap();
    let mut pol_buf = String::with_capacity(2048);
    broker.encode_policy_into(&mut pol_buf);

    let (_, a, b, r) = measure_allocs(|| {
        for i in 0..1_000u64 {
            let auth_len = broker
                .authorize_guest_path_borrowed(
                    cid.as_str(),
                    "/mnt/work/src/main.rs",
                    AccessOp::Write,
                    30_000 + i,
                    None,
                    &mut mscratch,
                )
                .unwrap()
                .host_path
                .len();
            let _ = broker
                .list_visible_mounts_into(cid.as_str(), 30_000 + i, &mut vis_buf)
                .unwrap();
            broker.encode_policy_into(&mut pol_buf);
            black_box((auth_len, vis_buf.len(), pol_buf.len()));
        }
    });
    assert_eq!(
        (a, b, r),
        (0, 0, 0),
        "container_mount_policy steady state allocated: ({a}, {b}, {r})"
    );

    // 2. registry: for_each_name + get_into + find
    let mut reg_mem = build_empty_regf(4);
    {
        let mut reg = Registry::open(&mut reg_mem).unwrap();
        let k = reg.find_or_create(r"Software\CranOS").unwrap();
        for i in 0..12u32 {
            let vname = format!("Setting_{i:02}");
            reg.set(k, &vname, &RegValue::Number(i)).unwrap();
        }
        let mut val_out = Vec::with_capacity(64);
        let _ = reg.find(r"Software\CranOS").unwrap();
        let _ = reg.get_into(k, "Setting_05", &mut val_out).unwrap();
        reg.for_each_name(k, |s| {
            black_box(s.len());
        })
        .unwrap();
        let (_, a, b, r) = measure_allocs(|| {
            for _ in 0..1_000 {
                let found = reg.find(r"Software\CranOS").unwrap().unwrap();
                let _ = reg.get_into(found, "Setting_05", &mut val_out).unwrap();
                let mut total_len = 0usize;
                reg.for_each_name(found, |s| total_len += s.len()).unwrap();
                black_box((val_out.len(), total_len));
            }
        });
        assert_eq!(
            (a, b, r),
            (0, 0, 0),
            "registry steady state allocated: ({a}, {b}, {r})"
        );
    }

    // 3. cargo_pipeline: parse_build_script_stdout_into (>20 cfgs/envs!) + encode_crnart01_into
    let mut bs_stdout = String::new();
    for i in (0..28).rev() {
        bs_stdout.push_str(&format!("cargo:rustc-cfg=feat_{i:02}\n"));
        bs_stdout.push_str(&format!("cargo:rustc-env=ENV_{i:02}=val_{i:02}\n"));
        bs_stdout.push_str(&format!("cargo:rerun-if-changed=src/f_{i:02}.rs\n"));
    }
    let mut bs_out = ValidatedBuildScriptOutput::default();
    let mut dscratch = String::with_capacity(256);
    parse_build_script_stdout_into(&bs_stdout, None, &mut bs_out, &mut dscratch).unwrap();
    let mut store = MemoryArtifactStore::with_capacity(64);
    for i in 0..32u8 {
        store.put(
            [i; 32],
            StoredArtifact::new(ArtifactKind::Object, vec![i; 64], None),
        );
    }
    let mut crnart_buf = Vec::with_capacity(8192);
    store.encode_crnart01_into(&mut crnart_buf).unwrap();
    let (_, a, b, r) = measure_allocs(|| {
        for _ in 0..400 {
            parse_build_script_stdout_into(&bs_stdout, None, &mut bs_out, &mut dscratch).unwrap();
            store.encode_crnart01_into(&mut crnart_buf).unwrap();
            black_box((bs_out.output_sha256[0], crnart_buf.len()));
        }
    });
    assert_eq!(
        (a, b, r),
        (0, 0, 0),
        "cargo_pipeline steady state allocated: ({a}, {b}, {r})"
    );

    // 4. storage_service: files_of_service_into + snapshot_into + looked_at_into + open_late_into
    let mut lease = StorageLeaseTable::new();
    lease.register_partition(PartitionDesc {
        vol_name: String::from("vol0"),
        disk_idx: 0,
        part_num: 1,
        byte_start: 4096 * 16,
        byte_len: 4096 * 1024,
        sector_size: 512,
        fs_kind: FsKind::Ext4,
        is_esp: false,
        writable_backing: true,
        volume_id: vec![1, 2, 3, 4],
    });
    lease
        .claim_file(
            0,
            "/vol0/swap.img",
            vec![PhysicalExtent {
                log_start: 0,
                phys_start: 4096 * 32,
                len: 4096 * 8,
            }],
        )
        .unwrap();
    let (lease_gen, _) = lease.claim_partitions_for_service(|_| true);
    let mut f_buf = Vec::new();
    lease.files_of_service_into(lease_gen, &mut f_buf);
    let mut snap_buf = Vec::new();
    lease.snapshot_into(&mut snap_buf);
    let mut vol_buf = String::with_capacity(32);
    let mut ser_buf = String::with_capacity(32);
    assert!(lease.open_late_into(lease_gen, 0, &mut vol_buf, &mut ser_buf));
    let mut looked_buf = Vec::with_capacity(4);
    lease.looked_at_into(0, None, &[], &mut looked_buf);
    let (_, a, b, r) = measure_allocs(|| {
        for _ in 0..1_000 {
            lease.files_of_service_into(lease_gen, &mut f_buf);
            lease.snapshot_into(&mut snap_buf);
            let ok = lease.open_late_into(lease_gen, 0, &mut vol_buf, &mut ser_buf);
            lease.looked_at_into(0, None, &[], &mut looked_buf);
            black_box((f_buf.len(), snap_buf.len(), ok, ser_buf.len()));
        }
    });
    assert_eq!(
        (a, b, r),
        (0, 0, 0),
        "storage_service steady state allocated: ({a}, {b}, {r})"
    );

    // 5. ddc_bootstrap: audit_minimal_seed_into + ledger ring recycling (at MAX_DDC_CERTIFICATES)
    let (seed_spec, transcript, ddc_run, links) = make_ddc_fixture();
    let mut rep = audit_minimal_seed(&seed_spec, &transcript).unwrap();
    let verdict = verify_ddc_proof(&ddc_run).unwrap();
    let chain = audit_bootstrap_chain(&rep, &verdict, &links).unwrap();
    let mut ledger = DdcCertificateLedger::new();
    for i in 0..MAX_DDC_CERTIFICATES {
        let _ = ledger
            .record_verified_ref(i as u64, &ddc_run, &verdict, &chain)
            .unwrap();
    }
    let (_, a, b, r) = measure_allocs(|| {
        for i in 0..500u64 {
            audit_minimal_seed_into(&seed_spec, &transcript, &mut rep).unwrap();
            let c = ledger
                .record_verified_ref(10_000 + i, &ddc_run, &verdict, &chain)
                .unwrap();
            black_box((rep.entry_vaddr, c.cert_seq));
        }
    });
    assert_eq!(
        (a, b, r),
        (0, 0, 0),
        "ddc_bootstrap steady state allocated: ({a}, {b}, {r})"
    );

    // 6. session_end: update_refs_into + view_into + write_status_json_into + waiting_for_into
    let mut end = SessionEnd::new();
    end.request(Goal::PowerOff, Origin::Person, 100_000_000_000)
        .unwrap();
    let pref = [ProgramRef {
        id: 1,
        name: "Editor\x07",
        way: Way::Request,
        alive_ns: 100_000_000_000,
        open: true,
        ignores_end: false,
        picture: None,
    }];
    let mut steps = Vec::with_capacity(8);
    let mut view_slot = None;
    let mut json_buf = String::with_capacity(512);
    let mut wait_buf = Vec::new();
    end.update_refs_into(100_000_000_000, &pref, &Disks::InUse, &mut steps);
    end.view_into(100_000_000_000, &mut view_slot);
    end.write_status_json_into(100_000_000_000, &mut json_buf);
    end.waiting_for_into(&mut wait_buf);
    let (_, a, b, r) = measure_allocs(|| {
        for i in 0..1_000u64 {
            let t = 100_000_000_000 + i * 1_000_000;
            end.update_refs_into(t, &pref, &Disks::InUse, &mut steps);
            end.view_into(t, &mut view_slot);
            end.write_status_json_into(t, &mut json_buf);
            end.waiting_for_into(&mut wait_buf);
            black_box((steps.len(), json_buf.len(), wait_buf.len()));
        }
    });
    assert_eq!(
        (a, b, r),
        (0, 0, 0),
        "session_end steady state allocated: ({a}, {b}, {r})"
    );

    // 7. display_topology: reconcile_into + apply_update_into (8-head stack array, in-place store)
    let outputs = make_dual_outputs();
    let mut disp_store = DisplayProfileStore::new();
    let mut topo = DisplayTopology::reconcile(&outputs, &disp_store, None).unwrap();
    let upd = TopologyUpdate {
        arrangement: Some(LayoutArrangement::ExtendRight),
        primary: Some(String::from("HDMI-A-1")),
        reset_auto: false,
        monitors: vec![MonitorConfigPatch {
            name: String::from("HDMI-A-1"),
            width: Some(2560),
            height: Some(1440),
            refresh_mhz: Some(120_000),
            scale_pct: Some(125),
            x: None,
            y: None,
            enabled: Some(true),
            primary: Some(true),
        }],
    };
    DisplayTopology::apply_update_into(&outputs, &mut disp_store, &upd, None, &mut topo).unwrap();
    let (_, a, b, r) = measure_allocs(|| {
        for _ in 0..2_000 {
            DisplayTopology::reconcile_into(&outputs, &disp_store, None, &mut topo).unwrap();
            DisplayTopology::apply_update_into(&outputs, &mut disp_store, &upd, None, &mut topo)
                .unwrap();
            black_box(topo.virtual_physical_width);
        }
    });
    assert_eq!(
        (a, b, r),
        (0, 0, 0),
        "display_topology steady state allocated: ({a}, {b}, {r})"
    );
}

fn run_abab(name: &str, iters: usize, mut baseline: impl FnMut(), mut optimized: impl FnMut()) {
    for _ in 0..5 {
        baseline();
        optimized();
    }
    let mut base_ns = 0u128;
    let mut opt_ns = 0u128;
    let mut base_allocs = 0usize;
    let mut opt_allocs = 0usize;
    for round in 0..4 {
        if round % 2 == 0 {
            let t0 = Instant::now();
            let (_, a, _, _) = measure_allocs(|| {
                for _ in 0..iters {
                    baseline();
                }
            });
            base_ns += t0.elapsed().as_nanos();
            base_allocs += a;

            let t1 = Instant::now();
            let (_, a, _, _) = measure_allocs(|| {
                for _ in 0..iters {
                    optimized();
                }
            });
            opt_ns += t1.elapsed().as_nanos();
            opt_allocs += a;
        } else {
            let t1 = Instant::now();
            let (_, a, _, _) = measure_allocs(|| {
                for _ in 0..iters {
                    optimized();
                }
            });
            opt_ns += t1.elapsed().as_nanos();
            opt_allocs += a;

            let t0 = Instant::now();
            let (_, a, _, _) = measure_allocs(|| {
                for _ in 0..iters {
                    baseline();
                }
            });
            base_ns += t0.elapsed().as_nanos();
            base_allocs += a;
        }
    }
    let b_ms = base_ns as f64 / 1_000_000.0;
    let o_ms = opt_ns as f64 / 1_000_000.0;
    let speedup = if o_ms > 0.0 { b_ms / o_ms } else { 0.0 };
    println!(
        "ABAB {name:32} | base={b_ms:7.2} ms ({base_allocs:7} allocs) | opt={o_ms:7.2} ms ({opt_allocs:7} allocs) | {speedup:6.2}x"
    );
}

#[test]
fn paired_abab_microbenchmarks() {
    // 1. container_mount_policy: authorize_guest_path (fresh scratch + owned) vs authorize_guest_path_borrowed
    let (mut broker_a, cid) = make_mount_broker();
    let (mut broker_b, _) = make_mount_broker();
    let mut mscratch = MountPathScratch::new();
    for i in 0..(MAX_AUDIT_ENTRIES + 4) {
        let _ = broker_a
            .authorize_guest_path_borrowed(
                cid.as_str(),
                "/mnt/work/src/main.rs",
                AccessOp::Write,
                i as u64,
                None,
                &mut mscratch,
            )
            .unwrap();
        let _ = broker_b
            .authorize_guest_path_borrowed(
                cid.as_str(),
                "/mnt/work/src/main.rs",
                AccessOp::Write,
                i as u64,
                None,
                &mut mscratch,
            )
            .unwrap();
    }
    run_abab(
        "mount_policy_auth_borrowed",
        2_000,
        || {
            let r = broker_a
                .authorize_guest_path(&cid, "/mnt/work/src/main.rs", AccessOp::Write, 50_000, None)
                .unwrap();
            black_box(r.host_path.len());
        },
        || {
            let r = broker_b
                .authorize_guest_path_borrowed(
                    cid.as_str(),
                    "/mnt/work/src/main.rs",
                    AccessOp::Write,
                    50_000,
                    None,
                    &mut mscratch,
                )
                .unwrap();
            black_box(r.host_path.len());
        },
    );

    // 2. container_mount_policy: list_visible_mounts vs list_visible_mounts_into
    let mut vis_buf = Vec::new();
    let _ = broker_b
        .list_visible_mounts_into(cid.as_str(), 50_000, &mut vis_buf)
        .unwrap();
    run_abab(
        "mount_policy_list_visible",
        2_000,
        || {
            let r = broker_a.list_visible_mounts(&cid, 50_000).unwrap();
            black_box(r.visible_mounts.len());
        },
        || {
            let s = broker_b
                .list_visible_mounts_into(cid.as_str(), 50_000, &mut vis_buf)
                .unwrap();
            black_box((s.container_id.as_str().len(), vis_buf.len()));
        },
    );

    // 3. registry: names() vs for_each_name()
    let mut reg_mem_a = build_empty_regf(4);
    let mut reg_a = Registry::open(&mut reg_mem_a).unwrap();
    let rk_a = reg_a.find_or_create(r"Software\CranOS").unwrap();
    let mut reg_mem_b = build_empty_regf(4);
    let mut reg_b = Registry::open(&mut reg_mem_b).unwrap();
    let rk_b = reg_b.find_or_create(r"Software\CranOS").unwrap();
    for i in 0..16u32 {
        let vname = format!("ValueName_{i:02}");
        reg_a.set(rk_a, &vname, &RegValue::Number(i)).unwrap();
        reg_b.set(rk_b, &vname, &RegValue::Number(i)).unwrap();
    }
    run_abab(
        "registry_for_each_name_16",
        1_000,
        || {
            let v = reg_a.names(rk_a).unwrap();
            black_box(v.len());
        },
        || {
            let mut sum = 0usize;
            reg_b.for_each_name(rk_b, |s| sum += s.len()).unwrap();
            black_box(sum);
        },
    );

    // 4. cargo_pipeline: parse_build_script_stdout vs parse_build_script_stdout_into (28 cfgs/envs)
    let mut bs_stdout = String::new();
    for i in (0..28).rev() {
        bs_stdout.push_str(&format!("cargo:rustc-cfg=feat_{i:02}\n"));
        bs_stdout.push_str(&format!("cargo:rustc-env=ENV_{i:02}=val_{i:02}\n"));
    }
    let mut bs_out = ValidatedBuildScriptOutput::default();
    let mut dscratch = String::with_capacity(256);
    parse_build_script_stdout_into(&bs_stdout, None, &mut bs_out, &mut dscratch).unwrap();
    run_abab(
        "cargo_pipeline_parse_bs_28",
        400,
        || {
            let r = parse_build_script_stdout(&bs_stdout, None).unwrap();
            black_box(r.output_sha256[0]);
        },
        || {
            parse_build_script_stdout_into(&bs_stdout, None, &mut bs_out, &mut dscratch).unwrap();
            black_box(bs_out.output_sha256[0]);
        },
    );

    // 5. storage_service: snapshot() + files_of_service() vs snapshot_into() + files_of_service_into()
    let mut lease = StorageLeaseTable::new();
    for idx in 0..8usize {
        lease.register_partition(PartitionDesc {
            vol_name: format!("vol{idx}"),
            disk_idx: 0,
            part_num: idx + 1,
            byte_start: 4096 * 2048 * (idx as u64 + 1),
            byte_len: 4096 * 1024,
            sector_size: 512,
            fs_kind: FsKind::Ext4,
            is_esp: false,
            writable_backing: true,
            volume_id: vec![idx as u8; 16],
        });
    }
    lease
        .claim_file(
            0,
            "/vol0/swap.img",
            vec![PhysicalExtent {
                log_start: 0,
                phys_start: 4096 * 2048 + 4096 * 8,
                len: 4096 * 8,
            }],
        )
        .unwrap();
    let (lease_gen, _) = lease.claim_partitions_for_service(|_| true);
    let mut snap_buf = Vec::new();
    lease.snapshot_into(&mut snap_buf);
    let mut files_buf = Vec::new();
    lease.files_of_service_into(lease_gen, &mut files_buf);
    run_abab(
        "storage_service_snap_and_files",
        2_000,
        || {
            let s = lease.snapshot();
            let f = lease.files_of_service(lease_gen);
            black_box((s.len(), f.len()));
        },
        || {
            lease.snapshot_into(&mut snap_buf);
            lease.files_of_service_into(lease_gen, &mut files_buf);
            black_box((snap_buf.len(), files_buf.len()));
        },
    );

    // 6. ddc_bootstrap: audit_minimal_seed vs audit_minimal_seed_into
    let (seed_spec, transcript, _, _) = make_ddc_fixture();
    let mut rep = audit_minimal_seed(&seed_spec, &transcript).unwrap();
    run_abab(
        "ddc_audit_minimal_seed_into",
        1_000,
        || {
            let r = audit_minimal_seed(&seed_spec, &transcript).unwrap();
            black_box(r.entry_vaddr);
        },
        || {
            audit_minimal_seed_into(&seed_spec, &transcript, &mut rep).unwrap();
            black_box(rep.entry_vaddr);
        },
    );

    // 7. display_topology: apply_update vs apply_update_into
    let outputs = make_dual_outputs();
    let mut store_a = DisplayProfileStore::new();
    let mut store_b = DisplayProfileStore::new();
    let mut topo_b = DisplayTopology::reconcile(&outputs, &store_b, None).unwrap();
    let upd = TopologyUpdate {
        arrangement: Some(LayoutArrangement::ExtendRight),
        primary: Some(String::from("HDMI-A-1")),
        reset_auto: false,
        monitors: vec![MonitorConfigPatch {
            name: String::from("HDMI-A-1"),
            width: Some(2560),
            height: Some(1440),
            refresh_mhz: Some(120_000),
            scale_pct: Some(125),
            x: None,
            y: None,
            enabled: Some(true),
            primary: Some(true),
        }],
    };
    let _ = DisplayTopology::apply_update(&outputs, &mut store_a, &upd, None).unwrap();
    DisplayTopology::apply_update_into(&outputs, &mut store_b, &upd, None, &mut topo_b).unwrap();
    run_abab(
        "display_topology_apply_update",
        1_000,
        || {
            let t = DisplayTopology::apply_update(&outputs, &mut store_a, &upd, None).unwrap();
            black_box(t.virtual_physical_width);
        },
        || {
            DisplayTopology::apply_update_into(&outputs, &mut store_b, &upd, None, &mut topo_b)
                .unwrap();
            black_box(topo_b.virtual_physical_width);
        },
    );
}
