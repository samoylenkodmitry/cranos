#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::app_model::{
    AddedToContainer, AppBackend, AppRecord, AppSource, CatalogIndex, ContainerProfile,
    ContainerTarget, WineLaunchRef, add_app_to_container, apply_saved_app_overrides,
    reconcile_promoted_container_config, resolve_wine_app_launch, resolve_wine_placement,
    validate_wine_app_launch_ref,
};
use cranos_runtime::build_graph::{
    ArtifactFingerprint, BuildEnvironment, BuildPlane, BuildRequest, DepKind, DependencySpec,
    IncrementalArtifactCache, PackageId, PackageSpec, PlanScratch, ResolveScratch,
    SandboxBuildDirectives, SandboxPolicyLimits, WorkspaceGraph, plan_execution_waves,
    plan_execution_waves_with_scratch,
};
use cranos_runtime::elf_link::{LinkConfig, LinkInput, LinkLayout, LinkScratch, link, link_into};
use cranos_runtime::gpu_protocol::{
    CreateBlobReq, FenceSubmissionLedger, Frame, FrameDecoder, FrameHeader, GrantedBlobPageTable,
    MapBlobRespRef, Opcode, PfnRun, ServiceBackingRegions, validate_pfn_runs_into,
    validate_pfn_runs_to_spans, write_frame_chunks_into_vec,
};
use cranos_runtime::gpu_service::{BlobCacheMode, ClientGrant, HOST_CARD_GEN, RevocationId};
use cranos_runtime::linux_app::{Entry, InstalledEntry};
use cranos_runtime::npt_plan::PAGE_4K;
use cranos_runtime::render::Backend;
use cranos_runtime::shader_handles::{
    CrnpStageKey, encode_crnp_v2_pack, encode_crnv_bytes_for_sm, fnv1a64,
};
use cranos_runtime::shader_pack_store::{
    ActivePackSlot, PackBuildCapture, ReproducibilityMismatch, SHADER_STORE_BANKS, ShaderPackInput,
    ShaderPackManifest, ShaderPackStore, ShaderPackStoreError, ShaderSmArch, ShaderStoreIo,
    build_provenance_manifest, commit_store_to_with_buf, install_recovery_tx, promote_candidate_tx,
    restore_store_from, rollback_sm_tx, sha256_bytes, stage_candidate_tx,
    verify_pack_manifest_and_archive, verify_reproducible_pack_builds,
};
use cranos_runtime::system_config::SystemConfig;
use cranos_runtime::vfs_bridge::{ContainerMount, MountMode};
use cranos_runtime::wgsl_pipeline::ShaderStage;
use sha2::{Digest, Sha256};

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
    let a = ALLOCS.with(Cell::get);
    let b = BYTES.with(Cell::get);
    let r = REALLOCS.with(Cell::get);
    (res, a, b, r)
}

fn verify_allocator_canary() {
    let (bx, allocs, bytes, _) = measure_allocs(|| black_box(Box::new([0xA5u8; 64])));
    assert!(allocs >= 1, "canary allocation was not observed");
    assert!(bytes >= 64, "canary bytes too small: {bytes}");
    assert_eq!(bx[0], 0xA5);
    drop(bx);
}

// ---------- Helpers: build_graph ----------

fn make_wide_workspace(leaf_count: usize, feature_count: usize) -> (WorkspaceGraph, BuildRequest) {
    let mut ws = WorkspaceGraph::new();
    let mut root_spec = PackageSpec::new(PackageId::new("root-app", "0.1.0"), [0xAA; 32]);
    let mut feat_names = Vec::with_capacity(feature_count);
    for f in 0..feature_count {
        let fname = format!("feat_{f:02}");
        root_spec = root_spec.with_feature(&fname, &[]);
        feat_names.push(fname);
    }
    for i in 0..leaf_count {
        let id = PackageId::new(&format!("leaf_{i:02}"), "0.1.0");
        let mut leaf = PackageSpec::new(id.clone(), [i as u8; 32]).with_feature("default", &[]);
        for f in 0..feature_count {
            leaf = leaf.with_feature(&format!("f_{f:02}"), &[]);
        }
        ws.add_package(leaf).unwrap();
        let dep = DependencySpec::required(id, DepKind::Normal);
        root_spec = root_spec.with_dep(dep);
    }
    let root_id = root_spec.id.clone();
    ws.add_package(root_spec).unwrap();
    let req = BuildRequest {
        root: root_id,
        root_plane: BuildPlane::TargetBin,
        default_features: true,
        features: feat_names,
    };
    (ws, req)
}

// ---------- Helpers: app_model ----------

fn make_linux_entry(image: &str, program: &str, label: &str, share_group: Option<&str>) -> Entry {
    Entry::new(
        String::from(image),
        String::from(program),
        String::from(label),
        true,
        true,
        false,
        None,
        Some(Backend::Venus),
        false,
        false,
        None,
        None,
        None,
        0,
        0,
    )
    .unwrap()
    .with_policy(true, Vec::new(), share_group.map(String::from))
    .unwrap()
    .with_home_dir(Some(String::from("/vol0/home/shared")))
    .unwrap()
}

fn standalone_link_config() -> LinkConfig {
    LinkConfig {
        layout: LinkLayout::Standalone,
        entry: String::from("_start"),
        gc_sections: true,
    }
}

fn make_wine_profile(id: &str, image: &str, mounts: Vec<ContainerMount>) -> ContainerProfile {
    let mut p =
        ContainerProfile::new_default(String::from(id), String::from("Wine"), String::from(image));
    p.mounts = mounts;
    p.home_dir = Some(String::from("/vol0/home/wine"));
    p
}

// ---------- Helpers: elf_link ----------

type RelaEntry = (u64, u32, u32, i64);
type TextSecRef<'a> = (&'a str, &'a [u8], &'a [RelaEntry]);
type TextSecOwned = (String, Vec<u8>, Vec<RelaEntry>);

fn build_relocatable_obj(
    text_secs: &[TextSecRef<'_>],
    syms: &[(&str, u8, u16, u64, u64)],
) -> Vec<u8> {
    let mut shstrtab = vec![0u8];
    let push_cstr = |tab: &mut Vec<u8>, s: &str| -> u32 {
        let off = tab.len() as u32;
        tab.extend_from_slice(s.as_bytes());
        tab.push(0);
        off
    };
    let n_shstr = push_cstr(&mut shstrtab, ".shstrtab");
    let n_str = push_cstr(&mut shstrtab, ".strtab");
    let n_sym = push_cstr(&mut shstrtab, ".symtab");

    let mut sec_name_offs = Vec::with_capacity(text_secs.len());
    let mut rela_name_offs = Vec::new();
    for (idx, (name, _, relas)) in text_secs.iter().enumerate() {
        sec_name_offs.push(push_cstr(&mut shstrtab, name));
        if !relas.is_empty() {
            rela_name_offs.push((idx, push_cstr(&mut shstrtab, &format!(".rela.s{idx}"))));
        }
    }

    let mut strtab = vec![0u8];
    let mut symtab = vec![0u8; 24];
    for &(name, bind, shndx, val, sz) in syms {
        let noff = push_cstr(&mut strtab, name);
        let mut ent = [0u8; 24];
        ent[0..4].copy_from_slice(&noff.to_le_bytes());
        ent[4] = bind << 4;
        ent[6..8].copy_from_slice(&shndx.to_le_bytes());
        ent[8..16].copy_from_slice(&val.to_le_bytes());
        ent[16..24].copy_from_slice(&sz.to_le_bytes());
        symtab.extend_from_slice(&ent);
    }

    let mut out = vec![0u8; 64];
    let align8 = |buf: &mut Vec<u8>| {
        while !buf.len().is_multiple_of(8) {
            buf.push(0);
        }
    };
    let push_blob = |buf: &mut Vec<u8>, data: &[u8]| -> (u64, u64) {
        align8(buf);
        let off = buf.len() as u64;
        buf.extend_from_slice(data);
        (off, data.len() as u64)
    };

    let (shstr_off, shstr_sz) = push_blob(&mut out, &shstrtab);
    let (str_off, str_sz) = push_blob(&mut out, &strtab);
    let (sym_off, sym_sz) = push_blob(&mut out, &symtab);

    let mut sec_spans = Vec::with_capacity(text_secs.len());
    for (_, data, _) in text_secs {
        sec_spans.push(push_blob(&mut out, data));
    }
    let mut rela_spans = Vec::with_capacity(rela_name_offs.len());
    for &(idx, name_off) in &rela_name_offs {
        let relas = text_secs[idx].2;
        let mut rdata = Vec::with_capacity(relas.len() * 24);
        for &(off, sym_i, r_type, addend) in relas {
            let info = (u64::from(sym_i) << 32) | u64::from(r_type);
            rdata.extend_from_slice(&off.to_le_bytes());
            rdata.extend_from_slice(&info.to_le_bytes());
            rdata.extend_from_slice(&addend.to_le_bytes());
        }
        let (off, sz) = push_blob(&mut out, &rdata);
        rela_spans.push((idx, name_off, off, sz));
    }

    align8(&mut out);
    let shoff = out.len() as u64;
    let push_shdr = |buf: &mut Vec<u8>,
                     name: u32,
                     sh_type: u32,
                     flags: u64,
                     off: u64,
                     sz: u64,
                     link: u32,
                     info: u32,
                     align: u64,
                     entsize: u64| {
        let mut sh = [0u8; 64];
        sh[0..4].copy_from_slice(&name.to_le_bytes());
        sh[4..8].copy_from_slice(&sh_type.to_le_bytes());
        sh[8..16].copy_from_slice(&flags.to_le_bytes());
        sh[24..32].copy_from_slice(&off.to_le_bytes());
        sh[32..40].copy_from_slice(&sz.to_le_bytes());
        sh[40..44].copy_from_slice(&link.to_le_bytes());
        sh[44..48].copy_from_slice(&info.to_le_bytes());
        sh[48..56].copy_from_slice(&align.to_le_bytes());
        sh[56..64].copy_from_slice(&entsize.to_le_bytes());
        buf.extend_from_slice(&sh);
    };

    push_shdr(&mut out, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    push_shdr(&mut out, n_shstr, 3, 0, shstr_off, shstr_sz, 0, 0, 1, 0);
    push_shdr(&mut out, n_str, 3, 0, str_off, str_sz, 0, 0, 1, 0);
    push_shdr(&mut out, n_sym, 2, 0, sym_off, sym_sz, 2, 1, 8, 24);
    for (idx, (off, sz)) in sec_spans.iter().enumerate() {
        let is_data = text_secs[idx].0.starts_with(".data");
        let flags = if is_data { 0x3 } else { 0x6 };
        push_shdr(
            &mut out,
            sec_name_offs[idx],
            1,
            flags,
            *off,
            *sz,
            0,
            0,
            16,
            0,
        );
    }
    for (idx, name_off, off, sz) in rela_spans {
        push_shdr(
            &mut out,
            name_off,
            4,
            0,
            off,
            sz,
            3,
            (idx + 4) as u32,
            8,
            24,
        );
    }

    let shnum = (4 + text_secs.len() + rela_name_offs.len()) as u16;
    out[0..4].copy_from_slice(b"\x7fELF");
    out[4] = 2;
    out[5] = 1;
    out[6] = 1;
    out[16..18].copy_from_slice(&1u16.to_le_bytes());
    out[18..20].copy_from_slice(&62u16.to_le_bytes());
    out[20..24].copy_from_slice(&1u32.to_le_bytes());
    out[40..48].copy_from_slice(&shoff.to_le_bytes());
    out[52..54].copy_from_slice(&64u16.to_le_bytes());
    out[58..60].copy_from_slice(&64u16.to_le_bytes());
    out[60..62].copy_from_slice(&shnum.to_le_bytes());
    out[62..64].copy_from_slice(&1u16.to_le_bytes());
    out
}

fn build_gnu_archive(members: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::from(&b"!<arch>\n"[..]);
    for &(name, data) in members {
        let mut hdr = [b' '; 60];
        let mut nbuf = format!("{name}/");
        nbuf.truncate(16);
        hdr[..nbuf.len()].copy_from_slice(nbuf.as_bytes());
        hdr[16..17].copy_from_slice(b"0");
        hdr[28..29].copy_from_slice(b"0");
        hdr[34..35].copy_from_slice(b"0");
        hdr[40..46].copy_from_slice(b"100644");
        let sz_s = format!("{}", data.len());
        hdr[48..48 + sz_s.len()].copy_from_slice(sz_s.as_bytes());
        hdr[58..60].copy_from_slice(b"`\n");
        out.extend_from_slice(&hdr);
        out.extend_from_slice(data);
        if data.len() % 2 == 1 {
            out.push(b'\n');
        }
    }
    out
}

fn build_gc_got_link_fixture() -> (Vec<u8>, Vec<u8>) {
    // Object 0: live _start + 48 dead functions + 1 live data symbol accessed via GOT.
    let mut text_secs: Vec<TextSecOwned> = Vec::new();
    // sec 4: .text.start -> calls helper_fn (PLT32) + loads global_val via GOTPCREL
    let start_code = vec![
        0xe8, 0, 0, 0, 0, // call helper_fn
        0x48, 0x8b, 0x05, 0, 0, 0, 0, // mov rax, [rip + global_val@GOTPCREL]
        0xc3, 0x90, 0x90, 0x90,
    ];
    text_secs.push((
        String::from(".text.start"),
        start_code,
        vec![(1, 2, 4, -4), (8, 3, 9, -4)],
    ));
    // sec 5: .data.val (live via GOTPCREL)
    text_secs.push((
        String::from(".data.val"),
        0x1234_5678_9abc_def0u64.to_le_bytes().to_vec(),
        vec![],
    ));
    // secs 6..54: 48 dead functions discarded by --gc-sections
    for i in 0..48 {
        text_secs.push((
            format!(".text.dead_{i:02}"),
            vec![0x90, 0x90, 0x90, 0xc3, 0x90, 0x90, 0x90, 0x90],
            vec![],
        ));
    }
    let refs: Vec<TextSecRef<'_>> = text_secs
        .iter()
        .map(|(n, d, r)| (n.as_str(), d.as_slice(), r.as_slice()))
        .collect();
    let mut syms: Vec<(String, u8, u16, u64, u64)> = vec![
        (String::from("_start"), 1, 4, 0, 16),
        (String::from("helper_fn"), 1, 0, 0, 0),
        (String::from("global_val"), 1, 5, 0, 8),
    ];
    for i in 0..48 {
        syms.push((format!("dead_fn_{i:02}"), 1, (6 + i) as u16, 0, 8));
    }
    let sym_refs: Vec<(&str, u8, u16, u64, u64)> = syms
        .iter()
        .map(|(n, b, s, v, sz)| (n.as_str(), *b, *s, *v, *sz))
        .collect();
    let main_obj = build_relocatable_obj(&refs, &sym_refs);

    // Archive with 1 needed member + 24 unused members
    let helper_obj = build_relocatable_obj(
        &[(
            ".text.helper",
            &[0x48, 0x31, 0xc0, 0xc3, 0x90, 0x90, 0x90, 0x90],
            &[],
        )],
        &[("helper_fn", 1, 4, 0, 8)],
    );
    let mut member_bufs = vec![(String::from("helper.o"), helper_obj)];
    for i in 0..24 {
        let m = build_relocatable_obj(
            &[(".text.unused", &[0xc3; 8], &[])],
            &[(&format!("unused_ar_{i:02}"), 1, 4, 0, 8)],
        );
        member_bufs.push((format!("u{i:02}.o"), m));
    }
    let m_refs: Vec<(&str, &[u8])> = member_bufs
        .iter()
        .map(|(n, b)| (n.as_str(), b.as_slice()))
        .collect();
    let ar = build_gnu_archive(&m_refs);
    (main_obj, ar)
}

// ---------- Helpers: shader_pack_store ----------

const TEST_COMPILER_ID: u64 = 0xA11C_E001_5700_0001;

fn make_shader_pack_n(
    sm: ShaderSmArch,
    count: usize,
    tag: u8,
    reverse_archive: bool,
) -> (ShaderPackManifest, Vec<u8>) {
    let mut names = Vec::with_capacity(count);
    let mut blobs = Vec::with_capacity(count);
    for i in 0..count {
        let stage = match i % 3 {
            0 => ShaderStage::Vertex,
            1 => ShaderStage::Fragment,
            _ => ShaderStage::Compute,
        };
        let stage_code = match stage {
            ShaderStage::Vertex => 0u32,
            ShaderStage::Fragment => 4u32,
            ShaderStage::Compute => 5u32,
        };
        let mut hdr = [0u32; 32];
        hdr[0] = sm.as_u32();
        hdr[1] = stage_code;
        let code = [tag.wrapping_add(i as u8); 48];
        let blob = encode_crnv_bytes_for_sm(sm.as_u32(), stage_code, 16, &hdr, &code);
        names.push((format!("entry_{i:03}"), stage, (i as u64 + 1) * 0x9E37));
        blobs.push(blob);
    }
    let inputs: Vec<ShaderPackInput<'_>> = names
        .iter()
        .enumerate()
        .map(|(i, (ep, stage, sh))| ShaderPackInput {
            wgsl_sha256: sha256_bytes(ep.as_bytes()),
            naga_ir_sha256: sha256_bytes(&[(i as u8) ^ tag; 8]),
            source_hash: *sh,
            overrides_hash: (i as u64) & 3,
            stage: *stage,
            entry_point: ep.as_str(),
        })
        .collect();
    let mut archive_entries: Vec<(CrnpStageKey, &[u8])> = inputs
        .iter()
        .zip(&blobs)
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
    if reverse_archive {
        archive_entries.reverse();
    }
    let pack = encode_crnp_v2_pack(sm.as_u32(), TEST_COMPILER_ID, &archive_entries);
    let manifest = build_provenance_manifest(
        sm,
        TEST_COMPILER_ID,
        sha256_bytes(b"CRANOS_TC_PASS3"),
        true,
        &inputs,
        &pack,
    )
    .expect("valid manifest");
    (manifest, pack)
}

#[derive(Default)]
struct MemEspIo {
    banks: RefCell<BTreeMap<String, Vec<u8>>>,
    fail_write: Cell<bool>,
    corrupt_readback: Cell<bool>,
}

impl ShaderStoreIo for MemEspIo {
    fn read_bank(&self, path: &str) -> Result<Option<Vec<u8>>, String> {
        let mut val = self.banks.borrow().get(path).cloned();
        if self.corrupt_readback.get()
            && let Some(ref mut v) = val
            && !v.is_empty()
        {
            v[0] ^= 0xFF;
        }
        Ok(val)
    }

    fn write_bank(&self, path: &str, data: &[u8]) -> Result<(), String> {
        if self.fail_write.get() {
            return Err(String::from("injected write failure"));
        }
        self.banks
            .borrow_mut()
            .insert(String::from(path), data.to_vec());
        Ok(())
    }
}

#[test]
fn equivalence_all_five_engines() {
    // 1. build_graph: PlanScratch::plan_resolved_graph & plan_execution_waves_with_scratch parity
    let (ws, req) = make_wide_workspace(32, 24);
    let env = BuildEnvironment::default();
    let empty_bs = BTreeMap::new();
    let mut rscratch = ResolveScratch::new();
    let resolved = ws.resolve_with_scratch(&req, &mut rscratch).unwrap();
    let mut pscratch = PlanScratch::new();
    let plan_ref = plan_execution_waves(&resolved, &env, None, &empty_bs).unwrap();
    let plan_sc =
        plan_execution_waves_with_scratch(&resolved, &env, None, &empty_bs, &mut pscratch).unwrap();
    assert_eq!(plan_ref, plan_sc);
    let sum_resolved = pscratch
        .plan_resolved_graph(&resolved, &env, None, &empty_bs)
        .unwrap();
    let sum_direct = ws
        .resolve_and_plan_into(&req, &mut rscratch, &mut pscratch, &env, None, &empty_bs)
        .unwrap();
    assert_eq!(sum_resolved.plan_sha256, plan_ref.plan_sha256);
    assert_eq!(sum_direct.plan_sha256, plan_ref.plan_sha256);
    assert_eq!(sum_resolved.waves, plan_ref.waves.len());
    assert_eq!(sum_resolved.units_planned, plan_ref.build_order.len());

    // Bounded IncrementalArtifactCache LRU overwrite pruning
    let mut cache = IncrementalArtifactCache::new(4, 1024);
    let fp = ArtifactFingerprint([0x42; 32]);
    let payload = vec![0x5Au8; 16];
    let sha: [u8; 32] = Sha256::digest(&payload).into();
    for _ in 0..64 {
        cache.insert(fp, sha, payload.clone()).unwrap();
    }
    assert_eq!(cache.len(), 1);
    assert_eq!(cache.get_verified(fp).unwrap().unwrap().payload, payload);

    // 2. app_model: long IDs, wine ref, mount reuse, overrides (300 apps), CatalogIndex wine lookup
    let long_img = "long_linux_container_image_name_thirty8";
    let long_prog = "custom_application_binary_runner_32";
    let mut entries = vec![
        make_linux_entry("desktop", "firefox", "Firefox", Some("desktop")),
        make_linux_entry(long_img, long_prog, "Long App", None),
        make_linux_entry("winebox", "wine", "Wine", Some("wine")),
    ];
    let saved = SystemConfig::default();
    let target = ContainerProfile::new_default(
        String::from("desktop_desktop"),
        String::from("Desktop"),
        String::from("desktop"),
    );
    let added = add_app_to_container(&mut entries, &saved, &target, "gimp", "GIMP").unwrap();
    assert!(added.catalog_changed);

    let wine_app = AppRecord {
        id: String::from("win_game"),
        label: String::from("Win Game"),
        source: AppSource::Windows,
        command: String::from("/ntfs2/games/Space/game.exe"),
        backend: AppBackend::LinuxWine,
        container_target: ContainerTarget::AnyShared,
        steam_app_id: None,
        library_root: Some(String::from("/ntfs2/games")),
    };
    let wref = validate_wine_app_launch_ref(&wine_app).unwrap();
    assert_eq!(
        wref,
        WineLaunchRef::LibraryMounted {
            host_root: "/ntfs2/games",
            relative_exe: "Space/game.exe",
        }
    );
    let wowned = resolve_wine_app_launch(&wine_app).unwrap();
    assert_eq!(wowned.spec.exe, "/host/winapp/Space/game.exe");
    let wine_prof = make_wine_profile(
        "wine_prof",
        "winebox",
        vec![ContainerMount {
            alias: String::from("customlib"),
            host_path: String::from("/ntfs2/games"),
            mode: MountMode::CopyOnWrite,
        }],
    );
    let profiles = vec![target.clone(), wine_prof];
    let idx = CatalogIndex::build(&profiles, std::slice::from_ref(&wine_app), &entries);
    let found_wine = idx
        .resolve_wine_profile(&wine_app, &profiles, &entries, &[])
        .unwrap();
    assert_eq!(found_wine.id, "wine_prof");
    let placed = resolve_wine_placement(&wine_app, &profiles, &entries, &[]).unwrap();
    match placed {
        cranos_runtime::app_model::ResolvedLinuxPlacement::Synthesized { entry, .. } => {
            assert_eq!(entry.mounts.len(), 1);
            assert_eq!(
                entry.wine_launch.as_ref().unwrap().exe,
                "/host/customlib/Space/game.exe"
            );
        }
        other => panic!("unexpected placement: {other:?}"),
    }

    let mut discovered = Vec::with_capacity(300);
    let mut saved_apps = Vec::with_capacity(300);
    for i in 0..300 {
        let id = format!("app_{i:03}");
        discovered.push(AppRecord {
            id: id.clone(),
            label: format!("App {i}"),
            source: AppSource::Windows,
            command: format!("/ntfs/a{i}/run.exe"),
            backend: AppBackend::Windows11Vm,
            container_target: ContainerTarget::AnyShared,
            steam_app_id: None,
            library_root: None,
        });
        saved_apps.push(AppRecord {
            id,
            label: String::from("Stale"),
            source: AppSource::Windows,
            command: String::from("/stale"),
            backend: AppBackend::LinuxWine,
            container_target: ContainerTarget::Dedicated,
            steam_app_id: None,
            library_root: None,
        });
    }
    apply_saved_app_overrides(&mut discovered, saved_apps);
    assert_eq!(discovered.len(), 300);
    assert!(
        discovered
            .iter()
            .all(|a| a.backend == AppBackend::LinuxWine)
    );

    // 3. gpu_protocol: byte-exact Frame::write_*_into parity + O(1) table counters + O(log N) fence
    let mut direct = Vec::new();
    let cmd = [0x11u8; 32];
    Frame::write_submit_cmd_into(&mut direct, 2, 10, 7, &cmd).unwrap();
    assert_eq!(
        direct,
        Frame::submit_cmd(2, 10, 7, &cmd).unwrap().encode().unwrap()
    );
    Frame::write_submit_fenced_into(&mut direct, 2, 11, 7, 1, 99, &cmd).unwrap();
    assert_eq!(
        direct,
        Frame::submit_fenced(2, 11, 7, 1, 99, &cmd)
            .unwrap()
            .encode()
            .unwrap()
    );
    Frame::write_create_fence_into(&mut direct, 2, 12, 7, 0, 1, 100).unwrap();
    assert_eq!(
        direct,
        Frame::create_fence(2, 12, 7, 0, 1, 100)
            .unwrap()
            .encode()
            .unwrap()
    );
    Frame::write_poll_fences_into(&mut direct, 2, 13).unwrap();
    assert_eq!(direct, Frame::poll_fences(2, 13).unwrap().encode().unwrap());
    Frame::write_display_copy_into(&mut direct, 2, 14, 5, 1920, 1080, 7680, 1).unwrap();
    assert_eq!(
        direct,
        Frame::display_copy(2, 14, 5, 1920, 1080, 7680, 1)
            .unwrap()
            .encode()
            .unwrap()
    );
    let blob_req = CreateBlobReq {
        res_handle: 9,
        ctx_id: 7,
        blob_mem: 1,
        blob_flags: 2,
        blob_id: 3,
        size: 16 * PAGE_4K,
    };
    Frame::write_create_blob_into(&mut direct, 2, 15, blob_req).unwrap();
    assert_eq!(
        direct,
        Frame::create_blob(2, 15, blob_req)
            .unwrap()
            .encode()
            .unwrap()
    );
    Frame::write_map_blob_into(&mut direct, 2, 16, 9, 44).unwrap();
    assert_eq!(
        direct,
        Frame::map_blob(2, 16, 9, 44).unwrap().encode().unwrap()
    );
    Frame::write_unmap_blob_into(&mut direct, 2, 17, 9).unwrap();
    assert_eq!(
        direct,
        Frame::unmap_blob(2, 17, 9).unwrap().encode().unwrap()
    );
    Frame::write_unref_resource_into(&mut direct, 2, 18, 9).unwrap();
    assert_eq!(
        direct,
        Frame::unref_resource(2, 18, 9).unwrap().encode().unwrap()
    );
    Frame::write_confirm_revocation_into(&mut direct, 2, 19, 44).unwrap();
    assert_eq!(
        direct,
        Frame::confirm_revocation(2, 19, 44)
            .unwrap()
            .encode()
            .unwrap()
    );

    let regions = ServiceBackingRegions {
        service_ram_hpa: 0x2000_0000,
        service_ram_bytes: 0x0400_0000,
        gpu_bar1: None,
    };
    let mut ooo_runs = Vec::with_capacity(24);
    for i in (0..24u64).rev() {
        ooo_runs.push(PfnRun {
            guest_pfn: i * 2,
            page_count: 1,
        });
    }
    let mut table = GrantedBlobPageTable::new();
    let mut spans_out = Vec::new();
    let mut scratch = Vec::new();
    let grant = ClientGrant {
        service_generation: 1,
        client_generation: 2,
    };
    table
        .grant_blob_spans_into(
            &regions,
            grant,
            10,
            1,
            0x2000_0000..0x2400_0000,
            0x1000_0000,
            24 * PAGE_4K,
            BlobCacheMode::Cached,
            &ooo_runs,
            &mut spans_out,
            &mut scratch,
        )
        .unwrap();
    assert_eq!(table.active_span_count(), 24);
    assert_eq!(table.pending_unmap_count(), 0);
    let rev = RevocationId(7);
    assert_eq!(table.begin_unmap(grant, 10, 1, rev), 24);
    assert_eq!(table.active_span_count(), 0);
    assert_eq!(table.pending_unmap_count(), 24);
    assert_eq!(table.confirm_unmap_ack(rev), 24);
    assert_eq!(table.pending_unmap_count(), 0);

    // 4. elf_link: bit-for-bit identical output across link() & warmed link_into()
    let (main_obj, ar) = build_gc_got_link_fixture();
    let inputs = [
        LinkInput {
            name: "main.o",
            bytes: &main_obj,
        },
        LinkInput {
            name: "libhelper.a",
            bytes: &ar,
        },
    ];
    let cfg = standalone_link_config();
    let out1 = link(&inputs, &cfg).unwrap();
    let mut lscratch = LinkScratch::new();
    let mut out_elf = Vec::new();
    let stats2 = link_into(&inputs, &cfg, 1024 * 1024, &mut lscratch, &mut out_elf).unwrap();
    assert_eq!(out1.elf, out_elf);
    assert_eq!(out1.stats.output_sha256, stats2.output_sha256);
    assert_eq!(stats2.got_entries, 1);
    assert!(stats2.sections_discarded >= 48);

    // 5. shader_pack_store: 64-entry hashed lookup, 3-build reproducibility, in-place rollback tx
    let (man64, pack64) = make_shader_pack_n(ShaderSmArch::Sm75, 64, 0x10, true);
    verify_pack_manifest_and_archive(&man64, &pack64).unwrap();
    let caps = [
        PackBuildCapture {
            manifest: &man64,
            pack_bytes: &pack64,
        },
        PackBuildCapture {
            manifest: &man64,
            pack_bytes: &pack64,
        },
        PackBuildCapture {
            manifest: &man64,
            pack_bytes: &pack64,
        },
    ];
    let rep = verify_reproducible_pack_builds(&caps).unwrap();
    assert_eq!(rep.entry_count, 64);

    let io = MemEspIo::default();
    let mut store = ShaderPackStore::new(TEST_COMPILER_ID);
    let mut bank = None;
    install_recovery_tx(
        &io,
        &mut store,
        &mut bank,
        ShaderSmArch::Sm75,
        man64.clone(),
        &pack64,
    )
    .unwrap();
    let snapshot_before_fail = store.clone();
    let (cand_man, cand_pack) = make_shader_pack_n(ShaderSmArch::Sm75, 64, 0x30, false);
    io.fail_write.set(true);
    assert!(
        stage_candidate_tx(
            &io,
            &mut store,
            &mut bank,
            ShaderSmArch::Sm75,
            cand_man.clone(),
            &cand_pack,
            true,
        )
        .is_err()
    );
    assert_eq!(
        store, snapshot_before_fail,
        "failed stage_candidate_tx must leave store untouched"
    );
    io.fail_write.set(false);
    stage_candidate_tx(
        &io,
        &mut store,
        &mut bank,
        ShaderSmArch::Sm75,
        cand_man,
        &cand_pack,
        true,
    )
    .unwrap();
    let snapshot_before_promote_fail = store.clone();
    io.fail_write.set(true);
    assert!(
        promote_candidate_tx(
            &io,
            &mut store,
            &mut bank,
            ShaderSmArch::Sm75,
            &cand_pack,
            None
        )
        .is_err()
    );
    assert_eq!(
        store, snapshot_before_promote_fail,
        "failed promote_candidate_tx must restore"
    );
    io.fail_write.set(false);
    promote_candidate_tx(
        &io,
        &mut store,
        &mut bank,
        ShaderSmArch::Sm75,
        &cand_pack,
        None,
    )
    .unwrap();
    assert_eq!(
        store.slot(ShaderSmArch::Sm75).active_slot,
        ActivePackSlot::Stable
    );
    let restored = restore_store_from(&io, TEST_COMPILER_ID);
    assert_eq!(restored.store, store);
    assert_eq!(restored.active_bank, bank);
    let (next_slot, _) = rollback_sm_tx(&io, &mut store, &mut bank, ShaderSmArch::Sm75).unwrap();
    assert_eq!(next_slot, ActivePackSlot::Recovery);
}

#[test]
fn adversarial_probes_fail_closed() {
    let mut probes = 0usize;

    // A. build_graph adversarial probes (130 probes)
    for i in 0..40 {
        let mut ws = WorkspaceGraph::new();
        let a = PackageId::new(&format!("cyc_a_{i}"), "0.1.0");
        let b = PackageId::new(&format!("cyc_b_{i}"), "0.1.0");
        ws.add_package(
            PackageSpec::new(a.clone(), [1; 32])
                .with_dep(DependencySpec::required(b.clone(), DepKind::Normal)),
        )
        .unwrap();
        ws.add_package(
            PackageSpec::new(b.clone(), [2; 32])
                .with_dep(DependencySpec::required(a.clone(), DepKind::Normal)),
        )
        .unwrap();
        let req = BuildRequest {
            root: a,
            root_plane: BuildPlane::TargetLib,
            default_features: false,
            features: Vec::new(),
        };
        assert!(ws.resolve(&req).is_err());
        probes += 1;
    }
    let policy = SandboxPolicyLimits::default();
    let mut directives = SandboxBuildDirectives::default();
    for i in 0..50 {
        let bad = format!("cargo:rustc-env=LD_PRELOAD=/evil{i}.so\n");
        assert!(directives.parse_stdout_into(&bad, &policy).is_err());
        probes += 1;
    }
    let mut cache = IncrementalArtifactCache::new(2, 64);
    for i in 0..40u8 {
        let fp = ArtifactFingerprint([i; 32]);
        assert!(cache.insert(fp, [i ^ 0xFF; 32], vec![i; 8]).is_err());
        probes += 1;
    }

    // B. app_model adversarial probes (130 probes)
    let profiles = vec![make_wine_profile("wine_a", "winebox", Vec::new())];
    for i in 0..50 {
        let bad_app = AppRecord {
            id: format!("bad_{i}"),
            label: String::from("Bad"),
            source: AppSource::Windows,
            command: format!("/ntfs2/games/../escape{i}.exe"),
            backend: AppBackend::LinuxWine,
            container_target: ContainerTarget::AnyShared,
            steam_app_id: None,
            library_root: Some(String::from("/ntfs2/games")),
        };
        assert!(validate_wine_app_launch_ref(&bad_app).is_err());
        probes += 1;
    }
    for i in 0..40 {
        let esc_app = AppRecord {
            id: format!("esc_{i}"),
            label: String::from("Esc"),
            source: AppSource::Windows,
            command: format!("/other/root{i}/a.exe"),
            backend: AppBackend::LinuxWine,
            container_target: ContainerTarget::AnyShared,
            steam_app_id: None,
            library_root: Some(String::from("/ntfs2/games")),
        };
        assert!(validate_wine_app_launch_ref(&esc_app).is_err());
        probes += 1;
    }
    let idx = CatalogIndex::build(&profiles, &[], &[]);
    for i in 0..40 {
        let missing = AppRecord {
            id: format!("miss_{i}"),
            label: String::from("Miss"),
            source: AppSource::Windows,
            command: String::from("C:\\a.exe"),
            backend: AppBackend::LinuxWine,
            container_target: ContainerTarget::Assigned(format!("no_such_{i}")),
            steam_app_id: None,
            library_root: None,
        };
        assert!(
            idx.resolve_wine_profile(&missing, &profiles, &[], &[])
                .is_err()
        );
        probes += 1;
    }

    // C. gpu_protocol adversarial probes (160 probes)
    for i in 0..40u32 {
        let mut bad_hdr = [0u8; 32];
        bad_hdr[0..4].copy_from_slice(&(0xDEAD_0000u32 + i).to_le_bytes());
        assert!(FrameHeader::decode(&bad_hdr).is_err());
        probes += 1;
    }
    let regions = ServiceBackingRegions {
        service_ram_hpa: 0x1000_0000,
        service_ram_bytes: 0x0100_0000,
        gpu_bar1: None,
    };
    for count in 2..42u64 {
        let mut aliased = Vec::with_capacity(count as usize);
        for k in (0..count).rev() {
            aliased.push(PfnRun {
                guest_pfn: if k == 0 { 1 } else { k },
                page_count: 1,
            });
        }
        assert!(
            validate_pfn_runs_to_spans(
                &regions,
                0x2000_0000,
                count * PAGE_4K,
                BlobCacheMode::Cached,
                &aliased,
            )
            .is_err()
        );
        probes += 1;
    }
    let mut ledger = FenceSubmissionLedger::new();
    let g1 = ClientGrant {
        service_generation: 1,
        client_generation: 2,
    };
    let s1 = ledger.record_submit(g1, 1, 0, 10, 5, 1).unwrap();
    for i in 0..40u64 {
        assert_eq!(ledger.retire_fence(g1, 1, 0, s1 + 1 + i), 0);
        probes += 1;
    }
    ledger.destroy_context(g1, 1);
    let _s2 = ledger.record_submit(g1, 1, 0, 10, 5, 1).unwrap();
    for i in 0..40u64 {
        assert_eq!(ledger.retire_fence(g1, 1, 0, s1), 0);
        assert!(ledger.authorize_present(g1, 1, 0, 5, 1, 10 + i).is_err());
        probes += 1;
    }

    // D. elf_link adversarial probes (100 probes)
    let cfg = standalone_link_config();
    let mut lscratch = LinkScratch::new();
    let mut elf_buf = Vec::new();
    for i in 0..50u8 {
        let bad_elf = [i; 64];
        assert!(
            link_into(
                &[LinkInput {
                    name: "bad.o",
                    bytes: &bad_elf
                }],
                &cfg,
                65536,
                &mut lscratch,
                &mut elf_buf
            )
            .is_err()
        );
        probes += 1;
    }
    for i in 0..50u8 {
        let mut truncated = build_relocatable_obj(
            &[(".text.start", &[0xc3; 8], &[])],
            &[("_start", 1, 4, 0, 8)],
        );
        truncated.truncate(64 + (i as usize % 32));
        assert!(
            link_into(
                &[LinkInput {
                    name: "trunc.o",
                    bytes: &truncated
                }],
                &cfg,
                65536,
                &mut lscratch,
                &mut elf_buf
            )
            .is_err()
        );
        probes += 1;
    }

    // E. shader_pack_store adversarial probes (130 probes)
    let (m0, p0) = make_shader_pack_n(ShaderSmArch::Sm75, 24, 0x11, false);
    let (m1, p1) = make_shader_pack_n(ShaderSmArch::Sm75, 24, 0x22, false);
    let mut bad_p2 = p0.clone();
    bad_p2[40] ^= 0x55;
    // Precedence: build 2 PackVerificationFailed must fire BEFORE build 1 drift!
    let err = verify_reproducible_pack_builds(&[
        PackBuildCapture {
            manifest: &m0,
            pack_bytes: &p0,
        },
        PackBuildCapture {
            manifest: &m1,
            pack_bytes: &p1,
        },
        PackBuildCapture {
            manifest: &m0,
            pack_bytes: &bad_p2,
        },
    ])
    .unwrap_err();
    assert!(matches!(
        err,
        ReproducibilityMismatch::PackVerificationFailed { build_index: 2, .. }
    ));
    probes += 1;

    for i in 0..45usize {
        let mut corrupt = p0.clone();
        let pos = (i * 7) % corrupt.len();
        corrupt[pos] ^= 0x80;
        assert!(verify_pack_manifest_and_archive(&m0, &corrupt).is_err());
        probes += 1;
    }
    let io = MemEspIo::default();
    let mut store = ShaderPackStore::new(TEST_COMPILER_ID);
    let mut bank = None;
    for _ in 0..44 {
        assert!(matches!(
            rollback_sm_tx(&io, &mut store, &mut bank, ShaderSmArch::Sm75),
            Err(ShaderPackStoreError::NoRollbackTarget(ShaderSmArch::Sm75))
        ));
        probes += 1;
    }
    let encoded = store.encode().unwrap();
    for i in 0..40usize {
        let mut bad = encoded.clone();
        let pos = i % bad.len();
        bad[pos] ^= 0x01;
        assert!(ShaderPackStore::decode_ref(&bad).is_err());
        probes += 1;
    }
    assert!(
        probes >= 600,
        "expected >= 600 adversarial probes, got {probes}"
    );
}

#[test]
fn steady_state_zero_alloc_proof() {
    verify_allocator_canary();

    // 1. build_graph: 32-unit wide DAG (exercises >20 sort_unstable_by!)
    let (ws, req) = make_wide_workspace(32, 24);
    let env = BuildEnvironment::default();
    let empty_bs = BTreeMap::new();
    let mut rscratch = ResolveScratch::new();
    let mut pscratch = PlanScratch::new();
    let resolved = ws.resolve_with_scratch(&req, &mut rscratch).unwrap();
    // Warm scratches
    let _ = pscratch
        .plan_resolved_graph(&resolved, &env, None, &empty_bs)
        .unwrap();
    let _ = ws
        .resolve_and_plan_into(&req, &mut rscratch, &mut pscratch, &env, None, &empty_bs)
        .unwrap();
    let (_, a, b, r) = measure_allocs(|| {
        for _ in 0..500 {
            let s1 = pscratch
                .plan_resolved_graph(&resolved, &env, None, &empty_bs)
                .unwrap();
            let s2 = ws
                .resolve_and_plan_into(&req, &mut rscratch, &mut pscratch, &env, None, &empty_bs)
                .unwrap();
            black_box((s1.plan_sha256[0], s2.plan_sha256[0]));
        }
    });
    assert_eq!(
        (a, b, r),
        (0, 0, 0),
        "build_graph steady state allocated: ({a}, {b}, {r})"
    );

    // 2. app_model: CatalogIndex::resolve_wine_profile + validate_wine_app_launch_ref +
    //    reconcile_promoted_container_config (pre-warmed capacity) + apply_saved_app_overrides (300 apps)
    let wine_app = AppRecord {
        id: String::from("win_game"),
        label: String::from("Win Game"),
        source: AppSource::Windows,
        command: String::from("/ntfs2/games/Space/game.exe"),
        backend: AppBackend::LinuxWine,
        container_target: ContainerTarget::AnyShared,
        steam_app_id: None,
        library_root: Some(String::from("/ntfs2/games")),
    };
    let entries = vec![make_linux_entry("winebox", "wine", "Wine", Some("wine"))];
    let profiles = vec![make_wine_profile("wine_prof", "winebox", Vec::new())];
    let idx = CatalogIndex::build(&profiles, std::slice::from_ref(&wine_app), &entries);
    let mut cfg_reconcile = SystemConfig::default();
    let mut p0 = make_wine_profile("prof_old", "desktop", Vec::new());
    p0.share_group = Some(String::with_capacity(32));
    cfg_reconcile.profiles.push(p0);
    let mut app_rec = wine_app.clone();
    let mut target_id = String::with_capacity(32);
    target_id.push_str("prof_old");
    app_rec.container_target = ContainerTarget::Assigned(target_id);
    cfg_reconcile.apps.push(app_rec);
    let added_a = AddedToContainer {
        installed: InstalledEntry::Kept(String::from("x")),
        catalog_changed: true,
        share_group: Some(String::from("grp_a")),
        profile_id: String::from("prof_new"),
        promoted: true,
    };
    let added_b = AddedToContainer {
        installed: InstalledEntry::Kept(String::from("x")),
        catalog_changed: true,
        share_group: Some(String::from("grp_b")),
        profile_id: String::from("prof_old"),
        promoted: true,
    };

    let (_, a, b, r) = measure_allocs(|| {
        for _ in 0..2_000 {
            let prof = idx
                .resolve_wine_profile(&wine_app, &profiles, &entries, &[])
                .unwrap();
            let wref = validate_wine_app_launch_ref(&wine_app).unwrap();
            let c1 = reconcile_promoted_container_config(&mut cfg_reconcile, "prof_old", &added_a);
            let c2 = reconcile_promoted_container_config(&mut cfg_reconcile, "prof_new", &added_b);
            black_box((prof.id.len(), wref, c1, c2));
        }
    });
    assert_eq!(
        (a, b, r),
        (0, 0, 0),
        "app_model steady state allocated: ({a}, {b}, {r})"
    );

    // 3. gpu_protocol: Frame::write_*_into + FrameDecoder + out-of-order 24-run stack PFN +
    //    FenceSubmissionLedger + GrantedBlobPageTable O(1) counters
    let mut wire_buf = Vec::with_capacity(256);
    let mut decoder = FrameDecoder::new();
    let cmd = [0x22u8; 64];
    Frame::write_submit_fenced_into(&mut wire_buf, 2, 1, 7, 0, 1, &cmd).unwrap();
    decoder.push_bytes(&wire_buf).unwrap();
    let _ = decoder.try_next_frame(|f| Ok(f.header.seq)).unwrap();

    let regions = ServiceBackingRegions {
        service_ram_hpa: 0x2000_0000,
        service_ram_bytes: 0x0400_0000,
        gpu_bar1: None,
    };
    let ooo_runs: Vec<PfnRun> = (0..24u64)
        .rev()
        .map(|i| PfnRun {
            guest_pfn: i * 2,
            page_count: 1,
        })
        .collect();
    let mut spans = Vec::with_capacity(32);
    let mut pfn_scratch = Vec::new(); // intentionally empty capacity 0 -> proves stack [32] path!
    let mut ledger = FenceSubmissionLedger::new();
    let g1 = ClientGrant {
        service_generation: 1,
        client_generation: 2,
    };
    // Warm ledger slots for g1
    let init_s = ledger.record_submit(g1, 1, 0, 1, 9, 1).unwrap();
    assert_eq!(ledger.retire_fence(g1, 1, 0, init_s), 1);

    let mut page_table = GrantedBlobPageTable::new();
    let host_grant = ClientGrant {
        service_generation: 1,
        client_generation: HOST_CARD_GEN as u64,
    };
    let host_range = 0x2000_0000..0x2001_0000;
    page_table
        .reserve_host_spans(host_grant, 0, 1, std::slice::from_ref(&host_range))
        .unwrap();

    let (_, a, b, r) = measure_allocs(|| {
        for iter in 2..2_502u64 {
            Frame::write_submit_fenced_into(&mut wire_buf, 2, iter, 7, 0, iter, &cmd).unwrap();
            decoder.push_bytes(&wire_buf).unwrap();
            let seq = decoder
                .try_next_frame(|f| Ok(f.header.seq))
                .unwrap()
                .unwrap();
            validate_pfn_runs_into(
                &regions,
                0x1000_0000,
                24 * PAGE_4K,
                BlobCacheMode::Cached,
                &ooo_runs,
                &mut spans,
                &mut pfn_scratch,
            )
            .unwrap();
            let sf = ledger.record_submit(g1, 1, 0, iter, 9, 1).unwrap();
            let ret = ledger.retire_fence(g1, 1, 0, sf);
            ledger.authorize_present(g1, 1, 0, 9, 1, iter).unwrap();
            let counts = (
                page_table.active_span_count(),
                page_table.pending_unmap_count(),
                page_table.quarantined_span_count(),
                page_table.host_span_count(),
            );
            black_box((seq, spans.len(), ret, counts));
        }
    });
    assert_eq!(
        (a, b, r),
        (0, 0, 0),
        "gpu_protocol steady state allocated: ({a}, {b}, {r})"
    );

    // 4. elf_link: warmed link_into with GOT + archive + 48 dead sections
    let (main_obj, ar) = build_gc_got_link_fixture();
    let link_inputs = [
        LinkInput {
            name: "main.o",
            bytes: &main_obj,
        },
        LinkInput {
            name: "libhelper.a",
            bytes: &ar,
        },
    ];
    let lcfg = standalone_link_config();
    let mut lscratch = LinkScratch::new();
    let mut out_elf = Vec::new();
    let _ = link_into(
        &link_inputs,
        &lcfg,
        1024 * 1024,
        &mut lscratch,
        &mut out_elf,
    )
    .unwrap();
    let (_, a, b, r) = measure_allocs(|| {
        for _ in 0..500 {
            let st = link_into(
                &link_inputs,
                &lcfg,
                1024 * 1024,
                &mut lscratch,
                &mut out_elf,
            )
            .unwrap();
            black_box(st.output_sha256[0]);
        }
    });
    assert_eq!(
        (a, b, r),
        (0, 0, 0),
        "elf_link steady state allocated: ({a}, {b}, {r})"
    );

    // 5. shader_pack_store: verify_pack_manifest_and_archive + verify_reproducible_pack_builds +
    //    encode_into + decode_ref (64-entry hashed CRNP v2 pack)
    let (man64, pack64) = make_shader_pack_n(ShaderSmArch::Sm75, 64, 0x10, true);
    let mut store = ShaderPackStore::new(TEST_COMPILER_ID);
    store.slot_mut(ShaderSmArch::Sm75).recovery = Some(man64.clone());
    store.slot_mut(ShaderSmArch::Sm75).active_slot = ActivePackSlot::Recovery;
    let mut enc_buf = Vec::new();
    store.encode_into(&mut enc_buf).unwrap();
    let caps = [
        PackBuildCapture {
            manifest: &man64,
            pack_bytes: &pack64,
        },
        PackBuildCapture {
            manifest: &man64,
            pack_bytes: &pack64,
        },
        PackBuildCapture {
            manifest: &man64,
            pack_bytes: &pack64,
        },
    ];
    let (_, a, b, r) = measure_allocs(|| {
        for _ in 0..200 {
            verify_pack_manifest_and_archive(&man64, &pack64).unwrap();
            let rep = verify_reproducible_pack_builds(&caps).unwrap();
            store.encode_into(&mut enc_buf).unwrap();
            let view = ShaderPackStore::decode_ref(&enc_buf).unwrap();
            black_box((rep.entry_count, view.generation));
        }
    });
    assert_eq!(
        (a, b, r),
        (0, 0, 0),
        "shader_pack_store steady state allocated: ({a}, {b}, {r})"
    );

    // Also verify write_frame_chunks_into_vec & commit_store_to_with_buf compile and run cleanly
    let mut tmp_vec = Vec::with_capacity(64);
    write_frame_chunks_into_vec(&mut tmp_vec, Opcode::PingWorker, 0, 2, 1, &[]).unwrap();
    assert_eq!(tmp_vec.len(), 32);
    let io = MemEspIo::default();
    let mut commit_buf = Vec::new();
    let _ = commit_store_to_with_buf(&io, &store, 0, None, &mut commit_buf).unwrap();
    let mut raw_map = Vec::with_capacity(16 + 16);
    raw_map.extend_from_slice(&PAGE_4K.to_le_bytes());
    raw_map.extend_from_slice(&1u32.to_le_bytes());
    raw_map.extend_from_slice(&1u32.to_le_bytes());
    raw_map.extend_from_slice(&0u64.to_le_bytes());
    raw_map.extend_from_slice(&1u64.to_le_bytes());
    let map_ref = MapBlobRespRef::decode(&raw_map).unwrap();
    let mut grant_table2 = GrantedBlobPageTable::new();
    grant_table2
        .grant_blob_chunks_into(
            &regions,
            g1,
            1,
            1,
            0x2000_0000..0x2400_0000,
            0x1000_0000,
            PAGE_4K,
            &map_ref,
            &mut spans,
            &mut pfn_scratch,
        )
        .unwrap();
    assert_eq!(grant_table2.active_span_count(), 1);
    let _ = (SHADER_STORE_BANKS,);
}

fn run_abab(name: &str, iters: usize, mut baseline: impl FnMut(), mut optimized: impl FnMut()) {
    // Warm up
    for _ in 0..5 {
        baseline();
        optimized();
    }
    let mut base_ns = 0u128;
    let mut opt_ns = 0u128;
    let mut base_allocs = 0usize;
    let mut opt_allocs = 0usize;
    for round in 0..4 {
        let first_base = round % 2 == 0;
        if first_base {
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
        "ABAB {name:30} | base={b_ms:7.2} ms ({base_allocs:7} allocs) | opt={o_ms:7.2} ms ({opt_allocs:7} allocs) | {speedup:6.2}x"
    );
}

#[test]
fn paired_abab_microbenchmarks() {
    // 1. build_graph: plan_execution_waves vs PlanScratch::plan_resolved_graph (32-unit wide DAG)
    let (ws, req) = make_wide_workspace(32, 24);
    let env = BuildEnvironment::default();
    let empty_bs = BTreeMap::new();
    let mut rscratch = ResolveScratch::new();
    let resolved = ws.resolve_with_scratch(&req, &mut rscratch).unwrap();
    let mut pscratch = PlanScratch::new();
    let _ = pscratch
        .plan_resolved_graph(&resolved, &env, None, &empty_bs)
        .unwrap();
    run_abab(
        "build_graph_wide32_plan",
        250,
        || {
            let p = plan_execution_waves(&resolved, &env, None, &empty_bs).unwrap();
            black_box(p.plan_sha256[0]);
        },
        || {
            let s = pscratch
                .plan_resolved_graph(&resolved, &env, None, &empty_bs)
                .unwrap();
            black_box(s.plan_sha256[0]);
        },
    );

    // 2. app_model: resolve_wine_app_launch vs validate_wine_app_launch_ref
    let wine_app = AppRecord {
        id: String::from("win_game"),
        label: String::from("Win Game"),
        source: AppSource::Windows,
        command: String::from("/ntfs2/games/Space/game.exe"),
        backend: AppBackend::LinuxWine,
        container_target: ContainerTarget::AnyShared,
        steam_app_id: None,
        library_root: Some(String::from("/ntfs2/games")),
    };
    run_abab(
        "app_model_wine_validate_ref",
        5_000,
        || {
            let r = resolve_wine_app_launch(&wine_app).unwrap();
            black_box(r.spec.exe.len());
        },
        || {
            let r = validate_wine_app_launch_ref(&wine_app).unwrap();
            black_box(r);
        },
    );

    // 3. gpu_protocol: Frame::submit_fenced().encode() vs Frame::write_submit_fenced_into()
    let cmd = [0x33u8; 128];
    let mut wire_buf = Vec::with_capacity(256);
    run_abab(
        "gpu_proto_encode_fenced",
        5_000,
        || {
            let b = Frame::submit_fenced(2, 42, 7, 0, 99, &cmd)
                .unwrap()
                .encode()
                .unwrap();
            black_box(b.len());
        },
        || {
            Frame::write_submit_fenced_into(&mut wire_buf, 2, 42, 7, 0, 99, &cmd).unwrap();
            black_box(wire_buf.len());
        },
    );

    // 4. gpu_protocol: GrantedBlobPageTable O(1) status counts on 256 spans vs full scan
    let regions = ServiceBackingRegions {
        service_ram_hpa: 0x2000_0000,
        service_ram_bytes: 0x0400_0000,
        gpu_bar1: None,
    };
    let mut table = GrantedBlobPageTable::new();
    let g1 = ClientGrant {
        service_generation: 1,
        client_generation: 2,
    };
    let mut runs256 = Vec::with_capacity(256);
    for i in 0..256u64 {
        runs256.push(PfnRun {
            guest_pfn: i * 2,
            page_count: 1,
        });
    }
    let _ = table
        .grant_blob_spans(
            &regions,
            g1,
            1,
            1,
            0x2000_0000..0x2400_0000,
            0x1000_0000,
            256 * PAGE_4K,
            BlobCacheMode::Cached,
            &runs256,
        )
        .unwrap();
    let mut btree_mirror: BTreeMap<u64, u8> = BTreeMap::new();
    for i in 0..256u64 {
        btree_mirror.insert(0x2000_0000 + i * 2 * PAGE_4K, 1);
    }
    run_abab(
        "gpu_proto_table_counts_256",
        20_000,
        || {
            let n = btree_mirror.values().filter(|&&x| x == 1).count()
                + btree_mirror.values().filter(|&&x| x == 2).count()
                + btree_mirror.values().filter(|&&x| x == 3).count()
                + btree_mirror.values().filter(|&&x| x == 4).count();
            black_box(n);
        },
        || {
            let n = table.active_span_count()
                + table.pending_unmap_count()
                + table.quarantined_span_count()
                + table.host_span_count();
            black_box(n);
        },
    );

    // 5. shader_pack_store: baseline 3x verify_pack_manifest_and_archive vs verify_reproducible_pack_builds
    let (man64, pack64) = make_shader_pack_n(ShaderSmArch::Sm75, 64, 0x10, true);
    let caps = [
        PackBuildCapture {
            manifest: &man64,
            pack_bytes: &pack64,
        },
        PackBuildCapture {
            manifest: &man64,
            pack_bytes: &pack64,
        },
        PackBuildCapture {
            manifest: &man64,
            pack_bytes: &pack64,
        },
    ];
    run_abab(
        "shader_pack_repro_verify_64",
        100,
        || {
            for cap in &caps {
                verify_pack_manifest_and_archive(cap.manifest, cap.pack_bytes).unwrap();
            }
            black_box(caps[0].manifest.entry_count);
        },
        || {
            let rep = verify_reproducible_pack_builds(&caps).unwrap();
            black_box(rep.entry_count);
        },
    );

    // 6. shader_pack_store: baseline store.clone()+encode vs in-place commit_store_to_with_buf
    let mut store = ShaderPackStore::new(TEST_COMPILER_ID);
    store.slot_mut(ShaderSmArch::Sm75).recovery = Some(man64.clone());
    store.slot_mut(ShaderSmArch::Sm75).stable = Some(man64.clone());
    store.slot_mut(ShaderSmArch::Sm86).recovery =
        Some(make_shader_pack_n(ShaderSmArch::Sm86, 64, 0x20, false).0);
    store.slot_mut(ShaderSmArch::Sm75).active_slot = ActivePackSlot::Stable;
    store.slot_mut(ShaderSmArch::Sm86).active_slot = ActivePackSlot::Recovery;
    let mut enc_buf = Vec::with_capacity(64 * 1024);
    run_abab(
        "shader_pack_tx_no_store_clone",
        250,
        || {
            let staged = store.clone();
            let raw = staged.encode().unwrap();
            black_box(raw.len());
        },
        || {
            store.encode_into(&mut enc_buf).unwrap();
            black_box(enc_buf.len());
        },
    );

    // 7. elf_link: fresh link() vs warmed link_into() (merged BFS+GOT + bucket-only copy/reloc)
    let (main_obj, ar) = build_gc_got_link_fixture();
    let link_inputs = [
        LinkInput {
            name: "main.o",
            bytes: &main_obj,
        },
        LinkInput {
            name: "libhelper.a",
            bytes: &ar,
        },
    ];
    let lcfg = standalone_link_config();
    let mut lscratch = LinkScratch::new();
    let mut out_elf = Vec::new();
    let _ = link_into(
        &link_inputs,
        &lcfg,
        1024 * 1024,
        &mut lscratch,
        &mut out_elf,
    )
    .unwrap();
    run_abab(
        "elf_link_gc_got_steady",
        250,
        || {
            let out = link(&link_inputs, &lcfg).unwrap();
            black_box(out.stats.output_sha256[0]);
        },
        || {
            let st = link_into(
                &link_inputs,
                &lcfg,
                1024 * 1024,
                &mut lscratch,
                &mut out_elf,
            )
            .unwrap();
            black_box(st.output_sha256[0]);
        },
    );
}
