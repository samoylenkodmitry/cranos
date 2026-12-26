use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fmt::Write as _;
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use cranos_runtime::bluetooth_device_policy::{
    AudioCoexInput, BT_POLICY_MAGIC, BdAddr, BondedDeviceRecord, BtAudioCodec, BtCaller,
    BtDeviceClass, BtError, BtPolicyConfig, BtPolicyEngine, PairingMethod, PairingRequest,
    run_selftest as bt_selftest,
};
use cranos_runtime::capability_broker::{
    CapError, CapRights, CapabilityBroker, CapabilityPolicy, DelegateRequest, MAX_CAP_SLOTS,
    MintRequest, POLICY_WIRE_LEN as CAP_WIRE_LEN, PrincipalId, ResourceKind,
    run_selftest as cap_selftest,
};
use cranos_runtime::elf_loader_policy::{
    AslrMode, BinaryTrustTier, ElfImageSpec, ElfLoaderPolicy, ElfObjectType, ElfSegmentSpec,
    MAX_PLANNED_REGIONS, MappedRegion, PAGE_SIZE, POLICY_WIRE_LEN as ELF_WIRE_LEN, RegionKind,
    SegmentFlags, TlsSegmentSpec, plan_ring3_layout_into, run_selftest as elf_selftest,
};
use cranos_runtime::llm_agent_sandbox::{
    ActionReceipt, AgentSandboxBroker, AgentSandboxPolicy, AutonomyLevel, ContentTrustOrigin,
    POLICY_WIRE_LEN as SANDBOX_WIRE_LEN, RECEIPT_RING_CAPACITY, SessionId, ToolCallRequest,
    ToolCategory, ToolDecision, ToolId, ToolRiskTier, TurnResetAuthority,
    run_selftest as sandbox_selftest, verify_receipt_slice,
};
use cranos_runtime::measured_boot_policy::{
    ALL_PCR_MASK, CORE_BOOT_PCR_MASK, DIGEST_LEN, ExpectedPcrPolicy, MEASURED_BOOT_MAGIC,
    MEASURED_BOOT_VERSION, MEASURED_BOOT_WIRE_LEN, MeasuredBootError, MeasuredBootLog,
    MeasuredBootSelftestReport, PCR_COUNT, PcrBank, PcrSlot, STRICT_SYSTEM_PCR_MASK,
    UnsealDecision, UnsealDenyReason, check_unseal_policy, pcr_extend_digest,
    run_selftest as mb_selftest, sha256_bytes,
};
use cranos_runtime::print_spool_policy::{
    DispatchOutcome, MAX_TITLE_BYTES, PRINT_POLICY_WIRE_LEN, PrintEnvironment, PrintError,
    PrintJobRequest, PrintPayloadFormat, PrintSpoolPolicyConfig, PrintSpooler, PrintSubmitter,
    PrintTarget, PrintTargetKind, run_selftest as print_selftest, sanitize_title_into,
};
use cranos_runtime::screen_share_portal::{
    BlackoutReason, FrameShareScene, FrameShareVerdict, PortalAuthority, RedactionRect,
    SHARE_POLICY_WIRE_LEN, ScreenSharePolicyConfig, ScreenSharePortal, ShareError, ShareRequester,
    ShareTarget, SurfaceRect, SurfaceSensitivity, VisibleSurface, run_selftest as share_selftest,
};
use sha2::{Digest, Sha256};

struct CountingAlloc;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct AllocStats {
    alloc_calls: usize,
    realloc_calls: usize,
    alloc_bytes: usize,
}

thread_local! {
    static TRACK_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
    static THREAD_REALLOCS: Cell<usize> = const { Cell::new(0) };
    static THREAD_BYTES: Cell<usize> = const { Cell::new(0) };
}

static ALLOCATOR_HOOK_SEEN: AtomicBool = AtomicBool::new(false);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATOR_HOOK_SEEN.store(true, Ordering::Relaxed);
        TRACK_ACTIVE.with(|active| {
            if active.get() {
                THREAD_ALLOCS.with(|c| c.set(c.get() + 1));
                THREAD_BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATOR_HOOK_SEEN.store(true, Ordering::Relaxed);
        TRACK_ACTIVE.with(|active| {
            if active.get() {
                THREAD_REALLOCS.with(|c| c.set(c.get() + 1));
                THREAD_BYTES.with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, AllocStats) {
    THREAD_ALLOCS.with(|c| c.set(0));
    THREAD_REALLOCS.with(|c| c.set(0));
    THREAD_BYTES.with(|b| b.set(0));
    TRACK_ACTIVE.with(|a| a.set(true));
    let out = f();
    TRACK_ACTIVE.with(|a| a.set(false));
    assert!(
        ALLOCATOR_HOOK_SEEN.load(Ordering::Relaxed),
        "global allocator hook inactive"
    );
    let stats = AllocStats {
        alloc_calls: THREAD_ALLOCS.with(|c| c.get()),
        realloc_calls: THREAD_REALLOCS.with(|c| c.get()),
        alloc_bytes: THREAD_BYTES.with(|b| b.get()),
    };
    (out, stats)
}

fn dummy_region() -> MappedRegion {
    MappedRegion {
        start: 0,
        end: 0,
        flags: SegmentFlags::NONE,
        kind: RegionKind::GuardPage,
    }
}

fn pie_segments() -> [ElfSegmentSpec; 3] {
    [
        ElfSegmentSpec {
            vaddr: 0x0,
            offset: 0x0,
            filesz: 0x2000,
            memsz: 0x2000,
            align: PAGE_SIZE,
            flags: SegmentFlags::READ,
        },
        ElfSegmentSpec {
            vaddr: 0x2000,
            offset: 0x2000,
            filesz: 0x4000,
            memsz: 0x4000,
            align: PAGE_SIZE,
            flags: SegmentFlags::READ | SegmentFlags::EXEC,
        },
        ElfSegmentSpec {
            vaddr: 0x6000,
            offset: 0x6000,
            filesz: 0x1000,
            memsz: 0x3000,
            align: PAGE_SIZE,
            flags: SegmentFlags::READ | SegmentFlags::WRITE,
        },
    ]
}

fn pie_spec(segs: &[ElfSegmentSpec]) -> ElfImageSpec<'_> {
    ElfImageSpec {
        object_type: ElfObjectType::EtDyn,
        entry_vaddr: 0x2100,
        segments: segs,
        tls: Some(TlsSegmentSpec {
            filesz: 48,
            memsz: 96,
            align: 32,
        }),
        has_exec_stack: false,
        has_gnu_relro: true,
        has_bind_now: true,
        has_foreign_interp: false,
        stack_bytes: 0,
        heap_bytes: 0,
        mmap_bytes: 0,
    }
}

fn sample_bonded_bt_config(count: usize) -> BtPolicyConfig {
    let mut cfg = BtPolicyConfig {
        generation: 17,
        radio_enabled: true,
        auto_reconnect: true,
        auto_switch_hfp_on_call: true,
        require_mitm_for_hid: true,
        discoverable_timeout_secs: 90,
        bonded_devices: Vec::with_capacity(count),
    };
    for i in 0..count {
        cfg.bonded_devices.push(BondedDeviceRecord {
            bd_addr: BdAddr([0x10, 0x22, 0x33, 0x44, (i >> 8) as u8, (i + 1) as u8]),
            class: match i % 5 {
                0 => BtDeviceClass::AudioHeadphones,
                1 => BtDeviceClass::Gamepad,
                2 => BtDeviceClass::HidKeyboard,
                3 => BtDeviceClass::AudioSpeaker,
                _ => BtDeviceClass::GenericBle,
            },
            trusted: true,
            auto_connect: i % 2 == 0,
            preferred_codec: match i % 4 {
                0 => BtAudioCodec::Aac,
                1 => BtAudioCodec::Ldac,
                2 => BtAudioCodec::Sbc,
                _ => BtAudioCodec::Auto,
            },
        });
    }
    cfg
}

fn build_measured_boot_fixture() -> (PcrBank, MeasuredBootLog, ExpectedPcrPolicy) {
    let mut bank = PcrBank::new();
    let mut log = MeasuredBootLog::new();
    let stages: [(PcrSlot, &str, &[u8]); 8] = [
        (PcrSlot::Pcr0FirmwareAcpi, "acpi-rsdp", b"ACPI_RSDP_FIXTURE"),
        (PcrSlot::Pcr1BootloaderSlots, "cranos.efi", b"EFI_FIXTURE"),
        (PcrSlot::Pcr2KernelElf, "cranos-kernel", b"KERNEL_FIXTURE"),
        (
            PcrSlot::Pcr3SystemPayloads,
            "STORAGE.CPO",
            b"STORAGE_FIXTURE",
        ),
        (
            PcrSlot::Pcr4DriversAndShaders,
            "gpu-shaders",
            b"GPU_FIXTURE",
        ),
        (PcrSlot::Pcr5LocalLlmModels, "qwen4-q4km", b"LLM_FIXTURE"),
        (
            PcrSlot::Pcr6SecurityPolicies,
            "sec-policies",
            b"SEC_FIXTURE",
        ),
        (PcrSlot::Pcr7OwnerRecovery, "owner-rec", b"OWNER_FIXTURE"),
    ];
    for (i, &(slot, tag, data)) in stages.iter().enumerate() {
        log.append_and_extend(
            &mut bank,
            slot,
            tag,
            sha256_bytes(data),
            (i as u64 + 1) * 100,
        )
        .expect("canonical stage extend");
    }
    bank.finalize_boot();
    let policy =
        ExpectedPcrPolicy::from_verified_bank(3, STRICT_SYSTEM_PCR_MASK, &bank).expect("policy");
    (bank, log, policy)
}

fn corrupt_crnmba01_reference_decode(bytes: &[u8]) -> Result<ExpectedPcrPolicy, MeasuredBootError> {
    if bytes.len() != MEASURED_BOOT_WIRE_LEN {
        return Err(MeasuredBootError::CorruptPolicy(format!(
            "invalid CRNMBA01 length: expected {MEASURED_BOOT_WIRE_LEN}, got {}",
            bytes.len()
        )));
    }
    let body_len = bytes.len() - 4;
    let expected_crc = u32::from_le_bytes(bytes[body_len..].try_into().unwrap());
    let actual_crc = cranos_runtime::block_volume::crc32_ieee(&bytes[..body_len]);
    if actual_crc != expected_crc {
        return Err(MeasuredBootError::CorruptPolicy(format!(
            "CRC32 mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}"
        )));
    }
    if &bytes[0..8] != MEASURED_BOOT_MAGIC.as_slice() {
        return Err(MeasuredBootError::CorruptPolicy(String::from(
            "invalid CRNMBA01 magic",
        )));
    }
    let version = u16::from_le_bytes(bytes[8..10].try_into().unwrap());
    if version != MEASURED_BOOT_VERSION {
        return Err(MeasuredBootError::CorruptPolicy(format!(
            "unsupported CRNMBA01 version {version}"
        )));
    }
    if bytes[10..12] != [0, 0] {
        return Err(MeasuredBootError::CorruptPolicy(String::from(
            "non-zero CRNMBA01 header reserved bytes",
        )));
    }
    if bytes[21] > 1 {
        return Err(MeasuredBootError::CorruptPolicy(String::from(
            "invalid strict_order_enforced boolean byte",
        )));
    }
    if bytes[22..24] != [0, 0] {
        return Err(MeasuredBootError::CorruptPolicy(String::from(
            "non-zero CRNMBA01 padding bytes",
        )));
    }
    ExpectedPcrPolicy::decode(bytes)
}

#[test]
fn parity_across_all_seven_modules_is_byte_exact() {
    // 1. elf_loader_policy: wire encode_to_array/encode_into/status_json_into + layout parity
    let elf_pol = ElfLoaderPolicy {
        require_wx_strict: true,
        require_pie_for_untrusted: false,
        require_relro_bind_now: true,
        require_aslr_entropy: true,
        stack_guard_pages: 7,
        max_memsz_mib: [512, 2048, 256, 128],
    };
    let elf_arr = elf_pol.encode_to_array();
    assert_eq!(elf_arr.len(), ELF_WIRE_LEN);
    let mut elf_vec = Vec::with_capacity(64);
    elf_pol.encode_into(&mut elf_vec);
    assert_eq!(elf_vec.as_slice(), &elf_arr);
    assert_eq!(elf_pol.encode(), elf_vec);
    assert_eq!(ElfLoaderPolicy::decode(&elf_arr), Ok(elf_pol));

    let elf_rep = elf_selftest();
    assert!(elf_rep.passed);
    let mut elf_rep_buf = String::with_capacity(128);
    elf_rep.write_json_object_into(&mut elf_rep_buf);
    assert_eq!(elf_rep_buf, elf_rep.to_json_object());
    let mut elf_status_buf = String::with_capacity(512);
    elf_pol.status_json_into(9, None, &mut elf_status_buf);
    assert_eq!(elf_status_buf, elf_pol.status_json(9, None));
    elf_pol.status_json_into(10, Some(&elf_rep), &mut elf_status_buf);
    assert_eq!(elf_status_buf, elf_pol.status_json(10, Some(&elf_rep)));

    let segs = pie_segments();
    let spec = pie_spec(&segs);
    let mut r_default = [dummy_region(); MAX_PLANNED_REGIONS];
    let mut r_custom = [dummy_region(); MAX_PLANNED_REGIONS];
    let p_default = ElfLoaderPolicy::default()
        .validate_and_plan_into(
            &spec,
            BinaryTrustTier::GeneratedLlmApp,
            AslrMode::HardwareEntropy {
                entropy_u64: 0xDEAD_BEEF_CAFE_BABE,
            },
            &mut r_default,
        )
        .expect("default plan");
    let p_exec = plan_ring3_layout_into(
        &ElfLoaderPolicy::default(),
        &ElfImageSpec {
            object_type: ElfObjectType::EtExec,
            entry_vaddr: 0x0040_2100,
            segments: &[ElfSegmentSpec {
                vaddr: 0x0040_2000,
                offset: 0x2000,
                filesz: 0x1000,
                memsz: 0x1000,
                align: PAGE_SIZE,
                flags: SegmentFlags::READ | SegmentFlags::EXEC,
            }],
            tls: None,
            has_exec_stack: false,
            has_gnu_relro: false,
            has_bind_now: false,
            has_foreign_interp: false,
            stack_bytes: 0,
            heap_bytes: 0,
            mmap_bytes: 0,
        },
        BinaryTrustTier::NativeToolchainBinary,
        AslrMode::DisabledForDifferentialTest,
        &mut r_custom,
    )
    .expect("et_exec plan");
    assert_ne!(p_default.image_base, p_exec.image_base);
    assert!(
        r_default[..p_default.region_count]
            .iter()
            .enumerate()
            .all(|(i, a)| r_default[i + 1..p_default.region_count]
                .iter()
                .all(|b| !a.overlaps(*b)))
    );

    // 2. capability_broker: encode_to_array/into, status_json_into, occupied_mask multi-tree revoke
    let cap_pol = CapabilityPolicy::default();
    let cap_arr = cap_pol.encode_to_array();
    assert_eq!(cap_arr.len(), CAP_WIRE_LEN);
    let mut cap_vec = Vec::with_capacity(128);
    cap_pol.encode_into(&mut cap_vec);
    assert_eq!(cap_vec.as_slice(), &cap_arr);
    assert_eq!(cap_pol.encode(), cap_vec);

    let mut broker = CapabilityBroker::new();
    let p_a = PrincipalId::SystemService(1);
    let p_b = PrincipalId::NativeApp(2);
    let mut a_handles = Vec::new();
    let mut b_handles = Vec::new();
    for i in 0..32u64 {
        let h = broker
            .mint_root(MintRequest {
                caller: PrincipalId::KernelRoot,
                owner: p_a,
                resource: ResourceKind::FileSubtree(i + 1),
                rights: CapRights::READ | CapRights::DELEGATE,
                expires_ms: Some(50_000),
                now_ms: 10,
            })
            .expect("mint root A");
        a_handles.push(h);
        if i % 2 == 0 {
            let child = broker
                .delegate(DelegateRequest {
                    caller: p_a,
                    parent: h,
                    recipient: p_b,
                    rights: CapRights::READ,
                    expires_ms: Some(40_000),
                    now_ms: 10,
                })
                .expect("delegate B");
            b_handles.push(child);
        }
    }
    assert_eq!(broker.active_caps_for(p_a), 32);
    assert_eq!(broker.active_caps_for(p_b), 16);
    assert_eq!(broker.active_cap_count(), 48);
    // Revoke principal A: removes all 32 roots owned by A plus all 16 delegated children owned by B!
    assert_eq!(
        broker.revoke_principal(PrincipalId::KernelRoot, p_a),
        Ok(48)
    );
    assert_eq!(broker.active_cap_count(), 0);
    assert_eq!(broker.active_caps_for(p_a), 0);
    assert_eq!(broker.active_caps_for(p_b), 0);
    assert_eq!(broker.free_slot_count(), MAX_CAP_SLOTS);
    for h in b_handles {
        assert_eq!(
            broker.check_access(p_b, h, CapRights::READ, 20),
            Err(CapError::InvalidOrStaleHandle)
        );
    }

    let cap_rep = cap_selftest();
    assert!(cap_rep.passed);
    let mut cap_status = String::with_capacity(512);
    broker.status_json_into(4, Some(&cap_rep), &mut cap_status);
    assert_eq!(cap_status, broker.status_json(4, Some(&cap_rep)));
    broker.status_json_into(5, None, &mut cap_status);
    assert_eq!(cap_status, broker.status_json(5, None));

    // 3. llm_agent_sandbox: encode_to_array/into, export_chronological_into, sha256 receipt oracle, json
    let sb_pol = AgentSandboxPolicy {
        autonomy_level: AutonomyLevel::SystemAutonomous,
        taint_blocks_tier3: true,
        taint_confirms_tier2: true,
        max_calls_per_turn: 200,
        max_mutating_per_session: 400,
        max_write_kib: 16_384,
        max_identical_repeats: 8,
    };
    let sb_arr = sb_pol.encode_to_array();
    assert_eq!(sb_arr.len(), SANDBOX_WIRE_LEN);
    let mut sb_vec = Vec::with_capacity(32);
    sb_pol.encode_into(&mut sb_vec);
    assert_eq!(sb_vec.as_slice(), &sb_arr);
    assert_eq!(sb_pol.encode(), sb_vec);

    let mut sb = AgentSandboxBroker::new(SessionId(42), sb_pol).unwrap();
    for seq_idx in 0..(RECEIPT_RING_CAPACITY + 12) {
        let _ = sb.evaluate_tool_call(ToolCallRequest {
            tool_id: ToolId((seq_idx % 9 + 1) as u32),
            category: ToolCategory::CodePatchEdit,
            declared_tier: ToolRiskTier::Tier1WorkspaceDraftWrite,
            args_hash: [seq_idx as u8; 32],
            write_bytes: 32,
            owner_confirmed: false,
            checkpoint_hash: Some([(seq_idx ^ 0x55) as u8; 32]),
            now_ms: 1000 + seq_idx as u64,
        });
    }
    let mut exported: Vec<ActionReceipt> = Vec::with_capacity(RECEIPT_RING_CAPACITY);
    sb.receipts().export_chronological_into(&mut exported);
    assert_eq!(exported, sb.receipts().export_chronological());
    assert_eq!(
        verify_receipt_slice(sb.receipts().anchor_hash(), &exported),
        Ok(RECEIPT_RING_CAPACITY)
    );
    // Bit-exact SHA-256 preimage verification on exported receipts
    for r in &exported {
        let mut h = Sha256::new();
        h.update(b"CRNAGT01-RCPT");
        h.update(r.prev_hash);
        h.update(r.seq.to_le_bytes());
        h.update(r.tool_id.0.to_le_bytes());
        h.update([r.effective_tier as u8]);
        h.update(r.args_hash);
        h.update([r.verdict_code, u8::from(r.tainted)]);
        h.update(r.timestamp_ms.to_le_bytes());
        let expected: [u8; 32] = h.finalize().into();
        assert_eq!(r.entry_hash, expected);
    }
    let sb_rep = sandbox_selftest();
    assert!(sb_rep.passed);
    let mut sb_status = String::with_capacity(640);
    sb.status_json_into(3, Some(&sb_rep), &mut sb_status);
    assert_eq!(sb_status, sb.status_json(3, Some(&sb_rep)));
    sb.status_json_into(4, None, &mut sb_status);
    assert_eq!(sb_status, sb.status_json(4, None));

    // 4. print_spool_policy: codec, fast sanitize_title_into, full-ring FIFO dispatch + terminal reclaim
    let prn_pol = PrintSpoolPolicyConfig::default();
    let prn_arr = prn_pol.encode_to_array().unwrap();
    assert_eq!(prn_arr.len(), PRINT_POLICY_WIRE_LEN);
    let mut prn_vec = Vec::with_capacity(64);
    prn_pol.encode_into(&mut prn_vec).unwrap();
    assert_eq!(prn_vec.as_slice(), &prn_arr);
    assert_eq!(prn_pol.encode().unwrap(), prn_vec);

    assert_eq!(
        sanitize_title_into::<MAX_TITLE_BYTES>("invoice-2026-Q4").as_str(),
        "invoice-2026-Q4"
    );
    assert_eq!(
        sanitize_title_into::<MAX_TITLE_BYTES>("redacted").as_str(),
        "redacted"
    );
    assert_eq!(
        sanitize_title_into::<MAX_TITLE_BYTES>("../../etc/pass\u{202E}wd\n.pdf").as_str(),
        "etc_passwd.pdf"
    );
    let mut spooler = PrintSpooler::new(PrintSpoolPolicyConfig {
        max_jobs_per_submitter: 32,
        ..prn_pol
    })
    .unwrap();
    for round in 0..100u32 {
        let sub = PrintSubmitter::Container((round % 4) + 1);
        let j = spooler
            .submit_job(
                &PrintJobRequest {
                    submitter: sub,
                    target_id: 1,
                    format: PrintPayloadFormat::Pdf,
                    title: "print-job-2026",
                    pages: 1,
                    copies: 1,
                    payload_bytes: 1024,
                    payload_head: b"%PDF-1.7\n",
                },
                PrintEnvironment::default(),
            )
            .expect("slot reclaimed across >64 jobs");
        let locked = spooler
            .inspect_job(
                sub,
                j.job_id,
                PrintEnvironment {
                    airgap_enabled: false,
                    lock_screen_active: true,
                },
            )
            .unwrap();
        assert_eq!(locked.title.as_str(), "redacted");
        let disp = spooler
            .dispatch_next(PrintSubmitter::HostSystem, PrintEnvironment::default())
            .unwrap();
        assert!(matches!(disp, DispatchOutcome::Dispatched { .. }));
        spooler
            .finish_job(PrintSubmitter::HostSystem, j.job_id, round % 2 == 0)
            .unwrap();
    }
    assert_eq!(spooler.active_job_count(), 0);
    let mut prn_rep = print_selftest();
    assert!(prn_rep.passed);
    prn_rep.detail = String::from("ok \"quoted\" \\ slashed\nline2");
    let mut prn_json = String::with_capacity(256);
    prn_rep.write_json_into(&mut prn_json);
    assert_eq!(prn_json, prn_rep.to_json());
    assert!(prn_json.contains("\\\"quoted\\\" \\\\ slashed\\nline2"));

    // 5. screen_share_portal: codec, bitmask lowest-slot reuse, redaction & kill switch, escaped JSON
    let shr_pol = ScreenSharePolicyConfig::default();
    let shr_arr = shr_pol.encode_to_array().unwrap();
    assert_eq!(shr_arr.len(), SHARE_POLICY_WIRE_LEN);
    let mut shr_vec = Vec::with_capacity(64);
    shr_pol.encode_into(&mut shr_vec).unwrap();
    assert_eq!(shr_vec.as_slice(), &shr_arr);
    assert_eq!(shr_pol.encode().unwrap(), shr_vec);

    let mut portal = ScreenSharePortal::new(shr_pol).unwrap();
    let g0 = portal
        .request_share(
            ShareRequester::Container(1),
            ShareTarget::SingleWindow { window_id: 10 },
            SurfaceSensitivity::Normal,
            30,
            100,
        )
        .unwrap();
    let g1 = portal
        .request_share(
            ShareRequester::Container(2),
            ShareTarget::SingleWindow { window_id: 20 },
            SurfaceSensitivity::Normal,
            30,
            100,
        )
        .unwrap();
    assert_eq!((g0.slot_index, g1.slot_index), (0, 1));
    assert_eq!(portal.stats(), (0, 2, 0));
    portal
        .revoke_grant(PortalAuthority::HostOwner, &g0)
        .unwrap();
    assert_eq!(portal.stats(), (0, 1, 1));
    let g0_reused = portal
        .request_share(
            ShareRequester::Container(3),
            ShareTarget::SingleWindow { window_id: 30 },
            SurfaceSensitivity::Normal,
            30,
            110,
        )
        .unwrap();
    assert_eq!(g0_reused.slot_index, 0);
    assert_eq!(portal.kill_all_shares(PortalAuthority::HostOwner), Ok(2));
    assert_eq!(portal.stats(), (0, 0, 3));

    let mut shr_rep = share_selftest();
    assert!(shr_rep.passed);
    shr_rep.detail = String::from("a\\b\"c\nd");
    let mut shr_json = String::with_capacity(256);
    shr_rep.write_json_into(&mut shr_json);
    assert_eq!(shr_json, shr_rep.to_json());

    // 6. bluetooth_device_policy: encode_into / decode_into atomic invariance, BdAddr::write_str_into, JSON
    let bt_cfg = sample_bonded_bt_config(16);
    let mut bt_wire = Vec::with_capacity(512);
    bt_cfg.encode_into(&mut bt_wire).unwrap();
    assert_eq!(bt_cfg.encode().unwrap(), bt_wire);
    assert_eq!(&bt_wire[..8], BT_POLICY_MAGIC);
    let mut bt_decoded = BtPolicyConfig::default();
    bt_decoded.decode_into(&bt_wire).unwrap();
    assert_eq!(bt_decoded, bt_cfg);
    // Atomic decode_into failure must NOT mutate existing bt_decoded!
    let mut bad_bt = bt_wire.clone();
    let bad_last = bad_bt.len() - 1;
    bad_bt[bad_last] ^= 0x55;
    assert_eq!(bt_decoded.decode_into(&bad_bt), Err(BtError::CorruptCrc));
    assert_eq!(bt_decoded, bt_cfg);

    let addr = BdAddr([0x0A, 0x1B, 0x2C, 0xDE, 0xF0, 0x09]);
    let mut addr_str = String::with_capacity(32);
    addr.write_str_into(&mut addr_str);
    assert_eq!(addr_str, format!("{addr}"));

    let mut bt_rep = bt_selftest();
    assert!(bt_rep.passed);
    bt_rep.detail = String::from("bt\\test\"line\nend");
    let mut bt_json = String::with_capacity(256);
    bt_rep.write_json_into(&mut bt_json);
    assert_eq!(bt_json, bt_rep.to_json());

    // 7. measured_boot_policy: encode_to_array/into, pcr_extend_digest, decode error parity, JSON
    let (mb_bank, mb_log, mb_pol) = build_measured_boot_fixture();
    let mb_arr = mb_pol.encode_to_array().unwrap();
    assert_eq!(mb_arr.len(), MEASURED_BOOT_WIRE_LEN);
    let mut mb_vec = Vec::with_capacity(MEASURED_BOOT_WIRE_LEN);
    mb_pol.encode_into(&mut mb_vec).unwrap();
    assert_eq!(mb_vec.as_slice(), &mb_arr);
    assert_eq!(mb_pol.encode().unwrap(), mb_vec);

    for slot in PcrSlot::ALL {
        assert_eq!(mb_bank.value_ref(slot), &mb_bank.value(slot));
    }
    let a = [0x11u8; DIGEST_LEN];
    let b = [0x22u8; DIGEST_LEN];
    let mut h = Sha256::new();
    h.update(a);
    h.update(b);
    let ref_extend: [u8; DIGEST_LEN] = h.finalize().into();
    assert_eq!(pcr_extend_digest(&a, &b), ref_extend);

    // Every corrupt variant matches reference error text identically
    assert_eq!(
        ExpectedPcrPolicy::decode(&mb_arr[..100]),
        corrupt_crnmba01_reference_decode(&mb_arr[..100])
    );
    let mut crc_bad = mb_arr;
    crc_bad[30] ^= 0x01;
    assert_eq!(
        ExpectedPcrPolicy::decode(&crc_bad),
        corrupt_crnmba01_reference_decode(&crc_bad)
    );
    assert_eq!(
        check_unseal_policy(STRICT_SYSTEM_PCR_MASK, &mb_pol, &mb_bank, &mb_log),
        UnsealDecision::GrantedAutoUnseal {
            verified_pcr_mask: STRICT_SYSTEM_PCR_MASK,
            policy_generation: 3,
        }
    );
    let mb_rep: MeasuredBootSelftestReport = mb_selftest().expect("mb selftest");
    let mut mb_json = String::new();
    mb_rep.write_json_into(&mut mb_json);
    assert_eq!(mb_json, mb_rep.to_json());
}

#[test]
fn adversarial_six_hundred_plus_security_probes_all_denied() {
    let mut denied_or_caught = 0usize;

    // 1. elf_loader_policy: 100 probes (W^X, null page, kernel half, weak ASLR, missing RELRO, ELF bomb)
    let elf_pol = ElfLoaderPolicy::default();
    let mut regions = [dummy_region(); MAX_PLANNED_REGIONS];
    let base_segs = pie_segments();
    for i in 0..100u64 {
        let mut segs = base_segs;
        let mode = if i % 4 == 0 {
            segs[1].flags = SegmentFlags::READ | SegmentFlags::WRITE | SegmentFlags::EXEC;
            AslrMode::HardwareEntropy {
                entropy_u64: 0x1234_5678_9ABC_DEF0 ^ i,
            }
        } else if i % 4 == 1 {
            segs[2].memsz = 200 * 1024 * 1024; // exceeds GeneratedLlmApp 128 MiB limit
            AslrMode::HardwareEntropy {
                entropy_u64: 0x1234_5678_9ABC_DEF0 ^ i,
            }
        } else if i % 4 == 2 {
            AslrMode::HardwareEntropy { entropy_u64: 0 }
        } else {
            AslrMode::DisabledForDifferentialTest
        };
        let mut spec = pie_spec(&segs);
        if i % 5 == 0 {
            spec.has_gnu_relro = false;
        }
        assert!(
            elf_pol
                .validate_and_plan_into(&spec, BinaryTrustTier::GeneratedLlmApp, mode, &mut regions)
                .is_err()
        );
        denied_or_caught += 1;
    }

    // 2. capability_broker: 100 probes (forged tag, wrong owner, stale generation, priv amp, TTL extend)
    let mut broker = CapabilityBroker::new();
    let svc = PrincipalId::SystemService(1);
    let llm = PrincipalId::GeneratedLlmApp(2);
    let root_h = broker
        .mint_root(MintRequest {
            caller: PrincipalId::KernelRoot,
            owner: svc,
            resource: ResourceKind::GpuSubmitChannel(9),
            rights: CapRights::READ | CapRights::DELEGATE,
            expires_ms: Some(10_000),
            now_ms: 10,
        })
        .unwrap();
    let leaf_h = broker
        .delegate(DelegateRequest {
            caller: svc,
            parent: root_h,
            recipient: llm,
            rights: CapRights::READ,
            expires_ms: Some(5_000),
            now_ms: 10,
        })
        .unwrap();
    for i in 0..100u64 {
        match i % 4 {
            0 => {
                let mut forged = leaf_h;
                forged.tag ^= 1 << (i % 64);
                assert_eq!(
                    broker.check_access(llm, forged, CapRights::READ, 100),
                    Err(CapError::InvalidOrStaleHandle)
                );
            }
            1 => {
                assert_eq!(
                    broker.check_access(
                        PrincipalId::GeneratedLlmApp(99),
                        leaf_h,
                        CapRights::READ,
                        100
                    ),
                    Err(CapError::UnauthorizedPrincipal)
                );
            }
            2 => {
                assert_eq!(
                    broker.delegate(DelegateRequest {
                        caller: svc,
                        parent: root_h,
                        recipient: llm,
                        rights: CapRights::READ | CapRights::WRITE,
                        expires_ms: Some(5_000),
                        now_ms: 100,
                    }),
                    Err(CapError::PrivilegeAmplificationDenied)
                );
            }
            _ => {
                assert_eq!(
                    broker.check_access(llm, leaf_h, CapRights::READ, 5_000 + i),
                    Err(CapError::HandleExpired)
                );
            }
        }
        denied_or_caught += 1;
    }

    // 3. llm_agent_sandbox: 100 probes (tainted tier3, model reset, lock mutation, loop break, tampered receipt)
    let mut sb = AgentSandboxBroker::new(SessionId(7), AgentSandboxPolicy::default()).unwrap();
    sb.ingest_context(ContentTrustOrigin::UntrustedWebOrContainer, [0x99; 32]);
    for i in 0..100u64 {
        match i % 4 {
            0 => {
                assert_eq!(
                    sb.begin_clean_owner_turn(TurnResetAuthority::ModelRequestedReset),
                    Err(cranos_runtime::llm_agent_sandbox::SandboxError::TaintResetForbidden)
                );
            }
            1 => {
                let d = sb.evaluate_tool_call(ToolCallRequest {
                    tool_id: ToolId(10 + (i as u32 % 5)),
                    category: ToolCategory::BootSlotOrFactoryReset,
                    declared_tier: ToolRiskTier::Tier0ReadOnlyInspect,
                    args_hash: [i as u8; 32],
                    write_bytes: 0,
                    owner_confirmed: true,
                    checkpoint_hash: None,
                    now_ms: 200 + i,
                });
                assert_eq!(d, ToolDecision::DeniedTaintedSecurityEscalation);
            }
            2 => {
                sb.set_lock_screen_active(true);
                let d = sb.evaluate_tool_call(ToolCallRequest {
                    tool_id: ToolId(20),
                    category: ToolCategory::CodePatchEdit,
                    declared_tier: ToolRiskTier::Tier1WorkspaceDraftWrite,
                    args_hash: [i as u8; 32],
                    write_bytes: 16,
                    owner_confirmed: true,
                    checkpoint_hash: None,
                    now_ms: 300 + i,
                });
                sb.set_lock_screen_active(false);
                assert_eq!(d, ToolDecision::DeniedLockScreenActive);
            }
            _ => {
                let d = sb.evaluate_tool_call(ToolCallRequest {
                    tool_id: ToolId(0),
                    category: ToolCategory::HardwareInspect,
                    declared_tier: ToolRiskTier::Tier0ReadOnlyInspect,
                    args_hash: [0u8; 32],
                    write_bytes: 0,
                    owner_confirmed: false,
                    checkpoint_hash: None,
                    now_ms: 400 + i,
                });
                assert_eq!(d, ToolDecision::DeniedInvalidRequest);
            }
        }
        denied_or_caught += 1;
    }

    // 4. print_spool_policy: 100 probes (ELF spoof, Mach-O spoof, page bomb, foreign inspect, LAN under airgap)
    let mut spooler = PrintSpooler::new(PrintSpoolPolicyConfig::default()).unwrap();
    spooler
        .register_target(
            PrintSubmitter::HostSystem,
            PrintTarget::new(2, PrintTargetKind::LanIppPrinter, "LAN", true).unwrap(),
        )
        .unwrap();
    let owned_job = spooler
        .submit_job(
            &PrintJobRequest {
                submitter: PrintSubmitter::Container(1),
                target_id: 1,
                format: PrintPayloadFormat::Pdf,
                title: "owned.pdf",
                pages: 1,
                copies: 1,
                payload_bytes: 512,
                payload_head: b"%PDF-1.7\n",
            },
            PrintEnvironment::default(),
        )
        .unwrap();
    for i in 0..100u32 {
        match i % 4 {
            0 => {
                assert_eq!(
                    spooler.submit_job(
                        &PrintJobRequest {
                            submitter: PrintSubmitter::Container(2),
                            target_id: 1,
                            format: PrintPayloadFormat::Pdf,
                            title: "elf.pdf",
                            pages: 1,
                            copies: 1,
                            payload_bytes: 1024,
                            payload_head: b"\x7fELF\x02\x01\x01\x00",
                        },
                        PrintEnvironment::default(),
                    ),
                    Err(PrintError::InvalidPayloadFormat)
                );
            }
            1 => {
                assert_eq!(
                    spooler.submit_job(
                        &PrintJobRequest {
                            submitter: PrintSubmitter::Container(2),
                            target_id: 2,
                            format: PrintPayloadFormat::Pdf,
                            title: "lan.pdf",
                            pages: 1,
                            copies: 1,
                            payload_bytes: 1024,
                            payload_head: b"%PDF-1.7\n",
                        },
                        PrintEnvironment {
                            airgap_enabled: true,
                            lock_screen_active: false,
                        },
                    ),
                    Err(PrintError::AirgapBlocksNetworkPrinter)
                );
            }
            2 => {
                assert_eq!(
                    spooler.inspect_job(
                        PrintSubmitter::Container(2),
                        owned_job.job_id,
                        PrintEnvironment::default(),
                    ),
                    Err(PrintError::ForeignJobAccessDenied)
                );
            }
            _ => {
                assert_eq!(
                    spooler.submit_job(
                        &PrintJobRequest {
                            submitter: PrintSubmitter::Container(2),
                            target_id: 1,
                            format: PrintPayloadFormat::Pdf,
                            title: "bomb.pdf",
                            pages: 10_000 + i,
                            copies: 1,
                            payload_bytes: 1024,
                            payload_head: b"%PDF-1.7\n",
                        },
                        PrintEnvironment::default(),
                    ),
                    Err(PrintError::PageQuotaExceeded)
                );
            }
        }
        denied_or_caught += 1;
    }

    // 5. screen_share_portal: 100 probes (sensitive window, unapproved capture, stale grant, overflow blackout)
    let mut portal = ScreenSharePortal::new(ScreenSharePolicyConfig::default()).unwrap();
    let pend = portal
        .request_share(
            ShareRequester::Container(5),
            ShareTarget::SingleMonitor { monitor_id: 1 },
            SurfaceSensitivity::Normal,
            30,
            10,
        )
        .unwrap();
    let active_mon = portal
        .approve_grant(
            PortalAuthority::HostOwner,
            &pend,
            SurfaceSensitivity::Normal,
            20,
        )
        .unwrap();
    let mut zero_masks: [RedactionRect; 0] = [];
    let sens_surfaces = [VisibleSurface {
        window_id: 99,
        monitor_id: 1,
        rect: SurfaceRect {
            x: 0,
            y: 0,
            width: 100,
            height: 100,
        },
        sensitivity: SurfaceSensitivity::SensitiveVaultOrPassword,
        visible: true,
    }];
    for i in 0..100u64 {
        match i % 4 {
            0 => {
                assert_eq!(
                    portal.request_share(
                        ShareRequester::Container(9),
                        ShareTarget::SingleWindow { window_id: 99 },
                        SurfaceSensitivity::SensitiveVaultOrPassword,
                        30,
                        100 + i,
                    ),
                    Err(ShareError::SensitiveWindowShareForbidden)
                );
            }
            1 => {
                assert_eq!(
                    portal.evaluate_frame_share_into(
                        ShareRequester::Container(99),
                        &active_mon,
                        &FrameShareScene {
                            now_ms: 100 + i,
                            lock_screen_active: false,
                            target_still_open: true,
                            visible_surfaces: &[],
                        },
                        &mut zero_masks,
                    ),
                    Err(ShareError::GrantRevokedOrStale)
                );
            }
            2 => {
                assert_eq!(
                    portal.evaluate_frame_share_into(
                        ShareRequester::Container(5),
                        &active_mon,
                        &FrameShareScene {
                            now_ms: 200 + i,
                            lock_screen_active: false,
                            target_still_open: true,
                            visible_surfaces: &sens_surfaces,
                        },
                        &mut zero_masks,
                    ),
                    Ok(FrameShareVerdict::FullBlackout(
                        BlackoutReason::RedactionMaskBufferFull
                    ))
                );
            }
            _ => {
                assert_eq!(
                    portal.evaluate_frame_share_into(
                        ShareRequester::Container(5),
                        &active_mon,
                        &FrameShareScene {
                            now_ms: 300 + i,
                            lock_screen_active: true,
                            target_still_open: true,
                            visible_surfaces: &[],
                        },
                        &mut zero_masks,
                    ),
                    Ok(FrameShareVerdict::FullBlackout(
                        BlackoutReason::LockScreenActive
                    ))
                );
            }
        }
        denied_or_caught += 1;
    }

    // 6. bluetooth_device_policy: 100 probes (zero/ff MAC, JustWorks HID keyboard, lock screen, container caller)
    let mut bt = BtPolicyEngine::new(BtPolicyConfig::default()).unwrap();
    for i in 0..100u64 {
        match i % 4 {
            0 => {
                assert_eq!(
                    bt.evaluate_pairing(
                        &PairingRequest {
                            caller: BtCaller::HostSystem,
                            bd_addr: if i % 8 == 0 { [0; 6] } else { [0xff; 6] },
                            class: BtDeviceClass::AudioHeadphones,
                            method: PairingMethod::JustWorks,
                        },
                        10 + i,
                        false,
                        false,
                    ),
                    Err(BtError::InvalidBdAddr)
                );
            }
            1 => {
                assert_eq!(
                    bt.evaluate_pairing(
                        &PairingRequest {
                            caller: BtCaller::HostSystem,
                            bd_addr: [1, 2, 3, 4, 5, (i + 1) as u8],
                            class: BtDeviceClass::HidKeyboard,
                            method: PairingMethod::JustWorks,
                        },
                        10 + i,
                        false,
                        false,
                    ),
                    Err(BtError::WeakPairingForHidKeyboard)
                );
            }
            2 => {
                assert_eq!(
                    bt.evaluate_pairing(
                        &PairingRequest {
                            caller: BtCaller::HostSystem,
                            bd_addr: [1, 2, 3, 4, 5, (i + 1) as u8],
                            class: BtDeviceClass::Gamepad,
                            method: PairingMethod::NumericComparison,
                        },
                        10 + i,
                        true,
                        false,
                    ),
                    Err(BtError::PairingBlockedWhileLocked)
                );
            }
            _ => {
                assert_eq!(
                    bt.evaluate_pairing(
                        &PairingRequest {
                            caller: BtCaller::ContainerApp(i as u32 + 1),
                            bd_addr: [1, 2, 3, 4, 5, (i + 1) as u8],
                            class: BtDeviceClass::Gamepad,
                            method: PairingMethod::NumericComparison,
                        },
                        10 + i,
                        false,
                        false,
                    ),
                    Err(BtError::UnauthorizedCaller)
                );
            }
        }
        denied_or_caught += 1;
    }

    // 7. measured_boot_policy: 100 probes (zero digest, post-finalize extend, empty mask, bit flip, tampered CRNMBA01)
    let (mut mb_bank, mb_log, mb_pol) = build_measured_boot_fixture();
    let mb_blob = mb_pol.encode_to_array().unwrap();
    for i in 0..100usize {
        match i % 4 {
            0 => {
                assert_eq!(
                    mb_bank.extend_pcr(PcrSlot::Pcr2KernelElf, [1u8; DIGEST_LEN]),
                    Err(MeasuredBootError::BankFinalized)
                );
            }
            1 => {
                let mut open_bank = PcrBank::new();
                assert_eq!(
                    open_bank.extend_pcr(PcrSlot::Pcr0FirmwareAcpi, [0u8; DIGEST_LEN]),
                    Err(MeasuredBootError::ZeroDigest)
                );
            }
            2 => {
                let mut bad_pol = mb_pol;
                bad_pol.expected_pcrs[i % PCR_COUNT][0] ^= 0x01;
                assert!(matches!(
                    check_unseal_policy(ALL_PCR_MASK, &bad_pol, &mb_bank, &mb_log),
                    UnsealDecision::DeniedRequireOwnerPassphrase {
                        reason: UnsealDenyReason::PcrMismatch { .. }
                    }
                ));
            }
            _ => {
                let mut tamp = mb_blob;
                tamp[i % MEASURED_BOOT_WIRE_LEN] ^= 0x01;
                let (fallback, used_default) = ExpectedPcrPolicy::decode_or_default(&tamp);
                assert!(used_default);
                assert_eq!(
                    check_unseal_policy(CORE_BOOT_PCR_MASK, &fallback, &mb_bank, &mb_log),
                    UnsealDecision::DeniedRequireOwnerPassphrase {
                        reason: UnsealDenyReason::InvalidPolicy
                    }
                );
            }
        }
        denied_or_caught += 1;
    }

    assert!(
        denied_or_caught >= 700,
        "expected >= 700 adversarial probes, ran {denied_or_caught}"
    );
}

#[test]
fn ten_thousand_op_zero_alloc_canary_across_all_seven_modules() {
    // Canary: verify CountingAlloc tracks intentional heap allocations.
    let (_canary, canary_stats) = measure_allocs(|| black_box(Box::new(0xCAFE_BABEu64)));
    assert!(
        canary_stats.alloc_calls >= 1 && canary_stats.alloc_bytes >= 8,
        "allocator canary failed: {canary_stats:?}"
    );

    // 1. elf_loader_policy (10,000 cycles)
    let elf_pol = ElfLoaderPolicy::default();
    let elf_rep = elf_selftest();
    let segs = pie_segments();
    let spec = pie_spec(&segs);
    let mut regions = [dummy_region(); MAX_PLANNED_REGIONS];
    let mut elf_wire = Vec::with_capacity(64);
    let mut elf_json = String::with_capacity(512);
    let (_, stats_elf) = measure_allocs(|| {
        for i in 0..10_000u64 {
            let plan = elf_pol
                .validate_and_plan_into(
                    &spec,
                    BinaryTrustTier::GeneratedLlmApp,
                    AslrMode::HardwareEntropy {
                        entropy_u64: 0xDEAD_BEEF_0000_0001u64.wrapping_add(i),
                    },
                    &mut regions,
                )
                .unwrap();
            elf_pol.encode_into(&mut elf_wire);
            elf_pol.status_json_into(i, Some(&elf_rep), &mut elf_json);
            black_box((plan.image_base, elf_wire.len(), elf_json.len()));
        }
    });
    assert_eq!(stats_elf, AllocStats::default(), "elf_loader_policy");

    // 2. capability_broker (10,000 cycles)
    let mut broker = CapabilityBroker::new();
    let cap_pol = broker.policy();
    let cap_rep = cap_selftest();
    let mut cap_wire = Vec::with_capacity(128);
    let mut cap_json = String::with_capacity(512);
    let svc = PrincipalId::SystemService(1);
    let app = PrincipalId::NativeApp(2);
    let (_, stats_cap) = measure_allocs(|| {
        for i in 0..10_000u64 {
            let r = broker
                .mint_root(MintRequest {
                    caller: PrincipalId::KernelRoot,
                    owner: svc,
                    resource: ResourceKind::GpuSubmitChannel(i as u32),
                    rights: CapRights::READ | CapRights::DELEGATE,
                    expires_ms: Some(i + 10_000),
                    now_ms: i,
                })
                .unwrap();
            let c = broker
                .delegate(DelegateRequest {
                    caller: svc,
                    parent: r,
                    recipient: app,
                    rights: CapRights::READ,
                    expires_ms: Some(i + 5_000),
                    now_ms: i,
                })
                .unwrap();
            let res = broker.check_access(app, c, CapRights::READ, i + 1).unwrap();
            let rev = broker.revoke_tree(svc, r).unwrap();
            cap_pol.encode_into(&mut cap_wire);
            broker.status_json_into(i, Some(&cap_rep), &mut cap_json);
            black_box((res, rev, cap_wire.len(), cap_json.len()));
        }
    });
    assert_eq!(stats_cap, AllocStats::default(), "capability_broker");

    // 3. llm_agent_sandbox (10,000 cycles)
    let sb_pol = AgentSandboxPolicy {
        max_calls_per_turn: 256,
        max_identical_repeats: 16,
        ..AgentSandboxPolicy::default()
    };
    let mut sb = AgentSandboxBroker::new(SessionId(1), sb_pol).unwrap();
    let sb_rep = sandbox_selftest();
    let mut sb_wire = Vec::with_capacity(64);
    let mut sb_json = String::with_capacity(640);
    let mut sb_receipts: Vec<ActionReceipt> = Vec::with_capacity(RECEIPT_RING_CAPACITY);
    let (_, stats_sb) = measure_allocs(|| {
        for i in 0..10_000u64 {
            let mut args_hash = [0u8; 32];
            args_hash[..8].copy_from_slice(&i.to_le_bytes());
            let d = sb.evaluate_tool_call(ToolCallRequest {
                tool_id: ToolId((i % 8 + 1) as u32),
                category: ToolCategory::HardwareInspect,
                declared_tier: ToolRiskTier::Tier0ReadOnlyInspect,
                args_hash,
                write_bytes: 0,
                owner_confirmed: false,
                checkpoint_hash: None,
                now_ms: i,
            });
            if i % 64 == 0 {
                sb.receipts().export_chronological_into(&mut sb_receipts);
                let _ = sb.verify_receipt_chain();
                sb.begin_clean_owner_turn(TurnResetAuthority::OwnerConfirmedFreshTurn {
                    owner_nonce: i / 64 + 1,
                })
                .unwrap();
            }
            sb_pol.encode_into(&mut sb_wire);
            sb.status_json_into(i, Some(&sb_rep), &mut sb_json);
            black_box((d, sb_receipts.len(), sb_wire.len(), sb_json.len()));
        }
    });
    assert_eq!(stats_sb, AllocStats::default(), "llm_agent_sandbox");

    // 4. print_spool_policy (10,000 cycles)
    let prn_pol = PrintSpoolPolicyConfig::default();
    let mut spooler = PrintSpooler::new(prn_pol).unwrap();
    let prn_rep = print_selftest();
    let mut prn_wire = Vec::with_capacity(64);
    let mut prn_json = String::with_capacity(512);
    let (_, stats_prn) = measure_allocs(|| {
        for _i in 0..10_000u64 {
            let v = spooler
                .submit_job(
                    &PrintJobRequest {
                        submitter: PrintSubmitter::Container(1),
                        target_id: 1,
                        format: PrintPayloadFormat::Pdf,
                        title: "report-2026",
                        pages: 2,
                        copies: 1,
                        payload_bytes: 1024,
                        payload_head: b"%PDF-1.7\n",
                    },
                    PrintEnvironment::default(),
                )
                .unwrap();
            let disp = spooler
                .dispatch_next(PrintSubmitter::HostSystem, PrintEnvironment::default())
                .unwrap();
            spooler
                .finish_job(PrintSubmitter::HostSystem, v.job_id, true)
                .unwrap();
            prn_pol.encode_into(&mut prn_wire).unwrap();
            prn_json.clear();
            prn_rep.write_json_into(&mut prn_json);
            black_box((disp, prn_wire.len(), prn_json.len()));
        }
    });
    assert_eq!(stats_prn, AllocStats::default(), "print_spool_policy");

    // 5. screen_share_portal (10,000 cycles)
    let shr_pol = ScreenSharePolicyConfig {
        max_session_ttl_secs: 43_200,
        ..ScreenSharePolicyConfig::default()
    };
    let mut portal = ScreenSharePortal::new(shr_pol).unwrap();
    let shr_rep = share_selftest();
    let mut shr_wire = Vec::with_capacity(64);
    let mut shr_json = String::with_capacity(512);
    let mut redactions = [RedactionRect {
        window_id: 0,
        rect: SurfaceRect::default(),
        sensitivity: SurfaceSensitivity::Normal,
    }; 4];
    let scene_surfaces = [VisibleSurface {
        window_id: 88,
        monitor_id: 1,
        rect: SurfaceRect {
            x: 10,
            y: 10,
            width: 200,
            height: 150,
        },
        sensitivity: SurfaceSensitivity::SensitiveVaultOrPassword,
        visible: true,
    }];
    let (_, stats_shr) = measure_allocs(|| {
        for i in 0..10_000u64 {
            let g = portal
                .request_share(
                    ShareRequester::Container(1),
                    ShareTarget::SingleMonitor { monitor_id: 1 },
                    SurfaceSensitivity::Normal,
                    30,
                    i,
                )
                .unwrap();
            let active = portal
                .approve_grant(
                    PortalAuthority::HostOwner,
                    &g,
                    SurfaceSensitivity::Normal,
                    i,
                )
                .unwrap();
            let verdict = portal
                .evaluate_frame_share_into(
                    ShareRequester::Container(1),
                    &active,
                    &FrameShareScene {
                        now_ms: i + 1,
                        lock_screen_active: false,
                        target_still_open: true,
                        visible_surfaces: &scene_surfaces,
                    },
                    &mut redactions,
                )
                .unwrap();
            portal
                .revoke_grant(PortalAuthority::HostOwner, &active)
                .unwrap();
            shr_pol.encode_into(&mut shr_wire).unwrap();
            shr_json.clear();
            shr_rep.write_json_into(&mut shr_json);
            black_box((verdict, shr_wire.len(), shr_json.len()));
        }
    });
    assert_eq!(stats_shr, AllocStats::default(), "screen_share_portal");

    // 6. bluetooth_device_policy (10,000 cycles)
    let bt_cfg = sample_bonded_bt_config(16);
    let mut bt_wire = Vec::with_capacity(512);
    bt_cfg.encode_into(&mut bt_wire).unwrap();
    let mut bt_decode_buf = sample_bonded_bt_config(16);
    let mut bt_engine = BtPolicyEngine::new(bt_cfg.clone()).unwrap();
    let bt_rep = bt_selftest();
    let mut bt_json = String::with_capacity(512);
    let mut addr_str = String::with_capacity(32);
    let sample_addr = BdAddr([0x10, 0x22, 0x33, 0x44, 0x00, 0x01]);
    let (_, stats_bt) = measure_allocs(|| {
        for i in 0..10_000u64 {
            let dec = bt_engine
                .evaluate_pairing(
                    &PairingRequest {
                        caller: BtCaller::HostSystem,
                        bd_addr: [0x10, 0x22, 0x33, 0x44, 0x00, (i % 200 + 1) as u8],
                        class: BtDeviceClass::Gamepad,
                        method: PairingMethod::NumericComparison,
                    },
                    i,
                    false,
                    false,
                )
                .unwrap();
            let coex = bt_engine.evaluate_audio_and_coex(&AudioCoexInput {
                airgap_enabled: false,
                radio_enabled: true,
                headphones_connected: true,
                speaker_connected: false,
                gamepad_connected: true,
                active_voice_call: i % 2 == 0,
                voice_call_needs_bt_mic: true,
                hardware_mic_muted: false,
                wifi_band_ghz: 5,
                vr_streaming_active: true,
            });
            bt_cfg.encode_into(&mut bt_wire).unwrap();
            bt_decode_buf.decode_into(&bt_wire).unwrap();
            addr_str.clear();
            sample_addr.write_str_into(&mut addr_str);
            bt_json.clear();
            bt_rep.write_json_into(&mut bt_json);
            black_box((dec, coex, bt_wire.len(), addr_str.len(), bt_json.len()));
        }
    });
    assert_eq!(stats_bt, AllocStats::default(), "bluetooth_device_policy");

    // 7. measured_boot_policy (10,000 cycles including decode_or_default on BOTH valid AND corrupt blobs!)
    let (mb_bank, _mb_log, mb_pol) = build_measured_boot_fixture();
    let mb_valid = mb_pol.encode_to_array().unwrap();
    let mut mb_tampered = mb_valid;
    mb_tampered[120] ^= 0xFF;
    let mut mb_wire = Vec::with_capacity(MEASURED_BOOT_WIRE_LEN);
    let mb_rep = mb_selftest().unwrap();
    let mut mb_json = String::with_capacity(256);
    let mut rolling_bank = PcrBank::new();
    let (_, stats_mb) = measure_allocs(|| {
        for i in 0..10_000u64 {
            let slot = PcrSlot::ALL[(i as usize) % PCR_COUNT];
            let mut dig = [0x42u8; DIGEST_LEN];
            dig[0] ^= (i & 0xFF) as u8;
            dig[31] |= 1;
            let _ = rolling_bank.extend_pcr(slot, dig).unwrap();
            let v = mb_pol.attest(&mb_bank, STRICT_SYSTEM_PCR_MASK);
            mb_pol.encode_into(&mut mb_wire).unwrap();
            let (_, fb_ok) = ExpectedPcrPolicy::decode_or_default(&mb_valid);
            let (_, fb_bad) = ExpectedPcrPolicy::decode_or_default(&mb_tampered);
            mb_json.clear();
            mb_rep.write_json_into(&mut mb_json);
            black_box((v, fb_ok, fb_bad, mb_wire.len(), mb_json.len()));
        }
    });
    assert_eq!(stats_mb, AllocStats::default(), "measured_boot_policy");
}

fn median_ns_per_op(mut f: impl FnMut(), ops_per_call: u64) -> f64 {
    let mut samples = [0.0f64; 5];
    for sample in &mut samples {
        let start = Instant::now();
        f();
        let dt_ns = start.elapsed().as_nanos() as f64;
        *sample = dt_ns / (ops_per_call as f64);
    }
    samples.sort_by(f64::total_cmp);
    samples[2]
}

#[test]
fn paired_abab_benchmarks_all_seven_modules_release_gate() {
    let elf_pol = ElfLoaderPolicy::default();
    let elf_rep = elf_selftest();
    let segs = pie_segments();
    let spec = pie_spec(&segs);
    let mut elf_regions = [dummy_region(); MAX_PLANNED_REGIONS];
    let mut elf_wire = Vec::with_capacity(ELF_WIRE_LEN);
    let mut elf_json = String::with_capacity(512);

    let mut broker = CapabilityBroker::new();
    let cap_pol = broker.policy();
    let cap_rep = cap_selftest();
    let mut cap_wire = Vec::with_capacity(CAP_WIRE_LEN);
    let mut cap_json = String::with_capacity(512);
    let svc = PrincipalId::SystemService(1);
    let app = PrincipalId::NativeApp(2);
    let other_owner = PrincipalId::NativeApp(99);
    let _ = broker
        .mint_root(MintRequest {
            caller: PrincipalId::KernelRoot,
            owner: other_owner,
            resource: ResourceKind::AudioStream(1),
            rights: CapRights::READ,
            expires_ms: Some(1_000_000),
            now_ms: 0,
        })
        .unwrap();

    let mut sb = AgentSandboxBroker::new(
        SessionId(1),
        AgentSandboxPolicy {
            max_calls_per_turn: 256,
            max_identical_repeats: 16,
            ..AgentSandboxPolicy::default()
        },
    )
    .unwrap();
    let sb_pol = sb.policy();
    let sb_rep = sandbox_selftest();
    for i in 0..RECEIPT_RING_CAPACITY {
        let _ = sb.evaluate_tool_call(ToolCallRequest {
            tool_id: ToolId((i % 8 + 1) as u32),
            category: ToolCategory::HardwareInspect,
            declared_tier: ToolRiskTier::Tier0ReadOnlyInspect,
            args_hash: [i as u8; 32],
            write_bytes: 0,
            owner_confirmed: false,
            checkpoint_hash: None,
            now_ms: i as u64,
        });
    }
    let mut sb_receipts = Vec::with_capacity(RECEIPT_RING_CAPACITY);
    let mut sb_wire = Vec::with_capacity(SANDBOX_WIRE_LEN);
    let mut sb_json = String::with_capacity(640);

    let prn_pol = PrintSpoolPolicyConfig {
        max_jobs_per_submitter: 32,
        ..PrintSpoolPolicyConfig::default()
    };
    let mut spooler = PrintSpooler::new(prn_pol).unwrap();
    let prn_rep = print_selftest();
    let mut prn_wire = Vec::with_capacity(PRINT_POLICY_WIRE_LEN);
    let mut prn_json = String::with_capacity(512);

    let shr_pol = ScreenSharePolicyConfig {
        max_session_ttl_secs: 43_200,
        ..ScreenSharePolicyConfig::default()
    };
    let mut portal = ScreenSharePortal::new(shr_pol).unwrap();
    let shr_rep = share_selftest();
    let mut shr_wire = Vec::with_capacity(SHARE_POLICY_WIRE_LEN);
    let mut shr_json = String::with_capacity(512);

    let bt_cfg = sample_bonded_bt_config(16);
    let mut bt_wire = Vec::with_capacity(512);
    bt_cfg.encode_into(&mut bt_wire).unwrap();
    let mut bt_decoded_buf = sample_bonded_bt_config(16);
    let bt_rep = bt_selftest();
    let mut bt_json = String::with_capacity(512);

    let (_mb_bank, _mb_log, mb_pol) = build_measured_boot_fixture();
    let mb_valid = mb_pol.encode_to_array().unwrap();
    let mut mb_tampered = mb_valid;
    mb_tampered[25] ^= 0x01;
    let mut mb_wire = Vec::with_capacity(MEASURED_BOOT_WIRE_LEN);
    let mb_rep = mb_selftest().unwrap();
    let mut mb_json = String::with_capacity(256);

    let mut a = [[0.0f64; 2]; 7];
    let mut b = [[0.0f64; 2]; 7];
    let mut b_allocs = [AllocStats::default(); 7];
    let mut a_allocs = [AllocStats::default(); 7];

    let a_elf_status_baseline =
        |pol: &ElfLoaderPolicy,
         runs: u64,
         rep: &cranos_runtime::elf_loader_policy::LoaderSelftestReport| {
            let failed = match rep.failed_check {
                Some(name) => format!("\"{name}\""),
                None => String::from("null"),
            };
            let selftest_json = format!(
                "{{\"passed\":{},\"checks_passed\":{},\"checks_total\":{},\"failed_check\":{}}}",
                rep.passed, rep.checks_passed, rep.checks_total, failed
            );
            format!(
                "{{\"ok\":true,\"codec_magic\":\"CRNELF01\",\"codec_version\":1,\"require_wx_strict\":{},\"require_pie_for_untrusted\":{},\"require_relro_bind_now\":{},\"require_aslr_entropy\":{},\"stack_guard_pages\":{},\"max_memsz_mib\":[{},{},{},{}],\"selftest_runs\":{},\"last_selftest\":{}}}\n",
                pol.require_wx_strict,
                pol.require_pie_for_untrusted,
                pol.require_relro_bind_now,
                pol.require_aslr_entropy,
                pol.stack_guard_pages,
                pol.max_memsz_mib[0],
                pol.max_memsz_mib[1],
                pol.max_memsz_mib[2],
                pol.max_memsz_mib[3],
                runs,
                selftest_json,
            )
        };
    let a_cap_status_baseline =
        |b: &CapabilityBroker,
         runs: u64,
         rep: &cranos_runtime::capability_broker::CapSelftestReport| {
            let failed = match rep.failed_check {
                Some(name) => format!("\"{name}\""),
                None => String::from("null"),
            };
            let selftest_json = format!(
                "{{\"passed\":{},\"checks_passed\":{},\"checks_total\":{},\"failed_check\":{}}}",
                rep.passed, rep.checks_passed, rep.checks_total, failed
            );
            format!(
                "{{\"ok\":true,\"codec_magic\":\"CRNCAP02\",\"codec_version\":1,\"max_slots\":{},\"active_caps\":{},\"free_slots\":{},\"max_delegation_depth\":8,\"total_mints\":0,\"total_delegations\":0,\"total_revocations\":0,\"access_allowed\":0,\"access_denied\":0,\"selftest_runs\":{},\"last_selftest\":{}}}\n",
                MAX_CAP_SLOTS,
                b.active_cap_count(),
                b.free_slot_count(),
                runs,
                selftest_json,
            )
        };
    let a_bt_json_baseline =
        |r: &cranos_runtime::bluetooth_device_policy::BtPolicySelftestReport| {
            let mut detail_escaped = String::with_capacity(r.detail.len());
            for ch in r.detail.chars() {
                match ch {
                    '\\' => detail_escaped.push_str("\\\\"),
                    '"' => detail_escaped.push_str("\\\""),
                    '\n' => detail_escaped.push_str("\\n"),
                    _ => detail_escaped.push(ch),
                }
            }
            format!(
                "{{\"ok\":{},\"passed\":{},\"discoverable_lock_airgap_verified\":{},\"hid_keyboard_mitm_verified\":{},\"a2dp_hfp_lifecycle_verified\":{},\"gamepad_coex_verified\":{},\"codec_crc_verified\":{},\"detail\":\"{}\"}}",
                r.passed,
                r.passed,
                r.discoverable_lock_airgap_verified,
                r.hid_keyboard_mitm_verified,
                r.a2dp_hfp_lifecycle_verified,
                r.gamepad_coex_verified,
                r.codec_crc_verified,
                detail_escaped,
            )
        };
    assert_eq!(
        a_elf_status_baseline(&elf_pol, 5, &elf_rep),
        elf_pol.status_json(5, Some(&elf_rep))
    );
    assert_eq!(a_bt_json_baseline(&bt_rep), bt_rep.to_json());

    for pair in 0..2usize {
        // 1. elf_loader_policy: allocating encode + format! status_json vs zero-alloc *_into
        let (_, sa0) = measure_allocs(|| {
            a[0][pair] = median_ns_per_op(
                || {
                    for i in 0..500u64 {
                        let plan = elf_pol
                            .validate_and_plan_into(
                                &spec,
                                BinaryTrustTier::GeneratedLlmApp,
                                AslrMode::HardwareEntropy {
                                    entropy_u64: 0xDEAD_BEEF_0000_1111u64.wrapping_add(i),
                                },
                                &mut elf_regions,
                            )
                            .unwrap();
                        let blob = elf_pol.encode();
                        let js = a_elf_status_baseline(&elf_pol, i, &elf_rep);
                        black_box((plan.image_base, blob.len(), js.len()));
                    }
                },
                500,
            );
        });
        a_allocs[0] = sa0;
        let (_, sb0) = measure_allocs(|| {
            b[0][pair] = median_ns_per_op(
                || {
                    for i in 0..500u64 {
                        let plan = elf_pol
                            .validate_and_plan_into(
                                &spec,
                                BinaryTrustTier::GeneratedLlmApp,
                                AslrMode::HardwareEntropy {
                                    entropy_u64: 0xDEAD_BEEF_0000_1111u64.wrapping_add(i),
                                },
                                &mut elf_regions,
                            )
                            .unwrap();
                        elf_pol.encode_into(&mut elf_wire);
                        elf_pol.status_json_into(i, Some(&elf_rep), &mut elf_json);
                        black_box((plan.image_base, elf_wire.len(), elf_json.len()));
                    }
                },
                500,
            );
        });
        b_allocs[0] = sb0;

        // 2. capability_broker: identical mint/delegate/revoke + allocating encode/format! status vs *_into
        let (_, sa1) = measure_allocs(|| {
            a[1][pair] = median_ns_per_op(
                || {
                    for i in 0..500u64 {
                        let r = broker
                            .mint_root(MintRequest {
                                caller: PrincipalId::KernelRoot,
                                owner: svc,
                                resource: ResourceKind::FileSubtree(i + 1),
                                rights: CapRights::READ | CapRights::DELEGATE,
                                expires_ms: Some(i + 10_000),
                                now_ms: i,
                            })
                            .unwrap();
                        let c = broker
                            .delegate(DelegateRequest {
                                caller: svc,
                                parent: r,
                                recipient: app,
                                rights: CapRights::READ,
                                expires_ms: Some(i + 5_000),
                                now_ms: i,
                            })
                            .unwrap();
                        let rev = broker
                            .revoke_principal(PrincipalId::KernelRoot, svc)
                            .unwrap();
                        let blob = cap_pol.encode();
                        let js = a_cap_status_baseline(&broker, i, &cap_rep);
                        black_box((c.slot, rev, blob.len(), js.len()));
                    }
                },
                500,
            );
        });
        a_allocs[1] = sa1;
        let (_, sb1) = measure_allocs(|| {
            b[1][pair] = median_ns_per_op(
                || {
                    for i in 0..500u64 {
                        let r = broker
                            .mint_root(MintRequest {
                                caller: PrincipalId::KernelRoot,
                                owner: svc,
                                resource: ResourceKind::FileSubtree(i + 1),
                                rights: CapRights::READ | CapRights::DELEGATE,
                                expires_ms: Some(i + 10_000),
                                now_ms: i,
                            })
                            .unwrap();
                        let c = broker
                            .delegate(DelegateRequest {
                                caller: svc,
                                parent: r,
                                recipient: app,
                                rights: CapRights::READ,
                                expires_ms: Some(i + 5_000),
                                now_ms: i,
                            })
                            .unwrap();
                        let rev = broker
                            .revoke_principal(PrincipalId::KernelRoot, svc)
                            .unwrap();
                        cap_pol.encode_into(&mut cap_wire);
                        broker.status_json_into(i, Some(&cap_rep), &mut cap_json);
                        black_box((c.slot, rev, cap_wire.len(), cap_json.len()));
                    }
                },
                500,
            );
        });
        b_allocs[1] = sb1;

        // 3. llm_agent_sandbox: allocating export + encode + status_json vs *_into
        let (_, sa2) = measure_allocs(|| {
            a[2][pair] = median_ns_per_op(
                || {
                    for i in 0..500u64 {
                        let exp = sb.receipts().export_chronological();
                        let blob = sb_pol.encode();
                        let js = sb.status_json(i, Some(&sb_rep));
                        black_box((exp.len(), blob.len(), js.len()));
                    }
                },
                500,
            );
        });
        a_allocs[2] = sa2;
        let (_, sb2) = measure_allocs(|| {
            b[2][pair] = median_ns_per_op(
                || {
                    for i in 0..500u64 {
                        sb.receipts().export_chronological_into(&mut sb_receipts);
                        sb_pol.encode_into(&mut sb_wire);
                        sb.status_json_into(i, Some(&sb_rep), &mut sb_json);
                        black_box((sb_receipts.len(), sb_wire.len(), sb_json.len()));
                    }
                },
                500,
            );
        });
        b_allocs[2] = sb2;

        // 4. print_spool_policy: identical job lifecycle + alloc encode/to_json vs *_into
        let (_, sa3) = measure_allocs(|| {
            a[3][pair] = median_ns_per_op(
                || {
                    for _ in 0..500 {
                        let v = spooler
                            .submit_job(
                                &PrintJobRequest {
                                    submitter: PrintSubmitter::Container(1),
                                    target_id: 1,
                                    format: PrintPayloadFormat::Pdf,
                                    title: "invoice-2026",
                                    pages: 1,
                                    copies: 1,
                                    payload_bytes: 512,
                                    payload_head: b"%PDF-1.7\n",
                                },
                                PrintEnvironment::default(),
                            )
                            .unwrap();
                        let d = spooler
                            .dispatch_next(PrintSubmitter::HostSystem, PrintEnvironment::default())
                            .unwrap();
                        spooler
                            .finish_job(PrintSubmitter::HostSystem, v.job_id, true)
                            .unwrap();
                        let blob = prn_pol.encode().unwrap();
                        let js = prn_rep.to_json();
                        black_box((d, blob.len(), js.len()));
                    }
                },
                500,
            );
        });
        a_allocs[3] = sa3;
        let (_, sb3) = measure_allocs(|| {
            b[3][pair] = median_ns_per_op(
                || {
                    for _ in 0..500 {
                        let v = spooler
                            .submit_job(
                                &PrintJobRequest {
                                    submitter: PrintSubmitter::Container(1),
                                    target_id: 1,
                                    format: PrintPayloadFormat::Pdf,
                                    title: "invoice-2026",
                                    pages: 1,
                                    copies: 1,
                                    payload_bytes: 512,
                                    payload_head: b"%PDF-1.7\n",
                                },
                                PrintEnvironment::default(),
                            )
                            .unwrap();
                        let d = spooler
                            .dispatch_next(PrintSubmitter::HostSystem, PrintEnvironment::default())
                            .unwrap();
                        spooler
                            .finish_job(PrintSubmitter::HostSystem, v.job_id, true)
                            .unwrap();
                        prn_pol.encode_into(&mut prn_wire).unwrap();
                        prn_json.clear();
                        prn_rep.write_json_into(&mut prn_json);
                        black_box((d, prn_wire.len(), prn_json.len()));
                    }
                },
                500,
            );
        });
        b_allocs[3] = sb3;

        // 5. screen_share_portal: identical grant lifecycle + alloc encode/to_json vs *_into
        let (_, sa4) = measure_allocs(|| {
            a[4][pair] = median_ns_per_op(
                || {
                    for i in 0..500u64 {
                        let g = portal
                            .request_share(
                                ShareRequester::Container(1),
                                ShareTarget::SingleWindow { window_id: 50 },
                                SurfaceSensitivity::Normal,
                                30,
                                i,
                            )
                            .unwrap();
                        let st = portal.stats();
                        portal.revoke_grant(PortalAuthority::HostOwner, &g).unwrap();
                        let blob = shr_pol.encode().unwrap();
                        let js = shr_rep.to_json();
                        black_box((st, blob.len(), js.len()));
                    }
                },
                500,
            );
        });
        a_allocs[4] = sa4;
        let (_, sb4) = measure_allocs(|| {
            b[4][pair] = median_ns_per_op(
                || {
                    for i in 0..500u64 {
                        let g = portal
                            .request_share(
                                ShareRequester::Container(1),
                                ShareTarget::SingleWindow { window_id: 50 },
                                SurfaceSensitivity::Normal,
                                30,
                                i,
                            )
                            .unwrap();
                        let st = portal.stats();
                        portal.revoke_grant(PortalAuthority::HostOwner, &g).unwrap();
                        shr_pol.encode_into(&mut shr_wire).unwrap();
                        shr_json.clear();
                        shr_rep.write_json_into(&mut shr_json);
                        black_box((st, shr_wire.len(), shr_json.len()));
                    }
                },
                500,
            );
        });
        b_allocs[4] = sb4;

        // 6. bluetooth_device_policy: 16-device CRNBLU01 encode + decode + format! to_json vs *_into
        let (_, sa5) = measure_allocs(|| {
            a[5][pair] = median_ns_per_op(
                || {
                    for _ in 0..500 {
                        let blob = bt_cfg.encode().unwrap();
                        let dec = BtPolicyConfig::decode(&blob).unwrap();
                        let js = a_bt_json_baseline(&bt_rep);
                        black_box((dec.bonded_devices.len(), js.len()));
                    }
                },
                500,
            );
        });
        a_allocs[5] = sa5;
        let (_, sb5) = measure_allocs(|| {
            b[5][pair] = median_ns_per_op(
                || {
                    for _ in 0..500 {
                        bt_cfg.encode_into(&mut bt_wire).unwrap();
                        bt_decoded_buf.decode_into(&bt_wire).unwrap();
                        bt_json.clear();
                        bt_rep.write_json_into(&mut bt_json);
                        black_box((bt_decoded_buf.bonded_devices.len(), bt_json.len()));
                    }
                },
                500,
            );
        });
        b_allocs[5] = sb5;

        // 7. measured_boot_policy: encode + tampered decode_or_default (format! CorruptPolicy baseline vs zero-alloc)
        let (_, sa6) = measure_allocs(|| {
            a[6][pair] = median_ns_per_op(
                || {
                    for _ in 0..500 {
                        let blob = mb_pol.encode().unwrap();
                        let dec = corrupt_crnmba01_reference_decode(&mb_tampered);
                        let js = mb_rep.to_json();
                        black_box((blob.len(), dec.is_err(), js.len()));
                    }
                },
                500,
            );
        });
        a_allocs[6] = sa6;
        let (_, sb6) = measure_allocs(|| {
            b[6][pair] = median_ns_per_op(
                || {
                    for _ in 0..500 {
                        mb_pol.encode_into(&mut mb_wire).unwrap();
                        let (_, fb) = ExpectedPcrPolicy::decode_or_default(&mb_tampered);
                        mb_json.clear();
                        mb_rep.write_json_into(&mut mb_json);
                        black_box((mb_wire.len(), fb, mb_json.len()));
                    }
                },
                500,
            );
        });
        b_allocs[6] = sb6;
    }

    let names = [
        "elf_loader_policy",
        "capability_broker",
        "llm_agent_sandbox",
        "print_spool_policy",
        "screen_share_portal",
        "bluetooth_device_policy",
        "measured_boot_policy",
    ];
    let avg = |pair: [f64; 2]| (pair[0] + pair[1]) * 0.5;
    let mut summary = String::new();
    for i in 0..7 {
        let a_avg = avg(a[i]);
        let b_avg = avg(b[i]);
        let speedup = a_avg / b_avg.max(0.1);
        assert_eq!(
            b_allocs[i],
            AllocStats::default(),
            "zero-alloc B path violated for {}",
            names[i]
        );
        assert!(
            a_allocs[i].alloc_calls > 0,
            "baseline A path unexpectedly had 0 allocs for {}",
            names[i]
        );
        let _ = write!(
            summary,
            "{}: {:.1}ns->{:.1}ns ({:.2}x, allocs {}->0) | ",
            names[i], a_avg, b_avg, speedup, a_allocs[i].alloc_calls
        );
    }
    black_box(&summary);
    eprintln!("ABAB_SUMMARY {summary}");
}
