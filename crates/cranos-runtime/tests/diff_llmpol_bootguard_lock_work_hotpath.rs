use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::{BTreeMap, VecDeque};
use std::fmt::Write as _;
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use cranos_boot_info::slots::LoaderTiming;
use cranos_runtime::boot_driver_guard::{
    AdmissionOperation, AdmissionRequest, BOOT_DRIVER_GUARD_ABI_VERSION, BootCriticalRegistry,
    BootDeviceKind, BootGuardSelftestReport, DEFAULT_MIN_ADVERSARIAL_PROBES, DriverAdmissionGuard,
    GuardDenial, KernelBootGeneration, KernelPipelineState, MAX_SEEN_NONCES, POLICY_LEDGER_BYTES,
    PciBdf, PciDeviceDescriptor, PlatformDeviceRole, TestReceiptPayload, VerifiedTestReceipt,
    derive_owner_key_fingerprint,
};
use cranos_runtime::boot_profile::{
    BootMilestones, ColdBootTrace, LoadPromptQueue, RawBootTrace, parse_model_cfg,
    parse_model_cfg_ref, resolve_boot_config,
};
use cranos_runtime::compiler_differential::{
    ACCEPTANCE_REPORT_BYTES, CancelAuditError, CancelStressTracker, DesktopLatencyBudget,
    DifferentialAcceptanceReport, DifferentialSuite, ExecutionOutcome, MIN_DIFFERENTIAL_PROGRAMS,
    ProgramCategory, WorkerAllocationSnapshot, run_selftest,
};
use cranos_runtime::llm_runtime_policy::{
    CoexistenceInput, KvPrefixKey, KvPrefixLedger, LlmCoexistencePacer, LlmPolicySelftestReport,
    SamplingMode, SpeculativeDraftController,
};
use cranos_runtime::lock::{
    ATTEMPTS_FILE_LEN, Derive, Disk, FREE_ATTEMPTS, File, KEY_FILE_LEN, Key, MAX_PASSWORD,
    OPEN_FILE_LEN, Press, Protection, Screen, View, decode_attempts, encode, encode_attempts,
    encode_attempts_into, encode_into, protection,
};
use cranos_runtime::work_state::{
    ContainerWork, DocumentWork, EvictionPlan, LogoutHold, ParticipantInit, SaveOutcome, WorkState,
    WorkStatusSnapshot, plan_ram_eviction, plan_ram_eviction_into, write_status_json_into,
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

fn sha256_chunks_ref(chunks: &[&[u8]]) -> [u8; 32] {
    let mut h = Sha256::new();
    for c in chunks {
        h.update(c);
    }
    h.finalize().into()
}

fn splitmix64_ref(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn evaluate_alloc_btree_oracle(s: u64) -> ExecutionOutcome {
    let mut vec_vals = Vec::with_capacity(12);
    let mut map = BTreeMap::new();
    for i in 0u64..12 {
        let k = splitmix64_ref(s.wrapping_add(i)) % 19;
        let v = splitmix64_ref(s ^ (i * 31)) & 0xFFFF;
        vec_vals.push(k as u32);
        map.insert(k as u32, v as u32);
    }
    vec_vals.sort_unstable();
    vec_vals.dedup();
    if let Some(&first_k) = vec_vals.first() {
        map.remove(&first_k);
    }
    let mut out = Vec::with_capacity(vec_vals.len() * 4 + map.len() * 8);
    for &v in &vec_vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for (&k, &v) in &map {
        out.extend_from_slice(&k.to_le_bytes());
        out.extend_from_slice(&v.to_le_bytes());
    }
    ExecutionOutcome {
        compiled_ok: true,
        exit_code: 0,
        stdout_sha256: sha256_chunks_ref(&[b"alloc", &out]),
        diagnostic_code: None,
    }
}

fn evaluate_utf8_oracle(s: u64) -> ExecutionOutcome {
    let samples = [
        "cranos-\u{03BB}-rust",
        "kernel:\u{2713}:ok",
        "utf8-\u{1F980}-parity",
        "slice-\u{00E9}-check",
    ];
    let base = samples[(s as usize) % samples.len()];
    let mut text = String::from(base);
    text.push(':');
    text.push(char::from(b'a' + ((s as u8) % 26)));
    let char_count = text.chars().count() as u32;
    let byte_len = text.len() as u32;
    let parts = text.split('-').count() as u32;
    let replaced = text.replace('-', "_");
    ExecutionOutcome {
        compiled_ok: true,
        exit_code: 0,
        stdout_sha256: sha256_chunks_ref(&[
            b"utf8",
            &char_count.to_le_bytes(),
            &byte_len.to_le_bytes(),
            &parts.to_le_bytes(),
            replaced.as_bytes(),
        ]),
        diagnostic_code: None,
    }
}

fn sample_raw_trace(with_efi: bool, esc: bool) -> RawBootTrace {
    let hz = 3_000_000_000u64;
    let ms = |m: u64| m * 3_000_000;
    RawBootTrace {
        clock_source: if esc {
            String::from("CPUID\"test\\line\n\t\x05")
        } else {
            String::from("CPUID")
        },
        tsc_hz: hz,
        has_efi_handoff: with_efi,
        base_tsc: 1_000_000,
        kernel_entry_tsc: 1_000_000 + ms(220),
        uefi_timing: with_efi.then(|| {
            LoaderTiming::new(
                1_000_000,
                1_000_000 + ms(30),
                1_000_000 + ms(60),
                1_000_000 + ms(140),
                1_000_000 + ms(150),
                1_000_000 + ms(215),
            )
        }),
        phases: vec![
            ("cpu", 1_000_000 + ms(222)),
            ("memory", 1_000_000 + ms(225)),
            ("nvme", 1_000_000 + ms(245)),
            ("smp", 1_000_000 + ms(260)),
            ("frame", 1_000_000 + ms(310)),
            ("ready", 1_000_000 + ms(420)),
        ],
        nic_link_tsc: Some(1_000_000 + ms(330)),
        ipv4_ready_tsc: Some(1_000_000 + ms(390)),
        dhcp_ready_tsc: Some(1_000_000 + ms(390)),
        dns_configured_tsc: Some(1_000_000 + ms(390)),
        dns_resolved_tsc: Some(1_000_000 + ms(450)),
        snapshot_store_ready_tsc: Some(1_000_000 + ms(315)),
        snapshot_ready_tsc: Some(1_000_000 + ms(510)),
        snapshot_label: if esc {
            Some(String::from("base:@\"linux\\snap\""))
        } else {
            Some(String::from("base:@linux"))
        },
        zygote_ready_tsc: Some(1_000_000 + ms(540)),
        first_app_pixel_tsc: Some(1_000_000 + ms(590)),
    }
}

struct DummyDisk {
    attempts: u32,
}

impl Disk for DummyDisk {
    fn write_attempts(&mut self, count: u32) -> Result<(), String> {
        self.attempts = count;
        Ok(())
    }

    fn write_key(&mut self, _key: Option<&Key>) -> Result<(), String> {
        Ok(())
    }
}

fn lock_screen_with_attempts(attempts: u32) -> (Screen, DummyDisk) {
    let salt = [7u8; 16];
    let hash = Derive::new(b"open sesame", &salt, 10)
        .step(u32::MAX)
        .unwrap();
    let key = Key::new(salt, 10, hash);
    let mut disk = DummyDisk { attempts };
    let mut screen = Screen::at_start(Protection::Password(key), attempts, 0);
    for ch in "sesam".chars() {
        screen.press(Press::Char(ch), 0, &mut disk);
    }
    (screen, disk)
}

#[test]
fn parity_all_six_modules_bit_exact() {
    // 1. compiler_differential parity
    let corpus = DifferentialSuite::generate_corpus(MIN_DIFFERENTIAL_PROGRAMS);
    let mut reused_corpus = Vec::new();
    DifferentialSuite::generate_corpus_into(MIN_DIFFERENTIAL_PROGRAMS, &mut reused_corpus);
    assert_eq!(corpus, reused_corpus);

    for prog in &corpus {
        let got = DifferentialSuite::evaluate_reference(prog);
        match prog.category {
            ProgramCategory::AllocVecBTree => {
                assert_eq!(got, evaluate_alloc_btree_oracle(prog.seed));
            }
            ProgramCategory::Utf8StringOps => {
                assert_eq!(got, evaluate_utf8_oracle(prog.seed));
            }
            _ => {}
        }
    }

    let mut tracker = CancelStressTracker::new(WorkerAllocationSnapshot::default());
    let alloc = WorkerAllocationSnapshot {
        allocated_pages: 10,
        device_grants: 2,
        file_descriptors: 3,
        worker_handles: 1,
    };
    for id in 1u64..=10 {
        tracker.spawn_worker(id, alloc).unwrap();
    }
    assert_eq!(
        tracker.spawn_worker(5, alloc),
        Err(CancelAuditError::DuplicateWorkerId(5))
    );
    assert_eq!(
        tracker.cancel_and_revoke(99, 10, alloc),
        Err(CancelAuditError::UnknownWorkerId(99))
    );
    for id in [3u64, 7, 1, 10, 2, 8, 4, 9, 6, 5] {
        tracker.cancel_and_revoke(id, 25, alloc).unwrap();
    }
    assert!(tracker.residual_delta().is_zero());

    let mut budget = DesktopLatencyBudget::with_capacity(4, 128);
    let mut sort_scratch = Vec::new();
    for i in 0..100u64 {
        let _ = budget.record_frame_us(10_000 + (i % 50) * 800);
    }
    assert_eq!(budget.summarize(), budget.summarize_into(&mut sort_scratch));

    let report = run_selftest();
    let mut enc_buf = [0u8; ACCEPTANCE_REPORT_BYTES];
    report.encode_into(&mut enc_buf);
    assert_eq!(enc_buf, report.encode());
    let mut diff_json = String::new();
    report.write_json_into(&mut diff_json);
    assert!(diff_json.contains("\"codec_magic\":\"CRNDIF01\""));
    assert!(diff_json.contains("\"programs_matched\":1000"));

    // 2. llm_runtime_policy parity (sliding KV cache matches naive VecDeque oracle)
    let mut kv = KvPrefixLedger::with_capacity(16, 32).unwrap();
    let mut oracle_tokens = VecDeque::<u32>::new();
    let key_a = KvPrefixKey {
        model_sha256: [1u8; 32],
        system_prompt_sha256: [2u8; 32],
        tools_rev: 1,
        thinking_enabled: false,
        sampling_mode: SamplingMode::Greedy,
    };
    let key_b = KvPrefixKey {
        model_sha256: [3u8; 32],
        ..key_a
    };
    let initial: Vec<u32> = (1..=12).collect();
    kv.plan_and_commit(key_a, &initial).unwrap();
    oracle_tokens.extend(initial);

    for step in 0u32..120 {
        let batch_len = ((step % 5) + 1) as usize;
        let gen_batch: Vec<u32> = (0..batch_len).map(|k| 100 + step * 8 + k as u32).collect();
        let evicted = kv.append_generated_tokens(&gen_batch).unwrap();
        oracle_tokens.extend(gen_batch);
        let mut expected_evicted = 0usize;
        while oracle_tokens.len() > 16 {
            oracle_tokens.pop_front();
            expected_evicted += 1;
        }
        assert_eq!(evicted, expected_evicted);
        let oracle_slice: Vec<u32> = oracle_tokens.iter().copied().collect();
        assert_eq!(kv.cached_tokens(), oracle_slice.as_slice());

        if step % 17 == 5 {
            let k = if step % 34 == 5 { key_b } else { key_a };
            let next_prompt: Vec<u32> = oracle_slice
                .iter()
                .take(6)
                .copied()
                .chain([900 + step, 901 + step])
                .collect();
            let _ = kv.plan_and_commit(k, &next_prompt).unwrap();
            oracle_tokens.clear();
            oracle_tokens.extend(next_prompt);
            assert_eq!(
                kv.cached_tokens(),
                oracle_tokens.iter().copied().collect::<Vec<_>>().as_slice()
            );
        }
    }
    let slice_budget = LlmCoexistencePacer::default().evaluate(CoexistenceInput {
        gpu_temp_c: 70,
        cpu_temp_c: 65,
        gpu_power_mw: 60_000,
        active_venus_clients: 1,
        vr_streaming_active: false,
        vram_total_mib: 8192,
        vram_model_base_mib: 4096,
    });
    let mut json_buf = String::new();
    slice_budget.write_json_into(&mut json_buf);
    assert!(json_buf.contains("\"thermal_zone\":\"normal\""));

    // 3. boot_driver_guard parity: priority order, overflow BDFs, 512+ FIFO nonce eviction
    let mut reg_a = BootCriticalRegistry::new();
    let mut reg_b = BootCriticalRegistry::new();
    let mut bdfs = Vec::new();
    for d in 0..12u8 {
        bdfs.push(PciBdf::new(0, d, 0).unwrap());
    }
    for &bdf in &bdfs {
        reg_a.register_watchdog(bdf);
        reg_a.register_boot_storage(bdf);
    }
    for &bdf in bdfs.iter().rev() {
        reg_b.register_boot_storage(bdf);
        reg_b.register_watchdog(bdf);
    }
    assert_eq!(reg_a, reg_b);
    for &bdf in &bdfs {
        assert_eq!(
            reg_a.reserved_kind(bdf),
            Some(BootDeviceKind::BootStorageController)
        );
    }

    let owner_secret = [0x41u8; 32];
    let verifier_secret = [0x23u8; 32];
    let fp = derive_owner_key_fingerprint(&owner_secret);
    let mut policy = cranos_runtime::boot_driver_guard::AutonomousDevPolicy::default_for_owner(fp);
    policy.policy_version = 2;
    policy.peripheral_mode =
        cranos_runtime::boot_driver_guard::TierPolicyMode::AutoInstallWithReceipt;
    let mut pol_buf = [0u8; POLICY_LEDGER_BYTES];
    policy.encode_ledger_into(&mut pol_buf).unwrap();
    assert_eq!(pol_buf, policy.encode_ledger().unwrap());

    let mut guard = DriverAdmissionGuard::from_ledger(
        &pol_buf,
        owner_secret,
        verifier_secret,
        BootCriticalRegistry::new(),
    )
    .unwrap();
    let usb_dev = PciDeviceDescriptor {
        bdf: PciBdf::new(4, 1, 0).unwrap(),
        vendor_id: 0x10C4,
        device_id: 0xEA60,
        class_code: 0x07,
        subclass: 0x00,
        prog_if: 0x00,
        dma_capable: false,
        platform_role: PlatformDeviceRole::HotPluggableUsbPeripheral,
    };
    let art = [0x12u8; 32];
    let src = [0x34u8; 32];
    let pipe = KernelPipelineState {
        active_generation: KernelBootGeneration::Stable,
        candidate_armed: false,
        stable_intact: true,
        recovery_intact: true,
        hardware_watchdog_present: true,
        hardware_watchdog_armed: true,
        iommu_available: true,
        iommu_active_for_target: true,
    };
    let make_req = |nonce: u64| AdmissionRequest {
        operation: AdmissionOperation::DriverInstall,
        device: usb_dev,
        artifact_sha256: art,
        source_sha256: src,
        abi_version: BOOT_DRIVER_GUARD_ABI_VERSION,
        target_device_id: usb_dev.canonical_device_id(),
        now_secs: 1_750_000_000,
        pipeline: pipe,
        test_receipt: Some(VerifiedTestReceipt::mint(
            &verifier_secret,
            TestReceiptPayload {
                receipt_nonce: nonce,
                issued_at_secs: 1_750_000_000,
                artifact_sha256: art,
                source_sha256: src,
                abi_version: BOOT_DRIVER_GUARD_ABI_VERSION,
                target_device_id: usb_dev.canonical_device_id(),
                adversarial_probes_passed: DEFAULT_MIN_ADVERSARIAL_PROBES,
                fault_recovery_cycles_passed: 0,
                unauthorized_accesses: 0,
                leaked_resources: 0,
                iommu_verified: false,
            },
        )),
        owner_auth: None,
    };

    for nonce in 1u64..=(MAX_SEEN_NONCES as u64 + 64) {
        assert!(guard.evaluate(&make_req(nonce)).is_ok());
    }
    // Nonces still within 512 FIFO window must remain rejected; evicted tail (1..=64) is evicted.
    for still_active in 65u64..=(MAX_SEEN_NONCES as u64 + 64) {
        assert_eq!(
            guard.evaluate(&make_req(still_active)),
            Err(GuardDenial::ReplayedTestReceipt)
        );
    }
    assert!(guard.evaluate(&make_req(1)).is_ok());

    let mut receipts_buf = Vec::new();
    guard.audit_receipts_into(&mut receipts_buf);
    assert_eq!(receipts_buf, guard.audit_receipts());
    BootGuardSelftestReport {
        passed: true,
        classifications_verified: 5,
        adversarial_probes_tested: 1008,
        adversarial_probes_denied: 1008,
        unauthorized_admissions: 0,
        policy_corruptions: 0,
        ledger_roundtrip_verified: true,
        audit_chain_verified: true,
        audit_receipts_recorded: 100,
    }
    .write_json_into(&mut json_buf);
    assert!(json_buf.contains("\"audit_chain_verified\":true"));

    // 4. boot_profile byte-exact JSON and MODEL.CFG parity
    for (with_efi, esc) in [(true, false), (false, false), (true, true)] {
        let raw = sample_raw_trace(with_efi, esc);
        let trace = ColdBootTrace::from_raw(&raw);
        let expected = trace.to_json();
        let mut streamed = String::from("dirty_prefix");
        raw.write_json_into(&mut streamed);
        assert_eq!(streamed, expected);
        let mut from_struct = String::new();
        trace.write_json_into(&mut from_struct);
        assert_eq!(from_struct, expected);
    }

    let cfg = b"model=vol0:/cranos/a.gguf\nbackend=gpu\nfallback=fail\nthinking=off\ntools=on\nopen_chat=off\n";
    let (m_owned, p_owned) = parse_model_cfg(cfg).unwrap();
    let (m_ref, p_ref) = parse_model_cfg_ref(cfg).unwrap();
    assert_eq!(m_owned.as_deref(), m_ref);
    assert_eq!(p_owned, p_ref);

    let mut ms_a = BootMilestones::new();
    let mut ms_b = BootMilestones::new();
    ms_a.mark_recovery("first long error message", true);
    ms_b.mark_recovery_str("first long error message", true);
    assert_eq!(ms_a, ms_b);
    ms_a.mark_recovery("short", false);
    ms_b.mark_recovery_str("short", false);
    assert_eq!(ms_a, ms_b);

    // 5. lock byte-exact encoding, derive, and Screen::write_view_into parity
    let salt = [9u8; 16];
    let pw_max_utf8 = "\u{1F980}".repeat(MAX_PASSWORD);
    assert_eq!(pw_max_utf8.len(), 4 * MAX_PASSWORD);
    let expected_hash = Derive::new(pw_max_utf8.as_bytes(), &salt, 5)
        .step(u32::MAX)
        .unwrap();
    let key = Key::new(salt, 5, expected_hash);
    let mut key_buf = [0u8; KEY_FILE_LEN];
    assert_eq!(encode_into(Some(&key), &mut key_buf), Some(KEY_FILE_LEN));
    assert_eq!(key_buf.as_slice(), encode(Some(&key)).as_slice());
    let expected_id: [u8; 16] = Sha256::digest(key_buf)[..16].try_into().unwrap();
    assert_eq!(key.id(), expected_id);

    let mut open_buf = [0u8; OPEN_FILE_LEN];
    assert_eq!(encode_into(None, &mut open_buf), Some(OPEN_FILE_LEN));
    assert_eq!(open_buf.as_slice(), encode(None).as_slice());

    for attempts in [0u32, 1, FREE_ATTEMPTS, 42, u32::MAX] {
        let mut att_buf = [0u8; ATTEMPTS_FILE_LEN];
        encode_attempts_into(attempts, &mut att_buf);
        assert_eq!(att_buf.as_slice(), encode_attempts(attempts).as_slice());
        assert_eq!(decode_attempts(File::Content(&att_buf)), attempts);
    }

    let (mut screen, mut disk) = lock_screen_with_attempts(0);
    let mut view_buf = View::default();
    screen.write_view_into(0, &mut view_buf);
    assert_eq!(view_buf, screen.view(0));
    let mut now = 1_000_000_000_000u64;
    for _ in 0..FREE_ATTEMPTS + 2 {
        for c in "wrong".chars() {
            screen.press(Press::Char(c), now, &mut disk);
        }
        screen.press(Press::Enter, now, &mut disk);
        while screen.has_work(now) {
            screen.work(10, now, &mut disk);
        }
        let check_at = now + 1_000_000_000;
        screen.write_view_into(check_at, &mut view_buf);
        assert_eq!(view_buf, screen.view(check_at));
        now += 200_000_000_000;
    }
    assert!(view_buf.message.contains("Try again in "));

    // 6. work_state parity across inline pending saves, container reuse, and eviction
    let mut doc = DocumentWork::new_clean(7);
    doc.edit();
    let t1 = doc.begin_save();
    let t2 = doc.begin_save();
    let t3 = doc.begin_save();
    assert!(doc.finish_save(t1, SaveOutcome::Cancelled));
    assert!(doc.finish_save(t3, SaveOutcome::Failed));
    assert_eq!(doc.state(), WorkState::Unsaved);
    assert!(doc.finish_save(t2, SaveOutcome::Durable));
    assert_eq!(doc.state(), WorkState::Saved);

    let mut c_a = ContainerWork::new();
    let mut c_b = ContainerWork::new();
    assert!(c_a.register_launch("editor", 1, ParticipantInit::ExplicitUnsaved));
    assert!(c_b.register_launch_str("editor", 1, ParticipantInit::ExplicitUnsaved));
    let mut ids = Vec::new();
    c_b.write_unsaved_app_ids(&mut ids);
    assert_eq!(c_a.unsaved_app_ids(), ids);

    let mut hold_a = LogoutHold::new();
    let mut hold_b = LogoutHold::new();
    let _ = hold_a.acquire(1, Some(String::from("Burning")));
    let _ = hold_b.acquire_str(1, Some("Burning"));
    let mut reasons = Vec::new();
    hold_b.write_transient_reasons(&mut reasons);
    assert_eq!(hold_a.transient_reasons(), reasons);

    let entries = [
        (WorkState::Saved, 60),
        (WorkState::Unsaved, 40),
        (WorkState::Saved, 30),
    ];
    let mut drop_buf = Vec::new();
    assert!(plan_ram_eviction_into(&entries, 55, 100, &mut drop_buf));
    assert_eq!(
        plan_ram_eviction(&entries, 55, 100),
        EvictionPlan::DropSavedCaches(drop_buf.clone())
    );
    assert_eq!(drop_buf, vec![0, 2]);
    assert!(plan_ram_eviction_into(&entries, 30, 100, &mut drop_buf));
    assert_eq!(drop_buf, vec![0]);
    assert!(!plan_ram_eviction_into(&entries, 80, 100, &mut drop_buf));
    assert_eq!(
        plan_ram_eviction(&entries, 80, 100),
        EvictionPlan::PreserveUnsaved
    );

    write_status_json_into(
        &WorkStatusSnapshot {
            editor_state: WorkState::Unsaved,
            editor_revision: 4,
            durable_revision: Some(2),
            volatile_revision: Some(3),
            volatile_ram: true,
            captures_state: WorkState::Saved,
            native_state: WorkState::Unsaved,
        },
        &mut json_buf,
    );
    assert_eq!(
        json_buf,
        "{\"editor\":{\"state\":\"unsaved\",\"revision\":4,\"durable_revision\":2,\"volatile_revision\":3,\"volatile_ram\":true},\"captures\":\"saved\",\"native\":\"unsaved\"}"
    );
}

#[test]
fn zero_alloc_steady_state_10000_ops_all_six_modules() {
    // Canary: verify global allocator counting works on this thread.
    let (_, canary) = measure_allocs(|| {
        let mut v = Vec::<u8>::with_capacity(64);
        v.push(1);
        black_box(v);
    });
    assert!(canary.alloc_calls > 0 && canary.alloc_bytes >= 64);

    // 1. compiler_differential (10,000 ops: evaluate_reference, CancelStressTracker, LatencyBudget, encode_into, write_json_into)
    let corpus = DifferentialSuite::generate_corpus(MIN_DIFFERENTIAL_PROGRAMS);
    let baseline = WorkerAllocationSnapshot {
        allocated_pages: 64,
        device_grants: 2,
        file_descriptors: 4,
        worker_handles: 1,
    };
    let mut tracker = CancelStressTracker::new(baseline);
    let mut budget = DesktopLatencyBudget::with_capacity(4, 32);
    let mut sort_scratch = Vec::with_capacity(32);
    let mut enc_buf = [0u8; ACCEPTANCE_REPORT_BYTES];
    let mut json_buf = String::with_capacity(1024);
    let report = run_selftest();

    // Warmup one cycle outside measurement.
    let alloc = WorkerAllocationSnapshot {
        allocated_pages: 16,
        device_grants: 1,
        file_descriptors: 2,
        worker_handles: 1,
    };
    tracker.spawn_worker(1, alloc).unwrap();
    tracker.cancel_and_revoke(1, 10, alloc).unwrap();
    tracker.reset(baseline);
    let _ = budget.record_frame_us(12_000);
    let _ = budget.summarize_into(&mut sort_scratch);
    budget.reset();
    report.write_json_into(&mut json_buf);

    let (_, stats_diff) = measure_allocs(|| {
        for i in 0..10_000usize {
            let prog = &corpus[i % corpus.len()];
            black_box(DifferentialSuite::evaluate_reference(prog));
            let id = (i as u64) + 1;
            tracker.spawn_worker(id, alloc).unwrap();
            tracker.cancel_and_revoke(id, 15, alloc).unwrap();
            let _ = budget.record_frame_us(11_000 + ((i as u64) & 31) * 500);
            if i % 20 == 19 {
                black_box(budget.summarize_into(&mut sort_scratch));
                budget.reset();
                report.encode_into(&mut enc_buf);
                report.write_json_into(&mut json_buf);
            }
        }
    });
    assert_eq!(
        stats_diff,
        AllocStats::default(),
        "compiler_differential allocated: {stats_diff:?}"
    );

    // 2. llm_runtime_policy (10,000 ops: pacer, KV sliding-window + prefix plan, speculative verify, JSON writers)
    let mut pacer = LlmCoexistencePacer::default();
    let mut kv = KvPrefixLedger::with_capacity(64, 128).unwrap();
    let mut spec = SpeculativeDraftController::new(3);
    let kv_key = KvPrefixKey {
        model_sha256: [7u8; 32],
        system_prompt_sha256: [8u8; 32],
        tools_rev: 1,
        thinking_enabled: false,
        sampling_mode: SamplingMode::Greedy,
    };
    let prompt: [u32; 32] = core::array::from_fn(|k| k as u32 + 1);
    let _ = kv.plan_and_commit(kv_key, &prompt).unwrap();
    let mut json_kv = String::with_capacity(512);
    let mut json_selftest = String::with_capacity(512);
    let llm_selftest = LlmPolicySelftestReport::default();
    llm_selftest.write_json_into(&mut json_selftest);
    let spec_tokens = [1u32, 2, 3, 4];

    // Warmup once
    let b = pacer.evaluate(CoexistenceInput {
        gpu_temp_c: 74,
        cpu_temp_c: 68,
        gpu_power_mw: 80_000,
        active_venus_clients: 1,
        vr_streaming_active: false,
        vram_total_mib: 8192,
        vram_model_base_mib: 4096,
    });
    b.write_json_into(&mut json_buf);
    let plan = kv.plan_and_commit(kv_key, &prompt).unwrap();
    plan.write_json_into(&mut json_kv);

    let (_, stats_llm) = measure_allocs(|| {
        for i in 0..10_000u32 {
            let b = pacer.evaluate(CoexistenceInput {
                gpu_temp_c: 72 + ((i & 15) as u8),
                cpu_temp_c: 66,
                gpu_power_mw: 80_000,
                active_venus_clients: (i & 3) as u16,
                vr_streaming_active: (i & 7) == 0,
                vram_total_mib: 8192,
                vram_model_base_mib: 4096,
            });
            b.write_json_into(&mut json_buf);
            let _ = kv.append_generated_tokens(&[1000 + i]).unwrap();
            if i % 16 == 15 {
                let p = kv.plan_and_commit(kv_key, &prompt).unwrap();
                p.write_json_into(&mut json_kv);
            }
            let r = spec
                .verify_lossless_speculative_round(&spec_tokens, &spec_tokens, 3, 3, 8, 64)
                .unwrap();
            black_box(r);
            llm_selftest.write_json_into(&mut json_selftest);
        }
    });
    assert_eq!(
        stats_llm,
        AllocStats::default(),
        "llm_runtime_policy allocated: {stats_llm:?}"
    );

    // 3. boot_driver_guard (10,000 ops: registry lookup, classify, guard evaluate across FIFO wrap, audit_receipts_into, encode_ledger_into)
    let mut reg = BootCriticalRegistry::new();
    let boot_bdf = PciBdf::new(0, 4, 0).unwrap();
    reg.register_boot_storage(boot_bdf);
    let usb_dev = PciDeviceDescriptor {
        bdf: PciBdf::new(3, 1, 0).unwrap(),
        vendor_id: 0x10C4,
        device_id: 0xEA60,
        class_code: 0x07,
        subclass: 0x00,
        prog_if: 0x00,
        dma_capable: false,
        platform_role: PlatformDeviceRole::HotPluggableUsbPeripheral,
    };
    let owner_secret = [0x42u8; 32];
    let verifier_secret = [0x24u8; 32];
    let fp = derive_owner_key_fingerprint(&owner_secret);
    let mut policy = cranos_runtime::boot_driver_guard::AutonomousDevPolicy::default_for_owner(fp);
    policy.policy_version = 2;
    policy.peripheral_mode =
        cranos_runtime::boot_driver_guard::TierPolicyMode::AutoInstallWithReceipt;
    let mut pol_bytes = [0u8; POLICY_LEDGER_BYTES];
    policy.encode_ledger_into(&mut pol_bytes).unwrap();
    let mut guard =
        DriverAdmissionGuard::from_ledger(&pol_bytes, owner_secret, verifier_secret, reg).unwrap();
    let art = [0x11u8; 32];
    let src = [0x22u8; 32];
    let pipe = KernelPipelineState {
        active_generation: KernelBootGeneration::Stable,
        candidate_armed: false,
        stable_intact: true,
        recovery_intact: true,
        hardware_watchdog_present: true,
        hardware_watchdog_armed: true,
        iommu_available: true,
        iommu_active_for_target: true,
    };
    let mut req = AdmissionRequest {
        operation: AdmissionOperation::DriverInstall,
        device: usb_dev,
        artifact_sha256: art,
        source_sha256: src,
        abi_version: BOOT_DRIVER_GUARD_ABI_VERSION,
        target_device_id: usb_dev.canonical_device_id(),
        now_secs: 1_750_000_000,
        pipeline: pipe,
        test_receipt: None,
        owner_auth: None,
    };
    let mut template_payload = TestReceiptPayload {
        receipt_nonce: 1,
        issued_at_secs: 1_750_000_000,
        artifact_sha256: art,
        source_sha256: src,
        abi_version: BOOT_DRIVER_GUARD_ABI_VERSION,
        target_device_id: usb_dev.canonical_device_id(),
        adversarial_probes_passed: DEFAULT_MIN_ADVERSARIAL_PROBES,
        fault_recovery_cycles_passed: 0,
        unauthorized_accesses: 0,
        leaked_resources: 0,
        iommu_verified: false,
    };
    let mut receipts_out = Vec::with_capacity(256);
    guard.audit_receipts_into(&mut receipts_out);
    let bg_report = BootGuardSelftestReport {
        passed: true,
        classifications_verified: 5,
        adversarial_probes_tested: 1008,
        adversarial_probes_denied: 1008,
        unauthorized_admissions: 0,
        policy_corruptions: 0,
        ledger_roundtrip_verified: true,
        audit_chain_verified: true,
        audit_receipts_recorded: 256,
    };
    bg_report.write_json_into(&mut json_buf);

    let (_, stats_guard) = measure_allocs(|| {
        for nonce in 1u64..=10_000 {
            template_payload.receipt_nonce = nonce;
            req.test_receipt = Some(VerifiedTestReceipt::mint(
                &verifier_secret,
                template_payload,
            ));
            black_box(guard.evaluate(&req).unwrap());
            black_box(guard.classify(&usb_dev));
            policy.encode_ledger_into(&mut pol_bytes).unwrap();
            if nonce % 100 == 0 {
                guard.audit_receipts_into(&mut receipts_out);
                bg_report.write_json_into(&mut json_buf);
            }
        }
    });
    assert_eq!(
        stats_guard,
        AllocStats::default(),
        "boot_driver_guard allocated: {stats_guard:?}"
    );

    // 4. boot_profile (10,000 ops: RawBootTrace::write_json_into, ColdBootTrace::write_json_into, resolve_boot_config, mark_recovery_str)
    let raw = sample_raw_trace(true, false);
    let cold = ColdBootTrace::from_raw(&raw);
    let mut trace_buf = String::with_capacity(2048);
    raw.write_json_into(&mut trace_buf);
    cold.write_json_into(&mut trace_buf);
    let cfg = b"model=vol0:/cranos/a.gguf\nbackend=gpu\nfallback=fail\nthinking=off\ntools=on\nopen_chat=off\n";
    let mut milestones = BootMilestones::new();
    milestones.mark_recovery_str("initial buffer capacity", true);

    let (_, stats_boot) = measure_allocs(|| {
        for i in 0..10_000u64 {
            if i % 2 == 0 {
                raw.write_json_into(&mut trace_buf);
            } else {
                cold.write_json_into(&mut trace_buf);
            }
            let plan = resolve_boot_config(
                false,
                Some(cfg),
                ["vol0:/cranos/a.gguf", "vol0:/cranos/b.gguf"].into_iter(),
            )
            .unwrap();
            black_box(plan);
            milestones.mark_recovery_str("steady reason", (i & 1) == 0);
        }
    });
    assert_eq!(
        stats_boot,
        AllocStats::default(),
        "boot_profile allocated: {stats_boot:?}"
    );

    // 5. lock (10,000 ops: Screen::write_view_into, Key::id, encode_into, encode_attempts_into, Secret::derive via Typed)
    let (mut screen, mut disk) = lock_screen_with_attempts(FREE_ATTEMPTS + 1);
    let mut view_out = View {
        message: String::with_capacity(256),
        ..Default::default()
    };
    screen.write_view_into(1_000, &mut view_out);
    struct DeriveHook {
        salt: [u8; 16],
    }
    impl Disk for DeriveHook {
        fn write_attempts(&mut self, _count: u32) -> Result<(), String> {
            Ok(())
        }
        fn write_key(&mut self, _key: Option<&Key>) -> Result<(), String> {
            Ok(())
        }
        fn typed(&mut self, typed: &cranos_runtime::lock::Typed, _key: &Key) {
            black_box(typed.derive(&self.salt, 2));
        }
    }
    let key = Key::new([5u8; 16], 10, [6u8; 32]);
    let mut key_file = [0u8; KEY_FILE_LEN];
    let mut att_file = [0u8; ATTEMPTS_FILE_LEN];
    let mut derive_disk = DeriveHook { salt: [5u8; 16] };
    // Pre-allocate screen typed buffer via one char press + backspace outside measurement.
    screen.press(Press::Char('a'), 0, &mut disk);
    screen.press(Press::Backspace, 0, &mut disk);

    let (_, stats_lock) = measure_allocs(|| {
        for i in 0..10_000u64 {
            screen.write_view_into(1_000 + (i % 60) * 1_000_000_000, &mut view_out);
            black_box(key.id());
            black_box(encode_into(Some(&key), &mut key_file));
            encode_attempts_into((i & 0xFFFF) as u32, &mut att_file);
            if i % 250 == 0 {
                screen.press(Press::Char('x'), 0, &mut derive_disk);
                screen.press(Press::Enter, 900_000_000_000, &mut derive_disk);
                screen.press(Press::Backspace, 0, &mut derive_disk);
            }
        }
    });
    assert_eq!(
        stats_lock,
        AllocStats::default(),
        "lock allocated: {stats_lock:?}"
    );

    // 6. work_state (10,000 ops: DocumentWork inline save, ContainerWork launch/exit recycling, LogoutHold recycling, plan_ram_eviction_into, JSON)
    let mut doc = DocumentWork::new_clean(1);
    let mut container = ContainerWork::new();
    let mut holds = LogoutHold::new();
    let mut drop_out = Vec::with_capacity(8);
    let entries = [
        (WorkState::Saved, 60),
        (WorkState::Unsaved, 40),
        (WorkState::Saved, 30),
    ];

    // Warm up container, holds, and json_buf once cleanly.
    container.register_launch_str("editor-app", 1, ParticipantInit::ExplicitUnsaved);
    container.for_each_unsaved_app_id(|id| {
        black_box(id);
    });
    container.exit_participant(1, true);
    let hc = holds.acquire_str(1, Some("Uploading capture"));
    holds.for_each_transient_reason(|r| {
        black_box(r);
    });
    holds.release(hc);
    write_status_json_into(
        &WorkStatusSnapshot {
            editor_state: WorkState::Saved,
            editor_revision: 1,
            durable_revision: Some(1),
            volatile_revision: None,
            volatile_ram: false,
            captures_state: WorkState::Saved,
            native_state: WorkState::Saved,
        },
        &mut json_buf,
    );

    let (_, stats_work) = measure_allocs(|| {
        for i in 1u64..=10_000 {
            doc.edit();
            let tok = doc.begin_save();
            assert!(doc.finish_save(tok, SaveOutcome::Durable));

            assert!(container.register_launch_str(
                "editor-app",
                i,
                ParticipantInit::ExplicitUnsaved
            ));
            container.for_each_unsaved_app_id(|id| {
                black_box(id);
            });
            assert!(container.exit_participant(i, true));

            let cookie = holds.acquire_str(i, Some("Uploading"));
            holds.for_each_transient_reason(|r| {
                black_box(r);
            });
            assert!(holds.release(cookie));

            black_box(plan_ram_eviction_into(&entries, 70, 100, &mut drop_out));
            write_status_json_into(
                &WorkStatusSnapshot {
                    editor_state: doc.state(),
                    editor_revision: doc.revision(),
                    durable_revision: doc.durable_revision(),
                    volatile_revision: doc.volatile_revision(),
                    volatile_ram: false,
                    captures_state: WorkState::Saved,
                    native_state: doc.state(),
                },
                &mut json_buf,
            );
        }
    });
    assert_eq!(
        stats_work,
        AllocStats::default(),
        "work_state allocated: {stats_work:?}"
    );
}

#[test]
fn adversarial_600_malformed_probes_zero_panics() {
    let mut probed = 0usize;

    // 1. compiler_differential CRNDIF01 malformed probes (200 probes)
    let valid_diff = run_selftest().encode();
    for i in 0..200usize {
        probed += 1;
        match i % 4 {
            0 => assert!(
                DifferentialAcceptanceReport::decode(&valid_diff[..i % ACCEPTANCE_REPORT_BYTES])
                    .is_err()
            ),
            1 => {
                let mut mutated = valid_diff;
                mutated[i % ACCEPTANCE_REPORT_BYTES] ^= 0xA5;
                assert!(DifferentialAcceptanceReport::decode(&mutated).is_err());
            }
            2 => {
                let oversized = vec![0xFFu8; ACCEPTANCE_REPORT_BYTES + (i % 32) + 1];
                assert!(DifferentialAcceptanceReport::decode(&oversized).is_err());
            }
            _ => {
                let mut bad_flag = valid_diff;
                bad_flag[10] = 2 + ((i as u8) & 15);
                assert!(DifferentialAcceptanceReport::decode(&bad_flag).is_err());
            }
        }
    }

    // 2. llm_runtime_policy invalid configs and divergence probes (100 probes)
    let mut kv = KvPrefixLedger::new(16).unwrap();
    let mut spec = SpeculativeDraftController::new(2);
    for i in 0..100usize {
        probed += 1;
        match i % 4 {
            0 => {
                assert!(KvPrefixLedger::new(if i == 0 { 0 } else { 300_000 + i }).is_err());
            }
            1 => {
                let zero_key = KvPrefixKey {
                    model_sha256: [0u8; 32],
                    system_prompt_sha256: [1u8; 32],
                    tools_rev: i as u64,
                    thinking_enabled: false,
                    sampling_mode: SamplingMode::Greedy,
                };
                assert!(kv.plan_and_commit(zero_key, &[1, 2, 3]).is_err());
            }
            2 => assert!(kv.append_generated_tokens(&[i as u32]).is_err()),
            _ => {
                let workers = if i % 8 == 3 { 0 } else { 64 };
                assert!(
                    spec.verify_lossless_speculative_round(&[1, 2], &[1, 2], 1, 1, workers, 16)
                        .is_err()
                );
            }
        }
    }

    // 3. boot_driver_guard CRNPOL01 & BDF probes (120 probes)
    let fp = derive_owner_key_fingerprint(&[0x55u8; 32]);
    let valid_pol = cranos_runtime::boot_driver_guard::AutonomousDevPolicy::default_for_owner(fp)
        .encode_ledger()
        .unwrap();
    for i in 0..120usize {
        probed += 1;
        match i % 4 {
            0 => assert!(PciBdf::new(i as u8, 32 + (i as u8 & 7), 8).is_none()),
            1 => assert!(
                cranos_runtime::boot_driver_guard::AutonomousDevPolicy::decode_ledger(
                    &valid_pol[..i % POLICY_LEDGER_BYTES]
                )
                .is_err()
            ),
            2 => {
                let mut mutated = valid_pol;
                mutated[i % POLICY_LEDGER_BYTES] ^= 0x3C;
                assert!(
                    cranos_runtime::boot_driver_guard::AutonomousDevPolicy::decode_ledger(&mutated)
                        .is_err()
                );
            }
            _ => assert!(
                DriverAdmissionGuard::from_ledger(
                    &valid_pol,
                    [0x11u8; 32],
                    [0x22u8; 32],
                    BootCriticalRegistry::new()
                )
                .is_err()
            ),
        }
    }

    // 4. boot_profile malformed MODEL.CFG & edge RawBootTrace probes (100 probes)
    for i in 0..100usize {
        probed += 1;
        match i % 5 {
            0 => assert!(parse_model_cfg_ref(&vec![b'x'; 1025 + i]).is_err()),
            1 => assert!(parse_model_cfg(&[0xFF, 0xFE, i as u8]).is_err()),
            2 => assert!(
                resolve_boot_config(false, Some(b"model=x\nunknown=1\n"), ["x"].into_iter())
                    .is_err()
            ),
            3 => {
                let mut raw = sample_raw_trace(false, true);
                raw.tsc_hz = 0;
                raw.base_tsc = u64::MAX - (i as u64);
                raw.kernel_entry_tsc = 0;
                let mut out = String::new();
                raw.write_json_into(&mut out);
                assert!(out.starts_with('{'));
            }
            _ => {
                let mut q = LoadPromptQueue::new();
                assert!(q.enqueue("   \n\t").is_err());
                assert!(!q.cancel());
            }
        }
    }

    // 5. lock & work_state malformed wire, overlong input, and arithmetic edge probes (100 probes)
    let valid_key = encode(Some(&Key::new([3u8; 16], 10, [4u8; 32])));
    for i in 0..100usize {
        probed += 1;
        match i % 4 {
            0 => assert_eq!(
                protection(
                    File::Content(&valid_key[..i % valid_key.len()]),
                    File::Missing
                ),
                Protection::Damaged
            ),
            1 => {
                let mut mut_key = valid_key.clone();
                let idx = i % mut_key.len();
                mut_key[idx] ^= 0x80;
                assert_eq!(
                    protection(File::Content(&mut_key), File::Missing),
                    Protection::Damaged
                );
            }
            2 => {
                let entries = [
                    (WorkState::Unsaved, usize::MAX - i),
                    (WorkState::Saved, 128),
                ];
                let mut drops = Vec::new();
                let _ = plan_ram_eviction_into(&entries, 1024 + i, 2048, &mut drops);
            }
            _ => {
                let mut cw = ContainerWork::new();
                assert!(cw.register_launch_str("a", 1, ParticipantInit::ExplicitClean));
                assert!(!cw.register_launch_str("b", 1, ParticipantInit::ExplicitClean));
                assert!(!cw.exit_participant(999 + i as u64, false));
            }
        }
    }

    assert!(probed >= 600);
}

#[test]
fn bench_abab_hotpaths_release() {
    fn median_ns_per_op(mut op: impl FnMut(), iters: usize) -> f64 {
        let start = Instant::now();
        op();
        (start.elapsed().as_nanos() as f64) / (iters as f64)
    }

    // Measure paired A1, B1, A2, B2 across all 6 optimized subsystems.
    let corpus = DifferentialSuite::generate_corpus(MIN_DIFFERENTIAL_PROGRAMS);
    let raw_trace = sample_raw_trace(true, false);
    let (screen, _) = lock_screen_with_attempts(FREE_ATTEMPTS + 2);
    let entries = [
        (WorkState::Saved, 64 * 1024),
        (WorkState::Unsaved, 32 * 1024),
        (WorkState::Saved, 128 * 1024),
        (WorkState::Saved, 256 * 1024),
    ];
    let mut kv_fast = KvPrefixLedger::with_capacity(256, 512).unwrap();
    let kv_key = KvPrefixKey {
        model_sha256: [7u8; 32],
        system_prompt_sha256: [8u8; 32],
        tools_rev: 1,
        thinking_enabled: false,
        sampling_mode: SamplingMode::Greedy,
    };
    let seed_prompt: Vec<u32> = (0..256).collect();
    let _ = kv_fast.plan_and_commit(kv_key, &seed_prompt);
    let mut kv_naive: Vec<u32> = seed_prompt.clone();

    let mut nonces_ring = VecDeque::with_capacity(MAX_SEEN_NONCES);
    for n in 1u64..=MAX_SEEN_NONCES as u64 {
        nonces_ring.push_back(n);
    }
    black_box(&nonces_ring);
    let owner_secret = [0x42u8; 32];
    let verifier_secret = [0x24u8; 32];
    let fp = derive_owner_key_fingerprint(&owner_secret);
    let mut policy = cranos_runtime::boot_driver_guard::AutonomousDevPolicy::default_for_owner(fp);
    policy.peripheral_mode =
        cranos_runtime::boot_driver_guard::TierPolicyMode::AutoInstallWithReceipt;
    let pol_bytes = policy.encode_ledger().unwrap();
    let mut guard = DriverAdmissionGuard::from_ledger(
        &pol_bytes,
        owner_secret,
        verifier_secret,
        BootCriticalRegistry::new(),
    )
    .unwrap();
    let usb_dev = PciDeviceDescriptor {
        bdf: PciBdf::new(3, 1, 0).unwrap(),
        vendor_id: 0x10C4,
        device_id: 0xEA60,
        class_code: 0x07,
        subclass: 0x00,
        prog_if: 0x00,
        dma_capable: false,
        platform_role: PlatformDeviceRole::HotPluggableUsbPeripheral,
    };
    let art = [0x11u8; 32];
    let src = [0x22u8; 32];
    let mut req = AdmissionRequest {
        operation: AdmissionOperation::DriverInstall,
        device: usb_dev,
        artifact_sha256: art,
        source_sha256: src,
        abi_version: BOOT_DRIVER_GUARD_ABI_VERSION,
        target_device_id: usb_dev.canonical_device_id(),
        now_secs: 1_750_000_000,
        pipeline: KernelPipelineState {
            active_generation: KernelBootGeneration::Stable,
            candidate_armed: false,
            stable_intact: true,
            recovery_intact: true,
            hardware_watchdog_present: true,
            hardware_watchdog_armed: true,
            iommu_available: true,
            iommu_active_for_target: true,
        },
        test_receipt: None,
        owner_auth: None,
    };
    let base_receipt_payload = TestReceiptPayload {
        receipt_nonce: 1,
        issued_at_secs: 1_750_000_000,
        artifact_sha256: art,
        source_sha256: src,
        abi_version: BOOT_DRIVER_GUARD_ABI_VERSION,
        target_device_id: usb_dev.canonical_device_id(),
        adversarial_probes_passed: DEFAULT_MIN_ADVERSARIAL_PROBES,
        fault_recovery_cycles_passed: 0,
        unauthorized_accesses: 0,
        leaked_resources: 0,
        iommu_verified: false,
    };
    for nonce in 1u64..=256 {
        req.test_receipt = Some(VerifiedTestReceipt::mint(
            &verifier_secret,
            TestReceiptPayload {
                receipt_nonce: nonce,
                ..base_receipt_payload
            },
        ));
        let _ = guard.evaluate(&req);
    }
    let mut receipts_buf = Vec::with_capacity(256);

    let mut diff_b_times = [0.0f64; 2];
    let mut diff_a_times = [0.0f64; 2];
    let mut llm_b_times = [0.0f64; 2];
    let mut llm_a_times = [0.0f64; 2];
    let mut guard_b_times = [0.0f64; 2];
    let mut guard_a_times = [0.0f64; 2];
    let mut trace_b_times = [0.0f64; 2];
    let mut trace_a_times = [0.0f64; 2];
    let mut lock_b_times = [0.0f64; 2];
    let mut lock_a_times = [0.0f64; 2];
    let mut work_b_times = [0.0f64; 2];
    let mut work_a_times = [0.0f64; 2];

    let mut trace_buf = String::with_capacity(2048);
    let mut view_buf = View {
        message: String::with_capacity(256),
        ..Default::default()
    };
    let mut drop_buf = Vec::with_capacity(16);

    for pair in 0..2usize {
        // 1. compiler_differential: stack vs naive BTreeMap/Vec + String
        diff_a_times[pair] = median_ns_per_op(
            || {
                for p in corpus.iter().take(400) {
                    if p.category == ProgramCategory::AllocVecBTree {
                        black_box(evaluate_alloc_btree_oracle(p.seed));
                    } else if p.category == ProgramCategory::Utf8StringOps {
                        black_box(evaluate_utf8_oracle(p.seed));
                    }
                }
            },
            80,
        );
        diff_b_times[pair] = median_ns_per_op(
            || {
                for p in corpus.iter().take(400) {
                    if p.category == ProgramCategory::AllocVecBTree
                        || p.category == ProgramCategory::Utf8StringOps
                    {
                        black_box(DifferentialSuite::evaluate_reference(p));
                    }
                }
            },
            80,
        );

        // 2. llm_runtime_policy: O(1) amortized head sliding KV window vs Vec::drain(0..1)
        llm_a_times[pair] = median_ns_per_op(
            || {
                for k in 0..2000u32 {
                    kv_naive.push(k);
                    if kv_naive.len() > 256 {
                        kv_naive.drain(0..1);
                    }
                    black_box(kv_naive.len());
                }
            },
            2000,
        );
        llm_b_times[pair] = median_ns_per_op(
            || {
                for k in 0..2000u32 {
                    let _ = kv_fast.append_generated_tokens(&[k]);
                    black_box(kv_fast.cached_tokens().len());
                }
            },
            2000,
        );

        // 3. boot_driver_guard: audit_receipts (allocating 256-entry Vec) vs audit_receipts_into (0 alloc)
        guard_a_times[pair] = median_ns_per_op(
            || {
                for _ in 0..1000 {
                    black_box(guard.audit_receipts());
                }
            },
            1000,
        );
        guard_b_times[pair] = median_ns_per_op(
            || {
                for _ in 0..1000 {
                    guard.audit_receipts_into(&mut receipts_buf);
                    black_box(&receipts_buf);
                }
            },
            1000,
        );

        // 4. boot_profile: RawBootTrace::write_json_into vs ColdBootTrace::from_raw(&raw).to_json()
        trace_a_times[pair] = median_ns_per_op(
            || {
                for _ in 0..1000 {
                    black_box(ColdBootTrace::from_raw(&raw_trace).to_json());
                }
            },
            1000,
        );
        trace_b_times[pair] = median_ns_per_op(
            || {
                for _ in 0..1000 {
                    raw_trace.write_json_into(&mut trace_buf);
                    black_box(&trace_buf);
                }
            },
            1000,
        );

        // 5. lock: Screen::write_view_into vs Screen::view (during active lockout wait formatting)
        lock_a_times[pair] = median_ns_per_op(
            || {
                for i in 0..5000u64 {
                    black_box(screen.view(1_000 + (i & 63) * 1_000_000_000));
                }
            },
            5000,
        );
        lock_b_times[pair] = median_ns_per_op(
            || {
                for i in 0..5000u64 {
                    screen.write_view_into(1_000 + (i & 63) * 1_000_000_000, &mut view_buf);
                    black_box(&view_buf);
                }
            },
            5000,
        );

        // 6. work_state: plan_ram_eviction_into vs plan_ram_eviction
        work_a_times[pair] = median_ns_per_op(
            || {
                for _ in 0..10_000 {
                    black_box(plan_ram_eviction(&entries, 300 * 1024, 256 * 1024));
                }
            },
            10_000,
        );
        work_b_times[pair] = median_ns_per_op(
            || {
                for _ in 0..10_000 {
                    black_box(plan_ram_eviction_into(
                        &entries,
                        300 * 1024,
                        256 * 1024,
                        &mut drop_buf,
                    ));
                }
            },
            10_000,
        );
    }

    let avg = |arr: [f64; 2]| (arr[0] + arr[1]) * 0.5;
    let diff_speedup = avg(diff_a_times) / avg(diff_b_times).max(0.1);
    let llm_speedup = avg(llm_a_times) / avg(llm_b_times).max(0.1);
    let guard_speedup = avg(guard_a_times) / avg(guard_b_times).max(0.1);
    let trace_speedup = avg(trace_a_times) / avg(trace_b_times).max(0.1);
    let lock_speedup = avg(lock_a_times) / avg(lock_b_times).max(0.1);
    let work_speedup = avg(work_a_times) / avg(work_b_times).max(0.1);

    let mut summary = String::new();
    let _ = write!(
        summary,
        "ABAB: diff={:.1}ns->{:.1}ns ({:.2}x) llm_kv={:.1}ns->{:.1}ns ({:.2}x) guard_audit={:.1}ns->{:.1}ns ({:.2}x) trace={:.1}ns->{:.1}ns ({:.2}x) lock={:.1}ns->{:.1}ns ({:.2}x) work={:.1}ns->{:.1}ns ({:.2}x)",
        avg(diff_a_times),
        avg(diff_b_times),
        diff_speedup,
        avg(llm_a_times),
        avg(llm_b_times),
        llm_speedup,
        avg(guard_a_times),
        avg(guard_b_times),
        guard_speedup,
        avg(trace_a_times),
        avg(trace_b_times),
        trace_speedup,
        avg(lock_a_times),
        avg(lock_b_times),
        lock_speedup,
        avg(work_a_times),
        avg(work_b_times),
        work_speedup,
    );
    black_box(&summary);
    eprintln!("{summary}");
}
