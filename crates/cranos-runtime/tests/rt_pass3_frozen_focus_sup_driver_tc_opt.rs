use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::builder::NativeLayout;
use cranos_runtime::driver_sdk::{
    DRIVER_ABI_VERSION, DeviceMatch, DriverCapability, DriverLaunchMode, DriverManifest,
    DriverRegistry, DriverStoreIo, MAX_DRIVER_RECEIPTS, hex_decode_into, hex_encode_into,
    persist_registry_to_with_scratch,
};
use cranos_runtime::driver_service::{
    SVC_MAX_COMPLETED_REPLIES, SVC_MAX_PAYLOAD_LEN, ServiceChannel, ServiceIpcHeader,
    ServiceRestartPolicy, decode_hex_bytes, decode_hex_bytes_into, encode_hex_bytes,
    encode_hex_bytes_into,
};
use cranos_runtime::focus_contract::{
    AppCapabilities, FocusSnapshot, HostWindowId, MenuClickToken, MenuOwnerId, ModalScope, RunId,
    ShellFocusState, V2WindowEntry, WindowKind, build_v2_dock_tasks, build_v2_dock_tasks_into,
    resolve_blocking_modal, window_group, window_group_into,
};
use cranos_runtime::package_update_policy::{
    BeginTxRequest, BeginTxRequestRef, LayerDigest, PackageError, PackageLedgerError,
    PackageLedgerSnapshot, PackageSource, PackageTxManager, RollbackReason, SemVer, decode_ledger,
    decode_ledger_into, encode_ledger, run_selftest as run_package_update_selftest,
};
use cranos_runtime::service_supervisor::{
    DependencyEdge, RestartPolicy, ServiceDag, ServiceId, ServicePolicyOverride, ServiceSpec,
    ServiceSupervisor, ServiceTier, SupervisorAction, SupervisorError, SupervisorPolicyOverlay,
    WatchdogConfig, canonical_cranos_services, run_selftest as run_supervisor_selftest,
};
use cranos_runtime::source_store::frozen::{
    FrozenScratch, Invocation, InvocationScratch, LoadedFrozen, TargetSpec, Volume,
    decode_macro_reply,
};
use cranos_runtime::toolchain::{CHUNK, Id, PAGE, Source};
use cranos_runtime::toolchain_bootstrap::{
    BootstrapChain, BootstrapError, BootstrapStage, DifferentialCase, DifferentialCorpus,
    EquivalenceVerdict, MAX_RECEIPTS as MAX_TC_RECEIPTS, StageProvenance, ToolchainBootstrapStore,
    ToolchainRecord, verify_bootstrap_equivalence, verify_bootstrap_equivalence_into,
};
use cranos_runtime::warm_handoff::PhysRange;
use cranos_runtime::warm_handoff_quiesce::{
    ApParkState, BareMetalHandoffRegions, BareMetalQuiesceSpec, GuestWorkloadState, PciDeviceKind,
    PciDeviceQuiesceRecord, PersistentFlushReceipt, QuiesceBackend, QuiesceCompletionReport,
    QuiesceError, QuiescePhase, RollbackReport, WarmHandoffLedger, WarmHandoffQuiescePlan,
    execute_quiesce_sequence, run_selftest as run_quiesce_selftest,
};
use cranos_runtime::worker::Workspace;
use cranos_runtime::{checkpoint, drive};
use sha2::{Digest, Sha256};

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        let _ = TRACK_ALLOCS.try_with(|t| {
            if t.get() {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
                ALLOC_BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        let _ = TRACK_ALLOCS.try_with(|t| {
            if t.get() {
                REALLOC_COUNT.with(|c| c.set(c.get() + 1));
                ALLOC_BYTES.with(|b| b.set(b.get() + new_size));
            }
        });
        out
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        let _ = TRACK_ALLOCS.try_with(|t| {
            if t.get() {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
                ALLOC_BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        ptr
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, (usize, usize, usize)) {
    ALLOC_COUNT.with(|c| c.set(0));
    REALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|t| t.set(true));
    let out = f();
    TRACK_ALLOCS.with(|t| t.set(false));
    let counts = (
        ALLOC_COUNT.with(|c| c.get()),
        REALLOC_COUNT.with(|c| c.get()),
        ALLOC_BYTES.with(|b| b.get()),
    );
    (out, counts)
}

fn run_fut<T>(future: impl core::future::Future<Output = T>) -> T {
    drive(future, || Ok(()))
}

struct MemDisk(Vec<u8>);

impl Source for MemDisk {
    fn size(&self) -> usize {
        self.0.len()
    }

    async fn read(&mut self, offset: usize, out: &mut [u8]) -> Result<(), &'static str> {
        if !offset.is_multiple_of(PAGE) || !out.len().is_multiple_of(PAGE) || out.len() > CHUNK {
            return Err("unaligned read");
        }
        checkpoint().await;
        let slice = self
            .0
            .get(offset..offset + out.len())
            .ok_or("read out of range")?;
        out.copy_from_slice(slice);
        Ok(())
    }
}

fn build_self_hosted_frozen_volume(unit_count: usize, large_input_count: usize) -> (MemDisk, Id) {
    assert!(unit_count >= 6);
    let worker_names: Vec<String> = (0..4).map(|k| format!("macros/m{k}.elf")).collect();
    let worker_blobs: Vec<Vec<u8>> = (0..4)
        .map(|k| {
            let mut b = vec![(k as u8).wrapping_add(1); 8192];
            b[..4].copy_from_slice(b"\x7fELF");
            b
        })
        .collect();

    let mut extra_files: Vec<(String, Vec<u8>)> = Vec::with_capacity(large_input_count);
    for i in 0..large_input_count {
        extra_files.push((
            format!("cranos/mod_{i:03}.rs"),
            format!("pub const M_{i}: u32 = {i};\n").into_bytes(),
        ));
    }

    let mut graph = String::new();
    let mut input_names = Vec::with_capacity(unit_count);
    let mut input_bodies: Vec<Vec<u8>> = Vec::with_capacity(unit_count);

    for i in 0..unit_count {
        input_names.push(format!("inputs/{i}"));
        match i {
            0 => {
                graph.push_str("core 2024 vendor/core/src/lib.rs\n");
                input_bodies.push(b"vendor/core/src/lib.rs\n".to_vec());
            }
            1 => {
                graph.push_str("compiler_builtins 2024 vendor/cb/src/lib.rs core=0\n");
                input_bodies.push(b"vendor/cb/src/lib.rs\n".to_vec());
            }
            2 => {
                graph.push_str(
                    "cranos_hosted 2024 cranos/hosted/src/lib.rs core=0 cb=1\n\
                     proc-macro:m0 macros/m0.elf\n",
                );
                input_bodies.push(b"cranos/hosted/src/lib.rs\n".to_vec());
            }
            3 => {
                graph.push_str(
                    "big_unit 2024 cranos/big.rs core=0 hosted=2\n\
                     proc-macro:priv:m1 macros/m1.elf\n",
                );
                let mut body = String::from("cranos/big.rs\n");
                for (path, _) in &extra_files {
                    body.push_str(path);
                    body.push('\n');
                }
                input_bodies.push(body.into_bytes());
            }
            n if n + 1 == unit_count => {
                graph.push_str(&format!(
                    "app 2024 cranos/main.rs core=0 cb=1 cranos_hosted=2 prev={}\n\
                     proc-macro:m3 macros/m3.elf\n",
                    n - 1
                ));
                input_bodies.push(b"cranos/main.rs\n".to_vec());
            }
            n => {
                graph.push_str(&format!(
                    "u{n} 2024 cranos/lib.rs core=0 prev={} +feat_{}\n",
                    n - 1,
                    n % 5
                ));
                if n == 4 {
                    graph.push_str("proc-macro:m2 macros/m2.elf\n");
                }
                input_bodies.push(b"cranos/lib.rs\n".to_vec());
            }
        }
    }

    let plan_text = format!(
        "v5 {} {}\ntarget:x86_64-cranos-none-elf\n{graph}",
        "aa".repeat(32),
        "bb".repeat(32)
    );

    let mut entries: Vec<(&str, &str, &[u8])> = vec![
        ("cranos/Cargo.lock", "644", b"version = 4"),
        ("cranos/big.rs", "644", b"pub const BIG: u32 = 1;"),
        ("cranos/hosted/src/lib.rs", "644", b"pub const H: u32 = 2;"),
        ("cranos/lib.rs", "644", b"pub const L: u32 = 3;"),
        ("cranos/main.rs", "644", b"fn main() {}"),
        ("plan", "644", plan_text.as_bytes()),
        ("vendor/cb/src/lib.rs", "644", b"pub const CB: u32 = 4;"),
        ("vendor/core/src/lib.rs", "644", b"pub const C: u32 = 5;"),
    ];
    for (p, b) in &extra_files {
        entries.push((p.as_str(), "644", b.as_slice()));
    }
    for i in 0..unit_count {
        entries.push((input_names[i].as_str(), "644", input_bodies[i].as_slice()));
    }
    for k in 0..4 {
        entries.push((worker_names[k].as_str(), "755", worker_blobs[k].as_slice()));
    }
    entries.sort_by_key(|&(name, _, _)| name);

    let mut payload = Vec::new();
    let mut index_text = String::new();
    let mut seen = std::collections::BTreeSet::new();
    for (name, mode, data) in entries {
        let id = Sha256::digest(data);
        index_text.push_str(&format!("{id:x} {mode} {} {name}\n", data.len()));
        if seen.insert(id) {
            payload.extend_from_slice(data);
            payload.resize(payload.len().next_multiple_of(PAGE), 0);
        }
    }
    let pin = Id::from(Sha256::digest(&index_text));
    let mut bytes = vec![0; PAGE + index_text.len().next_multiple_of(PAGE)];
    bytes.extend(payload);
    bytes[..8].copy_from_slice(b"CRANSRC1");
    bytes[8..12].copy_from_slice(&(index_text.len() as u32).to_le_bytes());
    bytes[12..44].copy_from_slice(&pin);
    bytes[PAGE..PAGE + index_text.len()].copy_from_slice(index_text.as_bytes());
    (MemDisk(bytes), pin)
}

fn make_driver_manifest(name: &str, rev: u32, tag: u8) -> DriverManifest {
    DriverManifest {
        name: String::from(name),
        abi_version: DRIVER_ABI_VERSION,
        revision: rev,
        rollback_revision: (rev > 1).then_some(rev - 1),
        source_sha256: Some([tag.wrapping_add(1); 32]),
        elf_sha256: [tag.wrapping_add(0x40); 32],
        device: DeviceMatch::Sim {
            device_id: u32::from(tag) + 1,
        },
        capabilities: vec![
            DriverCapability::SimDevice {
                device_id: u32::from(tag) + 1,
                max_regs: 16,
                allow_write: true,
            },
            DriverCapability::IrqNotify {
                device_id: u32::from(tag) + 1,
            },
        ],
        dma_budget_bytes: 0,
        launch_mode: DriverLaunchMode::Service,
    }
}

struct MemDriverStoreIo {
    banks: BTreeMap<String, Vec<u8>>,
}

impl MemDriverStoreIo {
    fn new() -> Self {
        Self {
            banks: BTreeMap::new(),
        }
    }
}

impl DriverStoreIo for MemDriverStoreIo {
    fn read_bank(&self, path: &str, max_bytes: usize) -> Result<Option<Vec<u8>>, String> {
        let Some(data) = self.banks.get(path) else {
            return Ok(None);
        };
        if data.len() > max_bytes {
            return Err(String::from("bank exceeds max_bytes"));
        }
        Ok(Some(data.clone()))
    }

    fn write_bank(&mut self, path: &str, data: &[u8]) -> Result<(), String> {
        self.banks.insert(String::from(path), data.to_vec());
        Ok(())
    }
}

struct ZeroAllocQuiesceBackend {
    fail_on_pci_idx: Option<usize>,
    fail_on_restore_bdf: Option<(u8, u8, u8)>,
    pci_halted_seen: usize,
    restored_bdfs: Vec<(u8, u8, u8)>,
    stored_ledger: Vec<u8>,
}

impl ZeroAllocQuiesceBackend {
    fn new() -> Self {
        Self {
            fail_on_pci_idx: None,
            fail_on_restore_bdf: None,
            pci_halted_seen: 0,
            restored_bdfs: Vec::with_capacity(8),
            stored_ledger: Vec::with_capacity(512),
        }
    }
}

impl QuiesceBackend for ZeroAllocQuiesceBackend {
    fn drain_guests(
        &mut self,
        guests: &[GuestWorkloadState],
    ) -> Result<Vec<GuestWorkloadState>, String> {
        let mut out = Vec::with_capacity(guests.len());
        self.drain_guests_into(guests, &mut out)?;
        Ok(out)
    }

    fn drain_guests_into(
        &mut self,
        guests: &[GuestWorkloadState],
        out: &mut Vec<GuestWorkloadState>,
    ) -> Result<(), String> {
        let shared = out.len().min(guests.len());
        for i in 0..shared {
            let src = &guests[i];
            let dst = &mut out[i];
            dst.guest_id = src.guest_id;
            dst.label.clear();
            dst.label.push_str(&src.label);
            dst.is_gpu_service = src.is_gpu_service;
            dst.dma_in_flight = false;
            dst.dirty_writes_pending = false;
            dst.paused = true;
        }
        if guests.len() > out.len() {
            out.reserve(guests.len() - out.len());
            for g in &guests[shared..] {
                let mut d = g.clone();
                d.dma_in_flight = false;
                d.dirty_writes_pending = false;
                d.paused = true;
                out.push(d);
            }
        } else {
            out.truncate(guests.len());
        }
        Ok(())
    }

    fn resume_guests(&mut self, _paused: &[GuestWorkloadState]) -> Result<(), String> {
        Ok(())
    }

    fn flush_persistent_state(&mut self) -> Result<PersistentFlushReceipt, String> {
        Ok(PersistentFlushReceipt {
            snapshot_clean: true,
            home_volume_clean: true,
            esp_metadata_clean: true,
            durable_epoch: 99,
        })
    }

    fn halt_pci_device(
        &mut self,
        mut dev: PciDeviceQuiesceRecord,
    ) -> Result<PciDeviceQuiesceRecord, String> {
        let cur = self.pci_halted_seen;
        self.pci_halted_seen += 1;
        if self.fail_on_pci_idx == Some(cur) {
            return Err(String::from("injected PCI halt failure"));
        }
        dev.ring_quiesced = true;
        dev.bus_master_enabled = false;
        Ok(dev)
    }

    fn restore_pci_device(
        &mut self,
        mut dev: PciDeviceQuiesceRecord,
    ) -> Result<PciDeviceQuiesceRecord, String> {
        if self.fail_on_restore_bdf == Some((dev.bus, dev.dev, dev.func)) {
            return Err(String::from("injected restore fault"));
        }
        dev.ring_quiesced = false;
        dev.bus_master_enabled = true;
        self.restored_bdfs.push((dev.bus, dev.dev, dev.func));
        Ok(dev)
    }

    fn teardown_iommu(&mut self) -> Result<(), String> {
        Ok(())
    }

    fn park_aps(
        &mut self,
        online_cpus: usize,
        _timeout_us: u64,
    ) -> Result<Vec<ApParkState>, String> {
        Ok(vec![ApParkState::Parked; online_cpus.saturating_sub(1)])
    }

    fn park_aps_into(
        &mut self,
        online_cpus: usize,
        _timeout_us: u64,
        out: &mut Vec<ApParkState>,
    ) -> Result<(), String> {
        out.clear();
        out.resize(online_cpus.saturating_sub(1), ApParkState::Parked);
        Ok(())
    }

    fn arm_watchdog(&mut self, watchdog_present: bool, _timeout_secs: u32) -> Result<bool, String> {
        Ok(watchdog_present)
    }

    fn persist_ledger(&mut self, encoded_ledger: &[u8]) -> Result<(), String> {
        self.stored_ledger.clear();
        self.stored_ledger.extend_from_slice(encoded_ledger);
        Ok(())
    }
}

struct LegacyQuiesceBackend {
    wrong_guest_count: bool,
    unparked_ap: bool,
}

impl QuiesceBackend for LegacyQuiesceBackend {
    fn drain_guests(
        &mut self,
        guests: &[GuestWorkloadState],
    ) -> Result<Vec<GuestWorkloadState>, String> {
        if self.wrong_guest_count {
            return Ok(Vec::new());
        }
        Ok(guests
            .iter()
            .map(|g| {
                let mut d = g.clone();
                d.dma_in_flight = false;
                d.dirty_writes_pending = false;
                d.paused = true;
                d
            })
            .collect())
    }

    fn resume_guests(&mut self, _paused: &[GuestWorkloadState]) -> Result<(), String> {
        Ok(())
    }

    fn flush_persistent_state(&mut self) -> Result<PersistentFlushReceipt, String> {
        Ok(PersistentFlushReceipt {
            snapshot_clean: true,
            home_volume_clean: true,
            esp_metadata_clean: true,
            durable_epoch: 12,
        })
    }

    fn halt_pci_device(
        &mut self,
        mut dev: PciDeviceQuiesceRecord,
    ) -> Result<PciDeviceQuiesceRecord, String> {
        dev.ring_quiesced = true;
        dev.bus_master_enabled = false;
        Ok(dev)
    }

    fn restore_pci_device(
        &mut self,
        mut dev: PciDeviceQuiesceRecord,
    ) -> Result<PciDeviceQuiesceRecord, String> {
        dev.ring_quiesced = false;
        dev.bus_master_enabled = true;
        Ok(dev)
    }

    fn teardown_iommu(&mut self) -> Result<(), String> {
        Ok(())
    }

    fn park_aps(
        &mut self,
        online_cpus: usize,
        _timeout_us: u64,
    ) -> Result<Vec<ApParkState>, String> {
        let mut v = vec![ApParkState::Parked; online_cpus.saturating_sub(1)];
        if self.unparked_ap
            && let Some(last) = v.last_mut()
        {
            *last = ApParkState::TimedOut;
        }
        Ok(v)
    }

    fn arm_watchdog(&mut self, watchdog_present: bool, _timeout_secs: u32) -> Result<bool, String> {
        Ok(watchdog_present)
    }

    fn persist_ledger(&mut self, _encoded_ledger: &[u8]) -> Result<(), String> {
        Ok(())
    }
}

fn make_quiesce_spec(online_cpus: usize) -> BareMetalQuiesceSpec {
    BareMetalQuiesceSpec {
        handoff_id: 7,
        source_kernel_sha256: [0x11; 32],
        target_kernel_sha256: [0x22; 32],
        target_slot: String::from("slot_b"),
        online_cpus,
        iommu_present: true,
        watchdog_present: true,
        watchdog_timeout_secs: 45,
        ap_park_timeout_us: 100_000,
        guests: vec![
            GuestWorkloadState {
                guest_id: 1,
                label: String::from("gpu-service"),
                is_gpu_service: true,
                dma_in_flight: true,
                dirty_writes_pending: true,
                paused: false,
            },
            GuestWorkloadState {
                guest_id: 2,
                label: String::from("linux-app"),
                is_gpu_service: false,
                dma_in_flight: true,
                dirty_writes_pending: false,
                paused: false,
            },
        ],
        devices: vec![
            PciDeviceQuiesceRecord::new_active(1, 0, 0, 0x1E0F, 0x0001, PciDeviceKind::Nvme),
            PciDeviceQuiesceRecord::new_active(2, 0, 0, 0x10DE, 0x1F02, PciDeviceKind::Gpu),
            PciDeviceQuiesceRecord::new_active(3, 0, 0, 0x1022, 0x149C, PciDeviceKind::Xhci),
            PciDeviceQuiesceRecord::new_active(4, 0, 0, 0x10EC, 0x8168, PciDeviceKind::Nic),
            PciDeviceQuiesceRecord::new_active(5, 0, 3, 0x1022, 0x1487, PciDeviceKind::Hda),
        ],
        regions: BareMetalHandoffRegions {
            trampoline: PhysRange::new(0x0010_0000, 4096),
            staged_elf: PhysRange::new(0x0800_0000, 8 * 1024 * 1024),
            boot_info: PhysRange::new(0x0020_0000, 4096),
            framebuffer: Some(PhysRange::new(0xD000_0000, 1920 * 1080 * 4)),
            acpi_nvs: vec![PhysRange::new(0xBFFF_0000, 64 * 1024)],
        },
    }
}

fn make_bootstrap_chain(tag: u8, diff_cases: usize) -> (StageProvenance, BootstrapChain) {
    let seed = StageProvenance {
        stage: BootstrapStage::StageA,
        compiler_sha256: [0xA1; 32],
        parent_compiler_sha256: None,
        linker_sha256: [0xB1; 32],
        sysroot_manifest_sha256: [0xC1; 32],
        source_closure_sha256: [tag; 32],
        target_triple: String::from("x86_64-unknown-cranos"),
        deterministic_flags: String::from("-Copt-level=2 -Cpanic=abort"),
        built_artifact_sha256: [0xD1; 32],
        built_kernel_sha256: Some([0xE1; 32]),
    };
    let stage_b = StageProvenance {
        stage: BootstrapStage::StageB,
        compiler_sha256: [tag.wrapping_add(1); 32],
        parent_compiler_sha256: Some(seed.compiler_sha256),
        linker_sha256: [0xB2; 32],
        sysroot_manifest_sha256: [0xC2; 32],
        source_closure_sha256: [tag; 32],
        target_triple: String::from("x86_64-unknown-cranos"),
        deterministic_flags: String::from("-Copt-level=2 -Cpanic=abort"),
        built_artifact_sha256: [tag.wrapping_add(2); 32],
        built_kernel_sha256: Some([tag.wrapping_add(3); 32]),
    };
    let stage_c = StageProvenance {
        stage: BootstrapStage::StageC,
        compiler_sha256: stage_b.compiler_sha256,
        parent_compiler_sha256: Some(stage_b.compiler_sha256),
        linker_sha256: stage_b.linker_sha256,
        sysroot_manifest_sha256: stage_b.sysroot_manifest_sha256,
        source_closure_sha256: stage_b.source_closure_sha256,
        target_triple: stage_b.target_triple.clone(),
        deterministic_flags: stage_b.deterministic_flags.clone(),
        built_artifact_sha256: stage_b.built_artifact_sha256,
        built_kernel_sha256: stage_b.built_kernel_sha256,
    };
    let ref_rustc = [0x99; 32];
    let mut cases = Vec::with_capacity(diff_cases);
    for i in 0..diff_cases {
        let mut out_hash = [0x44; 32];
        out_hash[0] = (i as u8).wrapping_add(1);
        out_hash[1] = tag;
        cases.push(DifferentialCase {
            name: format!("diff_case_{i:03}_verified"),
            reference_rustc_sha256: ref_rustc,
            reference_output_sha256: out_hash,
            candidate_output_sha256: out_hash,
            reference_exit_code: 0,
            candidate_exit_code: 0,
        });
    }
    let chain = BootstrapChain {
        stage_a: seed.clone(),
        stage_b,
        stage_c,
        differential: DifferentialCorpus {
            reference_rustc_sha256: ref_rustc,
            cases,
        },
    };
    (seed, chain)
}

fn make_multi_tier_specs(count: usize) -> Vec<ServiceSpec> {
    let mut specs: Vec<ServiceSpec> = Vec::with_capacity(count);
    let tiers = [
        ServiceTier::BootCritical,
        ServiceTier::CoreSystem,
        ServiceTier::InteractiveHost,
        ServiceTier::OnDemandHelper,
    ];
    for i in 0..count {
        let id = ServiceId(if i % 3 == 0 {
            (count - i + 10) as u16
        } else {
            (200 + i * 3) as u16
        });
        let mut deps = Vec::new();
        if i >= 4 {
            let parent_a = specs[i - 4].id;
            deps.push(DependencyEdge::hard(parent_a));
        }
        if i >= 7 && i % 2 == 1 {
            let parent_b = specs[i / 3].id;
            if deps.iter().all(|d| d.target != parent_b) {
                deps.push(DependencyEdge::soft(parent_b));
            }
        }
        specs.push(ServiceSpec {
            id,
            name: format!("svc-{i:02}"),
            tier: tiers[i % tiers.len()],
            enabled: true,
            dependencies: deps,
            watchdog: Some(WatchdogConfig {
                interval_ms: 500,
                max_missed_heartbeats: 3,
                startup_timeout_ms: 2_000,
            }),
            restart: RestartPolicy::default(),
        });
    }
    specs
}

#[test]
fn parity_all_8_modules_exact_outputs_and_invariants() {
    // 1. driver_service: hex encode/decode, error format parity across all 256 bytes, JSON prefix safety
    let mut enc_buf = String::from("STALE_PREFIX");
    let mut dec_buf = vec![0xAAu8; 7];
    for len in [0usize, 1, 15, 127, 128, 129, 255, 256, 257, 512] {
        let raw: Vec<u8> = (0..len)
            .map(|i| (i.wrapping_mul(37) ^ 0x5A) as u8)
            .collect();
        encode_hex_bytes_into(&raw, &mut enc_buf);
        let expected_hex = encode_hex_bytes(&raw);
        assert_eq!(enc_buf, expected_hex);
        assert_eq!(enc_buf.len(), len * 2);

        decode_hex_bytes_into(&enc_buf, len, &mut dec_buf).unwrap();
        assert_eq!(dec_buf, raw);
        let upper = enc_buf.to_ascii_uppercase();
        assert_eq!(decode_hex_bytes(&upper, len).unwrap(), raw);
    }
    for b in 0u8..=255 {
        if b.is_ascii_hexdigit() {
            continue;
        }
        if let Ok(s) = core::str::from_utf8(&[b, b'0']) {
            let err = decode_hex_bytes_into(s, 8, &mut dec_buf).unwrap_err();
            assert_eq!(err, format!("invalid hex byte {b:#04x}"));
        }
        if let Ok(s) = core::str::from_utf8(&[b'0', b]) {
            let err = decode_hex_bytes_into(s, 8, &mut dec_buf).unwrap_err();
            assert_eq!(err, format!("invalid hex byte {b:#04x}"));
        }
    }
    assert_eq!(
        decode_hex_bytes_into("aabbcc", 2, &mut dec_buf).unwrap_err(),
        "hex payload length 3 exceeds 2-byte limit"
    );

    let mut ch = ServiceChannel::new(42);
    let mut pol = ServiceRestartPolicy::new(3);
    pol.on_manual_start().unwrap();
    ch.enqueue_request_slice(7, b"ping").unwrap();
    assert!(ch.commit_in_flight(7));
    let mut js = String::from("{\"wrap\":");
    ch.append_status_json_into(&pol, &mut js);
    js.push('}');
    assert_eq!(
        js,
        "{\"wrap\":{\"instance_id\":42,\"state\":\"running\",\"pending\":0,\"in_flight\":7,\"completed\":0,\"requests_handled\":0,\"restarts\":0,\"faults\":0}}"
    );
    let mut dirty_js = String::from("DIRTY");
    ch.write_status_json_into(&pol, &mut dirty_js);
    assert_eq!(
        dirty_js,
        "{\"instance_id\":42,\"state\":\"running\",\"pending\":0,\"in_flight\":7,\"completed\":0,\"requests_handled\":0,\"restarts\":0,\"faults\":0}"
    );
    ch.enqueue_request_slice(8, b"q").unwrap();
    let mut ch_clone = ch.clone();
    let mut aborted = Vec::new();
    ch.abort_all_into("stopped", &mut aborted);
    let discarded = ch_clone.abort_all_discard("stopped");
    assert_eq!(aborted.len(), 2);
    assert_eq!(discarded, 2);
    assert_eq!(ch.peek_reply(7), ch_clone.peek_reply(7));
    assert_eq!(ch.peek_reply(8), ch_clone.peek_reply(8));
    for r in aborted {
        ch.recycle_reply(r);
    }

    // 2. source_store/frozen: self-hosted plan caching + stack/spill grant_unit_with_scratch
    let (mut disk, pin) = build_self_hosted_frozen_volume(32, 140);
    let vol = run_fut(Volume::open(&mut disk, pin)).unwrap().unwrap();
    let LoadedFrozen { plan, .. } = run_fut(vol.load(&mut disk, [0xaa; 32])).unwrap();
    assert_eq!(plan.target_spec(), TargetSpec::CompilerHost);
    assert!(plan.has_self_hosted_core());
    assert!(plan.has_self_hosted_runtime());
    assert_eq!(
        plan.self_hosted_core_archives(),
        Some((
            String::from("tmp/libcore-0.rlib"),
            String::from("tmp/libcompiler_builtins-1.rlib"),
        ))
    );
    let mut inv = Invocation {
        args: Vec::new(),
        env: Vec::new(),
        output: String::new(),
    };
    let mut inv_sc = InvocationScratch::new();
    for layout in [
        NativeLayout::Sandbox,
        NativeLayout::Standalone,
        NativeLayout::Kernel,
    ] {
        for (i, ref_inv) in plan.invocations(layout).enumerate() {
            plan.invocation_into_with_scratch(i, layout, &mut inv, &mut inv_sc);
            assert_eq!(inv.output, ref_inv.output);
            assert_eq!(inv.args, ref_inv.args);
            assert_eq!(inv.env, ref_inv.env);
        }
    }
    let mut fsc = FrozenScratch::new();
    // Small unit (<= 128 inputs -> stack fast path)
    let ws_small = run_fut(vol.grant_unit_with_scratch(
        &mut disk,
        &plan,
        2,
        Workspace::new(256, 4 << 20),
        &mut fsc,
    ))
    .unwrap();
    assert!(ws_small.get("cranos/hosted/src/lib.rs").is_some());
    // Large unit (> 128 inputs -> spill fallback)
    let ws_large = run_fut(vol.grant_unit_with_scratch(
        &mut disk,
        &plan,
        3,
        Workspace::new(512, 8 << 20),
        &mut fsc,
    ))
    .unwrap();
    assert!(ws_large.get("cranos/mod_139.rs").is_some());

    // 3. focus_contract: modal_count tracking, window_group_into, dock badge/label ASCII & UTF-8
    let mut focus = ShellFocusState::new();
    let run_a = focus.start_run(
        "org.cran.app",
        "Editor",
        1,
        true,
        AppCapabilities {
            can_new_window: true,
            can_reactivate: true,
        },
    );
    let win_main = focus
        .map_window(
            run_a,
            0,
            WindowKind::Normal,
            ModalScope::None,
            false,
            false,
            Some(MenuOwnerId(11)),
        )
        .unwrap();
    assert_eq!(focus.blocking_modal_for(win_main), None);
    let mut snap = FocusSnapshot::default();
    focus.snapshot_into(5, &mut snap);
    assert_eq!(snap, focus.snapshot(5));
    let modal = focus
        .map_window(
            run_a,
            0,
            WindowKind::Dialog,
            ModalScope::Window(win_main),
            false,
            false,
            None,
        )
        .unwrap();
    assert_eq!(focus.blocking_modal_for(win_main), Some(modal));
    focus.snapshot_into(5, &mut snap);
    assert_eq!(snap, focus.snapshot(5));
    assert!(focus.unmap_window(modal));
    assert_eq!(focus.blocking_modal_for(win_main), None);
    let run_modal = focus
        .map_window(
            run_a,
            0,
            WindowKind::Dialog,
            ModalScope::Run(run_a),
            false,
            false,
            None,
        )
        .unwrap();
    assert_eq!(focus.blocking_modal_for(win_main), Some(run_modal));
    let mut removed = Vec::new();
    focus.exit_run_into(run_a, &mut removed);
    assert_eq!(removed, vec![win_main, run_modal]);
    assert_eq!(focus.blocking_modal_for(win_main), None);

    let v2_windows = vec![
        V2WindowEntry {
            host_id: HostWindowId(1),
            session_id: 1,
            run_id: RunId(1),
            parent_host_id: None,
            kind: WindowKind::Normal,
            modal_scope: ModalScope::None,
            app_label: String::from("Writer"),
            title: String::from("Quarterly Report Alpha"),
            hidden: false,
        },
        V2WindowEntry {
            host_id: HostWindowId(2),
            session_id: 1,
            run_id: RunId(1),
            parent_host_id: None,
            kind: WindowKind::Normal,
            modal_scope: ModalScope::None,
            app_label: String::from("Writer"),
            title: String::from("Quarterly Report Beta"),
            hidden: false,
        },
        V2WindowEntry {
            host_id: HostWindowId(3),
            session_id: 2,
            run_id: RunId(2),
            parent_host_id: None,
            kind: WindowKind::Normal,
            modal_scope: ModalScope::None,
            app_label: String::from("日本語アプリ"),
            title: String::from("東京プロジェクト文書"),
            hidden: false,
        },
        V2WindowEntry {
            host_id: HostWindowId(4),
            session_id: 2,
            run_id: RunId(2),
            parent_host_id: None,
            kind: WindowKind::Normal,
            modal_scope: ModalScope::None,
            app_label: String::from("日本語アプリ"),
            title: String::from("東京プロジェクト資料"),
            hidden: false,
        },
        V2WindowEntry {
            host_id: HostWindowId(5),
            session_id: 1,
            run_id: RunId(1),
            parent_host_id: Some(HostWindowId(1)),
            kind: WindowKind::Dialog,
            modal_scope: ModalScope::Window(HostWindowId(1)),
            app_label: String::from("Writer"),
            title: String::from("Save?"),
            hidden: false,
        },
    ];
    for max_chars in [0usize, 1, 2, 3, 6, 10, 16] {
        let mut into = Vec::new();
        build_v2_dock_tasks_into(&v2_windows, Some(HostWindowId(5)), max_chars, &mut into);
        let direct = build_v2_dock_tasks(&v2_windows, Some(HostWindowId(5)), max_chars);
        assert_eq!(into, direct);
    }
    let mut grp = Vec::new();
    window_group_into(&v2_windows, HostWindowId(1), &mut grp);
    assert_eq!(grp, window_group(&v2_windows, HostWindowId(1)));
    assert_eq!(
        resolve_blocking_modal(&v2_windows, HostWindowId(1)),
        HostWindowId(5)
    );

    // 4. service_supervisor: O(N) shutdown order, atomic decode_into, fast-path ready_mask tick
    assert!(run_supervisor_selftest().passed);
    let specs_32 = make_multi_tier_specs(32);
    let dag = ServiceDag::build(&specs_32).unwrap();
    let mut shutdown = Vec::new();
    dag.compute_shutdown_order_into(&mut shutdown);
    assert_eq!(shutdown.len(), 32);
    // Verify every dependent appears strictly before all of its dependencies in shutdown order.
    for spec in &specs_32 {
        let p_self = shutdown.iter().position(|&id| id == spec.id).unwrap();
        for dep in &spec.dependencies {
            let p_dep = shutdown.iter().position(|&id| id == dep.target).unwrap();
            assert!(p_self < p_dep);
        }
    }
    let mut sup = ServiceSupervisor::from_specs(&specs_32).unwrap();
    let mut exported = SupervisorPolicyOverlay::default();
    sup.export_policy_overlay_into(&mut exported);
    assert_eq!(exported, sup.export_policy_overlay());
    let mut pol_bytes = Vec::new();
    sup.encode_policy_into(&mut pol_bytes);
    let mut decoded_ov = SupervisorPolicyOverlay::default();
    decoded_ov.decode_into(&pol_bytes).unwrap();
    assert_eq!(decoded_ov, exported);
    // Atomic preservation on error
    let mut corrupt_pol = pol_bytes.clone();
    corrupt_pol[12] ^= 0xFF;
    assert!(decoded_ov.decode_into(&corrupt_pol).is_err());
    assert_eq!(decoded_ov, exported);
    assert!(sup.apply_policy_overlay(&decoded_ov, 10).is_ok());

    // 5. warm_handoff_quiesce: inline phases + halted_device_count + ZeroAlloc & Legacy backends
    assert!(run_quiesce_selftest().passed);
    let spec_q = make_quiesce_spec(32);
    let mut plan_q = WarmHandoffQuiescePlan::new(spec_q.clone()).unwrap();
    let mut zbe = ZeroAllocQuiesceBackend::new();
    let mut led_q = WarmHandoffLedger::new();
    let mut enc_q = Vec::with_capacity(512);
    let mut rep_q = QuiesceCompletionReport::default();
    let mut rb_q = RollbackReport::default();
    plan_q
        .execute_in_place(
            &mut zbe, &mut led_q, 14_000, &mut enc_q, &mut rep_q, &mut rb_q,
        )
        .unwrap();
    assert_eq!(rep_q.completed_phases, QuiescePhase::ALL);
    assert_eq!(rep_q.parked_aps, 31);
    assert_eq!(plan_q.completed_phases(), &QuiescePhase::ALL);
    // Reverse-order PCI rollback when device #3 fails halt
    plan_q.reset_in_place();
    let mut fail_be = ZeroAllocQuiesceBackend::new();
    fail_be.fail_on_pci_idx = Some(3);
    let mut led_fail = WarmHandoffLedger::new();
    let err = plan_q
        .execute_in_place(
            &mut fail_be,
            &mut led_fail,
            1_000,
            &mut enc_q,
            &mut rep_q,
            &mut rb_q,
        )
        .unwrap_err();
    assert!(matches!(err, QuiesceError::PciHaltFailed { .. }));
    assert_eq!(
        rb_q.restored_devices_bdf_order,
        vec![(3, 0, 0), (2, 0, 0), (1, 0, 0)]
    );
    // Legacy backend (default drain_guests_into/park_aps_into) preserves exact error contracts
    let mut leg_bad_guests = LegacyQuiesceBackend {
        wrong_guest_count: true,
        unparked_ap: false,
    };
    let mut led_leg = WarmHandoffLedger::new();
    assert!(matches!(
        execute_quiesce_sequence(spec_q.clone(), &mut leg_bad_guests, &mut led_leg, 100),
        Err(QuiesceError::GuestDrainFailed(_))
    ));
    let mut leg_ok = LegacyQuiesceBackend {
        wrong_guest_count: false,
        unparked_ap: false,
    };
    let rep_leg = execute_quiesce_sequence(spec_q, &mut leg_ok, &mut led_leg, 100).unwrap();
    assert_eq!(rep_leg.parked_aps, 31);

    // 6. driver_sdk: hex_decode_into LUT, verify_store_blob_full, decode_into, receipt ring reuse
    let mut hex_raw = [0u8; 64];
    let mut hex_out = [0u8; 32];
    let sample_bytes: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(13) ^ 0xA5);
    assert_eq!(hex_encode_into(&sample_bytes, &mut hex_raw), Some(64));
    let hex_str = core::str::from_utf8(&hex_raw).unwrap();
    assert_eq!(hex_decode_into(hex_str, &mut hex_out), Some(32));
    assert_eq!(hex_out, sample_bytes);

    let mut reg_a = DriverRegistry::new();
    let mut reg_b = DriverRegistry::new();
    for i in 0u32..(MAX_DRIVER_RECEIPTS as u32 + 24) {
        let m = make_driver_manifest("sim-drv", (i % 4) + 1, (i & 0x7) as u8);
        let detail = format!("cycle-{i}");
        reg_a
            .record_trial(&m, true, true, None, detail.clone())
            .unwrap();
        reg_b
            .record_trial_str(&m, true, true, None, &detail)
            .unwrap();
    }
    let m1 = make_driver_manifest("sim-drv", 1, 0);
    let m2 = make_driver_manifest("sim-drv", 2, 1);
    reg_a
        .record_trial(&m1, true, true, None, String::from("ok"))
        .unwrap();
    reg_b.record_trial_str(&m1, true, true, None, "ok").unwrap();
    reg_a.install(m1.clone(), true).unwrap();
    reg_b.install(m1, true).unwrap();
    reg_a
        .record_trial(&m2, true, true, None, String::from("ok2"))
        .unwrap();
    reg_b
        .record_trial_str(&m2, true, true, None, "ok2")
        .unwrap();
    reg_a.install(m2.clone(), true).unwrap();
    reg_b.install(m2, true).unwrap();
    assert_eq!(reg_a.receipts(), reg_b.receipts());
    let mut reg_blob = Vec::new();
    reg_b.encode_vec_into(&mut reg_blob).unwrap();
    assert_eq!(DriverRegistry::verify_store_blob_full(&reg_blob), Ok(0));
    let mut reg_dec = DriverRegistry::new();
    reg_dec.decode_into(&reg_blob).unwrap();
    assert_eq!(reg_dec.receipts(), reg_b.receipts());
    assert_eq!(reg_dec.installed("sim-drv"), reg_b.installed("sim-drv"));
    let mut io = MemDriverStoreIo::new();
    let mut persist_scratch = Vec::new();
    let bank0 =
        persist_registry_to_with_scratch(&mut io, None, &mut reg_b, &mut persist_scratch).unwrap();
    assert_eq!(bank0, 0);
    let bank1 =
        persist_registry_to_with_scratch(&mut io, Some(bank0), &mut reg_b, &mut persist_scratch)
            .unwrap();
    assert_eq!(bank1, 1);
    // Newer generation guard on bank 0 when attempting to write stale gen 0
    let mut stale_reg = DriverRegistry::new();
    assert!(
        persist_registry_to_with_scratch(&mut io, Some(1), &mut stale_reg, &mut persist_scratch)
            .is_err()
    );

    // 7. package_update_policy: begin_transaction_ref, incremental layer index, append_status_json_into
    assert!(run_package_update_selftest().passed);
    let mut pm = PackageTxManager::new(16 * 1024 * 1024);
    let layers: Vec<LayerDigest> = (1u8..=8).map(|t| LayerDigest([t; 32])).collect();
    for (idx, &layer) in layers.iter().enumerate() {
        let pkg_name = format!("pkg-{idx}");
        let d = [idx as u8 + 0x10; 32];
        let tx = pm
            .begin_transaction_ref(
                BeginTxRequestRef {
                    canonical_id: &pkg_name,
                    target_version: SemVer::new(1, 0, 0),
                    source: PackageSource::NativeCranOs,
                    expected_sha256: d,
                    target_layer: Some(layer),
                    allow_owner_downgrade: false,
                },
                100 + idx as u64,
            )
            .unwrap();
        pm.resolve_artifact(tx, false, 64 * 1024, 100 + idx as u64)
            .unwrap();
        pm.verify_digest_and_signature(tx, d, true).unwrap();
        pm.stage_artifact(tx, true).unwrap();
        pm.run_health_check(tx, true).unwrap();
        pm.commit(tx, 105 + idx as u64).unwrap();
    }
    // Upgrade pkg-0 across 3 layers so layer[0] drops out of previous_good and becomes reclaimable
    let l_v2 = LayerDigest([0x92; 32]);
    let l_v3 = LayerDigest([0x93; 32]);
    for (minor, layer, tag) in [(1, l_v2, 0xA1u8), (2, l_v3, 0xA2u8)] {
        let tx = pm
            .begin_transaction_ref(
                BeginTxRequestRef {
                    canonical_id: "pkg-0",
                    target_version: SemVer::new(1, minor, 0),
                    source: PackageSource::NativeCranOs,
                    expected_sha256: [tag; 32],
                    target_layer: Some(layer),
                    allow_owner_downgrade: false,
                },
                500 + u64::from(minor),
            )
            .unwrap();
        pm.resolve_artifact(tx, false, 64 * 1024, 500 + u64::from(minor))
            .unwrap();
        pm.verify_digest_and_signature(tx, [tag; 32], true).unwrap();
        pm.stage_artifact(tx, true).unwrap();
        pm.run_health_check(tx, true).unwrap();
        pm.commit(tx, 510 + u64::from(minor)).unwrap();
    }
    // Compare incremental layer index protection against a freshly reconstructed snapshot manager
    let rebuilt = PackageTxManager::from_snapshot(pm.snapshot()).unwrap();
    assert_eq!(
        pm.delete_layer(l_v2),
        Err(PackageError::LayerReferencedByInstalledPackage)
    );
    assert_eq!(
        pm.delete_layer(l_v3),
        Err(PackageError::LayerReferencedByInstalledPackage)
    );
    assert!(pm.delete_layer(layers[0]).is_ok());
    let mut rebuilt_mut = rebuilt;
    assert_eq!(
        rebuilt_mut.delete_layer(l_v2),
        Err(PackageError::LayerReferencedByInstalledPackage)
    );
    assert!(rebuilt_mut.delete_layer(layers[0]).is_ok());
    // Prefix-safe append_status_json_into vs status_json_into
    let mut pm_pref = String::from("{\"pkg\":");
    pm.append_status_json_into(true, 3, None, &mut pm_pref);
    pm_pref.push('}');
    let mut pm_full = String::from("DIRTY");
    pm.status_json_into(true, 3, None, &mut pm_full);
    assert_eq!(
        pm_pref,
        format!("{{\"pkg\":{}}}", pm_full.trim_end_matches('\n'))
    );
    // Growing-capacity decode_ledger_into roundtrip
    let mut pkg_bin = Vec::new();
    pm.encode_ledger_into(&mut pkg_bin).unwrap();
    let mut small_snap = PackageLedgerSnapshot::default();
    small_snap.installed.reserve(2);
    decode_ledger_into(&pkg_bin, &mut small_snap).unwrap();
    assert_eq!(small_snap, decode_ledger(&pkg_bin).unwrap());

    // 8. toolchain_bootstrap: verify_bootstrap_equivalence_into, verify_and_stage_candidate_into, PartialEq
    let (seed, chain_a) = make_bootstrap_chain(0x31, 64);
    let (_, chain_b) = make_bootstrap_chain(0x52, 64);
    let rec_seed = ToolchainRecord::from_recovery_seed(&seed).unwrap();
    let mut v_into = EquivalenceVerdict::default();
    verify_bootstrap_equivalence_into(&chain_a, &mut v_into).unwrap();
    assert_eq!(v_into, verify_bootstrap_equivalence(&chain_a).unwrap());

    let mut store_a = ToolchainBootstrapStore::with_recovery(rec_seed.clone(), 10).unwrap();
    let mut store_b = ToolchainBootstrapStore::with_recovery(rec_seed, 10).unwrap();
    for cycle in 0u64..80 {
        let ch_ref = if cycle % 2 == 0 { &chain_a } else { &chain_b };
        let (v_dir, _) = store_a
            .verify_and_stage_candidate(ch_ref, 100 + cycle)
            .unwrap();
        store_b
            .verify_and_stage_candidate_into(ch_ref, 100 + cycle, &mut v_into)
            .unwrap();
        assert_eq!(v_dir, v_into);
        if cycle % 3 == 0 {
            store_a
                .promote_candidate(v_dir.candidate_provenance_hash, 200 + cycle)
                .unwrap();
            store_b
                .promote_candidate(v_into.candidate_provenance_hash, 200 + cycle)
                .unwrap();
        } else {
            store_a.rollback("trial rollback", 200 + cycle).unwrap();
            store_b.rollback("trial rollback", 200 + cycle).unwrap();
        }
    }
    assert_eq!(store_a, store_b);
    let mut tc_bin = Vec::new();
    store_b.encode_into(&mut tc_bin).unwrap();
    assert_eq!(tc_bin, store_a.encode().unwrap());
    let decoded_tc = ToolchainBootstrapStore::decode(&tc_bin).unwrap();
    assert_eq!(decoded_tc, store_b);
    decoded_tc.verify_integrity().unwrap();
}

#[test]
fn adversarial_600_plus_fail_closed_probes() {
    let mut denied = 0usize;

    // 1. driver_service (110 probes)
    let mut dec = Vec::new();
    for i in 0u8..90 {
        let bad_b = match i {
            0..=31 => i,
            32..=63 => b'g' + (i - 32) % 20,
            _ => b'G' + (i - 64) % 20,
        };
        if let Ok(s) = core::str::from_utf8(&[bad_b, b'a']) {
            assert!(decode_hex_bytes_into(s, 32, &mut dec).is_err());
            denied += 1;
        }
    }
    for odd in ["a", "abc", "12345", "abcdef0", "f"] {
        assert!(decode_hex_bytes_into(odd, 32, &mut dec).is_err());
        denied += 1;
    }
    for over in 1..=10 {
        let hex = "aa".repeat(over + 1);
        assert!(decode_hex_bytes_into(&hex, over, &mut dec).is_err());
        denied += 1;
    }
    let mut ch = ServiceChannel::new(1);
    for bad_req in [0u64, 999, 1000, 1001, 1002] {
        assert!(ch.submit_reply_slice(bad_req, 0, b"x").is_err());
        denied += 1;
    }
    assert!(ServiceIpcHeader::decode(&[0u8; 16]).is_none());
    denied += 1;

    // 2. source_store/frozen (45 probes)
    for bad in [
        b"" as &[u8],
        b"CRNMAC2\n0\n",
        b"CRNMAC1\n01\na",
        b"CRNMAC1\n5\nabc",
        b"CRNMAC1\n99999999\n",
        b"CRNMAC1\n-1\n",
        b"CRNMAC1\nabc\n",
        b"\xff\xfe\xfd",
    ] {
        assert!(decode_macro_reply(bad).is_err());
        denied += 1;
    }
    for k in 0..37usize {
        let body = "x".repeat(k);
        let msg = format!("CRNMAC1\n{}\n{body}", k + 1);
        assert!(decode_macro_reply(msg.as_bytes()).is_err());
        denied += 1;
    }

    // 3. focus_contract (70 probes)
    let mut focus = ShellFocusState::new();
    let r1 = focus.start_run("a.app", "A", 1, false, AppCapabilities::default());
    let _w1 = focus
        .map_window(
            r1,
            0,
            WindowKind::Normal,
            ModalScope::None,
            false,
            false,
            Some(MenuOwnerId(1)),
        )
        .unwrap();
    for bad_gen in 0u64..40 {
        if bad_gen == focus.focus_gen() {
            continue;
        }
        assert!(!focus.validate_menu_click(
            MenuClickToken {
                owner: MenuOwnerId(1),
                focus_gen: bad_gen,
                menu_rev: 1,
            },
            1
        ));
        denied += 1;
    }
    // Cyclic parent chain & hidden modals
    let cyclic = vec![
        V2WindowEntry {
            host_id: HostWindowId(10),
            session_id: 1,
            run_id: RunId(1),
            parent_host_id: Some(HostWindowId(11)),
            kind: WindowKind::Dialog,
            modal_scope: ModalScope::Window(HostWindowId(11)),
            app_label: String::from("Cyc"),
            title: String::from("A"),
            hidden: false,
        },
        V2WindowEntry {
            host_id: HostWindowId(11),
            session_id: 1,
            run_id: RunId(1),
            parent_host_id: Some(HostWindowId(10)),
            kind: WindowKind::Dialog,
            modal_scope: ModalScope::Window(HostWindowId(10)),
            app_label: String::from("Cyc"),
            title: String::from("B"),
            hidden: false,
        },
        V2WindowEntry {
            host_id: HostWindowId(12),
            session_id: 1,
            run_id: RunId(1),
            parent_host_id: None,
            kind: WindowKind::Dialog,
            modal_scope: ModalScope::Run(RunId(1)),
            app_label: String::from("Cyc"),
            title: String::from("Hidden"),
            hidden: true,
        },
    ];
    for id in 10u64..41 {
        if id == 12 {
            continue;
        }
        let resolved = resolve_blocking_modal(&cyclic, HostWindowId(id));
        assert_ne!(resolved, HostWindowId(12));
        denied += 1;
    }

    // 4. service_supervisor (85 probes: corrupt CRNSVC01 preserving prior overlay + BootCritical guard)
    let canon = canonical_cranos_services();
    let mut sup = ServiceSupervisor::from_specs(&canon).unwrap();
    let valid_pol = sup.encode_policy();
    let baseline_ov = SupervisorPolicyOverlay::decode(&valid_pol).unwrap();
    let mut ov = baseline_ov.clone();
    for pos in 0..valid_pol.len().min(75) {
        let mut bad = valid_pol.clone();
        bad[pos] ^= 0x01;
        assert!(ov.decode_into(&bad).is_err());
        assert_eq!(ov, baseline_ov);
        denied += 1;
    }
    // Duplicate service IDs both <128 and >=128
    for dup_id in [ServiceId(1), ServiceId(127), ServiceId(128), ServiceId(500)] {
        let dup_ov = SupervisorPolicyOverlay {
            overrides: vec![
                ServicePolicyOverride {
                    service_id: dup_id,
                    enabled: true,
                    quarantined: false,
                    watchdog: None,
                    restart: RestartPolicy::default(),
                },
                ServicePolicyOverride {
                    service_id: dup_id,
                    enabled: true,
                    quarantined: false,
                    watchdog: None,
                    restart: RestartPolicy::default(),
                },
            ],
        };
        let dup_bytes = dup_ov.encode();
        assert_eq!(
            ov.decode_into(&dup_bytes),
            Err(SupervisorError::DuplicateServiceId(dup_id))
        );
        assert_eq!(ov, baseline_ov);
        denied += 1;
    }
    // BootCritical disable & quarantine denied
    for sid in [ServiceId(1), ServiceId(2)] {
        let mut actions = [SupervisorAction::StartService { service_id: sid }; 4];
        assert!(matches!(
            sup.set_service_enabled(sid, false, 0, &mut actions),
            Err(SupervisorError::CannotDisableBootCritical(_))
        ));
        let bad_ov = SupervisorPolicyOverlay {
            overrides: vec![ServicePolicyOverride {
                service_id: sid,
                enabled: true,
                quarantined: true,
                watchdog: None,
                restart: RestartPolicy::default(),
            }],
        };
        assert!(matches!(
            sup.apply_policy_overlay(&bad_ov, 0),
            Err(SupervisorError::CannotQuarantineBootCritical(_))
        ));
        denied += 2;
    }
    // Trailing byte rejected
    let mut trailing = valid_pol.clone();
    trailing.push(0);
    assert!(ov.decode_into(&trailing).is_err());
    denied += 1;

    // 5. warm_handoff_quiesce (85 probes)
    let spec_q = make_quiesce_spec(16);
    let mut led_q = WarmHandoffLedger::new();
    let mut be_q = ZeroAllocQuiesceBackend::new();
    let mut enc_q = Vec::new();
    let mut rep_q = QuiesceCompletionReport::default();
    let mut rb_q = RollbackReport::default();
    let mut plan_q = WarmHandoffQuiescePlan::new(spec_q.clone()).unwrap();
    plan_q
        .execute_in_place(
            &mut be_q, &mut led_q, 1_000, &mut enc_q, &mut rep_q, &mut rb_q,
        )
        .unwrap();
    // Post-IOMMU rollback always denied
    assert!(matches!(
        plan_q.rollback_aborted_quiesce_into(&mut be_q, &mut rb_q),
        Err(QuiesceError::PastPointOfNoReturn { .. })
    ));
    denied += 1;
    for pos in 0..enc_q.len().min(70) {
        let mut bad = enc_q.clone();
        bad[pos] ^= 0x80;
        let mut target = WarmHandoffLedger::new();
        assert!(target.decode_into(&bad).is_err());
        denied += 1;
    }
    for bad_cpus in [0usize, 1025, 4096] {
        let mut s = spec_q.clone();
        s.online_cpus = bad_cpus;
        assert!(WarmHandoffQuiescePlan::new(s).is_err());
        denied += 1;
    }
    for _ in 0..11 {
        let mut fresh = WarmHandoffQuiescePlan::new(spec_q.clone()).unwrap();
        assert!(fresh.step_teardown_iommu(&mut be_q).is_err());
        denied += 1;
    }

    // 6. driver_sdk (100 probes: verify_store_blob_full & decode_into atomic rejection)
    let mut reg = DriverRegistry::new();
    let dm = make_driver_manifest("drv-a", 1, 1);
    reg.record_trial_str(&dm, true, true, None, "ok").unwrap();
    reg.install(dm, true).unwrap();
    let reg_bytes = reg.encode().unwrap();
    let mut reg_target = reg.clone();
    for pos in 0..reg_bytes.len().min(90) {
        let mut bad = reg_bytes.clone();
        bad[pos] ^= 0x04;
        assert!(DriverRegistry::verify_store_blob_full(&bad).is_err());
        assert!(reg_target.decode_into(&bad).is_err());
        assert_eq!(reg_target.receipts(), reg.receipts());
        denied += 1;
    }
    for extra in 1..=10 {
        let mut bad = reg_bytes.clone();
        bad.resize(bad.len() + extra, 0xAA);
        assert!(DriverRegistry::verify_store_blob_full(&bad).is_err());
        assert!(reg_target.decode_into(&bad).is_err());
        denied += 1;
    }

    // 7. package_update_policy (80 probes)
    let mut pm = PackageTxManager::new(1024 * 1024);
    let pkg_blob = encode_ledger(&pm.snapshot()).unwrap();
    let mut snap_target = pm.snapshot();
    for pos in 0..pkg_blob.len() {
        let mut bad = pkg_blob.clone();
        bad[pos] ^= 0x02;
        assert_eq!(
            decode_ledger_into(&bad, &mut snap_target),
            if pos < 8 {
                Err(PackageLedgerError::InvalidMagic)
            } else if pos < 10 {
                Err(PackageLedgerError::UnsupportedVersion)
            } else {
                Err(PackageLedgerError::CrcMismatch)
            }
        );
        denied += 1;
    }
    for bad_name in [
        "", ".", "..", "../etc", "-dash", ".dot", "a/b", "a b", "a\0b", "pkg..bad",
    ] {
        assert_eq!(
            pm.begin_transaction_ref(
                BeginTxRequestRef {
                    canonical_id: bad_name,
                    target_version: SemVer::new(1, 0, 0),
                    source: PackageSource::NativeCranOs,
                    expected_sha256: [0x11; 32],
                    target_layer: None,
                    allow_owner_downgrade: false,
                },
                1
            ),
            Err(PackageError::InvalidPackageName)
        );
        denied += 1;
    }
    for i in 0..42 {
        assert_eq!(
            pm.begin_transaction_ref(
                BeginTxRequestRef {
                    canonical_id: "valid-pkg",
                    target_version: SemVer::new(1, 0, i),
                    source: PackageSource::NativeCranOs,
                    expected_sha256: [0u8; 32],
                    target_layer: None,
                    allow_owner_downgrade: false,
                },
                u64::from(i)
            ),
            Err(PackageError::InvalidDigest)
        );
        denied += 1;
    }

    // 8. toolchain_bootstrap (80 probes)
    let (seed, chain) = make_bootstrap_chain(0x41, 32);
    let mut v_out = EquivalenceVerdict::default();
    for dup_idx in 0..32 {
        let mut bad_chain = chain.clone();
        let dup_name = bad_chain.differential.cases[dup_idx].name.clone();
        bad_chain.differential.cases[(dup_idx + 1) % 32].name = dup_name;
        assert!(matches!(
            verify_bootstrap_equivalence_into(&bad_chain, &mut v_out),
            Err(BootstrapError::DuplicateDifferentialCase { .. })
        ));
        denied += 1;
    }
    let rec = ToolchainRecord::from_recovery_seed(&seed).unwrap();
    let tc = ToolchainBootstrapStore::with_recovery(rec, 1).unwrap();
    let tc_blob = tc.encode().unwrap();
    for pos in 0..48 {
        let mut bad = tc_blob.clone();
        let idx = pos % bad.len();
        bad[idx] ^= 0x10;
        assert!(ToolchainBootstrapStore::verify_encoded_bytes(&bad).is_err());
        denied += 1;
    }

    assert!(
        denied >= 600,
        "expected >= 600 adversarial probes denied, got {denied}"
    );
}

#[test]
fn zero_alloc_steady_state_proof_all_8_modules() {
    // Hardened 64B Box canary proving CountingAlloc is active and cannot be elided.
    let (_, canary) = measure_allocs(|| {
        let bx = black_box(Box::new([0xA5u8; 64]));
        black_box(bx[0])
    });
    assert!(canary.0 >= 1 && canary.2 >= 64, "canary failed: {canary:?}");

    // 1. driver_service
    let payload_in: Vec<u8> = (0..192u8).collect();
    let mut hex_str = String::with_capacity(512);
    let mut raw_dec = Vec::with_capacity(256);
    let mut ch = ServiceChannel::new(9);
    let mut pol = ServiceRestartPolicy::new(3);
    pol.on_manual_start().unwrap();
    let mut ch_json = String::with_capacity(256);
    // Warm pools with the exact steady-state mixed reply + cancel + abort pattern
    encode_hex_bytes_into(&payload_in, &mut hex_str);
    decode_hex_bytes_into(&hex_str, SVC_MAX_PAYLOAD_LEN, &mut raw_dec).unwrap();
    for i in 1..=(SVC_MAX_COMPLETED_REPLIES as u64 + 4) {
        let id = i * 3;
        ch.enqueue_request_slice(id, &raw_dec[..64]).unwrap();
        assert!(ch.commit_in_flight(id));
        ch.submit_reply_slice(id, 0, &raw_dec[..64]).unwrap();
        ch.enqueue_request_slice(id + 1, &raw_dec[..32]).unwrap();
        assert!(ch.cancel_request(id + 1));
        ch.enqueue_request_slice(id + 2, &raw_dec[..32]).unwrap();
        assert_eq!(ch.abort_all_discard("reset"), 1);
    }
    ch.append_status_json_into(&pol, &mut ch_json);
    ch_json.clear();

    let (_, allocs_drvsvc) = measure_allocs(|| {
        for i in 0u64..400 {
            encode_hex_bytes_into(black_box(&payload_in), &mut hex_str);
            decode_hex_bytes_into(&hex_str, SVC_MAX_PAYLOAD_LEN, &mut raw_dec).unwrap();
            let id = 1_000 + i * 3;
            ch.enqueue_request_slice(id, &raw_dec[..64]).unwrap();
            assert!(ch.commit_in_flight(id));
            ch.submit_reply_slice(id, 0, &raw_dec[..64]).unwrap();
            ch.enqueue_request_slice(id + 1, &raw_dec[..32]).unwrap();
            assert!(ch.cancel_request(id + 1));
            ch.enqueue_request_slice(id + 2, &raw_dec[..32]).unwrap();
            assert_eq!(ch.abort_all_discard("reset"), 1);
            ch.write_status_json_into(&pol, &mut ch_json);
        }
    });
    assert_eq!(
        allocs_drvsvc,
        (0, 0, 0),
        "driver_service allocs: {allocs_drvsvc:?}"
    );

    // 2. source_store/frozen: self-hosted 32-unit invocation sweep + inline workers
    let (mut disk, pin) = build_self_hosted_frozen_volume(32, 32);
    let vol = run_fut(Volume::open(&mut disk, pin)).unwrap().unwrap();
    let LoadedFrozen { plan, .. } = run_fut(vol.load(&mut disk, [0xaa; 32])).unwrap();
    let mut inv = Invocation {
        args: Vec::with_capacity(64),
        env: Vec::with_capacity(16),
        output: String::with_capacity(64),
    };
    let mut inv_sc = InvocationScratch::new();
    let mut workers_buf = Vec::with_capacity(16);
    for i in 0..plan.unit_count() {
        plan.invocation_into_with_scratch(i, NativeLayout::Standalone, &mut inv, &mut inv_sc);
        plan.unit_inline_workers_into(i, &mut workers_buf);
    }
    let (_, allocs_frozen) = measure_allocs(|| {
        for _ in 0..20 {
            for i in 0..plan.unit_count() {
                black_box(plan.has_self_hosted_core());
                plan.invocation_into_with_scratch(
                    i,
                    NativeLayout::Standalone,
                    &mut inv,
                    &mut inv_sc,
                );
                plan.unit_inline_workers_into(i, &mut workers_buf);
            }
        }
    });
    assert_eq!(
        allocs_frozen,
        (0, 0, 0),
        "source_store/frozen allocs: {allocs_frozen:?}"
    );

    // 3. focus_contract
    let mut focus = ShellFocusState::new();
    for i in 0..8 {
        let r = focus.start_run(
            format!("app.{i}"),
            format!("App {i}"),
            1,
            false,
            AppCapabilities::default(),
        );
        focus
            .map_window(
                r,
                0,
                WindowKind::Normal,
                ModalScope::None,
                false,
                false,
                None,
            )
            .unwrap();
    }
    let mut fsnap = FocusSnapshot::default();
    focus.snapshot_into(1, &mut fsnap);
    let v2_wins: Vec<V2WindowEntry> = (0..16u64)
        .map(|i| V2WindowEntry {
            host_id: HostWindowId(i + 1),
            session_id: (i % 4) + 1,
            run_id: RunId((i % 4) + 1),
            parent_host_id: None,
            kind: WindowKind::Normal,
            modal_scope: ModalScope::None,
            app_label: format!("App{}", i % 3),
            title: format!("DocumentTitleLongPrefix_{}", i % 4),
            hidden: false,
        })
        .collect();
    let mut dock_tasks = Vec::with_capacity(24);
    let mut grp = Vec::with_capacity(24);
    build_v2_dock_tasks_into(&v2_wins, Some(HostWindowId(1)), 12, &mut dock_tasks);
    window_group_into(&v2_wins, HostWindowId(1), &mut grp);
    let (_, allocs_focus) = measure_allocs(|| {
        for _ in 0..200 {
            focus.snapshot_into(1, &mut fsnap);
            black_box(focus.blocking_modal_for(HostWindowId(1)));
            build_v2_dock_tasks_into(
                black_box(&v2_wins),
                Some(HostWindowId(1)),
                12,
                &mut dock_tasks,
            );
            window_group_into(&v2_wins, HostWindowId(1), &mut grp);
            black_box(resolve_blocking_modal(&v2_wins, HostWindowId(3)));
        }
    });
    assert_eq!(
        allocs_focus,
        (0, 0, 0),
        "focus_contract allocs: {allocs_focus:?}"
    );

    // 4. service_supervisor
    let specs_24 = make_multi_tier_specs(24);
    let dag = ServiceDag::build(&specs_24).unwrap();
    let mut sup = ServiceSupervisor::from_specs(&specs_24).unwrap();
    let mut actions = [SupervisorAction::StartService {
        service_id: ServiceId(1),
    }; 64];
    for step in 0..8u64 {
        let n = sup.tick_into(step * 10, &mut actions);
        for act in &actions[..n] {
            if let SupervisorAction::StartService { service_id } = *act {
                sup.report_ready(service_id, step * 10 + 1).unwrap();
            }
        }
    }
    let mut shutdown_buf = Vec::with_capacity(32);
    let mut pol_bytes = Vec::with_capacity(2048);
    let mut ov = SupervisorPolicyOverlay::default();
    let mut sup_json = String::with_capacity(512);
    dag.compute_shutdown_order_into(&mut shutdown_buf);
    sup.export_policy_overlay_into(&mut ov);
    sup.encode_policy_into(&mut pol_bytes);
    ov.decode_into(&pol_bytes).unwrap();
    sup.status_json_into(1, None, &mut sup_json);

    let (_, allocs_sup) = measure_allocs(|| {
        for i in 0u64..200 {
            dag.compute_shutdown_order_into(&mut shutdown_buf);
            sup.export_policy_overlay_into(&mut ov);
            sup.encode_policy_into(&mut pol_bytes);
            ov.decode_into(&pol_bytes).unwrap();
            sup.apply_policy_overlay(&ov, 100 + i).unwrap();
            let _ = sup.tick_into(100 + i, &mut actions);
            sup.status_json_into(i, None, &mut sup_json);
        }
    });
    assert_eq!(
        allocs_sup,
        (0, 0, 0),
        "service_supervisor allocs: {allocs_sup:?}"
    );

    // 5. warm_handoff_quiesce
    let spec_q = make_quiesce_spec(16);
    let mut plan_q = WarmHandoffQuiescePlan::new(spec_q.clone()).unwrap();
    let mut be_q = ZeroAllocQuiesceBackend::new();
    let mut led_q = WarmHandoffLedger::new();
    let mut led_dec = WarmHandoffLedger::new();
    let mut enc_q = Vec::with_capacity(4096);
    let mut rep_q = QuiesceCompletionReport::default();
    let mut rb_q = RollbackReport::default();
    let mut diag_q = String::with_capacity(256);
    // Warm ledger history ring to full 16 entries + plan scratch
    for _ in 0..20 {
        plan_q.reset_in_place();
        be_q.pci_halted_seen = 0;
        plan_q
            .execute_in_place(
                &mut be_q, &mut led_q, 9_500, &mut enc_q, &mut rep_q, &mut rb_q,
            )
            .unwrap();
        let _ =
            led_q.reconcile_on_boot_into(spec_q.target_kernel_sha256, 40_000, false, &mut diag_q);
        led_q.encode_into(&mut enc_q).unwrap();
        led_dec.decode_into(&enc_q).unwrap();
    }
    let (_, allocs_quiesce) = measure_allocs(|| {
        for _ in 0..100 {
            plan_q.reset_in_place();
            be_q.pci_halted_seen = 0;
            plan_q
                .execute_in_place(
                    &mut be_q, &mut led_q, 9_500, &mut enc_q, &mut rep_q, &mut rb_q,
                )
                .unwrap();
            let _ = led_q.reconcile_on_boot_into(
                spec_q.target_kernel_sha256,
                40_000,
                false,
                &mut diag_q,
            );
            led_q.encode_into(&mut enc_q).unwrap();
            led_dec.decode_into(&enc_q).unwrap();
        }
    });
    assert_eq!(
        allocs_quiesce,
        (0, 0, 0),
        "warm_handoff_quiesce allocs: {allocs_quiesce:?}"
    );

    // 6. driver_sdk
    let mut reg = DriverRegistry::new();
    let dm = make_driver_manifest("sim-hot", 1, 2);
    reg.record_trial_str(&dm, true, true, None, "passed_trial_steady_state")
        .unwrap();
    reg.install(dm.clone(), true).unwrap();
    for _ in 0..(MAX_DRIVER_RECEIPTS + 4) {
        reg.record_runtime_receipt_str(
            "fault_recovery",
            &dm,
            true,
            None,
            "recovered_cleanly_steady_state",
        );
    }
    reg.record_trial_str(&dm, true, true, None, "passed_trial_steady_state")
        .unwrap();
    // Ensure every slot in the 128-entry ring has warmed action/detail capacity for both actions.
    for _ in 0..(MAX_DRIVER_RECEIPTS / 2 + 2) {
        reg.record_runtime_receipt_str(
            "fault_recovery",
            &dm,
            true,
            None,
            "recovered_cleanly_steady_state",
        );
        reg.record_trial_str(&dm, true, true, None, "passed_trial_steady_state")
            .unwrap();
    }
    let mut reg_buf = Vec::with_capacity(32 * 1024);
    let mut reg_dec = DriverRegistry::new();
    let mut reg_js = String::with_capacity(32 * 1024);
    reg.encode_vec_into(&mut reg_buf).unwrap();
    reg_dec.decode_into(&reg_buf).unwrap();
    reg.write_receipts_json_into(&mut reg_js);
    let mut hex_dec_out = [0u8; 32];
    let hex_in = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    let (_, allocs_drvsdk) = measure_allocs(|| {
        for _ in 0..100 {
            assert_eq!(
                hex_decode_into(black_box(hex_in), &mut hex_dec_out),
                Some(32)
            );
            reg.record_runtime_receipt_str(
                "fault_recovery",
                &dm,
                true,
                None,
                "recovered_cleanly_steady_state",
            );
            reg.record_trial_str(&dm, true, true, None, "passed_trial_steady_state")
                .unwrap();
            reg.encode_vec_into(&mut reg_buf).unwrap();
            assert_eq!(DriverRegistry::verify_store_blob_full(&reg_buf), Ok(0));
            reg_dec.decode_into(&reg_buf).unwrap();
            reg.write_receipts_json_into(&mut reg_js);
        }
    });
    assert_eq!(
        allocs_drvsdk,
        (0, 0, 0),
        "driver_sdk allocs: {allocs_drvsdk:?}"
    );

    // 7. package_update_policy
    let mut pm = PackageTxManager::new(16 * 1024 * 1024);
    let l1 = LayerDigest([0x31; 32]);
    let l2 = LayerDigest([0x32; 32]);
    let d1 = [0x41; 32];
    let d2 = [0x42; 32];
    // Warm installed package, cache entries, layers, tx_name_pool, ledger buffers
    for (minor, d, l) in [(0u32, d1, l1), (1u32, d2, l2)] {
        let tx = pm
            .begin_transaction_ref(
                BeginTxRequestRef {
                    canonical_id: "steady-app",
                    target_version: SemVer::new(1, minor, 0),
                    source: PackageSource::NativeCranOs,
                    expected_sha256: d,
                    target_layer: Some(l),
                    allow_owner_downgrade: true,
                },
                10,
            )
            .unwrap();
        pm.resolve_artifact(tx, false, 64 * 1024, 10).unwrap();
        pm.verify_digest_and_signature(tx, d, true).unwrap();
        pm.stage_artifact(tx, true).unwrap();
        pm.run_health_check(tx, true).unwrap();
        pm.commit(tx, 15).unwrap();
    }
    let mut pm_bin = Vec::with_capacity(4096);
    let mut pm_snap = PackageLedgerSnapshot::default();
    let mut pm_js = String::with_capacity(1024);
    pm.encode_ledger_into(&mut pm_bin).unwrap();
    decode_ledger_into(&pm_bin, &mut pm_snap).unwrap();
    pm.status_json_into(true, 1, None, &mut pm_js);

    let (_, allocs_pkg) = measure_allocs(|| {
        for i in 0u64..150 {
            let (minor, d, l) = if i % 2 == 0 {
                (0u32, d1, l1)
            } else {
                (1u32, d2, l2)
            };
            let tx = pm
                .begin_transaction_ref(
                    BeginTxRequestRef {
                        canonical_id: "steady-app",
                        target_version: SemVer::new(1, minor, 0),
                        source: PackageSource::NativeCranOs,
                        expected_sha256: d,
                        target_layer: Some(l),
                        allow_owner_downgrade: true,
                    },
                    100 + i,
                )
                .unwrap();
            pm.resolve_artifact(tx, true, 64 * 1024, 100 + i).unwrap();
            pm.verify_digest_and_signature(tx, d, true).unwrap();
            pm.stage_artifact(tx, true).unwrap();
            pm.run_health_check(tx, true).unwrap();
            pm.commit(tx, 105 + i).unwrap();

            // Abort churn cycle
            let tx_ab = pm
                .begin_transaction_ref(
                    BeginTxRequestRef {
                        canonical_id: "steady-app",
                        target_version: SemVer::new(2, 0, 0),
                        source: PackageSource::NativeCranOs,
                        expected_sha256: d1,
                        target_layer: Some(l1),
                        allow_owner_downgrade: false,
                    },
                    200 + i,
                )
                .unwrap();
            pm.abort_transaction(tx_ab, RollbackReason::Cancelled)
                .unwrap();

            pm.encode_ledger_into(&mut pm_bin).unwrap();
            decode_ledger_into(&pm_bin, &mut pm_snap).unwrap();
            pm.status_json_into(true, i, None, &mut pm_js);
        }
    });
    assert_eq!(
        allocs_pkg,
        (0, 0, 0),
        "package_update_policy allocs: {allocs_pkg:?}"
    );

    // 8. toolchain_bootstrap
    let (seed, tc_chain) = make_bootstrap_chain(0x61, 16);
    let rec = ToolchainRecord::from_recovery_seed(&seed).unwrap();
    let mut store = ToolchainBootstrapStore::with_recovery(rec, 1).unwrap();
    let mut store_dec = ToolchainBootstrapStore::new();
    let mut verdict = EquivalenceVerdict::default();
    let mut tc_bin = Vec::with_capacity(16 * 1024);
    // Warm receipt ring to full MAX_TC_RECEIPTS + recycled_record + previous_stable + stable
    for i in 0..(MAX_TC_RECEIPTS as u64 + 8) {
        store
            .verify_and_stage_candidate_into(&tc_chain, 10 + i, &mut verdict)
            .unwrap();
        if i % 2 == 0 {
            store
                .promote_candidate(verdict.candidate_provenance_hash, 20 + i)
                .unwrap();
        } else {
            store.rollback("steady rollback", 20 + i).unwrap();
        }
    }
    store.encode_into(&mut tc_bin).unwrap();
    store_dec.decode_into(&tc_bin).unwrap();

    let (_, allocs_tc) = measure_allocs(|| {
        for i in 0u64..80 {
            store
                .verify_and_stage_candidate_into(&tc_chain, 1_000 + i, &mut verdict)
                .unwrap();
            if i % 2 == 0 {
                store
                    .promote_candidate(verdict.candidate_provenance_hash, 2_000 + i)
                    .unwrap();
            } else {
                store.rollback("steady rollback", 2_000 + i).unwrap();
            }
            store.encode_into(&mut tc_bin).unwrap();
            store_dec.decode_into(&tc_bin).unwrap();
            let _ = ToolchainBootstrapStore::verify_encoded_bytes(&tc_bin).unwrap();
        }
    });
    assert_eq!(
        allocs_tc,
        (0, 0, 0),
        "toolchain_bootstrap allocs: {allocs_tc:?}"
    );
}

fn measure_paired_abab(
    rounds: usize,
    iters: usize,
    mut bench_a: impl FnMut() -> u64,
    mut bench_b: impl FnMut() -> u64,
) -> (f64, f64, f64, u64, u64) {
    // Warmup
    let check_a = bench_a();
    let check_b = bench_b();
    assert_eq!(check_a, check_b, "benchmark checksum mismatch");

    let mut a_samples = Vec::with_capacity(rounds);
    let mut b_samples = Vec::with_capacity(rounds);
    let mut acc_a = 0u64;
    let mut acc_b = 0u64;
    for r in 0..rounds {
        if r % 2 == 0 {
            let t0 = Instant::now();
            for _ in 0..iters {
                acc_a ^= black_box(bench_a());
            }
            a_samples.push(t0.elapsed().as_nanos() as f64 / iters as f64);

            let t1 = Instant::now();
            for _ in 0..iters {
                acc_b ^= black_box(bench_b());
            }
            b_samples.push(t1.elapsed().as_nanos() as f64 / iters as f64);
        } else {
            let t1 = Instant::now();
            for _ in 0..iters {
                acc_b ^= black_box(bench_b());
            }
            b_samples.push(t1.elapsed().as_nanos() as f64 / iters as f64);

            let t0 = Instant::now();
            for _ in 0..iters {
                acc_a ^= black_box(bench_a());
            }
            a_samples.push(t0.elapsed().as_nanos() as f64 / iters as f64);
        }
    }
    a_samples.sort_by(|x, y| x.total_cmp(y));
    b_samples.sort_by(|x, y| x.total_cmp(y));
    let med_a = a_samples[rounds / 2];
    let med_b = b_samples[rounds / 2];
    (med_a, med_b, med_a / med_b.max(1e-9), acc_a, acc_b)
}

#[test]
fn paired_abab_release_benchmarks_all_8_modules() {
    const ROUNDS: usize = 4;

    // 1. driver_service: chunked hex + LUT decode + zero-fmt JSON vs baseline allocating + write!
    let ds_raw: Vec<u8> = (0..512u16)
        .map(|i| (i.wrapping_mul(31) ^ 0x5A) as u8)
        .collect();
    let ds_hex_ref = encode_hex_bytes(&ds_raw);
    let mut ds_ch = ServiceChannel::new(42);
    let mut ds_pol = ServiceRestartPolicy::new(3);
    ds_pol.on_manual_start().unwrap();
    ds_ch.enqueue_request_slice(77, b"ping").unwrap();
    ds_ch.commit_in_flight(77);
    let mut ds_hex_buf = String::with_capacity(1024);
    let mut ds_dec_buf = Vec::with_capacity(512);
    let mut ds_js_buf = String::with_capacity(256);

    let (_, alloc_1a) = measure_allocs(|| {
        let h = encode_hex_bytes(black_box(&ds_raw));
        let d = decode_hex_bytes(black_box(&ds_hex_ref), 512).unwrap();
        let mut js = String::new();
        let _ = write!(
            js,
            "{{\"instance_id\":{},\"state\":\"{}\",\"pending\":{},\"in_flight\":{},\"completed\":{},\"requests_handled\":{},\"restarts\":{},\"faults\":{}}}",
            ds_ch.instance_id(),
            ds_pol.state.as_str(),
            ds_ch.pending_len(),
            ds_ch.in_flight_id().unwrap(),
            0usize,
            ds_ch.requests_handled(),
            ds_pol.restarts,
            ds_pol.faults,
        );
        (h.len() + d.len() + js.len()) as u64
    });
    let (_, alloc_1b) = measure_allocs(|| {
        encode_hex_bytes_into(black_box(&ds_raw), &mut ds_hex_buf);
        decode_hex_bytes_into(black_box(&ds_hex_ref), 512, &mut ds_dec_buf).unwrap();
        ds_ch.write_status_json_into(&ds_pol, &mut ds_js_buf);
        (ds_hex_buf.len() + ds_dec_buf.len() + ds_js_buf.len()) as u64
    });
    let (a1, b1, sp1, _, _) = measure_paired_abab(
        ROUNDS,
        1500,
        || {
            let h = encode_hex_bytes(black_box(&ds_raw));
            let d = decode_hex_bytes(black_box(&ds_hex_ref), 512).unwrap();
            let mut js = String::new();
            let _ = write!(
                js,
                "{{\"instance_id\":{},\"state\":\"{}\",\"pending\":{},\"in_flight\":{},\"completed\":{},\"requests_handled\":{},\"restarts\":{},\"faults\":{}}}",
                ds_ch.instance_id(),
                ds_pol.state.as_str(),
                ds_ch.pending_len(),
                ds_ch.in_flight_id().unwrap(),
                0usize,
                ds_ch.requests_handled(),
                ds_pol.restarts,
                ds_pol.faults,
            );
            (h.len() + d.len() + js.len()) as u64
        },
        || {
            encode_hex_bytes_into(black_box(&ds_raw), &mut ds_hex_buf);
            decode_hex_bytes_into(black_box(&ds_hex_ref), 512, &mut ds_dec_buf).unwrap();
            ds_ch.write_status_json_into(&ds_pol, &mut ds_js_buf);
            (ds_hex_buf.len() + ds_dec_buf.len() + ds_js_buf.len()) as u64
        },
    );

    // 2. source_store/frozen: self-hosted 64-unit invocation_into_with_scratch (cached core check) vs invocations
    let (mut fdisk, fpin) = build_self_hosted_frozen_volume(64, 16);
    let fvol = run_fut(Volume::open(&mut fdisk, fpin)).unwrap().unwrap();
    let LoadedFrozen { plan: fplan, .. } = run_fut(fvol.load(&mut fdisk, [0xaa; 32])).unwrap();
    let mut finv = Invocation {
        args: Vec::with_capacity(64),
        env: Vec::with_capacity(16),
        output: String::with_capacity(64),
    };
    let mut finv_sc = InvocationScratch::new();
    for i in 0..fplan.unit_count() {
        fplan.invocation_into_with_scratch(i, NativeLayout::Standalone, &mut finv, &mut finv_sc);
    }
    let (_, alloc_2a) = measure_allocs(|| {
        let mut s = 0u64;
        for inv in fplan.invocations(NativeLayout::Standalone) {
            s = s.wrapping_add(inv.args.len() as u64 + inv.output.len() as u64);
        }
        s
    });
    let (_, alloc_2b) = measure_allocs(|| {
        let mut s = 0u64;
        for i in 0..fplan.unit_count() {
            fplan.invocation_into_with_scratch(
                i,
                NativeLayout::Standalone,
                &mut finv,
                &mut finv_sc,
            );
            s = s.wrapping_add(finv.args.len() as u64 + finv.output.len() as u64);
        }
        s
    });
    let (a2, b2, sp2, _, _) = measure_paired_abab(
        ROUNDS,
        300,
        || {
            let mut s = 0u64;
            for inv in black_box(&fplan).invocations(NativeLayout::Standalone) {
                s = s.wrapping_add(inv.args.len() as u64 + inv.output.len() as u64);
            }
            s
        },
        || {
            let mut s = 0u64;
            let p = black_box(&fplan);
            for i in 0..p.unit_count() {
                p.invocation_into_with_scratch(
                    i,
                    NativeLayout::Standalone,
                    &mut finv,
                    &mut finv_sc,
                );
                s = s.wrapping_add(finv.args.len() as u64 + finv.output.len() as u64);
            }
            s
        },
    );

    // 3. focus_contract: 24-window colliding dock tasks + window_group_into + snapshot_into vs allocating
    let mut focus = ShellFocusState::new();
    for i in 0..24 {
        let r = focus.start_run(
            format!("app.{i}"),
            format!("DesktopApp {i}"),
            1,
            false,
            AppCapabilities::default(),
        );
        focus
            .map_window(
                r,
                0,
                WindowKind::Normal,
                ModalScope::None,
                false,
                false,
                None,
            )
            .unwrap();
    }
    let v2_wins: Vec<V2WindowEntry> = (0..24u64)
        .map(|i| V2WindowEntry {
            host_id: HostWindowId(i + 1),
            session_id: (i % 6) + 1,
            run_id: RunId((i % 6) + 1),
            parent_host_id: None,
            kind: WindowKind::Normal,
            modal_scope: ModalScope::None,
            app_label: format!("Browser{}", i % 4),
            title: format!("LongDocumentTitleNumber_{}", i % 4),
            hidden: false,
        })
        .collect();
    let mut fsnap = FocusSnapshot::default();
    let mut ft_buf = Vec::with_capacity(32);
    let mut fg_buf = Vec::with_capacity(32);
    focus.snapshot_into(7, &mut fsnap);
    build_v2_dock_tasks_into(&v2_wins, Some(HostWindowId(1)), 12, &mut ft_buf);
    window_group_into(&v2_wins, HostWindowId(1), &mut fg_buf);

    let (_, alloc_3a) = measure_allocs(|| {
        let s = focus.snapshot(7);
        let t = build_v2_dock_tasks(black_box(&v2_wins), Some(HostWindowId(1)), 12);
        let g = window_group(black_box(&v2_wins), HostWindowId(1));
        (s.focus_gen + t.len() as u64 + g.len() as u64)
            + t.iter().map(|x| x.dock_label.len() as u64).sum::<u64>()
    });
    let (_, alloc_3b) = measure_allocs(|| {
        focus.snapshot_into(7, &mut fsnap);
        build_v2_dock_tasks_into(black_box(&v2_wins), Some(HostWindowId(1)), 12, &mut ft_buf);
        window_group_into(black_box(&v2_wins), HostWindowId(1), &mut fg_buf);
        (fsnap.focus_gen + ft_buf.len() as u64 + fg_buf.len() as u64)
            + ft_buf
                .iter()
                .map(|x| x.dock_label.len() as u64)
                .sum::<u64>()
    });
    let (a3, b3, sp3, _, _) = measure_paired_abab(
        ROUNDS,
        1000,
        || {
            let s = focus.snapshot(7);
            let t = build_v2_dock_tasks(black_box(&v2_wins), Some(HostWindowId(1)), 12);
            let g = window_group(black_box(&v2_wins), HostWindowId(1));
            (s.focus_gen + t.len() as u64 + g.len() as u64)
                + t.iter().map(|x| x.dock_label.len() as u64).sum::<u64>()
        },
        || {
            focus.snapshot_into(7, &mut fsnap);
            build_v2_dock_tasks_into(black_box(&v2_wins), Some(HostWindowId(1)), 12, &mut ft_buf);
            window_group_into(black_box(&v2_wins), HostWindowId(1), &mut fg_buf);
            (fsnap.focus_gen + ft_buf.len() as u64 + fg_buf.len() as u64)
                + ft_buf
                    .iter()
                    .map(|x| x.dock_label.len() as u64)
                    .sum::<u64>()
        },
    );

    // 4. service_supervisor: O(N) shutdown order + decode_into + export_policy_overlay_into vs pre-Pass-3 sort + allocating
    let specs_32 = make_multi_tier_specs(32);
    let sdag = ServiceDag::build(&specs_32).unwrap();
    let ssup = ServiceSupervisor::from_specs(&specs_32).unwrap();
    let sp_bytes = ssup.encode_policy();
    let mut s_sd_buf = Vec::with_capacity(32);
    let mut s_ov_buf = SupervisorPolicyOverlay::default();
    let mut s_exp_buf = SupervisorPolicyOverlay::default();
    sdag.compute_shutdown_order_into(&mut s_sd_buf);
    s_ov_buf.decode_into(&sp_bytes).unwrap();
    ssup.export_policy_overlay_into(&mut s_exp_buf);
    let ordered_specs_ref = sdag.ordered_specs();
    let waves_ref = sdag.compute_startup_waves();
    let mut wave_of_ordered = vec![0usize; ordered_specs_ref.len()];
    for (w_idx, wave) in waves_ref.iter().enumerate() {
        for &sid in wave {
            if let Some(pos) = ordered_specs_ref.iter().position(|s| s.id == sid) {
                wave_of_ordered[pos] = w_idx;
            }
        }
    }

    let (_, alloc_4a) = measure_allocs(|| {
        let mut scratch: Vec<(usize, ServiceTier, ServiceId)> = ordered_specs_ref
            .iter()
            .enumerate()
            .map(|(i, s)| (wave_of_ordered[i], s.tier, s.id))
            .collect();
        scratch.sort_unstable_by_key(|&(w, t, id)| {
            (
                std::cmp::Reverse(w),
                std::cmp::Reverse(t),
                std::cmp::Reverse(id),
            )
        });
        let sd: Vec<ServiceId> = scratch.into_iter().map(|(_, _, id)| id).collect();
        let dec = SupervisorPolicyOverlay::decode(black_box(&sp_bytes)).unwrap();
        let exp = ssup.export_policy_overlay();
        (sd.len() + dec.overrides.len() + exp.overrides.len()) as u64 + u64::from(sd[0].0)
    });
    let (_, alloc_4b) = measure_allocs(|| {
        sdag.compute_shutdown_order_into(&mut s_sd_buf);
        s_ov_buf.decode_into(black_box(&sp_bytes)).unwrap();
        ssup.export_policy_overlay_into(&mut s_exp_buf);
        (s_sd_buf.len() + s_ov_buf.overrides.len() + s_exp_buf.overrides.len()) as u64
            + u64::from(s_sd_buf[0].0)
    });
    let (a4, b4, sp4, _, _) = measure_paired_abab(
        ROUNDS,
        1500,
        || {
            let mut scratch: Vec<(usize, ServiceTier, ServiceId)> = ordered_specs_ref
                .iter()
                .enumerate()
                .map(|(i, s)| (wave_of_ordered[i], s.tier, s.id))
                .collect();
            scratch.sort_unstable_by_key(|&(w, t, id)| {
                (
                    std::cmp::Reverse(w),
                    std::cmp::Reverse(t),
                    std::cmp::Reverse(id),
                )
            });
            let sd: Vec<ServiceId> = scratch.into_iter().map(|(_, _, id)| id).collect();
            let dec = SupervisorPolicyOverlay::decode(black_box(&sp_bytes)).unwrap();
            let exp = ssup.export_policy_overlay();
            (sd.len() + dec.overrides.len() + exp.overrides.len()) as u64 + u64::from(sd[0].0)
        },
        || {
            sdag.compute_shutdown_order_into(&mut s_sd_buf);
            s_ov_buf.decode_into(black_box(&sp_bytes)).unwrap();
            ssup.export_policy_overlay_into(&mut s_exp_buf);
            (s_sd_buf.len() + s_ov_buf.overrides.len() + s_exp_buf.overrides.len()) as u64
                + u64::from(s_sd_buf[0].0)
        },
    );

    // 5. warm_handoff_quiesce: zero-alloc reset_in_place + execute_in_place + reconcile_on_boot_into vs allocating
    let q_spec = make_quiesce_spec(32);
    let mut q_plan = WarmHandoffQuiescePlan::new(q_spec.clone()).unwrap();
    let mut q_zbe = ZeroAllocQuiesceBackend::new();
    let mut q_lbe = LegacyQuiesceBackend {
        wrong_guest_count: false,
        unparked_ap: false,
    };
    let mut q_led_a = WarmHandoffLedger::new();
    let mut q_led_b = WarmHandoffLedger::new();
    let mut q_enc = Vec::with_capacity(4096);
    let mut q_rep = QuiesceCompletionReport::default();
    let mut q_rb = RollbackReport::default();
    let mut q_diag = String::with_capacity(128);
    for _ in 0..18 {
        q_plan.reset_in_place();
        q_zbe.pci_halted_seen = 0;
        q_plan
            .execute_in_place(
                &mut q_zbe,
                &mut q_led_b,
                9_000,
                &mut q_enc,
                &mut q_rep,
                &mut q_rb,
            )
            .unwrap();
        let _ =
            q_led_b.reconcile_on_boot_into(q_spec.target_kernel_sha256, 40_000, false, &mut q_diag);
    }
    let (_, alloc_5a) = measure_allocs(|| {
        let rep =
            execute_quiesce_sequence(black_box(q_spec.clone()), &mut q_lbe, &mut q_led_a, 9_000)
                .unwrap();
        let _ = q_led_a.reconcile_on_boot(q_spec.target_kernel_sha256, 40_000, false);
        (rep.parked_aps + rep.pci_devices_halted + rep.completed_phases.len()) as u64
    });
    let (_, alloc_5b) = measure_allocs(|| {
        q_plan.reset_in_place();
        q_zbe.pci_halted_seen = 0;
        q_plan
            .execute_in_place(
                &mut q_zbe,
                &mut q_led_b,
                9_000,
                &mut q_enc,
                &mut q_rep,
                &mut q_rb,
            )
            .unwrap();
        let _ =
            q_led_b.reconcile_on_boot_into(q_spec.target_kernel_sha256, 40_000, false, &mut q_diag);
        (q_rep.parked_aps + q_rep.pci_devices_halted + q_rep.completed_phases.len()) as u64
    });
    let (a5, b5, sp5, _, _) = measure_paired_abab(
        ROUNDS,
        400,
        || {
            let rep = execute_quiesce_sequence(
                black_box(q_spec.clone()),
                &mut q_lbe,
                &mut q_led_a,
                9_000,
            )
            .unwrap();
            let _ = q_led_a.reconcile_on_boot(q_spec.target_kernel_sha256, 40_000, false);
            (rep.parked_aps + rep.pci_devices_halted + rep.completed_phases.len()) as u64
        },
        || {
            q_plan.reset_in_place();
            q_zbe.pci_halted_seen = 0;
            q_plan
                .execute_in_place(
                    &mut q_zbe,
                    &mut q_led_b,
                    9_000,
                    &mut q_enc,
                    &mut q_rep,
                    &mut q_rb,
                )
                .unwrap();
            let _ = q_led_b.reconcile_on_boot_into(
                q_spec.target_kernel_sha256,
                40_000,
                false,
                &mut q_diag,
            );
            (q_rep.parked_aps + q_rep.pci_devices_halted + q_rep.completed_phases.len()) as u64
        },
    );

    // 6. driver_sdk: verify_store_blob_full + record_runtime_receipt_str + decode_into vs full decode + alloc receipt
    let mut dr_a = DriverRegistry::new();
    let mut dr_b = DriverRegistry::new();
    for i in 0u8..8 {
        let m = make_driver_manifest(&format!("drv-{i}"), 1, i);
        dr_a.record_trial_str(&m, true, true, None, "ok").unwrap();
        dr_a.install(m.clone(), true).unwrap();
        dr_b.record_trial_str(&m, true, true, None, "ok").unwrap();
        dr_b.install(m, true).unwrap();
    }
    let dm0 = make_driver_manifest("drv-0", 1, 0);
    for _ in 0..MAX_DRIVER_RECEIPTS {
        dr_a.record_runtime_receipt_str("fault_recovery", &dm0, true, None, "recovered_cleanly");
        dr_b.record_runtime_receipt_str("fault_recovery", &dm0, true, None, "recovered_cleanly");
    }
    let dr_blob = dr_b.encode().unwrap();
    let mut dr_dec = DriverRegistry::new();
    dr_dec.decode_into(&dr_blob).unwrap();

    let (_, alloc_6a) = measure_allocs(|| {
        let g = DriverRegistry::decode(black_box(&dr_blob))
            .unwrap()
            .generation();
        dr_a.record_runtime_receipt(
            "fault_recovery",
            &dm0,
            true,
            None,
            String::from("recovered_cleanly"),
        );
        let d2 = DriverRegistry::decode(black_box(&dr_blob)).unwrap();
        g + d2.receipts().len() as u64
    });
    let (_, alloc_6b) = measure_allocs(|| {
        let g = DriverRegistry::verify_store_blob_full(black_box(&dr_blob)).unwrap();
        dr_b.record_runtime_receipt_str("fault_recovery", &dm0, true, None, "recovered_cleanly");
        dr_dec.decode_into(black_box(&dr_blob)).unwrap();
        g + dr_dec.receipts().len() as u64
    });
    let (a6, b6, sp6, _, _) = measure_paired_abab(
        ROUNDS,
        200,
        || {
            let g = DriverRegistry::decode(black_box(&dr_blob))
                .unwrap()
                .generation();
            dr_a.record_runtime_receipt(
                "fault_recovery",
                &dm0,
                true,
                None,
                String::from("recovered_cleanly"),
            );
            let d2 = DriverRegistry::decode(black_box(&dr_blob)).unwrap();
            g + d2.receipts().len() as u64
        },
        || {
            let g = DriverRegistry::verify_store_blob_full(black_box(&dr_blob)).unwrap();
            dr_b.record_runtime_receipt_str(
                "fault_recovery",
                &dm0,
                true,
                None,
                "recovered_cleanly",
            );
            dr_dec.decode_into(black_box(&dr_blob)).unwrap();
            g + dr_dec.receipts().len() as u64
        },
    );

    // 7. package_update_policy: 48-pkg begin_transaction_ref + incremental commit + encode/decode_into vs allocating
    let mut pm_a = PackageTxManager::new(32 * 1024 * 1024);
    let mut pm_b = PackageTxManager::new(32 * 1024 * 1024);
    for idx in 0u8..48 {
        let name = format!("pkg-{idx:02}");
        let d = [idx + 1; 32];
        let l = LayerDigest([idx + 0x50; 32]);
        for pm in [&mut pm_a, &mut pm_b] {
            let tx = pm
                .begin_transaction(
                    BeginTxRequest {
                        canonical_id: name.clone(),
                        target_version: SemVer::new(1, 0, 0),
                        source: PackageSource::NativeCranOs,
                        expected_sha256: d,
                        target_layer: Some(l),
                        allow_owner_downgrade: false,
                    },
                    10,
                )
                .unwrap();
            pm.resolve_artifact(tx, false, 64 * 1024, 10).unwrap();
            pm.verify_digest_and_signature(tx, d, true).unwrap();
            pm.stage_artifact(tx, true).unwrap();
            pm.run_health_check(tx, true).unwrap();
            pm.commit(tx, 12).unwrap();
        }
    }
    let pm_d = [1u8; 32];
    let pm_l = LayerDigest([0x50u8; 32]);
    let mut pm_enc_b = Vec::with_capacity(16 * 1024);
    let mut pm_snap_b = PackageLedgerSnapshot::default();
    pm_b.encode_ledger_into(&mut pm_enc_b).unwrap();
    decode_ledger_into(&pm_enc_b, &mut pm_snap_b).unwrap();
    // Warm tx_name_pool on pm_b
    {
        let tx = pm_b
            .begin_transaction_ref(
                BeginTxRequestRef {
                    canonical_id: "pkg-00",
                    target_version: SemVer::new(1, 0, 0),
                    source: PackageSource::NativeCranOs,
                    expected_sha256: pm_d,
                    target_layer: Some(pm_l),
                    allow_owner_downgrade: true,
                },
                50,
            )
            .unwrap();
        pm_b.resolve_artifact(tx, true, 64 * 1024, 50).unwrap();
        pm_b.verify_digest_and_signature(tx, pm_d, true).unwrap();
        pm_b.stage_artifact(tx, true).unwrap();
        pm_b.run_health_check(tx, true).unwrap();
        pm_b.commit(tx, 52).unwrap();
    }

    let (_, alloc_7a) = measure_allocs(|| {
        let tx = pm_a
            .begin_transaction(
                BeginTxRequest {
                    canonical_id: String::from("pkg-00"),
                    target_version: SemVer::new(1, 0, 0),
                    source: PackageSource::NativeCranOs,
                    expected_sha256: black_box(pm_d),
                    target_layer: Some(pm_l),
                    allow_owner_downgrade: true,
                },
                100,
            )
            .unwrap();
        pm_a.resolve_artifact(tx, true, 64 * 1024, 100).unwrap();
        pm_a.verify_digest_and_signature(tx, pm_d, true).unwrap();
        pm_a.stage_artifact(tx, true).unwrap();
        pm_a.run_health_check(tx, true).unwrap();
        let rev = pm_a.commit(tx, 102).unwrap();
        let snap = pm_a.snapshot();
        let bin = encode_ledger(&snap).unwrap();
        let dec = decode_ledger(&bin).unwrap();
        rev.size_bytes + dec.installed.len() as u64 + bin.len() as u64
    });
    let (_, alloc_7b) = measure_allocs(|| {
        let tx = pm_b
            .begin_transaction_ref(
                BeginTxRequestRef {
                    canonical_id: "pkg-00",
                    target_version: SemVer::new(1, 0, 0),
                    source: PackageSource::NativeCranOs,
                    expected_sha256: black_box(pm_d),
                    target_layer: Some(pm_l),
                    allow_owner_downgrade: true,
                },
                100,
            )
            .unwrap();
        pm_b.resolve_artifact(tx, true, 64 * 1024, 100).unwrap();
        pm_b.verify_digest_and_signature(tx, pm_d, true).unwrap();
        pm_b.stage_artifact(tx, true).unwrap();
        pm_b.run_health_check(tx, true).unwrap();
        let rev = pm_b.commit(tx, 102).unwrap();
        pm_b.encode_ledger_into(&mut pm_enc_b).unwrap();
        decode_ledger_into(&pm_enc_b, &mut pm_snap_b).unwrap();
        rev.size_bytes + pm_snap_b.installed.len() as u64 + pm_enc_b.len() as u64
    });
    let (a7, b7, sp7, _, _) = measure_paired_abab(
        ROUNDS,
        200,
        || {
            let tx = pm_a
                .begin_transaction(
                    BeginTxRequest {
                        canonical_id: String::from("pkg-00"),
                        target_version: SemVer::new(1, 0, 0),
                        source: PackageSource::NativeCranOs,
                        expected_sha256: black_box(pm_d),
                        target_layer: Some(pm_l),
                        allow_owner_downgrade: true,
                    },
                    100,
                )
                .unwrap();
            pm_a.resolve_artifact(tx, true, 64 * 1024, 100).unwrap();
            pm_a.verify_digest_and_signature(tx, pm_d, true).unwrap();
            pm_a.stage_artifact(tx, true).unwrap();
            pm_a.run_health_check(tx, true).unwrap();
            let rev = pm_a.commit(tx, 102).unwrap();
            let snap = pm_a.snapshot();
            let bin = encode_ledger(&snap).unwrap();
            let dec = decode_ledger(&bin).unwrap();
            rev.size_bytes + dec.installed.len() as u64 + bin.len() as u64
        },
        || {
            let tx = pm_b
                .begin_transaction_ref(
                    BeginTxRequestRef {
                        canonical_id: "pkg-00",
                        target_version: SemVer::new(1, 0, 0),
                        source: PackageSource::NativeCranOs,
                        expected_sha256: black_box(pm_d),
                        target_layer: Some(pm_l),
                        allow_owner_downgrade: true,
                    },
                    100,
                )
                .unwrap();
            pm_b.resolve_artifact(tx, true, 64 * 1024, 100).unwrap();
            pm_b.verify_digest_and_signature(tx, pm_d, true).unwrap();
            pm_b.stage_artifact(tx, true).unwrap();
            pm_b.run_health_check(tx, true).unwrap();
            let rev = pm_b.commit(tx, 102).unwrap();
            pm_b.encode_ledger_into(&mut pm_enc_b).unwrap();
            decode_ledger_into(&pm_enc_b, &mut pm_snap_b).unwrap();
            rev.size_bytes + pm_snap_b.installed.len() as u64 + pm_enc_b.len() as u64
        },
    );

    // 8. toolchain_bootstrap: 64-receipt encode_into + verify_and_stage_candidate_into vs allocating + full verify_integrity
    let (tc_seed, tc_chain) = make_bootstrap_chain(0x73, 16);
    let tc_rec = ToolchainRecord::from_recovery_seed(&tc_seed).unwrap();
    let mut tc_a = ToolchainBootstrapStore::with_recovery(tc_rec.clone(), 1).unwrap();
    let mut tc_b = ToolchainBootstrapStore::with_recovery(tc_rec, 1).unwrap();
    let mut tc_verdict = EquivalenceVerdict::default();
    let mut tc_enc_b = Vec::with_capacity(16 * 1024);
    for i in 0..(MAX_TC_RECEIPTS as u64 + 4) {
        let (va, _) = tc_a.verify_and_stage_candidate(&tc_chain, 10 + i).unwrap();
        tc_a.promote_candidate(va.candidate_provenance_hash, 20 + i)
            .unwrap();
        tc_b.verify_and_stage_candidate_into(&tc_chain, 10 + i, &mut tc_verdict)
            .unwrap();
        tc_b.promote_candidate(tc_verdict.candidate_provenance_hash, 20 + i)
            .unwrap();
    }
    tc_b.encode_into(&mut tc_enc_b).unwrap();

    let (_, alloc_8a) = measure_allocs(|| {
        let (v, _) = tc_a
            .verify_and_stage_candidate(black_box(&tc_chain), 999)
            .unwrap();
        tc_a.rollback("bench", 1000).unwrap();
        tc_a.verify_integrity().unwrap();
        let bin = tc_a.encode().unwrap();
        (v.differential_case_count as u64) + (bin.len() as u64)
    });
    let (_, alloc_8b) = measure_allocs(|| {
        tc_b.verify_and_stage_candidate_into(black_box(&tc_chain), 999, &mut tc_verdict)
            .unwrap();
        tc_b.rollback("bench", 1000).unwrap();
        tc_b.encode_into(&mut tc_enc_b).unwrap();
        (tc_verdict.differential_case_count as u64) + (tc_enc_b.len() as u64)
    });
    let (a8, b8, sp8, _, _) = measure_paired_abab(
        ROUNDS,
        150,
        || {
            let (v, _) = tc_a
                .verify_and_stage_candidate(black_box(&tc_chain), 999)
                .unwrap();
            tc_a.rollback("bench", 1000).unwrap();
            tc_a.verify_integrity().unwrap();
            let bin = tc_a.encode().unwrap();
            (v.differential_case_count as u64) + (bin.len() as u64)
        },
        || {
            tc_b.verify_and_stage_candidate_into(black_box(&tc_chain), 999, &mut tc_verdict)
                .unwrap();
            tc_b.rollback("bench", 1000).unwrap();
            tc_b.encode_into(&mut tc_enc_b).unwrap();
            (tc_verdict.differential_case_count as u64) + (tc_enc_b.len() as u64)
        },
    );

    println!(
        "\n=== Stream 352 Paired ABAB (--release) Benchmark Summary ===\n\
         1. driver_service (hex+LUT+json):       {a1:8.0} ns ({alloc_1a:?}) -> {b1:8.0} ns ({alloc_1b:?}) | {sp1:.2}x\n\
         2. source_store/frozen (64u inv):       {a2:8.0} ns ({alloc_2a:?}) -> {b2:8.0} ns ({alloc_2b:?}) | {sp2:.2}x\n\
         3. focus_contract (24w dock+snap+grp):  {a3:8.0} ns ({alloc_3a:?}) -> {b3:8.0} ns ({alloc_3b:?}) | {sp3:.2}x\n\
         4. service_supervisor (32s sd+ov+dec):  {a4:8.0} ns ({alloc_4a:?}) -> {b4:8.0} ns ({alloc_4b:?}) | {sp4:.2}x\n\
         5. warm_handoff_quiesce (32c in-place): {a5:8.0} ns ({alloc_5a:?}) -> {b5:8.0} ns ({alloc_5b:?}) | {sp5:.2}x\n\
         6. driver_sdk (verify+receipt+dec):     {a6:8.0} ns ({alloc_6a:?}) -> {b6:8.0} ns ({alloc_6b:?}) | {sp6:.2}x\n\
         7. package_update_policy (48p tx+led):  {a7:8.0} ns ({alloc_7a:?}) -> {b7:8.0} ns ({alloc_7b:?}) | {sp7:.2}x\n\
         8. toolchain_bootstrap (64r stg+enc):   {a8:8.0} ns ({alloc_8a:?}) -> {b8:8.0} ns ({alloc_8b:?}) | {sp8:.2}x"
    );

    assert_eq!(alloc_1b, (0, 0, 0));
    assert_eq!(alloc_2b, (0, 0, 0));
    assert_eq!(alloc_3b, (0, 0, 0));
    assert_eq!(alloc_4b, (0, 0, 0));
    assert_eq!(alloc_5b, (0, 0, 0));
    assert_eq!(alloc_6b, (0, 0, 0));
    assert_eq!(alloc_7b, (0, 0, 0));
    assert_eq!(alloc_8b, (0, 0, 0));
    // Also verify debug build completes cleanly; enforce >1.0x latency speedups in --release.
    #[cfg(not(debug_assertions))]
    {
        assert!(sp1 > 1.0 && sp2 > 1.0 && sp3 > 1.0 && sp4 > 1.0);
        assert!(sp5 > 1.0 && sp6 > 1.0 && sp7 > 1.0 && sp8 > 1.0);
    }
    #[cfg(debug_assertions)]
    {
        let _ = (sp1, sp2, sp3, sp4, sp5, sp6, sp7, sp8);
    }
}
