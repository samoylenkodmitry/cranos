use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::fmt::Write as _;
use core::hint::black_box;
use std::alloc::System;
use std::time::Instant;

use cranos_runtime::app_model::{
    AppBackend, AppRecord, AppSource, CatalogIndex, ContainerProfile, ContainerTarget,
    ResolvedLinuxPlacement, ResolvedWindowsPlacement, add_app_to_container, install_target,
    resolve_linux_placement, resolve_windows_placement, resolve_wine_placement,
};
use cranos_runtime::clipboard::ClipboardPolicy;
use cranos_runtime::driver_sdk::{
    DRIVER_ABI_VERSION, DeviceMatch, DriverCapability, DriverLaunchMode, DriverManifest,
    DriverPolicyError, DriverRegistry, DriverStoreIo, persist_registry_to_with_scratch,
    restore_registry_from,
};
use cranos_runtime::gpu_driver_sdk::{
    BAR0_PMC_BOOT_0, BarWindow, FirmwareCapFlags, GPU_DRIVER_ABI_VERSION, GpuBarIndex,
    GpuBarPolicy, GpuDriverHarness, GpuDriverId, GpuDriverManifest, GpuDriverRegistry,
    GpuDriverTelemetry, GpuFaultReason, GpuSdkError, GpuSdkProbeSummary, MAX_BAR_WINDOWS,
    MAX_BAR0_SIZE, MAX_DRIVER_RECEIPTS, MAX_FIRMWARE_ALLOWED_OPCODES, RPC_OP_PRIVILEGED_BASE,
    RPC_OP_QUERY_CAPS, SimulatedGpuDevice, run_adversarial_and_recovery_probe,
};
use cranos_runtime::iommu_domain::{DRIVER_DMA_IOVA_BASE, DRIVER_PCI_DOMID};
use cranos_runtime::linux_app::{Entry, parse as parse_linux_cfg};
use cranos_runtime::net_driver_sdk::{
    DEFAULT_MTU, IommuDomainToken, MediatedNicHost, NetDriverSelftestSummary, NetPciTarget,
    NicHostTelemetry, build_net_driver_manifest, run_kernel_selftest as run_net_selftest,
};
use cranos_runtime::render::Backend;
use cranos_runtime::system_config::{LaunchPersistence, SystemConfig};
use cranos_runtime::vfs_bridge::{ContainerMount, MAX_CONTAINER_MOUNTS, MountMode};
use cranos_runtime::warm_handoff::PhysRange;
use cranos_runtime::warm_handoff_quiesce::{
    ApParkState, BareMetalHandoffRegions, BareMetalQuiesceSpec, BootReceiptReconciliation,
    BorrowedWarmReceipt, GuestWorkloadState, MAX_ONLINE_CPUS, MAX_QUIESCE_DEVICES,
    MAX_TARGET_SLOT_LEN, PciDeviceKind, PciDeviceQuiesceRecord, PersistentFlushReceipt,
    QuiesceBackend, QuiesceCompletionReport, QuiescePhase, RollbackReport,
    WARM_LEDGER_RING_CAPACITY, WarmHandoffLedger, WarmHandoffOutcome, WarmHandoffQuiescePlan,
    WarmHandoffReceipt, execute_quiesce_sequence, run_selftest as run_warm_selftest,
};

struct CountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING.try_with(|flag| {
            if flag.get() {
                let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING.try_with(|flag| {
            if flag.get() {
                let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = COUNTING.try_with(|flag| {
            if flag.get() {
                let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    // Touch TLS cells before enabling COUNTING so first-use thread-local init never perturbs counts.
    COUNTING.with(|c| c.set(false));
    ALLOCS.with(|a| a.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    COUNTING.with(|c| c.set(true));
    let out = f();
    COUNTING.with(|c| c.set(false));
    (out, ALLOCS.with(Cell::get), ALLOC_BYTES.with(Cell::get))
}

#[derive(Clone, Copy)]
struct PairedResult {
    ns_per_op_a: f64,
    ns_per_op_b: f64,
    allocs_a: usize,
    allocs_b: usize,
    bytes_a: usize,
    bytes_b: usize,
}

impl PairedResult {
    fn speedup(self) -> f64 {
        self.ns_per_op_a / self.ns_per_op_b.max(0.01)
    }
}

fn paired_abab(
    iters: usize,
    mut bench_a: impl FnMut(usize) -> u64,
    mut bench_b: impl FnMut(usize) -> u64,
) -> PairedResult {
    // Warm-up passes outside measurement.
    let warm = (iters / 8).clamp(8, 256);
    let mut chk_a = 0u64;
    let mut chk_b = 0u64;
    for i in 0..warm {
        chk_a ^= bench_a(i);
        chk_b ^= bench_b(i);
    }
    black_box(chk_a ^ chk_b);

    let half = iters / 2;
    let (_, allocs_a_warmup, bytes_a_warmup) = measure_allocs(|| bench_a(warm));
    let (_, allocs_b_warmup, bytes_b_warmup) = measure_allocs(|| bench_b(warm));
    let _ = (
        allocs_a_warmup,
        allocs_b_warmup,
        bytes_a_warmup,
        bytes_b_warmup,
    );

    // Phase A1
    let (_, allocs_a1, bytes_a1) = measure_allocs(|| {
        let t0 = Instant::now();
        let mut s = 0u64;
        for i in 0..half {
            s ^= bench_a(i);
        }
        black_box(s);
        t0.elapsed().as_nanos()
    });
    let t0 = Instant::now();
    let mut s_a1 = 0u64;
    for i in 0..half {
        s_a1 ^= bench_a(i);
    }
    let dt_a1 = t0.elapsed().as_nanos();

    // Phase B1
    let (_, allocs_b1, bytes_b1) = measure_allocs(|| {
        let mut s = 0u64;
        for i in 0..half {
            s ^= bench_b(i);
        }
        black_box(s);
    });
    let t1 = Instant::now();
    let mut s_b1 = 0u64;
    for i in 0..half {
        s_b1 ^= bench_b(i);
    }
    let dt_b1 = t1.elapsed().as_nanos();

    // Phase B2
    let t2 = Instant::now();
    let mut s_b2 = 0u64;
    for i in half..iters {
        s_b2 ^= bench_b(i);
    }
    let dt_b2 = t2.elapsed().as_nanos();

    // Phase A2
    let t3 = Instant::now();
    let mut s_a2 = 0u64;
    for i in half..iters {
        s_a2 ^= bench_a(i);
    }
    let dt_a2 = t3.elapsed().as_nanos();

    assert_eq!(s_a1, s_b1, "checksum mismatch half 1");
    assert_eq!(s_a2, s_b2, "checksum mismatch half 2");
    black_box(dt_a1 ^ dt_b1 ^ dt_b2 ^ dt_a2);

    PairedResult {
        ns_per_op_a: (dt_a1 + dt_a2) as f64 / iters as f64,
        ns_per_op_b: (dt_b1 + dt_b2) as f64 / iters as f64,
        allocs_a: allocs_a1,
        allocs_b: allocs_b1,
        bytes_a: bytes_a1,
        bytes_b: bytes_b1,
    }
}

fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    // 4-lane word checksum touches every byte without a serial per-byte multiply bottleneck.
    let (chunks, rem) = bytes.as_chunks::<8>();
    let mut a = 0x9e37_79b9_7f4a_7c15u64 ^ (bytes.len() as u64);
    let mut b = 0xc2b2_ae3d_27d4_eb4fu64;
    let mut c = 0x1656_67b1_9e37_79f9u64;
    let mut d = 0x85eb_ca77_c2b2_ae63u64;
    let (quads, tail_chunks) = chunks.as_chunks::<4>();
    for q in quads {
        a = a.rotate_left(13) ^ u64::from_le_bytes(q[0]);
        b = b.rotate_left(17) ^ u64::from_le_bytes(q[1]);
        c = c.rotate_left(19) ^ u64::from_le_bytes(q[2]);
        d = d.rotate_left(23) ^ u64::from_le_bytes(q[3]);
    }
    for w in tail_chunks {
        a = a.rotate_left(11) ^ u64::from_le_bytes(*w);
    }
    for &byte in rem {
        b = b.rotate_left(7) ^ u64::from(byte);
    }
    a ^ b.rotate_left(19) ^ c.rotate_left(37) ^ d.rotate_left(53)
}

fn json_escape_ref(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            0x08 => out.push_str("\\b"),
            0x0C => out.push_str("\\f"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            0x00..=0x1F => out.push_str(&format!("\\u{b:04x}")),
            _ => out.push(b as char),
        }
    }
    out
}

// ================================================================================================
// Shared Fixtures
// ================================================================================================

fn make_profile(id: &str, label: &str, image: &str, shared: bool) -> ContainerProfile {
    ContainerProfile {
        id: String::from(id),
        label: String::from(label),
        image: String::from(image),
        shared,
        share_group: if shared {
            Some(String::from("desktop"))
        } else {
            None
        },
        persistence: LaunchPersistence::Saved,
        home: None,
        home_dir: Some(String::from("/vol0/homes/desktop")),
        mounts: Vec::new(),
        web: true,
        audio: true,
        vfs_ro: false,
        allow_grants: false,
        clipboard_policy: ClipboardPolicy::Manual,
        render: Some(Backend::Venus),
        nvenc: false,
        vrbus: false,
        openvr: None,
        memory_mib: 2048,
        vcpus: 2,
        keep_memory: true,
    }
}

fn make_app(
    id: &str,
    label: &str,
    source: AppSource,
    cmd: &str,
    backend: AppBackend,
    target: ContainerTarget,
) -> AppRecord {
    AppRecord {
        id: String::from(id),
        label: String::from(label),
        source,
        command: String::from(cmd),
        backend,
        container_target: target,
        steam_app_id: None,
        library_root: None,
    }
}

fn sample_entries() -> Vec<Entry> {
    parse_linux_cfg(
        b"desktop firefox+web+audio+render=venus+home=dir:/vol0/homes/firefox Firefox\n\
          desktop code+web+audio+share=work+render=venus+home=dir:/vol0/homes/work VS Code\n\
          winebox wine+web+audio+render=venus+home=dir:/vol0/homes/winebox Wine\n",
    )
    .expect("valid sample catalog")
}

struct MockQuiesceBackend {
    fail_flush: bool,
    fail_halt_once: bool,
    stored_ledger: Option<Vec<u8>>,
}

impl QuiesceBackend for MockQuiesceBackend {
    fn drain_guests(
        &mut self,
        guests: &[GuestWorkloadState],
    ) -> Result<Vec<GuestWorkloadState>, String> {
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
        if self.fail_flush {
            return Ok(PersistentFlushReceipt {
                snapshot_clean: false,
                home_volume_clean: true,
                esp_metadata_clean: true,
                durable_epoch: 5,
            });
        }
        Ok(PersistentFlushReceipt {
            snapshot_clean: true,
            home_volume_clean: true,
            esp_metadata_clean: true,
            durable_epoch: 42,
        })
    }

    fn halt_pci_device(
        &mut self,
        mut dev: PciDeviceQuiesceRecord,
    ) -> Result<PciDeviceQuiesceRecord, String> {
        if self.fail_halt_once {
            self.fail_halt_once = false;
            return Ok(dev);
        }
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
        Ok(vec![ApParkState::Parked; online_cpus.saturating_sub(1)])
    }

    fn arm_watchdog(&mut self, watchdog_present: bool, _timeout_secs: u32) -> Result<bool, String> {
        Ok(watchdog_present)
    }

    fn persist_ledger(&mut self, encoded_ledger: &[u8]) -> Result<(), String> {
        self.stored_ledger = Some(encoded_ledger.to_vec());
        Ok(())
    }
}

fn sample_quiesce_spec() -> BareMetalQuiesceSpec {
    BareMetalQuiesceSpec {
        handoff_id: 1,
        source_kernel_sha256: [0x11; 32],
        target_kernel_sha256: [0x22; 32],
        target_slot: String::from("slot_b"),
        online_cpus: 8,
        iommu_present: true,
        watchdog_present: true,
        watchdog_timeout_secs: 45,
        ap_park_timeout_us: 100_000,
        guests: vec![GuestWorkloadState {
            guest_id: 1,
            label: String::from("gpu-svc"),
            is_gpu_service: true,
            dma_in_flight: true,
            dirty_writes_pending: false,
            paused: false,
        }],
        devices: vec![
            PciDeviceQuiesceRecord::new_active(0, 0x1F, 3, 0x1022, 0x1487, PciDeviceKind::Hda),
            PciDeviceQuiesceRecord::new_active(1, 0, 0, 0x1E0F, 0x0001, PciDeviceKind::Nvme),
        ],
        regions: BareMetalHandoffRegions {
            trampoline: PhysRange::new(0x0010_0000, 4096),
            staged_elf: PhysRange::new(0x0800_0000, 4 << 20),
            boot_info: PhysRange::new(0x0020_0000, 4096),
            framebuffer: Some(PhysRange::new(0xD000_0000, 1920 * 1080 * 4)),
            acpi_nvs: vec![PhysRange::new(0xBFFF_0000, 64 * 1024)],
        },
    }
}

fn sample_driver_manifest(name: &str, rev: u32) -> DriverManifest {
    DriverManifest {
        name: String::from(name),
        abi_version: DRIVER_ABI_VERSION,
        revision: rev,
        rollback_revision: if rev > 1 { Some(rev - 1) } else { None },
        source_sha256: Some([0x33; 32]),
        elf_sha256: [0x77; 32],
        device: DeviceMatch::Sim { device_id: 1 },
        capabilities: vec![DriverCapability::SimDevice {
            device_id: 1,
            max_regs: 8,
            allow_write: true,
        }],
        dma_budget_bytes: 0,
        launch_mode: DriverLaunchMode::Service,
    }
}

struct MockStoreIo {
    bank0: Result<Option<Vec<u8>>, String>,
    bank1: Result<Option<Vec<u8>>, String>,
    writes: Vec<(String, Vec<u8>)>,
}

impl DriverStoreIo for MockStoreIo {
    fn read_bank(&self, path: &str, max_bytes: usize) -> Result<Option<Vec<u8>>, String> {
        let src = if path == "/esp/CRANDRV0.DAT" {
            &self.bank0
        } else {
            &self.bank1
        };
        match src {
            Ok(Some(v)) if v.len() > max_bytes => Err(String::from("too big")),
            other => other.clone(),
        }
    }

    fn write_bank(&mut self, path: &str, data: &[u8]) -> Result<(), String> {
        self.writes.push((String::from(path), data.to_vec()));
        if path == "/esp/CRANDRV0.DAT" {
            self.bank0 = Ok(Some(data.to_vec()));
        } else {
            self.bank1 = Ok(Some(data.to_vec()));
        }
        Ok(())
    }
}

fn legacy_gpu_probe_json(s: GpuSdkProbeSummary) -> String {
    format!(
        "{{\"adversarial_probes\":{},\"fault_recovery_cycles\":{},\"flr_resets\":{},\"iommu_tlb_flushes\":{},\"leaked_dma_bytes\":{},\"leaked_handles\":{},\"leaked_vram_bytes\":{},\"post_recovery_commands_completed\":{},\"unauthorized_blocked\":{},\"unauthorized_succeeded\":{}}}",
        s.adversarial_probes,
        s.fault_recovery_cycles,
        s.flr_resets,
        s.iommu_tlb_flushes,
        s.leaked_dma_bytes,
        s.leaked_handles,
        s.leaked_vram_bytes,
        s.post_recovery_commands_completed,
        s.unauthorized_blocked,
        s.unauthorized_succeeded
    )
}

fn legacy_gpu_telemetry_json(t: GpuDriverTelemetry) -> String {
    format!(
        "{{\"active_allocations\":{},\"active_doorbells\":{},\"active_grants\":{},\"bar_denied\":{},\"bar_reads\":{},\"bar_writes\":{},\"commands_cancelled\":{},\"commands_completed\":{},\"commands_denied\":{},\"commands_submitted\":{},\"current_dma_bytes\":{},\"current_vram_bytes\":{},\"dma_allocs\":{},\"dma_denied\":{},\"dma_frees\":{},\"dma_reads\":{},\"dma_writes\":{},\"fault_count\":{},\"flr_resets\":{},\"inflight_fences\":{},\"iommu_tlb_flushes\":{},\"iommu_unmapped_bytes\":{},\"rpc_completed\":{},\"rpc_denied\":{},\"rpc_malformed\":{},\"rpc_sent\":{},\"rpc_timed_out\":{},\"successful_recoveries\":{},\"total_unauthorized_denied\":{},\"vram_allocs\":{},\"vram_frees\":{}}}",
        t.active_allocations,
        t.active_doorbells,
        t.active_grants,
        t.bar_denied,
        t.bar_reads,
        t.bar_writes,
        t.commands_cancelled,
        t.commands_completed,
        t.commands_denied,
        t.commands_submitted,
        t.current_dma_bytes,
        t.current_vram_bytes,
        t.dma_allocs,
        t.dma_denied,
        t.dma_frees,
        t.dma_reads,
        t.dma_writes,
        t.fault_count,
        t.flr_resets,
        t.inflight_fences,
        t.iommu_tlb_flushes,
        t.iommu_unmapped_bytes,
        t.rpc_completed,
        t.rpc_denied,
        t.rpc_malformed,
        t.rpc_sent,
        t.rpc_timed_out,
        t.successful_recoveries,
        t.total_unauthorized_denied,
        t.vram_allocs,
        t.vram_frees
    )
}

fn legacy_driver_receipts_json(reg: &DriverRegistry) -> String {
    let items: Vec<String> = reg
        .receipts()
        .iter()
        .map(|r| {
            let fv = r
                .fault_vector
                .map_or_else(|| String::from("null"), |v| format!("{v}"));
            let mut hex = String::with_capacity(64);
            for &b in &r.elf_sha256 {
                let _ = write!(hex, "{b:02x}");
            }
            format!(
                "{{\"action\":\"{}\",\"driver\":\"{}\",\"revision\":{},\"elf_sha256\":\"{}\",\"ok\":{},\"fault_vector\":{},\"detail\":\"{}\"}}",
                json_escape_ref(&r.action),
                json_escape_ref(&r.driver),
                r.revision,
                hex,
                r.ok,
                fv,
                json_escape_ref(&r.detail)
            )
        })
        .collect();
    format!("{{\"ok\":true,\"receipts\":[{}]}}", items.join(","))
}

fn legacy_nic_telemetry_json(t: NicHostTelemetry) -> String {
    format!(
        "{{\"active_grants\":{},\"active_ring_leases\":{},\"allocated_dma_bytes\":{},\"allocated_dma_pages\":{},\"iommu_active\":{},\"iommu_faulted\":{},\"quarantined\":{},\"tx_packets\":{},\"tx_bytes\":{},\"rx_packets\":{},\"rx_bytes\":{},\"dropped_tx\":{},\"dropped_rx\":{},\"irqs_delivered\":{},\"irqs_coalesced\":{},\"napi_polls\":{},\"blocked_invalid_requests\":{},\"unauthorized_memory_accesses\":{},\"unauthorized_device_accesses\":{},\"resets\":{}}}",
        t.active_grants,
        t.active_ring_leases,
        t.allocated_dma_bytes,
        t.allocated_dma_pages,
        t.iommu_active,
        t.iommu_faulted,
        t.quarantined,
        t.tx_packets,
        t.tx_bytes,
        t.rx_packets,
        t.rx_bytes,
        t.dropped_tx,
        t.dropped_rx,
        t.irqs_delivered,
        t.irqs_coalesced,
        t.napi_polls,
        t.blocked_invalid_requests,
        t.unauthorized_memory_accesses,
        t.unauthorized_device_accesses,
        t.resets
    )
}

fn legacy_net_selftest_json(s: &NetDriverSelftestSummary) -> String {
    format!(
        "{{\"tx_packets\":{},\"rx_packets\":{},\"blocked_invalid_requests\":{},\"fault_recovery_cycles\":{},\"leaked_dma_bytes\":{},\"active_grants_after\":{},\"active_leases_after\":{}}}",
        s.tx_packets,
        s.rx_packets,
        s.blocked_invalid_requests,
        s.fault_recovery_cycles,
        s.leaked_dma_bytes,
        s.active_grants_after,
        s.active_leases_after
    )
}

// ================================================================================================
// 1. Byte-for-Byte Parity Across All 5 Modules
// ================================================================================================

#[test]
fn byte_for_byte_parity_across_all_five_modules() {
    // ---- 1. app_model ----
    let mut prof_vol = make_profile("vol_prof", "VolProfile", "desktop", false);
    prof_vol.home_dir = None;
    prof_vol.home =
        Some(cranos_runtime::block_volume::Id::parse("0123456789abcdef0123456789abcdef").unwrap());
    assert_eq!(
        prof_vol.check_can_add_app().unwrap_err(),
        "'VolProfile' uses a home volume, which only one application can use. Switch its home to a folder in System Settings first."
    );

    let mut prof_mnt = make_profile("mnt_prof", "MntProfile", "desktop", false);
    prof_mnt.home_dir = None;
    prof_mnt.mounts.push(ContainerMount {
        alias: String::from("docs"),
        host_path: String::from("/vol0/docs"),
        mode: MountMode::ReadOnly,
    });
    assert_eq!(
        prof_mnt.check_can_add_app().unwrap_err(),
        "'MntProfile' has a mounted folder without a folder home. Switch its home to a folder in System Settings first."
    );

    let mut profiles = vec![
        make_profile("p1", "Desktop 1", "desktop", false),
        make_profile("p2", "Desktop 2", "desktop", true),
        make_profile("pkg", "Pkg", "pkgbuilder", false),
        make_profile("win_prof", "Win 11", "vol0:/cranos/win11.img", true),
    ];
    profiles[3].mounts = vec![];
    assert_eq!(
        install_target(&profiles, "desktop").unwrap_err(),
        "More than one container uses desktop.img. Choose one of them."
    );
    assert_eq!(
        install_target(&profiles, "missing_c").unwrap_err(),
        "There is no container 'missing_c'"
    );
    assert_eq!(
        install_target(&profiles, "pkg").unwrap_err(),
        "The package builder cannot take an application"
    );

    // Promote an unshared container across groupN ("group3") allocation when
    // prog ("firefox"), "desktop", and "group2" are already taken.
    let mut entries = sample_entries();
    let cfg = SystemConfig::default();
    let mut target_desktop = make_profile("desktop_firefox", "Firefox Container", "desktop", false);
    target_desktop.home_dir = Some(String::from("/vol0/homes/firefox"));
    for (i, grp) in ["firefox", "desktop", "group2"].iter().enumerate() {
        let mut taken = entries[1].clone();
        taken.share_group = Some(String::from(*grp));
        taken.home_dir = Some(format!("/vol0/homes/taken_{i}"));
        entries.push(taken);
    }
    let added = add_app_to_container(&mut entries, &cfg, &target_desktop, "vlc", "VLC").unwrap();
    assert!(added.catalog_changed);
    assert!(added.promoted);
    assert_eq!(added.share_group.as_deref(), Some("group3"));

    // Check windows & linux placement error strings & catalog index parity
    let mut win_app = make_app(
        "win_app",
        "Notepad",
        AppSource::Windows,
        "C:\\Windows\\notepad.exe",
        AppBackend::Windows11Vm,
        ContainerTarget::Assigned(String::from("no_such_win")),
    );
    let index = CatalogIndex::build(&profiles, &[], &entries);
    let err_missing_win = resolve_windows_placement(&win_app, &profiles).unwrap_err();
    assert_eq!(
        err_missing_win,
        "Assigned Windows container profile 'no_such_win' does not exist."
    );
    assert_eq!(
        index
            .resolve_windows_target_ref(&win_app, &profiles)
            .unwrap_err(),
        err_missing_win
    );

    win_app.container_target = ContainerTarget::Assigned(String::from("p1"));
    let err_bad_win = resolve_windows_placement(&win_app, &profiles).unwrap_err();
    assert_eq!(
        err_bad_win,
        "Assigned profile 'p1' ('desktop') is not a compatible managed Windows 11 image."
    );
    assert_eq!(
        index
            .resolve_windows_target_ref(&win_app, &profiles)
            .unwrap_err(),
        err_bad_win
    );

    win_app.container_target = ContainerTarget::Assigned(String::from("win_prof"));
    let placed_win = resolve_windows_placement(&win_app, &profiles).unwrap();
    let mut placed_into = ResolvedWindowsPlacement {
        exe_path: String::from("stale"),
        profile_id: String::from("stale"),
        image_path: String::from("stale"),
        overlay_id: String::from("stale"),
        shared: false,
        temporary: true,
    };
    index
        .resolve_windows_placement_into(&win_app, &profiles, &mut placed_into)
        .unwrap();
    assert_eq!(placed_into, placed_win);

    win_app.command = String::from("/ntfs0/game.exe");
    assert_eq!(
        resolve_windows_placement(&win_app, &profiles).unwrap_err(),
        "Use Linux + Wine for this host app."
    );
    win_app.command.clear();
    assert_eq!(
        resolve_windows_placement(&win_app, &profiles).unwrap_err(),
        "Application 'Notepad' has no Windows executable command configured."
    );
    win_app.backend = AppBackend::Native;
    assert_eq!(
        resolve_windows_placement(&win_app, &profiles).unwrap_err(),
        "Application 'Notepad' is not configured for the Windows 11 VM backend."
    );

    let linux_missing = make_app(
        "lin_missing",
        "Blender",
        AppSource::Linux,
        "blender",
        AppBackend::LinuxContainer,
        ContainerTarget::Assigned(String::from("missing_p")),
    );
    let err_lin = resolve_linux_placement(&linux_missing, &profiles, &entries, &[]).unwrap_err();
    assert_eq!(
        err_lin,
        "Assigned container profile 'missing_p' not found for Blender"
    );
    assert_eq!(
        index
            .resolve_linux_catalog_entry(&linux_missing, &profiles, &entries, &[])
            .unwrap_err(),
        err_lin
    );
    let linux_no_shared = make_app(
        "lin_no_sh",
        "Krita",
        AppSource::Linux,
        "krita",
        AppBackend::LinuxContainer,
        ContainerTarget::AnyShared,
    );
    assert_eq!(
        resolve_linux_placement(&linux_no_shared, &[], &entries, &[]).unwrap_err(),
        "No compatible shared container profile found for Krita"
    );
    let linux_no_ded = make_app(
        "lin_no_ded",
        "Gimp",
        AppSource::Linux,
        "gimp",
        AppBackend::LinuxContainer,
        ContainerTarget::Dedicated,
    );
    assert_eq!(
        resolve_linux_placement(&linux_no_ded, &[], &entries, &[]).unwrap_err(),
        "No compatible container image/profile found for Gimp"
    );

    let mut wine_prof = make_profile("wine_p", "WineBox", "winebox", true);
    wine_prof.mounts.push(ContainerMount {
        alias: String::from("winapp"),
        host_path: String::from("/vol0/other"),
        mode: MountMode::ReadOnly,
    });
    let mut wine_app = make_app(
        "wine_game",
        "Game",
        AppSource::Windows,
        "/ntfs1/Games/Game.exe",
        AppBackend::LinuxWine,
        ContainerTarget::Assigned(String::from("wine_p")),
    );
    wine_app.library_root = Some(String::from("/ntfs1/Games"));
    assert_eq!(
        resolve_wine_placement(&wine_app, &[wine_prof.clone()], &entries, &[]).unwrap_err(),
        "Container profile 'wine_p' mount alias 'winapp' (/vol0/other:ReadOnly) conflicts with required Wine root '/ntfs1/Games'"
    );
    wine_prof.mounts.clear();
    for i in 0..MAX_CONTAINER_MOUNTS {
        wine_prof.mounts.push(ContainerMount {
            alias: format!("m{i}"),
            host_path: format!("/vol0/dir{i}"),
            mode: MountMode::CopyOnWrite,
        });
    }
    assert_eq!(
        resolve_wine_placement(&wine_app, &[wine_prof], &entries, &[]).unwrap_err(),
        "Container profile 'wine_p' mount table is full (8); cannot mount Wine root '/ntfs1/Games'"
    );
    if let ResolvedLinuxPlacement::Synthesized { .. } = resolve_linux_placement(
        &make_app(
            "lin_vlc",
            "VLC",
            AppSource::Linux,
            "vlc",
            AppBackend::LinuxContainer,
            ContainerTarget::Dedicated,
        ),
        &profiles,
        &entries,
        &[],
    )
    .unwrap()
    {}

    // ---- 2. warm_handoff_quiesce ----
    let mut bad_spec = sample_quiesce_spec();
    bad_spec.target_slot.clear();
    assert_eq!(
        bad_spec.validate().unwrap_err().to_string(),
        format!(
            "invalid warm-handoff quiesce spec: target_slot length 0 outside 1..={MAX_TARGET_SLOT_LEN}"
        )
    );
    bad_spec.target_slot = String::from("slot_b");
    bad_spec.online_cpus = MAX_ONLINE_CPUS + 1;
    assert_eq!(
        bad_spec.validate().unwrap_err().to_string(),
        format!(
            "invalid warm-handoff quiesce spec: online_cpus {} outside 1..={MAX_ONLINE_CPUS}",
            MAX_ONLINE_CPUS + 1
        )
    );
    bad_spec.online_cpus = 8;
    let dup_dev = bad_spec.devices[0];
    bad_spec.devices.push(dup_dev);
    assert_eq!(
        bad_spec.validate().unwrap_err().to_string(),
        "invalid warm-handoff quiesce spec: duplicate PCI BDF 00:1f.3"
    );

    let spec_ok = sample_quiesce_spec();
    let mut q_backend = MockQuiesceBackend {
        fail_flush: false,
        fail_halt_once: true,
        stored_ledger: None,
    };
    let mut plan_fail = WarmHandoffQuiescePlan::new(spec_ok.clone()).unwrap();
    plan_fail.step_drain_guests(&mut q_backend).unwrap();
    plan_fail
        .step_flush_persistent_state(&mut q_backend)
        .unwrap();
    assert_eq!(
        plan_fail
            .step_halt_pci_bus_masters(&mut q_backend)
            .unwrap_err()
            .to_string(),
        "failed to quiesce PCI device 00:1f.3: device 'hda' failed to quiesce (ring_quiesced=false, bus_master_enabled=true)"
    );
    let rb = plan_fail.rollback_aborted_quiesce(&mut q_backend).unwrap();
    let rb_ref = rb.to_json();
    let mut rb_appended = String::from("{\"outer\":");
    rb.append_json_into(&mut rb_appended);
    rb_appended.push('}');
    assert_eq!(rb_appended, format!("{{\"outer\":{rb_ref}}}"));

    // Ledger reconciliation parity (`reconcile_on_boot` vs `reconcile_on_boot_into`)
    let mut ledger_legacy = WarmHandoffLedger::new();
    let mut ledger_fast = WarmHandoffLedger::new();
    let comp_ok =
        execute_quiesce_sequence(spec_ok.clone(), &mut q_backend, &mut ledger_legacy, 15_000)
            .unwrap();
    let mut comp_append = String::from("{\"comp\":");
    comp_ok.append_json_into(&mut comp_append);
    comp_append.push('}');
    assert_eq!(comp_append, format!("{{\"comp\":{}}}", comp_ok.to_json()));
    let comp_default = QuiesceCompletionReport {
        handoff_id: 7,
        ..QuiesceCompletionReport::default()
    };
    assert!(comp_default.to_json().contains("\"handoff_id\":7"));
    q_backend.stored_ledger = None;
    execute_quiesce_sequence(spec_ok.clone(), &mut q_backend, &mut ledger_fast, 15_000).unwrap();
    let mut diag_buf = String::with_capacity(256);
    for &(cold, hash) in &[
        (true, [0x11u8; 32]),
        (false, [0xAAu8; 32]),
        (false, [0x22u8; 32]),
    ] {
        let mut l1 = ledger_legacy.clone();
        let mut l2 = ledger_fast.clone();
        let res1 = l1.reconcile_on_boot(hash, 900, cold);
        let res2 = l2.reconcile_on_boot_into(hash, 900, cold, &mut diag_buf);
        assert_eq!(l1, l2);
        match res1 {
            BootReceiptReconciliation::Completed(_) => {
                assert_eq!(res2, Some(WarmHandoffOutcome::Completed));
                assert!(diag_buf.is_empty());
            }
            BootReceiptReconciliation::SilentFailureWatchdogRolledBack { diagnostic, .. } => {
                assert_eq!(res2, Some(WarmHandoffOutcome::WatchdogRolledBack));
                assert_eq!(diag_buf, diagnostic);
            }
            BootReceiptReconciliation::NonePending => panic!("unexpected NonePending"),
        }
    }
    let st_json = ledger_legacy.to_status_json();
    let mut st_wrap = String::from("{\"ledger\":");
    ledger_legacy.append_status_json_into(&mut st_wrap);
    st_wrap.push('}');
    assert_eq!(st_wrap, format!("{{\"ledger\":{st_json}}}"));

    let w_selftest = run_warm_selftest();
    assert!(w_selftest.passed);
    let mut ws_wrap = String::from("{\"self\":");
    w_selftest.append_json_into(&mut ws_wrap);
    ws_wrap.push('}');
    assert_eq!(ws_wrap, format!("{{\"self\":{}}}", w_selftest.to_json()));

    // ---- 3. gpu_driver_sdk ----
    let mut m_gpu = GpuDriverManifest::default_turing("nv_\"test\"\\v1", [0x42; 32], 1);
    m_gpu.abi_version = 0x1234;
    assert_eq!(
        m_gpu.validate().unwrap_err(),
        GpuSdkError::InvalidManifest(
            "abi_version",
            format!("expected 0x{GPU_DRIVER_ABI_VERSION:016x}, got 0x0000000000001234")
        )
    );
    m_gpu.abi_version = GPU_DRIVER_ABI_VERSION;
    m_gpu.allowed_rpc_opcodes.push(RPC_OP_QUERY_CAPS);
    assert_eq!(
        m_gpu.validate().unwrap_err(),
        GpuSdkError::InvalidManifest(
            "allowed_rpc_opcodes",
            String::from("duplicate opcode 0x0001")
        )
    );
    m_gpu.allowed_rpc_opcodes.pop();
    m_gpu.firmware_caps = FirmwareCapFlags::from_bits(0).unwrap();
    assert_eq!(
        m_gpu.validate().unwrap_err(),
        GpuSdkError::InvalidManifest(
            "allowed_rpc_opcodes",
            String::from("opcode 0x0001 requires missing firmware capability")
        )
    );
    m_gpu.firmware_caps = FirmwareCapFlags::all_safe();
    m_gpu.bar_windows[1].offset = BAR0_PMC_BOOT_0 + 0x40;
    assert_eq!(
        m_gpu.validate().unwrap_err(),
        GpuSdkError::OverlappingBarWindow {
            bar: GpuBarIndex::Bar0
        }
    );

    let m_ok = GpuDriverManifest::default_turing("nv_valid", [0x5A; 32], 1);
    let mut gpu_too_big = m_ok.clone();
    gpu_too_big.bar_windows.push(BarWindow {
        bar: GpuBarIndex::Bar0,
        offset: MAX_BAR0_SIZE - 4,
        len: 8,
        readable: true,
        writable: false,
    });
    assert!(matches!(
        gpu_too_big.validate(),
        Err(GpuSdkError::InvalidManifest("bar_windows", _))
    ));
    let bar_pol_limit = GpuBarPolicy::from_manifest(&m_ok, MAX_BAR0_SIZE, 1 << 20).unwrap_err();
    assert_eq!(
        bar_pol_limit,
        GpuSdkError::InvalidManifest(
            "bar_windows",
            String::from("BAR1 window end 0x400000 exceeds device BAR1 0x100000")
        )
    );

    let probe_sum = run_adversarial_and_recovery_probe(300, 6).unwrap();
    assert_eq!(probe_sum.to_json(), legacy_gpu_probe_json(probe_sum));
    let mut probe_clear = String::from("STALE_PREFIX_TO_CLEAR");
    probe_sum.write_json_into(&mut probe_clear);
    assert_eq!(probe_clear, legacy_gpu_probe_json(probe_sum));
    let mut probe_append = String::from("{\"probe\":");
    probe_sum.append_json_into(&mut probe_append);
    probe_append.push('}');
    assert_eq!(
        probe_append,
        format!("{{\"probe\":{}}}", legacy_gpu_probe_json(probe_sum))
    );

    let mut gpu_h = GpuDriverHarness::new(GpuDriverId(9), SimulatedGpuDevice::new_turing());
    let (tok_g, _db_g) = gpu_h.start(m_ok.clone(), 100).unwrap();
    let _ = gpu_h
        .fault_and_recover(GpuFaultReason::OperatorReset, 200)
        .unwrap();
    let tel = gpu_h.telemetry();
    assert_eq!(tel.to_json(), legacy_gpu_telemetry_json(tel));
    let mut tel_clear = String::from("GARBAGE");
    tel.write_json_into(&mut tel_clear);
    assert_eq!(tel_clear, legacy_gpu_telemetry_json(tel));
    let mut tel_append = String::from("{\"telemetry\":");
    tel.append_json_into(&mut tel_append);
    tel_append.push('}');
    assert_eq!(
        tel_append,
        format!("{{\"telemetry\":{}}}", legacy_gpu_telemetry_json(tel))
    );
    let gpu_st = gpu_h.to_status_json();
    let mut gpu_st_clear = String::from("GARBAGE");
    gpu_h.write_status_json_into(&mut gpu_st_clear);
    assert_eq!(gpu_st_clear, gpu_st);
    let mut gpu_st_wrap = String::from("{\"status\":");
    gpu_h.append_status_json_into(&mut gpu_st_wrap);
    gpu_st_wrap.push_str(",\"receipts\":");
    gpu_h.append_receipts_json_into(&mut gpu_st_wrap);
    gpu_st_wrap.push('}');
    assert!(gpu_st_wrap.contains("\"driver\":\"nv_valid\""));
    assert!(gpu_st_wrap.contains("\"fault_recovered\""));
    let _ = tok_g;

    let mut gpu_reg = GpuDriverRegistry::new();
    let (id_r, tok_r, _) = gpu_reg
        .register_and_start(SimulatedGpuDevice::new_turing(), m_ok.clone(), 1_000)
        .unwrap();
    let mut m_v2 = m_ok;
    m_v2.rollback_revision = 2;
    let (tok_v2, _) = gpu_reg.upgrade_driver(id_r, tok_r, m_v2, 2_000).unwrap();
    let (_, _, rolled_rev) = gpu_reg.rollback_driver(id_r, tok_v2, 3_000).unwrap();
    assert_eq!(rolled_rev, 1);

    // ---- 4. driver_sdk ----
    let mut drv_reg = DriverRegistry::new();
    // Validate ALL 12 DriverPolicyError variants via DriverRegistry::install
    let mut bad_m = sample_driver_manifest("sim", 1);
    bad_m.name.clear();
    assert_eq!(
        drv_reg.install(bad_m.clone(), true).unwrap_err(),
        format!(
            "manifest policy rejected: {:?}",
            DriverPolicyError::InvalidName
        )
    );
    bad_m = sample_driver_manifest("sim", 1);
    bad_m.abi_version = 777;
    assert_eq!(
        drv_reg.install(bad_m, true).unwrap_err(),
        format!(
            "manifest policy rejected: {:?}",
            DriverPolicyError::UnsupportedAbi(777)
        )
    );
    bad_m = sample_driver_manifest("sim", 1);
    bad_m.elf_sha256 = [0; 32];
    assert_eq!(
        drv_reg.install(bad_m, true).unwrap_err(),
        format!(
            "manifest policy rejected: {:?}",
            DriverPolicyError::MissingHash
        )
    );
    bad_m = sample_driver_manifest("sim", 1);
    bad_m.revision = 0;
    assert_eq!(
        drv_reg.install(bad_m, true).unwrap_err(),
        format!(
            "manifest policy rejected: {:?}",
            DriverPolicyError::InvalidRollbackRevision
        )
    );
    bad_m = sample_driver_manifest("sim", 1);
    bad_m.capabilities.clear();
    assert_eq!(
        drv_reg.install(bad_m, true).unwrap_err(),
        format!(
            "manifest policy rejected: {:?}",
            DriverPolicyError::NoCapabilities
        )
    );
    bad_m = sample_driver_manifest("sim", 1);
    bad_m.capabilities = (0..17)
        .map(|i| DriverCapability::IrqNotify { device_id: i })
        .collect();
    assert_eq!(
        drv_reg.install(bad_m, true).unwrap_err(),
        format!(
            "manifest policy rejected: {:?}",
            DriverPolicyError::TooManyCapabilities
        )
    );
    bad_m = sample_driver_manifest("sim", 1);
    bad_m.capabilities.push(bad_m.capabilities[0]);
    assert_eq!(
        drv_reg.install(bad_m, true).unwrap_err(),
        format!(
            "manifest policy rejected: {:?}",
            DriverPolicyError::DuplicateCapability
        )
    );
    bad_m = sample_driver_manifest("sim", 1);
    bad_m.capabilities[0] = DriverCapability::IrqNotify { device_id: 99 };
    assert_eq!(
        drv_reg.install(bad_m, true).unwrap_err(),
        format!(
            "manifest policy rejected: {:?}",
            DriverPolicyError::CapabilityDeviceMismatch
        )
    );
    bad_m = sample_driver_manifest("sim", 1);
    bad_m.capabilities[0] = DriverCapability::SimDevice {
        device_id: 1,
        max_regs: 0,
        allow_write: false,
    };
    assert_eq!(
        drv_reg.install(bad_m, true).unwrap_err(),
        format!(
            "manifest policy rejected: {:?}",
            DriverPolicyError::InvalidRegisterBounds
        )
    );
    bad_m = DriverManifest {
        name: String::from("pci_drv"),
        abi_version: DRIVER_ABI_VERSION,
        revision: 1,
        rollback_revision: None,
        source_sha256: Some([0x11; 32]),
        elf_sha256: [0x22; 32],
        device: DeviceMatch::Pci {
            vendor_id: 0x8086,
            device_id: 0x10C9,
        },
        capabilities: vec![DriverCapability::PciDma {
            bus: 0,
            dev: 4,
            func: 0,
            max_dma_bytes: 4096,
            iommu_required: false,
        }],
        dma_budget_bytes: 4096,
        launch_mode: DriverLaunchMode::Service,
    };
    assert_eq!(
        drv_reg.install(bad_m.clone(), true).unwrap_err(),
        format!(
            "manifest policy rejected: {:?}",
            DriverPolicyError::IommuRequiredForDma
        )
    );
    bad_m.capabilities[0] = DriverCapability::PciDma {
        bus: 0,
        dev: 4,
        func: 0,
        max_dma_bytes: 4096,
        iommu_required: true,
    };
    bad_m.dma_budget_bytes = (64 << 20) + 4096;
    assert_eq!(
        drv_reg.install(bad_m.clone(), true).unwrap_err(),
        format!(
            "manifest policy rejected: {:?}",
            DriverPolicyError::DmaBudgetExceeded
        )
    );
    bad_m.dma_budget_bytes = 2048;
    assert_eq!(
        drv_reg.install(bad_m, true).unwrap_err(),
        format!(
            "manifest policy rejected: {:?}",
            DriverPolicyError::DmaBudgetMismatch
        )
    );

    let dm1 = sample_driver_manifest("sim_drv", 1);
    let mut dm2 = sample_driver_manifest("sim_drv", 2);
    dm2.elf_sha256 = [0x88; 32];
    drv_reg
        .record_trial(&dm1, true, true, None, String::from("ok\t\"quoted\""))
        .unwrap();
    drv_reg.install(dm1.clone(), true).unwrap();
    assert_eq!(
        drv_reg.install(dm1.clone(), true).unwrap_err(),
        "driver 'sim_drv' has no passing trial receipt"
    );
    drv_reg
        .record_trial(&dm2, true, true, None, String::from("v2"))
        .unwrap();
    assert_eq!(
        drv_reg.install(dm1.clone(), true).unwrap_err(),
        "trial receipt mismatch for 'sim_drv' (manifest differs from verified trial)"
    );
    let mut dm_same = dm1.clone();
    drv_reg
        .record_trial(&dm_same, true, true, None, String::from("same"))
        .unwrap();
    assert_eq!(
        drv_reg.install(dm_same.clone(), true).unwrap_err(),
        "driver 'sim_drv' revision 1 is already installed"
    );
    dm_same = dm2.clone();
    drv_reg
        .record_trial(&dm_same, true, true, None, String::from("v2"))
        .unwrap();
    drv_reg.install(dm_same, true).unwrap();
    assert_eq!(drv_reg.rollback("sim_drv").unwrap(), 1);
    assert_eq!(
        drv_reg.rollback("sim_drv").unwrap_err(),
        "driver 'sim_drv' has no rollback revision"
    );
    assert_eq!(
        drv_reg.rollback("ghost").unwrap_err(),
        "driver 'ghost' is not installed"
    );

    let rec_expected = legacy_driver_receipts_json(&drv_reg);
    assert_eq!(drv_reg.to_receipts_json(), rec_expected);
    let mut rec_clear = String::from("OLD");
    drv_reg.write_receipts_json_into(&mut rec_clear);
    assert_eq!(rec_clear, rec_expected);
    let mut rec_append = String::from("{\"wrap\":");
    drv_reg.append_receipts_json_into(&mut rec_append);
    rec_append.push('}');
    assert_eq!(rec_append, format!("{{\"wrap\":{rec_expected}}}"));

    let reg_st = drv_reg.to_status_json();
    let mut reg_st_clear = String::from("OLD");
    drv_reg.write_status_json_into(&mut reg_st_clear);
    assert_eq!(reg_st_clear, reg_st);
    let mut reg_st_wrap = String::from("{\"drv\":");
    drv_reg.append_status_json_into(&mut reg_st_wrap);
    reg_st_wrap.push('}');
    assert_eq!(reg_st_wrap, format!("{{\"drv\":{reg_st}}}"));

    let mut store_io = MockStoreIo {
        bank0: Ok(Some(b"bad".to_vec())),
        bank1: Err(String::from("io timeout")),
        writes: Vec::new(),
    };
    let restored = restore_registry_from(&store_io);
    assert_eq!(
        restored.warnings,
        vec![
            String::from("/esp/CRANDRV0.DAT invalid (invalid driver store size)"),
            String::from("/esp/CRANDRV1.DAT read failed (io timeout)"),
        ]
    );
    let mut scratch = Vec::with_capacity(8192);
    assert_eq!(
        persist_registry_to_with_scratch(&mut store_io, Some(0), &mut drv_reg, &mut scratch)
            .unwrap_err(),
        "refusing to overwrite unreadable driver store bank /esp/CRANDRV1.DAT: io timeout"
    );
    drv_reg.set_generation(10);
    let newer_blob = drv_reg.encode().unwrap();
    store_io.bank1 = Ok(Some(newer_blob));
    drv_reg.set_generation(2);
    assert_eq!(
        persist_registry_to_with_scratch(&mut store_io, Some(0), &mut drv_reg, &mut scratch)
            .unwrap_err(),
        "refusing to overwrite newer driver store generation 10 on /esp/CRANDRV1.DAT (base gen 2)"
    );
    drv_reg.uninstall("sim_drv").unwrap();

    // ---- 5. net_driver_sdk ----
    let net_sum = run_net_selftest().unwrap();
    assert_eq!(net_sum.tx_packets, 128);
    assert_eq!(net_sum.rx_packets, 128);
    assert_eq!(net_sum.leaked_dma_bytes, 0);
    let expected_net_sum = legacy_net_selftest_json(&net_sum);
    assert_eq!(net_sum.to_json(), expected_net_sum);
    let mut net_clear = String::from("STALE");
    net_sum.write_json_into(&mut net_clear);
    assert_eq!(net_clear, expected_net_sum);
    let mut net_append = String::from("{\"net_selftest\":");
    net_sum.append_json_into(&mut net_append);
    net_append.push('}');
    assert_eq!(
        net_append,
        format!("{{\"net_selftest\":{expected_net_sum}}}")
    );

    let nic = MediatedNicHost::new(
        0,
        4,
        0,
        0x8086,
        0x10C9,
        [0x02, 0x43, 0x52, 0x4E, 0x04, 0x01],
    )
    .unwrap();
    let nic_t = nic.telemetry();
    let expected_nic_t = legacy_nic_telemetry_json(nic_t);
    assert_eq!(nic_t.to_json(), expected_nic_t);
    let mut nic_clear = String::from("STALE");
    nic_t.write_json_into(&mut nic_clear);
    assert_eq!(nic_clear, expected_nic_t);
    let mut nic_append = String::from("{\"nic\":");
    nic_t.append_json_into(&mut nic_append);
    nic_append.push('}');
    assert_eq!(nic_append, format!("{{\"nic\":{expected_nic_t}}}"));
}

// ================================================================================================
// 2. (0, 0) Steady-State Zero-Allocation Canary Under --test-threads=8
// ================================================================================================

#[test]
fn zero_alloc_steady_state_canary() {
    // 1. app_model
    let profiles = vec![
        make_profile("p1", "Desktop 1", "desktop", false),
        make_profile("win_prof", "Win 11", "vol0:/cranos/win11.img", true),
    ];
    let apps = vec![make_app(
        "win_app",
        "Notepad",
        AppSource::Windows,
        "C:\\Windows\\notepad.exe",
        AppBackend::Windows11Vm,
        ContainerTarget::Assigned(String::from("win_prof")),
    )];
    let entries = sample_entries();
    let index = CatalogIndex::build(&profiles, &apps, &entries);
    let mut win_out = ResolvedWindowsPlacement {
        exe_path: String::with_capacity(64),
        profile_id: String::with_capacity(32),
        image_path: String::with_capacity(64),
        overlay_id: String::with_capacity(64),
        shared: false,
        temporary: false,
    };
    let mut filter_out = Vec::with_capacity(16);
    index
        .resolve_windows_placement_into(&apps[0], &profiles, &mut win_out)
        .unwrap();

    // 2. warm_handoff_quiesce
    let spec = sample_quiesce_spec();
    let mut backend = MockQuiesceBackend {
        fail_flush: false,
        fail_halt_once: false,
        stored_ledger: None,
    };
    let mut ledger = WarmHandoffLedger::new();
    for i in 1..=WARM_LEDGER_RING_CAPACITY as u64 {
        ledger
            .record_aborted_borrowed(BorrowedWarmReceipt {
                handoff_id: i,
                source_kernel_sha256: [0x11; 32],
                target_kernel_sha256: [0x22; 32],
                target_slot: "slot_b",
                quiesce_us: 1000,
                trampoline_to_entry_us: 0,
                watchdog_armed: true,
            })
            .unwrap();
    }
    let mut ledger_bytes = Vec::with_capacity(4096);
    ledger.encode_into(&mut ledger_bytes).unwrap();
    let mut decoded_ledger = WarmHandoffLedger::decode(&ledger_bytes).unwrap();
    let rb = RollbackReport {
        restored_devices_bdf_order: vec![(0, 0x1f, 3), (1, 0, 0)],
        resumed_guest_ids: vec![1, 2],
        phases_reverted: vec![QuiescePhase::HaltPciBusMasters],
    };
    let comp = execute_quiesce_sequence(
        spec.clone(),
        &mut backend,
        &mut WarmHandoffLedger::new(),
        5000,
    )
    .unwrap();
    let mut q_json = String::with_capacity(4096);

    // 3. gpu_driver_sdk (validate + warmed 128-slot receipt ring + JSON)
    let m_gpu = GpuDriverManifest::default_turing("nv_canary", [0x5A; 32], 1);
    let mut gpu = GpuDriverHarness::new(GpuDriverId(1), SimulatedGpuDevice::new_turing());
    let (tok, _) = gpu.start(m_gpu.clone(), 1_000).unwrap();
    // Fill all 128 receipt slots with >= 96B capacity before zero-alloc measurement.
    for _ in 0..(MAX_DRIVER_RECEIPTS / 2) + 4 {
        gpu.suspend(tok).unwrap();
        gpu.resume(tok).unwrap();
    }
    let gpu_probe = GpuSdkProbeSummary::default();
    let mut gpu_json = String::with_capacity(32 * 1024);
    gpu.telemetry().append_json_into(&mut gpu_json);
    gpu_probe.append_json_into(&mut gpu_json);
    gpu.append_status_json_into(&mut gpu_json);
    gpu.append_receipts_json_into(&mut gpu_json);
    gpu_json.clear();

    // 4. driver_sdk (encode_into, verify_store_blob, receipts/status JSON)
    let mut drv_reg = DriverRegistry::new();
    let dm = sample_driver_manifest("sim_canary", 1);
    drv_reg
        .record_trial(&dm, true, true, None, String::from("ok"))
        .unwrap();
    drv_reg.install(dm, true).unwrap();
    let mut drv_wire = vec![0u8; 8192];
    let drv_wire_len = drv_reg.encode_into(&mut drv_wire).unwrap();
    let mut drv_json = String::with_capacity(4096);

    // 5. net_driver_sdk
    let nic = MediatedNicHost::new(
        0,
        4,
        0,
        0x8086,
        0x10C9,
        [0x02, 0x43, 0x52, 0x4E, 0x04, 0x01],
    )
    .unwrap();
    let net_sum = NetDriverSelftestSummary {
        tx_packets: 128,
        rx_packets: 128,
        blocked_invalid_requests: 5,
        fault_recovery_cycles: 10,
        leaked_dma_bytes: 0,
        active_grants_after: 0,
        active_leases_after: 0,
    };
    let mut net_json = String::with_capacity(2048);

    // Measure >= 12,000 steady-state operations across all 5 modules with ZERO allocations!
    let (sum, allocs, bytes) = measure_allocs(|| {
        let mut acc = 0usize;
        for round in 0..2_500usize {
            // app_model (2 ops * 2500 = 5000 ops)
            index
                .resolve_windows_placement_into(&apps[0], &profiles, &mut win_out)
                .unwrap();
            index.filter_apps_into(&apps, None, None, "note", &mut filter_out);
            acc += win_out.profile_id.len() + filter_out.len();

            // warm_handoff_quiesce (5 ops * 2500 = 12500 ops when combined)
            spec.validate().unwrap();
            ledger
                .record_aborted_borrowed(BorrowedWarmReceipt {
                    handoff_id: 100 + round as u64,
                    source_kernel_sha256: [0x11; 32],
                    target_kernel_sha256: [0x22; 32],
                    target_slot: "slot_b",
                    quiesce_us: 1000,
                    trampoline_to_entry_us: 0,
                    watchdog_armed: true,
                })
                .unwrap();
            ledger.encode_into(&mut ledger_bytes).unwrap();
            decoded_ledger.decode_into(&ledger_bytes).unwrap();
            q_json.clear();
            ledger.append_status_json_into(&mut q_json);
            rb.append_json_into(&mut q_json);
            comp.append_json_into(&mut q_json);
            acc += q_json.len();

            // gpu_driver_sdk (validate + suspend/resume receipt reuse + JSON)
            m_gpu.validate().unwrap();
            gpu.suspend(tok).unwrap();
            gpu.resume(tok).unwrap();
            gpu_json.clear();
            gpu.telemetry().append_json_into(&mut gpu_json);
            gpu_probe.append_json_into(&mut gpu_json);
            gpu.append_status_json_into(&mut gpu_json);
            gpu.append_receipts_json_into(&mut gpu_json);
            acc += gpu_json.len();

            // driver_sdk (encode_into + verify + receipts/status JSON)
            let n = drv_reg.encode_into(&mut drv_wire).unwrap();
            assert_eq!(n, drv_wire_len);
            let _ = DriverRegistry::verify_store_blob(&drv_wire[..n]).unwrap();
            drv_json.clear();
            drv_reg.append_receipts_json_into(&mut drv_json);
            drv_reg.append_status_json_into(&mut drv_json);
            acc += drv_json.len();

            // net_driver_sdk (telemetry + selftest JSON embed)
            net_json.clear();
            nic.telemetry().append_json_into(&mut net_json);
            net_sum.append_json_into(&mut net_json);
            acc += net_json.len();
        }
        acc
    });
    assert!(sum > 0);
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "steady-state hot paths across all 5 modules must perform 0 heap allocations"
    );
}

// ================================================================================================
// 3. 700+ Fail-Closed Adversarial Probes (Zero Panics)
// ================================================================================================

#[test]
fn adversarial_probes_fail_closed_zero_panics() {
    let mut blocked = 0usize;

    // 1. app_model probes (140 probes)
    let mut prof_vol = make_profile("p_vol", "Vol", "desktop", false);
    prof_vol.home_dir = None;
    prof_vol.home =
        Some(cranos_runtime::block_volume::Id::parse("0123456789abcdef0123456789abcdef").unwrap());
    let profiles = vec![
        prof_vol.clone(),
        make_profile("pkg", "Pkg", "pkgbuilder", false),
    ];
    let entries = sample_entries();
    let idx = CatalogIndex::build(&profiles, &[], &entries);
    for i in 0..140usize {
        match i % 4 {
            0 => {
                assert!(prof_vol.check_can_add_app().is_err());
                blocked += 1;
            }
            1 => {
                assert!(install_target(&profiles, "pkg").is_err());
                blocked += 1;
            }
            2 => {
                let mut app = make_app(
                    "bad",
                    "Bad",
                    AppSource::Windows,
                    "/vol0/foo.exe",
                    AppBackend::Windows11Vm,
                    ContainerTarget::Assigned(String::from("p_vol")),
                );
                if i % 8 == 2 {
                    app.command.clear();
                }
                assert!(idx.resolve_windows_target_ref(&app, &profiles).is_err());
                blocked += 1;
            }
            _ => {
                let app = make_app(
                    "bad_lin",
                    "Lin",
                    AppSource::Linux,
                    "foo",
                    AppBackend::LinuxContainer,
                    ContainerTarget::Assigned(format!("unknown_{i}")),
                );
                assert!(resolve_linux_placement(&app, &profiles, &entries, &[]).is_err());
                blocked += 1;
            }
        }
    }

    // 2. warm_handoff_quiesce probes (140 probes)
    let valid_spec = sample_quiesce_spec();
    let valid_ledger = {
        let mut l = WarmHandoffLedger::new();
        l.record_aborted_borrowed(BorrowedWarmReceipt {
            handoff_id: 1,
            source_kernel_sha256: [0x11; 32],
            target_kernel_sha256: [0x22; 32],
            target_slot: "slot_a",
            quiesce_us: 100,
            trampoline_to_entry_us: 0,
            watchdog_armed: false,
        })
        .unwrap();
        l.encode().unwrap()
    };
    for i in 0..140usize {
        match i % 4 {
            0 => {
                let mut s = valid_spec.clone();
                s.handoff_id = 0;
                assert!(s.validate().is_err());
                blocked += 1;
            }
            1 => {
                let mut s = valid_spec.clone();
                s.online_cpus = MAX_ONLINE_CPUS + 1 + (i % 8);
                assert!(s.validate().is_err());
                blocked += 1;
            }
            2 => {
                let mut s = valid_spec.clone();
                s.target_slot = "x".repeat(MAX_TARGET_SLOT_LEN + 1 + (i % 8));
                assert!(s.validate().is_err());
                blocked += 1;
            }
            _ => {
                let mut bad = valid_ledger.clone();
                let pos = i % bad.len();
                bad[pos] ^= 0x5A;
                assert!(WarmHandoffLedger::decode(&bad).is_err());
                blocked += 1;
            }
        }
    }
    // >MAX_QUIESCE_DEVICES boundary
    let mut too_many_devs = valid_spec;
    too_many_devs.devices = (0..=MAX_QUIESCE_DEVICES)
        .map(|k| {
            PciDeviceQuiesceRecord::new_active(
                (k / 8) as u8,
                (k % 8) as u8,
                0,
                0x1022,
                1,
                PciDeviceKind::Other,
            )
        })
        .collect();
    assert!(too_many_devs.validate().is_err());
    blocked += 1;

    // 3. gpu_driver_sdk probes (160 probes)
    let valid_gpu = GpuDriverManifest::default_turing("nv_adv", [0x5A; 32], 1);
    let valid_gpu_blob = valid_gpu.encode().unwrap();
    for i in 0..160usize {
        match i % 4 {
            0 => {
                let mut m = valid_gpu.clone();
                m.abi_version ^= 1u64 << (i % 64);
                assert!(m.validate().is_err());
                blocked += 1;
            }
            1 => {
                let mut m = valid_gpu.clone();
                m.allowed_rpc_opcodes = vec![RPC_OP_PRIVILEGED_BASE + (i as u16 % 16)];
                assert!(m.validate().is_err());
                blocked += 1;
            }
            2 => {
                let mut m = valid_gpu.clone();
                m.bar_windows = (0..=MAX_BAR_WINDOWS)
                    .map(|k| BarWindow {
                        bar: GpuBarIndex::Bar0,
                        offset: 0x10_0000 + (k as u64) * 16,
                        len: 4,
                        readable: true,
                        writable: false,
                    })
                    .collect();
                assert!(m.validate().is_err());
                blocked += 1;
            }
            _ => {
                let mut bad = valid_gpu_blob.clone();
                let pos = i % bad.len();
                bad[pos] ^= 0xFF;
                assert!(GpuDriverManifest::decode(&bad).is_err());
                blocked += 1;
            }
        }
    }

    // 4. driver_sdk probes (140 probes)
    let mut reg = DriverRegistry::new();
    let dm = sample_driver_manifest("adv_sim", 1);
    let dm_blob = {
        let mut r = DriverRegistry::new();
        r.record_trial(&dm, true, true, None, String::from("ok"))
            .unwrap();
        r.install(dm.clone(), true).unwrap();
        r.encode().unwrap()
    };
    for i in 0..140usize {
        match i % 4 {
            0 => {
                let mut m = dm.clone();
                m.abi_version ^= 1u64 << (i % 64);
                assert!(reg.install(m, true).is_err());
                blocked += 1;
            }
            1 => {
                assert!(reg.install(dm.clone(), true).is_err());
                blocked += 1;
            }
            2 => {
                let mut bad = dm_blob.clone();
                let pos = i % bad.len();
                bad[pos] ^= 0x33;
                assert!(
                    DriverRegistry::verify_store_blob(&bad).is_err()
                        || DriverRegistry::decode(&bad).is_err()
                );
                blocked += 1;
            }
            _ => {
                assert!(reg.rollback("missing").is_err());
                blocked += 1;
            }
        }
    }

    // 5. net_driver_sdk probes (140 probes)
    let (bus, dev, func) = (0u8, 4u8, 0u8);
    let mac = [0x02, 0x43, 0x52, 0x4E, 0x04, 0x01];
    let mut nic = MediatedNicHost::new(bus, dev, func, 0x8086, 0x10C9, mac).unwrap();
    let net_m = build_net_driver_manifest(
        "adv-net",
        1,
        NetPciTarget {
            vendor_id: 0x8086,
            device_id: 0x10C9,
            bus,
            dev,
            func,
        },
        64 * 1024,
    );
    let tok_ok = IommuDomainToken::bind_active(
        DRIVER_PCI_DOMID,
        bus,
        dev,
        func,
        DRIVER_DMA_IOVA_BASE,
        64 * 1024,
    )
    .unwrap();
    let bundle = nic.attach_driver(1, &net_m, tok_ok, 1_000).unwrap();
    for i in 0..140usize {
        match i % 4 {
            0 => {
                assert!(
                    IommuDomainToken::bind_active(
                        DRIVER_PCI_DOMID,
                        bus,
                        32,
                        func,
                        DRIVER_DMA_IOVA_BASE,
                        4096
                    )
                    .is_err()
                );
                blocked += 1;
            }
            1 => {
                assert!(
                    nic.configure_link(
                        1,
                        bundle.mmio_handle,
                        [0x01, 0, 0, 0, 0, 1],
                        DEFAULT_MTU,
                        0,
                        true
                    )
                    .is_err()
                );
                blocked += 1;
            }
            2 => {
                assert!(
                    nic.configure_link(1, bundle.mmio_handle, mac, 67, 0, true)
                        .is_err()
                );
                blocked += 1;
            }
            _ => {
                assert!(
                    nic.allocate_ring_leases(1, bundle.dma_handle, 7, DEFAULT_MTU)
                        .is_err()
                );
                blocked += 1;
            }
        }
    }

    assert!(
        blocked >= 700,
        "expected >=700 adversarial probes, ran {blocked}"
    );
}

// ================================================================================================
// 4. Paired ABAB Microbenchmarks (--release & debug-safe)
// ================================================================================================

fn legacy_manifest_validate_vec(m: &GpuDriverManifest) -> Result<(), GpuSdkError> {
    if m.bar_windows.is_empty() || m.bar_windows.len() > MAX_BAR_WINDOWS {
        return Err(GpuSdkError::InvalidManifest(
            "bar_windows",
            format!("must contain 1..={MAX_BAR_WINDOWS} BAR windows"),
        ));
    }
    for w in &m.bar_windows {
        w.validate()?;
    }
    for bar in [GpuBarIndex::Bar0, GpuBarIndex::Bar1] {
        let mut ranges: Vec<(u64, u64)> = m
            .bar_windows
            .iter()
            .filter(|w| w.bar == bar)
            .map(|w| (w.offset, w.offset + w.len))
            .collect();
        ranges.sort_unstable_by_key(|r| r.0);
        for pair in ranges.windows(2) {
            if pair[0].1 > pair[1].0 {
                return Err(GpuSdkError::OverlappingBarWindow { bar });
            }
        }
    }
    let mut seen_ops = [0u16; MAX_FIRMWARE_ALLOWED_OPCODES];
    for (seen_len, &op) in m.allowed_rpc_opcodes.iter().enumerate() {
        if op == 0 || op >= RPC_OP_PRIVILEGED_BASE {
            return Err(GpuSdkError::RpcOpcodeDenied(op));
        }
        if seen_ops[..seen_len].contains(&op) {
            return Err(GpuSdkError::InvalidManifest(
                "allowed_rpc_opcodes",
                format!("duplicate opcode 0x{op:04x}"),
            ));
        }
        seen_ops[seen_len] = op;
    }
    Ok(())
}

#[test]
fn paired_abab_microbenchmarks() {
    let iters = if cfg!(debug_assertions) { 600 } else { 8_000 };

    // 1. gpu_driver_sdk::GpuDriverManifest::validate (stack sort vs 2 Vec::collect)
    let mut m_gpu = GpuDriverManifest::default_turing("nv_bench", [0x5A; 32], 1);
    for k in 0..8u64 {
        m_gpu.bar_windows.push(BarWindow {
            bar: GpuBarIndex::Bar0,
            offset: 0x0020_0000 + k * 0x1000,
            len: 0x100,
            readable: true,
            writable: false,
        });
    }
    let res_gpu_val = paired_abab(
        iters,
        |_| {
            legacy_manifest_validate_vec(black_box(&m_gpu)).unwrap();
            1
        },
        |_| {
            black_box(&m_gpu).validate().unwrap();
            1
        },
    );

    // 2. gpu_driver_sdk::GpuDriverTelemetry + GpuSdkProbeSummary JSON (write_json_into vs format!)
    let mut gpu_h = GpuDriverHarness::new(GpuDriverId(1), SimulatedGpuDevice::new_turing());
    let (tok_g, _) = gpu_h
        .start(
            GpuDriverManifest::default_turing("nv_tel", [0x5A; 32], 1),
            100,
        )
        .unwrap();
    let _ = gpu_h
        .fault_and_recover(GpuFaultReason::OperatorReset, 200)
        .unwrap();
    let tel = gpu_h.telemetry();
    let mut tel_buf = String::with_capacity(1024);
    let _ = tok_g;
    let res_gpu_tel = paired_abab(
        iters,
        |_| fnv1a_bytes(legacy_gpu_telemetry_json(black_box(tel)).as_bytes()),
        |_| {
            black_box(tel).write_json_into(&mut tel_buf);
            fnv1a_bytes(tel_buf.as_bytes())
        },
    );

    // 3. app_model: resolve_windows_placement_into (0-alloc reused vs legacy resolve_windows_placement + error)
    let profiles = vec![make_profile(
        "win_p",
        "Win 11",
        "vol0:/cranos/win11.img",
        true,
    )];
    let apps = vec![make_app(
        "win_app",
        "Beat Saber",
        AppSource::Windows,
        "C:\\Games\\BeatSaber\\Beat Saber.exe",
        AppBackend::Windows11Vm,
        ContainerTarget::Assigned(String::from("win_p")),
    )];
    let entries = sample_entries();
    let idx = CatalogIndex::build(&profiles, &apps, &entries);
    let mut win_out = ResolvedWindowsPlacement {
        exe_path: String::with_capacity(128),
        profile_id: String::with_capacity(32),
        image_path: String::with_capacity(64),
        overlay_id: String::with_capacity(64),
        shared: false,
        temporary: false,
    };
    let res_app_win = paired_abab(
        iters,
        |_| {
            let p = resolve_windows_placement(black_box(&apps[0]), black_box(&profiles)).unwrap();
            fnv1a_bytes(p.profile_id.as_bytes()) ^ fnv1a_bytes(p.overlay_id.as_bytes())
        },
        |_| {
            idx.resolve_windows_placement_into(
                black_box(&apps[0]),
                black_box(&profiles),
                &mut win_out,
            )
            .unwrap();
            fnv1a_bytes(win_out.profile_id.as_bytes()) ^ fnv1a_bytes(win_out.overlay_id.as_bytes())
        },
    );

    // 4. warm_handoff_quiesce: reconcile_on_boot_into + append_status_json_into vs format_sha256_hex + format!
    let mut l_legacy = WarmHandoffLedger::new();
    let mut l_fast = WarmHandoffLedger::new();
    for i in 1..=WARM_LEDGER_RING_CAPACITY as u64 {
        let rec = BorrowedWarmReceipt {
            handoff_id: i,
            source_kernel_sha256: [0x11; 32],
            target_kernel_sha256: [0x22; 32],
            target_slot: "slot_b",
            quiesce_us: 1000,
            trampoline_to_entry_us: 0,
            watchdog_armed: true,
        };
        l_legacy.record_aborted_borrowed(rec).unwrap();
        l_fast.record_aborted_borrowed(rec).unwrap();
    }
    let mut diag_buf = String::with_capacity(256);
    let mut st_buf = String::with_capacity(4096);
    let res_quiesce_rec = paired_abab(
        iters / 4,
        |i| {
            l_legacy.pending_receipt = Some(WarmHandoffReceipt {
                handoff_id: 200 + i as u64,
                source_kernel_sha256: [0x11; 32],
                target_kernel_sha256: [0x22; 32],
                target_slot: String::from("slot_b"),
                quiesce_us: 1000,
                trampoline_to_entry_us: 0,
                watchdog_armed: true,
                outcome: WarmHandoffOutcome::Pending,
            });
            match l_legacy.reconcile_on_boot([0x99; 32], 0, false) {
                BootReceiptReconciliation::SilentFailureWatchdogRolledBack {
                    diagnostic, ..
                } => fnv1a_bytes(diagnostic.as_bytes()),
                _ => 0,
            }
        },
        |i| {
            l_fast.pending_receipt = Some(WarmHandoffReceipt {
                handoff_id: 200 + i as u64,
                source_kernel_sha256: [0x11; 32],
                target_kernel_sha256: [0x22; 32],
                target_slot: String::from("slot_b"),
                quiesce_us: 1000,
                trampoline_to_entry_us: 0,
                watchdog_armed: true,
                outcome: WarmHandoffOutcome::Pending,
            });
            let _ = l_fast.reconcile_on_boot_into([0x99; 32], 0, false, &mut diag_buf);
            fnv1a_bytes(diag_buf.as_bytes())
        },
    );
    let res_quiesce_json = paired_abab(
        iters / 4,
        |_| fnv1a_bytes(l_legacy.to_status_json().as_bytes()),
        |_| {
            st_buf.clear();
            l_fast.append_status_json_into(&mut st_buf);
            fnv1a_bytes(st_buf.as_bytes())
        },
    );

    // 5. driver_sdk: DriverRegistry::write_receipts_json_into vs legacy_driver_receipts_json
    let mut drv_reg = DriverRegistry::new();
    for i in 0..16u32 {
        let mut dm = sample_driver_manifest(&format!("drv_{i}"), 1);
        dm.elf_sha256[0] = i as u8;
        drv_reg
            .record_trial(&dm, true, true, None, format!("trial {i} ok"))
            .unwrap();
        drv_reg.install(dm, true).unwrap();
    }
    let mut drv_json = String::with_capacity(8192);
    let res_drv_rec = paired_abab(
        iters / 4,
        |_| fnv1a_bytes(legacy_driver_receipts_json(black_box(&drv_reg)).as_bytes()),
        |_| {
            black_box(&drv_reg).write_receipts_json_into(&mut drv_json);
            fnv1a_bytes(drv_json.as_bytes())
        },
    );

    // 6. net_driver_sdk: embedded NicHostTelemetry + NetDriverSelftestSummary append_json_into vs format!
    let nic = MediatedNicHost::new(
        0,
        4,
        0,
        0x8086,
        0x10C9,
        [0x02, 0x43, 0x52, 0x4E, 0x04, 0x01],
    )
    .unwrap();
    let nic_t = nic.telemetry();
    let net_sum = NetDriverSelftestSummary {
        tx_packets: 128,
        rx_packets: 128,
        blocked_invalid_requests: 5,
        fault_recovery_cycles: 10,
        leaked_dma_bytes: 0,
        active_grants_after: 0,
        active_leases_after: 0,
    };
    let mut net_wrap_buf = String::with_capacity(1024);
    let res_net = paired_abab(
        iters,
        |_| {
            let s = format!(
                "{{\"nic\":{},\"selftest\":{}}}",
                legacy_nic_telemetry_json(black_box(nic_t)),
                legacy_net_selftest_json(black_box(&net_sum))
            );
            fnv1a_bytes(s.as_bytes())
        },
        |_| {
            net_wrap_buf.clear();
            net_wrap_buf.push_str("{\"nic\":");
            black_box(nic_t).append_json_into(&mut net_wrap_buf);
            net_wrap_buf.push_str(",\"selftest\":");
            black_box(&net_sum).append_json_into(&mut net_wrap_buf);
            net_wrap_buf.push('}');
            fnv1a_bytes(net_wrap_buf.as_bytes())
        },
    );

    println!("\n=== Stream 291 Paired ABAB Benchmarks ===");
    println!(
        "| Benchmark | Baseline (ns/op, allocs, B) | Optimized (ns/op, allocs, B) | Speedup |"
    );
    println!("|---|---:|---:|---:|");
    for (name, r) in [
        ("gpu::manifest_validate", res_gpu_val),
        ("gpu::telemetry_json_into", res_gpu_tel),
        ("app::windows_placement_into", res_app_win),
        ("quiesce::reconcile_boot_into", res_quiesce_rec),
        ("quiesce::status_json_into", res_quiesce_json),
        ("drv::receipts_json_into", res_drv_rec),
        ("net::embedded_json_append", res_net),
    ] {
        println!(
            "| {name} | {:.1} ns ({}, {} B) | {:.1} ns ({}, {} B) | {:.2}x |",
            r.ns_per_op_a,
            r.allocs_a,
            r.bytes_a,
            r.ns_per_op_b,
            r.allocs_b,
            r.bytes_b,
            r.speedup()
        );
    }

    if !cfg!(debug_assertions) {
        assert_eq!(res_gpu_val.allocs_b, 0);
        assert_eq!(res_gpu_tel.allocs_b, 0);
        assert_eq!(res_app_win.allocs_b, 0);
        assert_eq!(res_quiesce_json.allocs_b, 0);
        assert_eq!(res_drv_rec.allocs_b, 0);
        assert_eq!(res_net.allocs_b, 0);
        assert!(
            res_gpu_val.speedup() >= 1.2,
            "gpu::validate speedup < 1.2x: {:.2}",
            res_gpu_val.speedup()
        );
        assert!(
            res_gpu_tel.speedup() >= 1.5,
            "gpu::telemetry_json speedup < 1.5x: {:.2}",
            res_gpu_tel.speedup()
        );
        assert!(
            res_drv_rec.speedup() >= 1.5,
            "drv::receipts_json speedup < 1.5x: {:.2}",
            res_drv_rec.speedup()
        );
        assert!(
            res_net.speedup() >= 1.5,
            "net::embedded_json speedup < 1.5x: {:.2}",
            res_net.speedup()
        );
    }
}
