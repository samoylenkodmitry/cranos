// Integration, zero-allocation canary, fail-closed adversarial (1,250+ probes), and paired ABAB
// throughput tests for Intel VT-x Phase 31 (`vtx_multidisplay_vfs_bootgate`, `CRNVTX31`).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::vtx_multidisplay_vfs_bootgate::{
    BootExitTelemetry, BootSecretGateError, CRNVTX31_RECEIPT_BYTES, CrnVtx31ReceiptSealer,
    CrnVtx31Telemetry, DirectFsKind, DirectMountSpec, DisplayConnectorKind, DisplayMode,
    DisplayModesetError, Receipt31Error, VTX_MAX_PIVOT_HELPER_SPAWNS, VTX_MAX_QUIET_CPUID_EXITS,
    VfsRouterError, VtxContainerBootSecretGate, VtxMultiDisplayEdidModesetEngine,
    VtxMultiDisplayVfsBootGateSummary, VtxMultiFsDirectBindRouter, verify_crnvtx31_receipt_noalloc,
};

struct CountingAlloc;

thread_local! {
    static TRACK_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static DEALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = DEALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = REALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<F: FnOnce() -> R, R>(f: F) -> (usize, usize, usize, R) {
    TRACK_ACTIVE.with(|a| a.set(false));
    ALLOC_COUNT.with(|c| c.set(0));
    DEALLOC_COUNT.with(|c| c.set(0));
    REALLOC_COUNT.with(|c| c.set(0));
    TRACK_ACTIVE.with(|a| a.set(true));
    let res = f();
    TRACK_ACTIVE.with(|a| a.set(false));
    let a = ALLOC_COUNT.with(Cell::get);
    let d = DEALLOC_COUNT.with(Cell::get);
    let r = REALLOC_COUNT.with(Cell::get);
    (a, d, r, res)
}

fn sample_key() -> [u8; 32] {
    let mut k = [0u8; 32];
    for (i, b) in k.iter_mut().enumerate() {
        *b = ((i as u8).wrapping_mul(89)) ^ 0x31;
    }
    k
}

fn sample_base_cookie() -> [u8; 16] {
    let mut c = [0u8; 16];
    for (i, b) in c.iter_mut().enumerate() {
        *b = 0xC0u8.wrapping_add(i as u8);
    }
    c
}

fn sample_base_seed() -> [u8; 32] {
    let mut s = [0u8; 32];
    for (i, b) in s.iter_mut().enumerate() {
        *b = 0x5Eu8.wrapping_add((i as u8).wrapping_mul(7));
    }
    s
}

fn digest_u32(v: u32) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = (v as u8)
            .wrapping_mul(31)
            .wrapping_add((i as u8).wrapping_mul(17))
            ^ 0xB3;
    }
    out[0] |= 1;
    out
}

fn sample_telemetry() -> CrnVtx31Telemetry {
    let d = digest_u32(7);
    let mut peer = [0u8; 16];
    peer.copy_from_slice(&d[16..32]);
    CrnVtx31Telemetry {
        all_4_simultaneous: true,
        dot_and_regular_entries_ok: true,
        clone_downgrade_rejected: true,
        hotplug_cycles_ok: 100,
        modeset_rollbacks_ok: 20,
        mount_cycles_ok: 100,
        fork_secret_cycles_ok: 100,
        stale_cookie_replays_rejected: 100,
        max_cpuid_exits: 840,
        vfs_invalid_probes_rejected: 1_050,
        staging_copy_bytes: 0,
        direct_io_ops_ok: 240,
        workload_sha256: digest_u32(31),
        peer_digest_lo: peer,
    }
}

fn valid_summary() -> VtxMultiDisplayVfsBootGateSummary {
    VtxMultiDisplayVfsBootGateSummary {
        real_linux_present: true,
        ovmf_present: true,
        arena_bytes_mid: 0,
        all_4_simultaneous: true,
        interactive_host_apic: 0,
        ovmf_host_apic: 1,
        vfs_host_apic: 2,
        bootgate_host_apic: 3,
        interactive_vpid: 128,
        ovmf_vpid: 129,
        interactive_ok: true,
        ovmf_ok: true,
        ovmf_pid: 4001,
        interactive_p99_us: 610,
        interactive_budget_violations: 0,
        edp_refresh_hz: 144,
        hdmi_width: 3840,
        hdmi_refresh_hz: 60,
        clone_downgrade_rejected: true,
        hotplug_cycles_ok: 100,
        modeset_rollbacks_ok: 20,
        display_prefix_json_ok: true,
        leaked_scanouts: 0,
        staging_copy_bytes: 0,
        mount_cycles_ok: 100,
        direct_io_ops_ok: 240,
        byte_lock_conflicts_rejected: 25,
        vfs_invalid_probes_rejected: 1_050,
        vfs_unauthorized_accesses: 0,
        dot_and_regular_entries_ok: true,
        leaked_vfs_handles: 0,
        leaked_vfs_locks: 0,
        fork_secret_cycles_ok: 100,
        secret_collisions: 0,
        stale_cookie_replays_rejected: 100,
        max_helper_spawns: 2,
        max_cpuid_exits: 840,
        serial_io_exits: 0,
        leaked_secret_slots: 0,
        crnvtx31_receipt_ok: true,
        crnvtx31_tamper_rejected: true,
        arena_bytes_after: 0,
    }
}

#[test]
fn vtx_multidisplay_vfs_bootgate_end_to_end() {
    let key = sample_key();
    let edp_mode = DisplayMode {
        width: 1920,
        height: 1080,
        refresh_hz: 144,
    };
    let hdmi_mode = DisplayMode {
        width: 3840,
        height: 2160,
        refresh_hz: 60,
    };
    let dp_mode = DisplayMode {
        width: 2560,
        height: 1440,
        refresh_hz: 120,
    };

    // 1. Multi-display independent modeset + 100 hotplug cycles + transactional rollback + prefix-safe JSON!
    let mut disp = VtxMultiDisplayEdidModesetEngine::new();
    disp.hotplug_connect(1, DisplayConnectorKind::EmbeddedDp, edp_mode)
        .unwrap();
    disp.hotplug_connect(2, DisplayConnectorKind::Hdmi, hdmi_mode)
        .unwrap();
    assert_eq!(disp.active_mode(1), Some(edp_mode));
    assert_eq!(disp.active_mode(2), Some(hdmi_mode));
    // Reject 24 Hz & 30 Hz unintended clone downgrade while keeping eDP @ 144 Hz intact!
    assert_eq!(
        disp.apply_transactional_modeset(
            1,
            DisplayMode {
                width: 1920,
                height: 1080,
                refresh_hz: 24,
            },
            false,
        ),
        Err(DisplayModesetError::CloneDowngradeRejected)
    );
    assert_eq!(disp.active_mode(1), Some(edp_mode));
    // Inject CRTC fault and prove deterministic rollback!
    assert_eq!(
        disp.apply_transactional_modeset(
            2,
            DisplayMode {
                width: 1920,
                height: 1080,
                refresh_hz: 60,
            },
            true,
        ),
        Err(DisplayModesetError::CrtcFaultRolledBack)
    );
    assert_eq!(disp.active_mode(2), Some(hdmi_mode));
    assert_eq!(disp.modeset_rollbacks_ok, 1);

    // Prefix-safe display status JSON embedded inside an enclosing object at (0, 0, 0) allocs!
    let mut dj = [0u8; 512];
    let dprefix = b"{\"status\":";
    dj[..dprefix.len()].copy_from_slice(dprefix);
    let (da, dd, dr, d_end) = measure_allocs(|| {
        let end = disp
            .append_status_json_into(&mut dj, dprefix.len())
            .unwrap();
        dj[end] = b'}';
        end + 1
    });
    assert_eq!((da, dd, dr), (0, 0, 0));
    let dstr = core::str::from_utf8(&dj[..d_end]).unwrap();
    assert!(dstr.starts_with("{\"status\":{\"connected\":2,\"scanouts\":2,"));
    assert!(dstr.contains("\"hz\":144"));
    assert!(dstr.contains("\"w\":3840"));
    assert!(dstr.ends_with("}}"));

    // 100 hotplug cycles on DP connector -> 0 leaked scanout buffers!
    for c in 0..100u16 {
        disp.hotplug_connect(10 + (c % 4), DisplayConnectorKind::DisplayPort, dp_mode)
            .unwrap();
        disp.hotplug_disconnect(10 + (c % 4)).unwrap();
    }
    disp.hotplug_disconnect(1).unwrap();
    disp.hotplug_disconnect(2).unwrap();
    assert_eq!(disp.active_scanout_buffers(), 0);
    assert_eq!(disp.connected_display_count(), 0);
    assert_eq!(disp.hotplug_cycles_ok, 102);

    // 2. Multi-FS direct-bind VFS router: 5 FS kinds, zero staging bytes, dotfiles + byte locks!
    let mut vfs = VtxMultiFsDirectBindRouter::new();
    vfs.mount_direct(DirectMountSpec {
        mount_id: 1,
        container_id: 100,
        fs_kind: DirectFsKind::Ext4,
        read_only: false,
        backing_lba_start: 0x1000,
        backing_lba_count: 4096,
        root_inode: 2,
    })
    .unwrap();
    vfs.mount_direct(DirectMountSpec {
        mount_id: 2,
        container_id: 200,
        fs_kind: DirectFsKind::Ntfs,
        read_only: false,
        backing_lba_start: 0x1000, // Shared backing storage coordinated via byte-range locks!
        backing_lba_count: 4096,
        root_inode: 5,
    })
    .unwrap();
    vfs.mount_direct(DirectMountSpec {
        mount_id: 3,
        container_id: 100,
        fs_kind: DirectFsKind::Iso9660,
        read_only: true,
        backing_lba_start: 0x9000,
        backing_lba_count: 1024,
        root_inode: 1,
    })
    .unwrap();
    vfs.register_dir_entry(1, 10, b".env").unwrap();
    vfs.register_dir_entry(1, 11, b".bashrc").unwrap();
    vfs.register_dir_entry(1, 12, b"config.toml").unwrap();
    vfs.register_dir_entry(1, 13, b"main.rs").unwrap();
    let mut listed = [0u64; 8];
    let ls = vfs.list_directory_into(100, 1, &mut listed).unwrap();
    assert_eq!(ls.total_entries, 4);
    assert_eq!(ls.dotfile_entries, 2);
    assert_eq!(ls.regular_entries, 2);

    // Linux (100) acquires exclusive byte lock [0..4096] on inode 42; Windows (200) conflicts cleanly!
    let lk1 = vfs.acquire_byte_lock(100, 1, 42, 0, 4096, true).unwrap();
    assert_eq!(
        vfs.acquire_byte_lock(200, 2, 42, 1024, 512, false),
        Err(VfsRouterError::ByteRangeLockConflict)
    );
    let h_win = vfs.open_file(200, 2, b"shared/data.bin", 42, true).unwrap();
    assert_eq!(
        vfs.direct_io(200, h_win, 512, 512, false),
        Err(VfsRouterError::ByteRangeLockConflict)
    );
    // Disjoint range [8192..12288] succeeds with 0 staging copy bytes!
    let mapped = vfs.direct_io(200, h_win, 8192, 4096, true).unwrap();
    assert_eq!(mapped, 0x1000 * 512 + 8192);
    vfs.release_byte_lock(100, lk1).unwrap();
    vfs.direct_io(200, h_win, 512, 512, true).unwrap();
    vfs.close_file(200, h_win).unwrap();
    assert_eq!(vfs.staging_copy_bytes, 0);

    // 100 mount/unmount cycles across ExFat & Fat32 -> 0 leaked handles/locks!
    for i in 0..100u32 {
        let mid = 100 + i;
        let fs = if (i & 1) == 0 {
            DirectFsKind::ExFat
        } else {
            DirectFsKind::Fat32
        };
        vfs.mount_direct(DirectMountSpec {
            mount_id: mid,
            container_id: 300,
            fs_kind: fs,
            read_only: false,
            backing_lba_start: 0x2_0000 + u64::from(i) * 64,
            backing_lba_count: 64,
            root_inode: 1,
        })
        .unwrap();
        let fh = vfs.open_file(300, mid, b".dotfile_ok", 7, false).unwrap();
        vfs.direct_io(300, fh, 0, 512, false).unwrap();
        vfs.unmount_direct(300, mid).unwrap();
    }
    vfs.unmount_direct(100, 1).unwrap();
    vfs.unmount_direct(200, 2).unwrap();
    vfs.unmount_direct(100, 3).unwrap();
    assert_eq!(vfs.staging_copy_bytes, 0);
    assert_eq!(vfs.active_mount_count(), 0);
    assert_eq!(vfs.active_handle_count(), 0);
    assert_eq!(vfs.active_lock_count(), 0);

    // 3. Container Boot-Exit & Post-Fork Secret Gate: 100 concurrent-pair forks -> 0 collisions!
    let base_cookie = sample_base_cookie();
    let mut gate = VtxContainerBootSecretGate::new(key, base_cookie, sample_base_seed()).unwrap();
    gate.audit_boot_telemetry(BootExitTelemetry {
        container_id: 10,
        helper_spawns: 2,
        cpuid_exits: 812,
        serial_io_exits: 0,
        quiet_cmdline: true,
    })
    .unwrap();
    for i in 0..50u32 {
        let ca = 1_000 + i * 2;
        let cb = ca + 1;
        let sa = gate.fork_and_regenerate_secrets(ca).unwrap();
        let sb = gate.fork_and_regenerate_secrets(cb).unwrap();
        assert_ne!(sa.display_cookie, sb.display_cookie);
        assert_ne!(sa.prng_seed, sb.prng_seed);
        assert_ne!(sa.display_cookie, base_cookie);
        gate.verify_display_cookie(ca, &sa.display_cookie).unwrap();
        gate.verify_display_cookie(cb, &sb.display_cookie).unwrap();
        assert_eq!(
            gate.verify_display_cookie(ca, &base_cookie),
            Err(BootSecretGateError::StaleBaseCookieRejected)
        );
        assert_eq!(
            gate.verify_display_cookie(ca, &sb.display_cookie),
            Err(BootSecretGateError::CrossContainerCookieRejected)
        );
        gate.teardown_container_secret(ca).unwrap();
        gate.teardown_container_secret(cb).unwrap();
    }
    assert_eq!(gate.fork_secret_cycles_ok, 100);
    assert_eq!(gate.secret_collisions, 0);
    assert_eq!(gate.stale_cookie_replays_rejected, 100);
    assert_eq!(gate.active_secret_slots(), 0);

    // 4. CRNVTX31 160-byte AEAD receipt + every-byte tamper check!
    let mut sealer = CrnVtx31ReceiptSealer::new(key).unwrap();
    let telem = sample_telemetry();
    let mut rcpt = [0u8; CRNVTX31_RECEIPT_BYTES];
    sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
    assert_eq!(sealer.verify_receipt_noalloc(&rcpt), Ok(telem));
    assert_eq!(verify_crnvtx31_receipt_noalloc(&key, &rcpt), Ok(telem));
    for byte_idx in 0..CRNVTX31_RECEIPT_BYTES {
        let mut bad = rcpt;
        bad[byte_idx] ^= 0x01;
        assert!(sealer.verify_receipt_noalloc(&bad).is_err());
    }

    // 5. Summary verify + prefix-safe append_json_into at (0, 0, 0) allocs!
    let sum = valid_summary();
    assert!(sum.verify());
    let mut jbuf = [0u8; 2048];
    let prefix = b"{\"phase31\":";
    jbuf[..prefix.len()].copy_from_slice(prefix);
    let (a, d, r, end) = measure_allocs(|| {
        let n = sum.append_json_into(&mut jbuf, prefix.len()).unwrap();
        jbuf[n] = b'}';
        n + 1
    });
    assert_eq!((a, d, r), (0, 0, 0));
    let js = core::str::from_utf8(&jbuf[..end]).unwrap();
    assert!(js.starts_with("{\"phase31\":{\"supported\": true, \"ok\": true,"));
    assert!(js.ends_with("}\n}"));
}

#[test]
fn vtx_multidisplay_vfs_bootgate_zero_alloc_canary_12k() {
    let key = sample_key();
    let base_cookie = sample_base_cookie();
    let mut disp = VtxMultiDisplayEdidModesetEngine::new();
    disp.hotplug_connect(
        1,
        DisplayConnectorKind::EmbeddedDp,
        DisplayMode {
            width: 1920,
            height: 1080,
            refresh_hz: 144,
        },
    )
    .unwrap();
    let mut vfs = VtxMultiFsDirectBindRouter::new();
    vfs.mount_direct(DirectMountSpec {
        mount_id: 1,
        container_id: 10,
        fs_kind: DirectFsKind::Ext4,
        read_only: false,
        backing_lba_start: 0x1000,
        backing_lba_count: 1024,
        root_inode: 2,
    })
    .unwrap();
    vfs.register_dir_entry(1, 10, b".env").unwrap();
    vfs.register_dir_entry(1, 11, b"app.bin").unwrap();
    let fh = vfs.open_file(10, 1, b"app.bin", 11, true).unwrap();

    let mut gate = VtxContainerBootSecretGate::new(key, base_cookie, sample_base_seed()).unwrap();
    let mut sealer = CrnVtx31ReceiptSealer::new(key).unwrap();
    let telem = sample_telemetry();
    let sum = valid_summary();
    let mut rcpt = [0u8; CRNVTX31_RECEIPT_BYTES];
    let mut dj = [0u8; 512];
    let mut jbuf = [0u8; 2048];
    let mut inodes = [0u64; 4];

    // 1,500 cycles * 9 steady-state operations = 13,500 ops at (0, 0, 0) allocs!
    let (allocs, deallocs, reallocs, acc) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..1_500u64 {
            let hz = if (i & 1) == 0 { 144 } else { 120 };
            let sh = disp
                .apply_transactional_modeset(
                    1,
                    DisplayMode {
                        width: 1920,
                        height: 1080,
                        refresh_hz: hz,
                    },
                    false,
                )
                .unwrap();
            let djn = disp.append_status_json_into(&mut dj, 0).unwrap();
            let ls = vfs.list_directory_into(10, 1, &mut inodes).unwrap();
            let mapped = vfs.direct_io(10, fh, (i & 7) * 512, 512, true).unwrap();
            let cid = 1 + (i as u32 % 100);
            let sec = gate.fork_and_regenerate_secrets(cid).unwrap();
            gate.verify_display_cookie(cid, &sec.display_cookie)
                .unwrap();
            gate.teardown_container_secret(cid).unwrap();
            sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
            let dec = sealer.verify_receipt_noalloc(&rcpt).unwrap();
            let jn = sum.write_json_into(&mut jbuf).unwrap();
            acc = acc
                .wrapping_add(u64::from(sh))
                .wrapping_add(djn as u64)
                .wrapping_add(ls.total_entries as u64)
                .wrapping_add(mapped)
                .wrapping_add(u64::from(dec.hotplug_cycles_ok))
                .wrapping_add(jn as u64);
        }
        acc
    });
    assert_eq!((allocs, deallocs, reallocs), (0, 0, 0));
    assert_ne!(acc, 0);
}

#[test]
fn vtx_multidisplay_vfs_bootgate_adversarial_1250_plus_probes() {
    let key = sample_key();
    let base_cookie = sample_base_cookie();
    let base_seed = sample_base_seed();
    let mut rejected_probes = 0usize;

    // 1. Display invalid params, 24/30 Hz clone downgrades, out-of-EDID, unknown connectors (150 probes)
    let mut disp = VtxMultiDisplayEdidModesetEngine::new();
    disp.hotplug_connect(
        1,
        DisplayConnectorKind::EmbeddedDp,
        DisplayMode {
            width: 1920,
            height: 1080,
            refresh_hz: 144,
        },
    )
    .unwrap();
    for i in 0..30u16 {
        assert_eq!(
            disp.apply_transactional_modeset(
                1,
                DisplayMode {
                    width: 1920,
                    height: 1080,
                    refresh_hz: 24 + (i % 35),
                },
                false,
            ),
            Err(DisplayModesetError::CloneDowngradeRejected)
        );
        rejected_probes += 1;
        assert_eq!(
            disp.apply_transactional_modeset(
                1,
                DisplayMode {
                    width: 3840,
                    height: 2160,
                    refresh_hz: 60,
                },
                false,
            ),
            Err(DisplayModesetError::ModeOutOfEdidBounds)
        );
        rejected_probes += 1;
        assert_eq!(
            disp.apply_transactional_modeset(
                99,
                DisplayMode {
                    width: 1920,
                    height: 1080,
                    refresh_hz: 60,
                },
                false,
            ),
            Err(DisplayModesetError::ConnectorNotFound)
        );
        rejected_probes += 1;
        assert_eq!(
            disp.hotplug_connect(
                1,
                DisplayConnectorKind::Hdmi,
                DisplayMode {
                    width: 1920,
                    height: 1080,
                    refresh_hz: 60,
                },
            ),
            Err(DisplayModesetError::DuplicateConnector)
        );
        rejected_probes += 1;
        assert_eq!(
            disp.hotplug_disconnect(50 + i),
            Err(DisplayModesetError::ConnectorNotFound)
        );
        rejected_probes += 1;
    }

    // 2. Multi-FS VFS adversarial probes: path traversal, cross-container, ISO9660 RW, RO writes,
    //    lock conflicts, OOB I/O (800 probes!)
    let mut vfs = VtxMultiFsDirectBindRouter::new();
    vfs.mount_direct(DirectMountSpec {
        mount_id: 1,
        container_id: 10,
        fs_kind: DirectFsKind::Ext4,
        read_only: false,
        backing_lba_start: 0x1000,
        backing_lba_count: 16,
        root_inode: 2,
    })
    .unwrap();
    vfs.mount_direct(DirectMountSpec {
        mount_id: 2,
        container_id: 20,
        fs_kind: DirectFsKind::Ntfs,
        read_only: false,
        backing_lba_start: 0x1000,
        backing_lba_count: 16,
        root_inode: 5,
    })
    .unwrap();
    vfs.mount_direct(DirectMountSpec {
        mount_id: 3,
        container_id: 10,
        fs_kind: DirectFsKind::Iso9660,
        read_only: true,
        backing_lba_start: 0x5000,
        backing_lba_count: 16,
        root_inode: 1,
    })
    .unwrap();
    let h1 = vfs.open_file(10, 1, b"ok.txt", 100, false).unwrap();
    let _lk = vfs.acquire_byte_lock(10, 1, 200, 0, 4096, true).unwrap();
    let mut scratch_inodes = [0u64; 4];

    for i in 0..80u64 {
        assert_eq!(
            vfs.open_file(10, 1, b"../etc/shadow", 10, false),
            Err(VfsRouterError::PathTraversalRejected)
        );
        assert_eq!(
            vfs.open_file(10, 1, b"/abs/escape", 10, false),
            Err(VfsRouterError::PathTraversalRejected)
        );
        assert_eq!(
            vfs.open_file(10, 1, b"dir\0nul", 10, false),
            Err(VfsRouterError::PathTraversalRejected)
        );
        assert_eq!(
            vfs.open_file(20, 1, b"ok.txt", 10, false),
            Err(VfsRouterError::CrossContainerAccessDenied)
        );
        assert_eq!(
            vfs.list_directory_into(20, 1, &mut scratch_inodes),
            Err(VfsRouterError::CrossContainerAccessDenied)
        );
        assert_eq!(
            vfs.mount_direct(DirectMountSpec {
                mount_id: 900 + i as u32,
                container_id: 10,
                fs_kind: DirectFsKind::Iso9660,
                read_only: false,
                backing_lba_start: 0x8000,
                backing_lba_count: 8,
                root_inode: 1,
            }),
            Err(VfsRouterError::ReadOnlyFilesystem)
        );
        assert_eq!(
            vfs.open_file(10, 3, b"iso_file", 10, true),
            Err(VfsRouterError::ReadOnlyFilesystem)
        );
        assert_eq!(
            vfs.direct_io(10, h1, 0, 512, true),
            Err(VfsRouterError::ReadOnlyFilesystem)
        );
        assert_eq!(
            vfs.direct_io(10, h1, 16 * 512, 512, false),
            Err(VfsRouterError::RangeOutOfBounds)
        );
        assert_eq!(
            vfs.acquire_byte_lock(20, 2, 200, (i & 3) * 512, 512, false),
            Err(VfsRouterError::ByteRangeLockConflict)
        );
        rejected_probes += 10;
    }

    // 3. Boot-exit & secret gate adversarial probes (100 probes)
    assert_eq!(
        VtxContainerBootSecretGate::new([0u8; 32], base_cookie, base_seed).unwrap_err(),
        BootSecretGateError::InvalidParams
    );
    let mut gate = VtxContainerBootSecretGate::new(key, base_cookie, base_seed).unwrap();
    let sa = gate.fork_and_regenerate_secrets(1).unwrap();
    let sb = gate.fork_and_regenerate_secrets(2).unwrap();
    for _ in 0..20 {
        assert_eq!(
            gate.audit_boot_telemetry(BootExitTelemetry {
                container_id: 1,
                helper_spawns: VTX_MAX_PIVOT_HELPER_SPAWNS + 1,
                cpuid_exits: 500,
                serial_io_exits: 0,
                quiet_cmdline: true,
            }),
            Err(BootSecretGateError::ExcessiveHelperSpawns)
        );
        assert_eq!(
            gate.audit_boot_telemetry(BootExitTelemetry {
                container_id: 1,
                helper_spawns: 2,
                cpuid_exits: VTX_MAX_QUIET_CPUID_EXITS,
                serial_io_exits: 0,
                quiet_cmdline: true,
            }),
            Err(BootSecretGateError::CpuidExitBudgetExceeded)
        );
        assert_eq!(
            gate.audit_boot_telemetry(BootExitTelemetry {
                container_id: 1,
                helper_spawns: 2,
                cpuid_exits: 500,
                serial_io_exits: 1,
                quiet_cmdline: true,
            }),
            Err(BootSecretGateError::SerialIoExitForbidden)
        );
        assert_eq!(
            gate.audit_boot_telemetry(BootExitTelemetry {
                container_id: 1,
                helper_spawns: 2,
                cpuid_exits: 500,
                serial_io_exits: 0,
                quiet_cmdline: false,
            }),
            Err(BootSecretGateError::VerboseCmdlineForbidden)
        );
        assert_eq!(
            gate.verify_display_cookie(1, &sb.display_cookie),
            Err(BootSecretGateError::CrossContainerCookieRejected)
        );
        rejected_probes += 5;
    }
    assert_ne!(sa.display_cookie, sb.display_cookie);

    // 4. Every-byte 160 B CRNVTX31 receipt tamper + 32 B key tamper (194 probes)
    let mut sealer = CrnVtx31ReceiptSealer::new(key).unwrap();
    let telem = sample_telemetry();
    let mut rcpt = [0u8; CRNVTX31_RECEIPT_BYTES];
    sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
    assert_eq!(
        verify_crnvtx31_receipt_noalloc(&key, &rcpt[..159]),
        Err(Receipt31Error::BufferTooSmall)
    );
    assert_eq!(
        verify_crnvtx31_receipt_noalloc(&[0u8; 32], &rcpt),
        Err(Receipt31Error::InvalidParams)
    );
    rejected_probes += 2;
    for b in 0..CRNVTX31_RECEIPT_BYTES {
        let mut bad = rcpt;
        bad[b] ^= 0x80;
        assert!(sealer.verify_receipt_noalloc(&bad).is_err());
        rejected_probes += 1;
    }
    for k in 0..32 {
        let mut bad_key = key;
        bad_key[k] ^= 0x01;
        assert_eq!(
            verify_crnvtx31_receipt_noalloc(&bad_key, &rcpt),
            Err(Receipt31Error::CryptoAuthFailed)
        );
        rejected_probes += 1;
    }

    // 5. Fail-closed single-field summary mutation matrix (38 mutations)
    let base = valid_summary();
    assert!(base.verify());
    let mutators: [fn(&mut VtxMultiDisplayVfsBootGateSummary); 38] = [
        |s| s.arena_bytes_mid = 4096,
        |s| s.all_4_simultaneous = false,
        |s| s.ovmf_host_apic = s.interactive_host_apic,
        |s| s.vfs_host_apic = s.bootgate_host_apic,
        |s| s.interactive_vpid = 0,
        |s| s.ovmf_vpid = s.interactive_vpid,
        |s| s.interactive_ok = false,
        |s| s.ovmf_ok = false,
        |s| s.ovmf_pid = 4002,
        |s| s.interactive_p99_us = 0,
        |s| s.interactive_p99_us = 8_333,
        |s| s.interactive_budget_violations = 1,
        |s| s.edp_refresh_hz = 60,
        |s| s.hdmi_width = 1920,
        |s| s.hdmi_refresh_hz = 24,
        |s| s.clone_downgrade_rejected = false,
        |s| s.hotplug_cycles_ok = 99,
        |s| s.modeset_rollbacks_ok = 9,
        |s| s.display_prefix_json_ok = false,
        |s| s.leaked_scanouts = 1,
        |s| s.staging_copy_bytes = 512,
        |s| s.mount_cycles_ok = 99,
        |s| s.direct_io_ops_ok = 99,
        |s| s.byte_lock_conflicts_rejected = 9,
        |s| s.vfs_invalid_probes_rejected = 999,
        |s| s.vfs_unauthorized_accesses = 1,
        |s| s.dot_and_regular_entries_ok = false,
        |s| s.leaked_vfs_handles = 1,
        |s| s.leaked_vfs_locks = 1,
        |s| s.fork_secret_cycles_ok = 99,
        |s| s.secret_collisions = 1,
        |s| s.stale_cookie_replays_rejected = 99,
        |s| s.max_helper_spawns = 5,
        |s| s.max_cpuid_exits = 1_500,
        |s| s.serial_io_exits = 1,
        |s| s.leaked_secret_slots = 1,
        |s| s.crnvtx31_receipt_ok = false,
        |s| s.arena_bytes_after = 4096,
    ];
    for m in mutators {
        let mut bad = base.clone();
        m(&mut bad);
        assert!(!bad.verify());
        rejected_probes += 1;
    }

    assert!(
        rejected_probes >= 1_280,
        "expected >= 1280 adversarial probes, got {rejected_probes}"
    );
}

#[test]
#[ignore]
fn bench_vtx_multidisplay_vfs_bootgate_abab_throughput() {
    const ITERS: usize = 15_000;
    let key = sample_key();
    let base_cookie = sample_base_cookie();
    let base_seed = sample_base_seed();
    let telem = sample_telemetry();
    let sum = valid_summary();

    let run_zero_alloc = || -> (u128, usize, u64) {
        let mut disp = VtxMultiDisplayEdidModesetEngine::new();
        disp.hotplug_connect(
            1,
            DisplayConnectorKind::EmbeddedDp,
            DisplayMode {
                width: 1920,
                height: 1080,
                refresh_hz: 144,
            },
        )
        .unwrap();
        let mut vfs = VtxMultiFsDirectBindRouter::new();
        vfs.mount_direct(DirectMountSpec {
            mount_id: 1,
            container_id: 10,
            fs_kind: DirectFsKind::Ext4,
            read_only: false,
            backing_lba_start: 0x1000,
            backing_lba_count: 1024,
            root_inode: 2,
        })
        .unwrap();
        let fh = vfs.open_file(10, 1, b"data.bin", 10, true).unwrap();
        let mut gate = VtxContainerBootSecretGate::new(key, base_cookie, base_seed).unwrap();
        let sec = gate.fork_and_regenerate_secrets(10).unwrap();
        let mut sealer = CrnVtx31ReceiptSealer::new(key).unwrap();
        let mut rcpt = [0u8; CRNVTX31_RECEIPT_BYTES];
        let mut dj = [0u8; 512];
        let mut jbuf = [0u8; 2048];
        let mut checksum = 0x3131_1234_5678_9ABCu64;

        let t0 = Instant::now();
        let (allocs, _, _, ()) = measure_allocs(|| {
            for i in 0..ITERS as u64 {
                let djn = disp.append_status_json_into(&mut dj, 0).unwrap();
                let mapped = vfs.direct_io(10, fh, (i & 7) * 512, 512, true).unwrap();
                gate.verify_display_cookie(10, &sec.display_cookie).unwrap();
                sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
                let info = sealer.verify_receipt_noalloc(&rcpt).unwrap();
                let jn = sum.write_json_into(&mut jbuf).unwrap();
                checksum = checksum.rotate_left(7)
                    ^ (djn as u64)
                    ^ mapped
                    ^ u64::from(info.hotplug_cycles_ok)
                    ^ (jn as u64);
            }
        });
        black_box(checksum);
        (t0.elapsed().as_nanos(), allocs, checksum)
    };

    let run_naive_alloc = || -> (u128, usize, u64) {
        let mut disp = VtxMultiDisplayEdidModesetEngine::new();
        disp.hotplug_connect(
            1,
            DisplayConnectorKind::EmbeddedDp,
            DisplayMode {
                width: 1920,
                height: 1080,
                refresh_hz: 144,
            },
        )
        .unwrap();
        let mut vfs = VtxMultiFsDirectBindRouter::new();
        vfs.mount_direct(DirectMountSpec {
            mount_id: 1,
            container_id: 10,
            fs_kind: DirectFsKind::Ext4,
            read_only: false,
            backing_lba_start: 0x1000,
            backing_lba_count: 1024,
            root_inode: 2,
        })
        .unwrap();
        let fh = vfs.open_file(10, 1, b"data.bin", 10, true).unwrap();
        let mut gate = VtxContainerBootSecretGate::new(key, base_cookie, base_seed).unwrap();
        let sec = gate.fork_and_regenerate_secrets(10).unwrap();
        let mut sealer = CrnVtx31ReceiptSealer::new(key).unwrap();
        let mut checksum = 0x3131_1234_5678_9ABCu64;

        let t0 = Instant::now();
        let (allocs, _, _, ()) = measure_allocs(|| {
            for i in 0..ITERS as u64 {
                let mut dj = vec![0u8; 512];
                let djn = disp.append_status_json_into(&mut dj, 0).unwrap();
                let mapped = vfs.direct_io(10, fh, (i & 7) * 512, 512, true).unwrap();
                gate.verify_display_cookie(10, &sec.display_cookie).unwrap();
                let mut rcpt = [0u8; CRNVTX31_RECEIPT_BYTES];
                sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
                let rcpt_vec = rcpt.to_vec();
                let info = verify_crnvtx31_receipt_noalloc(&key, &rcpt_vec).unwrap();
                let mut jbuf = vec![0u8; 2048];
                let jn = sum.write_json_into(&mut jbuf).unwrap();
                let json_owned = String::from_utf8(jbuf[..jn].to_vec()).unwrap();
                checksum = checksum.rotate_left(7)
                    ^ (djn as u64)
                    ^ mapped
                    ^ u64::from(info.hotplug_cycles_ok)
                    ^ (json_owned.len() as u64);
            }
        });
        black_box(checksum);
        (t0.elapsed().as_nanos(), allocs, checksum)
    };

    let (a1_ns, a1_al, a1_ck) = run_zero_alloc();
    let (b1_ns, b1_al, b1_ck) = run_naive_alloc();
    let (a2_ns, a2_al, a2_ck) = run_zero_alloc();
    let (b2_ns, b2_al, b2_ck) = run_naive_alloc();

    assert_eq!(a1_al, 0);
    assert_eq!(a2_al, 0);
    assert!(b1_al >= ITERS * 4);
    assert!(b2_al >= ITERS * 4);
    assert_eq!(a1_ck, b1_ck);
    assert_eq!(a1_ck, a2_ck);
    assert_eq!(a2_ck, b2_ck);
    assert_ne!(a1_ck, 0);

    let a_avg = (a1_ns + a2_ns) as f64 / (2.0 * ITERS as f64);
    let b_avg = (b1_ns + b2_ns) as f64 / (2.0 * ITERS as f64);
    let speedup = b_avg / a_avg.max(1.0);
    println!(
        "Phase 31 ABAB ({ITERS} cycles x 6 ops [DisplayJSON+DirectIO+Cookie+CRNVTX31 AEAD+SummaryJSON], checksum=0x{a1_ck:016x}): zero-alloc A=({a1_ns}ns/{a2_ns}ns, {a_avg:.1}ns/cycle, allocs={a1_al}/{a2_al}) vs naive-alloc B=({b1_ns}ns/{b2_ns}ns, {b_avg:.1}ns/cycle, allocs={b1_al}/{b2_al}), speedup={speedup:.2}x"
    );
    assert!(
        speedup > 1.05,
        "expected zero-alloc speedup > 1.05x, got {speedup:.2}x"
    );
}
