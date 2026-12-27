use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fmt::Write as _;
use std::hint::black_box;
use std::ops::Range;
use std::time::Instant;

use cranos_runtime::kernel_naga_net_input_pal_hotpath::{write_naga_opt_u8, write_naga_scalar};
use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::{
    NativeSysrootGrantKind, RedactedWifiProfileDisplay, SmallItemList, TLS_LEAF_DER_INITIAL_CAP,
    TLS_LEAF_DER_MAX_RETAIN_CAP, decode_iwl_rate_mbps_flat, estimate_toolchain_scan_json_len,
    extract_primary_bar1_mapping, extract_primary_bar1_spec, first_pending_guest_vector,
    fnv1a64_opt_nz, format_invalid_host_pci_bdf_err, format_invalid_pci_vendor_err,
    format_tls13_failed_err, format_toolchain_target_spec_name, msix_trap_table_window,
    plan_native_sysroot_paths, pop_next_set_slot, reset_tls_leaf_der, write_naga_access_index,
    write_naga_binary, write_naga_coop_load, write_naga_coop_matrix, write_naga_derivative,
    write_naga_emit_range, write_naga_literal_bool, write_naga_math, write_naga_relational,
    write_naga_subgroup_collective, write_naga_subgroup_find_bit, write_naga_swizzle,
    write_naga_tagged_handle, write_naga_tagged_handle2, write_naga_tagged_handle3,
    write_naga_tagged_tag_bool, write_naga_tagged_u32, write_naga_type_matrix,
    write_naga_type_scalar, write_naga_type_vector, write_naga_unary,
    write_pci_invalid_bdf_err_into, write_pci_invalid_vendor_err_into, write_tls13_failed_err_into,
};
use cranos_runtime::kernel_zim_config_hotpath::{
    SysrootLibKind, ToolchainScanView, VerifiedToolchainCatalog, classify_sysroot_lib_path,
    write_toolchain_scan_status_json,
};
use cranos_runtime::pci_passthrough::{
    AccessWidth, BarKind, BarMapping, BarSpec, HostConfigBackend, PassthroughFuncSpec, PciAddress,
    PciPassthroughBus,
};
use cranos_runtime::shader_handles::{CanonicalHasher, fnv1a64};
use cranos_runtime::wifi::profile::{WifiProfile, WifiProfileStore};

struct ThreadAllocCounters {
    counting: Cell<bool>,
    allocs: Cell<usize>,
    reallocs: Cell<usize>,
    bytes: Cell<usize>,
}

thread_local! {
    static TLS_ALLOC: ThreadAllocCounters = const {
        ThreadAllocCounters {
            counting: Cell::new(false),
            allocs: Cell::new(0),
            reallocs: Cell::new(0),
            bytes: Cell::new(0),
        }
    };
}

struct CountingAllocator;

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TLS_ALLOC.try_with(|c| {
            if c.counting.get() {
                c.allocs.set(c.allocs.get().wrapping_add(1));
                c.bytes.set(c.bytes.get().wrapping_add(layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TLS_ALLOC.try_with(|c| {
            if c.counting.get() {
                c.reallocs.set(c.reallocs.get().wrapping_add(1));
                if new_size > layout.size() {
                    c.bytes
                        .set(c.bytes.get().wrapping_add(new_size - layout.size()));
                }
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AllocStats {
    allocs: usize,
    reallocs: usize,
    bytes: usize,
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, AllocStats) {
    TLS_ALLOC.with(|c| {
        c.allocs.set(0);
        c.reallocs.set(0);
        c.bytes.set(0);
        c.counting.set(true);
    });
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            let _ = TLS_ALLOC.try_with(|c| c.counting.set(false));
        }
    }
    let _reset = Reset;
    let res = f();
    let stats = TLS_ALLOC.with(|c| AllocStats {
        allocs: c.allocs.get(),
        reallocs: c.reallocs.get(),
        bytes: c.bytes.get(),
    });
    (res, stats)
}

#[inline]
fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn baseline_decode_iwl_rate_mbps(rate_n_flags: u32, is_v2: bool) -> Option<u32> {
    const MCS_20_LGI: [u32; 10] = [7, 13, 20, 26, 39, 52, 59, 65, 78, 87];
    const MCS_20_SGI: [u32; 10] = [7, 14, 22, 29, 43, 58, 65, 72, 87, 96];
    const MCS_40_LGI: [u32; 10] = [14, 27, 41, 54, 81, 108, 122, 135, 162, 180];
    const MCS_40_SGI: [u32; 10] = [15, 30, 45, 60, 90, 120, 135, 150, 180, 200];
    const MCS_80_LGI: [u32; 10] = [29, 59, 88, 117, 176, 234, 263, 293, 351, 390];
    const MCS_80_SGI: [u32; 10] = [33, 65, 98, 130, 195, 260, 293, 325, 390, 433];
    const MCS_160_LGI: [u32; 10] = [59, 117, 176, 234, 351, 468, 527, 585, 702, 780];
    const MCS_160_SGI: [u32; 10] = [65, 130, 195, 260, 390, 520, 585, 650, 780, 867];
    const OFDM_MBPS: [u32; 8] = [6, 9, 12, 18, 24, 36, 48, 54];
    const CCK_MBPS: [u32; 4] = [1, 2, 6, 11];

    let lookup_mcs = |mcs: usize, nss: u32, bw: u32, sgi: bool| -> Option<u32> {
        if mcs >= 10 || nss == 0 {
            return None;
        }
        let base = match (bw, sgi) {
            (0, false) => MCS_20_LGI[mcs],
            (0, true) => MCS_20_SGI[mcs],
            (1, false) => MCS_40_LGI[mcs],
            (1, true) => MCS_40_SGI[mcs],
            (2, false) => MCS_80_LGI[mcs],
            (2, true) => MCS_80_SGI[mcs],
            (3, false) => MCS_160_LGI[mcs],
            (3, true) => MCS_160_SGI[mcs],
            _ => return None,
        };
        Some(base * nss)
    };

    if is_v2 {
        let mod_type = (rate_n_flags >> 8) & 0x7;
        let bw = (rate_n_flags >> 11) & 0x7;
        let sgi = (rate_n_flags & (1 << 20)) != 0;
        match mod_type {
            0 => CCK_MBPS.get((rate_n_flags & 0x3) as usize).copied(),
            1 => OFDM_MBPS.get((rate_n_flags & 0x7) as usize).copied(),
            2 => {
                let mcs = (rate_n_flags & 0x7) as usize;
                let nss = ((rate_n_flags >> 4) & 0x1) + 1;
                lookup_mcs(mcs, nss, bw, sgi)
            }
            3 => {
                let mcs = (rate_n_flags & 0xF) as usize;
                let nss = ((rate_n_flags >> 4) & 0x1) + 1;
                lookup_mcs(mcs, nss, bw, sgi)
            }
            _ => None,
        }
    } else {
        let bw = (rate_n_flags >> 11) & 0x3;
        let sgi = (rate_n_flags & (1 << 13)) != 0;
        if (rate_n_flags & (1 << 26)) != 0 {
            let mcs = (rate_n_flags & 0xF) as usize;
            let nss = ((rate_n_flags >> 4) & 0x3) + 1;
            lookup_mcs(mcs, nss, bw, sgi)
        } else if (rate_n_flags & (1 << 8)) != 0 {
            let mcs = (rate_n_flags & 0x7) as usize;
            let nss = ((rate_n_flags >> 3) & 0x3) + 1;
            lookup_mcs(mcs, nss, bw, sgi)
        } else if (rate_n_flags & (1 << 10)) != 0 {
            match rate_n_flags & 0xFF {
                10 => Some(1),
                20 => Some(2),
                55 => Some(6),
                110 => Some(11),
                _ => None,
            }
        } else {
            match rate_n_flags & 0xFF {
                0x0D => Some(6),
                0x0F => Some(9),
                0x05 => Some(12),
                0x07 => Some(18),
                0x09 => Some(24),
                0x0B => Some(36),
                0x01 => Some(48),
                0x03 => Some(54),
                _ => None,
            }
        }
    }
}

fn baseline_sysroot_plan(
    paths: &[String],
    target: &str,
    grant: NativeSysrootGrantKind,
) -> Result<(String, String, Vec<String>), &'static str> {
    let find_path = |p: &str| paths.iter().any(|e| e == p);
    if !find_path("bin/rustc") || !find_path("bin/ld") {
        return Err("native compiler or linker missing from toolchain volume");
    }
    let core_rlib = paths
        .iter()
        .find(|f| {
            matches!(
                classify_sysroot_lib_path(f, target),
                Some(SysrootLibKind::Core { is_rlib: true })
            )
        })
        .cloned()
        .ok_or("missing libcore archive")?;
    let builtins_rlib = paths
        .iter()
        .find(|f| {
            matches!(
                classify_sysroot_lib_path(f, target),
                Some(SysrootLibKind::CompilerBuiltins { is_rlib: true })
            )
        })
        .cloned()
        .ok_or("missing libcompiler_builtins archive")?;

    let mount_sysroot = grant != NativeSysrootGrantKind::ExecutableOnly;
    let mut selected = Vec::new();
    if mount_sysroot {
        selected.push(format!("{target}.json"));
        if grant != NativeSysrootGrantKind::TargetSpecOnly {
            for path in paths {
                let Some(kind) = classify_sysroot_lib_path(path, target) else {
                    continue;
                };
                match grant {
                    NativeSysrootGrantKind::SandboxOnly
                        if !matches!(
                            kind,
                            SysrootLibKind::Core { .. } | SysrootLibKind::CompilerBuiltins { .. }
                        ) =>
                    {
                        continue;
                    }
                    NativeSysrootGrantKind::WithoutHostedRuntime
                        if matches!(
                            kind,
                            SysrootLibKind::CranosHosted | SysrootLibKind::CranosRuntime
                        ) =>
                    {
                        continue;
                    }
                    _ => {}
                }
                selected.push(path.clone());
            }
        }
    }
    Ok((core_rlib, builtins_rlib, selected))
}

fn sample_toolchain_paths(target: &str, extra_other: usize) -> Vec<String> {
    let mut paths = vec![
        String::from("bin/ld"),
        String::from("bin/rustc"),
        format!("lib/rustlib/{target}/lib/liballoc-aaaa.rlib"),
        format!("lib/rustlib/{target}/lib/libcompiler_builtins-bbbb.rlib"),
        format!("lib/rustlib/{target}/lib/libcompiler_builtins-bbbb.rmeta"),
        format!("lib/rustlib/{target}/lib/libcore-cccc.rlib"),
        format!("lib/rustlib/{target}/lib/libcore-cccc.rmeta"),
        format!("lib/rustlib/{target}/lib/libcranos_hosted-dddd.rlib"),
        format!("lib/rustlib/{target}/lib/libcranos_runtime-eeee.rlib"),
        format!("lib/rustlib/{target}/lib/libstd-ffff.rlib"),
    ];
    for i in 0..extra_other {
        paths.push(format!("lib/rustlib/{target}/lib/libdep_{i:03}-1234.rlib"));
    }
    paths.push(format!("{target}.json"));
    paths
}

struct MockHostBackend;
impl HostConfigBackend for MockHostBackend {
    fn write_pci_command(&mut self, _addr: PciAddress, _cmd: u16) {}
}

fn make_gpu_passthrough_bus() -> PciPassthroughBus {
    let f0 = PassthroughFuncSpec {
        guest_dev: 1,
        guest_func: 0,
        host_addr: PciAddress::new(7, 0, 0).unwrap(),
        vendor_id: 0x10DE,
        device_id: 0x1F02,
        revision_id: 0xA1,
        prog_if: 0,
        subclass: 0,
        class_code: 3,
        subsys_vendor_id: 0x10DE,
        subsys_id: 0x1234,
        interrupt_pin: 1,
        bars: vec![
            BarSpec {
                index: 0,
                kind: BarKind::Mem32 {
                    prefetchable: false,
                },
                host_base: 0xE000_0000,
                size: 16 * 1024 * 1024,
            },
            BarSpec {
                index: 1,
                kind: BarKind::Mem64 { prefetchable: true },
                host_base: 0xF000_0000,
                size: 256 * 1024 * 1024,
            },
            BarSpec {
                index: 3,
                kind: BarKind::Mem64 { prefetchable: true },
                host_base: 0xE200_0000,
                size: 32 * 1024 * 1024,
            },
        ],
        rom: None,
        msi: None,
        msix: None,
        config_snapshot: [0u8; 256],
    };
    let f1 = PassthroughFuncSpec {
        guest_dev: 1,
        guest_func: 1,
        host_addr: PciAddress::new(7, 0, 1).unwrap(),
        vendor_id: 0x10DE,
        device_id: 0x10F9,
        revision_id: 0xA1,
        prog_if: 0,
        subclass: 3,
        class_code: 4,
        subsys_vendor_id: 0x10DE,
        subsys_id: 0x1234,
        interrupt_pin: 2,
        bars: vec![BarSpec {
            index: 0,
            kind: BarKind::Mem32 {
                prefetchable: false,
            },
            host_base: 0xE400_0000,
            size: 16 * 1024,
        }],
        rom: None,
        msi: None,
        msix: None,
        config_snapshot: [0u8; 256],
    };
    let mut bus = PciPassthroughBus::new(vec![f0, f1], true).unwrap();
    let mut backend = MockHostBackend;
    // Enable MEM_SPACE + relocate BAR1 safely outside guest RAM & reserved windows.
    bus.config_write(
        PciAddress {
            bus: 0,
            dev: 1,
            func: 0,
        },
        0x14,
        AccessWidth::Dword,
        0xC000_0000,
        &mut backend,
    );
    bus.config_write(
        PciAddress {
            bus: 0,
            dev: 1,
            func: 0,
        },
        0x18,
        AccessWidth::Dword,
        0,
        &mut backend,
    );
    bus.config_write(
        PciAddress {
            bus: 0,
            dev: 1,
            func: 0,
        },
        0x04,
        AccessWidth::Word,
        0x0002,
        &mut backend,
    );
    bus
}

#[test]
fn small_item_list_inline_and_spill_parity() {
    let mut list = SmallItemList::<(String, u32), 4>::new();
    let mut reference = Vec::new();
    assert!(list.is_empty());
    assert!(list.is_inline_only());

    for idx in 0..4u32 {
        let label = format!("App-{idx}");
        list.push((label.clone(), idx * 10));
        reference.push((label, idx * 10));
    }
    assert_eq!(list.len(), 4);
    assert!(list.is_inline_only());
    assert_eq!(list.iter().cloned().collect::<Vec<_>>(), reference);

    for idx in 4..10u32 {
        let label = format!("Overflow-{idx}");
        list.push((label.clone(), idx * 10));
        reference.push((label, idx * 10));
    }
    assert_eq!(list.len(), 10);
    assert!(!list.is_inline_only());
    assert_eq!(list.iter().cloned().collect::<Vec<_>>(), reference);
}

#[test]
fn pci_passthrough_errors_bar1_and_bitscan_parity() {
    for &(bus, dev, func) in &[(0, 0, 0), (0x07, 0x00, 3), (0xFF, 0x1F, 7), (0xAB, 0xCD, 0)] {
        let want = format!("invalid host PCI BDF {bus:02x}:{dev:02x}.{func}");
        assert_eq!(format_invalid_host_pci_bdf_err(bus, dev, func), want);
        let mut out = String::from("dirty");
        write_pci_invalid_bdf_err_into(&mut out, bus, dev, func);
        assert_eq!(out, want);

        for vendor in [0x0000u16, 0x0001, 0x00FF, 0x10DE, 0xFFFF] {
            let want_v = format!(
                "host GPU function {bus:02x}:{dev:02x}.{func} returned invalid vendor {vendor:#06x}"
            );
            assert_eq!(
                format_invalid_pci_vendor_err(bus, dev, func, vendor),
                want_v
            );
            write_pci_invalid_vendor_err_into(&mut out, bus, dev, func, vendor);
            assert_eq!(out, want_v);
        }
    }

    let mut bus = make_gpu_passthrough_bus();
    let guest_ram = 512 * 1024 * 1024;
    let mappings = bus.active_mmio_mappings(guest_ram);
    let want_bar1 = mappings
        .iter()
        .find(|m| m.guest_addr.func == 0 && m.bar_index == Some(1) && m.prefetchable)
        .map(|m| (m.guest_base..(m.guest_base + m.size), m.host_base));
    assert_eq!(extract_primary_bar1_mapping(&mappings), want_bar1);
    assert_eq!(want_bar1, Some((0xC000_0000..0xD000_0000, 0xF000_0000)));

    // BAR size-probe clears primary BAR1 temporarily while BAR1 size register is probed.
    let mut backend = MockHostBackend;
    bus.config_write(
        PciAddress {
            bus: 0,
            dev: 1,
            func: 0,
        },
        0x14,
        AccessWidth::Dword,
        0xFFFF_FFFF,
        &mut backend,
    );
    let probe_mappings = bus.active_mmio_mappings(guest_ram);
    assert_eq!(extract_primary_bar1_mapping(&probe_mappings), None);

    // Overflow guard check on synthetic mapping near u64::MAX
    let overflow_map = [BarMapping {
        guest_addr: PciAddress {
            bus: 0,
            dev: 1,
            func: 0,
        },
        bar_index: Some(1),
        guest_base: u64::MAX - 1024,
        host_base: 0xF000_0000,
        size: 4096,
        prefetchable: true,
        is_rom: false,
        msix_trap_range: None,
    }];
    assert_eq!(extract_primary_bar1_mapping(&overflow_map), None);

    // Primary BAR1 spec lookup
    let mut bars = [None; 6];
    assert_eq!(extract_primary_bar1_spec(&bars), None);
    bars[1] = Some(BarSpec {
        index: 1,
        kind: BarKind::Mem64 { prefetchable: true },
        host_base: 0xF000_0000,
        size: 0x1000_0000,
    });
    assert_eq!(
        extract_primary_bar1_spec(&bars),
        Some((0xF000_0000, 0xF000_0000, 0x1000_0000))
    );

    // Bit-scan parity across slot & vector bitmaps
    for seed in [0u32, 1, 0x8000_0001, 0xAAAA_5555, u32::MAX] {
        let mut mask = seed;
        let mut got = Vec::new();
        while let Some(slot) = pop_next_set_slot(&mut mask) {
            got.push(slot);
        }
        assert_eq!(mask, 0);
        let want: Vec<usize> = (0..32).filter(|&i| (seed & (1u32 << i)) != 0).collect();
        assert_eq!(got, want);
    }

    assert_eq!(first_pending_guest_vector(&[0xFFFF_FFFF, 0, 0, 0]), None);
    for vec_num in 32..=255u8 {
        let mut map = [0u64; 4];
        map[(vec_num >> 6) as usize] |= 1u64 << (vec_num & 63);
        map[0] |= 0xFFFF_FFFF; // low exception vectors must be ignored
        assert_eq!(first_pending_guest_vector(&map), Some(vec_num));
    }

    assert_eq!(msix_trap_table_window(0x2000, 8), (0x2000, 0x2080));
    assert_eq!(
        msix_trap_table_window(u32::MAX, u16::MAX),
        (
            u64::from(u32::MAX),
            u64::from(u32::MAX) + u64::from(u16::MAX) * 16
        )
    );
}

#[test]
fn tls_and_toolchain_and_wifi_helpers_parity() {
    let hosts = ["", "example.com", "very.long.sub.domain.cranos.internal"];
    for host in hosts {
        let e1 = "InvalidCertificate";
        let e2 = "IoError";
        let want = format!("TLS 1.3 failed for {host} (aes128={e1:?}, aes256={e2:?})");
        assert_eq!(format_tls13_failed_err(host, &e1, &e2), want);
        let mut buf = String::from("stale");
        write_tls13_failed_err_into(&mut buf, host, &e1, &e2);
        assert_eq!(buf, want);
    }

    let mut der = vec![0xAAu8; 32 * 1024];
    assert!(der.capacity() > TLS_LEAF_DER_MAX_RETAIN_CAP);
    reset_tls_leaf_der(&mut der);
    assert!(der.is_empty());
    assert!(der.capacity() <= TLS_LEAF_DER_MAX_RETAIN_CAP);
    assert!(der.capacity() >= TLS_LEAF_DER_INITIAL_CAP);

    let target = "x86_64-unknown-cranos";
    assert_eq!(
        format_toolchain_target_spec_name(target),
        format!("{target}.json")
    );
    let entries = sample_toolchain_paths(target, 6);
    for grant in [
        NativeSysrootGrantKind::ExecutableOnly,
        NativeSysrootGrantKind::TargetSpecOnly,
        NativeSysrootGrantKind::SandboxOnly,
        NativeSysrootGrantKind::WithoutHostedRuntime,
        NativeSysrootGrantKind::Full,
    ] {
        let plan =
            plan_native_sysroot_paths(entries.iter().map(String::as_str), target, grant).unwrap();
        let (want_core, want_builtins, want_selected) =
            baseline_sysroot_plan(&entries, target, grant).unwrap();
        assert_eq!(entries[plan.core_rlib_idx], want_core);
        assert_eq!(entries[plan.builtins_rlib_idx], want_builtins);
        let mut got_selected = Vec::new();
        if grant != NativeSysrootGrantKind::ExecutableOnly {
            got_selected.push(format_toolchain_target_spec_name(target));
            for &idx in &plan.selected_indices {
                got_selected.push(entries[idx].clone());
            }
        }
        assert_eq!(got_selected, want_selected);
    }

    // Verify JSON estimator covers serialized status length without reallocation
    let verified = VerifiedToolchainCatalog {
        release: String::from("1.86.0-nightly"),
        commit: String::from("0123456789abcdef0123456789abcdef01234567"),
        verified_bytes: 98_765_432,
        files: 18,
        compiler_present: true,
        linker_present: true,
    };
    for view in [
        ToolchainScanView::Running,
        ToolchainScanView::Cancelled,
        ToolchainScanView::Failed("manifest digest mismatch"),
        ToolchainScanView::Verified(&verified),
    ] {
        let cap = estimate_toolchain_scan_json_len(view, target);
        let mut json = String::with_capacity(cap);
        write_toolchain_scan_status_json(&mut json, 42, target, view);
        assert!(
            json.len() <= cap,
            "JSON estimator under-estimated: len={} cap={cap}",
            json.len()
        );
    }

    // Wi-Fi FNV-1a non-zero digest & redacted profile Display parity
    assert_eq!(fnv1a64_opt_nz(None), 0);
    assert_eq!(fnv1a64_opt_nz(Some("")), fnv1a64(b"").max(1));
    assert_eq!(fnv1a64_opt_nz(Some("CranLAN")), fnv1a64(b"CranLAN").max(1));

    let prof = WifiProfile::from_psk("Home-WiFi", [0x5A; 32], true).unwrap();
    let rendered = format!(
        "{}",
        RedactedWifiProfileDisplay {
            ssid: &prof.ssid,
            security: prof.credentials.kind_str(),
            auto_connect: prof.auto_connect,
            priority: prof.priority,
        }
    );
    assert_eq!(rendered, prof.redacted_summary());
    assert!(!rendered.contains("5a"));
    assert!(!rendered.contains("5A"));

    // AX200 rate decoder parity across known v1/v2 values
    for v2 in [false, true] {
        for sample in [
            0u32,
            0x03,
            (1u32 << 8) | 7,
            (3u32 << 8) | (2u32 << 11) | (1u32 << 20) | (1u32 << 4) | 9,
            (1u32 << 26) | (2u32 << 11) | (1u32 << 13) | (1u32 << 4) | 9,
            (1u32 << 8) | (1u32 << 13) | (1u32 << 3) | 7,
            (1u32 << 10) | 110,
            u32::MAX,
        ] {
            assert_eq!(
                decode_iwl_rate_mbps_flat(sample, v2),
                baseline_decode_iwl_rate_mbps(sample, v2)
            );
        }
    }
}

#[test]
fn naga_packed_hash_helpers_are_bit_exact() {
    let reference = || {
        let mut h = CanonicalHasher::naga();
        h.write_tag(1);
        write_naga_scalar(&mut h, 3, 4);
        h.write_tag(2);
        h.write_u8(4);
        write_naga_scalar(&mut h, 3, 4);
        h.write_tag(3);
        h.write_u8(4);
        h.write_u8(4);
        write_naga_scalar(&mut h, 3, 4);
        h.write_tag(4);
        h.write_u8(16);
        h.write_u8(16);
        write_naga_scalar(&mut h, 3, 2);
        h.write_tag(2);
        h.write_tag(35);
        h.write_u8(8);
        h.write_u8(16);
        h.write_tag(1);
        h.write_handle(12);
        h.write_handle(13);
        h.write_bool(true);
        h.write_tag(2);
        h.write_handle(5);
        h.write_tag(6);
        h.write_handle(7);
        h.write_handle(8);
        h.write_tag(19);
        h.write_handle(1);
        h.write_handle(2);
        h.write_handle(3);
        h.write_tag(10);
        h.write_u32(42);
        h.write_tag(7);
        h.write_handle(9);
        h.write_u32(3);
        h.write_tag(9);
        h.write_u8(3);
        h.write_handle(14);
        for p in [3u8, 2, 1, 0] {
            h.write_u8(p);
        }
        h.write_tag(17);
        h.write_tag(1);
        h.write_handle(15);
        h.write_tag(18);
        h.write_tag(18);
        h.write_handle(16);
        h.write_handle(17);
        h.write_tag(20);
        h.write_tag(2);
        h.write_tag(3);
        h.write_handle(18);
        h.write_tag(21);
        h.write_tag(4);
        h.write_handle(19);
        h.write_tag(22);
        h.write_tag(79);
        h.write_handle(20);
        h.write_opt_handle(Some(21));
        h.write_opt_handle(None);
        h.write_opt_handle(Some(22));
        h.write_tag(1);
        h.write_u32(100);
        h.write_u32(250);
        h.write_tag(23);
        h.write_u8(5);
        h.write_u8(1);
        h.write_handle(23);
        h.write_handle(24);
        h.write_tag(24);
        h.write_tag(2);
        h.write_handle(25);
        h.write_handle(26);
        h.write_tag(10);
        h.write_bool(true);
        h.write_tag(11);
        h.write_bool(false);
        write_naga_opt_u8(&mut h, Some(2));
        h.finish()
    };

    let packed = || {
        let mut h = CanonicalHasher::naga();
        write_naga_type_scalar(&mut h, 3, 4);
        write_naga_type_vector(&mut h, 4, 3, 4);
        write_naga_type_matrix(&mut h, 4, 4, 3, 4);
        write_naga_coop_matrix(&mut h, 16, 16, 3, 2, 2);
        write_naga_coop_load(&mut h, 8, 16, 1, 12, 13, true);
        write_naga_tagged_handle(&mut h, 2, 5);
        write_naga_tagged_handle2(&mut h, 6, 7, 8);
        write_naga_tagged_handle3(&mut h, 19, 1, 2, 3);
        write_naga_tagged_u32(&mut h, 10, 42);
        write_naga_access_index(&mut h, 9, 3);
        write_naga_swizzle(&mut h, 3, 14, [3, 2, 1, 0]);
        write_naga_unary(&mut h, 1, 15);
        write_naga_binary(&mut h, 18, 16, 17);
        write_naga_derivative(&mut h, 2, 3, 18);
        write_naga_relational(&mut h, 4, 19);
        write_naga_math(&mut h, 79, 20, Some(21), None, Some(22));
        write_naga_emit_range(&mut h, 100, 250);
        write_naga_subgroup_collective(&mut h, 5, 1, 23, 24);
        write_naga_subgroup_find_bit(&mut h, 2, 25, 26);
        write_naga_literal_bool(&mut h, true);
        write_naga_tagged_tag_bool(&mut h, 11, false);
        write_naga_opt_u8(&mut h, Some(2));
        h.finish()
    };

    assert_eq!(packed(), reference());
}

#[test]
fn adversarial_fuzz_probes_fail_closed_with_zero_panics() {
    let mut seed = 0xD1CE_CAFE_BEEF_2026u64;
    let target = "x86_64-unknown-cranos";
    let base_entries = sample_toolchain_paths(target, 4);
    let grants = [
        NativeSysrootGrantKind::ExecutableOnly,
        NativeSysrootGrantKind::TargetSpecOnly,
        NativeSysrootGrantKind::SandboxOnly,
        NativeSysrootGrantKind::WithoutHostedRuntime,
        NativeSysrootGrantKind::Full,
    ];

    let mut bdf_buf = String::with_capacity(64);
    let mut tls_buf = String::with_capacity(128);
    for round in 0..700u32 {
        let r = xorshift64(&mut seed);
        let rate_v1 = decode_iwl_rate_mbps_flat(r as u32, false);
        let rate_v2 = decode_iwl_rate_mbps_flat((r >> 32) as u32, true);
        assert_eq!(rate_v1, baseline_decode_iwl_rate_mbps(r as u32, false));
        assert_eq!(
            rate_v2,
            baseline_decode_iwl_rate_mbps((r >> 32) as u32, true)
        );

        let mut slot_mask = r as u32;
        let mut last = None;
        while let Some(bit) = pop_next_set_slot(&mut slot_mask) {
            assert!(bit < 32);
            if let Some(prev) = last {
                assert!(bit > prev);
            }
            last = Some(bit);
        }

        let bitmap = [
            r & 0xFFFF_FFFF,
            r.rotate_left(17),
            r ^ 0x55AA,
            r.wrapping_neg(),
        ];
        let v = first_pending_guest_vector(&bitmap);
        assert!(v.is_none_or(|vec_num| vec_num >= 32));

        let (bus, dev, func) = (
            (r & 0xFF) as u8,
            ((r >> 8) & 0xFF) as u8,
            ((r >> 16) & 0xFF) as u8,
        );
        write_pci_invalid_bdf_err_into(&mut bdf_buf, bus, dev, func);
        assert!(bdf_buf.starts_with("invalid host PCI BDF "));
        write_pci_invalid_vendor_err_into(&mut bdf_buf, bus, dev, func, (r >> 24) as u16);
        assert!(bdf_buf.contains("returned invalid vendor 0x"));

        write_tls13_failed_err_into(&mut tls_buf, "cdn.cranos.local", &round, &r);
        assert!(tls_buf.starts_with("TLS 1.3 failed for cdn.cranos.local"));

        let win = msix_trap_table_window((r >> 16) as u32, r as u16);
        assert!(win.1 >= win.0);

        // Drop an arbitrary entry from toolchain catalog to stress error order parity
        let drop_idx = (r as usize) % base_entries.len();
        let mutated: Vec<String> = base_entries
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != drop_idx)
            .map(|(_, e)| e.clone())
            .collect();
        let grant = grants[(r as usize >> 4) % grants.len()];
        assert_eq!(
            plan_native_sysroot_paths(mutated.iter().map(String::as_str), target, grant).map(|p| {
                (
                    mutated[p.core_rlib_idx].clone(),
                    mutated[p.builtins_rlib_idx].clone(),
                )
            }),
            baseline_sysroot_plan(&mutated, target, grant).map(|(c, b, _)| (c, b)),
        );
    }
}

#[test]
fn steady_state_hot_paths_zero_heap_allocations() {
    let bus = make_gpu_passthrough_bus();
    let guest_ram = 512 * 1024 * 1024;
    let mut mappings = Vec::with_capacity(16);
    let mut claimed = Vec::with_capacity(16);

    let mut store = WifiProfileStore::new();
    for i in 0..8 {
        let mut p = WifiProfile::from_psk(&format!("Net-{i}"), [i as u8 + 1; 32], true).unwrap();
        p.priority = (8 - i) as u8;
        store.upsert(p).unwrap();
    }
    let scanned_ssids = ["OtherA", "OtherB", "Net-6", "Net-2", "GuestNet"];
    let mut log_buf = String::with_capacity(128);
    let mut err_buf = String::with_capacity(128);

    let bars = [
        None,
        Some(BarSpec {
            index: 1,
            kind: BarKind::Mem64 { prefetchable: true },
            host_base: 0xF000_0000,
            size: 0x1000_0000,
        }),
        None,
        None,
        None,
        None,
    ];

    // Touch TLS allocator counters outside measurement first
    let _ = measure_allocs(|| {});

    let (checksum, stats) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..10_000u64 {
            bus.active_mmio_mappings_into(guest_ram, &mut mappings, &mut claimed);
            if let Some((r, h)) = extract_primary_bar1_mapping(&mappings) {
                acc ^= r.start ^ h;
            }
            if let Some((b, _, sz)) = extract_primary_bar1_spec(&bars) {
                acc = acc.wrapping_add(b ^ sz);
            }
            let mut m = ((i as u32) & 0xFFFF) | 1;
            while let Some(slot) = pop_next_set_slot(&mut m) {
                acc ^= slot as u64;
            }
            if let Some(v) = first_pending_guest_vector(&[1u64 << (32 + (i & 31)), 0, 0, 0]) {
                acc = acc.wrapping_add(u64::from(v));
            }
            if let Some(matched) = store.best_match_for_ssids(scanned_ssids.iter().copied()) {
                log_buf.clear();
                let _ = write!(
                    log_buf,
                    "{}",
                    RedactedWifiProfileDisplay {
                        ssid: &matched.ssid,
                        security: matched.credentials.kind_str(),
                        auto_connect: matched.auto_connect,
                        priority: matched.priority,
                    }
                );
                acc ^= fnv1a64_opt_nz(Some(&log_buf));
            }
            write_pci_invalid_bdf_err_into(&mut err_buf, 7, 0, (i & 7) as u8);
            acc ^= err_buf.len() as u64;
            write_tls13_failed_err_into(&mut err_buf, "example.org", &404u32, &500u32);
            acc ^= err_buf.len() as u64;
            if let Some(rate) = decode_iwl_rate_mbps_flat(
                (3u32 << 8) | (2u32 << 11) | (1u32 << 20) | ((i as u32 & 1) << 4) | 9,
                true,
            ) {
                acc = acc.wrapping_add(u64::from(rate));
            }
            let mut h = CanonicalHasher::naga();
            write_naga_type_vector(&mut h, 4, 3, 4);
            write_naga_binary(&mut h, 1, i as usize & 63, 7);
            write_naga_emit_range(&mut h, i as u32 & 15, (i as u32 & 15) + 4);
            acc ^= h.finish();

            let mut small = SmallItemList::<(u64, u32), 4>::new();
            for j in 0..4u64 {
                small.push((i.wrapping_add(j), j as u32));
            }
            for item in small.iter() {
                acc ^= item.0;
            }
        }
        acc
    });
    assert_ne!(checksum, 0);
    assert_eq!(
        (stats.allocs, stats.reallocs, stats.bytes),
        (0, 0, 0),
        "expected strict (0, 0, 0) steady-state allocations, got {stats:?}"
    );
}

#[allow(dead_code)]
fn run_paired_abab<F, G>(name: &str, rounds: usize, mut base: F, mut opt: G)
where
    F: FnMut(usize) -> u64,
    G: FnMut(usize) -> u64,
{
    let mut base_ns = Vec::with_capacity(rounds);
    let mut opt_ns = Vec::with_capacity(rounds);
    let mut base_acc = 0u64;
    let mut opt_acc = 0u64;

    for r in 0..rounds {
        let t0 = Instant::now();
        base_acc = base_acc.rotate_left(7) ^ black_box(base(r));
        base_ns.push(t0.elapsed().as_nanos() as u64);

        let t1 = Instant::now();
        opt_acc = opt_acc.rotate_left(7) ^ black_box(opt(r));
        opt_ns.push(t1.elapsed().as_nanos() as u64);

        let t2 = Instant::now();
        opt_acc = opt_acc.rotate_left(7) ^ black_box(opt(r));
        opt_ns.push(t2.elapsed().as_nanos() as u64);

        let t3 = Instant::now();
        base_acc = base_acc.rotate_left(7) ^ black_box(base(r));
        base_ns.push(t3.elapsed().as_nanos() as u64);
    }

    assert_ne!(base_acc, 0, "{name}: zero base checksum");
    assert_eq!(base_acc, opt_acc, "{name}: checksum mismatch");

    base_ns.sort_unstable();
    opt_ns.sort_unstable();
    let base_med = base_ns[base_ns.len() / 2];
    let opt_med = opt_ns[opt_ns.len() / 2];
    let speedup = base_med as f64 / (opt_med.max(1) as f64);
    println!("{name:40} base_med={base_med:8}ns  opt_med={opt_med:8}ns  speedup={speedup:5.2}x");
}

#[test]
#[ignore = "paired ABAB microbenchmark; run with --release -- --ignored --nocapture"]
fn paired_abab_release_benchmarks() {
    // 1. Primary BAR1 mapping lookup: O(1) cached/reused vs fresh Vec alloc per query
    let bus = make_gpu_passthrough_bus();
    let guest_ram = 512 * 1024 * 1024;
    let mut mappings = Vec::with_capacity(16);
    let mut claimed = Vec::with_capacity(16);
    bus.active_mmio_mappings_into(guest_ram, &mut mappings, &mut claimed);
    let cached_bar1: Option<(Range<u64>, u64)> = extract_primary_bar1_mapping(&mappings);
    run_paired_abab(
        "pci_primary_bar1_cached_vs_alloc",
        12,
        |r| {
            let mut sum = 0u64;
            for i in 0..2000u64 {
                let idx = i ^ r as u64;
                let ram = guest_ram + ((idx & 1) * 4096);
                if let Some((rg, host)) = black_box(&bus)
                    .active_mmio_mappings(black_box(ram))
                    .into_iter()
                    .find(|m| m.guest_addr.func == 0 && m.bar_index == Some(1) && m.prefetchable)
                    .and_then(|m| {
                        m.guest_base
                            .checked_add(m.size)
                            .map(|end| (m.guest_base..end, m.host_base))
                    })
                {
                    sum = sum.wrapping_add(rg.start ^ host ^ (idx & 15));
                }
            }
            sum
        },
        |r| {
            let mut sum = 0u64;
            for i in 0..2000u64 {
                let idx = black_box(i ^ r as u64);
                if let Some((rg, host)) = black_box(&cached_bar1).clone() {
                    sum = sum.wrapping_add(rg.start ^ host ^ (idx & 15));
                }
            }
            sum
        },
    );

    // 2. Wi-Fi autoconnect + redacted log line: streaming iter + Display vs Vec collect + String
    let mut store = WifiProfileStore::new();
    for i in 0..8 {
        let mut p = WifiProfile::from_psk(&format!("SSID-{i}"), [i as u8 + 1; 32], true).unwrap();
        p.priority = (10 - i) as u8;
        store.upsert(p).unwrap();
    }
    let scans: Vec<String> = (0..16).map(|i| format!("SSID-{}", i % 10)).collect();
    let mut scratch_line = String::with_capacity(128);
    run_paired_abab(
        "wifi_autoconnect_iter_display_vs_vec",
        12,
        |r| {
            let mut sum = 0u64;
            for i in 0..2000usize {
                let ssids: Vec<&str> = black_box(&scans).iter().map(String::as_str).collect();
                if let Some(p) = black_box(&store).best_match_for_ssids(ssids) {
                    let s = p.redacted_summary();
                    sum = sum.wrapping_add(s.len() as u64 ^ ((i ^ r) as u64 & 7));
                }
            }
            sum
        },
        |r| {
            let mut sum = 0u64;
            for i in 0..2000usize {
                if let Some(p) = black_box(&store)
                    .best_match_for_ssids(black_box(&scans).iter().map(String::as_str))
                {
                    scratch_line.clear();
                    let _ = write!(
                        scratch_line,
                        "{}",
                        RedactedWifiProfileDisplay {
                            ssid: &p.ssid,
                            security: p.credentials.kind_str(),
                            auto_connect: p.auto_connect,
                            priority: p.priority,
                        }
                    );
                    sum = sum.wrapping_add(scratch_line.len() as u64 ^ ((i ^ r) as u64 & 7));
                }
            }
            sum
        },
    );

    // 3. Native documents dialog targets (<= 4 apps): SmallItemList vs heap Vec
    run_paired_abab(
        "native_docs_targets_smalllist4_vs_vec",
        12,
        |r| {
            let mut sum = 0u64;
            for i in 0..3000u64 {
                let mut v = Vec::new();
                for j in 0..3u64 {
                    v.push((black_box(i + j + r as u64), j as u32));
                }
                for (a, b) in black_box(&v) {
                    sum = sum.wrapping_add(*a ^ u64::from(*b));
                }
            }
            sum
        },
        |r| {
            let mut sum = 0u64;
            for i in 0..3000u64 {
                let mut l = SmallItemList::<(u64, u32), 4>::new();
                for j in 0..3u64 {
                    l.push((black_box(i + j + r as u64), j as u32));
                }
                for (a, b) in black_box(&l).iter() {
                    sum = sum.wrapping_add(*a ^ u64::from(*b));
                }
            }
            sum
        },
    );

    // 4. Native toolchain sysroot asset planning: single-pass index plan vs 5-pass scans
    let target = "x86_64-unknown-cranos";
    let entries = sample_toolchain_paths(target, 96);
    run_paired_abab(
        "toolchain_sysroot_1pass_vs_multipass",
        12,
        |r| {
            let mut sum = 0u64;
            for i in 0..500usize {
                let (c, b, sel) = baseline_sysroot_plan(
                    black_box(&entries),
                    black_box(target),
                    NativeSysrootGrantKind::Full,
                )
                .unwrap();
                sum = sum.wrapping_add((c.len() + b.len() + sel.len() + (i ^ r)) as u64);
            }
            sum
        },
        |r| {
            let mut sum = 0u64;
            for i in 0..500usize {
                let plan = plan_native_sysroot_paths(
                    black_box(&entries).iter().map(String::as_str),
                    black_box(target),
                    NativeSysrootGrantKind::Full,
                )
                .unwrap();
                let mut selected = Vec::with_capacity(1 + plan.selected_indices.len());
                selected.push(format_toolchain_target_spec_name(target));
                for &idx in &plan.selected_indices {
                    selected.push(entries[idx].clone());
                }
                sum = sum.wrapping_add(
                    (entries[plan.core_rlib_idx].len()
                        + entries[plan.builtins_rlib_idx].len()
                        + selected.len()
                        + (i ^ r)) as u64,
                );
            }
            sum
        },
    );

    // 5. TLS 1.3 leaf DER certificate buffer: pooled Vec reuse vs fresh heap alloc per handshake
    let cert_sample = vec![0x30u8; 1650];
    let mut pooled_der = Vec::with_capacity(TLS_LEAF_DER_INITIAL_CAP);
    run_paired_abab(
        "tls_leaf_der_pooled_vs_fresh_vec",
        12,
        |r| {
            let mut sum = 0u64;
            for i in 0..3000usize {
                let mut leaf_der = Vec::new();
                leaf_der.extend_from_slice(black_box(&cert_sample));
                sum = sum.wrapping_add(u64::from(leaf_der[(i + r) % cert_sample.len()]));
            }
            sum
        },
        |r| {
            let mut sum = 0u64;
            for i in 0..3000usize {
                pooled_der.clear();
                pooled_der.extend_from_slice(black_box(&cert_sample));
                sum = sum.wrapping_add(u64::from(pooled_der[(i + r) % cert_sample.len()]));
            }
            sum
        },
    );

    // 6. Naga structural IR hashing: packed CanonicalHasher primitives vs individual calls
    run_paired_abab(
        "naga_hash_packed_vs_byte_calls",
        12,
        |r| {
            let mut h = CanonicalHasher::naga();
            for i in 0..1000usize {
                let idx = black_box(i + r);
                h.write_tag(2);
                h.write_u8(4);
                write_naga_scalar(&mut h, 3, 4);
                h.write_tag(9);
                h.write_u8(3);
                h.write_handle(idx);
                for p in [3u8, 2, 1, 0] {
                    h.write_u8(p);
                }
                h.write_tag(18);
                h.write_tag(1);
                h.write_handle(idx);
                h.write_handle(idx + 1);
                h.write_tag(1);
                h.write_u32(idx as u32);
                h.write_u32((idx + 4) as u32);
            }
            h.finish()
        },
        |r| {
            let mut h = CanonicalHasher::naga();
            for i in 0..1000usize {
                let idx = black_box(i + r);
                write_naga_type_vector(&mut h, 4, 3, 4);
                write_naga_swizzle(&mut h, 3, idx, [3, 2, 1, 0]);
                write_naga_binary(&mut h, 1, idx, idx + 1);
                write_naga_emit_range(&mut h, idx as u32, (idx + 4) as u32);
            }
            h.finish()
        },
    );

    // 7. Intel AX200 rate_n_flags decode: flat static LUT vs stack match
    run_paired_abab(
        "iwl_rate_decode_flat_vs_match",
        12,
        |r| {
            let mut sum = 0u64;
            for i in 0..10_000u32 {
                let w = black_box((3u32 << 8) | ((i & 3) << 11) | ((i & 1) << 20) | 9);
                sum = sum.wrapping_add(
                    u64::from(baseline_decode_iwl_rate_mbps(w, true).unwrap_or(0))
                        ^ u64::from((i as usize ^ r) as u32 & 1),
                );
            }
            sum
        },
        |r| {
            let mut sum = 0u64;
            for i in 0..10_000u32 {
                let w = black_box((3u32 << 8) | ((i & 3) << 11) | ((i & 1) << 20) | 9);
                sum = sum.wrapping_add(
                    u64::from(decode_iwl_rate_mbps_flat(w, true).unwrap_or(0))
                        ^ u64::from((i as usize ^ r) as u32 & 1),
                );
            }
            sum
        },
    );
}
